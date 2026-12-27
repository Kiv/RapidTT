"""tools/qbox_sidecars on the same tiny sets as tests/test_qbox_flash.py, with the two-reader live.npz and often.npz of a
release made here beside them. No card, no network. Those maps are written the way the release's converter writes them,
so what comes out is checked against what the maps say, not against the code that moved them.
"""
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from rapidtt.nn import moe
from rapidtt.nn.weights import TILE, Weights
from tools import qbox_flash as flash
from tools import qbox_sidecars as tool
from tools.convert.live import LEAST
from tools.native import library
from tools.qbox_flash import Bad
from tests.test_qbox_flash import NAMES, Builder

os.environ['RAPIDTT_LIB'] = str(library())          # of this checkout, not whatever RAPIDTT_LIB points at

# 3 experts of width 512 and 4,096 inner values: 64 tile rows of `down` in a half and 32 in the quarter of one reader of
# four, in units of two columns, which is what makes RapidTT's loader take four parts.
SHAPE = moe.Shape(hidden=512, experts=3, chosen=2, inner=4096, width=512, gated=False)
SPEC = flash.Spec('tiny-5', 'standard', 4, 2, NAMES, SHAPE, revision='rev-of-a-tiny-set', blocks=2)
HALF = SHAPE.inner//SPEC.shares                     # 2,048 inner values of a half
QUARTER = HALF//2                                   # 1,024 of one reader of four
ROWS = HALF//TILE                                   # 64 tile rows of `down` in a half
WHOLE = QUARTER//TILE//SHAPE.columns                # 16 units of a quarter
WAS = HALF//TILE//SHAPE.columns                     # 32 units of a half, which is what the release's map counts
UNIT = SHAPE.columns*TILE                           # rows of a unit
UNITS = [WHOLE, 14, 12]                             # of the three experts below: all, then fewer, then fewer again

# The tile rows of `down` of each expert that do something, in the first half and in the second. The first expert is
# whole; the second lives mostly in the first quarter of one half and a little in the far quarter of the other; the
# third has nothing at all in two of the four quarters.
LIVE = ({0: set(range(ROWS)), 1: set(range(26)) | {30, 31, 32, 33}, 2: set(range(4))},
        {0: set(range(ROWS)), 1: set(range(4)) | {62, 63}, 2: set(range(32, 56))})


def maps(root, spec=SPEC):
    """live.npz and often.npz of the two halves, as tools/convert puts them, beside the weights of part0. What they say
    for each of the four readers comes back too: which of his inner values do something, and which of those are marked."""
    level = Path(root)/spec.model/spec.level
    live = dict(shares=np.array(spec.shares), whole=np.array(WAS))
    often = dict(shares=np.array(spec.shares), whole=np.array(WAS))
    want = {(q, e): (set(), set()) for q in range(spec.cards) for e in range(spec.shape.experts)}
    for name in spec.names:
        units, slots, marks = [], [[] for _ in range(spec.shares)], [[] for _ in range(spec.shares)]
        for e in range(spec.shape.experts):
            mine = [[r*TILE + j for r in sorted(LIVE[h][e]) for j in range(TILE)] for h in range(spec.shares)]
            old = WAS if all(len(m) == HALF for m in mine) else min(WAS, max(LEAST, -(-max(len(m) for m in mine)//UNIT)))
            units.append(old)
            for h in range(spec.shares):
                if old == WAS:
                    rows = [list(range(at*UNIT, (at+1)*UNIT)) for at in range(WAS)]   # he keeps every value where it stands
                else:
                    rows = [mine[h][at*UNIT:(at+1)*UNIT] + [0xFFFF]*(UNIT - len(mine[h][at*UNIT:(at+1)*UNIT]))
                            for at in range(old)]
                    slots[h] += rows
                marks[h] += [[j < TILE for j in range(UNIT)] for _ in rows]
                for off in range(2):
                    q, base = 2*h + off, QUARTER*off
                    here = [v for row in rows for v in row if v != 0xFFFF and base <= v < base + QUARTER]
                    marked = [row[j] for row in rows for j in range(TILE) if row[j] != 0xFFFF and base <= row[j] < base + QUARTER]
                    want[(q, e)] = (want[(q, e)][0] | {v - base for v in here}, want[(q, e)][1] | {v - base for v in marked})
        live[f'{name}.units'] = often[f'{name}.units'] = np.array(units, np.uint8)
        for h in range(spec.shares):
            live[f'{name}.slots.{h}'] = (np.concatenate([np.array(r, '<u2') for r in slots[h]]) if slots[h]
                                         else np.empty(0, '<u2'))
            often[f'{name}.often.{h}'] = (np.packbits(np.array(marks[h], bool).reshape(-1, UNIT), -1, 'little')
                                          if marks[h] else np.empty((0, 8), np.uint8))
    np.savez(level/'live.npz', **live)
    np.savez(level/'often.npz', **often)
    return want


class Fixture(unittest.TestCase):
    """One joined set of 42 MB, with the release's two-reader maps beside the halves it was made of."""

    def setUp(self):
        self.where = tempfile.TemporaryDirectory(prefix='qbox-sidecars-')
        self.root = Path(self.where.name)
        self.addCleanup(self.where.cleanup)
        self.builder = Builder(self.root, SPEC, live={(name, side): {e: LIVE[side][e] for e in range(3)
                                                                    if LIVE[side][e] != set(range(ROWS))}
                                                     for name in NAMES for side in range(SPEC.shares)})
        self.builder.write()
        self.old = self.root/'part0'/SPEC.model/SPEC.level
        self.want = maps(self.root/'part0')
        self.join = flash.Join(self.root, SPEC, self.builder.pins)
        self.join.merge()
        self.side = tool.Sidecars(self.root, SPEC)
        self.plain = self.root/'merged'/'plain'

    def level(self, variant):
        return self.root/'merged'/variant/SPEC.model/SPEC.level


class Quarters(unittest.TestCase):
    """Cutting the two halves of one expert's map into the four sets of local inner values."""

    def test_the_four_sets_and_the_units_they_need(self):
        halves = [np.array([0, 1, 5, 1023, 2047, 2040, 0xFFFF], '<u2'), np.array([1024, 1087, 0xFFFF], '<u2')]
        sets, units = tool.quarters_of(halves, QUARTER, SHAPE.columns)
        self.assertEqual([sorted(int(x) for x in s) for s in sets], [[0, 1, 5, 1023], [1016, 1023], [], [0, 63]])
        self.assertEqual(units, LEAST)                      # at least so many, whatever the sets hold

    def test_the_units_of_the_largest_set(self):
        halves = [np.array(list(range(QUARTER)) + [0xFFFF], '<u2'), np.array([0xFFFF], '<u2')]
        sets, units = tool.quarters_of(halves, QUARTER, SHAPE.columns)
        self.assertEqual([len(s) for s in sets], [QUARTER, 0, 0, 0])
        self.assertEqual(units, WHOLE)                      # all of a quarter: there is nowhere else for them to go

    def test_a_value_named_twice_in_a_half(self):
        with self.assertRaises(Bad):
            tool.quarters_of([np.array([7, 7], '<u2'), np.array([0xFFFF], '<u2')], QUARTER, SHAPE.columns)

    def test_a_value_outside_the_half_it_is_in(self):
        with self.assertRaises(Bad):
            tool.quarters_of([np.array([HALF], '<u2'), np.array([0xFFFF], '<u2')], QUARTER, SHAPE.columns)


class Live4(Fixture):

    def test_units_of_every_expert(self):
        self.side.main('live4')
        for name in NAMES:
            w = Weights(self.level('live4'), definition=1)
            self.assertEqual(w.live.shares, SPEC.cards)
            self.assertEqual(int(w.live.file['whole']), WHOLE)
            self.assertEqual(w.live.units(name).tolist(), UNITS)

    def test_a_whole_expert_stores_nothing(self):
        self.side.main('live4')
        for name in NAMES:
            for q in range(SPEC.cards):
                self.assertNotIn(0, Weights(self.level('live4'), definition=1).live.slots(name, q))

    def test_each_reader_keeps_his_own_inner_values(self):
        self.side.main('live4')
        w = Weights(self.level('live4'), definition=1)
        for name in NAMES:
            units = w.live.units(name)
            for q in range(SPEC.cards):
                got = w.live.slots(name, q)
                self.assertEqual(sorted(got), [1, 2])
                for e, slots in got.items():
                    self.assertEqual(len(slots), UNIT*int(units[e]))
                    self.assertEqual(set(int(x) for x in slots if x != 0xFFFF), self.want[(q, e)][0],
                                     f'{name} reader {q} expert {e}')

    def test_a_quarter_with_nothing_live(self):
        self.side.main('live4')
        w = Weights(self.level('live4'), definition=1)
        for name in NAMES:
            for q in (1, 2):                                    # of the third expert: nothing in the second quarter of one
                slots = w.live.slots(name, q)[2]                # half and nothing in the first quarter of the other
                self.assertTrue((slots == 0xFFFF).all())
                self.assertEqual(len(slots), UNIT*UNITS[2])

    def test_the_rows_that_share_an_exponent_stand_together(self):
        self.side.main('live4')
        new = Weights(self.level('live4'), definition=1)
        full = Weights(self.plain/SPEC.model/SPEC.level, definition=1)
        for name in NAMES:
            down = full.tiles(f'{name}.down').reshape(3, -1, SPEC.shape.io//TILE, flash.BYTES)
            for q in range(SPEC.cards):
                for e, slots in new.live.slots(name, q).items():
                    tiles = np.ascontiguousarray(down[e, self.side.rows*q:self.side.rows*(q+1)])
                    mine, error = tool.order(tiles, int(new.live.units(name)[e]), SHAPE.columns)
                    self.assertTrue(np.isfinite(error), f'{name} reader {q} expert {e}')
                    self.assertEqual(set(int(x) for x in mine if x != 0xFFFF),
                                     set(int(x) for x in slots if x != 0xFFFF), f'{name} reader {q} expert {e}')
            full.forget(f'{name}.down')

    def test_the_weights_are_the_same_files_and_plain_is_untouched(self):
        before = {p.name: flash.digest(p, 0, p.stat().st_size).hexdigest() for p in self.plain.rglob('*.json')}
        self.side.main('live4')
        four = self.root/'merged'/'live4'
        files = [p for p in self.plain.rglob('*') if p.is_file()]
        self.assertEqual(len(files), 9)
        for source in files:
            other = four/source.relative_to(self.plain)
            self.assertTrue(other.is_file())
            self.assertGreater(os.stat(other).st_nlink, 1)
            self.assertTrue(os.path.samefile(source, other))
        after = {p.name: flash.digest(p, 0, p.stat().st_size).hexdigest() for p in self.plain.rglob('*.json')}
        self.assertEqual(before, after)
        self.join.check_tree(self.plain)

    def test_a_second_run_does_not_write_over_the_first(self):
        self.side.main('live4')
        with self.assertRaises(Bad):
            self.side.main('live4')

    def test_a_set_with_maps_of_its_own_is_not_answered(self):
        (self.plain/SPEC.model/SPEC.level/'live.npz').write_bytes(b'not a map of four readers')
        with self.assertRaises(Exception):
            self.side.main('live4')

    def test_the_maps_have_to_be_of_the_halves(self):
        np.savez(self.old/'live.npz', shares=np.array(SPEC.cards), whole=np.array(WHOLE))
        with self.assertRaises(Bad) as why:
            self.side.main('live4')
        self.assertIn('live.npz is not of the halves', str(why.exception))

    def test_a_live_npz_that_counts_units_otherwise_is_refused(self):
        path = self.old/'live.npz'
        with np.load(path) as f:
            old = {k: f[k] for k in f.files}
        old['whole'] = np.array(WAS + 1)
        np.savez(path, **old)
        with self.assertRaises(Bad) as why:
            self.side.main('live4')
        self.assertIn('counts units otherwise', str(why.exception))


class Often4(Fixture):

    def setUp(self):
        super().setUp()
        self.side.main('live4')

    def test_it_comes_after_live4(self):
        shutil.rmtree(self.root/'merged'/'live4')
        with self.assertRaises(Bad) as why:
            self.side.main('often4')
        self.assertIn('live4 comes first', str(why.exception))

    def test_live4_has_to_link_the_very_weights_of_plain(self):
        stems = sorted(p.stem for p in (self.plain/SPEC.model/SPEC.level).glob('*-experts.bin'))
        stem = SPEC.expert_file(stems[0])                 # the same one the tool looks at
        source, broken = self.plain/stem, self.root/'merged'/'live4'/stem
        data = source.read_bytes()
        broken.unlink()
        broken.write_bytes(data)
        with self.assertRaises(Bad) as why:
            self.side.main('often4')
        self.assertIn('does not link the weights of plain', str(why.exception))

    def test_the_marks_of_the_release_come_across_in_front(self):
        self.side.main('often4')
        w = Weights(self.level('often4'), definition=1)
        kept = moe.kept(SPEC.shape, 'mxfp4')
        self.assertEqual(w.often.shares, SPEC.cards)
        self.assertEqual(w.often.kept, kept)
        for name in NAMES:
            units = w.live.units(name).astype(int)
            for q in range(SPEC.cards):
                slots = w.live.slots(name, q)
                for e, packed in w.often.marks(name, q).items():
                    self.assertEqual(packed.shape, (int(units[e]), UNIT//8))
                    rows = np.unpackbits(np.asarray(packed), axis=-1, bitorder='little').reshape(-1, UNIT)
                    marked, live = self.want[(q, e)][1], self.want[(q, e)][0]
                    for at in range(int(units[e])):
                        place = ([int(x) for x in slots[e][at*UNIT:(at+1)*UNIT]] if e in slots
                                 else list(range(at*UNIT, (at+1)*UNIT)))
                        here = {v for v in place if v != 0xFFFF}
                        row = rows[at]
                        self.assertEqual(int(row.sum()), kept, f'{name} reader {q} expert {e} unit {at}')
                        self.assertEqual(len({place[j] for j in np.flatnonzero(row)} & marked),
                                         min(kept, len(here & marked)), f'{name} reader {q} expert {e} unit {at}')
                        self.assertTrue(here <= live, f'{name} reader {q} expert {e} unit {at}')

    def test_the_units_of_the_two_maps_agree(self):
        self.side.main('often4')
        w = Weights(self.level('often4'), definition=1)
        for name in NAMES:
            self.assertTrue((w.often.file[f'{name}.units'] == w.live.file[f'{name}.units']).all())
            self.assertEqual(w.often.file[f'{name}.units'].tolist(), UNITS)

    def test_the_often_npz_of_the_release_has_to_be_there(self):
        (self.old/'often.npz').unlink()
        with self.assertRaises(Bad) as why:
            self.side.main('often4')
        self.assertIn('often.npz is not of the halves', str(why.exception))

    def test_a_half_with_fewer_marks_than_slots_is_refused(self):
        path = self.old/'often.npz'
        with np.load(path) as f:
            old = {k: f[k] for k in f.files}
        for name in NAMES:
            old[f'{name}.often.0'] = old[f'{name}.often.0'][:1]
        np.savez(path, **old)
        with self.assertRaises(Bad) as why:
            self.side.main('often4')
        self.assertIn('fewer marks than slots', str(why.exception))


if __name__ == '__main__':
    unittest.main()
