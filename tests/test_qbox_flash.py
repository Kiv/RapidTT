"""tools/qbox_flash on sets made here with rapidtt.nn.weights.Writer: tiny shapes, real indexes, real files. No card, no
network, no released weights. The exact production shapes are only checked as arithmetic, never as files.
"""
import dataclasses
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from rapidtt.nn import moe
from rapidtt.nn.weights import TILE, Writer, Weights
from tools import qbox_flash as tool
from tools.get_weights import verified

BYTES = 576
NAMES = ('layers.0.mlp', 'layers.1.mlp', 'draft.layers.0.mlp')

# 3 experts of width 512 and 256 inner values: 4 tile columns of a half, and RapidTT's units of two columns, which is what
# makes its loader take four parts.
SHAPE = moe.Shape(hidden=512, experts=3, chosen=2, inner=256, width=512, gated=False)
SPEC = tool.Spec('tiny-5', 'standard', 4, 2, NAMES, SHAPE, revision='rev-of-a-tiny-set', blocks=2)
# For the arrays alone: 2 tile rows of width 64 and 3 tile columns of a half of 96.
TINY = tool.Spec('tiny-5', 'standard', 4, 2, NAMES, moe.Shape(hidden=64, experts=3, chosen=2, inner=192, width=64, gated=False),
                 revision='rev-of-a-tiny-set', blocks=2)


def value(side, layer, expert, matrix, tile, byte):
    """A byte that stands for where it stands: which half, which layer, which expert, which matrix, which tile, which byte.
    So a moved tile, a swapped half, a mixed-up layer or a dropped tail is never the same byte."""
    x = (((side+1) * 0x9E3779B9) ^ ((layer+2) * 0x62A92E31) ^ ((expert+1) * 0x85EBCA6B) ^ ((tile+3) * 0xC2B2AE35)
         ^ ((byte+1) * 0x27D4EB2F) ^ (0x165667B1 if matrix == 'down' else 0))
    return (x >> 13) & 0xFF


def half(side, layer, matrix, spec=None):
    """One side's tiles of one matrix of one layer: [experts, tile rows, tile columns, bytes], as they stand in its file."""
    spec = spec or SPEC
    experts, rows, cols, _ = spec.tiles(matrix)
    out = np.empty((experts, rows, cols, BYTES), np.uint8)
    for e in range(experts):
        for r in range(rows):
            for c in range(cols):
                out[e, r, c] = [value(side, layer, e, matrix, e*rows*cols + r*cols + c, b) for b in range(BYTES)]
    return out


def whole(layer, matrix, spec=None):
    """What the join has to make, from the two halves put together the way `moe` reads them."""
    a, b = half(0, layer, matrix, spec), half(1, layer, matrix, spec)
    return np.concatenate((a, b), axis=2) if matrix == 'up' else np.concatenate((a, b), axis=1)


def stem_of(name):
    return f'{name.replace(".", "-")}-experts'


def about(side, spec=SPEC):
    return dict(model=spec.model, revision=spec.revision, formats={'*.mlp.up': 'mxfp4', '*.mlp.down': 'mxfp4'},
                rounding='nearest', blocks={f'block{i}': {} for i in range(spec.blocks)}, share=[side, spec.shares])


class Builder:
    """part0, part1 and meta of one such set. alter(side, writer) changes the index on the way out, as a converter of
    another vintage would; corrupt() and lop() change a file after the list is written, as a damaged download does.
    live[(name, side)][expert] is the tile rows of `down` that do something, which is how a set comes with a live.npz."""

    def __init__(self, root, spec=SPEC, multipart=True, live=None):
        self.root, self.spec, self.multipart, self.live = Path(root), spec, multipart, live
        self.pins = {}

    def write(self, alter=None):
        for side in range(self.spec.shares):
            (self.root/f'part{side}'/self.spec.model).mkdir(parents=True)
            w = Writer(self.root/f'part{side}'/self.spec.model/self.spec.level, about(side, self.spec))
            for name in self.spec.names:
                layer = self.spec.names.index(name)
                for matrix in ('up', 'down'):
                    path, offset = w.room(f'{name}.{matrix}', self.spec.half(matrix), 'mxfp4', stem_of(name))
                    tiles = half(side, layer, matrix, self.spec)
                    for e, rows in (self.live or {}).get((name, side), {}).items():
                        dead = [r for r in range(tiles.shape[1]) if r not in rows]
                        for r in dead:
                            if matrix == 'down':
                                tiles[e, r] = 0                   # a row of `down` and the matching column of `up`
                            else:
                                tiles[e, :, r] = 0
                    with path.open('r+b') as f:
                        f.seek(offset)
                        f.write(np.ascontiguousarray(tiles).tobytes())
            for name, shape, format in (('embed', (1, self.spec.shape.io), 'bf16'), ('layers.0.mixer.q', (64, 128), 'bfp4'),
                                        ('layers.0.mixer.norm', (1, 64), 'bf16'), ('streams', (7, 3), 'fp32'),
                                        ('vision', (64, 256), 'bf16')):
                file = 'block-00' if name.startswith(('embed', 'layers.0.mixer')) else name.split('.')[0]
                path, offset = w.room(name, shape, format, file)
                with path.open('r+b') as f:
                    f.seek(offset)
                    f.write(bytes(value(0, 0, i, name, i//BYTES, i % BYTES) for i in range(-(-shape[0]//TILE)*-(-shape[1]//TILE)*BYTES)))
            if alter:
                alter(side, w)
            w.close()
            # another set beside this one, with an index.json of its own: both halves have it the same
            other = self.root/f'part{side}'/self.spec.model/'vision-5'
            other.mkdir(parents=True, exist_ok=True)
            (other/'index.json').write_text(json.dumps(dict(about=dict(model=f'{self.spec.model} vision'), tensors={})))
            (other/'weights.bin').write_bytes(bytes(value(0, 1, 0, 'vision', 0, i % BYTES) for i in range(4096)))
        files = []
        for side in range(self.spec.shares):
            tree = self.root/f'part{side}'
            for path in sorted(p for p in tree.rglob('*') if p.is_file()):
                dest = str(path.relative_to(tree))
                data = path.read_bytes()
                entry = dict(path=f'share{side}of2/{dest}', size=len(data), sha256=hashlib.sha256(data).hexdigest(),
                             levels=[self.spec.level], on=[f'2/{side}'], at=dest)
                if dest.endswith('vision.bin') and self.multipart:
                    cut = len(data)//2
                    entry['parts'] = [dict(path=f'share{side}of2/{dest}.part00', size=cut, sha256=hashlib.sha256(data[:cut]).hexdigest()),
                                      dict(path=f'share{side}of2/{dest}.part01', size=len(data)-cut,
                                           sha256=hashlib.sha256(data[cut:]).hexdigest())]
                files.append(entry)
        meta = self.root/'meta'
        meta.mkdir(parents=True)
        (meta/'files.json').write_text(json.dumps(dict(format=1, model=self.spec.model, commit='c', levels={self.spec.level: {}},
                                                       files=files)))
        for side in range(self.spec.shares):
            index = (self.root/f'part{side}'/self.spec.model/self.spec.level/'index.json').read_bytes()
            (meta/f'index{side}.json').write_bytes(index)
            self.pins[f'index{side}.json'] = hashlib.sha256(index).hexdigest()
        self.pins['files.json'] = hashlib.sha256((meta/'files.json').read_bytes()).hexdigest()
        return self

    def corrupt(self, side, dest, at=0):
        path = self.root/f'part{side}'/dest
        data = bytearray(path.read_bytes())
        data[at] ^= 0xFF
        path.write_bytes(bytes(data))

    def lop(self, side, dest, keep):
        path = self.root/f'part{side}'/dest
        with path.open('r+b') as f:
            f.truncate(keep)

    def published(self):
        tree = self.root/'merged'/'plain'
        return {str(p.relative_to(tree)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(tree.rglob('*')) if p.is_file()}


class Tiles(unittest.TestCase):
    """The join of tiles alone, at the tiny sizes of the plan: width 64, a half of 96 inner values."""

    def test_up_joins_every_tile_row_and_down_every_expert(self):
        au, bu, ad, bd = (half(0, 0, 'up', TINY), half(1, 0, 'up', TINY), half(0, 0, 'down', TINY), half(1, 0, 'down', TINY))
        experts, rows, cols = au.shape[:3]
        cu = np.zeros((experts, rows, 2*cols, BYTES), np.uint8)
        cd = np.zeros((experts, 2*cols, rows, BYTES), np.uint8)
        tool.join_tiles(au, bu, ad, bd, cu, cd)
        np.testing.assert_array_equal(cu, np.concatenate((au, bu), axis=2))
        np.testing.assert_array_equal(cd, np.concatenate((ad, bd), axis=1))
        self.assertEqual(cu[-1, -1, -1].tobytes(), bu[-1, -1, -1].tobytes())          # the last tile of the last expert

    def test_each_of_the_four_parts_of_a_joined_layer(self):
        """A half of 128 inner values: four parts of two tile columns of `up` and of two tile rows of `down`."""
        tiny = dataclasses.replace(TINY, shape=moe.Shape(hidden=64, experts=3, chosen=2, inner=256, width=64, gated=False))
        au, bu = half(0, 0, 'up', tiny), half(1, 0, 'up', tiny)
        ad, bd = half(0, 0, 'down', tiny), half(1, 0, 'down', tiny)
        cu = np.zeros((3, 2, 8, BYTES), np.uint8)
        cd = np.zeros((3, 8, 2, BYTES), np.uint8)
        tool.join_tiles(au, bu, ad, bd, cu, cd)
        for which, where in ((0, slice(0, 2)), (1, slice(2, 4))):
            np.testing.assert_array_equal(cu[:, :, where], au[:, :, which*2:(which+1)*2], err_msg=f'up quarter {where}')
            np.testing.assert_array_equal(cu[:, :, 4+which*2:4+(which+1)*2], bu[:, :, which*2:(which+1)*2],
                                          err_msg=f'up quarter {4+which*2}')
            np.testing.assert_array_equal(cd[:, where], ad[:, which*2:(which+1)*2], err_msg=f'down quarter {where}')
            np.testing.assert_array_equal(cd[:, 4+which*2:4+(which+1)*2], bd[:, which*2:(which+1)*2],
                                          err_msg=f'down quarter {4+which*2}')
        self.assertEqual(cu[-1, -1, 7].tobytes(), bu[-1, -1, 3].tobytes())
        self.assertEqual(cd[-1, 7].tobytes(), bd[-1, 3].tobytes())

    def test_views_that_are_not_of_one_layer(self):
        cu = np.zeros((3, 2, 7, BYTES), np.uint8)
        cd = np.zeros((3, 6, 2, BYTES), np.uint8)
        with self.assertRaises(tool.Bad):
            tool.join_tiles(half(0, 0, 'up', TINY), half(1, 0, 'up', TINY), half(0, 0, 'down', TINY), half(1, 0, 'down', TINY), cu, cd)
        with self.assertRaises(tool.Bad):
            tool.join_tiles(half(0, 0, 'up', TINY), half(1, 0, 'down', TINY), half(0, 0, 'down', TINY), half(1, 0, 'down', TINY),
                            np.zeros((3, 2, 6, BYTES), np.uint8), np.zeros((3, 6, 2, BYTES), np.uint8))


class Merge(unittest.TestCase):
    def setUp(self):
        self.where = tempfile.TemporaryDirectory()
        self.root = Path(self.where.name)
        self.built = Builder(self.root).write()

    def tearDown(self):
        self.where.cleanup()

    def join(self, pins=True):
        return tool.Join(self.root, SPEC, self.built.pins if pins else None)

    def test_join_makes_one_set_of_both_halves(self):
        self.join().merge()
        tree = self.root/'merged'/'plain'
        w = Weights(tree/SPEC.model/SPEC.level, definition=1)
        self.assertNotIn('share', w.about)
        self.assertEqual(w.about['revision'], SPEC.revision)
        for part in range(4):
            self.assertEqual(w.inner(part, 4), (part, 4))
        for name in NAMES:
            for matrix in ('up', 'down'):
                self.assertEqual(w.shape(f'{name}.{matrix}'), SPEC.whole(matrix))
                up, down = w.tensors[f'{name}.up'], w.tensors[f'{name}.down']
                self.assertEqual(up['shape'][1], 2*SPEC.half('up')[1])
                self.assertEqual((down['shape'][0], down['offset']) == (2*SPEC.half('down')[0], 2*SPEC.bytes_of('up')), True)
                self.assertEqual(down['file'], up['file'])
        made = sorted(str(p.relative_to(tree)) for p in tree.rglob('*') if p.is_file())
        again = self.join()
        again.build()
        self.assertEqual(made, sorted([*again.common, *(SPEC.expert_file(stem_of(n)) for n in NAMES),
                                       f'{SPEC.model}/{SPEC.level}/index.json']))
        self.assertEqual(w.tensors['vision']['file'], 'vision')
        room = w.tensors['layers.0.mixer.norm']['offset']
        self.assertEqual((w.tensors['embed']['offset'], room % 4096), (0, 0))
        self.assertGreater(room, w.tensors['layers.0.mixer.q']['offset'] + 8*576, 'Writer.room left no alignment padding')
        self.join().verify()

    def test_tiles_come_through_as_their_own_bytes(self):
        self.join().merge()
        tree = self.root/'merged'/'plain'/SPEC.model/SPEC.level
        up, down = SPEC.bytes_of('up'), SPEC.bytes_of('down')
        for layer, name in enumerate(NAMES):
            got = np.fromfile(tree/f'{stem_of(name)}.bin', np.uint8)
            self.assertEqual(len(got), 2*(up+down))
            for matrix in ('up', 'down'):
                oracle = whole(layer, matrix)
                tiles = got[:2*up] if matrix == 'up' else got[2*up:2*(up+down)]
                experts, rows, cols = oracle.shape[:3]
                np.testing.assert_array_equal(tiles.reshape(experts, rows, cols, BYTES), oracle, err_msg=f'{name} {matrix}')

    def test_a_card_gets_what_its_half_had(self):
        """Through rapidtt.nn.moe.Load, which is how a card is fed: the check is of what it would pack."""
        from rapidtt.nn.moe import Load
        self.join().merge()
        w = Weights(self.root/'merged'/'plain'/SPEC.model/SPEC.level, definition=1)
        for side in range(2):
            half_w = Weights(self.root/f'part{side}'/SPEC.model/SPEC.level, definition=1)
            for name in NAMES:
                for part in (2*side, 2*side+1):
                    pages = lambda r: Load(r, name, SPEC.shape.experts, SPEC.shape)([0, 1, 2], part, 4, plain=True)
                    np.testing.assert_array_equal(pages(w), pages(half_w), err_msg=f'{name} for card {part}')

    def test_every_quarter_of_every_expert(self):
        self.join().merge()
        join = self.join()
        join.build()
        w = Weights(self.root/'merged'/'plain'/SPEC.model/SPEC.level, definition=1)
        join.quarters(w, list(range(SPEC.shape.experts)))
        join.packs(w, [0, 1, 2])

    def test_resume_after_one_layer_and_rerun(self):
        class Cut(Exception):
            pass

        class Once(tool.Join):
            def make_one(self, dest, into):
                if len(self.stems) and dest in [SPEC.expert_file(stem_of(n)) for n in NAMES][1:]:
                    raise Cut(dest)
                return super().make_one(dest, into)

        broken = Once(self.root, SPEC, self.built.pins)
        broken.merged.mkdir(parents=True, exist_ok=True)
        with self.assertRaises(Cut):
            broken.merge()
        self.assertFalse((self.root/'merged'/'plain').exists())
        part = self.root/'merged'/'.plain.partial'
        self.assertTrue((part/SPEC.expert_file(stem_of(NAMES[0]))).is_file())

        clean = tempfile.TemporaryDirectory()
        self.addCleanup(clean.cleanup)
        other = Builder(Path(clean.name)).write()
        tool.Join(Path(clean.name), SPEC, other.pins).merge()
        mine = {str(p.relative_to(part)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(part.rglob('*')) if p.is_file() and not p.name.endswith('.part')}
        theirs = {k: v for k, v in other.published().items() if k in mine}
        self.assertEqual(mine, theirs)

        self.join().merge()
        first = self.built.published()
        self.join().merge()                       # an existing published set is checked, not written into
        self.assertEqual(first, self.built.published())
        self.join().verify()

    def test_partial_tree_of_somebody_else(self):
        (self.root/'merged'/'.plain.partial'/SPEC.model/SPEC.level).mkdir(parents=True)
        (self.root/'merged'/'.plain.partial'/SPEC.model/SPEC.level/'block-00.bin').write_bytes(b'not this')
        with self.assertRaises(tool.Bad):
            self.join().merge()
        self.assertFalse((self.root/'merged'/'plain').exists())

    # What is refused ---------------------------------------------------------------------------------------------------
    def refuse(self, alter=None, then=None, pins=True):
        where = tempfile.TemporaryDirectory()
        self.addCleanup(where.cleanup)
        root = Path(where.name)
        built = Builder(root).write(alter)
        if then:
            then(built)
        with self.assertRaises((tool.Bad, ValueError)) as caught:
            tool.Join(root, SPEC, built.pins if pins else None).merge()
        self.assertFalse((root/'merged'/'plain').exists())
        return caught.exception

    def test_the_command_line_exits_nonzero_on_a_workspace_that_is_not_there(self):
        self.assertEqual(tool.main(['inspect', '--root', str(self.root/'nothing')]), 1)

    def test_the_two_halves_back_to_front(self):
        def alter(side, w):
            w.index['about']['share'] = [1-side, 2]
        self.assertIn('about.share', str(self.refuse(alter)))

    def test_no_draft_layer(self):
        def alter(side, w):
            for matrix in ('up', 'down'):
                del w.index['tensors'][f'{NAMES[-1]}.{matrix}']
        self.assertIn('draft.layers.0.mlp', str(self.refuse(alter)))

    def test_another_format(self):
        def alter(side, w):
            w.index['tensors']['layers.0.mlp.up']['format'] = 'bfp8'
        self.assertIn('mxfp4', str(self.refuse(alter)))

    def test_another_file_for_one_layer(self):
        def alter(side, w):
            for matrix in ('up', 'down'):
                w.index['tensors'][f'{NAMES[1]}.{matrix}']['file'] = 'block-01-experts'
        self.refuse(alter)

    def test_an_offset_past_the_end(self):
        def alter(side, w):
            w.index['tensors']['vision']['offset'] += 1 << 30
        self.assertIn('too short', str(self.refuse(alter)))

    def test_a_matrix_in_another_one(self):
        def alter(side, w):
            w.index['tensors']['layers.0.mixer.q']['offset'] = 0
        self.assertIn('another matrix', str(self.refuse(alter)))

    def test_a_truncated_file(self):
        self.refuse(then=lambda built: built.lop(0, f'{SPEC.model}/{SPEC.level}/{stem_of(NAMES[0])}.bin', 1 << 20))

    def test_one_byte_changed_and_nothing_else(self):
        self.refuse(then=lambda built: built.corrupt(0, f'{SPEC.model}/{SPEC.level}/{stem_of(NAMES[0])}.bin', 4099))

    def test_a_part_of_a_split_file(self):
        """The list hashes each part where it stands, and one part of a big file goes wrong."""
        self.assertTrue(verified(self.root/f'part0'/'tiny-5/standard/vision.bin',
                                 next(e for e in json.loads((self.root/'meta'/'files.json').read_text())['files']
                                      if e['at'].endswith('vision.bin'))))
        self.refuse(then=lambda built: built.corrupt(0, 'tiny-5/standard/vision.bin', (64*256*2)//2 + 3))

    def test_common_files_that_differ(self):
        self.refuse(then=lambda built: built.corrupt(1, 'tiny-5/standard/block-00.bin', 0))

    def test_metadata_of_another_release(self):
        self.assertIn('metadata', str(self.refuse(then=lambda built: built.root.joinpath('meta/index0.json').write_bytes(b'{"about": {}}'))))

    def test_index_that_is_not_the_one_in_meta(self):
        def alter(side, w):
            w.index['about']['rounding'] = ['nearest', 'a second thought'][side]
        self.assertIn('made the same way', str(self.refuse(alter)))


class Production(unittest.TestCase):
    """The wrapper that lets only the real shapes through, and arithmetic above 4 GiB: no files of that size are made."""

    def test_the_shapes_this_join_is_written_for(self):
        spec, found = tool.spec()
        self.assertEqual(len(found), 37)
        self.assertEqual(found[-1][0], 'draft.layers.0.mlp')
        self.assertEqual((spec.shape.experts, spec.shape.io, spec.shape.inner, spec.shape.columns), (512, 1536, 7168, 2))
        self.assertEqual(spec.half('up'), (786432, 3584))
        self.assertEqual(spec.whole('up'), (786432, 7168))
        self.assertEqual(spec.half('down'), (1835008, 1536))
        self.assertEqual(spec.whole('down'), (3670016, 1536))
        self.assertEqual((spec.bytes_of('up'), spec.bytes_of('down')), (1_585_446_912, 1_585_446_912))
        self.assertEqual(spec.bytes_of('up', True), 3_170_893_824)
        self.assertEqual(spec.bytes_of('up', True) + spec.bytes_of('down', True), 6_341_787_648)
        self.assertEqual(len(spec.names), 37)

    def test_offsets_above_four_gigabytes(self):
        """Views and sizes of a real joined file: 6.3 GB, so every offset is a Python integer and every numpy index is 64 bit."""
        spec, _ = tool.spec()
        half, joined = spec.bytes_of('up')*2, spec.bytes_of('up', True)*2
        with tempfile.TemporaryDirectory() as where:
            one, two, out = (Path(where)/n for n in ('a.bin', 'b.bin', 'c.bin'))
            for path, size in ((one, half), (two, half), (out, joined)):
                with path.open('wb') as f:
                    f.truncate(size)
            a, b = (np.memmap(p, np.uint8, 'r') for p in (one, two))
            handle = out.open('r+b')
            c = np.memmap(handle, np.uint8, 'r+')
            e, rows, cols, (jrows, jcols) = spec.tiles('up')
            _, drows, dcols, (jdrows, jdcols) = spec.tiles('down')
            views = [x[:spec.bytes_of('up')].reshape(e, rows, cols, BYTES) for x in (a, b)]
            down = [x[spec.bytes_of('up'):].reshape(e, drows, dcols, BYTES) for x in (a, b)]
            cu, cd = c[:2*spec.bytes_of('up')].reshape(e, jrows, jcols, BYTES), c[2*spec.bytes_of('up'):].reshape(e, jdrows, jdcols, BYTES)
            self.assertEqual((cu.shape, cd.shape), ((512, 48, 224, 576), (512, 224, 48, 576)))
            self.assertEqual((down[0].shape, down[1].shape), ((512, 112, 48, 576), (512, 112, 48, 576)))
            self.assertEqual(c[6_341_787_647:].shape, (1,))                  # the last byte of the file is in the view
            cu[511, 47, 223] = np.arange(576, dtype=np.uint8)               # the last tile of the last expert
            cd[511, 223, 47] = np.arange(576, dtype=np.uint8) + 1
            c.flush()
            del a, b, c
            handle.close()
            self.assertEqual(out.stat().st_size, 6_341_787_648)
            with out.open('rb') as f:
                f.seek(spec.bytes_of('up', True) - 576)                     # the last tile of `up`
                self.assertEqual(f.read(4), b'\x00\x01\x02\x03')
                f.seek(out.stat().st_size - 576)                            # and the last of `down`
                self.assertEqual(f.read(4), b'\x01\x02\x03\x04')


if __name__ == '__main__':
    unittest.main()
