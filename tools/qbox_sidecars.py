"""The four-reader live.npz and often.npz of the joined set, published beside it without touching a byte of it.

    python3 -B -m tools.qbox_sidecars --root DIR --variant live4
    python3 -B -m tools.qbox_sidecars --root DIR --variant often4

DIR/merged/plain is the set that tools/qbox_flash.py made, and DIR/part0 still holds the release's own live.npz and
often.npz, which are for hosts of two cards each. Four cards of one host divide an expert between four readers, so those
maps say nothing to this machine: sizes.of(parts) of rapidtt/nn/tiers.py is None for a map of two shares.

What comes out is DIR/merged/live4 or DIR/merged/often4: the very files of DIR/merged/plain as hard links, since their
weights are the same bytes, and new .npz maps written here. A hard link is never opened for writing. `plain` stays the
byte-exact reference and the way back.

The release's map says which inner values of an expert of one half do something and where they stand in that half's
units. Each half is cut in two, a quarter of the inner values apiece, which gives each of the four readers its own local
numbers. Every reader of an expert gets the same number of units: enough for the largest of the four sets, at least
live.LEAST, at most all of a quarter. Where they fit as they stand the expert is full and nothing is stored for him;
where they do not, tools/convert/live.py orders his rows so that values sharing an exponent go together, and `down` is
rounded again with them: fewer_units() of rapidtt/nn/moe.py says what that costs.

For often4 the marks of the release come across the same way. They are a priority, not a count: the release keeps no
activation counts, so which rows of `down` come first in a unit is what the two-reader map said was worth keeping.
"""
import argparse
import dataclasses
import fcntl
import os
from pathlib import Path
import sys

import numpy as np

from rapidtt.nn import moe
from rapidtt.nn.moe import TILE, fewer_units
from rapidtt.nn.weights import TILE_BYTES, Live, Weights
from tools import qbox_flash as flash
from tools.qbox_flash import Bad
from tools.convert import often as often_tool
from tools.convert.live import LEAST, order

VARIANTS = ('live4', 'often4')


def quarters_of(halves, quarter, columns):
    """The live inner values of each of the four readers, in the order they stand there, and the units that they need.
    halves: the two arrays of one expert from the two-reader map, 0xffff where there is nothing to keep."""
    out = []
    for at, half in enumerate(halves):
        got = np.asarray(half, np.uint16)
        got = got[got != 0xFFFF]
        if np.unique(got).size != got.size:
            raise Bad('names a live inner value twice in a half', tensor=f'half {at}', expected=int(got.size),
                      actual=int(np.unique(got).size))
        if len(got) and got.max() >= quarter*2:
            raise Bad('has a live inner value outside the half it is in', tensor=f'half {at}', expected=f'[0,{quarter*2})',
                      actual=int(got.max()))
        out += [got[got < quarter], got[got >= quarter] - quarter]
    units = min(quarter//TILE//columns, max(LEAST, -(-max(len(s) for s in out)//(columns*TILE))))
    return out, int(units)


class Sidecars:
    """The joined set, the maps the release came with, and what four readers need of them."""

    def __init__(self, root, spec, say=flash.say):
        self.root, self.spec, self.say = Path(root), spec, say
        self.merged = self.root/'merged'
        self.plain = self.merged/'plain'
        self.level = self.plain/spec.model/spec.level
        self.old = self.root/'part0'/spec.model/spec.level
        self.readers = spec.cards
        self.quarter = spec.shape.inner//spec.shares//2            # inner values of one reader of four
        self.rows = self.quarter//TILE                            # tile rows of a quarter of `down`
        self.whole = self.quarter//TILE//spec.shape.columns        # units of a quarter

    def need(self, ok, what, **why):
        if not ok:
            raise Bad(what, **why)

    def open(self):
        """Both sets, and what the maps that came with the release have to be."""
        self.need(self.plain.is_dir(), 'is not there: run tools/qbox_flash.py merge first', path=self.plain)
        full, old = Weights(self.level, definition=1), Weights(self.old, definition=1)
        self.need(full.live is None and full.often is None, 'has maps of its own already', path=self.level)
        self.need('share' not in full.about, 'is not a joined set', path=self.level/'index.json')
        self.need(old.live is not None, 'has no live.npz', path=self.old)
        self.need(old.live.shares == self.spec.shares, 'live.npz is not of the halves', path=self.old/'live.npz',
                  expected=self.spec.shares, actual=old.live.shares)
        was = self.spec.shape.inner//self.spec.shares//TILE//self.spec.shape.columns
        self.need(int(old.live.file['whole']) == was, 'live.npz counts units otherwise', path=self.old/'live.npz',
                  expected=was, actual=int(old.live.file['whole']))
        self.need(old.live.units(self.spec.names[0]).shape == (self.spec.shape.experts,), 'live.npz is not of these experts',
                  path=self.old/'live.npz', expected=self.spec.shape.experts, actual=old.live.units(self.spec.names[0]).shape)
        self.need(set(full.tensors) == set(old.tensors), 'plain is not of the same matrices as the halves',
                  path=self.level/'index.json')
        for name in self.spec.names:
            for matrix in ('up', 'down'):
                key = f'{name}.{matrix}'
                self.need(list(full.tensors[key]['shape']) == list(self.spec.whole(matrix))
                          and list(old.tensors[key]['shape']) == list(self.spec.half(matrix))
                          and full.tensors[key]['format'] == old.tensors[key]['format'],
                          'is not the matrix that the halves have joined', tensor=key,
                          expected=f'{self.spec.half(matrix)} joined into {self.spec.whole(matrix)}',
                          actual=f"{old.tensors[key]['shape']} into {full.tensors[key]['shape']}")
        return full, old

    # live.npz ----------------------------------------------------------------------------------------------------------
    def live4(self, full, old):
        """Of every expert, how many units each of the four readers has and which of his inner values stands where."""
        spec, columns = self.spec, self.spec.shape.columns
        out = dict(shares=np.array(self.readers), whole=np.array(self.whole))
        some = total = 0
        for name in spec.names:
            halves = [old.live.slots(name, h) for h in range(spec.shares)]
            units = np.full(spec.shape.experts, self.whole, np.uint8)
            slots = [[] for _ in range(self.readers)]
            down = full.tiles(f'{name}.down').reshape(spec.shape.experts, -1, spec.shape.io//TILE, TILE_BYTES['mxfp4'])
            for e in range(spec.shape.experts):
                self.need((e in halves[0]) == (e in halves[1]), 'one half has no map for this expert', tensor=name, expert=e)
                if e not in halves[0]:
                    continue                                    # all of his inner values do something
                sets, each = quarters_of([halves[h][e] for h in range(spec.shares)], self.quarter, columns)
                units[e] = each
                some += each < self.whole
                if each == self.whole:
                    continue                                    # they fit in a quarter as they stand
                for q in range(self.readers):
                    tiles = np.ascontiguousarray(down[e, self.rows*q:self.rows*(q+1)])
                    mine, error = order(tiles, each, columns)
                    real = mine[mine != 0xFFFF]
                    self.need(np.isfinite(error), 'has no order for these rows', tensor=name, expert=e, actual=error)
                    self.need(len(mine) == columns*TILE*each, 'of rows is not of that many units', tensor=name, expert=e,
                              expected=columns*TILE*each, actual=len(mine))
                    self.need(np.unique(real).size == real.size, 'names an inner value twice', tensor=name, expert=e)
                    self.need(set(real.tolist()) == set(int(x) for x in sets[q]), 'does not keep a reader\'s inner values',
                              tensor=name, expert=e, expected=sorted(int(x) for x in sets[q])[:6], actual=sorted(int(x) for x in real)[:6])
                    slots[q].append(mine.astype('<u2'))
            out[f'{name}.units'] = units
            for q in range(self.readers):
                out[f'{name}.slots.{q}'] = np.concatenate(slots[q]).astype('<u2') if slots[q] else np.empty(0, '<u2')
            total += int(units.sum())
            full.forget(f'{name}.down')
            self.say(f'{name}: {np.mean(units)/self.whole:.3f} of the units left, {int((units < self.whole).sum())} experts '
                     f'with fewer, {int(units.min())} to {int(units.max())} of {self.whole}')
        self.say(f'{some} experts of {len(spec.names)*spec.shape.experts} have fewer than {self.whole} units, '
                 f'{total} units all told, {total*2*self.spec.shape.io*self.quarter:,} bytes of them across '
                 f'{self.readers} readers')
        return out

    def samples(self, full, live, which=2):
        """What a card would pack for a few experts of every layer, and what the new order costs in `down`."""
        shape = dataclasses.replace(self.spec.shape, inner=self.quarter)
        moved = worst = seen = 0.
        for name in self.spec.names:
            up = full.tiles(f'{name}.up').reshape(self.spec.shape.experts, self.spec.shape.io//TILE, -1, TILE_BYTES['mxfp4'])
            down = full.tiles(f'{name}.down').reshape(self.spec.shape.experts, -1, self.spec.shape.io//TILE, TILE_BYTES['mxfp4'])
            for q in range(self.readers):
                for e, slots in list(live.slots(name, q).items())[:int(which)]:
                    rounded = np.zeros(2)
                    fewer_units(np.ascontiguousarray(up[e][:, self.rows*q:self.rows*(q+1)]),
                                np.ascontiguousarray(down[e, self.rows*q:self.rows*(q+1)]), shape, slots, rounded)
                    moved += rounded[0]
                    worst = max(worst, rounded[1])
                    seen += 1
            full.forget(f'{name}.up')
        self.say(f'{int(seen)} experts of the new maps packed: {moved/max(seen, 1):.4f} of the values of `down` are not what '
                 f'they were, and the worst error is {worst:.1e} of the sum of their squares')

    # often.npz ---------------------------------------------------------------------------------------------------------
    def often4(self, full, old, live):
        """The release's marks, moved to the places that the four readers will use. A priority, not a count."""
        spec = self.spec

        def count(name):
            """[experts, inner] of which rows of `down` are wanted, in the order a reader of four will have them."""
            out = np.zeros((spec.shape.experts, spec.shape.inner), np.int32)
            for h in range(spec.shares):
                marks, halves = old.often.marks(name, h), old.live.slots(name, h)
                for e in range(spec.shape.experts):
                    bits = np.unpackbits(np.asarray(marks[e]), axis=-1, bitorder='little').ravel()
                    where = np.asarray(halves[e], np.int64) if e in halves else np.arange(self.quarter*2)
                    self.need(len(bits) >= len(where), 'has fewer marks than slots', tensor=name, expert=e,
                              expected=len(where), actual=len(bits))
                    keep = where != 0xFFFF                        # the room that nothing stands in
                    out[e, h*self.quarter*2 + where[keep]] = bits[:len(where)][keep]
            return out

        shape4 = dataclasses.replace(spec.shape, inner=self.quarter)
        return often_tool.make(count, list(spec.names), shape4, self.readers, live=live, up='mxfp4')

    # Publishing --------------------------------------------------------------------------------------------------------
    def check(self, tree, variant):
        """Reopen what is staged the way RapidTT will read it."""
        plain = Weights(self.level, definition=1)
        w = Weights(tree/self.spec.model/self.spec.level, definition=1)
        self.need(w.tensors == plain.tensors and w.about == plain.about, 'the weights are not those of plain', path=tree)
        self.need(w.live is not None and w.live.shares == self.readers, 'live.npz is not for four readers', path=tree,
                  expected=self.readers, actual=None if w.live is None else w.live.shares)
        self.need(int(w.live.file['whole']) == self.whole, 'live.npz counts units otherwise', path=tree, expected=self.whole,
                  actual=int(w.live.file['whole']))
        for name in self.spec.names:
            units = w.live.units(name).astype(int)
            self.need(units.min() >= LEAST and units.max() <= self.whole, 'live.npz has units out of all reason',
                      tensor=name, expected=f'{LEAST} to {self.whole}', actual=f'{units.min()} to {units.max()}')
            for q in range(self.readers):
                got = w.live.slots(name, q)
                self.need(all(len(a) == self.spec.shape.columns*TILE*units[e] for e, a in got.items()),
                          'live.npz stores rows of another length', tensor=name,
                          expected=f'{self.spec.shape.columns*TILE} rows apiece')
        if variant == 'often4':
            self.need(w.often is not None and w.often.shares == self.readers, 'often.npz is not for four readers', path=tree,
                      expected=self.readers, actual=None if w.often is None else w.often.shares)
            kept = moe.kept(self.spec.shape, 'mxfp4')
            self.need(w.often.kept == kept, 'often.npz keeps another number of rows', path=tree, expected=kept, actual=w.often.kept)
            for name in self.spec.names:
                units = w.live.units(name).astype(int)
                self.need((w.often.file[f'{name}.units'] == w.live.file[f'{name}.units']).all(),
                          'often.npz and live.npz count units differently', tensor=name)
                for q in range(self.readers):
                    bits = np.asarray(w.often.file[f'{name}.often.{q}'])
                    self.need(bits.shape == (int(units.sum()), 8), 'often.npz has another number of rows', tensor=name,
                              expected=(int(units.sum()), 8), actual=bits.shape)
                    self.need((np.unpackbits(bits, axis=-1, bitorder='little').sum(1) == kept).all(), 'often.npz marks '
                              'another number of rows in a unit', tensor=name, expected=kept)
        return w

    def publish(self, variant, npz, also=()):
        staging, final = self.merged/f'.{variant}.partial', self.merged/variant
        self.need(not final.exists(), 'is published already', path=final)
        self.need(not staging.exists(), 'is there from a run that did not finish: move it away to begin again', path=staging)
        self.merged.mkdir(parents=True, exist_ok=True)
        with open(self.merged/f'{variant}.lock', 'w') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise Bad('another sidecar is at work here', path=self.merged/f'{variant}.lock')
            staging.mkdir(parents=True)
            files = [p for p in sorted(self.plain.rglob('*')) if p.is_file()]
            for source in files:
                into = staging/source.relative_to(self.plain)
                into.parent.mkdir(parents=True, exist_ok=True)
                os.link(source, into)
            self.say(f'{staging}: {len(files)} files of {self.plain}, hard links')
            for extra in also:
                self.need(extra.is_file(), 'is not there', path=extra)
                (staging/self.spec.model/self.spec.level/extra.name).write_bytes(extra.read_bytes())
                self.say(f'{extra.name}: copied from {extra}')
            for name, arrays in npz.items():
                path = staging/self.spec.model/self.spec.level/name
                np.savez(path, **arrays)
                self.say(f'{path}: {path.stat().st_size/1e6:.1f} MB')
            w = self.check(staging, variant)
            self.samples(Weights(staging/self.spec.model/self.spec.level, definition=1), w.live)
            os.rename(staging, final)
            parent = os.open(str(final.parent), os.O_RDONLY)
            os.fsync(parent)
            os.close(parent)
            self.say(f'{final}: {sum(1 for p in final.rglob("*") if p.is_file())} files')

    def main(self, variant):
        full, old = self.open()
        if variant == 'live4':
            self.publish(variant, {'live.npz': self.live4(full, old)})
            return
        four = self.merged/'live4'
        self.need(four.is_dir(), 'is not published: live4 comes first', path=four)
        self.need(old.often is not None and old.often.shares == self.spec.shares, 'often.npz is not of the halves',
                  path=self.old/'often.npz')
        live_at = four/self.spec.model/self.spec.level/'live.npz'
        self.need(live_at.is_file(), 'has no live.npz', path=four)
        stems = sorted(p.stem for p in self.level.glob('*-experts.bin'))
        self.need(len(stems) == len(self.spec.names), 'does not have a file of experts for every layer', path=four,
                  expected=len(self.spec.names), actual=len(stems))
        for rel in (self.spec.expert_file(stems[i]) for i in (0, -1)):    # live4 is of this plain tree or it says nothing
            self.need((self.plain/rel).is_file() and (four/rel).is_file() and os.path.samefile(self.plain/rel, four/rel),
                      'does not link the weights of plain', path=four/rel, expected=f'the same file as {self.plain/rel}')
        live = Live(np.load(live_at, allow_pickle=False))
        self.publish(variant, {'often.npz': self.often4(full, old, live)}, also=[live_at])


def main(args=None):
    p = argparse.ArgumentParser(prog='python -m tools.qbox_sidecars', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, required=True, metavar='DIR')
    p.add_argument('--variant', required=True, choices=VARIANTS)
    a = p.parse_args(args)
    side = Sidecars(a.root.expanduser().resolve(), flash.spec()[0])
    try:
        side.main(a.variant)
    except (Bad, ValueError) as why:
        print(f'qbox_sidecars: {why}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
