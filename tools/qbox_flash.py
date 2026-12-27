"""One ordinary set of Mistral 5 Flash `standard` out of the two halves that qbox holds, for one host with four cards.

    python3 -B -m tools.qbox_flash inspect --root DIR
    python3 -B -m tools.qbox_flash merge   --root DIR
    python3 -B -m tools.qbox_flash verify  --root DIR

DIR is the workspace: part0 and part1 are the two downloads (tools/get_weights.py --host 0 and --host 1, each of them half
of every routed expert), meta holds files.json and the two indexes as they were downloaded, and merged is what this makes.
Nothing here opens a card, a runtime or the network: it reads two trees of tiles and writes one. It joins tiles, so no
number changes. A tile is 32x32 of mxfp4, 576 bytes with the exponents of its 32 groups, and is moved as opaque bytes.

`up` is split along its columns and `down` along its rows, so the halves of one expert join at different places:
  up    [experts*width, inner/2] -> [experts*width, inner]      tile row by tile row, side 0 first
  down  [experts*inner/2, width] -> [experts*inner, width]      expert by expert, side 0 first
Put the two `down` end to end instead and each half of an expert would be paired with the whole of another one.

merge writes DIR/merged/.plain.partial, checks it as RapidTT will read it, and renames it to DIR/merged/plain. A partial
build that this program made is resumed; one it did not make is refused. An existing DIR/merged/plain is checked and never
written into. verify is the same check from a fresh process, writing nothing.

--experts N compares N experts of each layer instead of all of them. It is for getting this tool to work; a set that is
served is never built or accepted on less than the whole.
"""
import argparse
import copy
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from rapidtt.nn import moe
from rapidtt.nn.moe import Load
from rapidtt.nn.weights import ALIGN, TILE, TILE_BYTES, Weights, check_versions
from rapidtt.nets.mistral5 import Mistral5
from rapidtt.spec import CONFIG
from rapidtt.spec.model import load
from tools.get_weights import digest, select, verified

MODEL = 'mistral-5-flash'
LEVEL = 'standard'
CARDS = 4                           # of one host: two P300C boards of two chips each
SHARES = 2                          # of the downloads, each half of every routed expert
REVISION = '5941d164b2d55751022d52304750b9878eafac29'       # of the weights: about['revision']
BLOCKS = 52                         # of about['blocks']
LAYERS = 37                         # of experts, the draft's among them
DRAFT = 'draft.layers.0.mlp'        # and the last of them
FORMAT = 'mxfp4'
JOIN = 1                            # of what this program writes: in the record of a partial build
BYTES = TILE_BYTES[FORMAT]
META = ('files.json', 'index0.json', 'index1.json')
PINNED = {                          # of meta/SHA256SUMS: checked before any of it is parsed
    'files.json': '1cf2c49c935ab28464ed3f58a632a3d7540a38875cc00f1afb7a63aa054cdd77',
    'index0.json': 'c892db381fbf3d3e666eea771b391a121c5bd3e639dd10704f94561d367bdd2d',
    'index1.json': '2fa72ac88a63da30ce0e0a4e9cddbb09f69f681884245927b679ce3e2ec595e1',
}
SKIP = frozenset({f'{MODEL}/{LEVEL}/live.npz', f'{MODEL}/{LEVEL}/often.npz'})    # for hosts of two cards each, not for four
HALF = {m: dict(up=(786432, 3584), down=(1835008, 1536))[m] for m in ('up', 'down')}         # of one side, production
WHOLE = {m: dict(up=(786432, 7168), down=(3670016, 1536))[m] for m in ('up', 'down')}        # joined, production
CHUNK = 1 << 22


def say(*args, **keywords):
    print(*args, file=sys.stderr, flush=True, **keywords)


class Bad(Exception):
    """What is wrong, with the file, the tensor and the expert that it is wrong with."""

    def __init__(self, what, path=None, tensor=None, expert=None, expected=None, actual=None):
        super().__init__(what)
        self.what, self.path, self.tensor, self.expert = what, path, tensor, expert
        self.expected, self.actual = expected, actual

    def __str__(self):
        where = [str(self.path) if self.path else '', f'tensor {self.tensor}' if self.tensor else '',
                 f'expert {self.expert}' if self.expert is not None else '']
        out = f'{self.what} {" ".join(x for x in where if x)}'
        return out + (f': expected {self.expected}, got {self.actual}' if self.expected is not None or self.actual is not None else '')


@dataclasses.dataclass(frozen=True)
class Spec:
    """What a join is of. Every shape here is a whole number of tiles: 32 leaves no remainder."""
    model: str
    level: str
    cards: int
    shares: int
    names: tuple                    # of the experts of each layer, in model order
    shape: moe.Shape                # of each of them, all alike
    revision: str = REVISION
    blocks: int = BLOCKS

    def half(self, matrix):
        """[rows, columns] of one side's matrix."""
        across = self.shape.inner//self.shares
        return (self.shape.experts*self.shape.io, across) if matrix == 'up' else (self.shape.experts*across, self.shape.io)

    def whole(self, matrix):
        """[rows, columns] of the joined matrix: one axis of the half's, twice over."""
        down, across = self.half(matrix)
        return (down, 2*across) if matrix == 'up' else (2*down, across)

    def bytes_of(self, matrix, join=False):
        """Of the file of that matrix: of one side, or joined."""
        down, across = (-(-n//TILE) for n in (self.whole(matrix) if join else self.half(matrix)))
        return down*across*BYTES

    def tiles(self, matrix):
        """[experts, tile rows of one expert, tile columns of one side] of a matrix, and of the joined one."""
        down, across = (-(-n//TILE) for n in self.half(matrix))
        rows, cols = down//self.shape.experts, across
        return self.shape.experts, rows, cols, (rows if matrix == 'up' else 2*rows, 2*cols if matrix == 'up' else cols)

    @property
    def level_at(self):
        return f'{self.model}/{self.level}'

    def expert_file(self, stem):
        return f'{self.level_at}/{stem}.bin'


def plain(path, root):
    """A regular file of a tree, and no way out of it: the path."""
    path, root = Path(path), Path(root)
    if not path.is_relative_to(root):
        raise Bad('is not under the root it is read from', path=path, expected=root)
    if not path.exists():
        raise Bad('is missing', path=path)
    if path.is_symlink() or not os.path.realpath(path).startswith(os.path.realpath(root)+os.sep):
        raise Bad('is a link, not a file', path=path)
    if not path.is_file():
        raise Bad('is not a regular file', path=path)
    return path


def join_tiles(au, bu, ad, bd, cu, cd):
    """The tiles of one layer of experts: the two halves as [experts, tile rows, tile columns, bytes] of `up` and of `down`,
    and the two joined views to fill. The shape of a source says where its half ends, so this is of any size of expert.
    `up` joins along its tile columns and `down` along the tile rows of each expert."""
    if au.shape != bu.shape or ad.shape != bd.shape:
        raise Bad('the two halves are not of one size', expected=au.shape, actual=bu.shape)
    if cu.shape[:2] != au.shape[:2] or cu.shape[2] != 2*au.shape[2] or cu.shape[3] != au.shape[3]:
        raise Bad('the joined view of up is not of the two halves', expected=au.shape, actual=cu.shape)
    if cd.shape[0] != ad.shape[0] or cd.shape[1] != 2*ad.shape[1] or cd.shape[2:] != ad.shape[2:]:
        raise Bad('the joined view of down is not of the two halves', expected=ad.shape, actual=cd.shape)
    for e in range(au.shape[0]):
        cu[e, :, :au.shape[2], :] = au[e]
        cu[e, :, au.shape[2]:, :] = bu[e]
        cd[e, :ad.shape[1], :, :] = ad[e]
        cd[e, ad.shape[1]:, :, :] = bd[e]


def join_file(one, two, out, spec):
    """One layer: the file that each half has of it, and the one to make. A half holds `up` and then `down` in it, and for
    these shapes each of them is the same number of bytes, so the views of the file are at 0 and at that number."""
    up, down, per = spec.bytes_of('up'), spec.bytes_of('down'), spec.shape.experts
    if up != down:
        raise Bad('a half does not hold its two matrices one behind the other', expected=up, actual=down)
    _, rows, cols, (jrows, jcols) = spec.tiles('up')
    _, drows, dcols, (jdrows, jdcols) = spec.tiles('down')
    a, b = np.memmap(one, np.uint8, 'r'), np.memmap(two, np.uint8, 'r')
    handle = open(out, 'w+b')
    handle.truncate(2*(up+down))
    c = np.memmap(handle, np.uint8, 'r+')
    try:
        join_tiles(a[:up].reshape(per, rows, cols, BYTES), b[:up].reshape(per, rows, cols, BYTES),
                   a[up:].reshape(per, drows, dcols, BYTES), b[up:].reshape(per, drows, dcols, BYTES),
                   c[:2*up].reshape(per, jrows, jcols, BYTES), c[2*up:].reshape(per, jdrows, jdcols, BYTES))
        c.flush()
    finally:
        del a, b, c
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
    if Path(out).stat().st_size != 2*(up+down):
        raise Bad('is not as long as it should be', path=out, expected=2*(up+down), actual=Path(out).stat().st_size)


def layers():
    """The experts of the model this join is written for, in model order: [(name, moe.Shape)]. block=3 includes the draft."""
    return tuple(Mistral5.of(load(CONFIG/f'models/{MODEL}.json'), block=3).experts())


def spec():
    """The real thing, against the shapes this tool was written for. Nothing else is joined here."""
    found = layers()
    if len(found) != LAYERS or found[-1][0] != DRAFT:
        raise Bad(f'{MODEL} has {LAYERS} layers of experts', expected=f'{LAYERS}, the last {DRAFT}',
                  actual=f'{len(found)}, the last {found[-1][0]}')
    shape = found[0][1]
    if any(s != shape for _, s in found):
        raise Bad('the layers of experts are not all of one shape')
    if (shape.experts, shape.io, shape.inner, shape.columns) != (512, 1536, 7168, 2):
        raise Bad('the experts are not of the size this join is written for', expected=(512, 1536, 7168, 2),
                  actual=(shape.experts, shape.io, shape.inner, shape.columns))
    out = Spec(MODEL, LEVEL, CARDS, SHARES, tuple(name for name, _ in found), shape)
    for matrix in ('up', 'down'):
        if (out.half(matrix), out.whole(matrix)) != (HALF[matrix], WHOLE[matrix]):
            raise Bad(f'half of {matrix}', expected=(HALF[matrix], WHOLE[matrix]), actual=(out.half(matrix), out.whole(matrix)))
        if (out.bytes_of(matrix), out.bytes_of(matrix, True)) != (1_585_446_912, 3_170_893_824):
            raise Bad(f'{matrix} of a file', expected=(1_585_446_912, 3_170_893_824),
                      actual=(out.bytes_of(matrix), out.bytes_of(matrix, True)))
    return out, found


class Join:
    """Two halves and their lists, and the one set that comes out of them."""

    def __init__(self, root, spec, pinned=None, say=say):
        self.root, self.spec, self.pinned, self.say = Path(root), spec, pinned, say
        self.meta_dir = self.root/'meta'
        self.halves = [self.root/f'part{i}' for i in range(spec.shares)]
        self.folder = [half/spec.model/spec.level for half in self.halves]
        self.merged, self.published = self.root/'merged', self.root/'merged'/'plain'
        self.staging, self.record, self.lock = self.merged/'.plain.partial', self.merged/f'.plain.join{JOIN}.json', self.merged/'plain.lock'
        self.stems, self.common, self.out = {}, [], None

    def need(self, ok, what, **why):
        if not ok:
            raise Bad(what, **why)

    # What the workspace says -------------------------------------------------------------------------------------------
    def read_meta(self):
        """The three metadata files, against the hashes this program was written for."""
        out = {}
        for name in META:
            path = plain(self.meta_dir/name, self.root)
            data = path.read_bytes()
            got = hashlib.sha256(data).hexdigest()
            if self.pinned:
                self.need(got == self.pinned[name], 'is not the metadata that this join was written for', path=path,
                          expected=self.pinned[name], actual=got)
            out[name] = json.loads(data)
        return out

    def build(self):
        """What each half is asked for, what each layer's two matrices are, and the index of the set that comes out."""
        found = self.read_meta()
        self.manifest, self.index = found[META[0]], [found[name] for name in META[1:]]
        self.sel = [select(self.manifest, self.spec.level, self.spec.cards, i, False) for i in range(self.spec.shares)]
        self.need(set(self.sel[0]) == set(self.sel[1]), 'the two halves are asked for different files',
                  expected=sorted(set(self.sel[0]) ^ set(self.sel[1]))[:4])

        for i, index in enumerate(self.index):
            path = self.meta_dir/META[1+i]
            check_versions(path, index, 1)
            about = index['about']
            self.need(list(about.get('share', [])) == [i, self.spec.shares], 'about.share', path=path,
                      expected=[i, self.spec.shares], actual=about.get('share'))
            self.need(about.get('revision') == self.spec.revision, 'about is not of these weights', path=path,
                      expected=self.spec.revision, actual=about.get('revision'))
            self.need(len(about.get('blocks', ())) == self.spec.blocks, 'about.blocks', path=path,
                      expected=self.spec.blocks, actual=len(about.get('blocks', ())))
            if i:
                rest = lambda a: {k: v for k, v in a.items() if k != 'share'}
                self.need(rest(about) == rest(self.index[0]['about']), 'the halves were not made the same way', path=path,
                          expected=rest(self.index[0]['about']), actual=rest(about))
        self.need(self.index[0]['tensors'] == self.index[1]['tensors'], 'the two indexes name other matrices',
                  expected=len(self.index[0]['tensors']), actual=len(self.index[1]['tensors']))
        self.tensors = self.index[0]['tensors']

        for name in self.spec.names:
            at = {m: self.tensors.get(f'{name}.{m}') for m in ('up', 'down')}
            self.need(all(at.values()), 'is not in the index', tensor=name)
            for m, t in at.items():
                self.need(tuple(t['shape']) == self.spec.half(m), 'is not half of what it should be', tensor=f'{name}.{m}',
                          expected=self.spec.half(m), actual=tuple(t['shape']))
                self.need(t['format'] == FORMAT, 'is not mxfp4', tensor=f'{name}.{m}', expected=FORMAT, actual=t['format'])
                self.need(t['offset'] == (0 if m == 'up' else self.spec.bytes_of('up')), 'is not behind the other one',
                          tensor=f'{name}.{m}', expected=(0 if m == 'up' else self.spec.bytes_of('up')), actual=t['offset'])
            self.need(at['up']['file'] == at['down']['file'], 'are not in one file', tensor=name,
                      expected=at['up']['file'], actual=at['down']['file'])
            stem = at['up']['file']
            self.need(stem not in self.stems.values(), 'shares a file with another layer', tensor=name, expected=stem)
            self.stems[name] = stem
            for i in range(self.spec.shares):
                self.need(self.spec.expert_file(stem) in self.sel[i], 'has no file in the list of a half', tensor=name, expected=stem)
        self.need(len(self.stems) == len(self.spec.names), 'layers share the file of their experts',
                  expected=len(self.spec.names), actual=len(self.stems))
        for file in {t['file'] for t in self.tensors.values()}:
            for i in range(self.spec.shares):
                self.need(self.spec.expert_file(file) in self.sel[i], 'has no file in the list of a half', expected=file)

        self.out = copy.deepcopy(self.index[0])
        del self.out['about']['share']
        for name in self.spec.names:
            for m in ('up', 'down'):
                t = self.out['tensors'][f'{name}.{m}']
                t['shape'][1 if m == 'up' else 0] *= 2
                if m == 'down':
                    t['offset'] *= 2

        same = sorted(d for d in self.sel[0] if self.sel[0][d]['sha256'] == self.sel[1][d]['sha256'])
        apart = sorted(d for d in self.sel[0] if d not in same)
        self.need(all(d not in SKIP or d in same for d in self.sel[0]), 'the halves are not of one mind about live.npz or often.npz',
                  expected=sorted(SKIP), actual=apart[:4])
        want = sorted([f'{self.spec.level_at}/index.json', *(self.spec.expert_file(s) for s in self.stems.values())])
        self.need(apart == want, 'other files differ between the halves than the index and the experts', expected=want, actual=apart)
        self.common = [d for d in same if d not in SKIP]
        self.bins = [self.spec.expert_file(s) for s in self.stems.values()]
        self.written = sorted([*self.common, *self.bins, f'{self.spec.level_at}/index.json'])

    def files_of(self, index, folder, root, sizes=None):
        """Every matrix of a set: whole tiles, at an aligned offset of a file of that name, none in another's way, and the
        file long enough for the last of them."""
        by = {}
        for name, t in index['tensors'].items():
            down, across = (-(-n//TILE) for n in t['shape'])
            size = down*across*TILE_BYTES[t['format']]
            self.need(t['offset'] % ALIGN == 0, 'is not on an aligned offset', tensor=name, expected=ALIGN, actual=t['offset'])
            self.need(t['file'] and Path(t['file']).name == t['file'], 'is not named for a file', tensor=name, expected=t['file'])
            by.setdefault(t['file'], []).append((t['offset'], t['offset']+size, name))
        for file, spans in by.items():
            path = plain(folder/f'{file}.bin', root)
            spans.sort()
            for (_, end, name), (next_start, _, _) in zip(spans, spans[1:]):
                self.need(end <= next_start, 'is in another matrix', tensor=name, expected=f'before {next_start}', actual=end)
            have = path.stat().st_size
            self.need(have >= spans[-1][1], 'is too short for its matrices', path=path, expected=spans[-1][1], actual=have)
            if sizes is not None:
                self.need(have == sizes[file], 'is not as long as the list says', path=path, expected=sizes[file], actual=have)

    def check_inputs(self):
        """That both halves are what the list says, the parts of a split file at their own offsets. A half that is not is
        never copied."""
        for i in range(self.spec.shares):
            sizes = {Path(d).stem: e['size'] for d, e in self.sel[i].items() if d.endswith('.bin')}
            self.files_of(self.index[i], self.folder[i], self.halves[i], sizes)
            for dest, entry in sorted(self.sel[i].items()):
                path = plain(self.halves[i]/dest, self.root)
                if not verified(path, entry):
                    have = digest(path).hexdigest() if path.stat().st_size == entry['size'] else f'{path.stat().st_size} bytes'
                    raise Bad('is not what the list says', path=path, expected=entry['sha256'], actual=have)
                if dest == f'{self.spec.model}/{self.spec.level}/index.json':
                    meta = (self.meta_dir/META[1+i]).read_bytes()
                    self.need(path.read_bytes() == meta, 'is not the index that meta holds', path=path,
                              expected=f'{len(meta)} bytes as {META[1+i]}', actual=f'{path.stat().st_size} bytes of another index')

    def inputs_key(self):
        """What a resumed build has to be of: the metadata, and every file of both halves."""
        out = dict(self.pinned) if self.pinned else {}
        for i in range(self.spec.shares):
            out.update({f'part{i}/{dest}': entry['sha256'] for dest, entry in self.sel[i].items()})
        return out

    # What is written ---------------------------------------------------------------------------------------------------
    def resume(self):
        """What an earlier run of this program wrote and nothing has touched since."""
        if not self.staging.exists() and not self.record.exists():
            return {}
        self.need(self.record.exists(), 'is a partial tree that this program did not make', path=self.staging)
        got = json.loads(self.record.read_text())
        self.need(got.get('join') == JOIN and got.get('inputs') == self.inputs_key(),
                  'is the partial build of other inputs', path=self.record, expected=self.inputs_key(), actual=got.get('inputs'))
        done = got['done']
        self.need(all(dest in self.written for dest in done), 'a file of this build is not of this join',
                  expected=len(self.written), actual=sorted(set(done) - set(self.written))[:4])
        return done

    def note(self, dest, size, sha, done):
        """One more file of the build is right: say so, where it is not part of the set."""
        done[dest] = dict(size=size, sha256=sha)
        temp = self.record.with_name(self.record.name+'.tmp')
        temp.write_text(json.dumps(dict(join=JOIN, inputs=self.inputs_key(), done=done), indent=1))
        os.replace(temp, self.record)

    def matches(self, dest, was):
        path = self.staging/dest
        return (not path.is_symlink()) and path.is_file() and path.stat().st_size == was['size'] and digest(path).hexdigest() == was['sha256']

    def copy_one(self, src, into):
        """A file that both halves have the same of: its bytes, once."""
        temp = into.with_name(into.name+'.part')
        sha = hashlib.sha256()
        with plain(src, self.halves[0]).open('rb') as f, open(temp, 'wb') as out:
            while block := f.read(CHUNK):
                out.write(block)
                sha.update(block)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, into)
        return into.stat().st_size, sha.hexdigest()

    def make_one(self, dest, into):
        """One file of the set: under another name until it is right, then in place."""
        started, temp = time.time(), into.with_name(into.name+'.part')
        stem = Path(dest).stem
        name = next((n for n, s in self.stems.items() if s == stem), None)
        if name:
            join_file(self.halves[0]/dest, self.halves[1]/dest, temp, self.spec)
        elif dest == f'{self.spec.level_at}/index.json':
            temp.write_bytes(json.dumps(self.out).encode())
        else:
            size, sha = self.copy_one(self.halves[0]/dest, into)
            self.say(f'{dest}: {size/1e9:.1f} GB copied in {time.time()-started:.0f} s, sha256 {sha[:16]}')
            return size, sha
        size, sha = temp.stat().st_size, digest(temp).hexdigest()
        os.replace(temp, into)
        what = 'joined' if name else f'{len(self.out["tensors"])} tensors'
        self.say(f'{dest}: {size/1e9:.1f} GB {what} in {time.time()-started:.0f} s, sha256 {sha[:16]}')
        return size, sha

    def merge(self, experts=None):
        if self.published.exists():
            self.say(f'{self.published}: already there, checking it')
            self.verify(experts)
            return
        self.merged.mkdir(parents=True, exist_ok=True)
        with open(self.lock, 'w') as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise Bad('another join is at work here', path=self.lock)
            self.build()
            self.check_inputs()
            done = self.resume()
            self.staging.mkdir(parents=True, exist_ok=True)
            for dest in [*self.common, *self.bins, f'{self.spec.level_at}/index.json']:
                into = self.staging/dest
                into.parent.mkdir(parents=True, exist_ok=True)
                if dest in done and self.matches(dest, done[dest]):
                    self.say(f'{dest}: as it was')
                    continue
                done.pop(dest, None)
                self.note(dest, *self.make_one(dest, into), done=done)
            self.check_tree(self.staging, experts)
            if self.published.exists():
                raise Bad('appeared while this join was at work', path=self.published)
            os.rename(self.staging, self.published)
            parent = os.open(str(self.published.parent), os.O_RDONLY)
            os.fsync(parent)
            os.close(parent)
            self.say(f'{self.published}: {len(self.written)} files')

    # What has to be true -----------------------------------------------------------------------------------------------
    def check_tree(self, tree, experts=None):
        """The set as RapidTT reads it: its index, its files, and both halves' bytes inside it."""
        self.need(tree.is_dir(), 'is not there', path=tree)
        folder = tree/self.spec.model/self.spec.level
        try:
            w = Weights(folder, definition=1)
            inner = [w.inner(part, self.spec.cards) for part in range(self.spec.cards)]
        except ValueError as why:
            raise Bad(str(why), path=folder/'index.json')
        self.need(inner == [(part, self.spec.cards) for part in range(self.spec.cards)], 'card is not given its own quarter of the experts',
                  path=folder/'index.json', expected=[(part, self.spec.cards) for part in range(self.spec.cards)], actual=inner)
        self.need('share' not in w.about, 'still says which half it was made of', path=folder/'index.json', actual=w.about.get('share'))
        self.need(w.about == self.out['about'], 'about is not that of the halves without their share', path=folder/'index.json')
        self.need(w.tensors == self.out['tensors'], 'is not the index that the two halves say', path=folder/'index.json')
        self.need(len(w.tensors) == len(self.tensors), 'is not the same number of matrices', path=folder/'index.json',
                  expected=len(self.tensors), actual=len(w.tensors))
        self.files_of(self.out, folder, tree)

        there = sorted(str(p.relative_to(tree)) for p in tree.rglob('*') if p.is_file())
        self.need(there == self.written, 'the files are not what was asked for', path=tree, expected=len(self.written),
                  actual=f'{len(there)}, with {sorted(set(there) ^ set(self.written))[:4]}')
        for dest in self.common:
            path = plain(tree/dest, tree)
            self.need(verified(path, self.sel[0][dest]), 'copy is not what the list says', path=path,
                      expected=self.sel[0][dest]['sha256'], actual=digest(path).hexdigest())

        count = self.spec.shape.experts
        which = list(range(count)) if not experts else [e*count//experts for e in range(experts)]
        self.quarters(w, which)
        self.packs(w, [0, 3*count//100, count-1][:len(which)])

    def quarters(self, w, which):
        """Every quarter of every expert, read back through the index of the set it came from and of the set that was made:
        of the bytes that RapidTT would put on a card, not of the files as they went in."""
        rows, cols = self.spec.shape.io//TILE, self.spec.shape.inner//self.spec.shares//TILE
        readers = [Weights(self.folder[i], definition=1) for i in range(self.spec.shares)] + [w]
        for name in self.spec.names:
            for matrix, at in ((f'{name}.up', (rows, cols)), (f'{name}.down', (cols, rows))):
                length, across = at
                a, b, c = (reader.tiles(matrix) for reader in readers)
                for e in which:
                    for i, side in enumerate((a, b)):
                        if matrix.endswith('up'):
                            here, there = slice(e*length, (e+1)*length), slice(i*across, (i+1)*across)
                            mine, his = side[here], c[here][:, there]
                        else:
                            mine, his = side[e*length:(e+1)*length], c[(2*e+i)*length:(2*e+i+1)*length]
                        self.need(np.array_equal(mine, his), 'quarter is not what that half has', tensor=matrix, expert=e,
                                  expected=f'{mine.shape} of side {i}', actual=f'{his.shape}')
            for reader in readers:
                reader.forget(f'{name}.up')            # both matrices of a layer are in one file

    def packs(self, w, which):
        """What the loader would pack for each card out of the joined set, as against out of the half it came from."""
        sides = [Weights(self.folder[i], definition=1) for i in range(self.spec.shares)]
        for name in self.spec.names:
            for part in range(self.spec.cards):
                def pages(reader):
                    return Load(reader, name, self.spec.shape.experts, self.spec.shape)(list(which), part, self.spec.cards, plain=True)
                self.need(np.array_equal(pages(w), pages(sides[part//self.spec.shares])),
                          'a card would not be given what its half had', tensor=name, expected=part, actual=None)
            for reader in (*sides, w):
                reader.forget(f'{name}.up')

    def verify(self, experts=None):
        self.build()
        self.check_inputs()
        self.check_tree(self.published, experts)
        self.say(f'{self.published}: {len(self.written)} files and {len(self.tensors)} matrices, with '
                 f'{"all" if not experts else experts} experts of each of {len(self.spec.names)} layers of both halves, and what '
                 f'{self.spec.cards} cards would be given: as it should be')

    def inspect(self, experts=None):
        self.build()
        expert = sum(self.spec.bytes_of(m, True) for m in ('up', 'down')) * len(self.spec.names)
        common = sum(self.sel[0][d]['size'] for d in self.common)
        self.say(f'{self.root}')
        self.say(f'{self.spec.model} {self.spec.level} for one host of {self.spec.cards} cards: layout 1x{self.spec.cards}, '
                 f'{self.spec.shares} halves joined')
        self.say(f'  {len(self.spec.names)} layers of experts, {self.spec.shape.experts} of each, inner {self.spec.shape.inner} '
                 f'({self.spec.shape.inner//self.spec.shares} of a half), width {self.spec.shape.io}, {self.spec.shape.columns} columns')
        for i in range(self.spec.shares):
            self.say(f'  part{i}: {len(self.sel[i])} files, {sum(e["size"] for e in self.sel[i].values())/1e9:.1f} GB, '
                     f'{sum(1 for e in self.sel[i].values() if "parts" in e)} of them in parts')
        self.say(f'  {len(self.written)} files come out, {(expert+common)/1e9:.1f} GB: {len(self.common)} copied ({common/1e9:.1f} GB), '
                 f'{len(self.bins)} joined ({expert/1e9:.1f} GB), index.json last')
        for m in ('up', 'down'):
            self.say(f'  {m}: {list(self.spec.half(m))} + {list(self.spec.half(m))} -> {list(self.spec.whole(m))}, '
                     f'{self.spec.bytes_of(m)} + {self.spec.bytes_of(m)} -> {self.spec.bytes_of(m, True)} bytes')
        self.say(f'  both indexes: {len(self.tensors)} matrices, {self.index[0]["about"].get("model")} at revision '
                 f'{self.spec.revision}, {self.spec.blocks} blocks, rounding {self.index[0]["about"].get("rounding")}')
        for name in self.spec.names[:2] + self.spec.names[-1:]:
            self.say(f'  {name}: {self.stems[name]}.bin')


def main(args=None):
    p = argparse.ArgumentParser(prog='python -m tools.qbox_flash', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=('inspect', 'merge', 'verify'))
    p.add_argument('--root', type=Path, required=True, metavar='DIR')
    p.add_argument('--experts', type=int, metavar='N', default=0, help='compare so many experts of each layer rather than all')
    a = p.parse_args(args)
    join = Join(a.root.expanduser().resolve(), spec()[0], PINNED)
    try:
        {'inspect': join.inspect, 'merge': join.merge, 'verify': join.verify}[a.action](a.experts or None)
    except (Bad, ValueError) as why:
        print(f'qbox_flash: {why}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
