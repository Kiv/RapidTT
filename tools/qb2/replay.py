"""How much bulk traffic a cache split needs on recorded routes.

This is a replay of decode choices only. It excludes drafts, sparse rows
read directly from RAM, and chunk transfers. The recorded single-token
choices are grouped into verification steps even if a real draft would
have proposed different tokens. Report MB per input row, never tokens/s.
"""
import argparse
import ctypes
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from rapidtt.nn.tiers import proportional


class Replay:
    def __init__(self, library, units, routes, rooms=None):
        self.call = ctypes.CDLL(str(library.resolve())).replay_trace
        self.call.argtypes = ([ctypes.c_void_p]*2+[ctypes.c_uint32]*2+[ctypes.c_void_p]*2)
        self.units = np.array(units, int)
        if self.units.shape != (37, 512) or units.min() < 1 or units.max() > 28:
            raise ValueError('expected a four-way Flash live table')
        if routes.shape[1:] != (36, 10) or routes.min() < 0 or routes.max() >= 512:
            raise ValueError('expected Flash trunk routes [tokens, 36, 10]')
        self.routes = np.ascontiguousarray(routes, '<u2')
        self.rooms = np.arange(8, 29, 2) if rooms is None else np.asarray(rooms)
        self.kind = (np.searchsorted(self.rooms, self.units)+1).astype(np.uint8)
        self.sizes = self.units[np.arange(36)[:, None], self.routes]
        self.tags = self.kind[np.arange(36)[:, None], self.routes]
        self.totals = np.bincount(self.kind.ravel(), minlength=len(self.rooms)+1)[1:]

    def run(self, places, width=1, warmup=256, kept=32):
        if len(places) > 31 or min(places) < 0 or len(places) != len(self.rooms):
            raise ValueError('invalid place counts')
        if width not in range(1, 33) or warmup < 0 or warmup % width:
            raise ValueError('invalid replay window')
        n = len(self.routes)//width*width
        if n <= warmup:
            raise ValueError('need a longer trace')
        counts = np.zeros(31, '<u4')
        counts[:len(places)] = places
        missed = np.zeros(self.routes[:n].shape, np.uint8)
        status = self.call(self.kind.ctypes.data, counts.ctypes.data, n, width, self.routes.ctypes.data, missed.ctypes.data)
        if status:
            raise ValueError(f'replay error {status}')
        selected = slice(warmup, n)
        hit = missed[selected].astype(bool)
        mb = np.bincount(self.tags[selected][hit], self.sizes[selected][hit].astype(float),
                         minlength=len(places)+1)[1:] * unit_bytes(kept)/1e6/(n-warmup)
        return hit.sum()/(n-warmup), mb


def unit_bytes(kept):
    return (7680+kept//8*768)*4*8


def build(output):
    root = Path(__file__).resolve().parents[2]
    subprocess.run(['c++', '-O3', '-std=c++20', '-Wno-volatile', '-shared', '-fPIC',
                    '-I'+str(root/'rapidtt/kernels'), root/'tools/qb2/replay.cpp', '-o', output], check=True)


def variants(replay, gb, kept):
    sizes = replay.rooms
    limit = int(gb*1e9/unit_bytes(kept))
    for bias in (.75, .85, .90, .95, 1., 1.05, 1.1, 1.2, 1.3, 1.4):
        n = proportional(sizes, replay.units, limit)
        n[:-1] = np.minimum(replay.totals[:-1], np.rint(n[:-1]*bias).astype(int))
        n[-1] = (limit-n[:-1] @ sizes[:-1])//sizes[-1]
        if n[-1] >= 1280:
            yield bias, n


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path, help='gate --capture FILE')
    p.add_argument('--gb', type=float, default=108)
    p.add_argument('--kept', nargs='+', type=int, default=[32])
    p.add_argument('--warmup', type=int, default=256)
    p.add_argument('--width', type=int, default=4)
    args = p.parse_args()
    with TemporaryDirectory() as temp, np.load(args.trace) as f:
        lib = Path(temp)/'trace.so'
        build(lib)
        rep = Replay(lib, f['units'], f['routes'])
        print('kept  small  large   misses/row   MB/row     MB/row by size class')
        for kept in args.kept:
            if kept not in range(0, 65, 8):
                p.error('kept must be a multiple of eight between 0 and 64')
            for bias, n in variants(rep, args.gb, kept):
                misses, mb = rep.run(n, args.width, args.warmup, kept)
                print(f'{kept:>4} {bias:>6.2f} {n[-1]:>6} {misses:>12.3f} {mb.sum():>8.2f}    ', ' '.join(f'{x:.1f}' for x in mb))


if __name__ == '__main__':
    main()
