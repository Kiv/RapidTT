"""Pre-pack sparse MXFP4 host-RAM experts into final per-card bank-major DMA files.

Usage:
    python3 -m tools.qb2.pack_dma <weights_folder> [--parts 4] [--verify]

Writes <weights_folder>/dma_p<parts>/part-{0..parts-1}.bin and manifest.json
atomically so Homes._load_packed() can load them in one O_DIRECT pass without
runtime repacking or page-cache churn.
"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np

from rapidtt.nets.mistral5 import Mistral5
from rapidtt.nn.moe import BANKS, Load, UNIT
from rapidtt.nn.tiers import PACKED_ALIGN, SEGMENT, packed_dir, packed_manifest, packed_offsets
from rapidtt.nn.weights import Weights
from rapidtt.spec import CONFIG, model as model_spec


def plan_segments(units, unit_bytes):
    """Exact replica of Homes._plan() when stay=[] (every expert has a host copy)."""
    spot = np.zeros((*units.shape, 2), int)
    lengths = []
    for layer, e in np.argwhere(np.ones(units.shape, bool)):
        size = int(units[layer, e])*unit_bytes*BANKS
        if not lengths or lengths[-1]+size > SEGMENT:
            lengths.append(0)
        spot[layer, e] = len(lengths)-1, lengths[-1]
        lengths[-1] += size
    return spot, lengths


def pack_weights(folder, layers, parts=4, verify=False):
    folder = Path(folder)
    weights = Weights(folder)
    if not weights.live or weights.live.shares != parts:
        raise ValueError(f'{folder}: requires live.npz with shares={parts}')
    if not weights.often or weights.often.shares != parts:
        raise ValueError(f'{folder}: requires often.npz with shares={parts}')
    names = [name for name, _ in layers]
    loads = [Load(weights, name, shape.experts, shape) for name, shape in layers]
    first = loads[0]
    if not first.sparse or first.up != 576 or first.shape.gated:
        raise ValueError('pre-packed DMA requires ungated sparse MXFP4 experts')
    unit_bytes = first.pages//BANKS*first.bytes
    if unit_bytes*BANKS != UNIT:
        raise ValueError(f'unexpected unit size {unit_bytes*BANKS} != {UNIT}')
    units = np.stack([weights.live.units(name) for name in names]).astype(int)
    spot, lengths = plan_segments(units, unit_bytes)
    manifest = packed_manifest(folder, names, units, spot, lengths, weights.often.kept, unit_bytes, parts, PACKED_ALIGN)
    offsets, total_bytes = manifest['offsets'], manifest['total_bytes']

    out_dir = packed_dir(folder, parts)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmps = [out_dir/f'part-{p}.bin.tmp' for p in range(parts)]
    fds = [os.open(p, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o664) for p in tmps]
    t0 = time.monotonic()
    try:
        for fd in fds:
            os.ftruncate(fd, total_bytes)
        for layer_idx, (name, load) in enumerate(zip(names, loads)):
            lt0 = time.monotonic()
            which = list(range(load.count))
            layer_units = units[layer_idx]
            for part in range(parts):
                # Pack all experts for this layer & part into one contiguous staging buffer,
                # then pwrite each expert to its exact segment offset.
                sizes = [int(layer_units[e])*UNIT for e in which]
                staging = np.empty(sum(sizes), np.uint8)
                pos, rooms = 0, {}
                for e, sz in zip(which, sizes):
                    rooms[e] = staging[pos:pos+sz]
                    pos += sz
                load.each(which, part, parts, None, weights.live, weights.often, dma=rooms)
                # Write contiguous runs per segment to keep syscalls coarse.
                run_start = run_off = run_end = None
                fd = fds[part]
                for e, sz in zip(which, sizes):
                    seg, seg_off = int(spot[layer_idx, e, 0]), int(spot[layer_idx, e, 1])
                    file_off = offsets[seg]+seg_off
                    buf_off = rooms[e].ctypes.data-staging.ctypes.data
                    if run_end is not None and file_off == run_off+(run_end-run_start) and buf_off == run_end:
                        run_end += sz
                    else:
                        if run_end is not None:
                            _pwrite_all(fd, memoryview(staging)[run_start:run_end], run_off)
                        run_start, run_off, run_end = buf_off, file_off, buf_off+sz
                if run_end is not None:
                    _pwrite_all(fd, memoryview(staging)[run_start:run_end], run_off)
                if hasattr(os, 'posix_fadvise'):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            weights.forget(f'{name}.up')
            weights.forget(f'{name}.down')
            print(f'packed layer {layer_idx+1:2d}/{len(loads)} ({name}) in {time.monotonic()-lt0:.2f}s', flush=True)
        for fd in fds:
            os.fsync(fd)
            os.close(fd)
        fds.clear()
        for p, tmp in enumerate(tmps):
            os.replace(tmp, out_dir/f'part-{p}.bin')
        m_tmp = out_dir/'manifest.json.tmp'
        m_tmp.write_text(json.dumps(manifest, indent=2)+'\n')
        os.replace(m_tmp, out_dir/'manifest.json')
    except BaseException:
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
        for tmp in tmps:
            tmp.unlink(missing_ok=True)
        raise

    dt = time.monotonic()-t0
    print(f'packed {parts}x {total_bytes/1e9:.2f} GB ({parts*total_bytes/1e9:.2f} GB total, '
          f'{len(lengths)} segments) into {out_dir} in {dt:.1f}s', flush=True)
    if verify:
        verify_packed(folder, layers, parts)
    return out_dir, manifest


def _pwrite_all(fd, mv, offset):
    written = 0
    total = len(mv)
    while written < total:
        n = os.pwrite(fd, mv[written:], offset+written)
        if n <= 0:
            raise OSError('short pwrite')
        written += n


def verify_packed(folder, layers, parts=4):
    """Spot-check first and last layer of packed files against live Load.each()."""
    folder = Path(folder)
    weights = Weights(folder)
    out_dir = packed_dir(folder, parts)
    manifest = json.loads((out_dir/'manifest.json').read_text())
    names = [n for n, _ in layers]
    units = np.stack([weights.live.units(n) for n in names]).astype(int)
    first_load = Load(weights, names[0], layers[0][1].experts, layers[0][1])
    spot, _ = plan_segments(units, first_load.pages//BANKS*first_load.bytes)
    offsets = manifest['offsets']
    check_layers = sorted({0, len(layers)-1})
    for layer_idx in check_layers:
        name, shape = layers[layer_idx]
        load = Load(weights, name, shape.experts, shape)
        which = [0, shape.experts-1] if shape.experts > 1 else [0]
        for part in range(parts):
            rooms = {e: np.empty(int(units[layer_idx, e])*UNIT, np.uint8) for e in which}
            load.each(which, part, parts, None, weights.live, weights.often, dma=rooms)
            with open(out_dir/f'part-{part}.bin', 'rb') as f:
                for e in which:
                    seg, seg_off = int(spot[layer_idx, e, 0]), int(spot[layer_idx, e, 1])
                    f.seek(offsets[seg]+seg_off)
                    got = np.frombuffer(f.read(rooms[e].nbytes), np.uint8)
                    if not np.array_equal(got, rooms[e]):
                        raise AssertionError(f'mismatch at layer={name} part={part} expert={e}')
        weights.forget(f'{name}.up')
        weights.forget(f'{name}.down')
    print(f'verified layers {check_layers} across all {parts} parts: exact bitwise match', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, help='weights set folder containing index.json, live.npz, often.npz')
    p.add_argument('--model', default='mistral-5-flash', help='model config name under config/models/')
    p.add_argument('--parts', type=int, default=4)
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    m = model_spec.load(CONFIG/f'models/{args.model}.json')
    layers = Mistral5.of(m, block=m.draft.depth).experts()
    pack_weights(args.folder, layers, parts=args.parts, verify=args.verify)


if __name__ == '__main__':
    main()
