"""Manage a RAM-resident tmpfs (huge=always) cache of pre-packed DMA expert blobs.

Usage:
    python3 -m tools.qb2.dma_cache populate <weights_folder> [--cache /mnt/dma_cache] [--parts 4]
    python3 -m tools.qb2.dma_cache drop     [--cache /mnt/dma_cache] [--parts 4]
    python3 -m tools.qb2.dma_cache status   [--cache /mnt/dma_cache] [--parts 4]

Copies each segment from <weights_folder>/dma_p<parts>/part-{0..parts-1}.bin via O_DIRECT
into 2 MiB-aligned offsets in <cache>/dma_p<parts>/ so Homes._load_packed() can mmap
MAP_SHARED and pin all 4 cards in ~0.05s with 100% 2 MiB hugepages.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import errno
import json
import mmap
import os
from pathlib import Path
import shutil
import time

from rapidtt.nn.tiers import packed_dir, packed_offsets
from rapidtt.weight_dma import HUGE, PIECE

DEFAULT_CACHE = Path('/mnt/dma_cache')


def _copy_part(src_path, dst_path, src_offsets, dst_offsets, lengths, dst_total, src_align):
    direct = bool(getattr(os, 'O_DIRECT', 0))
    try:
        sfd = os.open(src_path, os.O_RDONLY | (os.O_DIRECT if direct else 0))
    except OSError as exc:
        if not direct or exc.errno != errno.EINVAL:
            raise
        direct = False
        sfd = os.open(src_path, os.O_RDONLY)
    tmp_path = dst_path.with_suffix('.bin.tmp')
    dfd = os.open(tmp_path, os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o644)
    buf = mmap.mmap(-1, PIECE+HUGE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    zeros = bytes(HUGE)
    try:
        os.ftruncate(dfd, dst_total)
        mv = memoryview(buf)
        try:
            for length, soff, doff in zip(lengths, src_offsets, dst_offsets):
                read_len = -(-length//src_align)*src_align if direct else length
                done = 0
                while done < read_len:
                    step = min(PIECE, read_len-done)
                    n = os.preadv(sfd, [mv[:step]], soff+done)
                    if n <= 0:
                        raise EOFError(f'{src_path}: short read at {soff+done}')
                    keep = min(n, max(0, length-done))
                    if keep:
                        w = 0
                        while w < keep:
                            written = os.pwrite(dfd, mv[w:keep], doff+done+w)
                            if written <= 0:
                                raise OSError('short pwrite')
                            w += written
                    done += n
                # Populate any remaining tail bytes up to the 2 MiB segment boundary in tmpfs.
                seg_end = -(-length//HUGE)*HUGE if length >= HUGE else -(-length//mmap.PAGESIZE)*mmap.PAGESIZE
                tail = seg_end-length
                if tail > 0:
                    w = 0
                    while w < tail:
                        written = os.pwrite(dfd, zeros[:tail-w], doff+length+w)
                        if written <= 0:
                            raise OSError('short tail pwrite')
                        w += written
        finally:
            mv.release()
        os.close(dfd)
        dfd = -1
        os.replace(tmp_path, dst_path)
    except BaseException:
        if dfd >= 0:
            os.close(dfd)
        tmp_path.unlink(missing_ok=True)
        raise
    finally:
        buf.close()
        os.close(sfd)


def populate(weights_folder, cache_root=DEFAULT_CACHE, parts=4):
    src_dir = packed_dir(weights_folder, parts)
    src_manifest = json.loads((src_dir/'manifest.json').read_text())
    lengths = src_manifest['lengths']
    src_offsets = src_manifest['offsets']
    src_align = src_manifest['align']
    dst_offsets, dst_total = packed_offsets(lengths, align=HUGE)
    dst_manifest = dict(src_manifest, align=HUGE, offsets=dst_offsets, total_bytes=dst_total)

    dst_dir = Path(cache_root)/f'dma_p{parts}'
    dst_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=parts) as pool:
        futures = [
            pool.submit(_copy_part, src_dir/f'part-{p}.bin', dst_dir/f'part-{p}.bin',
                        src_offsets, dst_offsets, lengths, dst_total, src_align)
            for p in range(parts)
        ]
        for f in futures:
            f.result()
    m_tmp = dst_dir/'manifest.json.tmp'
    m_tmp.write_text(json.dumps(dst_manifest, indent=2)+'\n')
    os.replace(m_tmp, dst_dir/'manifest.json')
    dt = time.monotonic()-t0
    gb = parts*dst_total/1e9
    print(f'cached {parts}x {dst_total/1e9:.2f} GB ({gb:.2f} GB total, 2 MiB aligned) in {dst_dir} '
          f'in {dt:.1f}s ({gb/dt:.2f} GB/s)', flush=True)
    return dst_dir, dst_manifest


def drop(cache_root=DEFAULT_CACHE, parts=4):
    dst_dir = Path(cache_root)/f'dma_p{parts}'
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
        print(f'dropped {dst_dir}', flush=True)
    else:
        print(f'nothing to drop at {dst_dir}', flush=True)


def status(cache_root=DEFAULT_CACHE, parts=4):
    dst_dir = Path(cache_root)/f'dma_p{parts}'
    if not (dst_dir/'manifest.json').is_file():
        print(f'empty: {dst_dir}', flush=True)
        return
    m = json.loads((dst_dir/'manifest.json').read_text())
    sizes = [(dst_dir/f'part-{p}.bin').stat().st_size for p in range(parts) if (dst_dir/f'part-{p}.bin').is_file()]
    print(f'populated: {dst_dir} files={len(sizes)}/{parts} total={sum(sizes)/1e9:.2f} GB align={m.get("align")}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('populate', 'drop', 'status'):
        sp = sub.add_parser(name)
        if name == 'populate':
            sp.add_argument('folder', type=Path)
        sp.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
        sp.add_argument('--parts', type=int, default=4)
    args = p.parse_args()
    if args.cmd == 'populate':
        populate(args.folder, args.cache, args.parts)
    elif args.cmd == 'drop':
        drop(args.cache, args.parts)
    else:
        status(args.cache, args.parts)


if __name__ == '__main__':
    main()
