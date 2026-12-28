"""The direct host image must be byte-identical to the two-stage loader."""
import ctypes as c
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from rapidtt.nn.moe import BANKS, Load, Shape, UNIT
from rapidtt.nn.tiers import packed_dir, packed_manifest
from rapidtt.nn.weights import Live, Often, Weights, Writer
from rapidtt.weight_dma import DMASegments
from tools.qb2.dma_cache import populate as populate_cache
from tools.qb2.pack_dma import pack_weights, plan_segments


class DirectLoad(unittest.TestCase):
    def weights(self, width):
        self.rng = rng = np.random.default_rng(1)
        inner, experts = 2048, 3
        shape = Shape(5632, experts, 1, inner, width, gated=False, activation='relu2')
        dims = {'e.up': (width*experts, inner), 'e.down': (inner*experts, width)}
        matrices = {n: rng.integers(0, 256, (r//32, c//32, 576), np.uint8) for n, (r, c) in dims.items()}
        for a in matrices.values():
            a[:, :, :64] = rng.integers(110, 127, a[:, :, :64].shape)
        weights = SimpleNamespace(format=lambda n: 'mxfp4', inner=lambda p, n: (p, n),
                                  shape=dims.__getitem__, tiles=matrices.__getitem__)
        self.load = Load(weights, 'e', experts, shape)
        self.whole = self.load.units(4)
        self.sizes = np.array([self.whole, self.whole-1, self.whole-2], np.uint8)
        self.length = 32*shape.columns
        live = {'shares': 4, 'whole': self.whole, 'e.units': self.sizes}
        for i in range(4):
            slots = np.concatenate([rng.permutation(512)[:int(n)*self.length] for n in self.sizes[1:]]).astype('<u2')
            slots[::19] = 65535
            live[f'e.slots.{i}'] = slots
        self.live = Live(live)

    def table(self, kept):
        arrays = {'shares': 4, 'e.units': self.sizes}
        for i in range(4):
            marks = self.rng.random((int(self.sizes.sum()), self.length)).argsort(1) < kept
            arrays[f'e.often.{i}'] = np.packbits(marks, 1, bitorder='little')
        return Often(arrays)

    def test_bitwise_equal(self):
        for width in (768, 1536):
            self.weights(width)
            for kept in (8, 24, self.length//2, self.length-8, None):
                often = self.table(kept) if kept else None
                for part in range(4):
                    with self.subTest(width=width, kept=kept, part=part):
                        data, which = {}, [2, 0, 1]
                        self.load.each(which, part, 4, data.__setitem__, self.live, often)
                        guarded = {e: np.full(64+int(self.sizes[e])*UNIT+64, 0xa5, np.uint8) for e in which}
                        dma = {e: x[64:-64] for e, x in guarded.items()}
                        self.load.each(which, part, 4, None, self.live, often, dma=dma)
                        for i, e in enumerate(which):
                            ref = data[i].reshape(-1, BANKS, self.load.bytes).swapaxes(0, 1).ravel()
                            self.assertTrue(np.array_equal(dma[e], ref), e)
                            self.assertTrue((guarded[e][:64] == 0xa5).all() and (guarded[e][-64:] == 0xa5).all())

    def test_refuse_short_buffers_and_inconsistent_marks(self):
        self.weights(1536)
        dma = {0: np.empty(self.whole*UNIT-1, np.uint8)}
        with self.assertRaisesRegex(ValueError, 'DMA layout'):
            self.load.each([0], 1, 4, None, self.live, self.table(32), dma=dma)
        dma[0] = np.empty(self.whole*UNIT, np.uint8)
        marks = self.table(32)
        marks.file['e.often.1'][1] = 0
        with self.assertRaisesRegex(ValueError, 'row marks'):
            self.load.each([0], 1, 4, None, self.live, marks, dma=dma)

    def test_pack_dma_and_load_file_bitwise_equal(self):
        rng = np.random.default_rng(7)
        inner, width, experts = 2048, 768, 3
        shape = Shape(5632, experts, 1, inner, width, gated=False, activation='relu2')
        layers = [('layers.0.mlp', shape), ('layers.1.mlp', shape)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'set'
            w = Writer(folder, about={'model': 'test'})
            for name, _ in layers:
                for suffix, dims in (('up', (width*experts, inner)), ('down', (inner*experts, width))):
                    tiles = rng.integers(0, 256, (dims[0]//32*dims[1]//32, 576), np.uint8)
                    tiles[:, :64] = rng.integers(110, 127, tiles[:, :64].shape)
                    w.add_tiles(f'{name}.{suffix}', tiles, dims, 'mxfp4', file=name.replace('.', '-'))
            w.close()

            whole = inner//32//shape.columns//4
            length = 32*shape.columns
            live_arrays = {'shares': np.array(4), 'whole': np.array(whole)}
            often_arrays = {'shares': np.array(4)}
            for li, (name, _) in enumerate(layers):
                sizes = np.array([whole, whole-1, whole-2 if li else whole], np.uint8)
                live_arrays[f'{name}.units'] = sizes
                often_arrays[f'{name}.units'] = sizes
                for p in range(4):
                    slots = np.concatenate([rng.permutation(512)[:int(n)*length] for n in sizes if n < whole]).astype('<u2')
                    live_arrays[f'{name}.slots.{p}'] = slots
                    marks = rng.random((int(sizes.sum()), length)).argsort(1) < 32
                    often_arrays[f'{name}.often.{p}'] = np.packbits(marks, 1, bitorder='little')
            np.savez(folder/'live.npz', **live_arrays)
            np.savez(folder/'often.npz', **often_arrays)

            out_dir, manifest = pack_weights(folder, layers, parts=4, verify=True)
            self.assertEqual(out_dir, packed_dir(folder, 4))

            # Verify DMASegments.load_file loads the exact same bytes as live Load.each().
            weights = Weights(folder)
            units = np.stack([weights.live.units(n) for n, _ in layers]).astype(int)
            first_load = Load(weights, layers[0][0], experts, shape)
            unit_bytes = first_load.pages//BANKS*first_load.bytes
            spot, lengths = plan_segments(units, unit_bytes)
            expected = packed_manifest(folder, [n for n, _ in layers], units, spot, lengths, weights.often.kept, unit_bytes, 4)
            self.assertEqual(manifest, expected)

            fake_lib = SimpleNamespace(
                tt_device_open=lambda path, dev, flags: 0,
                tt_pin_pages=lambda dev, ptr, size, ro, dma, _: (setattr(dma._obj, 'value', 0x10000000), 0)[1],
                tt_unpin_pages=lambda dev, ptr, size: 0,
                tt_device_close=lambda dev: 0,
            )
            fake_card = SimpleNamespace(get_device_ids=lambda: [0])
            with mock.patch('rapidtt.weight_dma.device_file', return_value='/dev/null'), \
                 mock.patch('rapidtt.weight_dma._driver', return_value=fake_lib):
                for part in range(4):
                    seg = DMASegments(None, fake_card, lengths, 0)
                    try:
                        seg.load_file(out_dir/f'part-{part}.bin', manifest['offsets'], align=manifest['align'])
                        self.assertEqual(len(seg.pins), len(lengths))
                        for li, (name, _) in enumerate(layers):
                            load = Load(weights, name, experts, shape)
                            ref = {e: np.empty(int(units[li, e])*UNIT, np.uint8) for e in range(experts)}
                            load.each(list(range(experts)), part, 4, None, weights.live, weights.often, dma=ref)
                            for e in range(experts):
                                s_idx, s_off = int(spot[li, e, 0]), int(spot[li, e, 1])
                                buf, (shift, _) = seg.data[s_idx], seg.shift[s_idx]
                                got = np.frombuffer(buf, np.uint8, ref[e].nbytes, shift+s_off)
                                self.assertTrue(np.array_equal(got, ref[e]), (part, name, e))
                    finally:
                        seg.close()

            # Also verify dma_cache populate + DMASegments.load_mmap() matches bit-for-bit.
            cache_dir, cache_manifest = populate_cache(folder, Path(tmp)/'ram_cache', parts=4)
            with mock.patch('rapidtt.weight_dma.device_file', return_value='/dev/null'), \
                 mock.patch('rapidtt.weight_dma._driver', return_value=fake_lib):
                for part in range(4):
                    seg = DMASegments(None, fake_card, lengths, 0)
                    try:
                        seg.load_mmap(cache_dir/f'part-{part}.bin', cache_manifest['offsets'])
                        self.assertEqual(len(seg.pins), len(lengths))
                        for li, (name, _) in enumerate(layers):
                            load = Load(weights, name, experts, shape)
                            ref = {e: np.empty(int(units[li, e])*UNIT, np.uint8) for e in range(experts)}
                            load.each(list(range(experts)), part, 4, None, weights.live, weights.often, dma=ref)
                            for e in range(experts):
                                s_idx, s_off = int(spot[li, e, 0]), int(spot[li, e, 1])
                                file_off, _ = seg.shift[s_idx]
                                got = np.frombuffer(seg.data[0], np.uint8, ref[e].nbytes, file_off+s_off)
                                self.assertTrue(np.array_equal(got, ref[e]), ('mmap', part, name, e))
                    finally:
                        seg.close()

            # Removing raw expert .bin files must still let packed_manifest() match on all hashes.
            for raw in folder.glob('*.bin'):
                raw.unlink()
            pruned = packed_manifest(folder, [n for n, _ in layers], units, spot, lengths, weights.often.kept, unit_bytes, 4)
            self.assertEqual(pruned['files'], {})
            for k in pruned:
                if k != 'files':
                    self.assertEqual(manifest[k], pruned[k], k)


if __name__ == '__main__':
    unittest.main()
