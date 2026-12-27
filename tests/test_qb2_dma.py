"""The direct host image must be byte-identical to the two-stage loader."""
import unittest
from types import SimpleNamespace

import numpy as np

from rapidtt.nn.moe import BANKS, Load, Shape, UNIT
from rapidtt.nn.weights import Live, Often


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


if __name__ == '__main__':
    unittest.main()
