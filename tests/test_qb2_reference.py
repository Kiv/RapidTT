"""No TT runtime required. Optional cross-check against the small PyTorch model."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rapidtt.nn.weights import Weights, pack, unpack
from tools.qb2.gate import quality
from tools.qb2.reference import Decoder, FORMATS, ROOT, Reference, summarize


class Distributions(unittest.TestCase):
    def test_exact_and_tail(self):
        x = np.random.default_rng(5).normal(size=(17, 127)).astype('f')
        summary = summarize(x)
        keys = summary['top']
        same = quality(summary, keys[:, 0], summary['logits'], summary['logsumexp'])
        self.assertEqual(same['top1'], 1.)
        self.assertLess(abs(same['worst']), 1e-7)
        # A change to a token outside the tracked set still changes the total.
        x[3, x[3].argmin()] = 12
        changed = quality(summary, x.argmax(1), summary['logits'], summarize(x)['logsumexp'])
        self.assertAlmostEqual(changed['top1'], 16/17)
        self.assertEqual(changed['worst_row'], 3)
        self.assertGreater(changed['worst'], 1.)
        x[7, 42] = np.nan
        with self.assertRaises(ArithmeticError):
            summarize(x)


class ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        library = Path(build.name)/'unpack.so'
        subprocess.run([os.getenv('CXX', 'g++'), '-std=c++20', '-O3', '-march=native', '-fPIC', '-shared',
                        ROOT/'tools/qb2/unpack.cpp', '-o', library], check=True)
        cls.decode = Decoder(library)

    def test_all_tile_formats(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(96, 160)).astype('f')
        for fmt in FORMATS:
            with self.subTest(fmt=fmt):
                tiles = pack(x, fmt)
                if fmt in ('mxfp4', 'bfp4', 'bfp8'):
                    tiles[2, :8] = 0
                expected = unpack(tiles, fmt, x.shape)
                got = self.decode(tiles.reshape(3, 5, -1), fmt)
                np.testing.assert_array_equal(expected, got)

    @unittest.skipUnless('M5_TOY' in os.environ, 'set M5_TOY to a generated Flash toy directory')
    def test_against_torch(self):
        folder = Path(os.environ['M5_TOY'])
        with ThreadPoolExecutor(2) as pool, np.load(folder/'answers.npz') as gold:
            params = json.loads((folder/'release/params.json').read_text())
            net = Reference(Weights(folder/'set'), params, pool, self.decode)
            hidden = net.trunk(gold['ids'], gold['ends'])
            logits = net.linear(hidden, 'head')
            np.testing.assert_allclose(hidden, gold['last'], atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(logits, gold['logits'], atol=1e-4, rtol=2e-5)
            np.testing.assert_array_equal(logits.argmax(1), gold['logits'].argmax(1))
            for name, ids in net.routes.items():
                key = name.split('.')[1]+'.route_ids'
                np.testing.assert_array_equal(ids, gold[key])


if __name__ == '__main__':
    unittest.main()
