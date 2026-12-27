"""QB2 host memory estimates and expert cache sizes, without devices."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rapidtt.nets.mistral5 import Mistral5
from rapidtt.nn import moe, tiers
from rapidtt.spec import CONFIG
from rapidtt.spec.model import load
from tests.test_nn_whole import Hollow


class Usage(unittest.TestCase):
    def test_counts(self):
        for dtype in (np.uint64, np.uint32, np.int16, float):
            used = np.array([[0, 2, 6], [3, 6, 0]], dtype)
            np.testing.assert_array_equal(tiers.popularity(used), [2, 4, 3, 1, 0, 5])
            self.assertEqual(tiers.plan(used, 3), [[2], [0, 1]])
        a = np.array([2**64-2, 2**64-1, 0], np.uint64)
        np.testing.assert_array_equal(tiers.popularity(a), [1, 0, 2])
        for bad in (-1, np.nan, np.inf, 'bad'):
            with self.assertRaises(ValueError):
                tiers.plan(np.array([[0, bad]]), 1)

    def test_empty_profile(self):
        rooms = np.arange(8, 30, 2)
        totals = np.array([1639, 616, 493, 392, 306, 365, 490, 636, 697, 867, 12443])
        units = np.repeat(rooms, totals).reshape(37, 512)
        for fraction in (0, .1, .45, .6, .85, 1., 1.2):
            budget = int(fraction*(rooms @ totals))
            plan = tiers.proportional(rooms, units, budget)
            np.testing.assert_array_equal(plan, tiers.proportional(rooms, units[::-1], budget))
            self.assertTrue((plan <= totals).all())
            self.assertLessEqual(rooms @ plan, budget)
            self.assertLess(min(budget, rooms @ totals)-rooms @ plan, rooms.max())
            self.assertLessEqual(np.max(np.abs(plan-min(1., fraction)*totals)), 1.01)

    def test_four_readers(self):
        weights = Hollow('mistral-5-flash')
        layers = Mistral5.of(load(CONFIG/'models/mistral-5-flash.json')).experts()
        machine = SimpleNamespace(ram=220 << 30, ram_gib=220, from_ram=lambda i: 7.88e9)
        cards = SimpleNamespace(n=4, per_host=4, mesh=None,
                                tt=SimpleNamespace(BufferType=SimpleNamespace(DRAM=0), get_memory_view=lambda *_:
                                                   SimpleNamespace(largest_contiguous_bytes_free_per_bank=(21 << 30)//8)))
        with patch.object(tiers, 'MACHINE', machine):
            self.assertEqual(tiers.reader_parts(weights, 1, 4), 1)
            self.assertLess(tiers.ram_left(weights, layers, 1), 0)
            first = {n for n, _ in layers[:10]}
            weights.live = SimpleNamespace(shares=4, units=lambda n: np.full(512, 10 if n in first else 28, np.uint8))
            self.assertEqual(tiers.reader_parts(weights, 1, 4), 4)
            self.assertEqual(tiers.reader_parts(weights, 2, 2), 2)
            self.assertGreater(tiers.ram_left(weights, layers, 1, 4), weights.size('embed'))
            with patch.object(machine, 'from_ram', lambda i: 63e9 if i == 0 else 7.88e9):
                self.assertEqual(tiers.reader_parts(weights, 1, 4), 1)
            with patch.object(tiers, 'host_free', lambda: 230 << 30), patch.object(tiers, 'Homes') as homes:
                tiers.homes(cards, weights, layers)
                _, stay, places, most, readers, *_ = homes.call_args.args
                self.assertEqual(readers, (0, 1, 2, 3))
                self.assertFalse(any(stay))
                self.assertLess(abs(places[0]/places[1]-10/27), .001)
                self.assertGreaterEqual(places[1], most)
                with self.assertRaisesRegex(ValueError, 'usage shape'):
                    tiers.homes(cards, weights, layers, used=np.zeros((37, 511)))
            shape = layers[0][1]
            for parts, slices in ((1, 8), (4, 2)):
                count = shape.inner//32//shape.columns//parts
                self.assertEqual(moe.chunk_room(shape, ['mxfp4'], count, 13).slices, slices)


if __name__ == '__main__':
    unittest.main()
