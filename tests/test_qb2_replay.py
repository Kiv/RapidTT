"""Replaying recorded trunk routes through the carry state, without devices."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.qb2 import replay

rows = 400
temp = library = rep = None


def units():
    return 8 + 2*((np.arange(37)[:, None]*7 + np.arange(512)[None, :]*13) % 11)


def routes():
    rng = np.random.default_rng(11)
    share = 1/np.arange(1, 513)**1.1
    return rng.choice(512, size=(rows, 36, 10), p=share/share.sum()).astype('<u2')


def setUpModule():
    global temp, library, rep
    temp = TemporaryDirectory()
    library = Path(temp.name)/'trace.so'
    replay.build(library)
    rep = replay.Replay(library, units(), routes())


class ReplayTest(unittest.TestCase):
    def test_small_batch_widths(self):
        for width in (1, 4):
            before = None
            for each in (8, 16, 32, 64, 128):
                misses, mb = rep.run(np.full(len(rep.rooms), each), width=width)
                with self.subTest(width=width, each=each):
                    self.assertTrue(np.isfinite(misses) and 0 <= misses <= 360)
                    self.assertEqual(len(mb), len(rep.rooms))
                    self.assertTrue(np.isfinite(mb).all() and (mb >= 0).all())
                    if before is not None:
                        self.assertLessEqual(misses, before)
                    before = misses
            wide = rep.run(np.full(len(rep.rooms), 128), width=width)[0]
            thin = rep.run(np.full(len(rep.rooms), 8), width=width)[0]
            self.assertLess(wide, thin)

    def test_refuses_a_split_without_room(self):
        for each in (2, 10_000):
            with self.subTest(each=each), self.assertRaisesRegex(ValueError, 'replay error'):
                rep.run(np.full(len(rep.rooms), each), width=4)

    def test_repeats_the_same_way(self):
        places = np.full(len(rep.rooms), 24)
        for width in (1, 4):
            first = rep.run(places, width=width)
            second = rep.run(places, width=width)
            self.assertEqual(first[0], second[0])
            np.testing.assert_array_equal(first[1], second[1])

    def test_kept_bytes(self):
        self.assertEqual(replay.unit_bytes(0), 7680*4*8)
        self.assertEqual(replay.unit_bytes(32), (7680+4*768)*4*8)

    def test_splits_within_budget(self):
        limit = int(108*1e9/replay.unit_bytes(32))
        splits = list(replay.variants(rep, 108, 32))
        self.assertTrue(splits)
        for bias, n in splits:
            with self.subTest(bias=bias):
                self.assertEqual(len(n), len(rep.rooms))
                self.assertTrue((n[:-1] <= rep.totals[:-1]).all())
                self.assertLessEqual(rep.rooms @ n, limit)
                self.assertGreaterEqual(n[-1], 1280)

    def test_refuses_broken_input(self):
        for table in (units()[:36], np.zeros_like(units()), units()+1):
            with self.subTest(units=table.shape), self.assertRaisesRegex(ValueError, 'Flash live table'):
                replay.Replay(library, table, routes())
        broken = routes().copy()
        broken[7, 11, 3] = 512
        for trace in (routes()[:, :35], broken):
            with self.subTest(routes=trace.shape), self.assertRaisesRegex(ValueError, 'trunk routes'):
                replay.Replay(library, units(), trace)
        places = np.full(len(rep.rooms), 8)
        for bad in (np.full(len(rep.rooms)-1, 8), np.full(len(rep.rooms), -1), np.full(32, 8)):
            with self.subTest(places=len(bad)), self.assertRaisesRegex(ValueError, 'place counts'):
                rep.run(bad)
        for width, warmup in ((0, 256), (33, 256), (4, 255), (4, -1)):
            with self.subTest(width=width, warmup=warmup), self.assertRaisesRegex(ValueError, 'replay window'):
                rep.run(places, width=width, warmup=warmup)
        with self.assertRaisesRegex(ValueError, 'longer trace'):
            rep.run(places, width=4, warmup=rows)


if __name__ == '__main__':
    unittest.main()
