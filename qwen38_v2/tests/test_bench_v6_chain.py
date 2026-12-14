import unittest

from qwen38_v2.tests.bench_v6_chain import BOUNDARIES, check


def tp4(kind, h, rows):
    return [(kind, h, rows, rank) for rank in range(4)]


class ChainBench(unittest.TestCase):
    def test_growing_and_repeating(self):
        for chain in (False, True):
            previous = 0
            for h in BOUNDARIES:
                restored = tp4('restored', previous, 2048) if previous and chain else []
                rows = 2048 if chain or not previous else h - previous
                check(dict(prompt=h + 160, cached=previous), restored + tp4('snapshot', h, rows),
                      previous, h, False, chain)
                check(dict(prompt=h + 160, cached=h), tp4('restored', h, rows),
                      previous, h, True, chain)
                previous = h

    def test_partial_window_stale_boundary_and_missing_worker(self):
        growth = tp4('restored', 6656, 2048) + tp4('snapshot', 7168, 2048)
        row = dict(prompt=7328, cached=6656)
        for bad in (growth[:-1], growth[4:], growth + growth, growth[::-1],
                    growth[:-1] + [growth[-2]],
                    growth[:4] + tp4('snapshot', 7168, 512),
                    tp4('restored', 6144, 2048) + growth[4:]):
            with self.assertRaisesRegex(ValueError, 'wrong history'):
                check(row, bad, 6656, 7168, False, True)
        with self.assertRaisesRegex(ValueError, 'wrong native'):
            check(dict(row, cached=0), growth, 6656, 7168, False, True)
