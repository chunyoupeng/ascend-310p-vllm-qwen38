# SPDX-License-Identifier: Apache-2.0
"""Exhaustive CPU checks, including repeated verification at new contexts."""
import unittest
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import product
from random import Random

from qwen38_v2.tests.v6_block_verify import block_law, estimate, verify


def paths(tree, prefix, length):
    """Enumerate one autoregressive distribution without verification."""
    if not length:
        yield (), F(1)
        return
    for token, mass in tree[prefix].items():
        for tail, prob in paths(tree, prefix + (token,), length - 1):
            yield (token,) + tail, mass * prob


class BlockVerification(unittest.TestCase):
    def test_joint_law(self):
        rng = Random(1085)

        def row(vocab):
            counts = [rng.randrange(5) for _ in range(vocab)]
            if not sum(counts):
                counts[0] = 1
            return {t: F(n, sum(counts)) for t, n in enumerate(counts) if n}

        @cache
        def decode(prefix):
            if len(prefix) == horizon:
                return {prefix: F(1)}
            size = min(width, horizon - len(prefix) - 1)
            full = defaultdict(F)
            estimated = actual = F(0)
            for draft, prob in paths(q, prefix, size):
                contexts = [prefix + draft[:i] for i in range(size + 1)]
                targets = [p[c] for c in contexts]
                proposals = [q[c] for c in contexts[:-1]]
                serial, block = estimate([targets[i].get(t, 0) for i, t in enumerate(draft)],
                                         [proposals[i][t] for i, t in enumerate(draft)])
                self.assertGreaterEqual(block, serial)
                estimated += prob * block
                law = block_law(draft, targets, proposals)
                self.assertEqual(sum(law.values()), 1)
                for output, mass in law.items():
                    self.assertGreater(mass, 0)
                    actual += prob * mass * len(output)
                    for seq, rest in decode(prefix + output).items():
                        full[seq] += prob * mass * rest
            self.assertEqual(estimated, actual)
            return full

        for vocab, width, horizon in [(3, 2, 5), (2, 7, 8)]:
            for _ in range(5):
                nodes = [c for i in range(horizon) for c in product(range(vocab), repeat=i)]
                p, q = ({c: row(vocab) for c in nodes} for _ in range(2))
                decode.cache_clear()
                self.assertEqual(decode(()), dict(paths(p, (), horizon)))

    def test_recovery_and_failed_path(self):
        # w1=1/2. A later ratio of 2 can restore w2 to 1. On the other
        # path the block emits only one token despite estimate=1.5.
        coin = {0: 1, 1: 1}
        p, q = [coin, {1: 1}, coin], [{0: 1}, coin]
        win = estimate([F(1, 2), 1], [1, F(1, 2)])
        lose = estimate([F(1, 2), 0], [1, F(1, 2)])
        self.assertEqual(win, (2, F(5, 2)))
        self.assertEqual(lose, (F(3, 2), F(3, 2)))
        self.assertEqual(block_law((0, 1), p, q), {(0, 1, 0): F(1, 2), (0, 1, 1): F(1, 2)})
        self.assertEqual(block_law((0, 0), p, q), {(1,): 1})

    def test_equal_and_disjoint_support(self):
        coin = {2: 0, 8: 1, 9: 1}
        p = [coin] * 7 + [{99: 1}]
        self.assertEqual(verify((8,) * 7, p, p[:-1], Random(3)), (8,) * 7 + (99,))
        self.assertEqual(block_law((2,) * 7, p, [{2: 1}] * 7), {(8,): F(1, 2), (9,): F(1, 2)})
        self.assertEqual(estimate([0, 1], [1, F(1, 2)]), (1, 1))
        with self.assertRaises(ValueError):
            block_law((2,) * 7, p, p[:-1])
        with self.assertRaises(ValueError):
            estimate([1], [0])
