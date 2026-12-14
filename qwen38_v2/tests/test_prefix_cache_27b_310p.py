# SPDX-License-Identifier: Apache-2.0
"""CPU-only CoW tests: python -m unittest qwen38_v2.tests.test_prefix_cache_27b_310p
Microbenchmark: python -m qwen38_v2.tests.test_prefix_cache_27b_310p --bench
"""

import os
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from qwen38_v2.patches.prefix_cache_27b_310p import (
    _copy_kv_cache_blocks_cyclic_safe,
    _disjoint_copy_runs,
    _patch_310p_kv_block_zeroer_module,
)


_FLAG = "QWEN38_PREFIX_COW_DIRECT"


def _copies(pairs):
    return [SimpleNamespace(src_block_id=s, dst_block_id=d) for s, d in pairs]


class PrefixCowTest(unittest.TestCase):
    def test_negative_zero_id_rejected_before_mutation(self):
        class Zeroer:
            pass

        with patch.dict("sys.modules", {"vllm.v1.kv_cache_interface": SimpleNamespace(FullAttentionSpec=type)}):
            _patch_310p_kv_block_zeroer_module(SimpleNamespace(AscendKVBlockZeroer310=Zeroer))
        z = Zeroer()
        kv = torch.ones(8, 4)
        z._kv_tensors = [kv]
        z._kv_tensor_ratios = [(kv, 2)]
        with self.assertRaises(ValueError):
            z.zero_block_ids([0, -1, 3])
        self.assertTrue(torch.all(kv == 1))
        z.zero_block_ids([0, 2, 2])
        self.assertEqual(kv[:, 0].tolist(), [0, 0, 1, 1, 0, 0, 1, 1])

    def test_run_order(self):
        self.assertEqual(
            _disjoint_copy_runs([(0, 4), (1, 5), (0, 6), (2, 4)]),
            [(0, 4, 2), (0, 6, 1), (2, 4, 1)],
        )
        for pairs in ([(0, 1), (1, 2)], [(0, 1), (1, 0)]):
            self.assertEqual(_disjoint_copy_runs(pairs), [])

    def test_only_opted_in_disjoint_dense_copies_skip_snapshots(self):
        dense = torch.arange(4 * 4 * 2).reshape(4, 4, 2)
        clone = torch.Tensor.clone
        cases = [
            (None, dense, [(0, 1)], 1),
            ("0", dense, [(0, 1)], 1),
            ("", dense, [(0, 1)], 1),
            ("1", dense, [(0, 2), (1, 3)], 0),
            ("1", dense, [(0, 2), (0, 3)], 0),
            ("1", dense.transpose(1, 2), [(0, 1)], 1),
            ("1", torch.zeros(4, 15, dtype=torch.float16), [(0, 1)], 1),
            ("1", dense, [(0, 1), (1, 2)], 2),
            ("1", dense, [(0, 1), (1, 0)], 2),
        ]
        for flag, tensor, pairs, expected in cases:
            with self.subTest(flag=flag, pairs=pairs), patch.dict(os.environ):
                if flag is None:
                    os.environ.pop(_FLAG, None)
                else:
                    os.environ[_FLAG] = flag
                calls = []

                def counted_clone(t):
                    calls.append(t.shape)
                    return clone(t)

                with patch.object(torch.Tensor, "clone", counted_clone):
                    _copy_kv_cache_blocks_cyclic_safe([tensor], [], 4, _copies(pairs))
                self.assertEqual(len(calls), expected)

    @patch.dict(os.environ, {_FLAG: "1"})
    def test_multi_turn_mixed_slabs_match_immutable_sources(self):
        # Attention: two pages per logical block. GDN: two distinct views
        # offset into the same slab. Register aliases to check deduplication.
        n = 8
        kv = torch.arange(2 * n * 2 * 6).reshape(2, n * 2, 1, 2, 3)
        slab = torch.arange(2 * n * 12).reshape(2, n, 3, 4)
        caches = [kv, (slab[0], slab[1]), [slab[0]]]
        attn = [(kv[0], kv[1], 2)]
        rng = random.Random(27)
        plans = [
            [(0, 4), (1, 5), (2, 6), (3, 7)],
            [(6, 0), (6, 1), (7, 1), (2, 2)],
            [(0, 2), (2, 3), (3, 0)],
        ]
        for _ in range(100):
            plans.append([(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(1, 9))])
        for pairs in plans:
            expected_kv, expected_slab = kv.clone(), slab.clone()
            for src, dst in pairs:
                if src != dst:
                    expected_kv[:, 2 * dst : 2 * dst + 2] = kv[:, 2 * src : 2 * src + 2]
                    expected_slab[:, dst] = slab[:, src]
            count = _copy_kv_cache_blocks_cyclic_safe(caches, attn, n, _copies(pairs))
            self.assertEqual(count, 4 if any(s != d for s, d in pairs) else 0)
            self.assertTrue(torch.equal(kv, expected_kv), pairs)
            self.assertTrue(torch.equal(slab, expected_slab), pairs)
            # Distinct new writes prevent the random sequence converging to a constant.
            kv[:, :2].add_(1000)
            slab[:, 0].add_(1000)


@torch.inference_mode()
def _bench_cpu():
    """Synthetic TP4 per-rank slabs. Measures only CPU CoW, not NPU or TTFT."""
    from statistics import median
    from time import perf_counter_ns

    torch.set_num_threads(1)
    n = 8

    def alloc(*dims):
        return torch.randn((n, *dims), dtype=torch.float16)

    attn = [(alloc(128, 1, 256), alloc(128, 1, 256), 1) for _ in range(16)]
    caches = [(k, v) for k, v, _ in attn] + [(alloc(11, 2560), alloc(12, 128, 128)) for _ in range(48)]
    for label, pairs in [
        ("single", [(1, 5)]),
        ("fanout4", [(1, 4), (1, 5), (1, 6), (1, 7)]),
        ("adjacent4", [(0, 4), (1, 5), (2, 6), (3, 7)]),
        ("cycle", [(1, 2), (2, 1)]),
    ]:
        copies = _copies(pairs)
        samples = [[], []]
        for i in range(26):
            for mode in (i % 2, 1 - i % 2):
                os.environ[_FLAG] = str(mode)
                start = perf_counter_ns()
                count = _copy_kv_cache_blocks_cyclic_safe(caches, attn, n, copies)
                elapsed = (perf_counter_ns() - start) / 1e6
                assert count == 128
                if i >= 5:
                    samples[mode].append(elapsed)
        off, on = map(median, samples)
        print(f"{label}: CPU median off={off:.3f} ms on={on:.3f} ms ({off / on:.2f}x)")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--bench"]:
        _bench_cpu()
    else:
        unittest.main()
