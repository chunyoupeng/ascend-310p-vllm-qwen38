# SPDX-License-Identifier: Apache-2.0
"""CPU-only coverage for the aligned NZ64 prefill experiment (not AscendC)."""
import unittest

import torch

if __package__:
    from . import bench_v11_attn_prefill as bench
else:
    import bench_v11_attn_prefill as bench


class TestPrefill(unittest.TestCase):
    def test_geometry(self):
        for q, kv in [*bench.CHUNKS, (4096, 204800)]:
            self.assertTrue(bench.valid_chunk(q, kv))
            jobs = range(q//64 * 6)
            work = [sum((kv-q+j//6*64)//256+1 for j in jobs[core::8]) for core in range(8)]
            self.assertEqual(len(set(work)), 1)
        for q, kv in [(0, 256), (8, 2048), (32, 20000), (768, 512), (4352, 8192),
                      (256, 257), (256, 205056)]:
            self.assertFalse(bench.valid_chunk(q, kv))

    def test_causal_alignment(self):
        mask = bench.causal_mask(256, 768)
        self.assertTrue(torch.equal((~mask).sum(1), torch.arange(513, 769)))
        self.assertFalse(mask[:, :512].any())
        self.assertTrue(torch.equal(mask[:, 512:], torch.ones(256, 256, dtype=torch.bool).triu(1)))

    def test_online_and_markers(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            for rows, length, probe in [(256, 256, False), (256, 1024, False), (512, 768, True)]:
                data = bench.inputs(rows, length, probe)
                ref = bench.reference(*data)
                result = bench.online_oracle(*data)
                bench.check(result, ref, probe)
                if probe:
                    # A single subnormal in a future lane must fail even when
                    # both max_abs and relative_L2 round to zero in the log.
                    result[-2, -1, -1] = 2**-24
                    with self.assertRaisesRegex(AssertionError, 'future KV'):
                        bench.check(result, ref, True)

    def test_peak_and_tiny_tail(self):
        q = torch.zeros(256, 6, 256, dtype=torch.float16)
        q[:, :, 0] = 16
        k = torch.zeros(1024, 256, dtype=torch.float16)
        k[0, 0] = 17.40625
        v = torch.ones_like(k)
        v[0] = 0
        result = bench.online_oracle(q, k, v)
        self.assertGreater(result.min().item(), 0)
        bench.check(result, bench.reference(q, k, v), False)


if __name__ == '__main__':
    unittest.main()
