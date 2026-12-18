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
        for q, kv in [*bench.CHUNKS, (4096, 204800), (2387, 30571), (148, 99988), (3616, 20000), (128, 128)]:
            self.assertTrue(bench.valid_chunk(q, kv))
        for q, kv in [*bench.CHUNKS, (4096, 204800)]:
            jobs = range(q//64 * 6)
            work = [sum((kv-q+j//6*64)//256+1 for j in jobs[core::8]) for core in range(8)]
            self.assertEqual(len(set(work)), 1)
        for q, kv in [(0, 256), (768, 512), (4352, 8192), (256, 205056)]:
            self.assertFalse(bench.valid_chunk(q, kv))

    def test_causal_alignment(self):
        mask = bench.causal_mask(256, 768)
        self.assertTrue(torch.equal((~mask).sum(1), torch.arange(513, 769)))
        self.assertFalse(mask[:, :512].any())
        self.assertTrue(torch.equal(mask[:, 512:], torch.ones(256, 256, dtype=torch.bool).triu(1)))

    def test_online_and_markers(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(11)
            cases = [
                (256, 256, False), (256, 1024, False), (512, 768, True),
                # Unaligned / straddling 256-tile / partial last Q-tile / tail-page cases
                (148, 700, True), (148, 700, False),
                (137, 515, True), (137, 515, False),
                (200, 300, True), (200, 300, False),
                (288, 608, True), (288, 608, False),  # 32-token tail like (3616, 20000)
                (128, 128, True), (128, 129, False),
            ]
            for rows, length, probe in cases:
                with self.subTest(rows=rows, length=length, probe=probe):
                    data = bench.inputs(rows, length, probe)
                    ref = bench.reference(*data)
                    result = bench.online_oracle(*data)
                    bench.check(result, ref, probe, max_err=0.0012)
                    if probe:
                        mark = min(rows, bench.TILE)
                        result[-2, -1, mark - 1] = 2**-24
                        with self.assertRaisesRegex(AssertionError, 'future KV'):
                            bench.check(result, ref, True)

    def test_apply_exact_mask_emulation(self):
        """Bit-exact check of C++ ApplyExactMask fractal/lane logic across tricky shapes."""
        R, T, F = 64, 256, 1024
        for rows, length in [(148, 700), (137, 515), (200, 300), (288, 608), (128, 128), (1, 1), (65, 257)]:
            for start in range(0, rows, R):
                valid = min(R, rows - start)
                pos = length - rows + start
                last_pos = pos + valid - 1
                tiles = last_pos // T + 1
                for t in range(tiles):
                    tile_start = t * T
                    # NZ [16, 64, 16] boolean: True = masked
                    masked = torch.zeros(16, R, 16, dtype=torch.bool)
                    if tile_start + T - 1 > pos:
                        for f in range(16):
                            k0 = tile_start + f * 16
                            if k0 + 15 <= pos:
                                continue
                            if k0 > last_pos:
                                masked[f:] = True
                                break
                            full_mask = min(valid, k0 - pos) if k0 > pos else 0
                            if full_mask:
                                masked[f, :full_mask, :] = True
                            partial_end = min(valid, k0 + 15 - pos) if k0 + 15 > pos else 0
                            for r in range(full_mask, partial_end):
                                keep = (pos + r) - k0 + 1
                                masked[f, r, keep:] = True
                            if valid < R:
                                if k0 >= length:
                                    masked[f, valid:, :] = True
                                elif k0 + 15 >= length:
                                    keep = length - k0
                                    masked[f, valid:, keep:] = True
                    # Convert NZ [16, R, 16] -> ND [R, 256] and compare valid rows with ground truth.
                    nd_mask = masked.permute(1, 0, 2).reshape(R, T)
                    cols = tile_start + torch.arange(T)
                    expected = (cols >= length) | (cols > pos + torch.arange(valid)[:, None])
                    self.assertTrue(torch.equal(nd_mask[:valid], expected),
                                    f'mask mismatch rows={rows} len={length} start={start} t={t}')
                    # Padding rows must never attend to pos_k >= length.
                    if valid < R:
                        oob_cols = cols >= length
                        if oob_cols.any():
                            self.assertTrue(nd_mask[valid:, oob_cols].all())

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
