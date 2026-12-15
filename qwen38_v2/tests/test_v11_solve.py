# SPDX-License-Identifier: Apache-2.0
"""CPU check of diagonal panel indexing and FP32 order; not a hardware gate."""
import unittest

import numpy as np


def madd(acc, lhs, rhs):
    # Mirror a single-rounding FMA on these finite FP32 test values.
    return (lhs.astype(np.float64) * rhs + acc).astype(np.float32)


def original(raw):
    result = raw.copy()
    for d in range(0, 64, 16):
        tile = result[:, d:d+16, d:d+16]
        for i in range(2, 16):
            odd = tile[:, i].copy()
            even = np.zeros_like(odd)
            for k in range(1, i):
                arg = tile[:, i, k:k+1]
                if k % 2:
                    odd = madd(odd, tile[:, k], arg)
                else:
                    even = madd(even, tile[:, k], arg)
            tile[:, i] = odd + even
    result[:, np.arange(64), np.arange(64)] = 1
    return result


def panel(raw):
    # Exact block offsets of DataCopy(16,2,6,6) and BinaryRepeatParams
    # (2,2,18,8,0,72) in v11_solve.cpp. The last dimension is 32B.
    a = raw.copy().reshape(len(raw), -1, 8)
    odd = np.empty((len(raw), 128, 8), dtype=np.float32)
    even = np.zeros_like(odd)
    solved = np.empty_like(odd)
    blocks = np.arange(16)[:, None] * 8 + np.arange(2)
    for d in range(4):
        odd[:, blocks + 2*d] = a[:, blocks + 130*d]
    # BrcbRepeatParams(1,9) leaves one 32-byte hole after every eight blocks.
    coeff = np.full((len(raw), 128, 9, 8), np.nan, dtype=np.float32)
    coeff[:, :, :8, :] = odd[:, :, :, None]
    coeff = coeff.reshape(len(raw), -1, 8)
    solved[:, :16] = odd[:, :16]
    for k in range(1, 15):
        acc = odd if k % 2 else even
        repeats = np.arange(15 - k)[:, None]
        stripe = np.arange(4)
        factor = coeff[:, (k + 1) * 72 + k + k//8 + 18*stripe + 72*repeats]
        row = (k + 1) * 8
        for part in (0, 1):
            dst = row + part + 2*stripe + 8*repeats
            src = k * 8 + part + 2*stripe
            acc[:, dst] = madd(acc[:, dst], solved[:, None, src], factor)
        solved[:, row:row+8] = odd[:, row:row+8] + even[:, row:row+8]
    for d in range(4):
        a[:, blocks + 130*d] = solved[:, blocks + 2*d]
    result = a.reshape(raw.shape)
    result[:, np.arange(64), np.arange(64)] = 1
    return result


class PanelTest(unittest.TestCase):
    def test_all_lanes(self):
        rng = np.random.default_rng(6251)
        for scale in (0, 0.01, 0.25, 1):
            kk = rng.normal(0, scale, (41, 64, 64)).astype(np.float16).astype(np.float32)
            g = -rng.random((41, 64), dtype=np.float32).cumsum(axis=1)
            mask = np.tri(64, k=-1, dtype=np.float32)
            raw = kk * (np.exp((g[:, :, None] - g[:, None, :]) * mask) * -mask)
            np.testing.assert_array_equal(original(raw).view(np.int32), panel(raw).view(np.int32))


class MergeTest(unittest.TestCase):
    def test_stacked_cube_diagonals_match_two_independent_mm_pairs(self):
        rng = np.random.default_rng(6251)
        a = (rng.normal(size=(21, 64, 64)) * 0.125).astype(np.float16)
        expected = a.copy()

        def mm(x, y):
            return (x.astype(np.float32) @ y.astype(np.float32)).astype(np.float16)

        for k in (16, 32):
            for i in range(0, 64, 2*k):
                tile = expected[:, i:i+2*k, i:i+2*k]
                tile[:, k:, :k] = mm(mm(tile[:, k:, k:], tile[:, k:, :k]), tile[:, :k, :k])

        def stack(key):
            col, row = key
            return [a[:, i+row:i+row+16, i+col:i+col+16] for i in (0, 32)]

        def pick(out):
            # Offsets 0 and 768 in [2,32,16] NZ, not an ND diagonal.
            nz = out.reshape(len(a), 32, 2, 16).transpose(0, 2, 1, 3).reshape(len(a), -1)
            return [nz[:, i:i+256].reshape(len(a), 16, 16) for i in (0, 768)]

        left = np.concatenate(stack((16, 16)), axis=1)
        right = np.concatenate(stack((0, 16)), axis=2)
        first = np.concatenate(pick(mm(left, right)), axis=1)
        final = mm(first, np.concatenate(stack((0, 0)), axis=2))
        for dest, value in zip(stack((0, 16)), pick(final), strict=True):
            dest[:] = value
        a[:, 32:, :32] = mm(mm(a[:, 32:, 32:], a[:, 32:, :32]), a[:, :32, :32])
        np.testing.assert_array_equal(a.view(np.int16), expected.view(np.int16))
