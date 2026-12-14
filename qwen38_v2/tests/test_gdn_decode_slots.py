"""Verify the 310P convolution and GDN recurrent cache-index contracts."""

import unittest

import torch

from qwen38_v2.patches import gdn_ascendc_27b as gdn


class DecodeSlotTest(unittest.TestCase):
    def test_matrix_and_vector(self):
        gdn._ensure_torch()
        cu = torch.tensor([0, 8, 16, 24, 32])
        accepted = torch.tensor([1, 3, 8, 1])
        for stride in (8, 11):
            state = torch.arange(4 * stride).reshape(4, stride)[:, :8]
            state[-1].fill_(-1)
            for indices in (state, state[:, 0], state[:, 0].contiguous()):
                with self.subTest(stride=stride, shape=indices.shape):
                    cached = {}
                    result = gdn._get_cached_decode_meta(cached, state, cu, indices, accepted, 32)
                    _, conv, checkpoints, _, acc = result
                    self.assertEqual(conv.tolist(), [0, stride, 2 * stride, -1])
                    self.assertTrue(conv.is_contiguous())
                    self.assertTrue(torch.equal(checkpoints, state.int()))
                    self.assertTrue(torch.equal(acc, accepted.int()))
                    self.assertIs(result, gdn._get_cached_decode_meta(cached, state, cu, indices, accepted, 32))

    def test_ragged_previous_acceptance(self):
        gdn._ensure_torch()
        state = torch.arange(16).reshape(2, 8)
        _, conv, rows, lengths, acc = gdn._get_cached_decode_meta(
            {}, state, torch.tensor([0, 3, 5]), state, torch.tensor([7, 5]), 5)
        self.assertEqual(conv.tolist(), [0, 8])
        self.assertEqual(lengths.tolist(), [3, 2])
        self.assertEqual(rows[torch.arange(2), acc.long() - 1].tolist(), [6, 12])


if __name__ == "__main__":
    unittest.main()
