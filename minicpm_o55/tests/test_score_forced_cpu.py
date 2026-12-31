import unittest

import torch

from minicpm_o55.tests import score_forced_cpu as probe


class ForcedScoreTest(unittest.TestCase):
    def test_shift_top1_and_remainders(self):
        hidden = torch.tensor([[1., 0], [0, 1.], [-1., 0.], [1., 1.], [8., -2.]], dtype=torch.float16)
        head = torch.tensor([[0., 1.], [1., 0.], [-1., -1.]])
        tokens = [2, 1, 2, 2, 0]
        logp, top = probe.score(hidden, tokens, head, rows=3)
        self.assertIsNone(logp[0])
        self.assertEqual(top, [None, 'token_id:1', 'token_id:0', 'token_id:2', 'token_id:0'])
        reference = (hidden[:-1].double() @ head.double().T).softmax(-1).log()
        torch.testing.assert_close(torch.tensor(logp[1:]), reference[range(4), tokens[1:]].float())

    def test_reject_empty_nonfinite(self):
        with self.assertRaises(ValueError):
            probe.score(torch.ones(1, 2), [2], torch.ones(3, 2))
        with self.assertRaises(ValueError):
            probe.score(torch.ones(2, 2), [1, 2], torch.full((3, 2), float('inf')))
