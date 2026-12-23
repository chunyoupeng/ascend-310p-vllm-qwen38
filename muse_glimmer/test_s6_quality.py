import math
import unittest

from muse_glimmer.s6.quality import compare, probabilities


def step(selected, values):
    top = [dict(token=f'token_id:{i}', logprob=math.log(p)) for i, p in values.items()]
    return dict(**top[selected], top_logprobs=top)


class ProbabilityTest(unittest.TestCase):
    def test_stops_after_first_fork(self):
        a = step(0, {0: .7, 1: .3})
        b = step(1, {0: .4, 1: .6})
        result = compare([a, a, a], [a, b, b])
        self.assertEqual(result['compared'], 2)
        self.assertEqual(result['argmax_matches'], 1)
        self.assertFalse(result['same_tokens'])
        self.assertAlmostEqual(result['max_tv_lower'], .3)
        self.assertAlmostEqual(result['max_tv_upper'], .3)

    def test_unknown_tail_is_not_normalized_or_treated_as_zero(self):
        a = step(0, {0: .7, 1: .23, 2: .02})
        b = step(0, {0: .6, 1: .27, 3: .03})
        result = compare([a], [b])
        self.assertTrue(result['same_tokens'])
        self.assertAlmostEqual(result['max_tv_lower'], .10)
        self.assertAlmostEqual(result['max_tv_upper'], .17)

    def test_rejects_invalid_or_absent_scores(self):
        a = step(0, {0: .6, 1: .3})
        for row in (dict(a, top_logprobs=[]), dict(a, token='text'), dict(a, logprob=float('nan')),
                    dict(a, logprob=-2), step(0, {0: .7, 1: .4})):
            with self.assertRaises(ValueError):
                probabilities(row)
