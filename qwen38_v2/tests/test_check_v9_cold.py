import unittest
from unittest.mock import patch

from qwen38_v2.tests import check_v9_cold as check


def sample(i, latency):
    bench = check.bench
    n = 20000 if i else 512
    delta = {**bench.COUNTS, **dict.fromkeys(bench.IDLE, 0), bench.COMPUTED: n,
             bench.PREFILL + '_sum': latency - .08, bench.TTFT + '_sum': latency - .01,
             bench.QUEUE + '_sum': .001}
    return dict(round=i, warmup=not i, prompt=n, prompt_sha256=check.PROMPT, model=bench.MODEL,
                seed=6251, **bench.SAMPLING, enable_thinking=False, output=2, max_tokens=8,
                answer_ok=True, cached=0, prefill_s=latency - .08, server_ttft_s=latency - .01,
                queue_s=.001, metrics_delta=delta, http_first_byte_s=.02,
                first_sse_s=latency - .001, first_content_s=latency)


class ColdGate(unittest.TestCase):
    def setUp(self):
        self.rows = [sample(i, t) for i, t in enumerate((.45, 13.00001, 12.7, 13.2))]

    def test_unrounded_content_not_prefill(self):
        self.assertEqual(check.cold(self.rows)['first_content_s'], 13.00001)
        with patch.object(check, 'read', return_value=self.rows), patch('sys.argv', ['check', 'run']), \
                patch('builtins.print'):
            with self.assertRaisesRegex(SystemExit, 'above'):
                check.main()
            self.rows[1]['first_content_s'] = 13.
            check.main()

    def test_reject_contamination(self):
        for key, value in [('prompt_sha256', ''), ('answer_ok', False), ('warmup', True),
                           ('seed', 0), ('round', 2), ('cached', 1), ('first_content_s', float('nan'))]:
            with self.subTest(key=key), patch.dict(self.rows[1], {key: value}), self.assertRaises(ValueError):
                check.cold(self.rows)
        for key in [*check.bench.COUNTS, check.bench.COMPUTED, *check.bench.IDLE]:
            delta = self.rows[1]['metrics_delta']
            with self.subTest(key=key), patch.dict(delta, {key: delta[key] + 1}), self.assertRaises(ValueError):
                check.cold(self.rows)
        with self.assertRaises(ValueError):
            check.cold(self.rows[:-1])
