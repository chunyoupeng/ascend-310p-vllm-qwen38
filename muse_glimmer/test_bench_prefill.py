import io
import json
import sys
import unittest
from contextlib import nullcontext
from unittest.mock import patch

from muse_glimmer import bench_prefill as bench
from muse_glimmer.cooldown import CooldownResult


class BenchTest(unittest.TestCase):
    def setUp(self):
        self.body = dict(model='muse', reasoning_effort='high', max_tokens=2048, **bench.SAMPLING)
        self.row = dict(text='123,456,789', finish_reason='stop', tool_calls=[], first_event_s=6,
                        first_content_s=8, usage=dict(prompt_tokens=13849, completion_tokens=11))
        self.after = {bench.COUNT: 1, bench.COMPUTED: 13849, bench.QUEUE: 0.2, bench.PREFILL: 5,
                      'request_success_total': 1, 'num_preemptions_total': 0, 'prompt_tokens_cached_total': 0}
        self.before = dict.fromkeys(self.after, 0)
        self.gate = CooldownResult(True, 'now', {'local': dict.fromkeys(range(4), 55)}, 0, 1, None)

    def test_boundary_sweep_keeps_unaligned_inputs(self):
        lengths = bench.boundary_lengths([13849, 20080], bench.Limits(128))
        self.assertEqual(lengths, sorted(set(lengths)))
        self.assertTrue({13849, 20080}.issubset(lengths))
        for edge in (3072, 5120, 6912, 7168, 13824, 13856, 13952, 16896, 20064, 20096, 20736):
            self.assertTrue({edge - 1, edge, edge + 1}.issubset(lengths))

    def test_exact_input_and_three_distinct_codes(self):
        def tokenize(port, path, template):
            self.assertEqual(path, '/tokenize')
            self.assertEqual(template['chat_template_kwargs']['reasoning_effort'], 'high')
            count = 13840 + template['messages'][0]['content'].count(' data')
            return nullcontext((io.StringIO(json.dumps(dict(count=count, max_model_len=16000))), 0))

        with patch.object(bench, 'request', side_effect=tokenize):
            body, expected = bench.calibrate(18004, 'muse', 'high', 13849, 2048)
            with self.assertRaises(ValueError):
                bench.calibrate(18004, 'muse', 'high', 13849, 4096)
        self.assertEqual(len(set(expected.split(','))), 3)
        prompt = body['messages'][0]['content']
        self.assertTrue(all(code in prompt for code in expected.split(',')))
        self.assertEqual(prompt.count(' data'), 9)
        self.assertEqual(body['seed'], 6251)

    def test_three_cold_runs_after_warmup(self):
        argv = ['bench_prefill.py', '--isolated-host', 'lab', '--port', '18004', '--model', 'muse',
                '--lengths', '13849', '--efforts', 'high']
        rows = [dict(self.row, first_content_s=t) for t in (100, 9, 7, 8)]
        with patch.object(sys, 'argv', argv), patch.object(sys, 'stdout', new_callable=io.StringIO) as out, \
                patch.object(bench.socket, 'gethostname', return_value='lab'), \
                patch.object(bench, 'calibrate', return_value=(self.body, self.row['text'])), \
                patch.object(bench, 'wait_until_cool', return_value=self.gate) as gate, \
                patch.object(bench, 'snapshot', side_effect=[self.before, self.after] * 4), \
                patch.object(bench, 'stream', side_effect=rows) as post:
            bench.main()
        self.assertEqual(gate.call_count, 4)
        self.assertEqual(len({call.args[1]['cache_salt'] for call in post.call_args_list}), 4)
        records = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r['warmup'] for r in records[:-1]], [True, False, False, False])
        self.assertEqual(records[-1]['median_s']['first_content_s'], 8)
        self.assertEqual(records[-1]['median_s']['prefill_s'], 5)
        self.assertEqual(len({r['request_sha256'] for r in records}), 1)

    def test_bad_reply_mixed_traffic_or_cache_invalidates_run(self):
        for change, delta in [({'text': 'wrong'}, {}), ({'finish_reason': 'length'}, {}),
                              ({}, {'request_success_total': 2}), ({}, {'num_preemptions_total': 1}),
                              ({}, {'prompt_tokens_cached_total': 32}), ({}, {bench.COMPUTED: 13848}),
                              ({}, {bench.QUEUE: -1}), ({}, {bench.PREFILL: 11})]:
            with self.subTest(change=change, delta=delta), \
                    patch.object(bench, 'wait_until_cool', return_value=self.gate), \
                    patch.object(bench, 'snapshot', side_effect=[self.before, {**self.after, **delta}]), \
                    patch.object(bench, 'stream', return_value={**self.row, **change}), self.assertRaises(ValueError):
                bench.run(18004, self.body, self.row['text'], 13849)

    def test_cooldown_failure_blocks_request(self):
        with patch.object(bench, 'wait_until_cool', return_value=CooldownResult(False, '', {}, 1, 1, 'hot')), \
                patch.object(bench, 'stream') as post, self.assertRaises(RuntimeError):
            bench.run(18004, self.body, self.row['text'], 13849)
        post.assert_not_called()


if __name__ == '__main__':
    unittest.main()
