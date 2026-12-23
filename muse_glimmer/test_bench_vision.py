import io
import json
import struct
import sys
import unittest
from contextlib import nullcontext
from unittest.mock import patch

from muse_glimmer import bench_vision as bench
from muse_glimmer.cooldown import CooldownResult


def png(tag, width=800):
    # Only the signature and IHDR size are consumed by the client; the tokenizer is mocked.
    return b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR' + struct.pack('>II', width, 600) + tag


class VisionTest(unittest.TestCase):
    def setUp(self):
        self.screen = bench.Image(png(b'screen'), 'QZ875')
        self.chart = bench.Image(png(b'chart'), 'V24')
        self.gate = CooldownResult(True, 'now', {'local': dict.fromkeys(range(4), 52)}, 0, 1, None)
        self.after = {bench.COUNT: 1, bench.COMPUTED: 20000, bench.QUEUE: 0.1, bench.PREFILL: 6,
                      bench.DECODE: 0.8, 'request_decode_time_seconds_count': 1, 'request_success_total': 1,
                      'num_preemptions_total': 0, 'prompt_tokens_cached_total': 0,
                      bench.ENCODED: 1, bench.CACHED: 0, bench.QUERIES: 1}
        for s, value in zip(bench.STAGES, (0.01, 0.2, 1, 0, 5)):
            self.after[f'request_{s}_time_seconds_sum'] = value
            self.after[f'request_{s}_time_seconds_count'] = 1
        self.before = dict.fromkeys(self.after, 0)
        self.row = dict(usage=dict(prompt_tokens=20000, completion_tokens=12), finish_reason='stop',
                        first_event_s=7, first_content_s=8, first_tool_s=None, tool_calls=[], text='OK')

    def tokenize(self, port, path, template):
        self.assertEqual(path, '/tokenize')
        self.assertEqual(template['chat_template_kwargs']['reasoning_effort'], 'low')
        parts = template['messages'][0]['content']
        self.assertNotIn('tool_choice', template)
        tokens = [1] * 177
        for p in parts:
            if 'image_url' in p:
                tokens.extend([bench.IMAGE_TOKEN_ID] * 512)
            else:
                tokens.extend([1] * (1 + 24 * p['text'].count('档案记录') + p['text'].count(' data')))
        result = dict(count=len(tokens), tokens=tokens, max_model_len=150528)
        return nullcontext((io.StringIO(json.dumps(result)), 0))

    def calibrate(self, case, target=20000, budget=2048, chart=None, tool=False):
        with patch.object(bench, 'request', side_effect=self.tokenize):
            return bench.calibrate(18005, 'muse', 'low', target, budget, case, self.screen,
                                   chart or self.chart, tool)

    def test_exact_length_image_order_and_answers_not_in_prompt(self):
        for case, count in zip(bench.CASES, (0, 1, 2, 2)):
            body, answer, spans = self.calibrate(case)
            self.assertEqual(body['seed'], 6251)
            self.assertEqual(len(spans), count)
            parts = body['messages'][0]['content']
            slots = [p for p in parts if 'image_url' in p]
            text = ''.join(p.get('text', '') for p in parts)
            sources = [self.screen, self.chart]
            if case == 'reverse':
                sources.reverse()
            self.assertEqual(slots, [s.part() for s in sources[:count]])
            self.assertEqual([s['image_sha256'] for s in spans], [p['uuid'] for p in slots])
            self.assertTrue(all(s['end'] - s['start'] == 512 for s in spans))
            self.assertEqual(answer.split(',')[1:], [s.answer for s in sources])
            self.assertIn(answer.split(',')[0], text)
            for s in sources[:count]:
                self.assertNotIn(s.answer, text)
            with self.tokenize(18005, '/tokenize', body) as (response, _):
                self.assertEqual(json.load(response)['count'], 20000)

    def test_slot_boundaries_and_rejected_mappings(self):
        t = bench.IMAGE_TOKEN_ID
        self.assertEqual(bench.image_slots([t, t, 1, t, t], ['a', 'b']),
                         [dict(start=0, end=2, image_sha256='a'), dict(start=3, end=5, image_sha256='b')])
        for ids in ([1], [t, t], [t, 1, t, t], [t, -1, t], [t, 1, t, 1, t]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                bench.image_slots(ids, ['a', 'b'])

    def test_long_context_reserves_output_and_rejects_invalid_inputs(self):
        self.calibrate('single', 150000, 528)
        for kwargs in [dict(target=150000, budget=529), dict(target=512),
                       dict(chart=bench.Image(png(b'b', 640), 'x')), dict(chart=self.screen),
                       dict(chart=bench.Image(b'not a png', 'x')), dict(chart=bench.Image(png(b'b'), 'QZ875'))]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.calibrate('multi', **kwargs)
        with patch.object(bench, 'request', return_value=nullcontext((io.StringIO('{"count":20000}'), 0))), \
                self.assertRaisesRegex(ValueError, 'window'):
            bench.calibrate(18005, 'muse', 'low', 20000, 1024, 'multi', self.screen, self.chart, False)

    def test_optional_stage_proof_not_inferred_from_wall_time(self):
        row = bench.timings(self.before, self.after, 20000, 7, 1, False)
        self.assertIsNone(row['vit_s'])
        self.assertIsNone(row['vit_plus_lm_s'])
        self.assertEqual(row['decode_s'], 0.8)
        for change in ({bench.CACHED: 1}, {bench.QUERIES: 0}):
            with self.assertRaises(ValueError):
                bench.timings(self.before, {**self.after, **change}, 20000, 7, 1, False)
        row = bench.timings(self.before, self.after, 20000, 7, 1, True)
        self.assertEqual(row['vit_plus_lm_s'], 6)
        self.assertEqual(row['feature_transfer_s'], 0)
        for change in [{bench.ENCODED: 2}, {bench.CACHED: 1}, {'request_vit_time_seconds_sum': 0},
                       {'request_feature_transfer_time_seconds_sum': -1}, {'request_vit_time_seconds_count': 2},
                       {'request_body_receive_time_seconds_sum': 4}, {'prompt_tokens_cached_total': 32},
                       {'request_success_total': 2}, {'num_preemptions_total': 1}, {bench.COMPUTED: 19999},
                       {bench.QUEUE: -1}, {bench.PREFILL: 7}, {bench.DECODE: -1}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                bench.timings(self.before, {**self.after, **change}, 20000, 7, 1, True)
        with self.assertRaises(ValueError):
            bench.timings(self.before, {**self.after, bench.ENCODED: 0, bench.QUERIES: 0}, 20000, 7, 0, True)

    def test_tool_arguments_and_usage(self):
        body, expected, _ = self.calibrate('single', tool=True)
        call = dict(id='abc', name='submit', arguments=json.dumps(dict(result=expected)))
        row = dict(self.row, finish_reason='tool_calls', text='', first_content_s=None,
                   first_tool_s=8, tool_calls=[call])

        def submit(data):
            with patch.object(bench, 'wait_until_cool', return_value=self.gate), \
                    patch.object(bench, 'snapshot', side_effect=[self.before, self.after]), \
                    patch.object(bench, 'stream', return_value=data):
                return bench.run(18005, body, expected, 20000, 1, True)

        self.assertEqual(submit(row)['first_tool_s'], 8)
        for change in [dict(tool_calls=[dict(call, arguments='{}')]), dict(finish_reason='length'),
                       dict(tool_calls=[dict(call, id='')]), dict(usage=dict(row['usage'], prompt_tokens=19999)),
                       dict(usage=dict(row['usage'], prompt_tokens_details={'cached_tokens': 16}))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                submit({**row, **change})

    def test_cooldown_and_wrong_answer(self):
        body, expected, _ = self.calibrate('single')
        with patch.object(bench, 'wait_until_cool', return_value=CooldownResult(False, '', {}, 0, 1, 'hot')), \
                patch.object(bench, 'stream') as post, self.assertRaises(RuntimeError):
            bench.run(18005, body, expected, 20000, 1, False)
        post.assert_not_called()
        with patch.object(bench, 'wait_until_cool', return_value=self.gate), \
                patch.object(bench, 'snapshot', side_effect=[self.before, self.after]), \
                patch.object(bench, 'stream', return_value=self.row), self.assertRaises(ValueError):
            bench.run(18005, body, expected, 20000, 1, False)

    def test_tokenize_only_never_invokes_generation(self):
        argv = ['bench_vision.py', '--isolated-host', 'lab', '--port', '18004', '--model', 'muse',
                '--screenshot', 'a.png', '--ocr', self.screen.answer, '--chart', 'b.png', '--label',
                self.chart.answer, '--efforts', 'low', '--cases', 'multi', 'reverse', '--tokenize-only']
        with patch.object(sys, 'argv', argv), patch.object(sys, 'stdout', new_callable=io.StringIO) as out, \
                patch.object(bench.Path, 'read_bytes', side_effect=[self.screen.data, self.chart.data]), \
                patch.object(bench.socket, 'gethostname', return_value='lab'), \
                patch.object(bench, 'request', side_effect=self.tokenize), patch.object(bench, 'run') as run:
            bench.main()
        run.assert_not_called()
        first, second = map(json.loads, out.getvalue().splitlines())
        self.assertTrue(first['tokenize_only'])
        self.assertNotEqual(first['request_sha256'], second['request_sha256'])
        self.assertEqual(first['image_slots'][0]['image_sha256'], second['image_slots'][1]['image_sha256'])

    def test_capacity_only_preserves_real_length_without_timing_claim(self):
        argv = ['bench_vision.py', '--isolated-host', 'lab', '--port', '18005', '--model', 'muse',
                '--screenshot', 'a.png', '--ocr', self.screen.answer, '--chart', 'b.png', '--label',
                self.chart.answer, '--efforts', 'low', '--cases', 'single', '--capacity-only']
        _, answer, _ = self.calibrate('single')
        details = dict(multimodal_tokens=dict(image=514))
        row = dict(self.row, text=answer, usage=dict(self.row['usage'], prompt_tokens_details=details))
        with patch.object(sys, 'argv', argv), patch.object(sys, 'stdout', new_callable=io.StringIO) as out, \
                patch.object(bench.Path, 'read_bytes', side_effect=[self.screen.data, self.chart.data]), \
                patch.object(bench.socket, 'gethostname', return_value='lab'), \
                patch.object(bench, 'request', side_effect=self.tokenize), \
                patch.object(bench, 'wait_until_cool', return_value=self.gate), \
                patch.object(bench, 'snapshot', side_effect=[self.before, self.after]), \
                patch.object(bench, 'stream', return_value=row) as post:
            bench.main()
        proof = json.loads(out.getvalue())
        self.assertTrue(proof['capacity_only'])
        self.assertEqual(post.call_count, 1)
        self.assertEqual(proof['new'], 20000)
        self.assertEqual(proof['text'], answer)
        self.assertNotIn('prefill_s', proof)
        self.assertNotIn('median_s', proof)

    def test_cli_warmup_separate_and_per_trial_aggregation(self):
        argv = ['bench_vision.py', '--isolated-host', 'lab', '--port', '18005', '--model', 'muse',
                '--screenshot', 'a.png', '--ocr', self.screen.answer, '--chart', 'b.png', '--label',
                self.chart.answer, '--efforts', 'low', '--cases', 'single', '--stages']
        _, answer, _ = self.calibrate('single')
        rows = [dict(self.row, text=answer, first_content_s=t) for t in (120, 9, 8, 10)]
        with patch.object(sys, 'argv', argv), patch.object(sys, 'stdout', new_callable=io.StringIO) as out, \
                patch.object(bench.Path, 'read_bytes', side_effect=[self.screen.data, self.chart.data]), \
                patch.object(bench.socket, 'gethostname', return_value='lab'), \
                patch.object(bench, 'request', side_effect=self.tokenize), \
                patch.object(bench, 'wait_until_cool', return_value=self.gate) as gate, \
                patch.object(bench, 'snapshot', side_effect=[self.before, self.after] * 4) as snapshots, \
                patch.object(bench, 'stream', side_effect=rows) as post:
            bench.main()
        self.assertEqual(gate.call_count, 4)
        self.assertIn(bench.CACHED, snapshots.call_args.kwargs['extra'])
        self.assertEqual(len({c.args[1]['cache_salt'] for c in post.call_args_list}), 4)
        images = [c.args[1]['messages'][0]['content'][1] for c in post.call_args_list]
        self.assertEqual(len({p['uuid'] for p in images}), 4)
        self.assertEqual(len({p['image_url'] for p in images}), 1)
        records = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r['warmup'] for r in records[:-1]], [True, False, False, False])
        self.assertEqual(records[-1]['median_s']['first_content_s'], 9)
        self.assertEqual(records[-1]['median_s']['vit_plus_lm_s'], 6)
        self.assertNotIn('base64', out.getvalue())


if __name__ == '__main__':
    unittest.main()
