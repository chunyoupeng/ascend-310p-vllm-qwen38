import io
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

from muse_glimmer import bench_decode as bench, client
from muse_glimmer.cooldown import CooldownResult
from muse_glimmer.decode import DraftPolicy, Sample, WIDTHS


def response(events, done=True):
    lines = [b'data: ' + json.dumps(event).encode() + b'\n' for event in events]
    if done:
        lines.append(b'data: [DONE]\n')
    return nullcontext((lines, 0))


def delta(finish=None, **kwargs):
    return dict(choices=[dict(delta=kwargs, finish_reason=finish)])


USAGE = dict(prompt_tokens=13849, completion_tokens=10)
READY = CooldownResult(True, 'now', {'local': {i: 59 for i in range(4)}}, 0.1, 1, None)


class StreamTest(unittest.TestCase):
    def test_separate_sse_thought_text_and_usage(self):
        events = [delta(role='assistant'), delta(reasoning_content='思考'), delta(content=' '),
                  delta('stop', content='答案'), dict(usage=USAGE)]
        with patch.object(client, 'request', return_value=response(events)) as post, \
                patch.object(client, 'perf_counter', side_effect=range(1, 7)):
            row = client.stream(18005, {'reasoning_effort': 'high'})
        self.assertEqual(row['first_sse_s'], 1)
        self.assertEqual(row['first_event_s'], 2)
        self.assertEqual(row['first_content_s'], 4)
        self.assertEqual(row['last_event_s'], 4)
        self.assertEqual(row['text'], ' 答案')
        self.assertEqual(post.call_args.args[2]['reasoning_effort'], 'high')

    def test_tool_fragments_are_not_visible_text(self):
        events = [delta(tool_calls=[dict(index=0, id='call_x', function=dict(name='lookup_order',
                      arguments='{"order_id":'))]), delta('tool_calls', tool_calls=[dict(index=0,
                      function=dict(arguments='"GL-6251"}'))]), dict(usage=USAGE)]
        with patch.object(client, 'request', return_value=response(events)):
            row = client.stream(18005, {})
        self.assertIsNone(row['first_content_s'])
        self.assertIsNotNone(row['first_tool_s'])
        self.assertEqual(row['tool_calls'][0]['arguments'], '{"order_id":"GL-6251"}')

    def test_invalid_or_unfinished_stream(self):
        for text, done in (('answer', False), ('<think>', True), ('\ufffd', True)):
            with patch.object(client, 'request', return_value=response([
                    delta('stop', content=text), dict(usage=USAGE)], done)), self.assertRaises(ValueError):
                client.stream(18005, {})


class MeasureTest(unittest.TestCase):
    def setUp(self):
        boot = patch.object(bench, 'boot_tag', return_value='lab-a')
        boot.start()
        self.addCleanup(boot.stop)
        self.before = {k: 0.0 for k in (*bench.REQUIRED, bench.QUEUE, bench.PREFILL, bench.PREFILL_COUNT)}
        self.after = dict(self.before, request_success_total=1, request_decode_time_seconds_count=1,
                          request_prefill_time_seconds_count=1, request_prefill_time_seconds_sum=0.25,
                          request_queue_time_seconds_sum=0.003,
                          request_decode_time_seconds_sum=0.3, request_prefill_kv_computed_tokens_sum=13849)
        self.spec = dict(self.after, **{bench.DRAFTS: 4, bench.PROPOSED: 12, bench.ACCEPTED: 6},
                         pos_0=3, pos_1=2, pos_2=1)

    def test_off_and_clipped_last_draft(self):
        plain = bench.measure(self.before, self.after, USAGE, 0, 13849)
        self.assertEqual((plain.tps, plain.steps), (30, 9))
        spec = bench.measure(self.before, self.spec, USAGE, 3, 13849)
        self.assertEqual(spec.stats()['tokens_per_step'], 2.25)
        self.assertEqual(spec.stats()['ms_per_step'], 75)
        self.assertEqual(spec.stats()['acceptance_per_position'], [0.75, 0.5, 0.25])

    def test_reject_mixed_work_or_bad_counts(self):
        for key, bad in ((bench.DRAFTS, 0), (bench.PROPOSED, 28), (bench.ACCEPTED, 5),
                         ('request_success_total', 2), ('num_preemptions_total', 1),
                         ('prompt_tokens_cached_total', 32), ('pos_0', -1), ('pos_3', 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.measure(self.before, dict(self.spec, **{key: bad}), USAGE, 3, 13849)
        with self.assertRaises(ValueError):
            bench.measure(self.before, self.spec, USAGE, 0, 13849)
        for values in ((4, 1, 2), (5, 1, 0), (3, 2, -1)):
            with self.assertRaises(ValueError):
                Sample(3, 4, values, 9, .3)

    def test_metrics_and_cold_post(self):
        def snapshot(stats):
            lines = []
            for key, value in stats.items():
                suffix = ''
                if key.startswith('pos_'):
                    suffix = f',position="{key[4:]}"'
                    key = bench.POSITION
                lines.append(f'vllm:{key}{{engine="0"{suffix}}} {value:.6e}\n')
            return nullcontext((io.BytesIO(''.join(lines).encode()), 0))

        with patch.object(bench, 'wait_until_cool', return_value=READY), \
                patch.object(bench, 'request', side_effect=[snapshot(self.before), snapshot(self.spec)]), \
                patch.object(client, 'request', return_value=response([
                    delta('stop', content='答案'), dict(usage=USAGE)])) as post:
            body = dict(model='muse', reasoning_effort='high', max_tokens=4096, **bench.SAMPLING)
            row = bench.run(18005, body, 'zh', 13849, 3)
        self.assertEqual(row['decode_tps'], 30)
        self.assertEqual(row['cooldown']['polls'], 1)
        self.assertEqual((row['boot_tag'], row['prefill_s'], row['queue_s']), ('lab-a', .25, .003))
        self.assertEqual((row['cached'], row['new'], row['preemptions'], row['draft_tokens']), (0, 13849, 0, 12))
        self.assertIn('cache_salt', post.call_args.args[2])
        for key in bench.SAMPLING:
            self.assertEqual(bench.SAMPLING[key], post.call_args.args[2][key])
        extra = 'request_prefill_time_seconds_sum'
        with patch.object(bench, 'request', return_value=snapshot(dict(self.before, **{extra: 0.25}))):
            self.assertEqual(bench.snapshot(18005, extra=(extra,))[extra], 0.25)
        with patch.object(bench, 'request', return_value=snapshot({k: 0 for k in bench.REQUIRED})), \
                self.assertRaises(ValueError):
            bench.snapshot(18005, extra=(extra,))
        with patch.object(bench, 'request', return_value=snapshot(dict(self.before, num_requests_running=1))), \
                self.assertRaisesRegex(ValueError, 'not idle'):
            bench.snapshot(18005)

    def test_no_truncation_or_excess_tokens(self):
        for finish, budget in (('length', 10), ('stop', 9)):
            with patch.object(bench, 'wait_until_cool', return_value=READY), \
                    patch.object(bench, 'snapshot', side_effect=[self.before, self.spec]), \
                    patch.object(client, 'request', return_value=response([
                        delta(finish, content='答案'), dict(usage=USAGE)])), self.assertRaises(ValueError):
                bench.run(18005, {'max_tokens': budget}, 'zh', 13849, 3)

    def test_host_mismatch_fails_before_tokenization(self):
        argv = ['bench_decode', '--isolated-host', 'lab', '--port', '18005', '--model', 'muse', '--width', '3']
        with patch('sys.argv', argv), patch('sys.stderr', new=io.StringIO()), \
                patch.object(bench.socket, 'gethostname', return_value='serving'), \
                patch.object(bench, 'request') as http, self.assertRaises(SystemExit):
            bench.main()
        http.assert_not_called()

    def test_temperature_failure_prevents_post(self):
        with patch.object(bench, 'wait_until_cool', return_value=CooldownResult(False, '', {}, 1, 1, 'hot')), \
                patch.object(bench, 'stream') as post, self.assertRaises(RuntimeError):
            bench.run(18005, {}, 'zh', 13849, 0)
        post.assert_not_called()

    def test_calibrate_template_before_prompt(self):
        def tokenize(port, path, body):
            self.assertEqual(path, '/tokenize')
            self.assertEqual(body['chat_template_kwargs']['reasoning_effort'], 'high')
            self.assertEqual(body['tools'], [bench.TOOL])
            n = 13840 + body['messages'][0]['content'].count(' data')
            return nullcontext((io.StringIO(json.dumps(dict(count=n))), 0))

        with patch.object(bench, 'request', side_effect=tokenize):
            body = bench.calibrate(18005, 'muse', 'tool', 'high', 13849, 4096)
        self.assertEqual(body['messages'][0]['content'].count(' data'), 9)
        self.assertEqual(body['temperature'], 0.6)
        self.assertEqual(body['reasoning_effort'], 'high')


class PolicyTest(unittest.TestCase):
    def test_recent_cost_and_acceptance_hysteresis(self):
        policy = DraftPolicy((0, 3))
        for _ in range(3):
            policy.observe(Sample(0, 10, (), 10, 0.5))
        self.assertEqual(policy.choose(3), 3)  # insufficient evidence
        for _ in range(3):
            policy.observe(Sample(3, 10, (7, 2, 1), 20, 1.01))
        self.assertEqual(policy.choose(3), 3)  # under the switching margin
        for _ in range(2):
            policy.observe(Sample(3, 10, (1, 0, 0), 11, 1.01))
        self.assertEqual(policy.choose(3), 0)
        for _ in range(2):
            policy.observe(Sample(3, 10, (8, 7, 5), 30, 1.01))
        self.assertEqual(policy.choose(0), 3)

    def test_overlap_excludes_unreached_rows_but_scores_whole_block(self):
        from muse_glimmer.dflash.overlap_report import summarize

        row = dict(p=[.25, .5, 0], q=[.5, .25, .2], accepted=1,
                   agreement=[.75, .75, .5], coverage=[1, 1, .75],
                   untruncated_q_overlap={'0.6': [.7, .7, .6]})
        report = summarize([row])
        self.assertEqual(report['estimated_serial'], 2)
        self.assertEqual(report['estimated_block'], 2.5)
        self.assertEqual([p['accepted'] for p in report['positions']], [1, 0])

    def test_matched_comparison(self):
        rows = [dict(host='lab', boot_tag='lab-a', warmup=i == 0, round=i, width=k, case='long', effort='low',
                     request_sha256='same', cooldown={'max_c_exclusive': 60},
                     steps=10, accepted_per_position=[0] * k, advanced=10, decode_s=0.5 if k == 5 else 1)
                for i in range(4) for k in WIDTHS]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.jsonl'
            def compare():
                path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
                return bench.compare([path])
            self.assertEqual(compare()[0]['recommended_width'], 5)
            for key, value in (('warmup', False), ('round', 1), ('request_sha256', 'other'),
                               ('host', 'other'), ('boot_tag', 'lab-b'), ('cooldown', {'max_c_exclusive': 68})):
                original = rows[0][key]
                rows[0][key] = value
                with self.assertRaises(ValueError):
                    compare()
                rows[0][key] = original
            rows[-1]['request_sha256'] = 'other'
            with self.assertRaises(ValueError):
                compare()
            rows.pop()
            with self.assertRaises(ValueError):
                compare()


if __name__ == '__main__':
    unittest.main()
