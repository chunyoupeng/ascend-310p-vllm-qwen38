import io
import json
import sys
import unittest
from contextlib import nullcontext
from unittest.mock import patch

from muse_glimmer import bench_session as bench
from muse_glimmer.cooldown import CooldownResult


class SessionTest(unittest.TestCase):
    def setUp(self):
        self.root = dict(model='muse', reasoning_effort='high', chat_template_kwargs={'reasoning_effort': 'high'},
                         messages=[dict(role='user', content='origin')], max_tokens=2048, **bench.SAMPLING)
        self.gate = CooldownResult(True, 'now', {'local': dict.fromkeys(range(4), 55)}, 0, 1, None)
        self.answer = '111111,222222,333333'
        self.argv = ['bench_session', '--isolated-host', 'lab', '--model', 'muse', '--port', '18004',
                     '--cases', 'text', '--efforts', 'high']
        self.call = dict(id='call-real', name='lookup_order', arguments='{"order_id": "GL-6251"}')

    def stats(self, cached=0, total=13849):
        return {bench.COUNT: 1, bench.COMPUTED: total - cached, bench.CACHED: cached,
                bench.QUEUE: 0.02, bench.PREFILL: 0.2, bench.TTFT_COUNT: 1, bench.TTFT: 0.3,
                'request_success_total': 1, 'num_preemptions_total': 0}

    def response(self, text, cached=0, total=13849, event=0.4):
        return dict(text=text, tool_calls=[], finish_reason='stop', first_event_s=event,
                    first_content_s=event + 1, usage=dict(prompt_tokens=total, completion_tokens=32,
                                                        prompt_tokens_details=dict(cached_tokens=cached)))

    def test_text_warmup_and_paired_controls(self):
        replies, counters = [], []
        for event in (100, 0.45, 0.4, 0.6):
            for i, text in enumerate([self.answer] + ['222223', '222222', '111111,900251,333333'] * 2):
                cached = 13824 if 1 <= i <= 3 else 0
                total = (13849, 13880, 13875, 20124, 13880, 13875, 20124)[i]
                replies.append(self.response(text, cached, total, event if cached else 8))
                counters.extend([dict.fromkeys(self.stats(), 0), self.stats(cached, total)])
        with patch.object(sys, 'argv', self.argv), patch.object(sys, 'stdout', new_callable=io.StringIO) as out, \
                patch.object(bench.socket, 'gethostname', return_value='lab'), \
                patch.object(bench, 'text_prompt', return_value=(self.root, self.answer)), \
                patch.object(bench, 'tokenize', side_effect=[[0]*n for n in (13849, 13880, 13875, 20124)] * 4), \
                patch.object(bench, 'wait_until_cool', return_value=self.gate) as gate, \
                patch.object(bench, 'snapshot', side_effect=counters), \
                patch.object(bench, 'stream', side_effect=replies) as post:
            bench.main()
        self.assertEqual(gate.call_count, 28)
        bodies = [call.args[1] for call in post.call_args_list]
        salts = [body.pop('cache_salt') for body in bodies]
        self.assertEqual(len(set(salts)), 16)
        for i in range(0, 28, 7):
            self.assertEqual(len(set(salts[i:i + 4])), 1)
            self.assertEqual(bodies[i + 1:i + 4], bodies[i + 4:i + 7])
            for branch in bodies[i + 1:i + 4]:
                self.assertEqual(branch['messages'][:-1], [*self.root['messages'],
                                                           dict(role='assistant', content=self.answer)])
        records = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r['warmup'] for r in records[:-1]], [True] * 7 + [False] * 21)
        self.assertEqual(records[1]['request_sha256'], records[4]['request_sha256'])
        self.assertEqual(records[1]['server_ttft_s'], 0.3)
        self.assertEqual(records[1]['tokenized_sha256'], records[4]['tokenized_sha256'])
        self.assertNotEqual(records[1]['tokenized_sha256'], records[2]['tokenized_sha256'])
        summary = records[-1]['summary']
        self.assertEqual(summary['short']['median_s']['first_event_s'], 0.45)
        self.assertEqual(summary['short']['median_s']['first_content_s'], 1.45)
        self.assertEqual(summary['short']['median_saved_s']['first_event_s'], 7.55)
        self.assertTrue(summary['short']['event_goal_met'])
        self.assertIsNone(summary['code']['event_goal_met'])
        self.assertEqual(summary['code']['median_new'], 6300)

    def test_hot_only_preserves_real_opening_and_omits_savings(self):
        replies = [dict(self.response(self.answer), cached=0, total=13849, phase='opening'),
                   dict(self.response('222223'), cached=13824, total=13884, phase='session'),
                   dict(self.response('222222'), cached=13824, total=13876, phase='session')]
        for row in replies:
            row.update(new=row['total'] - row['cached'], prefill_s=0.16, queue_s=0.01)
        with patch.object(bench, 'tokenize', side_effect=[[0]*n for n in (13849, 13884, 13876)]), \
                patch.object(bench, 'measure', side_effect=replies) as post:
            rows = bench.trial(18004, self.root, self.answer, 13849, 20080, hot_only=True)
        self.assertEqual(list(rows), ['opening', 'short', 'fork'])
        self.assertEqual(len({c.kwargs['salt'] for c in post.call_args_list}), 1)
        summary = bench.summarize([rows] * 3)
        self.assertNotIn('median_saved_s', summary['short'])
        self.assertTrue(summary['fork']['event_goal_met'])

    def test_real_tool_id_and_exact_length(self):
        root = dict(self.root, tools=[dict(type='function')], tool_choice='auto')
        opening = dict(self.response(''), finish_reason='tool_calls', tool_calls=[self.call], first_content_s=None)

        def tokenize(port, path, body):
            self.assertEqual(path, '/tokenize')
            self.assertEqual(body['tools'], root['tools'])
            self.assertNotIn('max_tokens', body)
            count = 13849 if len(body['messages']) == 1 else 13958 + body['messages'][-2]['content'].count(' data')
            result = dict(count=count, tokens=[0] * count, max_model_len=30000)
            return nullcontext((io.StringIO(json.dumps(result)), 0))

        counters = [v for s in (self.stats(), self.stats(13824, 20080), self.stats(0, 20080))
                    for v in (dict.fromkeys(s, 0), s)]
        replies = [opening, self.response('RX-825614', 13824, 20080), self.response('RX-825614', 0, 20080)]
        with patch.object(bench, 'request', side_effect=tokenize), \
                patch.object(bench, 'wait_until_cool', return_value=self.gate), \
                patch.object(bench, 'snapshot', side_effect=counters), \
                patch.object(bench, 'stream', side_effect=replies) as post:
            rows = bench.trial(18004, root, None, 13849, 20080)
        assistant, tool, _ = post.call_args.args[1]['messages'][1:]
        self.assertEqual(assistant['tool_calls'][0]['id'], self.call['id'])
        self.assertEqual(assistant['tool_calls'][0]['function']['arguments'], self.call['arguments'])
        self.assertEqual(tool['tool_call_id'], self.call['id'])
        self.assertEqual(tool['content'].count(' data'), 6122)
        self.assertEqual(rows['tool_reply']['total'], 20080)
        self.assertIsNone(bench.summarize([rows] * 3)['opening']['median_s']['first_content_s'])

    def test_cold_hit_mixed_traffic_or_bad_output_rejected(self):
        row = self.response(self.answer, 13824)
        tool = dict(row, finish_reason='tool_calls', tool_calls=[self.call])
        for phase, reply, stats in [('control', row, {}), ('session', row, {bench.COMPUTED: 24}),
                                    ('session', row, {bench.CACHED: 0, bench.COMPUTED: 13849}),
                                    ('session', row, {'request_success_total': 2}),
                                    ('session', row, {'num_preemptions_total': 1}),
                                    ('session', row, {bench.PREFILL: 1}),
                                    ('session', row, {bench.TTFT_COUNT: 2}),
                                    ('session', dict(row, text='wrong branch'), {}),
                                    ('session', dict(row, finish_reason='length'), {}),
                                    ('session', dict(tool, tool_calls=[dict(self.call, id='')]), {}),
                                    ('session', dict(tool, tool_calls=[dict(self.call, arguments='{}')]), {})]:
            with self.subTest(phase=phase, reply=reply, stats=stats), \
                    patch.object(bench, 'wait_until_cool', return_value=self.gate), \
                    patch.object(bench, 'snapshot', side_effect=[dict.fromkeys(self.stats(), 0),
                                                               {**self.stats(13824), **stats}]), \
                    patch.object(bench, 'stream', return_value=reply), self.assertRaises(ValueError):
                bench.measure(18004, self.root, None if reply['tool_calls'] else self.answer, 13849,
                              salt='a', phase=phase)

    def test_disjoint_branch_rejects_impossible_cache_hit(self):
        self.assertEqual(bench.prefix_bound([0, 1, 2], 3, [0, 1, 4, 5]), 2)
        self.assertEqual(bench.prefix_bound([0, 1], 1, [0, 1, 2, 3]), 3)
        ids = [[0] * 5, [0] * 7, [0, 0, 1, 2], [0] * 9]
        replies = [dict(self.response(self.answer), cached=0), dict(self.response('222223'), cached=5),
                   dict(self.response('222222'), cached=3)]
        with patch.object(bench, 'tokenize', side_effect=ids), patch.object(bench, 'measure', side_effect=replies), \
                self.assertRaisesRegex(ValueError, 'fork: cache hit'):
            bench.trial(18004, self.root, self.answer, 5, 10)

    def test_zero_reuse_is_recorded_not_counted_as_goal(self):
        with patch.object(bench, 'wait_until_cool', return_value=self.gate), \
                patch.object(bench, 'snapshot', side_effect=[dict.fromkeys(self.stats(), 0), self.stats()]), \
                patch.object(bench, 'stream', return_value=self.response(self.answer)):
            row = bench.measure(18004, self.root, self.answer, 13849, salt='s', phase='session')
        trials = [dict(short=row, short_cold=dict(row, phase='control'))] * 3
        summary = bench.summarize(trials)['short']
        self.assertEqual(summary['high_hit_rounds'], 0)
        self.assertIsNone(summary['event_goal_met'])
        self.assertEqual(summary['median_new'], 13849)

    def test_no_post_without_output_room_or_cooldown(self):
        tokenized = nullcontext((io.StringIO('{"count":2,"tokens":[1,2],"max_model_len":14000}'), 0))
        with patch.object(bench, 'request', return_value=tokenized), patch.object(bench, 'stream') as post:
            with self.assertRaises(ValueError):
                bench.trial(18004, self.root, self.answer, 13849, 20080)
            with patch.object(bench, 'wait_until_cool', return_value=CooldownResult(False, '', {}, 1, 1, 'hot')), \
                    self.assertRaises(RuntimeError):
                bench.measure(18004, self.root, self.answer, 13849, salt='a', phase='opening')
            post.assert_not_called()


if __name__ == '__main__':
    unittest.main()
