import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from muse_glimmer import bench_routes as routes
from muse_glimmer.bench_routes import cold
from muse_glimmer.cooldown import CooldownResult
from muse_glimmer.prefill import Limits, Segment, candidates


def evidence(plan, session):
    names = 'AC' if len(plan) == 2 else 'ABC'
    return ['[Muse wave] ' + json.dumps(dict(session=session, role=role, rank=r, layers=52,
            start=s.start, rows=s.end - s.start, wait_s=r / 10, elapsed_s=2))
            for s, role in zip(plan, names) for r in range(4)]


class RoutesTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / 'merged.log'
        self.log.touch()
        self.argv = ['bench_routes', '--isolated-host', 'D', '--reserved', 'S', '--helper', 'A',
                     '--port', '18004', '--gateway', '18005', '--helper-port', '19004', '--log', str(self.log),
                     '--model', 'muse', '--efforts', 'low', '--page', '128', '--lengths', '8000']
        self.body = dict(model='muse', reasoning_effort='low', max_tokens=2048, **cold.SAMPLING)
        self.row = dict(text='123,456,789', finish_reason='stop', tool_calls=[], first_event_s=4,
                        first_content_s=8, usage=dict(prompt_tokens=8000, completion_tokens=11))
        self.gate = CooldownResult(True, 'now', {'local': dict.fromkeys(range(4), 55)}, 0, 1, None)
        self.order = []
        self.plans = candidates(8000, decoder='D', helpers=['A', 'B'], reserved='S', limits=Limits(128))

    def execute(self, *, fallback=None, bad=False, triple=False, extra=()):
        plan = self.plans[3 if triple else 1]
        if triple:
            extra = [*extra, '--helper', 'B', '--helper-port', '19005']

        def post(port, body, *, wave):
            self.assertTrue(wave)
            self.assertEqual(body, dict(self.body, cache_salt=body['cache_salt']))
            index = self.order.count(port)
            self.order.append(port)
            session = None if index == fallback else f'{index:032x}'
            if session:
                self.log.write_text('\n'.join(evidence(plan, session)))
            return dict(self.row, session=session, first_content_s=100 if not index else 5)

        def single(port, *_):
            self.order.append(port)
            return dict(self.row, queue_s=0.1, kv_wait_s=0, prefill_s=3, mode='single')

        counters = []
        for i in range(4):
            used = [int(i != fallback or s.host == 'D') for s in plan]
            after = [{cold.COUNT: n, cold.COMPUTED: s.end * n, cold.QUEUE: .1 * n, cold.PREFILL: 3 * n,
                      'num_preemptions_total': 0, 'prompt_tokens_cached_total': int(bad),
                      'request_success_total': n} for s, n in zip(plan, used)]
            counters.extend([dict.fromkeys(after[0], 0)] * len(plan) + after)
        with patch.object(sys, 'argv', [*self.argv, *extra]), redirect_stdout(io.StringIO()) as out, \
                patch('socket.gethostname', return_value='D'), patch.object(cold, 'run', side_effect=single), \
                patch.object(cold, 'calibrate', return_value=(self.body, self.row['text'])) as cal, \
                patch.object(cold, 'snapshot', side_effect=counters), \
                patch.object(routes, 'wait_until_cool', return_value=self.gate) as gate, \
                patch.object(routes, 'stream', side_effect=post):
            routes.main()
        cal.assert_called_once()
        for call in gate.call_args_list:
            self.assertEqual(call.kwargs['peers'], [s.host for s in plan[:-1]])
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_interleaved_cold_routes_exclude_warmup_and_do_not_add_prefixes(self):
        for triple in (False, True):
            self.order.clear()
            rows = self.execute(triple=triple)
            self.assertEqual(self.order, [18004, 18005, 18005, 18004] * 2)
            self.assertEqual(sum(row['warmup'] for row in rows[:-1]), 2)
            self.assertEqual(rows[-1]['best_hosts'], 3 if triple else 2)
            self.assertEqual(rows[-1]['gain_s'], 3)
            self.assertEqual(rows[1]['kv_wait_s'], 0.3)
            self.assertTrue(all(r['new'] == 8000 for r in rows[:-1] if r['mode'] == 'collaborative'))

    def test_any_fallback_including_warmup_disqualifies_entire_route(self):
        for i in (0, 2):
            self.order.clear()
            rows = self.execute(fallback=i)
            self.assertEqual(sum(r['mode'] == 'single_fallback' for r in rows[:-1]), 1)
            self.assertTrue(rows[-1]['fallback'])
            self.assertEqual(rows[-1]['best_hosts'], 1)
            self.assertEqual(list(rows[-1]['median_s']), ['1'])

    def test_gain_threshold_and_unsupported_tail(self):
        self.assertEqual(self.execute(extra=['--min-gain-s', '3'])[-1]['best_hosts'], 1)
        self.order.clear()
        summary = self.execute(extra=['--lengths', '13849'])[-1]
        self.assertTrue(summary['skipped'])
        self.assertEqual(self.order, [18004] * 4)

    def test_wave_only_preserves_checks_without_admitting_a_route(self):
        rows = self.execute(triple=True, extra=['--wave-only'])
        self.assertEqual(self.order, [18005] * 4)
        self.assertEqual([r['warmup'] for r in rows[:-1]], [True, False, False, False])
        self.assertEqual(list(rows[-1]['median_s']), ['3'])
        self.assertIsNone(rows[-1]['best_hosts'])
        self.assertIsNone(rows[-1]['gain_s'])
        self.order.clear()
        with self.assertRaisesRegex(ValueError, 'supported layout'):
            self.execute(extra=['--wave-only', '--lengths', '13849'])
        self.assertEqual(self.order, [])

    def test_bad_ranks_or_counter(self):
        plan, session = self.plans[1], 'a' * 32
        logs = evidence(plan, session)
        for bad in (logs[:-1], logs + [logs[0]], [s.replace('52', '51') for s in logs],
                    evidence(self.plans[3], session), evidence(plan, 'b' * 32)):
            with self.assertRaises(ValueError):
                routes.check_ranks(session, plan, bad)
        with self.assertRaisesRegex(ValueError, 'prompt_tokens_cached_total'):
            self.execute(bad=True)

    def test_execution_switches_require_all_ranks_and_actual_layers(self):
        plan = (Segment('A', 0, 4736), Segment('B', 4736, 9344), Segment('D', 9344, 14000))
        session = 'b' * 32
        for enabled in (False, True):
            rows = [json.loads(line.split('[Muse wave] ')[1]) for line in evidence(plan, session)]
            for row in rows:
                c = row['role'] == 'C'
                row.update(stagger_tail=c and enabled, recv_ahead=c and not enabled,
                           stagger_layers=52 if not c or enabled else 0)

            def check():
                logs = ['[Muse wave] ' + json.dumps(r) for r in rows]
                routes.check_ranks(session, plan, logs, expect_stagger_tail=int(enabled),
                                   expect_recv_ahead=int(not enabled))

            check()
            for index, field, value in ((-1, 'stagger_layers', 51), (-2, 'stagger_tail', not enabled),
                                        (1, 'recv_ahead', True), (-3, 'recv_ahead', enabled)):
                with patch.dict(rows[index], {field: value}), self.assertRaises(ValueError):
                    check()
        with self.assertRaisesRegex(ValueError, 'stagger_tail'):
            self.execute(extra=['--wave-only', '--expect-stagger-tail', '0', '--expect-recv-ahead', '0'])

    def test_historical_20k_is_not_dynamic_evidence(self):
        fixture = Path(__file__).parent / 'fixtures/wave_20k.jsonl'
        logs = ['[Muse wave] ' + s for s in fixture.read_text().splitlines()]
        fixed = (Segment('A', 0, 6912), Segment('B', 6912, 13824), Segment('D', 13824, 20000))
        waits = routes.check_ranks('a' * 32, fixed, logs)
        self.assertEqual(len(waits['D']), 4)
        dynamic = candidates(20000, decoder='D', helpers=['A', 'B'], reserved='S', limits=Limits(128))[1]
        with self.assertRaises(ValueError):
            routes.check_ranks('a' * 32, dynamic, logs)

    def test_isolation_and_cooldown_before_gateway(self):
        for extra in (['--reserved', 'A'], ['--gateway', '8000'], ['--reserved', 'D']):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.execute(extra=extra)
        self.gate = CooldownResult(False, '', {}, 0, 1, 'hot')
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertNotIn(18005, self.order)


if __name__ == '__main__':
    unittest.main()
