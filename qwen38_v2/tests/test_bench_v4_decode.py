"""Offline checks for the drained-replica benchmark; no model or NPU needed."""
import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from qwen38_v2.tests import bench_v4_decode as bench
from qwen38_v2.tests.bench_v5_pairs import check_pair


def metrics(finished, steps, accepted, running=0):
    values = {bench.FINISHED: finished, bench.DRAFTS: steps, bench.ACCEPTED: accepted,
              'num_requests_running': running, 'num_requests_waiting': 0}
    return io.BytesIO(''.join(f'vllm:{key}{{engine="0"}} {v}\n' for key, v in values.items()).encode())


def stream(done=True):
    events = [
        {'choices': [{'delta': {'role': 'assistant'}}]},
        {'choices': [{'delta': {'reasoning': '甲', 'content': '乙'}}]},
        {'choices': [{'delta': {'content': '丙'}}]},
        {'choices': [], 'usage': {'prompt_tokens': 50, 'completion_tokens': 8}},
    ]
    rows = [f'data: {json.dumps(e)}\n' for e in events]
    if done:
        rows.append('data: [DONE]\n')
    return io.BytesIO(''.join(rows).encode())


class DecodeBenchmark(unittest.TestCase):
    def test_single_request(self):
        output = io.StringIO()
        with patch.object(bench.urllib.request, 'urlopen', side_effect=[metrics(5, 11, 20), metrics(6, 13, 25)]), \
                patch.object(bench.suite, '_post', return_value=stream()), \
                patch.object(bench.time, 'perf_counter', side_effect=[0, 1, 1.25]), redirect_stdout(output):
            bench.run('http://test', 'short', {'messages': []}, 8, 1, 0.6, False)
        r = json.loads(output.getvalue())
        self.assertEqual((r['ttft'], r['decode_s'], r['ms_step'], r['tps']), (1, 0.25, 125, 28))
        self.assertEqual(r['sha256'], hashlib.sha256('甲乙丙'.encode()).hexdigest())

    def test_acceptance_by_position(self):
        def snapshot(finished, steps, accepted, counts):
            lines = metrics(finished, steps, accepted).read()
            for i, n in enumerate(counts):
                lines += (f'vllm:spec_decode_num_accepted_tokens_per_pos_total'
                          f'{{engine="0",position="{i}"}} {n}\n').encode()
            return io.BytesIO(lines)

        for counts in ([2, 2, 1, 0, 0, 0, 0], [2, 1, 2, 0, 0, 0, 0], [2, 2, 0, 0, 0, 0, 0]):
            base = [10, 7, 5, 3, 3, 1, 0]
            after = [a + b for a, b in zip(base, counts)]
            stats = [snapshot(4, 10, 29, base), snapshot(5, 12, 34, after)]
            with patch.object(bench.urllib.request, 'urlopen', side_effect=stats), \
                    patch.object(bench.suite, '_post', return_value=stream()), \
                    patch.object(bench.time, 'perf_counter', side_effect=[0, 1, 1.25]), redirect_stdout(io.StringIO()):
                if counts[2] == 1:
                    r = bench.run('http://test', 'short', {'messages': []}, 8, 1, 0.6, False)
                    self.assertEqual(r['accepted_per_pos'], counts)
                else:
                    with self.assertRaisesRegex(ValueError, 'inconsistent'):
                        bench.run('http://test', 'short', {'messages': []}, 8, 1, 0.6, False)

    def test_pair_cache_bounds(self):
        first = dict(prompt=100000, cached=97952, seed=42, temperature=.6, output=192)
        repeat = dict(first, cached=99840)
        check_pair(first, repeat)
        for bad in (dict(repeat, seed=1), first, dict(repeat, cached=100000)):
            with self.assertRaises(ValueError):
                check_pair(first, bad)
        with self.assertRaises(ValueError):
            check_pair(repeat, repeat)

    def test_no_overlapping_work(self):
        with patch.object(bench.urllib.request, 'urlopen', return_value=metrics(5, 0, 0, running=1)):
            with self.assertRaisesRegex(ValueError, 'not idle'):
                bench.counters('http://test')
        with patch.object(bench.urllib.request, 'urlopen', side_effect=[metrics(0, 0, 0), metrics(2, 2, 5)]), \
                patch.object(bench.suite, '_post', return_value=stream()):
            with self.assertRaisesRegex(ValueError, 'other requests'):
                bench.run('http://test', 'long', {'prompt': 'test'}, 8, 1, 0.6, False)

    def test_stop_profiler_on_broken_stream(self):
        replies = [io.BytesIO(), stream(done=False), io.BytesIO()]
        with patch.object(bench.urllib.request, 'urlopen', return_value=metrics(0, 0, 0)), \
                patch.object(bench.suite, '_post', side_effect=replies) as post:
            with self.assertRaisesRegex(ValueError, 'missing SSE terminator'):
                bench.run('http://test', 'trace', {'prompt': 'test'}, 8, 1, 0.6, True)
        self.assertEqual([c.args[1] for c in post.call_args_list],
                         ['/start_profile', '/v1/completions', '/stop_profile'])
