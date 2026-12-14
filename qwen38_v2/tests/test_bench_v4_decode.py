"""Offline checks for the drained-replica benchmark; no model or NPU needed."""
import hashlib
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from qwen38_v2.tests import bench_v4_decode as bench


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
