import io
import itertools
import json
import socket
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

from qwen38_v2.tests import bench_v7_prefill as bench


class ColdPrefill(unittest.TestCase):
    def setUp(self):
        self.stats = {k: 0 for k in bench.METRICS}
        self.chats = []
        self.tokenized = []
        self.cache_hit = 0
        self.done = True
        self.answer = 'OK'
        self.error = {}
        # No listening port or network. Exercise http.client, including HTTP
        # chunk boundaries that don't align with the individual SSE lines.
        connection = patch('socket.create_connection', side_effect=self.connect)
        self.connect_mock = connection.start()
        self.addCleanup(connection.stop)

    def connect(self, address, *_):
        self.assertEqual(address, ('127.0.0.1', 18004))
        sock = Mock()
        sent = io.BytesIO()
        sock.sendall.side_effect = sent.write
        sock.recv.return_value = b'H'

        def reply(mode):
            sock.recv.assert_called_once_with(1, socket.MSG_PEEK)
            headers, data = sent.getvalue().split(b'\r\n\r\n', 1)
            path = headers.split()[1]
            raw = self.serve(path, json.loads(data) if data else None)
            out = b'HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n'
            for i in range(0, len(raw), 37):
                chunk = raw[i:i + 37]
                out += b'%x\r\n%s\r\n' % (len(chunk), chunk)
            return io.BufferedReader(io.BytesIO(out + b'0\r\n\r\n'))

        sock.makefile.side_effect = reply
        return sock

    @staticmethod
    def count(body):
        text = body['messages'][0]['content']
        records, end = text.split('END')
        padding = end.split('\n')[0]
        assert padding == ' data' * padding.count(' data')
        return 37 + 31 * records.count('节：') + padding.count(' data')

    def serve(self, path, body):
        if path == b'/metrics':
            # Include two label sets, a comment and unrelated metric.
            return ('# TYPE example counter\nvllm:example 1\n' + ''.join(
                f'vllm:{key}{{engine="0",model_name="test"}} {value}\nvllm:{key}{{engine="1"}} 0\n'
                for key, value in self.stats.items())).encode()
        if path == b'/tokenize':
            self.tokenized.append(body)
            return json.dumps(dict(count=self.count(body), max_model_len=32768)).encode()
        self.assertEqual(path, b'/v1/chat/completions')
        self.chats.append(body)
        prompt = self.count(body)
        changes = {**bench.COUNTS, bench.COMPUTED: prompt, bench.PREFILL + '_sum': 20,
                   bench.TTFT + '_sum': 21, bench.QUEUE + '_sum': 0.125, **self.error}
        for k, v in changes.items():
            self.stats[k] += v
        usage = dict(prompt_tokens=prompt, completion_tokens=2,
                     prompt_tokens_details={'cached_tokens': self.cache_hit})
        events = [dict(choices=[dict(delta=dict(role='assistant', content=''))]),
                  dict(choices=[dict(delta=dict(content=self.answer))]), dict(usage=usage, choices=[])]
        return (': ping\n\n' + ''.join('data: ' + json.dumps(event) + '\n\n' for event in events)
                + ('data: [DONE]\n\n' if self.done else '')).encode()

    def test_exact_chat_warmup_cold_and_three_clocks(self):
        out = io.StringIO()
        with patch('sys.argv', ['bench', '--rounds', '2']), redirect_stdout(out), \
                patch.object(bench, 'perf_counter', side_effect=itertools.count()):
            bench.main()
        rows = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual([r['warmup'] for r in rows], [True] + [False] * 4)
        self.assertEqual([r['prompt'] for r in rows], [512, 20000, 30000, 30000, 20000])
        self.assertEqual({c['seed'] for c in self.chats}, {6251})
        self.assertEqual(len({c['cache_salt'] for c in self.chats}), 5)
        self.assertEqual(len({r['prompt_sha256'] for r in rows}), 3)
        for row, chat in zip(rows, self.chats):
            self.assertEqual((row['http_first_byte_s'], row['first_sse_s'], row['first_content_s']), (1, 2, 3))
            self.assertEqual((row['server_ttft_s'], row['prefill_s'], row['queue_s']), (21, 20, .125))
            self.assertEqual(row['prefill_tps'], row['prompt'] / 20)
            self.assertTrue(row['answer_ok'])
            self.assertEqual((chat['temperature'], chat['top_p'], chat['top_k']), (.6, .95, 20))
            self.assertFalse(chat['chat_template_kwargs']['enable_thinking'])
            self.assertTrue(chat['stream'] and chat['stream_options']['include_usage'])
            self.assertIn({key: chat[key] for key in self.tokenized[0]}, self.tokenized)

    def test_wrong_answer_is_logged_and_aborts_trial(self):
        self.answer = 'wrong'
        out = io.StringIO()
        with patch('sys.argv', ['bench', '--warmup', '0']), redirect_stdout(out):
            with self.assertRaisesRegex(ValueError, 'expected OK for 20000'):
                bench.main()
        self.assertFalse(json.loads(out.getvalue())['answer_ok'])
        self.assertEqual(len(self.chats), 1)

    def test_reject_active_missing_or_nonfinite_metrics(self):
        for value in (1, float('nan'), float('inf'), None):
            self.stats[bench.IDLE[0]] = value
            if value is None:
                self.stats.pop(bench.IDLE[0])
            with self.subTest(value=value), self.assertRaises(ValueError):
                bench.snapshot(18004)

    def test_reject_spurious_cold_sample(self):
        body = bench.calibrate(18004, 20000, 8)
        for key, value in [(bench.IDLE[1], 1), (bench.COMPUTED, 19999), ('num_preemptions_total', 1),
                           ('prompt_tokens_cached_total', 1), (bench.TTFT + '_count', 2),
                           (bench.PREFILL + '_count', 0), (bench.QUEUE + '_sum', -1)]:
            self.stats = {k: 0 for k in bench.METRICS}
            self.error = {key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.run(18004, body, 20000, 8, 42)

    def test_reject_incomplete_stream_cached_usage_and_wrong_length(self):
        body = bench.calibrate(18004, 30000, 8)
        for self.done, self.cache_hit, length in [(False, 0, 30000), (True, 512, 30000), (True, 0, 29999)]:
            with self.assertRaises(ValueError):
                bench.run(18004, body, length, 8, 42)
        with self.assertRaisesRegex(ValueError, 'model limit'):
            bench.calibrate(18004, 32768, 8)

    def test_reject_production_ports_before_any_request(self):
        for port in ('8000', '8004', '8080', '18003'):
            with patch('sys.argv', ['bench', '--port', port]), redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                bench.main()
        self.connect_mock.assert_not_called()
