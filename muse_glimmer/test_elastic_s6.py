# SPDX-License-Identifier: Apache-2.0
"""Local unit and concurrency tests for Elastic S6 (gateway, router, helper RPC, patches)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
from time import monotonic, sleep
import unittest

from muse_glimmer.s6 import elastic_gateway as eg


REPO_ROOT = Path(__file__).resolve().parent.parent
S6_DIR = REPO_ROOT / 'muse_glimmer' / 's6'


class FakeBackendHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    def log_message(self, format, *args):
        return

    def do_GET(self):
        cfg = self.server.cfg
        if self.path == '/health':
            self.send_response(200)
            self.end_headers()
            return
        if self.path == '/v1/models':
            body = json.dumps({'data': [{'id': eg.MODEL}]}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == '/metrics':
            text = (
                '# HELP vllm:num_requests_running Number of running reqs\n'
                f'vllm:num_requests_running{{engine="0"}} {cfg["running"]}\n'
                f'vllm:num_requests_waiting{{engine="0"}} {cfg["waiting"]}\n'
                f'vllm:kv_cache_usage_perc{{engine="0"}} {cfg["kv_usage"]}\n'
            ).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/plain')
            self.end_headers()
            self.wfile.write(text)
            return
        self.send_error(404)

    def do_POST(self):
        cfg = self.server.cfg
        n = int(self.headers.get('Content-Length', '0'))
        payload = json.loads(self.rfile.read(n))
        if self.path == '/tokenize':
            text_len = eg.estimate_payload_bytes(payload)
            # Deterministic synthetic token count matching test prompt size.
            tok_count = payload.get('_force_tokens') or (13849 if text_len >= 12000 else max(32, text_len // 4))
            tokens = [(i * 17 + 5) % 40000 for i in range(tok_count)]
            body = json.dumps({
                'tokens': tokens,
                'count': len(tokens),
                'max_model_len': 150528,
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == '/v1/completions':
            cfg['completions_seen'].append(payload)
            sleep(cfg.get('prefix_delay_s', 0.01))
            body = json.dumps({
                'usage': {'prompt_tokens': len(payload['prompt']), 'completion_tokens': 1}
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == '/v1/chat/completions':
            cfg['chats_seen'].append(payload)
            is_wave = isinstance(payload.get('vllm_xargs'), dict) and 'muse_wave' in payload['vllm_xargs']
            if payload.get('stream'):
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                chunks = cfg.get('wave_chunks', 4) if is_wave else cfg.get('stream_chunks', 2)
                delay = cfg.get('wave_chunk_delay_s', 0.12) if is_wave else cfg.get('stream_delay_s', 0.01)
                first_delay = cfg.get('wave_prefill_delay_s', 0.03) if is_wave else 0.0
                if first_delay:
                    sleep(first_delay)
                try:
                    for idx in range(chunks):
                        ev = f'data: {json.dumps({"role": cfg["role"], "chunk": idx})}\n\n'.encode()
                        self.wfile.write(ev)
                        self.wfile.flush()
                        if idx == 0 and is_wave and cfg.get('first_chunk_event'):
                            cfg['first_chunk_event'].set()
                        if idx < chunks - 1:
                            sleep(delay)
                    self.wfile.write(b'data: [DONE]\n\n')
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    if cfg.get('disconnect_event'):
                        cfg['disconnect_event'].set()
                return
            body = json.dumps({
                'role': cfg['role'],
                'wave': is_wave,
                'choices': [{'message': {'content': f'ok-from-{cfg["role"]}'}}],
            }).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)


class FakeBackendServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, role: str, **overrides):
        self.cfg = {
            'role': role,
            'running': 0,
            'waiting': 0,
            'kv_usage': 0.05,
            'chats_seen': [],
            'completions_seen': [],
            **overrides,
        }
        super().__init__(('127.0.0.1', 0), FakeBackendHandler)
        self.thread = threading.Thread(target=self.serve_forever, daemon=True)
        self.thread.start()

    @property
    def port(self) -> int:
        return self.server_address[1]

    def close(self):
        self.shutdown()
        self.server_close()


class InProcessHelperClient:
    """Routes helper RPCs directly to FakeBackendServers for deterministic concurrency tests."""

    def __init__(self, backends: dict[str, FakeBackendServer]):
        self.backends = backends
        self.wave_prefix_calls: list[tuple[str, int, dict]] = []
        self.helper_done_events: dict[str, threading.Event] = {
            r: threading.Event() for r in backends
        }
        self.force_status: dict[str, dict] = {}

    def query_status(self, role: str, timeout: float = 3.0) -> dict:
        if role in self.force_status:
            return dict(self.force_status[role])
        return eg.fetch_local_status(self.backends[role].port, timeout=timeout)

    def dispatch_wave_prefix(self, role: str, ids: list[int], opts: dict, png=None) -> int:
        self.wave_prefix_calls.append((role, len(ids), dict(opts)))
        n = eg.run_wave_prefix(self.backends[role].port, ids, opts)
        self.helper_done_events[role].set()
        return n

    def open_chat_proxy(self, role: str, payload: dict):
        # Connect two local socketpairs so _relay_helper reads exact framed chunks!
        s_client, s_server = socket.socketpair()
        port = self.backends[role].port
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        conn = HTTPConnection('127.0.0.1', port, timeout=30)
        conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        resp = conn.getresponse()
        status = resp.status
        ctype = resp.getheader('Content-Type', 'application/json')

        def pump():
            try:
                while chunk := resp.read1(16384):
                    s_server.sendall(eg._SIZE.pack(len(chunk)) + chunk)
                s_server.sendall(eg._SIZE.pack(0))
            except OSError:
                pass
            finally:
                resp.close()
                conn.close()
                s_server.close()

        threading.Thread(target=pump, daemon=True).start()
        return s_client, status, ctype


def _wire_read_sock(sock, size: int, deadline: float) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        sock.settimeout(max(0.05, deadline - monotonic()))
        chunk = sock.recv(size - len(buf))
        if not chunk:
            raise EOFError('stream closed')
        buf.extend(chunk)
    return bytes(buf)


def _wire_write_sock(sock, data: bytes, deadline: float) -> None:
    sock.settimeout(max(0.05, deadline - monotonic()))
    sock.sendall(data)


class TestElasticParsingAndPolicy(unittest.TestCase):
    def test_parse_metrics_text(self):
        sample = """
# HELP vllm:num_requests_running running
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="Muse-Glimmer-1.5-30B"} 2.0
vllm:num_requests_waiting{engine="0",model_name="Muse-Glimmer-1.5-30B"} 1.0
vllm:kv_cache_usage_perc{engine="0",model_name="Muse-Glimmer-1.5-30B"} 0.375
"""
        parsed = eg.parse_metrics_text(sample)
        self.assertEqual(parsed['running'], 2)
        self.assertEqual(parsed['waiting'], 1)
        self.assertAlmostEqual(parsed['kv_usage'], 0.375)

    def test_select_wave_shift_auto_and_override(self):
        prev = os.environ.get('MUSE_WAVE_TAIL_ALIGNMENT')
        os.environ['MUSE_WAVE_TAIL_ALIGNMENT'] = '1'
        try:
            # ~14K auto selects 5,0
            shift14, rows14 = eg.select_wave_shift(13849, (6912, 6912, 6912))
            self.assertEqual(shift14, '5,0')
            self.assertEqual(sum(rows14), 13849)
            self.assertNotEqual(rows14[-1] % 32, 0)

            # ~20K auto selects 2,2
            shift20, rows20 = eg.select_wave_shift(20000, (6912, 6912, 6912))
            self.assertEqual(shift20, '2,2')
            self.assertEqual(rows20, (6912, 6912, 6176))

            # Mid range ~16.5K uses balanced unshifted
            shift16, rows16 = eg.select_wave_shift(16500, (6912, 6912, 6912))
            self.assertEqual(shift16, '')
            self.assertEqual(sum(rows16), 16500)

            # Explicit override works
            shift_ov, rows_ov = eg.select_wave_shift(13849, (6912, 6912, 6912), '2,0')
            self.assertEqual(shift_ov, '2,0')
            self.assertEqual(sum(rows_ov), 13849)

            # 2-node topology ignores 3-node shifts
            shift_ac, rows_ac = eg.select_wave_shift(11000, (6912, 6912))
            self.assertEqual(shift_ac, '')
            self.assertEqual(len(rows_ac), 2)
            self.assertEqual(sum(rows_ac), 11000)
        finally:
            if prev is None:
                os.environ.pop('MUSE_WAVE_TAIL_ALIGNMENT', None)
            else:
                os.environ['MUSE_WAVE_TAIL_ALIGNMENT'] = prev

    def test_sticky_table_lru_ttl_and_multiturn_keys(self):
        tbl = eg.StickyTable(max_entries=2, ttl_s=10.0)
        tbl.record(['k1'], 'C', now=100.0)
        tbl.record(['k2'], 'B', now=101.0)
        self.assertEqual(tbl.lookup(['k1'], now=102.0), 'C')  # refreshes k1
        tbl.record(['k3'], 'A', now=103.0)  # evicts k2 (LRU)
        self.assertIsNone(tbl.lookup(['k2'], now=104.0))
        self.assertEqual(tbl.lookup(['k1'], now=104.0), 'C')
        self.assertIsNone(tbl.lookup(['k1'], now=115.0))  # expired

        # Explicit cache_salt isolates sessions
        p_s1 = {'model': eg.MODEL, 'cache_salt': 'user-1', 'messages': [{'role': 'user', 'content': 'x' * 2000}]}
        p_s2 = {'model': eg.MODEL, 'cache_salt': 'user-2', 'messages': [{'role': 'user', 'content': 'x' * 2000}]}
        self.assertEqual(eg.extract_sticky_keys(p_s1), ['salt:user-1'])
        self.assertNotEqual(eg.extract_sticky_keys(p_s1), eg.extract_sticky_keys(p_s2))

        # Implicit multi-turn shares messages[:1] prefix fingerprint
        long_msg = {'role': 'user', 'content': 'context ' * 200}
        turn1 = {'model': eg.MODEL, 'messages': [long_msg]}
        turn2 = {'model': eg.MODEL, 'messages': [long_msg, {'role': 'assistant', 'content': 'ok'}, {'role': 'user', 'content': 'next?'}]}
        k1 = eg.extract_sticky_keys(turn1)
        k2 = eg.extract_sticky_keys(turn2)
        self.assertEqual(len(k1), 1)
        self.assertIn(k1[0], k2)

        # Short message does not generate prefix fingerprint
        short_p = {'model': eg.MODEL, 'messages': [{'role': 'user', 'content': 'hi'}]}
        self.assertEqual(eg.extract_sticky_keys(short_p), [])

    def test_pi_payload_eligibility_and_tools_bytes(self):
        pi_payload = {
            'model': 'meta-models/Muse-Glimmer-1.5-30B',
            'reasoning_effort': 'high',
            'tool_choice': None,
            'tools': [
                {'type': 'function', 'function': {'name': f'tool_{i}', 'description': 'd' * 300}}
                for i in range(25)
            ],
            'messages': [
                {'role': 'system', 'content': [{'type': 'text', 'text': 'system rules'}]},
                {'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}]},
            ],
        }
        self.assertIsNone(eg.ineligible_reason(pi_payload))
        self.assertTrue(eg.eligible(pi_payload))
        self.assertGreater(eg.estimate_payload_bytes(pi_payload), 6000)

        # Conflicting reasoning_effort still rejected cleanly
        bad = dict(pi_payload, chat_template_kwargs={'reasoning_effort': 'low'})
        self.assertEqual(eg.ineligible_reason(bad), 'reasoning_effort_conflict')
        self.assertFalse(eg.eligible(bad))


class TestElasticGatewayEndToEnd(unittest.TestCase):
    def setUp(self):
        self._prev_align = os.environ.get('MUSE_WAVE_TAIL_ALIGNMENT')
        os.environ['MUSE_WAVE_TAIL_ALIGNMENT'] = '1'
        self._orig_read = eg._wire_read
        self._orig_write = eg._wire_write
        self._orig_secure = eg._wire_secure
        eg._wire_read = _wire_read_sock
        eg._wire_write = _wire_write_sock
        eg._wire_secure = lambda raw, *a, **kw: raw

        self.c_first_chunk = threading.Event()
        self.c_disconnect = threading.Event()
        self.backend_a = FakeBackendServer('A', prefix_delay_s=0.02)
        self.backend_b = FakeBackendServer('B', prefix_delay_s=0.02)
        self.backend_c = FakeBackendServer(
            'C',
            wave_prefill_delay_s=0.04,
            wave_chunks=5,
            wave_chunk_delay_s=0.10,
            first_chunk_event=self.c_first_chunk,
            disconnect_event=self.c_disconnect,
        )
        self.helper_client = InProcessHelperClient({'A': self.backend_a, 'B': self.backend_b})
        self.router = eg.ElasticRouter(
            hosts=('192.168.1.15', '192.168.1.14', '192.168.1.16'),
            rows=(6912, 6912, 6912),
            helper_client=self.helper_client,
            backend_port=self.backend_c.port,
            min_wave_tokens=10000,
            max_slots=4,
        )
        self.gateway = eg.ElasticHTTPServer(('127.0.0.1', 0), eg.ElasticGatewayHandler, self.router)
        self.gw_port = self.gateway.server_address[1]
        self.gw_thread = threading.Thread(target=self.gateway.serve_forever, daemon=True)
        self.gw_thread.start()

    def tearDown(self):
        self.gateway.shutdown()
        self.gateway.server_close()
        self.router.close()
        self.backend_a.close()
        self.backend_b.close()
        self.backend_c.close()
        eg._wire_read = self._orig_read
        eg._wire_write = self._orig_write
        eg._wire_secure = self._orig_secure
        if self._prev_align is None:
            os.environ.pop('MUSE_WAVE_TAIL_ALIGNMENT', None)
        else:
            os.environ['MUSE_WAVE_TAIL_ALIGNMENT'] = self._prev_align

    def _post_chat(self, payload: dict) -> tuple[int, dict[str, str], bytes]:
        conn = HTTPConnection('127.0.0.1', self.gw_port, timeout=15)
        try:
            conn.request(
                'POST',
                '/v1/chat/completions',
                json.dumps(payload).encode('utf-8'),
                {'Content-Type': 'application/json'},
            )
            with conn.getresponse() as resp:
                hdrs = {k.lower(): v for k, v in resp.getheaders()}
                body = resp.read()
                return resp.status, hdrs, body
        finally:
            conn.close()

    def test_wave_instant_helper_release_and_sticky_turn2(self):
        long_prompt = 'A' * 14000
        turn1 = {
            'model': eg.MODEL,
            'messages': [{'role': 'user', 'content': long_prompt}],
            'max_tokens': 64,
            'stream': True,
            'cache_salt': 'sess-abc',
        }

        wave_done = threading.Event()
        wave_result = {}

        def run_wave():
            st, hdrs, body = self._post_chat(turn1)
            wave_result['status'] = st
            wave_result['headers'] = hdrs
            wave_result['body'] = body
            wave_done.set()

        t_wave = threading.Thread(target=run_wave, daemon=True)
        t_wave.start()

        # Wait for helpers A & B to finish AND C's first SSE chunk to arrive
        # (while C is still streaming its remaining 4 chunks ~0.4s!).
        self.assertTrue(self.helper_client.helper_done_events['A'].wait(timeout=3.0))
        self.assertTrue(self.helper_client.helper_done_events['B'].wait(timeout=3.0))
        self.assertTrue(self.c_first_chunk.wait(timeout=3.0))
        sleep(0.03)  # Allow gateway handler to process first chunk & release C reservation

        # Verify wave is still streaming decode on C, while A & B are ALREADY idle!
        self.assertFalse(wave_done.is_set(), 'Wave should still be streaming decode on C')
        status = self.router.snapshot_status()
        self.assertEqual(status['in_flight']['A'], 0)
        self.assertEqual(status['in_flight']['B'], 0)
        self.assertEqual(status['in_flight']['C'], 1)
        self.assertEqual(status['wave_reserved'], [])

        # Fire 2 concurrent short requests while C is still decoding the wave!
        # They MUST immediately route to idle B and A (not blocked on C)!
        short_payload_1 = {
            'model': eg.MODEL,
            'messages': [{'role': 'user', 'content': 'short question 1'}],
            'max_tokens': 32,
            'stream': False,
        }
        short_payload_2 = {
            'model': eg.MODEL,
            'messages': [{'role': 'user', 'content': 'short question 2'}],
            'max_tokens': 32,
            'stream': False,
        }
        with ThreadPoolExecutor(2) as ex:
            f1 = ex.submit(self._post_chat, short_payload_1)
            f2 = ex.submit(self._post_chat, short_payload_2)
            s1, h1, _ = f1.result(timeout=3.0)
            s2, h2, _ = f2.result(timeout=3.0)
        self.assertEqual((s1, s2), (200, 200))
        self.assertIn(h1['x-muse-route'], ('single-A', 'single-B'))
        self.assertIn(h2['x-muse-route'], ('single-A', 'single-B'))

        # Fire Turn 2 sharing cache_salt='sess-abc' -> MUST hit sticky C (skipping Wave)!
        turn2 = {
            'model': eg.MODEL,
            'messages': [
                {'role': 'user', 'content': long_prompt},
                {'role': 'assistant', 'content': 'answer'},
                {'role': 'user', 'content': 'follow up'},
            ],
            'max_tokens': 64,
            'stream': False,
            'cache_salt': 'sess-abc',
        }
        st2, hdrs2, _ = self._post_chat(turn2)
        self.assertEqual(st2, 200)
        self.assertEqual(hdrs2['x-muse-route'], 'single-C')
        self.assertEqual(hdrs2.get('x-muse-sticky'), '1')

        t_wave.join(timeout=5.0)
        self.assertEqual(wave_result['status'], 200)
        self.assertEqual(wave_result['headers']['x-muse-route'], 'wave-abc')
        self.assertIn('x-muse-wave', wave_result['headers'])

        # Verify helper completions received disposable wave-helper-<session> cache_salt!
        for backend in (self.backend_a, self.backend_b):
            self.assertEqual(len(backend.cfg['completions_seen']), 1)
            comp_req = backend.cfg['completions_seen'][0]
            self.assertTrue(comp_req['cache_salt'].startswith('wave-helper-'))

        # Verify C wave request kept recv_ahead off by default and set stagger_tail=1 (13849 tail % 32 != 0)
        wave_c_req = next(p for p in self.backend_c.cfg['chats_seen'] if 'vllm_xargs' in p)
        self.assertEqual(wave_c_req['vllm_xargs']['wave_shift'], '5,0')
        self.assertNotIn('wave_recv_ahead', wave_c_req['vllm_xargs'])
        self.assertEqual(wave_c_req['vllm_xargs']['wave_stagger_tail'], 1)

        # All slots back to 0!
        final = self.router.snapshot_status()
        self.assertEqual(final['in_flight'], {'A': 0, 'B': 0, 'C': 0})
        self.assertEqual(final['stats']['wave_succeeded'], 1)
        self.assertEqual(final['stats']['wave_fallback_sticky'], 1)

    def test_busy_helper_falls_back_to_single_node(self):
        # Simulate helper B busy on live /metrics -> MUST NOT dispatch wave!
        self.helper_client.force_status['B'] = {'ok': True, 'running': 1, 'waiting': 0, 'kv_usage': 0.2}
        long_prompt = 'B' * 14000
        st, hdrs, _ = self._post_chat({
            'model': eg.MODEL,
            'messages': [{'role': 'user', 'content': long_prompt}],
            'max_tokens': 32,
            'cache_salt': 'busy-fallback',
        })
        self.assertEqual(st, 200)
        self.assertEqual(hdrs['x-muse-route'], 'single-C')
        self.assertEqual(len(self.helper_client.wave_prefix_calls), 0)
        stats = self.router.snapshot_status()['stats']
        self.assertEqual(stats['wave_dispatched'], 0)
        self.assertEqual(stats['wave_fallback_busy'], 1)

    def test_untrusted_vllm_xargs_rejected_and_status_endpoint(self):
        st, _, _ = self._post_chat({
            'model': eg.MODEL,
            'messages': [{'role': 'user', 'content': 'hi'}],
            'vllm_xargs': {'muse_wave': '0' * 32},
        })
        self.assertEqual(st, 400)

        conn = HTTPConnection('127.0.0.1', self.gw_port, timeout=5)
        try:
            conn.request('GET', '/elastic/status')
            with conn.getresponse() as resp:
                self.assertEqual(resp.status, 200)
                data = json.load(resp)
                self.assertEqual(data['roles'], ['A', 'B', 'C'])
                self.assertEqual(data['max_slots'], 4)
        finally:
            conn.close()

    def test_sse_client_disconnect_aborts_backend_and_releases_slot(self):
        self.backend_c.cfg['stream_chunks'] = 20
        self.backend_c.cfg['stream_delay_s'] = 0.05
        conn = HTTPConnection('127.0.0.1', self.gw_port, timeout=5)
        conn.request(
            'POST',
            '/v1/chat/completions',
            json.dumps({
                'model': eg.MODEL,
                'messages': [{'role': 'user', 'content': 'stream me'}],
                'max_tokens': 64,
                'stream': True,
            }).encode(),
            {'Content-Type': 'application/json'},
        )
        resp = conn.getresponse()
        self.assertEqual(resp.status, 200)
        first = resp.read1(256)
        self.assertIn(b'data:', first)
        # Abruptly drop client connection mid-stream (close BOTH resp and conn!).
        resp.close()
        conn.close()
        deadline = monotonic() + 2.0
        while monotonic() < deadline and self.router.snapshot_status()['in_flight']['C'] != 0:
            sleep(0.02)
        self.assertEqual(self.router.snapshot_status()['in_flight']['C'], 0)
        self.assertTrue(self.c_disconnect.wait(timeout=1.0))


class TestElasticArtifacts(unittest.TestCase):
    def test_elastic_patch_and_lab_script_syntax(self):
        patch_path = S6_DIR / 'elastic.patch'
        lab_path = S6_DIR / 'elastic_lab.sh'
        abi_path = S6_DIR / 'check_elastic_abi.py'
        self.assertTrue(patch_path.is_file())
        self.assertTrue(lab_path.is_file())
        self.assertTrue(abi_path.is_file())

        text = patch_path.read_text()
        for target in (
            'muse_glimmer/scripts/launch_prod_muse.sh',
            'muse_glimmer/csrc/wave_runtime.py',
            'muse_glimmer/csrc/wave_schedule.py',
            'muse_glimmer/bench/bench_wave_20k.py',
        ):
            self.assertIn(f'+++ b/{target}', text)

        subprocess.run(['bash', '-n', str(lab_path)], check=True, timeout=5)
        subprocess.run(['python3', '-m', 'py_compile', str(S6_DIR / 'elastic_gateway.py'), str(abi_path)], check=True, timeout=5)

    def test_helper_server_rejects_bad_wave_digest(self):
        # Verify HelperServer._handle_wave_prefix rejects tampered wave_a digest.
        backend = FakeBackendServer('A')
        prev_align = os.environ.get('MUSE_WAVE_TAIL_ALIGNMENT')
        try:
            srv = eg.HelperServer(
                role='A',
                hosts=('127.0.0.1', '127.0.0.1', '127.0.0.1'),
                rows=(6912, 6912, 6912),
                key=secrets.token_bytes(32),
                control_port=0,
                backend_port=backend.port,
            )
            os.environ['MUSE_WAVE_TAIL_ALIGNMENT'] = '1'
            ids = [1] * 4608
            bad_opts = {
                'muse_wave': 'a' * 32,
                'wave_total': 13849,
                'wave_tail': 4633,
                'wave_a': '0' * 64,  # wrong digest!
                'wave_ab': '0' * 64,
            }
            with self.assertRaises(ValueError):
                srv._handle_wave_prefix(None, {'ids': ids, 'opts': bad_opts})
            srv.close()
        finally:
            if prev_align is None:
                os.environ.pop('MUSE_WAVE_TAIL_ALIGNMENT', None)
            else:
                os.environ['MUSE_WAVE_TAIL_ALIGNMENT'] = prev_align
            backend.close()


class TestElasticHelperRPC(unittest.TestCase):
    def setUp(self):
        self._prev_align = os.environ.get('MUSE_WAVE_TAIL_ALIGNMENT')
        os.environ['MUSE_WAVE_TAIL_ALIGNMENT'] = '1'
        self._orig_read = eg._wire_read
        self._orig_write = eg._wire_write
        self._orig_secure = eg._wire_secure
        eg._wire_read = _wire_read_sock
        eg._wire_write = _wire_write_sock
        eg._wire_secure = lambda raw, *a, **kw: raw

        self.backend_a = FakeBackendServer('A', running=0, waiting=0, kv_usage=0.12)
        self.key = secrets.token_bytes(32)
        self.helper_a = eg.HelperServer(
            role='A',
            hosts=('127.0.0.1', '127.0.0.1', '127.0.0.1'),
            rows=(6912, 6912, 6912),
            key=self.key,
            control_port=0,
            backend_port=self.backend_a.port,
        )
        port_a = self.helper_a.bind()
        self.helper_thread = threading.Thread(target=self.helper_a.serve_forever, daemon=True)
        self.helper_thread.start()
        self.client = eg.HelperClient(
            hosts=('127.0.0.1', '127.0.0.1', '127.0.0.1'),
            rows=(6912, 6912, 6912),
            key=self.key,
            control_port=port_a,
            helper_ports={'A': port_a},
        )

    def tearDown(self):
        self.helper_a.close()
        self.backend_a.close()
        eg._wire_read = self._orig_read
        eg._wire_write = self._orig_write
        eg._wire_secure = self._orig_secure
        if self._prev_align is None:
            os.environ.pop('MUSE_WAVE_TAIL_ALIGNMENT', None)
        else:
            os.environ['MUSE_WAVE_TAIL_ALIGNMENT'] = self._prev_align

    def test_concurrent_status_wave_prefix_and_chat_proxy_over_rpc(self):
        # 1. status RPC
        st = self.client.query_status('A')
        self.assertTrue(st['ok'])
        self.assertEqual(st['running'], 0)
        self.assertEqual(st['waiting'], 0)
        self.assertAlmostEqual(st['kv_usage'], 0.12)

        # 2. wave_prefix RPC with valid digest & shift
        ids = [(i * 7 + 3) % 30000 for i in range(13849)]
        shift, rows = eg.select_wave_shift(13849, (6912, 6912, 6912))
        opts = {
            'muse_wave': secrets.token_hex(16),
            'wave_total': 13849,
            'wave_tail': rows[2],
            'wave_shift': shift,
            'wave_a': eg.token_digest(ids[: rows[0]]),
            'wave_ab': eg.token_digest(ids[: rows[0] + rows[1]]),
        }
        n = self.client.dispatch_wave_prefix('A', ids[: rows[0]], opts)
        self.assertEqual(n, rows[0])
        self.assertEqual(
            self.backend_a.cfg['completions_seen'][-1]['cache_salt'],
            f"wave-helper-{opts['muse_wave']}",
        )

        # 3. Concurrent chat_proxy streaming (4 simultaneous requests + status probe)
        def do_proxy(idx: int) -> bytes:
            payload = {
                'model': eg.MODEL,
                'messages': [{'role': 'user', 'content': f'hello {idx}'}],
                'max_tokens': 16,
                'stream': True,
            }
            sock, status, ctype = self.client.open_chat_proxy('A', payload)
            try:
                self.assertEqual(status, 200)
                self.assertIn('text/event-stream', ctype)
                out = bytearray()
                while True:
                    sz, = eg._SIZE.unpack(_wire_read_sock(sock, 4, monotonic() + 10.0))
                    if sz == 0:
                        break
                    out.extend(_wire_read_sock(sock, sz, monotonic() + 10.0))
                return bytes(out)
            finally:
                sock.close()

        with ThreadPoolExecutor(5) as pool:
            futs = [pool.submit(do_proxy, i) for i in range(4)]
            st_fut = pool.submit(self.client.query_status, 'A')
            results = [f.result(timeout=5.0) for f in futs]
            st_mid = st_fut.result(timeout=5.0)
        self.assertTrue(st_mid['ok'])
        for raw in results:
            self.assertIn(b'[DONE]', raw)

        # 4. chat_proxy rejects untrusted vllm_xargs
        with self.assertRaises(RuntimeError):
            self.client.open_chat_proxy('A', {
                'model': eg.MODEL,
                'messages': [{'role': 'user', 'content': 'bad'}],
                'vllm_xargs': {'muse_wave': '0' * 32},
            })


if __name__ == '__main__':
    unittest.main()
