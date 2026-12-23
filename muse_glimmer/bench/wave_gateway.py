# SPDX-License-Identifier: Apache-2.0
"""Private single-slot lab adapter for a single OpenAI chat POST to three TP4s.

Run one helper per prefix host, and one loopback HTTP adapter on the terminal
host. The helper protocol accepts *only* bounded token prefixes for its own
role over the same authenticated channels as wave_wire. No general HTTP relay
is exposed to the LAN. Only use on isolated instances and synthetic prompts.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
from ipaddress import IPv4Address
import json
from pathlib import Path
import secrets
from struct import Struct
from time import monotonic

from muse_glimmer.csrc.wave_runtime import token_digest
from muse_glimmer.csrc.wave_wire import _link, _read, _write
from .bench_wave_20k import MODEL, prefix


_SIZE = Struct('!I')
_CHAT = '/v1/chat/completions'
_BACKEND = 18004


def eligible(payload):
    messages = payload.get('messages')
    return (payload.get('model') == MODEL and payload.get('n', 1) == 1
            and not any(k in payload for k in ('prompt_logprobs', 'truncate_prompt_tokens', 'chat_template',
                                               'documents', 'continue_final_message', 'add_generation_prompt',
                                               'add_special_tokens', 'prompt_embeds', 'structured_outputs',
                                               'response_format', 'reasoning_effort'))
            and isinstance(messages, list) and len(messages) > 0
            and all(isinstance(m, dict) and (isinstance(m.get('content'), str) or m.get('tool_calls'))
                    for m in messages))


def prepare(payload, parts):
    """Return the worker prompts only after tokenizing the complete request on C."""
    if not eligible(payload):
        return None
    fields = {k: payload[k] for k in ('messages', 'model', 'chat_template_kwargs', 'tools') if k in payload}
    conn = HTTPConnection('127.0.0.1', _BACKEND, timeout=30)
    try:
        conn.request('POST', '/tokenize', json.dumps(fields, ensure_ascii=False).encode(),
                     {'Content-Type': 'application/json'})
        with conn.getresponse() as resp:
            if resp.status != 200:
                return None
            ids = json.load(resp)['tokens']
    finally:
        conn.close()
    a, b, limit = parts
    tail = len(ids) - a - b
    if not 3072 <= tail <= limit or tail % 32:
        return None
    args = dict(muse_wave=secrets.token_hex(16), wave_a=token_digest(ids[:a]),
                wave_ab=token_digest(ids[:a + b]), wave_tail=tail)
    return args, (ids[:a], ids[:a + b])


def channel(cfg, index, server):
    return _link(cfg.hosts[2], cfg.hosts[index], cfg.control_port,
                 b'MuseWavePrefix/1/' + bytes([index]), cfg.key, server,
                 monotonic() + (900 if server else 10))


def serve_helper(cfg):
    i = 'AB'.index(cfg.role)
    count = sum(cfg.rows[:i + 1])
    while True:
        try:
            with channel(cfg, i, True) as sock:
                deadline = monotonic() + 40
                size, = _SIZE.unpack(_read(sock, _SIZE.size, deadline))
                if not 0 < size < 256000:
                    raise ValueError('invalid control frame length')
                request = json.loads(_read(sock, size, deadline))
                ids, opts = request['ids'], request['opts']
                if (len(ids) != count or not all(type(x) is int and x >= 0 for x in ids)
                        or set(opts) != {'muse_wave', 'wave_a', 'wave_ab', 'wave_tail'}
                        or opts['wave_a'] != token_digest(ids[:cfg.rows[0]])
                        or i == 1 and opts['wave_ab'] != token_digest(ids)):
                    raise ValueError('inconsistent prefix packet')
                n = prefix(_BACKEND, ids, opts)
                _write(sock, _SIZE.pack(n), deadline)
        except TimeoutError:
            continue
        except (OSError, ValueError, EOFError, KeyError, TypeError) as exc:
            print('helper request rejected:', type(exc).__name__, flush=True)


def dispatch(cfg, i, ids, opts):
    data = json.dumps(dict(ids=ids, opts=opts), separators=(',', ':')).encode()
    with channel(cfg, i, False) as sock:
        deadline = monotonic() + 40
        _write(sock, _SIZE.pack(len(data)) + data, deadline)
        if _read(sock, _SIZE.size, deadline) != _SIZE.pack(len(ids)):
            raise ValueError('helper did not acknowledge its prefix')


class Gateway(BaseHTTPRequestHandler):
    # HTTP/1.0 close-delimited responses allow unbuffered SSE relaying.
    def do_GET(self):
        if self.path not in ('/health', '/metrics', '/v1/models'):
            return self.send_error(404)
        self.relay(None)

    def do_POST(self):
        if self.path not in (_CHAT, '/tokenize'):
            return self.send_error(404)
        try:
            n = int(self.headers.get('Content-Length', '0'))
            if not 0 < n <= 32 << 20:
                return self.send_error(413)
            payload = json.loads(self.rfile.read(n))
            if not isinstance(payload, dict) or 'vllm_xargs' in payload:
                return self.send_error(400)
        except ValueError:
            return self.send_error(400)
        self.relay(payload)

    def relay(self, payload):
        cfg = self.server.cfg
        wave = prepare(payload, cfg.rows) if self.path == _CHAT else None
        conn = HTTPConnection('127.0.0.1', _BACKEND, timeout=1500)
        try:
            with ThreadPoolExecutor(2) as pool:
                helpers = []
                if wave:
                    opts, prompts = wave
                    payload['vllm_xargs'] = opts
                    helpers = [pool.submit(dispatch, cfg, i, ids, opts) for i, ids in enumerate(prompts)]
                body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
                conn.request(self.command, self.path, body, {'Content-Type': 'application/json'})
                with conn.getresponse() as resp:
                    for helper in helpers:
                        helper.result()
                    self.send_response(resp.status)
                    self.send_header('Content-Type', resp.getheader('Content-Type', 'application/json'))
                    if wave:
                        self.send_header('X-Muse-Wave', opts['muse_wave'])
                    self.end_headers()
                    while data := resp.read1(65536):
                        self.wfile.write(data)
        finally:
            conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=list('ABC'))
    parser.add_argument('--hosts', nargs=3, required=True)
    parser.add_argument('--rows', nargs=3, type=int, default=(6912, 6912, 6912))
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--control-port', type=int, default=18174)
    parser.add_argument('--port', type=int, default=18005)
    cfg = parser.parse_args()
    cfg.key = cfg.key_file.read_bytes()
    if (len(cfg.key) != 32 or cfg.key_file.stat().st_mode & 0o077
            or not all(IPv4Address(h).is_private and not IPv4Address(h).is_unspecified for h in cfg.hosts)
            or any(n % 128 or not 2048 <= n <= 8192 for n in cfg.rows[:2])
            or not 3072 <= cfg.rows[2] <= 8192):
        parser.error('expected private hosts, valid row limits and a private 32-byte key')
    if cfg.role != 'C':
        serve_helper(cfg)
    else:
        with HTTPServer(('127.0.0.1', cfg.port), Gateway) as server:
            server.cfg = cfg
            server.serve_forever()


if __name__ == '__main__':
    main()
