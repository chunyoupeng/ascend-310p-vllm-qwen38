# SPDX-License-Identifier: Apache-2.0
"""Concurrent elastic gateway and authenticated TLS helper daemon for Muse S6.

Supports multi-slot (B=4) concurrent serving with prefix caching across A/B/C
plus on-demand multi-machine Wave prefill for cold long prompts when all
participating TP4 nodes are idle. Helpers are released immediately after their
~3-4s prefill slice while C continues streaming decode.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import secrets
import socket
from struct import Struct
import threading
from time import monotonic
from typing import Any, Callable

from muse_glimmer.s6.layout import packet_rows, roles, split
from muse_glimmer.s6.wave_vision import (
    bind_image,
    bounds,
    image_id,
    png_digest,
    single_image,
)

try:
    from muse_glimmer.csrc.wave_runtime import token_digest as _token_digest
except ImportError:
    def _token_digest(ids) -> str:
        return hashlib.sha256(
            json.dumps(list(ids), separators=(',', ':')).encode()
        ).hexdigest()

try:
    from muse_glimmer.csrc.wave_wire import _read as _wire_read
    from muse_glimmer.csrc.wave_wire import _secure as _wire_secure
    from muse_glimmer.csrc.wave_wire import _write as _wire_write
except ImportError:
    _wire_read = None
    _wire_secure = None
    _wire_write = None

try:
    from muse_glimmer.bench.bench_wave_20k import MODEL as _DEFAULT_MODEL
    from muse_glimmer.bench.bench_wave_20k import prefix as _bench_prefix
except ImportError:
    _DEFAULT_MODEL = 'Muse-Glimmer-1.5-30B'
    _bench_prefix = None


MODEL = _DEFAULT_MODEL
ALLOWED_MODELS = frozenset({MODEL, 'meta-models/Muse-Glimmer-1.5-30B'})
_SIZE = Struct('!I')
_CHAT = '/v1/chat/completions'
_BACKEND = 18004
_MAX_FRAME = 32 << 20
_ROUTE_PREFIX = b'MuseElastic/1/'
_METRIC_LINE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)$'
)
_SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)
_TIE_ORDER = {'C': 0, 'B': 1, 'A': 2}


def token_digest(ids) -> str:
    return _token_digest(ids)


def _require_wire():
    if _wire_secure is None or _wire_read is None or _wire_write is None:
        raise RuntimeError('muse_glimmer.csrc.wave_wire is required for TLS RPC')
    return _wire_secure, _wire_read, _wire_write


def _send_json(sock, obj: dict, deadline: float, write_fn=None) -> None:
    writer = write_fn or _require_wire()[2]
    data = json.dumps(obj, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    if len(data) > _MAX_FRAME:
        raise ValueError('RPC frame exceeds maximum size')
    writer(sock, _SIZE.pack(len(data)) + data, deadline)


def _recv_json(sock, deadline: float, max_size: int = _MAX_FRAME, read_fn=None) -> dict:
    reader = read_fn or _require_wire()[1]
    size, = _SIZE.unpack(reader(sock, _SIZE.size, deadline))
    if not 0 < size <= max_size:
        raise ValueError(f'invalid RPC frame length: {size}')
    raw = reader(sock, size, deadline)
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError('expected JSON object RPC frame')
    return obj


def parse_metrics_text(text: str) -> dict[str, float | int]:
    """Parse running, waiting, and kv_usage gauges from vLLM /metrics text."""
    running = 0.0
    waiting = 0.0
    kv_usage = 0.0
    kv_seen = False
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        m = _METRIC_LINE.match(line)
        if not m:
            continue
        name, val_s = m.group(1), m.group(2)
        try:
            val = float(val_s)
        except ValueError:
            continue
        if name == 'vllm:num_requests_running':
            running += val
        elif name == 'vllm:num_requests_waiting':
            waiting += val
        elif name == 'vllm:kv_cache_usage_perc':
            kv_usage = max(kv_usage, val)
            kv_seen = True
        elif name == 'vllm:gpu_cache_usage_perc' and not kv_seen:
            kv_usage = max(kv_usage, val)
    return {
        'running': int(round(running)),
        'waiting': int(round(waiting)),
        'kv_usage': round(kv_usage, 6),
    }


def fetch_local_status(backend_port: int = _BACKEND, timeout: float = 2.5) -> dict[str, Any]:
    conn = HTTPConnection('127.0.0.1', backend_port, timeout=timeout)
    try:
        conn.request('GET', '/metrics')
        with conn.getresponse() as resp:
            body = resp.read().decode('utf-8', errors='replace')
            if resp.status != 200:
                return {'ok': False, 'error': f'HTTP {resp.status}'}
        parsed = parse_metrics_text(body)
        return {'ok': True, **parsed}
    except Exception as exc:
        return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
    finally:
        conn.close()


def run_wave_prefix(backend_port: int, ids: list[int], opts: dict) -> int:
    """Execute helper text prefix on local backend with disposable cache_salt."""
    if _bench_prefix is not None and backend_port == _BACKEND:
        return _bench_prefix(backend_port, ids, opts)
    body = dict(
        model=MODEL,
        prompt=ids,
        add_special_tokens=False,
        max_tokens=1,
        seed=6251,
        vllm_xargs=opts,
        **_SAMPLING,
    )
    if isinstance(opts, dict) and 'muse_wave' in opts:
        body['cache_salt'] = f"wave-helper-{opts['muse_wave']}"
    conn = HTTPConnection('127.0.0.1', backend_port, timeout=40)
    try:
        conn.request(
            'POST',
            '/v1/completions',
            json.dumps(body, separators=(',', ':')).encode('utf-8'),
            {'Content-Type': 'application/json'},
        )
        with conn.getresponse() as resp:
            if resp.status != 200:
                raise ValueError(f'helper backend returned HTTP {resp.status}')
            usage = json.load(resp)['usage']
    finally:
        conn.close()
    if usage['prompt_tokens'] != len(ids):
        raise ValueError('helper changed its input length')
    return usage['prompt_tokens']


def run_wave_image_prefix(backend_port: int, ids: list[int], opts: dict, url: str) -> int:
    """Execute helper B vision prefix with disposable cache_salt."""
    if png_digest(url) != opts['wave_image'].split(':')[0]:
        raise ValueError('image bytes do not match wave')
    part = dict(image_url=url, uuid=image_id(opts))
    args = dict(opts, wave_prefix_ids=json.dumps(ids, separators=(',', ':')))
    body = dict(
        model=MODEL,
        messages=[dict(role='user', content=[part])],
        max_tokens=1,
        seed=6251,
        vllm_xargs=args,
        cache_salt=f"wave-helper-{opts['muse_wave']}",
        **_SAMPLING,
    )
    conn = HTTPConnection('127.0.0.1', backend_port, timeout=40)
    try:
        conn.request(
            'POST',
            _CHAT,
            json.dumps(body, separators=(',', ':')).encode('utf-8'),
            {'Content-Type': 'application/json'},
        )
        with conn.getresponse() as resp:
            if resp.status != 200 or json.load(resp)['usage']['prompt_tokens'] != len(ids):
                raise ValueError('image helper rejected or changed the authenticated prefix')
    finally:
        conn.close()
    return len(ids)


ALLOWED_REASONING_EFFORTS = frozenset({'low', 'medium', 'high', 'xhigh'})


def _is_text_only_message(msg: Any) -> bool:
    if not isinstance(msg, dict):
        return False
    content = msg.get('content')
    if isinstance(content, str):
        return True
    if content is None:
        return bool(msg.get('tool_calls'))
    if isinstance(content, list):
        return all(
            isinstance(part, dict)
            and part.get('type') == 'text'
            and isinstance(part.get('text'), str)
            for part in content
        )
    return False


def ineligible_reason(payload: dict, image: dict | None = None) -> str | None:
    if payload.get('model') not in ALLOWED_MODELS:
        return 'model'
    if payload.get('n', 1) != 1:
        return 'n_gt_1'
    if any(
        k in payload
        for k in (
            'prompt_logprobs',
            'truncate_prompt_tokens',
            'chat_template',
            'documents',
            'continue_final_message',
            'add_generation_prompt',
            'add_special_tokens',
            'prompt_embeds',
            'structured_outputs',
            'response_format',
        )
    ):
        return 'unsupported_param'
    kwargs = payload.get('chat_template_kwargs')
    if 'reasoning_effort' in payload:
        effort = payload['reasoning_effort']
        if effort not in ALLOWED_REASONING_EFFORTS:
            return 'reasoning_effort'
        if kwargs is not None and (
            not isinstance(kwargs, dict)
            or (
                'reasoning_effort' in kwargs
                and kwargs['reasoning_effort'] != effort
            )
        ):
            return 'reasoning_effort_conflict'
    if payload.get('tool_choice') not in (None, 'auto'):
        return 'tool_choice'
    messages = payload.get('messages')
    if not isinstance(messages, list) or not messages:
        return 'messages'
    if image is None and not all(_is_text_only_message(m) for m in messages):
        return 'non_text_content'
    return None


def eligible(payload: dict, image: dict | None = None) -> bool:
    return ineligible_reason(payload, image) is None


def select_wave_shift(
    total: int, parts: tuple[int, ...], override: str = ''
) -> tuple[str, tuple[int, ...]]:
    """Select shift and validate split rows, falling back to unshifted balanced."""
    candidates: list[str] = []
    if override:
        candidates.append(override)
    elif len(parts) == 3:
        if 13500 <= total <= 15500:
            candidates.append('5,0')
        elif 18000 <= total <= 20500:
            candidates.append('2,2')
    candidates.append('')
    for shift in candidates:
        rows = split(total, parts, shift)
        if rows:
            return shift, rows
    return '', ()


def estimate_payload_bytes(payload: dict) -> int:
    messages = payload.get('messages')
    if not isinstance(messages, list):
        return 0
    total = 0
    tools = payload.get('tools')
    if tools:
        total += len(json.dumps(tools, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get('content')
        if isinstance(content, str):
            total += len(content.encode('utf-8', errors='ignore'))
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and isinstance(part.get('text'), str):
                    total += len(part['text'].encode('utf-8', errors='ignore'))
        if msg.get('tool_calls'):
            total += len(
                json.dumps(msg['tool_calls'], ensure_ascii=False, separators=(',', ':')).encode(
                    'utf-8', errors='ignore'
                )
            )
    return total


def extract_sticky_keys(payload: dict) -> list[str]:
    """Compute sticky affinity keys for prefix-cache-aware single-node routing."""
    salt = payload.get('cache_salt')
    if isinstance(salt, str) and salt:
        return [f'salt:{salt}']
    messages = payload.get('messages')
    if not isinstance(messages, list) or not messages:
        return []
    header = {
        'model': payload.get('model'),
        'tools': payload.get('tools'),
        'chat_template_kwargs': payload.get('chat_template_kwargs'),
    }
    keys: list[str] = []
    # Check longest shared prefix first (e.g., [sys, user1], then [user1]).
    for count in (2, 1):
        if len(messages) < count:
            continue
        prefix_msgs = messages[:count]
        raw = json.dumps(
            {'h': header, 'm': prefix_msgs},
            sort_keys=True,
            ensure_ascii=False,
            separators=(',', ':'),
        ).encode('utf-8')
        if len(raw) >= 512:
            keys.append('pfx:' + hashlib.sha256(raw).hexdigest()[:32])
    return keys


class StickyTable:
    """Thread-safe bounded LRU + TTL sticky affinity table."""

    def __init__(self, max_entries: int = 1024, ttl_s: float = 1800.0):
        self.max_entries = max(1, int(max_entries))
        self.ttl_s = max(1.0, float(ttl_s))
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[str, float]] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._entries.items() if exp <= now]
        for k in expired:
            del self._entries[k]

    def lookup(self, keys: list[str], now: float | None = None) -> str | None:
        if not keys:
            return None
        ts = monotonic() if now is None else now
        with self._lock:
            self._evict_expired(ts)
            for k in keys:
                entry = self._entries.get(k)
                if entry is not None:
                    role, exp = entry
                    if exp > ts:
                        self._entries.move_to_end(k)
                        return role
                    del self._entries[k]
        return None

    def record(self, keys: list[str], role: str, now: float | None = None) -> None:
        if not keys:
            return
        ts = monotonic() if now is None else now
        exp = ts + self.ttl_s
        with self._lock:
            self._evict_expired(ts)
            for k in keys:
                self._entries[k] = (role, exp)
                self._entries.move_to_end(k)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            self._evict_expired(monotonic())
            return len(self._entries)


@dataclass
class WavePlan:
    opts_helpers: dict[str, Any]
    opts_c: dict[str, Any]
    prompts: tuple[list[int], ...]
    png: str | None
    rows: tuple[int, ...]
    shift: str
    sticky_keys: list[str]
    payload_for_c: dict[str, Any]


def open_helper_tls(
    src_host: str,
    dst_host: str,
    control_port: int,
    index: int,
    key: bytes,
    timeout: float = 10.0,
):
    secure_fn, _, _ = _require_wire()
    deadline = monotonic() + timeout
    route = _ROUTE_PREFIX + bytes([index])
    raw = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if src_host and not IPv4Address(src_host).is_loopback:
            raw.bind((src_host, 0))
        raw.settimeout(timeout)
        raw.connect((dst_host, control_port))
        return secure_fn(raw, False, route, key, deadline)
    except BaseException:
        raw.close()
        raise


class HelperServer:
    """Concurrent authenticated TLS RPC server for helper roles A and B."""

    def __init__(
        self,
        role: str,
        hosts: tuple[str, ...],
        rows: tuple[int, ...],
        key: bytes,
        control_port: int = 18174,
        backend_port: int = _BACKEND,
        vision: bool = False,
        max_workers: int = 16,
    ):
        self.role = role
        self.hosts = tuple(hosts)
        self.rows = tuple(rows)
        self.key = key
        self.control_port = control_port
        self.backend_port = backend_port
        self.vision = vision
        self.index = 'AB'.index(role)
        self.allowed_peer = self.hosts[-1]
        self.bind_host = self.hosts[self.index]
        self.route = _ROUTE_PREFIX + bytes([self.index])
        self.fields = {'muse_wave', 'wave_a', 'wave_total', 'wave_tail'}
        if len(self.rows) == 3:
            self.fields.add('wave_ab')
        self._stop = threading.Event()
        self._listener: socket.socket | None = None
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix=f'elastic-helper-{role}'
        )

    def bind(self) -> int:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.bind_host, self.control_port))
        sock.listen(64)
        sock.settimeout(1.0)
        self._listener = sock
        self.control_port = sock.getsockname()[1]
        return self.control_port

    def serve_forever(self) -> None:
        if self._listener is None:
            self.bind()
        assert self._listener is not None
        try:
            while not self._stop.is_set():
                try:
                    raw, peer = self._listener.accept()
                except TimeoutError:
                    continue
                except OSError:
                    if self._stop.is_set():
                        break
                    raise
                if peer[0] != self.allowed_peer:
                    raw.close()
                    continue
                self._pool.submit(self._handle_conn, raw)
        finally:
            self.close()

    def stop(self) -> None:
        self._stop.set()
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass

    def close(self) -> None:
        self.stop()
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _handle_conn(self, raw: socket.socket) -> None:
        secure_fn, _, write_fn = _require_wire()
        sock = None
        try:
            sock = secure_fn(raw, True, self.route, self.key, monotonic() + 15.0)
            req = _recv_json(sock, monotonic() + 30.0)
            op = req.get('op')
            if op == 'status':
                st = fetch_local_status(self.backend_port)
                _send_json(sock, st, monotonic() + 10.0)
            elif op == 'wave_prefix':
                self._handle_wave_prefix(sock, req)
            elif op == 'chat_proxy':
                self._handle_chat_proxy(sock, req, write_fn)
            else:
                _send_json(sock, {'ok': False, 'error': 'unknown op'}, monotonic() + 5.0)
        except Exception as exc:
            if sock is not None:
                try:
                    _send_json(
                        sock,
                        {'ok': False, 'error': f'{type(exc).__name__}: {exc}'},
                        monotonic() + 2.0,
                    )
                except Exception:
                    pass
            print(
                f'[elastic-helper {self.role}] RPC error: {type(exc).__name__}: {exc}',
                flush=True,
            )
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            else:
                try:
                    raw.close()
                except OSError:
                    pass

    def _handle_wave_prefix(self, sock, req: dict) -> None:
        ids = req.get('ids')
        opts = req.get('opts')
        visual = self.vision and isinstance(opts, dict) and 'wave_image' in opts
        expected = self.fields | {'wave_image'} if visual else self.fields
        if not isinstance(opts, dict) or set(opts) - {'wave_shift'} != expected:
            raise ValueError('invalid control fields')
        rows = packet_rows(opts, self.rows)
        if (
            not isinstance(ids, list)
            or len(ids) != sum(rows[: self.index + 1])
            or not all(type(x) is int and x >= 0 for x in ids)
            or opts['wave_a'] != token_digest(ids[: rows[0]])
            or (self.index == 1 and opts['wave_ab'] != token_digest(ids))
        ):
            raise ValueError('inconsistent prefix packet')
        if visual:
            bounds(opts, rows)
        if visual and self.index == 1:
            n = run_wave_image_prefix(self.backend_port, ids, opts, req['png'])
        else:
            n = run_wave_prefix(self.backend_port, ids, opts)
        _send_json(sock, {'ok': True, 'prompt_tokens': n}, monotonic() + 10.0)

    def _handle_chat_proxy(self, sock, req: dict, write_fn) -> None:
        path = req.get('path')
        payload = req.get('payload')
        if path != _CHAT or not isinstance(payload, dict) or 'vllm_xargs' in payload:
            raise ValueError('invalid chat_proxy request')
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        conn = HTTPConnection('127.0.0.1', self.backend_port, timeout=1500)
        try:
            conn.request('POST', _CHAT, body, {'Content-Type': 'application/json'})
            with conn.getresponse() as resp:
                header = {
                    'ok': True,
                    'status': resp.status,
                    'content_type': resp.getheader('Content-Type', 'application/json'),
                }
                _send_json(sock, header, monotonic() + 30.0)
                while chunk := resp.read1(16384):
                    write_fn(sock, _SIZE.pack(len(chunk)) + chunk, monotonic() + 300.0)
                write_fn(sock, _SIZE.pack(0), monotonic() + 30.0)
        finally:
            conn.close()


class HelperClient:
    """Authenticated TLS client used by C gateway to talk to helpers A and B."""

    def __init__(
        self,
        hosts: tuple[str, ...],
        rows: tuple[int, ...],
        key: bytes,
        control_port: int = 18174,
        helper_ports: dict[str, int] | None = None,
    ):
        self.hosts = tuple(hosts)
        self.rows = tuple(rows)
        self.key = key
        self.control_port = control_port
        self.role_names = tuple(roles(self.rows))
        self.helper_ports = helper_ports or {}

    def _index(self, role: str) -> int:
        return self.role_names.index(role)

    def _port(self, role: str) -> int:
        return self.helper_ports.get(role, self.control_port)

    def _connect(self, role: str, timeout: float = 10.0):
        idx = self._index(role)
        return open_helper_tls(
            self.hosts[-1], self.hosts[idx], self._port(role), idx, self.key, timeout
        )

    def query_status(self, role: str, timeout: float = 3.0) -> dict[str, Any]:
        try:
            with self._connect(role, timeout=timeout) as sock:
                deadline = monotonic() + timeout
                _send_json(sock, {'op': 'status'}, deadline)
                return _recv_json(sock, deadline, max_size=65536)
        except Exception as exc:
            return {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}

    def dispatch_wave_prefix(
        self, role: str, ids: list[int], opts: dict, png: str | None = None
    ) -> int:
        frame: dict[str, Any] = {'op': 'wave_prefix', 'ids': ids, 'opts': opts}
        if role == 'B' and png is not None:
            frame['png'] = png
        with self._connect(role, timeout=10.0) as sock:
            deadline = monotonic() + 45.0
            _send_json(sock, frame, deadline)
            resp = _recv_json(sock, deadline, max_size=65536)
            if not resp.get('ok') or resp.get('prompt_tokens') != len(ids):
                raise ValueError(f'helper {role} wave_prefix failed: {resp}')
            return len(ids)

    def open_chat_proxy(self, role: str, payload: dict):
        sock = self._connect(role, timeout=10.0)
        try:
            _send_json(
                sock,
                {'op': 'chat_proxy', 'path': _CHAT, 'payload': payload},
                monotonic() + 30.0,
            )
            hdr = _recv_json(sock, monotonic() + 1500.0, max_size=65536)
            if not hdr.get('ok'):
                raise RuntimeError(f"helper {role} chat_proxy rejected: {hdr.get('error')}")
            return sock, int(hdr['status']), str(hdr.get('content_type', 'application/json'))
        except BaseException:
            sock.close()
            raise


class ElasticRouter:
    """Cluster-aware router: multi-slot prefix-sticky serving + on-demand Wave."""

    def __init__(
        self,
        hosts: tuple[str, ...],
        rows: tuple[int, ...],
        helper_client: Any,
        *,
        backend_port: int = _BACKEND,
        vision: bool = False,
        min_wave_tokens: int = 10000,
        max_slots: int = 4,
        shift_override: str = '',
        recv_ahead: bool = False,
        sticky_ttl: float = 1800.0,
        sticky_max: int = 1024,
        local_status_fn: Callable[[], dict[str, Any]] | None = None,
        tokenize_fn: Callable[[dict], dict | None] | None = None,
    ):
        self.hosts = tuple(hosts)
        self.rows = tuple(rows)
        self.roles = tuple(roles(self.rows))
        self.helpers = self.roles[:-1]
        self.helper_client = helper_client
        self.backend_port = backend_port
        self.vision = vision
        self.min_wave_tokens = max(1, int(min_wave_tokens))
        self.max_slots = max(1, int(max_slots))
        self.shift_override = shift_override
        self.recv_ahead = recv_ahead
        self.sticky = StickyTable(max_entries=sticky_max, ttl_s=sticky_ttl)
        self._local_status_fn = local_status_fn or (
            lambda: fetch_local_status(self.backend_port)
        )
        self._tokenize_fn = tokenize_fn or self._default_tokenize

        self._lock = threading.Lock()
        self._wave_lock = threading.Lock()
        self.in_flight: dict[str, int] = {r: 0 for r in self.roles}
        self.wave_reserved: set[str] = set()
        self.wave_active: bool = False
        self.stats: dict[str, Any] = {
            'total_requests': 0,
            'wave_dispatched': 0,
            'wave_succeeded': 0,
            'wave_failed': 0,
            'wave_fallback_busy': 0,
            'wave_fallback_sticky': 0,
            'wave_fallback_ineligible': 0,
            'ineligible_reasons': {},
            'sticky_hits': 0,
            'single_routed': {r: 0 for r in self.roles},
        }
        self._probe_pool = ThreadPoolExecutor(
            max_workers=max(4, len(self.roles) + 1), thread_name_prefix='elastic-probe'
        )

    def close(self) -> None:
        self._probe_pool.shutdown(wait=False, cancel_futures=True)

    def _record_ineligible(self, reason: str) -> None:
        with self._lock:
            self.stats['wave_fallback_ineligible'] += 1
            reasons = self.stats['ineligible_reasons']
            reasons[reason] = reasons.get(reason, 0) + 1

    def _default_tokenize(self, payload: dict) -> dict | None:
        fields: dict[str, Any] = {
            k: payload[k]
            for k in ('messages', 'model', 'chat_template_kwargs', 'tools')
            if k in payload
        }
        if 'reasoning_effort' in payload:
            ctk = dict(fields.get('chat_template_kwargs') or {})
            ctk.setdefault('reasoning_effort', payload['reasoning_effort'])
            fields['chat_template_kwargs'] = ctk
        conn = HTTPConnection('127.0.0.1', self.backend_port, timeout=30)
        try:
            conn.request(
                'POST',
                '/tokenize',
                json.dumps(fields, ensure_ascii=False).encode('utf-8'),
                {'Content-Type': 'application/json'},
            )
            with conn.getresponse() as resp:
                if resp.status != 200:
                    return None
                return json.load(resp)
        finally:
            conn.close()

    def _query_all_status(self) -> dict[str, dict[str, Any]]:
        futs = {'C': self._probe_pool.submit(self._local_status_fn)}
        for h in self.helpers:
            futs[h] = self._probe_pool.submit(self.helper_client.query_status, h)
        out = {}
        for r, fut in futs.items():
            try:
                out[r] = fut.result(timeout=4.0)
            except Exception as exc:
                out[r] = {'ok': False, 'error': f'{type(exc).__name__}: {exc}'}
        return out

    def try_acquire_wave(self, payload: dict) -> WavePlan | None:
        """Attempt non-blocking admission to multi-machine Wave prefill.

        Returns WavePlan with all nodes reserved and `_wave_lock` held, or None
        if the request should use normal single-node routing.
        """
        keys = extract_sticky_keys(payload)
        image = single_image(payload) if self.vision and len(self.rows) == 3 else None
        reason = ineligible_reason(payload, image)
        if reason is not None:
            self._record_ineligible(reason)
            return None

        if self.sticky.lookup(keys) is not None:
            with self._lock:
                self.stats['wave_fallback_sticky'] += 1
            return None

        if image is None and estimate_payload_bytes(payload) < self.min_wave_tokens // 2:
            self._record_ineligible('short_bytes')
            return None

        if not self._wave_lock.acquire(blocking=False):
            with self._lock:
                self.stats['wave_fallback_busy'] += 1
            return None

        reserved = False
        transferred = False
        try:
            with self._lock:
                if any(self.in_flight[r] > 0 or r in self.wave_reserved for r in self.roles):
                    self.stats['wave_fallback_busy'] += 1
                    return None
                for r in self.roles:
                    self.in_flight[r] += 1
                    self.wave_reserved.add(r)
                self.wave_active = True
                reserved = True

            statuses = self._query_all_status()
            for r in self.roles:
                st = statuses.get(r) or {}
                if not st.get('ok') or st.get('running', 1) > 0 or st.get('waiting', 1) > 0:
                    with self._lock:
                        self.stats['wave_fallback_busy'] += 1
                    return None

            tokenized = self._tokenize_fn(payload)
            if not isinstance(tokenized, dict):
                self._record_ineligible('tokenize_failed')
                return None
            ids = tokenized.get('tokens')
            if (
                not isinstance(ids, list)
                or tokenized.get('count') != len(ids)
                or not all(type(x) is int and x >= 0 for x in ids)
                or len(ids) < self.min_wave_tokens
            ):
                self._record_ineligible('short_tokens')
                return None

            shift_override = self.shift_override or os.getenv('MUSE_WAVE_SHIFT', '')
            shift, plan_rows = select_wave_shift(len(ids), self.rows, shift_override)
            raw_budget = payload.get('max_completion_tokens', payload.get('max_tokens'))
            budget = 4096 if raw_budget is None else raw_budget
            if (
                not plan_rows
                or type(budget) is not int
                or budget <= 0
                or len(ids) + budget > (tokenized.get('max_model_len') or 0)
            ):
                self._record_ineligible('budget_or_split')
                return None

            prompts = tuple(ids[: sum(plan_rows[:i])] for i in range(1, len(plan_rows)))
            opts_helpers: dict[str, Any] = dict(
                muse_wave=secrets.token_hex(16),
                wave_total=len(ids),
                wave_tail=plan_rows[-1],
            )
            if shift:
                opts_helpers['wave_shift'] = shift
            opts_helpers.update(
                {k: token_digest(p) for k, p in zip(('wave_a', 'wave_ab'), prompts)}
            )

            # Deep-copy so any vision image['uuid'] binding never mutates fallback payload.
            payload_c = json.loads(json.dumps(payload, ensure_ascii=False))
            png = None
            if image is not None:
                image_c = single_image(payload_c)
                if image_c is None or not bind_image(image_c, ids, plan_rows, opts_helpers):
                    self._record_ineligible('vision_bind_failed')
                    return None
                png = image_c['image_url']

            opts_c = dict(opts_helpers)
            if self.recv_ahead:
                opts_c['wave_recv_ahead'] = 1
            if plan_rows[-1] % 32 != 0 or os.getenv('MUSE_WAVE_STAGGER_TAIL') == '1':
                opts_c['wave_stagger_tail'] = 1
            if os.getenv('MUSE_WAVE_FENCE_TRACE') == '1':
                opts_c['wave_fence_trace'] = 1
            payload_c['vllm_xargs'] = opts_c

            with self._lock:
                self.stats['wave_dispatched'] += 1
            transferred = True
            return WavePlan(
                opts_helpers=opts_helpers,
                opts_c=opts_c,
                prompts=prompts,
                png=png,
                rows=plan_rows,
                shift=shift,
                sticky_keys=keys,
                payload_for_c=payload_c,
            )
        finally:
            if not transferred:
                if reserved:
                    with self._lock:
                        for r in self.roles:
                            self.in_flight[r] = max(0, self.in_flight[r] - 1)
                            self.wave_reserved.discard(r)
                        self.wave_active = False
                self._wave_lock.release()

    def release_helper_slot(self, role: str) -> None:
        with self._lock:
            self.wave_reserved.discard(role)
            self.in_flight[role] = max(0, self.in_flight[role] - 1)

    def finish_wave_prefill_on_c(self, ok: bool, sticky_keys: list[str]) -> None:
        with self._lock:
            self.wave_reserved.discard('C')
            self.wave_active = False
            if ok:
                self.stats['wave_succeeded'] += 1
            else:
                self.stats['wave_failed'] += 1
        if ok:
            self.sticky.record(sticky_keys, 'C')
        try:
            self._wave_lock.release()
        except RuntimeError:
            pass

    def release_c_decode_slot(self) -> None:
        with self._lock:
            self.wave_reserved.discard('C')
            self.in_flight['C'] = max(0, self.in_flight['C'] - 1)

    def acquire_single(self, payload: dict) -> tuple[str, bool, list[str]]:
        """Choose target node for normal single-node request and increment in_flight."""
        keys = extract_sticky_keys(payload)
        preferred = self.sticky.lookup(keys)
        with self._lock:
            candidates = [
                r
                for r in self.roles
                if r not in self.wave_reserved and self.in_flight[r] < self.max_slots
            ]
            sticky_hit = False
            if preferred in candidates:
                target = preferred
                sticky_hit = True
                self.stats['sticky_hits'] += 1
            elif candidates:
                target = min(candidates, key=lambda r: (self.in_flight[r], _TIE_ORDER[r]))
            else:
                non_reserved = [r for r in self.roles if r not in self.wave_reserved]
                pool = non_reserved or list(self.roles)
                target = min(pool, key=lambda r: (self.in_flight[r], _TIE_ORDER[r]))
            self.in_flight[target] += 1
            self.stats['single_routed'][target] += 1
            return target, sticky_hit, keys

    def release_single(self, role: str, ok: bool, sticky_keys: list[str]) -> None:
        if ok:
            self.sticky.record(sticky_keys, role)
        with self._lock:
            self.in_flight[role] = max(0, self.in_flight[role] - 1)

    def record_total_request(self) -> None:
        with self._lock:
            self.stats['total_requests'] += 1

    def snapshot_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                'roles': list(self.roles),
                'hosts': list(self.hosts),
                'rows': list(self.rows),
                'max_slots': self.max_slots,
                'min_wave_tokens': self.min_wave_tokens,
                'vision': self.vision,
                'in_flight': dict(self.in_flight),
                'wave_reserved': sorted(self.wave_reserved),
                'wave_active': self.wave_active,
                'sticky_entries': len(self.sticky),
                'stats': {
                    **self.stats,
                    'single_routed': dict(self.stats['single_routed']),
                    'ineligible_reasons': dict(self.stats['ineligible_reasons']),
                },
            }


class ElasticHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, router: ElasticRouter):
        self.router = router
        super().__init__(server_address, handler_cls)


class ElasticGatewayHandler(BaseHTTPRequestHandler):
    # HTTP/1.0 close-delimited responses allow immediate unbuffered SSE streaming.
    protocol_version = 'HTTP/1.0'

    def log_message(self, format: str, *args: Any) -> None:
        # Keep stdout clean for structured diagnostics.
        return

    def do_HEAD(self) -> None:
        if self.path not in ('/health', '/v1/models', '/ping', '/version'):
            self.send_error(404)
            return
        self._relay_local('HEAD', self.path, None, extra_headers={})

    def do_GET(self) -> None:
        if self.path == '/elastic/status':
            body = json.dumps(
                self.server.router.snapshot_status(), ensure_ascii=False, indent=2
            ).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path not in ('/health', '/metrics', '/v1/models', '/ping', '/version', '/load'):
            self.send_error(404)
            return
        self._relay_local(self.command, self.path, None, extra_headers={})

    def _read_request_body(self) -> bytes | None:
        te = (self.headers.get('Transfer-Encoding') or '').lower()
        if 'chunked' in te:
            chunks = bytearray()
            while True:
                line = self.rfile.readline(64)
                if not line:
                    raise ValueError('truncated chunked header')
                size = int(line.split(b';', 1)[0].strip(), 16)
                if size == 0:
                    while True:
                        trailer = self.rfile.readline(1024)
                        if not trailer or trailer in (b'\r\n', b'\n'):
                            break
                    break
                if len(chunks) + size > _MAX_FRAME:
                    return None
                data = self.rfile.read(size)
                if len(data) != size:
                    raise ValueError('truncated chunked body')
                chunks.extend(data)
                crlf = self.rfile.read(2)
                if crlf not in (b'\r\n', b'\n'):
                    raise ValueError('invalid chunk delimiter')
            return bytes(chunks)
        n = int(self.headers.get('Content-Length', '0'))
        if not 0 < n <= _MAX_FRAME:
            return None
        return self.rfile.read(n)

    def do_POST(self) -> None:
        if self.path not in (_CHAT, '/tokenize', '/detokenize', '/v1/completions'):
            self.send_error(404)
            return
        try:
            raw = self._read_request_body()
            if raw is None:
                self.send_error(413)
                return
            payload = json.loads(raw)
            if not isinstance(payload, dict) or 'vllm_xargs' in payload:
                self.send_error(400)
                return
        except ValueError:
            self.send_error(400)
            return

        if self.path != _CHAT:
            self._relay_local('POST', self.path, payload, extra_headers={})
            return

        router: ElasticRouter = self.server.router
        router.record_total_request()
        plan = router.try_acquire_wave(payload)
        if plan is not None:
            self._execute_wave(router, plan)
            return
        self._execute_single(router, payload)

    def _execute_wave(self, router: ElasticRouter, plan: WavePlan) -> None:
        route_label = 'wave-' + ''.join(router.roles).lower()
        released_helpers: set[str] = set()
        helper_lock = threading.Lock()
        prefill_finished = False

        def _release_one_helper(h_role: str) -> None:
            with helper_lock:
                if h_role in released_helpers:
                    return
                released_helpers.add(h_role)
            router.release_helper_slot(h_role)

        def _run_helper(h_role: str, ids: list[int]) -> int:
            try:
                return router.helper_client.dispatch_wave_prefix(
                    h_role, ids, plan.opts_helpers, plan.png
                )
            finally:
                # Instant helper release as soon as this helper's prefill returns!
                _release_one_helper(h_role)

        conn = HTTPConnection('127.0.0.1', router.backend_port, timeout=1500)
        try:
            with ThreadPoolExecutor(max_workers=max(1, len(router.helpers))) as pool:
                helper_futs = [
                    (h_role, pool.submit(_run_helper, h_role, ids))
                    for h_role, ids in zip(router.helpers, plan.prompts)
                ]
                body = json.dumps(plan.payload_for_c, ensure_ascii=False).encode('utf-8')
                conn.request('POST', _CHAT, body, {'Content-Type': 'application/json'})
                with conn.getresponse() as resp:
                    # Wait for helpers to complete all 52 layers and read the
                    # first response chunk so C's update_from_output has
                    # published prefix blocks before we release C & record sticky.
                    helper_err = None
                    for _, fut in helper_futs:
                        try:
                            fut.result(timeout=45.0)
                        except Exception as exc:
                            helper_err = exc
                    first_chunk = resp.read1(16384) if (resp.status == 200 and helper_err is None) else b''
                    ok = resp.status == 200 and helper_err is None
                    router.finish_wave_prefill_on_c(ok, plan.sticky_keys)
                    prefill_finished = True
                    if helper_err is not None:
                        raise helper_err
                    self.send_response(resp.status)
                    self.send_header(
                        'Content-Type', resp.getheader('Content-Type', 'application/json')
                    )
                    self.send_header('X-Muse-Route', route_label)
                    self.send_header('X-Muse-Wave', plan.opts_helpers['muse_wave'])
                    self.end_headers()
                    if first_chunk:
                        try:
                            self.wfile.write(first_chunk)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            return
                    while data := resp.read1(16384):
                        try:
                            self.wfile.write(data)
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            break
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            try:
                self.send_error(502, f'Wave execution failed: {type(exc).__name__}')
            except OSError:
                pass
        finally:
            conn.close()
            for h_role in router.helpers:
                _release_one_helper(h_role)
            if not prefill_finished:
                router.finish_wave_prefill_on_c(False, plan.sticky_keys)
            router.release_c_decode_slot()

    def _execute_single(self, router: ElasticRouter, payload: dict) -> None:
        target, sticky_hit, keys = router.acquire_single(payload)
        ok = False
        extra_headers = {'X-Muse-Route': f'single-{target}'}
        if sticky_hit:
            extra_headers['X-Muse-Sticky'] = '1'
        try:
            if target == 'C':
                status = self._relay_local('POST', _CHAT, payload, extra_headers=extra_headers)
                ok = status == 200
            else:
                status = self._relay_helper(router, target, payload, extra_headers=extra_headers)
                ok = status == 200
        finally:
            router.release_single(target, ok, keys)

    def _relay_local(
        self, method: str, path: str, payload: dict | None, extra_headers: dict[str, str]
    ) -> int:
        router: ElasticRouter = self.server.router
        conn = HTTPConnection('127.0.0.1', router.backend_port, timeout=1500)
        try:
            body = (
                json.dumps(payload, ensure_ascii=False).encode('utf-8')
                if payload is not None
                else None
            )
            headers = {'Content-Type': 'application/json'} if body is not None else {}
            conn.request(method, path, body, headers)
            with conn.getresponse() as resp:
                self.send_response(resp.status)
                self.send_header(
                    'Content-Type', resp.getheader('Content-Type', 'application/json')
                )
                for k, v in extra_headers.items():
                    self.send_header(k, v)
                self.end_headers()
                while data := resp.read1(16384):
                    try:
                        self.wfile.write(data)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        break
                return resp.status
        except (BrokenPipeError, ConnectionResetError):
            return 499
        except OSError:
            try:
                self.send_error(502, 'Local backend unavailable')
            except OSError:
                pass
            return 502
        finally:
            conn.close()

    def _relay_helper(
        self,
        router: ElasticRouter,
        target: str,
        payload: dict,
        extra_headers: dict[str, str],
    ) -> int:
        _, read_fn, _ = _require_wire()
        sock = None
        try:
            sock, status, content_type = router.helper_client.open_chat_proxy(target, payload)
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            for k, v in extra_headers.items():
                self.send_header(k, v)
            self.end_headers()
            while True:
                deadline = monotonic() + 300.0
                chunk_len, = _SIZE.unpack(read_fn(sock, _SIZE.size, deadline))
                if chunk_len == 0:
                    break
                if chunk_len > _MAX_FRAME:
                    raise ValueError('helper stream chunk too large')
                data = read_fn(sock, chunk_len, deadline)
                try:
                    self.wfile.write(data)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    break
            return status
        except (BrokenPipeError, ConnectionResetError):
            return 499
        except Exception as exc:
            try:
                self.send_error(502, f'Helper {target} proxy failed: {type(exc).__name__}')
            except OSError:
                pass
            return 502
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role', choices=list('ABC'))
    parser.add_argument('--vision', action='store_true', help='enable single-PNG ABC wave')
    parser.add_argument('--hosts', nargs='+', required=True)
    parser.add_argument('--rows', nargs='+', type=int, default=(6912, 6912, 6912))
    parser.add_argument('--key-file', type=Path, required=True)
    parser.add_argument('--control-port', type=int, default=18174)
    parser.add_argument('--bind', default='127.0.0.1', help='listen address for terminal gateway')
    parser.add_argument('--port', type=int, default=18005)
    parser.add_argument('--backend-port', type=int, default=_BACKEND)
    parser.add_argument('--min-wave-tokens', type=int, default=10000)
    parser.add_argument('--max-slots', type=int, default=4)
    parser.add_argument('--shift', default='')
    parser.add_argument('--no-recv-ahead', action='store_true')
    parser.add_argument('--sticky-ttl', type=float, default=1800.0)
    parser.add_argument('--sticky-max', type=int, default=1024)
    cfg = parser.parse_args()

    cfg.key = cfg.key_file.read_bytes()
    ips = [IPv4Address(h) for h in cfg.hosts]
    if (
        len(cfg.key) != 32
        or cfg.key_file.stat().st_mode & 0o077
        or not all(ip.is_private and not ip.is_unspecified for ip in ips)
        or len(set(cfg.hosts)) != len(cfg.hosts)
        or len(cfg.hosts) != len(cfg.rows)
        or cfg.role not in roles(tuple(cfg.rows))
    ):
        parser.error('expected private hosts, valid row limits and a private 32-byte key')

    if cfg.role != 'C':
        srv = HelperServer(
            role=cfg.role,
            hosts=tuple(cfg.hosts),
            rows=tuple(cfg.rows),
            key=cfg.key,
            control_port=cfg.control_port,
            backend_port=cfg.backend_port,
            vision=cfg.vision,
        )
        srv.serve_forever()
    else:
        recv_ahead = (not cfg.no_recv_ahead) and os.getenv('MUSE_WAVE_RECV_AHEAD', '0') == '1'
        client = HelperClient(
            hosts=tuple(cfg.hosts),
            rows=tuple(cfg.rows),
            key=cfg.key,
            control_port=cfg.control_port,
        )
        router = ElasticRouter(
            hosts=tuple(cfg.hosts),
            rows=tuple(cfg.rows),
            helper_client=client,
            backend_port=cfg.backend_port,
            vision=cfg.vision,
            min_wave_tokens=cfg.min_wave_tokens,
            max_slots=cfg.max_slots,
            shift_override=cfg.shift,
            recv_ahead=recv_ahead,
            sticky_ttl=cfg.sticky_ttl,
            sticky_max=cfg.sticky_max,
        )
        try:
            with ElasticHTTPServer((cfg.bind, cfg.port), ElasticGatewayHandler, router) as server:
                server.serve_forever()
        finally:
            router.close()


if __name__ == '__main__':
    main()
