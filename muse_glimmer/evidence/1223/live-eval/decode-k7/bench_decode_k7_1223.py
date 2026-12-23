#!/usr/bin/env python3
"""Multi-task Decode benchmark for Muse-Glimmer-1.5-30B DFlash2 K=7 on ljsan3 (.15)."""
from __future__ import annotations

import http.client
import json
import math
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

HOST = '127.0.0.1'
PORT = 18004
MODEL = 'Muse-Glimmer-1.5-30B'
EFFORT = 'low'
WIDTH = 7
MAX_START_C = 68.0
ABORT_C = 80.0
TEMP_INTERVAL_S = 5.0

SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, seed=6251)

TASKS = {
    'zh': '请用中文向中学生解释变压器如何工作，举两个例子，写约四百字。',
    'code': '请用 Python 实现带过期时间和容量限制的 LRU 缓存，并给出测试与复杂度分析。',
    'long': '请用中文写一篇约一千五百字的技术报告，讨论长上下文服务的性能、可靠性和评估方法。',
    'tool': '请调用 lookup_order 查询订单 GL-6251 的物流状态。',
    'retrieval': '请根据上述背景资料，直接列出以下三项关键事实：1. 项目代号 2. 主节点端口 3. 验收负责人。',
}

FACTS = [
    ('start', '关键事实A：项目代号为 蓝鲸-7429。\n', '蓝鲸-7429'),
    ('mid', '关键事实B：主节点端口设置为 28419。\n', '28419'),
    ('end', '关键事实C：验收负责人是 周明远。\n', '周明远'),
]

TOOL = dict(
    type='function',
    function=dict(
        name='lookup_order',
        description='查询订单物流状态',
        parameters=dict(
            type='object',
            properties={'order_id': {'type': 'string'}},
            required=['order_id'],
        ),
    ),
)

# Matrix: (prompt_tokens, case, max_tokens, rounds_measured)
# Total runs per case = 1 warmup + rounds_measured
MATRIX = [
    (1024, 'code', 1024, 2),
    (1024, 'zh', 1024, 2),
    (1024, 'tool', 512, 2),
    (13849, 'retrieval', 512, 2),
    (13849, 'tool', 512, 2),
    (13849, 'zh', 1024, 2),
    (13849, 'code', 1024, 2),
    (13849, 'long', 1024, 2),
]

OUT_JSONL = Path('/tmp/decode_k7_1223_results.jsonl')
OUT_SUMMARY = Path('/tmp/decode_k7_1223_summary.json')

IDLE = ('num_requests_running', 'num_requests_waiting')
DECODE = 'request_decode_time_seconds_sum'
DECODE_COUNT = 'request_decode_time_seconds_count'
PREFILL = 'request_prefill_time_seconds_sum'
PREFILL_COUNT = 'request_prefill_time_seconds_count'
QUEUE = 'request_queue_time_seconds_sum'
SUCCESS = 'request_success_total'
CACHED = 'prompt_tokens_cached_total'
PREEMPT = 'num_preemptions_total'
KV_COMPUTED = 'request_prefill_kv_computed_tokens_sum'
DRAFTS = 'spec_decode_num_drafts_total'
PROPOSED = 'spec_decode_num_draft_tokens_total'
ACCEPTED = 'spec_decode_num_accepted_tokens_total'
POSITION = 'spec_decode_num_accepted_tokens_per_pos_total'
REQUIRED = {
    *IDLE, DECODE, DECODE_COUNT, PREFILL, PREFILL_COUNT, QUEUE,
    SUCCESS, CACHED, PREEMPT, KV_COMPUTED,
}

_HEADER = re.compile(r'\|\s*NPU\s+Name\s*\|\s*Health\s*\|\s*Power\(W\)\s+Temp\(C\)')
_CARD = re.compile(
    r'\|\s*(\d+)\s+310P3\s*\|\s*OK\s*\|\s*(?:NA|\d+(?:\.\d+)?)\s+'
    r'(\d+(?:\.\d+)?)(?=\s*\||\s+(?:NA\b|\d+\s*/))'
)


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_temps(timeout: float = 8.0) -> dict[str, float]:
    proc = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True, check=True, timeout=timeout)
    out = proc.stdout
    if not _HEADER.search(out):
        raise RuntimeError('unrecognized npu-smi header')
    cards: dict[str, float] = {}
    for line in out.splitlines():
        if not re.search(r'\b310P3\b', line):
            continue
        m = _CARD.match(line.strip())
        if not m:
            raise RuntimeError(f'unhealthy 310P3 or missing temp: {line}')
        bid, temp = m[1], float(m[2])
        if bid in cards or not 0 < temp < 150:
            raise RuntimeError(f'duplicate or invalid temp: {bid}={temp}')
        cards[bid] = temp
    if len(cards) != 4:
        raise RuntimeError(f'expected 4 NPUs, got {len(cards)}')
    return cards


def wait_until_cool(max_c: float = MAX_START_C, timeout: float = 600.0, interval: float = TEMP_INTERVAL_S) -> dict:
    t0 = time.monotonic()
    deadline = t0 + timeout
    polls = 0
    last_temps: dict[str, float] = {}
    while time.monotonic() < deadline:
        polls += 1
        temps = read_temps()
        last_temps = temps
        peak = max(temps.values())
        if peak >= ABORT_C:
            raise ThermalAbort(f'during cooldown peak={peak}C >= {ABORT_C}C temps={temps}')
        if peak < max_c:
            return dict(
                sampled_at=now_utc(),
                temps_c=temps,
                peak_c=peak,
                elapsed_s=round(time.monotonic() - t0, 3),
                polls=polls,
                max_c_exclusive=max_c,
            )
        print(f'[cooldown] poll={polls} peak={peak}C temps={temps} waiting<{max_c}C...', flush=True)
        time.sleep(min(interval, max(0.0, deadline - time.monotonic())))
    raise RuntimeError(f'cooldown timeout after {timeout}s, last={last_temps}')


class ThermalAbort(BaseException):
    pass


class TempMonitor:
    def __init__(self, conn_ref: list, interval: float = TEMP_INTERVAL_S):
        self.conn_ref = conn_ref
        self.interval = interval
        self.stop_event = threading.Event()
        self.abort_reason: str | None = None
        self.samples: list[list] = []
        self.peak_per_board: dict[str, float] = {}
        self.t0 = 0.0
        self.thread: threading.Thread | None = None

    def start(self):
        self.t0 = time.monotonic()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop_event.wait(self.interval):
            try:
                temps = read_temps(timeout=5.0)
            except Exception as exc:
                self.abort_reason = f'temp read error during decode: {exc}'
                self._kill_conn()
                return
            peak = max(temps.values())
            for k, v in temps.items():
                if v > self.peak_per_board.get(k, -1.0):
                    self.peak_per_board[k] = v
            self.samples.append([round(time.monotonic() - self.t0, 2), peak, temps])
            if peak >= ABORT_C:
                self.abort_reason = f'THERMAL ABORT peak={peak}C >= {ABORT_C}C temps={temps}'
                print(f'!!! {self.abort_reason} !!!', flush=True)
                self._kill_conn()
                return

    def _kill_conn(self):
        if self.conn_ref and self.conn_ref[0] is not None:
            try:
                self.conn_ref[0].sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                self.conn_ref[0].close()
            except Exception:
                pass

    def stop(self) -> tuple[dict[str, float], float, list[list]]:
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=10.0)
        try:
            end_temps = read_temps(timeout=5.0)
            for k, v in end_temps.items():
                if v > self.peak_per_board.get(k, -1.0):
                    self.peak_per_board[k] = v
        except Exception:
            end_temps = {}
        overall_peak = max(self.peak_per_board.values()) if self.peak_per_board else 0.0
        if overall_peak >= ABORT_C and not self.abort_reason:
            self.abort_reason = f'THERMAL ABORT end peak={overall_peak}C >= {ABORT_C}C temps={end_temps}'
        return end_temps, overall_peak, self.samples


def http_get_text(path: str, timeout: float = 30.0) -> tuple[int, str]:
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        conn.request('GET', path)
        resp = conn.getresponse()
        body = resp.read().decode('utf-8', errors='replace')
        return resp.status, body
    finally:
        conn.close()


def http_post_json(path: str, body: dict, timeout: float = 60.0) -> dict:
    data = json.dumps(body, ensure_ascii=False).encode('utf-8')
    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    try:
        conn.request('POST', path, data, {'Content-Type': 'application/json'})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            raise RuntimeError(f'{path}: HTTP {resp.status}: {raw[:512]!r}')
        return json.loads(raw)
    finally:
        conn.close()


def wait_for_health(timeout: float = 600.0) -> float:
    t0 = time.monotonic()
    deadline = t0 + timeout
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        try:
            code, _ = http_get_text('/health', timeout=10.0)
            if code == 200:
                elapsed = round(time.monotonic() - t0, 2)
                print(f'[health] HTTP 200 after {elapsed}s (attempt {attempt})', flush=True)
                return elapsed
        except Exception as exc:
            if attempt % 6 == 1:
                print(f'[health] waiting ({round(time.monotonic() - t0, 1)}s): {exc}', flush=True)
        time.sleep(5.0)
    raise RuntimeError(f'health check timeout after {timeout}s')


def snapshot() -> dict[str, float]:
    code, text = http_get_text('/metrics', timeout=30.0)
    if code != 200:
        raise RuntimeError(f'/metrics HTTP {code}')
    stats: dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(r'vllm:(\w+)(?:\{(.*)\})?\s+(\S+)', line)
        if not m:
            continue
        key = m[1]
        if key == POSITION:
            pm = re.search(r'\bposition="(\d+)"', m[2] or '')
            if not pm:
                raise ValueError('missing draft position label')
            key = 'pos_' + pm[1]
        elif key not in REQUIRED and key not in (DRAFTS, PROPOSED, ACCEPTED):
            continue
        val = float(m[3])
        if not math.isfinite(val) or val < 0:
            raise ValueError(f'invalid metric {key}={val}')
        stats[key] = stats.get(key, 0.0) + val
    missing = REQUIRED - stats.keys()
    if missing:
        raise ValueError(f'missing metrics: {sorted(missing)}')
    if any(stats[k] != 0 for k in IDLE):
        raise ValueError(f'backend not idle: running={stats["num_requests_running"]} waiting={stats["num_requests_waiting"]}')
    return stats


def build_prompt_text(case: str, rows: list[str], n: int, extra: int) -> str:
    if case == 'retrieval':
        chunk = list(rows[:n])
        if len(chunk) < 3:
            chunk = rows[:3]
        chunk[0] = FACTS[0][1]
        chunk[len(chunk) // 2] = FACTS[1][1]
        chunk[-1] = FACTS[2][1]
        body = ''.join(chunk)
    else:
        body = ''.join(rows[:n])
    return '以下是背景资料。\n' + body + 'END' + ' data' * extra + '\n' + TASKS[case]


def calibrate(case: str, target: int, budget: int) -> dict:
    body = dict(model=MODEL, chat_template_kwargs={'reasoning_effort': EFFORT})
    if case == 'tool':
        body.update(tools=[TOOL], tool_choice='auto')
    rows = [
        f'记录{i}：服务按到达顺序处理请求，分别统计排队时间、首字延迟和输出速度。\n'
        for i in range(max(10, target // 10 + 1))
    ]
    n = max(4 if case == 'retrieval' else 1, target // 35)
    extra = 0
    count = 0
    for it in range(16):
        text = build_prompt_text(case, rows, n, extra)
        body['messages'] = [{'role': 'user', 'content': text}]
        res = http_post_json('/tokenize', body)
        count = res['count']
        max_len = res.get('max_model_len') or math.inf
        if target + budget > max_len:
            raise ValueError(f'prompt+budget {target + budget} > max_model_len {max_len}')
        diff = target - count
        if diff == 0:
            return dict(body, max_tokens=budget, **SAMPLING)
        if 0 <= extra + diff <= 200:
            extra += diff
        else:
            scale_target = max(1, target - 48)
            new_n = max(4 if case == 'retrieval' else 1, int(n * scale_target / max(1, count)))
            if new_n == n:
                new_n = n + 1 if diff > 0 else max(4 if case == 'retrieval' else 1, n - 1)
            n, extra = new_n, 0
    raise ValueError(f'calibrate failed for {case}@{target}: got {count}')


def stream_request(body: dict, monitor: TempMonitor, conn_ref: list, timeout: float = 600.0) -> dict:
    payload = dict(body, stream=True, stream_options={'include_usage': True})
    data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
    first_sse = first_event = first_content = first_tool = last_event = None
    usage = finish = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tools: dict[int, dict[str, str]] = {}

    conn = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    conn_ref[0] = conn
    try:
        t0 = perf_counter()
        conn.request('POST', '/v1/chat/completions', data, {'Content-Type': 'application/json'})
        resp = conn.getresponse()
        if resp.status != 200:
            raw = resp.read(1024)
            raise RuntimeError(f'/v1/chat/completions HTTP {resp.status}: {raw!r}')
        for line in resp:
            if monitor.abort_reason:
                raise ThermalAbort(monitor.abort_reason)
            if not line.startswith(b'data:') or not line[5:].strip():
                continue
            elapsed = perf_counter() - t0
            raw_ev = line[5:].strip()
            if raw_ev == b'[DONE]':
                break
            ev = json.loads(raw_ev)
            if 'error' in ev:
                raise RuntimeError(f'stream error: {ev["error"]}')
            if first_sse is None:
                first_sse = elapsed
            if ev.get('usage'):
                usage = ev['usage']
            for choice in ev.get('choices') or []:
                finish = choice.get('finish_reason') or finish
                delta = choice.get('delta') or {}
                c = delta.get('content') or ''
                r = (delta.get('reasoning') or '') + (delta.get('reasoning_content') or '')
                tc = delta.get('tool_calls') or []
                if c or r or tc:
                    if first_event is None:
                        first_event = elapsed
                    last_event = elapsed
                if c and c.strip() and first_content is None:
                    first_content = elapsed
                if c:
                    content_parts.append(c)
                if r:
                    reasoning_parts.append(r)
                for call in tc:
                    if first_tool is None:
                        first_tool = elapsed
                    item = tools.setdefault(call['index'], dict(id='', name='', arguments=''))
                    fn = call.get('function') or {}
                    item['id'] += call.get('id') or ''
                    item['name'] += fn.get('name') or ''
                    item['arguments'] += fn.get('arguments') or ''
        else:
            if monitor.abort_reason:
                raise ThermalAbort(monitor.abort_reason)
            raise RuntimeError('missing SSE [DONE]')
        wall_s = perf_counter() - t0
    except Exception:
        if monitor.abort_reason:
            raise ThermalAbort(monitor.abort_reason)
        raise
    finally:
        conn_ref[0] = None
        try:
            conn.close()
        except Exception:
            pass

    if monitor.abort_reason:
        raise ThermalAbort(monitor.abort_reason)

    answer = ''.join(content_parts)
    reasoning = ''.join(reasoning_parts)
    tool_list = [tools[i] for i in sorted(tools)]
    if not usage or first_event is None or not finish:
        raise RuntimeError(f'incomplete response: usage={usage} first_event={first_event} finish={finish}')
    return dict(
        wall_s=round(wall_s, 6),
        first_sse_s=round(first_sse, 6) if first_sse is not None else None,
        first_event_s=round(first_event, 6),
        first_content_s=round(first_content, 6) if first_content is not None else None,
        first_tool_s=round(first_tool, 6) if first_tool is not None else None,
        last_event_s=round(last_event, 6) if last_event is not None else None,
        finish_reason=finish,
        usage=usage,
        answer_len=len(answer),
        reasoning_len=len(reasoning),
        answer_preview=answer[:200],
        tool_calls=tool_list,
        has_bad_token=any(x in answer for x in ('\ufffd', '<think>', '</think>', '<|im_start|>', '<|im_end|>')),
        full_answer=answer,
    )


def compute_metrics(before: dict[str, float], after: dict[str, float], usage: dict, prompt: int) -> dict:
    delta = {k: v - before.get(k, 0.0) for k, v in after.items()}
    if before.keys() - after.keys():
        raise ValueError('metric key disappeared')
    for k, v in delta.items():
        if v < -1e-9:
            raise ValueError(f'negative metric delta {k}={v}')
    prefill_s = delta[PREFILL]
    queue_s = delta[QUEUE]
    decode_s = delta[DECODE]
    prefill_cnt = int(round(delta[PREFILL_COUNT]))
    decode_cnt = int(round(delta[DECODE_COUNT]))
    success_cnt = int(round(delta[SUCCESS]))
    preemptions = int(round(delta[PREEMPT]))
    kv_cached = int(round(delta[CACHED]))
    kv_computed = int(round(delta[KV_COMPUTED]))
    steps = int(round(delta.get(DRAFTS, 0.0)))
    draft_tokens = int(round(delta.get(PROPOSED, 0.0)))
    accepted_spec = int(round(delta.get(ACCEPTED, 0.0)))
    pos = [int(round(delta.get(f'pos_{i}', 0.0))) for i in range(WIDTH)]
    extra_pos = {k: v for k, v in delta.items() if k.startswith('pos_') and int(k[4:]) >= WIDTH and v > 0}
    if extra_pos:
        raise ValueError(f'unexpected draft positions beyond K={WIDTH}: {extra_pos}')

    completion_tokens = int(usage['completion_tokens'])
    prompt_tokens = int(usage['prompt_tokens'])
    usage_cached = int((usage.get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
    advanced = completion_tokens - 1

    if success_cnt != 1 or decode_cnt != 1 or prefill_cnt != 1:
        raise ValueError(f'unexpected counts: success={success_cnt} decode={decode_cnt} prefill={prefill_cnt}')
    if preemptions != 0:
        raise ValueError(f'preemptions={preemptions}')
    if kv_cached != 0 or usage_cached != 0:
        raise ValueError(f'unexpected KV cache hit: metrics={kv_cached} usage={usage_cached}')
    if kv_computed != prompt or prompt_tokens != prompt:
        raise ValueError(f'prompt mismatch: expected={prompt} usage={prompt_tokens} kv_computed={kv_computed}')
    if steps <= 0 or decode_s <= 0 or advanced <= 0:
        raise ValueError(f'invalid decode counters: steps={steps} decode_s={decode_s} advanced={advanced}')
    if draft_tokens != WIDTH * steps:
        raise ValueError(f'draft_tokens={draft_tokens} != {WIDTH}*{steps}')
    if accepted_spec != sum(pos):
        raise ValueError(f'accepted_spec={accepted_spec} != sum(pos)={sum(pos)}')

    return dict(
        prompt_tokens=prompt_tokens,
        kv_cached=kv_cached,
        usage_cached=usage_cached,
        kv_computed=kv_computed,
        preemptions=preemptions,
        prefill_s=round(prefill_s, 6),
        queue_s=round(queue_s, 6),
        decode_s=round(decode_s, 6),
        completion_tokens=completion_tokens,
        advanced=advanced,
        decode_tps=round(advanced / decode_s, 3),
        steps=steps,
        draft_tokens=draft_tokens,
        accepted_spec=accepted_spec,
        ms_per_step=round(decode_s * 1000.0 / steps, 3),
        mean_accept=round(advanced / steps, 4),
        mean_accept_spec=round(accepted_spec / steps, 4),
        accepted_per_pos=pos,
        accept_rate_per_pos=[round(p / steps, 4) for p in pos],
    )


def check_correctness(case: str, row: dict) -> dict:
    if case == 'tool':
        calls = row['tool_calls']
        ok = False
        parsed_args = None
        if len(calls) == 1 and calls[0]['id'] and calls[0]['name'] == 'lookup_order':
            try:
                parsed_args = json.loads(calls[0]['arguments'])
                ok = (parsed_args == {'order_id': 'GL-6251'})
            except Exception:
                ok = False
        return dict(ok=ok, finish_ok=row['finish_reason'] == 'tool_calls', parsed_args=parsed_args)
    if case == 'retrieval':
        ans = row['full_answer']
        hits = {name: (val in ans) for name, _, val in FACTS}
        return dict(ok=all(hits.values()), facts_hit=hits, finish_ok=row['finish_reason'] == 'stop')
    return dict(ok=(not row['has_bad_token'] and row['answer_len'] > 0), finish_ok=row['finish_reason'] == 'stop')


def build_summary(rows: list[dict], aborted: bool, abort_reason: str | None, health_s: float, meta: dict) -> dict:
    import statistics
    groups: dict[str, list[dict]] = {}
    for r in rows:
        if r.get('warmup'):
            continue
        key = f"{r['prompt_target']}_{r['case']}"
        groups.setdefault(key, []).append(r)

    summary_groups = {}
    for key, items in groups.items():
        tps = [x['decode_tps'] for x in items]
        ms_step = [x['ms_per_step'] for x in items]
        m_acc = [x['mean_accept'] for x in items]
        prefill = [x['prefill_s'] for x in items]
        fe = [x['first_event_s'] for x in items]
        fc = [x['first_content_s'] for x in items if x['first_content_s'] is not None]
        peaks = [x['peak_temp_c'] for x in items]
        comp = [x['completion_tokens'] for x in items]
        pos_sum = [sum(x['accepted_per_pos'][i] for x in items) for i in range(WIDTH)]
        steps_sum = sum(x['steps'] for x in items)
        summary_groups[key] = dict(
            prompt_target=items[0]['prompt_target'],
            case=items[0]['case'],
            max_tokens=items[0]['max_tokens'],
            measured_runs=len(items),
            finish_reasons=[x['finish_reason'] for x in items],
            correct_all=all(x['check']['ok'] for x in items),
            decode_tps_runs=tps,
            decode_tps_mean=round(statistics.mean(tps), 3),
            decode_tps_median=round(statistics.median(tps), 3),
            ms_per_step_mean=round(statistics.mean(ms_step), 3),
            mean_accept_mean=round(statistics.mean(m_acc), 4),
            accepted_per_pos_sum=pos_sum,
            accept_rate_per_pos_pooled=[round(p / steps_sum, 4) for p in pos_sum],
            completion_tokens_runs=comp,
            prefill_s_mean=round(statistics.mean(prefill), 4),
            first_event_s_mean=round(statistics.mean(fe), 4),
            first_content_s_mean=round(statistics.mean(fc), 4) if fc else None,
            peak_temp_c_max=max(peaks),
            total_preemptions=sum(x['preemptions'] for x in items),
            total_kv_cached=sum(x['kv_cached'] for x in items),
        )
    return dict(
        meta=meta,
        health_wait_s=health_s,
        aborted=aborted,
        abort_reason=abort_reason,
        total_rows=len(rows),
        measured_rows=sum(1 for r in rows if not r.get('warmup')),
        groups=summary_groups,
    )


def main() -> int:
    meta = dict(
        host=socket.gethostname(),
        model=MODEL,
        width=WIDTH,
        effort=EFFORT,
        sampling=SAMPLING,
        max_start_c_exclusive=MAX_START_C,
        abort_c=ABORT_C,
        port=PORT,
        started_at=now_utc(),
    )
    print(f'[start] {json.dumps(meta)}', flush=True)

    # Clear previous output files
    OUT_JSONL.write_text('', encoding='utf-8')

    health_s = wait_for_health(timeout=600.0)
    init_stats = snapshot()
    init_temps = read_temps()
    print(f'[ready] idle verified, init_temps={init_temps}, drafts_total={init_stats.get(DRAFTS, 0)}', flush=True)

    rows: list[dict] = []
    aborted = False
    abort_reason: str | None = None

    try:
        with OUT_JSONL.open('a', encoding='utf-8') as out_f:
            for prompt_target, case, max_tokens, n_measured in MATRIX:
                print(f'\n=== CASE {case} @ {prompt_target} (max_tokens={max_tokens}, 1w+{n_measured}m) ===', flush=True)
                body = calibrate(case, prompt_target, max_tokens)
                for rnd in range(1 + n_measured):
                    warmup = (rnd == 0)
                    cool = wait_until_cool(max_c=MAX_START_C, timeout=600.0, interval=TEMP_INTERVAL_S)
                    before = snapshot()

                    conn_ref: list = [None]
                    monitor = TempMonitor(conn_ref, interval=TEMP_INTERVAL_S)
                    monitor.peak_per_board.update(cool['temps_c'])
                    monitor.start()
                    try:
                        req_body = dict(body, cache_salt=secrets.token_hex(24))
                        sres = stream_request(req_body, monitor, conn_ref, timeout=600.0)
                    finally:
                        end_temps, peak_temp_c, temp_samples = monitor.stop()

                    if monitor.abort_reason:
                        raise ThermalAbort(monitor.abort_reason)

                    after = snapshot()
                    m = compute_metrics(before, after, sres['usage'], prompt_target)
                    chk = check_correctness(case, sres)
                    full_answer = sres.pop('full_answer')

                    row = dict(
                        ts=now_utc(),
                        prompt_target=prompt_target,
                        case=case,
                        max_tokens=max_tokens,
                        round=rnd,
                        warmup=warmup,
                        width=WIDTH,
                        effort=EFFORT,
                        **SAMPLING,
                        **m,
                        first_sse_s=sres['first_sse_s'],
                        first_event_s=sres['first_event_s'],
                        first_content_s=sres['first_content_s'],
                        first_tool_s=sres['first_tool_s'],
                        last_event_s=sres['last_event_s'],
                        wall_s=sres['wall_s'],
                        finish_reason=sres['finish_reason'],
                        answer_len=sres['answer_len'],
                        reasoning_len=sres['reasoning_len'],
                        has_bad_token=sres['has_bad_token'],
                        tool_calls=sres['tool_calls'],
                        answer_preview=sres['answer_preview'],
                        check=chk,
                        cooldown=cool,
                        start_temps_c=cool['temps_c'],
                        end_temps_c=end_temps,
                        peak_temps_c=monitor.peak_per_board,
                        peak_temp_c=peak_temp_c,
                        temp_samples=[[s[0], s[1]] for s in temp_samples],
                    )
                    # Store exact answer only for retrieval (short) to verify facts later
                    if case == 'retrieval':
                        row['answer_full'] = full_answer
                    rows.append(row)
                    out_f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    out_f.flush()
                    tag = 'WARM' if warmup else f'R{rnd}'
                    print(
                        f'[{case}@{prompt_target} {tag}] '
                        f'tps={m["decode_tps"]:.2f} ms/step={m["ms_per_step"]:.1f} '
                        f'acc={m["mean_accept"]:.3f} pos={m["accepted_per_pos"]} '
                        f'out={m["completion_tokens"]} steps={m["steps"]} '
                        f'prefill={m["prefill_s"]:.2f}s fe={sres["first_event_s"]:.2f}s '
                        f'fc={sres["first_content_s"]} finish={sres["finish_reason"]} '
                        f'ok={chk["ok"]} peak={peak_temp_c:.0f}C',
                        flush=True,
                    )
    except ThermalAbort as exc:
        aborted = True
        abort_reason = str(exc)
        print(f'[ABORT] {abort_reason}', flush=True)
    except Exception as exc:
        aborted = True
        abort_reason = f'{type(exc).__name__}: {exc}'
        print(f'[ERROR] {abort_reason}', flush=True)
        import traceback
        traceback.print_exc()

    meta['finished_at'] = now_utc()
    summary = build_summary(rows, aborted, abort_reason, health_s, meta)
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(f'\n[done] aborted={aborted} reason={abort_reason} rows={len(rows)}', flush=True)
    return 2 if aborted else 0


if __name__ == '__main__':
    sys.exit(main())
