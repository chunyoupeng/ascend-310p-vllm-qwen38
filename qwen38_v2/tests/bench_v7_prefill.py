#!/usr/bin/env python3
"""Cold B1 prefill on one isolated loopback replica; redirect stdout to JSONL.

Exclude warmup=true. Client seconds start just before the POST (including TCP
connect, excluding JSON encoding). HTTP first byte, first SSE data line and
first nonempty content delta are distinct from vLLM's server TTFT and prefill.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import random
import re
import secrets
import socket
from contextlib import closing, contextmanager
from time import perf_counter

MODEL = 'Qwen/Qwen3.8-27B'
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20)
IDLE = ('num_requests_running', 'num_requests_waiting')
PREFILL = 'request_prefill_time_seconds'
TTFT = 'time_to_first_token_seconds'
QUEUE = 'request_queue_time_seconds'
COMPUTED = 'request_prefill_kv_computed_tokens_sum'
COUNTS = {PREFILL + '_count': 1, TTFT + '_count': 1,
          'prompt_tokens_cached_total': 0, 'num_preemptions_total': 0}
METRICS = {*IDLE, *COUNTS, COMPUTED, PREFILL + '_sum', TTFT + '_sum', QUEUE + '_sum'}


@contextmanager
def request(port, path, body=None):
    data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
    with closing(http.client.HTTPConnection('127.0.0.1', port, timeout=600)) as conn:
        start = perf_counter()
        conn.request('POST' if data else 'GET', path, data, {'Content-Type': 'application/json'})
        # Peek before http.client buffers the status line, headers and possibly body.
        if not conn.sock.recv(1, socket.MSG_PEEK):
            raise ValueError(f'{path}: empty response')
        http_s = perf_counter() - start
        with conn.getresponse() as response:
            if response.status != 200:
                raise ValueError(f'{path}: HTTP {response.status}: {response.read(512)!r}')
            yield response, start, http_s


def calibrate(port, target, tokens, *, model=MODEL, chat_template_kwargs=None):
    rng = random.Random(target)
    sentences = (
        '系统需要按照请求的到达顺序处理任务，等待时间和总延迟分别记录。',
        '统计报告中列出了不同时间段的平均访问量、资源使用率和队列长度。',
        '每轮测试前检查缓存是否命中，并把实际参与计算的上下文长度写入记录。',
        '长文档检索涉及索引构建、查询匹配和结果排序，系统分阶段记录各项指标。',
        '同一份报告的数据来自多个采样时间点，应避免将短时波动解释成长期趋势。',
    )
    rows = [f'第{i}节：' + rng.choice(sentences) + '\n' for i in range(1, target // 10 + 2)]

    def tokenize(doc):
        text = '请阅读文档。\n' + doc + '\n读完后只输出英文单词 OK，不要解释。'
        kwargs = {'enable_thinking': False} if chat_template_kwargs is None else chat_template_kwargs
        body = dict(model=model, messages=[dict(role='user', content=text)],
                    chat_template_kwargs=kwargs)
        with request(port, '/tokenize', body) as (response, _, _):
            result = json.load(response)
        if result.get('max_model_len') and target + tokens > result['max_model_len']:
            raise ValueError('prompt and output exceed model limit')
        return body, result['count']

    # Stable delimiter: the row-ending newline otherwise merges with the question.
    k = min(target // 36, 2000)
    for _ in range(6):
        doc = ''.join(rows[:k]) + 'END'
        _, count = tokenize(doc)
        if 0 <= target - count <= 150:
            body, count = tokenize(doc + ' data' * (target - count))
            if count == target:
                return body
            break
        k = max(1, int(k * (target - 50) / count))
    raise ValueError(f'expected {target} prompt tokens, got {count}')


def snapshot(port):
    with request(port, '/metrics') as (response, _, _):
        lines = response.read().decode().splitlines()
    stats = {}
    for line in lines:
        match = re.match(r'vllm:(\w+)(?:\{.*\})?\s+(\S+)', line)
        if match and match[1] in METRICS:
            key, value = match[1], float(match[2])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'invalid {key}: {value}')
            stats[key] = stats.get(key, 0) + value
    if METRICS - stats.keys():
        raise ValueError(f'missing metrics: {METRICS - stats.keys()}')
    if any(stats[k] for k in IDLE):
        raise ValueError('backend is not idle')
    return stats


def stream(port, body):
    sse = content = usage = None
    text = ''
    with request(port, '/v1/chat/completions', body) as (response, start, http_s):
        for line in response:
            if not line.startswith(b'data:'):
                continue
            elapsed = perf_counter() - start
            if line[5:].strip() == b'[DONE]':
                break
            if sse is None:
                sse = elapsed
            event = json.loads(line[5:])
            if 'error' in event:
                raise ValueError(event['error'])
            usage = event.get('usage') or usage
            for choice in event.get('choices') or []:
                delta = choice.get('delta') or {}
                if delta.get('reasoning') or delta.get('reasoning_content'):
                    raise ValueError('unexpected reasoning delta')
                chunk = delta.get('content') or ''
                if chunk.strip() and content is None:
                    content = elapsed
                text += chunk
        else:
            raise ValueError('missing SSE terminator')
    if not usage or content is None or '\ufffd' in text:
        raise ValueError('missing usage or invalid content')
    return usage, dict(http_first_byte_s=http_s, first_sse_s=sse, first_content_s=content,
                       answer_ok=text.strip() == 'OK', sha256=hashlib.sha256(text.encode()).hexdigest())


def run(port, prompt, target, tokens, seed):
    body = dict(prompt, **SAMPLING, seed=seed, max_tokens=tokens, cache_salt=secrets.token_hex(24),
                stream=True, stream_options={'include_usage': True})
    before = snapshot(port)
    usage, row = stream(port, body)
    after = snapshot(port)
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    if (usage.get('prompt_tokens') != target or cached not in (None, 0) or
            not 0 < usage.get('completion_tokens', 0) <= tokens):
        raise ValueError(f'unexpected usage: {usage}')
    delta = {k: after[k] - before[k] for k in METRICS}
    for key, expected in {**COUNTS, COMPUTED: target}.items():
        if delta[key] != expected:
            raise ValueError(f'{key}: delta {delta[key]}, expected {expected}')
    prefill, ttft, queue = (delta[k + '_sum'] for k in (PREFILL, TTFT, QUEUE))
    if prefill <= 0 or ttft <= 0 or queue < 0:
        raise ValueError(f'invalid timing deltas: {delta}')
    digest = hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest()
    return dict(row, **SAMPLING, model=MODEL, port=port, seed=seed, enable_thinking=False,
                prompt=target, prompt_sha256=digest, output=usage['completion_tokens'], max_tokens=tokens,
                cached=cached, metrics_delta=delta, prefill_s=prefill, prefill_tps=target / prefill,
                server_ttft_s=ttft, queue_s=queue)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18004)
    parser.add_argument('--lengths', type=int, nargs='+', default=[20000, 30000])
    parser.add_argument('--warmup', type=int, default=1, help='number of 512-token warmups')
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--tokens', type=int, default=8)
    parser.add_argument('--seed', type=int, default=6251)
    args = parser.parse_args()
    if not 0 < args.port <= 65535 or args.port in (8000, 8004, 8080, 18003):
        parser.error('use a dedicated isolated test port')
    if max(args.lengths) > 204800:
        parser.error('length exceeds the 204800-token service limit')
    if min(*args.lengths, args.rounds, args.tokens) <= 0 or args.warmup < 0:
        parser.error('require positive lengths, rounds, tokens and nonnegative warmup')
    for i in range(-args.warmup, args.rounds):
        lengths = [512] if i < 0 else (args.lengths[::-1] if i % 2 else args.lengths)
        for n in lengths:
            prompt = calibrate(args.port, n, args.tokens)
            row = run(args.port, prompt, n, args.tokens, args.seed)
            print(json.dumps(dict(row, warmup=i < 0, round=i + 1), allow_nan=False), flush=True)
            if not row['answer_ok']:
                raise ValueError(f'expected OK for {n} tokens; exclude this trial')


if __name__ == '__main__':
    main()
