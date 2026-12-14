#!/usr/bin/env python3
"""Repeatable B1 decode on one drained replica. Never point at the router.

Exclude profile rows. Report both mean per-prompt TPS and the rate for the
serial workload: sum(output - 1) / sum(decode_s). These use first/last text
chunk times, so TPS is a client estimate, not a device token clock. The last
draft may be truncated; tok_step counts accepted candidates before clipping.
Long rounds reuse one document. Only the first request can be a cold sample.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
import urllib.request

if __package__:
    from . import bench_27b_suite as suite
else:
    import bench_27b_suite as suite

MODEL = 'Qwen/Qwen3.8-27B'
DRAFTS = 'spec_decode_num_drafts_total'
ACCEPTED = 'spec_decode_num_accepted_tokens_total'
FINISHED = 'request_success_total'


def counters(base: str) -> dict[str, float]:
    with urllib.request.urlopen(base + '/metrics', timeout=10) as r:
        lines = r.read().decode().splitlines()
    stats = {}
    for key in (DRAFTS, ACCEPTED, FINISHED, 'num_requests_running', 'num_requests_waiting'):
        values = [float(s.rsplit('}', 1)[1].split()[0]) for s in lines if s.startswith('vllm:' + key + '{')]
        if not values:
            raise ValueError(f'missing metric {key}')
        stats[key] = sum(values)
    if stats['num_requests_running'] or stats['num_requests_waiting']:
        raise ValueError('backend is not idle')
    for line in lines:
        if line.startswith('vllm:spec_decode_num_accepted_tokens_per_pos_total{'):
            pos = re.search(r'position="(\d+)"', line)
            if pos:
                key = f'pos_{pos[1]}'
                stats[key] = stats.get(key, 0) + float(line.rsplit('}', 1)[1].split()[0])
    return stats


def document(base: str, seed: int) -> str:
    rng = random.Random(seed)
    rows = [f'[DOC-{seed}] 系统技术架构与性能分析档案：\n']
    for _ in range(4000):
        rows.append(f'第{rng.randrange(10, 10000)}节：{rng.choice(suite.DOC_SENTENCES)}\n')
    n = 2400
    for _ in range(6):
        doc = ''.join(rows[:n])
        count = suite._tokenize_len(base, MODEL, doc)
        if abs(count - 100000) < 64:
            return doc
        n = round(n * 100000 / count)
    raise ValueError(f'failed to calibrate 100K: {count}')


def run(base: str, case: str, payload: dict, tokens: int, seed: int, temp: float, profile: bool) -> dict:
    chat = 'messages' in payload
    endpoint = '/v1/chat/completions' if chat else '/v1/completions'
    body = dict(model=MODEL, stream=True, stream_options={'include_usage': True},
                seed=seed, temperature=temp, top_p=0.95 if temp else 1.0, top_k=20 if temp else -1,
                max_tokens=tokens, ignore_eos=True, **payload)
    before = counters(base)
    if profile:
        with suite._post(base, '/start_profile', {}):
            pass
    chunks = []
    first = last = None
    usage = None
    try:
        start = time.perf_counter()
        with suite._post(base, endpoint, body) as response:
            for line in response:
                if not line.startswith(b'data:'):
                    continue
                if line[5:].strip() == b'[DONE]':
                    break
                obj = json.loads(line[5:])
                if 'error' in obj:
                    raise ValueError(obj['error'])
                usage = obj.get('usage') or usage
                for choice in obj.get('choices') or []:
                    delta = choice.get('delta') or {}
                    reasoning = delta.get('reasoning_content') or delta.get('reasoning') or ''
                    content = reasoning + (delta.get('content') or choice.get('text') or '')
                    if content:
                        last = time.perf_counter()
                        if first is None:
                            first = last
                        chunks.append(content)
            else:
                raise ValueError('missing SSE terminator')
    finally:
        if profile:
            with suite._post(base, '/stop_profile', {}):
                pass
    after = counters(base)
    if not usage or usage['completion_tokens'] != tokens or first is None or last is None or last <= first:
        raise ValueError(f'incomplete sample: {usage}')
    if after[FINISHED] - before[FINISHED] != 1:
        raise ValueError('other requests completed during sample')
    steps = int(after[DRAFTS] - before[DRAFTS])
    accepted = int(after[ACCEPTED] - before[ACCEPTED])
    if steps <= 0:
        raise ValueError('no speculative steps')
    text = ''.join(chunks)
    if '\ufffd' in text:
        raise ValueError('invalid output character')
    result = dict(case=case, profile=profile, seed=seed, temperature=temp,
                  prompt=usage['prompt_tokens'], cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'),
                  output=tokens, steps=steps, accepted=accepted, tok_step=round(1 + accepted / steps, 4),
                  decode_s=round(last - first, 7), ms_step=round((last - first) * 1000 / steps, 3),
                  ttft=round(first - start, 4), tps=round((tokens - 1) / (last - first), 3),
                  sha256=hashlib.sha256(text.encode()).hexdigest())
    if 'pos_0' in after:
        positions = [int(after[f'pos_{i}'] - before[f'pos_{i}']) for i in range(7)]
        if sum(positions) != accepted or not all(a >= b for a, b in zip([steps] + positions, positions + [0])):
            raise ValueError(f'inconsistent 1+7 counters: {steps}, {accepted}, {positions}')
        result['accepted_per_pos'] = positions
    print(json.dumps(result), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18004)
    parser.add_argument('--case', choices=['short', 'long', 'trace'], default='short')
    parser.add_argument('--seed', type=int, default=6251)
    parser.add_argument('--doc-seed', type=int, default=6251, help='fixed across request seeds')
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--tokens', type=int, default=192)
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--profile', action='store_true', help='trace last request only, not a speed sample')
    args = parser.parse_args()
    if args.rounds < 1 or args.tokens < 8:
        parser.error('need positive rounds and at least 8 tokens')
    base = f'http://127.0.0.1:{args.port}'
    if args.case == 'long':
        doc = document(base, args.doc_seed)
        questions = ['请总结上述技术档案的核心优化方向。', '请对比 GDN 与全注意力的显存与带宽收益。']
        cases = [(f'100k-{i}', {'prompt': doc + f'\n\n问题{i}：{q}\n答：'}) for i, q in enumerate(questions, 1)]
    else:
        cases = [(name, {'messages': msgs}) for name, msgs in suite.DEFAULT_CASES]
        if args.case == 'trace':
            cases = cases[:1]
    for index in range(args.rounds):
        for i, (name, data) in enumerate(cases):
            trace = args.profile and index == args.rounds - 1 and i == len(cases) - 1
            run(base, name, data, args.tokens, args.seed + index, args.temperature, trace)


if __name__ == '__main__':
    main()
