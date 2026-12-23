"""Compare isolated Muse B1 engines, one fixed DFlash2 width per invocation."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import secrets
import socket
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

if __package__:
    from .client import request, stream
    from .cooldown import wait_until_cool
    from .decode import DraftPolicy, Sample, WIDTHS
else:
    from client import request, stream
    from cooldown import wait_until_cool
    from decode import DraftPolicy, Sample, WIDTHS

SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, seed=6251)
TASKS = {
    'zh': '请用中文向中学生解释变压器如何工作，举两个例子，写约四百字。',
    'code': '请用 Python 实现带过期时间和容量限制的 LRU 缓存，并给出测试与复杂度分析。',
    'long': '请用中文写一篇约一千五百字的技术报告，讨论长上下文服务的性能、可靠性和评估方法。',
    'tool': '请调用 lookup_order 查询订单 GL-6251 的物流状态。',
}
TOOL = dict(type='function', function=dict(name='lookup_order', description='查询订单物流状态',
            parameters=dict(type='object', properties={'order_id': {'type': 'string'}},
                            required=['order_id'])))
IDLE = ('num_requests_running', 'num_requests_waiting')
DECODE = 'request_decode_time_seconds_sum'
PREFILL = 'request_prefill_time_seconds_sum'
QUEUE = 'request_queue_time_seconds_sum'
PREFILL_COUNT = 'request_prefill_time_seconds_count'
REQUIRED = {*IDLE, DECODE, 'request_decode_time_seconds_count', 'request_success_total',
            'prompt_tokens_cached_total', 'num_preemptions_total', 'request_prefill_kv_computed_tokens_sum'}
DRAFTS = 'spec_decode_num_drafts_total'
PROPOSED = 'spec_decode_num_draft_tokens_total'
ACCEPTED = 'spec_decode_num_accepted_tokens_total'
POSITION = 'spec_decode_num_accepted_tokens_per_pos_total'


def calibrate(port: int, model: str, case: str, effort: str, target: int, budget: int) -> dict:
    body = dict(model=model, chat_template_kwargs={'reasoning_effort': effort})
    if case == 'tool':
        body.update(tools=[TOOL], tool_choice='auto')
    rows = [f'记录{i}：服务按到达顺序处理请求，分别统计排队时间、首字延迟和输出速度。\n'
            for i in range(target // 10 + 1)]
    n, extra = target // 35, 0
    count = 0
    for _ in range(8):
        text = '以下是背景资料。\n' + ''.join(rows[:n]) + 'END' + ' data' * extra + '\n' + TASKS[case]
        body['messages'] = [{'role': 'user', 'content': text}]
        with request(port, '/tokenize', body) as (response, _):
            result = json.load(response)
        count = result['count']
        if target + budget > (result.get('max_model_len') or math.inf):
            raise ValueError('prompt plus output exceeds context window')
        if count == target:
            return dict(body, reasoning_effort=effort, max_tokens=budget, **SAMPLING)
        if 0 <= extra + target - count <= 128:
            extra += target - count
        else:
            n, extra = max(1, int(n * (target - 64) / count)), 0
    raise ValueError(f'expected {target} prompt tokens, got {count}')


def snapshot(port: int, *, extra: Iterable[str] = ()) -> dict[str, float]:
    required = REQUIRED.union(extra)
    stats: dict[str, float] = {}
    with request(port, '/metrics') as (response, _):
        for line in response:
            match = re.match(r'vllm:(\w+)(?:\{(.*)\})?\s+(\S+)', line.decode())
            if not match:
                continue
            key = match[1]
            if key == POSITION:
                pos = re.search(r'\bposition="(\d+)"', match[2] or '')
                if not pos:
                    raise ValueError('missing draft position')
                key = 'pos_' + pos[1]
            elif key not in required and key not in (DRAFTS, PROPOSED, ACCEPTED):
                continue
            value = float(match[3])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'invalid {key}')
            stats[key] = stats.get(key, 0.0) + value
    if required - stats.keys():
        raise ValueError(f'missing metrics: {required - stats.keys()}')
    if any(stats[k] for k in IDLE):
        raise ValueError('backend is not idle')
    return stats


def boot_tag() -> str:
    # All four lab hosts may share a hostname. Require one Linux boot per comparison.
    return hashlib.sha256(Path('/proc/sys/kernel/random/boot_id').read_bytes()).hexdigest()[:16]


def measure(before: dict[str, float], after: dict[str, float], usage: dict,
            width: int, prompt: int) -> Sample:
    delta = {k: v - before.get(k, 0) for k, v in after.items()}
    if before.keys() - after.keys() or any(
        v < 0 or (k not in (DECODE, PREFILL, QUEUE) and v != int(v)) for k, v in delta.items()
    ):
        raise ValueError('invalid or reset counters')
    expected = dict(request_success_total=1, request_decode_time_seconds_count=1,
                    num_preemptions_total=0, prompt_tokens_cached_total=0,
                    request_prefill_kv_computed_tokens_sum=prompt)
    for key, value in expected.items():
        if delta[key] != value:
            raise ValueError(f'unexpected {key}: {delta[key]}')
    if usage['prompt_tokens'] != prompt or (usage.get('prompt_tokens_details') or {}).get('cached_tokens'):
        raise ValueError('wrong prompt length or cache hit')
    advanced = usage['completion_tokens'] - 1
    steps = int(delta.get(DRAFTS, 0))
    if width and ({DRAFTS, PROPOSED, ACCEPTED} | {f'pos_{i}' for i in range(width)}) - delta.keys():
        raise ValueError('missing speculative counters')
    positions = tuple(int(delta[f'pos_{i}']) for i in range(width))
    if (bool(steps) != bool(width) or delta.get(PROPOSED, 0) != width * steps
            or delta.get(ACCEPTED, 0) != sum(positions)
            or any(v for k, v in delta.items() if k.startswith('pos_') and int(k[4:]) >= width)):
        raise ValueError('wrong draft width or inconsistent acceptance')
    return Sample(width, steps if width else advanced, positions, advanced, delta[DECODE])


def run(port: int, body: dict, case: str, prompt: int, width: int, *, max_start_c: int | None = None) -> dict:
    gate = wait_until_cool()
    if not gate.ready or (max_start_c is not None and max(gate.temperatures_c['local'].values()) > max_start_c):
        raise RuntimeError(f'cooldown failed: {gate}')
    tag = boot_tag()
    metrics = (PREFILL, QUEUE, PREFILL_COUNT)
    before = snapshot(port, extra=metrics)
    row = stream(port, dict(body, cache_salt=secrets.token_hex(24)))
    after = snapshot(port, extra=metrics)
    if not 1 < row['usage']['completion_tokens'] <= body['max_tokens']:
        raise ValueError('no decode step or output exceeded budget')
    if case == 'tool':
        calls = row['tool_calls']
        if (row['finish_reason'] != 'tool_calls' or len(calls) != 1 or not calls[0]['id']
                or calls[0]['name'] != 'lookup_order'
                or json.loads(calls[0]['arguments']) != {'order_id': 'GL-6251'}):
            raise ValueError('wrong tool call')
    elif row['finish_reason'] != 'stop' or row['first_content_s'] is None or row['tool_calls']:
        raise ValueError('missing text or abnormal finish; do not count truncated answers')
    sample = measure(before, after, row['usage'], width, prompt)
    prefill, queue = (after[k] - before[k] for k in (PREFILL, QUEUE))
    if (after[PREFILL_COUNT] - before[PREFILL_COUNT] != 1 or prefill <= 0
            or prefill + queue > row['first_event_s']):
        raise ValueError('inconsistent queue or prefill timing')
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return dict(row, **sample.stats(), width=width, case=case, effort=body['reasoning_effort'],
                boot_tag=tag, mode='single', total=prompt, cached=0, new=prompt, preemptions=0,
                prefill_s=prefill, queue_s=queue, kv_wait_s=0,
                draft_tokens=int(after.get(PROPOSED, 0) - before.get(PROPOSED, 0)),
                model=body['model'], max_tokens=body['max_tokens'], **SAMPLING,
                request_sha256=digest, host=socket.gethostname(), port=port, cooldown=asdict(gate))


def compare(paths: list[Path]) -> list[dict]:
    groups: dict[tuple[str, str], dict[int, list[dict]]] = {}
    for path in paths:
        with path.open() as records:
            for line in records:
                row = json.loads(line)
                key = row['case'], row['effort']
                groups.setdefault(key, {}).setdefault(row['width'], []).append(row)
    results = []
    for (case, effort), arms in groups.items():
        if set(arms) != set(WIDTHS) or len({len(rows) for rows in arms.values()}) != 1:
            raise ValueError('need equal sample counts at all four widths')
        n = len(arms[0]) - 1  # exclude the required matched warmup
        keys = {(r['host'], r['boot_tag'], r['request_sha256'], r['cooldown']['max_c_exclusive'])
                for rows in arms.values() for r in rows}
        if n < 3 or len(keys) != 1:
            raise ValueError('need at least three matching trials per width on one host and temperature gate')
        policy = DraftPolicy(window=n)
        for width, rows in arms.items():
            if any(r['round'] != i or r['warmup'] != (i == 0) for i, r in enumerate(rows)):
                raise ValueError('expected a warmup followed by consecutive rounds')
            for r in rows[1:]:
                policy.observe(Sample(width, r['steps'], tuple(r['accepted_per_position']),
                                      r['advanced'], r['decode_s']))
        results.append(dict(case=case, effort=effort, rounds=n, median_tps=policy.rates(),
                            recommended_width=policy.choose(7)))
    if not results:
        raise ValueError('no measured trials')
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', nargs='+', type=Path)
    parser.add_argument('--isolated-host', help='exact hostname of lab replica; required for measurements')
    parser.add_argument('--port', type=int)
    parser.add_argument('--model')
    parser.add_argument('--width', type=int, choices=WIDTHS)
    parser.add_argument('--prompt', type=int, default=13849)
    parser.add_argument('--tokens', type=int, default=4096)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--cases', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--efforts', nargs='+', choices=['low', 'high'], default=['low', 'high'])
    args = parser.parse_args()
    if args.compare:
        for result in compare(args.compare):
            print(json.dumps(result, allow_nan=False))
        return
    if args.isolated_host != socket.gethostname():
        parser.error('run only on the explicitly named --isolated-host')
    if not args.port or not 1024 <= args.port <= 65535 or args.port in (8000, 8004, 8080, 18003):
        parser.error('use a dedicated isolated loopback --port')
    if not args.model or args.width is None or min(args.rounds, args.tokens) < 1 or args.prompt < 512:
        parser.error('require --model, --width, positive rounds and budget, and prompt >= 512')
    for case in args.cases:
        for effort in args.efforts:
            body = calibrate(args.port, args.model, case, effort, args.prompt, args.tokens)
            for i in range(args.rounds + 1):
                row = run(args.port, body, case, args.prompt, args.width)
                print(json.dumps(dict(row, warmup=i == 0, round=i), ensure_ascii=False,
                                 allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
