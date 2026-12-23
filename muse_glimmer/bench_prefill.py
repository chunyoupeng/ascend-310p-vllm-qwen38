"""Cold B1 baseline for one isolated Muse TP4 loopback replica. Output: JSONL."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import secrets
import socket
from collections.abc import Sequence
from dataclasses import asdict
from statistics import median

if __package__:
    from .bench_decode import SAMPLING, snapshot
    from .client import request, stream
    from .cooldown import wait_until_cool
    from .prefill import Limits
else:
    from bench_decode import SAMPLING, snapshot
    from client import request, stream
    from cooldown import wait_until_cool
    from prefill import Limits

LENGTHS = (4000, 8000, 10000, 13849, 14000, 16000, 20000, 20080, 30000)
PREFILL = 'request_prefill_time_seconds_sum'
QUEUE = 'request_queue_time_seconds_sum'
COUNT = 'request_prefill_time_seconds_count'
COMPUTED = 'request_prefill_kv_computed_tokens_sum'
EXTRA = (PREFILL, QUEUE, COUNT)


def calibrate(port: int, model: str, effort: str, target: int, budget: int) -> tuple[dict, str]:
    """Place distinct facts near the beginning, middle and end of the same input."""
    rng = random.Random(target)
    codes = [str(n) for n in rng.sample(range(100000, 1000000), 3)]
    rows = [f'资料{i}：系统应分别记录请求的排队时间、上下文长度及输出速度。\n'
            for i in range(target // 10 + 1)]
    template = dict(model=model, chat_template_kwargs={'reasoning_effort': effort})
    n, extra = target // 30, 0
    for _ in range(8):
        text = (f'甲站编号是{codes[0]}。\n' + ''.join(rows[:n // 2])
                + f'乙站编号是{codes[1]}。\n' + ''.join(rows[n // 2:n])
                + 'END' + ' data' * extra + f'\n丙站编号是{codes[2]}。\n'
                + '按甲、乙、丙的顺序输出三个站的编号，只用半角逗号分隔，不要解释。')
        template['messages'] = [dict(role='user', content=text)]
        with request(port, '/tokenize', template) as (response, _):
            result = json.load(response)
        if result.get('max_model_len') and target + budget > result['max_model_len']:
            raise ValueError('prompt plus output exceeds context window')
        count = result['count']
        if count == target:
            body = dict(template, reasoning_effort=effort, max_tokens=budget, **SAMPLING)
            return body, ','.join(codes)
        if 0 <= extra + target - count <= 128:
            extra += target - count
        else:
            n, extra = max(1, int(n * (target - 64) / count)), 0
    raise ValueError(f'cannot calibrate {target}: got {count} tokens')


def validate_reply(row: dict, expected: str, target: int, budget: int) -> None:
    usage = row['usage']
    if (row['finish_reason'] != 'stop' or row['first_content_s'] is None or row['tool_calls']
            or row['text'].strip() != expected):
        raise ValueError('incomplete or incorrect three-fact retrieval')
    if (usage['prompt_tokens'] != target or not 0 < usage['completion_tokens'] <= budget
            or (usage.get('prompt_tokens_details') or {}).get('cached_tokens')):
        raise ValueError(f'unexpected usage: {usage}')


def request_digest(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def run(port: int, body: dict, expected: str, target: int) -> dict:
    gate = wait_until_cool()
    if not gate.ready:
        raise RuntimeError(f'cooldown failed: {gate}')
    before = snapshot(port, extra=EXTRA)
    row = stream(port, dict(body, cache_salt=secrets.token_hex(24)))
    after = snapshot(port, extra=EXTRA)
    validate_reply(row, expected, target, body['max_tokens'])
    checks = {COUNT: 1, 'request_success_total': 1, 'prompt_tokens_cached_total': 0,
              'num_preemptions_total': 0, COMPUTED: target}
    delta = {key: after[key] - before[key] for key in (*checks, PREFILL, QUEUE)}
    for key, value in checks.items():
        if delta[key] != value:
            raise ValueError(f'{key}: expected {value}, got {delta[key]}')
    if delta[PREFILL] <= 0 or delta[QUEUE] < 0 or delta[PREFILL] + delta[QUEUE] > row['first_content_s']:
        raise ValueError(f'inconsistent timing: {delta}')
    return dict(row, mode='single', host=socket.gethostname(), port=port,
                request_sha256=request_digest(body),
                model=body['model'], effort=body['reasoning_effort'], max_tokens=body['max_tokens'],
                **SAMPLING, total=target, cached=delta['prompt_tokens_cached_total'], new=delta[COMPUTED],
                preemptions=delta['num_preemptions_total'], queue_s=delta[QUEUE], kv_wait_s=0,
                prefill_s=delta[PREFILL], cooldown=asdict(gate))


def boundary_lengths(lengths: Sequence[int], limits: Limits) -> list[int]:
    """Include ±1 around segment limits and the page/alignment edges near each probe."""
    edges = {limits.min_tail, limits.max_segment}
    helper_max = limits.max_segment // limits.page * limits.page
    helper_min = -(-limits.min_helper // limits.page) * limits.page
    for helpers in (1, 2):
        edges.update((helpers * helper_min + limits.min_tail, helpers * helper_max + limits.min_tail,
                      helpers * helper_max + limits.max_segment))
    for length in lengths:
        for step in (limits.page, limits.tail_alignment):
            edges.update((length // step * step, -(-length // step) * step))
    return sorted(set(lengths) | {n + d for n in edges for d in (-1, 0, 1) if n + d >= 512})


def lab_port(value: str) -> int:
    port = int(value)
    if not 0 < port <= 65535 or port in (8000, 8004, 8080, 18003):
        raise argparse.ArgumentTypeError('expected an isolated lab port, never a serving port')
    return port


def parse_options(parser: argparse.ArgumentParser) -> argparse.Namespace:
    parser.add_argument('--isolated-host', required=True, help='exact hostname of lab replica')
    parser.add_argument('--port', type=lab_port, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--lengths', type=int, nargs='+', default=LENGTHS)
    parser.add_argument('--efforts', choices=['low', 'high'], nargs='+', default=['low', 'high'])
    parser.add_argument('--tokens', type=int, default=2048)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--boundaries', action='store_true', help='also probe ±1 near layout boundaries')
    parser.add_argument('--page', type=int, help='actual KV page size, required for boundary or route tests')
    parser.add_argument('--max-segment', type=int, default=6912)
    parser.add_argument('--min-tail', type=int, default=3072)
    parser.add_argument('--tail-alignment', type=int, default=32)
    args = parser.parse_args()
    if args.isolated_host != socket.gethostname():
        parser.error('run locally on the named lab replica, never on a serving host')
    if args.rounds < 3 or min(args.lengths) < 512 or args.tokens <= 0:
        parser.error('need >=3 rounds, >=512 prompt tokens and a positive output budget')
    if args.page is not None:
        try:
            args.limits = Limits(args.page, args.max_segment, args.min_tail, args.tail_alignment)
        except ValueError as exc:
            parser.error(str(exc))
    if args.boundaries:
        if args.page is None:
            parser.error('--boundaries requires --page')
        args.lengths = boundary_lengths(args.lengths, args.limits)
    return args


def main() -> None:
    args = parse_options(argparse.ArgumentParser(description=__doc__))
    for target in args.lengths:
        for effort in args.efforts:
            body, expected = calibrate(args.port, args.model, effort, target, args.tokens)
            measured = []
            for i in range(args.rounds + 1):
                row = run(args.port, body, expected, target)
                print(json.dumps(dict(row, round=i, warmup=i == 0), allow_nan=False), flush=True)
                if i:
                    measured.append(row)
            summary = {k: median(r[k] for r in measured) for k in (
                'queue_s', 'prefill_s', 'first_event_s', 'first_content_s')}
            print(json.dumps(dict(median_s=summary, rounds=args.rounds, mode='single', total=target,
                                  effort=effort, request_sha256=row['request_sha256'])), flush=True)


if __name__ == '__main__':
    main()
