"""Compare raw next-token probabilities on direct C vs a verified AC/ABC path.

Quality diagnostics only, never a latency sample. The omitted vocabulary is
not zero-filled, nor are the returned candidates renormalized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import secrets
import socket
from dataclasses import asdict
from pathlib import Path

from .. import bench_prefill as cold
from ..bench_routes import check_ranks
from ..bench_session import tokenize
from ..client import request
from ..cooldown import wait_until_cool
from ..prefill import Layout, Limits, candidates


def token_digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def probabilities(step: dict) -> dict[str, float]:
    top = step['top_logprobs']
    if not top:
        raise ValueError('missing output logprobs')
    result = {}
    for entry in [*top, step]:
        token, lp = entry['token'], entry['logprob']
        if (not token.startswith('token_id:') or not token[9:].isdigit()
                or not math.isfinite(lp) or lp > 0 or result.setdefault(token, lp) != lp):
            raise ValueError('invalid next-token logprobs')
    if sum(map(math.exp, result.values())) > 1.00001:
        raise ValueError('invalid probability mass')
    return result


def compare(direct: list[dict], wave: list[dict]) -> dict:
    """Bound TV via common candidates plus one unknown bucket, up to first fork."""
    comparisons = []
    if not direct or not wave:
        raise ValueError('empty output distribution')
    for left, right in zip(direct, wave):
        p, q = (probabilities(s) for s in (left, right))
        common = p.keys() & q.keys()
        diff = [math.exp(p[t]) - math.exp(q[t]) for t in common]
        lower = (sum(map(abs, diff)) + abs(sum(diff))) / 2
        upper = 1 - sum(math.exp(min(p[t], q[t])) for t in common)
        same = left['token'] == right['token']
        comparisons.append(dict(sampled_same=same, argmax_same=max(p, key=p.get) == max(q, key=q.get),
                                tv_lower=lower, tv_upper=max(lower, upper)))
        if not same:
            break
    return dict(same_tokens=len(direct) == len(wave) and comparisons[-1]['sampled_same'],
                compared=len(comparisons), argmax_matches=sum(x['argmax_same'] for x in comparisons),
                max_tv_lower=max(x['tv_lower'] for x in comparisons),
                max_tv_upper=max(x['tv_upper'] for x in comparisons), steps=comparisons)


def generate(port: int, body: dict, ids: list[int], expected: str | None, plan: Layout,
             log: Path, metrics: list[int], *, stagger_tail: int = 0, recv_ahead: int = 0) -> dict:
    gate = wait_until_cool([s.host for s in plan[:-1]])
    if not gate.ready:
        raise RuntimeError(f'cooldown failed: {gate}')
    before = [cold.snapshot(p, extra=cold.EXTRA) for p in metrics]
    with request(port, '/v1/chat/completions', dict(body, cache_salt=secrets.token_hex(24))) as (response, _):
        session = response.getheader('X-Muse-Wave')
        result = json.load(response)
    after = [cold.snapshot(p, extra=cold.EXTRA) for p in metrics]
    spans = [0] * (len(metrics) - len(plan)) + [s.end for s in plan]
    counters = []
    for old, new, end in zip(before, after, spans):
        checks = {cold.COUNT: int(end > 0), 'request_success_total': int(end > 0),
                  'num_preemptions_total': 0, cold.COMPUTED: end, 'prompt_tokens_cached_total': 0}
        delta = {k: new[k] - old[k] for k in checks}
        if delta != checks:
            raise ValueError(f'unexpected engine counters: {delta}, expected {checks}')
        counters.append(delta)
    if bool(session) != (len(plan) > 1):
        raise ValueError('unexpected route')
    if session:
        with log.open(encoding='utf-8') as stream:
            check_ranks(session, plan, stream, expect_stagger_tail=stagger_tail,
                        expect_recv_ahead=recv_ahead)
    choice, = result['choices']
    message, usage = choice['message'], result['usage']
    if (result['prompt_token_ids'] != ids or usage['prompt_tokens'] != len(ids)
            or not 0 < usage['completion_tokens'] <= body['max_tokens']
            or (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
            or message['role'] != 'assistant'):
        raise ValueError('invalid prompt, usage or role')
    row = dict(session=session, usage=usage, answer=message['content'], counters=counters,
               tokenized_sha256=token_digest(ids), returned_sha256=token_digest(result['prompt_token_ids']),
               cooldown=asdict(gate))
    if expected is None:
        if choice['finish_reason'] != 'tool_calls' or message['content']:
            raise ValueError('expected pure tool invocation')
        row['tool_calls'] = message['tool_calls']
    elif choice['finish_reason'] != 'stop' or message.get('tool_calls') or message['content'].strip() != expected:
        raise ValueError('invalid answer')
    if body.get('logprobs'):
        steps = choice['logprobs']['content']
        if len(steps) != usage['completion_tokens']:
            raise ValueError('incomplete output logprobs')
        row['logprobs'] = [dict(token=s['token'], logprob=s['logprob'], top_logprobs=[
            dict(token=t['token'], logprob=t['logprob']) for t in s['top_logprobs']]) for s in steps]
    return row


def plans(args: argparse.Namespace, total: int) -> tuple[Layout, Layout]:
    limits = Limits(128, args.max_segment, tail_alignment=1,
                    helper_page_shift=tuple(args.helper_page_shift))
    layouts = candidates(total, decoder=args.isolated_host, helpers=args.helper,
                         reserved=args.reserved, limits=limits)
    for plan in layouts:
        if [s.host for s in plan[:-1]] == args.helper:
            return layouts[0], plan
    raise ValueError(f'no collaborative layout for {total} tokens and {limits}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isolated-host', required=True)
    parser.add_argument('--helper', action='append', required=True)
    parser.add_argument('--helper-port', action='append', type=cold.lab_port, required=True)
    parser.add_argument('--reserved', required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--port', type=cold.lab_port, default=18004)
    parser.add_argument('--gateway', type=cold.lab_port, default=18005)
    parser.add_argument('--lengths', type=int, nargs='+', default=[14000, 20000])
    parser.add_argument('--effort', choices=['low', 'high'], required=True)
    parser.add_argument('--max-segment', type=int, default=6912)
    parser.add_argument('--helper-page-shift', type=int, nargs='+', default=[])
    parser.add_argument('--expect-stagger-tail', type=int, choices=(0, 1), default=0)
    parser.add_argument('--expect-recv-ahead', type=int, choices=(0, 1), default=0)
    parser.add_argument('--trace-direct', action='store_true', help='synchronize direct prefill for chunk diagnostics')
    parser.add_argument('--tool-roundtrip', action='store_true', help='instead check a 13849/20080 cross-segment tool turn')
    args = parser.parse_args()
    metrics = [*args.helper_port, args.port]
    if (args.isolated_host != socket.gethostname() or not args.log.is_file()
            or len(args.helper_port) != len(args.helper) or len(args.helper) not in (1, 2)
            or len({*metrics, args.gateway}) != len(args.helper) + 2):
        parser.error('requires an isolated AC/ABC deployment with merged logs')
    if args.tool_roundtrip:
        from .tool_roundtrip import verify
        if len(args.helper) != 2 or args.trace_direct:
            parser.error('tool check requires ABC without tracing')
        verify(args, metrics)
        return
    for total in args.lengths:
        single, plan = plans(args, total)
        body, expected = cold.calibrate(args.port, 'Muse-Glimmer-1.5-30B', args.effort, total, 2048)
        body.update(logprobs=True, top_logprobs=20, return_tokens_as_token_ids=True,
                    return_token_ids=True, stream=False)
        ids = tokenize(args.port, body, total)
        if len(ids) != total:
            raise ValueError('unexpected calibrated length')
        control = dict(body, vllm_xargs={'muse_chunk_trace': 1}) if args.trace_direct else body
        direct = generate(args.port, control, ids, expected, single, args.log, metrics)
        wave = generate(args.gateway, body, ids, expected, plan, args.log, metrics,
                        stagger_tail=args.expect_stagger_tail, recv_ahead=args.expect_recv_ahead)
        print(json.dumps(dict(total=total, effort=args.effort, request_sha256=cold.request_digest(body),
                              control_sha256=cold.request_digest(control), trace_direct=args.trace_direct,
                              gateway=args.gateway, stagger_tail=args.expect_stagger_tail,
                              recv_ahead=args.expect_recv_ahead, helper_page_shift=args.helper_page_shift,
                              plan=[asdict(s) for s in plan], direct=direct, wave=wave,
                              comparison=compare(direct['logprobs'], wave['logprobs'])),
                         allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
