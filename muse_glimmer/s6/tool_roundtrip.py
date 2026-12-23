"""Functional-only ABC tool turn. Called by s6.quality --tool-roundtrip."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from ..bench_decode import SAMPLING, TOOL
from ..bench_prefill import request_digest
from ..bench_session import prefix_bound, tokenize, tool_reply
from ..prefill import Layout
from .quality import generate, plans


def opening(port: int, effort: str, plan: Layout) -> tuple[dict, list[int], list[int]]:
    total = plan[-1].end
    body = dict(model='Muse-Glimmer-1.5-30B', tools=[TOOL], tool_choice='auto', max_tokens=2048,
                chat_template_kwargs={'reasoning_effort': effort}, reasoning_effort=effort,
                return_token_ids=True, stream=False, **SAMPLING)
    rows = [f'第{i}条：物流服务分别记录订单到达、入库、离库和交接状态。\n' for i in range(total // 10)]
    parts = ['甲段是 GL-。', '乙段是 62。', '丙段是 51。']
    n, pad = total // 32, 0
    for _ in range(8):
        text = ('订单号由三段直接拼接。' + parts[0] + '\n' + ''.join(rows[:n // 2])
                + parts[1] + '\n' + ''.join(rows[n // 2:n]) + 'END' + ' data' * pad + '\n'
                + parts[2] + '请按甲、乙、丙顺序拼接，保留甲段连字符。只调用一次 lookup_order 查询该订单。')
        body['messages'] = [dict(role='user', content=text)]
        ids = tokenize(port, body, total)
        if len(ids) == total:
            break
        if 0 <= pad + total - len(ids) <= 256:
            pad += total - len(ids)
        else:
            n, pad = max(1, int(n * (total - 128) / len(ids))), 0
    else:
        raise ValueError('cannot calibrate cross-segment tool input')
    offsets = []
    # Perturb the value alone; measure its token offset in the full chat template.
    for segment, part, substitute in zip(plan, parts, ('AB-', '83', '49')):
        changed = text.replace(part, part.split(' ')[0] + ' ' + substitute + '。')
        other = tokenize(port, dict(body, messages=[dict(role='user', content=changed)]))
        offset = prefix_bound(ids, 0, other)
        if not segment.start <= offset < segment.end - 8:
            raise ValueError('order fragment not in expected segment')
        offsets.append(offset)
    return body, ids, offsets


def verify(args: argparse.Namespace, metrics: list[int]) -> None:
    def run(payload: dict, ids: list[int], answer: str | None, layout: Layout) -> dict:
        row = generate(args.gateway, payload, ids, answer, layout, args.log, metrics,
                       stagger_tail=args.expect_stagger_tail, recv_ahead=args.expect_recv_ahead)
        return dict(row, request_sha256=request_digest(payload), plan=[asdict(s) for s in layout])

    _, initial = plans(args, 13849)
    _, backfill = plans(args, 20080)
    prompt, ids, offsets = opening(args.port, args.effort, initial)
    first = run(prompt, ids, None, initial)
    call, = first['tool_calls']
    fn = call['function']
    if (not call['id'].strip() or call['type'] != 'function' or fn['name'] != 'lookup_order'
            or json.loads(fn['arguments'], object_pairs_hook=tuple) != (('order_id', 'GL-6251'),)):
        raise ValueError('cross-segment lookup failed')
    previous = dict(text=first['answer'], tool_calls=[dict(id=call['id'], **fn)])
    reply, reply_ids = tool_reply(args.port, prompt, previous, 20080)
    second = run(reply, reply_ids, 'RX-825614', backfill)
    if first['session'] == second['session']:
        raise ValueError('reused wave session')
    print(json.dumps(dict(effort=args.effort, **SAMPLING, gateway=args.gateway, offsets=offsets,
                          opening=first, backfill=second), allow_nan=False), flush=True)
