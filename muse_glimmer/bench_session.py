"""Paired prefix-reuse trials on one isolated Muse TP4 loopback replica. Output: JSONL."""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import socket
from collections.abc import Callable
from dataclasses import asdict
from statistics import median

from .bench_decode import SAMPLING, calibrate as tool_prompt, snapshot
from .bench_prefill import COMPUTED, COUNT, EXTRA, PREFILL, QUEUE, calibrate as text_prompt, lab_port
from .client import request, stream
from .cooldown import wait_until_cool

CACHED = 'prompt_tokens_cached_total'
TTFT = 'time_to_first_token_seconds_sum'
TTFT_COUNT = 'time_to_first_token_seconds_count'
SESSION_METRICS = (*EXTRA, TTFT, TTFT_COUNT)
TIMES = ('queue_s', 'prefill_s', 'first_event_s', 'first_content_s')


def tokenize(port: int, body: dict, target: int = 0) -> list[int]:
    template = {k: body[k] for k in ('model', 'messages', 'tools', 'tool_choice', 'chat_template_kwargs')
                if k in body}
    with request(port, '/tokenize', template) as (response, _):
        result = json.load(response)
    ids = result['tokens']
    if not ids or len(ids) != result['count'] or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError('missing or invalid token IDs')
    if max(len(ids), target) + body['max_tokens'] > result['max_model_len']:
        raise ValueError('prompt plus output exceeds context window')
    return ids


def prefix_bound(previous: list[int], generated: int, current: list[int]) -> int:
    """Generated IDs are unknown; they can extend a match only after the whole prior prompt."""
    for i, (a, b) in enumerate(zip(previous, current)):
        if a != b:
            return i
    return min(len(current), len(previous) + generated)


def text_branches(root: dict, answer: str, expected: str) -> dict[str, tuple[dict, str]]:
    a, b, c = expected.split(',')
    correction = str(int(b) + 1)
    code = '\n'.join(f'stations[{i}] = {900000 + i}' for i in range(512))
    prompts = {
        'short': (f'更正：乙站编号改为{correction}。只输出最新乙站编号。', correction),
        'fork': ('请只输出原始的乙站编号。', b),
        'code': (f'```python\nstations = {{}}\n{code}\n```\n'
                 '只输出甲站编号、stations[251] 的值和丙站编号，用半角逗号分隔。', f'{a},900251,{c}'),
    }
    history = [*root['messages'], dict(role='assistant', content=answer)]
    return {case: (dict(root, messages=[*history, dict(role='user', content=text)]), result)
            for case, (text, result) in prompts.items()}


def tool_reply(port: int, root: dict, row: dict, target: int) -> tuple[dict, list[int]]:
    call, = row['tool_calls']
    fn = dict(name=call['name'], arguments=call['arguments'])
    assistant = dict(role='assistant', content=row['text'],
                     tool_calls=[dict(id=call['id'], type='function', function=fn)])
    padding = 0
    for _ in range(8):
        content = json.dumps(dict(order_id='GL-6251', history=' data' * padding,
                                  status='已签收', receipt='RX-825614'), ensure_ascii=False)
        tool = dict(role='tool', tool_call_id=call['id'], content=content)
        question = dict(role='user', content='请只输出该订单的签收码 receipt，不要解释。')
        body = dict(root, messages=[*root['messages'], assistant, tool, question])
        ids = tokenize(port, body, target)
        if len(ids) == target:
            return body, ids
        padding += target - len(ids)
        if padding < 0:
            break
    raise ValueError(f'cannot calibrate tool reply to {target} tokens')


def measure(port: int, body: dict, expected: str | None, total: int, *, salt: str, phase: str) -> dict:
    gate = wait_until_cool()
    if not gate.ready:
        raise RuntimeError(f'cooldown failed: {gate}')
    before = snapshot(port, extra=SESSION_METRICS)
    row = stream(port, dict(body, cache_salt=salt))
    after = snapshot(port, extra=SESSION_METRICS)
    calls = row['tool_calls']
    if expected is None:
        if (row['finish_reason'] != 'tool_calls' or len(calls) != 1 or not calls[0]['id'].strip()
                or calls[0]['name'] != 'lookup_order'
                or json.loads(calls[0]['arguments']) != {'order_id': 'GL-6251'}):
            raise ValueError(f'{phase}: invalid order lookup, response={row!r}')
    elif (row['finish_reason'] != 'stop' or calls or row['first_content_s'] is None
          or row['text'].strip() != expected):
        raise ValueError(f'{phase}: expected {expected!r}, response={row!r}')
    usage = row['usage']
    delta = {k: after[k] - before[k] for k in (*SESSION_METRICS, CACHED, COMPUTED,
                                               'request_success_total', 'num_preemptions_total')}
    cached = delta[CACHED]
    reported = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    if (delta[COUNT] != 1 or delta['request_success_total'] != 1 or delta['num_preemptions_total']
            or usage['prompt_tokens'] != total or not 0 < usage['completion_tokens'] <= body['max_tokens']
            or not 0 <= cached < total or int(cached) != cached or cached + delta[COMPUTED] != total
            or (reported is not None and reported != cached) or (phase != 'session' and cached)):
        raise ValueError(f'inconsistent usage, cache or request counters: {usage}, {delta}')
    if (delta[TTFT_COUNT] != 1 or delta[TTFT] <= 0 or delta[QUEUE] < 0 or delta[PREFILL] <= 0
            or delta[QUEUE] + delta[PREFILL] > row['first_event_s']):
        raise ValueError(f'inconsistent timing: {delta}')
    return dict(row, phase=phase, total=total, cached=int(cached), new=int(delta[COMPUTED]),
                queue_s=delta[QUEUE], prefill_s=delta[PREFILL], cooldown=asdict(gate), kv_wait_s=0,
                server_ttft_s=delta[TTFT], preemptions=delta['num_preemptions_total'],
                request_sha256=hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest())


def trial(port: int, root: dict, expected: str | None, prompt: int, tool_total: int,
          *, hot_only: bool = False, emit: Callable[[str, dict], None] | None = None) -> dict[str, dict]:
    rows: dict[str, dict] = {}

    def record(turn: str, row: dict, ids: list[int]) -> None:
        row['tokenized_sha256'] = hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
        rows[turn] = row
        if emit is not None:
            emit(turn, row)

    salt = secrets.token_hex(24)
    root_ids = tokenize(port, root, tool_total if expected is None else prompt)
    if len(root_ids) != prompt:
        raise ValueError('unexpected opening length')
    opening = measure(port, root, expected, prompt, salt=salt, phase='opening')
    record('opening', opening, root_ids)
    if expected is None:
        body, ids = tool_reply(port, root, opening, tool_total)
        branches = {'tool_reply': (body, 'RX-825614', ids)}
    else:
        branches = {case: (body, answer, tokenize(port, body)) for case, (body, answer)
                    in text_branches(root, opening['text'], expected).items() if not hot_only or case != 'code'}
    # Finish all same-session turns before cold controls can evict the shared prefix.
    history = [(root_ids, opening['usage']['completion_tokens'])]
    for case, (body, answer, ids) in branches.items():
        bound = max(prefix_bound(prev, generated, ids) for prev, generated in history)
        row = measure(port, body, answer, len(ids), salt=salt, phase='session')
        if row['cached'] > bound:
            raise ValueError(f'{case}: cache hit extends past known session prefix bound {bound}')
        record(case, dict(row, prefix_bound=bound), ids)
        history.append((ids, row['usage']['completion_tokens']))
    if hot_only:
        return rows
    for case, (body, answer, ids) in branches.items():
        record(case + '_cold', measure(port, body, answer, rows[case]['total'],
                                        salt=secrets.token_hex(24), phase='control'), ids)
    return rows


def summarize(trials: list[dict[str, dict]]) -> dict:
    result = {}
    for case in trials[0]:
        rows = [trial[case] for trial in trials]
        times = {k: median(row[k] for row in rows) if all(row[k] is not None for row in rows) else None
                 for k in TIMES}
        stats = dict(median_s=times, median_cached=median(row['cached'] for row in rows),
                     median_new=median(row['new'] for row in rows))
        if rows[0]['phase'] == 'session':
            if case + '_cold' in trials[0]:
                stats['median_saved_s'] = {k: median(t[case + '_cold'][k] - t[case][k] for t in trials)
                                           for k in TIMES}
            high = sum(row['cached'] / row['total'] >= 0.95 for row in rows)
            stats['high_hit_rounds'] = high
            stats['event_goal_met'] = times['first_event_s'] <= 0.5 if high == len(rows) else None
        result[case] = stats
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isolated-host', required=True)
    parser.add_argument('--port', type=lab_port, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--cases', nargs='+', choices=['text', 'tool'], default=['text', 'tool'])
    parser.add_argument('--efforts', nargs='+', choices=['low', 'high'], default=['low', 'high'])
    parser.add_argument('--prompt', type=int, default=13849)
    parser.add_argument('--tool-total', type=int, default=20080)
    parser.add_argument('--tokens', type=int, default=2048)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--hot-only', action='store_true',
                        help='text opening + correction and fork only; no cold controls or savings estimate')
    args = parser.parse_args()
    if args.isolated_host != socket.gethostname() or args.port < 1024:
        parser.error('use only the named isolated replica and a dedicated lab port')
    if args.prompt < 512 or args.tokens < 1 or args.rounds < 3:
        parser.error('need >=512 prompt tokens, positive output budget and >=3 measured rounds')
    if args.hot_only and args.cases != ['text']:
        parser.error('--hot-only requires --cases text')
    if 'tool' in args.cases and args.tool_total <= args.prompt:
        parser.error('tool reply needs room beyond the opening prompt')
    for case in args.cases:
        for effort in args.efforts:
            if case == 'text':
                root, expected = text_prompt(args.port, args.model, effort, args.prompt, args.tokens)
            else:
                root = tool_prompt(args.port, args.model, 'tool', effort, args.prompt, args.tokens)
                expected = None
            group = dict(mode='single', host=args.isolated_host, port=args.port, model=args.model,
                         scenario=case, effort=effort, max_tokens=args.tokens, hot_only=args.hot_only, **SAMPLING)
            measured = []
            for i in range(args.rounds + 1):
                def emit(turn: str, row: dict) -> None:
                    print(json.dumps(dict(group, turn=turn, round=i, warmup=i == 0, **row),
                                     allow_nan=False, ensure_ascii=False), flush=True)

                rows = trial(args.port, root, expected, args.prompt, args.tool_total,
                             hot_only=args.hot_only, emit=emit)
                if i:
                    measured.append(rows)
            print(json.dumps(dict(group, rounds=args.rounds, summary=summarize(measured)),
                             allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
