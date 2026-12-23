"""One isolated dual-image/tool session plus a fresh-salt fork. Quality only."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import secrets
import socket

from .. import bench_session as session
from .. import bench_vision as vision
from ..client import stream
from ..cooldown import wait_until_cool


PORT = 18004
TOTAL = 4096
FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures'


def images(body: dict, salt: str) -> dict:
    # /tokenize and the two independent generation sessions get disjoint image UUIDs.
    first, *rest = body['messages']
    parts = [dict(p, uuid=f'{salt}-{i}') if 'image_url' in p else p
             for i, p in enumerate(first['content'])]
    return dict(body, messages=[dict(first, content=parts), *rest])


def backfill(root: dict, row: dict, expected: str, receipt: str) -> dict:
    call, = row['tool_calls']
    if (row['finish_reason'] != 'tool_calls' or not call['id'].strip() or call['name'] != 'submit'
            or json.loads(call['arguments'], object_pairs_hook=tuple) != (('result', expected),)):
        raise ValueError('wrong image order, OCR, chart answer, or tool invocation')
    fn = dict(name=call['name'], arguments=call['arguments'])
    assistant = dict(role='assistant', content=row['text'], tool_calls=[
        dict(id=call['id'], type='function', function=fn)])
    result = dict(role='tool', tool_call_id=call['id'], content=json.dumps(dict(receipt=receipt)))
    ask = dict(role='user', content='提交已经完成。请只输出刚收到的回执号 receipt，不再调用工具。')
    return dict(root, messages=[*root['messages'], assistant, result, ask])


def emit(turn: str, body: dict, ids: list[int], row: dict) -> None:
    digest = hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
    print(json.dumps(dict(turn=turn, quality_only=True, effort=body['reasoning_effort'],
                          **session.SAMPLING, tokenized_sha256=digest, **row),
                     ensure_ascii=False, allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--isolated-host', required=True)
    parser.add_argument('--effort', required=True, choices=('low', 'high'))
    args = parser.parse_args()
    if args.isolated_host != socket.gethostname():
        parser.error('requires an isolated local engine on port 18004')
    screen = vision.Image((FIXTURES / 'screen.png').read_bytes(), '735842')
    chart = vision.Image((FIXTURES / 'chart.png').read_bytes(), 'South')
    root, expected, slots = vision.calibrate(PORT, 'Muse-Glimmer-1.5-30B', args.effort, TOTAL,
                                            2048, 'multi', screen, chart, True)
    ids = session.tokenize(PORT, root)
    if len(ids) != TOTAL or vision.image_slots(ids, [s['image_sha256'] for s in slots]) != slots:
        raise ValueError('inconsistent image positions')
    salt = secrets.token_hex(24)
    metrics = (*vision.EXTRA, vision.QUERIES, vision.CACHED)
    gate = wait_until_cool()
    if not gate.ready:
        raise RuntimeError(f'failed cooldown: {gate}')
    before = session.snapshot(PORT, extra=metrics)
    first = stream(PORT, dict(images(root, salt), cache_salt=salt))
    after = session.snapshot(PORT, extra=metrics)
    times = vision.timings(before, after, TOTAL, first['first_event_s'], 2, False)
    usage = first['usage']
    if (usage['prompt_tokens'] != TOTAL or not 0 < usage['completion_tokens'] <= root['max_tokens']
            or (usage.get('prompt_tokens_details') or {}).get('cached_tokens')):
        raise ValueError('unexpected opening usage')
    emit('opening', root, ids, dict(first, **times, cooldown=asdict(gate), image_slots=slots,
                                    expected=expected, cached=0, new=TOTAL, preemptions=0,
                                    mm_cache_queries=2, mm_cache_hits=0))
    receipt = 'RC-' + str(secrets.randbelow(900000) + 100000)
    reply = backfill(root, first, expected, receipt)
    history = [ids]

    def check(turn: str, body: dict, answer: str, *, control: bool = False) -> tuple[dict, list[int]]:
        current = session.tokenize(PORT, body)
        key = secrets.token_hex(24) if control else salt
        payload = images(body, key)
        before = session.snapshot(PORT, extra=metrics)
        row = session.measure(PORT, payload, answer, len(current), salt=key,
                              phase='control' if control else 'session')
        after = session.snapshot(PORT, extra=metrics)
        hits = after[vision.CACHED] - before[vision.CACHED]
        queries = after[vision.QUERIES] - before[vision.QUERIES]
        common = max(session.prefix_bound(prev, 0, current) for prev in history)
        emit(turn, body, current, dict(row, expected=answer, common_prompt=common,
                                      mm_cache_queries=queries, mm_cache_hits=hits))
        if queries != 2 or hits not in (0, 1, 2) or (control and hits):
            raise ValueError('unexpected image cache counters')
        if not control and not 0 < row['cached'] <= common:
            raise ValueError('missing prefix reuse or hit beyond verified prompt prefix')
        history.append(current)
        return row, current

    result, _ = check('receipt', reply, receipt)
    history_messages = [*reply['messages'], dict(role='assistant', content=result['text'])]
    correction = str(int(screen.answer) + 1)
    corrected = dict(reply, messages=[*history_messages, dict(role='user', content=(
        f'更正：验证码更新为{correction}。只输出更新后的验证码，不再调用工具。'))])
    check('correction', corrected, correction)
    fork = dict(reply, messages=[*history_messages, dict(role='user', content=(
        '只输出原截图中的验证码和回执号 receipt，用半角逗号分隔，不再调用工具。'))])
    answer = f'{screen.answer},{receipt}'
    hot, hot_ids = check('fork', fork, answer)
    cold, cold_ids = check('fork_fresh', fork, answer, control=True)
    if hot_ids != cold_ids or hot['text'] != cold['text']:
        raise ValueError('hot and fresh-salt fork differ')


if __name__ == '__main__':
    main()
