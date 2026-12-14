#!/usr/bin/env python3
"""Synthetic growing support transcript on one drained TP4 replica, not the router."""
from __future__ import annotations

import argparse
import json
import re
import secrets
import subprocess

if __package__:
    from . import bench_v4_decode as decode
else:
    import bench_v4_decode as decode


BOUNDARIES = (6656, 7168, 8192, 9728)
EVENT = re.compile(rb'\[DraftPrefix\] (snapshot|restored) H=(\d+) rows=(\d+) rank=(\d+)')


Event = tuple[str, int, int, int]


def events(container: str) -> list[Event]:
    logs = subprocess.check_output(['docker', 'logs', container], stderr=subprocess.STDOUT)
    return [(kind.decode(), int(h), int(rows), int(rank)) for kind, h, rows, rank in EVENT.findall(logs)]


def check(row: dict, actual: list[Event], previous: int,
          boundary: int, repeat: bool, chain: bool) -> None:
    cached = boundary if repeat else previous
    if row['cached'] != cached or row['prompt'] != boundary + 160:
        raise ValueError(f'wrong native prefix at {boundary}: {row["cached"]}, {row["prompt"]}')
    rows = 2048 if chain else min(2048, boundary - previous)
    expected = [('restored' if repeat else 'snapshot', boundary, rows)]
    if not repeat and previous and chain:
        expected.insert(0, ('restored', previous, 2048))
    # Ranks interleave, but every rank must restore before publishing.
    if len(actual) != 4 * len(expected) or any(
            [event[:3] for event in actual if event[3] == rank] != expected for rank in range(4)):
        raise ValueError(f'wrong history at {boundary}: {actual}, expected {expected} per rank')


def tokenize(base: str, text: str) -> list[int]:
    with decode.suite._post(base, '/tokenize', dict(model=decode.MODEL, prompt=text)) as response:
        return json.load(response)['tokens']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('container')
    parser.add_argument('--expect', choices=('v5', 'chain'), required=True)
    parser.add_argument('--port', type=int, default=18004)
    parser.add_argument('--seed', type=int, default=6251)
    args = parser.parse_args()
    if args.port in (8000, 8080) or args.container.startswith('-'):
        parser.error('use a drained test container and a dedicated port')
    base = f'http://127.0.0.1:{args.port}'
    doc = tokenize(base, ''.join(
        f'工单{i:04d}：签收异常先核对订单和物流记录，登记处理进度，不得承诺退款。\n'
        for i in range(500)))
    question = tokenize(base, '\n用户：物流显示已签收，但我没有收到货。请说明需补充的材料和后续流程。\n客服：')
    if len(doc) < BOUNDARIES[-1] + 160 or len(question) > 160 - 64:
        raise ValueError('unexpected tokenizer lengths')
    # Preserve 64 lookahead IDs beyond each checkpoint, not the private question.
    # Keep tail + generated tokens well below the next 512-token boundary.
    salt = secrets.token_hex(24)
    previous = 0
    before = events(args.container)
    for index, boundary in enumerate(BOUNDARIES):
        ids = doc[:boundary + 160 - len(question)] + question
        for phase in ('grow', 'repeat'):
            row = decode.run(base, f'chain-{boundary}-{phase}', dict(prompt=ids, cache_salt=salt),
                             192, args.seed + index, 0.6, False)
            after = events(args.container)
            if after[:len(before)] != before:
                raise ValueError('container log changed during measurement')
            check(row, after[len(before):], previous, boundary, phase == 'repeat', args.expect == 'chain')
            before = after
        previous = boundary


if __name__ == '__main__':
    main()
