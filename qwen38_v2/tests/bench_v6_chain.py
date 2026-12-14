#!/usr/bin/env python3
"""Synthetic growing support transcript on one drained TP4 replica, not the router.

Use --offline chain.jsonl to recheck all four pairs and report the final three
extensions and repeats separately. Rank events are only available online.
"""
from __future__ import annotations

import argparse
import json
import re
import secrets
import subprocess
from pathlib import Path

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


def check_prefix(row: dict, previous: int, boundary: int, repeat: bool) -> None:
    cached = boundary if repeat else previous
    if (type(row.get('cached')) is not int or row['cached'] != cached or
            type(row.get('prompt')) is not int or row['prompt'] != boundary + 160):
        raise ValueError(f'wrong native prefix at {boundary}: {row.get("cached")}, {row.get("prompt")}')


def check(row: dict, actual: list[Event], previous: int,
          boundary: int, repeat: bool, chain: bool) -> None:
    check_prefix(row, previous, boundary, repeat)
    rows = 2048 if chain else min(2048, boundary - previous)
    expected = [('restored' if repeat else 'snapshot', boundary, rows)]
    if not repeat and previous and chain:
        expected.insert(0, ('restored', previous, 2048))
    # Ranks interleave, but every rank must restore before publishing.
    if len(actual) != 4 * len(expected) or any(
            [event[:3] for event in actual if event[3] == rank] != expected for rank in range(4)):
        raise ValueError(f'wrong history at {boundary}: {actual}, expected {expected} per rank')


def check_pair(grow: dict, repeat: dict, boundary: int, seed: int) -> None:
    for row, phase in ((grow, 'grow'), (repeat, 'repeat')):
        if row['case'] != f'chain-{boundary}-{phase}' or row['seed'] != seed:
            raise ValueError(f'expected chain-{boundary}-{phase} with seed {seed}')
        # decode.run validates per-position counts when exported, but they
        # are mandatory for this benchmark, even if both requests omit them.
        if 'accepted_per_pos' not in row:
            raise ValueError(f'missing accepted_per_pos in {row["case"]}')
    for field in ('sha256', 'steps', 'accepted_per_pos'):
        if grow[field] != repeat[field]:
            raise ValueError(f'grow/repeat mismatch at {boundary}: {field}')


def offline(path: Path, seed: int | None = None) -> dict:
    # Keep the existing online runner usable on its own on the test host.
    if __package__:
        from .compare_v6_decode import read_rows, summarize
    else:
        from compare_v6_decode import read_rows, summarize

    rows = read_rows(path)
    if len(rows) != 2 * len(BOUNDARIES):
        raise ValueError(f'expected four grow/repeat pairs, got {len(rows)} rows')
    if seed is None:
        seed = rows[0]['seed']
    previous = 0
    for index, boundary in enumerate(BOUNDARIES):
        grow, repeat = rows[2 * index:2 * index + 2]
        check_prefix(grow, previous, boundary, False)
        check_prefix(repeat, previous, boundary, True)
        check_pair(grow, repeat, boundary, seed + index)
        previous = boundary
    # The first pair initializes history; only the next three extend it.
    return dict(pairs=len(BOUNDARIES), rank_events_checked=False,
                grow=summarize(rows[2::2]), repeat=summarize(rows[3::2]))


def tokenize(base: str, text: str) -> list[int]:
    with decode.suite._post(base, '/tokenize', dict(model=decode.MODEL, prompt=text)) as response:
        return json.load(response)['tokens']


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('container', nargs='?')
    parser.add_argument('--offline', type=Path, metavar='PATH', help='check existing chain JSONL without Docker or HTTP')
    parser.add_argument('--expect', choices=('v5', 'chain'))
    parser.add_argument('--port', type=int, default=18004)
    parser.add_argument('--seed', type=int, help='first seed (default: 6251 online, inferred offline)')
    args = parser.parse_args()
    if args.offline:
        if args.container or args.expect:
            parser.error('--offline cannot verify container rank events; omit container and --expect')
        try:
            print(json.dumps(offline(args.offline, args.seed), allow_nan=False))
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        return
    if not args.container or not args.expect:
        parser.error('online mode requires container and --expect')
    if args.seed is None:
        args.seed = 6251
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
        pair = []
        for phase in ('grow', 'repeat'):
            row = decode.run(base, f'chain-{boundary}-{phase}', dict(prompt=ids, cache_salt=salt),
                             192, args.seed + index, 0.6, False)
            after = events(args.container)
            if after[:len(before)] != before:
                raise ValueError('container log changed during measurement')
            check(row, after[len(before):], previous, boundary, phase == 'repeat', args.expect == 'chain')
            pair.append(row)
            before = after
        check_pair(*pair, boundary, args.seed + index)
        previous = boundary


if __name__ == '__main__':
    main()
