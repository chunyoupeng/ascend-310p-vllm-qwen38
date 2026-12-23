"""Compare direct C vs one isolated S6 gateway (AC or ABC), never live traffic."""
from __future__ import annotations

import argparse
import json
import math
import re
import secrets
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from typing import Iterable

from . import bench_prefill as cold
from .client import stream
from .cooldown import wait_until_cool
from .prefill import Layout, Segment, candidates


CLOCKS = ('queue_s', 'kv_wait_s', 'prefill_s', 'first_event_s', 'first_content_s')


def check_ranks(session: str, plan: Layout, logs: Iterable[str], *,
                expect_stagger_tail: int | None = None,
                expect_recv_ahead: int | None = None) -> dict[str, list[float]]:
    """S6 emits one record per TP4 rank only after 52 layers and successful wire close."""
    if not re.fullmatch('[a-f0-9]{32}', session):
        raise ValueError('missing or invalid wave session')
    names = {2: 'AC', 3: 'ABC'}[len(plan)]
    remaining = {(role, rank) for role in names for rank in range(4)}
    waits = {s.host: [0.] * 4 for s in plan}
    for line in logs:
        if session not in line or '[Muse wave] ' not in line:
            continue
        entry = json.loads(line.split('[Muse wave] ', 1)[1])
        if entry['session'] != session:
            continue
        role, rank = entry['role'], entry['rank']
        if (any(type(entry[k]) is not int for k in ('rank', 'start', 'rows', 'layers'))
                or (role, rank) not in remaining):
            raise ValueError('duplicate or unexpected TP4 rank')
        remaining.remove((role, rank))
        segment = plan[names.index(role)]
        if (entry['start'] != segment.start or entry['rows'] != segment.end - segment.start
                or entry['layers'] != 52 or not 0 <= entry['wait_s'] <= entry['elapsed_s']
                or not 0 < entry['elapsed_s'] < math.inf):
            raise ValueError('inconsistent wave coverage or timing')
        if expect_stagger_tail is not None:
            enabled = role == 'C' and bool(expect_stagger_tail)
            expected_layers = 52 if enabled or entry['rows'] % 32 == 0 else 0
            if (entry.get('stagger_tail') is not enabled or type(entry.get('stagger_layers')) is not int
                    or entry['stagger_layers'] != expected_layers):
                raise ValueError(f'{role}{rank}: expected stagger_tail={enabled}, layers={expected_layers}')
        if expect_recv_ahead is not None:
            enabled = role == 'C' and bool(expect_recv_ahead)
            if entry.get('recv_ahead') is not enabled:
                raise ValueError(f'{role}{rank}: expected recv_ahead={enabled}')
        waits[segment.host][rank] = entry['wait_s']
    if remaining:
        raise ValueError(f'missing wave ranks: {sorted(remaining)}')
    return waits


def measure(args: argparse.Namespace, plan: Layout, body: dict, expected: str) -> dict:
    gate = wait_until_cool(peers=args.helper, port=args.ssh_port)
    if not gate.ready:
        raise RuntimeError(f'cooldown failed: {gate}')
    ports = [*args.helper_port, args.port]
    before = [cold.snapshot(p, extra=cold.EXTRA) for p in ports]
    row = stream(args.gateway, dict(body, cache_salt=secrets.token_hex(24)), wave=True)
    after = [cold.snapshot(p, extra=cold.EXTRA) for p in ports]
    total = plan[-1].end
    cold.validate_reply(row, expected, total, body['max_tokens'])
    session = row['session']
    actual = plan if session else (Segment(plan[-1].host, 0, total),)
    if session:
        with args.log.open(encoding='utf-8') as logs:
            waits = check_ranks(session, plan, logs, expect_stagger_tail=args.expect_stagger_tail,
                                expect_recv_ahead=args.expect_recv_ahead)
    else:
        waits = {actual[0].host: [0.] * 4}
    timings = {}
    for s, old, new in zip(plan, before, after):
        used = int(bool(session) or s.host == actual[-1].host)
        checks = {cold.COUNT: used, 'request_success_total': used, 'prompt_tokens_cached_total': 0,
                  'num_preemptions_total': 0, cold.COMPUTED: s.end * used}
        for k, want in checks.items():
            if new[k] - old[k] != want:
                raise ValueError(f'{s.host} {k}: expected {want}, got {new[k] - old[k]}')
        if used:
            queue, prefill = (new[k] - old[k] for k in (cold.QUEUE, cold.PREFILL))
            if queue < 0 or prefill <= 0 or queue + prefill > row['first_content_s']:
                raise ValueError('inconsistent worker timing')
            timings[s.host] = dict(queue_s=queue, prefill_s=prefill, rank_wait_s=waits[s.host])
    return dict(row, mode='collaborative' if session else 'single_fallback', port=args.gateway,
                requested=[asdict(s) for s in plan], actual=[asdict(s) for s in actual], timings=timings,
                total=total, new=sum(s.end - s.start for s in actual), cached=0, preemptions=0,
                prefill_s=timings[plan[-1].host]['prefill_s'], queue_s=max(t['queue_s'] for t in timings.values()),
                kv_wait_s=max(max(v) for v in waits.values()), cooldown=asdict(gate))


def compare(args: argparse.Namespace, total: int, effort: str) -> None:
    plans = candidates(total, decoder=args.isolated_host, helpers=args.helper,
                       reserved=args.reserved, limits=args.limits)
    hosts = (*args.helper, args.isolated_host)
    plan = next((p for p in plans if tuple(s.host for s in p) == hosts), None)
    if args.wave_only and not plan:
        raise ValueError('wave-only trial requires a supported layout')
    body, expected = cold.calibrate(args.port, args.model, effort, total, args.tokens)
    group = dict(model=args.model, effort=effort, total=total, max_tokens=args.tokens, **cold.SAMPLING,
                 request_sha256=cold.request_digest(body), expect_stagger_tail=args.expect_stagger_tail,
                 expect_recv_ahead=args.expect_recv_ahead, helper_page_shift=args.helper_page_shift)
    samples = {1: [], len(hosts): []}
    fallback = False
    sessions = set()
    for i in range(args.rounds + 1):
        order = [len(hosts)] if args.wave_only else [1, len(hosts)] if plan else [1]
        for n in (reversed(order) if i % 2 else order):
            if n == 1:
                row = cold.run(args.port, body, expected, total)
            else:
                row = measure(args, plan, body, expected)
                if row['mode'] == 'single_fallback':
                    fallback = True
                elif row['session'] in sessions:
                    raise ValueError('repeated wave session')
                else:
                    sessions.add(row['session'])
            print(json.dumps(dict(group, **row, round=i, warmup=i == 0), allow_nan=False), flush=True)
            if i:
                samples[n].append(row)
    medians = {n: {k: median(r[k] for r in rows) for k in CLOCKS}
               for n, rows in samples.items() if rows and (n == 1 or not fallback)}
    gain = (medians[1]['first_content_s'] - medians[len(hosts)]['first_content_s']
            if 1 in medians and len(hosts) in medians else None)
    print(json.dumps(dict(group, rounds=args.rounds, median_s=medians, skipped=not plan,
                          fallback=fallback, min_gain_s=args.min_gain_s, gain_s=gain,
                          wave_only=args.wave_only,
                          best_hosts=None if args.wave_only else
                          len(hosts) if gain is not None and gain > args.min_gain_s else 1),
                     allow_nan=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reserved', required=True, help='distinct serving host, never used for trials')
    parser.add_argument('--helper', required=True, action='append', help='SSH host in segment order')
    parser.add_argument('--helper-port', required=True, type=cold.lab_port, action='append',
                        help='loopback port forwarded to helper metrics, in segment order')
    parser.add_argument('--gateway', required=True, type=cold.lab_port)
    parser.add_argument('--ssh-port', type=int, default=9221)
    parser.add_argument('--log', required=True, type=Path, help='live merged S6 worker log on decoder')
    parser.add_argument('--min-gain-s', type=float, default=0)
    parser.add_argument('--wave-only', action='store_true', help='measure a wave cohort without selecting a route')
    parser.add_argument('--expect-stagger-tail', type=int, choices=(0, 1),
                        help='require C tail switch and executed stagger layer counts on every rank')
    parser.add_argument('--expect-recv-ahead', type=int, choices=(0, 1),
                        help='require the receive-ahead mode on C only, or off on all ranks')
    parser.add_argument('--helper-page-shift', type=int, nargs='+', default=[],
                        help='signed page deltas in helper order; C keeps the exact residual length')
    args = cold.parse_options(parser)
    hosts = [args.reserved, *args.helper, args.isolated_host]
    if (args.page != 128 or args.min_tail != 3072 or args.tail_alignment not in (1, 32)
            or not 3072 <= args.max_segment <= 8192 or args.max_segment % 128
            or len(args.helper) not in (1, 2) or len(args.helper_port) != len(args.helper)
            or len(set([args.port, args.gateway, *args.helper_port])) != len(args.helper_port) + 2
            or not all(re.fullmatch(r'[\w.][\w.-]*', h) for h in hosts)
            or len(set(hosts)) != len(hosts) or 'local' in args.helper
            or not args.log.is_file() or not 0 < args.ssh_port <= 65535
            or not math.isfinite(args.min_gain_s) or args.min_gain_s < 0):
        parser.error('check S6 limits, distinct hosts/ports, log and margin')
    if args.helper_page_shift:
        if len(args.helper_page_shift) != len(args.helper):
            parser.error('expected one signed page delta per helper')
        args.limits = replace(args.limits, helper_page_shift=tuple(args.helper_page_shift))
    for total in args.lengths:
        for effort in args.efforts:
            compare(args, total, effort)


if __name__ == '__main__':
    main()
