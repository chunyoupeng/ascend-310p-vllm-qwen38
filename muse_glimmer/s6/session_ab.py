"""Exclusive .13 R2 experiment; alternate untouched and incremental text tokenization."""
from __future__ import annotations

import argparse
import json
import signal
import socket
import subprocess
from statistics import median

from muse_glimmer import bench_session as bench


MARKER = '/tmp/muse-session-tokens'
TAG = '[Muse session tokens] '


def docker(*args: str) -> str:
    return subprocess.run(['docker', *args], check=True, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=10).stdout


def stop(signum, frame):
    raise InterruptedError('session experiment stopped')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--container-id', required=True)
    parser.add_argument('--isolated-host', required=True)
    parser.add_argument('--effort', choices=['low', 'high'], required=True)
    args = parser.parse_args()
    cid = args.container_id
    if (socket.gethostname() != args.isolated_host or len(cid) != 12
            or not all(c in '0123456789abcdef' for c in cid)):
        parser.error('wrong host or missing experiment container ID')
    running = docker('ps', '--format', '{{.ID}} {{.Names}}').splitlines()
    if f'{cid} muse-r2-dflash-k5' not in running:
        parser.error('expected the dedicated R2 1+5 replica')
    docker('exec', cid, 'test', '!', '-e', MARKER)
    docker('exec', cid, 'test', '!', '-e', '/tmp/muse-overlap.start')
    signal.signal(signal.SIGTERM, stop)
    port, model, prompt = 18004, 'Muse-Glimmer-1.5-30B', 13849
    root, answer = bench.text_prompt(port, model, args.effort, prompt, 2048)
    groups = {False: [], True: []}
    order = (True, False)
    for i in range(4):
        for enabled in order:
            def emit(turn: str, row: dict) -> None:
                print(json.dumps(dict(container=cid, mode='single', host=args.isolated_host, port=port,
                      model=model, effort=args.effort, max_tokens=2048, **bench.SAMPLING, round=i,
                      warmup=i == 0, turn=turn, reuse=enabled, **row), allow_nan=False), flush=True)

            start = docker('exec', cid, 'date', '-u', '+%Y-%m-%dT%H:%M:%S.%NZ').strip()
            if enabled:
                docker('exec', cid, 'touch', MARKER)
            try:
                rows = bench.trial(port, root, answer, prompt, 20080, hot_only=True, emit=emit)
            finally:
                if enabled:
                    docker('exec', cid, 'unlink', MARKER)
            logs = docker('logs', '--since', start, cid)
            traces = [json.loads(line.split(TAG, 1)[1]) for line in logs.splitlines() if TAG in line]
            print(json.dumps(dict(round=i, reuse=enabled, traces=traces)), flush=True)
            if len(traces) != (len(rows) if enabled else 0):
                raise ValueError('unexpected renderer invocation count')
            for trace, (turn, row) in zip(traces, rows.items()):
                if (trace['digest'] != row['tokenized_sha256'] or trace['rows'] != row['total']
                        or (trace['reused'] > 0) != (turn != 'opening')):
                    raise ValueError(f'wrong tokenization or reuse for {turn}')
            if i:
                groups[enabled].append(rows)
        order = order[::-1]
    savings = {}
    for turn in groups[False][0]:
        for cold, hot in zip(groups[False], groups[True]):
            for key in ('request_sha256', 'tokenized_sha256', 'cached', 'new', 'text'):
                if cold[turn][key] != hot[turn][key]:
                    raise ValueError(f'unmatched {turn} {key}')
        savings[turn] = {k: median(a[turn][k] - b[turn][k] for a, b in zip(groups[False], groups[True]))
                         for k in (*bench.TIMES, 'server_ttft_s')}
    print(json.dumps(dict(rounds=3, baseline=bench.summarize(groups[False]),
                          candidate=bench.summarize(groups[True]), median_saved_s=savings),
                     allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
