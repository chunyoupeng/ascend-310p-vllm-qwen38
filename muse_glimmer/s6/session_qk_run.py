"""R2 Q6 on a reserved lab replica: native audit first, then a separate joint-QK group."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import socket

from muse_glimmer import bench_session as bench
from .session_ab import MARKER, TAG, docker, stop


QK_TAG = '[Muse hot QK] '


def validate(rows: dict[str, dict], traces: list[dict], mode: str) -> None:
    if len(traces) != 8:
        raise ValueError('expected TP4 for each real session suffix')
    for case in ('short', 'fork'):
        row = rows[case]
        hits = [t for t in traces if t['digest'] == row['tokenized_sha256']]
        if (len(hits) != 4 or {t['rank'] for t in hits} != set(range(4))
                or any(not t['complete'] or t['mode'] != mode or t['mismatches'] != 0
                       or t['layers'] != 52 or t['rope'] != 39 or t['start'] != row['cached']
                       or t['rows'] != row['new'] for t in hits)):
            raise ValueError(f'incomplete or different QK path for {case}')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--container-id', required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    args = parser.parse_args()
    cid = args.container_id
    if (len(cid) != 12 or not all(c in '0123456789abcdef' for c in cid)
            or f'{cid} muse-r2-dflash-k5' not in docker('ps', '--format', '{{.ID}} {{.Names}}').splitlines()):
        parser.error('expected the dedicated R2 1+5 replica')
    data = [json.loads(line) for line in args.baseline.read_text().splitlines()]
    refs = {(r['round'], r['turn']): r for r in data if 'turn' in r and r['reuse']}
    reuse = {t['digest']: t['reused'] for g in data for t in g.get('traces', ())}
    if (not data[-1].get('candidate') or len(refs) != 12 or len(reuse) != 3
            or any(r['container'] != cid or r['cooldown']['max_c_exclusive'] != 68 for r in refs.values())):
        parser.error('need a complete same-engine, 68 C incremental tokenization control')
    docker('exec', cid, 'test', '!', '-e', MARKER)
    docker('exec', cid, 'test', '!', '-e', '/tmp/muse-overlap.start')
    signal.signal(signal.SIGTERM, stop)
    model = 'Muse-Glimmer-1.5-30B'
    effort = refs[0, 'opening']['effort']
    root, answer = bench.text_prompt(18004, model, effort, 13849, 2048)
    measured = []
    for i in range(-1, 4):
        mode = 'audit' if i == -1 else 'joint'
        payload = dict(root, vllm_xargs={'muse_hot_qk': mode})

        def emit(turn: str, row: dict) -> None:
            ref = refs[max(i, 0), turn]
            print(json.dumps(dict(container=cid, host=socket.gethostname(), port=18004, model=model,
                             mode='single', qk=mode, effort=effort, max_tokens=2048, **bench.SAMPLING,
                             round=i, warmup=i == 0, diagnostic=i < 0, turn=turn,
                             control_sha256=ref['request_sha256'], **row), allow_nan=False), flush=True)
            if any(row[key] != ref[key] for key in ('total', 'cached', 'new', 'tokenized_sha256', 'text', 'usage')):
                raise ValueError(f'{turn} differs from the validated session group')

        start = docker('exec', cid, 'date', '-u', '+%Y-%m-%dT%H:%M:%S.%NZ').strip()
        docker('exec', cid, 'touch', MARKER)
        try:
            rows = bench.trial(18004, payload, answer, 13849, 20080, hot_only=True, emit=emit)
        finally:
            docker('exec', cid, 'unlink', MARKER)
        logs = docker('logs', '--since', start, cid).splitlines()
        qk = [json.loads(line.split(QK_TAG, 1)[1]) for line in logs if QK_TAG in line]
        traces = [json.loads(line.split(TAG, 1)[1]) for line in logs if TAG in line]
        print(json.dumps(dict(round=i, qk_traces=qk, traces=traces)), flush=True)
        validate(rows, qk, mode)
        for trace, (turn, row) in zip(traces, rows.items(), strict=True):
            if (trace['digest'] != row['tokenized_sha256'] or trace['rows'] != row['total']
                    or trace['reused'] != reuse[trace['digest']]):
                raise ValueError(f'{turn} tokenization control changed')
        if i > 0:
            measured.append(rows)
    print(json.dumps(dict(rounds=3, joint=bench.summarize(measured)), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
