"""Check one missing guard and one interrupted guarded request, never timed as performance."""
from __future__ import annotations

import json
import secrets
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from http.client import HTTPConnection
from time import sleep

from .. import bench_prefill as cold
from ..cooldown import wait_until_cool
from .capacity_check import NAME, PREFIX, inspect_engine


def events(since: str) -> list[dict]:
    raw = subprocess.check_output(['docker', 'logs', '--since', since, NAME],
                                  stderr=subprocess.STDOUT, timeout=6).decode(errors='replace')
    records = []
    for line in raw.splitlines():
        if PREFIX in line:
            kind, body = line.split(PREFIX, 1)[1].split('] ', 1)
            records.append(dict(kind=kind, **json.loads(body)))
    return records


def check_records(records: list[dict], cancel: bool) -> None:
    states = [r['status'] for r in records if r['kind'] == 'step']
    blocks = [r for r in records if r['kind'] == 'block']
    if cancel:
        if (states.count('ready') != 1 or set(states) - {'ready', 'cooling'} or len(blocks) > 1
                or any(r['total'] != 8192 for r in records)
                or any(r['start'] != 0 or not 0 < r['end'] <= 4096 for r in blocks)):
            raise ValueError('guard did not cancel before subsequent work')
    elif states != ['missing-flag'] or blocks:
        raise ValueError('unmarked request reached the engine')


def probe(cancel: bool) -> None:
    port, model = 18004, 'Muse-Glimmer-1.5-30B'
    if cancel:
        body, _ = cold.calibrate(port, model, 'low', 8192, 2048)
        body.update(stream=True, vllm_xargs=dict(muse_capacity_guard=1))
    else:
        body = dict(model=model, messages=[dict(role='user', content='ping')], max_tokens=1,
                    stream=False, **cold.SAMPLING)
    gate = wait_until_cool()
    if not gate.ready:
        raise RuntimeError(f'failed cooldown {gate}')
    counters = ('generation_tokens_total', 'num_preemptions_total', cold.COUNT)
    before = cold.snapshot(port, extra=counters)
    since = datetime.now(timezone.utc).isoformat()
    conn = HTTPConnection('127.0.0.1', port, timeout=30)
    try:
        body['cache_salt'] = secrets.token_hex(24)
        conn.request('POST', '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        with conn.getresponse() as reply:
            status = reply.status
            if cancel:
                if status != 200:
                    raise ValueError(f'cancel probe: HTTP {status}')
                for _ in range(60):
                    observed = events(since)
                    if any(r.get('status') == 'ready' for r in observed):
                        break
                    sleep(.1)
                else:
                    raise TimeoutError('never observed first approved chunk')
                # The unread stream is closed here, before the next scheduled chunk.
            else:
                reply.read()
    finally:
        conn.close()
    for _ in range(20):
        sleep(.5)
        try:
            cold.snapshot(port, extra=counters)
        except ValueError as exc:
            if 'not idle' not in str(exc):
                raise
        else:
            break
    else:
        raise TimeoutError('queue did not drain')
    sleep(2)
    after = cold.snapshot(port, extra=counters)
    delta = {k: after[k] - before[k] for k in counters}
    records = events(since)
    print(json.dumps(dict(cancel=cancel, http=status, cooldown=asdict(gate), delta=delta, records=records)), flush=True)
    check_records(records, cancel)
    if delta['generation_tokens_total'] or delta['num_preemptions_total']:
        raise ValueError('probe unexpectedly generated tokens or preempted')


if __name__ == '__main__':
    print(json.dumps(inspect_engine()), flush=True)
    probe(False)
    probe(True)
