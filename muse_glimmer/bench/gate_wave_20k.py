# SPDX-License-Identifier: Apache-2.0
"""Three-host wave acceptance: exact input, sampled output, all-card cooldown and rank coverage.

Use three existing private SSH control sockets that also forward --ports to
127.0.0.1:18004. Supply hosts, controls and ports in A B C order. No remote
configuration changes. The standalone helper submits all POSTs within the timer.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import re
import shlex
import statistics
import subprocess
import time

from .bench_cold_20k import measure as measure_post
from .bench_wave_20k import MODEL, OUTPUT, TOKENS, cold, measure, verify_ranks


def ssh(peer, command, timeout=18):
    host, control = peer
    return subprocess.check_output(['ssh', '-S', control, '-o', 'BatchMode=yes', '-o', 'ProxyCommand=false',
                                    host, command], timeout=timeout, text=True)


def cool(peers, seconds):
    deadline = time.monotonic() + seconds
    with ThreadPoolExecutor(3) as ex:
        while True:
            temps = [[int(n) for n in re.findall(r'310P\d*\s*\|\s*OK\s*\|\s*NA\s+(\d+)', raw)]
                     for raw in ex.map(lambda peer: ssh(peer, 'npu-smi info'), peers)]
            if len(temps) != 3 or any(len(group) != 4 or min(group) <= 0 for group in temps):
                raise RuntimeError(f'incomplete NPU telemetry: {temps}')
            if max(map(max, temps)) < 60:
                return temps
            if time.monotonic() >= deadline:
                raise TimeoutError(f'not cooled: {temps}')
            time.sleep(6)


def rank_logs(peers, container, row):
    marker = '[Muse wave] '
    command = (f'docker logs --tail 1200 {shlex.quote(container)} 2>&1 | '
               f'grep -F {shlex.quote(marker)} | grep -F {shlex.quote(row["session"])}')
    logs = []
    with ThreadPoolExecutor(3) as ex:
        for role, raw in zip('ABC', ex.map(lambda peer: ssh(peer, command), peers)):
            group = [json.loads(line.split(marker, 1)[1]) for line in raw.splitlines()]
            if any(r['role'] != role for r in group):
                raise ValueError('unexpected host assignment')
            logs.extend(group)
    return verify_ranks(row, logs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hosts', required=True, nargs=3)
    p.add_argument('--controls', required=True, nargs=3)
    p.add_argument('--ports', required=True, type=int, nargs=3)
    p.add_argument('--container', required=True)
    p.add_argument('--gateway-port', type=int, help='time one POST, including tokenization and both helper submissions')
    p.add_argument('--terminal-root', help='run the timed POST on C, from this existing lab directory')
    p.add_argument('--prefix-rows', type=int, nargs=2, default=(6912, 6912))
    p.add_argument('--cool-seconds', type=int, default=480)
    args = p.parse_args()
    peers = list(zip(args.hosts, args.controls))
    rows = [*args.prefix_rows, TOKENS - sum(args.prefix_rows)]
    if (args.terminal_root and not args.gateway_port
            or any(len(set(a)) != 3 for a in (args.hosts, args.controls, args.ports))
            or not 3072 <= rows[2] <= 8192 or any(n % 128 or not 2048 <= n <= 8192 for n in rows[:2])
            or not re.fullmatch(r'[a-zA-Z0-9_.-]+', args.container) or args.container.startswith('-')):
        p.error('invalid hosts, partition, controls, ports or container')
    for port in args.ports:
        with cold.request(port, '/v1/models') as (resp, _, _):
            if not any(m['id'] == MODEL and m['max_model_len'] >= 150000 for m in json.load(resp)['data']):
                raise RuntimeError('wrong model or insufficient context')
    prompt = cold.calibrate(args.ports[2], TOKENS, OUTPUT, model=MODEL,
                            chat_template_kwargs={'reasoning_effort': 'low'})
    with cold.request(args.ports[2], '/tokenize', prompt) as (resp, _, _):
        ids = json.load(resp)['tokens']
    expected_hash = hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest()
    samples = []
    for i in range(4):
        temperatures = cool(peers, args.cool_seconds) if i else None
        if i and args.gateway_port:
            if args.terminal_root:
                program = ('from muse_glimmer.bench.bench_cold_20k import cold,MODEL,TOKENS,OUTPUT,measure; '
                           'import json; '
                           f'p=cold.calibrate({args.gateway_port},TOKENS,OUTPUT,model=MODEL,'
                           'chat_template_kwargs={"reasoning_effort":"low"}); '
                           f'print(json.dumps(measure(p,6251,port={args.gateway_port},require_wave=True)))')
                cmd = f'cd {shlex.quote(args.terminal_root)} && python3 -B -c {shlex.quote(program)}'
                row = json.loads(ssh(peers[2], cmd, timeout=150))
            else:
                row = measure_post(prompt, 6251, port=args.gateway_port, require_wave=True)
            if row['prompt_sha256'] != expected_hash:
                raise ValueError('gateway produced a different benchmark prompt')
            row.update(partitions=rows, audit=False, single_post=True)
        else:
            row = measure(args.ports, rows, prompt, ids, audit=(i == 0))
        row.update(workers=rank_logs(peers, args.container, row), temperatures=temperatures,
                   sample=i, warmup=i == 0, diagnostic=False)
        if i:
            samples.append(row)
        print(json.dumps(row), flush=True)
    body = statistics.median(r['ttft_body_s'] for r in samples)
    prefill = statistics.median(r['prefill_s'] for r in samples)
    print(json.dumps(dict(median_body_s=body, median_prefill_s=prefill, target_s=6, passed=body <= 6)))
    return int(body > 6)


if __name__ == '__main__':
    raise SystemExit(main())
