"""Verify the private guarded engine before a capacity probe; replay its per-block trace."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from ..client import request
from ..cooldown import parse_temperatures

NAME = 'muse-r2-lab-long204800'
PREFIX = '[Muse capacity '


def inspect_engine() -> dict:
    if os.environ.get('MUSE_LAB_MAX_C') != '68':
        raise RuntimeError('expected a 68 C per-block guard')
    info, = json.loads(subprocess.check_output(['docker', 'inspect', NAME], timeout=5))
    cfg, state = info['Config'], info['State']
    env = dict(s.split('=', 1) for s in cfg['Env'])
    args = cfg['Cmd']
    wanted = {'--host': '127.0.0.1', '--port': '18004', '--max-model-len': '204800',
              '--max-num-batched-tokens': '4096', '--max-num-seqs': '1', '--kv-cache-memory-bytes': '6100000000'}
    if (not state['Running'] or info['HostConfig']['RestartPolicy']['Name'] != 'no'
            or any(args.count(k) != 1 or args[args.index(k) + 1] != v for k, v in wanted.items())
            or not {'--no-async-scheduling', '--no-enable-prefix-caching'} <= set(args)
            or env.get('MUSE_PREFIX_CACHE_310P') != '0' or env.get('MUSE_LAB_MAX_C') != '68'
            or not {'muse_glimmer.s6.capacity_guard', 'muse_glimmer.s6.vit_profile'}
            <= set(env['MUSE_GLIMMER_PLUGINS'].split(','))):
        raise RuntimeError('unexpected capacity engine configuration')
    logs = subprocess.check_output(['docker', 'logs', '--since', state['StartedAt'], NAME],
                                   stderr=subprocess.STDOUT, timeout=10).decode(errors='replace')
    if (PREFIX + 'guard] installed' not in logs or any(
            f'"status": "{x}"' in logs for x in ('locked', 'overheat', 'expired', 'timeout', 'sensor-error'))):
        raise RuntimeError('guard not active or previously tripped')
    with request(18004, '/v1/models', timeout=5) as (response, _):
        model, = (r for r in json.load(response)['data'] if r['id'] == 'Muse-Glimmer-1.5-30B')
    if model['max_model_len'] != 204800:
        raise RuntimeError('unexpected advertised model context')
    sensors = subprocess.check_output(['docker', 'exec', NAME, 'npu-smi', 'info'], text=True, timeout=5)
    cards = parse_temperatures(sensors)
    if max(cards.values()) >= 80:
        raise RuntimeError('overheated card; stop for inspection')
    return dict(container=info['Id'], started=state['StartedAt'], args=wanted, guard=True,
                max_c_exclusive=68, container_temperatures_c=cards)


def verify(directory: Path) -> dict:
    trial = json.loads((directory / 'capacity.jsonl').read_text())
    total = trial['total']
    if (not trial['capacity_only'] or not trial['capacity_guard'] or trial['new'] != total
            or trial['usage']['prompt_tokens'] != total or trial['finish_reason'] != 'stop'
            or trial['cached'] or trial['mm_cache_hits'] or trial['preemptions']):
        raise ValueError('invalid capacity request')
    slot, = trial['image_slots']
    image_length = slot['end'] - slot['start']
    timing, = [json.loads(line.split('[Muse ViT timing] ', 1)[1])
               for line in (directory / 'vision.log').read_text().splitlines() if '[Muse ViT timing] ' in line]
    if (timing['rank'] != 0 or timing['video'] or timing['shapes'] != [[image_length, 6656]]
            or trial['usage']['prompt_tokens_details']['multimodal_tokens'] != {'image': image_length + 2}
            or not 0 < slot['start'] < slot['end'] < total or trial['mm_cache_queries'] != 1):
        raise ValueError('inconsistent visual slot or encoder activity')
    cursor = blocks = cooled = decode_probes = 0
    image_blocks = []
    ready = False
    waited = peak = 0.
    for line in (directory / 'guard.log').read_text().splitlines():
        if PREFIX not in line:
            continue
        kind, data = line.split(PREFIX, 1)[1].split('] ', 1)
        row = json.loads(data)
        if row['total'] != total:
            raise ValueError('foreign request in trace')
        if kind == 'block':
            if not ready or row['start'] != cursor or not cursor < row['end'] <= min(total, cursor + 4096):
                raise ValueError('unguarded or invalid prefill block')
            if cursor < slot['end'] + 1 and row['end'] > slot['start'] - 1:
                image_blocks.append([cursor, row['end']])
            cursor = row['end']
            blocks += 1
            ready = False
        elif kind == 'step':
            if row['status'] not in ('ready', 'cooling'):
                raise ValueError('guard aborted or locked')
            cards = row['temperatures_c']
            if len(cards) != 4 or not all(0 < t < 80 for t in cards.values()):
                raise ValueError('invalid or overheated card')
            peak = max(peak, max(cards.values()))
            ready = row['status'] == 'ready'
            if (ready != (max(cards.values()) < 68) or not waited <= row['waited_s'] <= 2700
                    or row['phase'] != ('decode' if cursor == total else 'prefill')
                    or (cursor < total and row['done'] != cursor)):
                raise ValueError('inconsistent temperature decision or position')
            cooled += int(not ready)
            decode_probes += int(ready and row['phase'] == 'decode')
            waited = row['waited_s']
        else:
            raise ValueError('unknown guard event')
    if (cursor != total or blocks < 2 or not image_blocks or waited > trial['guarded_wall_s']
            or trial['usage']['completion_tokens'] > 1 and not decode_probes):
        raise ValueError('incomplete multi-block or decode execution')
    return dict(total=total, blocks=blocks, image_blocks=image_blocks, decode_probes=decode_probes,
                cooling_probes=cooled, guard_wait_s=waited, peak_at_probe_c=peak)


if __name__ == '__main__':
    print(json.dumps(inspect_engine() if len(sys.argv) == 1 else verify(Path(sys.argv[1]))))
