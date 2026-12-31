#!/usr/bin/env python3
"""Audit all output headers against the upstream index, not just sample layers."""
import argparse
import json
import math
from pathlib import Path

INDEX = 'model.safetensors.index.json'


def check(valid, name):
    if not valid:
        raise ValueError(name)


def headers(root):
    index = json.loads((root / INDEX).read_text())
    result = {}
    total = 0
    for filename in sorted(set(index['weight_map'].values())):
        path = root / filename
        with path.open('rb') as f:
            length = int.from_bytes(f.read(8), 'little')
            check(0 < length <= 100_000_000, filename)
            meta = json.loads(f.read(length))
        meta.pop('__metadata__', None)
        end = 0
        for key, entry in sorted(meta.items(), key=lambda kv: kv[1]['data_offsets'][0]):
            check(key not in result and index['weight_map'][key] == filename, key)
            offset, high = entry['data_offsets']
            dtype, shape = entry['dtype'], tuple(entry['shape'])
            size = math.prod(shape) * {'BF16': 2, 'I8': 1, 'F16': 2, 'F32': 4}[dtype]
            check(offset == end and high == offset + size, key)
            result[key] = (dtype, shape)
            end = high
        check(end + length + 8 == path.stat().st_size, filename)
        total += end
    check(result.keys() == index['weight_map'].keys() and total == index['metadata']['total_size'], root)
    print(f'{root}: {len(result)} tensors, {total} bytes')
    return result


def audit(src, dst):
    original = headers(src)
    text = headers(dst)
    towers = headers(dst / 'omni')
    cfg = json.loads((dst / 'config.json').read_text())
    desc = json.loads((dst / 'quant_model_description.json').read_text())
    check(cfg['architectures'] == ['Qwen3_5MoeForCausalLM'] and cfg['mtp_num_hidden_layers'] == 0, 'architecture')
    check(cfg['rope_parameters'] == json.loads((src / 'config.json').read_text())['rope_parameters'], 'rope')
    check(set(desc) - {'metadata', 'version', 'optional', 'group_size'} == set(text), 'ModelSlim map')
    count = 0
    for raw, (dtype, shape) in original.items():
        check(dtype == 'BF16', raw)
        if not raw.startswith('llm.'):
            check(towers.pop(raw) == ('F16', shape), raw)
            continue
        name = raw[4:]
        if '.experts.' not in name:
            check(text.pop(name) == ('F16', shape) and desc[name] == 'FLOAT', name)
            continue
        prefix, projection = name.rsplit('.', 1)
        cols = shape[-1]
        halves = ('gate_proj', 'up_proj') if projection == 'gate_up_proj' else ('down_proj',)
        rows = shape[1] // len(halves)
        for i in range(shape[0]):
            for part in halves:
                key = f'{prefix}.{i}.{part}.weight'
                for suffix, spec in [('', ('I8', (rows, cols))), ('_scale', ('F32', (rows, 1))),
                                     ('_offset', ('F32', (rows, 1)))]:
                    check(text.pop(key + suffix) == spec and desc[key + suffix] == 'W8A8_DYNAMIC', key)
                count += 1
    check(not towers and not text and count == 40 * 256 * 3, 'Unaccounted tensor or projection')
    print(f'PASS: all {count} routed projections W8A8_DYNAMIC, all other source tensors FP16')


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--src', type=Path, default=Path('/home/models/MiniCPM-o-5_5'))
    args.add_argument('--dst', type=Path, default=Path('/home/models/MiniCPM-o-5_5-w8a8'))
    parsed = args.parse_args()
    audit(parsed.src, parsed.dst)
