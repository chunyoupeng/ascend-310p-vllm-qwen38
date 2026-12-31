#!/usr/bin/env python3
"""MiniCPM-o 5.5 BF16 -> native Qwen3.5-MoE ModelSlim + separate FP16 towers.

Run on CPU. A successful run atomically publishes a new directory, never
modifying the source. No remote model code is executed by the converter.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file

INDEX = 'model.safetensors.index.json'
MODEL = '/home/models/MiniCPM-o-5_5'
QTYPE = 'W8A8_DYNAMIC'
EXPERT = re.compile(r'((?:model|mtp)\.layers\.\d+\.mlp\.experts)\.(gate_up_proj|down_proj)')
# Allowlist. In particular, NEVER use a wildcard on linear_attn.in_proj_*.
DENSE = re.compile(r'(?:model|mtp)\.layers\.\d+\.(?:linear_attn\.(?:in_proj_qkv|in_proj_z|out_proj)'
                   r'|mlp\.shared_expert\.(?:gate|up|down)_proj|self_attn\.[qkvo]_proj)\.weight')
TOWERS = ('vpm.', 'resampler.', 'apm.', 'audio_projection_layer.', 'tts.')


def text_config(cfg, mtp):
    if cfg['text_model_type'] != 'qwen3_5_moe_text' or cfg['mrope_mode'] != 'canvas':
        raise ValueError('Expected MiniCPM-o 5.5 with canvas Qwen3.5-MoE')
    # Preserve text hyperparameters and partial/interleaved MRoPE exactly.
    drop = {'auto_map', 'quantization_config', 'torch_dtype', 'text_model_type',
            'slice_config', 'vision_config', 'tts_config', 'audio_config', 'version'}
    out = {k: v for k, v in cfg.items() if k not in drop and not k.startswith('init_')}
    out.update(model_type=cfg['text_model_type'], architectures=['Qwen3_5MoeForCausalLM'],
               dtype='float16', mtp_num_hidden_layers=mtp)
    return out


def fp32(t):
    if t.dtype != torch.bfloat16:
        raise ValueError(f'Expected original BF16, got {t.dtype}')
    # Kunpeng-920 has no native BF16. Shifting its raw bits is exact.
    x = (t.view(torch.uint16).numpy().astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 65504:
        raise ValueError('Nonfinite or out-of-range input tensor')
    return x


def quantize(x):
    if x.ndim != 2:
        raise ValueError(f'Expected [output,input], got {x.shape}')
    scales = np.maximum(np.max(np.abs(x), axis=1, keepdims=True), 1e-8) / np.float32(127)
    q = np.clip(np.rint(x / scales), -127, 127).astype(np.int8)
    residual = q * scales - x
    error = np.sqrt(np.sum(residual * residual) / max(float(np.sum(x * x)), 1e-20))
    if not np.isfinite(error) or error > .1:
        raise ValueError(f'Excessive W8 reconstruction error {error}')
    return q, scales, np.zeros_like(scales), float(error)


def split_experts(prefix, projection, t, dims):
    count, hidden, inter = dims
    packed = projection == 'gate_up_proj'
    expected = (count, 2 * inter, hidden) if packed else (count, hidden, inter)
    if tuple(t.shape) != expected:
        raise ValueError(f'Wrong orientation for {prefix}.{projection}: {t.shape} vs {expected}')
    for i in range(count):
        # HF uses act(gate) * up; never interleave rows across the halves.
        if packed:
            yield f'{prefix}.{i}.gate_proj.weight', t[i, :inter]
            yield f'{prefix}.{i}.up_proj.weight', t[i, inter:]
        else:
            yield f'{prefix}.{i}.down_proj.weight', t[i]


def convert_shard(job):
    src, dest, filename, keys, dims, dense = job
    torch.set_num_threads(1)
    groups = {'': {}, 'omni': {}}
    qmd = {}
    worst = 0.

    def add_quant(key, tensor):
        nonlocal worst
        q, scale, offset, error = quantize(fp32(tensor))
        worst = max(worst, error)
        for suffix, arr in (('', q), ('_scale', scale), ('_offset', offset)):
            groups[''][key + suffix] = arr
            qmd[key + suffix] = QTYPE

    with safe_open(src / filename, framework='pt', device='cpu') as file:
        if set(file.keys()) != set(keys):
            raise ValueError(f'Index/file mismatch: {filename}')
        for raw in keys:
            t = file.get_tensor(raw)
            if raw.startswith(TOWERS):
                groups['omni'][raw] = fp32(t).astype(np.float16)
                continue
            if not raw.startswith(('llm.', 'mtp.')):
                raise ValueError(f'Unrecognized tensor {raw}')
            name = raw.removeprefix('llm.')
            match = EXPERT.fullmatch(name)
            if match:
                for key, matrix in split_experts(*match.groups(), t, dims):
                    add_quant(key, matrix)
            elif '.experts.' in name:
                raise ValueError(f'Unknown expert layout: {name}')
            elif dense and DENSE.fullmatch(name):
                add_quant(name, t)
            else:
                groups[''][name] = fp32(t).astype(np.float16)
                qmd[name] = 'FLOAT'

    sizes = {}
    for group, arrays in groups.items():
        if arrays:
            path = dest / group / filename
            save_file(arrays, path, metadata={'format': 'pt'})
            with safe_open(path, framework='pt') as check:
                if set(check.keys()) != set(arrays):
                    raise ValueError(f'Output key mismatch: {path}')
        sizes[group] = {k: v.nbytes for k, v in arrays.items()}
    print(f'{filename}: {len(qmd)} text, {len(sizes["omni"])} tower, worst rel L2={worst:.5f}', flush=True)
    return filename, sizes, qmd, worst


def prepare_jobs(src, dest, dense):
    cfg = json.loads((src / 'config.json').read_text())
    wm = json.loads((src / INDEX).read_text())['weight_map']
    dims = tuple(cfg[k] for k in ('num_experts', 'hidden_size', 'moe_intermediate_size'))
    stripped = {k.removeprefix('llm.') for k in wm}
    mtp = cfg['mtp_num_hidden_layers'] if any(k.startswith('mtp.') for k in stripped) else 0
    for root, layers in [('model', cfg['num_hidden_layers']), ('mtp', mtp)]:
        for i in range(layers):
            for projection in ('down_proj', 'gate_up_proj'):
                key = f'{root}.layers.{i}.mlp.experts.{projection}'
                if key not in stripped:
                    raise ValueError(f'Missing {key}')
    if not {'lm_head.weight', 'model.embed_tokens.weight', 'model.norm.weight'} <= stripped:
        raise ValueError('Missing final norm, lm_head or embeddings')
    jobs = []
    for filename in sorted(set(wm.values())):
        if not re.fullmatch(r'model-\d+-of-\d+\.safetensors', filename):
            raise ValueError(f'Unexpected filename {filename}')
        if not (src / filename).is_file() or (src / (filename + '.aria2')).exists():
            raise ValueError(f'Missing/incomplete shard {filename}')
        jobs.append((src, dest, filename, [k for k in wm if wm[k] == filename], dims, dense))
    return text_config(cfg, mtp), jobs


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + '\n')


def convert(src, dest, workers, dense=False):
    config, jobs = prepare_jobs(src, dest, dense)
    (dest / 'omni').mkdir()
    maps = {'': {}, 'omni': {}}
    totals = dict.fromkeys(maps, 0)
    qmd = {'version': '1.0.0', 'metadata': {}, 'group_size': 0, 'optional': {}}
    worst = 0.
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for filename, sizes, desc, error in pool.map(convert_shard, jobs):
            worst = max(worst, error)
            for group, entries in sizes.items():
                if maps[group].keys() & entries.keys():
                    raise ValueError(f'Duplicate key in shard {filename}')
                maps[group].update(dict.fromkeys(entries, filename))
                totals[group] += sum(entries.values())
            qmd.update(desc)
    for group, wm in maps.items():
        write_json(dest / group / INDEX, {'metadata': {'total_size': totals[group]}, 'weight_map': wm})
    expected = (config['num_hidden_layers'] + config['mtp_num_hidden_layers']) * config['num_experts'] * 3
    if sum('.experts.' in k and k.endswith('.weight') and v == QTYPE for k, v in qmd.items()) != expected:
        raise ValueError('Incomplete W8A8 expert set')
    write_json(dest / 'quant_model_description.json', qmd)
    write_json(dest / 'config.json', config)
    # Preserve the official tokenizer implementation, Jinja tool protocol and EOS IDs.
    for name in ('generation_config.json', 'chat_template.jinja', 'tokenizer.json', 'tokenizer_config.json',
                 'special_tokens_map.json', 'tokenization_minicpmo_fast.py'):
        shutil.copy2(src / name, dest / name)
    print(f'text={totals[""]} bytes, TP4 raw share={totals[""] / 2**32:.3f} GiB, '
          f'towers={totals["omni"]} bytes, experts={expected}, worst rel L2={worst:.5f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, default=Path(MODEL))
    parser.add_argument('--dst', type=Path, default=Path(MODEL + '-w8a8'))
    parser.add_argument('--workers', type=int, choices=range(1, 17), default=8)
    parser.add_argument('--dense', action='store_true', help='Opt-in W8A8 for eligible dense projections')
    args = parser.parse_args()
    if args.dst.exists() or args.dst.resolve().is_relative_to(args.src.resolve()):
        parser.error('Output must be a new directory outside the source')
    start = time.monotonic()
    args.dst.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.dst.parent, prefix='.o55-') as tmp:
        stage = Path(tmp) / 'staged'
        stage.mkdir()
        convert(args.src, stage, args.workers, args.dense)
        os.rename(stage, args.dst)
    print(f'Published {args.dst} in {time.monotonic()-start:.1f}s')


if __name__ == '__main__':
    main()
