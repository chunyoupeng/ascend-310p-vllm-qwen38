"""Isolated NPU microbenchmark: 39 RoPE and 13 NoPE Q/K stages, no model TPS claim."""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace as NS

import torch
import torch_npu  # noqa: F401

from muse_glimmer.cooldown import wait_until_cool


def reference(path: Path):
    # Run the actual overlay's eager attend(), with projections and attention
    # replaced by identities. Do not import or initialize vLLM or the model.
    source = path.read_bytes()
    tree = ast.parse(source)
    keep = [n for n in tree.body if getattr(n, 'name', '') in ('MuseGlimmerRMSNorm', '_apply_neox')]
    cls, = [n for n in tree.body if getattr(n, 'name', '') == 'MuseGlimmerAttention']
    attend, = [n for n in cls.body if getattr(n, 'name', '') == 'attend']
    ns = {'nn': torch.nn, 'torch': torch}
    exec(compile(ast.Module(body=keep + [attend], type_ignores=[]), str(path), 'exec'), ns)
    return ns['attend'], ns['MuseGlimmerRMSNorm'], hashlib.sha256(source).hexdigest()


def joint(layer, positions, x):
    qkv, _ = layer.qkv_proj(x)
    rows = len(qkv)
    qk = layer.qk_norm(qkv[:, :1152].reshape(-1, 128)).view(rows, 1152)
    q, k = qk.split((1024, 128), dim=-1)
    q = q * layer.scale_query_by
    if layer.rotary_emb is not None:
        cache = layer.rotary_emb.cos_sin_cache
        cs = cache.index_select(0, positions.reshape(-1)).to(q.dtype)
        cos, sin = cs.unsqueeze(1).chunk(2, dim=-1)
        a, b = torch.cat((q, k), dim=-1).view(rows, 9, 128).chunk(2, dim=-1)
        rotated = torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)
        q, k = rotated.view(rows, 1152).split((1024, 128), dim=-1)
    return layer.attn(q.contiguous(), k.contiguous(), qkv[:, 1152:])


def capture(fn, layer, positions, x):
    static_x, static_pos = x.clone(), positions.clone()
    for _ in range(3):
        fn(layer, static_pos, static_x)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        q, k, _ = fn(layer, static_pos, static_x)

    def replay(pos, fresh):
        static_x.copy_(fresh)
        if layer.rotary_emb is not None:
            static_pos.copy_(pos)
        graph.replay()
        # Avoid aliasing static outputs across layers. Preserve original V view.
        return q.clone(), k.clone(), fresh[:, 1152:]

    return replay


def gate():
    check = wait_until_cool(timeout=10, interval=2)
    if not check.ready:
        raise RuntimeError(f'blocked by temperature gate: {check}')
    return asdict(check)


def inputs(n, i):
    gen = torch.Generator().manual_seed(6251 + i)
    qkv = torch.randn((n, 1280), generator=gen).half()
    qkv[0].zero_()
    qkv[1] *= 0.001
    qkv[-1] *= 30
    return (torch.arange(13824 - i * 128, 13824 - i * 128 + n).npu(), qkv.npu())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', action='store_true', help='diagnose unsupported eager graph operations')
    args = parser.parse_args()
    initial = gate()
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    native, rms, digest = reference(Path('/overlay.py'))
    phi = torch.arange(14000).float()[:, None] * (500000. ** (-torch.arange(0, 128, 2).float() / 128))
    rope = NS(cos_sin_cache=torch.cat([phi.cos(), phi.sin()], dim=-1).half().npu())
    layers = [NS(q_size=1024, kv_size=128, head_dim=128, use_qk_norm=True, scale_query_by=3.87,
                 qk_norm=rms(eps=1e-5, with_scale=False), rotary_emb=mode,
                 qkv_proj=lambda x: (x, None), attn=lambda q, k, v: (q, k, v)) for mode in (None, rope)]
    print(json.dumps(dict(kind='qk_only', device=0, overlay_sha256=digest, torch=torch.__version__,
                          initial=initial, calls=dict(rope=39, nope=13))), flush=True)
    for rows in (52, 60):
        pos, x = inputs(rows, 0)
        def pair(fn):
            return [lambda p, z, layer=layer: fn(layer, p, z) for layer in layers]
        variants = {'eager': pair(native), 'joint': pair(joint)}
        if args.capture:
            variants['graph'] = [capture(native, layer, pos, x) for layer in layers]
        timings = {k: [] for k in variants}
        exact = dict.fromkeys(variants, True)
        for i in range(4):
            pos, x = inputs(rows, i + 1)
            baseline = [[y.cpu().contiguous() for y in op(pos, x)] for op in variants['eager']]
            names = list(variants)
            pivot = i % len(names)
            for name in names[pivot:] + names[:pivot]:
                pair_ops = variants[name]
                diffs = []
                for expected, op in zip(baseline, pair_ops):
                    actual = op(pos, x)
                    diffs.append([int((a.cpu().contiguous().view(torch.int16) != b.view(torch.int16)).sum())
                                  for a, b in zip(actual, expected)])
                passed = not any(any(d) for d in diffs)
                exact[name] &= passed
                sample = gate()
                torch.npu.synchronize()
                start = perf_counter()
                for index in range(52):
                    pair_ops[index % 4 != 3](pos, x)
                torch.npu.synchronize()
                ms = (perf_counter() - start) * 1000
                if i:
                    timings[name].append(ms)
                print(json.dumps(dict(rows=rows, mode=name, round=i, warmup=not i, cooldown=sample,
                                      qkv_bit_mismatches=diffs, ms_52_layers=ms)), flush=True)
        print(json.dumps(dict(rows=rows, bitwise=exact,
                              median_ms_52_layers={k: median(v) for k, v in timings.items()})), flush=True)


if __name__ == '__main__':
    main()
