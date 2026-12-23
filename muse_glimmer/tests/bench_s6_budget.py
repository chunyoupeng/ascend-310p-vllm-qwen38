# SPDX-License-Identifier: Apache-2.0
"""Muse TP4, B1, cold 20,000-token *shape* budget on ONE idle 310P3, no model.

From the repo root inside the 310P image (MUSE_KERNEL_DIR overrides csrc/build):
  bash muse_glimmer/csrc/build.sh vector attention rms_fast attention_overlap
  python3 -B -m muse_glimmer.tests.bench_s6_budget --device 0 --out /tmp/base.json
  python3 -B -m muse_glimmer.tests.bench_s6_budget --device 0 --rms-fast --overlap

Eager, one stream, warmed operators. Multiply each median by its actual local
call count in prefill_pipeline.py's 'three' schedule. The serial sum is neither
a hardware lower bound nor service latency. W=0 is a standalone comparison, NOT
vLLM's global ATB path. Repeated weights/data can benefit from cache. Gate is
unquantized F.linear with [1024,6656] ND weights by assumption; check the image's
loaded weight format and rerun with --gate-layout nz for NZ29. No accuracy gate.
"""

import argparse
from collections import Counter
import contextlib
from functools import partial
import json
import os
from pathlib import Path
from statistics import median
import sys
import time


HIDDEN = 6656
LAYERS = 52
CHUNKS = (4096, 4096, 4096, 4096, 3616)
SPANS = {4096: (1024, 2048, 1024), 3616: (912, 1792, 912)}
# (K, N), per rank; TP4 replicates the KV heads, giving 8Q + 1K + 1V.
W8 = {'qkv': (HIDDEN, 1280), 'o': (1024, HIDDEN),
      'gate_up': (HIDDEN, 9984), 'down': (4992, HIDDEN)}


def rms_counts():
    # Input norm whole, pre-FFN norm per span. Two post norms with FP16 add:
    # post-attention per span, post-FFN on (first + middle) and tail separately.
    pre, post = Counter(), Counter()
    for rows in CHUNKS:
        a, b, c = SPANS[rows]
        pre.update((rows, a, b, c))
        post.update((a, b, c, a + b, c))
    return pre, post


def measure(torch, args, fn):
    for _ in range(args.warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(args.rounds):
        start = time.perf_counter_ns()
        for _ in range(args.repeat):
            fn()
        torch.npu.synchronize()
        samples.append((time.perf_counter_ns() - start) / (1e6 * args.repeat))
    return samples


def qk_native(torch, qkv, cache, positions):
    # Eager MUSE_VECTOR_POLICY=norm: mirror patches/muse_glimmer_310p.py.
    def norm(x):
        y = x.reshape(-1, 128).float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5)).half().view_as(x)

    q, k, _ = qkv.split((1024, 128, 128), -1)
    q, k = norm(q) * 3.87, norm(k)
    if cache is None:
        return q, k
    cs = cache.index_select(0, positions)
    cos, sin = cs.unsqueeze(1).chunk(2, dim=-1)

    def rotate(x):
        a, b = x.reshape(len(x), -1, 128).chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).view_as(x)

    return rotate(q), rotate(k)


def run(args):
    # ops.py snapshots both flags at import. Match its serving dispatch: overlap
    # only affects W=2048, not W=0. All these RMS rows are in [512,4096].
    os.environ['MUSE_RMS_FAST'] = str(int(args.rms_fast))
    os.environ['MUSE_OVERLAP_SWA'] = str(int(args.overlap))
    import torch
    import torch_npu as npu
    from muse_glimmer.csrc import ops

    if (ops._FAST_RMS, ops._OVERLAP_SWA) != (args.rms_fast, args.overlap):
        raise RuntimeError('run in a fresh process: ops already imported with different flags')
    torch.npu.config.allow_internal_format = True
    torch.npu.set_device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    records = []

    def bench(name, m, calls, fn, *, diagnostic=False, **info):
        times = measure(torch, args, fn)
        ms = median(times)
        row = dict(op=name, rows=m, calls_20k=calls, diagnostic_only=diagnostic,
                   median_ms=ms, samples_ms=times, weighted_ms=ms * calls, **info)
        if 'k' in info and 'n' in info:
            # Effective tera-ops/s, 2 operations per multiply-accumulate.
            row['gemm_tops'] = 2 * m * info['k'] * info['n'] / (ms * 1e9)
        records.append(row)

    def half(*shape):
        return torch.randn(*shape).half().npu()

    def weight(k, n):
        w = torch.randint(-127, 128, (n, k), dtype=torch.int8).npu()
        w = npu.npu_format_cast(w, 29).T
        if npu.get_npu_format(w) != 29 or w.shape != (k, n) or w.stride() != (1, k):
            raise RuntimeError('expected W8 NZ29 [N,K].T')
        return w, (torch.rand(n) * 0.0003).npu()

    weights = {name: weight(*shape) for name, shape in W8.items()}

    def mm(name, q, xs):
        w, ws = weights[name]
        return npu.npu_quant_matmul(q, w, ws, pertoken_scale=xs, output_dtype=torch.float16)

    def projection(name, x):
        return mm(name, *npu.npu_dynamic_quant(x))

    def w8_cases(name, x, calls):
        k, n = W8[name]
        # Keep native token scale shape/stride but exclude its creation from MM.
        q, xs = npu.npu_dynamic_quant(x)
        if q.dtype != torch.int8 or xs.dtype != torch.float32 or q.shape != x.shape:
            raise RuntimeError('expected dynamic INT8 activations and FP32 scales')
        bench('mm_' + name, len(x), calls, lambda: mm(name, q, xs), diagnostic=True,
              k=k, n=n, scale_stride=xs.stride(), activation_format=npu.get_npu_format(q))
        bench('quant_' + name, len(x), calls, lambda: npu.npu_dynamic_quant(x),
              diagnostic=True, k=k)

    def mlp(x):
        return projection('down', npu.npu_swiglu(projection('gate_up', x)))

    spans = Counter(s for m in CHUNKS for s in SPANS[m])
    for m, count in spans.items():
        calls = count * LAYERS
        x = half(m, HIDDEN)
        gu = projection('gate_up', x)
        w8_cases('gate_up', x, calls)
        w8_cases('down', npu.npu_swiglu(gu), calls)
        bench('swiglu', m, calls, partial(npu.npu_swiglu, gu), diagnostic=True)
        bench('mlp_with_quant_swiglu', m, calls, partial(mlp, x))

    gate_w = (torch.randn(1024, HIDDEN) / HIDDEN**0.5).half().npu()
    if args.gate_layout == 'nz':
        gate_w = npu.npu_format_cast(gate_w, 29)
    gate_fmt = npu.get_npu_format(gate_w)
    if gate_fmt not in ((29,) if args.gate_layout == 'nz' else (0, 2)):
        raise RuntimeError(f'unexpected FP16 gate weight format: {gate_fmt}')
    cache = half(sum(CHUNKS), 128)
    for m, count in Counter(CHUNKS).items():
        calls = count * LAYERS
        x, y = half(m, HIDDEN), half(m, 1024)
        w8_cases('qkv', x, calls)
        w8_cases('o', y, calls)
        bench('qkv_with_quant', m, calls, partial(projection, 'qkv', x))
        bench('o_with_quant', m, calls, partial(projection, 'o', y))
        bench('output_gate_proj_fp16', m, calls, partial(torch.nn.functional.linear, x, gate_w),
              k=HIDDEN, n=1024, weight_format=gate_fmt)
        gate = torch.nn.functional.linear(x, gate_w)
        bench('sigmoid_mul', m, calls, lambda g=gate, a=y: torch.sigmoid(g) * a)
        qkv = projection('qkv', x)
        pos = torch.arange(m, dtype=torch.long).npu()
        bench('qk_rope', m, 39 * count, partial(qk_native, torch, qkv, cache, pos))
        bench('qk_nope', m, 13 * count, partial(qk_native, torch, qkv, None, pos))

    pre, post = rms_counts()
    w = half(HIDDEN)
    for m, count in pre.items():
        x = half(m, HIDDEN)
        bench('rms_pre', m, count * LAYERS, partial(ops.rms, x, w, 1e-5, 1))
    for m, count in post.items():
        x, r = half(m, HIDDEN), half(m, HIDDEN)
        dst = torch.empty_like(x)
        bench('rms_post_add', m, count * LAYERS, partial(ops.rms, x, w, 1e-8, 1, r, out=dst))

    # NZ128 KV, populated current chunk included. Absolute physical page ids;
    # one extra reserved page at 0. Length changes even for equal query sizes.
    pages = (sum(CHUNKS) + 127) // 128
    table = (torch.randperm(pages, dtype=torch.int32) + 1).view(1, -1).npu()
    k, v = half(pages + 1, 8, 128, 16), half(pages + 1, 8, 128, 16)
    end = 0
    for m in CHUNKS:
        end += m
        length = torch.tensor([end], dtype=torch.int32).npu()
        q = (torch.randn(m, 1024) * 3.87).half().npu()
        for window, name, calls in ((2048, 'swa', 39), (0, 'w0_proxy', 13)):
            attention = partial(ops.attention, q, k, v, table, length, window)

            # Invalid pages/lengths can silently zero an entire request.
            out = attention().cpu()
            if not torch.isfinite(out).all() or not out.abs().max():
                raise RuntimeError(f'invalid attention output: {end=} {window=}')
            bench(name, m, calls, attention, kv_end=end, window=window)

    totals = Counter()
    raw_mm = Counter()
    for row in records:
        if not row['diagnostic_only']:
            totals[row['op']] += row['weighted_ms']
        elif row['op'].startswith('mm_'):
            raw_mm[row['op']] += row['weighted_ms']
    return dict(
        scope='TP4 one rank; B1 20000 tokens; warmed eager median x calls; synchronized wall ms',
        config=dict(vars(args), out=str(args.out) if args.out else None,
                    kernel_dir=str(ops._DIR), torch=str(torch.__version__),
                    torch_npu=str(getattr(npu, '__version__', 'unknown')),
                    chunks=CHUNKS, mlp_spans=SPANS),
        caveats=[
            'Synthetic repeated weights/inputs can favor cache. Not TTFT or a physical lower bound.',
            'W0 is the standalone base kernel, NOT service ATB. Overlap changes SWA only.',
            'No SHM/overlap schedule, KV writes, embedding, final norm/head, DFlash or serving overhead.',
            'Gate F.linear weight layout is assumed. Diagnostics overlap chains and are NOT added.',
        ],
        serial_ms_excluding_global=sum(totals.values()) - totals['w0_proxy'],
        serial_ms_with_w0_proxy=sum(totals.values()), serial_by_op_ms=dict(totals),
        diagnostic_raw_w8_ms=sum(raw_mm.values()), diagnostic_raw_w8_by_op_ms=dict(raw_mm),
        records=records,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--seed', type=int, default=6251)
    p.add_argument('--warmup', type=int, default=3)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--repeat', type=int, default=5, help='calls per synchronized round')
    p.add_argument('--rms-fast', action='store_true')
    p.add_argument('--overlap', action='store_true', help='use attention_overlap for SWA only')
    p.add_argument('--gate-layout', choices=('nd', 'nz'), default='nd')
    p.add_argument('--out', type=Path, help='also write the JSON to this file')
    args = p.parse_args()
    if args.device < 0 or min(args.warmup, args.rounds, args.repeat) < 1:
        p.error('device must be nonnegative and all iteration counts must be positive')
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        with torch.inference_mode():
            result = run(args)
    text = json.dumps(result, allow_nan=False)
    if args.out:
        args.out.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
