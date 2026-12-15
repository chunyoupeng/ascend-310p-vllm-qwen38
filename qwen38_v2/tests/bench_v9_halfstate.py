#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One idle 310P3; no model, server, AR or sampling. Time from projected QKV/BA.

  PYTHONPATH=/tmp:/lab/qwen38_v2/patches:$PYTHONPATH QWEN38_310P_PATCHES=0 \
    QWEN38_CSRC_DIR=/lab/qwen38_v2/csrc QWEN38_V8_CONV_LIB=/tmp/libv8_conv.so \
    QWEN38_V9_HALF=1 QWEN38_V8_MERGE_LIB=/tmp/libv8_merge.so python bench_v9_halfstate.py

Use the same PYTHONPATH and v8 DSOs as the experiment. If testing the new
merge DSO verify its [V8-MERGE] hits for 768,384,672,336 in the log.
--late-inputs tests two independent projected buffers. Validate the FP16 BA
projection itself separately with check_v9_ba.py using the real TP weights.
"""
import argparse
import os
import statistics
import time
from types import SimpleNamespace as NS
from unittest.mock import patch


def exact(torch, label, a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(f'{label}: dtype or shape mismatch')
    dt = {torch.float16: torch.int16, torch.float32: torch.int32}[a.dtype]
    x, y = (v.cpu().contiguous() for v in (a, b))
    if not torch.isfinite(x).all() or not x.count_nonzero():
        raise AssertionError(f'{label}: invalid reference')
    diff = x.view(dt) != y.view(dt)
    if diff.any():
        i = tuple(diff.nonzero()[0].tolist())
        raise AssertionError(f'{label}: {diff.sum().item()} bit mismatches, first {i}: {x[i]} vs {y[i]}')


def run(args, torch, hs, mod, fc):
    device = torch.device(f'npu:{args.device}')
    slot = 2
    idx = torch.tensor([slot], dtype=torch.int32, device=device)
    cv, _, gdn = hs._load(os.environ['QWEN38_V8_CONV_LIB'])
    if gdn.get_gdn_27b_lib() is None:
        raise RuntimeError('set QWEN38_CSRC_DIR or QWEN38_GDN_ASCENDC_LIB')

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float16, device=device)

    def rearrange(y):
        return tuple(t.view(1, y.shape[0], -1, 128) for t in y.split([512, 512, 1536], -1))

    def setup(dtype):
        cache = rand(4, 10, 2560), (rand(4, 12, 128, 128) * 0.125).to(dtype)
        layer = NS(tp_size=4, activation='silu', rearrange_mixed_qkv=rearrange,
                   conv1d=NS(weight=rand(2560, 1, 4) * 0.25, bias=None),
                   A_log=rand(12).float().mul_(0.3).sub_(2.), dt_bias=rand(12).sub_(1.))
        return [NS(**vars(layer), kv_cache=tuple(v.clone() for v in cache)) for _ in range(2)]

    def step(layers, n, warm, pitch=4096):
        fc._qwen38_gdn_step_cache = {}
        cu = torch.tensor([0, n], dtype=torch.int32, device=device)
        initial = torch.tensor([warm], dtype=torch.bool, device=device)
        meta = NS(num_actual_tokens=n, num_prefills=1, num_decodes=0, spec_sequence_masks=None,
                  num_spec_decodes=0, has_initial_state=initial, non_spec_state_indices_tensor=idx,
                  non_spec_query_start_loc=cu)
        qkvz, ba = rand(n, pitch), rand(n, 24)
        x, (b, a) = qkvz[:, :2560], ba.chunk(2, dim=-1)
        if args.late_inputs and n > 32:
            # Independent offset-zero outputs as with separate QKVZ and BA MMs.
            lo, hi = [(q.clone()[:, :2560], *pair.clone().chunk(2, dim=-1))
                      for q, pair in zip(qkvz.chunk(2), ba.chunk(2))]

        def call(i):
            layer = layers[i]
            if n == 32:  # Unmodified small-tail path reads the caches left by the previous step.
                conv, ssm = layer.kv_cache
                y = cv.stock(x, layer.conv1d.weight[:, 0, :].t(), conv, idx, initial, cu)
                q, k, v = rearrange(y)
                g, beta = mod.fused_gdn_gating_pytorch(layer.A_log, a, b, layer.dt_bias)
                out, last = gdn.chunk_gated_delta_rule_27b_fast(
                    q, k, v, g, beta, initial_state=ssm[idx], output_final_state=True,
                    cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
                ssm.view(4, -1).index_copy_(0, idx, last.view(1, -1))
                return (out.squeeze(0),)
            if i and args.late_inputs:
                parts = hs.prepare_split(layer, meta, *lo, mod=mod)
                if parts is None:
                    raise RuntimeError('prepare_split rejected first-half inputs')
                first = parts.first()
                return first, parts.second(*hi)
            parts = hs.prepare(layer, meta, x, b, a, mod=mod)
            if parts is None:
                raise RuntimeError('prepare rejected synthetic B1 inputs')
            return (parts.first(), parts.second()) if i else (parts.whole(),)

        def check():
            ref, got = call(0)[0], call(1)
            label = f'rows={n} warm={warm} pitch={pitch} dtype={layers[0].kv_cache[1].dtype}'
            exact(torch, label + ' output', ref, torch.cat(got, 0) if len(got) == 2 else got[0])
            for j, state in enumerate(('conv', 'ssm')):
                exact(torch, label + ' ' + state, *(l.kv_cache[j] for l in layers))
            if n > 32 and ('prefill_chunk_meta', 1, n // 2, 0, ()) not in fc._qwen38_gdn_step_cache:
                raise AssertionError('half chunk metadata not cached')
            print('PASS output+all state bitwise ' + label, flush=True)

        return call, check

    for dtype, pitch, chain in (
            (torch.float16, 4096, ((4096, False), (4096, True), (3584, True), (32, True))),
            (torch.float16, 2560, ((3584, False), (4096, True))),
            (torch.float32, 4096, ((4096, True), (3584, True)))):
        layers = setup(dtype)
        for n, warm in chain:
            step(layers, n, warm, pitch)[1]()

    if os.getenv('QWEN38_V8_MERGE_LIB'):
        import v8_merge
        missing = {768, 384, 672, 336} - v8_merge._HITS
        if missing:
            raise RuntimeError(f'missing merge hits {missing}: use v9 DSO and QWEN38_V9_HALF=1')

    for n in (4096, 3584):
        call, check = step(setup(torch.float16), n, True)
        check()
        samples = [[], []]
        for _ in range(args.rounds):
            for i in (0, 1, 1, 0):
                torch.npu.synchronize()
                start = time.perf_counter()
                for _ in range(args.iters):
                    call(i)
                torch.npu.synchronize()
                samples[i].append((time.perf_counter() - start) * 1000 / args.iters)
        check()
        a, b = map(statistics.median, samples)
        print(f'rows={n} whole_ms={a:.4f} split_ms={b:.4f} delta_ms={b-a:+.4f} '
              f'samples_ms={samples}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--iters', type=int, default=6)
    p.add_argument('--late-inputs', action='store_true', help='test prepare_split, not prepare')
    args = p.parse_args()
    if (min(args.rounds, args.iters) < 1 or os.getenv('QWEN38_310P_PATCHES', '0') != '0'
            or not os.path.isabs(os.getenv('QWEN38_V8_CONV_LIB', ''))):
        p.error('set QWEN38_310P_PATCHES=0, absolute QWEN38_V8_CONV_LIB, positive rounds/iters')
    import torch
    import torch_npu
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    import vllm.forward_context as context
    import v9_halfstate as hs
    import runtime_27b_310p as runtime

    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch.npu.set_device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(6251)
    # Install exactly the v5 gating implementation into an isolated namespace,
    # not the vendor's unpatched function (which can round beta to FP16).
    mod = NS(fused_gdn_gating_pytorch=lambda: None, maybe_save_kv_layer_to_connector=lambda *_: None)
    runtime._patch_gdn_gating_310p(mod)
    fc = NS(attn_metadata={})
    with torch.inference_mode(), patch.object(context, 'get_forward_context', lambda: fc):
        print(f'late_inputs={args.late_inputs}', flush=True)
        run(args, torch, hs, mod, fc)


if __name__ == '__main__':
    main()
