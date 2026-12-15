#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""One idle 310P3. A=v8 conv+vendor rearrange, B=v10 packed conv.

PYTHONPATH=/tmp:$PYTHONPATH QWEN38_310P_PATCHES=0 \
    QWEN38_V8_CONV_LIB=/tmp/libv8_conv.so QWEN38_V10_CONV_LIB=/tmp/libv10_conv.so \
    python /tmp/bench_v10_conv.py --device 0

For the complete WY/HO output and SSM gate, also run bench_v9_halfstate.py
with both libraries and the v10_conv.qkv call site in the experimental overlay.
"""
import argparse
import os
import statistics
import time
from types import SimpleNamespace as NS


def run(torch, npu, cv, packed, rearrange, args):
    device = torch.device(f'npu:{args.device}')
    layer = NS(key_dim=2048, value_dim=6144, tp_size=4, head_k_dim=128, head_v_dim=128)
    fn = cv.load(os.environ['QWEN38_V8_CONV_LIB'])
    print('reference:', rearrange.__module__, rearrange.__qualname__, flush=True)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float16, device=device)

    def case(pitch, slot):
        w = rand(4, 2560) * 0.25
        idx = torch.tensor([slot], dtype=torch.int32, device=device)
        ref = rand(4, 10, 2560)
        core = NS(cv=cv, fn=fn, layer=layer, w=w, idx=idx, conv=ref.clone())

        def step(n, warm, offset=0):
            # Include non-zero storage offsets of the second half of QKVZ.
            x = rand(n + offset, pitch)[offset:, :2560]
            initial = torch.tensor([warm], dtype=torch.bool, device=device)
            cu = torch.tensor([0, n * 2], dtype=torch.int32, device=device)
            if not cv.eligible(torch, npu, x, w, ref, idx, initial, cu):
                raise RuntimeError('v8 ABI preflight rejected inputs')

            def baseline():
                return rearrange(layer, cv.launch(fn, x, w, ref, idx, initial))

            def candidate():
                return packed.qkv(core, x, initial)

            def check():
                a, b = baseline(), candidate()
                label = f'pitch={pitch} rows={n} warm={warm} offset={offset} slot={slot}'
                if len(a) != 3 or len(b) != 3:
                    raise AssertionError(f'{label} missing Q/K/V')
                for i, (r, v) in enumerate(zip(a, b)):
                    shape = (1, n, (4, 4, 12)[i], 128)
                    if (v.shape != shape or not r.is_contiguous() or not v.is_contiguous()
                            or r.stride() != v.stride() or v.data_ptr() % 32):
                        raise AssertionError(f'{label} invalid layout {i}: {r.stride()} vs {v.stride()}')
                    cv.exact(label + ' ' + 'QKV'[i], r, v)
                cv.exact(label + ' all state', ref, core.conv)
                cv.exact(label + ' raw tail', x[-3:], core.conv[slot, :3])
                print('PASS ' + label, flush=True)

            return (baseline, candidate), check
        return step

    for pitch, slot in ((4096, 2), (2560, 0)):
        step = case(pitch, slot)
        for n in (2048, 1792):
            for warm, offset in ((True, 0), (False, 0), (True, n)):
                step(n, warm, offset)[1]()
    if not {2048, 1792} <= packed._HITS:
        raise RuntimeError('v10 packed dispatch not observed')

    for n in (2048, 1792):
        methods, check = case(4096, 2)(n, True)
        check()
        samples = [[], []]
        for _ in range(args.rounds):
            for i in (0, 1, 1, 0):
                torch.npu.synchronize()
                start = time.perf_counter()
                for _ in range(args.iters):
                    methods[i]()
                torch.npu.synchronize()
                samples[i].append((time.perf_counter() - start) * 1000 / args.iters)
        check()
        a, b = map(statistics.median, samples)
        print(f'rows={n} v8_rearrange_ms={a:.4f} v10_ms={b:.4f} saved_ms={a-b:+.4f} '
              f'samples_ms={samples}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--iters', type=int, default=12)
    args = p.parse_args()
    if (min(args.rounds, args.iters) < 1 or os.getenv('QWEN38_310P_PATCHES', '0') != '0'
            or any(not os.path.isabs(os.getenv(f'QWEN38_V{v}_CONV_LIB', '')) for v in (8, 10))):
        p.error('disable patches, set both absolute DSO paths and use positive rounds/iters')
    import torch
    import torch_npu
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    import v8_conv
    import v10_conv
    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch.npu.set_device(args.device)
    torch.manual_seed(6251)
    torch.set_num_threads(1)
    with torch.inference_mode():
        run(torch, torch_npu, v8_conv, v10_conv, QwenGatedDeltaNetAttention.rearrange_mixed_qkv, args)


if __name__ == '__main__':
    main()
