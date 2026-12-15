#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-card conv and gated quant A/B; run only in an idle 310P3 container."""
import argparse
import os
from statistics import median
from time import perf_counter
from types import SimpleNamespace as NS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--iters', type=int, default=32)
    p.add_argument('--rounds', type=int, default=3)
    args = p.parse_args()
    if (min(args.rounds, args.iters) < 1 or os.getenv('QWEN38_310P_PATCHES', '0') != '0'
            or os.getenv('TASK_QUEUE_ENABLE') != '1'):
        p.error('use TASK_QUEUE_ENABLE=1, auto patches off, positive rounds/iters')
    import torch
    import torch_npu as npu
    import gdn_ascendc_27b as gdn
    import v8_conv
    import v10_conv
    import v11_gdn_nz as fast
    torch.npu.set_device(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(6251)
    device = f'npu:{args.device}'

    def bench(name, funcs):
        times = {k: [] for k in funcs}
        for _ in range(args.rounds):
            for tag in list(funcs) + list(reversed(funcs)):
                fn = funcs[tag]
                fn()
                torch.npu.synchronize()
                start = perf_counter()
                for _ in range(args.iters):
                    fn()
                torch.npu.synchronize()
                times[tag].append((perf_counter() - start) * 1e6 / args.iters)
        print(name, 'median_us', {k: round(median(v), 2) for k, v in times.items()}, flush=True)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float16).to(device)

    def exact(label, x, y):
        bits = {torch.float16: torch.int16, torch.float32: torch.int32, torch.int8: torch.int8}
        a, b = [t.cpu().contiguous().view(bits[t.dtype]) for t in (x, y)]
        if not torch.equal(a, b):
            bad = a != b
            i = tuple(bad.nonzero()[0].tolist())
            raise AssertionError(f'{label}: {bad.sum()} bit mismatches, {i} {a[i]} vs {b[i]}')

    for m in (2048, 1792):
        qkvz = rand(m, 4096)
        packed = npu.npu_format_cast(qkvz, 29)
        idx = torch.tensor([2], dtype=torch.int32, device=device)
        state = rand(4, 10, 2560)
        core = NS(cv=v8_conv, w=rand(4, 2560) * .25, idx=idx, conv=state.clone())
        for initial in (False, True):
            warm = torch.tensor([initial], dtype=torch.bool, device=device)
            methods = {'v10': lambda: v10_conv.qkv(core, qkvz[:, :2560], warm),
                       'nz': lambda: fast.conv(torch, packed, core.w, state, idx, warm)}
            ref = methods['v10']()
            for i, (x, y) in enumerate(zip(ref, methods['nz'](), strict=True)):
                exact(f'conv {m=} {initial=} {i=}', x, y)
            exact('all state', core.conv, state)
            print(f'PASS conv {m=} {initial=} Q K V and entire state', flush=True)
        bench(f'conv {m=}', methods)
        z = qkvz[:, 2560:].view(m, 12, 128)
        weight = rand(128)
        x = rand(m, 12, 128)
        x[0].zero_()
        for act in (0, 1):
            funcs = {'v5': lambda: gdn.gdn_rmsnorm_gated_quant_int8_ascendc(x, z, weight, 1.e-6, act),
                     'v5nz': lambda: gdn.gdn_rmsnorm_gated_quant_int8_ascendc(x, z, weight, 1.e-6, act, quant_nz=True),
                     'nd': lambda: fast.quant(torch, x, z, weight, 1.e-6, act, nz=False),
                     'nz': lambda: fast.quant(torch, x, z, weight, 1.e-6, act),
                     'both': lambda: fast.quant(torch, x, packed, weight, 1.e-6, act)}
            refq, refs = funcs['v5']()
            for name, fn in funcs.items():
                q, s = fn()
                if name in ('v5nz', 'nz', 'both'):
                    if npu.get_npu_format(q) != 29:
                        raise AssertionError('format not NZ')
                    q = npu.npu_format_cast(q, 2)
                exact(f'quant {name}', refq, q)
                exact(f'scales {name}', refs, s)
            print(f'PASS norm {m=} {act=} INT8 + FP32 scales', flush=True)
        bench(f'norm {m=}', funcs)


if __name__ == '__main__':
    main()
