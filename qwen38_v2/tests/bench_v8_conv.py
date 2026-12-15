#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-device B1 gate before enabling v8_conv. No model or server needed.

PYTHONPATH=../patches QWEN38_310P_PATCHES=0 python bench_v8_conv.py /tmp/libv8_conv.so
"""
import argparse
import os
import statistics
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('lib')
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--iters', type=int, default=10)
    args = p.parse_args()
    if min(args.rounds, args.iters) < 1:
        p.error('positive rounds/iters required')
    if os.getenv('QWEN38_310P_PATCHES', '0') != '0':
        p.error('disable v5 patches for the isolated benchmark')
    import torch
    import torch_npu
    import vllm_ascend.vllm_ascend_C  # noqa: F401
    import v8_conv as cv
    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch.npu.set_device(args.device)
    device = torch.device(f'npu:{args.device}')
    fn = cv.load(os.path.abspath(args.lib))
    torch.manual_seed(31172)
    torch.set_num_threads(1)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float16, device=device)

    def calls(x, w, states, slot, warm):
        idx = torch.tensor([slot], dtype=torch.int32, device=device)
        init = torch.tensor([warm], dtype=torch.bool, device=device)
        cu = torch.tensor([0, x.shape[0]], dtype=torch.int32, device=device)
        if not cv.eligible(torch, torch_npu, x, w.contiguous(), states[1], idx, init, cu):
            raise AssertionError('shape/dtype/device or NPU format guard rejected inputs')
        return (lambda: cv.stock(x, w, states[0], idx, init, cu),
                lambda: cv.launch(fn, x, w.contiguous(), states[1], idx, init))

    # Dirty state, nonzero slot, continued and reset sequences, short final
    # tiles. Compare ALL slots and rollback rows after each call, before timing.
    for pitch, history, slot in ((4096, 10, 2), (2560, 3, 1), (4096, 11, 0)):
        state = rand(4, history, cv.C)
        states = [state.clone(), state.clone()]
        w = (rand(cv.C, 4) * 0.25).t()
        for i, n in enumerate((33, 4096, 4096, 3584, 32, 3616, 1025, 4095)):
            warm = i not in (1, 6)
            x = rand(n, pitch)[:, :cv.C]
            if n == 33:
                x[::2, :128] = -0.0
            a, b = calls(x, w, states, slot, warm)
            label = f'pitch={pitch} history={history} slot={slot} rows={n} warm={warm}'
            cv.exact('output ' + label, a(), b())
            cv.exact('state ' + label, *states)
            cv.exact('raw tail ' + label, x[-3:], states[1][slot, :3])
        print(f'PASS pitch={pitch} history={history} slot={slot} output+all state bitwise', flush=True)

    for n in (4096, 3584, 32):
        x = rand(n, 4096)[:, :cv.C]
        w = (rand(cv.C, 4) * 0.25).t()
        state = rand(4, 10, cv.C)
        states = [state.clone(), state.clone()]
        methods = calls(x, w, states, 2, True)
        samples = [[], []]
        cv.exact('warmup', methods[0](), methods[1]())
        torch.npu.synchronize()
        for _ in range(args.rounds):
            for i in (0, 1, 1, 0):
                start = time.perf_counter()
                for _ in range(args.iters):
                    methods[i]()
                torch.npu.synchronize()
                samples[i].append((time.perf_counter() - start) * 1000 / args.iters)
        cv.exact('after timing output', methods[0](), methods[1]())
        cv.exact('after timing state', *states)
        a, b = (statistics.median(s) for s in samples)
        print(f'rows={n} pitch=4096 warm=True stock_ms={a:.4f} v8_ms={b:.4f} '
              f'speedup={a/b:.3f} samples_ms={samples}', flush=True)


if __name__ == '__main__':
    main()
