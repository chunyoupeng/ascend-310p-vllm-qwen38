# SPDX-License-Identifier: Apache-2.0
"""Compare the v5 and opt-in v11 dense DSOs on an isolated 310P3."""
from __future__ import annotations

import argparse
import ctypes
import statistics

import torch


def load(path):
    op = ctypes.CDLL(path).launch_full_attn_qkv_rmsnorm_mrope_fp16
    op.restype = ctypes.c_int
    op.argtypes = [ctypes.c_void_p]*10 + [ctypes.c_uint32]*6 + [ctypes.c_float]*2 + [ctypes.c_uint32]*6
    return op


def run(ops, device, rows, seed, mode, args):
    torch.manual_seed(seed)
    max_pos = 32768
    x = torch.randn(rows, 3584).half()
    x[0] = 0
    x[1] *= 0.0001
    x[-1] *= 128
    qw, kw = [torch.randn(256).half() for _ in range(2)]
    cs = torch.randn(max_pos, 64).half()
    pos = torch.arange(8192, 8192 + rows)
    pos[0], pos[-1] = -1, max_pos + 2
    if mode != '1d':
        pos = pos.repeat(3, 1)
    if mode in ('split', 'interleaved'):
        pos[1:, ::11] += torch.tensor([[2], [3]])
    data = [t.to(device) for t in (x, qw, kw, cs, pos)]
    out = [[torch.full((rows, d), float('nan'), dtype=torch.float16, device=device)
            for d in (1536, 256, 256, 1536)] for _ in ops]
    params = [(*(x.data_ptr() for x in (*data, *dest)), rows, 6, 1, 256, 64, max_pos,
               1e-6, 1e-6, 1, int(mode != '1d'), int(mode != 'split'), 11, 11, 10) for dest in out]

    def launch(i):
        rc = ops[i](int(torch.npu.current_stream().npu_stream), *params[i])
        if rc:
            raise RuntimeError(f'launch {i} returned {rc}')

    launch(0)
    launch(1)
    for field, ref, test in zip('qkvg', *out):
        a, b = ref.cpu(), test.cpu()
        if not torch.isfinite(b).all() or not torch.equal(a.view(torch.int16), b.view(torch.int16)):
            diff = (a.view(torch.int16) != b.view(torch.int16))
            raise AssertionError(f'{field} rows={rows} seed={seed} mode={mode} count={diff.sum().item()} '
                                 f'max={(a-b).abs().max().item()} first={diff.nonzero()[:3]}')
    print(f'PASS rows={rows} seed={seed} mode={mode}', flush=True)
    if mode != 'text' or rows < 3584:
        return
    samples = [[], []]
    a, b = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for i in (0, 1, 1, 0) * args.rounds:
        a.record()
        for _ in range(args.iters):
            launch(i)
        b.record()
        torch.npu.synchronize()
        samples[i].append(a.elapsed_time(b) / args.iters)
    print(f'rows={rows} baseline_ms={statistics.median(samples[0]):.6f} '
          f'v11_ms={statistics.median(samples[1]):.6f} samples_ms={samples}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--iters', type=int, default=16)
    args = parser.parse_args()
    import torch_npu  # noqa: F401
    device = torch.device(f'npu:{args.device}')
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    ops = [load(path) for path in (args.baseline, args.candidate)]
    with torch.inference_mode():
        for rows in (4096, 3584, 32, 8):
            for seed in (27, 38):
                for mode in ('text', '1d', 'interleaved', 'split'):
                    run(ops, device, rows, seed, mode, args)


if __name__ == '__main__':
    main()
