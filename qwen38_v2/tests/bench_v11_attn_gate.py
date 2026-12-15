# SPDX-License-Identifier: Apache-2.0
"""Bitwise and ABBA comparison against v5, on one designated idle 310P3."""
import argparse
import ctypes
import statistics

import torch


def bind(path, attr):
    fn = getattr(ctypes.CDLL(path), attr)
    fn.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_uint32]*5
    fn.restype = ctypes.c_int
    return fn


def run(ops, device, rows, nz, seed, args):
    torch.manual_seed(seed)
    a, g = (torch.randn(rows, 1536).half() for _ in range(2))
    # Exercise every finite FP16 pattern in both input roles. Keep rows
    # containing peaks from the exponent extremes separate from normal data.
    bits = torch.arange(-32768, 32768, dtype=torch.int32).short().view(torch.float16)
    finite = bits[torch.isfinite(bits)]
    g[16:].flatten()[:len(finite)] = finite
    a[72:].flatten()[:len(finite)] = finite.flip(0)
    a[0].zero_()
    a[-2].mul_(1024)
    a[8].mul_(0.0001)
    g[4].fill_(60)
    g[-1].fill_(-60)
    a, g = a.to(device), g.to(device)
    # Compare the actual bytes (including packed NZ order) without implicit
    # format transforms. Each scale is compared via its entire bit pattern.
    out = [(torch.full((rows+2, 1536), i-100, dtype=torch.int8, device=device),
            torch.full((rows+16,), i-100, dtype=torch.float32, device=device)) for i in range(2)]
    params = [(a.data_ptr(), g.data_ptr(), y[1:].data_ptr(), sc[8:].data_ptr(),
               rows, 1536, 1, nz, 1) for y, sc in out]

    def launch(i):
        rc = ops[i](int(torch.npu.current_stream().npu_stream), *params[i])
        if rc:
            raise RuntimeError(f'launch {i}: {rc}')

    launch(0)
    launch(1)
    result = []
    for i, (q, sc) in enumerate(out):
        q, sc = q.cpu(), sc.cpu()
        if any(not torch.all(t == i-100) for t in (q[0], q[-1], sc[:8], sc[-8:])):
            raise AssertionError('guard bytes overwritten')
        result.append((q[1:-1], sc[8:-8].view(torch.int32)))
    for name, a_ref, b in zip(('scales', 'quant'), *[pair[::-1] for pair in result]):
        if not torch.equal(a_ref, b):
            raise AssertionError(f'{name} {rows=} {nz=} {seed=} different={int((a_ref!=b).sum())} '
                                 f'first={a_ref.flatten()[:12]} vs {b.flatten()[:12]}')
    samples = [[], []]
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for i in (0, 1, 1, 0) * args.rounds:
        start.record()
        for _ in range(args.iters):
            launch(i)
        stop.record()
        torch.npu.synchronize()
        samples[i].append(start.elapsed_time(stop)*1000/args.iters)
    print(f'PASS {seed=} {rows=} {nz=} stock_us={statistics.median(samples[0]):.3f} '
          f'candidate_us={statistics.median(samples[1]):.3f} samples_us={samples}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True, type=int)
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--iters', type=int, default=24)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    import torch_npu  # noqa: F401
    device = torch.device(f'npu:{args.device}')
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    ops = [bind(args.baseline, 'launch_full_attn_out_gate_quant_fp16'),
           bind(args.candidate, 'launch_full_attn_v11_gate')]
    with torch.inference_mode():
        for seed in (27, 38):
            for rows in (2048, 1792, 4096, 3584):
                for nz in (1, 0):
                    run(ops, device, rows, nz, seed, args)


if __name__ == '__main__':
    main()
