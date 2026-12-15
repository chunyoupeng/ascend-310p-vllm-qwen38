# SPDX-License-Identifier: Apache-2.0
"""TP4 WY solve merge only: compare the unmodified four BMM + slices vs DMA.

PYTHONPATH=../patches python bench_v8_merge.py /tmp/libv8_merge.so
"""
import argparse
import os
import statistics
import time


def native(a, trace=None):
    import torch
    n = a.shape[0]
    d0 = torch.cat((a[:, :16, :16], a[:, 32:48, 32:48]), dim=0)
    d1 = torch.cat((a[:, 16:32, 16:32], a[:, 48:, 48:]), dim=0)
    off = torch.cat((a[:, 16:32, :16], a[:, 48:, 32:48]), dim=0)
    m = torch.bmm(torch.bmm(d1, off), d0)
    if trace is not None:
        trace.extend((d0, d1, off, m))
    a[:, 16:32, :16].copy_(m[:n])
    a[:, 48:, 32:48].copy_(m[n:])
    top = a[:, :32, :32].contiguous()
    bot = a[:, 32:, 32:].contiguous()
    off = a[:, 32:, :32].contiguous()
    m = torch.bmm(torch.bmm(bot, off), top)
    if trace is not None:
        trace.extend((top, bot, off, m))
    a[:, 32:, :32].copy_(m)
    return a


def host_layout_reference(a):
    """Pack and scatter on CPU; send only independent zero-offset BMM inputs."""
    import torch
    for width in (16, 32):
        blocks = a.unfold(1, width * 2, width * 2).unfold(2, width * 2, width * 2)
        diagonal = blocks.diagonal(dim1=1, dim2=2).permute(3, 0, 1, 2)
        def pack(part):
            return part.flatten(0, 1).contiguous().clone().npu()
        top = pack(diagonal[:, :, :width, :width])
        bottom = pack(diagonal[:, :, width:, width:])
        left = pack(diagonal[:, :, width:, :width])
        result = torch.bmm(torch.bmm(bottom, left), top).cpu()
        diagonal[:, :, width:, :width].copy_(result.view(-1, len(a), width, width))
    return a


def run(args):
    import torch
    import torch_npu  # noqa: F401
    import v8_merge
    torch.npu.set_device(args.device)
    torch.set_num_threads(1)

    def fast(a, trace=None):
        return v8_merge.merge(a, args.library, trace)

    for n in ((768, 672, 384, 336) if args.half else (768, 672)):
        for seed in (337, 6251):
            gen = torch.Generator().manual_seed(seed)
            src = torch.randn((n, 64, 64), generator=gen) * 0.03
            if seed == 6251:
                src.tril_(-1).diagonal(dim1=1, dim2=2).fill_(1)
            x = src.half().npu()
            a, b = [], []
            host = host_layout_reference(src.half())
            ref = native(x.clone(), a)
            out = fast(x.clone(), b)
            if not torch.equal(host.view(torch.int16), out.cpu().view(torch.int16)):
                raise AssertionError(f'{n=} {seed=} independent host layout mismatch')
            if len(a) != 8 or len(b) != 8:
                raise AssertionError('missing pack / BMM checkpoints')
            for i, (want, got) in enumerate(zip(a+[ref], b+[out])):
                if not torch.equal(want.cpu().view(torch.int16), got.cpu().view(torch.int16)):
                    raise AssertionError(f'{n=} {seed=} {i=} bit mismatch')
            # Keep scratch lifetimes identical to the timing and model paths too.
            del out, a, b
            actual = fast(x.clone())
            if not torch.equal(ref.cpu().view(torch.int16), actual.cpu().view(torch.int16)):
                raise AssertionError(f'{n=} {seed=} untraced bit mismatch')
            print(f'PASS blocks={n} seed={seed}: 6 packs, 2 merged products, full A, host layout', flush=True)
            del ref, actual

        samples = {'A': [], 'B': []}
        for label in 'AB' + 'ABBA'*args.rounds:
            fn = native if label == 'A' else fast
            # Both versions write A in-place; don't time restoration or re-merge stale data.
            work = [x.clone() for _ in range(args.iters)]
            torch.npu.synchronize()
            start = time.perf_counter()
            for t in work:
                fn(t)
            torch.npu.synchronize()
            samples[label].append((time.perf_counter()-start)*1e3 / len(work))
        for label in samples:
            times = samples[label][1:]
            print(f'blocks={n} {label} median_ms={statistics.median(times):.4f} samples_ms={times}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library', type=os.path.abspath)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--half', action='store_true', help='include v9 half-chunks')
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--iters', type=int, default=12)
    opts = p.parse_args()
    if opts.rounds < 1 or opts.iters < 1:
        p.error('rounds and iters must be positive')
    run(opts)
