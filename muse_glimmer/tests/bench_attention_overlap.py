# SPDX-License-Identifier: Apache-2.0
r"""Compare separate attention.cpp and attention_overlap.cpp DSOs on one idle 310P3.

From repo root in the CANN 9.3 image:

    root=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
    tik=$root/aarch64-linux/tikcpp/tikcfw
    for op in attention attention_overlap; do
        bisheng -xcce -std=c++17 --cce-aicore-arch=dav-m200 -O2 -fPIC -shared \
            -I"$tik" -I"$tik/impl" -I"$tik/interface" -I"$root/include" \
            -L"$root/lib64" -Wl,-rpath,"$root/lib64" -lruntime -lascendcl \
            muse_glimmer/csrc/$op.cpp -o /tmp/libmuse_$op.so || exit 1
    done
    python3 -Bu muse_glimmer/tests/bench_attention_overlap.py --device 0 \
        --base /tmp/libmuse_attention.so --candidate /tmp/libmuse_attention_overlap.so

Single-launch bit gate before timing. Eager, preallocated, synchronized ABBA;
W=0 compares two custom kernels, NOT vLLM's native global attention backend.
"""

import argparse
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time


WIDTH = 1024
GUARD = 64  # enough to catch a store of all rows of a partial query tile
# (Q, total KV including Q): five chunks of a cold 20,000-token request,
# plus the aligned 20,480-token case in bench_muse_kernels.py.
TIMED = [(4096, end) for end in (4096, 8192, 12288, 16384, 20480)] + [(3616, 20000)]


def bind(path):
    fn = C.CDLL(str(path.resolve(strict=True)), mode=C.RTLD_LOCAL).launch_muse_attention
    fn.argtypes = [C.c_void_p] * 8 + [C.c_uint32] * 6
    fn.restype = C.c_int
    return fn


def inputs(torch, rows, length, window, page, mixed=False):
    # The mixed case interleaves two valid sequences with one invalid page and
    # one invalid length; use a misaligned table pitch and poison unused entries.
    lengths = [length, length, length - 1, rows - 1] if mixed else [length]
    batch = len(lengths)
    pages = (length + page - 1) // page
    width = pages + 1 + int(pages % 2 == 1) if mixed else pages
    cap = batch * pages + 1
    table = torch.full((batch, width), -1, dtype=torch.int32)
    table[:, :pages] = torch.randperm(cap - 1).reshape(batch, pages).int() + 1
    q = (torch.randn(batch * rows, WIDTH) * 3.87).half()
    # Unallocated page 0, evicted prefix and both partially live edges of
    # each request stay NaN. Waiting for a zero score is not enough for NaN V.
    cache = torch.full((2, cap, page, 128), float('nan'), dtype=torch.float16)
    for b, end in enumerate(lengths):
        if end < rows:
            continue
        low = max(0, end - rows + 1 - window) if window else 0
        ix = torch.arange(low, end)
        kv = torch.randn(2, len(ix), 128).half()
        kv[1, :, 0] = 1  # two cheap independent checks against zero/garbage output
        kv[1, :, 1] = 0
        cache[:, table[b, ix // page].long(), ix % page] = kv
        table[b, :low // page] = -1
    if mixed:
        table[1, pages - 1] = cap
    k, v = cache.view(2, cap, page, 8, 16).transpose(2, 3).contiguous()
    return q, k, v, table, torch.tensor(lengths, dtype=torch.int32), torch.zeros(64 * 128, dtype=torch.float16)


def pointers(torch, tensors, out, window):
    q, k, v, table, lengths, zero = tensors
    args = [t.data_ptr() for t in (q, k, v, table, lengths, out, zero)]
    if any(p % 32 for p in args):
        raise AssertionError('unaligned pointer')
    return (int(torch.npu.current_stream().npu_stream), *args, len(k), table.size(1),
            len(lengths), len(q) // len(lengths), window, k.size(2))


def launch(fn, argv):
    rc = fn(*argv)
    if rc:
        raise RuntimeError(f'launch_muse_attention returned {rc}')


def guarded(torch, fn, device, host, tensors, window, mixed):
    # Separate output per DSO. No preliminary run or retry may hide a stale
    # read, an unwritten lane, or a one-shot failure on the final partial tile.
    dest = torch.full((len(host[0]) + 2 * GUARD, WIDTH), -321., dtype=torch.float16)
    dest[GUARD:-GUARD].fill_(float('nan'))
    buf = dest.to(device)
    launch(fn, pointers(torch, tensors, buf[GUARD:-GUARD], window))
    torch.npu.synchronize()
    result = buf.cpu()
    if not (result[:GUARD].eq(-321).all() and result[-GUARD:].eq(-321).all()):
        raise AssertionError('output prefix/suffix guard overwritten')
    for name, expected, actual in zip(('q', 'k', 'v', 'table', 'lengths', 'zero'), host, tensors):
        if not torch.equal(expected.view(torch.uint8), actual.cpu().view(torch.uint8)):
            raise AssertionError(f'changed input {name}')
    y = result[GUARD:-GUARD].reshape(len(host[4]), -1, 8, 128)
    if not torch.isfinite(y).all():
        raise AssertionError('nonfinite or unwritten output')
    for b, part in enumerate(y):
        if mixed and b in (1, 3):
            if part.view(torch.int16).ne(0).any():
                raise AssertionError('invalid sequence was not bitwise +0')
        elif not (part[..., 0].float().sub(1).abs().lt(.004).all() and part[..., 1].eq(0).all()):
            raise AssertionError('bad valid sequence: constant V lanes did not survive attention')
    return y.view(torch.int16)


def check(torch, device, fns, case):
    rows, length, window, page, mixed = case
    host = inputs(torch, *case)
    tensors = tuple(t.to(device) for t in host)
    a, b = (guarded(torch, fn, device, host, tensors, window, mixed) for fn in fns)
    if not torch.equal(a, b):
        diff = a.ne(b)
        first = torch.unravel_index(diff.flatten().int().argmax(), a.shape)
        raise AssertionError(f'{diff.sum().item()} FP16 bit mismatches, first at '
                             f'{tuple(map(int, first))}: {int(a[first])} != {int(b[first])}')
    print(json.dumps(dict(rows=rows, length=length, window=window, page=page,
                          mixed=mixed, bit_mismatches=0)), flush=True)
    return tensors


def bench(torch, fns, tensors, window, iters, rounds):
    out = torch.empty_like(tensors[0])
    argv = pointers(torch, tensors, out, window)
    for fn in fns * 2:
        launch(fn, argv)
    samples = [[], []]
    for index in (0, 1, 1, 0) * rounds:
        torch.npu.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            launch(fns[index], argv)
        torch.npu.synchronize()
        samples[index].append((time.perf_counter() - start) * 1000 / iters)
    old, new = map(median, samples)
    print(json.dumps(dict(rows=len(out), length=int(tensors[4].cpu()[0]), window=window,
                          page=tensors[1].size(2), base_ms=round(old, 4), candidate_ms=round(new, 4),
                          speedup=round(old / new, 4),
                          abba_ms=[[round(t, 4) for t in s] for s in samples])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--device', type=int, required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--iters', type=int, default=3)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    if args.device < 0 or min(args.iters, args.rounds) < 1:
        p.error('expected nonnegative device and positive --iters and --rounds')
    paths = (args.base, args.candidate)
    hashes = [sha256(path.read_bytes()).hexdigest() for path in paths]
    if hashes[0] == hashes[1]:
        p.error('identical baseline and candidate DSOs')
    import torch
    import torch_npu  # noqa: F401

    device = torch.device(f'npu:{args.device}')
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    fns = tuple(map(bind, paths))
    if C.cast(fns[0], C.c_void_p).value == C.cast(fns[1], C.c_void_p).value:
        raise RuntimeError('same entry point for both DSOs')
    print(json.dumps(dict(seed=args.seed, device=args.device, sha256=hashes)), flush=True)
    timed = [(r, end, w, 128, False) for r, end in TIMED for w in (2048, 0)]
    edges = [(r, end, w, page, mixed) for page in (64, 128) for w in (2048, 0)
             for r, end, mixed in [(1, 1, False), (16, 129, False), (17, 2345, True),
                                   (137, 4001, False), (4096, 20477, False)]]
    edges += [(4096, 204800, w, 128, False) for w in (2048, 0)]
    with torch.inference_mode():
        captured = []
        for case in edges + timed:
            try:
                tensors = check(torch, device, fns, case)
            except Exception as exc:
                raise RuntimeError(f'failed (rows,length,window,page,mixed)={case}') from exc
            if case in timed:
                captured.append((tensors, case[2]))
        if not args.check_only:
            for tensors, window in captured:
                bench(torch, fns, tensors, window, args.iters, args.rounds)


if __name__ == '__main__':
    main()
