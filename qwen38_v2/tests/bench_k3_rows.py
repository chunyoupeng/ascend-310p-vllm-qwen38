"""Compare 27B TP4 QKV+MRoPE libraries on a single 310P using identical inputs."""
import argparse
import ctypes
from statistics import median

import torch
import torch_npu  # noqa: F401


def kernel(path):
    fn = ctypes.CDLL(path).launch_full_attn_qkv_rmsnorm_mrope_fp16
    fn.argtypes = ([ctypes.c_void_p] * 10 + [ctypes.c_uint32] * 6 +
                   [ctypes.c_float] * 2 + [ctypes.c_uint32] * 6)
    fn.restype = ctypes.c_int
    return fn


@torch.inference_mode()
def compare(libs, rows, mixed=False, gated=True):
    device = 'npu:0'
    def data(*shape):
        return torch.randn(shape, dtype=torch.float16).to(device)

    pos = (torch.arange(rows) + 98560).repeat(3, 1)
    if mixed:
        pos[1] += 3
        pos[2] -= 5
    x, qw, kw = data(rows, 3584 if gated else 2048), data(256), data(256)
    cs = data(110000, 64)
    inputs = (x, qw, kw, cs, pos.to(device))
    outputs = [[torch.empty((rows, width), dtype=x.dtype, device=device)
                for width in (1536, 256, 256, 1536)] for _ in libs]
    stream = int(torch.npu.current_stream().npu_stream)
    args = [[stream, *(t.data_ptr() for t in (*inputs, *out)), rows, 6, 1, 256, 64, 110000,
             1e-6, 1e-6, int(gated), 1, 1, 11, 11, 10] for out in outputs]
    def call(i):
        if libs[i](*args[i]):
            raise RuntimeError('K3 launch failed')

    for i in (0, 1):
        call(i)
    torch.npu.synchronize()
    def validate():
        for j in range(4 if gated else 3):
            a, b = (out[j].cpu() for out in outputs)
            if not torch.isfinite(a).all() or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                raise ValueError(f'K3 mismatch rows={rows} output={j} mixed={mixed} gated={gated}')
    validate()
    if mixed or not gated:
        print(f'rows={rows} mixed={mixed} gated={gated} bitwise OK')
        return
    samples = [[], []]
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    count = 100 if rows <= 64 else 6
    for idx in (0, 1, 1, 0) * 3:
        start.record()
        for _ in range(count):
            call(idx)
        end.record()
        torch.npu.synchronize()
        samples[idx].append(start.elapsed_time(end) * 1000 / count)
    validate()
    a, b = map(median, samples)
    print(f'rows={rows} bitwise OK median_us={a:.2f}->{b:.2f} ratio={a / b:.3f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline')
    parser.add_argument('candidate')
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.npu.set_per_process_memory_fraction(0.025, 0)
    torch.set_num_threads(1)
    torch.manual_seed(27)
    libs = [kernel(args.baseline), kernel(args.candidate)]
    for n in (1, 8, 32, 64, 257, 1024, 4096):
        compare(libs, n)
    compare(libs, 73, mixed=True)
    compare(libs, 73, gated=False)
