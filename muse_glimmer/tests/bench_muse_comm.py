# SPDX-License-Identifier: Apache-2.0
"""TP4-only smoke and eager latency on an idle 4x310P (isolated /dev/shm).

OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=10 OMP_DYNAMIC=FALSE \
  torchrun --standalone --nproc-per-node=4 -m muse_glimmer.tests.bench_muse_comm
"""

import argparse
import ctypes as ct
import hashlib
import os
from pathlib import Path
from statistics import median
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-fused", action="store_true",
                        help="Alternate V11 and fused TP4 on identical buffers (requires rebuilt library)")
    compare = parser.parse_args().compare_fused
    run_id = os.getenv("TORCHELASTIC_RUN_ID", "")
    if (
        os.getenv("WORLD_SIZE") != "4"
        or os.getenv("LOCAL_WORLD_SIZE") != "4"
        or run_id in ("", "none")
    ):
        raise RuntimeError(
            "Use torchrun --standalone --nproc-per-node=4 on one idle host"
        )
    rank = int(os.environ["LOCAL_RANK"])
    os.sched_setaffinity(0, range(rank * 16 + 2, rank * 16 + 14))
    import torch
    import torch_npu  # noqa: F401
    from muse_glimmer.csrc.ops import _DIR

    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    overlap = os.getenv("SHM_HCCL_LARGE_OVERLAP", "1")
    if overlap not in ("0", "1"):
        raise ValueError("SHM_HCCL_LARGE_OVERLAP must be 0 or 1")
    os.environ.update(
        SHM_HCCL_FP16_REDUCE="0",
        SHM_HCCL_ASYNC_EAGER="0",
        SHM_HCCL_PINNED_D2H="1",
        SHM_HCCL_LARGE_OVERLAP=overlap,
        SHM_HCCL_V8_PIPE="1",
        SHM_HCCL_V8_TILES="16",
        SHM_HCCL_V8_SLOTS="1",
        SHM_HCCL_V8_LANE_GATHER="1",
        SHM_HCCL_V11_LOCAL="1",
        SHM_HCCL_V8_MIN_ROWS="512",
        SHM_HCCL_OMP_MIN_ELEMS="16384",
        SHM_HCCL_OMP_MAX_ELEMS="65536",
        SHM_HCCL_OMP_THREADS="10",
    )
    path = Path(_DIR) / "libcomm_muse.so"
    if compare and (overlap != "1" or b"SHM_HCCL_FUSED_TP4" not in path.read_bytes()):
        raise RuntimeError("Fused comparison needs overlap and a rebuilt Muse library")
    lib = ct.CDLL(str(path))
    ptr, i = ct.c_void_p, ct.c_int
    lib.shm_comm_init.argtypes = [ct.c_char_p, i, i, i]
    lib.shm_comm_init.restype = ptr
    lib.shm_comm_destroy.argtypes = [ptr]
    lib.shm_comm_destroy.restype = None
    lib.shm_barrier.argtypes = [ptr]
    lib.shm_all_reduce.argtypes = [ptr, ptr, ptr, ct.c_size_t, i, i, ptr, i]
    lib.shm_v8_pipe_count.argtypes = [ptr]
    lib.shm_v8_pipe_count.restype = ct.c_uint64
    name = "muse_" + hashlib.sha256(run_id.encode()).hexdigest()[:20]
    comm = lib.shm_comm_init(name.encode(), 4, rank, 1)
    if not comm:
        raise RuntimeError("shm_comm_init failed")
    try:
        if not rank:
            print(
                "libcomm_muse.so SHA256",
                hashlib.sha256(path.read_bytes()).hexdigest(),
                flush=True,
            )
        for rows in (8, 16, 32, 512, 2048, 4096):
            n = rows * 6656
            host = torch.empty(n, dtype=torch.float16)
            ref = torch.empty_like(host)
            gen = torch.Generator().manual_seed(310)
            for start in range(0, n, 1 << 20):
                s = slice(start, min(start + (1 << 20), n))
                values = torch.randn(4, host[s].numel(), generator=gen).half()
                values[:, 0] = torch.tensor([32768.0, 2**-11, -32768.0, 2**-11])
                host[s] = values[rank]
                a, b, c, d = values.float()
                ref[s] = ((a + b) + (c + d)).half()
            x = host.npu()
            y = torch.full((n + 16,), 1234.0, dtype=torch.float16).npu()
            args = comm, y.data_ptr(), x.data_ptr(), n, 0, 0, None, 0
            modes = ("0", "1") if compare and rows >= 512 else (os.getenv("SHM_HCCL_FUSED_TP4", "0"),)
            times = {mode: [] for mode in modes}
            iters = 20 if rows < 512 else 5
            for repeat in range(6 if len(modes) == 2 else 5):
                for mode in (modes[::-1] if repeat % 2 else modes):
                    os.environ["SHM_HCCL_FUSED_TP4"] = mode
                    y.fill_(1234.0)
                    torch.npu.synchronize()
                    before = lib.shm_v8_pipe_count(comm)
                    if lib.shm_all_reduce(*args) or lib.shm_v8_pipe_count(comm) - before != int(
                        overlap == "1" and rows >= 512
                    ):
                        raise AssertionError(f"wrong AR path for {rows} rows")
                    got = y.cpu()
                    if (
                        not torch.equal(got[:n].view(torch.int16), ref.view(torch.int16))
                        or not (got[n:] == 1234.0).all()
                    ):
                        raise AssertionError(f"rank {rank} SUM or guard failed for {rows} rows")
                    lib.shm_barrier(comm)
                    start = perf_counter()
                    for _ in range(iters):
                        if lib.shm_all_reduce(*args):
                            raise RuntimeError("shm_all_reduce failed")
                    lib.shm_barrier(comm)
                    times[mode].append((perf_counter() - start) * 1e6 / iters)
            if not rank:
                for mode, samples in times.items():
                    print(
                        f"overlap={overlap} rows={rows} median={median(samples):.2f} us/AR, "
                        f"TP4 SUM/guard/dispatch PASS fused={mode} samples_us={[round(t, 2) for t in samples]}",
                        flush=True,
                    )
    finally:
        lib.shm_comm_destroy(comm)


if __name__ == "__main__":
    main()
