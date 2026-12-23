"""TP4 graph-only diagnostic for the 104 Muse target-model reductions. Not TPS."""
from __future__ import annotations

import ctypes as ct
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from muse_glimmer.cooldown import wait_until_cool
from shm_hccl.bench_v7_q8_team import bind


CALLS = 52 * 2
HIDDEN = 6656
GUARD = 16
MINIMUMS = (16384, 65536)


def main() -> None:
    if os.getenv('WORLD_SIZE') != '4' or os.getenv('LOCAL_WORLD_SIZE') != '4':
        raise RuntimeError('one isolated 4x310P host required')
    rank = int(os.environ['LOCAL_RANK'])
    os.sched_setaffinity(0, range(16 * rank + 2, 16 * rank + 14))
    import torch
    import torch_npu  # noqa: F401

    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    path = Path('/lab/libcomm_muse.so')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lib = bind(str(path))
    lib.shm_v11_local_small_count.argtypes = [ct.c_void_p]
    lib.shm_v11_local_small_count.restype = ct.c_uint64
    os.environ.update(SHM_HCCL_FP16_REDUCE='0', SHM_HCCL_ASYNC_EAGER='0', SHM_HCCL_PINNED_D2H='1',
                      SHM_HCCL_V11_LOCAL='1', SHM_HCCL_PART_REDUCE='0', SHM_HCCL_STATS='0',
                      SHM_HCCL_LARGE_OVERLAP='1', SHM_HCCL_V8_PIPE='1', SHM_HCCL_V8_MIN_ROWS='512',
                      SHM_HCCL_OMP_THREADS='10', SHM_HCCL_OMP_MAX_ELEMS='65536')
    comms = []
    for minimum in MINIMUMS:
        os.environ['SHM_HCCL_OMP_MIN_ELEMS'] = str(minimum)
        tag = f'muse_graph_{minimum}_{os.environ["TORCHELASTIC_RUN_ID"]}'
        comm = lib.shm_comm_init(tag.encode(), 4, rank, 1)
        if not comm:
            raise RuntimeError('SHM init failed')
        comms.append(comm)
    selected = os.getenv('SHM_GRAPH_WIDTH')
    if selected is not None and selected not in ('4', '6', '8'):
        raise ValueError('expected graph width 4, 6 or 8')
    for width in ((int(selected),) if selected else (4, 6, 8)):
        n = width * HIDDEN
        x = torch.empty((CALLS, n), device=f'npu:{rank}', dtype=torch.float16)
        y = torch.empty((CALLS, n + GUARD), device=x.device, dtype=x.dtype)
        graphs = []
        for comm in comms:
            graph = torch.npu.NPUGraph()
            torch.npu.synchronize()
            with torch.npu.graph(graph):
                if not torch.npu.is_current_stream_capturing():
                    raise RuntimeError('no graph capture')
                stream = torch.npu.current_stream().npu_stream
                for i in range(CALLS):
                    if lib.shm_all_reduce(comm, y.data_ptr() + 2 * i * (n + GUARD),
                                          x.data_ptr() + 2 * i * n, n, 0, 0, stream, 1):
                        raise RuntimeError('SHM capture failed')
            torch.npu.synchronize()
            graphs.append(graph)
        times = [[], []]
        for trial in range(4):
            gen = torch.Generator().manual_seed(6251 + trial)
            values = torch.randint(-4096, 4097, (4, CALLS, n), generator=gen, dtype=torch.int32).float()
            values[::2] *= .125
            values[1::2] *= 2 ** -13
            values[:, :, 0] = torch.tensor([32768., 2 ** -11, -32768., 2 ** -11])[:, None]
            half = values.half()
            a, b, c, d = half.float()
            expected = ((a + b) + (c + d)).half().view(torch.int16)
            x.copy_(half[rank])
            for mode in ((0, 1) if trial % 2 == 0 else (1, 0)):
                comm = comms[mode]
                y.fill_(1234.)
                torch.npu.synchronize()
                lib.shm_barrier(comm)
                if not rank:
                    gate = wait_until_cool(timeout=90)
                    if not gate.ready:
                        raise RuntimeError(f'cooldown failed: {gate}')
                before = lib.shm_v11_local_small_count(comm)
                lib.shm_barrier(comm)
                start = perf_counter_ns()
                graphs[mode].replay()
                torch.npu.synchronize()
                lib.shm_barrier(comm)
                ms = (perf_counter_ns() - start) / 1e6
                hits = lib.shm_v11_local_small_count(comm) - before
                out = y.cpu()
                if (hits != CALLS or not torch.equal(out[:, :n].view(torch.int16), expected)
                        or not torch.all(out[:, n:] == 1234)):
                    raise AssertionError(f'{rank=} {width=} {mode=} {trial=} {hits=}: SUM, dispatch or guard')
                lib.shm_barrier(comm)
                if not rank:
                    print(json.dumps(dict(width=width, omp_min=MINIMUMS[mode], round=trial, warmup=not trial,
                                          gate=asdict(gate), calls=hits, tp4_bitwise=True, guard=True,
                                          graph_ms=ms, per_call_us=ms * 1000 / CALLS, sha256=digest)), flush=True)
                    if trial:
                        times[mode].append(ms)
        if not rank:
            print(json.dumps(dict(width=width, median_ms=list(map(median, times)))), flush=True)
        graphs.clear()
        del graph
    for comm in comms:
        lib.shm_comm_destroy(comm)


if __name__ == '__main__':
    main()
