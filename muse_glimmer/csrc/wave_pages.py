# SPDX-License-Identifier: Apache-2.0
"""Experimental single-rank, single-head Muse wavefront KV transport.

Wire: contiguous CPU FP16 [2, tokens*128] (K then V), logical pages in
increasing absolute position, each fragment packed as [8, valid_rows, 16].
Both ends must agree on request, absolute start, count, page size and layer.
No padding or stale adjacent tokens are transmitted. The receiver consumes
post-RoPE keys as-is. Use memoryview(buf.view(torch.uint8).numpy()) for I/O.

An endpoint needs one host block table shared by K and V. Page IDs are
physical, not scheduler group IDs; zero is reserved. Keep pages exclusively
owned (pin the mapping, complete CoW *before* planning) through the transfer.
One plan can serve layers sharing that exact allocation, not new requests or
other cache groups. Eager inference only, no concurrent mutation or graph
capture. Producer/consumer must order work on the same current stream. A DMA
failure is fatal to the request: never publish partially populated pages.
"""

import ctypes as C
from dataclasses import dataclass
from functools import lru_cache

import torch


@lru_cache(None)
def _memcpy_async():
    fn = C.CDLL("libascendcl.so").aclrtMemcpyAsync
    fn.argtypes = (C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t, C.c_int, C.c_void_p)
    fn.restype = C.c_int
    return fn


def _runs(pages, page_size, start, count):
    # NZ29 for trailing [64|128,16] has exactly the same linear storage as
    # the CPU prepacked tensor. Each token in one of 8 groups is 32 bytes.
    skip, sent = start % page_size, 0
    runs = []
    for page in pages:
        rows = min(page_size - skip, count - sent)
        base = page * page_size * 256
        if rows == page_size:
            if runs and runs[-1][0] + runs[-1][2] == base:
                offset, wire, size = runs[-1]
                runs[-1] = (offset, wire, size + rows * 256)
            else:
                runs.append((base, sent * 256, rows * 256))
        else:
            for group in range(8):
                offset = base + (group * page_size + skip) * 32
                runs.append((offset, sent * 256 + group * rows * 32, rows * 32))
        sent += rows
        skip = 0
    return tuple(runs)


def _check_cache(cache, shape, device):
    if (
        cache.device != device
        or cache.dtype != torch.float16
        or cache.shape != shape
        or cache.layout != torch.strided
        or not cache.is_contiguous()
        or cache.requires_grad
        or cache.is_neg()
        or cache.data_ptr() % 32
    ):
        raise ValueError("expected aligned contiguous FP16 [capacity,8,page_size,16]")
    offset = cache.storage_offset() * 2
    storage = cache.untyped_storage().nbytes()
    if offset + cache.numel() * 2 > storage:
        raise ValueError("cache exceeds storage")
    if device.type == "npu":
        import torch_npu

        fmt = torch_npu.get_npu_format(cache)
        if fmt not in (0, 2, 29) or (
            fmt == 29 and (offset or storage != cache.numel() * 2)
        ):
            raise ValueError("expected ND/NCHW or an exact unpadded NZ29 allocation")


@dataclass(frozen=True, init=False)
class PagePlan:
    """Validated byte runs for an immutable snapshot of a CPU block table.

    `owned` is the set of live physical IDs usable for this mapping. Null,
    evicted and unallocated IDs outside the requested interval are ignored,
    but an active ID must not also map to a different logical page.
    """

    shape: tuple[int, ...]
    wire_shape: tuple[int, int]
    runs: tuple[tuple[int, int, int], ...]

    def __init__(self, table, *, start, count, page_size, capacity, owned):
        if (
            any(type(x) is not int for x in (start, count, page_size, capacity))
            or page_size not in (64, 128)
            or capacity <= 1
            or capacity > 131072
            or start < 0
            or count <= 0
        ):
            raise ValueError("invalid position range, page size or physical capacity")
        if isinstance(table, torch.Tensor):
            if (
                table.device.type != "cpu"
                or table.dtype not in (torch.int32, torch.int64)
                or table.ndim != 1
            ):
                raise ValueError("expected a host block table for one sequence")
            table = table.tolist()
        if not isinstance(table, (tuple, list)) or any(
            type(p) is not int for p in table
        ):
            raise ValueError("expected integer page IDs")
        first = start // page_size
        stop = (start + count + page_size - 1) // page_size
        if stop > len(table):
            raise ValueError("missing absolute page mapping")
        pages = table[first:stop]
        if any(not 0 < p < capacity or p not in owned for p in pages):
            raise ValueError("unallocated or out-of-range physical page")
        selected = set(pages)
        if (
            len(selected) != len(pages)
            or selected.intersection(table[:first])
            or selected.intersection(table[stop:])
        ):
            raise ValueError("duplicate physical page mapping")
        object.__setattr__(self, "shape", (capacity, 8, page_size, 16))
        object.__setattr__(self, "wire_shape", (2, count * 128))
        object.__setattr__(self, "runs", _runs(pages, page_size, start, count))

    def export(self, key, value, host):
        """D2H into preallocated CPU wire buffer; CPU-readable on return."""
        self._transfer(key, value, host, send=True)

    def fill(self, key, value, host):
        """H2D from CPU wire buffer; both K and V complete on return."""
        self._transfer(key, value, host, send=False)

    def _transfer(self, key, value, host, send):
        device = key.device
        if (
            device.type not in ("cpu", "npu")
            or host.device.type != "cpu"
            or host.dtype != torch.float16
            or host.shape != self.wire_shape
            or host.layout != torch.strided
            or not host.is_contiguous()
            or host.is_neg()
            or host.requires_grad
            or (host.storage_offset() + host.numel()) * 2
            > host.untyped_storage().nbytes()
            or host.data_ptr() % 32
        ):
            raise ValueError(
                "invalid device or unaligned/noncontiguous FP16 wire buffer"
            )
        for t in key, value:
            _check_cache(t, self.shape, device)
        bases = (key.data_ptr(), value.data_ptr())
        length = key.numel() * 2
        if abs(bases[0] - bases[1]) < length:
            raise ValueError("overlapping K/V caches")
        wire = host.data_ptr()
        if device.type == "cpu":
            if any(
                base < wire + host.numel() * 2 and wire < base + length
                for base in bases
            ):
                raise ValueError("host buffer overlaps cache")
            for base in bases:
                for offset, pos, n in self.runs:
                    a, b = wire + pos, base + offset
                    if send:
                        C.memmove(a, b, n)
                    else:
                        C.memmove(b, a, n)
                wire += host.size(1) * 2
            return
        if (
            torch.npu.current_device() != device.index
            or not host.is_pinned()
            or torch.npu.is_current_stream_capturing()
        ):
            raise ValueError(
                "requires current NPU, pinned CPU wire buffer and eager mode"
            )
        memcpy = _memcpy_async()
        stream = torch.npu.current_stream()
        handle = int(stream.npu_stream)  # flush torch_npu host task queue first
        try:
            for base in bases:
                for offset, pos, n in self.runs:
                    a, b = wire + pos, base + offset
                    rc = (
                        memcpy(a, n, b, n, 2, handle)
                        if send
                        else memcpy(b, n, a, n, 1, handle)
                    )
                    if rc:
                        raise RuntimeError(f"aclrtMemcpyAsync failed: {rc}")
                wire += host.size(1) * 2
        finally:
            # Keep both allocations live even if submitting a later run fails.
            stream.synchronize()
