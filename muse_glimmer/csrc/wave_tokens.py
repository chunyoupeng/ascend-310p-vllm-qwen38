# SPDX-License-Identifier: Apache-2.0
"""Muse token-major wave transport (eager, inference only, one rank/head).

Export post-norm/post-RoPE K and strided V immediately before local attention.
Slice both tensors to the desired absolute range first, e.g. k[-2048:], v[-2048:].
Wire: CPU pinned FP16 [2, count*128], K then V in TOKEN order [count,128].
Not wire-compatible with wave_pages.PagePlan's page-major fragments!

As for PagePlan, the caller must pin the target allocation and complete CoW
before planning. Reuse only for the same mapping. Run on the producer/consumer
stream, not in graph capture. Both calls fence the current stream on return.
Never publish partially populated pages after an error.
"""

import torch

from .wave_pages import PagePlan, _check_cache


def _check_host(host, device, count):
    if (
        host.device.type != "cpu"
        or host.shape != (2, count * 128)
        or host.layout != torch.strided
        or not host.is_contiguous()
        or host.dtype != torch.float16
        or host.requires_grad
        or host.is_neg()
        or host.data_ptr() % 32
        or (host.storage_offset() + host.numel()) * 2 > host.untyped_storage().nbytes()
    ):
        raise ValueError("expected aligned contiguous CPU FP16 [2, count*128]")
    if device.type == "cpu":
        return None
    if (
        device.type != "npu"
        or torch.npu.current_device() != device.index
        or torch.npu.is_current_stream_capturing()
        or not host.is_pinned()
    ):
        raise ValueError("requires pinned host memory and current NPU in eager mode")
    return torch.npu.current_stream()


def _check_alias(host, t):
    # CPU regression path; also reject overlapping views of a strided QKV base.
    if (
        t.device.type == "cpu"
        and host.data_ptr()
        < t.data_ptr() + ((len(t) - 1) * t.stride(0) + t.numel() // len(t)) * 2
        and t.data_ptr() < host.data_ptr() + host.numel() * 2
    ):
        raise ValueError("wire aliases input/output")


def export_tokens(key, value, host, page_size=128):
    """One device pack and one D2H. Input [count,128], V may be a QKV view."""
    count = key.size(0)
    if (
        type(page_size) is not int
        or page_size not in (64, 128)
        or not count
        or count % page_size
    ):
        raise ValueError("expected whole pages")
    device = key.device
    stream = _check_host(host, device, count)
    for t in key, value:
        if (
            t.device != device
            or t.dtype != torch.float16
            or t.shape != (count, 128)
            or t.layout != torch.strided
            or t.stride(1) != 1
            or t.stride(0) < 128
            or t.requires_grad
            or t.is_neg()
        ):
            raise ValueError("expected FP16 [count,128] rows of one KV head")
        _check_alias(host, t)
    # Do NOT copy a strided V to the host directly: that may transfer the
    # entire [count,1280] QKV slab or issue many narrow copies.
    packed = torch.cat((key, value), dim=0)
    try:
        host.view(2 * count, 128).copy_(packed, non_blocking=True)
    finally:
        if stream is not None:
            stream.synchronize()


class TokenPlan:
    """Receiver's validated absolute block mapping + persistent int32 slots."""

    def __init__(self, table, *, start, count, page_size, capacity, owned, device):
        if (
            type(page_size) is not int
            or page_size not in (64, 128)
            or type(start) is not int
            or type(count) is not int
            or start % page_size
            or count % page_size
        ):
            raise ValueError("expected page-aligned range")
        # Same checks as PagePlan, including allocation and aliasing outside
        # the target range. Freeze one snapshot before deriving device slots.
        if isinstance(table, list):
            table = tuple(table)
        elif isinstance(table, torch.Tensor):
            if (
                table.device.type != "cpu"
                or table.ndim != 1
                or table.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError("expected 1-D int32/int64 CPU table")
            table = table.tolist()
        self._plan = PagePlan(
            table,
            start=start,
            count=count,
            page_size=page_size,
            capacity=capacity,
            owned=owned,
        )
        pages = torch.tensor(
            table[start // page_size : (start + count) // page_size],
            dtype=torch.int32,
            device="cpu",
        )
        self._cpu_pages = pages.long()
        slots = pages[:, None] * page_size + torch.arange(
            page_size, dtype=torch.int32, device="cpu"
        )
        self._slots = slots.flatten().to(device)
        self._count = count

    def fill(self, key, value, host, *, chunk=0):
        """One H2D, then native scatter. chunk=4096 optionally limits per-op rows."""
        count = self._count
        device = self._slots.device
        stream = _check_host(host, device, count)
        for cache in (key, value):
            _check_cache(cache, self._plan.shape, device)
            _check_alias(host, cache)
        if abs(key.data_ptr() - value.data_ptr()) < key.numel() * 2:
            raise ValueError("overlapping K/V caches")
        if type(chunk) is not int or chunk not in (0, 4096):
            raise ValueError("chunk must be 0 or 4096")
        tokens = host.view(2, count, 1, 128)
        if stream is None:
            for t, cache in zip(tokens, (key, value)):
                cache[self._cpu_pages] = t.view(-1, key.size(2), 8, 16).transpose(1, 2)
            return
        import torch_npu

        try:
            received = tokens.to(device, non_blocking=True)
            step = chunk or count
            for i in range(0, count, step):
                torch_npu._npu_reshape_and_cache(
                    key=received[0, i : i + step],
                    value=received[1, i : i + step],
                    key_cache=key,
                    value_cache=value,
                    slot_indices=self._slots[i : i + step],
                )
        finally:
            stream.synchronize()
