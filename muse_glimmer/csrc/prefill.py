# SPDX-License-Identifier: Apache-2.0
"""Standalone NZ→NZ QuantBatchMatmulV3 and fused SwiGLU prefill experiments."""

import torch
import torch_npu

from .ops import _launch, _nd


def _check(x, shape, dtype, transpose=False):
    if (
        x.device.type != "npu"
        or x.shape != shape
        or x.dtype != dtype
        or not x.numel()
        or x.storage_offset()
        or x.data_ptr() % 32
        or x.untyped_storage().nbytes() != x.numel() * x.element_size()
        or torch_npu.get_npu_format(x) != 29
        or (x.stride() != (1, shape[0]) if transpose else not x.is_contiguous())
    ):
        raise ValueError("Expected aligned dense NZ29 operand")


def qbm(x, weight, ws, xs):
    m, k = x.shape
    n = weight.size(1)
    if (
        (k, n) not in {(6656, 9984), (6656, 1280), (4992, 6656), (1024, 6656)}
        or not 64 <= m <= 4096
        or m % 64
        or torch.npu.is_current_stream_capturing()
    ):
        raise ValueError("Expected aligned Muse eager prefill dimensions")
    _check(x, (m, k), torch.int8)
    _check(weight, (k, n), torch.int8, True)
    _nd(ws, (n,), torch.float32)
    _nd(xs, (m,), torch.float32)
    y = torch_npu.empty_with_format(
        (m, n), dtype=torch.float16, device=x.device, acl_format=29
    )
    _check(y, (m, n), torch.float16)
    _launch("qbm", (x, weight, ws, xs, y), m, k, n)
    return y


def swiglu(gu):
    m = gu.size(0)
    if not 64 <= m <= 4096 or m % 64:
        raise ValueError("Expected aligned SwiGLU prefill")
    _check(gu, (m, 9984), torch.float16)
    q = torch_npu.empty_with_format(
        (m, 4992), dtype=torch.int8, device=gu.device, acl_format=29
    )
    _check(q, (m, 4992), torch.int8)
    xs = torch.empty(m, dtype=torch.float32, device=gu.device)
    _launch("swiglu", (gu, q, xs), m)
    return q, xs
