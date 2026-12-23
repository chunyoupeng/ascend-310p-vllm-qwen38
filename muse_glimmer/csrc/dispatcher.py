# SPDX-License-Identifier: Apache-2.0
"""Opaque torch dispatch for profile tracing and ACLGraph capture.

Import from the lazy hooks only after torch initialization. In particular,
never trace data_ptr(), NZ storage descriptors, the stream or ctypes calls.
"""

import torch

from . import ops

_LIB = torch.library.Library("muse_310p", "DEF")
_LIB.define(
    "qk(Tensor qkv, Tensor? cos_sin, float scale, float eps) -> (Tensor, Tensor, Tensor)"
)
_LIB.define("rms(Tensor x, Tensor? weight, float eps, float offset) -> Tensor")
_LIB.define("gate(Tensor x, Tensor gate) -> Tensor")
_LIB.define("projection(Tensor x, Tensor weight, Tensor scale) -> Tensor")
_LIB.impl("qk", ops.qk, "PrivateUse1")
_LIB.impl("rms", ops.rms, "PrivateUse1")
_LIB.impl("gate", ops.gate, "PrivateUse1")


def _projection(x, weight, scale):
    import torch_npu

    quantized, xs = torch_npu.npu_dynamic_quant(x)
    if x.size(0) in (8, 16, 32) and torch_npu.get_npu_format(weight) == 29:
        return ops.mm(quantized, weight, scale, xs)
    return torch_npu.npu_quant_matmul(
        quantized, weight, scale, pertoken_scale=xs, output_dtype=x.dtype
    )


_LIB.impl("projection", _projection, "PrivateUse1")


@torch.library.register_fake("muse_310p::qk")
def _qk_fake(qkv, cos_sin, scale, eps):
    return tuple(qkv.new_empty((qkv.shape[0], dim)) for dim in (1024, 128, 128))


@torch.library.register_fake("muse_310p::rms")
def _rms_fake(x, weight, eps, offset):
    return torch.empty_like(x)


@torch.library.register_fake("muse_310p::gate")
def _gate_fake(x, gate):
    return torch.empty_like(x)


@torch.library.register_fake("muse_310p::projection")
def _projection_fake(x, weight, scale):
    return x.new_empty((x.size(0), weight.size(1)))
