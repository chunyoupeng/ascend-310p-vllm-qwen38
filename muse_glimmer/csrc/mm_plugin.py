# SPDX-License-Identifier: Apache-2.0
"""Optional TP4 Muse W8A8_DYNAMIC verification matmuls (M=8,16,32).

The v0.34 310P scheme stores weights as NZ29 [N,K].T. Preserve its
npu_dynamic_quant call, replacing only the matmul on eligible text layers.
"""

_TARGET_PREFIXES = (
    "model.layers.",
    "model.language_model.layers.",
    "language_model.model.layers.",
    "layers.",
)
_TARGET_SUFFIXES = (
    ".mlp.gate_up_proj",
    ".mlp.down_proj",
    ".self_attn.qkv_proj",
    ".self_attn.o_proj",
)
_SHAPES = {(6656, 9984), (4992, 6656), (6656, 1280), (1024, 6656)}


def _patch(module):
    import torch
    from . import dispatcher  # noqa: F401

    cls = module.AscendW8A8DynamicLinearMethod310
    original = cls.apply

    def apply(self, layer, x, bias=None, tp_rank=0):
        if (
            bias is not None
            or x.ndim != 2
            or x.device.type != "npu"
            or x.dtype != torch.float16
            or not getattr(layer, "prefix", "").startswith(_TARGET_PREFIXES)
            or not layer.prefix.endswith(_TARGET_SUFFIXES)
            or tuple(layer.weight.shape) not in _SHAPES
        ):
            return original(self, layer, x, bias, tp_rank)
        return torch.ops.muse_310p.projection(x, layer.weight, layer.weight_scale)

    cls.apply = apply


def install():
    from register_muse_glimmer_310p import on_module_imported

    on_module_imported("vllm_ascend._310p.quantization.methods.w8a8_dynamic", _patch)
