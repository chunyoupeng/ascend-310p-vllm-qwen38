# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""310P text-path deltas from vLLM PR #51655 (6adad087).

Keep the image's model classes, v0.34 multimodal API, packed weight loader,
EagleModelMixin and v1 attention dispatch. Only the Muse module's globals
are replaced; other models still use the platform's custom RMSNorm ops.
"""

import torch
from torch import nn

from vllm.config import CacheConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.utils import extract_layer_index


def _muse_glimmer_use_qk_norm(config):
    return getattr(config, "use_qk_norm", None) is not False


def _muse_glimmer_use_attn_output_gate(config):
    return getattr(config, "use_attn_output_gate", None) is not False


def _muse_glimmer_query_prescale(config):
    """Native 43.784 / sqrt(128) or HF pre-folded 3.87, never both."""
    explicit = getattr(config, "scale_query_by", None)
    if explicit is not None:
        return float(explicit)
    raw = getattr(config, "qk_scale_factor", None)
    if raw is None:
        return 1.0
    scale = float(raw)
    root = config.head_dim**0.5
    return scale / root if scale >= root else scale


class MuseGlimmerRMSNorm(nn.Module):
    """FP32 reduction, epsilon and optional (1 + w); cast only the result.

    The post-sandwich epsilon (1e-8) is zero in fp16. Don't route the
    weightless modes through a custom op that requires a scale parameter.
    """

    def __init__(
        self,
        dim=None,
        eps=1e-6,
        with_scale=True,
        weight_offset=0,
        *,
        has_weight=None,
        dtype=None,
    ):
        super().__init__()
        self.eps = eps
        self.weight_offset = weight_offset
        self.with_scale = with_scale if has_weight is None else has_weight
        if self.with_scale:
            self.weight = nn.Parameter(torch.zeros(dim, dtype=dtype))
        else:
            self.register_parameter("weight", None)

    def forward(self, hidden_states):
        x = hidden_states.float()
        out = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        if self.with_scale:
            out = out * (self.weight.float() + self.weight_offset)
        return out.type_as(hidden_states)


class _SandwichNorm(MuseGlimmerRMSNorm):
    def __init__(self, dim, eps):
        super().__init__(dim, eps=eps, weight_offset=1)


def _apply_neox(rope, positions, q, k):
    """MRv2 does not populate the 310P global cos/sin slice for this model.

    Index the module's own [max_position, head_dim] cache. It is shared by
    layers using the same theta. Do not invoke the fused op with null slices.
    """
    cache = rope.cos_sin_cache
    if cache.device != q.device:
        cache = rope.cos_sin_cache = cache.to(q.device)
    cs = cache.index_select(0, positions.reshape(-1)).to(q.dtype)
    dim = cs.shape[-1]
    cos, sin = cs.unsqueeze(1).chunk(2, dim=-1)

    def rotate(x):
        a, b = x.reshape(x.shape[0], x.shape[-1] // dim, dim).chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).view_as(x)

    return rotate(q), rotate(k)


class MuseGlimmerAttention(nn.Module):
    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = extract_layer_index(prefix)

        tp_size = get_tensor_model_parallel_world_size()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        # MuseGlimmer overrides Gemma2's query_pre_attn_scalar scaling with the
        # standard 1/sqrt(head_dim). The query is *additionally* pre-scaled by
        # scale_query_by after QK-norm (see forward).
        self.scaling = self.head_dim**-0.5

        # iRoPE: NoPE layers (no_rope_layers[i] == 0) run full attention; RoPE
        # layers run sliding-window attention.
        layer_theta = getattr(config, "layer_rope_theta", None)
        theta = (
            layer_theta[self.layer_idx]
            if layer_theta is not None
            else config.no_rope_layers[self.layer_idx]
            * config.rope_parameters["rope_theta"]
        )
        self.use_rope = bool(theta)

        self.use_qk_norm = _muse_glimmer_use_qk_norm(config)
        if self.use_qk_norm:
            # Weightless, computed in fp32, applied per head over head_dim.
            self.qk_norm = MuseGlimmerRMSNorm(eps=config.rms_norm_eps, with_scale=False)
            # Post-QK-norm query pre-scale, normalized across the native (raw
            # ~43.78) and modular (pre-folded ~3.87) config schemas.
            self.scale_query_by = _muse_glimmer_query_prescale(config)

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.use_output_gate = _muse_glimmer_use_attn_output_gate(config)
        if self.use_output_gate:
            self.output_gate_proj = ColumnParallelLinear(
                self.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                gather_output=False,
                quant_config=quant_config,
                prefix=f"{prefix}.output_gate_proj",
            )

        self.rotary_emb = (
            get_rope(
                self.head_dim,
                max_position=config.max_position_embeddings,
                rope_parameters={**config.rope_parameters, "rope_theta": theta},
                # HF converter permutes q/k to NEOX (half-split)
                # layout via _permute_for_rope
                is_neox_style=True,
            )
            if self.use_rope
            else None
        )

        # Full attention on NoPE layers, sliding window otherwise.
        sliding_window = None if not self.use_rope else config.sliding_window
        if not self.use_rope and getattr(cache_config, "sliding_window", None):
            # Per-layer None in Attention falls back to cache_config.sliding_window.
            # Never let a custom launcher silently truncate the 13 global layers.
            from copy import copy

            cache_config = copy(cache_config)
            cache_config.sliding_window = None
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            logits_soft_cap=None,  # MuseGlimmer sets attn_logit_softcapping = None
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
        )
        if sliding_window:
            from muse_swa_310p import install_window

            install_window(self.attn.impl)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        attn_output = self.before_output_projection(positions, hidden_states)
        return self.o_proj(attn_output)[0]

    def before_output_projection(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.apply_output_gate(self.attend(positions, hidden_states), hidden_states)

    def attend(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if self.use_qk_norm:
            # QK-norm over head_dim, fp32, applied BEFORE RoPE; then pre-scale q.
            q = q.reshape(-1, self.head_dim)
            q = self.qk_norm(q).reshape(-1, self.q_size) * self.scale_query_by
            k = k.reshape(-1, self.head_dim)
            k = self.qk_norm(k).reshape(-1, self.kv_size)
            q = q.to(v.dtype)
            k = k.to(v.dtype)

        if self.rotary_emb is not None:
            q, k = _apply_neox(self.rotary_emb, positions, q, k)

        return self.attn(q, k, v)

    def apply_output_gate(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_output_gate:
            # Gate reads the layer input hidden states (not the attn output).
            gate, _ = self.output_gate_proj(hidden_states)
            attn_output = torch.sigmoid(gate) * attn_output

        return attn_output


def patch_model(module):
    from vllm.transformers_utils.processors.muse_glimmer import MuseGlimmerProcessor

    module.MuseGlimmerProcessor = MuseGlimmerProcessor
    module.MuseGlimmerAttention = MuseGlimmerAttention
    module.MuseGlimmerRMSNorm = module.RMSNorm = MuseGlimmerRMSNorm
    module.GemmaRMSNorm = _SandwichNorm
    module._muse_glimmer_query_prescale = _muse_glimmer_query_prescale
    module._muse_glimmer_use_qk_norm = _muse_glimmer_use_qk_norm
    module._muse_glimmer_use_attn_output_gate = _muse_glimmer_use_attn_output_gate
    module._muse_glimmer_has_vision = lambda config: getattr(
        config, "has_vision", getattr(config, "vision_config", None) is not None
    )
    # Both architecture strings point at the same multimodal class in 0.34.
    module.MuseGlimmerForConditionalGeneration = module.MuseGlimmerForCausalLM
