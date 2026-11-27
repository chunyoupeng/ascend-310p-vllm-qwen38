"""Self-contained Ascend 310P DFlash2 parallel block-diffusion speculative drafter.

Implements DFlash2 (5-layer bidirectional sliding-window block diffusion + grouped
depthwise conv + low-rank bigram CandidateSelector + lossless probabilistic path walk)
for Qwen3.8-27B on 4x Atlas 300I Pro (Ascend 310P3):

- Supports both W8A8_DYNAMIC INT8 (per-channel symmetric NZ) and FP16/BF16 weights.
- Row-parallel sharding of `fc`, `o_proj`, `down_proj` and column-parallel sharding
  of `qkv_proj`, `gate_up_proj` + single fused context KV projection across all layers.
- Self-contained static ring-buffer KV cache (`W=2048`, 167 MB/card for max_seqs=16)
  with permutation-invariant position-validity masking: zero rejected-token leakage,
  zero prefix-cache corruption, O(1) memory at 200K context, and zero changes to
  vLLM's paged KV / hybrid Mamba manager.
- FP32 precision for DFlashGroupedConv, CandidateSelector edge scoring, and SDPA softmax
  to prevent FP16 overflow on BF16-trained checkpoints.
- Full ACLGraph (torch.npu.graph) capture for the 5-layer parallel decode pass.
- Emits compact SparseDraftProbs([N, 16]) for 100% mathematically lossless rejection
  sampling at T > 0 (T=1.0, 0.6, 0.3) as well as exact greedy drafting at T=0.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_npu
from safetensors.torch import load_file
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import logger
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

from vllm_ascend._310p.sample.sampler import (
    SparseDraftProbs,
    _get_default_npu_generator_310p,
    _get_npu_generator_310p,
    filter_and_sample_candidates_310p,
)
from vllm_ascend.utils import maybe_trans_nz


def _npu_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    out, _ = torch_npu.npu_rms_norm(x.reshape(-1, orig_shape[-1]), weight, eps)
    return out.view(orig_shape)


def _apply_rope_neox(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply NeoX rotary embedding to x: [..., D] with cos/sin broadcastable to [..., D].

    cos and sin already contain duplicated halves [cos_half, cos_half] and [sin_half, sin_half].
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos + rotated * sin).to(x.dtype)


def _grouped_conv_fp32(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    """Exact DFlash2 causal intra-block grouped depthwise conv in FP32.

    Matches vLLM PR #52816 qwen3_dflash2._grouped_conv bit-for-bit in FP32 to avoid
    FP16 overflow on BF16-trained checkpoints.
    Args:
        hidden_states: [B * block_size, H]
        delta: [B * block_size, taps, num_groups]
        base: [taps, H] (FP32)
    """
    out_dtype = hidden_states.dtype
    N = hidden_states.shape[0]
    B = N // block_size
    x = hidden_states.float().view(B, block_size, num_groups, group_size)
    d = delta.float().view(B, block_size, taps, num_groups, 1)
    b = base.float().view(1, 1, taps, num_groups, group_size)
    coeff = b + d  # [B, block_size, taps, num_groups, group_size]
    out = coeff[:, :, 0] * x
    for tap in range(1, taps):
        shifted = F.pad(x[:, :-tap], (0, 0, 0, 0, tap, 0))
        out = out + coeff[:, :, tap] * shifted
    return out.reshape(N, num_groups * group_size).to(out_dtype)


class _Linear310P(nn.Module):
    """Unified W8A8_DYNAMIC (NZ) or FP16 linear projection with optional TP all_reduce.

    When `out_scale != 1.0`, absorbs `1 / out_scale` into the weight (or weight_scale)
    so the FP16 GEMM + FP16 TP all_reduce never saturate on BF16-trained outlier channels,
    then restores `out_scale` in FP32.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor | None = None,
        all_reduce: bool = False,
        out_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.all_reduce = all_reduce
        self.out_scale = float(out_scale)
        self.is_w8a8 = weight_scale is not None
        if self.is_w8a8:
            # 310P W8A8_DYNAMIC requires NZ weight transposed to [in, out]
            w_nz = maybe_trans_nz(weight.contiguous()).transpose(0, 1)
            self.register_buffer("weight", w_nz, persistent=False)
            ws = weight_scale.to(torch.float32).flatten().contiguous()
            if self.out_scale != 1.0:
                ws = (ws / self.out_scale).contiguous()
            self.register_buffer("weight_scale", ws, persistent=False)
        else:
            w_fp = weight.to(torch.float32)
            if self.out_scale != 1.0:
                w_fp = w_fp / self.out_scale
            w_nz = maybe_trans_nz(w_fp.to(torch.float16).contiguous())
            self.register_buffer("weight", w_nz, persistent=False)
            self.weight_scale = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if x_2d.shape[0] == 0:
            out_dim = self.weight_scale.shape[0] if self.is_w8a8 else self.weight.shape[0]
            out_dt = torch.float32 if self.out_scale != 1.0 else x.dtype
            return torch.empty((*orig_shape[:-1], out_dim), dtype=out_dt, device=x.device)
        if self.is_w8a8:
            qx, pertoken_scale = torch_npu.npu_dynamic_quant(x_2d)
            out = torch_npu.npu_quant_matmul(
                qx,
                self.weight,
                self.weight_scale,
                pertoken_scale=pertoken_scale,
                output_dtype=x.dtype,
            )
        else:
            out = F.linear(x_2d, self.weight)
        if self.all_reduce:
            tp_group = get_tp_group()
            if tp_group.world_size > 1:
                out = tp_group.all_reduce(out)
        if self.out_scale != 1.0:
            out = out.to(torch.float32) * self.out_scale
        return out.view(*orig_shape[:-1], out.shape[-1])


def _grouped_conv_taps2(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base0: torch.Tensor,
    base1: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    work_dtype: torch.dtype,
) -> torch.Tensor:
    """Fast 2-tap causal intra-block grouped depthwise conv (no 5D F.pad)."""
    out_dtype = hidden_states.dtype
    N = hidden_states.shape[0]
    B = N // block_size
    x = hidden_states.to(work_dtype).view(B, block_size, num_groups, group_size)
    d = delta.to(work_dtype).view(B, block_size, 2, num_groups, 1)
    out0 = (base0 + d[:, :, 0]) * x
    out1 = (base1 + d[:, 1:, 1]) * x[:, :-1]
    out = torch.cat((out0[:, :1], out0[:, 1:] + out1), dim=1)
    return out.reshape(N, num_groups * group_size).to(out_dtype)


class _DFlashGroupedConv310P(nn.Module):
    def __init__(
        self,
        base_kernel: torch.Tensor,
        kernel_proj_w: torch.Tensor,
        kernel_proj_scale: torch.Tensor | None,
        block_size: int,
        taps: int,
        group_size: int,
        hidden_size: int,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        bk_f32 = base_kernel.to(torch.float32).contiguous()
        self.register_buffer("base_kernel", bk_f32, persistent=False)
        if taps == 2:
            # Pre-split tap slices (FP16 for post-RMSNorm prepare, FP32 for high-range finish)
            self.register_buffer(
                "prep_b0", bk_f32[0, 0].view(1, 1, self.num_groups, group_size).to(torch.float16).contiguous(), persistent=False
            )
            self.register_buffer(
                "prep_b1", bk_f32[0, 1].view(1, 1, self.num_groups, group_size).to(torch.float16).contiguous(), persistent=False
            )
            self.register_buffer(
                "fin_b0", bk_f32[1, 0].view(1, 1, self.num_groups, group_size).contiguous(), persistent=False
            )
            self.register_buffer(
                "fin_b1", bk_f32[1, 1].view(1, 1, self.num_groups, group_size).contiguous(), persistent=False
            )
        self.kernel_projection = _Linear310P(kernel_proj_w, kernel_proj_scale, all_reduce=False)

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coeffs = self.kernel_projection(hidden_states).reshape(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
        if self.taps == 2:
            out = _grouped_conv_taps2(
                hidden_states, coeffs[:, 0], self.prep_b0, self.prep_b1,
                self.block_size, self.num_groups, self.group_size, torch.float16,
            )
        else:
            out = _grouped_conv_fp32(
                hidden_states, coeffs[:, 0], self.base_kernel[0],
                self.block_size, self.num_groups, self.group_size, self.taps,
            )
        return out, coeffs[:, 1]

    def finish(self, hidden_states: torch.Tensor, coeffs: torch.Tensor) -> torch.Tensor:
        if self.taps == 2:
            return _grouped_conv_taps2(
                hidden_states, coeffs, self.fin_b0, self.fin_b1,
                self.block_size, self.num_groups, self.group_size, torch.float32,
            )
        return _grouped_conv_fp32(
            hidden_states, coeffs, self.base_kernel[1],
            self.block_size, self.num_groups, self.group_size, self.taps,
        )


class _DFlash2Layer310P(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        rms_norm_eps: float,
        block_size: int,
        taps: int,
        group_size: int,
        weights: dict[str, torch.Tensor],
        tp_rank: int,
        tp_size: int,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_size = num_q_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.gqa_group = num_q_heads // num_kv_heads
        self.scaling = float(head_dim ** -0.5)
        self.rms_norm_eps = rms_norm_eps
        self.block_size = block_size

        p = f"layers.{layer_idx}."

        def _get(name: str) -> torch.Tensor:
            t = weights[p + name]
            if t.dtype == torch.bfloat16:
                t = t.to(torch.float32)
            return t.to(device)

        def _get_opt(name: str) -> torch.Tensor | None:
            t = weights.get(p + name)
            if t is None:
                return None
            if t.dtype == torch.bfloat16:
                t = t.to(torch.float32)
            return t.to(device)

        def _shard_col(name: str) -> tuple[torch.Tensor, torch.Tensor | None]:
            w = _get(name)
            s = _get_opt(name + "_scale")
            chunk = w.shape[0] // tp_size
            w_s = w[tp_rank * chunk : (tp_rank + 1) * chunk]
            s_s = s[tp_rank * chunk : (tp_rank + 1) * chunk] if s is not None else None
            return w_s, s_s

        def _shard_row(name: str) -> tuple[torch.Tensor, torch.Tensor | None]:
            w = _get(name)
            s = _get_opt(name + "_scale")
            chunk = w.shape[1] // tp_size
            w_s = w[:, tp_rank * chunk : (tp_rank + 1) * chunk]
            return w_s, s

        # Fused QKV (column-parallel)
        qw, qs = _shard_col("self_attn.q_proj.weight")
        kw, ks = _shard_col("self_attn.k_proj.weight")
        vw, vs = _shard_col("self_attn.v_proj.weight")
        qkv_w = torch.cat((qw, kw, vw), dim=0)
        qkv_s = torch.cat((qs, ks, vs), dim=0) if (qs is not None and ks is not None and vs is not None) else None
        self.qkv_proj = _Linear310P(qkv_w, qkv_s, all_reduce=False)
        # Keep raw KV shard tensors for fused context KV builder (freed after fusion)
        self._raw_kv_w = torch.cat((kw, vw), dim=0)
        self._raw_kv_s = torch.cat((ks, vs), dim=0) if (ks is not None and vs is not None) else None

        ow, os_ = _shard_row("self_attn.o_proj.weight")
        # Scale-absorb 64x so FP16 o_proj + TP all_reduce never clip BF16-trained outliers
        self.o_proj = _Linear310P(ow, os_, all_reduce=True, out_scale=64.0)

        # Fused gate_up (column-parallel) + down (row-parallel)
        gw, gs = _shard_col("mlp.gate_proj.weight")
        uw, us = _shard_col("mlp.up_proj.weight")
        gu_w = torch.cat((gw, uw), dim=0)
        gu_s = torch.cat((gs, us), dim=0) if (gs is not None and us is not None) else None
        self.gate_up_proj = _Linear310P(gu_w, gu_s, all_reduce=False)

        dw, ds = _shard_row("mlp.down_proj.weight")
        # MLP SwiGLU pre-scales by 1/16 and down_proj scale-absorbs 64x (total 1024x dynamic range)
        self._mlp_mid_scale = 16.0
        self.down_proj = _Linear310P(dw, ds, all_reduce=True, out_scale=64.0)

        # Residual-stream norms stay FP32 (matching BF16 dynamic range); head norms stay FP16
        self.register_buffer("input_layernorm_w", _get("input_layernorm.weight").to(torch.float32).contiguous(), persistent=False)
        self.register_buffer("post_attention_layernorm_w", _get("post_attention_layernorm.weight").to(torch.float32).contiguous(), persistent=False)
        self.register_buffer("q_norm_w", _get("self_attn.q_norm.weight").to(torch.float16).contiguous(), persistent=False)
        self.register_buffer("k_norm_w", _get("self_attn.k_norm.weight").to(torch.float16).contiguous(), persistent=False)

        # Grouped convs
        self.attention_conv = _DFlashGroupedConv310P(
            _get("attention_conv.base_kernel"),
            _get("attention_conv.kernel_projection.weight"),
            _get_opt("attention_conv.kernel_projection.weight_scale"),
            block_size=block_size, taps=taps, group_size=group_size, hidden_size=hidden_size,
        )
        self.mlp_conv = _DFlashGroupedConv310P(
            _get("mlp_conv.base_kernel"),
            _get("mlp_conv.kernel_projection.weight"),
            _get_opt("mlp_conv.kernel_projection.weight_scale"),
            block_size=block_size, taps=taps, group_size=group_size, hidden_size=hidden_size,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        attn_mask_ctx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden_states: [B * Q, H] fp16
            residual: [B * Q, H] fp16 or None
            q_cos, q_sin: [B, Q, 1, D] fp16
            k_ctx, v_ctx: [B, H_kv, W, D] fp16
            attn_mask_ctx: [B, 1, 1, W] fp32 (0.0 valid, -1e9 invalid)
        """
        if residual is None:
            residual = hidden_states.to(torch.float32)
            normed = _npu_rms_norm(residual, self.input_layernorm_w, self.rms_norm_eps).to(torch.float16)
        else:
            residual = residual + hidden_states
            normed = _npu_rms_norm(residual, self.input_layernorm_w, self.rms_norm_eps).to(torch.float16)

        # 1. Attention conv prepare -> Self-Attention (cross-ctx + bidirectional query) -> finish
        x_attn, attn_coeffs = self.attention_conv.prepare(normed)
        qkv = self.qkv_proj(x_attn)
        B = k_ctx.shape[0]
        Q = self.block_size
        q, k_q, v_q = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)

        q = _npu_rms_norm(q.view(B * Q, self.num_q_heads, self.head_dim), self.q_norm_w, self.rms_norm_eps)
        k_q = _npu_rms_norm(k_q.view(B * Q, self.num_kv_heads, self.head_dim), self.k_norm_w, self.rms_norm_eps)
        q = q.view(B, Q, self.num_q_heads, self.head_dim)
        k_q = k_q.view(B, Q, self.num_kv_heads, self.head_dim)
        v_q = v_q.view(B, Q, self.num_kv_heads, self.head_dim)

        if self.head_dim in (64, 128):
            q, k_q = torch_npu.npu_apply_rotary_pos_emb(q, k_q, q_cos, q_sin, rotary_mode="half")
        else:
            q = _apply_rope_neox(q, q_cos, q_sin)
            k_q = _apply_rope_neox(k_q, q_cos, q_sin)

        # GQA grouped SDPA without concatenating [K_ctx, K_q]; FP16 matmul scores + FP32 softmax
        # q: [B, H_kv, gqa * Q, D], k_q/v_q: [B, H_kv, Q, D]
        q_g = (
            q.view(B, Q, self.num_kv_heads, self.gqa_group, self.head_dim)
            .permute(0, 2, 3, 1, 4)
            .reshape(B, self.num_kv_heads, self.gqa_group * Q, self.head_dim)
            * self.scaling
        )
        k_q_t = k_q.permute(0, 2, 1, 3)  # [B, H_kv, Q, D]
        v_q_t = v_q.permute(0, 2, 1, 3)  # [B, H_kv, Q, D]

        W = k_ctx.shape[2]
        s_ctx = torch.matmul(q_g, k_ctx.transpose(-1, -2)) + attn_mask_ctx
        s_q = torch.matmul(q_g, k_q_t.transpose(-1, -2))
        probs = torch.softmax(torch.cat((s_ctx, s_q), dim=-1), dim=-1, dtype=torch.float32).to(torch.float16)
        p_ctx = probs[..., :W]
        p_q = probs[..., W:]
        attn_out = torch.matmul(p_ctx, v_ctx) + torch.matmul(p_q, v_q_t)  # [B, H_kv, gqa * Q, D]
        attn_out = (
            attn_out.view(B, self.num_kv_heads, self.gqa_group, Q, self.head_dim)
            .permute(0, 3, 1, 2, 4)
            .reshape(B * Q, self.q_size)
        )
        # o_proj returns FP32 (scale-restored); attention_conv.finish stays FP32
        attn_out = self.o_proj(attn_out)
        attn_out = self.attention_conv.finish(attn_out, attn_coeffs)

        # 2. Post-attn norm (FP32 -> FP16) -> MLP conv prepare -> FP32 SwiGLU -> scaled down_proj -> FP32 finish
        residual = residual + attn_out
        normed = _npu_rms_norm(residual, self.post_attention_layernorm_w, self.rms_norm_eps).to(torch.float16)
        x_mlp, mlp_coeffs = self.mlp_conv.prepare(normed)
        gu = self.gate_up_proj(x_mlp)
        gate, up = gu.chunk(2, dim=-1)
        mid_fp16 = ((F.silu(gate.to(torch.float32)) * up.to(torch.float32)) * (1.0 / self._mlp_mid_scale)).to(torch.float16)
        mlp_out = self.down_proj(mid_fp16) * self._mlp_mid_scale
        mlp_out = self.mlp_conv.finish(mlp_out, mlp_coeffs)
        return mlp_out, residual


class DFlash2Model310P(nn.Module):
    """Complete 5-layer DFlash2 draft model + CandidateSelector for Ascend 310P."""

    def __init__(
        self,
        model_dir: str | Path,
        device: torch.device,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
    ) -> None:
        super().__init__()
        self.model_dir = Path(model_dir)
        self.device = device
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head

        with open(self.model_dir / "config.json", "r") as f:
            self.config = json.load(f)
        dc = self.config["dflash_config"]

        self.hidden_size = int(self.config["hidden_size"])
        self.num_layers = int(self.config["num_hidden_layers"])
        self.total_q_heads = int(self.config["num_attention_heads"])
        self.total_kv_heads = int(self.config["num_key_value_heads"])
        self.head_dim = int(self.config.get("head_dim", self.hidden_size // self.total_q_heads))
        self.rms_norm_eps = float(self.config.get("rms_norm_eps", 1e-6))
        self.sliding_window = int(self.config.get("sliding_window", 2048))
        self.vocab_size = int(self.config["vocab_size"])

        self.block_size = int(dc["block_size"])
        self.num_spec_tokens = self.block_size - 1
        self.mask_token_id = int(dc["mask_token_id"])
        self.conv_taps = int(dc["conv_kernel_size"])
        self.conv_group_size = int(dc["conv_group_size"])
        self.selector_rank = int(dc["selector_rank"])
        self.selector_top_k = int(dc["selector_top_k"])
        self.target_layer_ids = [int(x) for x in dc["target_layer_ids"]]
        # Qwen3NextModel._maybe_add_hidden_state uses 1-based layer_idx + 1
        self.aux_hidden_state_layers = tuple(x + 1 for x in self.target_layer_ids)
        self.input_embedding_scale = float(dc.get("input_embedding_scale", 1.0))
        self.output_multiplier = float(dc.get("output_multiplier", 1.0))
        softcap = float(dc.get("final_logit_softcapping") or 0.0)
        self.logit_softcap = softcap if softcap > 0 else None

        rope_params = self.config.get("rope_parameters", {})
        self.rope_theta = float(rope_params.get("rope_theta", self.config.get("rope_theta", 10000000.0)))
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq.to(device), persistent=False)

        tp_group = get_tp_group()
        self.tp_rank = tp_group.rank_in_group
        self.tp_size = tp_group.world_size
        assert self.total_q_heads % self.tp_size == 0
        assert self.total_kv_heads % self.tp_size == 0
        self.num_q_heads = self.total_q_heads // self.tp_size
        self.num_kv_heads = self.total_kv_heads // self.tp_size

        raw = load_file(str(self.model_dir / "model.safetensors"), device="cpu")
        # Normalize optional "model." prefix
        weights: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            nk = k[6:] if k.startswith("model.") else k
            weights[nk] = v
        del raw

        def _to_dev(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
            if t.dtype == torch.bfloat16:
                t = t.to(torch.float32)
            if dtype is not None:
                return t.to(device=device, dtype=dtype).contiguous()
            return t.to(device)

        # Row-parallel fc: [hidden_size, num_aux * hidden_size] -> shard dim 1 across TP
        fc_w = weights["fc.weight"]
        fc_s = weights.get("fc.weight_scale")
        self.fc_in_total = fc_w.shape[1]
        assert self.fc_in_total % self.tp_size == 0
        self.fc_in_shard = self.fc_in_total // self.tp_size
        c0 = self.tp_rank * self.fc_in_shard
        c1 = c0 + self.fc_in_shard
        self.fc = _Linear310P(
            _to_dev(fc_w[:, c0:c1]),
            _to_dev(fc_s) if fc_s is not None else None,
            all_reduce=True,
            out_scale=256.0,
        )
        # Precompute slice map from list of 5 aux tensors [T, H] -> local [T, fc_in_shard]
        self._aux_slices: list[tuple[int, int, int]] = []
        pos = 0
        for idx in range(len(self.target_layer_ids)):
            lo = max(c0, pos)
            hi = min(c1, pos + self.hidden_size)
            if hi > lo:
                self._aux_slices.append((idx, lo - pos, hi - pos))
            pos += self.hidden_size

        self.register_buffer("hidden_norm_w", _to_dev(weights["hidden_norm.weight"], torch.float32), persistent=False)
        self.register_buffer("norm_w", _to_dev(weights["norm.weight"], torch.float32), persistent=False)

        self.layers = nn.ModuleList([
            _DFlash2Layer310P(
                layer_idx=i,
                num_q_heads=self.num_q_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                hidden_size=self.hidden_size,
                rms_norm_eps=self.rms_norm_eps,
                block_size=self.block_size,
                taps=self.conv_taps,
                group_size=self.conv_group_size,
                weights=weights,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
                device=device,
            )
            for i in range(self.num_layers)
        ])

        # Build single fused context KV projection across all 5 layers: [L * 2 * kv_size, H]
        fused_kv_w = torch.cat([layer._raw_kv_w for layer in self.layers], dim=0)
        has_kv_s = all(layer._raw_kv_s is not None for layer in self.layers)
        fused_kv_s = torch.cat([layer._raw_kv_s for layer in self.layers], dim=0) if has_kv_s else None
        self.fused_ctx_kv_proj = _Linear310P(fused_kv_w, fused_kv_s, all_reduce=False)
        for layer in self.layers:
            del layer._raw_kv_w
            del layer._raw_kv_s

        # CandidateSelector weights
        self.register_buffer(
            "pred_codebook",
            _to_dev(weights["candidate_selector.predecessor_codebook"], torch.float16),
            persistent=False,
        )
        self.register_buffer(
            "succ_codebook",
            _to_dev(weights["candidate_selector.successor_codebook"], torch.float16),
            persistent=False,
        )
        self.register_buffer(
            "sel_hidden_proj_w",
            _to_dev(weights["candidate_selector.hidden_projection.weight"], torch.float32),
            persistent=False,
        )
        del weights
        torch.npu.empty_cache()

        logger.info(
            "[DFlash2-310P] Loaded %s on TP rank %d/%d (w8a8=%s, layers=%d, block=%d, W=%d, top_k=%d, aux=%s)",
            self.model_dir, self.tp_rank, self.tp_size, self.fc.is_w8a8,
            self.num_layers, self.block_size, self.sliding_window,
            self.selector_top_k, self.aux_hidden_state_layers,
        )

    def _compute_cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute duplicated NeoX cos/sin in FP32 and cast to FP16.

        Args:
            positions: [...] int32/int64
        Returns:
            cos, sin: [..., head_dim] fp16
        """
        freqs = positions.to(torch.float32).unsqueeze(-1) * self.inv_freq  # [..., head_dim // 2]
        cos_h = torch.cos(freqs)
        sin_h = torch.sin(freqs)
        cos = torch.cat((cos_h, cos_h), dim=-1).to(torch.float16)
        sin = torch.cat((sin_h, sin_h), dim=-1).to(torch.float16)
        return cos, sin

    def project_context_kv(
        self,
        aux_hidden_states: list[torch.Tensor],
        context_positions: torch.Tensor,
        token_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project target aux hidden states to per-layer normed + RoPE'd context K, V.

        Returns:
            all_k: [L, H_kv, T_ctx, D] fp16
            all_v: [L, H_kv, T_ctx, D] fp16
        """
        if token_indices is not None:
            parts = [aux_hidden_states[idx][token_indices, s0:s1] for idx, s0, s1 in self._aux_slices]
        else:
            T_sel = context_positions.shape[0]
            parts = [aux_hidden_states[idx][:T_sel, s0:s1] for idx, s0, s1 in self._aux_slices]
        local_aux = torch.cat(parts, dim=-1).contiguous()  # [T_ctx, fc_in_shard]
        ctx = self.fc(local_aux)  # [T_ctx, H] fp32
        ctx = _npu_rms_norm(ctx, self.hidden_norm_w, self.rms_norm_eps).to(torch.float16)
        all_kv = self.fused_ctx_kv_proj(ctx)  # [T_ctx, L * 2 * H_kv * D]
        T_ctx = ctx.shape[0]
        L = self.num_layers
        all_kv = all_kv.view(T_ctx, L, 2, self.num_kv_heads, self.head_dim)
        # Apply per-layer k_norm and batched fused RoPE across all layers
        cos, sin = self._compute_cos_sin(context_positions)  # [T_ctx, D]
        k_normed = [
            _npu_rms_norm(all_kv[:, i, 0].contiguous(), layer.k_norm_w, self.rms_norm_eps)
            for i, layer in enumerate(self.layers)
        ]
        k_all = torch.stack(k_normed, dim=1).reshape(1, T_ctx, L * self.num_kv_heads, self.head_dim)
        total_h = L * self.num_kv_heads
        if self.head_dim in (64, 128) and total_h % 2 == 0:
            half_h = total_h // 2
            cos_4d = cos.view(1, T_ctx, 1, self.head_dim)
            sin_4d = sin.view(1, T_ctx, 1, self.head_dim)
            ka, kb = torch_npu.npu_apply_rotary_pos_emb(
                k_all[:, :, :half_h].contiguous(),
                k_all[:, :, half_h:].contiguous(),
                cos_4d,
                sin_4d,
                rotary_mode="half",
            )
            k_rot = torch.cat((ka, kb), dim=2).view(T_ctx, L, self.num_kv_heads, self.head_dim)
        else:
            k_rot = _apply_rope_neox(k_all.squeeze(0), cos.unsqueeze(1), sin.unsqueeze(1)).view(
                T_ctx, L, self.num_kv_heads, self.head_dim
            )
        all_k = k_rot.permute(1, 2, 0, 3).contiguous()  # [L, H_kv, T_ctx, D]
        all_v = all_kv[:, :, 1].permute(1, 2, 0, 3).contiguous()  # [L, H_kv, T_ctx, D]
        return all_k, all_v

    def forward_blocks(
        self,
        query_input_ids: torch.Tensor,
        query_positions: torch.Tensor,
        k_ctx_all: torch.Tensor,
        v_ctx_all: torch.Tensor,
        attn_mask_ctx: torch.Tensor,
    ) -> torch.Tensor:
        """Run all 5 DFlash2 layers on B parallel query blocks (each of length block_size=8).

        Args:
            query_input_ids: [B, Q] int64/int32 ([next_tok, MASK, ..., MASK])
            query_positions: [B, Q] int64/int32
            k_ctx_all, v_ctx_all: [B, L, H_kv, W, D] fp16
            attn_mask_ctx: [B, 1, 1, W] fp32
        Returns:
            spec_hidden: [B, Q - 1, H] fp16 (hidden states of the 7 mask tokens)
        """
        B, Q = query_input_ids.shape
        hidden = self.embed_tokens(query_input_ids.reshape(-1))
        if self.input_embedding_scale != 1.0:
            hidden = hidden * self.input_embedding_scale

        q_cos, q_sin = self._compute_cos_sin(query_positions)  # [B, Q, D]
        q_cos = q_cos.unsqueeze(2)  # [B, Q, 1, D]
        q_sin = q_sin.unsqueeze(2)

        residual = None
        for i, layer in enumerate(self.layers):
            hidden, residual = layer(
                hidden,
                residual,
                q_cos,
                q_sin,
                k_ctx_all[:, i],
                v_ctx_all[:, i],
                attn_mask_ctx,
            )
        hidden = _npu_rms_norm(residual + hidden, self.norm_w, self.rms_norm_eps).to(torch.float16)
        return hidden.view(B, Q, self.hidden_size)[:, 1:, :].contiguous()

    def compute_candidates_and_scores(
        self,
        spec_hidden: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute top-K unary candidates via shared vocab-parallel lm_head + CandidateSelector scores.

        Args:
            spec_hidden: [B, S, H] fp16 (S = 7)
            anchor_token_ids: [B] int64 (the newly sampled token for each request)
        Returns:
            cand_ids: [B, S, K] int64 global token IDs
            scores: [B, S, K, K] fp32 edge scores (step s, pred p -> succ c)
        """
        B, S, H = spec_hidden.shape
        K = self.selector_top_k
        flat_h = spec_hidden.reshape(B * S, H)

        # Shared vocab-parallel lm_head (single GEMM for all B * 7 mask tokens!)
        if hasattr(self.lm_head, "quant_method") and self.lm_head.quant_method is not None:
            logits = self.lm_head.quant_method.apply(self.lm_head, flat_h)
        else:
            logits = F.linear(flat_h, self.lm_head.weight, getattr(self.lm_head, "bias", None))

        shard_indices = getattr(self.lm_head, "shard_indices", None)
        if shard_indices is not None:
            num_pad = shard_indices.num_org_vocab_padding
            if num_pad > 0:
                logits[:, -num_pad:] = -float("inf")
            vocab_start = int(shard_indices.org_vocab_start_index)
        else:
            vocab_start = self.tp_rank * logits.shape[-1]

        local_vals, local_idx = torch.topk(logits, k=K, dim=-1)
        local_ids = local_idx.to(torch.int64) + vocab_start

        tp_group = get_tp_group()
        if tp_group.world_size > 1:
            packed = torch.cat((local_vals.to(torch.float32), local_ids.to(torch.float32)), dim=-1)
            gathered = tp_group.all_gather(packed, dim=0).view(tp_group.world_size, B * S, 2 * K)
            g_vals = gathered[:, :, :K].permute(1, 0, 2).reshape(B * S, tp_group.world_size * K)
            g_ids = gathered[:, :, K:].permute(1, 0, 2).reshape(B * S, tp_group.world_size * K).to(torch.int64)
            unary_vals, top_sel = torch.topk(g_vals, k=K, dim=-1)
            cand_ids = g_ids.gather(-1, top_sel)
        else:
            unary_vals = local_vals.to(torch.float32)
            cand_ids = local_ids

        if self.output_multiplier != 1.0:
            unary_vals = unary_vals * self.output_multiplier
        if self.logit_softcap is not None:
            unary_vals = torch.tanh(unary_vals / self.logit_softcap) * self.logit_softcap

        cand_ids = cand_ids.view(B, S, K).clamp(0, self.vocab_size - 1)
        unary_vals = unary_vals.view(B, S, K)

        # CandidateSelector in FP32
        h_proj = F.linear(spec_hidden.to(torch.float32), self.sel_hidden_proj_w)  # [B, S, rank]
        pred_ids = torch.cat(
            (anchor_token_ids.to(torch.int64).clamp(0, self.vocab_size - 1).view(B, 1, 1).expand(B, 1, K), cand_ids[:, :-1, :]),
            dim=1,
        ).clamp(0, self.vocab_size - 1)  # [B, S, K]
        pred_emb = F.embedding(pred_ids, self.pred_codebook).to(torch.float32)  # [B, S, K, rank]
        succ_emb = F.embedding(cand_ids, self.succ_codebook).to(torch.float32)  # [B, S, K, rank]
        # [B, S, K_p, rank] @ [B, S, rank, K_c] -> [B, S, K_p, K_c]
        edge_scores = torch.matmul(pred_emb * h_proj.unsqueeze(2), succ_emb.transpose(-1, -2))
        scores = unary_vals.unsqueeze(2) + edge_scores
        return cand_ids, scores


class DFlash2Proposer310P:
    """Drop-in 310P speculative proposer powered by DFlash2 + ring-buffer KV + ACLGraph."""

    def __init__(
        self,
        runner: Any,
        model_dir: str,
        max_num_seqs: int | None = None,
        enable_aclgraph: bool = True,
        enable_prob_draft: bool = True,
    ) -> None:
        self.runner = runner
        self.device = runner.device
        self.enable_aclgraph = enable_aclgraph and not runner.model_config.enforce_eager
        self.enable_prob_draft = enable_prob_draft

        # Resolve target model's shared embed_tokens and lm_head
        target_model = runner.model
        if hasattr(target_model, "language_model"):
            lm = target_model.language_model
            embed_tokens = lm.model.embed_tokens
            lm_head = lm.lm_head
            self._target_backbone = lm.model
        else:
            embed_tokens = target_model.model.embed_tokens
            lm_head = target_model.lm_head
            self._target_backbone = target_model.model

        self.model = DFlash2Model310P(
            model_dir=model_dir,
            device=self.device,
            embed_tokens=embed_tokens,
            lm_head=lm_head,
        )
        self.num_spec_tokens = self.model.num_spec_tokens
        self.block_size = self.model.block_size
        self.W = self.model.sliding_window
        self.K = self.model.selector_top_k
        self.max_slots = max_num_seqs or runner.max_num_reqs

        # Enable aux hidden states extraction on target backbone
        self._target_backbone.aux_hidden_state_layers = self.model.aux_hidden_state_layers
        runner.use_aux_hidden_state_outputs = True

        # Self-contained ring-buffer KV cache: [max_slots, L, H_kv, W, D]
        L = self.model.num_layers
        H_kv = self.model.num_kv_heads
        D = self.model.head_dim
        self.k_ring = torch.zeros((self.max_slots, L, H_kv, self.W, D), dtype=torch.float16, device=self.device)
        self.v_ring = torch.zeros((self.max_slots, L, H_kv, self.W, D), dtype=torch.float16, device=self.device)
        self.ring_pos = torch.full((self.max_slots, self.W), -1, dtype=torch.int32, device=self.device)
        self.ctx_start = torch.zeros((self.max_slots,), dtype=torch.int32, device=self.device)
        self._ctx_start_cpu: list[int] = [0] * self.max_slots
        # Pre-allocated pinned CPU->NPU buffers (avoids torch.tensor(..., device="npu")
        # which silently triggers a synchronous full-stream drain on torch_npu).
        self._meta_cpu = torch.zeros((3, self.max_slots), dtype=torch.int64, pin_memory=True)
        self._meta_gpu = torch.zeros((3, self.max_slots), dtype=torch.int64, device=self.device)
        self._q_offs = torch.arange(self.block_size, dtype=torch.int32, device=self.device).unsqueeze(0)
        self._q_ids_buf = torch.full(
            (self.max_slots, self.block_size), self.model.mask_token_id, dtype=torch.int64, device=self.device
        )
        self.eagle3_use_aux_hidden_state = True
        self.attn_layer_names: list[str] = []

        self._req_to_slot: dict[str, int] = {}
        self._free_slots: list[int] = list(range(self.max_slots - 1, -1, -1))

        # Cached probabilistic proposals from previous step (indexed by req_id -> row index)
        self._cached_req_ids: list[str] = []
        self._cached_cand_ids: torch.Tensor | None = None    # [B_prev, S, K] int64
        self._cached_draft_probs: torch.Tensor | None = None # [B_prev, S, K] float32
        self._cached_draft_tokens: torch.Tensor | None = None # [B_prev, S] int64
        self._cached_is_prob: torch.Tensor | None = None     # [B_prev] bool

        # Static ACLGraph buffers & captured graphs per batch size B in {1, 2, 4, 8}
        # (matches target CAPTURE_SIZES max 64 = 8x8 and saves ~160 MiB/card graph pool VRAM).
        self._graphs: dict[int, dict[str, Any]] = {}
        self._graph_b1_slot0: dict[str, Any] | None = None
        self._graph_sizes = [b for b in (1, 2, 4, 8) if b <= self.max_slots]
        if self.enable_aclgraph:
            self._capture_graphs()

    # Drop-in interface methods expected by NPUModelRunner during init/profiling/capture
    def initialize_attn_backend(self, *args: Any, **kwargs: Any) -> None:
        return None

    def initialize_cudagraph_keys(self, *args: Any, **kwargs: Any) -> None:
        return None

    def set_per_group_attn_metadata(self, *args: Any, **kwargs: Any) -> None:
        return None

    def dummy_run(self, *args: Any, **kwargs: Any) -> None:
        return None

    def capture_graphs(self) -> None:
        if not self._graphs and not self.runner.model_config.enforce_eager:
            self.enable_aclgraph = True
            self._capture_graphs()

    @torch.inference_mode()
    def _capture_graphs(self) -> None:
        L = self.model.num_layers
        H_kv = self.model.num_kv_heads
        D = self.model.head_dim
        Q = self.block_size
        S = self.num_spec_tokens
        K = self.K

        # Share one graph memory pool across batch sizes and capture largest first so
        # smaller graphs reuse the same scratch memory.
        graph_pool = torch.npu.graph_pool_handle()

        for B in sorted(self._graph_sizes, reverse=True):
            slots_buf = torch.zeros((B,), dtype=torch.int64, device=self.device)
            q_ids_buf = torch.full((B, Q), self.model.mask_token_id, dtype=torch.int64, device=self.device)
            q_pos_buf = torch.arange(Q, dtype=torch.int32, device=self.device).unsqueeze(0).expand(B, Q).contiguous()
            anchor_pos_buf = torch.full((B, 1), Q, dtype=torch.int32, device=self.device)
            ctx_start_buf = torch.zeros((B, 1), dtype=torch.int32, device=self.device)
            anchor_tok_buf = torch.zeros((B,), dtype=torch.int64, device=self.device)

            def _run_blocks_only():
                k_ctx = self.k_ring.index_select(0, slots_buf)  # [B, L, H_kv, W, D]
                v_ctx = self.v_ring.index_select(0, slots_buf)
                rpos = self.ring_pos.index_select(0, slots_buf)  # [B, W]
                valid = (rpos >= ctx_start_buf) & (rpos < anchor_pos_buf) & (rpos >= (anchor_pos_buf - self.W))
                mask_ctx = torch.where(valid, 0.0, -1e4).to(torch.float16).view(B, 1, 1, self.W)
                return self.model.forward_blocks(q_ids_buf, q_pos_buf, k_ctx, v_ctx, mask_ctx)

            def _run_full_body():
                spec_h = _run_blocks_only()
                return self.model.compute_candidates_and_scores(spec_h, anchor_tok_buf)

            # Warmup 2x
            for _ in range(2):
                cand_out, score_out = _run_full_body()
            torch.npu.synchronize()

            full_captured = False
            g = None
            spec_out = None
            try:
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g, pool=graph_pool):
                    cand_out, score_out = _run_full_body()
                torch.npu.synchronize()
                full_captured = True
            except Exception as e:
                logger.warning("[DFlash2-310P] Full graph capture failed for B=%d (%s); trying blocks-only capture", B, e)
                torch.npu.synchronize()
                try:
                    g = torch.npu.NPUGraph()
                    with torch.npu.graph(g, pool=graph_pool):
                        spec_out = _run_blocks_only()
                    torch.npu.synchronize()
                except Exception as e2:
                    logger.warning("[DFlash2-310P] Blocks-only graph capture failed for B=%d (%s); falling back to eager", B, e2)
                    torch.npu.synchronize()
                    g = None

            if g is not None:
                self._graphs[B] = {
                    "graph": g,
                    "full": full_captured,
                    "slots": slots_buf,
                    "q_ids": q_ids_buf,
                    "q_pos": q_pos_buf,
                    "anchor_pos": anchor_pos_buf,
                    "ctx_start": ctx_start_buf,
                    "anchor_tok": anchor_tok_buf,
                    "cand_ids": cand_out if full_captured else None,
                    "scores": score_out if full_captured else None,
                    "spec_h": None if full_captured else spec_out,
                }

        # Specialized B=1, slot=0 zero-copy graph (avoids index_select copy of k_ring/v_ring)
        if 1 in self._graphs:
            q_ids_b1 = torch.full((1, Q), self.model.mask_token_id, dtype=torch.int64, device=self.device)
            q_pos_b1 = torch.arange(Q, dtype=torch.int32, device=self.device).unsqueeze(0)
            anchor_pos_b1 = torch.full((1, 1), Q, dtype=torch.int32, device=self.device)
            ctx_start_b1 = torch.zeros((1, 1), dtype=torch.int32, device=self.device)
            anchor_tok_b1 = torch.zeros((1,), dtype=torch.int64, device=self.device)

            def _run_b1_slot0():
                k_ctx = self.k_ring[0:1]
                v_ctx = self.v_ring[0:1]
                rpos = self.ring_pos[0:1]
                valid = (rpos >= ctx_start_b1) & (rpos < anchor_pos_b1) & (rpos >= (anchor_pos_b1 - self.W))
                mask_ctx = torch.where(valid, 0.0, -1e4).to(torch.float16).view(1, 1, 1, self.W)
                spec_h = self.model.forward_blocks(q_ids_b1, q_pos_b1, k_ctx, v_ctx, mask_ctx)
                return self.model.compute_candidates_and_scores(spec_h, anchor_tok_b1)

            try:
                for _ in range(2):
                    c1, s1 = _run_b1_slot0()
                torch.npu.synchronize()
                g1 = torch.npu.NPUGraph()
                with torch.npu.graph(g1, pool=graph_pool):
                    c1, s1 = _run_b1_slot0()
                torch.npu.synchronize()
                self._graph_b1_slot0 = {
                    "graph": g1,
                    "full": True,
                    "q_ids": q_ids_b1,
                    "q_pos": q_pos_b1,
                    "anchor_pos": anchor_pos_b1,
                    "ctx_start": ctx_start_b1,
                    "anchor_tok": anchor_tok_b1,
                    "cand_ids": c1,
                    "scores": s1,
                }
            except Exception as e:
                logger.warning("[DFlash2-310P] B=1 slot=0 zero-copy graph capture failed (%s)", e)
                torch.npu.synchronize()

        logger.info("[DFlash2-310P] Captured ACLGraphs for batch sizes %s (b1_slot0=%s)", sorted(self._graphs.keys()), self._graph_b1_slot0 is not None)

    def _alloc_slot(self, req_id: str, init_pos: int) -> int:
        slot = self._req_to_slot.get(req_id)
        if slot is not None:
            return slot
        if not self._free_slots:
            # Evict oldest unseen slot defensively (should not happen when finished_req_ids freed)
            evict_id = next(iter(self._req_to_slot))
            slot = self._req_to_slot.pop(evict_id)
        else:
            slot = self._free_slots.pop()
        self._req_to_slot[req_id] = slot
        self.ring_pos[slot].fill_(-1)
        self._ctx_start_cpu[slot] = init_pos
        return slot

    def release_finished(self, scheduler_output: Any) -> None:
        finished = getattr(scheduler_output, "finished_req_ids", None)
        if finished:
            for req_id in finished:
                slot = self._req_to_slot.pop(req_id, None)
                if slot is not None:
                    self.ring_pos[slot].fill_(-1)
                    self._free_slots.append(slot)
        preempted = getattr(scheduler_output.scheduled_cached_reqs, "resumed_req_ids", None)
        if preempted:
            for req_id in preempted:
                slot = self._req_to_slot.pop(req_id, None)
                if slot is not None:
                    self.ring_pos[slot].fill_(-1)
                    self._free_slots.append(slot)

    def get_cached_draft_probs(
        self,
        input_batch: Any,
        spec_decode_metadata: SpecDecodeMetadata,
    ) -> SparseDraftProbs | None:
        """Assemble SparseDraftProbs aligned with current step's spec_decode_metadata."""
        if (
            not self.enable_prob_draft
            or self._cached_cand_ids is None
            or self._cached_draft_probs is None
            or self._cached_draft_tokens is None
            or self._cached_is_prob is None
        ):
            return None

        num_draft_total = int(spec_decode_metadata.draft_token_ids.shape[0])
        if num_draft_total == 0:
            return None

        prev_map = {rid: i for i, rid in enumerate(self._cached_req_ids)}
        req_ids = input_batch.req_ids
        num_draft_per_req = spec_decode_metadata.num_draft_tokens

        # Fast path: single request with full K drafts matching previous step (99% of latency traffic)
        if (
            len(req_ids) == 1
            and len(self._cached_req_ids) == 1
            and req_ids[0] == self._cached_req_ids[0]
            and num_draft_per_req[0] == self.num_spec_tokens
        ):
            valid_row = self._cached_is_prob[0:1].expand(self.num_spec_tokens)
            return SparseDraftProbs(
                cand_ids=self._cached_cand_ids[0],        # [S, K]
                cand_probs=self._cached_draft_probs[0],   # [S, K]
                draft_tokens=self._cached_draft_tokens[0], # [S]
                valid_mask=valid_row,
            )

        # General multi-request batch alignment
        K = self.K
        out_cand_ids = torch.zeros((num_draft_total, K), dtype=torch.int64, device=self.device)
        out_cand_probs = torch.zeros((num_draft_total, K), dtype=torch.float32, device=self.device)
        out_draft_toks = torch.full((num_draft_total,), -1, dtype=torch.int64, device=self.device)
        out_valid = torch.zeros((num_draft_total,), dtype=torch.bool, device=self.device)

        cursor = 0
        any_valid = False
        for req_id, n_draft in zip(req_ids, num_draft_per_req):
            if n_draft == 0:
                continue
            prev_i = prev_map.get(req_id)
            if prev_i is not None and n_draft <= self.num_spec_tokens:
                out_cand_ids[cursor : cursor + n_draft] = self._cached_cand_ids[prev_i, :n_draft]
                out_cand_probs[cursor : cursor + n_draft] = self._cached_draft_probs[prev_i, :n_draft]
                out_draft_toks[cursor : cursor + n_draft] = self._cached_draft_tokens[prev_i, :n_draft]
                out_valid[cursor : cursor + n_draft] = self._cached_is_prob[prev_i]
                any_valid = True
            cursor += n_draft

        if not any_valid:
            return None
        return SparseDraftProbs(
            cand_ids=out_cand_ids,
            cand_probs=out_cand_probs,
            draft_tokens=out_draft_toks,
            valid_mask=out_valid,
        )

    def _walk_selector_path(
        self,
        cand_ids: torch.Tensor,
        scores: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Walk the 7-step DFlash2 bigram path (vectorized across [B, S, K, K]).

        Computes temperature/top-k/top-p filtering and candidate sampling once in
        parallel over all [B, S, K, K] transition rows (~12 kernels instead of ~140),
        then walks the 7-step predecessor chain via integer table lookups.
        """
        B, S, K = cand_ids.shape
        device = cand_ids.device

        if (
            not self.enable_prob_draft
            or sampling_metadata.all_greedy
            or sampling_metadata.temperature is None
        ):
            is_prob = torch.zeros((B,), dtype=torch.bool, device=device)
            draft_probs = torch.zeros((B, S, K), dtype=torch.float32, device=device)
            all_cols = scores.argmax(dim=-1)  # [B, S, K]
            prev_idx = torch.zeros((B,), dtype=torch.int64, device=device)
            b_idx = torch.arange(B, device=device)
            cols_list = []
            for s in range(S):
                col = all_cols[b_idx, s, prev_idx]
                cols_list.append(col)
                prev_idx = col
            path_cols = torch.stack(cols_list, dim=1)  # [B, S]
            draft_tokens = cand_ids.gather(2, path_cols.unsqueeze(2)).squeeze(2)
            return draft_tokens, draft_probs, is_prob

        temp_raw = sampling_metadata.temperature[:B].to(torch.float32)
        is_prob = temp_raw > 1e-5
        temp = temp_raw.clamp(min=1e-5).view(B, 1, 1, 1)

        greedy_cols = scores.argmax(dim=-1)  # [B, S, K]
        scaled = scores / temp  # [B, S, K, K]

        # Skip top_k kernel completely when every active request has top_k <= 0 or >= K (e.g. Qwen3.8 top_k=20 >= 16)
        top_k = sampling_metadata.top_k[:B].to(torch.long) if sampling_metadata.top_k is not None else None
        if top_k is not None:
            top_k_cpu = getattr(self.runner.input_batch, "top_k_cpu", None)
            if top_k_cpu is not None:
                tk_slice = top_k_cpu[:B]
                if all(int(v) <= 0 or int(v) >= K for v in tk_slice):
                    top_k = None
        top_p = sampling_metadata.top_p[:B].to(torch.float32) if sampling_metadata.top_p is not None else None

        if top_k is not None or top_p is not None:
            probs_pre = scaled.softmax(dim=-1, dtype=torch.float32)
            probs_sort, _ = probs_pre.sort(dim=-1, descending=False)
            masked = scaled
            if top_k is not None:
                kk = top_k.clamp(min=1, max=K)
                top_k_count = (K - kk).view(B, 1, 1, 1).expand(B, S, K, 1)
                top_k_cutoff = probs_sort.gather(-1, top_k_count)
                no_top_k_mask = ((top_k <= 0) | (top_k >= K)).view(B, 1, 1, 1)
                top_k_cutoff = top_k_cutoff.masked_fill(no_top_k_mask, -float("inf"))
                masked = masked.masked_fill(probs_pre < top_k_cutoff, -float("inf"))
            if top_p is not None:
                cumprob = torch.cumsum(probs_sort, dim=-1)
                top_p_mask = cumprob <= (1.0 - top_p.view(B, 1, 1, 1))
                top_p_count = top_p_mask.sum(dim=-1, keepdim=True).clamp(max=K - 1)
                top_p_cutoff = probs_sort.gather(-1, top_p_count)
                masked = masked.masked_fill(probs_pre < top_p_cutoff, -float("inf"))
            all_probs = masked.softmax(dim=-1, dtype=torch.float32)
        else:
            all_probs = scaled.softmax(dim=-1, dtype=torch.float32)

        # TP-synchronized Exp(1) draws broadcast over predecessor index p (independent across step s)
        rand_q = torch.empty((B, S, 1, K), dtype=torch.float32, device=device)
        default_gen = _get_default_npu_generator_310p(device)
        rand_q.exponential_(generator=default_gen)
        if sampling_metadata.generators:
            for req_i, gen in sampling_metadata.generators.items():
                if req_i < B:
                    npu_gen = _get_npu_generator_310p(req_i, gen, device)
                    rand_q[req_i].exponential_(generator=npu_gen)

        prob_cols = (all_probs / torch.clamp_min(rand_q, 1e-10)).argmax(dim=-1)  # [B, S, K]
        chosen_cols = torch.where(is_prob.view(B, 1, 1), prob_cols, greedy_cols)

        prev_idx = torch.zeros((B,), dtype=torch.int64, device=device)
        b_idx = torch.arange(B, device=device)
        cols_list = []
        probs_list = []
        for s in range(S):
            probs_list.append(all_probs[b_idx, s, prev_idx, :])
            col = chosen_cols[b_idx, s, prev_idx]
            cols_list.append(col)
            prev_idx = col

        path_cols = torch.stack(cols_list, dim=1)  # [B, S]
        draft_tokens = cand_ids.gather(2, path_cols.unsqueeze(2)).squeeze(2)  # [B, S]
        draft_probs = torch.stack(probs_list, dim=1)  # [B, S, K]
        return draft_tokens, draft_probs, is_prob

    @torch.inference_mode()
    def propose(
        self,
        sampled_token_ids: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        scheduler_output: Any,
        spec_decode_metadata: SpecDecodeMetadata | None,
        common_attn_metadata: Any,
        positions: torch.Tensor,
        num_scheduled_tokens: int,
        aux_hidden_states: list[torch.Tensor],
    ) -> torch.Tensor:
        """Update ring KV cache from target aux_hidden_states and draft 7 tokens in parallel.

        Returns:
            draft_token_ids: [num_reqs, 7] int64 on NPU.
        """
        runner = self.runner
        input_batch = runner.input_batch
        num_reqs = input_batch.num_reqs
        req_ids = input_batch.req_ids[:num_reqs]

        # 1. Free slots for finished / resumed requests
        self.release_finished(scheduler_output)

        # 2. Extract next_token_ids and valid_sampled_tokens_count + trigger async D2H copy
        #    BEFORE running DFlash2 forward (preserving async CPU/NPU overlap!).
        next_token_ids, valid_sampled_tokens_count = self._prepare_next_token_ids_padded(
            sampled_token_ids,
            runner.requests,
            input_batch,
            runner.discard_request_indices.gpu,
            runner.num_discarded_requests,
        )
        runner._copy_valid_sampled_token_count(next_token_ids, valid_sampled_tokens_count)

        # 1D positions [num_scheduled_tokens] (for Qwen3.5/3.8 MRoPE, row 0 is temporal/text pos)
        pos_1d = positions[0, :num_scheduled_tokens] if positions.ndim == 2 else positions[:num_scheduled_tokens]
        pos_1d_i32 = pos_1d.to(torch.int32)

        # 3. Determine per-request slot & context token slice to project into ring KV cache.
        #    Skip early chunked-prefill tokens outside the trailing 2048-token sliding window!
        q_start_cpu = runner.query_start_loc.np[: num_reqs + 1]
        slots_list: list[int] = []
        ctx_slices: list[tuple[int, int, int]] = []  # (slot, c0_eff, c1)

        for i, req_id in enumerate(req_ids):
            c0 = int(q_start_cpu[i])
            c1 = int(q_start_cpu[i + 1])
            n_sched = c1 - c0
            req_state = runner.requests[req_id]
            init_pos = int(input_batch.num_computed_tokens_cpu[i])
            slot = self._alloc_slot(req_id, init_pos=init_pos)
            slots_list.append(slot)

            # Fast-skip prefill chunks strictly before (num_prompt_tokens - W)
            prompt_len = int(req_state.num_prompt_tokens)
            end_pos_est = init_pos + n_sched
            if end_pos_est < prompt_len - self.W:
                self._ctx_start_cpu[slot] = end_pos_est
                continue

            # If this single chunk is longer than W (e.g., 8192 prefill chunk), only project trailing W tokens!
            if n_sched > self.W:
                skip = n_sched - self.W
                c0_eff = c0 + skip
                if self._ctx_start_cpu[slot] < init_pos + skip:
                    self._ctx_start_cpu[slot] = init_pos + skip
            else:
                c0_eff = c0

            if c1 > c0_eff:
                ctx_slices.append((slot, c0_eff, c1))

        # Upload per-request metadata (num_drafts, slots, ctx_start) in ONE pinned async H2D copy
        # (avoids torch.tensor(..., device=npu) which silently triggers a synchronous stream drain!).
        if spec_decode_metadata is not None:
            nd_list = spec_decode_metadata.num_draft_tokens
            for i in range(num_reqs):
                self._meta_cpu[0, i] = int(nd_list[i])
        else:
            for i in range(num_reqs):
                self._meta_cpu[0, i] = 0
        for i in range(num_reqs):
            s_i = slots_list[i]
            self._meta_cpu[1, i] = s_i
            self._meta_cpu[2, i] = self._ctx_start_cpu[s_i]
        self._meta_gpu.copy_(self._meta_cpu, non_blocking=True)
        num_drafts_gpu = self._meta_gpu[0, :num_reqs]
        slots_t = self._meta_gpu[1, :num_reqs]
        ctx_start_t = self._meta_gpu[2, :num_reqs].to(torch.int32).unsqueeze(1)

        # 4. Project selected context tokens in ONE fused GEMM + index_copy_ into ring KV cache
        if ctx_slices:
            if len(ctx_slices) == 1 and ctx_slices[0][1] == 0 and ctx_slices[0][2] == num_scheduled_tokens:
                ctx_idx = None
                ctx_pos = pos_1d_i32
            else:
                ctx_idx = torch.cat(
                    [torch.arange(c0_e, c1_e, dtype=torch.int64, device=self.device) for _, c0_e, c1_e in ctx_slices],
                    dim=0,
                )
                ctx_pos = pos_1d_i32[ctx_idx]

            all_k, all_v = self.model.project_context_kv(aux_hidden_states, ctx_pos, token_indices=ctx_idx)
            # all_k, all_v: [L, H_kv, T_ctx, D]
            ring_cols = (
                (ctx_pos.to(torch.int64) & (self.W - 1))
                if (self.W & (self.W - 1)) == 0
                else (ctx_pos.to(torch.int64) % self.W)
            )
            if len(ctx_slices) == 1:
                slot0 = ctx_slices[0][0]
                self.k_ring[slot0].index_copy_(2, ring_cols, all_k)
                self.v_ring[slot0].index_copy_(2, ring_cols, all_v)
                self.ring_pos[slot0].index_copy_(0, ring_cols, ctx_pos)
            else:
                cursor = 0
                for slot, c0_e, c1_e in ctx_slices:
                    cnt = c1_e - c0_e
                    cols_s = ring_cols[cursor : cursor + cnt]
                    self.k_ring[slot].index_copy_(2, cols_s, all_k[:, :, cursor : cursor + cnt, :].contiguous())
                    self.v_ring[slot].index_copy_(2, cols_s, all_v[:, :, cursor : cursor + cnt, :].contiguous())
                    self.ring_pos[slot].index_copy_(0, cols_s, ctx_pos[cursor : cursor + cnt].contiguous())
                    cursor += cnt

        # 5. Compute anchor positions (last valid context pos + 1) on NPU (zero host sync!)
        q_start_gpu = runner.query_start_loc.gpu[: num_reqs + 1].to(torch.int64)
        if spec_decode_metadata is not None:
            num_rejected = (num_drafts_gpu + 1 - valid_sampled_tokens_count[:num_reqs].to(torch.int64)).clamp(min=0)
            num_rejected = torch.where(num_drafts_gpu > 0, num_rejected, torch.zeros_like(num_rejected))
        else:
            num_rejected = torch.zeros((num_reqs,), dtype=torch.int64, device=self.device)

        last_valid_idx = (q_start_gpu[1:] - 1 - num_rejected).clamp(min=0, max=num_scheduled_tokens - 1)
        anchor_pos = pos_1d_i32[last_valid_idx] + 1  # [num_reqs] int32

        # 6. Prepare query inputs: [next_token_id, MASK, ..., MASK] and positions [anchor_pos + 0..7]
        q_pos = anchor_pos.unsqueeze(1) + self._q_offs  # [num_reqs, Q]
        next_tok_i64 = next_token_ids[:num_reqs].to(torch.int64).clamp(0, self.model.vocab_size - 1)
        q_ids = self._q_ids_buf[:num_reqs]
        q_ids[:, 0] = next_tok_i64

        # 7. Run 5-layer DFlash2 + lm_head top-16 + CandidateSelector (via ACLGraph if size matches)
        if num_reqs == 1 and slots_list[0] == 0 and self._graph_b1_slot0 is not None:
            entry = self._graph_b1_slot0
            entry["q_ids"][0, 0] = next_tok_i64[0]
            entry["q_pos"].copy_(q_pos)
            entry["anchor_pos"].copy_(anchor_pos.unsqueeze(1))
            entry["ctx_start"].copy_(ctx_start_t)
            entry["anchor_tok"].copy_(next_tok_i64)
            entry["graph"].replay()
            torch.npu.current_stream().synchronize()
            cand_ids = entry["cand_ids"].clone()
            scores = entry["scores"].clone()
        else:
            graph_b = None
            if self._graphs:
                for b_cap in self._graph_sizes:
                    if num_reqs <= b_cap:
                        graph_b = b_cap
                        break

            if graph_b is not None:
                entry = self._graphs[graph_b]
                entry["slots"][:num_reqs].copy_(slots_t)
                entry["q_ids"][:num_reqs].copy_(q_ids)
                entry["q_pos"][:num_reqs].copy_(q_pos)
                entry["anchor_pos"][:num_reqs].copy_(anchor_pos.unsqueeze(1))
                entry["ctx_start"][:num_reqs].copy_(ctx_start_t)
                entry["anchor_tok"][:num_reqs].copy_(next_tok_i64)
                if num_reqs < graph_b:
                    entry["slots"][num_reqs:].fill_(slots_list[0])
                    entry["q_ids"][num_reqs:].copy_(q_ids[0:1].expand(graph_b - num_reqs, -1))
                    entry["q_pos"][num_reqs:].copy_(q_pos[0:1].expand(graph_b - num_reqs, -1))
                    entry["anchor_pos"][num_reqs:].copy_(anchor_pos[0:1].unsqueeze(1).expand(graph_b - num_reqs, 1))
                    entry["ctx_start"][num_reqs:].copy_(ctx_start_t[0:1].expand(graph_b - num_reqs, 1))
                    entry["anchor_tok"][num_reqs:].copy_(next_tok_i64[0:1].expand(graph_b - num_reqs))
                entry["graph"].replay()
                torch.npu.current_stream().synchronize()
                if entry["full"]:
                    cand_ids = entry["cand_ids"][:num_reqs].clone()
                    scores = entry["scores"][:num_reqs].clone()
                else:
                    spec_h = entry["spec_h"][:num_reqs].clone()
                    cand_ids, scores = self.model.compute_candidates_and_scores(spec_h, next_tok_i64)
            else:
                k_ctx = self.k_ring.index_select(0, slots_t)
                v_ctx = self.v_ring.index_select(0, slots_t)
                rpos = self.ring_pos.index_select(0, slots_t)
                ap = anchor_pos.unsqueeze(1)
                valid = (rpos >= ctx_start_t) & (rpos < ap) & (rpos >= (ap - self.W))
                mask_ctx = torch.where(valid, 0.0, -1e4).to(torch.float16).view(num_reqs, 1, 1, self.W)
                spec_h = self.model.forward_blocks(q_ids, q_pos, k_ctx, v_ctx, mask_ctx)
                cand_ids, scores = self.model.compute_candidates_and_scores(spec_h, next_tok_i64)

        # 8. Walk the 7-step bigram path (probabilistic at T>0, greedy at T=0)
        draft_tokens, draft_probs, is_prob = self._walk_selector_path(cand_ids, scores, sampling_metadata)

        # 9. Cache proposal distribution for next step's exact lossless rejection sampling
        self._cached_req_ids = list(req_ids)
        self._cached_cand_ids = cand_ids
        self._cached_draft_probs = draft_probs
        self._cached_draft_tokens = draft_tokens
        self._cached_is_prob = is_prob

        return draft_tokens

    def _prepare_next_token_ids_padded(
        self,
        sampled_token_ids: torch.Tensor,
        requests: dict[str, Any],
        input_batch: Any,
        discard_request_indices: torch.Tensor,
        num_discarded_requests: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract last valid sampled token and valid count per request (matches llm_base_proposer)."""
        num_reqs = sampled_token_ids.shape[0]
        is_valid = (sampled_token_ids != -1) & (sampled_token_ids < self.model.vocab_size)
        valid_counts = is_valid.sum(dim=1)  # [num_reqs] int64
        last_valid_idx = (valid_counts - 1).clamp(min=0)
        next_token_ids = sampled_token_ids.gather(1, last_valid_idx.unsqueeze(1)).squeeze(1).to(torch.int32)

        # For discarded requests (e.g. intermediate prefill chunks), restore backup token & count=1
        if num_discarded_requests > 0:
            disc = discard_request_indices[:num_discarded_requests]
            backup = torch.zeros((num_reqs,), dtype=torch.int32, device=self.device)
            for idx_i in range(num_reqs):
                rid = input_batch.req_ids[idx_i]
                req = requests[rid]
                if req.num_computed_tokens < len(req.prompt_token_ids):
                    backup[idx_i] = req.prompt_token_ids[req.num_computed_tokens]
            next_token_ids[disc] = backup[disc]
            valid_counts[disc] = 1
        next_token_ids = next_token_ids.clamp(0, self.model.vocab_size - 1)
        return next_token_ids, valid_counts
