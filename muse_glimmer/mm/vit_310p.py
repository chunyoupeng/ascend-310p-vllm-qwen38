# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend 310P3 (dav-m200, CANN 9.3.0) compatibility & performance plugin for
Muse Glimmer 1.5 30B ViT-G/14 (50L, 1.8B) and multimodal pipeline.

Register lazily via:
    MUSE_GLIMMER_PLUGINS=muse_glimmer.mm.vit_310p
(or comma-separated alongside ``muse_shm_310p``).

IMPORTANT: This module MUST NOT import ``torch`` or ``torch_npu`` at top level
so worker spawn startup stays lazy (checked by unit tests).

Silicon-verified 310P3 fixes installed by this plugin:
  1. **Critical FP16 Overflow Guard on ViT-G/14 Tail Layers (Layer 49 spike)**:
     Real Muse-Glimmer-1.5-30B weights (`model-00012-of-00012.safetensors`) have
     large LayerNorm/bias weights in layers 47-49 (`k_proj.bias` up to 34.25,
     `mlp.fc2.bias` up to 27.0, `norm2.weight` up to 19.25), causing layer 49
     residual activations to reach ``max_abs = 193,387.9`` (> 2.95x FP16 max
     65,504!). Because 310P3 lacks hardware BF16 and ``dav-m200`` Cube silently
     downgrades FP32 matmuls to FP16, naive FP16 overflows to ``Inf`` and turns
     ``ln_post`` into 100% ``NaN``.
     We apply exact power-of-2 pre-downscale / Vector-FP32 post-upscale around
     the tail blocks' FP16 Cube linear projections (`c_fc`, `c_proj`, `o_proj`),
     accumulate tail residuals in Vector FP32, and run ``ln_post`` in FP32
     (after which activations drop back to ``max_abs ~ 9.23``, safe in FP16).
  2. **Sparse Window Permutation & Pixel-Shuffle MTE Gather**:
     Replaces NPU dynamic boolean masking (``indices[indices != -1]``, 107 ms
     first call) and 3D slice indexing (``hidden_states[:, perm]``, 7.65 ms
     AICPU fallback) with CPU-cached permutation/inverse tables transferred via
     a single ``non_blocking=False`` H2D copy (avoiding the 310P3 RC async H2D
     race) + 1D ``index_select`` (0.62 ms hardware MTE ``GatherV2``, 12.3x faster).
  3. **Zero-D2H ``cu_seqlens`` / ``sequence_lengths`` for ``AscendMMEncoderAttention310``**:
     Eliminates 50 redundant ``torch.diff(cu_seqlens).to("cpu")`` NPU->CPU stalls
     per vision forward (~20.1 ms -> 0.6 ms) by passing precomputed CPU int32
     ``sequence_lengths`` directly to ``_npu_flash_attention_unpad(_v2)``.
  4. **Chunked FP32 Bilinear Position Embedding (``_get_pos_emb``)**:
     Cuts peak temporary HBM at 4096-token (16,384-patch) resolution from
     ~603 MB down to ~150 MB while preserving exact FP32 accumulation parity.
  5. **Mid-Chunk MM Encoder Cache-Miss Guard (``v12-mid-chunk-ckpt-mm-encoder-miss``)**:
     Exposes ``tail_overlaps_encoder_inputs`` so any chunked-prefill tail-merge
     scheduler never merges a trailing tail overlapping multimodal placeholder spans.
"""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Sequence
from typing import Any

_INSTALLED = False


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


# ---------------------------------------------------------------------------
# Pure-CPU cached index builders (zero NPU boolean-mask / scatter syncs)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def compute_sparse_permutation_cpu(
    grid_height: int,
    grid_width: int,
    block_height: int,
    block_width: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Compute (permutation, inverse_permutation, window_seqlens) purely on CPU.

    Matches vLLM v0.34 ``MuseGlimmerVisionEncoder._get_sparse_permutation`` and
    HF transformers ``get_vision_window_index`` (with ``spatial_merge_size=1``)
    bit-for-bit, including non-square and partial boundary windows (e.g. 34x34
    producing windows of sizes [1024, 64, 64, 4]).
    """
    padded_h = math.ceil(grid_height / block_height) * block_height
    padded_w = math.ceil(grid_width / block_width) * block_width
    num_blocks_h = padded_h // block_height
    num_blocks_w = padded_w // block_width

    perm: list[int] = []
    seqlens: list[int] = []
    for bh_i in range(num_blocks_h):
        r0 = bh_i * block_height
        r1 = min(grid_height, r0 + block_height)
        for bw_i in range(num_blocks_w):
            c0 = bw_i * block_width
            c1 = min(grid_width, c0 + block_width)
            cnt = 0
            for r in range(r0, r1):
                row_off = r * grid_width
                for c in range(c0, c1):
                    perm.append(row_off + c)
                    cnt += 1
            if cnt > 0:
                seqlens.append(cnt)

    inv = [0] * len(perm)
    for new_pos, orig_pos in enumerate(perm):
        inv[orig_pos] = new_pos
    return tuple(perm), tuple(inv), tuple(seqlens)


@functools.lru_cache(maxsize=256)
def compute_pixel_shuffle_permutation_cpu(
    grid_height: int,
    grid_width: int,
    merge_size: int,
) -> tuple[int, ...]:
    """Compute pixel-shuffle gather permutation purely on CPU."""
    if grid_height % merge_size or grid_width % merge_size:
        raise ValueError(
            f"Vision grid ({grid_height}, {grid_width}) must be divisible by merge_size={merge_size}"
        )
    out_h = grid_height // merge_size
    out_w = grid_width // merge_size
    perm: list[int] = []
    for oh in range(out_h):
        for ow in range(out_w):
            for mh in range(merge_size):
                row = (oh * merge_size + mh) * grid_width
                for mw in range(merge_size):
                    perm.append(row + ow * merge_size + mw)
    return tuple(perm)


# ---------------------------------------------------------------------------
# Mid-chunk MM encoder cache-miss guard (v12-mid-chunk-ckpt-mm-encoder-miss)
# ---------------------------------------------------------------------------


def tail_overlaps_encoder_inputs(
    scheduler: Any,
    req: Any,
    tail_start: int,
    tail_end: int,
) -> bool:
    """Return True if merging a trailing chunk ``[tail_start, tail_end)`` could
    overlap any multimodal encoder input span.

    Prevents ``EncoderRunner.gather_mm_embeddings`` from raising ``Encoder cache
    miss`` when a mid-chunk checkpoint merges a <=511 tail whose tokens were not
    pinned by ``_try_schedule_encoder_inputs``.
    """
    if not getattr(req, "has_encoder_inputs", False):
        return False
    if getattr(scheduler, "is_encoder_decoder", False):
        return True
    mm_features = getattr(req, "mm_features", None)
    if mm_features is None:
        return True
    lookahead = max(0, int(getattr(scheduler, "num_prefill_lookahead", 0) or 0))
    window_end = tail_end + lookahead
    for feat in mm_features:
        pos = getattr(feat, "mm_position", None)
        if pos is None:
            return True
        offset = getattr(pos, "offset", None)
        length = getattr(pos, "length", None)
        if offset is None or length is None:
            return True
        start_pos = int(offset)
        end_pos = start_pos + int(length)
        if start_pos < window_end and end_pos > tail_start:
            return True
    return False


# ---------------------------------------------------------------------------
# FP16-overflow-safe tail block forward (power-of-2 Cube scaling + Vector FP32)
# ---------------------------------------------------------------------------


def run_mlp_fp16_safe_fp32(
    mlp: Any,
    x_fp32: Any,
    compute_dtype: Any,
    fc_scale: float = 8.0,
    proj_scale: float = 16.0,
):
    """Execute ``MuseGlimmerVisionMLP`` without FP16 Cube overflow, returning FP32.

    Uses exact power-of-2 pre-downscale on FP16 Cube inputs and post-upscale in
    Vector FP32 so ``c_fc`` outputs up to ``fc_scale * 65504`` (~524K) and
    ``c_proj`` outputs up to ``proj_scale * 65504`` (~1.04M, >5x headroom over
    Muse-Glimmer-1.5-30B Layer 49's 193,388 spike) never overflow on dav-m200.
    """
    import torch
    import torch.nn.functional as F

    if compute_dtype != torch.float16:
        # BF16 / FP32 have wide exponent range; compute directly in FP32 for parity.
        h = F.linear(
            x_fp32,
            mlp.c_fc.weight.float(),
            mlp.c_fc.bias.float() if mlp.c_fc.bias is not None else None,
        )
        h = F.gelu(h)
        return F.linear(
            h,
            mlp.c_proj.weight.float(),
            mlp.c_proj.bias.float() if mlp.c_proj.bias is not None else None,
        )

    inv_fc = 1.0 / fc_scale
    inv_proj = 1.0 / proj_scale
    fc_bias = mlp.c_fc.bias.float() if mlp.c_fc.bias is not None else None
    proj_bias = mlp.c_proj.bias.float() if mlp.c_proj.bias is not None else None

    # Token-wise chunking keeps FP32 MLP peak HBM bounded (~100 MiB) even for
    # high-res 1920x1080 images (~10K patches) while staying mathematically bit-exact.
    orig_shape = x_fp32.shape
    x_2d = x_fp32.reshape(-1, orig_shape[-1])
    num_tokens = x_2d.shape[0]
    chunk_sz = 1024
    if num_tokens <= chunk_sz:
        x_fc = (x_2d * inv_fc).to(torch.float16)
        h_fp32 = F.linear(x_fc, mlp.c_fc.weight, None).float()
        h_fp32.mul_(fc_scale)
        if fc_bias is not None:
            h_fp32.add_(fc_bias)
        h_act = F.gelu(h_fp32)
        del h_fp32
        h_act.mul_(inv_proj)
        h_proj = h_act.to(torch.float16)
        del h_act
        out_fp32 = F.linear(h_proj, mlp.c_proj.weight, None).float()
        out_fp32.mul_(proj_scale)
        if proj_bias is not None:
            out_fp32.add_(proj_bias)
        return out_fp32.view(orig_shape)

    out_2d = torch.empty_like(x_2d)
    for start in range(0, num_tokens, chunk_sz):
        end = min(start + chunk_sz, num_tokens)
        x_fc = (x_2d[start:end] * inv_fc).to(torch.float16)
        h_fp32 = F.linear(x_fc, mlp.c_fc.weight, None).float()
        h_fp32.mul_(fc_scale)
        if fc_bias is not None:
            h_fp32.add_(fc_bias)
        h_act = F.gelu(h_fp32)
        del h_fp32
        h_act.mul_(inv_proj)
        h_proj = h_act.to(torch.float16)
        del h_act
        out_chunk = F.linear(h_proj, mlp.c_proj.weight, None).float()
        out_chunk.mul_(proj_scale)
        if proj_bias is not None:
            out_chunk.add_(proj_bias)
        out_2d[start:end] = out_chunk
    return out_2d.view(orig_shape)


def run_attn_fp16_safe_fp32(
    attn: Any,
    x_fp32: Any,
    rotary_pos_emb_cos: Any,
    rotary_pos_emb_sin: Any,
    cu_seqlens: Any,
    max_seqlen: Any,
    sequence_lengths: Any,
    compute_dtype: Any,
    out_scale: float = 16.0,
):
    """Execute ``MuseGlimmerVisionAttention`` with overflow-safe ``o_proj`` returning FP32.

    Supports both TP-sharded ``RowParallelLinear`` (where ``o_proj`` applies
    TP AllReduce and then adds ``o_proj.bias`` when ``skip_bias_add=False``) and
    plain ``nn.Linear``. Scaling ``attn_output`` by ``1/out_scale`` prior to
    ``o_proj`` keeps the FP16 Cube matmul + AllReduce output strictly within
    FP16 range, and subtracting/re-adding ``bias`` in FP32 preserves exact parity.
    """
    import torch

    x_in = x_fp32.to(compute_dtype)
    qkv, _ = attn.qkv_proj(x_in)
    qkv = qkv.view(x_in.shape[0], 3, attn.num_heads, attn.head_dim)
    query, key, value = qkv.unbind(1)
    query, key = attn.apply_rotary_emb(
        torch.stack([query, key]).contiguous(),
        rotary_pos_emb_cos,
        rotary_pos_emb_sin,
    ).unbind(0)
    query = query.unsqueeze(0)
    key = key.unsqueeze(0)
    value = value.unsqueeze(0)

    context = attn.attn(
        query=query,
        key=key,
        value=value,
        cu_seqlens=cu_seqlens,
        max_seqlen=max_seqlen,
        sequence_lengths=sequence_lengths,
    )
    context = context.reshape(x_in.shape[0], -1)

    if compute_dtype != torch.float16 or out_scale == 1.0:
        out, _ = attn.o_proj(context)
        return out.float()

    inv_s = 1.0 / out_scale
    context_scaled = context * inv_s
    # Avoid FP16 catastrophic cancellation when |bias| >> |y / out_scale| by
    # deferring bias addition to FP32 whenever RowParallelLinear supports
    # ``skip_bias_add``.
    orig_skip = getattr(attn.o_proj, "skip_bias_add", None)
    if orig_skip is False:
        attn.o_proj.skip_bias_add = True
        try:
            out_scaled, maybe_bias = attn.o_proj(context_scaled)
        finally:
            attn.o_proj.skip_bias_add = False
    else:
        out_scaled, maybe_bias = attn.o_proj(context_scaled)
    bias = getattr(attn.o_proj, "bias", None)
    if maybe_bias is not None:
        return out_scaled.float() * out_scale + maybe_bias.float()
    if bias is not None:
        bias_f = bias.float()
        return (out_scaled.float() - bias_f) * out_scale + bias_f
    return out_scaled.float() * out_scale


def run_vision_block_fp32_residual(
    block: Any,
    hidden_fp32: Any,
    rotary_pos_emb_cos: Any,
    rotary_pos_emb_sin: Any,
    cu_seqlens: Any,
    max_seqlen: Any,
    sequence_lengths: Any,
    compute_dtype: Any,
    fc_scale: float = 8.0,
    proj_scale: float = 16.0,
):
    """Run one ``MuseGlimmerVisionBlock`` with FP32 residual + overflow-safe FP16 Cube."""
    import torch.nn.functional as F

    batch_size, seq_len, hidden_size = hidden_fp32.shape
    flat = hidden_fp32.view(batch_size * seq_len, hidden_size)

    ln1_out = F.layer_norm(
        flat,
        (hidden_size,),
        block.ln_1.weight.float() if block.ln_1.weight is not None else None,
        block.ln_1.bias.float() if block.ln_1.bias is not None else None,
        block.ln_1.eps,
    )
    attn_fp32 = run_attn_fp16_safe_fp32(
        block.attn,
        ln1_out,
        rotary_pos_emb_cos,
        rotary_pos_emb_sin,
        cu_seqlens,
        max_seqlen,
        sequence_lengths,
        compute_dtype=compute_dtype,
        out_scale=proj_scale,
    )
    flat = flat + attn_fp32

    ln2_out = F.layer_norm(
        flat,
        (hidden_size,),
        block.ln_2.weight.float() if block.ln_2.weight is not None else None,
        block.ln_2.bias.float() if block.ln_2.bias is not None else None,
        block.ln_2.eps,
    )
    mlp_fp32 = run_mlp_fp16_safe_fp32(
        block.mlp,
        ln2_out,
        compute_dtype=compute_dtype,
        fc_scale=fc_scale,
        proj_scale=proj_scale,
    )
    flat = flat + mlp_fp32
    return flat.view(batch_size, seq_len, hidden_size)


# ---------------------------------------------------------------------------
# Patching vLLM v0.34 MuseGlimmerVisionEncoder & AscendMMEncoderAttention310
# ---------------------------------------------------------------------------


def _shard_vision_mlps(encoder, prefix: str, safe_tail_layers: int) -> None:
    """Replace replicated MLPs before AutoWeightsLoader sees the checkpoint."""
    import torch
    from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear

    class ParallelVisionMLP(torch.nn.Module):
        def __init__(self, hidden: int, intermediate: int, name: str) -> None:
            super().__init__()
            self.c_fc = ColumnParallelLinear(
                hidden, intermediate, bias=True, gather_output=False, prefix=f"{name}.c_fc"
            )
            self.c_proj = RowParallelLinear(
                intermediate, hidden, bias=True, input_is_parallel=True, prefix=f"{name}.c_proj"
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            local, _ = self.c_fc(x)
            output, _ = self.c_proj(torch.nn.functional.gelu(local))
            return output

    # The FP32 safety path reads full c_fc/c_proj weights via F.linear.
    blocks = encoder.transformer[:-safe_tail_layers]
    for i, block in enumerate(blocks):
        if block.attn.use_data_parallel:
            raise ValueError("MUSE_VIT_TP_MLP requires tensor-parallel vision attention")
        fc = block.mlp.c_fc
        block.mlp = ParallelVisionMLP(
            fc.in_features, fc.out_features, f"{prefix}.transformer.{i}.mlp"
        )
    print(f"[Muse ViT] tensor-parallel MLPs={len(blocks)}, safe_tail={safe_tail_layers}", flush=True)


def patch_vision_encoder(module: Any) -> None:
    """Patch ``MuseGlimmerVisionEncoder`` in ``vllm.model_executor.models.muse_glimmer``."""
    enc_cls = getattr(module, "MuseGlimmerVisionEncoder", None)
    if enc_cls is None or getattr(enc_cls, "_muse_310p_vit_patched", False):
        return

    import numpy as np
    import torch
    import torch.nn.functional as F

    safe_tail_layers = max(1, _env_int("MUSE_VIT_SAFE_TAIL_LAYERS", 2))
    fc_scale = _env_float("MUSE_VIT_FC_SCALE", 8.0)
    proj_scale = _env_float("MUSE_VIT_RESIDUAL_DOWNSCALE", 16.0)
    pos_emb_chunk = max(256, _env_int("MUSE_VIT_POS_EMB_CHUNK", 4096))
    max_patches_per_chunk = max(1024, _env_int("MUSE_VIT_MAX_PATCHES_PER_CHUNK", 8192))
    use_cpu_seq_lens = _env_flag("MUSE_VIT_CPU_SEQLENS", True)

    orig_init = enc_cls.__init__

    def _patched_init(self, config, prefix: str = "") -> None:
        orig_init(self, config, prefix=prefix)
        if _env_flag("MUSE_VIT_TP_MLP", False):
            _shard_vision_mlps(self, prefix, safe_tail_layers)
        vcfg = getattr(config, "vision_config", config)
        rope_params = getattr(vcfg, "rope_parameters", None) or {}
        self._muse_rope_theta = float(rope_params.get("rope_theta", 10000.0))
        self._muse_perm_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, list[int]]] = {}
        self._muse_shuffle_cache: dict[tuple[int, int, str], torch.Tensor] = {}
        self._muse_rope_cache: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_cached_sparse_perm(
        self, grid_height: int, grid_width: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        cache = getattr(self, "_muse_perm_cache", None)
        if cache is None:
            cache = {}
            self._muse_perm_cache = cache
        key = (grid_height, grid_width, str(device))
        cached = cache.get(key)
        if cached is not None:
            return cached
        perm_t, inv_t, seqs_t = compute_sparse_permutation_cpu(
            grid_height, grid_width, self.pos_emb_height, self.pos_emb_width
        )
        # Single synchronous H2D copy avoids 310P3 RC async H2D indexing race.
        perm = torch.tensor(perm_t, dtype=torch.long).to(device=device, non_blocking=False)
        inv = torch.tensor(inv_t, dtype=torch.long).to(device=device, non_blocking=False)
        res = (perm, inv, list(seqs_t))
        if len(cache) >= 64:
            cache.clear()
        cache[key] = res
        return res

    def _patched_get_sparse_permutation(
        self, grid_height: int, grid_width: int, device: torch.device
    ) -> tuple[torch.Tensor, list[int]]:
        perm, _, seq_lens = _get_cached_sparse_perm(self, grid_height, grid_width, device)
        return perm, seq_lens

    def _patched_make_2d_rope(
        self, grid_height: int, grid_width: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cache = getattr(self, "_muse_rope_cache", None)
        if cache is None:
            cache = {}
            self._muse_rope_cache = cache
        key = (grid_height, grid_width, str(device))
        cached = cache.get(key)
        if cached is not None:
            return cached
        theta = getattr(self, "_muse_rope_theta", 10000.0)
        spatial_dim = self.head_dim // 2
        inv_freq = 1.0 / (
            theta
            ** (
                torch.arange(0, spatial_dim, 2, dtype=torch.float32)
                / spatial_dim
            )
        )
        height = torch.arange(1, grid_height + 1, dtype=torch.float32)
        width = torch.arange(1, grid_width + 1, dtype=torch.float32)
        height = height.unsqueeze(1).expand(-1, grid_width).reshape(-1)
        width = width.unsqueeze(0).expand(grid_height, -1).reshape(-1)
        freq_w = torch.outer(width, inv_freq)
        freq_h = torch.outer(height, inv_freq)
        freqs = torch.cat([freq_w, freq_h], dim=-1)
        cos = torch.cos(freqs).to(device=device, non_blocking=False)
        sin = torch.sin(freqs).to(device=device, non_blocking=False)
        if len(cache) >= 64:
            cache.clear()
        cache[key] = (cos, sin)
        return cos, sin

    def _patched_get_pos_emb(
        self, grid_height: int, grid_width: int, device: torch.device
    ) -> torch.Tensor:
        """Chunked FP32 bilinear interpolation of ``positional_embedding_vlm``.

        Bit-exact with stock v0.34 ``_get_pos_emb`` and HF
        ``F.grid_sample(align_corners=False, padding_mode='zeros')`` while
        reducing peak temporary HBM at 16,384 patches from ~603 MB to ~150 MB.
        """
        h_grid = (
            torch.arange(grid_height, dtype=torch.float32) + 0.5
        ) * (self.pos_emb_height / grid_height) - 0.5
        w_grid = (
            torch.arange(grid_width, dtype=torch.float32) + 0.5
        ) * (self.pos_emb_width / grid_width) - 0.5
        h_floor = torch.floor(h_grid).long()
        w_floor = torch.floor(w_grid).long()
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.float()
        w_frac = w_grid - w_floor.float()

        h_floor_valid = (h_floor >= 0) & (h_floor < self.pos_emb_height)
        h_ceil_valid = (h_ceil >= 0) & (h_ceil < self.pos_emb_height)
        w_floor_valid = (w_floor >= 0) & (w_floor < self.pos_emb_width)
        w_ceil_valid = (w_ceil >= 0) & (w_ceil < self.pos_emb_width)
        h_floor = h_floor.clamp(0, self.pos_emb_height - 1)
        h_ceil = h_ceil.clamp(0, self.pos_emb_height - 1)
        w_floor = w_floor.clamp(0, self.pos_emb_width - 1)
        w_ceil = w_ceil.clamp(0, self.pos_emb_width - 1)

        h_floor_offset = h_floor * self.pos_emb_width
        h_ceil_offset = h_ceil * self.pos_emb_width
        indices_cpu = torch.stack(
            [
                (h_floor_offset[:, None] + w_floor[None, :]).flatten(),
                (h_floor_offset[:, None] + w_ceil[None, :]).flatten(),
                (h_ceil_offset[:, None] + w_floor[None, :]).flatten(),
                (h_ceil_offset[:, None] + w_ceil[None, :]).flatten(),
            ]
        )
        weights_cpu = torch.stack(
            [
                (
                    (1 - h_frac)[:, None]
                    * (1 - w_frac)[None, :]
                    * (h_floor_valid[:, None] & w_floor_valid[None, :])
                ).flatten(),
                (
                    (1 - h_frac)[:, None]
                    * w_frac[None, :]
                    * (h_floor_valid[:, None] & w_ceil_valid[None, :])
                ).flatten(),
                (
                    h_frac[:, None]
                    * (1 - w_frac)[None, :]
                    * (h_ceil_valid[:, None] & w_floor_valid[None, :])
                ).flatten(),
                (
                    h_frac[:, None]
                    * w_frac[None, :]
                    * (h_ceil_valid[:, None] & w_ceil_valid[None, :])
                ).flatten(),
            ]
        )
        total = grid_height * grid_width
        indices = indices_cpu.to(device=device, non_blocking=False)
        weights = weights_cpu.to(device=device, non_blocking=False)
        table = self.positional_embedding_vlm
        if total <= pos_emb_chunk:
            return (table[indices] * weights[..., None]).sum(0)

        out = torch.empty((total, self.hidden_size), dtype=torch.float32, device=device)
        for start in range(0, total, pos_emb_chunk):
            end = min(total, start + pos_emb_chunk)
            out[start:end] = (table[indices[:, start:end]] * weights[:, start:end, None]).sum(0)
        return out

    def _patched_pixel_shuffle_downsample(
        self, hidden_states: torch.Tensor, grid_height: int, grid_width: int
    ) -> torch.Tensor:
        factor = self.merge_size
        output_tokens = (grid_height // factor) * (grid_width // factor)
        device = hidden_states.device
        cache = getattr(self, "_muse_shuffle_cache", None)
        if cache is None:
            cache = {}
            self._muse_shuffle_cache = cache
        key = (grid_height, grid_width, str(device))
        permutation = cache.get(key)
        if permutation is None:
            perm_t = compute_pixel_shuffle_permutation_cpu(grid_height, grid_width, factor)
            permutation = torch.tensor(perm_t, dtype=torch.long).to(
                device=device, non_blocking=False
            )
            if len(cache) >= 64:
                cache.clear()
            cache[key] = permutation
        # 1D index_select hits hardware MTE GatherV2 instead of AICPU fancy indexing.
        gathered = hidden_states.squeeze(0).index_select(0, permutation)
        hidden_size = gathered.shape[-1]
        gathered = (
            gathered.view(output_tokens, factor * factor, hidden_size)
            .permute(0, 2, 1)
            .contiguous()
            .view(output_tokens, hidden_size * factor * factor)
        )
        return gathered.unsqueeze(0)

    orig_get_attn_meta = enc_cls._get_attention_metadata

    def _patched_get_attention_metadata(
        self, seq_lens: Sequence[int], device: torch.device
    ):
        cu_seqlens, max_seqlen, sequence_lengths = orig_get_attn_meta(self, seq_lens, device)
        if use_cpu_seq_lens and sequence_lengths is None:
            # Provide CPU int32 seq_lens so AscendMMEncoderAttention310 skips 50 D2H syncs.
            sequence_lengths = torch.tensor(
                np.asarray(seq_lens, dtype=np.int32), dtype=torch.int32, device="cpu"
            )
        return cu_seqlens, max_seqlen, sequence_lengths

    def _run_group_chunk(
        self,
        chunk_pixel_values: torch.Tensor,
        chunk_grids: list[tuple[int, int]],
        *,
        device: torch.device,
        dtype: torch.dtype,
        has_sparse_layers: bool,
        fp32_tail_start: int,
        ln_post_w: torch.Tensor | None,
        ln_post_b: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        patch_groups = chunk_pixel_values.to(device=device, dtype=dtype).split(
            [gh * gw for gh, gw in chunk_grids]
        )

        all_hidden_states = []
        all_rotary_pos_emb_cos = []
        all_rotary_pos_emb_sin = []
        sparse_seq_lens: list[int] = []
        global_seq_lens: list[int] = []
        metadata = []
        for patches, (grid_height, grid_width) in zip(patch_groups, chunk_grids):
            if grid_height % self.merge_size or grid_width % self.merge_size:
                raise ValueError(
                    "MuseGlimmer vision grid must be divisible by the merge size"
                )
            num_tokens = grid_height * grid_width
            hidden_states = self.conv1_linear(patches.unsqueeze(0))
            hidden_states = hidden_states + self._get_pos_emb(
                grid_height, grid_width, device
            ).unsqueeze(0).to(dtype)
            hidden_states = self.ln_pre(hidden_states.view(-1, self.hidden_size)).view(
                1, -1, self.hidden_size
            )
            rotary_pos_emb_cos, rotary_pos_emb_sin = self._make_2d_rope(
                grid_height, grid_width, device
            )

            inverse = None
            if has_sparse_layers:
                permutation, inverse, seq_lens = _get_cached_sparse_perm(
                    self, grid_height, grid_width, device
                )
                # 1D index_select avoids 3D slice AICPU fallback (12.3x faster on 310P3).
                hidden_states = hidden_states.index_select(1, permutation)
                rotary_pos_emb_cos = rotary_pos_emb_cos.index_select(0, permutation)
                rotary_pos_emb_sin = rotary_pos_emb_sin.index_select(0, permutation)
                sparse_seq_lens.extend(seq_lens)

            all_hidden_states.append(hidden_states.squeeze(0))
            all_rotary_pos_emb_cos.append(rotary_pos_emb_cos)
            all_rotary_pos_emb_sin.append(rotary_pos_emb_sin)
            global_seq_lens.append(num_tokens)
            metadata.append((grid_height, grid_width, num_tokens, inverse))

        hidden_states = torch.cat(all_hidden_states).unsqueeze(0)
        rotary_pos_emb_cos = torch.cat(all_rotary_pos_emb_cos)
        rotary_pos_emb_sin = torch.cat(all_rotary_pos_emb_sin)
        global_attention_metadata = self._get_attention_metadata(
            global_seq_lens, device
        )
        sparse_attention_metadata = (
            self._get_attention_metadata(sparse_seq_lens, device)
            if sparse_seq_lens
            else None
        )

        hidden_fp32: torch.Tensor | None = None
        for layer_idx, (layer_type, block) in enumerate(
            zip(self.layer_types, self.transformer)
        ):
            attention_metadata = (
                global_attention_metadata
                if layer_type == "full_attention"
                else sparse_attention_metadata
            )
            if attention_metadata is None:
                raise ValueError("MuseGlimmer sparse attention metadata is missing")
            if layer_idx < fp32_tail_start:
                hidden_states = block(
                    hidden_states,
                    rotary_pos_emb_cos,
                    rotary_pos_emb_sin,
                    *attention_metadata,
                )
            else:
                if hidden_fp32 is None:
                    hidden_fp32 = hidden_states.float()
                    hidden_states = None
                hidden_fp32 = run_vision_block_fp32_residual(
                    block,
                    hidden_fp32,
                    rotary_pos_emb_cos,
                    rotary_pos_emb_sin,
                    *attention_metadata,
                    compute_dtype=dtype,
                    fc_scale=fc_scale,
                    proj_scale=proj_scale,
                )

        chunk_features: list[torch.Tensor] = []
        offset = 0
        final_states = hidden_fp32 if hidden_fp32 is not None else hidden_states
        for grid_height, grid_width, num_tokens, inverse in metadata:
            item = final_states[:, offset : offset + num_tokens]
            offset += num_tokens
            if inverse is not None:
                item = item.index_select(1, inverse)
            if hidden_fp32 is not None:
                # Run ln_post in Vector FP32 so Layer 49's ~193K residual collapses
                # cleanly to ~9.2 without ever overflowing FP16!
                item = F.layer_norm(
                    item.view(-1, self.hidden_size),
                    (self.hidden_size,),
                    ln_post_w,
                    ln_post_b,
                    self.ln_post.eps,
                ).to(dtype).view(1, -1, self.hidden_size)
            else:
                item = self.ln_post(item.view(-1, self.hidden_size)).view(
                    1, -1, self.hidden_size
                )
            chunk_features.append(
                self._pixel_shuffle_downsample(item, grid_height, grid_width).squeeze(0)
            )
        return chunk_features

    def _patched_forward(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        device = self.conv1_linear.weight.device
        dtype = self.conv1_linear.weight.dtype
        has_sparse_layers = any(
            layer_type != "full_attention" for layer_type in self.layer_types
        )

        grids = [
            (int(grid_height), int(grid_width))
            for num_groups, grid_height, grid_width in grid_thw.tolist()
            for _ in range(int(num_groups))
        ]
        num_layers = len(self.transformer)
        fp32_tail_start = (
            max(0, num_layers - safe_tail_layers)
            if dtype == torch.float16
            else num_layers
        )
        ln_post_w = self.ln_post.weight.float() if self.ln_post.weight is not None else None
        ln_post_b = self.ln_post.bias.float() if self.ln_post.bias is not None else None

        # Micro-batch independent temporal groups by patch budget so long videos
        # (e.g. 32K-token / 128-group dummy profile or multi-frame clips) never blow
        # 21.5 GiB 310P3 NPUWorkspaceAllocator on [131072, 8960] FP16 MLP buffers.
        # Because each group has isolated global/sparse attention spans, chunking
        # across groups is mathematically bit-exact.
        chunk_budget = max(
            1,
            int(getattr(self, "_muse_max_patches_per_chunk", max_patches_per_chunk)),
        )
        features: list[torch.Tensor] = []
        patch_offset = 0
        idx = 0
        total_groups = len(grids)
        while idx < total_groups:
            chunk_grids: list[tuple[int, int]] = []
            chunk_patches = 0
            while idx < total_groups:
                gh, gw = grids[idx]
                g_patches = gh * gw
                if chunk_grids and chunk_patches + g_patches > chunk_budget:
                    break
                chunk_grids.append((gh, gw))
                chunk_patches += g_patches
                idx += 1
            chunk_pv = pixel_values[patch_offset : patch_offset + chunk_patches]
            patch_offset += chunk_patches
            features.extend(
                _run_group_chunk(
                    self,
                    chunk_pv,
                    chunk_grids,
                    device=device,
                    dtype=dtype,
                    has_sparse_layers=has_sparse_layers,
                    fp32_tail_start=fp32_tail_start,
                    ln_post_w=ln_post_w,
                    ln_post_b=ln_post_b,
                )
            )
        return torch.cat(features)

    enc_cls.__init__ = _patched_init
    enc_cls._get_sparse_permutation = _patched_get_sparse_permutation
    enc_cls._make_2d_rope = _patched_make_2d_rope
    enc_cls._get_pos_emb = _patched_get_pos_emb
    enc_cls._pixel_shuffle_downsample = _patched_pixel_shuffle_downsample
    enc_cls._get_attention_metadata = _patched_get_attention_metadata
    enc_cls.forward = _patched_forward
    enc_cls._muse_310p_vit_patched = True


def patch_mm_encoder_attention_310(module: Any) -> None:
    """Eliminate 50 redundant NPU->CPU D2H ``cu_seqlens`` syncs in ``AscendMMEncoderAttention310``."""
    attn_cls = getattr(module, "AscendMMEncoderAttention310", None)
    if attn_cls is None or getattr(attn_cls, "_muse_310p_seqlen_patched", False):
        return

    import einops
    import torch
    import torch.nn.functional as F
    import torch_npu

    max_pad_size = getattr(module, "MAX_PAD_SIZE", 128)

    def _patched_forward_oot(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
    ):
        del max_seqlen
        bsz, q_len = query.size()[:2]
        kv_len = key.size(1)
        is_reshaped = query.dim() == 4

        if sequence_lengths is not None:
            seq_lens_cpu = (
                sequence_lengths
                if sequence_lengths.device.type == "cpu"
                else sequence_lengths.to("cpu")
            )
            if seq_lens_cpu.dtype != torch.int32:
                seq_lens_cpu = seq_lens_cpu.to(torch.int32)
        else:
            if cu_seqlens is None:
                cu_seqlens = torch.arange(
                    0, (bsz + 1) * q_len, step=q_len, dtype=torch.int32, device="cpu"
                )
            seq_lens_cpu = (
                torch.diff(cu_seqlens)
                if cu_seqlens.device.type == "cpu"
                else torch.diff(cu_seqlens).to("cpu")
            )

        q, k, v = self._reshape_qkv_to_3d(query, key, value, bsz, q_len, kv_len)

        if self.enable_pad:
            origin_shape = q.shape[-1]
            pad_len = max_pad_size - origin_shape
            q = F.pad(q, (0, pad_len), mode="constant", value=0)
            k = F.pad(k, (0, pad_len), mode="constant", value=0)
            v = F.pad(v, (0, pad_len), mode="constant", value=0)

        context_layer = torch.empty_like(q)
        if self.support_approximate_calculation:
            torch_npu._npu_flash_attention_unpad_v2(
                query=q,
                key=k,
                value=v,
                seq_len=seq_lens_cpu,
                scale_value=self.scale_value,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                out=context_layer,
                kernel_type=2,
            )
        else:
            torch_npu._npu_flash_attention_unpad(
                query=q,
                key=k,
                value=v,
                seq_len=seq_lens_cpu,
                scale_value=self.scale_value,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                out=context_layer,
            )

        if self.enable_pad:
            context_layer = context_layer[..., :origin_shape]

        if is_reshaped:
            return einops.rearrange(
                context_layer, "(b s) h d -> b s h d", b=bsz
            ).contiguous()
        return einops.rearrange(
            context_layer, "(b s) h d -> b s (h d)", b=bsz
        ).contiguous()

    attn_cls.forward_oot = _patched_forward_oot
    attn_cls._muse_310p_seqlen_patched = True


def install() -> None:
    """Register lazy 310P3 multimodal/ViT-G/14 hooks via ``register_muse_glimmer_310p``."""
    global _INSTALLED
    if _INSTALLED:
        return
    from register_muse_glimmer_310p import on_module_imported

    on_module_imported("vllm.model_executor.models.muse_glimmer", patch_vision_encoder)
    on_module_imported(
        "vllm_ascend._310p.ops.mm_encoder_attention",
        patch_mm_encoder_attention_310,
    )
    _INSTALLED = True
