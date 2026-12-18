# SPDX-License-Identifier: Apache-2.0
"""Optimized DFlash2 5-Layer Block-Diffusion Speculator for Qwen3.8-27B on Ascend 310P3
(``vllm-ascend:v0.34.0rc1-310p`` Worker V2 / ``NPUModelRunner310V2``).

Key optimizations over baseline ``shm_hccl/dflash2_310p.py``:
1. **Native Ascend C++ (dav-m200) Fused Kernels** (``QWEN38_DFLASH2_ASCENDC=1``):
   - ``dflash2_grouped_conv_prepare_310p_kernel``: 8-core FP32 UB 2-tap grouped conv
     with optional fused symmetric INT8 DynamicQuant directly into ``qkv_proj`` and
     ``gate_up_proj`` (6.8-7.5x faster than PyTorch; saves >3 ms/step!).
   - ``dflash2_grouped_conv_finish_add_norm_310p_kernel``: 8-core FP32 UB fused
     ``in_scale * x`` + 2-tap grouped conv (side=1) + FP32 residual add + FP32 RMSNorm
     -> FP16 normed output (preserves 100% FP32 residual precision; eliminates 150+ ops).
   - ``dflash2_swiglu_quant_310p_kernel``: 8-core FP32 UB ``silu(gate) * up`` -> direct
     per-token INT8 DynamicQuant with full FP32 dynamic range (or scaled FP16).
   - ``dflash2_selector_walk_310p_kernel``: single-launch NPU 7-step CandidateSelector
     bigram path walk (replaces ~35 PyTorch kernels + 7-step Python loop; zero D2H sync).
2. **Selective W8A8_DYNAMIC Quantization** (``QWEN38_DFLASH2_W8A8_MODE``:
   ``"fp16"`` [default, 100% lossless] | ``"mlp"`` | ``"selective"``):
   - ``"fp16"`` (default): All 5 layers stay FP16 with Ascend C++ fused conv/norm/SwiGLU
     (``cos = 0.99993`` vs baseline, zero acceptance loss).
   - ``"mlp"``: Quantizes ONLY the 5 layers' large MLP projections (``gate_up_proj``,
     ``down_proj`` = 72% of layer weights) to per-channel symmetric INT8 FRACTAL_NZ while
     keeping ``qkv_proj``, ``o_proj``, ``kernel_projection``, ``fc``, ``fused_ctx_kv_proj``,
     ``CandidateSelector``, all RMSNorms, and the FP32 residual stream in FP16/FP32
     (4-card TP=4 ``cos = 0.9966``, ``100%`` top-1 match at B=1/B=2, extra ``-1.4 ms`` B=1 /
     ``-4.8 ms`` B=8).
   - ``"selective"``: Also quantizes ``qkv_proj`` and ``o_proj`` (opt-in only).
3. **Zero-Copy Contiguous Ring-KV ACLGraphs & Zero-Sync Replay**:
   - Captures zero-copy ACLGraphs for ``B in {1, 2, 4, 8}`` when active ring slots are
     contiguous ``0..B-1`` (eliminating 42-84 MB/step ``index_select`` copies at B=4/8!).
   - Removes the blocking ``current_stream().synchronize()`` + ``.clone()`` after
     ``graph.replay()``.
4. **NPU-Resident ``SparseDraftProbs`` Alignment**:
   - Maintains static ``[max_slots, S, K]`` NPU buffers keyed by vLLM ``req_idx`` so
     ``sampling_27b_310p.py`` verifies drafts with 100% lossless ``SparseDraftProbs``
     at ``T=0.6`` / ``T=1.0`` / ``T=0.3`` with zero CPU sync.
5. **PR #23211 Deferred ``postprocess_sampled()``** (``QWEN38_ASYNC_DFLASH2=1``):
   - Updates ``req_states.last_sampled_tokens`` on NPU via single-launch
     ``dflash2_update_last_sampled_tokens_310p_kernel`` and overlaps CPU
     ``postprocess_sampled()`` bookkeeping with NPU execution of the DFlash2 ACLGraph!
"""

from __future__ import annotations

import functools
import importlib
import importlib.abc
import json
import logging
import os
import sys
import types
from collections.abc import Callable
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import numpy as np

try:
    from qwen38_v2.patches.sampling_27b_310p import (
        SparseDraftProbs,
        _get_req_cpu_rng,
        _get_staging_ring,
        get_dflash2_ascendc_lib,
    )
except ModuleNotFoundError:
    from sampling_27b_310p import (  # type: ignore[no-redef]
        SparseDraftProbs,
        _get_req_cpu_rng,
        _get_staging_ring,
        get_dflash2_ascendc_lib,
    )

try:
    from qwen38_v2.patches.suffix_decoding_27b import (
        SuffixDrafter310P,
        SuffixProposal,
        is_suffix_decoding_enabled,
        resolve_valid_token_len,
    )
except ModuleNotFoundError:
    from suffix_decoding_27b import (  # type: ignore[no-redef]
        SuffixDrafter310P,
        SuffixProposal,
        is_suffix_decoding_enabled,
        resolve_valid_token_len,
    )

logger = logging.getLogger(__name__)

_INSTALLED = False
_HOOK_FINDER: "_DFlash2PostImportFinder | None" = None
_ASYNC_DFLASH2_COMMIT: ContextVar[Callable[[], None] | None] = ContextVar(
    "qwen38_310p_async_dflash2_commit",
    default=None,
)
_SAMPLING_EPS = 1e-5
_DRAFT_PREFIX = None


# ---------------------------------------------------------------------------
# Lazy sys.meta_path import hook machinery
# ---------------------------------------------------------------------------


class _DFlash2PostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any, fullname: str, finder: "_DFlash2PostImportFinder") -> None:
        self._orig_loader = orig_loader
        self._fullname = fullname
        self._finder = finder

    def create_module(self, spec):
        if hasattr(self._orig_loader, "create_module"):
            return self._orig_loader.create_module(spec)
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        self._orig_loader.exec_module(module)
        for cb in self._finder.consume(self._fullname):
            cb(module)


class _DFlash2PostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._callbacks: dict[str, list[Callable[[types.ModuleType], None]]] = {}
        self._in_progress: set[str] = set()

    def register(self, fullname: str, cb: Callable[[types.ModuleType], None]) -> None:
        self._callbacks.setdefault(fullname, []).append(cb)

    def consume(self, fullname: str) -> list[Callable[[types.ModuleType], None]]:
        return self._callbacks.pop(fullname, [])

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname not in self._callbacks or fullname in self._in_progress:
            return None
        self._in_progress.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _DFlash2PostImportLoader(spec.loader, fullname, self)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


def _on_module_imported(fullname: str, cb: Callable[[types.ModuleType], None]) -> None:
    global _HOOK_FINDER
    mod = sys.modules.get(fullname)
    if mod is not None:
        cb(mod)
        return
    if _HOOK_FINDER is None:
        _HOOK_FINDER = _DFlash2PostImportFinder()
        sys.meta_path.insert(0, _HOOK_FINDER)
    _HOOK_FINDER.register(fullname, cb)


# ---------------------------------------------------------------------------
# Tensor helpers (lazy torch/torch_npu imports)
# ---------------------------------------------------------------------------


def _context_token_indices(
    ctx_slices: list[tuple[int, int, int]], num_tokens: int, device: Any, use_views: bool,
) -> Any:
    """Select scheduled token rows for ring KV projection, not request slots.

    Rows for concurrent requests can be adjacent even if their slots are
    reversed or scattered. A single basic slice then replaces B aranges, a
    cat and advanced indexing of positions and each TP-local auxiliary layer.
    Keep the original gather for holes left by chunked/windowed prefill.
    """
    start, stop = ctx_slices[0][1], ctx_slices[-1][2]
    if len(ctx_slices) == 1 and start == 0 and stop == num_tokens:
        return None  # Existing single-request fast path, also trims graph padding.
    if use_views and all(
        ctx_slices[i - 1][2] == ctx_slices[i][1] for i in range(1, len(ctx_slices))
    ):
        return slice(start, stop)

    import torch

    return torch.cat([
        torch.arange(lo, hi, dtype=torch.int64, device=device) for _, lo, hi in ctx_slices
    ])


def _maybe_trans_nz(t: Any) -> Any:
    import torch_npu
    return torch_npu.npu_format_cast(t.contiguous(), 29)


def _quantize_per_channel_sym(w_f32: Any) -> tuple[Any, Any]:
    import torch

    max_abs = w_f32.abs().amax(dim=1).clamp(min=1e-8)
    scale = (max_abs / 127.0).to(torch.float32)
    q = torch.clamp(torch.round(w_f32 / scale.unsqueeze(1)), -127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def _npu_rms_norm(x: Any, weight: Any, eps: float) -> Any:
    import torch_npu

    orig_shape = x.shape
    out, _ = torch_npu.npu_rms_norm(x.reshape(-1, orig_shape[-1]), weight, eps)
    return out.view(orig_shape)


def _apply_rope_neox(x: Any, cos: Any, sin: Any) -> Any:
    import torch

    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos + rotated * sin).to(x.dtype)


def _grouped_conv_taps2_pt(
    hidden_states: Any,
    delta: Any,
    base0: Any,
    base1: Any,
    block_size: int,
    num_groups: int,
    group_size: int,
    work_dtype: Any,
) -> Any:
    import torch

    out_dtype = hidden_states.dtype
    n = hidden_states.shape[0]
    b = n // block_size
    x = hidden_states.to(work_dtype).view(b, block_size, num_groups, group_size)
    d = delta.to(work_dtype).view(b, block_size, 2, num_groups, 1)
    out0 = (base0 + d[:, :, 0]) * x
    out1 = (base1 + d[:, 1:, 1]) * x[:, :-1]
    out = torch.cat((out0[:, :1], out0[:, 1:] + out1), dim=1)
    return out.reshape(n, num_groups * group_size).to(out_dtype)


# ---------------------------------------------------------------------------
# DFlash2 Optimized Model Modules (Selective W8A8 + Ascend C++ Fused Kernels)
# ---------------------------------------------------------------------------


def _gather_candidate_topk(
    local_vals: Any,
    local_ids: Any,
    k: int,
    vocab_start: int,
    shard_span: int,
    tp_group: Any,
    via_i32: bool,
) -> tuple[Any, Any]:
    """Gather per-rank Top-K candidates across TP ranks preserving exact dtypes and order."""
    import torch

    if tp_group.world_size <= 1:
        return local_vals.to(torch.float32), local_ids.to(torch.int64)

    # Native i64 <-> f32 can dispatch to AI_CPU even for 7x16 integers.
    # Token IDs in this vocabulary (including shard padding) fit exactly
    # in both i32 and f32. Do not narrow the logits or any probabilities.
    via_i32 = via_i32 and 0 <= vocab_start and vocab_start + shard_span <= 2**24
    local_ids_work = local_ids.to(torch.int32) if via_i32 else local_ids.to(torch.int64)
    packed = torch.cat((local_vals.to(torch.float32), local_ids_work.to(torch.float32)), dim=-1)
    rows = local_vals.shape[0]
    gathered = tp_group.all_gather(packed, dim=0).view(tp_group.world_size, rows, 2 * k)
    g_vals = gathered[:, :, :k].permute(1, 0, 2).reshape(rows, tp_group.world_size * k)
    g_ids = gathered[:, :, k:].permute(1, 0, 2).reshape(rows, tp_group.world_size * k)
    if via_i32:
        g_ids = g_ids.to(torch.int32)
    g_ids = g_ids.to(torch.int64)
    unary_vals, top_sel = torch.topk(g_vals, k=k, dim=-1)
    return unary_vals, g_ids.gather(-1, top_sel)


def _candidate_topk(logits: Any, k: int, vocab_start: int, tp_group: Any, via_i32: bool) -> tuple[Any, Any]:
    """Keep TP payload, top-k order and returned dtypes unchanged on 310P."""
    import torch

    local_vals, local_idx = torch.topk(logits, k=k, dim=-1)
    local_ids = local_idx.to(torch.int64) + vocab_start
    return _gather_candidate_topk(local_vals, local_ids, k, vocab_start, logits.shape[-1], tp_group, via_i32)


def _parse_vocab_prune_budget(env_val: str | None = None, default_budget: int = 48000) -> int:
    raw = (os.getenv("QWEN38_DFLASH2_VOCAB_PRUNE", "0") if env_val is None else env_val).strip().lower()
    if raw in ("", "0", "false", "no", "off"):
        return 0
    if raw in ("1", "true", "yes", "on", "auto"):
        return default_budget
    try:
        val = int(raw)
    except ValueError:
        return 0
    return max(0, val)


def _build_linear_310p():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch_npu
    from vllm.distributed.parallel_state import get_tp_group

    class _LinearOpt310P(nn.Module):
        def __init__(
            self,
            weight_f32: torch.Tensor,
            weight_scale: torch.Tensor | None = None,
            *,
            quantize_w8a8: bool = False,
            all_reduce: bool = False,
            out_scale: float = 1.0,
        ) -> None:
            super().__init__()
            self.all_reduce = all_reduce
            self.out_scale = float(out_scale)
            if weight_scale is not None:
                self.is_w8a8 = True
                w_nz = _maybe_trans_nz(weight_f32.to(torch.int8)).transpose(0, 1)
                ws = weight_scale.to(torch.float32).flatten().contiguous()
                if self.out_scale != 1.0:
                    ws = (ws / self.out_scale).contiguous()
                self.register_buffer("weight", w_nz, persistent=False)
                self.register_buffer("weight_scale", ws, persistent=False)
            elif quantize_w8a8:
                self.is_w8a8 = True
                q, s = _quantize_per_channel_sym(weight_f32.to(torch.float32))
                w_nz = _maybe_trans_nz(q).transpose(0, 1)
                ws = (s / self.out_scale).contiguous() if self.out_scale != 1.0 else s
                self.register_buffer("weight", w_nz, persistent=False)
                self.register_buffer("weight_scale", ws, persistent=False)
            else:
                self.is_w8a8 = False
                w = weight_f32.to(torch.float32)
                if self.out_scale != 1.0:
                    w = w / self.out_scale
                self.register_buffer("weight", _maybe_trans_nz(w.to(torch.float16).contiguous()), persistent=False)
                self.weight_scale = None

        def forward_fp16_raw(self, x_2d: torch.Tensor) -> torch.Tensor:
            if self.is_w8a8:
                qx, ps = torch_npu.npu_dynamic_quant(x_2d)
                out = torch_npu.npu_quant_matmul(
                    qx, self.weight, self.weight_scale, pertoken_scale=ps, output_dtype=torch.float16
                )
            else:
                out = F.linear(x_2d, self.weight)
            if self.all_reduce:
                tp_group = get_tp_group()
                if tp_group.world_size > 1:
                    out = tp_group.all_reduce(out)
            return out

        def forward_prequant_raw(self, qx: torch.Tensor, ps: torch.Tensor) -> torch.Tensor:
            out = torch_npu.npu_quant_matmul(
                qx, self.weight, self.weight_scale, pertoken_scale=ps, output_dtype=torch.float16
            )
            if self.all_reduce:
                tp_group = get_tp_group()
                if tp_group.world_size > 1:
                    out = tp_group.all_reduce(out)
            return out

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            x_2d = x.reshape(-1, orig_shape[-1])
            if x_2d.shape[0] == 0:
                out_dim = self.weight_scale.shape[0] if self.is_w8a8 else self.weight.shape[0]
                out_dt = torch.float32 if self.out_scale != 1.0 else x.dtype
                return torch.empty((*orig_shape[:-1], out_dim), dtype=out_dt, device=x.device)
            out = self.forward_fp16_raw(x_2d)
            if self.out_scale != 1.0:
                out = out.to(torch.float32) * self.out_scale
            return out.view(*orig_shape[:-1], out.shape[-1])

    return _LinearOpt310P


def _load_dflash2_config(model_dir: Path) -> dict:
    """Read native and Speculators layouts without executing checkpoint code."""
    with (model_dir / "config.json").open() as f:
        cfg = json.load(f)
    if cfg.get("speculators_model_type") == "dflash2":
        target = cfg["speculators_config"]["verifier"]["name_or_path"]
        if target != "Qwen/Qwen3.8-27B" or cfg.get("sample_from_anchor", False):
            raise ValueError(f"Unsupported DFlash2 verifier or anchor policy: {target}")
        dc = {key: cfg[key] for key in (
            "block_size", "mask_token_id", "conv_kernel_size", "conv_group_size",
            "selector_rank", "selector_top_k",
        )}
        dc["target_layer_ids"] = cfg["aux_hidden_state_layer_ids"]
        cfg = {**cfg["transformer_layer_config"], "vocab_size": cfg["draft_vocab_size"], "dflash_config": dc}
    if "dflash_config" not in cfg:
        raise ValueError(f"Not a DFlash2 checkpoint: {model_dir}")
    if cfg["dflash_config"]["block_size"] != 8:
        raise ValueError("310P DFlash2 requires an 8-token block (7 draft tokens)")
    return cfg


class DFlash2ModelOpt310P:
    """5-layer DFlash2 block-diffusion model + CandidateSelector with Ascend C++ fusion."""

    def modules(self):
        return iter(())

    def parameters(self, recurse: bool = True):
        del recurse
        return iter(())

    def __init__(
        self,
        model_dir: str | Path,
        device: Any,
        embed_tokens: Any,
        lm_head: Any,
        *,
        w8a8_mode: str | None = None,
        use_ascendc: bool | None = None,
    ) -> None:
        import torch
        import torch.nn as nn
        from safetensors.torch import load_file
        from vllm.distributed.parallel_state import get_tp_group

        self.model_dir = Path(model_dir)
        self.device = device
        self.embed_tokens = embed_tokens
        self.lm_head = lm_head

        if w8a8_mode is None:
            w8a8_mode = os.getenv("QWEN38_DFLASH2_W8A8_MODE", "fp16").strip().lower()
        self.w8a8_mode = w8a8_mode
        if use_ascendc is None:
            use_ascendc = os.getenv("QWEN38_DFLASH2_ASCENDC", "1").strip().lower() not in ("0", "false", "no", "off")
        self.asc_lib = get_dflash2_ascendc_lib() if use_ascendc else None

        self.config = _load_dflash2_config(self.model_dir)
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
        self.num_groups = self.hidden_size // self.conv_group_size
        self.selector_rank = int(dc["selector_rank"])
        self.selector_top_k = int(dc["selector_top_k"])
        self._cast_ids_via_i32 = os.getenv("QWEN38_DFLASH2_ID_CAST", "0") == "1" and self.vocab_size <= 2**24
        self.target_layer_ids = [int(x) for x in dc["target_layer_ids"]]
        # Qwen3_5Model (Qwen3NextModel) uses 1-based layer_idx + 1
        self.aux_hidden_state_layers = tuple(x + 1 for x in self.target_layer_ids)
        self.input_embedding_scale = float(dc.get("input_embedding_scale", 1.0))
        self.output_multiplier = float(dc.get("output_multiplier", 1.0))
        softcap = float(dc.get("final_logit_softcapping") or 0.0)
        self.logit_softcap = softcap if softcap > 0 else None

        rope_params = self.config.get("rope_parameters", {})
        self._init_dummy_modules = ()
        self.rope_theta = float(rope_params.get("rope_theta", self.config.get("rope_theta", 10000000.0)))
        self.inv_freq = (
            1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        ).to(device)

        tp_group = get_tp_group()
        self.tp_rank = tp_group.rank_in_group
        self.tp_size = tp_group.world_size
        self.num_q_heads = self.total_q_heads // self.tp_size
        self.num_kv_heads = self.total_kv_heads // self.tp_size
        self.q_size = self.num_q_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.gqa_group = self.num_q_heads // self.num_kv_heads
        self.scaling = float(self.head_dim ** -0.5)

        raw = load_file(str(self.model_dir / "model.safetensors"), device="cpu")
        weights: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            nk = k[6:] if k.startswith("model.") else k
            weights[nk] = v
        del raw

        LinearCls = _build_linear_310p()

        def _to_dev(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
            if t.dtype == torch.bfloat16:
                t = t.to(torch.float32)
            if dtype is not None:
                return t.to(device=device, dtype=dtype).contiguous()
            return t.to(device).contiguous()

        # fc stays FP16 (quality redline: never quantize fc!)
        fc_w = weights["fc.weight"]
        fc_s = weights.get("fc.weight_scale")
        self.fc_in_total = fc_w.shape[1]
        self.fc_in_shard = self.fc_in_total // self.tp_size
        c0 = self.tp_rank * self.fc_in_shard
        c1 = c0 + self.fc_in_shard
        self.fc = LinearCls(
            _to_dev(fc_w[:, c0:c1]),
            _to_dev(fc_s) if fc_s is not None else None,
            quantize_w8a8=False,
            all_reduce=True,
            out_scale=256.0,
        )
        self._aux_slices: list[tuple[int, int, int]] = []
        pos = 0
        for idx in range(len(self.target_layer_ids)):
            lo = max(c0, pos)
            hi = min(c1, pos + self.hidden_size)
            if hi > lo:
                self._aux_slices.append((idx, lo - pos, hi - pos))
            pos += self.hidden_size

        self.hidden_norm_w = _to_dev(weights["hidden_norm.weight"], torch.float32)
        self.norm_w = _to_dev(weights["norm.weight"], torch.float32)

        w8_attn = self.w8a8_mode in ("selective", "selective_kp")
        w8_mlp = self.w8a8_mode in ("mlp", "selective", "selective_kp")
        w8_kp = self.w8a8_mode in ("selective_kp",)
        self.w8_main = w8_mlp

        self.layers = nn.ModuleList()
        raw_kv_ws: list[torch.Tensor] = []
        raw_kv_ss: list[torch.Tensor | None] = []
        for i in range(self.num_layers):
            p = f"layers.{i}."

            def _g(name: str) -> torch.Tensor:
                return _to_dev(weights[p + name], torch.float32)

            def _gs(name: str) -> torch.Tensor | None:
                t = weights.get(p + name + "_scale")
                return _to_dev(t, torch.float32) if t is not None else None

            def _sc(name: str) -> tuple[torch.Tensor, torch.Tensor | None]:
                w = _g(name)
                s = _gs(name)
                ch = w.shape[0] // self.tp_size
                return w[self.tp_rank * ch : (self.tp_rank + 1) * ch].contiguous(), (
                    s[self.tp_rank * ch : (self.tp_rank + 1) * ch].contiguous() if s is not None else None
                )

            def _sr(name: str) -> tuple[torch.Tensor, torch.Tensor | None]:
                w = _g(name)
                s = _gs(name)
                ch = w.shape[1] // self.tp_size
                return w[:, self.tp_rank * ch : (self.tp_rank + 1) * ch].contiguous(), s

            lyr = nn.Module()
            qw, qs = _sc("self_attn.q_proj.weight")
            kw, ks = _sc("self_attn.k_proj.weight")
            vw, vs = _sc("self_attn.v_proj.weight")
            qkv_w = torch.cat((qw, kw, vw), dim=0)
            qkv_s = torch.cat((qs, ks, vs), dim=0) if (qs is not None and ks is not None and vs is not None) else None
            raw_kv_ws.append(torch.cat((kw, vw), dim=0))
            raw_kv_ss.append(torch.cat((ks, vs), dim=0) if (ks is not None and vs is not None) else None)

            lyr.qkv_proj = LinearCls(qkv_w, qkv_s, quantize_w8a8=w8_attn, all_reduce=False)
            ow, os_ = _sr("self_attn.o_proj.weight")
            lyr.o_proj = LinearCls(ow, os_, quantize_w8a8=w8_attn, all_reduce=True, out_scale=64.0)

            gw, gs = _sc("mlp.gate_proj.weight")
            uw, us = _sc("mlp.up_proj.weight")
            gu_w = torch.cat((gw, uw), dim=0)
            gu_s = torch.cat((gs, us), dim=0) if (gs is not None and us is not None) else None
            lyr.gate_up_proj = LinearCls(gu_w, gu_s, quantize_w8a8=w8_mlp, all_reduce=False)
            dw, ds = _sr("mlp.down_proj.weight")
            # Preserve 1024x dynamic range (64 * 16) in FP16 output of down_proj!
            down_out_scale = 1024.0 if w8_mlp else 64.0
            lyr.down_proj = LinearCls(dw, ds, quantize_w8a8=w8_mlp, all_reduce=True, out_scale=down_out_scale)

            lyr.attn_kp = LinearCls(
                _g("attention_conv.kernel_projection.weight"),
                _gs("attention_conv.kernel_projection.weight"),
                quantize_w8a8=w8_kp,
                all_reduce=False,
            )
            lyr.mlp_kp = LinearCls(
                _g("mlp_conv.kernel_projection.weight"),
                _gs("mlp_conv.kernel_projection.weight"),
                quantize_w8a8=w8_kp,
                all_reduce=False,
            )

            lyr.in_ln_w = _g("input_layernorm.weight")
            lyr.post_ln_w = _g("post_attention_layernorm.weight")
            lyr.q_norm_w = _g("self_attn.q_norm.weight").to(torch.float16).contiguous()
            lyr.k_norm_w = _g("self_attn.k_norm.weight").to(torch.float16).contiguous()

            abk = _g("attention_conv.base_kernel")
            mbk = _g("mlp_conv.base_kernel")
            lyr.a_p0_f32 = abk[0, 0].contiguous()
            lyr.a_p1_f32 = abk[0, 1].contiguous()
            lyr.a_f0_f32 = abk[1, 0].contiguous()
            lyr.a_f1_f32 = abk[1, 1].contiguous()
            lyr.m_p0_f32 = mbk[0, 0].contiguous()
            lyr.m_p1_f32 = mbk[0, 1].contiguous()
            lyr.m_f0_f32 = mbk[1, 0].contiguous()
            lyr.m_f1_f32 = mbk[1, 1].contiguous()

            lyr.a_p0_h = abk[0, 0].view(1, 1, self.num_groups, self.conv_group_size).to(torch.float16).contiguous()
            lyr.a_p1_h = abk[0, 1].view(1, 1, self.num_groups, self.conv_group_size).to(torch.float16).contiguous()
            lyr.a_f0_4d = abk[1, 0].view(1, 1, self.num_groups, self.conv_group_size).contiguous()
            lyr.a_f1_4d = abk[1, 1].view(1, 1, self.num_groups, self.conv_group_size).contiguous()
            lyr.m_p0_h = mbk[0, 0].view(1, 1, self.num_groups, self.conv_group_size).to(torch.float16).contiguous()
            lyr.m_p1_h = mbk[0, 1].view(1, 1, self.num_groups, self.conv_group_size).to(torch.float16).contiguous()
            lyr.m_f0_4d = mbk[1, 0].view(1, 1, self.num_groups, self.conv_group_size).contiguous()
            lyr.m_f1_4d = mbk[1, 1].view(1, 1, self.num_groups, self.conv_group_size).contiguous()
            self.layers.append(lyr)

        # Fused context KV projection stays FP16 (high-precision context KV!)
        fused_kv_w = torch.cat(raw_kv_ws, dim=0)
        has_kv_s = all(s is not None for s in raw_kv_ss)
        fused_kv_s = torch.cat([s for s in raw_kv_ss if s is not None], dim=0) if has_kv_s else None
        self.fused_ctx_kv_proj = LinearCls(fused_kv_w, fused_kv_s, quantize_w8a8=False, all_reduce=False)
        del raw_kv_ws, raw_kv_ss

        # CandidateSelector stays FP16/FP32 (quality redline!)
        self.pred_codebook = _to_dev(weights["candidate_selector.predecessor_codebook"], torch.float16)
        self.succ_codebook = _to_dev(weights["candidate_selector.successor_codebook"], torch.float16)
        self.sel_hidden_proj_w = _to_dev(weights["candidate_selector.hidden_projection.weight"], torch.float32)
        del weights

        # Optional env-gated draft lm_head vocabulary pruning (Static Top-48K + Dynamic Context)
        self._vocab_prune_enabled = False
        self._init_pruned_lm_head()
        if hasattr(torch, "npu") and getattr(self.device, "type", None) == "npu":
            torch.npu.empty_cache()

        self._next_ln_ws = [self.layers[i + 1].in_ln_w for i in range(self.num_layers - 1)] + [self.norm_w]
        logger.info(
            "[DFlash2-Opt-310P] Loaded %s on TP %d/%d (mode=%s, ascendc=%s, layers=%d, block=%d, W=%d, K=%d, vocab_prune=%s)",
            self.model_dir, self.tp_rank, self.tp_size, self.w8a8_mode,
            self.asc_lib is not None, self.num_layers, self.block_size, self.sliding_window,
            self.selector_top_k, getattr(self, "_pruned_local_size", 0) if self._vocab_prune_enabled else "off",
        )

    def _init_pruned_lm_head(self, prune_budget: int | None = None) -> None:
        """Build balanced TP-local Static Top-48K compact lm_head + CPU dynamic row table."""
        import torch

        self._vocab_prune_enabled = False
        budget = _parse_vocab_prune_budget() if prune_budget is None else int(prune_budget)
        if budget <= 0 or self.lm_head is None:
            return
        w_raw = getattr(self.lm_head, "weight", None)
        if not isinstance(w_raw, torch.Tensor):
            return

        ws_raw = getattr(self.lm_head, "weight_scale", None)
        is_w8a8 = isinstance(ws_raw, torch.Tensor) and w_raw.dtype == torch.int8
        if is_w8a8:
            shard_width = int(ws_raw.numel())
        else:
            shard_width = int(w_raw.shape[0] if w_raw.shape[1] == self.hidden_size else w_raw.shape[1])

        shard_indices = getattr(self.lm_head, "shard_indices", None)
        if shard_indices is not None:
            num_pad = int(shard_indices.num_org_vocab_padding)
            vocab_start = int(shard_indices.org_vocab_start_index)
        else:
            vocab_start = self.tp_rank * shard_width
            num_pad = max(0, vocab_start + shard_width - self.vocab_size)
        valid_width = max(0, shard_width - num_pad)

        # Round per-rank static budget to 32 rows (exact FRACTAL_NZ INT8 & FP16 alignment)
        per_rank_target = max(self.selector_top_k, (budget + self.tp_size - 1) // self.tp_size)
        n_local = ((per_rank_target + 31) // 32) * 32
        if n_local >= valid_width or valid_width <= self.selector_top_k:
            return

        # Rank local tokens using trained CandidateSelector codebook energy + structural BPE priors
        g_end = min(self.vocab_size, vocab_start + valid_width)
        span = max(0, g_end - vocab_start)
        priority = torch.zeros(valid_width, dtype=torch.float32)
        if span > 0 and self.pred_codebook.shape[0] >= g_end and self.succ_codebook.shape[0] >= g_end:
            p_norm = self.pred_codebook[vocab_start:g_end].detach().to(device="cpu", dtype=torch.float32).norm(dim=-1)
            s_norm = self.succ_codebook[vocab_start:g_end].detach().to(device="cpu", dtype=torch.float32).norm(dim=-1)
            priority[:span] = p_norm + s_norm

        local_arange = torch.arange(valid_width, dtype=torch.int64)
        global_arange = local_arange + vocab_start
        # Deterministic BPE merge-order tie-breaker (earlier BPE rank preferred)
        priority = priority - local_arange.to(torch.float32) * 1e-5
        # Mandatory special/chat/tool/think control tail & mask_token_id
        special_tail = min(512, max(8, n_local // 8))
        special_floor = max(0, self.vocab_size - special_tail)
        priority = torch.where(global_arange == self.mask_token_id, priority + 2e6, priority)
        priority = torch.where(global_arange >= special_floor, priority + 1e6, priority)
        # Mandatory base bytes + top ASCII/code/JSON BPE merges on Rank 0
        ascii_cap = 4096 if self.vocab_size >= 16384 else min(32, max(8, n_local // 4))
        if vocab_start < ascii_cap:
            ascii_mask = global_arange < ascii_cap
            priority = torch.where(ascii_mask, priority + 1e5 - global_arange.to(torch.float32) * 1e-2, priority)
        # Mandatory top Chinese (CJK) single-char & high-freq BPE block [95600..104000)
        if self.vocab_size >= 150000 and vocab_start < 104000 and (vocab_start + valid_width) > 95600:
            cjk_mask = (global_arange >= 95600) & (global_arange < 104000)
            priority = torch.where(cjk_mask, priority + 1e5 - (global_arange - 95600).to(torch.float32) * 1e-2, priority)

        keep_local = torch.topk(priority, k=n_local, largest=True).indices.sort().values
        in_static = np.zeros(shard_width, dtype=bool)
        in_static[keep_local.numpy()] = True

        # Materialize ND [shard_width, hidden_size] once to slice static weights & build host dynamic table
        is_transposed = (
            w_raw.shape == (self.hidden_size, shard_width)
            and (shard_width != self.hidden_size or (w_raw.stride(0) == 1 and w_raw.stride(1) == self.hidden_size))
        )
        is_npu = getattr(w_raw.device, "type", "cpu") == "npu"
        if is_npu:
            import torch_npu
            fmt = int(torch_npu.get_npu_format(w_raw))
            if is_transposed:
                w_nk = torch_npu.npu_format_cast(w_raw.data.transpose(0, 1), 2) if fmt == 29 else w_raw.data.transpose(0, 1).contiguous()
            else:
                w_nk = torch_npu.npu_format_cast(w_raw.data, 2) if fmt == 29 else w_raw.data.contiguous()
        else:
            if is_transposed:
                w_nk = w_raw.data.transpose(0, 1).contiguous()
            else:
                w_nk = w_raw.data.contiguous()

        keep_dev = keep_local.to(device=w_nk.device, dtype=torch.int64)
        w_sub = w_nk.index_select(0, keep_dev).contiguous()
        bias_raw = getattr(self.lm_head, "bias", None)
        bias_sub = bias_raw.data.index_select(0, keep_dev).contiguous() if isinstance(bias_raw, torch.Tensor) else None
        bias_cpu = bias_raw.detach().to(device="cpu", dtype=torch.float32).contiguous() if isinstance(bias_raw, torch.Tensor) else None

        if is_w8a8:
            ws_full = ws_raw.data.to(torch.float32).flatten().contiguous()
            ws_sub = ws_full.index_select(0, keep_dev).contiguous()
            self._pruned_is_w8a8 = True
            self._pruned_weight = _maybe_trans_nz(w_sub).transpose(0, 1) if is_npu else w_sub
            self._pruned_weight_scale = ws_sub
            self._dyn_src_w_cpu = w_nk.detach().to("cpu").contiguous()
            self._dyn_src_ws_cpu = ws_full.detach().to("cpu").contiguous()
        else:
            w_sub_fp16 = w_sub.to(torch.float16).contiguous()
            self._pruned_is_w8a8 = False
            self._pruned_weight = _maybe_trans_nz(w_sub_fp16) if is_npu else w_sub_fp16
            self._pruned_weight_scale = None
            self._dyn_src_w_cpu = w_nk.detach().to(device="cpu", dtype=torch.float16).contiguous()
            self._dyn_src_ws_cpu = None

        del w_nk
        self._pruned_bias = bias_sub
        self._dyn_src_bias_cpu = bias_cpu
        self._pruned_vocab_start = vocab_start
        self._pruned_shard_width = shard_width
        self._pruned_valid_width = valid_width
        self._pruned_local_size = n_local
        self._pruned_in_static_np = in_static
        self._pruned_global_ids = (keep_local + vocab_start).to(device=self.device, dtype=torch.int64).contiguous()
        self._vocab_prune_enabled = True

    def extract_dynamic_lm_rows_cpu(self, local_ids: list[int] | np.ndarray) -> tuple[Any, np.ndarray]:
        """Materialize dequantized FP16 [M, hidden_size] rows & FP32 bias on CPU for dynamic context tokens."""
        import torch

        idx_t = torch.as_tensor(local_ids, dtype=torch.int64)
        if self._pruned_is_w8a8:
            w_i8 = self._dyn_src_w_cpu.index_select(0, idx_t).to(torch.float32)
            ws = self._dyn_src_ws_cpu.index_select(0, idx_t).unsqueeze(1)
            rows_fp16 = (w_i8 * ws).to(torch.float16).contiguous()
        else:
            rows_fp16 = self._dyn_src_w_cpu.index_select(0, idx_t).to(torch.float16).contiguous()
        if self._dyn_src_bias_cpu is not None:
            b_np = self._dyn_src_bias_cpu.index_select(0, idx_t).numpy().astype(np.float32, copy=True)
        else:
            b_np = np.zeros(int(idx_t.numel()), dtype=np.float32)
        return rows_fp16, b_np

    def _compute_cos_sin(self, positions: Any) -> tuple[Any, Any]:
        import torch

        freqs = positions.to(torch.float32).unsqueeze(-1) * self.inv_freq
        cos_h = torch.cos(freqs)
        sin_h = torch.sin(freqs)
        return torch.cat((cos_h, cos_h), dim=-1).to(torch.float16), torch.cat((sin_h, sin_h), dim=-1).to(torch.float16)

    def project_context_kv(
        self,
        aux_hidden_states: list[Any],
        context_positions: Any,
        token_indices: Any | None = None,
    ) -> tuple[Any, Any]:
        import torch

        if token_indices is not None:
            parts = [aux_hidden_states[idx][token_indices, s0:s1] for idx, s0, s1 in self._aux_slices]
        else:
            t_sel = context_positions.shape[0]
            parts = [aux_hidden_states[idx][:t_sel, s0:s1] for idx, s0, s1 in self._aux_slices]
        local_aux = torch.cat(parts, dim=-1).contiguous()
        return self._project_packed_context_kv(local_aux, context_positions)

    def _project_packed_context_kv(self, local_aux: Any, context_positions: Any) -> tuple[Any, Any]:
        import torch
        import torch_npu

        ctx = self.fc(local_aux)
        ctx = _npu_rms_norm(ctx, self.hidden_norm_w, self.rms_norm_eps).to(torch.float16)
        all_kv = self.fused_ctx_kv_proj(ctx)
        t_ctx = ctx.shape[0]
        l_cnt = self.num_layers
        all_kv = all_kv.view(t_ctx, l_cnt, 2, self.num_kv_heads, self.head_dim)
        cos, sin = self._compute_cos_sin(context_positions)
        k_normed = [
            _npu_rms_norm(all_kv[:, i, 0].contiguous(), lyr.k_norm_w, self.rms_norm_eps)
            for i, lyr in enumerate(self.layers)
        ]
        k_all = torch.stack(k_normed, dim=1).reshape(1, t_ctx, l_cnt * self.num_kv_heads, self.head_dim)
        total_h = l_cnt * self.num_kv_heads
        if self.head_dim in (64, 128) and total_h % 2 == 0:
            half_h = total_h // 2
            cos_4d = cos.view(1, t_ctx, 1, self.head_dim)
            sin_4d = sin.view(1, t_ctx, 1, self.head_dim)
            ka, kb = torch_npu.npu_apply_rotary_pos_emb(
                k_all[:, :, :half_h].contiguous(),
                k_all[:, :, half_h:].contiguous(),
                cos_4d,
                sin_4d,
                rotary_mode="half",
            )
            k_rot = torch.cat((ka, kb), dim=2).view(t_ctx, l_cnt, self.num_kv_heads, self.head_dim)
        else:
            k_rot = _apply_rope_neox(k_all.squeeze(0), cos.unsqueeze(1), sin.unsqueeze(1)).view(
                t_ctx, l_cnt, self.num_kv_heads, self.head_dim
            )
        all_k = k_rot.permute(1, 2, 0, 3).contiguous()
        all_v = all_kv[:, :, 1].permute(1, 2, 0, 3).contiguous()
        return all_k, all_v

    def _forward_layer_fused(
        self,
        lyr: Any,
        normed: Any,
        residual: Any,
        next_ln_w: Any,
        q_cos: Any,
        q_sin: Any,
        k_ctx: Any,
        v_ctx: Any,
        attn_mask_ctx: Any,
    ) -> tuple[Any, Any]:
        import torch
        import torch_npu

        n, h_dim = normed.shape
        b = k_ctx.shape[0]
        q_len = self.block_size
        w_len = k_ctx.shape[2]
        asc = self.asc_lib
        assert asc is not None

        a_coeffs = lyr.attn_kp(normed)
        # Always re-fetch .npu_stream right before ctypes launch to flush torch_npu's TaskQueue!
        stream = int(torch.npu.current_stream().npu_stream)
        if lyr.qkv_proj.is_w8a8:
            qx = torch.empty((n, h_dim), dtype=torch.int8, device=normed.device)
            ps = torch.empty((n,), dtype=torch.float32, device=normed.device)
            asc.launch_dflash2_grouped_conv_prepare_310p(
                stream, normed.data_ptr(), a_coeffs.data_ptr(),
                lyr.a_p0_f32.data_ptr(), lyr.a_p1_f32.data_ptr(),
                qx.data_ptr(), ps.data_ptr(), n, h_dim, q_len, 1,
            )
            qkv = lyr.qkv_proj.forward_prequant_raw(qx, ps)
        else:
            x_attn = torch.empty_like(normed)
            asc.launch_dflash2_grouped_conv_prepare_310p(
                stream, normed.data_ptr(), a_coeffs.data_ptr(),
                lyr.a_p0_f32.data_ptr(), lyr.a_p1_f32.data_ptr(),
                x_attn.data_ptr(), 0, n, h_dim, q_len, 0,
            )
            qkv = lyr.qkv_proj(x_attn)

        q, k_q, v_q = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        q = _npu_rms_norm(q.contiguous().view(b * q_len, self.num_q_heads, self.head_dim), lyr.q_norm_w, self.rms_norm_eps).view(b, q_len, self.num_q_heads, self.head_dim)
        k_q = _npu_rms_norm(k_q.contiguous().view(b * q_len, self.num_kv_heads, self.head_dim), lyr.k_norm_w, self.rms_norm_eps).view(b, q_len, self.num_kv_heads, self.head_dim)
        v_q = v_q.contiguous().view(b, q_len, self.num_kv_heads, self.head_dim)
        if self.head_dim in (64, 128):
            q, k_q = torch_npu.npu_apply_rotary_pos_emb(q, k_q, q_cos, q_sin, rotary_mode="half")
        else:
            q = _apply_rope_neox(q, q_cos, q_sin)
            k_q = _apply_rope_neox(k_q, q_cos, q_sin)

        q_g = (
            q.view(b, q_len, self.num_kv_heads, self.gqa_group, self.head_dim)
            .permute(0, 2, 3, 1, 4)
            .reshape(b, self.num_kv_heads, self.gqa_group * q_len, self.head_dim)
            * self.scaling
        )
        k_q_t = k_q.permute(0, 2, 1, 3)
        v_q_t = v_q.permute(0, 2, 1, 3)
        s_ctx = torch.matmul(q_g, k_ctx.transpose(-1, -2)) + attn_mask_ctx
        s_q = torch.matmul(q_g, k_q_t.transpose(-1, -2))
        probs = torch.softmax(torch.cat((s_ctx, s_q), dim=-1), dim=-1, dtype=torch.float32).to(torch.float16)
        attn_out = torch.matmul(probs[..., :w_len], v_ctx) + torch.matmul(probs[..., w_len:], v_q_t)
        attn_out = attn_out.view(b, self.num_kv_heads, self.gqa_group, q_len, self.head_dim).permute(0, 3, 1, 2, 4).reshape(n, self.q_size)

        o_fp16 = lyr.o_proj.forward_fp16_raw(attn_out)
        res_mid = torch.empty_like(residual)
        norm_mid = torch.empty_like(normed)
        stream = int(torch.npu.current_stream().npu_stream)
        asc.launch_dflash2_grouped_conv_finish_add_norm_310p(
            stream, o_fp16.data_ptr(), a_coeffs.data_ptr(),
            lyr.a_f0_f32.data_ptr(), lyr.a_f1_f32.data_ptr(),
            residual.data_ptr(), lyr.post_ln_w.data_ptr(),
            res_mid.data_ptr(), norm_mid.data_ptr(),
            n, h_dim, q_len, lyr.o_proj.out_scale, self.rms_norm_eps, 1,
        )

        m_coeffs = lyr.mlp_kp(norm_mid)
        stream = int(torch.npu.current_stream().npu_stream)
        if lyr.gate_up_proj.is_w8a8:
            qx2 = torch.empty((n, h_dim), dtype=torch.int8, device=normed.device)
            ps2 = torch.empty((n,), dtype=torch.float32, device=normed.device)
            asc.launch_dflash2_grouped_conv_prepare_310p(
                stream, norm_mid.data_ptr(), m_coeffs.data_ptr(),
                lyr.m_p0_f32.data_ptr(), lyr.m_p1_f32.data_ptr(),
                qx2.data_ptr(), ps2.data_ptr(), n, h_dim, q_len, 1,
            )
            gu = lyr.gate_up_proj.forward_prequant_raw(qx2, ps2)
        else:
            x_mlp = torch.empty_like(norm_mid)
            asc.launch_dflash2_grouped_conv_prepare_310p(
                stream, norm_mid.data_ptr(), m_coeffs.data_ptr(),
                lyr.m_p0_f32.data_ptr(), lyr.m_p1_f32.data_ptr(),
                x_mlp.data_ptr(), 0, n, h_dim, q_len, 0,
            )
            gu = lyr.gate_up_proj(x_mlp)

        inter = gu.shape[1] // 2
        stream = int(torch.npu.current_stream().npu_stream)
        if lyr.down_proj.is_w8a8:
            q_mid = torch.empty((n, inter), dtype=torch.int8, device=normed.device)
            ps_mid = torch.empty((n,), dtype=torch.float32, device=normed.device)
            asc.launch_dflash2_swiglu_quant_310p(
                stream, gu.data_ptr(), q_mid.data_ptr(), ps_mid.data_ptr(), n, inter, 1.0, 1,
            )
            d_fp16 = lyr.down_proj.forward_prequant_raw(q_mid, ps_mid)
            down_scale = lyr.down_proj.out_scale
        else:
            mid_fp16 = torch.empty((n, inter), dtype=torch.float16, device=normed.device)
            asc.launch_dflash2_swiglu_quant_310p(
                stream, gu.data_ptr(), mid_fp16.data_ptr(), 0, n, inter, 1.0 / 16.0, 0,
            )
            d_fp16 = lyr.down_proj.forward_fp16_raw(mid_fp16)
            down_scale = lyr.down_proj.out_scale * 16.0

        res_out = torch.empty_like(res_mid)
        norm_out = torch.empty_like(norm_mid)
        stream = int(torch.npu.current_stream().npu_stream)
        asc.launch_dflash2_grouped_conv_finish_add_norm_310p(
            stream, d_fp16.data_ptr(), m_coeffs.data_ptr(),
            lyr.m_f0_f32.data_ptr(), lyr.m_f1_f32.data_ptr(),
            res_mid.data_ptr(), next_ln_w.data_ptr(),
            res_out.data_ptr(), norm_out.data_ptr(),
            n, h_dim, q_len, down_scale, self.rms_norm_eps, 1,
        )
        return norm_out, res_out

    def forward_blocks(
        self,
        query_input_ids: Any,
        query_positions: Any,
        k_ctx_all: Any,
        v_ctx_all: Any,
        attn_mask_ctx: Any,
    ) -> Any:
        import torch
        import torch.nn.functional as F
        import torch_npu

        b, q_len = query_input_ids.shape
        hidden = self.embed_tokens(query_input_ids.reshape(-1))
        if self.input_embedding_scale != 1.0:
            hidden = hidden * self.input_embedding_scale

        q_cos, q_sin = self._compute_cos_sin(query_positions)
        q_cos = q_cos.unsqueeze(2)
        q_sin = q_sin.unsqueeze(2)

        if self.asc_lib is not None and self.conv_taps == 2 and self.conv_group_size == 16:
            residual = hidden.to(torch.float32)
            normed = _npu_rms_norm(residual, self.layers[0].in_ln_w, self.rms_norm_eps).to(torch.float16)
            for i, lyr in enumerate(self.layers):
                normed, residual = self._forward_layer_fused(
                    lyr, normed, residual, self._next_ln_ws[i],
                    q_cos, q_sin, k_ctx_all[:, i], v_ctx_all[:, i], attn_mask_ctx,
                )
            return normed.view(b, q_len, self.hidden_size)[:, 1:, :].contiguous()

        # PyTorch fallback path
        residual = None
        for i, lyr in enumerate(self.layers):
            residual = hidden.to(torch.float32) if residual is None else (residual + hidden)
            normed = _npu_rms_norm(residual, lyr.in_ln_w, self.rms_norm_eps).to(torch.float16)
            ac = lyr.attn_kp(normed).reshape(b * q_len, 2, 2, self.num_groups)
            x_attn = _grouped_conv_taps2_pt(normed, ac[:, 0], lyr.a_p0_h, lyr.a_p1_h, q_len, self.num_groups, self.conv_group_size, torch.float16)
            qkv = lyr.qkv_proj(x_attn)
            q, k_q, v_q = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
            q = _npu_rms_norm(q.contiguous().view(b * q_len, self.num_q_heads, self.head_dim), lyr.q_norm_w, self.rms_norm_eps).view(b, q_len, self.num_q_heads, self.head_dim)
            k_q = _npu_rms_norm(k_q.contiguous().view(b * q_len, self.num_kv_heads, self.head_dim), lyr.k_norm_w, self.rms_norm_eps).view(b, q_len, self.num_kv_heads, self.head_dim)
            v_q = v_q.contiguous().view(b, q_len, self.num_kv_heads, self.head_dim)
            if self.head_dim in (64, 128):
                q, k_q = torch_npu.npu_apply_rotary_pos_emb(q, k_q, q_cos, q_sin, rotary_mode="half")
            else:
                q = _apply_rope_neox(q, q_cos, q_sin)
                k_q = _apply_rope_neox(k_q, q_cos, q_sin)
            q_g = q.view(b, q_len, self.num_kv_heads, self.gqa_group, self.head_dim).permute(0, 2, 3, 1, 4).reshape(b, self.num_kv_heads, self.gqa_group * q_len, self.head_dim) * self.scaling
            k_ctx = k_ctx_all[:, i]
            v_ctx = v_ctx_all[:, i]
            w_len = k_ctx.shape[2]
            s_ctx = torch.matmul(q_g, k_ctx.transpose(-1, -2)) + attn_mask_ctx
            s_q = torch.matmul(q_g, k_q.permute(0, 2, 1, 3).transpose(-1, -2))
            probs = torch.softmax(torch.cat((s_ctx, s_q), dim=-1), dim=-1, dtype=torch.float32).to(torch.float16)
            attn_out = torch.matmul(probs[..., :w_len], v_ctx) + torch.matmul(probs[..., w_len:], v_q.permute(0, 2, 1, 3))
            attn_out = attn_out.view(b, self.num_kv_heads, self.gqa_group, q_len, self.head_dim).permute(0, 3, 1, 2, 4).reshape(b * q_len, self.q_size)
            attn_out = _grouped_conv_taps2_pt(lyr.o_proj(attn_out), ac[:, 1], lyr.a_f0_4d, lyr.a_f1_4d, q_len, self.num_groups, self.conv_group_size, torch.float32)

            residual = residual + attn_out
            normed = _npu_rms_norm(residual, lyr.post_ln_w, self.rms_norm_eps).to(torch.float16)
            mc = lyr.mlp_kp(normed).reshape(b * q_len, 2, 2, self.num_groups)
            x_mlp = _grouped_conv_taps2_pt(normed, mc[:, 0], lyr.m_p0_h, lyr.m_p1_h, q_len, self.num_groups, self.conv_group_size, torch.float16)
            gu = lyr.gate_up_proj(x_mlp)
            gate, up = gu.chunk(2, dim=-1)
            mid_fp16 = ((F.silu(gate.to(torch.float32)) * up.to(torch.float32)) * (1.0 / 16.0)).to(torch.float16)
            mlp_out = lyr.down_proj(mid_fp16) * 16.0
            hidden = _grouped_conv_taps2_pt(mlp_out, mc[:, 1], lyr.m_f0_4d, lyr.m_f1_4d, q_len, self.num_groups, self.conv_group_size, torch.float32)
        out = _npu_rms_norm(residual + hidden, self.norm_w, self.rms_norm_eps).to(torch.float16)
        return out.view(b, q_len, self.hidden_size)[:, 1:, :].contiguous()

    def _pruned_static_logits(self, flat_h: Any) -> Any:
        import torch
        import torch.nn.functional as F

        if self._pruned_is_w8a8:
            if getattr(flat_h.device, "type", "cpu") == "npu":
                import torch_npu

                qx, ps = torch_npu.npu_dynamic_quant(flat_h)
                out = torch_npu.npu_quant_matmul(
                    qx,
                    self._pruned_weight,
                    self._pruned_weight_scale,
                    pertoken_scale=ps,
                    bias=self._pruned_bias,
                    output_dtype=torch.float16,
                )
                return out
            # Exact symmetric per-token INT8 reference path for offline CPU unit tests
            hf = flat_h.to(torch.float32)
            ps = (hf.abs().amax(dim=-1).clamp(min=1e-8) / 127.0).to(torch.float32)
            qx = torch.clamp(torch.round(hf / ps.unsqueeze(1)), -127, 127).to(torch.int8)
            dots = torch.matmul(qx.to(torch.int32), self._pruned_weight.to(torch.int32).transpose(0, 1)).to(torch.float32)
            out = (dots * self._pruned_weight_scale.unsqueeze(0) * ps.unsqueeze(1)).to(torch.float16)
            if self._pruned_bias is not None:
                out = out + self._pruned_bias.to(out.dtype)
            return out
        return F.linear(flat_h, self._pruned_weight, self._pruned_bias)

    def compute_candidates_and_scores(
        self,
        spec_hidden: Any,
        anchor_token_ids: Any,
        dyn_weight: Any | None = None,
        dyn_bias: Any | None = None,
        dyn_ids: Any | None = None,
    ) -> tuple[Any, Any]:
        import torch
        import torch.nn.functional as F
        from vllm.distributed.parallel_state import get_tp_group

        b, s_len, h_dim = spec_hidden.shape
        k = self.selector_top_k
        flat_h = spec_hidden.reshape(b * s_len, h_dim)

        if getattr(self, "_vocab_prune_enabled", False) is True:
            static_logits = self._pruned_static_logits(flat_h)
            s_vals, s_idx = torch.topk(static_logits, k=k, dim=-1)
            # 1D flat index_select avoids 2D fancy indexing AICPU fallback on 310P3
            s_ids = self._pruned_global_ids.index_select(0, s_idx.reshape(-1)).view(b * s_len, k)

            if dyn_weight is not None and dyn_bias is not None and dyn_ids is not None and int(dyn_weight.shape[1]) > 0:
                d_cap = int(dyn_weight.shape[1])
                d_k = min(k, d_cap)
                dyn_logits = torch.bmm(spec_hidden.to(dyn_weight.dtype), dyn_weight.transpose(1, 2)).to(torch.float32)
                dyn_logits = dyn_logits + dyn_bias.unsqueeze(1)
                d_vals, d_idx = torch.topk(dyn_logits, k=d_k, dim=-1)
                if b == 1:
                    flat_d_idx = d_idx.reshape(-1)
                else:
                    row_off = (torch.arange(b, device=spec_hidden.device, dtype=torch.int64) * d_cap).view(b, 1, 1)
                    flat_d_idx = (d_idx + row_off).reshape(-1)
                d_ids = dyn_ids.reshape(-1).index_select(0, flat_d_idx).view(b * s_len, d_k)
                merged_vals = torch.cat((s_vals.to(torch.float32), d_vals.reshape(b * s_len, d_k)), dim=-1)
                merged_ids = torch.cat((s_ids, d_ids), dim=-1)
                local_vals, top_m = torch.topk(merged_vals, k=k, dim=-1)
                local_ids = merged_ids.gather(-1, top_m)
            else:
                local_vals = s_vals
                local_ids = s_ids

            unary_vals, cand_ids = _gather_candidate_topk(
                local_vals,
                local_ids,
                k,
                self._pruned_vocab_start,
                self._pruned_shard_width,
                get_tp_group(),
                self._cast_ids_via_i32,
            )
        else:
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

            unary_vals, cand_ids = _candidate_topk(logits, k, vocab_start, get_tp_group(), self._cast_ids_via_i32)

        if self.output_multiplier != 1.0:
            unary_vals = unary_vals * self.output_multiplier
        if self.logit_softcap is not None:
            unary_vals = torch.tanh(unary_vals / self.logit_softcap) * self.logit_softcap

        cand_ids = cand_ids.view(b, s_len, k).clamp(0, self.vocab_size - 1)
        unary_vals = unary_vals.view(b, s_len, k)

        h_proj = F.linear(spec_hidden.to(torch.float32), self.sel_hidden_proj_w)
        pred_ids = torch.cat(
            (anchor_token_ids.to(torch.int64).clamp(0, self.vocab_size - 1).view(b, 1, 1).expand(b, 1, k), cand_ids[:, :-1, :]),
            dim=1,
        ).clamp(0, self.vocab_size - 1)
        pred_emb = F.embedding(pred_ids, self.pred_codebook).to(torch.float32)
        succ_emb = F.embedding(cand_ids, self.succ_codebook).to(torch.float32)
        edge_scores = torch.matmul(pred_emb * h_proj.unsqueeze(2), succ_emb.transpose(-1, -2))
        scores = unary_vals.unsqueeze(2) + edge_scores
        return cand_ids.to(torch.int32).contiguous(), scores.contiguous()


# ---------------------------------------------------------------------------
# Worker V2 (NPUModelRunner310V2) Speculator + Zero-Copy ACLGraph + PR #23211
# ---------------------------------------------------------------------------


class DFlash2Speculator310P:
    """Drop-in Worker V2 speculator for Qwen3.8-27B DFlash2 on Ascend 310P3."""

    supports_mm_inputs: bool = False

    def __init__(
        self,
        vllm_config: Any,
        device: Any,
        req_states: Any,
        model_dir: str,
    ) -> None:
        import torch

        self.vllm_config = vllm_config
        self.device = device
        self.req_states = req_states
        self.model_dir = str(model_dir)
        self.max_slots = int(req_states.max_num_reqs)
        self.enable_prob_draft = os.getenv("DFLASH2_PROB_DRAFT", "1") != "0"
        self.enable_ctx_views = os.getenv("QWEN38_DFLASH2_CTX_VIEWS", "0") == "1"
        self.enable_aclgraph = os.getenv("DFLASH2_ACLGRAPH", "1") != "0" and not vllm_config.model_config.enforce_eager

        self.model: DFlash2ModelOpt310P | None = None
        self.attn_groups: list[Any] = []
        self.attn_backends: dict[str, Any] = {}
        self.use_flashmla = False
        self.dcp_size = 1
        self.pcp_manager = None
        self.num_query_per_req = 1
        self.draft_logits: SparseDraftProbs | None = None
        self.draft_token_confidence_probs: Any = None
        self.update_stream: Any = None
        self._last_num_rejected_cpu: Any = None
        self._sampler_ref: Any = None
        self._runner_ref: Any = None
        self._draft_snapshot = None
        self._slot_req_id: list[str | None] = [None] * self.max_slots

        self._graphs_contig: dict[tuple[int, int], dict[str, Any]] = {}
        self._graphs_indexed: dict[int, dict[str, Any]] = {}
        self._ctx_graphs: dict[int | None, dict[str, Any]] = {}
        self._slot_bases: Any = None
        self._graph_sizes = [b for b in (1, 2, 4, 8) if b <= self.max_slots]

        # Read config early for metadata sizing before load_model
        cfg = _load_dflash2_config(Path(self.model_dir))
        dc = cfg["dflash_config"]
        self.block_size = int(dc["block_size"])
        self.num_spec_tokens = self.block_size - 1
        if vllm_config.speculative_config.num_speculative_tokens != self.num_spec_tokens:
            raise ValueError("DFlash2 checkpoint block size does not match num_speculative_tokens")
        self.W = int(cfg.get("sliding_window", 2048))
        self.K = int(dc["selector_top_k"])
        self.target_layer_ids = [int(x) for x in dc["target_layer_ids"]]
        self.aux_hidden_state_layers = tuple(x + 1 for x in self.target_layer_ids)

        # Include the invalid bonus row so verification can consume contiguous
        # slots by view. Each token/mask row is a full 32-byte DMA block.
        shape = (self.max_slots, self.block_size)
        self._slot_cand_ids = torch.zeros((*shape, self.K), dtype=torch.int32, device=device)
        self._slot_draft_probs = torch.zeros((*shape, self.K), dtype=torch.float32, device=device)
        self._slot_draft_tokens = torch.full(shape, -1, dtype=torch.int32, device=device)
        self._slot_is_prob = torch.zeros(shape, dtype=torch.int32, device=device)

        self._ctx_start_cpu = np.zeros(self.max_slots, dtype=np.int32)
        self._ring_max_end_cpu = np.zeros(self.max_slots, dtype=np.int32)
        use_pin = getattr(device, "type", "cpu") != "cpu" if not isinstance(device, str) else (device != "cpu")
        self._meta_cpu = torch.zeros((2, self.max_slots), dtype=torch.int64, pin_memory=use_pin)
        self._meta_gpu = torch.zeros((2, self.max_slots), dtype=torch.int64, device=device)
        self._q_offs = torch.arange(self.block_size, dtype=torch.int32, device=device).unsqueeze(0)
        self._q_ids_buf = torch.full((self.max_slots, self.block_size), int(dc["mask_token_id"]), dtype=torch.int64, device=device)
        self._suffix_dt_cpu = torch.full((self.max_slots, self.block_size), -1, dtype=torch.int32, pin_memory=use_pin)
        self.suffix_drafter: SuffixDrafter310P | None = (
            SuffixDrafter310P(self.max_slots, self.num_spec_tokens) if is_suffix_decoding_enabled() else None
        )

        # Dynamic request-context vocabulary projection cache (allocated in load_model when vocab pruning active)
        self._slot_dyn_weight: Any = None
        self._slot_dyn_bias: Any = None
        self._slot_dyn_ids: Any = None
        self._dyn_bias_cpu: Any = None
        self._dyn_ids_cpu: Any = None
        self._dyn_weight_cpu: Any = None
        self._dyn_vocab_cap: int = 0
        self._dyn_slot_sets: list[set[int]] = [set() for _ in range(self.max_slots)]
        self._dyn_slot_counts = np.zeros(self.max_slots, dtype=np.int32)
        self._dyn_slot_write_ptr = np.zeros(self.max_slots, dtype=np.int32)
        self._dyn_slot_cursor = np.zeros(self.max_slots, dtype=np.int64)

        # Ring KV allocated in load_model once TP head count is known
        self.k_ring: Any = None
        self.v_ring: Any = None
        self.ring_pos: Any = None

    def load_model(self, target_model: Any) -> None:
        import torch

        if hasattr(target_model, "language_model"):
            lm = target_model.language_model
            embed_tokens = lm.model.embed_tokens
            lm_head = lm.lm_head
            target_backbone = lm.model
        else:
            embed_tokens = target_model.model.embed_tokens
            lm_head = target_model.lm_head
            target_backbone = target_model.model

        self.model = DFlash2ModelOpt310P(
            model_dir=self.model_dir,
            device=self.device,
            embed_tokens=embed_tokens,
            lm_head=lm_head,
        )
        # Wire aux hidden state extraction on target Qwen3_5Model!
        target_backbone.aux_hidden_state_layers = self.model.aux_hidden_state_layers

        L = self.model.num_layers
        H_kv = self.model.num_kv_heads
        D = self.model.head_dim
        self._draft_snapshot = None
        if _DRAFT_PREFIX is not None and hasattr(_DRAFT_PREFIX, "reset_worker_pool"):
            _DRAFT_PREFIX.reset_worker_pool(self)
        self.k_ring = torch.zeros((self.max_slots, L, H_kv, self.W, D), dtype=torch.float16, device=self.device)
        self.v_ring = torch.zeros((self.max_slots, L, H_kv, self.W, D), dtype=torch.float16, device=self.device)
        self.ring_pos = torch.full((self.max_slots, self.W), -1, dtype=torch.int32, device=self.device)
        if os.getenv("QWEN38_DFLASH2_FLAT_RING", "0") == "1":
            self._init_flat_ring()
        if getattr(self.model, "_vocab_prune_enabled", False):
            self._init_dynamic_vocab_buffers()

    def _init_dynamic_vocab_buffers(self, dyn_cap: int | None = None) -> None:
        """Allocate 32B-aligned per-slot NPU dynamic context vocabulary cache."""
        import torch

        assert self.model is not None
        raw_cap = int(os.getenv("QWEN38_DFLASH2_DYN_VOCAB", "256")) if dyn_cap is None else int(dyn_cap)
        if raw_cap <= 0:
            self._slot_dyn_weight = None
            self._slot_dyn_bias = None
            self._slot_dyn_ids = None
            self._dyn_vocab_cap = 0
            return
        # Multiple of 16 guarantees 32B alignment for FP16/FP32/INT64 slot vectors
        cap = max(16, ((raw_cap + 15) // 16) * 16)
        h_dim = int(self.model.hidden_size)
        use_pin = getattr(self.device, "type", "cpu") != "cpu" if not isinstance(self.device, str) else (self.device != "cpu")
        self._dyn_vocab_cap = cap
        self._slot_dyn_weight = torch.zeros((self.max_slots, cap, h_dim), dtype=torch.float16, device=self.device)
        self._slot_dyn_bias = torch.full((self.max_slots, cap), -1e30, dtype=torch.float32, device=self.device)
        self._slot_dyn_ids = torch.zeros((self.max_slots, cap), dtype=torch.int64, device=self.device)
        self._dyn_bias_cpu = torch.full((self.max_slots, cap), -1e30, dtype=torch.float32, pin_memory=use_pin)
        self._dyn_ids_cpu = torch.zeros((self.max_slots, cap), dtype=torch.int64, pin_memory=use_pin)
        self._dyn_weight_cpu = (
            torch.zeros((self.max_slots, cap, h_dim), dtype=torch.float16, pin_memory=use_pin)
            if (h_dim * 2) % 32 != 0
            else None
        )
        self._dyn_slot_sets = [set() for _ in range(self.max_slots)]
        self._dyn_slot_counts = np.zeros(self.max_slots, dtype=np.int32)
        self._dyn_slot_write_ptr = np.zeros(self.max_slots, dtype=np.int32)
        self._dyn_slot_cursor = np.zeros(self.max_slots, dtype=np.int64)

    def _reset_slot_dynamic_vocab(self, slot: int) -> None:
        if getattr(self, "_slot_dyn_weight", None) is None or not (0 <= slot < self.max_slots):
            return
        if int(self._dyn_slot_counts[slot]) > 0:
            self._dyn_bias_cpu[slot].fill_(-1e30)
            self._dyn_ids_cpu[slot].zero_()
            if self._dyn_weight_cpu is not None:
                self._dyn_weight_cpu[slot].zero_()
            self._slot_dyn_bias[slot].copy_(self._dyn_bias_cpu[slot], non_blocking=True)
            self._slot_dyn_ids[slot].copy_(self._dyn_ids_cpu[slot], non_blocking=True)
        self._dyn_slot_sets[slot].clear()
        self._dyn_slot_counts[slot] = 0
        self._dyn_slot_write_ptr[slot] = 0
        self._dyn_slot_cursor[slot] = 0

    def _reset_all_dynamic_vocab(self) -> None:
        if getattr(self, "_slot_dyn_weight", None) is None:
            return
        self._dyn_bias_cpu.fill_(-1e30)
        self._dyn_ids_cpu.zero_()
        if self._dyn_weight_cpu is not None:
            self._dyn_weight_cpu.zero_()
        self._slot_dyn_bias.copy_(self._dyn_bias_cpu, non_blocking=True)
        self._slot_dyn_ids.copy_(self._dyn_ids_cpu, non_blocking=True)
        for s in range(self.max_slots):
            self._dyn_slot_sets[s].clear()
        self._dyn_slot_counts.fill(0)
        self._dyn_slot_write_ptr.fill(0)
        self._dyn_slot_cursor.fill(0)

    def _sync_slot_dynamic_vocab(self, slot: int, cur_len: int) -> None:
        """Incrementally stage rare context/generated tokens not in Static Top-48K into slot's dynamic cache."""
        if (
            self.model is None
            or not getattr(self.model, "_vocab_prune_enabled", False)
            or getattr(self, "_slot_dyn_weight", None) is None
            or cur_len <= 0
        ):
            return
        all_tok_obj = getattr(getattr(self, "req_states", None), "all_token_ids", None)
        tokens_all = getattr(all_tok_obj, "np", all_tok_obj)
        if tokens_all is None or slot >= tokens_all.shape[0]:
            return
        eff_len = min(int(cur_len), int(tokens_all.shape[1]))
        prev_cur = int(self._dyn_slot_cursor[slot])
        if eff_len <= prev_cur:
            return

        v_start = int(self.model._pruned_vocab_start)
        v_end = v_start + int(self.model._pruned_valid_width)
        in_static = self.model._pruned_in_static_np
        seen = self._dyn_slot_sets[slot]
        cap = int(self._dyn_vocab_cap)

        span = tokens_all[slot, prev_cur:eff_len]
        self._dyn_slot_cursor[slot] = eff_len

        if span.size > 32:
            # Vectorized pre-filter on prefill admission (prefer most recent rare context tokens)
            mask = (span >= v_start) & (span < v_end)
            if not np.any(mask):
                return
            local_cands = span[mask] - v_start
            rare_locals = local_cands[~in_static[local_cands]]
            if rare_locals.size == 0:
                return
            # Preserve recency order from tail backwards so recent context tokens win if > cap
            rev_u, rev_idx = np.unique(rare_locals[::-1], return_index=True)
            ordered_locals = rev_u[np.argsort(rev_idx)][::-1]
            if ordered_locals.size > cap:
                ordered_locals = ordered_locals[-cap:]
            new_local_ids = [int(lid) for lid in ordered_locals if (int(lid) + v_start) not in seen]
        else:
            new_local_ids = []
            for raw_gid in span:
                gid = int(raw_gid)
                if v_start <= gid < v_end:
                    lid = gid - v_start
                    if not in_static[lid] and gid not in seen:
                        seen.add(gid)
                        new_local_ids.append(lid)
            if new_local_ids:
                # Re-sync seen insertion below uniformly
                for lid in new_local_ids:
                    seen.discard(lid + v_start)

        if not new_local_ids:
            return
        if len(new_local_ids) > cap:
            new_local_ids = new_local_ids[-cap:]

        rows_fp16, bias_np = self.model.extract_dynamic_lm_rows_cpu(new_local_ids)
        w_ptr = int(self._dyn_slot_write_ptr[slot])
        cnt = int(self._dyn_slot_counts[slot])
        m = len(new_local_ids)

        # Ring insertion into [0..cap); evict overwritten token IDs from `seen`
        first_chunk = min(m, cap - w_ptr)
        second_chunk = m - first_chunk
        chunks = [(w_ptr, 0, first_chunk)]
        if second_chunk > 0:
            chunks.append((0, first_chunk, second_chunk))

        ids_np = self._dyn_ids_cpu[slot].numpy()
        bias_slot_np = self._dyn_bias_cpu[slot].numpy()
        for dst0, src0, n_c in chunks:
            if cnt >= cap:
                for old_gid in ids_np[dst0 : dst0 + n_c]:
                    seen.discard(int(old_gid))
            gids_chunk = [new_local_ids[src0 + j] + v_start for j in range(n_c)]
            for g in gids_chunk:
                seen.add(g)
            ids_np[dst0 : dst0 + n_c] = gids_chunk
            bias_slot_np[dst0 : dst0 + n_c] = bias_np[src0 : src0 + n_c]
            if self._dyn_weight_cpu is not None:
                self._dyn_weight_cpu[slot, dst0 : dst0 + n_c].copy_(rows_fp16[src0 : src0 + n_c])
            else:
                # hidden_size * 2 is an exact multiple of 32 bytes -> 32B-aligned contiguous row DMA!
                self._slot_dyn_weight[slot, dst0 : dst0 + n_c].copy_(rows_fp16[src0 : src0 + n_c], non_blocking=True)

        if self._dyn_weight_cpu is not None:
            self._slot_dyn_weight[slot].copy_(self._dyn_weight_cpu[slot], non_blocking=True)
        # Full-slot vector DMA (cap % 16 == 0 -> exact multiple of 64B/128B, zero sub-32B slice clobber!)
        self._slot_dyn_bias[slot].copy_(self._dyn_bias_cpu[slot], non_blocking=True)
        self._slot_dyn_ids[slot].copy_(self._dyn_ids_cpu[slot], non_blocking=True)

        self._dyn_slot_write_ptr[slot] = (w_ptr + m) % cap
        self._dyn_slot_counts[slot] = min(cap, cnt + m)

    def _init_flat_ring(self) -> None:
        import torch

        # One 32-byte slot offset row per slot. Use the same CPU slot as the
        # eager path to select an immutable device row; no new H2D or sync.
        if (self.block_size != 8 or self.W < 8 or self.model.head_dim % 16
                or not all(x.is_contiguous() for x in (self.k_ring, self.v_ring, self.ring_pos))):
            raise ValueError("Flat DFlash2 ring requires contiguous buffers, aligned FP16 heads and Q8")
        self._slot_bases = torch.tensor([[i * self.W] * 8 for i in range(self.max_slots)],
                                        dtype=torch.int32, device=self.device)
        heads = self.model.num_layers * self.model.num_kv_heads
        self._head_bases = torch.tensor([[i * self.W] for i in range(heads)],
                                        dtype=torch.int64, device=self.device)

    def set_attn(self, *args: Any, **kwargs: Any) -> None:
        return None

    def prepare_propose(self, *args: Any, **kwargs: Any) -> None:
        return None

    def prepare_watermarking(self, *args: Any, **kwargs: Any) -> None:
        return None

    def add_request(self, req_index: int) -> None:
        if _DRAFT_PREFIX is not None:
            self._slot_req_id[req_index] = None  # force clear even for a reused request ID

    def update_max_model_len(self, max_model_len: int) -> None:
        del max_model_len
        return None

    def reset_state(self) -> None:
        self._draft_snapshot = None
        if _DRAFT_PREFIX is not None and hasattr(_DRAFT_PREFIX, "reset_worker_pool"):
            _DRAFT_PREFIX.reset_worker_pool(self)
        if self.ring_pos is not None:
            self.ring_pos.fill_(-1)
        self._ctx_start_cpu.fill(0)
        ring_max = getattr(self, "_ring_max_end_cpu", None)
        if ring_max is not None:
            ring_max.fill(0)
        self._slot_is_prob.zero_()
        self._slot_req_id = [None] * self.max_slots
        sd = getattr(self, "suffix_drafter", None)
        if sd is not None:
            sd.reset_state()
        if getattr(self, "_slot_dyn_weight", None) is not None:
            self._reset_all_dynamic_vocab()

    def on_requests_finished(self, finished_req_ids: Any) -> None:
        if not finished_req_ids:
            return
        finished = set(finished_req_ids)
        ring_max = getattr(self, "_ring_max_end_cpu", None)
        sd = getattr(self, "suffix_drafter", None)
        for slot, rid in enumerate(self._slot_req_id):
            if rid in finished:
                self._slot_req_id[slot] = None
                self._slot_is_prob[slot] = 0
                if ring_max is not None and slot < len(ring_max):
                    ring_max[slot] = 0
                if self.ring_pos is not None:
                    self.ring_pos[slot].fill_(-1)
                if sd is not None:
                    sd.reset_slot(slot)
                if getattr(self, "_slot_dyn_weight", None) is not None:
                    self._reset_slot_dynamic_vocab(slot)

    def get_suffix_proposal(self, slot: int) -> SuffixProposal | None:
        sd = getattr(self, "suffix_drafter", None)
        return sd.get_slot_proposal(slot) if sd is not None else None

    def get_ddtree_suffix_branch(
        self, slots_np: np.ndarray, *, min_step_conf: float | None = None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        sd = getattr(self, "suffix_drafter", None)
        return sd.build_ddtree_branch(slots_np, min_step_conf=min_step_conf) if sd is not None else None

    def init_cudagraph_manager(self, cudagraph_mode: Any = None) -> None:
        del cudagraph_mode
        return None

    def capture(self) -> None:
        if self.enable_aclgraph and self.model is not None and not self._graphs_contig:
            self._capture_graphs()

    def _capture_graphs(self) -> None:
        import torch

        assert self.model is not None
        Q = self.block_size
        graph_pool = torch.npu.graph_pool_handle()

        layouts = [(b, 0) for b in sorted(self._graph_sizes, reverse=True)]
        # MRv2 allocates from the end of its free list on an idle worker.
        if self.max_slots > 1:
            layouts.append((1, self.max_slots - 1))
        for B, first_slot in layouts:
            # Capture a view of the ring instead of gathering the full KV window.
            q_ids_c = torch.full((B, Q), self.model.mask_token_id, dtype=torch.int64, device=self.device)
            q_pos_c = torch.arange(Q, dtype=torch.int32, device=self.device).unsqueeze(0).expand(B, Q).contiguous()
            ap_c = torch.full((B, 1), Q, dtype=torch.int32, device=self.device)
            cs_c = torch.zeros((B, 1), dtype=torch.int32, device=self.device)
            at_c = torch.zeros((B,), dtype=torch.int64, device=self.device)

            def _run_contig():
                k_ctx = self.k_ring[first_slot:first_slot + B]
                v_ctx = self.v_ring[first_slot:first_slot + B]
                rpos = self.ring_pos[first_slot:first_slot + B]
                valid = (rpos >= cs_c) & (rpos < ap_c) & (rpos >= (ap_c - self.W))
                mask_ctx = torch.where(valid, 0.0, -1e4).to(torch.float16).view(B, 1, 1, self.W)
                sh = self.model.forward_blocks(q_ids_c, q_pos_c, k_ctx, v_ctx, mask_ctx)
                if self._slot_dyn_weight is not None:
                    dw = self._slot_dyn_weight[first_slot:first_slot + B]
                    db = self._slot_dyn_bias[first_slot:first_slot + B]
                    di = self._slot_dyn_ids[first_slot:first_slot + B]
                    return self.model.compute_candidates_and_scores(sh, at_c, dw, db, di)
                return self.model.compute_candidates_and_scores(sh, at_c)

            try:
                for _ in range(2):
                    c_out, s_out = _run_contig()
                torch.npu.synchronize()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g, pool=graph_pool):
                    c_out, s_out = _run_contig()
                torch.npu.synchronize()
                self._graphs_contig[B, first_slot] = {
                    "graph": g, "q_ids": q_ids_c, "q_pos": q_pos_c,
                    "anchor_pos": ap_c, "ctx_start": cs_c, "anchor_tok": at_c,
                    "cand_ids": c_out, "scores": s_out,
                }
            except Exception as exc:
                logger.warning("[DFlash2-Opt-310P] Contiguous graph capture failed for B=%d: %s", B, exc)
                torch.npu.synchronize()

            if first_slot:
                continue
            # 2. General index_select graph (for arbitrary non-contiguous slots)
            slots_i = torch.arange(B, dtype=torch.int64, device=self.device)
            q_ids_i = torch.full((B, Q), self.model.mask_token_id, dtype=torch.int64, device=self.device)
            q_pos_i = torch.arange(Q, dtype=torch.int32, device=self.device).unsqueeze(0).expand(B, Q).contiguous()
            ap_i = torch.full((B, 1), Q, dtype=torch.int32, device=self.device)
            cs_i = torch.zeros((B, 1), dtype=torch.int32, device=self.device)
            at_i = torch.zeros((B,), dtype=torch.int64, device=self.device)

            def _run_indexed():
                k_ctx = self.k_ring.index_select(0, slots_i)
                v_ctx = self.v_ring.index_select(0, slots_i)
                rpos = self.ring_pos.index_select(0, slots_i)
                valid = (rpos >= cs_i) & (rpos < ap_i) & (rpos >= (ap_i - self.W))
                mask_ctx = torch.where(valid, 0.0, -1e4).to(torch.float16).view(B, 1, 1, self.W)
                sh = self.model.forward_blocks(q_ids_i, q_pos_i, k_ctx, v_ctx, mask_ctx)
                if self._slot_dyn_weight is not None:
                    dw = self._slot_dyn_weight.index_select(0, slots_i)
                    db = self._slot_dyn_bias.index_select(0, slots_i)
                    di = self._slot_dyn_ids.index_select(0, slots_i)
                    return self.model.compute_candidates_and_scores(sh, at_i, dw, db, di)
                return self.model.compute_candidates_and_scores(sh, at_i)

            try:
                for _ in range(2):
                    c_out, s_out = _run_indexed()
                torch.npu.synchronize()
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g, pool=graph_pool):
                    c_out, s_out = _run_indexed()
                torch.npu.synchronize()
                self._graphs_indexed[B] = {
                    "graph": g, "slots": slots_i, "q_ids": q_ids_i, "q_pos": q_pos_i,
                    "anchor_pos": ap_i, "ctx_start": cs_i, "anchor_tok": at_i,
                    "cand_ids": c_out, "scores": s_out,
                }
            except Exception as exc:
                logger.warning("[DFlash2-Opt-310P] Indexed graph capture failed for B=%d: %s", B, exc)
                torch.npu.synchronize()

        logger.info(
            "[DFlash2-Opt-310P] Captured zero-copy contig ACLGraphs=%s, indexed=%s",
            sorted(self._graphs_contig.keys()), sorted(self._graphs_indexed.keys()),
        )

        if os.getenv("QWEN38_DFLASH2_CTX_GRAPH", "0") == "1" and self.W >= Q:
            # Match the two fixed B=1 draft layouts. Do not swallow capture
            # errors: fc includes a TP collective and every rank must participate.
            # Project before draft replay, not in capture order. Isolate scratch
            # from the existing draft graphs and their still-live selector outputs.
            context_pool = torch.npu.graph_pool_handle()
            if self._slot_bases is not None:
                self._capture_context_graph(None, context_pool)  # one dynamic-slot graph
            else:
                for slot in sorted({0, self.max_slots - 1}):
                    self._capture_context_graph(slot, context_pool)
            logger.info("[DFlash2-Opt-310P] Captured B1 context graphs for slots %s",
                        "all" if None in self._ctx_graphs else sorted(self._ctx_graphs))

    def _ring_columns(self, positions: Any) -> Any:
        import torch

        cols = positions.to(torch.int64)
        return cols & (self.W - 1) if (self.W & (self.W - 1)) == 0 else cols % self.W

    def _write_single_context(self, slot: int, aux: Any, pos: Any, token_indices: Any = None,
                              *, packed: bool = False, slot_base: Any = None) -> None:
        if packed:
            k, v = self.model._project_packed_context_kv(aux, pos)
        else:
            k, v = self.model.project_context_kv(aux, pos, token_indices=token_indices)
        cols = self._ring_columns(pos)
        if slot_base is not None:
            # index_copy_(2) transposes the whole window twice per tensor on
            # 310P. [slot, layer, head, W, D] is contiguous, so scatter only
            # the new [layer, head, Q, D] rows along dim 0 instead.
            d = self.model.head_dim
            rows = (self._head_bases + (cols + slot_base * self._head_bases.numel())).view(-1)
            self.k_ring.view(-1, d).index_copy_(0, rows, k.view(-1, d))
            self.v_ring.view(-1, d).index_copy_(0, rows, v.view(-1, d))
            self.ring_pos.view(-1).index_copy_(0, cols + slot_base, pos)
            return
        self.k_ring[slot].index_copy_(2, cols, k)
        self.v_ring[slot].index_copy_(2, cols, v)
        self.ring_pos[slot].index_copy_(0, cols, pos)

    def _capture_context_graph(self, slot: int | None, graph_pool: Any) -> None:
        """Capture the unchanged TP projection, RoPE and three ring writes.

        All input addresses are private to this graph. Only the auxiliary
        layers consumed by this rank (two of five at TP4) require staging.
        No host sequence length is used to synthesize device positions.
        """
        import torch

        q = self.block_size
        pos = torch.arange(q, dtype=torch.int32, device=self.device)
        width = sum(end - start for _, start, end in self.model._aux_slices)
        local_aux = torch.zeros((q, width), dtype=torch.float16, device=self.device)
        # Warmup touches only these columns. Leave even a populated ring intact.
        warm_slot = 0 if slot is None else slot
        base = torch.zeros_like(self._slot_bases[0]) if slot is None else None
        views = (self.k_ring[warm_slot, :, :, :q], self.v_ring[warm_slot, :, :, :q], self.ring_pos[warm_slot, :q])
        saved = [v.clone() for v in views]
        try:
            for _ in range(2):
                self._write_single_context(warm_slot, local_aux, pos, packed=True, slot_base=base)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, pool=graph_pool):
                self._write_single_context(warm_slot, local_aux, pos, packed=True, slot_base=base)
            torch.npu.synchronize()
        finally:
            for view, original in zip(views, saved):
                view.copy_(original)
        self._ctx_graphs[slot] = {"graph": graph, "pos": pos, "local_aux": local_aux, "base": base}

    def _replay_context_graph(self, slot: int, aux: list[Any], pos: Any) -> bool:
        import torch

        entry = self._ctx_graphs.get(None if self._slot_bases is not None else slot)
        if entry is None:
            return False
        q = self.block_size
        if pos.shape != (q,) or pos.dtype != entry["pos"].dtype or pos.device != entry["pos"].device:
            return False
        # Non-contiguous input cat may invoke an uncapturable aclop Slice on
        # 310P. Pack just this rank's columns directly into graph input storage.
        dest = entry["local_aux"]
        parts = []
        for i, start, end in self.model._aux_slices:
            source = aux[i]
            if (source.dtype != dest.dtype or source.device != dest.device or source.ndim != 2
                    or source.shape[0] < q or source.shape[1] != self.model.hidden_size):
                return False  # Never silently cast or broadcast an unexpected auxiliary layout.
            parts.append(source[:q, start:end])
        torch.cat(parts, dim=-1, out=dest)
        entry["pos"].copy_(pos)
        if entry["base"] is not None:
            entry["base"].copy_(self._slot_bases[slot])
        entry["graph"].replay()
        if not entry.get("used"):
            entry["used"] = True
            logger.info("[DFlash2-Opt-310P] First B1 context graph replay (slot=%d)", slot)
        return True

    def reset_req_slot(self, req_idx: int, init_pos: int = 0) -> None:
        if 0 <= req_idx < self.max_slots:
            self.ring_pos[req_idx].fill_(-1)
            self._ctx_start_cpu[req_idx] = int(init_pos)
            ring_max = getattr(self, "_ring_max_end_cpu", None)
            if ring_max is not None and req_idx < len(ring_max):
                ring_max[req_idx] = int(init_pos)
            self._slot_is_prob[req_idx] = 0
            sd = getattr(self, "suffix_drafter", None)
            if sd is not None:
                sd.reset_slot(req_idx)
            if getattr(self, "_slot_dyn_weight", None) is not None:
                self._reset_slot_dynamic_vocab(req_idx)

    def get_sparse_draft_probs(self, input_batch: Any, num_rows: int) -> SparseDraftProbs | None:
        """Build NPU-resident SparseDraftProbs aligned 1:1 with ``logits_indices``."""
        import torch

        if not self.enable_prob_draft or num_rows <= 0:
            return None
        num_reqs = int(input_batch.num_reqs)
        if num_reqs <= 0:
            return None
        cu_np = input_batch.cu_num_logits_np[: num_reqs + 1]
        idx_map_np = input_batch.idx_mapping_np[:num_reqs]
        S = self.num_spec_tokens
        K = self.K
        width = S + 1

        # Fast path: uniform full-spec decode batch (99% of decode steps)
        counts = np.diff(cu_np)
        if num_rows == num_reqs * width and np.all(counts == width):
            first = int(idx_map_np[0])
            if all(int(idx_map_np[i]) == first + i for i in range(1, num_reqs)):
                # Read on the sampling stream before propose overwrites these slots.
                slots = slice(first, first + num_reqs)
                c_ids = self._slot_cand_ids[slots]
                c_probs = self._slot_draft_probs[slots]
                d_toks = self._slot_draft_tokens[slots]
                valid = self._slot_is_prob[slots]
            else:
                idx_gpu = input_batch.idx_mapping[:num_reqs].to(torch.int64)
                c_ids = self._slot_cand_ids.index_select(0, idx_gpu)
                c_probs = self._slot_draft_probs.index_select(0, idx_gpu)
                d_toks = self._slot_draft_tokens.index_select(0, idx_gpu)
                valid = self._slot_is_prob.index_select(0, idx_gpu)
            return SparseDraftProbs(
                cand_ids=c_ids.view(num_rows, K),
                cand_probs=c_probs.view(num_rows, K),
                draft_tokens=d_toks.view(num_rows),
                valid_mask=valid.view(num_rows),
            )

        # Short or mixed verification: every slot's last row is the invalid
        # bonus. Gather entire outputs, never copy unaligned int32 sub-slices.
        rows = np.full(num_rows, S, dtype=np.int64)
        for b, count in enumerate(counts):
            n = int(count) - 1
            slot = int(idx_map_np[b])
            if 0 < n <= S and 0 <= slot < self.max_slots:
                start = int(cu_np[b])
                rows[start : start + n] = slot * width + np.arange(n)
        take = torch.from_numpy(rows).to(self.device)
        return SparseDraftProbs(
            self._slot_cand_ids.view(-1, K).index_select(0, take),
            self._slot_draft_probs.view(-1, K).index_select(0, take),
            self._slot_draft_tokens.view(-1).index_select(0, take),
            self._slot_is_prob.view(-1).index_select(0, take),
        )

    def _store_sparse_draft_probs(
        self, indices: Any, cand_ids: Any, draft_probs: Any, draft_tokens: Any, is_prob: Any,
    ) -> None:
        from torch.nn.functional import pad

        # Never write a 7-int slice on 310P: a rounded DMA can clobber its neighbor.
        valid = is_prob[:, None].expand(-1, self.num_spec_tokens)
        self._slot_cand_ids.index_copy_(0, indices, pad(cand_ids, (0, 0, 0, 1)))
        self._slot_draft_probs.index_copy_(0, indices, pad(draft_probs, (0, 0, 0, 1)))
        self._slot_draft_tokens.index_copy_(0, indices, pad(draft_tokens, (0, 1), value=-1))
        self._slot_is_prob.index_copy_(0, indices, pad(valid, (0, 1)))

    def _walk_selector_path_npu(
        self,
        cand_ids: Any,     # [B, S, K] int32
        scores: Any,       # [B, S, K, K] float32
        idx_mapping_np: np.ndarray,
        sampler: Any | None,
        chunked: np.ndarray,
    ) -> tuple[Any, Any, Any]:
        import torch

        B, S, K = cand_ids.shape
        asc = getattr(self.model, "asc_lib", None) if self.model is not None else None

        if sampler is not None and self.enable_prob_draft:
            temps = sampler._temperature_np[idx_mapping_np].astype(np.float32, copy=False)
            top_ks = sampler._top_k_np[idx_mapping_np].astype(np.int32, copy=False)
            top_ps = sampler._top_p_np[idx_mapping_np].astype(np.float32, copy=False)
            rngs = [_get_req_cpu_rng(sampler, int(idx_mapping_np[b])) for b in range(B)]
        else:
            temps = np.zeros(B, dtype=np.float32)
            top_ks = np.zeros(B, dtype=np.int32)
            top_ps = np.ones(B, dtype=np.float32)
            rngs = []

        dev_type = getattr(self.device, "type", "cpu") if not isinstance(self.device, str) else self.device
        if asc is not None and dev_type == "npu":
            ring = _get_staging_ring(self.device)
            slot = ring.acquire_slot()
            inv_t = np.where(temps >= _SAMPLING_EPS, 1.0 / np.maximum(temps, _SAMPLING_EPS), 0.0).astype(np.float32)
            u_walk = np.zeros((B, S), dtype=np.float32)
            for b in range(B):
                if not chunked[b] and float(temps[b]) >= _SAMPLING_EPS and b < len(rngs):
                    u_walk[b, :] = rngs[b].random(S, dtype=np.float64).astype(np.float32)
            flt_meta = np.concatenate((inv_t, top_ps, u_walk.reshape(-1)))
            tk_gpu = ring.copy_i32(slot, top_ks)
            flt_gpu = ring.copy_f32(slot, flt_meta)

            dt_out = torch.empty((B, S), dtype=torch.int32, device=self.device)
            dp_out = torch.empty((B, S, K), dtype=torch.float32, device=self.device)
            ip_out = torch.empty((B,), dtype=torch.int32, device=self.device)
            rc = asc.launch_dflash2_selector_walk_310p(
                int(torch.npu.current_stream().npu_stream),
                int(cand_ids.data_ptr()),
                int(scores.data_ptr()),
                int(tk_gpu.data_ptr()),
                int(flt_gpu.data_ptr()),
                int(dt_out.data_ptr()),
                int(dp_out.data_ptr()),
                int(ip_out.data_ptr()),
                int(B), int(S), int(K),
            )
            ring.mark_slot_submitted(slot)
            if rc == 0:
                return dt_out, dp_out, ip_out

        # Exact CPU probabilistic SparseDraftProbs walk when T > 0 and AscendC lib is absent (offline CPU tests)
        if (
            dev_type == "cpu"
            and sampler is not None
            and self.enable_prob_draft
            and any(not chunked[b] and float(temps[b]) >= _SAMPLING_EPS for b in range(B))
        ):
            c_np = cand_ids.detach().cpu().numpy().astype(np.int32, copy=False)
            s_np = scores.detach().cpu().numpy().astype(np.float32, copy=False)
            dt_np = np.zeros((B, S), dtype=np.int32)
            dp_np = np.zeros((B, S, K), dtype=np.float32)
            ip_np = np.zeros((B,), dtype=np.int32)
            for b in range(B):
                t_b = float(temps[b])
                if chunked[b] or t_b < _SAMPLING_EPS or b >= len(rngs):
                    prev_c = 0
                    for s in range(S):
                        col_c = int(np.argmax(s_np[b, s, prev_c]))
                        dt_np[b, s] = c_np[b, s, col_c]
                        prev_c = col_c
                    continue
                u_row = rngs[b].random(S, dtype=np.float64).astype(np.float32)
                tk_b = int(top_ks[b])
                tp_b = float(top_ps[b])
                prev_c = 0
                for s in range(S):
                    row_l = s_np[b, s, prev_c].astype(np.float64) / max(t_b, _SAMPLING_EPS)
                    order = np.argsort(-row_l, kind="mergesort")
                    keep_n = K if (tk_b <= 0 or tk_b >= K) else max(1, tk_b)
                    top_ord = order[:keep_n]
                    shifted = row_l[top_ord] - row_l[top_ord[0]]
                    exps = np.exp(np.maximum(shifted, -80.0))
                    probs_sub = exps / np.sum(exps)
                    if 0.0 < tp_b < 1.0 and keep_n > 1:
                        csum = np.cumsum(probs_sub)
                        cut = int(np.searchsorted(csum, tp_b, side="left")) + 1
                        cut = max(1, min(keep_n, cut))
                        top_ord = top_ord[:cut]
                        probs_sub = probs_sub[:cut] / np.sum(probs_sub[:cut])
                    row_probs = np.zeros(K, dtype=np.float32)
                    row_probs[top_ord] = probs_sub.astype(np.float32)
                    total_p = float(row_probs.sum())
                    if total_p > 0.0:
                        row_probs /= total_p
                    else:
                        row_probs[top_ord[0]] = 1.0
                    dp_np[b, s] = row_probs
                    cdf = np.cumsum(row_probs, dtype=np.float64)
                    pick = int(np.searchsorted(cdf, float(u_row[s]), side="right"))
                    if pick >= K:
                        pick = int(top_ord[-1])
                    elif row_probs[pick] <= 0.0:
                        nz = np.flatnonzero(row_probs > 0.0)
                        pick = int(nz[-1]) if nz.size > 0 else int(top_ord[0])
                    dt_np[b, s] = c_np[b, s, pick]
                    prev_c = pick
                ip_np[b] = 1
            return (
                torch.from_numpy(dt_np).to(self.device),
                torch.from_numpy(dp_np).to(self.device),
                torch.from_numpy(ip_np).to(self.device),
            )

        # Greedy fallback if AscendC lib not loaded
        all_cols = scores.argmax(dim=-1)
        prev = torch.zeros((B,), dtype=torch.int64, device=self.device)
        b_idx = torch.arange(B, device=self.device)
        cols = []
        for s in range(S):
            col = all_cols[b_idx, s, prev]
            cols.append(col)
            prev = col
        path_cols = torch.stack(cols, dim=1)
        dt = cand_ids.gather(2, path_cols.unsqueeze(2)).squeeze(2).to(torch.int32)
        dp = torch.zeros((B, S, K), dtype=torch.float32, device=self.device)
        ip = torch.zeros((B,), dtype=torch.int32, device=self.device)
        return dt, dp, ip

    def propose(
        self,
        input_batch: Any,
        attn_metadata: Any,
        slot_mappings: Any,
        last_hidden_states: Any,
        aux_hidden_states: list[Any] | None,
        num_sampled: Any,
        num_rejected: Any,
        last_sampled: Any,
        next_prefill_tokens: Any,
        temperature: Any,
        seeds: Any,
        *,
        num_speculative_tokens: int | None = None,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: Any = None,
        is_profile: bool = False,
        sampler: Any | None = None,
    ) -> Any:
        import torch

        del attn_metadata, slot_mappings, last_hidden_states, temperature, seeds
        del num_speculative_tokens, dp_sync_state, skip_attn_for_dummy_run, mm_inputs

        num_reqs = int(input_batch.num_reqs)
        if dummy_run or is_profile or self.model is None or aux_hidden_states is None or num_reqs <= 0:
            # Flush any deferred postprocess commit before returning
            commit = _ASYNC_DFLASH2_COMMIT.get()
            if commit is not None:
                _ASYNC_DFLASH2_COMMIT.set(None)
                commit()
            dt_dtype = getattr(getattr(self, "req_states", None), "draft_tokens", None)
            out_dtype = dt_dtype.dtype if dt_dtype is not None else torch.int64
            return torch.zeros((max(num_reqs, 1), self.num_spec_tokens), dtype=out_dtype, device=self.device)[:num_reqs]

        num_tokens = int(input_batch.num_tokens)
        idx_mapping = input_batch.idx_mapping[:num_reqs]
        idx_mapping_np = input_batch.idx_mapping_np[:num_reqs]
        q_start_np = input_batch.query_start_loc_np[: num_reqs + 1]
        positions = input_batch.positions
        pos_1d = positions[0, :num_tokens] if positions.ndim == 2 else positions[:num_tokens]
        pos_1d_i32 = pos_1d.to(torch.int32)

        # 1. Select context token slices to project into ring KV cache (skip prefill > W ago!)
        ctx_slices: list[tuple[int, int, int]] = []
        mid_saves: dict[int, tuple[int, Any, int]] = {}  # slice_ord -> (batch_i, req_ticket, split_cnt)
        seq_lens_np = input_batch.seq_lens_np[:num_reqs]
        prefill_len_np = input_batch.prefill_len_np[:num_reqs]
        req_ids = getattr(input_batch, "req_ids", None)
        ticket = getattr(input_batch, "_draft_ticket", None) if _DRAFT_PREFIX is not None else None
        ticket_map = (
            _DRAFT_PREFIX.tickets_by_req(ticket)
            if (ticket is not None and hasattr(_DRAFT_PREFIX, "tickets_by_req"))
            else {}
        )
        ring_max = getattr(self, "_ring_max_end_cpu", None)
        sd = getattr(self, "suffix_drafter", None)
        has_dyn_vocab = (
            getattr(self, "_slot_dyn_weight", None) is not None
            and getattr(self.model, "_vocab_prune_enabled", False)
        )

        for i in range(num_reqs):
            r_idx = int(idx_mapping_np[i])
            c0 = int(q_start_np[i])
            c1 = int(q_start_np[i + 1])
            n_sched = c1 - c0
            end_pos = int(seq_lens_np[i])
            init_pos = max(0, end_pos - n_sched)
            rid = req_ids[i] if (req_ids is not None and i < len(req_ids)) else None
            req_t = ticket_map.get(rid) if (rid is not None and ticket_map) else None
            # Detect brand-new or reused request slot (even with prefix cache hit init_pos > 0!)
            if (rid is not None and self._slot_req_id[r_idx] != rid) or (rid is None and init_pos == 0):
                self.ring_pos[r_idx].fill_(-1)
                self._ctx_start_cpu[r_idx] = init_pos
                if ring_max is not None and r_idx < len(ring_max):
                    ring_max[r_idx] = init_pos
                self._slot_is_prob[r_idx] = 0
                self._slot_req_id[r_idx] = rid
                if sd is not None:
                    sd.reset_slot(r_idx)
                if has_dyn_vocab:
                    self._reset_slot_dynamic_vocab(r_idx)
                if req_t is not None and req_t[5] is not None:
                    _DRAFT_PREFIX.transfer(self, input_batch, req_t, save=False, req_batch_idx=i)
                elif ticket is not None and not ticket_map:
                    _DRAFT_PREFIX.transfer(self, input_batch, ticket, save=False)

            prompt_len = int(prefill_len_np[i])
            if end_pos < prompt_len - self.W:
                self._ctx_start_cpu[r_idx] = end_pos
                continue

            # If a prefill save boundary H_512 sits strictly inside [init_pos, end_pos),
            # start projection from max(init_pos, save_b - W) so we capture all 2048 rows at H_512!
            mid_b: int | None = None
            if (
                req_t is not None
                and req_t[3] is not None
                and end_pos <= prompt_len
                and init_pos < int(req_t[4]) < end_pos
                and 0 <= prompt_len - int(req_t[4]) < self.W
            ):
                mid_b = int(req_t[4])

            if mid_b is not None:
                min_needed = max(init_pos, mid_b - self.W)
                skip = min_needed - init_pos
                c0_eff = c0 + skip
                if skip > 0 and self._ctx_start_cpu[r_idx] < min_needed:
                    self._ctx_start_cpu[r_idx] = min_needed
            elif n_sched > self.W:
                skip = n_sched - self.W
                c0_eff = c0 + skip
                if self._ctx_start_cpu[r_idx] < init_pos + skip:
                    self._ctx_start_cpu[r_idx] = init_pos + skip
            else:
                skip = 0
                c0_eff = c0

            if c1 > c0_eff:
                slice_ord = len(ctx_slices)
                ctx_slices.append((r_idx, c0_eff, c1))
                if mid_b is not None:
                    split_cnt = mid_b - (init_pos + skip)
                    if 0 < split_cnt < (c1 - c0_eff):
                        mid_saves[slice_ord] = (i, req_t, split_cnt)

        # 2. Project context KV in one fused GEMM & write into ring buffer
        if ctx_slices:
            ctx_idx = _context_token_indices(ctx_slices, num_tokens, self.device, self.enable_ctx_views)
            ctx_pos = pos_1d_i32 if ctx_idx is None else pos_1d_i32[ctx_idx]
            if len(ctx_slices) == 1 and not mid_saves:
                s0 = ctx_slices[0][0]
                full_decode = (num_reqs == 1 and ctx_idx is None and seq_lens_np[0] > prefill_len_np[0]
                               and num_tokens == self.block_size)
                ctx_graphs = getattr(self, "_ctx_graphs", None)
                slot_bases = getattr(self, "_slot_bases", None)
                if not (full_decode and ctx_graphs and self._replay_context_graph(s0, aux_hidden_states, ctx_pos)):
                    base = slot_bases[s0] if full_decode and slot_bases is not None else None
                    self._write_single_context(s0, aux_hidden_states, ctx_pos, ctx_idx, slot_base=base)
                if ring_max is not None and s0 < len(ring_max):
                    ring_max[s0] = max(int(ring_max[s0]), int(seq_lens_np[0]))
                if ticket is not None:
                    _DRAFT_PREFIX.transfer(self, input_batch, ticket, save=True)
            else:
                all_k, all_v = self.model.project_context_kv(aux_hidden_states, ctx_pos, token_indices=ctx_idx)
                ring_cols = self._ring_columns(ctx_pos)
                cursor = 0
                handled_save_rids: set[str] = set()
                for slice_ord, (s_slot, c0_e, c1_e) in enumerate(ctx_slices):
                    cnt = c1_e - c0_e
                    mid_info = mid_saves.get(slice_ord)
                    if mid_info is not None:
                        b_i, req_t, split_cnt = mid_info
                        cols_pre = ring_cols[cursor : cursor + split_cnt]
                        self.k_ring[s_slot].index_copy_(2, cols_pre, all_k[:, :, cursor : cursor + split_cnt, :].contiguous())
                        self.v_ring[s_slot].index_copy_(2, cols_pre, all_v[:, :, cursor : cursor + split_cnt, :].contiguous())
                        self.ring_pos[s_slot].index_copy_(0, cols_pre, ctx_pos[cursor : cursor + split_cnt].contiguous())
                        if ring_max is not None and s_slot < len(ring_max):
                            ring_max[s_slot] = max(int(ring_max[s_slot]), int(req_t[4]))
                        _DRAFT_PREFIX.transfer(
                            self, input_batch, req_t, save=True, req_batch_idx=b_i, max_written_pos=int(req_t[4])
                        )
                        handled_save_rids.add(req_t[0])
                        cols_post = ring_cols[cursor + split_cnt : cursor + cnt]
                        self.k_ring[s_slot].index_copy_(2, cols_post, all_k[:, :, cursor + split_cnt : cursor + cnt, :].contiguous())
                        self.v_ring[s_slot].index_copy_(2, cols_post, all_v[:, :, cursor + split_cnt : cursor + cnt, :].contiguous())
                        self.ring_pos[s_slot].index_copy_(0, cols_post, ctx_pos[cursor + split_cnt : cursor + cnt].contiguous())
                    else:
                        cols_s = ring_cols[cursor : cursor + cnt]
                        self.k_ring[s_slot].index_copy_(2, cols_s, all_k[:, :, cursor : cursor + cnt, :].contiguous())
                        self.v_ring[s_slot].index_copy_(2, cols_s, all_v[:, :, cursor : cursor + cnt, :].contiguous())
                        self.ring_pos[s_slot].index_copy_(0, cols_s, ctx_pos[cursor : cursor + cnt].contiguous())
                    cursor += cnt
                if ring_max is not None:
                    for i in range(num_reqs):
                        r_i = int(idx_mapping_np[i])
                        if r_i < len(ring_max):
                            ring_max[r_i] = max(int(ring_max[r_i]), int(seq_lens_np[i]))
                if ticket is not None:
                    if handled_save_rids and ticket_map:
                        for b_i in range(num_reqs):
                            rid_i = req_ids[b_i] if (req_ids is not None and b_i < len(req_ids)) else None
                            rt_i = ticket_map.get(rid_i) if rid_i is not None else None
                            if rt_i is not None and rt_i[3] is not None and rt_i[0] not in handled_save_rids:
                                _DRAFT_PREFIX.transfer(self, input_batch, rt_i, save=True, req_batch_idx=b_i)
                    else:
                        _DRAFT_PREFIX.transfer(self, input_batch, ticket, save=True)

        # Keep the last window of context above, but never draft on a step
        # that cannot emit a token. The next scheduled chunk is still prompt.
        chunked = seq_lens_np < prefill_len_np
        if chunked.all():
            commit = _ASYNC_DFLASH2_COMMIT.get()
            if commit is not None:
                _ASYNC_DFLASH2_COMMIT.set(None)
                commit()
            dt_buf = getattr(self.req_states, "draft_tokens", None)
            return torch.zeros((num_reqs, self.num_spec_tokens), device=self.device,
                               dtype=dt_buf.dtype if dt_buf is not None else torch.int64)

        # 2b. Optional CPU SuffixDecoding hybrid check (Two-Stage rank-invariant async guard)
        if sd is not None:
            all_tok_obj = getattr(getattr(self, "req_states", None), "all_token_ids", None)
            tokens_all = getattr(all_tok_obj, "np", all_tok_obj)
            if tokens_all is not None and not bool(np.any(chunked)):
                pre_lens = [
                    int(prefill_len_np[i])
                    if int(seq_lens_np[i]) <= int(prefill_len_np[i])
                    else (max(0, int(seq_lens_np[i]) - int(q_start_np[i + 1] - q_start_np[i])) + 1)
                    for i in range(num_reqs)
                ]
                any_potential = any(
                    sd.has_potential_match(int(idx_mapping_np[i]), tokens_all[int(idx_mapping_np[i])], pre_lens[i])
                    for i in range(num_reqs)
                )
                if any_potential or _ASYNC_DFLASH2_COMMIT.get() is None:
                    commit = _ASYNC_DFLASH2_COMMIT.get()
                    if commit is not None:
                        _ASYNC_DFLASH2_COMMIT.set(None)
                        commit()
                    proposals: list[SuffixProposal | None] = []
                    all_skip = True
                    for i in range(num_reqs):
                        r_idx = int(idx_mapping_np[i])
                        cur_len = resolve_valid_token_len(self.req_states, r_idx, pre_lens[i])
                        if has_dyn_vocab:
                            self._sync_slot_dynamic_vocab(r_idx, cur_len)
                        prop = sd.propose_slot(r_idx, tokens_all[r_idx], cur_len)
                        proposals.append(prop)
                        if prop is None or not prop.skip_dflash2:
                            all_skip = False
                    if all_skip and proposals:
                        # High-confidence suffix match across batch: bypass 5-layer DFlash2 graph!
                        col_w = (
                            int(self._slot_draft_tokens.shape[1])
                            if self.enable_prob_draft and getattr(self, "_slot_draft_tokens", None) is not None
                            else self.block_size
                        )
                        buf_cpu = getattr(self, "_suffix_dt_cpu", None)
                        if buf_cpu is None or buf_cpu.shape[0] < num_reqs or buf_cpu.shape[1] != col_w:
                            buf_cpu = torch.full((max(self.max_slots, num_reqs), col_w), -1, dtype=torch.int32)
                            self._suffix_dt_cpu = buf_cpu
                        dt_view_np = buf_cpu[:num_reqs].numpy()
                        for i, prop in enumerate(proposals):
                            assert prop is not None
                            dt_view_np[i, : self.num_spec_tokens] = prop.tokens[: self.num_spec_tokens]
                            dt_view_np[i, self.num_spec_tokens :] = -1
                        padded_dt = buf_cpu[:num_reqs].to(device=self.device, non_blocking=True)
                        if self.enable_prob_draft:
                            idx_i64 = idx_mapping.to(torch.int64)
                            # 32B-aligned full-row index_copy_ (avoids aclnnInplaceIndexFill DT_INT32 unsupported on 310P3);
                            # valid_mask=0 selects exact lossless one-hot Leviathan!
                            prob_w = int(self._slot_is_prob.shape[1])
                            z = getattr(self, "_suffix_zero_prob", None)
                            if z is None or z.shape[0] < num_reqs or z.shape[1] != prob_w:
                                z = torch.zeros((max(self.max_slots, num_reqs), prob_w), dtype=torch.int32, device=self.device)
                                self._suffix_zero_prob = z
                            self._slot_draft_tokens.index_copy_(0, idx_i64, padded_dt)
                            self._slot_is_prob.index_copy_(0, idx_i64, z[:num_reqs])
                        draft_tokens = padded_dt[:, : self.num_spec_tokens].contiguous()
                        dt_buf = getattr(getattr(self, "req_states", None), "draft_tokens", None)
                        out_dtype = dt_buf.dtype if dt_buf is not None else torch.int64
                        return draft_tokens if draft_tokens.dtype == out_dtype else draft_tokens.to(out_dtype)

        # 2c. Incrementally sync dynamic request-context tokens when draft lm_head vocab pruning is active
        if has_dyn_vocab:
            is_deferred = _ASYNC_DFLASH2_COMMIT.get() is not None
            for i in range(num_reqs):
                if chunked[i]:
                    continue
                r_idx = int(idx_mapping_np[i])
                pre_len = (
                    int(prefill_len_np[i])
                    if int(seq_lens_np[i]) <= int(prefill_len_np[i])
                    else (max(0, int(seq_lens_np[i]) - int(q_start_np[i + 1] - q_start_np[i])) + 1)
                )
                cur_len = pre_len if is_deferred else resolve_valid_token_len(self.req_states, r_idx, pre_len)
                self._sync_slot_dynamic_vocab(r_idx, cur_len)

        # Upload slots & ctx_start in ONE pinned async H2D copy
        for i in range(num_reqs):
            r_idx = int(idx_mapping_np[i])
            self._meta_cpu[0, i] = r_idx
            self._meta_cpu[1, i] = int(self._ctx_start_cpu[r_idx])
        copy_n = ((num_reqs + 3) // 4) * 4
        self._meta_gpu[:, :copy_n].copy_(self._meta_cpu[:, :copy_n], non_blocking=True)
        slots_t = self._meta_gpu[0, :num_reqs]
        ctx_start_t = self._meta_gpu[1, :num_reqs].to(torch.int32).unsqueeze(1)

        # 3. Compute anchor positions & next token IDs 100% on NPU (ZERO host sync!)
        q_start_gpu = input_batch.query_start_loc[: num_reqs + 1].to(torch.int64)
        nr_i64 = num_rejected[:num_reqs].to(torch.int64)
        last_valid_idx = (q_start_gpu[1:] - 1 - nr_i64).clamp(min=0, max=max(num_tokens - 1, 0))
        anchor_pos = pos_1d_i32[last_valid_idx] + 1

        idx_i64 = idx_mapping.to(torch.int64)
        ls_tok = last_sampled.index_select(0, idx_i64).reshape(num_reqs).to(torch.int64)
        np_tok = next_prefill_tokens.index_select(0, idx_i64).reshape(num_reqs).to(torch.int64)
        ns_pos = num_sampled[:num_reqs] > 0
        next_tok_i64 = torch.where(ns_pos, ls_tok, np_tok).clamp(0, self.model.vocab_size - 1)

        q_pos = anchor_pos.unsqueeze(1) + self._q_offs
        q_ids = self._q_ids_buf[:num_reqs]
        q_ids[:, 0] = next_tok_i64

        # 4. Launch 5-layer DFlash2 + lm_head + CandidateSelector (ZERO-COPY ACLGraph, ZERO sync!)
        first_slot = int(idx_mapping_np[0])
        entry = self._graphs_contig.get((num_reqs, first_slot))
        if entry is not None and all(int(idx_mapping_np[i]) == first_slot + i for i in range(1, num_reqs)):
            entry["q_ids"].copy_(q_ids)
            entry["q_pos"].copy_(q_pos)
            entry["anchor_pos"].copy_(anchor_pos.unsqueeze(1))
            entry["ctx_start"].copy_(ctx_start_t)
            entry["anchor_tok"].copy_(next_tok_i64)
            entry["graph"].replay()
            cand_ids = entry["cand_ids"]
            scores = entry["scores"]
        else:
            graph_b = next((b_cap for b_cap in self._graph_sizes if num_reqs <= b_cap and b_cap in self._graphs_indexed), None)
            if graph_b is not None:
                entry = self._graphs_indexed[graph_b]
                if num_reqs == graph_b:
                    entry["slots"].copy_(slots_t)
                    entry["q_ids"].copy_(q_ids)
                    entry["q_pos"].copy_(q_pos)
                    entry["anchor_pos"].copy_(anchor_pos.unsqueeze(1))
                    entry["ctx_start"].copy_(ctx_start_t)
                    entry["anchor_tok"].copy_(next_tok_i64)
                else:
                    # Pad full [graph_b] tensors before single full-tensor .copy_()
                    # to avoid 310P3 32-byte DMA roundup clobbering narrow slices!
                    pad_n = graph_b - num_reqs
                    entry["slots"].copy_(torch.cat((slots_t, slots_t[0:1].expand(pad_n)), dim=0))
                    entry["q_ids"].copy_(torch.cat((q_ids, q_ids[0:1].expand(pad_n, -1)), dim=0))
                    entry["q_pos"].copy_(torch.cat((q_pos, q_pos[0:1].expand(pad_n, -1)), dim=0))
                    ap_col = anchor_pos.unsqueeze(1)
                    entry["anchor_pos"].copy_(torch.cat((ap_col, ap_col[0:1].expand(pad_n, 1)), dim=0))
                    entry["ctx_start"].copy_(torch.cat((ctx_start_t, ctx_start_t[0:1].expand(pad_n, 1)), dim=0))
                    entry["anchor_tok"].copy_(torch.cat((next_tok_i64, next_tok_i64[0:1].expand(pad_n)), dim=0))
                entry["graph"].replay()
                cand_ids = entry["cand_ids"][:num_reqs].contiguous()
                scores = entry["scores"][:num_reqs].contiguous()
            else:
                k_ctx = self.k_ring.index_select(0, slots_t)
                v_ctx = self.v_ring.index_select(0, slots_t)
                rpos = self.ring_pos.index_select(0, slots_t)
                ap = anchor_pos.unsqueeze(1)
                valid = (rpos >= ctx_start_t) & (rpos < ap) & (rpos >= (ap - self.W))
                mask_ctx = torch.where(valid, 0.0, -1e4).to(torch.float16).view(num_reqs, 1, 1, self.W)
                sh = self.model.forward_blocks(q_ids, q_pos, k_ctx, v_ctx, mask_ctx)
                if has_dyn_vocab:
                    dw = self._slot_dyn_weight.index_select(0, slots_t)
                    db = self._slot_dyn_bias.index_select(0, slots_t)
                    di = self._slot_dyn_ids.index_select(0, slots_t)
                    cand_ids, scores = self.model.compute_candidates_and_scores(sh, next_tok_i64, dw, db, di)
                else:
                    cand_ids, scores = self.model.compute_candidates_and_scores(sh, next_tok_i64)

        if sd is not None and (
            os.getenv("QWEN38_DDTREE", "0") == "1"
            or os.getenv("QWEN38_SUFFIX_INJECT_SCORES", "0") == "1"
        ):
            cand_ids, scores = sd.inject_candidates_for_ddtree(cand_ids, scores, idx_mapping_np)

        # 5. Single-launch Ascend C++ 7-step bigram path walk (zero D2H sync!)
        eff_sampler = sampler if sampler is not None else self._sampler_ref
        draft_tokens, draft_probs, is_prob = self._walk_selector_path_npu(
            cand_ids, scores, idx_mapping_np, eff_sampler, chunked
        )

        if sd is not None and getattr(draft_tokens.device, "type", "cpu") == "cpu":
            dt_cpu_np = draft_tokens.detach().numpy()
            for i in range(num_reqs):
                sd.record_draft_tokens(int(idx_mapping_np[i]), dt_cpu_np[i])

        if self.enable_prob_draft:
            self._store_sparse_draft_probs(idx_i64, cand_ids, draft_probs, draft_tokens, is_prob)

        # 7. PR #23211: Flush deferred CPU postprocess_sampled NOW while NPU executes DFlash2!
        commit = _ASYNC_DFLASH2_COMMIT.get()
        if commit is not None:
            _ASYNC_DFLASH2_COMMIT.set(None)
            commit()

        dt_buf = getattr(getattr(self, "req_states", None), "draft_tokens", None)
        out_dtype = dt_buf.dtype if dt_buf is not None else torch.int64
        return draft_tokens if draft_tokens.dtype == out_dtype else draft_tokens.to(out_dtype)


# ---------------------------------------------------------------------------
# Worker V2 Hooks (NPUModelRunner310V2 + PR #23211 deferred postprocess)
# ---------------------------------------------------------------------------


def _resolve_dflash2_model_dir(vllm_config: Any | None = None) -> str | None:
    env_dir = os.getenv("DFLASH2_MODEL_DIR", "").strip()
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    if vllm_config is not None:
        spec = getattr(vllm_config, "speculative_config", None)
        dmc = getattr(spec, "draft_model_config", None) if spec is not None else None
        cand = getattr(dmc, "model", None) or getattr(spec, "model", None)
        if isinstance(cand, str) and os.path.isdir(cand):
            cfg_path = os.path.join(cand, "config.json")
            if os.path.isfile(cfg_path):
                try:
                    with open(cfg_path, "r") as f:
                        cfg = json.load(f)
                    if "dflash_config" in cfg or cfg.get("speculators_model_type") == "dflash2":
                        return cand
                except Exception:
                    pass
    return None


def _patch_init_speculator_dflash2_310p(mod: types.ModuleType) -> None:
    orig_init_spec = getattr(mod, "init_speculator", None)
    if orig_init_spec is None or getattr(orig_init_spec, "_qwen38_dflash2_opt_patched", False):
        return

    @functools.wraps(orig_init_spec)
    def _init_spec_dflash2_opt(vllm_config: Any, device: Any, req_states: Any = None):
        dflash_dir = _resolve_dflash2_model_dir(vllm_config)
        if dflash_dir is not None and req_states is not None:
            return DFlash2Speculator310P(vllm_config, device, req_states, model_dir=dflash_dir)
        return orig_init_spec(vllm_config, device, req_states)

    _init_spec_dflash2_opt._qwen38_dflash2_opt_patched = True  # type: ignore[attr-defined]
    mod.init_speculator = _init_spec_dflash2_opt
    v2_mr = sys.modules.get("vllm_ascend.worker.v2.model_runner")
    if v2_mr is not None and hasattr(v2_mr, "init_speculator"):
        v2_mr.init_speculator = _init_spec_dflash2_opt


def _patch_model_runner_dflash2_310p(mod: types.ModuleType) -> None:
    cls = getattr(mod, "NPUModelRunner310V2", None)
    if cls is None or getattr(cls, "_qwen38_dflash2_310p_patched", False):
        return

    # 1. Relax _validate_config to allow dflash/dflash2/mtp when a DFlash2 model is configured
    orig_validate = getattr(cls, "_validate_config", None)
    if callable(orig_validate):
        @staticmethod
        def _validate_with_dflash2(vllm_config: Any) -> None:
            spec = getattr(vllm_config, "speculative_config", None)
            orig_method = getattr(spec, "method", None) if spec is not None else None
            if spec is not None and (orig_method in ("dflash", "dflash2") or _resolve_dflash2_model_dir(vllm_config) is not None):
                if orig_method in ("dflash", "dflash2"):
                    spec.method = "mtp"
                try:
                    return orig_validate(vllm_config)
                finally:
                    spec.method = orig_method
            return orig_validate(vllm_config)
        cls._validate_config = _validate_with_dflash2

    # 2. Replace self.speculator with DFlash2Speculator310P on init.
    # Keep use_aux_hidden_state_outputs=False until AFTER orig_load so upstream
    # load_model does not invoke set_eagle3_aux_hidden_state_layers prematurely.
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def _init_with_dflash2(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        dflash_dir = _resolve_dflash2_model_dir(getattr(self, "vllm_config", None))
        if (
            dflash_dir is not None
            and getattr(self, "speculative_config", None) is not None
            and getattr(self, "is_last_pp_rank", True)
        ):
            if not isinstance(getattr(self, "speculator", None), DFlash2Speculator310P):
                self.speculator = DFlash2Speculator310P(
                    self.vllm_config, self.device, self.req_states, model_dir=dflash_dir
                )
            if _DRAFT_PREFIX is not None:
                # Ascend's parent factory creates the speculator first, then
                # NPUModelRunner310V2 replaces its request table. Only the
                # final CPU-owned table receives admissions and token IDs.
                if self.speculator.max_slots != self.req_states.max_num_reqs:
                    raise RuntimeError("DFlash prefix history: request table size changed")
                self.speculator.req_states = self.req_states
            self.speculator._sampler_ref = getattr(self, "sampler", None)
            self.use_aux_hidden_state_outputs = False
            logger.info("[dflash2_opt_27b] Wired DFlash2Speculator310P (%s) into NPUModelRunner310V2.", dflash_dir)

    cls.__init__ = _init_with_dflash2

    # 3. Load DFlash2 weights & activate aux_hidden_states AFTER target model loads
    orig_load = cls.load_model

    @functools.wraps(orig_load)
    def _load_with_dflash2(self, *args, **kwargs):
        res = orig_load(self, *args, **kwargs)
        spec = getattr(self, "speculator", None)
        if isinstance(spec, DFlash2Speculator310P):
            if spec.model is None:
                spec.load_model(self.model)
            spec._sampler_ref = getattr(self, "sampler", None)
            self.use_aux_hidden_state_outputs = True
        return res

    cls.load_model = _load_with_dflash2

    # 4. PR #23211 Deferred postprocess_sampled() overlapping CPU bookkeeping with NPU DFlash2!
    if os.getenv("QWEN38_ASYNC_DFLASH2", "1").strip().lower() not in ("0", "false", "no", "off"):
        orig_postprocess = cls.postprocess_sampled

        @functools.wraps(orig_postprocess)
        def _deferred_postprocess_sampled(
            self, idx_mapping, sampled_tokens, num_sampled, num_rejected,
            query_start_loc=None, draft_tokens=None,
        ):
            spec = getattr(self, "speculator", None)
            asc = get_dflash2_ascendc_lib()
            num_reqs = int(idx_mapping.shape[0])
            if (
                num_reqs > 0
                and isinstance(spec, DFlash2Speculator310P)
                and asc is not None
                and self.rejection_sampler is not None
                and getattr(self.rejection_sampler, "_copy_pending", False)
                and getattr(self, "pp_handler", None) is None
                and getattr(self, "pcp_manager", None) is None
                and getattr(getattr(self, "model_state", None), "recoverssm", None) is None
            ):
                import torch

                ls = self.req_states.last_sampled_tokens
                # Keep converted int32 tensors alive across ctypes launch!
                idx_i32 = idx_mapping if (idx_mapping.dtype == torch.int32 and idx_mapping.is_contiguous()) else idx_mapping.to(torch.int32).contiguous()
                st_i32 = sampled_tokens if (sampled_tokens.dtype == torch.int32 and sampled_tokens.is_contiguous()) else sampled_tokens.to(torch.int32).contiguous()
                ns_i32 = num_sampled if (num_sampled.dtype == torch.int32 and num_sampled.is_contiguous()) else num_sampled.to(torch.int32).contiguous()
                stream_ptr = int(torch.npu.current_stream().npu_stream)
                rc = asc.launch_dflash2_update_last_sampled_tokens_310p(
                    stream_ptr,
                    int(idx_i32.data_ptr()),
                    int(st_i32.data_ptr()),
                    int(ns_i32.data_ptr()),
                    int(ls.data_ptr()),
                    num_reqs,
                    int(st_i32.shape[1]) if st_i32.ndim >= 2 else 1,
                    int(ls.shape[1]) if ls.ndim >= 2 else 1,
                    int(ls.shape[0]),
                    1 if ls.dtype == torch.int64 else 0,
                )
                if rc == 0:
                    def _commit_later():
                        with torch.inference_mode():
                            orig_postprocess(
                                self, idx_mapping, sampled_tokens, num_sampled,
                                num_rejected, query_start_loc, draft_tokens,
                            )
                    _ASYNC_DFLASH2_COMMIT.set(_commit_later)
                    return None
            return orig_postprocess(
                self, idx_mapping, sampled_tokens, num_sampled,
                num_rejected, query_start_loc, draft_tokens,
            )

        cls.postprocess_sampled = _deferred_postprocess_sampled

        # Pass runner.sampler into speculator.propose seamlessly
        orig_sample_tokens = getattr(cls, "sample_tokens", None)
        if callable(orig_sample_tokens):
            @functools.wraps(orig_sample_tokens)
            def _sample_tokens_wrap(self, *args, **kwargs):
                try:
                    return orig_sample_tokens(self, *args, **kwargs)
                finally:
                    # Safety net: never leave an uncommitted postprocess_sampled closure
                    commit = _ASYNC_DFLASH2_COMMIT.get()
                    if commit is not None:
                        _ASYNC_DFLASH2_COMMIT.set(None)
                        commit()
            cls.sample_tokens = _sample_tokens_wrap

    cls._qwen38_dflash2_310p_patched = True


def install_dflash2_opt_27b_patches(eager: bool = False) -> dict[str, str]:
    """Install Qwen3.8-27B optimized DFlash2 patches lazily (safe for sitecustomize.py)."""
    global _INSTALLED, _DRAFT_PREFIX
    if _INSTALLED and not eager:
        return {"dflash2_opt_27b": "already_installed"}

    if os.getenv("QWEN38_DFLASH2_OPT", "1").strip().lower() in ("0", "false", "no", "off"):
        _INSTALLED = True
        return {"dflash2_opt_27b": "disabled"}

    if os.getenv("QWEN38_DFLASH2_PREFIX_HISTORY") == "1":
        peer = f"{__package__}.draft_prefix_27b" if __package__ else "draft_prefix_27b"
        _DRAFT_PREFIX = importlib.import_module(peer)
        _DRAFT_PREFIX.install(_on_module_imported)

    _on_module_imported("vllm_ascend.worker.v2.spec_decode", _patch_init_speculator_dflash2_310p)
    _on_module_imported("vllm_ascend._310p.worker.v2.model_runner", _patch_model_runner_dflash2_310p)
    if eager:
        for mod_name, fn in (
            ("vllm_ascend.worker.v2.spec_decode", _patch_init_speculator_dflash2_310p),
            ("vllm_ascend._310p.worker.v2.model_runner", _patch_model_runner_dflash2_310p),
        ):
            try:
                fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("Eager dflash2_opt_27b patch for %s failed: %s", mod_name, exc)

    _INSTALLED = True
    return {
        "dflash2_opt_27b": "enabled",
        "w8a8_mode": os.getenv("QWEN38_DFLASH2_W8A8_MODE", "fp16"),
        "ascendc": os.getenv("QWEN38_DFLASH2_ASCENDC", "1"),
        "async_dflash2": os.getenv("QWEN38_ASYNC_DFLASH2", "1"),
        "vocab_prune": os.getenv("QWEN38_DFLASH2_VOCAB_PRUNE", "0"),
        "suffix_decoding": os.getenv("QWEN38_SUFFIX_DECODING", "0"),
    }


__all__ = [
    "DFlash2ModelOpt310P",
    "DFlash2Speculator310P",
    "install_dflash2_opt_27b_patches",
]
