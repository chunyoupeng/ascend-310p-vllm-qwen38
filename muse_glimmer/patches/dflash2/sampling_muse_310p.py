# SPDX-License-Identifier: Apache-2.0
"""Ascend 310P3 TP-Sharded Non-Greedy Sampling & Lossless SparseDraftProbs
Rejection Sampling for Muse Glimmer 1.5 30B + DFlash-2 on v0.34.0rc1-310p (MRv2).

Adapts the proven zero-D2H-sync Ascend C++ sharded sampling stack to Muse Glimmer
1.5's exact logit post-processing:
    logits = output_multiplier * raw_logits
    logits = cap * tanh(logits / cap)       (cap = final_logit_softcapping = 20.0)

Because f(x) = cap * tanh((mult * x) / cap) with mult > 0, cap > 0 is strictly
monotonically increasing and element-wise:
  - Fast Path 0 (Pure Greedy, T=0): argmax(f(x)) == argmax(x), zero overhead.
  - Regime 1 (bounded top_k <= 256, e.g. T=0.6, top_p=0.95, top_k=20):
    local FP16 torch.topk selects the exact same k indices; f(x) is applied in
    FP32 ONLY to the [M, k] top-k values before AllGather + Ascend C++ lossless
    SparseDraftProbs rejection -> ZERO full-vocab tanh cost & no full-vocabulary post-processing.
  - Regime 2A (unbounded top_k with top_p < 1 / min_p > 0) & Regime 2B (plain T > 0):
    applies f(x) element-wise in FP32 on the TP-local shard [M, V/TP] before
    computing exact global Z / distributed Gumbel-Max + lossless SparseDraftProbs
    rejection over all 202,048 tokens.
  - Fix A (RejectionSampler310V2.__call__): fixes the v0.34.0rc1-310p stale
    input_ids_cpu bug (which otherwise causes 0% acceptance at T > 0 on fallback
    paths) and executes exact lossless SparseDraftProbs rejection on CPU fallback.
"""

from __future__ import annotations

import ctypes
import functools
import importlib
import importlib.abc
import logging
import os
import sys
import types
from collections.abc import Callable
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_INSTALLED = False
_HOOK_FINDER: "_SamplingMusePostImportFinder | None" = None

_DFLASH2_MUSE_ASCENDC_LIB_UNSET = object()
_DFLASH2_MUSE_ASCENDC_LIB: Any = _DFLASH2_MUSE_ASCENDC_LIB_UNSET
_SAMPLING_ASCENDC_LOGGED: bool = False
_SAMPLING_STAGING_RINGS: dict[str, "_SamplingStagingRing310P"] = {}

_SAMPLING_EPS = 1e-5
_UNIFORM_TINY = float(np.finfo(np.float32).tiny)
_DEFAULT_TOPK_CAP = 256
_DEFAULT_TOPP_PROBE = 128
_RING_SLOTS = 8

_SHARED_CPU_RNG: np.random.Generator | None = None
_REQ_CPU_RNGS: dict[int, tuple[Any, int, np.random.Generator]] = {}
_RANK_NPU_GEN: dict[tuple[str, int], Any] = {}
_REQ_NPU_GENS: dict[tuple[int, int], tuple[Any, int, Any]] = {}


class SparseDraftProbs:
    """Compact top-K draft proposal distribution aligned with ``logits_indices``.

    Every row ``r in [0..M-1]`` carries its own ``valid_mask[r]`` and
    ``draft_tokens[r]`` so bonus rows, greedy rows, or any mismatch cleanly fall
    back to one-hot Leviathan verification on-device with zero host sync.
    """

    __slots__ = ("cand_ids", "cand_probs", "draft_tokens", "valid_mask", "ndim", "shape")

    def __init__(
        self,
        cand_ids: Any,      # [M, K] int32 on device
        cand_probs: Any,    # [M, K] float32 on device
        draft_tokens: Any,  # [M] int32 on device
        valid_mask: Any,    # [M] int32 (0/1) or bool on device
    ) -> None:
        import torch

        self.cand_ids = cand_ids.to(torch.int32).contiguous()
        self.cand_probs = cand_probs.to(torch.float32).contiguous()
        self.draft_tokens = draft_tokens.to(torch.int32).contiguous()
        self.valid_mask = valid_mask.to(torch.int32).contiguous()
        self.ndim = 2
        self.shape = tuple(self.cand_probs.shape)

    def is_contiguous(self) -> bool:
        return True


def apply_muse_logit_post(
    logits: Any,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float | None = None,
) -> Any:
    """Apply Muse Glimmer's exact FP32 logit multiplier and tanh softcap."""
    import torch

    out = logits.to(torch.float32) if logits.dtype != torch.float32 else logits
    if output_multiplier != 1.0:
        out = out * float(output_multiplier)
    if final_logit_softcapping is not None and float(final_logit_softcapping) > 0.0:
        cap = float(final_logit_softcapping)
        out = torch.tanh(out / cap) * cap
    return out


def _get_shared_cpu_rng() -> np.random.Generator:
    global _SHARED_CPU_RNG
    if _SHARED_CPU_RNG is None:
        _SHARED_CPU_RNG = np.random.default_rng(0x517CC1B727220A95)
    return _SHARED_CPU_RNG


def _get_req_cpu_rng(sampler: Any, req_idx: int) -> np.random.Generator:
    seeds_set = getattr(sampler, "_seeds_set", None)
    if seeds_set is None or not bool(seeds_set[req_idx]):
        return _get_shared_cpu_rng()
    source_gens = getattr(sampler, "_source_generators", {})
    src = source_gens.get(req_idx)
    seed_val = int(sampler.seeds_cpu[req_idx].item())
    cached = _REQ_CPU_RNGS.get(req_idx)
    if cached is not None and cached[0] is src and cached[1] == seed_val:
        return cached[2]
    rng = np.random.default_rng(seed_val & 0xFFFFFFFFFFFFFFFF)
    _REQ_CPU_RNGS[req_idx] = (src, seed_val, rng)
    return rng


def _get_rank_npu_generator(device: Any, tp_rank: int) -> Any:
    import torch

    key = (str(device), int(tp_rank))
    gen = _RANK_NPU_GEN.get(key)
    if gen is None:
        gen = torch.Generator(device=device)
        seed = (0x243F6A8885A308D3 + (int(tp_rank) + 1) * 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF
        gen.manual_seed(seed)
        _RANK_NPU_GEN[key] = gen
    return gen


def _get_req_rank_npu_generator(sampler: Any, req_idx: int, device: Any, tp_rank: int) -> Any:
    import torch

    source_gens = getattr(sampler, "_source_generators", {})
    src = source_gens.get(req_idx)
    seed_val = int(sampler.seeds_cpu[req_idx].item())
    key = (req_idx, int(tp_rank))
    cached = _REQ_NPU_GENS.get(key)
    if cached is not None and cached[0] is src and cached[1] == seed_val:
        return cached[2]
    gen = torch.Generator(device=device)
    mixed = ((seed_val & 0x7FFFFFFFFFFFFFFF) ^ ((int(tp_rank) + 1) * 0x9E3779B97F4A7C15)) & 0x7FFFFFFFFFFFFFFF
    gen.manual_seed(mixed)
    _REQ_NPU_GENS[key] = (src, seed_val, gen)
    return gen


# ---------------------------------------------------------------------------
# Lazy import hook machinery (defers to register_muse_glimmer_310p when present)
# ---------------------------------------------------------------------------


class _SamplingMusePostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any, fullname: str, finder: "_SamplingMusePostImportFinder") -> None:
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


class _SamplingMusePostImportFinder(importlib.abc.MetaPathFinder):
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
                    spec.loader = _SamplingMusePostImportLoader(spec.loader, fullname, self)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


def _on_module_imported(fullname: str, cb: Callable[[types.ModuleType], None]) -> None:
    reg = sys.modules.get("register_muse_glimmer_310p")
    if reg is not None and hasattr(reg, "on_module_imported"):
        reg.on_module_imported(fullname, cb)
        return
    global _HOOK_FINDER
    mod = sys.modules.get(fullname)
    if mod is not None:
        cb(mod)
        return
    if _HOOK_FINDER is None:
        _HOOK_FINDER = _SamplingMusePostImportFinder()
        sys.meta_path.insert(0, _HOOK_FINDER)
    _HOOK_FINDER.register(fullname, cb)


def _resolve_lm_head_and_logit_post(model: Any) -> tuple[Any, Any, float, float | None] | None:
    """Resolve ``(logits_processor, lm_head, output_multiplier, final_logit_softcapping)``."""
    cands: list[Any] = [model]
    if hasattr(model, "get_language_model") and callable(model.get_language_model):
        try:
            cands.append(model.get_language_model())
        except Exception:
            pass
    if getattr(model, "language_model", None) is not None:
        cands.append(model.language_model)

    for cand in cands:
        if cand is None:
            continue
        lp = getattr(cand, "logits_processor", None)
        lh = getattr(cand, "lm_head", None)
        if lp is not None and lh is not None:
            mult_raw = getattr(cand, "output_multiplier", None)
            if mult_raw is None:
                mult_raw = getattr(model, "output_multiplier", 1.0)
            mult = float(mult_raw) if mult_raw is not None else 1.0
            cap_raw = getattr(cand, "final_logit_softcapping", None)
            if cap_raw is None:
                cap_raw = getattr(model, "final_logit_softcapping", None)
            cap = float(cap_raw) if (cap_raw is not None and float(cap_raw) > 0.0) else None
            return lp, lh, mult, cap
    return None


# ---------------------------------------------------------------------------
# Ascend C++ library loader (shared by dflash2_opt_muse.py & sampling_muse_310p.py)
# ---------------------------------------------------------------------------


def _ascendc_enabled() -> bool:
    return os.getenv("MUSE_SAMPLING_ASCENDC", "1").strip().lower() not in ("0", "false", "no", "off")


def _bind_dflash2_ascendc_symbols(lib: ctypes.CDLL) -> ctypes.CDLL | None:
    required = (
        "launch_dflash2_grouped_conv_prepare_310p",
        "launch_dflash2_grouped_conv_finish_add_norm_310p",
        "launch_dflash2_swiglu_quant_310p",
        "launch_dflash2_selector_walk_310p",
        "launch_dflash2_sampling_topk_reject_310p",
        "launch_dflash2_sampling_gumbel_reject_310p",
        "launch_dflash2_update_last_sampled_tokens_310p",
    )
    if not all(hasattr(lib, sym) for sym in required):
        return None
    vp = ctypes.c_void_p
    u32 = ctypes.c_uint32
    f32 = ctypes.c_float
    i32 = ctypes.c_int

    lib.launch_dflash2_grouped_conv_prepare_310p.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, u32, u32, u32, u32,
    ]
    lib.launch_dflash2_grouped_conv_prepare_310p.restype = i32

    lib.launch_dflash2_grouped_conv_finish_add_norm_310p.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, u32, u32, u32, f32, f32, u32,
    ]
    lib.launch_dflash2_grouped_conv_finish_add_norm_310p.restype = i32

    lib.launch_dflash2_swiglu_quant_310p.argtypes = [
        vp, vp, vp, vp, u32, u32, f32, u32,
    ]
    lib.launch_dflash2_swiglu_quant_310p.restype = i32

    lib.launch_dflash2_selector_walk_310p.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, u32, u32, u32,
    ]
    lib.launch_dflash2_selector_walk_310p.restype = i32

    lib.launch_dflash2_sampling_topk_reject_310p.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        u32, u32, u32, u32, u32, u32, u32, u32, u32, u32,
    ]
    lib.launch_dflash2_sampling_topk_reject_310p.restype = i32

    lib.launch_dflash2_sampling_gumbel_reject_310p.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        u32, u32, u32, u32, u32, u32, u32,
    ]
    lib.launch_dflash2_sampling_gumbel_reject_310p.restype = i32

    lib.launch_dflash2_update_last_sampled_tokens_310p.argtypes = [
        vp, vp, vp, vp, vp, u32, u32, u32, u32, u32,
    ]
    lib.launch_dflash2_update_last_sampled_tokens_310p.restype = i32
    return lib


def get_dflash2_muse_ascendc_lib() -> ctypes.CDLL | None:
    """Load and bind ``libdflash2_muse_ascendc_310p.so`` once."""
    global _DFLASH2_MUSE_ASCENDC_LIB
    if not _ascendc_enabled():
        return None
    if _DFLASH2_MUSE_ASCENDC_LIB is not _DFLASH2_MUSE_ASCENDC_LIB_UNSET:
        return _DFLASH2_MUSE_ASCENDC_LIB

    candidates: list[str] = []
    env_path = os.environ.get("MUSE_DFLASH2_ASCENDC_LIB", "").strip()
    if env_path:
        candidates.append(env_path)
    csrc_dir = os.environ.get("MUSE_CSRC_DIR", "").strip()
    if csrc_dir:
        candidates.append(os.path.join(csrc_dir, "libdflash2_muse_ascendc_310p.so"))
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.normpath(os.path.join(here, "..", "..", "csrc", "libdflash2_muse_ascendc_310p.so")))
    candidates.append("/home/models/muse_glimmer_work/csrc/libdflash2_muse_ascendc_310p.so")

    loaded: ctypes.CDLL | None = None
    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        try:
            cand = ctypes.CDLL(path)
            loaded = _bind_dflash2_ascendc_symbols(cand)
            if loaded is not None:
                logger.info("[sampling_muse_310p] Loaded Ascend C++ library: %s", path)
                break
        except Exception as exc:
            logger.warning("Failed to load %s: %s", path, exc)

    _DFLASH2_MUSE_ASCENDC_LIB = loaded
    return loaded


# ---------------------------------------------------------------------------
# Pinned CPU->NPU staging ring (avoids pageable H2D stream stalls on 310P)
# ---------------------------------------------------------------------------


class _SamplingStagingRing310P:
    def __init__(self, device: Any, num_slots: int = _RING_SLOTS) -> None:
        import torch

        self.device = device
        self.num_slots = int(num_slots)
        self._cursor = 0
        self._int_cpu: list[Any] = [None] * self.num_slots
        self._int_gpu: list[Any] = [None] * self.num_slots
        self._flt_cpu: list[Any] = [None] * self.num_slots
        self._flt_gpu: list[Any] = [None] * self.num_slots
        self._aux_f32_cpu: list[Any] = [None] * self.num_slots
        self._aux_f32_gpu: list[Any] = [None] * self.num_slots
        self._aux_i64_cpu: list[Any] = [None] * self.num_slots
        self._aux_i64_gpu: list[Any] = [None] * self.num_slots
        self._aux_bool_cpu: list[Any] = [None] * self.num_slots
        self._aux_bool_gpu: list[Any] = [None] * self.num_slots
        self._events = [torch.npu.Event() for _ in range(self.num_slots)]
        self._recorded = [False] * self.num_slots

    def acquire_slot(self) -> int:
        slot = self._cursor
        self._cursor = (slot + 1) % self.num_slots
        if self._recorded[slot]:
            self._events[slot].synchronize()
            self._recorded[slot] = False
        return slot

    def mark_slot_submitted(self, slot: int) -> None:
        self._events[slot].record()
        self._recorded[slot] = True

    def _ensure_pair(self, cpu_list: list[Any], gpu_list: list[Any], slot: int, n: int, dtype: Any) -> tuple[Any, Any]:
        import torch

        elem_size = torch.empty((), dtype=dtype).element_size()
        align_elems = max(1, 32 // elem_size)
        need = ((max(n, 1) + align_elems - 1) // align_elems) * align_elems
        c = cpu_list[slot]
        g = gpu_list[slot]
        if c is None or int(c.numel()) < need:
            cap = max(need, 64)
            c = torch.empty(cap, dtype=dtype, device="cpu", pin_memory=True)
            g = torch.empty(cap, dtype=dtype, device=self.device)
            cpu_list[slot] = c
            gpu_list[slot] = g
        return c, g

    def copy_i32(self, slot: int, arr: np.ndarray) -> Any:
        import torch

        n = int(arr.size)
        c, g = self._ensure_pair(self._int_cpu, self._int_gpu, slot, n, torch.int32)
        c.numpy()[:n] = arr.reshape(-1)
        copy_n = ((n + 7) // 8) * 8
        g[:copy_n].copy_(c[:copy_n], non_blocking=True)
        return g[:n]

    def copy_f32(self, slot: int, arr: np.ndarray) -> Any:
        import torch

        n = int(arr.size)
        c, g = self._ensure_pair(self._flt_cpu, self._flt_gpu, slot, n, torch.float32)
        c.numpy()[:n] = arr.reshape(-1)
        copy_n = ((n + 7) // 8) * 8
        g[:copy_n].copy_(c[:copy_n], non_blocking=True)
        return g[:n]

    def copy_aux_f32(self, slot: int, arr: np.ndarray) -> Any:
        import torch

        n = int(arr.size)
        c, g = self._ensure_pair(self._aux_f32_cpu, self._aux_f32_gpu, slot, n, torch.float32)
        c.numpy()[:n] = arr.reshape(-1)
        copy_n = ((n + 7) // 8) * 8
        g[:copy_n].copy_(c[:copy_n], non_blocking=True)
        return g[:n]

    def copy_aux_i64(self, slot: int, arr: np.ndarray) -> Any:
        import torch

        n = int(arr.size)
        c, g = self._ensure_pair(self._aux_i64_cpu, self._aux_i64_gpu, slot, n, torch.int64)
        c.numpy()[:n] = arr.reshape(-1)
        copy_n = ((n + 3) // 4) * 4
        g[:copy_n].copy_(c[:copy_n], non_blocking=True)
        return g[:n]

    def copy_aux_bool(self, slot: int, arr: np.ndarray) -> Any:
        import torch

        n = int(arr.size)
        c, g = self._ensure_pair(self._aux_bool_cpu, self._aux_bool_gpu, slot, n, torch.bool)
        c.numpy()[:n] = arr.reshape(-1)
        copy_n = ((n + 31) // 32) * 32
        g[:copy_n].copy_(c[:copy_n], non_blocking=True)
        return g[:n]


def _get_staging_ring(device: Any) -> _SamplingStagingRing310P:
    key = str(device)
    ring = _SAMPLING_STAGING_RINGS.get(key)
    if ring is None:
        ring = _SamplingStagingRing310P(device)
        _SAMPLING_STAGING_RINGS[key] = ring
    return ring


def _draw_uniforms_cpu_batch(
    rngs: list[np.random.Generator],
    temps: np.ndarray,
    num_reqs: int,
    width: int,
    *,
    need_sample: bool,
    chunked: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    u_acc = np.zeros((num_reqs, width), dtype=np.float32)
    u_samp = np.zeros((num_reqs, width), dtype=np.float32) if need_sample else None
    for b in range(num_reqs):
        if chunked[b] or float(temps[b]) < _SAMPLING_EPS:
            continue
        rng = rngs[b]
        acc_vals = rng.random(width, dtype=np.float64)
        np.maximum(acc_vals, _UNIFORM_TINY, out=acc_vals)
        u_acc[b, :] = acc_vals.astype(np.float32)
        if u_samp is not None:
            u_samp[b, :] = rng.random(width, dtype=np.float64).astype(np.float32)
    return u_acc, u_samp


# ---------------------------------------------------------------------------
# Pure CPU exact reference (for offline unit tests & CPU fallback parity)
# ---------------------------------------------------------------------------


def _sample_discrete_cpu(ids: np.ndarray, probs: np.ndarray, u: float) -> int:
    if ids.size == 0:
        return 0
    if ids.size == 1:
        return int(ids[0])
    cdf = np.cumsum(probs, dtype=np.float64)
    total = float(cdf[-1])
    if not (total > 0.0):
        return int(ids[0])
    idx = int(np.searchsorted(cdf, float(u) * total, side="right"))
    return int(ids[min(idx, ids.size - 1)])


def filter_target_logits_cpu(
    raw_logits: np.ndarray,
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact Muse Glimmer post-processed target distribution ``(ids, probs)``."""
    x = raw_logits.astype(np.float64, copy=True)
    if output_multiplier != 1.0:
        x *= float(output_multiplier)
    if final_logit_softcapping is not None and float(final_logit_softcapping) > 0.0:
        cap = float(final_logit_softcapping)
        x = np.tanh(x / cap) * cap

    vocab = x.size
    if temperature < _SAMPLING_EPS:
        best = int(np.argmax(x))
        return np.array([best], dtype=np.int32), np.array([1.0], dtype=np.float64)

    scaled = x / float(temperature)
    if 0 < top_k < vocab:
        top_idx = np.argpartition(scaled, -top_k)[-top_k:]
        order = np.argsort(-scaled[top_idx], kind="mergesort")
        ids = top_idx[order].astype(np.int32)
        vals = scaled[ids]
    else:
        order = np.argsort(-scaled, kind="mergesort")
        ids = order.astype(np.int32)
        vals = scaled[ids]

    vals = vals - vals[0]
    if min_p > 0.0:
        keep_mp = vals >= np.log(max(float(min_p), 1e-30))
        keep_mp[0] = True
        ids = ids[keep_mp]
        vals = vals[keep_mp]

    exps = np.exp(np.clip(vals, -80.0, 0.0))
    probs = exps / float(exps.sum())
    if top_p < 1.0 - 1e-6 and ids.size > 1:
        cum = np.cumsum(probs)
        cutoff_idx = int(np.searchsorted(cum, float(top_p), side="left"))
        keep_n = min(ids.size, max(1, cutoff_idx + 1))
        ids = ids[:keep_n]
        probs = probs[:keep_n]
        probs = probs / float(probs.sum())
    return ids, probs


def lossless_sparse_reject_cpu_ref(
    raw_target_logits: np.ndarray,    # [S + 1, V] float32 (before output_multiplier & softcap)
    draft_tokens: np.ndarray,         # [S] int32
    sparse_cand_ids: np.ndarray,      # [S, K] int32
    sparse_cand_probs: np.ndarray,    # [S, K] float32
    *,
    temperature: float,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    output_multiplier: float = 1.0,
    final_logit_softcapping: float | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[list[int], int]:
    """Single-request lossless Leviathan rejection sampler with SparseDraftProbs.

    Returns ``(emitted_tokens, num_accepted_draft_tokens)`` where ``len(emitted_tokens)``
    is ``num_accepted_draft_tokens + 1`` (up to ``S + 1`` when all ``S`` drafts pass
    and the bonus token is sampled).
    """
    if rng is None:
        rng = np.random.default_rng(0)
    num_spec = int(draft_tokens.shape[0])
    assert raw_target_logits.shape[0] == num_spec + 1
    is_greedy = temperature < _SAMPLING_EPS

    emitted: list[int] = []
    accepted = 0
    for step in range(num_spec + 1):
        ids, probs = filter_target_logits_cpu(
            raw_target_logits[step],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            output_multiplier=output_multiplier,
            final_logit_softcapping=final_logit_softcapping,
        )
        is_bonus = step == num_spec
        if is_greedy:
            tok = int(ids[0])
            if not is_bonus and int(draft_tokens[step]) == tok:
                emitted.append(tok)
                accepted += 1
                continue
            emitted.append(tok)
            break

        u_acc = max(float(rng.random()), _UNIFORM_TINY)
        u_samp = float(rng.random())
        if not is_bonus:
            dt = int(draft_tokens[step])
            m = np.nonzero(ids == dt)[0]
            p_d = float(probs[m[0]]) if m.size > 0 else 0.0
            c_ids = sparse_cand_ids[step]
            c_probs = sparse_cand_probs[step]
            q_d = float(c_probs[c_ids == dt].sum())
            if q_d > 0.0 and u_acc * q_d < p_d:
                emitted.append(dt)
                accepted += 1
                continue
            res = probs.copy()
            for k_i in range(c_ids.size):
                hit = np.nonzero(ids == int(c_ids[k_i]))[0]
                if hit.size > 0:
                    res[hit[0]] -= float(c_probs[k_i])
            np.maximum(res, 0.0, out=res)
            rem = float(res.sum())
            if rem > 1e-12:
                tok = _sample_discrete_cpu(ids, res / rem, u_samp)
            else:
                tok = _sample_discrete_cpu(ids, probs, u_samp)
            emitted.append(tok)
            break

        emitted.append(_sample_discrete_cpu(ids, probs, u_samp))
        break
    return emitted, accepted


# ---------------------------------------------------------------------------
# Patch 1: Fix v0.34.0rc1-310p RejectionSampler310V2 stale input_ids_cpu bug
#          + SparseDraftProbs support in CPU fallback path
# ---------------------------------------------------------------------------


def _patch_rejection_sampler_310p_fix(mod: types.ModuleType) -> None:
    cls = getattr(mod, "RejectionSampler310V2", None)
    if cls is None or getattr(cls, "_muse_310p_fixed", False):
        return

    import torch

    orig_call = cls.__call__

    @functools.wraps(orig_call)
    def _fixed_rejection_call(self, logits, input_batch, draft_logits):
        idx_mapping_np = input_batch.idx_mapping_np
        temperature_np = getattr(self.sampler, "_temperature_np", None)
        any_random = (
            temperature_np is not None
            and idx_mapping_np is not None
            and bool(np.any(temperature_np[idx_mapping_np] >= _SAMPLING_EPS))
        )
        if (
            any_random
            and input_batch.input_ids is not None
            and input_batch.logits_indices is not None
            and input_batch.input_ids_cpu is not None
            and input_batch.logits_indices_np is not None
        ):
            # Fix stock v0.34.0rc1-310p bug: _prepare_token_inputs_cpu zeroes
            # input_ids_cpu on decode steps while writing real draft tokens only
            # to NPU input_batch.input_ids (causing 0% acceptance at T > 0!).
            real_ids_cpu = input_batch.input_ids[input_batch.logits_indices].detach().to("cpu")
            input_batch.input_ids_cpu[torch.from_numpy(input_batch.logits_indices_np)] = real_ids_cpu

        if any_random and isinstance(draft_logits, SparseDraftProbs):
            from vllm.v1.worker.gpu.sample.output import SamplerOutput
            from vllm_ascend._310p.worker.v2.spec_utils import get_num_sampled_and_rejected_cpu

            num_reqs = int(input_batch.num_reqs)
            expanded_idx_mapping = input_batch.expanded_idx_mapping
            input_ids = getattr(input_batch, "input_ids", None)
            logits_indices = getattr(input_batch, "logits_indices", None)
            if input_ids is not None and logits_indices is not None:
                input_ids = input_ids[logits_indices]
            processed = self.sampler.apply_sampling_params(
                logits,
                expanded_idx_mapping,
                idx_mapping_np,
                input_ids=input_ids,
                expanded_local_pos=getattr(input_batch, "expanded_local_pos", None),
            )
            probs_cpu = torch.softmax(processed.to(torch.float32), dim=-1).detach().to("cpu").numpy()
            draft_sampled_cpu = input_batch.input_ids_cpu[torch.from_numpy(input_batch.logits_indices_np)].to(torch.int32).numpy()
            cu_num_logits_np = input_batch.cu_num_logits_np[: num_reqs + 1]
            idx_np = idx_mapping_np[:num_reqs]
            temps_b = temperature_np[idx_np]
            rngs = [_get_req_cpu_rng(self.sampler, int(idx_np[b])) for b in range(num_reqs)]
            width = self.num_speculative_steps + 1
            chunked = input_batch.seq_lens_np[:num_reqs] < input_batch.prefill_len_np[:num_reqs]
            u_acc, u_samp = _draw_uniforms_cpu_batch(
                rngs, temps_b, num_reqs, width, need_sample=True, chunked=chunked
            )
            assert u_samp is not None

            sp_cids = draft_logits.cand_ids.detach().to("cpu").numpy()
            sp_cprobs = draft_logits.cand_probs.detach().to("cpu").numpy()
            sp_dtoks = draft_logits.draft_tokens.detach().to("cpu").numpy()
            sp_valid = draft_logits.valid_mask.detach().to("cpu").numpy()

            vocab = probs_cpu.shape[1]
            sampled_np = np.full((num_reqs, width), -1, dtype=np.int32)
            num_sampled_np = np.zeros(num_reqs, dtype=np.int32)
            for b in range(num_reqs):
                s0, s1 = int(cu_num_logits_np[b]), int(cu_num_logits_np[b + 1])
                if s1 <= s0:
                    continue
                is_g = float(temps_b[b]) < _SAMPLING_EPS
                acc = 0
                for row in range(s0, s1):
                    pos = min(row - s0, width - 1)
                    is_bonus = row >= s1 - 1
                    p_row = probs_cpu[row].astype(np.float64, copy=False)
                    if is_g:
                        tok = int(np.argmax(p_row))
                        if acc < self.num_speculative_steps and not is_bonus and int(draft_sampled_cpu[row + 1]) == tok:
                            sampled_np[b, acc] = tok
                            acc += 1
                            continue
                        sampled_np[b, acc] = tok
                        acc += 1
                        break
                    if acc < self.num_speculative_steps and not is_bonus:
                        dt = int(draft_sampled_cpu[row + 1])
                        p_d = float(p_row[dt]) if 0 <= dt < vocab else 0.0
                        use_sp = (row < sp_valid.shape[0] and int(sp_valid[row]) != 0 and int(sp_dtoks[row]) == dt)
                        if use_sp:
                            q_d = float(sp_cprobs[row][sp_cids[row] == dt].sum())
                            ok = (q_d > 0.0) and (float(u_acc[b, pos]) * q_d < p_d)
                        else:
                            ok = float(u_acc[b, pos]) < p_d
                        if ok:
                            sampled_np[b, acc] = dt
                            acc += 1
                            continue
                        res = p_row.copy()
                        if use_sp:
                            for k_i in range(sp_cids.shape[1]):
                                cid = int(sp_cids[row, k_i])
                                if 0 <= cid < vocab:
                                    res[cid] -= float(sp_cprobs[row, k_i])
                            np.maximum(res, 0.0, out=res)
                        elif 0 <= dt < vocab:
                            res[dt] = 0.0
                        rem = float(res.sum())
                        if rem <= 1e-12:
                            res = p_row
                            rem = float(res.sum())
                        cdf = np.cumsum(res, dtype=np.float64)
                        tok = int(np.searchsorted(cdf, float(u_samp[b, pos]) * rem, side="right"))
                        sampled_np[b, acc] = min(tok, vocab - 1)
                        acc += 1
                        break
                    cdf = np.cumsum(p_row, dtype=np.float64)
                    tok = int(np.searchsorted(cdf, float(u_samp[b, pos]) * float(cdf[-1]), side="right"))
                    sampled_np[b, acc] = min(tok, vocab - 1)
                    acc += 1
                    break
                num_sampled_np[b] = max(acc, 1)

            sampled_cpu = torch.from_numpy(sampled_np)
            num_sampled_cpu = torch.from_numpy(num_sampled_np)
            sampled = sampled_cpu.to(device=logits.device, non_blocking=True)
            num_sampled, num_rejected, num_sampled_cpu, num_rejected_cpu = get_num_sampled_and_rejected_cpu(
                num_sampled_cpu,
                input_batch.seq_lens_np[:num_reqs],
                cu_num_logits_np,
                idx_np,
                input_batch.prefill_len_np[:num_reqs],
                logits.device,
            )
            self.sampled_tokens_cpu[:num_reqs].copy_(sampled_cpu)
            self.num_sampled_cpu[:num_reqs].copy_(num_sampled_cpu)
            self.num_rejected_cpu[:num_reqs].copy_(num_rejected_cpu)
            self._copy_pending = False
            logprobs_tensors = self._build_logprobs_tensors(
                logits=logits,
                sampled=sampled,
                num_sampled=num_sampled,
                cu_num_logits_np=cu_num_logits_np,
                idx_mapping_np=idx_mapping_np,
            )
            return SamplerOutput(
                sampled_token_ids=sampled,
                logprobs_tensors=logprobs_tensors,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
            )

        return orig_call(self, logits, input_batch, None if isinstance(draft_logits, SparseDraftProbs) else draft_logits)

    cls.__call__ = _fixed_rejection_call
    cls._muse_310p_fixed = True
    logger.info("[sampling_muse_310p] Patched RejectionSampler310V2 (input_ids_cpu bugfix + SparseDraftProbs fallback).")


# ---------------------------------------------------------------------------
# Patch 2: Zero-sync static-shape greedy rejection
# ---------------------------------------------------------------------------


def _patch_rejection_greedy_310p(mod: types.ModuleType) -> None:
    orig_fn = getattr(mod, "rejection_greedy_sample_pytorch", None)
    if orig_fn is None or getattr(orig_fn, "_muse_310p_patched", False):
        return

    import torch

    def _rejection_greedy_zero_sync(
        output_token_ids: torch.Tensor,
        cu_num_draft_tokens: torch.Tensor,
        draft_token_ids: torch.Tensor,
        target_argmax: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        draft_tokens_per_req: list[int],
        max_spec_len: int,
        is_greedy: torch.Tensor | None = None,
    ) -> None:
        batch_size = int(output_token_ids.size(0))
        if batch_size == 0:
            return
        if (
            max_spec_len > 0
            and len(draft_tokens_per_req) == batch_size
            and min(draft_tokens_per_req) == max_spec_len
            and max(draft_tokens_per_req) == max_spec_len
        ):
            k = max_spec_len
            out_dtype = output_token_ids.dtype
            draft_2d = draft_token_ids.reshape(batch_size, k)
            target_2d = target_argmax.reshape(batch_size, k).to(out_dtype)
            bonus_2d = bonus_token_ids.reshape(batch_size, 1).to(out_dtype)
            mismatch = (draft_2d != target_2d).to(torch.int32)
            cum_mismatch = torch.cumsum(mismatch, dim=1)
            first_col = torch.ones((batch_size, 1), dtype=torch.bool, device=output_token_ids.device)
            emit_target = first_col if k == 1 else torch.cat((first_col, cum_mismatch[:, :-1] == 0), dim=1)
            emit_bonus = cum_mismatch[:, -1:] == 0
            emit_mask = torch.cat((emit_target, emit_bonus), dim=1)
            if is_greedy is not None:
                emit_mask = emit_mask & is_greedy.reshape(batch_size, 1).to(torch.bool)
            candidates = torch.cat((target_2d, bonus_2d), dim=1)
            output_token_ids[:, : k + 1].copy_(torch.where(emit_mask, candidates, output_token_ids[:, : k + 1]))
            return
        orig_fn(
            output_token_ids, cu_num_draft_tokens, draft_token_ids, target_argmax,
            bonus_token_ids, draft_tokens_per_req, max_spec_len, is_greedy=is_greedy,
        )

    _rejection_greedy_zero_sync._muse_310p_patched = True  # type: ignore[attr-defined]
    mod.rejection_greedy_sample_pytorch = _rejection_greedy_zero_sync
    rs_mod = sys.modules.get("vllm_ascend._310p.worker.v2.rejection_sampler")
    if rs_mod is not None:
        rs_mod.rejection_greedy_sample_pytorch = _rejection_greedy_zero_sync


# ---------------------------------------------------------------------------
# Patch 3: Zero-D2H-Sync Sharded Sampling + Muse Logit Post + SparseDraftProbs
# ---------------------------------------------------------------------------


def _build_sampler_return_npu_non_spec(runner: Any, sampled: Any, input_batch: Any, idx_mapping_np: np.ndarray, num_reqs: int):
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    can_sample_np = input_batch.seq_lens_np[:num_reqs] >= input_batch.prefill_len_np[:num_reqs]
    runner._sampled_tokens_cpu = None
    if runner.speculator is not None or runner.sampler.needs_cpu_token_history(idx_mapping_np):
        runner._sampled_tokens_cpu = sampled.detach().to("cpu")
    np.copyto(runner._num_sampled_staging.np[:num_reqs], can_sample_np, casting="unsafe")
    runner._num_sampled_cpu = runner._num_sampled_staging.cpu[:num_reqs]
    runner._num_rejected_cpu = runner._num_rejected_staging.cpu[:num_reqs]
    num_sampled = runner._num_sampled_staging.gpu[:num_reqs]
    runner._num_sampled_staging.copy_to_gpu(num_reqs)
    num_rejected = runner._num_rejected_staging.gpu[:num_reqs]
    return (
        SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        ),
        num_sampled,
        num_rejected,
    )


def _build_sampler_return_npu_spec(runner: Any, sampled: Any, num_sampled: Any, num_rejected: Any, num_reqs: int, width: int):
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    rs = runner.rejection_sampler
    packed_len = num_reqs * (width + 2)
    rs._packed_cpu[:packed_len].copy_(rs._packed_dev[:packed_len], non_blocking=True)
    rs._copy_event.record()
    rs._copy_pending = True
    rs._pending_num_reqs = num_reqs

    runner._sampled_tokens_cpu = rs.sampled_tokens_cpu[:num_reqs]
    runner._num_sampled_cpu = rs.num_sampled_cpu[:num_reqs]
    runner._num_rejected_cpu = rs.num_rejected_cpu[:num_reqs]
    return (
        SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
        ),
        num_sampled,
        num_rejected,
    )


def _exclude_candidates(noisy, local_ids, in_shard, valid_row):
    """Mask only in-shard realized-support tokens for Gumbel residuals.

    Clamped foreign IDs can collide with true local columns 0 or V-1. Route
    invalid writes to a selected local support column (all values -inf), or
    leave the row untouched when there is no local support.
    """
    import torch

    mask = in_shard & valid_row.unsqueeze(1)
    first = torch.where(mask, local_ids, 0).max(dim=1, keepdim=True).values
    dst = torch.where(mask, local_ids, first)
    vals = torch.where(mask.any(dim=1, keepdim=True), float("-inf"), noisy.gather(1, dst))
    noisy.scatter_(1, dst, vals)


def _extract_sparse_draft_probs(speculator: Any, input_batch: Any, num_rows: int) -> SparseDraftProbs | None:
    if speculator is None:
        return None
    getter = getattr(speculator, "get_sparse_draft_probs", None)
    if callable(getter):
        sp = getter(input_batch, num_rows)
        if isinstance(sp, SparseDraftProbs) and sp.cand_ids.shape[0] >= num_rows:
            return sp
    dl = getattr(speculator, "draft_logits", None)
    if isinstance(dl, SparseDraftProbs) and dl.cand_ids.shape[0] >= num_rows:
        return dl
    return None


def _patch_sharded_sample_muse_310p(mod: types.ModuleType) -> None:
    cls = getattr(mod, "NPUModelRunner310V2", None)
    if cls is None or getattr(cls, "_muse_310p_sharded_sample_patched", False):
        return

    import torch
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )

    orig_sample = cls.sample
    topk_cap = max(1, int(os.getenv("MUSE_SHARDED_TOPK_CAP", str(_DEFAULT_TOPK_CAP))))
    topp_probe = max(16, int(os.getenv("MUSE_SHARDED_TOPP_PROBE", str(_DEFAULT_TOPP_PROBE))))

    def fallback(runner, hidden_states, batch, grammar):
        # MRv2 forwards speculator.draft_logits, not get_sparse_draft_probs.
        # Preserve the actual q when grammar/penalties/logprobs or the top-p
        # probe take the full-logits path. Treating q as one-hot biases p.
        spec = getattr(runner, "speculator", None)
        if spec is None or not batch.num_draft_tokens:
            return orig_sample(runner, hidden_states, batch, grammar)
        previous = spec.draft_logits
        spec.draft_logits = _extract_sparse_draft_probs(spec, batch, int(batch.cu_num_logits_np[batch.num_reqs]))
        try:
            return orig_sample(runner, hidden_states, batch, grammar)
        finally:
            spec.draft_logits = previous

    @functools.wraps(orig_sample)
    def _sharded_sample_muse_310p(self, hidden_states, input_batch, grammar_output):
        lm_info = _resolve_lm_head_and_logit_post(self.model) if grammar_output is None else None
        if lm_info is None:
            return fallback(self, hidden_states, input_batch, grammar_output)

        num_reqs = int(input_batch.num_reqs)
        if num_reqs <= 0:
            return fallback(self, hidden_states, input_batch, grammar_output)

        sampler = self.sampler
        idx_mapping_np = input_batch.idx_mapping_np[:num_reqs]

        if (
            sampler._batch_max_num_logprobs(idx_mapping_np) is not None
            or bool(np.any(sampler._use_penalty[idx_mapping_np]))
            or bool(np.any(sampler._use_allowed[idx_mapping_np]))
            or bool(np.any(sampler._use_logit_bias[idx_mapping_np]))
            or bool(np.any(sampler._use_bad_words[idx_mapping_np]))
        ):
            return fallback(self, hidden_states, input_batch, grammar_output)

        logits_processor, lm_head, out_mult, logit_cap = lm_info
        cu_num_logits_np = input_batch.cu_num_logits_np[: num_reqs + 1]
        m = int(cu_num_logits_np[-1])
        if m <= 0:
            return fallback(self, hidden_states, input_batch, grammar_output)

        has_spec = input_batch.num_draft_tokens > 0 and self.rejection_sampler is not None
        num_spec_steps = int(self.rejection_sampler.num_speculative_steps) if has_spec else 0
        chunked_np = (input_batch.seq_lens_np[:num_reqs] < input_batch.prefill_len_np[:num_reqs]).astype(np.int32)
        if not has_spec and chunked_np.all():
            skipped = torch.full((num_reqs, 1), -1, dtype=torch.int32, device=hidden_states.device)
            return _build_sampler_return_npu_non_spec(self, skipped, input_batch, idx_mapping_np, num_reqs)
        tp_size = int(get_tensor_model_parallel_world_size())
        tp_rank = int(get_tensor_model_parallel_rank())

        shard = lm_head.shard_indices
        vocab_start = int(shard.org_vocab_start_index)
        org_vocab_end = int(shard.org_vocab_end_index)
        num_valid = max(0, org_vocab_end - vocab_start)
        vocab_size = int(getattr(lm_head, "org_vocab_size", 0) or sampler.vocab_size or (vocab_start + num_valid))
        if sampler.vocab_size <= 0 and vocab_size > 0:
            sampler._maybe_bind_vocab_size(vocab_size)

        temps = sampler._temperature_np[idx_mapping_np]
        top_ks = sampler._top_k_np[idx_mapping_np]
        top_ps = sampler._top_p_np[idx_mapping_np]
        min_ps = sampler._min_p_np[idx_mapping_np]

        any_random = bool(np.any(temps >= _SAMPLING_EPS))
        ascendc_lib = get_dflash2_muse_ascendc_lib()

        sel_hidden = hidden_states[input_batch.logits_indices]
        local_logits = logits_processor(lm_head, sel_hidden, embedding_bias=None, skip_gather=True)
        if local_logits is None:
            return fallback(self, hidden_states, input_batch, grammar_output)
        if num_valid < int(local_logits.shape[-1]):
            local_logits = local_logits[..., :num_valid]
        device = local_logits.device

        width = (num_spec_steps + 1) if has_spec else 1
        rs = self.rejection_sampler if has_spec else None
        packed_len = num_reqs * (width + 2)
        can_use_packed_dev = (
            has_spec
            and rs is not None
            and hasattr(rs, "_packed_dev")
            and rs._packed_dev.device == device
            and rs._packed_dev.dtype == torch.int32
            and rs._packed_dev.is_contiguous()
            and int(rs._packed_dev.numel()) >= packed_len
        )

        # ------------------------------------------------------------------
        # Fast Path 0: Pure Greedy (T=0) -> strictly monotonic invariance!
        # ------------------------------------------------------------------
        if not any_random and ascendc_lib is not None and device.type == "npu" and tp_size <= 8 and (not has_spec or can_use_packed_dev):
            ring = _get_staging_ring(device)
            slot = ring.acquire_slot()
            int_meta_np = np.concatenate((
                cu_num_logits_np.astype(np.int32, copy=False),
                np.ones(num_reqs, dtype=np.int32),
                chunked_np,
            ))
            flt_meta_np = np.zeros(3 * num_reqs + 2 * num_reqs * width, dtype=np.float32)
            int_meta_gpu = ring.copy_i32(slot, int_meta_np)
            flt_meta_gpu = ring.copy_f32(slot, flt_meta_np)

            local_max_v, local_max_i = local_logits.max(dim=-1, keepdim=True)
            local_gidx = local_max_i.to(torch.int32) + vocab_start
            packed = torch.stack((local_max_v.to(torch.float32), local_gidx.to(torch.float32)), dim=-1).contiguous()
            gathered = tensor_model_parallel_all_gather(packed, dim=0) if tp_size > 1 else packed
            if not gathered.is_contiguous():
                gathered = gathered.contiguous()

            sampled_inputs_npu = None
            if has_spec:
                sampled_inputs_npu = input_batch.input_ids[input_batch.logits_indices]
                if sampled_inputs_npu.dtype != torch.int32 or not sampled_inputs_npu.is_contiguous():
                    sampled_inputs_npu = sampled_inputs_npu.to(torch.int32).contiguous()

            sampled = torch.empty((num_reqs, width), dtype=torch.int32, device=device)
            num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=device)
            num_rejected = torch.empty((num_reqs,), dtype=torch.int32, device=device)
            stream_ptr = int(torch.npu.current_stream().npu_stream)
            rc = ascendc_lib.launch_dflash2_sampling_topk_reject_310p(
                stream_ptr,
                int(gathered.data_ptr()),
                int(sampled_inputs_npu.data_ptr()) if sampled_inputs_npu is not None else 0,
                int(int_meta_gpu.data_ptr()),
                int(flt_meta_gpu.data_ptr()),
                0, 0, 0, 0, 0,
                int(sampled.data_ptr()),
                int(num_sampled.data_ptr()),
                int(num_rejected.data_ptr()),
                int(rs._packed_dev.data_ptr()) if (has_spec and rs is not None) else 0,
                0,
                int(tp_size), int(m), 1, int(num_reqs), int(num_spec_steps),
                1 if has_spec else 0, int(vocab_size), 0, 0, 0,
            )
            ring.mark_slot_submitted(slot)
            if rc == 0:
                if not has_spec:
                    return _build_sampler_return_npu_non_spec(self, sampled, input_batch, idx_mapping_np, num_reqs)
                return _build_sampler_return_npu_spec(self, sampled, num_sampled, num_rejected, num_reqs, width)

        if not any_random:
            return fallback(self, hidden_states, input_batch, grammar_output)

        # ------------------------------------------------------------------
        # Non-Greedy Paths (T > 0) with Muse Logit Post + SparseDraftProbs
        # ------------------------------------------------------------------
        random_mask = temps >= _SAMPLING_EPS
        rand_ks = [int(k) for k in top_ks[random_mask]]
        rand_ps = [float(p) for p in top_ps[random_mask]]
        rand_mps = [float(mp) for mp in min_ps[random_mask]]
        norm_ks = [k if (0 < k < vocab_size) else vocab_size for k in rand_ks]

        all_bounded_topk = all(k <= topk_cap for k in norm_ks)
        all_plain_temp = all((k >= vocab_size and p >= 1.0 - 1e-6 and mp <= 0.0) for k, p, mp in zip(norm_ks, rand_ps, rand_mps))
        all_truncated = all((k <= topp_probe or p < 1.0 - 1e-6 or mp > 0.0) for k, p, mp in zip(norm_ks, rand_ps, rand_mps))
        if not (all_bounded_topk or all_plain_temp or all_truncated):
            return fallback(self, hidden_states, input_batch, grammar_output)

        sparse_dp = _extract_sparse_draft_probs(self.speculator, input_batch, m) if has_spec else None
        has_sparse = sparse_dp is not None and int(sparse_dp.cand_ids.shape[1]) <= 32
        sparse_k = int(sparse_dp.cand_ids.shape[1]) if has_sparse else 0

        counts = np.diff(cu_num_logits_np)
        row_to_batch = np.repeat(np.arange(num_reqs, dtype=np.int32), counts)
        rngs = [_get_req_cpu_rng(sampler, int(idx_mapping_np[b])) for b in range(num_reqs)]

        global _SAMPLING_ASCENDC_LOGGED

        # ------------------------------------------------------------------
        # Regime 1: Bounded top_k <= 256 (e.g. T=0.6, top_p=0.95, top_k=20)
        # Monotonic topk FIRST -> apply output_multiplier & softcap ONLY on [M, k]!
        # ------------------------------------------------------------------
        if all_bounded_topk and ascendc_lib is not None and device.type == "npu" and tp_size <= 8 and (not has_spec or can_use_packed_dev):
            k_eff = min(max(norm_ks), num_valid)
            if tp_size * k_eff <= 2048:
                ring = _get_staging_ring(device)
                slot = ring.acquire_slot()
                all_norm_ks_np = np.where((top_ks > 0) & (top_ks < vocab_size), top_ks, vocab_size).astype(np.int32)
                int_meta_np = np.concatenate((cu_num_logits_np.astype(np.int32, copy=False), all_norm_ks_np, chunked_np))
                inv_temp_r1 = np.where(temps >= _SAMPLING_EPS, 1.0 / np.maximum(temps, _SAMPLING_EPS), 0.0).astype(np.float32)
                log_min_p_r1 = np.where(min_ps > 0.0, np.log(np.maximum(min_ps, 1e-30)), -1e30).astype(np.float32)
                u_acc, u_samp = _draw_uniforms_cpu_batch(rngs, temps, num_reqs, width, need_sample=True, chunked=chunked_np)
                assert u_samp is not None
                flt_meta_np = np.concatenate((
                    inv_temp_r1, top_ps.astype(np.float32, copy=False), log_min_p_r1,
                    u_acc.reshape(-1), u_samp.reshape(-1),
                ))
                int_meta_gpu = ring.copy_i32(slot, int_meta_np)
                flt_meta_gpu = ring.copy_f32(slot, flt_meta_np)

                local_top_vals, local_top_idx = torch.topk(local_logits, k=k_eff, dim=-1, largest=True, sorted=True)
                local_top_vals_f32 = apply_muse_logit_post(local_top_vals.to(torch.float32), out_mult, logit_cap)
                local_top_gidx = local_top_idx.to(torch.int32) + vocab_start
                packed = torch.stack((local_top_vals_f32, local_top_gidx.to(torch.float32)), dim=-1).contiguous()
                gathered = tensor_model_parallel_all_gather(packed, dim=0) if tp_size > 1 else packed
                if not gathered.is_contiguous():
                    gathered = gathered.contiguous()

                sampled_inputs_npu = None
                if has_spec:
                    sampled_inputs_npu = input_batch.input_ids[input_batch.logits_indices]
                    if sampled_inputs_npu.dtype != torch.int32 or not sampled_inputs_npu.is_contiguous():
                        sampled_inputs_npu = sampled_inputs_npu.to(torch.int32).contiguous()

                sampled = torch.empty((num_reqs, width), dtype=torch.int32, device=device)
                num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=device)
                num_rejected = torch.empty((num_reqs,), dtype=torch.int32, device=device)
                stream_ptr = int(torch.npu.current_stream().npu_stream)
                rc = ascendc_lib.launch_dflash2_sampling_topk_reject_310p(
                    stream_ptr,
                    int(gathered.data_ptr()),
                    int(sampled_inputs_npu.data_ptr()) if sampled_inputs_npu is not None else 0,
                    int(int_meta_gpu.data_ptr()),
                    int(flt_meta_gpu.data_ptr()),
                    int(sparse_dp.cand_ids.data_ptr()) if has_sparse else 0,
                    int(sparse_dp.cand_probs.data_ptr()) if has_sparse else 0,
                    int(sparse_dp.draft_tokens.data_ptr()) if has_sparse else 0,
                    int(sparse_dp.valid_mask.data_ptr()) if has_sparse else 0,
                    0,
                    int(sampled.data_ptr()),
                    int(num_sampled.data_ptr()),
                    int(num_rejected.data_ptr()),
                    int(rs._packed_dev.data_ptr()) if (has_spec and rs is not None) else 0,
                    0,
                    int(tp_size), int(m), int(k_eff), int(num_reqs), int(num_spec_steps),
                    1 if has_spec else 0, int(vocab_size),
                    1 if has_sparse else 0, int(sparse_k), 0,
                )
                ring.mark_slot_submitted(slot)
                if rc == 0:
                    if not _SAMPLING_ASCENDC_LOGGED:
                        _SAMPLING_ASCENDC_LOGGED = True
                        logger.info(
                            "[sampling_muse_310p] Activated Ascend C++ zero-D2H-sync sampling "
                            "(Regime 1 top_k=%d, mult=%.4f, cap=%s, sparse=%s, spec=%d, TP=%d).",
                            k_eff, out_mult, logit_cap, has_sparse, num_spec_steps, tp_size,
                        )
                    if not has_spec:
                        return _build_sampler_return_npu_non_spec(self, sampled, input_batch, idx_mapping_np, num_reqs)
                    return _build_sampler_return_npu_spec(self, sampled, num_sampled, num_rejected, num_reqs, width)

        # ------------------------------------------------------------------
        # Prepare FP32 post-processed & temperature-scaled local shard
        # for Regime 2B (plain temp) & Regime 2A (top_p / min_p)
        # ------------------------------------------------------------------
        ring_r2 = _get_staging_ring(device) if device.type == "npu" else None
        slot_r2 = ring_r2.acquire_slot() if ring_r2 is not None else -1

        inv_temp_np = np.where(temps >= _SAMPLING_EPS, 1.0 / np.maximum(temps, _SAMPLING_EPS), 1.0).astype(np.float32)
        if ring_r2 is not None:
            row_inv_temp = ring_r2.copy_aux_f32(slot_r2, inv_temp_np[row_to_batch]).unsqueeze(1)
        else:
            row_inv_temp = torch.from_numpy(inv_temp_np[row_to_batch]).to(device=device, non_blocking=True).unsqueeze(1)
        local_post_f32 = apply_muse_logit_post(local_logits.to(torch.float32), out_mult, logit_cap)
        scaled = local_post_f32 * row_inv_temp
        local_max = scaled.max(dim=-1, keepdim=True).values
        local_sum_exp = torch.exp(scaled - local_max).sum(dim=-1, keepdim=True)

        # ------------------------------------------------------------------
        # Regime 2B: Plain temperature > 0 (exact S_in / S_out Gumbel-Max)
        # ------------------------------------------------------------------
        if all_plain_temp and ascendc_lib is not None and device.type == "npu" and tp_size <= 8 and (not has_spec or can_use_packed_dev) and ring_r2 is not None:
            seeds_set = getattr(sampler, "_seeds_set", None)
            any_seeded = seeds_set is not None and bool(np.any(seeds_set[idx_mapping_np]))
            exp_noise = torch.empty(scaled.shape, dtype=torch.float32, device=device)
            if not any_seeded and not chunked_np.any():
                exp_noise.exponential_(generator=_get_rank_npu_generator(device, tp_rank))
            else:
                for b in range(num_reqs):
                    s0, s1 = int(cu_num_logits_np[b]), int(cu_num_logits_np[b + 1])
                    if s1 <= s0:
                        continue
                    if chunked_np[b]:
                        exp_noise[s0:s1].fill_(1.0)
                        continue
                    r_slot = int(idx_mapping_np[b])
                    g = _get_req_rank_npu_generator(sampler, r_slot, device, tp_rank) if seeds_set is not None and bool(seeds_set[r_slot]) else _get_rank_npu_generator(device, tp_rank)
                    exp_noise[s0:s1].exponential_(generator=g)

            noisy = scaled - torch.log(exp_noise.clamp_min_(1e-20))
            greedy_idx = scaled.argmax(dim=-1).to(torch.int32) + vocab_start
            best1_val, best1_idx = noisy.max(dim=-1)
            best1_gidx = best1_idx.to(torch.int32) + vocab_start

            sampled_inputs_npu = None
            if not has_spec:
                zeros = torch.zeros_like(best1_val)
                packed = torch.stack((
                    local_max.squeeze(-1), local_sum_exp.squeeze(-1), zeros,
                    best1_val, best1_gidx.to(torch.float32), zeros, zeros, greedy_idx.to(torch.float32),
                ), dim=-1).contiguous()
                use_sp_2b = False
                sp_k_2b = 0
            else:
                sampled_inputs_npu = input_batch.input_ids[input_batch.logits_indices]
                if sampled_inputs_npu.dtype != torch.int32 or not sampled_inputs_npu.is_contiguous():
                    sampled_inputs_npu = sampled_inputs_npu.to(torch.int32).contiguous()

                verify_idx_np = np.arange(m, dtype=np.int64) + 1
                bonus_mask_np = np.zeros(m, dtype=bool)
                for b in range(num_reqs):
                    end_r = int(cu_num_logits_np[b + 1]) - 1
                    if 0 <= end_r < m:
                        verify_idx_np[end_r] = end_r
                        bonus_mask_np[end_r] = True
                verify_idx_t = ring_r2.copy_aux_i64(slot_r2, verify_idx_np)
                bonus_mask_t = ring_r2.copy_aux_bool(slot_r2, bonus_mask_np)
                verify_draft_ids = sampled_inputs_npu.index_select(0, verify_idx_t).to(torch.int64)
                verify_draft_ids = torch.where(bonus_mask_t, torch.full_like(verify_draft_ids, -1), verify_draft_ids)

                in_shard_d = (verify_draft_ids >= vocab_start) & (verify_draft_ids < org_vocab_end)
                local_d = (verify_draft_ids - vocab_start).clamp(0, max(num_valid - 1, 0))
                gathered_d = scaled.gather(1, local_d.unsqueeze(1)).squeeze(1)
                local_draft_logit = torch.where(in_shard_d, gathered_d, torch.full_like(gathered_d, float("-inf")))

                if has_sparse:
                    assert sparse_dp is not None
                    c_ids = sparse_dp.cand_ids[:m].to(torch.int64)
                    c_valid_row = (sparse_dp.valid_mask[:m] != 0) & (sparse_dp.draft_tokens[:m].to(torch.int64) == verify_draft_ids)
                    c_in_shard = (c_ids >= vocab_start) & (c_ids < org_vocab_end)
                    local_c = (c_ids - vocab_start).clamp(0, max(num_valid - 1, 0))
                    gathered_c = scaled.gather(1, local_c)
                    local_cand_logits = torch.where(c_in_shard, gathered_c, torch.full_like(gathered_c, float("-inf")))

                    _exclude_candidates(noisy, local_c, c_in_shard, c_valid_row)

                    orig_noisy_d = noisy.gather(1, local_d.unsqueeze(1))
                    mask_d = (in_shard_d & (~c_valid_row)).unsqueeze(1)
                    noisy.scatter_(1, local_d.unsqueeze(1), torch.where(mask_d, torch.full_like(orig_noisy_d, float("-inf")), orig_noisy_d))

                    best_out_val, best_out_idx = noisy.max(dim=-1)
                    best_out_gidx = best_out_idx.to(torch.int32) + vocab_start
                    base8 = torch.stack((
                        local_max.squeeze(-1), local_sum_exp.squeeze(-1), local_draft_logit,
                        best1_val, best1_gidx.to(torch.float32),
                        best_out_val, best_out_gidx.to(torch.float32),
                        greedy_idx.to(torch.float32),
                    ), dim=-1)
                    packed = torch.cat((base8, local_cand_logits), dim=-1).contiguous()
                    use_sp_2b = True
                    sp_k_2b = sparse_k
                else:
                    orig_noisy_d = noisy.gather(1, local_d.unsqueeze(1))
                    noisy.scatter_(1, local_d.unsqueeze(1), torch.where(in_shard_d.unsqueeze(1), torch.full_like(orig_noisy_d, float("-inf")), orig_noisy_d))
                    best_out_val, best_out_idx = noisy.max(dim=-1)
                    best_out_gidx = best_out_idx.to(torch.int32) + vocab_start
                    packed = torch.stack((
                        local_max.squeeze(-1), local_sum_exp.squeeze(-1), local_draft_logit,
                        best1_val, best1_gidx.to(torch.float32),
                        best_out_val, best_out_gidx.to(torch.float32),
                        greedy_idx.to(torch.float32),
                    ), dim=-1).contiguous()
                    use_sp_2b = False
                    sp_k_2b = 0

            gathered = tensor_model_parallel_all_gather(packed, dim=0) if tp_size > 1 else packed
            if not gathered.is_contiguous():
                gathered = gathered.contiguous()

            is_greedy_np = (temps < _SAMPLING_EPS).astype(np.int32)
            int_meta_np = np.concatenate((cu_num_logits_np.astype(np.int32, copy=False), is_greedy_np, chunked_np))
            u_acc, u_samp = _draw_uniforms_cpu_batch(rngs, temps, num_reqs, width, need_sample=True, chunked=chunked_np)
            assert u_samp is not None
            flt_meta_np = np.concatenate((u_acc.reshape(-1), u_samp.reshape(-1)))
            int_meta_gpu = ring_r2.copy_i32(slot_r2, int_meta_np)
            flt_meta_gpu = ring_r2.copy_f32(slot_r2, flt_meta_np)

            sampled = torch.empty((num_reqs, width), dtype=torch.int32, device=device)
            num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=device)
            num_rejected = torch.empty((num_reqs,), dtype=torch.int32, device=device)
            stream_ptr = int(torch.npu.current_stream().npu_stream)
            rc = ascendc_lib.launch_dflash2_sampling_gumbel_reject_310p(
                stream_ptr,
                int(gathered.data_ptr()),
                int(sampled_inputs_npu.data_ptr()) if sampled_inputs_npu is not None else 0,
                int(int_meta_gpu.data_ptr()),
                int(flt_meta_gpu.data_ptr()),
                int(sparse_dp.cand_ids.data_ptr()) if use_sp_2b else 0,
                int(sparse_dp.cand_probs.data_ptr()) if use_sp_2b else 0,
                int(sparse_dp.draft_tokens.data_ptr()) if use_sp_2b else 0,
                int(sparse_dp.valid_mask.data_ptr()) if use_sp_2b else 0,
                int(sampled.data_ptr()),
                int(num_sampled.data_ptr()),
                int(num_rejected.data_ptr()),
                int(rs._packed_dev.data_ptr()) if (has_spec and rs is not None) else 0,
                int(tp_size), int(m), int(num_reqs), int(num_spec_steps),
                1 if has_spec else 0, 1 if use_sp_2b else 0, int(sp_k_2b),
            )
            ring_r2.mark_slot_submitted(slot_r2)
            if rc == 0:
                if not _SAMPLING_ASCENDC_LOGGED:
                    _SAMPLING_ASCENDC_LOGGED = True
                    logger.info(
                        "[sampling_muse_310p] Activated Ascend C++ zero-D2H-sync Regime 2B "
                        "(exact S_in/S_out SparseDraftProbs=%s, mult=%.4f, cap=%s, TP=%d).",
                        use_sp_2b, out_mult, logit_cap, tp_size,
                    )
                if not has_spec:
                    return _build_sampler_return_npu_non_spec(self, sampled, input_batch, idx_mapping_np, num_reqs)
                return _build_sampler_return_npu_spec(self, sampled, num_sampled, num_rejected, num_reqs, width)

        # ------------------------------------------------------------------
        # Regime 2A: top_p < 1.0 / min_p > 0 with unbounded top_k
        # ------------------------------------------------------------------
        if all_truncated and ascendc_lib is not None and device.type == "npu" and tp_size <= 8 and (not has_spec or can_use_packed_dev) and ring_r2 is not None:
            k_probe = min(topp_probe, num_valid)
            if tp_size * k_probe <= 2048:
                local_top_vals, local_top_idx = torch.topk(scaled, k=k_probe, dim=-1, largest=True, sorted=True)
                local_top_gidx = local_top_idx.to(torch.int32) + vocab_start
                packed_top = torch.stack((local_top_vals, local_top_gidx.to(torch.float32)), dim=-1).contiguous()
                stats_pair = torch.stack((local_max.squeeze(-1), local_sum_exp.squeeze(-1)), dim=-1).contiguous()
                gathered_top = tensor_model_parallel_all_gather(packed_top, dim=0) if tp_size > 1 else packed_top
                gathered_stats = tensor_model_parallel_all_gather(stats_pair, dim=0) if tp_size > 1 else stats_pair
                if not gathered_top.is_contiguous():
                    gathered_top = gathered_top.contiguous()
                if not gathered_stats.is_contiguous():
                    gathered_stats = gathered_stats.contiguous()

                all_norm_ks_np = np.where((top_ks > 0) & (top_ks < vocab_size), top_ks, vocab_size).astype(np.int32)
                int_meta_np = np.concatenate((cu_num_logits_np.astype(np.int32, copy=False), all_norm_ks_np, chunked_np))
                inv_temp_r2a = np.where(temps >= _SAMPLING_EPS, 1.0 / np.maximum(temps, _SAMPLING_EPS), 0.0).astype(np.float32)
                log_min_p_r2a = np.where(min_ps > 0.0, np.log(np.maximum(min_ps, 1e-30)), -1e30).astype(np.float32)
                u_acc, u_samp = _draw_uniforms_cpu_batch(rngs, temps, num_reqs, width, need_sample=True, chunked=chunked_np)
                assert u_samp is not None
                flt_meta_np = np.concatenate((
                    inv_temp_r2a, top_ps.astype(np.float32, copy=False), log_min_p_r2a,
                    u_acc.reshape(-1), u_samp.reshape(-1),
                ))
                int_meta_gpu = ring_r2.copy_i32(slot_r2, int_meta_np)
                flt_meta_gpu = ring_r2.copy_f32(slot_r2, flt_meta_np)

                sampled_inputs_npu = None
                if has_spec:
                    sampled_inputs_npu = input_batch.input_ids[input_batch.logits_indices]
                    if sampled_inputs_npu.dtype != torch.int32 or not sampled_inputs_npu.is_contiguous():
                        sampled_inputs_npu = sampled_inputs_npu.to(torch.int32).contiguous()

                sampled = torch.empty((num_reqs, width), dtype=torch.int32, device=device)
                num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=device)
                num_rejected = torch.empty((num_reqs,), dtype=torch.int32, device=device)
                fb_flag = torch.zeros((1,), dtype=torch.int32, device=device)
                stream_ptr = int(torch.npu.current_stream().npu_stream)
                rc = ascendc_lib.launch_dflash2_sampling_topk_reject_310p(
                    stream_ptr,
                    int(gathered_top.data_ptr()),
                    int(sampled_inputs_npu.data_ptr()) if sampled_inputs_npu is not None else 0,
                    int(int_meta_gpu.data_ptr()),
                    int(flt_meta_gpu.data_ptr()),
                    int(sparse_dp.cand_ids.data_ptr()) if has_sparse else 0,
                    int(sparse_dp.cand_probs.data_ptr()) if has_sparse else 0,
                    int(sparse_dp.draft_tokens.data_ptr()) if has_sparse else 0,
                    int(sparse_dp.valid_mask.data_ptr()) if has_sparse else 0,
                    int(gathered_stats.data_ptr()),
                    int(sampled.data_ptr()),
                    int(num_sampled.data_ptr()),
                    int(num_rejected.data_ptr()),
                    int(rs._packed_dev.data_ptr()) if (has_spec and rs is not None) else 0,
                    int(fb_flag.data_ptr()),
                    int(tp_size), int(m), int(k_probe), int(num_reqs), int(num_spec_steps),
                    1 if has_spec else 0, int(vocab_size),
                    1 if has_sparse else 0, int(sparse_k), 1,
                )
                ring_r2.mark_slot_submitted(slot_r2)
                if rc == 0 and int(fb_flag.item()) == 0:
                    if not has_spec:
                        return _build_sampler_return_npu_non_spec(self, sampled, input_batch, idx_mapping_np, num_reqs)
                    return _build_sampler_return_npu_spec(self, sampled, num_sampled, num_rejected, num_reqs, width)

        if ring_r2 is not None:
            ring_r2.mark_slot_submitted(slot_r2)
        return fallback(self, hidden_states, input_batch, grammar_output)

    _sharded_sample_muse_310p._muse_sampling_310p_patched = True  # type: ignore[attr-defined]
    cls.sample = _sharded_sample_muse_310p
    cls._muse_310p_sharded_sample_patched = True
    logger.info(
        "[sampling_muse_310p] Enabled TP-sharded Ascend C++ sampling & lossless SparseDraftProbs "
        "rejection on NPUModelRunner310V2 (topk_cap=%d, topp_probe=%d).", topk_cap, topp_probe,
    )


# ---------------------------------------------------------------------------
# Patch 4: Enable native torch_npu.npu_top_k_top_p on 310P fallback path
# ---------------------------------------------------------------------------


def _apply_top_k_top_p_npu_310p(logits: Any, k: Any | None, p: Any | None, has_topp_only_rows: bool = True) -> Any:
    del has_topp_only_rows
    if k is None and p is None:
        return logits
    import torch
    import torch_npu

    if p is not None and p.dtype != logits.dtype:
        p = p.to(dtype=logits.dtype)
    if k is not None and k.dtype != torch.int32:
        k = k.to(dtype=torch.int32)
    return torch_npu.npu_top_k_top_p(logits, p=p, k=k)


def _patch_npu_top_k_top_p_310p(mod: types.ModuleType) -> None:
    if getattr(mod, "_muse_310p_npu_topk_topp_patched", False):
        return
    try:
        import torch_npu
        if not hasattr(torch_npu, "npu_top_k_top_p"):
            return
    except Exception:
        return
    if hasattr(mod, "apply_top_k_top_p"):
        mod.apply_top_k_top_p = _apply_top_k_top_p_npu_310p
    mod._muse_310p_npu_topk_topp_patched = True


# ---------------------------------------------------------------------------
# Unified lazy installer
# ---------------------------------------------------------------------------


def install_sampling_muse_310p_patches(eager: bool = False, *, on_module_imported=None) -> dict[str, str]:
    """Install Muse Glimmer 1.5 lossless DFlash-2 sampling & rejection patches lazily."""
    global _INSTALLED
    if _INSTALLED and not eager:
        return {"sampling_muse_310p": "already_installed"}

    status: dict[str, str] = {}
    if (
        os.getenv("MUSE_SAMPLING_310P", "1").strip().lower() in ("0", "false", "no", "off")
        or os.getenv("MUSE_SHARDED_SAMPLING", "1").strip().lower() in ("0", "false", "no", "off")
    ):
        _INSTALLED = True
        return {"sampling_muse_310p": "disabled"}

    hooks: list[tuple[str, Callable[[types.ModuleType], None]]] = [
        ("vllm_ascend._310p.worker.v2.rejection_sampler", _patch_rejection_sampler_310p_fix),
        ("vllm_ascend.worker.v2.sample.rejection_greedy", _patch_rejection_greedy_310p),
        ("vllm_ascend._310p.worker.v2.model_runner", _patch_sharded_sample_muse_310p),
    ]
    if os.getenv("MUSE_NPU_TOP_K_TOP_P", "1") == "1":
        hooks.append(("vllm_ascend._310p.worker.v2.sample", _patch_npu_top_k_top_p_310p))
        hooks.append(("vllm_ascend._310p.worker.v2.sampler", _patch_npu_top_k_top_p_310p))
        status["npu_top_k_top_p"] = "enabled"

    for mod_name, fn in hooks:
        (on_module_imported or _on_module_imported)(mod_name, fn)
        if eager:
            try:
                fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("Eager sampling_muse_310p patch for %s failed: %s", mod_name, exc)

    status["sampling_muse_310p"] = "enabled"
    _INSTALLED = True
    return status


install = install_sampling_muse_310p_patches

__all__ = [
    "SparseDraftProbs",
    "apply_muse_logit_post",
    "filter_target_logits_cpu",
    "get_dflash2_muse_ascendc_lib",
    "install",
    "install_sampling_muse_310p_patches",
    "lossless_sparse_reject_cpu_ref",
]
