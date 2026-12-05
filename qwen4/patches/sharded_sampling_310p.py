# SPDX-License-Identifier: Apache-2.0
"""Exact TP-Sharded Non-Greedy Sampling & MTP Rejection Sampling for Ascend 310P3.

Solves two critical production bottlenecks for ``temperature > 0`` serving on
Ascend 310P3 (TP=4, 248K vocab, Host-SHM HCCL, no Triton / no NPU_TOP_K_TOP_P):

1. **Upstream 310P 0% MTP acceptance bug fix** (``RejectionSampler310V2.__call__``):
   In stock ``vllm-ascend`` 310P MRv2, ``_prepare_token_inputs_cpu`` zeroes
   ``input_ids_cpu`` on every decode step and writes decode/draft token IDs only
   to NPU ``input_batch.input_ids``. However ``RejectionSampler310V2.__call__``
   reads ``input_batch.input_ids_cpu[logits_indices_np]`` when ``any_random`` is
   True, feeding ``draft_token=0`` to ``probabilistic_rejection_sample_cpu`` and
   causing 0.0% MTP acceptance (``accept_len=1.000``). Patching
   ``RejectionSampler310V2.__call__`` fixes even fallback paths (penalties,
   bad_words, logprobs, grammar).

2. **Exact TP-Sharded Non-Greedy Sampling & MTP Rejection Sampling**
   (``NPUModelRunner310V2.sample``, toggled by ``QWEN4_SHARDED_SAMPLING=1``):
   Eliminates the full 248K-vocab FP16 AllGather (1.5-6 MB over Host-SHM),
   full 248K FP32 ``logits.sort()`` in ``apply_top_k_top_p_pytorch`` (+9.3ms),
   full 248K softmax + 248K ``exponential_()`` + per-token D2H sync loops:

   - **Regime 1 (bounded ``top_k <= TOPK_CAP``, e.g. Qwen4 default ``top_k=20``)**:
     FP16 ``torch.topk`` on local ``[M, V/TP]`` -> single tiny AllGather of
     ``[M, k_eff, 2]`` FP32 (480 bytes at B=1, k=20!) -> exact CPU merge,
     temperature, ``min_p``, ``top_k``, ``top_p``, softmax & Leviathan
     probabilistic rejection sampling. Zero FP32 ``[M, V/TP]`` allocation.
   - **Regime 2A (``top_p < 1.0`` or ``min_p > 0`` with unbounded ``top_k``)**:
     Local ``[M, V/TP]`` FP32 ``(row_max, sum_exp)`` + ``topk(K_PROBE)`` ->
     single ~3 KB AllGather -> exact global ``Z`` & exact tail-mass proof
     (``sum(probs_topK) >= top_p`` -> 100% mathematically identical to full
     248K ``top_p`` with tail mass included in ascending cumsum!). Falls back
     cleanly only on rare flat-entropy steps where ``sum < top_p``.
   - **Regime 2B (plain ``temperature > 0``, ``top_p == 1.0``, ``top_k`` unset,
     ``min_p == 0``)**:
     Exact distributed Gumbel-Max with rank-independent NPU noise +
     ``topk(k=2)`` trick for zero-clone exact residual recovery on rejection +
     exact global ``p(draft_token)`` via owning-rank logit & global ``Z`` ->
     single 96-byte AllGather per rank (at B=1, M=3).

Standalone module: composes cleanly with ``runtime_opt_310p.py`` regardless of
import/install order (delegates pure-greedy batches directly to
``runtime_opt_310p`` and preserves ``QWEN4_STEP_TIMER`` accounting).
"""

from __future__ import annotations

import ctypes
import functools
import importlib
import importlib.abc
import logging
import math
import os
import sys
import time
import types
from collections.abc import Callable
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_INSTALLED = False
_HOOK_FINDER: "_ShardedSamplingPostImportFinder | None" = None

_SAMPLING_ASCENDC_LIB_UNSET = object()
_SAMPLING_ASCENDC_LIB: Any = _SAMPLING_ASCENDC_LIB_UNSET
_SAMPLING_ASCENDC_LOGGED: bool = False
_SAMPLING_STAGING_RINGS: dict[str, "_SamplingStagingRing310P"] = {}

_SAMPLING_EPS = 1e-5
_UNIFORM_TINY = float(np.finfo(np.float32).tiny)
_DEFAULT_TOPK_CAP = 256
_DEFAULT_TOPP_PROBE = 128
_RING_SLOTS = 8

# Synchronized CPU RNG for unseeded random sampling (identical seed & call
# sequence across all TP ranks -> bit-identical token draws on all ranks).
_SHARED_CPU_RNG: np.random.Generator | None = None
# Per-request seeded CPU RNG cache: req_idx -> (source_gen_ref, seed_val, rng)
# Holding source_gen_ref prevents Python from recycling the object's address before
# slot reuse, so identity check (`cached[0] is src`) reliably detects new requests.
_REQ_CPU_RNGS: dict[int, tuple[Any, int, np.random.Generator]] = {}
# Rank-unique NPU RNG for independent per-shard Gumbel noise in Regime 2B.
_RANK_NPU_GEN: dict[tuple[str, int], Any] = {}
# Per-request seeded rank-unique NPU RNG cache for Regime 2B.
_REQ_NPU_GENS: dict[tuple[int, int], tuple[Any, int, Any]] = {}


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
        # Rank-disjoint 64-bit seed so TP shards draw statistically independent noise.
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
# Import-hook machinery (independent of runtime_opt_310p.py)
# ---------------------------------------------------------------------------


class _ShardedSamplingPostImportLoader(importlib.abc.Loader):
    def __init__(
        self,
        orig_loader: Any,
        fullname: str,
        finder: "_ShardedSamplingPostImportFinder",
    ) -> None:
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


class _ShardedSamplingPostImportFinder(importlib.abc.MetaPathFinder):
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
                    spec.loader = _ShardedSamplingPostImportLoader(spec.loader, fullname, self)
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
        _HOOK_FINDER = _ShardedSamplingPostImportFinder()
        sys.meta_path.insert(0, _HOOK_FINDER)
    _HOOK_FINDER.register(fullname, cb)


def _resolve_lm_head_and_logits_proc(model: Any) -> tuple[Any, Any] | None:
    for cand in (model, getattr(model, "language_model", None)):
        if cand is None:
            continue
        lp = getattr(cand, "logits_processor", None)
        lh = getattr(cand, "lm_head", None)
        if lp is not None and lh is not None:
            return lp, lh
    return None


# ---------------------------------------------------------------------------
# Ascend C++ zero-D2H-sync sampling & async-MTP kernel loader + staging ring
# ---------------------------------------------------------------------------


def _sampling_ascendc_enabled() -> bool:
    return os.getenv("QWEN4_SAMPLING_ASCENDC", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _bind_sampling_ascendc_symbols(lib: ctypes.CDLL) -> ctypes.CDLL | None:
    required = (
        "launch_sampling_topk_reject_310p",
        "launch_sampling_gumbel_reject_310p",
        "launch_update_last_sampled_tokens_310p",
        "launch_prepare_prefill_inputs_310p",
    )
    if not all(hasattr(lib, sym) for sym in required):
        return None
    c_vp = ctypes.c_void_p
    c_u32 = ctypes.c_uint32
    c_i32 = ctypes.c_int

    lib.launch_sampling_topk_reject_310p.argtypes = [
        # stream + 8 buffers
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        # 7 uint32 scalar args
        c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
    ]
    lib.launch_sampling_topk_reject_310p.restype = c_i32

    lib.launch_sampling_gumbel_reject_310p.argtypes = [
        # stream + 8 buffers
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        # 5 uint32 scalar args
        c_u32, c_u32, c_u32, c_u32, c_u32,
    ]
    lib.launch_sampling_gumbel_reject_310p.restype = c_i32

    lib.launch_update_last_sampled_tokens_310p.argtypes = [
        # stream + 4 buffers
        c_vp, c_vp, c_vp, c_vp, c_vp,
        # 5 uint32 scalar args
        c_u32, c_u32, c_u32, c_u32, c_u32,
    ]
    lib.launch_update_last_sampled_tokens_310p.restype = c_i32

    lib.launch_prepare_prefill_inputs_310p.argtypes = [
        # stream + 15 buffers
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        # 8 uint32 scalar args
        c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
    ]
    lib.launch_prepare_prefill_inputs_310p.restype = c_i32
    return lib


def get_sampling_ascendc_lib() -> ctypes.CDLL | None:
    """Load and bind ``libsampling_ascendc_310p.so`` once (toggled by ``QWEN4_SAMPLING_ASCENDC=1``)."""
    global _SAMPLING_ASCENDC_LIB
    if not _sampling_ascendc_enabled():
        return None
    if _SAMPLING_ASCENDC_LIB is not _SAMPLING_ASCENDC_LIB_UNSET:
        return _SAMPLING_ASCENDC_LIB

    candidates: list[str] = []
    env_path = os.environ.get("QWEN4_SAMPLING_ASCENDC_LIB", "").strip()
    if env_path:
        candidates.append(env_path)
    csrc_dir = os.environ.get("QWEN4_CSRC_DIR", "").strip()
    if csrc_dir:
        candidates.append(os.path.join(csrc_dir, "libsampling_ascendc_310p.so"))
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.normpath(os.path.join(here, "..", "csrc", "libsampling_ascendc_310p.so")))
    candidates.append("/home/models/qwen4_work/csrc/libsampling_ascendc_310p.so")

    loaded: ctypes.CDLL | None = None
    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        try:
            cand_lib = ctypes.CDLL(path)
            loaded = _bind_sampling_ascendc_symbols(cand_lib)
            if loaded is not None:
                break
        except Exception as exc:
            logger.warning("Failed to load %s: %s", path, exc)

    _SAMPLING_ASCENDC_LIB = loaded
    return loaded


class _SamplingStagingRing310P:
    """Per-device ring of pinned CPU + NPU staging buffers with event protection.

    Prevents host overwrite races across back-to-back async H2D transfers while
    eliminating pageable numpy ``.to(non_blocking=True)`` stream stalls on 310P.
    """

    def __init__(self, device: Any, num_slots: int = _RING_SLOTS) -> None:
        import torch

        self.device = device
        self.num_slots = int(num_slots)
        self._cursor = 0
        self._int_cpu: list[Any] = [None] * self.num_slots
        self._int_gpu: list[Any] = [None] * self.num_slots
        self._flt_cpu: list[Any] = [None] * self.num_slots
        self._flt_gpu: list[Any] = [None] * self.num_slots
        self._aux_i64_cpu: list[Any] = [None] * self.num_slots
        self._aux_i64_gpu: list[Any] = [None] * self.num_slots
        self._aux_bool_cpu: list[Any] = [None] * self.num_slots
        self._aux_bool_gpu: list[Any] = [None] * self.num_slots
        self._aux_f32_cpu: list[Any] = [None] * self.num_slots
        self._aux_f32_gpu: list[Any] = [None] * self.num_slots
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
) -> tuple[np.ndarray, np.ndarray | None]:
    """Generate rank-identical uniform draws on CPU for NPU Leviathan sampling.

    Only non-greedy requests advance their RNG so greedy rows in mixed batches
    leave RNG state untouched. Every TP rank executes the exact same call
    sequence, guaranteeing bit-identical draws across ranks with zero D2H sync.
    """
    u_acc = np.zeros((num_reqs, width), dtype=np.float32)
    u_samp = np.zeros((num_reqs, width), dtype=np.float32) if need_sample else None
    for b in range(num_reqs):
        if float(temps[b]) < _SAMPLING_EPS:
            continue
        rng = rngs[b]
        acc_vals = rng.random(width, dtype=np.float64)
        np.maximum(acc_vals, _UNIFORM_TINY, out=acc_vals)
        u_acc[b, :] = acc_vals.astype(np.float32)
        if u_samp is not None:
            u_samp[b, :] = rng.random(width, dtype=np.float64).astype(np.float32)
    return u_acc, u_samp


# ---------------------------------------------------------------------------
# Pure CPU exact distribution & Leviathan rejection helpers (unit-testable)
# ---------------------------------------------------------------------------


def _draw_uniform_cpu(rng: np.random.Generator) -> float:
    u = float(rng.random())
    return u if u >= _UNIFORM_TINY else _UNIFORM_TINY


def _sample_discrete_cpu(ids: np.ndarray, probs: np.ndarray, rng: np.random.Generator) -> int:
    """Sample one token ID from a tiny normalized probability vector."""
    if ids.size == 1:
        return int(ids[0])
    cdf = np.cumsum(probs, dtype=np.float64)
    total = float(cdf[-1])
    if not (total > 0.0) or not math.isfinite(total):
        return int(ids[0])
    u = float(rng.random()) * total
    idx = int(np.searchsorted(cdf, u, side="right"))
    if idx >= ids.size:
        idx = ids.size - 1
    return int(ids[idx])


def _filter_topk_row_cpu(
    cand_vals: np.ndarray,
    cand_ids: np.ndarray,
    *,
    temp: float,
    top_k: int,
    top_p: float,
    min_p: float,
    vocab_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (token_ids, probs) from merged per-rank top-K candidates.

    Order matches ``Ascend310PSampler._apply_postprocess``:
    temperature -> min_p -> top_k -> top_p -> softmax.
    """
    order = np.argsort(-cand_vals, kind="mergesort")
    vals = cand_vals[order].astype(np.float64, copy=False)
    ids = cand_ids[order].astype(np.int32, copy=False)

    if temp < _SAMPLING_EPS:
        return ids[:1], np.ones(1, dtype=np.float64)

    # Apply temperature scaling (monotone; preserves descending order).
    scaled = vals / float(temp)

    # Apply min_p relative to global max logit (which is scaled[0]).
    if min_p > 0.0:
        thresh = float(scaled[0]) + math.log(float(min_p))
        keep_mp = scaled >= thresh
        if not bool(keep_mp[0]):
            keep_mp[0] = True
        scaled = scaled[keep_mp]
        ids = ids[keep_mp]

    # Apply top_k (matching apply_top_k_top_p_pytorch tie-inclusive boundary if within candidates).
    if 0 < top_k < vocab_size and top_k < scaled.size:
        kth_val = scaled[top_k - 1]
        keep_k = scaled >= kth_val
        scaled = scaled[keep_k]
        ids = ids[keep_k]

    # Exact softmax in FP64 on tiny array.
    shifted = scaled - float(scaled[0])
    exps = np.exp(shifted)
    z = float(exps.sum())
    probs = exps / z if z > 0.0 else np.full(ids.size, 1.0 / max(ids.size, 1), dtype=np.float64)

    # Apply top_p matching apply_top_k_top_p_pytorch (ascending cumsum <= 1 - top_p).
    if top_p < 1.0 - 1e-6 and ids.size > 1:
        probs_asc = probs[::-1]
        cumsum_asc = np.cumsum(probs_asc, dtype=np.float64)
        remove_asc = cumsum_asc <= (1.0 - float(top_p))
        remove_asc[-1] = False  # always keep at least top-1
        keep_desc = ~remove_asc[::-1]
        ids = ids[keep_desc]
        probs = probs[keep_desc]
        ps = float(probs.sum())
        if ps > 0.0:
            probs = probs / ps

    return ids, probs


def _filter_topp_probe_row_cpu(
    rank_max: np.ndarray,
    rank_sum_exp: np.ndarray,
    cand_vals: np.ndarray,
    cand_ids: np.ndarray,
    *,
    temp: float,
    top_k: int,
    top_p: float,
    min_p: float,
    vocab_size: int,
    k_probe: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute exact (token_ids, probs) from global (max, sum_exp) + top-K_PROBE.

    ``cand_vals`` are already temperature-scaled (except greedy rows which use scale 1.0).
    Returns ``None`` if the top-K_PROBE set does not provably contain 100% of the
    exact filtered support (caller falls back to exact full-vocab sampling).
    """
    order = np.argsort(-cand_vals, kind="mergesort")
    take = min(k_probe, order.size)
    # Only the top-`k_probe` elements of the union of per-rank top-`k_probe`s
    # are guaranteed to be the exact global top-`k_probe`.
    order = order[:take]
    vals = cand_vals[order].astype(np.float64, copy=False)
    ids = cand_ids[order].astype(np.int32, copy=False)

    if temp < _SAMPLING_EPS:
        return ids[:1], np.ones(1, dtype=np.float64)

    # Exact global log-sum-exp across all TP shards.
    rmax = rank_max.astype(np.float64, copy=False)
    rsum = rank_sum_exp.astype(np.float64, copy=False)
    gmax = float(np.max(rmax))
    global_z = float(np.sum(rsum * np.exp(rmax - gmax)))
    if not (global_z > 0.0) or not math.isfinite(global_z):
        return None

    has_bounded_k = 0 < top_k < vocab_size
    if has_bounded_k:
        if top_k > take:
            return None
        # Bounded top_k within exact global top-`take`: exact via standard filter
        # (vals are already temperature-scaled, so pass temp=1.0).
        return _filter_topk_row_cpu(
            vals,
            ids,
            temp=1.0,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            vocab_size=vocab_size,
        )

    # Unbounded top_k: check exact coverage by min_p and/or top_p.
    if min_p > 0.0:
        min_thresh = gmax + math.log(float(min_p))
        if float(vals[-1]) >= min_thresh:
            # Tokens outside top-K_PROBE could also pass min_p -> fall back.
            return None
        keep_mp = vals >= min_thresh
        if not bool(keep_mp[0]):
            keep_mp[0] = True
        vals_mp = vals[keep_mp]
        ids_mp = ids[keep_mp]
        exps = np.exp(vals_mp - float(vals_mp[0]))
        probs = exps / float(exps.sum())
        if top_p < 1.0 - 1e-6 and ids_mp.size > 1:
            probs_asc = probs[::-1]
            cumsum_asc = np.cumsum(probs_asc, dtype=np.float64)
            remove_asc = cumsum_asc <= (1.0 - float(top_p))
            remove_asc[-1] = False
            keep_desc = ~remove_asc[::-1]
            ids_mp = ids_mp[keep_desc]
            probs = probs[keep_desc]
            probs = probs / float(probs.sum())
        return ids_mp, probs

    if top_p < 1.0 - 1e-6:
        probs_top = np.exp(vals - gmax) / global_z
        cov = float(probs_top.sum())
        # Strict exactness certificate: tail mass outside top-K_PROBE is (1 - cov).
        # If cov >= top_p + eps, then (1 - cov) < (1 - top_p), so every token
        # outside top-K_PROBE is guaranteed to have ascending cumsum <= 1 - top_p
        # and is 100% masked out by top_p.
        if cov < float(top_p) + 1e-5:
            return None
        tail = max(0.0, 1.0 - cov)
        probs_asc = probs_top[::-1]
        cumsum_asc = tail + np.cumsum(probs_asc, dtype=np.float64)
        remove_asc = cumsum_asc <= (1.0 - float(top_p))
        remove_asc[-1] = False
        keep_desc = ~remove_asc[::-1]
        ids_kept = ids[keep_desc]
        probs_kept = probs_top[keep_desc]
        ps = float(probs_kept.sum())
        if ps > 0.0:
            probs_kept = probs_kept / ps
        return ids_kept, probs_kept

    # Neither top_k nor min_p nor top_p truncates the distribution.
    return None


def _reject_from_distributions_cpu(
    row_dists: list[tuple[np.ndarray, np.ndarray]],
    draft_np: np.ndarray,
    cu_num_logits_np: np.ndarray,
    num_speculative_steps: int,
    temps_np: np.ndarray,
    rngs: list[np.random.Generator],
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Leviathan one-hot-draft rejection sampling from per-row discrete distributions."""
    num_reqs = int(cu_num_logits_np.shape[0] - 1)
    max_tokens = num_speculative_steps + 1
    sampled_np = np.full((num_reqs, max_tokens), -1, dtype=np.int32)
    num_sampled_np = np.zeros(num_reqs, dtype=np.int32)

    for b in range(num_reqs):
        start = int(cu_num_logits_np[b])
        end = int(cu_num_logits_np[b + 1])
        if end <= start:
            continue
        is_greedy = float(temps_np[b]) < _SAMPLING_EPS
        rng = rngs[b]
        accepted = 0

        for logit_idx in range(start, end):
            is_bonus = logit_idx >= end - 1
            ids, probs = row_dists[logit_idx]
            if is_greedy:
                target_tok = int(ids[0])
                if accepted < num_speculative_steps and not is_bonus:
                    draft_tok = int(draft_np[logit_idx + 1])
                    if draft_tok == target_tok:
                        sampled_np[b, accepted] = target_tok
                        accepted += 1
                        continue
                sampled_np[b, accepted] = target_tok
                accepted += 1
                break

            if accepted < num_speculative_steps and not is_bonus:
                draft_tok = int(draft_np[logit_idx + 1])
                if draft_tok < 0:
                    sampled_np[b, accepted] = _sample_discrete_cpu(ids, probs, rng)
                    accepted += 1
                    break
                # Look up exact p_target(draft_tok) in surviving support.
                matches = np.nonzero(ids == draft_tok)[0]
                p_draft = float(probs[matches[0]]) if matches.size > 0 else 0.0
                u = _draw_uniform_cpu(rng)
                if u < p_draft:
                    sampled_np[b, accepted] = draft_tok
                    accepted += 1
                    continue
                # Reject: sample recovered token from exact residual (zero draft mass).
                if matches.size > 0:
                    res_probs = probs.copy()
                    res_probs[matches[0]] = 0.0
                    rem = float(res_probs.sum())
                    if rem > 0.0:
                        res_probs /= rem
                        sampled_np[b, accepted] = _sample_discrete_cpu(ids, res_probs, rng)
                    else:
                        sampled_np[b, accepted] = int(ids[0])
                else:
                    sampled_np[b, accepted] = _sample_discrete_cpu(ids, probs, rng)
                accepted += 1
                break

            # Bonus token (all drafts accepted) or non-spec final row.
            sampled_np[b, accepted] = _sample_discrete_cpu(ids, probs, rng)
            accepted += 1
            break

        if accepted == 0:
            sampled_np[b, 0] = int(row_dists[start][0][0])
            accepted = 1
        num_sampled_np[b] = accepted

    return sampled_np, num_sampled_np


def _combine_gumbel_and_reject_cpu(
    gathered_3d: np.ndarray,  # [tp_size, M, 8] float32
    draft_np: np.ndarray | None,
    cu_num_logits_np: np.ndarray,
    num_speculative_steps: int,
    temps_np: np.ndarray,
    rngs: list[np.random.Generator],
    has_spec: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact plain-temperature sharded Gumbel-Max + probabilistic rejection sampling.

    Columns of ``gathered_3d[r, row, :]``:
      0: local_max (scaled)
      1: local_sum_exp
      2: local_draft_logit (scaled, -inf if draft not in rank's shard)
      3: best1_val (unmasked Gumbel score)
      4: best1_gidx (unmasked winner global token ID)
      5: best2_val (draft-masked Gumbel score for exact residual recovery)
      6: best2_gidx (draft-masked winner global token ID)
      7: greedy_gidx (local argmax global token ID)
    """
    num_reqs = int(cu_num_logits_np.shape[0] - 1)
    m = int(gathered_3d.shape[1])

    rmax = gathered_3d[:, :, 0].astype(np.float64)  # [TP, M]
    rsum = gathered_3d[:, :, 1].astype(np.float64)  # [TP, M]
    gmax = np.max(rmax, axis=0)  # [M]
    global_z = np.sum(rsum * np.exp(rmax - gmax[None, :]), axis=0)  # [M]

    # Exact global greedy winner (for any greedy row in a mixed batch).
    best_greedy_rank = np.argmax(rmax, axis=0)
    greedy_ids = gathered_3d[best_greedy_rank, np.arange(m), 7].astype(np.int32)

    # Exact global unmasked Gumbel winner (normal / bonus sample).
    best1_rank = np.argmax(gathered_3d[:, :, 3], axis=0)
    sample1_ids = gathered_3d[best1_rank, np.arange(m), 4].astype(np.int32)

    if not has_spec or draft_np is None:
        sampled_np = np.empty((num_reqs, 1), dtype=np.int32)
        num_sampled_np = np.ones(num_reqs, dtype=np.int32)
        for b in range(num_reqs):
            row = int(cu_num_logits_np[b])
            sampled_np[b, 0] = greedy_ids[row] if float(temps_np[b]) < _SAMPLING_EPS else sample1_ids[row]
        return sampled_np, num_sampled_np

    # Exact global draft-masked Gumbel winner (residual recovered token on rejection).
    best2_rank = np.argmax(gathered_3d[:, :, 5], axis=0)
    sample2_ids = gathered_3d[best2_rank, np.arange(m), 6].astype(np.int32)

    # Exact global draft logit & target probability p_target(draft_token).
    draft_logits = np.max(gathered_3d[:, :, 2].astype(np.float64), axis=0)  # [M]

    max_tokens = num_speculative_steps + 1
    sampled_np = np.full((num_reqs, max_tokens), -1, dtype=np.int32)
    num_sampled_np = np.zeros(num_reqs, dtype=np.int32)

    for b in range(num_reqs):
        start = int(cu_num_logits_np[b])
        end = int(cu_num_logits_np[b + 1])
        if end <= start:
            continue
        is_greedy = float(temps_np[b]) < _SAMPLING_EPS
        rng = rngs[b]
        accepted = 0

        for logit_idx in range(start, end):
            is_bonus = logit_idx >= end - 1
            if is_greedy:
                target_tok = int(greedy_ids[logit_idx])
                if accepted < num_speculative_steps and not is_bonus:
                    draft_tok = int(draft_np[logit_idx + 1])
                    if draft_tok == target_tok:
                        sampled_np[b, accepted] = target_tok
                        accepted += 1
                        continue
                sampled_np[b, accepted] = target_tok
                accepted += 1
                break

            if accepted < num_speculative_steps and not is_bonus:
                draft_tok = int(draft_np[logit_idx + 1])
                if draft_tok < 0:
                    sampled_np[b, accepted] = int(sample1_ids[logit_idx])
                    accepted += 1
                    break
                dl = float(draft_logits[logit_idx])
                z = float(global_z[logit_idx])
                if math.isfinite(dl) and z > 0.0:
                    p_draft = math.exp(dl - float(gmax[logit_idx])) / z
                else:
                    p_draft = 0.0
                u = _draw_uniform_cpu(rng)
                if u < p_draft:
                    sampled_np[b, accepted] = draft_tok
                    accepted += 1
                    continue
                # Reject: emit exact residual draw (draft_tok masked out of Gumbel argmax).
                sampled_np[b, accepted] = int(sample2_ids[logit_idx])
                accepted += 1
                break

            # Bonus token
            sampled_np[b, accepted] = int(sample1_ids[logit_idx])
            accepted += 1
            break

        if accepted == 0:
            sampled_np[b, 0] = int(greedy_ids[start])
            accepted = 1
        num_sampled_np[b] = accepted

    return sampled_np, num_sampled_np


# ---------------------------------------------------------------------------
# Patch 1: Upstream 310P RejectionSampler310V2 input_ids_cpu stale-zeros bugfix
# ---------------------------------------------------------------------------


def _patch_rejection_sampler_input_ids_fix(mod: types.ModuleType) -> None:
    cls = getattr(mod, "RejectionSampler310V2", None)
    if cls is None or getattr(cls, "_qwen4_310p_draft_ids_fixed", False):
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
            # Fix stock 310P bug: _prepare_token_inputs_cpu zeroes input_ids_cpu on decode
            # steps and writes real draft tokens only to NPU input_batch.input_ids.
            real_ids_cpu = input_batch.input_ids[input_batch.logits_indices].detach().to("cpu")
            input_batch.input_ids_cpu[torch.from_numpy(input_batch.logits_indices_np)] = real_ids_cpu
        return orig_call(self, logits, input_batch, draft_logits)

    cls.__call__ = _fixed_rejection_call
    cls._qwen4_310p_draft_ids_fixed = True
    print(
        "[sharded_sampling_310p] Fixed RejectionSampler310V2 stale input_ids_cpu bug for temp>0 MTP fallback.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Patch 2: Sharded Non-Greedy Target Sampling & MTP Rejection on NPUModelRunner310V2
# ---------------------------------------------------------------------------


def _build_sampler_return_npu_non_spec(
    runner: Any,
    sampled: Any,
    input_batch: Any,
    idx_mapping_np: np.ndarray,
    num_reqs: int,
):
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
    sampler_output = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return sampler_output, num_sampled, num_rejected


def _build_sampler_return_npu_spec(
    runner: Any,
    sampled: Any,
    num_sampled: Any,
    num_rejected: Any,
    num_reqs: int,
    width: int,
):
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    rs = runner.rejection_sampler
    packed_len = num_reqs * (width + 2)
    # Kernel already populated rs._packed_dev[:packed_len] = [sampled | num_sampled | num_rejected].
    rs._packed_cpu[:packed_len].copy_(rs._packed_dev[:packed_len], non_blocking=True)
    rs._copy_event.record()
    rs._copy_pending = True
    rs._pending_num_reqs = num_reqs

    runner._sampled_tokens_cpu = rs.sampled_tokens_cpu[:num_reqs]
    runner._num_sampled_cpu = rs.num_sampled_cpu[:num_reqs]
    runner._num_rejected_cpu = rs.num_rejected_cpu[:num_reqs]

    sampler_output = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return sampler_output, num_sampled, num_rejected


def _build_sampler_return_non_spec(
    runner: Any,
    sampled_np: np.ndarray,
    input_batch: Any,
    idx_mapping_np: np.ndarray,
    device: Any,
):
    import torch
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    num_reqs = int(input_batch.num_reqs)
    sampled_cpu = torch.from_numpy(sampled_np.reshape(num_reqs, 1).copy())
    sampled = sampled_cpu.to(device=device, non_blocking=True)
    can_sample_np = input_batch.seq_lens_np[:num_reqs] >= input_batch.prefill_len_np[:num_reqs]
    runner._sampled_tokens_cpu = None
    if runner.speculator is not None or runner.sampler.needs_cpu_token_history(idx_mapping_np):
        runner._sampled_tokens_cpu = sampled_cpu
    np.copyto(runner._num_sampled_staging.np[:num_reqs], can_sample_np, casting="unsafe")
    runner._num_sampled_cpu = runner._num_sampled_staging.cpu[:num_reqs]
    runner._num_rejected_cpu = runner._num_rejected_staging.cpu[:num_reqs]
    num_sampled = runner._num_sampled_staging.gpu[:num_reqs]
    runner._num_sampled_staging.copy_to_gpu(num_reqs)
    num_rejected = runner._num_rejected_staging.gpu[:num_reqs]
    sampler_output = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return sampler_output, num_sampled, num_rejected


def _build_sampler_return_spec(
    runner: Any,
    sampled_np: np.ndarray,
    num_sampled_np: np.ndarray,
    input_batch: Any,
    cu_num_logits_np: np.ndarray,
    device: Any,
):
    import torch
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    num_reqs = int(input_batch.num_reqs)
    rs = runner.rejection_sampler
    seq_lens_np = input_batch.seq_lens_np[:num_reqs]
    prefill_len_np = input_batch.prefill_len_np[:num_reqs]

    num_rejected_np = np.empty(num_reqs, dtype=np.int32)
    for b in range(num_reqs):
        if int(seq_lens_np[b]) < int(prefill_len_np[b]):
            num_sampled_np[b] = 0
            num_rejected_np[b] = 0
        else:
            num_logits_b = int(cu_num_logits_np[b + 1] - cu_num_logits_np[b])
            num_rejected_np[b] = num_logits_b - int(num_sampled_np[b])

    sampled_cpu = torch.from_numpy(sampled_np)
    num_sampled_cpu = torch.from_numpy(num_sampled_np)
    num_rejected_cpu = torch.from_numpy(num_rejected_np)

    rs.sampled_tokens_cpu[:num_reqs].copy_(sampled_cpu)
    rs.num_sampled_cpu[:num_reqs].copy_(num_sampled_cpu)
    rs.num_rejected_cpu[:num_reqs].copy_(num_rejected_cpu)
    rs._copy_pending = False

    sampled = rs.sampled_tokens_cpu[:num_reqs].to(device=device, non_blocking=True)
    num_sampled = rs.num_sampled_cpu[:num_reqs].to(device=device, non_blocking=True)
    num_rejected = rs.num_rejected_cpu[:num_reqs].to(device=device, non_blocking=True)

    runner._sampled_tokens_cpu = rs.sampled_tokens_cpu[:num_reqs]
    runner._num_sampled_cpu = rs.num_sampled_cpu[:num_reqs]
    runner._num_rejected_cpu = rs.num_rejected_cpu[:num_reqs]

    sampler_output = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return sampler_output, num_sampled, num_rejected


def _patch_sharded_random_sample_310p(mod: types.ModuleType) -> None:
    cls = getattr(mod, "NPUModelRunner310V2", None)
    if cls is None or getattr(cls, "_qwen4_310p_sharded_random_sample_patched", False):
        return

    import torch
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )

    orig_sample = cls.sample
    # Detect if runtime_opt_310p's step timer already wrapped cls.sample before us.
    wrapped_outside_timer = bool(getattr(cls, "_qwen4_310p_step_timer_patched", False))
    topk_cap = max(1, int(os.getenv("QWEN4_SHARDED_TOPK_CAP", str(_DEFAULT_TOPK_CAP))))
    topp_probe = max(16, int(os.getenv("QWEN4_SHARDED_TOPP_PROBE", str(_DEFAULT_TOPP_PROBE))))

    @functools.wraps(orig_sample)
    def _sharded_random_sample_310p(self, hidden_states, input_batch, grammar_output):
        lm_pair = _resolve_lm_head_and_logits_proc(self.model) if grammar_output is None else None
        if lm_pair is None:
            return orig_sample(self, hidden_states, input_batch, grammar_output)

        num_reqs = int(input_batch.num_reqs)
        if num_reqs <= 0:
            return orig_sample(self, hidden_states, input_batch, grammar_output)

        sampler = self.sampler
        idx_mapping_np = input_batch.idx_mapping_np[:num_reqs]

        # Pure-greedy batches stay on runtime_opt_310p's zero-sync greedy fast path.
        if not sampler._any_random(idx_mapping_np):
            return orig_sample(self, hidden_states, input_batch, grammar_output)

        # Unsupported post-processors / logprobs fall back cleanly (with Fix A active).
        if (
            sampler._batch_max_num_logprobs(idx_mapping_np) is not None
            or bool(np.any(sampler._use_penalty[idx_mapping_np]))
            or bool(np.any(sampler._use_allowed[idx_mapping_np]))
            or bool(np.any(sampler._use_logit_bias[idx_mapping_np]))
            or bool(np.any(sampler._use_bad_words[idx_mapping_np]))
        ):
            return orig_sample(self, hidden_states, input_batch, grammar_output)

        st = getattr(self, "_qwen4_timer_state", None) if wrapped_outside_timer else None
        t_sample0 = time.perf_counter() if st is not None else 0.0

        logits_processor, lm_head = lm_pair
        cu_num_logits_np = input_batch.cu_num_logits_np[: num_reqs + 1]
        m = int(cu_num_logits_np[-1])
        if m <= 0:
            return orig_sample(self, hidden_states, input_batch, grammar_output)

        temps = sampler._temperature_np[idx_mapping_np]
        top_ks = sampler._top_k_np[idx_mapping_np]
        top_ps = sampler._top_p_np[idx_mapping_np]
        min_ps = sampler._min_p_np[idx_mapping_np]

        shard = lm_head.shard_indices
        vocab_start = int(shard.org_vocab_start_index)
        org_vocab_end = int(shard.org_vocab_end_index)
        num_valid = max(0, org_vocab_end - vocab_start)
        vocab_size = int(getattr(lm_head, "org_vocab_size", 0) or sampler.vocab_size or (vocab_start + num_valid))
        if sampler.vocab_size <= 0 and vocab_size > 0:
            sampler._maybe_bind_vocab_size(vocab_size)
            top_ks = sampler._top_k_np[idx_mapping_np]

        random_mask = temps >= _SAMPLING_EPS
        rand_ks = [int(k) for k in top_ks[random_mask]]
        rand_ps = [float(p) for p in top_ps[random_mask]]
        rand_mps = [float(mp) for mp in min_ps[random_mask]]

        # Normalize top_k <= 0 or >= vocab_size to vocab_size (unset).
        norm_ks = [k if (0 < k < vocab_size) else vocab_size for k in rand_ks]
        all_bounded_topk = all(k <= topk_cap for k in norm_ks)
        all_plain_temp = all(
            (k >= vocab_size and p >= 1.0 - 1e-6 and mp <= 0.0)
            for k, p, mp in zip(norm_ks, rand_ps, rand_mps)
        )
        all_truncated = all(
            (k <= topp_probe or p < 1.0 - 1e-6 or mp > 0.0)
            for k, p, mp in zip(norm_ks, rand_ps, rand_mps)
        )

        if not (all_bounded_topk or all_plain_temp or all_truncated):
            return orig_sample(self, hidden_states, input_batch, grammar_output)

        has_spec = input_batch.num_draft_tokens > 0 and self.rejection_sampler is not None
        num_spec_steps = int(self.rejection_sampler.num_speculative_steps) if has_spec else 0
        tp_size = int(get_tensor_model_parallel_world_size())
        tp_rank = int(get_tensor_model_parallel_rank())

        sel_hidden = hidden_states[input_batch.logits_indices]
        local_logits = logits_processor(lm_head, sel_hidden, embedding_bias=None, skip_gather=True)
        if local_logits is None:
            return orig_sample(self, hidden_states, input_batch, grammar_output)
        if num_valid < int(local_logits.shape[-1]):
            local_logits = local_logits[..., :num_valid]
        device = local_logits.device

        # Map each logit row to its owning batch index (0..num_reqs-1).
        counts = np.diff(cu_num_logits_np)
        row_to_batch = np.repeat(np.arange(num_reqs, dtype=np.int32), counts)
        rngs = [_get_req_cpu_rng(sampler, int(idx_mapping_np[b])) for b in range(num_reqs)]
        ascendc_lib = get_sampling_ascendc_lib()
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
        # Regime 1: Bounded top_k (e.g. Qwen4 default top_k=20, top_p=0.95)
        # Operates directly on FP16 local_logits -> zero FP32 [M, V/TP] alloc!
        # ------------------------------------------------------------------
        if all_bounded_topk:
            global _SAMPLING_ASCENDC_LOGGED
            k_eff = min(max(norm_ks), num_valid)
            use_npu_r1 = (
                ascendc_lib is not None
                and device.type == "npu"
                and tp_size <= 8
                and tp_size * k_eff <= 2048
                and (not has_spec or can_use_packed_dev)
            )

            if use_npu_r1:
                ring = _get_staging_ring(device)
                slot = ring.acquire_slot()
                chunked_np = (
                    input_batch.seq_lens_np[:num_reqs] < input_batch.prefill_len_np[:num_reqs]
                ).astype(np.int32)
                all_norm_ks_np = np.where(
                    (top_ks > 0) & (top_ks < vocab_size),
                    top_ks,
                    vocab_size,
                ).astype(np.int32)
                int_meta_np = np.concatenate(
                    (
                        cu_num_logits_np.astype(np.int32, copy=False),
                        all_norm_ks_np,
                        chunked_np,
                    )
                )
                inv_temp_r1 = np.where(
                    temps >= _SAMPLING_EPS,
                    1.0 / np.maximum(temps, _SAMPLING_EPS),
                    0.0,
                ).astype(np.float32)
                log_min_p_r1 = np.where(
                    min_ps > 0.0,
                    np.log(np.maximum(min_ps, 1e-30)),
                    -1e30,
                ).astype(np.float32)
                u_acc, u_samp = _draw_uniforms_cpu_batch(
                    rngs, temps, num_reqs, width, need_sample=True
                )
                assert u_samp is not None
                flt_meta_np = np.concatenate(
                    (
                        inv_temp_r1,
                        top_ps.astype(np.float32, copy=False),
                        log_min_p_r1,
                        u_acc.reshape(-1),
                        u_samp.reshape(-1),
                    )
                )
                # Async H2D via pinned ring before/overlapping with topk + AllGather.
                int_meta_gpu = ring.copy_i32(slot, int_meta_np)
                flt_meta_gpu = ring.copy_f32(slot, flt_meta_np)

                local_top_vals, local_top_idx = torch.topk(
                    local_logits, k=k_eff, dim=-1, largest=True, sorted=True
                )
                local_top_gidx = local_top_idx.to(torch.int32) + vocab_start
                packed = torch.stack(
                    (local_top_vals.to(torch.float32), local_top_gidx.to(torch.float32)),
                    dim=-1,
                ).contiguous()  # [M, k_eff, 2]
                gathered = (
                    tensor_model_parallel_all_gather(packed, dim=0)
                    if tp_size > 1
                    else packed
                )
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
                rc = ascendc_lib.launch_sampling_topk_reject_310p(
                    stream_ptr,
                    int(gathered.data_ptr()),
                    int(sampled_inputs_npu.data_ptr()) if sampled_inputs_npu is not None else 0,
                    int(int_meta_gpu.data_ptr()),
                    int(flt_meta_gpu.data_ptr()),
                    int(sampled.data_ptr()),
                    int(num_sampled.data_ptr()),
                    int(num_rejected.data_ptr()),
                    int(rs._packed_dev.data_ptr()) if (has_spec and rs is not None) else 0,
                    int(tp_size),
                    int(m),
                    int(k_eff),
                    int(num_reqs),
                    int(num_spec_steps),
                    1 if has_spec else 0,
                    int(vocab_size),
                )
                ring.mark_slot_submitted(slot)
                if rc == 0:
                    if not _SAMPLING_ASCENDC_LOGGED:
                        _SAMPLING_ASCENDC_LOGGED = True
                        print(
                            f"[sharded_sampling_310p] Activated Ascend C++ zero-D2H-sync NPU sampling "
                            f"(Regime 1 top_k={k_eff}, Regime 2B Gumbel-Max, TP={tp_size}).",
                            flush=True,
                        )
                    if not has_spec:
                        out = _build_sampler_return_npu_non_spec(
                            self, sampled, input_batch, idx_mapping_np, num_reqs
                        )
                    else:
                        out = _build_sampler_return_npu_spec(
                            self, sampled, num_sampled, num_rejected, num_reqs, width
                        )
                    if st is not None:
                        st["cur_sample_ms"] += (time.perf_counter() - t_sample0) * 1000.0
                    return out
                logger.warning("launch_sampling_topk_reject_310p returned rc=%d; falling back to CPU.", rc)

            # CPU fallback path for Regime 1
            draft_cpu_async = None
            if has_spec:
                sampled_inputs_npu = input_batch.input_ids[input_batch.logits_indices]
                draft_cpu_async = sampled_inputs_npu.detach().to("cpu", non_blocking=True)

            # FP16 topk on [M, V/TP]; cast only tiny [M, k_eff] to FP32.
            local_top_vals, local_top_idx = torch.topk(local_logits, k=k_eff, dim=-1, largest=True, sorted=True)
            local_top_gidx = local_top_idx.to(torch.int32) + vocab_start
            packed = torch.stack(
                (local_top_vals.to(torch.float32), local_top_gidx.to(torch.float32)),
                dim=-1,
            ).contiguous()  # [M, k_eff, 2]
            if tp_size > 1:
                gathered = tensor_model_parallel_all_gather(packed, dim=0)
            else:
                gathered = packed
            # Single blocking D2H waits for both gathered and draft_cpu_async.
            gathered_np = gathered.detach().to("cpu").numpy().reshape(tp_size, m, k_eff, 2)
            # Transpose to [M, tp_size * k_eff, 2]
            cand_all = np.transpose(gathered_np, (1, 0, 2, 3)).reshape(m, tp_size * k_eff, 2)

            row_dists: list[tuple[np.ndarray, np.ndarray]] = []
            for r in range(m):
                b = int(row_to_batch[r])
                row_dists.append(
                    _filter_topk_row_cpu(
                        cand_all[r, :, 0],
                        cand_all[r, :, 1].astype(np.int32),
                        temp=float(temps[b]),
                        top_k=int(top_ks[b]),
                        top_p=float(top_ps[b]),
                        min_p=float(min_ps[b]),
                        vocab_size=vocab_size,
                    )
                )

            if not has_spec:
                sampled_np = np.empty((num_reqs, 1), dtype=np.int32)
                for b in range(num_reqs):
                    ids, probs = row_dists[int(cu_num_logits_np[b])]
                    sampled_np[b, 0] = (
                        int(ids[0]) if float(temps[b]) < _SAMPLING_EPS else _sample_discrete_cpu(ids, probs, rngs[b])
                    )
                out = _build_sampler_return_non_spec(self, sampled_np, input_batch, idx_mapping_np, device)
            else:
                assert draft_cpu_async is not None
                draft_np = draft_cpu_async.to(dtype=torch.int32).numpy()
                sampled_np, num_sampled_np = _reject_from_distributions_cpu(
                    row_dists,
                    draft_np,
                    cu_num_logits_np,
                    num_spec_steps,
                    temps,
                    rngs,
                )
                out = _build_sampler_return_spec(self, sampled_np, num_sampled_np, input_batch, cu_num_logits_np, device)

            if st is not None:
                st["cur_sample_ms"] += (time.perf_counter() - t_sample0) * 1000.0
            return out

        # ------------------------------------------------------------------
        # Prepare temperature-scaled FP32 local shard for Regimes 2A & 2B
        # ------------------------------------------------------------------
        use_npu_r2b = (
            all_plain_temp
            and ascendc_lib is not None
            and device.type == "npu"
            and tp_size <= 8
            and (not has_spec or can_use_packed_dev)
        )
        ring_r2 = _get_staging_ring(device) if device.type == "npu" else None
        slot_r2 = ring_r2.acquire_slot() if ring_r2 is not None else -1

        sampled_inputs_npu = None
        draft_cpu_async = None
        if has_spec:
            sampled_inputs_npu = input_batch.input_ids[input_batch.logits_indices]
            if not use_npu_r2b:
                draft_cpu_async = sampled_inputs_npu.detach().to("cpu", non_blocking=True)

        inv_temp_np = np.where(temps >= _SAMPLING_EPS, 1.0 / np.maximum(temps, _SAMPLING_EPS), 1.0).astype(np.float32)
        if ring_r2 is not None:
            row_inv_temp = ring_r2.copy_aux_f32(slot_r2, inv_temp_np[row_to_batch]).unsqueeze(1)
        else:
            row_inv_temp = torch.from_numpy(inv_temp_np[row_to_batch]).to(device=device, non_blocking=True).unsqueeze(1)
        scaled = local_logits.to(torch.float32) * row_inv_temp  # [M, num_valid]
        local_max = scaled.max(dim=-1, keepdim=True).values  # [M, 1]
        local_sum_exp = torch.exp(scaled - local_max).sum(dim=-1, keepdim=True)  # [M, 1]

        # ------------------------------------------------------------------
        # Regime 2B: Plain temperature > 0 (top_p=1, top_k=unset, min_p=0)
        # Exact distributed Gumbel-Max + topk(2) zero-clone residual!
        # ------------------------------------------------------------------
        if all_plain_temp:
            # Independent per-rank exponential noise -> Gumbel(-log(Exp(1)))
            seeds_set = getattr(sampler, "_seeds_set", None)
            any_seeded = seeds_set is not None and bool(np.any(seeds_set[idx_mapping_np]))
            exp_noise = torch.empty(scaled.shape, dtype=torch.float32, device=device)
            if not any_seeded:
                exp_noise.exponential_(generator=_get_rank_npu_generator(device, tp_rank))
            else:
                for b in range(num_reqs):
                    s0 = int(cu_num_logits_np[b])
                    s1 = int(cu_num_logits_np[b + 1])
                    if s1 <= s0:
                        continue
                    r_slot = int(idx_mapping_np[b])
                    if bool(seeds_set[r_slot]):
                        g = _get_req_rank_npu_generator(sampler, r_slot, device, tp_rank)
                    else:
                        g = _get_rank_npu_generator(device, tp_rank)
                    exp_noise[s0:s1].exponential_(generator=g)
            noisy = scaled - torch.log(exp_noise.clamp_min_(1e-20))

            greedy_idx = scaled.argmax(dim=-1).to(torch.int32) + vocab_start  # [M]
            if not has_spec:
                best1_val, best1_idx = noisy.max(dim=-1)
                best1_gidx = best1_idx.to(torch.int32) + vocab_start
                zeros = torch.zeros_like(best1_val)
                packed = torch.stack(
                    (
                        local_max.squeeze(-1),
                        local_sum_exp.squeeze(-1),
                        zeros,
                        best1_val,
                        best1_gidx.to(torch.float32),
                        zeros,
                        zeros,
                        greedy_idx.to(torch.float32),
                    ),
                    dim=-1,
                ).contiguous()  # [M, 8]
            else:
                assert sampled_inputs_npu is not None
                # Build per-row verify_draft_ids: for non-bonus row r, draft is sampled_inputs[r+1].
                verify_idx_np = np.arange(m, dtype=np.int64) + 1
                bonus_mask_np = np.zeros(m, dtype=bool)
                for b in range(num_reqs):
                    end_r = int(cu_num_logits_np[b + 1]) - 1
                    if 0 <= end_r < m:
                        verify_idx_np[end_r] = end_r
                        bonus_mask_np[end_r] = True
                if ring_r2 is not None:
                    verify_idx_t = ring_r2.copy_aux_i64(slot_r2, verify_idx_np)
                    bonus_mask_t = ring_r2.copy_aux_bool(slot_r2, bonus_mask_np)
                else:
                    verify_idx_t = torch.from_numpy(verify_idx_np).to(device=device, non_blocking=True)
                    bonus_mask_t = torch.from_numpy(bonus_mask_np).to(device=device, non_blocking=True)
                verify_draft_ids = sampled_inputs_npu.index_select(0, verify_idx_t).to(torch.int64)
                verify_draft_ids = torch.where(bonus_mask_t, torch.full_like(verify_draft_ids, -1), verify_draft_ids)

                in_shard = (verify_draft_ids >= vocab_start) & (verify_draft_ids < org_vocab_end)
                local_d = (verify_draft_ids - vocab_start).clamp(0, max(num_valid - 1, 0))
                gathered_d_logit = scaled.gather(1, local_d.unsqueeze(1)).squeeze(1)
                local_draft_logit = torch.where(
                    in_shard,
                    gathered_d_logit,
                    torch.full_like(gathered_d_logit, float("-inf")),
                )

                # topk(k=2) on noisy gives BOTH unmasked winner and exact draft-masked residual winner!
                top2_vals, top2_idx = torch.topk(noisy, k=min(2, num_valid), dim=-1, largest=True, sorted=True)
                best1_val = top2_vals[:, 0]
                best1_idx = top2_idx[:, 0]
                if top2_vals.shape[1] >= 2:
                    hit_draft = in_shard & (best1_idx == local_d)
                    best2_val = torch.where(hit_draft, top2_vals[:, 1], top2_vals[:, 0])
                    best2_idx = torch.where(hit_draft, top2_idx[:, 1], top2_idx[:, 0])
                else:
                    best2_val = best1_val
                    best2_idx = best1_idx

                best1_gidx = best1_idx.to(torch.int32) + vocab_start
                best2_gidx = best2_idx.to(torch.int32) + vocab_start
                packed = torch.stack(
                    (
                        local_max.squeeze(-1),
                        local_sum_exp.squeeze(-1),
                        local_draft_logit,
                        best1_val,
                        best1_gidx.to(torch.float32),
                        best2_val,
                        best2_gidx.to(torch.float32),
                        greedy_idx.to(torch.float32),
                    ),
                    dim=-1,
                ).contiguous()  # [M, 8]

            if tp_size > 1:
                gathered = tensor_model_parallel_all_gather(packed, dim=0)
            else:
                gathered = packed

            if use_npu_r2b and ring_r2 is not None:
                if not gathered.is_contiguous():
                    gathered = gathered.contiguous()
                is_greedy_np = (temps < _SAMPLING_EPS).astype(np.int32)
                chunked_np = (
                    input_batch.seq_lens_np[:num_reqs] < input_batch.prefill_len_np[:num_reqs]
                ).astype(np.int32)
                int_meta_np = np.concatenate(
                    (
                        cu_num_logits_np.astype(np.int32, copy=False),
                        is_greedy_np,
                        chunked_np,
                    )
                )
                u_acc, _ = _draw_uniforms_cpu_batch(
                    rngs, temps, num_reqs, width, need_sample=False
                )
                int_meta_gpu = ring_r2.copy_i32(slot_r2, int_meta_np)
                flt_meta_gpu = ring_r2.copy_f32(slot_r2, u_acc.reshape(-1))

                if has_spec and sampled_inputs_npu is not None:
                    if sampled_inputs_npu.dtype != torch.int32 or not sampled_inputs_npu.is_contiguous():
                        sampled_inputs_npu = sampled_inputs_npu.to(torch.int32).contiguous()

                sampled = torch.empty((num_reqs, width), dtype=torch.int32, device=device)
                num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=device)
                num_rejected = torch.empty((num_reqs,), dtype=torch.int32, device=device)
                stream_ptr = int(torch.npu.current_stream().npu_stream)
                rc = ascendc_lib.launch_sampling_gumbel_reject_310p(
                    stream_ptr,
                    int(gathered.data_ptr()),
                    int(sampled_inputs_npu.data_ptr()) if (has_spec and sampled_inputs_npu is not None) else 0,
                    int(int_meta_gpu.data_ptr()),
                    int(flt_meta_gpu.data_ptr()),
                    int(sampled.data_ptr()),
                    int(num_sampled.data_ptr()),
                    int(num_rejected.data_ptr()),
                    int(rs._packed_dev.data_ptr()) if (has_spec and rs is not None) else 0,
                    int(tp_size),
                    int(m),
                    int(num_reqs),
                    int(num_spec_steps),
                    1 if has_spec else 0,
                )
                ring_r2.mark_slot_submitted(slot_r2)
                if rc == 0:
                    if not _SAMPLING_ASCENDC_LOGGED:
                        _SAMPLING_ASCENDC_LOGGED = True
                        print(
                            f"[sharded_sampling_310p] Activated Ascend C++ zero-D2H-sync NPU sampling "
                            f"(Regime 1 & Regime 2B Gumbel-Max, TP={tp_size}).",
                            flush=True,
                        )
                    if not has_spec:
                        out = _build_sampler_return_npu_non_spec(
                            self, sampled, input_batch, idx_mapping_np, num_reqs
                        )
                    else:
                        out = _build_sampler_return_npu_spec(
                            self, sampled, num_sampled, num_rejected, num_reqs, width
                        )
                    if st is not None:
                        st["cur_sample_ms"] += (time.perf_counter() - t_sample0) * 1000.0
                    return out
                logger.warning("launch_sampling_gumbel_reject_310p returned rc=%d; falling back to CPU.", rc)
                if has_spec and draft_cpu_async is None and sampled_inputs_npu is not None:
                    draft_cpu_async = sampled_inputs_npu.detach().to("cpu", non_blocking=True)
            elif ring_r2 is not None:
                ring_r2.mark_slot_submitted(slot_r2)

            gathered_3d = gathered.detach().to("cpu").numpy().reshape(tp_size, m, 8)
            draft_np = draft_cpu_async.to(dtype=torch.int32).numpy() if draft_cpu_async is not None else None

            sampled_np, num_sampled_np = _combine_gumbel_and_reject_cpu(
                gathered_3d,
                draft_np,
                cu_num_logits_np,
                num_spec_steps,
                temps,
                rngs,
                has_spec,
            )
            if not has_spec:
                out = _build_sampler_return_non_spec(self, sampled_np, input_batch, idx_mapping_np, device)
            else:
                out = _build_sampler_return_spec(self, sampled_np, num_sampled_np, input_batch, cu_num_logits_np, device)

            if st is not None:
                st["cur_sample_ms"] += (time.perf_counter() - t_sample0) * 1000.0
            return out

        if ring_r2 is not None:
            ring_r2.mark_slot_submitted(slot_r2)

        # ------------------------------------------------------------------
        # Regime 2A: top_p < 1.0 / min_p > 0 with unbounded top_k
        # Probe top-K_PROBE + exact global Z tail-mass verification!
        # ------------------------------------------------------------------
        k_probe = min(topp_probe, num_valid)
        local_top_vals, local_top_idx = torch.topk(scaled, k=k_probe, dim=-1, largest=True, sorted=True)
        local_top_gidx = local_top_idx.to(torch.int32) + vocab_start
        stats_pair = torch.stack((local_max.squeeze(-1), local_sum_exp.squeeze(-1)), dim=-1).unsqueeze(1)  # [M, 1, 2]
        topk_pair = torch.stack((local_top_vals, local_top_gidx.to(torch.float32)), dim=-1)  # [M, k_probe, 2]
        packed = torch.cat((stats_pair, topk_pair), dim=1).contiguous()  # [M, k_probe + 1, 2]

        if tp_size > 1:
            gathered = tensor_model_parallel_all_gather(packed, dim=0)
        else:
            gathered = packed
        gathered_np = gathered.detach().to("cpu").numpy().reshape(tp_size, m, k_probe + 1, 2)
        rank_max_all = gathered_np[:, :, 0, 0]  # [TP, M]
        rank_sum_all = gathered_np[:, :, 0, 1]  # [TP, M]
        cand_all = np.transpose(gathered_np[:, :, 1:, :], (1, 0, 2, 3)).reshape(m, tp_size * k_probe, 2)

        row_dists_2a: list[tuple[np.ndarray, np.ndarray]] = []
        covered = True
        for r in range(m):
            b = int(row_to_batch[r])
            dist = _filter_topp_probe_row_cpu(
                rank_max_all[:, r],
                rank_sum_all[:, r],
                cand_all[r, :, 0],
                cand_all[r, :, 1].astype(np.int32),
                temp=float(temps[b]),
                top_k=int(top_ks[b]),
                top_p=float(top_ps[b]),
                min_p=float(min_ps[b]),
                vocab_size=vocab_size,
                k_probe=k_probe,
            )
            if dist is None:
                covered = False
                break
            row_dists_2a.append(dist)

        if not covered:
            # Rare flat-entropy step where tail mass > 1 - top_p: fall back cleanly
            # (with Fix A active so MTP acceptance still works).
            return orig_sample(self, hidden_states, input_batch, grammar_output)

        if not has_spec:
            sampled_np = np.empty((num_reqs, 1), dtype=np.int32)
            for b in range(num_reqs):
                ids, probs = row_dists_2a[int(cu_num_logits_np[b])]
                sampled_np[b, 0] = (
                    int(ids[0]) if float(temps[b]) < _SAMPLING_EPS else _sample_discrete_cpu(ids, probs, rngs[b])
                )
            out = _build_sampler_return_non_spec(self, sampled_np, input_batch, idx_mapping_np, device)
        else:
            assert draft_cpu_async is not None
            draft_np = draft_cpu_async.to(dtype=torch.int32).numpy()
            sampled_np, num_sampled_np = _reject_from_distributions_cpu(
                row_dists_2a,
                draft_np,
                cu_num_logits_np,
                num_spec_steps,
                temps,
                rngs,
            )
            out = _build_sampler_return_spec(self, sampled_np, num_sampled_np, input_batch, cu_num_logits_np, device)

        if st is not None:
            st["cur_sample_ms"] += (time.perf_counter() - t_sample0) * 1000.0
        return out

    cls.sample = _sharded_random_sample_310p
    cls._qwen4_310p_sharded_random_sample_patched = True
    print(
        f"[sharded_sampling_310p] Enabled exact TP-sharded non-greedy sampling & MTP rejection "
        f"(topk_cap={topk_cap}, topp_probe={topp_probe}, wrapped_outside_timer={int(wrapped_outside_timer)})",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Patch 3 (PR #21124): Enable torch_npu.npu_top_k_top_p on 310P fallback path
# ---------------------------------------------------------------------------


def _apply_top_k_top_p_npu_310p(
    logits: Any,
    k: Any | None,
    p: Any | None,
    has_topp_only_rows: bool = True,
) -> Any:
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
    if getattr(mod, "_qwen4_310p_npu_topk_topp_patched", False):
        return
    try:
        import torch_npu

        if not hasattr(torch_npu, "npu_top_k_top_p"):
            return
    except Exception:
        return
    if hasattr(mod, "apply_top_k_top_p"):
        mod.apply_top_k_top_p = _apply_top_k_top_p_npu_310p
    mod._qwen4_310p_npu_topk_topp_patched = True


# ---------------------------------------------------------------------------
# Unified installer
# ---------------------------------------------------------------------------


def install_sharded_sampling_310p_patches(*, eager: bool = False) -> dict[str, str]:
    """Install 310P sharded non-greedy sampling + MTP rejection bugfix lazily."""
    global _INSTALLED
    if _INSTALLED and not eager:
        return {"sharded_sampling_310p": "already_installed"}

    status: dict[str, str] = {}
    if os.getenv("QWEN4_SHARDED_SAMPLING", "1") != "1":
        _INSTALLED = True
        return {"sharded_sampling_310p": "disabled"}

    hooks: list[tuple[str, Callable[[types.ModuleType], None]]] = [
        ("vllm_ascend._310p.worker.v2.rejection_sampler", _patch_rejection_sampler_input_ids_fix),
        ("vllm_ascend._310p.worker.v2.model_runner", _patch_sharded_random_sample_310p),
    ]
    if os.getenv("QWEN4_NPU_TOP_K_TOP_P", "1") == "1":
        hooks.append(("vllm_ascend._310p.worker.v2.sample", _patch_npu_top_k_top_p_310p))
        hooks.append(("vllm_ascend._310p.worker.v2.sampler", _patch_npu_top_k_top_p_310p))
        status["npu_top_k_top_p"] = "enabled"
    for mod_name, fn in hooks:
        _on_module_imported(mod_name, fn)
        if eager:
            try:
                fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("Eager sharded_sampling patch for %s failed: %s", mod_name, exc)

    status["sharded_sampling_310p"] = "enabled"
    _INSTALLED = True
    return status


__all__ = ["get_sampling_ascendc_lib", "install_sharded_sampling_310p_patches"]
