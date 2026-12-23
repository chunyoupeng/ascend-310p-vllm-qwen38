# SPDX-License-Identifier: Apache-2.0
"""Ascend 310P3 Hybrid SWA-2048 + Global-NoPE Prefix Caching & CoW Fixes
for Muse Glimmer 1.5 30B on ``vllm-ascend:v0.34.0rc1-310p`` (MRv2).

Fixes upstream ``vllm-ascend`` 310P MRv2 prefix-caching & CoW hazards for
52-layer hybrid SWA-2048 (39L ``SlidingWindowSpec``) + Global NoPE (13L
``FullAttentionSpec``) models up to 100K-200K+ context:

1. **Cyclic-Safe, Offset-Exact CoW Block Copy
   (``NPUModelRunner310V2._copy_kv_cache_blocks_310p``)**:
   - Deduplicates KV cache views by ``(device, data_ptr, shape, stride, elem_size)``
     instead of raw ``untyped_storage().data_ptr()``, so slab-aliased views with
     different ``storage_offset()`` are never silently skipped.
   - Snapshots all source slices before writing destinations so cyclic CoW swaps
     (``A->B, B->A``) and chains (``A->B, B->C``) never corrupt SWA or Global KV.
   - Preserves exact per-group ``blocks_per_kv_block`` ratios across both
     ``SlidingWindowSpec`` and ``FullAttentionSpec`` groups.
   - Opt-in ``MUSE_PREFIX_COW_DIRECT=1`` skips intermediate clones for provably
     disjoint contiguous copy runs and coalesces adjacent pairs in order.
2. **Unified AttentionSpec Coalesced ``aclrtMemsetAsync`` KV Block Zeroer
   (``AscendKVBlockZeroer310V2``)**:
   - Covers BOTH ``FullAttentionSpec`` and ``SlidingWindowSpec`` (all
     ``AttentionSpec`` subclasses) so SWA-2048 layers are never missed when
     zeroing newly allocated blocks.
   - Coalesces contiguous block IDs into bulk ``aclrtMemsetAsync`` calls on 310P
     (toggled via ``MUSE_KV_MEMSET_ASYNC=1``).
"""

from __future__ import annotations

import ctypes
import functools
import importlib
import logging
import os
import sys
import types
from collections.abc import Callable, Sequence
from typing import Any

logger = logging.getLogger(__name__)

_INSTALLED = False


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _is_enabled() -> bool:
    return _env_flag("MUSE_PREFIX_CACHE_310P", "1")


def _debug_enabled() -> bool:
    return _env_flag("MUSE_PREFIX_CACHE_DEBUG", "0")


def _iter_unique_kv_cache_tensors(kv_caches: Sequence[Any]) -> list[Any]:
    """Flatten ``self.kv_caches`` into unique tensor views preserving slab offsets."""
    import torch

    result: list[torch.Tensor] = []
    seen: set[tuple[torch.device, int, tuple[int, ...], tuple[int, ...], int]] = set()

    def _visit(obj: Any) -> None:
        if obj is None:
            return
        if isinstance(obj, torch.Tensor):
            if obj.numel() == 0 or obj.ndim < 1:
                return
            tensors = obj.unbind(0) if (obj.ndim == 5 and obj.shape[0] == 2) else (obj,)
            for t in tensors:
                key = (t.device, t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.element_size())
                if key not in seen:
                    seen.add(key)
                    result.append(t)
            return
        if isinstance(obj, (list, tuple)):
            for item in obj:
                _visit(item)

    for entry in kv_caches:
        _visit(entry)
    return result


def _disjoint_copy_runs(pairs: list[tuple[int, int]]) -> list[tuple[int, int, int]]:
    """Return ``(src, dst, length)`` runs in logical blocks, or ``[]`` if snapshots are needed."""
    sources = {src for src, _ in pairs}
    if any(dst in sources for _, dst in pairs):
        return []
    # Preserve scheduler order (last-writer-wins if any destination repeats).
    runs: list[tuple[int, int, int]] = []
    for src, dst in pairs:
        if runs:
            start_src, start_dst, length = runs[-1]
            if src == start_src + length and dst == start_dst + length:
                runs[-1] = (start_src, start_dst, length + 1)
                continue
        runs.append((src, dst, 1))
    return runs


def _copy_kv_cache_blocks_cyclic_safe(
    kv_caches: Sequence[Any],
    attn_copy_params: Sequence[tuple[Any, Any, int]],
    num_blocks: int,
    kv_cache_block_copies: Sequence[Any],
) -> int:
    """Cyclic-safe, offset-exact CoW block copy for 310P SWA + Full-Attn caches."""
    import torch

    if not kv_cache_block_copies or num_blocks <= 0:
        return 0

    pairs: list[tuple[int, int]] = []
    for copy in kv_cache_block_copies:
        src_id = int(copy.src_block_id)
        dst_id = int(copy.dst_block_id)
        if src_id == dst_id:
            continue
        if not (0 <= src_id < num_blocks and 0 <= dst_id < num_blocks):
            logger.warning(
                "[prefix_cache_muse_310p] Skipping out-of-range CoW copy src=%d dst=%d (num_blocks=%d)",
                src_id,
                dst_id,
                num_blocks,
            )
            continue
        pairs.append((src_id, dst_id))
    if not pairs:
        return 0

    seen_keys: set[tuple[torch.device, int, tuple[int, ...], tuple[int, ...], int]] = set()
    work_items: list[tuple[torch.Tensor, int]] = []

    def _add_tensor(t: torch.Tensor, bpk: int) -> None:
        if t.numel() == 0 or t.ndim < 1 or bpk <= 0:
            return
        key = (t.device, t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.element_size())
        if key not in seen_keys:
            seen_keys.add(key)
            work_items.append((t, bpk))

    # 1. Attention caches registered in _attn_kv_copy_params (SWA + Full-Attn, exact bpk)
    for k_cache, v_cache, bpk in attn_copy_params:
        if isinstance(k_cache, torch.Tensor):
            _add_tensor(k_cache, int(bpk))
        if isinstance(v_cache, torch.Tensor):
            _add_tensor(v_cache, int(bpk))

    # 2. Any remaining unique tensors in self.kv_caches (e.g., extra hybrid specs)
    for t in _iter_unique_kv_cache_tensors(kv_caches):
        dim0 = int(t.shape[0])
        if dim0 > 0 and (dim0 % num_blocks) == 0:
            _add_tensor(t, dim0 // num_blocks)

    direct = os.environ.get("MUSE_PREFIX_COW_DIRECT", "0") == "1"
    runs = _disjoint_copy_runs(pairs) if direct else []
    direct_tensors = 0
    for tensor, bpk in work_items:
        work = tensor.view(torch.int8) if tensor.dtype == torch.float8_e4m3fn else tensor
        if (
            runs
            and work.is_contiguous()
            and work.shape[0] >= num_blocks * bpk
            and (work.stride(0) * bpk * work.element_size()) % 32 == 0
        ):
            for src, dst, length in runs:
                work[dst * bpk : (dst + length) * bpk].copy_(
                    work[src * bpk : (src + length) * bpk]
                )
            direct_tensors += 1
            continue
        snapshots: list[tuple[int, int, torch.Tensor]] = []
        for src_id, dst_id in pairs:
            src_start = src_id * bpk
            dst_start = dst_id * bpk
            snapshots.append(
                (dst_start, dst_start + bpk, work[src_start : src_start + bpk].contiguous().clone())
            )
        for dst_start, dst_end, snap in snapshots:
            work[dst_start:dst_end].copy_(snap)

    if _debug_enabled():
        logger.info(
            "[prefix_cache_muse_310p] CoW copied %d pairs across %d tensors (direct=%d, runs=%d)",
            len(pairs),
            len(work_items),
            direct_tensors,
            len(runs),
        )
    return len(work_items)


def _patch_310p_model_runner_prefix_cache(mr310_mod: types.ModuleType) -> None:
    runner_cls = getattr(mr310_mod, "NPUModelRunner310V2", None)
    if runner_cls is None:
        return
    orig_copy = getattr(runner_cls, "_copy_kv_cache_blocks_310p", None)
    if orig_copy is None or getattr(orig_copy, "_muse_prefix_cache_patched", False):
        return

    @functools.wraps(orig_copy)
    def _patched_copy_kv_cache_blocks_310p(self, kv_cache_block_copies: Sequence[Any]) -> None:
        if not kv_cache_block_copies:
            return
        kv_cfg = getattr(self, "kv_cache_config", None)
        kv_caches = getattr(self, "kv_caches", None) or ()
        attn_params = getattr(self, "_attn_kv_copy_params", None) or ()
        if kv_cfg is None or int(getattr(kv_cfg, "num_blocks", 0)) <= 0:
            return orig_copy(self, kv_cache_block_copies)

        _copy_kv_cache_blocks_cyclic_safe(
            kv_caches,
            attn_params,
            int(kv_cfg.num_blocks),
            kv_cache_block_copies,
        )

    _patched_copy_kv_cache_blocks_310p._muse_prefix_cache_patched = True  # type: ignore[attr-defined]
    runner_cls._copy_kv_cache_blocks_310p = _patched_copy_kv_cache_blocks_310p
    logger.info(
        "[prefix_cache_muse_310p] Patched NPUModelRunner310V2._copy_kv_cache_blocks_310p "
        "(offset-exact cyclic-safe CoW across SWA-2048 & Global-NoPE NZ caches)"
    )


def _patch_310p_kv_block_zeroer_module(zeroer_mod: types.ModuleType) -> None:
    """Coalesced ``aclrtMemsetAsync`` fast path covering BOTH FullAttentionSpec & SlidingWindowSpec."""
    import torch
    from vllm.v1.kv_cache_interface import AttentionSpec

    zeroer_cls = getattr(zeroer_mod, "AscendKVBlockZeroer310", None)
    if zeroer_cls is None or getattr(zeroer_cls, "_muse_310p_patched", False):
        return

    _ACL_FORMAT_ND = 2
    _ACL_FORMAT_FRACTAL_NZ = 29
    _acl_memset_cache: list[Any] = [False, None]

    def _get_acl_memset():
        if _acl_memset_cache[0]:
            return _acl_memset_cache[1]
        _acl_memset_cache[0] = True
        if not _env_flag("MUSE_KV_MEMSET_ASYNC", "1"):
            return None
        try:
            fn = ctypes.CDLL("libascendcl.so").aclrtMemsetAsync
            fn.argtypes = (
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                ctypes.c_size_t,
                ctypes.c_void_p,
            )
            fn.restype = ctypes.c_int
            _acl_memset_cache[1] = fn
            return fn
        except (AttributeError, OSError):
            return None

    def _can_use_direct_memset(kv: torch.Tensor) -> tuple[bool, int, int]:
        if kv.device.type != "npu" or kv.ndim < 2 or kv.shape[0] <= 0 or not kv.is_contiguous():
            return False, 0, 0
        try:
            import torch_npu
        except ImportError:
            return False, 0, 0
        fmt = int(torch_npu.get_npu_format(kv))
        block_bytes = (kv.numel() // int(kv.shape[0])) * kv.element_size()
        if block_bytes <= 0:
            return False, 0, 0
        byte_offset = int(kv.storage_offset()) * kv.element_size()
        total_bytes = int(kv.shape[0]) * block_bytes
        if fmt == _ACL_FORMAT_FRACTAL_NZ:
            if (
                byte_offset != 0
                or kv.ndim != 4
                or kv.shape[-1] % 16 != 0
                or kv.shape[-2] % 16 != 0
                or int(kv.untyped_storage().nbytes()) != total_bytes
            ):
                return False, 0, 0
        elif fmt == _ACL_FORMAT_ND:
            if byte_offset + total_bytes > int(kv.untyped_storage().nbytes()):
                return False, 0, 0
        else:
            return False, 0, 0
        return True, int(kv.data_ptr()), int(block_bytes)

    def _coalesce_block_ranges(block_ids: list[int], ratio: int) -> list[tuple[int, int]]:
        sorted_ids = sorted(set(int(b) for b in block_ids))
        if sorted_ids[0] < 0:
            raise ValueError("negative KV block ID in zeroing plan")
        ranges: list[tuple[int, int]] = []
        run_start = run_prev = sorted_ids[0]
        for bid in sorted_ids[1:]:
            if bid == run_prev + 1:
                run_prev = bid
            else:
                ranges.append((run_start * ratio, (run_prev + 1) * ratio))
                run_start = run_prev = bid
        ranges.append((run_start * ratio, (run_prev + 1) * ratio))
        return ranges

    def _init_meta_muse(
        self,
        attn_groups_iter,
        kernel_block_sizes,
        cache_dtype,
        runner_only_attn_layers,
        static_forward_context,
    ) -> None:
        del cache_dtype
        seen_views: set[tuple[int, int, tuple[int, ...]]] = set()
        self._kv_tensors = []
        self._kv_tensor_ratios = []
        self._kv_meta = []
        self._logical_page_ratio = 1

        for group in attn_groups_iter:
            spec = group.kv_cache_spec
            # Cover BOTH FullAttentionSpec (13 Global layers) and SlidingWindowSpec (39 SWA layers)!
            if not isinstance(spec, AttentionSpec):
                continue
            if group.kv_cache_group_id >= len(kernel_block_sizes):
                continue
            kbs_entry = kernel_block_sizes[group.kv_cache_group_id]
            kernel_bs = kbs_entry[0] if isinstance(kbs_entry, (list, tuple)) else int(kbs_entry)
            ratio = max(1, spec.block_size // kernel_bs) if kernel_bs > 0 else 1
            if not self._kv_tensors:
                self._logical_page_ratio = ratio

            for layer_name in group.layer_names:
                if layer_name in runner_only_attn_layers:
                    continue
                layer_obj = static_forward_context.get(layer_name)
                if layer_obj is None:
                    continue
                kv_obj = getattr(layer_obj, "kv_cache", None)
                if kv_obj is None:
                    continue
                tensors: list[torch.Tensor] = []
                if isinstance(kv_obj, torch.Tensor):
                    tensors.append(kv_obj)
                elif isinstance(kv_obj, (tuple, list)):
                    for item in kv_obj:
                        if isinstance(item, torch.Tensor):
                            tensors.append(item)
                        elif isinstance(item, (tuple, list)):
                            tensors.extend(t for t in item if isinstance(t, torch.Tensor))
                for raw_kv in tensors:
                    if raw_kv.numel() == 0:
                        continue
                    sub_tensors = (
                        raw_kv.unbind(0)
                        if (raw_kv.ndim == 5 and raw_kv.shape[0] == 2)
                        else (raw_kv,)
                    )
                    for kv in sub_tensors:
                        if kv.numel() == 0:
                            continue
                        key = (kv.untyped_storage().data_ptr(), kv.storage_offset(), tuple(kv.shape))
                        if key in seen_views:
                            continue
                        seen_views.add(key)
                        self._kv_tensors.append(kv)
                        self._kv_tensor_ratios.append((kv, ratio))
                        can_memset, base_ptr, block_bytes = _can_use_direct_memset(kv)
                        self._kv_meta.append((kv, ratio, base_ptr, block_bytes, can_memset))

    def _zero_block_ids_muse(self, block_ids: list[int]) -> None:
        if not block_ids or not self._kv_tensors:
            return
        meta_list = getattr(self, "_kv_meta", None)
        if not meta_list:
            pairs = getattr(self, "_kv_tensor_ratios", None) or [
                (kv, self._logical_page_ratio) for kv in self._kv_tensors
            ]
            meta_list = [(kv, ratio, 0, 0, False) for kv, ratio in pairs]

        memset_fn = _get_acl_memset()
        stream_ptr = None
        ranges_by_ratio: dict[int, list[tuple[int, int]]] = {}

        for kv, ratio, base_ptr, block_bytes, can_memset in meta_list:
            ranges = ranges_by_ratio.get(ratio)
            if ranges is None:
                ranges = _coalesce_block_ranges(block_ids, ratio)
                ranges_by_ratio[ratio] = ranges
            num_pages = int(kv.shape[0])
            if memset_fn is not None and can_memset:
                if stream_ptr is None:
                    stream_ptr = int(torch.npu.current_stream(kv.device).npu_stream)
                for start, end in ranges:
                    end_clamped = min(end, num_pages)
                    if start >= end_clamped:
                        continue
                    nbytes = (end_clamped - start) * block_bytes
                    max_bytes = (num_pages - start) * block_bytes
                    rc = memset_fn(base_ptr + start * block_bytes, max_bytes, 0, nbytes, stream_ptr)
                    if rc != 0:
                        kv[start:end_clamped].zero_()
            else:
                for start, end in ranges:
                    end_clamped = min(end, num_pages)
                    if start < end_clamped:
                        kv[start:end_clamped].zero_()

    zeroer_cls.init_meta = _init_meta_muse
    zeroer_cls.zero_block_ids = _zero_block_ids_muse
    zeroer_cls._muse_310p_patched = True
    logger.info(
        "[prefix_cache_muse_310p] Patched AscendKVBlockZeroer310 "
        "(AttentionSpec-wide SWA+Global coverage + coalesced aclrtMemsetAsync)"
    )


def install_prefix_cache_muse_310p_patches(
    *,
    eager: bool = False,
    on_module_imported: Callable[[str, Callable[[types.ModuleType], None]], None] | None = None,
) -> dict[str, str]:
    """Install Muse Glimmer 1.5 310P3 hybrid SWA+Global prefix-caching hooks idempotently."""
    global _INSTALLED
    if not _is_enabled():
        return {"prefix_cache_muse_310p": "disabled"}
    if _INSTALLED and not eager:
        return {"prefix_cache_muse_310p": "already_installed"}

    targets = (
        ("vllm_ascend._310p.worker.v2.model_runner", _patch_310p_model_runner_prefix_cache),
        ("vllm_ascend._310p.kv_block_zeroer", _patch_310p_kv_block_zeroer_module),
        ("vllm_ascend._310p.worker.v2.kv_block_zeroer", _patch_310p_kv_block_zeroer_module),
    )

    on_mod = on_module_imported
    if on_mod is None:
        for mod_name in (
            "muse_glimmer.patches.register_muse_glimmer_310p",
            "register_muse_glimmer_310p",
        ):
            m = sys.modules.get(mod_name)
            if m is not None and hasattr(m, "on_module_imported"):
                on_mod = m.on_module_imported
                break

    for mod_name, patch_fn in targets:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            patch_fn(mod)
        elif on_mod is not None:
            on_mod(mod_name, patch_fn)
        elif eager:
            try:
                patch_fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("[prefix_cache_muse_310p] Eager patch for %s failed: %s", mod_name, exc)

    _INSTALLED = True
    return {"prefix_cache_muse_310p": "ok"}


__all__ = [
    "_copy_kv_cache_blocks_cyclic_safe",
    "_disjoint_copy_runs",
    "_iter_unique_kv_cache_tensors",
    "install_prefix_cache_muse_310p_patches",
]
