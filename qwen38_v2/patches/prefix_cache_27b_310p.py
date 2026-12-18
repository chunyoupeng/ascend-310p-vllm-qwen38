# SPDX-License-Identifier: Apache-2.0
"""Ascend 310P3 Prefix Caching Fixes & Optimizations for Qwen3.8-27B (v0.34.0rc1-310p).

Standalone, toggleable patch module (``QWEN38_PREFIX_CACHE_310P=1``, default enabled)
that fixes upstream Ascend 310P MRv2 hybrid GDN + Full-Attention prefix-caching bugs:

1. **Complete, Cyclic-Safe CoW Block Copy (``NPUModelRunner310V2._copy_kv_cache_blocks_310p``)**:
   - Deduplicates attention & Mamba cache views by ``(device, data_ptr, shape, stride, elem_size)``
     so slab-aliased views with different ``storage_offset()`` are never skipped.
   - Snapshots all source slices before mutating destinations so cyclic CoW swaps
     (e.g. ``A->B, B->A``) never corrupt KV or Mamba states.
   - Preserves exact ``blocks_per_kv_block`` ratios across Full-Attn (NZ) and GDN (ND).
   - Opt-in ``QWEN38_PREFIX_COW_DIRECT=1`` skips snapshots for disjoint copies on
     contiguous tensors and coalesces adjacent pairs in scheduler order.

2. **Hardened 310P Mamba Align-Mode State Transitions (PR #24705)**:
   - ``add_request``: uses ``mamba_block_size`` instead of ``cache_config.block_size``.
   - ``_copy_mamba_state_from_cpu_plan``: enforces bounds checks & ``NULL_BLOCK_ID``
     guards, skips no-op self-copies, and clones source slices before writing.
   - ``preprocess_state`` & ``postprocess_state``: snapshots ``block_tables_np`` and
     ``req_idx -> batch_idx`` map, handles NPU/CPU tensors safely, and guards
     ``aligned_computed <= 0`` (preventing negative ``dst_column = -1`` indexing).

3. **Coalesced ``aclrtMemsetAsync`` KV Block Zeroer (PR #24229)**:
   - Coalesces contiguous block IDs into bulk ``aclrtMemsetAsync`` calls on 310P
     (toggled via ``QWEN38_KV_MEMSET_ASYNC=1``).
"""

from __future__ import annotations

import ctypes
import functools
import importlib
import logging
import os
import sys
import types
from collections.abc import Sequence
from typing import Any

logger = logging.getLogger(__name__)

_INSTALLED = False


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _is_enabled() -> bool:
    return _env_flag("QWEN38_PREFIX_CACHE_310P", "1")


def _debug_enabled() -> bool:
    return _env_flag("QWEN38_PREFIX_CACHE_DEBUG", "0")


def _to_cpu_numpy(x: Any):
    import numpy as np
    import torch

    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        if x.device.type != "cpu":
            return x.detach().cpu().numpy()
        return x.detach().numpy()
    return np.asarray(x)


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
    """Return (src, dst, length) runs in logical blocks, or [] if snapshots are needed."""
    sources = {src for src, _ in pairs}
    if any(dst in sources for _, dst in pairs):
        return []
    # Do not sort: repeated destinations must retain last-writer-wins semantics.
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
    """Cyclic-safe, offset-exact CoW block copy for 310P Full-Attn + GDN caches."""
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
                "[prefix_cache_27b_310p] Skipping out-of-range CoW copy src=%d dst=%d (num_blocks=%d)",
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

    # 1. Attention caches registered in _attn_kv_copy_params (preserving exact bpk)
    for k_cache, v_cache, bpk in attn_copy_params:
        if isinstance(k_cache, torch.Tensor):
            _add_tensor(k_cache, int(bpk))
        if isinstance(v_cache, torch.Tensor):
            _add_tensor(v_cache, int(bpk))

    # 2. All remaining unique tensors in self.kv_caches (GDN conv/ssm states, etc.)
    for t in _iter_unique_kv_cache_tensors(kv_caches):
        dim0 = int(t.shape[0])
        if dim0 > 0 and (dim0 % num_blocks) == 0:
            _add_tensor(t, dim0 // num_blocks)

    direct = os.environ.get("QWEN38_PREFIX_COW_DIRECT") == "1"
    runs = _disjoint_copy_runs(pairs) if direct else []
    direct_tensors = 0
    for tensor, bpk in work_items:
        work = tensor.view(torch.int8) if tensor.dtype == torch.float8_e4m3fn else tensor
        # Only dense block rows guarantee physically disjoint slices. Keep the
        # snapshot path for strided views and incomplete attention slabs.
        if (runs and work.is_contiguous() and work.shape[0] >= num_blocks * bpk
                and work.stride(0) * bpk * work.element_size() % 32 == 0):
            for src, dst, length in runs:
                work[dst * bpk : (dst + length) * bpk].copy_(work[src * bpk : (src + length) * bpk])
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
    if direct and _debug_enabled():
        print(
            f"[prefix_cache_27b_310p] CoW direct={direct_tensors}/{len(work_items)} tensors, "
            f"runs={len(runs)} for {len(pairs)} valid pairs",
            flush=True,
        )
    return len(work_items)


def _patch_310p_model_runner_prefix_cache(mr310_mod: types.ModuleType) -> None:
    runner_cls = getattr(mr310_mod, "NPUModelRunner310V2", None)
    if runner_cls is None:
        return
    orig_copy = getattr(runner_cls, "_copy_kv_cache_blocks_310p", None)
    if orig_copy is None or getattr(orig_copy, "_qwen38_prefix_cache_patched", False):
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

        copied = _copy_kv_cache_blocks_cyclic_safe(
            kv_caches,
            attn_params,
            int(kv_cfg.num_blocks),
            kv_cache_block_copies,
        )
        if _debug_enabled():
            print(
                f"[prefix_cache_27b_310p] CoW copied {len(kv_cache_block_copies)} block pair(s) "
                f"across {copied} cache tensors",
                flush=True,
            )

    _patched_copy_kv_cache_blocks_310p._qwen38_prefix_cache_patched = True  # type: ignore[attr-defined]
    runner_cls._copy_kv_cache_blocks_310p = _patched_copy_kv_cache_blocks_310p
    logger.info(
        "[prefix_cache_27b_310p] Patched NPUModelRunner310V2._copy_kv_cache_blocks_310p "
        "(offset-exact cyclic-safe CoW across Full-Attn NZ & GDN ND)"
    )


def _patch_310p_model_state_prefix_cache(ms310_mod: types.ModuleType) -> None:
    import numpy as np
    import torch
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    state_cls = getattr(ms310_mod, "Ascend310PMambaHybridModelState", None)
    if state_cls is None or getattr(state_cls, "_qwen38_prefix_cache_patched", False):
        return

    orig_add_request = state_cls.add_request
    orig_preprocess = state_cls.preprocess_state
    orig_postprocess = state_cls.postprocess_state

    def _resolve_mamba_block_size(self) -> int:
        spec = getattr(self, "_mamba_spec", None)
        if spec is not None and getattr(spec, "block_size", None):
            return int(spec.block_size)
        cache_cfg = getattr(self, "cache_config", None)
        if cache_cfg is not None:
            mbs = getattr(cache_cfg, "mamba_block_size", None)
            if mbs is not None and int(mbs) > 0:
                return int(mbs)
            bs = getattr(cache_cfg, "block_size", None)
            if bs is not None and int(bs) > 0:
                return int(bs)
        return 1

    @functools.wraps(orig_add_request)
    def _patched_add_request(self, req_index: int, new_req_data: Any) -> None:
        orig_add_request(self, req_index, new_req_data)
        if getattr(self, "_align_mode", False):
            mamba_bs = _resolve_mamba_block_size(self)
            num_comp = int(getattr(new_req_data, "num_computed_tokens", 0))
            self._mamba_state_idx_cpu[req_index] = (num_comp - 1) // mamba_bs
            if _debug_enabled() and num_comp > 0:
                print(
                    f"[prefix_cache_27b_310p] add_request req_idx={req_index} "
                    f"num_computed={num_comp} mamba_bs={mamba_bs} "
                    f"init_state_idx={int(self._mamba_state_idx_cpu[req_index])}",
                    flush=True,
                )

    def _safe_copy_mamba_state_from_cpu_plan(
        self,
        kv_cache_config: Any,
        block_tables_np: tuple[np.ndarray, ...],
        batch_idx: int,
        src_column: int,
        dst_column: int,
        token_bias: int,
    ) -> None:
        if src_column < 0 or dst_column < 0 or token_bias < 0:
            return
        if kv_cache_config is None or self._mamba_copy_funcs_by_group is None:
            return
        forward_context = self.vllm_config.compilation_config.static_forward_context
        dim_first = is_conv_state_dim_first()
        null_id = int(NULL_BLOCK_ID)

        for group_id in self._mamba_group_ids:
            bt_group = block_tables_np[group_id]
            if batch_idx < 0 or batch_idx >= bt_group.shape[0]:
                continue
            block_ids = bt_group[batch_idx]
            num_cols = int(block_ids.shape[0])
            if src_column >= num_cols or dst_column >= num_cols:
                continue
            src_block = int(block_ids[src_column])
            dst_block = int(block_ids[dst_column])
            if dst_block == null_id:
                continue

            group = kv_cache_config.kv_cache_groups[group_id]
            copy_funcs = self._mamba_copy_funcs_by_group[group_id]
            for layer_name in group.layer_names:
                attention = forward_context.get(layer_name)
                if attention is None:
                    continue
                raw_states = attention.kv_cache
                states = [raw_states] if isinstance(raw_states, torch.Tensor) else list(raw_states)
                for state, copy_func in zip(states, copy_funcs):
                    if "conv" in copy_func.__name__:
                        if src_block == null_id:
                            continue
                        if src_block == dst_block and token_bias == 0:
                            continue
                        src = state[src_block]
                        dst = state[dst_block]
                        width = int(src.shape[-1] if dim_first else src.shape[0])
                        copy_width = width - token_bias
                        if copy_width <= 0:
                            continue
                        if dim_first:
                            dst[..., :copy_width].copy_(src[..., token_bias:].contiguous().clone())
                        else:
                            dst[:copy_width].copy_(src[token_bias:].contiguous().clone())
                    else:
                        biased_col = src_column + token_bias
                        if biased_col < 0 or biased_col >= num_cols:
                            continue
                        actual_src_block = int(block_ids[biased_col])
                        if actual_src_block == null_id or actual_src_block == dst_block:
                            continue
                        state[dst_block].copy_(state[actual_src_block].contiguous().clone())

    @functools.wraps(orig_preprocess)
    def _patched_preprocess_state(
        self,
        input_batch: Any,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: Any,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        del block_tables, num_computed_tokens
        try:
            if __package__:
                from . import v12_mid_chunk_ckpt as _mid_ckpt
            else:
                import v12_mid_chunk_ckpt as _mid_ckpt
        except ImportError:
            _mid_ckpt = None
        if _mid_ckpt is not None:
            _mid_ckpt.clear_step_plan()
        if not getattr(self, "_align_mode", False):
            return
        num_reqs = int(input_batch.num_reqs)
        if num_reqs == 0:
            return

        _, mamba_spec = self._get_mamba_group_info(kv_cache_config)
        self._ensure_mamba_copy_funcs_cpu(kv_cache_config)
        block_tables_np = input_batch.block_tables_np
        if block_tables_np is None:
            raise RuntimeError("310P CPU-first Mamba preparation requires CPU block tables.")

        self._current_mamba_block_tables_np = tuple(bt[:num_reqs].copy() for bt in block_tables_np)
        idx_map_np = input_batch.idx_mapping_np[:num_reqs].copy()
        self._current_mamba_idx_mapping_np = idx_map_np
        self._current_mamba_req_to_batch = {
            int(req_v): b_idx for b_idx, req_v in enumerate(idx_map_np) if int(req_v) >= 0
        }
        self._current_mamba_kv_cache_config = kv_cache_config

        mamba_bs = int(mamba_spec.block_size)
        for batch_idx, req_idx_value in enumerate(idx_map_np):
            req_idx = int(req_idx_value)
            if req_idx < 0:
                continue
            old_state_idx = int(self._mamba_state_idx_cpu[req_idx])
            token_bias = max(int(self._num_accepted_tokens_cpu[req_idx]) - 1, 0)
            q_len = int(input_batch.query_start_loc_np[batch_idx + 1] - input_batch.query_start_loc_np[batch_idx])
            computed_after = int(input_batch.num_computed_tokens_np[batch_idx]) + q_len
            if computed_after <= 0:
                continue
            new_state_idx = (computed_after + mamba_bs - 1) // mamba_bs - 1
            self._mamba_state_idx_cpu[req_idx] = new_state_idx
            if old_state_idx >= 0 and old_state_idx != new_state_idx:
                self._copy_mamba_state_from_cpu_plan(
                    kv_cache_config,
                    self._current_mamba_block_tables_np,
                    batch_idx,
                    old_state_idx,
                    new_state_idx,
                    token_bias,
                )
                self._num_accepted_tokens_cpu[req_idx] = 1

        if _mid_ckpt is not None and _mid_ckpt.is_enabled() and num_reqs == 1:
            q_len0 = int(input_batch.query_start_loc_np[1] - input_batch.query_start_loc_np[0])
            num_comp0 = int(input_batch.num_computed_tokens_np[0])
            plan = _mid_ckpt.build_step_plan_from_mamba_state(
                num_reqs=num_reqs,
                num_computed=num_comp0,
                q_len=q_len0,
                mamba_block_size=mamba_bs,
                mamba_group_ids=self._mamba_group_ids,
                block_tables_np=self._current_mamba_block_tables_np,
                kv_cache_config=kv_cache_config,
                null_block_id=int(NULL_BLOCK_ID),
            )
            _mid_ckpt.set_step_plan(plan)

    @functools.wraps(orig_postprocess)
    def _patched_postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        try:
            if __package__:
                from . import v12_mid_chunk_ckpt as _mid_ckpt
            else:
                import v12_mid_chunk_ckpt as _mid_ckpt
            _mid_ckpt.clear_step_plan()
        except ImportError:
            pass
        num_reqs = int(idx_mapping.shape[0])
        idx_mapping_np = _to_cpu_numpy(idx_mapping) if num_reqs else np.empty((0,), dtype=np.int32)
        if num_reqs:
            if isinstance(num_sampled, int):
                sampled_np = np.full(num_reqs, max(num_sampled, 1), dtype=np.int32)
            else:
                sampled_np = np.maximum(_to_cpu_numpy(num_sampled), 1)
            valid = idx_mapping_np >= 0
            self._num_accepted_tokens_cpu[idx_mapping_np[valid]] = sampled_np[valid]

        if self.recoverssm is not None:
            self.num_accepted_tokens_gpu.copy_(torch.from_numpy(self._num_accepted_tokens_cpu), non_blocking=True)
            recover_idx_mapping = idx_mapping.to(self.device, non_blocking=True)
            recover_num_sampled = (
                num_sampled if isinstance(num_sampled, int) else num_sampled.to(self.device, non_blocking=True)
            )
            if self._align_mode:
                self._mamba_state_idx_gpu.copy_(torch.from_numpy(self._mamba_state_idx_cpu), non_blocking=True)
            self.recoverssm.commit_step(
                recover_num_sampled,
                recover_idx_mapping,
                state_indices=(self._mamba_state_idx_gpu if self._align_mode else None),
                num_accepted_tokens=self.num_accepted_tokens_gpu,
            )
            self._num_accepted_tokens_cpu[:] = self.num_accepted_tokens_gpu.cpu().numpy()
            if self._align_mode:
                self._mamba_state_idx_cpu[:] = self._mamba_state_idx_gpu.cpu().numpy()

        if not num_reqs or not getattr(self, "_align_mode", False) or num_computed_tokens is None:
            return

        block_tables_np = getattr(self, "_current_mamba_block_tables_np", None)
        kv_cfg = getattr(self, "_current_mamba_kv_cache_config", None)
        mamba_spec = getattr(self, "_mamba_spec", None)
        if block_tables_np is None or kv_cfg is None or mamba_spec is None:
            return

        block_size = int(mamba_spec.block_size)
        if block_size <= 0:
            return
        req_to_batch = getattr(self, "_current_mamba_req_to_batch", None)
        computed_np = _to_cpu_numpy(num_computed_tokens)

        for batch_idx, req_idx_value in enumerate(idx_mapping_np):
            req_idx = int(req_idx_value)
            if req_idx < 0:
                continue
            bt_row = req_to_batch.get(req_idx, batch_idx) if isinstance(req_to_batch, dict) else batch_idx
            accepted = int(self._num_accepted_tokens_cpu[req_idx])
            new_computed = int(computed_np[req_idx])
            running_tokens = new_computed - accepted + 1
            aligned_computed = (new_computed // block_size) * block_size
            if aligned_computed <= 0 or aligned_computed < running_tokens:
                continue
            src_column = int(self._mamba_state_idx_cpu[req_idx])
            dst_column = aligned_computed // block_size - 1
            token_bias = aligned_computed - running_tokens
            if src_column < 0 or dst_column < 0 or token_bias < 0:
                continue
            if src_column == dst_column:
                self._num_accepted_tokens_cpu[req_idx] = 1
                if token_bias == 0:
                    continue
            self._copy_mamba_state_from_cpu_plan(
                kv_cfg,
                block_tables_np,
                bt_row,
                src_column,
                dst_column,
                token_bias,
            )

    state_cls.add_request = _patched_add_request
    state_cls._copy_mamba_state_from_cpu_plan = _safe_copy_mamba_state_from_cpu_plan
    state_cls.preprocess_state = _patched_preprocess_state
    state_cls.postprocess_state = _patched_postprocess_state
    state_cls._qwen38_prefix_cache_patched = True
    logger.info(
        "[prefix_cache_27b_310p] Patched Ascend310PMambaHybridModelState "
        "(mamba_block_size add_request + NULL/bounds-safe align state copy + safe postprocess_state)"
    )


def _patch_310p_kv_block_zeroer_module(zeroer_mod: types.ModuleType) -> None:
    """Coalesced ``aclrtMemsetAsync`` fast path for ``AscendKVBlockZeroer310`` (PR #24229)."""
    import torch
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    zeroer_cls = getattr(zeroer_mod, "AscendKVBlockZeroer310", None)
    if zeroer_cls is None or getattr(zeroer_cls, "_qwen38_310p_patched", False):
        return

    _ACL_FORMAT_ND = 2
    _ACL_FORMAT_FRACTAL_NZ = 29
    _acl_memset_cache: list[Any] = [False, None]

    def _get_acl_memset():
        if _acl_memset_cache[0]:
            return _acl_memset_cache[1]
        _acl_memset_cache[0] = True
        if not _env_flag("QWEN38_KV_MEMSET_ASYNC", "1"):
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

    def _init_meta_27b(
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
            if not isinstance(spec, FullAttentionSpec):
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
                for kv in tensors:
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

    def _zero_block_ids_27b(self, block_ids: list[int]) -> None:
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

    zeroer_cls.init_meta = _init_meta_27b
    zeroer_cls.zero_block_ids = _zero_block_ids_27b
    zeroer_cls._qwen38_310p_patched = True


def install_prefix_cache_27b_310p_patches(*, eager: bool = False) -> dict[str, str]:
    """Install Qwen3.8-27B 310P3 prefix-caching hooks idempotently."""
    global _INSTALLED
    if not _is_enabled():
        return {"prefix_cache_27b_310p": "disabled"}
    if _INSTALLED and not eager:
        return {"prefix_cache_27b_310p": "already_installed"}

    targets = (
        ("vllm_ascend._310p.worker.v2.model_runner", _patch_310p_model_runner_prefix_cache),
        ("vllm_ascend._310p.worker.v2.model_state", _patch_310p_model_state_prefix_cache),
        ("vllm_ascend._310p.kv_block_zeroer", _patch_310p_kv_block_zeroer_module),
        ("vllm_ascend._310p.worker.v2.kv_block_zeroer", _patch_310p_kv_block_zeroer_module),
    )

    on_mod = None
    for mod_name in ("qwen38_v2.patches.register_qwen38_27b_310p", "register_qwen38_27b_310p"):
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
                logger.warning("[prefix_cache_27b_310p] Eager patch for %s failed: %s", mod_name, exc)

    _INSTALLED = True
    return {"prefix_cache_27b_310p": "ok"}


__all__ = ["install_prefix_cache_27b_310p_patches"]
