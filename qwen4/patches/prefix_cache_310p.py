# SPDX-License-Identifier: Apache-2.0
"""Ascend 310P3 Prefix Caching Fixes & Optimizations for Qwen4-35B-A3B (TP=4, MTP=3).

Standalone, toggleable patch module (``QWEN4_PREFIX_CACHE_310P=1``, default enabled)
that fixes upstream Ascend 310P MRv2 & Qwen4 hybrid prefix-caching bugs so
``--enable-prefix-caching`` works cleanly at 64K–128K context with MTP=3 and
zero decode TPS regression:

1. **Complete, Cyclic-Safe CoW Block Copy (``NPUModelRunner310V2._copy_kv_cache_blocks_310p``)**:
   - Upstream ``model_runner.py:731`` deduplicates ``_attn_kv_copy_params`` by
     ``k_cache.untyped_storage().data_ptr()`` without ``storage_offset()``.
     Because Qwen4's shared hybrid slab places all 11 QSA_MAIN layers inside
     one backing storage, upstream CoW silently copies ONLY slot 0 and skips
     the remaining 10 QSA_MAIN layers.
   - Upstream ``register_qwen4_310p.py:975`` only records 2-tuple ``(k, v)``
     caches in ``_attn_kv_copy_params``, completely skipping QSA_COMPRESSED
     (single-tensor ``MLAAttentionSpec``) during CoW.
   - Upstream ``model_runner.py:735-741`` copies blocks sequentially in-place
     without snapshotting sources, corrupting cyclic CoW swaps (``A->B, B->A``).
   - Fix: For Qwen4 hybrid layouts, collect every unique tensor view across
     ``self.kv_caches`` (QSA_MAIN K/V, QSA_COMPRESSED, QSA_RAW, GDN conv/SSM,
     and PLE conv) keyed by ``(device, data_ptr, shape, stride, elem_size)``,
     snapshot source blocks into contiguous clones before writing destinations,
     and preserve exact page-to-kernel block ratios.

2. **Hardened 310P Mamba Align-Mode State Transitions
   (``Ascend310PMambaHybridModelState``)**:
   - ``add_request``: use ``mamba_block_size`` (falling back to ``block_size``)
     instead of ``cache_config.block_size`` so ``_mamba_state_idx_cpu`` stays
     consistent whenever Mamba and attention block sizes differ.
   - ``_copy_mamba_state_from_cpu_plan``: enforce bounds checks and
     ``NULL_BLOCK_ID`` guards on ``src_block``, ``dst_block``, and
     ``actual_src_block`` (preventing reads/writes on retired null slots);
     normalize single-tensor ``kv_cache`` entries; skip no-op self-copies.
   - ``preprocess_state``: skip negative/padded ``req_idx`` entries and record
     an exact ``req_idx -> batch_idx`` map for ``postprocess_state``.
   - ``postprocess_state``: convert ``idx_mapping`` / ``num_sampled`` safely
     even if passed as NPU tensors, guard ``self._mamba_spec is None`` and
     ``aligned_computed <= 0`` (preventing ``dst_column = -1`` negative
     indexing), and use the exact ``req_idx -> batch_idx`` block-table row.
"""

from __future__ import annotations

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
    return _env_flag("QWEN4_PREFIX_CACHE_310P", "1")


def _debug_enabled() -> bool:
    return _env_flag("QWEN4_PREFIX_CACHE_DEBUG", "0")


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
    """Flatten ``self.kv_caches`` into unique tensor views preserving Qwen4 slab offsets."""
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


def _copy_qwen4_kv_cache_blocks_safe(
    kv_caches: Sequence[Any],
    num_blocks: int,
    kv_cache_block_copies: Sequence[Any],
) -> int:
    """Cyclic-safe, layout-exact CoW block copy for all Qwen4 hybrid caches."""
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
                "[prefix_cache_310p] Skipping out-of-range CoW copy src=%d dst=%d (num_blocks=%d)",
                src_id,
                dst_id,
                num_blocks,
            )
            continue
        pairs.append((src_id, dst_id))
    if not pairs:
        return 0

    tensors = _iter_unique_kv_cache_tensors(kv_caches)
    copied_tensors = 0
    for tensor in tensors:
        dim0 = int(tensor.shape[0])
        if dim0 == 0 or (dim0 % num_blocks) != 0:
            continue
        bpk = dim0 // num_blocks
        work = tensor.view(torch.int8) if tensor.dtype == torch.float8_e4m3fn else tensor
        # Snapshot every source slice before mutating any destination so cyclic
        # CoW schedules (e.g. A->B, B->A) and aliased views stay exact.
        snapshots: list[tuple[int, int, torch.Tensor]] = []
        for src_id, dst_id in pairs:
            src_start = src_id * bpk
            dst_start = dst_id * bpk
            snapshots.append((dst_start, dst_start + bpk, work[src_start : src_start + bpk].contiguous().clone()))
        for dst_start, dst_end, snap in snapshots:
            work[dst_start:dst_end].copy_(snap)
        copied_tensors += 1
    return copied_tensors


def _patch_310p_model_runner_prefix_cache(mr310_mod: types.ModuleType) -> None:
    runner_cls = getattr(mr310_mod, "NPUModelRunner310V2", None)
    if runner_cls is None:
        return
    orig_copy = getattr(runner_cls, "_copy_kv_cache_blocks_310p", None)
    if orig_copy is None or getattr(orig_copy, "_qwen4_prefix_cache_patched", False):
        return

    @functools.wraps(orig_copy)
    def _patched_copy_kv_cache_blocks_310p(self, kv_cache_block_copies: Sequence[Any]) -> None:
        if not kv_cache_block_copies:
            return
        kv_cfg = getattr(self, "kv_cache_config", None)
        kv_caches = getattr(self, "kv_caches", None)
        use_qwen4_copy = False
        if kv_cfg is not None and kv_caches:
            try:
                from vllm_ascend.models.qwen4_exp.cache_config import build_qwen4_kv_cache_layout

                use_qwen4_copy = (
                    build_qwen4_kv_cache_layout(kv_cfg.kv_cache_groups, kv_cfg.num_blocks) is not None
                )
            except Exception:
                use_qwen4_copy = False

        if not use_qwen4_copy:
            return orig_copy(self, kv_cache_block_copies)

        copied = _copy_qwen4_kv_cache_blocks_safe(kv_caches, int(kv_cfg.num_blocks), kv_cache_block_copies)
        if _debug_enabled():
            print(
                f"[prefix_cache_310p] CoW copied {len(kv_cache_block_copies)} block pair(s) "
                f"across {copied} Qwen4 cache tensors",
                flush=True,
            )

    _patched_copy_kv_cache_blocks_310p._qwen4_prefix_cache_patched = True  # type: ignore[attr-defined]
    runner_cls._copy_kv_cache_blocks_310p = _patched_copy_kv_cache_blocks_310p
    print(
        "[prefix_cache_310p] Patched NPUModelRunner310V2._copy_kv_cache_blocks_310p "
        "(complete cyclic-safe Qwen4 CoW across QSA_MAIN/COMPRESSED/GDN/PLE)",
        flush=True,
    )


def _patch_310p_model_state_prefix_cache(ms310_mod: types.ModuleType) -> None:
    import numpy as np
    import torch
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    state_cls = getattr(ms310_mod, "Ascend310PMambaHybridModelState", None)
    if state_cls is None or getattr(state_cls, "_qwen4_prefix_cache_patched", False):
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
                    f"[prefix_cache_310p] add_request req_idx={req_index} "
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
        """Guarded CPU-planned Mamba align state copy (NULL_BLOCK_ID & bounds safe)."""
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

        # Snapshot CPU block-table slices used by this step so postprocess_state
        # always reads the exact block IDs even if staging arrays are mutated.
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
                if _debug_enabled():
                    print(
                        f"[prefix_cache_310p] preprocess copy req={req_idx} batch={batch_idx} "
                        f"old_col={old_state_idx} -> new_col={new_state_idx} bias={token_bias} "
                        f"computed_after={computed_after}",
                        flush=True,
                    )
                self._copy_mamba_state_from_cpu_plan(
                    kv_cache_config,
                    self._current_mamba_block_tables_np,
                    batch_idx,
                    old_state_idx,
                    new_state_idx,
                    token_bias,
                )
                self._num_accepted_tokens_cpu[req_idx] = 1

    @functools.wraps(orig_postprocess)
    def _patched_postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | int,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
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
            if _debug_enabled():
                print(
                    f"[prefix_cache_310p] postprocess save req={req_idx} bt_row={bt_row} "
                    f"src_col={src_column} -> dst_col={dst_column} bias={token_bias} "
                    f"new_computed={new_computed} aligned={aligned_computed}",
                    flush=True,
                )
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
    state_cls._qwen4_prefix_cache_patched = True
    print(
        "[prefix_cache_310p] Patched Ascend310PMambaHybridModelState "
        "(mamba_block_size add_request + NULL/bounds-safe align state copy + safe postprocess_state)",
        flush=True,
    )


def install_prefix_cache_310p_patches(*, eager: bool = False) -> dict[str, str]:
    """Install Qwen4-35B-A3B 310P3 prefix-caching hooks idempotently."""
    global _INSTALLED
    if not _is_enabled():
        return {"prefix_cache_310p": "disabled"}
    if _INSTALLED and not eager:
        return {"prefix_cache_310p": "already_installed"}

    targets = (
        ("vllm_ascend._310p.worker.v2.model_runner", _patch_310p_model_runner_prefix_cache),
        ("vllm_ascend._310p.worker.v2.model_state", _patch_310p_model_state_prefix_cache),
    )

    try:
        from qwen4.patches.register_qwen4_310p import _on_module_imported
    except ImportError:
        try:
            from register_qwen4_310p import _on_module_imported  # type: ignore[no-redef]
        except ImportError:
            _on_module_imported = None  # type: ignore[assignment]

    for mod_name, patch_fn in targets:
        mod = sys.modules.get(mod_name)
        if mod is not None:
            patch_fn(mod)
        elif _on_module_imported is not None:
            _on_module_imported(mod_name, patch_fn)
        elif eager:
            try:
                patch_fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("[prefix_cache_310p] Eager patch for %s failed: %s", mod_name, exc)

    _INSTALLED = True
    return {"prefix_cache_310p": "ok"}


__all__ = [
    "install_prefix_cache_310p_patches",
]
