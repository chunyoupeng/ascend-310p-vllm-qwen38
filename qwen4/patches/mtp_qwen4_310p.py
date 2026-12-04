"""Ascend 310P3 MTP (Multi-Token Prediction) patches for Qwen4-35B-A3B.

Loaded lazily via ``sys.meta_path`` (zero premature ``torch`` / ``torch_npu``
import before ``multiprocessing.spawn``) when ``QWEN4_MTP_310P_PATCH=1``.

Fixes 310P MRv2 MTP gaps for Qwen4Exp's QSA draft layer (``mtp.layers.0``):
1. ``AscendTargetDependentARSpeculator.build_fia_params``: return ``[]`` for
   ``attn_architecture == "QSA"`` (QSA metadata uses singular ``block_table``
   and has no FIA graph-update tasks on 310P3).
2. ``AutoRegressiveAclGraphManager310``:
   - Refresh all QSA/Indexer capture-stable metadata tensors (``block_table``,
     ``seq_lens``, ``slot_mapping``, ``logical_positions``, ``visible_blocks``,
     ``query_start_loc``, ``token_to_req``, ``k_work_metadata``,
     ``common_slot_mapping``) before per-step draft-decode replay.
   - Persist BOTH ``draft_tokens`` and ``hidden_states`` from the captured
     single-step draft-decode graph into capture-stable scratch buffers so
     ``K >= 2`` (``step = 1, 2, ...``) can feed step ``s`` outputs into step
     ``s + 1`` cleanly!
3. ``AscendMTPSpeculator310._multi_step_decode`` + ``update_draft_inputs_cpu``:
   - Advance ``draft_tokens[:, step]``, ``input_ids``, ``positions``,
     ``seq_lens``, ``sample_src_positions``, and ``hidden_states`` between
     captured per-step decode replays for ``K > 1``.
   - Avoid 310P3's 32-byte contiguous sub-slice ``.copy_()`` DMA overwrite bug
     on narrow ``[num_reqs]`` slices via elementwise ``index_copy_``/``scatter_``.
"""

from __future__ import annotations

import functools
import importlib
import importlib.abc
import logging
import os
import sys
import types
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

_INSTALLED = False
_HOOK_FINDER: "_MtpPostImportFinder | None" = None


class _MtpPostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any, fullname: str, finder: "_MtpPostImportFinder") -> None:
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


class _MtpPostImportFinder(importlib.abc.MetaPathFinder):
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
                    spec.loader = _MtpPostImportLoader(spec.loader, fullname, self)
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
        _HOOK_FINDER = _MtpPostImportFinder()
        sys.meta_path.insert(0, _HOOK_FINDER)
    _HOOK_FINDER.register(fullname, cb)


_ARANGE_CACHE: dict[tuple[Any, int], Any] = {}
_COL_IDX_CACHE: dict[tuple[Any, int, int], tuple[Any, Any]] = {}
_QSL_FULL_CACHE: dict[tuple[Any, Any, int, int], Any] = {}


def _cached_arange(device: Any, n: int) -> Any:
    import torch

    key = (device, n)
    t = _ARANGE_CACHE.get(key)
    if t is None:
        t = torch.arange(n, dtype=torch.long, device=device)
        if not (device.type == "npu" and torch.npu.is_current_stream_capturing()):
            _ARANGE_CACHE[key] = t
    return t


def _safe_copy_1d_npu(dst: Any, src: Any, n: int) -> None:
    """Copy ``src[:n]`` into ``dst[:n]`` without triggering 310P3 32B DMA spill."""
    if n <= 0:
        return
    src_slice = src[:n]
    if src_slice.dtype != dst.dtype:
        src_slice = src_slice.to(dtype=dst.dtype)
    elem_bytes = dst.element_size()
    if (n * elem_bytes) % 32 == 0 or n == dst.shape[0]:
        dst[:n].copy_(src_slice)
        return
    dst.index_copy_(0, _cached_arange(dst.device, n), src_slice)


def _safe_copy_col_2d_npu(dst_2d: Any, col: int, src_1d: Any, n: int) -> None:
    """Write ``src_1d[:n]`` into ``dst_2d[:n, col]`` safely on 310P3."""
    import torch

    if n <= 0:
        return
    src_slice = src_1d[:n]
    if src_slice.dtype != dst_2d.dtype:
        src_slice = src_slice.to(dtype=dst_2d.dtype)
    key = (dst_2d.device, n, int(col))
    pair = _COL_IDX_CACHE.get(key)
    if pair is None:
        row_idx = _cached_arange(dst_2d.device, n)
        col_idx = torch.full((n,), int(col), dtype=torch.long, device=dst_2d.device)
        pair = (row_idx, col_idx)
        if not (dst_2d.device.type == "npu" and torch.npu.is_current_stream_capturing()):
            _COL_IDX_CACHE[key] = pair
    dst_2d.index_put_(pair, src_slice)


# ---------------------------------------------------------------------------
# 1. Patch AscendTargetDependentARSpeculator.build_fia_params for QSA
# ---------------------------------------------------------------------------


def _patch_target_dependent_ar_speculator(mod: types.ModuleType) -> None:
    cls = getattr(mod, "AscendTargetDependentARSpeculator", None)
    if cls is None or cls.__dict__.get("_qwen4_mtp_310p_patched", False):
        return

    orig_build_fia = cls.build_fia_params

    @functools.wraps(orig_build_fia)
    def _build_fia_params_qsa_safe(
        self,
        num_reqs_padded: int,
        draft_attn_metadata: dict[str, Any],
        is_draft_model_prefill: bool,
        *,
        num_tokens: int | None = None,
    ) -> list[dict[str, Any]]:
        if getattr(self, "attn_architecture", None) == "QSA" or not draft_attn_metadata:
            return []
        first_meta = next(iter(draft_attn_metadata.values()), None)
        if first_meta is None or not hasattr(first_meta, "block_tables"):
            return []
        return orig_build_fia(
            self,
            num_reqs_padded,
            draft_attn_metadata,
            is_draft_model_prefill,
            num_tokens=num_tokens,
        )

    cls.build_fia_params = _build_fia_params_qsa_safe
    cls._qwen4_mtp_310p_patched = True
    logger.info("Patched AscendTargetDependentARSpeculator.build_fia_params for Qwen4 QSA MTP on 310P.")


# ---------------------------------------------------------------------------
# 2. Patch _310p/worker/v2/spec_utils.py for 32B-safe draft buffer updates
# ---------------------------------------------------------------------------


def _patch_310p_spec_utils(mod: types.ModuleType) -> None:
    orig_update = getattr(mod, "update_draft_inputs_cpu", None)
    if orig_update is None or getattr(orig_update, "_qwen4_mtp_310p_patched", False):
        return

    @functools.wraps(orig_update)
    def _update_draft_inputs_310p_safe(
        draft_tokens,
        current_draft_step,
        hidden_states,
        output_draft_tokens,
        next_input_hidden_states,
        input_buffers,
        sample_src_positions,
        num_reqs: int,
        max_model_len: int,
        num_speculative_steps: int,
        advance_draft_positions: bool = True,
    ) -> None:
        del current_draft_step
        step = int(getattr(mod, "_DRAFT_STEP_HOST", 0))
        tokens = draft_tokens[:num_reqs]
        _safe_copy_col_2d_npu(output_draft_tokens, step, tokens, num_reqs)
        if step >= num_speculative_steps - 1:
            return
        sample_src_positions[:num_reqs].add_(1)
        _safe_copy_1d_npu(input_buffers.input_ids, tokens, num_reqs)
        if num_reqs > 0:
            # hidden_states row width on Qwen4 is 8192*2 = 16384B (32B-aligned).
            next_input_hidden_states[:num_reqs].copy_(hidden_states[:num_reqs])
        if advance_draft_positions:
            pos = input_buffers.positions[:num_reqs]
            pos.add_(1)
            pos.clamp_max_(max_model_len - 1)
            seq = input_buffers.seq_lens[:num_reqs]
            seq.add_(1)
            seq.clamp_max_(max_model_len)

    _update_draft_inputs_310p_safe._qwen4_mtp_310p_patched = True  # type: ignore[attr-defined]
    mod.update_draft_inputs_cpu = _update_draft_inputs_310p_safe
    logger.info("Patched 310P update_draft_inputs_cpu for 32B-safe draft token writes.")


# ---------------------------------------------------------------------------
# 3. Patch AutoRegressiveAclGraphManager310 for QSA metadata & K > 1 scratch
# ---------------------------------------------------------------------------

_QSA_METADATA_TENSOR_FIELDS = (
    "seq_lens",
    "block_table",
    "block_tables",
    "slot_mapping",
    "common_slot_mapping",
    "logical_positions",
    "visible_blocks",
    "query_start_loc",
    "token_to_req",
    "k_work_metadata",
)


_QSA_METADATA_TAIL_FILL: dict[str, int] = {
    "slot_mapping": -1,
    "common_slot_mapping": -1,
    "logical_positions": -1,
    "seq_lens": 0,
    "block_table": 0,
    "block_tables": 0,
    "visible_blocks": 0,
    "token_to_req": 0,
    "k_work_metadata": 0,
}


def _neutralize_tail_1d_npu(dst: Any, n: int, fill_val: int) -> None:
    """Zero/neutralize stale padded rows ``dst[n:]`` safely on 310P3."""
    total = int(dst.shape[0])
    if n >= total:
        return
    rem = total - n
    elem_bytes = dst.element_size()
    if (n * elem_bytes) % 32 == 0 and (rem * elem_bytes) % 32 == 0:
        dst[n:].fill_(fill_val)
        return
    import torch

    idx = torch.arange(n, total, dtype=torch.long, device=dst.device)
    vals = torch.full((rem,), fill_val, dtype=dst.dtype, device=dst.device)
    dst.index_copy_(0, idx, vals)


def _sync_captured_metadata_tensors(captured: Any, runtime: Any) -> None:
    import torch

    for attr in _QSA_METADATA_TENSOR_FIELDS:
        cap_t = getattr(captured, attr, None)
        run_t = getattr(runtime, attr, None)
        if not isinstance(cap_t, torch.Tensor) or not isinstance(run_t, torch.Tensor):
            continue
        if cap_t.data_ptr() == run_t.data_ptr():
            continue
        if cap_t.shape == run_t.shape:
            cap_t.copy_(run_t, non_blocking=True)
        elif cap_t.ndim == 1 and run_t.ndim == 1 and run_t.shape[0] <= cap_t.shape[0]:
            r = int(run_t.shape[0])
            _safe_copy_1d_npu(cap_t, run_t, r)
            if r < int(cap_t.shape[0]):
                if attr == "query_start_loc" and r > 0:
                    # Pad trailing query_start_loc entries with final end offset
                    tail = cap_t.shape[0] - r
                    idx = torch.arange(r, int(cap_t.shape[0]), dtype=torch.long, device=cap_t.device)
                    cap_t.index_copy_(0, idx, run_t[r - 1 : r].to(dtype=cap_t.dtype).expand(tail))
                elif attr in _QSA_METADATA_TAIL_FILL:
                    _neutralize_tail_1d_npu(cap_t, r, _QSA_METADATA_TAIL_FILL[attr])
        elif (
            cap_t.ndim == 2
            and run_t.ndim == 2
            and run_t.shape[0] <= cap_t.shape[0]
            and run_t.shape[1] == cap_t.shape[1]
        ):
            r = int(run_t.shape[0])
            if r <= 0:
                continue
            src_2d = run_t if run_t.dtype == cap_t.dtype else run_t.to(dtype=cap_t.dtype)
            if (r * cap_t.shape[1] * cap_t.element_size()) % 32 == 0 or r == cap_t.shape[0]:
                cap_t[:r].copy_(src_2d, non_blocking=True)
            else:
                cap_t.index_copy_(0, _cached_arange(cap_t.device, r), src_2d)
            if r < int(cap_t.shape[0]) and attr in _QSA_METADATA_TAIL_FILL:
                fill_val = _QSA_METADATA_TAIL_FILL[attr]
                if ((int(cap_t.shape[0]) - r) * cap_t.shape[1] * cap_t.element_size()) % 32 == 0 and (
                    r * cap_t.shape[1] * cap_t.element_size()
                ) % 32 == 0:
                    cap_t[r:].fill_(fill_val)
                else:
                    idx = torch.arange(r, int(cap_t.shape[0]), dtype=torch.long, device=cap_t.device)
                    zeros = torch.full((int(cap_t.shape[0]) - r, cap_t.shape[1]), fill_val, dtype=cap_t.dtype, device=cap_t.device)
                    cap_t.index_copy_(0, idx, zeros)


def _patch_310p_spec_aclgraph(mod: types.ModuleType) -> None:
    cls = getattr(mod, "AutoRegressiveAclGraphManager310", None)
    if cls is None or cls.__dict__.get("_qwen4_mtp_310p_patched", False):
        return

    import torch
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
    from vllm.v1.worker.gpu.cudagraph_utils import (
        BatchExecutionDescriptor,
        CudaGraphManager,
        prepare_inputs_to_capture,
    )
    from vllm_ascend._310p.worker.v2.spec_utils import set_draft_step_host
    from vllm_ascend.worker.v2.aclgraph_utils import model_capture_wrapper
    from vllm_ascend.worker.v2.utils import communicator_switch

    def _capture_decode_per_step_qwen4(
        self,
        model_state,
        input_buffers,
        block_tables,
        attn_groups,
        kv_cache_config,
        progress_bar_desc: str,
    ) -> None:
        logger.info(
            "Capturing 310P Qwen4 draft-decode FULL as per-step graphs "
            "(capture-stable scratch buffers for K>=2 + QSA metadata refresh)."
        )
        self._decode_capture_attn_metadata = {}
        self._decode_capture_slot_mappings = {}

        # Allocate capture-stable scratch buffers for single-step outputs so
        # K=2,3,... can safely feed step s outputs into step s+1.
        spec = self.speculator
        if not hasattr(spec, "_step_draft_tokens_310p"):
            spec._step_draft_tokens_310p = torch.zeros(
                spec.max_num_reqs,
                dtype=spec.draft_tokens.dtype,
                device=spec.device,
            )
        if not hasattr(spec, "_step_hidden_states_310p"):
            spec._step_hidden_states_310p = torch.zeros_like(spec.hidden_states[: spec.max_num_reqs])

        with communicator_switch(), model_capture_wrapper(spec, False):

            def create_forward_fn(desc: BatchExecutionDescriptor, warmup: bool):
                num_tokens = desc.num_tokens
                num_reqs = desc.num_reqs or min(num_tokens, self.max_num_reqs)
                num_tokens_across_dp = (
                    torch.full((self.dp_size,), num_tokens, dtype=torch.int32, device="cpu")
                    if self.dp_size > 1
                    else None
                )
                prepare_inputs_to_capture(
                    num_reqs,
                    num_tokens,
                    model_state,
                    input_buffers,
                    block_tables,
                    attn_groups,
                    kv_cache_config,
                    full_cudagraph=(desc.cg_mode == CUDAGraphMode.FULL),
                )
                seq_ub = input_buffers.seq_lens_cpu[:num_reqs]
                slot_tensor = spec.block_tables.get_dummy_slot_mappings(num_tokens)
                slot_by_layer = build_slot_mappings_by_layer(slot_tensor, spec.kv_cache_config)
                attn_metadata = spec._build_draft_attn_metadata(
                    num_reqs=num_reqs,
                    num_reqs_padded=num_reqs,
                    num_tokens_padded=num_tokens,
                    seq_lens_cpu_upper_bound=seq_ub,
                    step=1,
                    cg_mode=desc.cg_mode,
                )
                device = spec.device
                if attn_metadata is not None:
                    for meta in attn_metadata.values():
                        if meta is None:
                            continue
                        seq_lens = getattr(meta, "seq_lens", None)
                        if seq_lens is not None and seq_lens.device != device:
                            meta.seq_lens = seq_lens.to(device=device, non_blocking=False)
                if not warmup:
                    self._decode_capture_attn_metadata[desc] = attn_metadata
                    self._decode_capture_slot_mappings[desc] = slot_by_layer
                torch.npu.current_stream().synchronize()
                spec.current_draft_step.fill_(1)
                set_draft_step_host(1)

                def run(cg_mode: CUDAGraphMode) -> None:
                    del cg_mode
                    spec._prepare_eplb_forward(num_reqs)
                    last_hidden_states, next_hidden_states = spec._run_model(
                        num_tokens,
                        attn_metadata,
                        slot_by_layer,
                        num_tokens_across_dp,
                        CUDAGraphMode.NONE,
                    )
                    last_hidden_states = last_hidden_states[:num_reqs]
                    sample_src_positions = spec.sample_src_positions[:num_reqs]
                    idx_mapping = spec.idx_mapping[:num_reqs]
                    draft_tokens = spec.sample_draft(
                        last_hidden_states,
                        sample_src_positions,
                        idx_mapping,
                        spec.temperature,
                        spec.seeds,
                        spec.current_draft_step,
                        spec.draft_logits,
                    )
                    _safe_copy_1d_npu(spec._step_draft_tokens_310p, draft_tokens, num_reqs)
                    spec._step_hidden_states_310p[:num_reqs].copy_(next_hidden_states[:num_reqs])

                return run

            CudaGraphManager.capture(self, create_forward_fn, progress_bar_desc=progress_bar_desc)

    def _run_fullgraph_qwen4(self, desc: BatchExecutionDescriptor):
        from vllm.logger import logger as vllm_logger

        vllm_logger.info_once(
            "ACL graph replay is active for the 310P Qwen4 draft model (%s, logged once).",
            "prefill" if self.is_draft_model_prefill else "per-step decode",
        )
        ms = self.speculator.model_state
        runtime_seq_lens = self.speculator.input_buffers.seq_lens
        refresh = getattr(ms, "_refresh_capture_seq_lens", None)
        if callable(refresh):
            refresh(runtime_seq_lens)

        if self.is_draft_model_prefill:
            return super(cls, self).run_fullgraph(desc)

        pending_attn = getattr(self.speculator, "_pending_draft_attn_metadata", None)
        if pending_attn is not None:
            capture_attn = self._decode_capture_attn_metadata.get(desc)
            if capture_attn is not None:
                for layer_name, captured in capture_attn.items():
                    runtime = pending_attn.get(layer_name)
                    if captured is None or runtime is None:
                        continue
                    _sync_captured_metadata_tensors(captured, runtime)
            ms.attn_metadata = pending_attn

        pending_slots = getattr(self.speculator, "_pending_draft_slot_mappings", None)
        if pending_slots is not None:
            capture_slots = getattr(self, "_decode_capture_slot_mappings", {}).get(desc)
            if capture_slots is not None:
                for layer_name, cap_slot in capture_slots.items():
                    run_slot = pending_slots.get(layer_name)
                    if (
                        isinstance(cap_slot, torch.Tensor)
                        and isinstance(run_slot, torch.Tensor)
                        and cap_slot.data_ptr() != run_slot.data_ptr()
                    ):
                        if cap_slot.shape == run_slot.shape:
                            cap_slot.copy_(run_slot, non_blocking=True)
                        elif cap_slot.ndim == 1 and run_slot.ndim == 1 and run_slot.shape[0] <= cap_slot.shape[0]:
                            n_slot = int(run_slot.shape[0])
                            _safe_copy_1d_npu(cap_slot, run_slot, n_slot)
                            if n_slot < int(cap_slot.shape[0]):
                                _neutralize_tail_1d_npu(cap_slot, n_slot, -1)

        return CudaGraphManager.run_fullgraph(self, desc)

    cls._capture_decode_per_step = _capture_decode_per_step_qwen4
    cls.run_fullgraph = _run_fullgraph_qwen4
    cls._qwen4_mtp_310p_patched = True
    logger.info("Patched AutoRegressiveAclGraphManager310 for Qwen4 QSA metadata & multi-step K>1 scratch.")


# ---------------------------------------------------------------------------
# 4. Patch AscendMTPSpeculator310._multi_step_decode for K > 1 FULL replay
# ---------------------------------------------------------------------------


def _patch_310p_mtp_speculator(mod: types.ModuleType) -> None:
    cls = getattr(mod, "AscendMTPSpeculator310", None)
    if cls is None or cls.__dict__.get("_qwen4_mtp_310p_patched", False):
        return

    import copy
    from vllm.config import replace
    from vllm.config.compilation import CUDAGraphMode
    from vllm_ascend._310p.worker.v2 import spec_utils as spec_utils_310p
    from vllm_ascend.worker.v2.spec_decode.mtp import get_mtp_draft_parallel_config

    def _create_draft_vllm_config_qwen4(self):
        draft_model_config = self.speculative_config.draft_model_config
        model_config_for_vllm = draft_model_config
        if not isinstance(getattr(draft_model_config, "hf_overrides", None), dict):
            model_config_for_vllm = copy.copy(draft_model_config)
            model_config_for_vllm.hf_overrides = {}

        parallel_config = get_mtp_draft_parallel_config(self.vllm_config)
        # MTP draft model (Qwen4ExpMTP) has no PLE/Engram layers; clear
        # engram_config so VllmConfig validation does not reject draft_vllm_config.
        replace_kwargs: dict[str, Any] = {
            "model_config": model_config_for_vllm,
            "parallel_config": parallel_config,
            "quant_config": self.vllm_config.quant_config,
        }
        if hasattr(self.vllm_config, "engram_config"):
            replace_kwargs["engram_config"] = None
        draft_vllm_config = replace(self.vllm_config, **replace_kwargs)

        target_path = os.path.realpath(self.vllm_config.model_config.model)
        draft_path = os.path.realpath(draft_model_config.model)
        if target_path == draft_path and self.vllm_config.quant_config is not None:
            draft_vllm_config = replace(
                draft_vllm_config,
                quant_config=self.vllm_config.quant_config,
            )
        return draft_vllm_config

    cls._create_draft_vllm_config = _create_draft_vllm_config_qwen4

    def _prepare_decode_inputs_qwen4(
        self,
        input_batch,
        num_rejected,
        num_reqs: int,
        skip_attn: bool,
        batch_desc,
    ) -> None:
        """Pure on-device Triton-free replacement for `_prepare_decode_inputs_kernel`."""
        del skip_attn, batch_desc
        import torch

        device = self.input_buffers.input_ids.device
        if num_reqs > 0:
            draft0 = self.draft_tokens[:num_reqs, 0].to(dtype=self.input_buffers.input_ids.dtype)
            _safe_copy_1d_npu(self.input_buffers.input_ids, draft0, num_reqs)
            self.sample_src_positions[:num_reqs].add_(1)
            if self.advance_draft_positions:
                pos = self.input_buffers.positions[:num_reqs]
                pos.add_(1)
                pos.clamp_max_(self.max_model_len - 1)

        seq_len_buf = self.input_buffers.seq_lens
        seq_len_buf.zero_()
        if num_reqs > 0:
            new_seq = (
                input_batch.seq_lens[:num_reqs].to(dtype=seq_len_buf.dtype)
                - num_rejected[:num_reqs].to(dtype=seq_len_buf.dtype)
            )
            if self.advance_draft_positions:
                new_seq = new_seq + 1
            new_seq = new_seq.clamp_(min=0, max=self.max_model_len)
            _safe_copy_1d_npu(seq_len_buf, new_seq, num_reqs)

        qsl_buf = self.input_buffers.query_start_loc
        qsl_key = (device, qsl_buf.dtype, int(qsl_buf.shape[0]), num_reqs)
        qsl_full = _QSL_FULL_CACHE.get(qsl_key)
        if qsl_full is None:
            qsl_full = torch.arange(qsl_buf.shape[0], dtype=qsl_buf.dtype, device=device).clamp_max_(num_reqs)
            if not (device.type == "npu" and torch.npu.is_current_stream_capturing()):
                _QSL_FULL_CACHE[qsl_key] = qsl_full
        qsl_buf.copy_(qsl_full)

    cls._prepare_decode_inputs = _prepare_decode_inputs_qwen4

    def _multi_step_decode_qwen4(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc,
        num_tokens_across_dp,
        seq_lens_cpu_upper_bound=None,
        num_speculative_steps: int | None = None,
    ) -> None:
        import numpy as np
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer

        assert seq_lens_cpu_upper_bound is not None
        assert num_speculative_steps is not None
        positions = self.input_buffers.positions[:num_reqs]
        idx_mapping = self.idx_mapping[:num_reqs]
        seq_ub = seq_lens_cpu_upper_bound
        rejected = getattr(self, "_last_num_rejected_cpu", None)
        if rejected is not None and rejected.numel() >= num_reqs:
            seq_ub = seq_lens_cpu_upper_bound.clone()
            seq_ub[:num_reqs] = seq_ub[:num_reqs] - rejected[:num_reqs].to(seq_ub.dtype)

        # Avoid D2H syncs in the MTP draft decode loop:
        # - query_start_loc is [0..num_reqs]
        # - idx_mapping_np is already on host via input_batch
        # - positions_np for KV-cache slot_mapping equals post-rejection seq_ub
        #   (or seq_ub - 1 when advance_draft_positions=False) without blocking on
        #   NPU stream via _as_numpy_host(positions)!
        qsl_np = np.arange(num_reqs + 1, dtype=np.int32)
        idx_mapping_np = None
        if getattr(self, "input_batch", None) is not None:
            ib_idx = getattr(self.input_batch, "idx_mapping_np", None)
            if ib_idx is not None and len(ib_idx) >= num_reqs:
                idx_mapping_np = np.asarray(ib_idx[:num_reqs], dtype=np.int32)
        if idx_mapping_np is None:
            idx_mapping_np = self._as_numpy_host(idx_mapping)

        positions_np = None
        zero_sync_pos = (
            os.getenv("QWEN4_MTP_ZERO_SYNC_POS", "1") == "1"
            and rejected is not None
            and rejected.numel() >= num_reqs
        )
        if zero_sync_pos:
            seq_np = seq_ub[:num_reqs].detach().numpy().astype(np.int32, copy=True)
            if self.advance_draft_positions:
                positions_np = np.clip(seq_np, 0, self.max_model_len - 1)
            else:
                positions_np = np.clip(seq_np - 1, 0, self.max_model_len - 1)

        # Reusable pinned CPU + device staging buffers for async non_blocking=True
        # meta.seq_lens transfer (eliminates synchronous H2D stall per draft step).
        pinned_seq_buf = getattr(self, "_mtp_pinned_seq_lens_310p", None)
        dev_seq_buf = getattr(self, "_mtp_dev_seq_lens_310p", None)

        use_full = batch_desc.cg_mode == CUDAGraphMode.FULL
        attn_metadata = None
        slot_mappings_by_layer = None
        for step in range(1, num_speculative_steps):
            if not skip_attn and (self.advance_draft_positions or step == 1):
                if positions_np is None:
                    positions_np = self._as_numpy_host(positions).astype(np.int32, copy=True)
                elif step > 1 and self.advance_draft_positions:
                    positions_np = np.minimum(positions_np + 1, self.max_model_len - 1)
                slot_mappings = self.block_tables.compute_slot_mappings(
                    idx_mapping_np,  # type: ignore[arg-type]
                    qsl_np,  # type: ignore[arg-type]
                    positions_np,  # type: ignore[arg-type]
                    num_tokens_padded=batch_desc.num_tokens,
                )
                slot_mappings_by_layer = build_slot_mappings_by_layer(
                    slot_mappings, self.kv_cache_config
                )
                attn_metadata = self._build_draft_attn_metadata(
                    num_reqs=num_reqs,
                    num_reqs_padded=batch_desc.num_reqs or num_reqs,
                    num_tokens_padded=batch_desc.num_tokens,
                    seq_lens_cpu_upper_bound=seq_ub,
                    step=step,
                    cg_mode=batch_desc.cg_mode,
                )
                if attn_metadata is not None:
                    import torch

                    for meta in attn_metadata.values():
                        if meta is None:
                            continue
                        seq_lens = getattr(meta, "seq_lens", None)
                        if seq_lens is not None and seq_lens.device != self.device:
                            n_sl = int(seq_lens.numel())
                            n_slots = max(int(num_speculative_steps), 4)
                            alloc_n = ((max(n_sl, int(self.max_num_reqs)) + 7) // 8) * 8
                            if (
                                pinned_seq_buf is None
                                or pinned_seq_buf.shape[0] < n_slots
                                or pinned_seq_buf.shape[1] < alloc_n
                                or pinned_seq_buf.dtype != seq_lens.dtype
                            ):
                                pinned_seq_buf = torch.zeros(
                                    (n_slots, alloc_n), dtype=seq_lens.dtype, device="cpu", pin_memory=True
                                )
                                dev_seq_buf = torch.zeros(
                                    (n_slots, alloc_n), dtype=seq_lens.dtype, device=self.device
                                )
                                self._mtp_pinned_seq_lens_310p = pinned_seq_buf
                                self._mtp_dev_seq_lens_310p = dev_seq_buf
                            slot_idx = step % pinned_seq_buf.shape[0]
                            pinned_row = pinned_seq_buf[slot_idx]
                            dev_row = dev_seq_buf[slot_idx]
                            pinned_row[:n_sl].copy_(seq_lens.reshape(-1))
                            copy_n = ((n_sl + 7) // 8) * 8
                            dev_row[:copy_n].copy_(pinned_row[:copy_n], non_blocking=True)
                            meta.seq_lens = dev_row[:n_sl].view(seq_lens.shape)

            self._set_draft_step(step)
            if use_full:
                assert self.decode_cudagraph_manager is not None
                self._pending_draft_attn_metadata = attn_metadata
                self._pending_draft_slot_mappings = slot_mappings_by_layer
                self.decode_cudagraph_manager.run_fullgraph(batch_desc)
                # Commit step outputs from capture-stable scratch buffers and
                # advance input_ids/positions/seq_lens/hidden_states for step+1.
                spec_utils_310p.update_draft_inputs_cpu(
                    self._step_draft_tokens_310p,
                    self.current_draft_step,
                    self._step_hidden_states_310p,
                    self.draft_tokens,
                    self.hidden_states,
                    self.input_buffers,
                    self.sample_src_positions,
                    num_reqs,
                    self.max_model_len,
                    num_speculative_steps,
                    advance_draft_positions=self.advance_draft_positions,
                )
                if attn_metadata is not None and not self.advance_draft_positions:
                    self._update_decode_attn_metadata(attn_metadata, 1, num_reqs)
            else:
                self._generate_draft(
                    num_reqs,
                    batch_desc.num_tokens,
                    attn_metadata,
                    slot_mappings_by_layer,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=CUDAGraphMode.NONE,
                    num_speculative_steps=num_speculative_steps,
                )

    cls._multi_step_decode = _multi_step_decode_qwen4
    cls._qwen4_mtp_310p_patched = True
    logger.info("Patched AscendMTPSpeculator310._multi_step_decode for Qwen4 K>=2 FULL replay.")


# ---------------------------------------------------------------------------
# 5. Patch Ascend310PBlockTables for UniformTypeKVCacheSpecs MambaSpec MTP
# ---------------------------------------------------------------------------


def _patch_310p_block_table(mod: types.ModuleType) -> None:
    cls = getattr(mod, "Ascend310PBlockTables", None)
    if cls is None or cls.__dict__.get("_qwen4_mtp_310p_patched", False):
        return

    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def _patched_bt_init(self, block_sizes, max_num_reqs, max_num_batched_tokens, max_num_blocks_per_group, *args, **kwargs):
        extra = max(int(os.getenv("QWEN4_MTP_EXTRA_MAMBA_BLOCKS", "8")), 4)
        adjusted = list(max_num_blocks_per_group)
        for g, (bs, mnb) in enumerate(zip(block_sizes, adjusted)):
            # NPUModelRunner310V2 checks isinstance(spec, MambaSpec) without
            # unwrapping UniformTypeKVCacheSpecs, leaving Mamba MTP groups at 1.
            if bs >= 1024 and mnb < 1 + extra:
                adjusted[g] = 1 + extra
        return orig_init(self, block_sizes, max_num_reqs, max_num_batched_tokens, adjusted, *args, **kwargs)

    cls.__init__ = _patched_bt_init
    cls._qwen4_mtp_310p_patched = True
    logger.info("Patched Ascend310PBlockTables for UniformTypeKVCacheSpecs Mamba MTP slots.")


# ---------------------------------------------------------------------------
# 6. Patch PleShortConvAttentionMetadataBuilder.build (no DT_INT64 index_fill_)
# ---------------------------------------------------------------------------


def _patch_ple_short_conv_310p(mod: types.ModuleType) -> None:
    cls = getattr(mod, "PleShortConvAttentionMetadataBuilder", None)
    if cls is None or cls.__dict__.get("_qwen4_mtp_310p_patched", False):
        return

    import torch
    from vllm.v1.attention.backends.short_conv_attn import (
        NULL_BLOCK_ID,
        PleShortConvAttentionMetadata,
        async_tensor_h2d,
        mamba_get_block_table_tensor,
    )

    orig_build = cls.build

    @functools.wraps(orig_build)
    def _build_ple_short_conv_310p(
        self,
        common_prefix_len: int,
        common_attn_metadata,
        fast_build: bool = False,
        *,
        num_accepted_tokens=None,
        num_decode_draft_tokens_cpu=None,
        **kwargs: Any,
    ):
        m = common_attn_metadata
        spec_sequence_masks_cpu = None
        if self.use_spec_decode and num_decode_draft_tokens_cpu is not None:
            candidate_mask = num_decode_draft_tokens_cpu[: m.num_reqs] >= 0
            if bool(candidate_mask.any().item()):
                spec_sequence_masks_cpu = candidate_mask

        if spec_sequence_masks_cpu is None:
            return self._build_non_spec_metadata(
                common_prefix_len,
                common_attn_metadata,
                fast_build,
                num_decode_draft_tokens_cpu,
                **kwargs,
            )

        query_start_loc = m.query_start_loc
        query_start_loc_cpu = m.query_start_loc_cpu
        query_lens_cpu = torch.diff(query_start_loc_cpu)
        non_spec_mask_cpu = ~spec_sequence_masks_cpu
        decode_mask_cpu = non_spec_mask_cpu & (query_lens_cpu == 1)
        prefill_mask_cpu = non_spec_mask_cpu & (query_lens_cpu > 1)
        num_decodes = int(decode_mask_cpu.sum().item())
        num_prefills = int(prefill_mask_cpu.sum().item())

        # Pure spec-decode batch has no index_fill_ calls; defer to upstream.
        if num_decodes == 0 and num_prefills == 0:
            return orig_build(
                self,
                common_prefix_len,
                common_attn_metadata,
                fast_build,
                num_accepted_tokens=num_accepted_tokens,
                num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
                **kwargs,
            )

        # Mixed batch (spec + decode/prefill): avoid NPU DT_INT64 index_fill_
        # (unsupported on Ascend 310P3 aclnnInplaceIndexFill) by building
        # req_group on CPU and transferring once via async_tensor_h2d.
        block_table_tensor = mamba_get_block_table_tensor(
            m.block_table_tensor,
            m.seq_lens,
            self.kv_cache_spec,
            self.vllm_config.cache_config.mamba_cache_mode,
        )
        if query_start_loc.device.type == "cpu":
            spec_sequence_masks = spec_sequence_masks_cpu
        else:
            spec_sequence_masks = async_tensor_h2d(
                spec_sequence_masks_cpu, device=query_start_loc.device
            )

        num_spec_decodes = int(spec_sequence_masks_cpu.sum().item())
        num_decode_tokens = num_decodes
        num_prefill_tokens = int(query_lens_cpu[prefill_mask_cpu].sum().item())
        num_spec_decode_tokens = int(query_lens_cpu[spec_sequence_masks_cpu].sum().item())
        max_prefill_query_len = (
            int(query_lens_cpu[prefill_mask_cpu].max().item()) if num_prefills > 0 else 0
        )

        assert num_accepted_tokens is not None
        query_lens = torch.diff(query_start_loc)
        spec_req_idx_cpu = spec_sequence_masks_cpu.nonzero(as_tuple=True)[0]
        decode_req_idx_cpu = decode_mask_cpu.nonzero(as_tuple=True)[0]
        prefill_req_idx_cpu = prefill_mask_cpu.nonzero(as_tuple=True)[0]
        non_spec_req_idx_cpu = torch.cat((decode_req_idx_cpu, prefill_req_idx_cpu))
        spec_req_idx = async_tensor_h2d(spec_req_idx_cpu, device=query_start_loc.device)
        non_spec_req_idx = async_tensor_h2d(non_spec_req_idx_cpu, device=query_start_loc.device)

        req_group_cpu = torch.full((m.num_reqs,), 2, dtype=torch.int64)
        if spec_req_idx_cpu.numel() > 0:
            req_group_cpu[spec_req_idx_cpu] = 0
        if decode_req_idx_cpu.numel() > 0:
            req_group_cpu[decode_req_idx_cpu] = 1
        req_group = async_tensor_h2d(req_group_cpu, device=query_start_loc.device)

        token_group = torch.repeat_interleave(
            req_group, query_lens, output_size=int(query_start_loc_cpu[-1])
        )
        token_perm = torch.argsort(token_group, stable=True)
        spec_token_indx = token_perm[:num_spec_decode_tokens]
        non_spec_token_indx = token_perm[num_spec_decode_tokens:]

        spec_state_indices_tensor = block_table_tensor[spec_req_idx, 0]
        num_accepted_tokens = num_accepted_tokens[spec_req_idx]
        non_spec_state_indices_tensor = block_table_tensor[non_spec_req_idx, 0]
        spec_query_start_loc = torch.zeros(
            num_spec_decodes + 1, dtype=torch.int32, device=query_start_loc.device
        )
        torch.cumsum(query_lens[spec_req_idx], dim=0, out=spec_query_start_loc[1:])
        non_spec_query_start_loc = torch.zeros(
            num_decodes + num_prefills + 1, dtype=torch.int32, device=query_start_loc.device
        )
        torch.cumsum(query_lens[non_spec_req_idx], dim=0, out=non_spec_query_start_loc[1:])

        checkpoint = None
        if num_prefills > 0:
            checkpoint = self.checkpoint_builder.build(m, non_spec_req_idx_cpu.tolist())

        state_indices_tensor = non_spec_state_indices_tensor
        num_computed_tokens = m.compute_num_computed_tokens()[non_spec_req_idx]
        state_indices_tensor_d = state_indices_tensor[:num_decodes]
        state_indices_tensor_p = state_indices_tensor[num_decodes : num_decodes + num_prefills]
        has_initial_states_d = None
        has_initial_states_p = None
        query_start_loc_d = None
        query_start_loc_p = None
        if num_decodes > 0:
            has_initial_states_d = num_computed_tokens[:num_decodes] > 0
            query_start_loc_d = non_spec_query_start_loc[: num_decodes + 1]
        if num_prefills > 0:
            has_initial_states_p = (
                num_computed_tokens[num_decodes : num_decodes + num_prefills] > 0
            )
            query_start_loc_p = non_spec_query_start_loc[num_decodes:] - num_decode_tokens

        return PleShortConvAttentionMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_reqs=m.num_reqs,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_decode_tokens,
            num_actual_tokens=m.num_actual_tokens,
            spec_query_len=self.num_spec + 1,
            max_prefill_query_len=max_prefill_query_len,
            query_start_loc=query_start_loc,
            state_indices_tensor=state_indices_tensor,
            has_initial_states_p=has_initial_states_p,
            has_initial_states_d=has_initial_states_d,
            non_spec_query_start_loc=non_spec_query_start_loc,
            spec_query_start_loc=spec_query_start_loc,
            spec_state_indices_tensor=spec_state_indices_tensor,
            spec_sequence_masks=spec_sequence_masks,
            spec_token_indx=spec_token_indx,
            non_spec_token_indx=non_spec_token_indx,
            num_accepted_tokens=num_accepted_tokens,
            num_decode_draft_tokens_cpu=num_decode_draft_tokens_cpu,
            query_start_loc_p=query_start_loc_p,
            query_start_loc_d=query_start_loc_d,
            state_indices_tensor_p=state_indices_tensor_p,
            state_indices_tensor_d=state_indices_tensor_d,
            seq_lens=m.seq_lens,
            checkpoint=checkpoint,
        )

    cls.build = _build_ple_short_conv_310p
    cls._qwen4_mtp_310p_patched = True
    logger.info("Patched PleShortConvAttentionMetadataBuilder.build for 310P (CPU req_group).")


# ---------------------------------------------------------------------------
# Unified installer
# ---------------------------------------------------------------------------


def install_mtp_qwen4_310p_patches(*, eager: bool = False) -> dict[str, str]:
    """Install lazy (or eager) 310P MTP patches for Qwen4."""
    global _INSTALLED
    if _INSTALLED and not eager:
        return {"mtp_qwen4_310p": "already_installed"}

    if os.getenv("QWEN4_MTP_310P_PATCH", "1") != "1":
        return {"mtp_qwen4_310p": "disabled"}

    hooks = (
        (
            "vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator",
            _patch_target_dependent_ar_speculator,
        ),
        (
            "vllm_ascend._310p.worker.v2.spec_utils",
            _patch_310p_spec_utils,
        ),
        (
            "vllm_ascend._310p.worker.v2.spec_decode.aclgraph",
            _patch_310p_spec_aclgraph,
        ),
        (
            "vllm_ascend._310p.worker.v2.spec_decode.mtp_speculator",
            _patch_310p_mtp_speculator,
        ),
        (
            "vllm_ascend._310p.worker.v2.block_table",
            _patch_310p_block_table,
        ),
        (
            "vllm.v1.attention.backends.short_conv_attn",
            _patch_ple_short_conv_310p,
        ),
    )
    for mod_name, fn in hooks:
        _on_module_imported(mod_name, fn)
        if eager:
            try:
                fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("Eager MTP 310P patch for %s failed: %s", mod_name, exc)

    _INSTALLED = True
    return {"mtp_qwen4_310p": "ok"}


__all__ = ["install_mtp_qwen4_310p_patches"]
