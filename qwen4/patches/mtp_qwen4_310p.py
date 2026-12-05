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

import ctypes
import functools
import importlib
import importlib.abc
import logging
import os
import sys
import types
from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass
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
_TAIL_FILL_CACHE: dict[tuple[Any, Any, int, int, int], tuple[Any, Any]] = {}

_MTP_DRAFT_ASCENDC_ENABLED: bool = (
    os.getenv("QWEN4_MTP_DRAFT_ASCENDC", "1").strip().lower() not in ("0", "false", "no", "off")
)
_MTP_DRAFT_LIB_UNSET = object()
_MTP_DRAFT_ASCENDC_LIB: Any = _MTP_DRAFT_LIB_UNSET
_MTP_DRAFT_FASTPATH_LOGGED: bool = False
_ASYNC_PREFILL_ASCENDC_LOGGED: bool = False

_ASYNC_MTP_COMMIT: ContextVar[Callable[[], None] | None] = ContextVar(
    "qwen4_310p_async_mtp_commit",
    default=None,
)
_UNIFORM_REQ_OF_TOK_CACHE: dict[tuple[Any, int, int], Any] = {}


def _get_sampling_ascendc_lib_for_mtp() -> ctypes.CDLL | None:
    """Resolve libsampling_ascendc_310p.so handle (shared with sharded_sampling_310p)."""
    for mod_name in ("qwen4.patches.sharded_sampling_310p", "sharded_sampling_310p"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            getter = getattr(mod, "get_sampling_ascendc_lib", None)
            if callable(getter):
                return getter()
    try:
        import sharded_sampling_310p  # type: ignore[import-not-found]

        return sharded_sampling_310p.get_sampling_ascendc_lib()
    except Exception:
        return None


def _cached_uniform_req_of_tok(device: Any, num_reqs: int, width: int) -> Any:
    import torch

    key = (device, int(num_reqs), int(width))
    t = _UNIFORM_REQ_OF_TOK_CACHE.get(key)
    if t is None:
        t = torch.arange(num_reqs, dtype=torch.long, device=device).repeat_interleave(width)
        if not (device.type == "npu" and torch.npu.is_current_stream_capturing()):
            _UNIFORM_REQ_OF_TOK_CACHE[key] = t
    return t


def _is_torch_compiling() -> bool:
    try:
        import torch

        compiler = getattr(torch, "compiler", None)
        if compiler is not None:
            fn = getattr(compiler, "is_compiling", None)
            if callable(fn):
                return bool(fn())
    except Exception:
        pass
    return False


def _bind_mtp_draft_symbols(lib: ctypes.CDLL) -> ctypes.CDLL | None:
    if not (
        hasattr(lib, "launch_qsa_mtp_prepare_draft_step_310p")
        and hasattr(lib, "launch_qsa_mtp_commit_draft_step_310p")
        and hasattr(lib, "launch_qsa_mtp_prepare_decode_inputs_310p")
    ):
        return None
    c_vp = ctypes.c_void_p
    c_u32 = ctypes.c_uint32
    c_i32 = ctypes.c_int

    lib.launch_qsa_mtp_prepare_draft_step_310p.argtypes = [
        # 22 pointers: stream + 5 inputs + 16 outputs
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        # 17 uint32 scalar args
        c_u32, c_u32, c_u32, c_u32,
        c_u32, c_u32, c_u32,
        c_u32, c_u32, c_u32,
        c_u32, c_u32, c_u32, c_u32, c_u32,
        c_u32, c_u32,
    ]
    lib.launch_qsa_mtp_prepare_draft_step_310p.restype = c_i32

    lib.launch_qsa_mtp_commit_draft_step_310p.argtypes = [
        # 9 pointers: stream + 8 buffers
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        # 7 uint32 scalar args
        c_u32, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
    ]
    lib.launch_qsa_mtp_commit_draft_step_310p.restype = c_i32

    lib.launch_qsa_mtp_prepare_decode_inputs_310p.argtypes = [
        # 9 pointers: stream + 8 buffers
        c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp, c_vp,
        # 6 uint32 scalar args
        c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
    ]
    lib.launch_qsa_mtp_prepare_decode_inputs_310p.restype = c_i32
    return lib


def _get_mtp_draft_ascendc_lib() -> ctypes.CDLL | None:
    """Load & bind fused MTP draft kernels from libqsa_ascendc_310p.so once."""
    global _MTP_DRAFT_ASCENDC_LIB
    if not _MTP_DRAFT_ASCENDC_ENABLED:
        return None
    if _MTP_DRAFT_ASCENDC_LIB is not _MTP_DRAFT_LIB_UNSET:
        return _MTP_DRAFT_ASCENDC_LIB
    if _is_torch_compiling():
        return None

    loaded: ctypes.CDLL | None = None
    # Prefer already-loaded handle from qsa_310p if available
    for mod_name in ("qwen4.patches.qsa_310p", "qsa_310p"):
        qsa_mod = sys.modules.get(mod_name)
        if qsa_mod is not None:
            loader = getattr(qsa_mod, "_load_qsa_ascendc_lib", None)
            if callable(loader):
                try:
                    cand_lib = loader()
                    if cand_lib is not None:
                        loaded = _bind_mtp_draft_symbols(cand_lib)
                        if loaded is not None:
                            _MTP_DRAFT_ASCENDC_LIB = loaded
                            return loaded
                except Exception:
                    pass

    candidates: list[str] = []
    env_path = os.environ.get("QWEN4_QSA_ASCENDC_LIB", "").strip()
    if env_path:
        candidates.append(env_path)
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.normpath(os.path.join(here, "..", "csrc", "libqsa_ascendc_310p.so")))
    candidates.append("/home/models/qwen4_work/csrc/libqsa_ascendc_310p.so")

    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        try:
            cand_lib = ctypes.CDLL(path)
            loaded = _bind_mtp_draft_symbols(cand_lib)
            if loaded is not None:
                break
        except Exception:
            continue

    _MTP_DRAFT_ASCENDC_LIB = loaded
    return loaded


@dataclass
class _QsaDraftStepPlan:
    """Cached per-batch_desc captured-buffer layout for 1-launch NPU draft step."""

    num_tokens: int
    g_main: int
    g_raw: int
    g_comp: int
    main_meta: Any
    raw_meta: Any
    comp_meta: Any
    main_kbs: int
    raw_circ_size: int
    comp_stor_blk: int
    comp_ratio: int
    comp_kbs: int
    max_k_work: int
    main_slot_is_int64: int
    main_slot_ptr: int
    main_slot_aux_ptr: int
    raw_seq_ptr: int
    raw_qsl_ptr: int
    raw_t2r_ptr: int
    raw_lp_ptr: int
    raw_vis_ptr: int
    raw_slot_ptr: int
    comp_seq_ptr: int
    comp_qsl_ptr: int
    comp_t2r_ptr: int
    comp_lp_ptr: int
    comp_vis_ptr: int
    comp_slot_ptr: int
    comp_kw_ptr: int


def _resolve_qsa_draft_plan(spec: Any, batch_desc: Any) -> _QsaDraftStepPlan | None:
    """Resolve and validate captured QSA metadata buffers for ``batch_desc``."""
    import torch

    mgr = getattr(spec, "decode_cudagraph_manager", None)
    if mgr is None:
        return None
    cap_attn_map = getattr(mgr, "_decode_capture_attn_metadata", None)
    cap_slot_map = getattr(mgr, "_decode_capture_slot_mappings", None)
    if not isinstance(cap_attn_map, dict) or batch_desc not in cap_attn_map:
        return None
    capture_attn = cap_attn_map[batch_desc]
    if not isinstance(capture_attn, dict) or len(capture_attn) != 3:
        return None
    capture_slots = cap_slot_map.get(batch_desc, {}) if isinstance(cap_slot_map, dict) else {}

    num_tokens = int(batch_desc.num_tokens)
    num_reqs_padded = int(batch_desc.num_reqs or num_tokens)
    if num_tokens <= 0 or num_tokens != num_reqs_padded:
        return None

    main_item: tuple[str, Any] | None = None
    raw_item: tuple[str, Any] | None = None
    comp_item: tuple[str, Any] | None = None
    for lname, meta in capture_attn.items():
        if meta is None:
            return None
        if hasattr(meta, "logical_positions") and hasattr(meta, "compress_ratio"):
            cr = int(meta.compress_ratio)
            if cr == 1:
                if raw_item is not None:
                    return None
                raw_item = (lname, meta)
            elif cr > 1:
                if comp_item is not None:
                    return None
                comp_item = (lname, meta)
            else:
                return None
        elif hasattr(meta, "block_table") and hasattr(meta, "slot_mapping"):
            if main_item is not None:
                return None
            main_item = (lname, meta)
        else:
            return None

    if main_item is None or raw_item is None or comp_item is None:
        return None

    main_name, main_meta = main_item
    raw_name, raw_meta = raw_item
    comp_name, comp_meta = comp_item

    kv_cfg = getattr(spec, "kv_cache_config", None)
    bt_mgr = getattr(spec, "block_tables", None)
    if kv_cfg is None or bt_mgr is None:
        return None

    layer_to_group: dict[str, int] = {}
    for g_idx, grp in enumerate(kv_cfg.kv_cache_groups):
        for lname in grp.layer_names:
            layer_to_group[lname] = g_idx

    if main_name not in layer_to_group or raw_name not in layer_to_group or comp_name not in layer_to_group:
        return None
    g_main = layer_to_group[main_name]
    g_raw = layer_to_group[raw_name]
    g_comp = layer_to_group[comp_name]

    sm_enabled = getattr(bt_mgr, "_slot_mapping_enabled", None)
    if sm_enabled is not None:
        if not bool(sm_enabled[g_main]) or not bool(sm_enabled[g_comp]):
            return None

    raw_spec = kv_cfg.kv_cache_groups[g_raw].kv_cache_spec
    raw_spec = getattr(raw_spec, "first_spec", raw_spec)
    raw_circ_size = int(getattr(raw_spec, "block_size", 0))
    if raw_circ_size <= 0:
        return None

    main_kbs = int(bt_mgr.kernel_block_sizes[g_main])
    comp_kbs = int(bt_mgr.kernel_block_sizes[g_comp])
    comp_stor_blk = int(getattr(comp_meta, "storage_block_size", 0))
    comp_ratio = int(getattr(comp_meta, "compress_ratio", 0))
    if main_kbs <= 0 or comp_stor_blk <= 0 or comp_ratio <= 1:
        return None

    dev = spec.device
    if dev.type != "npu":
        return None

    def _ok_1d(t: Any, dtype: Any, min_len: int) -> bool:
        return (
            isinstance(t, torch.Tensor)
            and t.device == dev
            and t.dtype == dtype
            and t.ndim == 1
            and t.is_contiguous()
            and int(t.shape[0]) >= min_len
        )

    main_slot = main_meta.slot_mapping
    if not (
        isinstance(main_slot, torch.Tensor)
        and main_slot.device == dev
        and main_slot.dtype in (torch.int32, torch.int64)
        and main_slot.ndim == 1
        and main_slot.is_contiguous()
        and int(main_slot.shape[0]) >= num_tokens
    ):
        return None
    main_slot_is_int64 = 1 if main_slot.dtype == torch.int64 else 0

    main_slot_aux = capture_slots.get(main_name)
    main_slot_aux_ptr = 0
    if isinstance(main_slot_aux, torch.Tensor) and main_slot_aux.data_ptr() != main_slot.data_ptr():
        if (
            main_slot_aux.device != dev
            or main_slot_aux.dtype != main_slot.dtype
            or main_slot_aux.ndim != 1
            or not main_slot_aux.is_contiguous()
            or int(main_slot_aux.shape[0]) < num_tokens
        ):
            return None
        main_slot_aux_ptr = int(main_slot_aux.data_ptr())

    # Validate raw & comp QSAIndexerMetadata tensors
    for meta in (raw_meta, comp_meta):
        if not (
            _ok_1d(meta.seq_lens, torch.int32, num_tokens)
            and _ok_1d(meta.query_start_loc, torch.int32, num_tokens + 1)
            and _ok_1d(meta.token_to_req, torch.int32, num_tokens)
            and _ok_1d(meta.logical_positions, torch.int64, num_tokens)
            and _ok_1d(meta.visible_blocks, torch.int32, num_tokens)
            and _ok_1d(meta.slot_mapping, torch.int64, num_tokens)
            and isinstance(meta.block_table, torch.Tensor)
            and meta.block_table.device == dev
            and meta.block_table.dtype == torch.int32
            and meta.block_table.ndim == 2
            and meta.block_table.stride(1) == 1
        ):
            return None

    if not (
        isinstance(main_meta.block_table, torch.Tensor)
        and main_meta.block_table.device == dev
        and main_meta.block_table.dtype == torch.int32
        and main_meta.block_table.ndim == 2
        and main_meta.block_table.stride(1) == 1
    ):
        return None

    kw = getattr(comp_meta, "k_work_metadata", None)
    max_k_work = 0
    comp_kw_ptr = 0
    if isinstance(kw, torch.Tensor) and int(kw.shape[0]) > 0:
        if (
            kw.device != dev
            or kw.dtype != torch.int32
            or kw.ndim != 2
            or int(kw.shape[1]) != 2
            or not kw.is_contiguous()
        ):
            return None
        max_k_work = int(kw.shape[0])
        comp_kw_ptr = int(kw.data_ptr())

    raw_seq_ptr = int(raw_meta.seq_lens.data_ptr())
    raw_qsl_ptr = int(raw_meta.query_start_loc.data_ptr())
    raw_t2r_ptr = int(raw_meta.token_to_req.data_ptr())
    raw_lp_ptr = int(raw_meta.logical_positions.data_ptr())
    raw_vis_ptr = int(raw_meta.visible_blocks.data_ptr())
    raw_slot_ptr = int(raw_meta.slot_mapping.data_ptr())

    comp_seq_ptr = int(comp_meta.seq_lens.data_ptr())
    if comp_seq_ptr == raw_seq_ptr:
        comp_seq_ptr = 0
    comp_qsl_ptr = int(comp_meta.query_start_loc.data_ptr())
    if comp_qsl_ptr == raw_qsl_ptr:
        comp_qsl_ptr = 0
    comp_t2r_ptr = int(comp_meta.token_to_req.data_ptr())
    if comp_t2r_ptr == raw_t2r_ptr:
        comp_t2r_ptr = 0
    comp_lp_ptr = int(comp_meta.logical_positions.data_ptr())
    if comp_lp_ptr == raw_lp_ptr:
        comp_lp_ptr = 0
    comp_vis_ptr = int(comp_meta.visible_blocks.data_ptr())
    comp_slot_ptr = int(comp_meta.slot_mapping.data_ptr())

    return _QsaDraftStepPlan(
        num_tokens=num_tokens,
        g_main=g_main,
        g_raw=g_raw,
        g_comp=g_comp,
        main_meta=main_meta,
        raw_meta=raw_meta,
        comp_meta=comp_meta,
        main_kbs=main_kbs,
        raw_circ_size=raw_circ_size,
        comp_stor_blk=comp_stor_blk,
        comp_ratio=comp_ratio,
        comp_kbs=comp_kbs,
        max_k_work=max_k_work,
        main_slot_is_int64=main_slot_is_int64,
        main_slot_ptr=int(main_slot.data_ptr()),
        main_slot_aux_ptr=main_slot_aux_ptr,
        raw_seq_ptr=raw_seq_ptr,
        raw_qsl_ptr=raw_qsl_ptr,
        raw_t2r_ptr=raw_t2r_ptr,
        raw_lp_ptr=raw_lp_ptr,
        raw_vis_ptr=raw_vis_ptr,
        raw_slot_ptr=raw_slot_ptr,
        comp_seq_ptr=comp_seq_ptr,
        comp_qsl_ptr=comp_qsl_ptr,
        comp_t2r_ptr=comp_t2r_ptr,
        comp_lp_ptr=comp_lp_ptr,
        comp_vis_ptr=comp_vis_ptr,
        comp_slot_ptr=comp_slot_ptr,
        comp_kw_ptr=comp_kw_ptr,
    )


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
    # Ensure PR #23211 async MTP commit ContextVar helpers exist on spec_utils.
    if not hasattr(mod, "get_async_mtp_commit"):
        def _get_async_mtp_commit() -> Callable[[], None] | None:
            return _ASYNC_MTP_COMMIT.get()

        def _set_async_mtp_commit(
            commit: Callable[[], None] | None,
        ) -> Token[Callable[[], None] | None]:
            return _ASYNC_MTP_COMMIT.set(commit)

        def _reset_async_mtp_commit(
            token: Token[Callable[[], None] | None],
        ) -> None:
            _ASYNC_MTP_COMMIT.reset(token)

        mod.get_async_mtp_commit = _get_async_mtp_commit
        mod.set_async_mtp_commit = _set_async_mtp_commit
        mod.reset_async_mtp_commit = _reset_async_mtp_commit

    if not hasattr(mod, "clear_prefill_host_meta"):
        def _clear_prefill_host_meta() -> None:
            mod._PREFILL_HOST_META = None

        mod.clear_prefill_host_meta = _clear_prefill_host_meta

    orig_prepare_prefill = getattr(mod, "prepare_prefill_inputs_cpu", None)
    if orig_prepare_prefill is not None and not getattr(orig_prepare_prefill, "_qwen4_async_mtp_patched", False):
        @functools.wraps(orig_prepare_prefill)
        def _prepare_prefill_inputs_async_310p(
            last_token_indices,
            current_draft_step,
            input_buffers,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            max_num_reqs: int,
        ):
            global _ASYNC_PREFILL_ASCENDC_LOGGED
            if mod.get_async_mtp_commit() is None:
                return orig_prepare_prefill(
                    last_token_indices,
                    current_draft_step,
                    input_buffers,
                    input_batch,
                    num_sampled,
                    num_rejected,
                    last_sampled,
                    next_prefill_tokens,
                    max_num_reqs,
                )

            import numpy as np
            import torch

            n = int(input_batch.num_reqs)
            num_tokens = int(input_batch.query_start_loc_np[n]) if n > 0 else 0
            device = input_buffers.input_ids.device

            # Fast 1-launch Ascend C++ kernel path (zero 32B copy spill, ~10us)
            lib = _get_sampling_ascendc_lib_for_mtp()
            if (
                lib is not None
                and not _is_torch_compiling()
                and device.type == "npu"
                and input_buffers.input_ids.dtype == torch.int32
                and input_buffers.input_ids.is_contiguous()
                and input_buffers.positions.dtype == torch.int64
                and input_buffers.positions.is_contiguous()
                and input_buffers.query_start_loc.dtype == torch.int32
                and input_buffers.query_start_loc.is_contiguous()
                and input_buffers.seq_lens.dtype == torch.int32
                and input_buffers.seq_lens.is_contiguous()
                and last_token_indices.dtype == torch.int64
                and last_token_indices.is_contiguous()
                and current_draft_step.dtype == torch.int64
                and (
                    n == 0
                    or num_tokens == 0
                    or (
                        input_batch.input_ids.device == device
                        and input_batch.input_ids.dtype == torch.int32
                        and input_batch.input_ids.is_contiguous()
                        and input_batch.positions.device == device
                        and input_batch.positions.dtype == torch.int64
                        and input_batch.positions.is_contiguous()
                        and input_batch.query_start_loc.device == device
                        and input_batch.query_start_loc.dtype == torch.int32
                        and input_batch.query_start_loc.is_contiguous()
                        and input_batch.seq_lens.device == device
                        and input_batch.seq_lens.dtype == torch.int32
                        and input_batch.seq_lens.is_contiguous()
                        and input_batch.idx_mapping.device == device
                        and input_batch.idx_mapping.dtype == torch.int32
                        and input_batch.idx_mapping.is_contiguous()
                        and num_sampled.device == device
                        and num_sampled.dtype == torch.int32
                        and num_sampled.is_contiguous()
                        and num_rejected.device == device
                        and num_rejected.dtype == torch.int32
                        and num_rejected.is_contiguous()
                        and last_sampled.device == device
                        and last_sampled.dtype in (torch.int32, torch.int64)
                        and last_sampled.is_contiguous()
                        and next_prefill_tokens.device == device
                        and next_prefill_tokens.dtype in (torch.int32, torch.int64)
                        and next_prefill_tokens.is_contiguous()
                    )
                )
            ):
                ls_stride0 = int(last_sampled.stride(0)) if last_sampled.ndim >= 2 else 1
                rc = lib.launch_prepare_prefill_inputs_310p(
                    int(torch.npu.current_stream().npu_stream),
                    int(input_batch.input_ids.data_ptr()) if (n > 0 and num_tokens > 0) else 0,
                    int(input_batch.positions.data_ptr()) if (n > 0 and num_tokens > 0) else 0,
                    int(input_batch.query_start_loc.data_ptr()) if (n > 0 and num_tokens > 0) else 0,
                    int(input_batch.seq_lens.data_ptr()) if (n > 0 and num_tokens > 0) else 0,
                    int(input_batch.idx_mapping.data_ptr()) if (n > 0 and num_tokens > 0) else 0,
                    int(num_sampled.data_ptr()) if (n > 0 and num_tokens > 0) else 0,
                    int(num_rejected.data_ptr()) if (n > 0 and num_tokens > 0) else 0,
                    int(last_sampled.data_ptr()) if (n > 0 and num_tokens > 0) else 0,
                    int(next_prefill_tokens.data_ptr()) if (n > 0 and num_tokens > 0) else 0,
                    int(input_buffers.input_ids.data_ptr()),
                    int(input_buffers.positions.data_ptr()),
                    int(input_buffers.query_start_loc.data_ptr()),
                    int(input_buffers.seq_lens.data_ptr()),
                    int(last_token_indices.data_ptr()),
                    int(current_draft_step.data_ptr()),
                    int(n),
                    int(num_tokens),
                    int(input_buffers.query_start_loc.shape[0]),
                    int(input_buffers.seq_lens.shape[0]),
                    int(last_token_indices.shape[0]),
                    int(ls_stride0),
                    1 if last_sampled.dtype == torch.int64 else 0,
                    1 if next_prefill_tokens.dtype == torch.int64 else 0,
                )
                if rc == 0:
                    if not _ASYNC_PREFILL_ASCENDC_LOGGED:
                        _ASYNC_PREFILL_ASCENDC_LOGGED = True
                        print(
                            "[mtp_qwen4_310p] Activated Ascend C++ 1-launch async MTP step-0 prepare_prefill_inputs.",
                            flush=True,
                        )
                    return last_token_indices

            # Pure on-device PyTorch fallback (exact PR #23211 semantics, 32B-safe copies)
            if num_tokens > 0 and n > 0:
                offsets = _cached_arange(device, num_tokens)
                qsl = input_batch.query_start_loc[: n + 1]
                qsl_long = qsl.to(dtype=torch.long)
                starts = qsl_long[:-1]
                ends = qsl_long[1:]
                counts = ends - starts
                rejected = num_rejected[:n].to(dtype=torch.long)
                kept_end = ends - rejected
                kept_len = (kept_end - starts).clamp_min(0)
                kept_last = (kept_end - 1).clamp_min(0)

                qsl_np = input_batch.query_start_loc_np[: n + 1]
                width = num_tokens // n if num_tokens % n == 0 else 0
                if width > 0 and int(qsl_np[0]) == 0 and bool(np.all(np.diff(qsl_np) == width)):
                    req_of_tok = _cached_uniform_req_of_tok(device, n, width)
                else:
                    req_of_tok = torch.repeat_interleave(
                        _cached_arange(device, n), counts, output_size=num_tokens
                    )

                req_idx = input_batch.idx_mapping[:n].to(dtype=torch.long)
                last_tok = last_sampled.reshape(-1).index_select(0, req_idx)
                next_prefill = next_prefill_tokens.reshape(-1).index_select(0, req_idx).to(last_tok.dtype)
                next_tok = torch.where(num_sampled[:n] > 0, last_tok, next_prefill)

                kept_end_tok = kept_end.index_select(0, req_of_tok)
                kept_len_tok = kept_len.index_select(0, req_of_tok)
                has_kept = kept_len_tok > 0
                is_shift = has_kept & (offsets < kept_end_tok - 1)
                is_last = has_kept & (offsets == kept_end_tok - 1)

                shift_ids = input_batch.input_ids.index_select(0, (offsets + 1).clamp_max(num_tokens - 1))
                next_tok_per_tok = next_tok.index_select(0, req_of_tok)
                old_ids = input_buffers.input_ids[:num_tokens]
                new_ids = torch.where(
                    is_shift,
                    shift_ids.to(old_ids.dtype),
                    torch.where(is_last, next_tok_per_tok.to(old_ids.dtype), old_ids),
                )
                _safe_copy_1d_npu(input_buffers.input_ids, new_ids, num_tokens)

                old_pos = input_buffers.positions[:num_tokens]
                new_pos = torch.where(
                    is_shift | is_last,
                    input_batch.positions[:num_tokens].to(old_pos.dtype),
                    old_pos,
                )
                _safe_copy_1d_npu(input_buffers.positions, new_pos, num_tokens)

                current_draft_step.zero_()
                input_buffers.query_start_loc.fill_(num_tokens)
                _safe_copy_1d_npu(input_buffers.query_start_loc, qsl, n + 1)
                input_buffers.seq_lens.zero_()
                _safe_copy_1d_npu(input_buffers.seq_lens, input_batch.seq_lens[:n], n)
                last_token_indices.zero_()
                _safe_copy_1d_npu(last_token_indices, kept_last, n)
            else:
                current_draft_step.zero_()
                input_buffers.query_start_loc.zero_()
                input_buffers.seq_lens.zero_()
                last_token_indices.zero_()
            return last_token_indices

        _prepare_prefill_inputs_async_310p._qwen4_async_mtp_patched = True  # type: ignore[attr-defined]
        mod.prepare_prefill_inputs_cpu = _prepare_prefill_inputs_async_310p
        # Keep already-imported binding in target_dependent_ar.speculator in sync!
        ar_mod = sys.modules.get("vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator")
        if ar_mod is not None and getattr(ar_mod, "prepare_prefill_inputs", None) is orig_prepare_prefill:
            ar_mod.prepare_prefill_inputs = _prepare_prefill_inputs_async_310p
        patch_sd = sys.modules.get("vllm_ascend.patch.worker.patch_spec_decode_310")
        if patch_sd is not None:
            patch_sd.prepare_prefill_inputs_cpu = _prepare_prefill_inputs_async_310p
        logger.info("Patched 310P prepare_prefill_inputs_cpu for async MTP step-0 (AscendC + NPU fallback).")

    orig_update = getattr(mod, "update_draft_inputs_cpu", None)
    if orig_update is None or getattr(orig_update, "_qwen4_mtp_310p_patched", False):
        return

    _ascendc_lib = _get_mtp_draft_ascendc_lib()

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
        import torch

        step = int(getattr(mod, "_DRAFT_STEP_HOST", 0))
        lib = _ascendc_lib
        if (
            lib is not None
            and num_reqs > 0
            and not _is_torch_compiling()
            and output_draft_tokens.device.type == "npu"
            and draft_tokens.device == output_draft_tokens.device
            and draft_tokens.dtype == torch.int32
            and output_draft_tokens.dtype == torch.int32
            and draft_tokens.ndim == 1
            and draft_tokens.is_contiguous()
            and int(draft_tokens.shape[0]) >= num_reqs
            and output_draft_tokens.ndim == 2
            and output_draft_tokens.stride(1) == 1
            and int(output_draft_tokens.shape[0]) >= num_reqs
            and step < int(output_draft_tokens.shape[1])
        ):
            advance_next = 1 if step < num_speculative_steps - 1 else 0
            dev = output_draft_tokens.device
            can_cpp = True
            h_dim = 0
            if advance_next:
                h_dim = int(next_input_hidden_states.shape[1]) if next_input_hidden_states.ndim == 2 else 0
                can_cpp = (
                    input_buffers.input_ids.device == dev
                    and input_buffers.input_ids.dtype == torch.int32
                    and input_buffers.input_ids.ndim == 1
                    and input_buffers.input_ids.is_contiguous()
                    and int(input_buffers.input_ids.shape[0]) >= num_reqs
                    and sample_src_positions.device == dev
                    and sample_src_positions.dtype == torch.int64
                    and sample_src_positions.ndim == 1
                    and sample_src_positions.is_contiguous()
                    and int(sample_src_positions.shape[0]) >= num_reqs
                    and hidden_states.device == dev
                    and next_input_hidden_states.device == dev
                    and hidden_states.dtype == torch.float16
                    and next_input_hidden_states.dtype == torch.float16
                    and hidden_states.ndim == 2
                    and next_input_hidden_states.ndim == 2
                    and hidden_states.is_contiguous()
                    and next_input_hidden_states.is_contiguous()
                    and int(hidden_states.shape[0]) >= num_reqs
                    and int(next_input_hidden_states.shape[0]) >= num_reqs
                    and int(hidden_states.shape[1]) == h_dim
                    and h_dim > 0
                    and (h_dim % 16) == 0
                    and (int(hidden_states.data_ptr()) & 31) == 0
                    and (int(next_input_hidden_states.data_ptr()) & 31) == 0
                    and (
                        not advance_draft_positions
                        or (
                            input_buffers.positions.device == dev
                            and input_buffers.positions.dtype == torch.int64
                            and input_buffers.positions.ndim == 1
                            and input_buffers.positions.is_contiguous()
                            and int(input_buffers.positions.shape[0]) >= num_reqs
                            and input_buffers.seq_lens.device == dev
                            and input_buffers.seq_lens.dtype == torch.int32
                            and input_buffers.seq_lens.ndim == 1
                            and input_buffers.seq_lens.is_contiguous()
                            and int(input_buffers.seq_lens.shape[0]) >= num_reqs
                        )
                    )
                )
            if can_cpp:
                rc = lib.launch_qsa_mtp_commit_draft_step_310p(
                    int(torch.npu.current_stream().npu_stream),
                    int(draft_tokens.data_ptr()),
                    int(hidden_states.data_ptr()) if advance_next else 0,
                    int(output_draft_tokens.data_ptr()),
                    int(next_input_hidden_states.data_ptr()) if advance_next else 0,
                    int(input_buffers.input_ids.data_ptr()) if advance_next else 0,
                    int(sample_src_positions.data_ptr()) if advance_next else 0,
                    int(input_buffers.positions.data_ptr()) if (advance_next and advance_draft_positions) else 0,
                    int(input_buffers.seq_lens.data_ptr()) if (advance_next and advance_draft_positions) else 0,
                    int(num_reqs),
                    int(step),
                    int(output_draft_tokens.stride(0)),
                    int(h_dim),
                    int(advance_next),
                    1 if advance_draft_positions else 0,
                    int(max_model_len),
                )
                if rc == 0:
                    return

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
    ar_mod = sys.modules.get("vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator")
    if ar_mod is not None and getattr(ar_mod, "update_draft_inputs", None) is orig_update:
        ar_mod.update_draft_inputs = _update_draft_inputs_310p_safe
    logger.info("Patched 310P update_draft_inputs_cpu for 32B-safe draft token writes.")


def _patch_spec_decode_310_rebind(mod: types.ModuleType) -> None:
    """Ensure target_dependent_ar.speculator uses our patched 310P spec_utils functions."""
    spec_utils_mod = sys.modules.get("vllm_ascend._310p.worker.v2.spec_utils")
    if spec_utils_mod is None:
        return
    _patch_310p_spec_utils(spec_utils_mod)
    ar_mod = sys.modules.get("vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator")
    if ar_mod is not None:
        ar_mod.prepare_prefill_inputs = spec_utils_mod.prepare_prefill_inputs_cpu
        ar_mod.update_draft_inputs = spec_utils_mod.update_draft_inputs_cpu
    mod.prepare_prefill_inputs_cpu = spec_utils_mod.prepare_prefill_inputs_cpu
    mod.update_draft_inputs_cpu = spec_utils_mod.update_draft_inputs_cpu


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

    key = (dst.device, dst.dtype, n, total, int(fill_val))
    pair = _TAIL_FILL_CACHE.get(key)
    if pair is None:
        idx = torch.arange(n, total, dtype=torch.long, device=dst.device)
        vals = torch.full((rem,), fill_val, dtype=dst.dtype, device=dst.device)
        pair = (idx, vals)
        if not (dst.device.type == "npu" and torch.npu.is_current_stream_capturing()):
            _TAIL_FILL_CACHE[key] = pair
    dst.index_copy_(0, pair[0], pair[1])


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
        spec._qsa_draft_plans_310p = {}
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

    _mtp_ascendc_lib = _get_mtp_draft_ascendc_lib()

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
        del skip_attn
        import torch

        num_tokens_padded = (
            int(getattr(batch_desc, "num_tokens", num_reqs)) if batch_desc is not None else int(num_reqs)
        )
        num_tokens_padded = min(num_tokens_padded, int(self.input_buffers.input_ids.shape[0]))
        device = self.input_buffers.input_ids.device
        lib = _mtp_ascendc_lib
        if (
            lib is not None
            and not _is_torch_compiling()
            and device.type == "npu"
            and self.input_buffers.input_ids.dtype == torch.int32
            and self.input_buffers.input_ids.ndim == 1
            and self.input_buffers.input_ids.is_contiguous()
            and int(self.input_buffers.input_ids.shape[0]) >= num_reqs
            and self.input_buffers.seq_lens.device == device
            and self.input_buffers.seq_lens.dtype == torch.int32
            and self.input_buffers.seq_lens.ndim == 1
            and self.input_buffers.seq_lens.is_contiguous()
            and self.input_buffers.query_start_loc.device == device
            and self.input_buffers.query_start_loc.dtype == torch.int32
            and self.input_buffers.query_start_loc.ndim == 1
            and self.input_buffers.query_start_loc.is_contiguous()
            and (
                num_reqs == 0
                or (
                    self.draft_tokens.device == device
                    and self.draft_tokens.dtype == torch.int32
                    and self.draft_tokens.ndim == 2
                    and self.draft_tokens.stride(1) == 1
                    and int(self.draft_tokens.shape[0]) >= num_reqs
                    and int(self.draft_tokens.shape[1]) >= 1
                    and input_batch.seq_lens.device == device
                    and input_batch.seq_lens.dtype == torch.int32
                    and input_batch.seq_lens.ndim == 1
                    and input_batch.seq_lens.is_contiguous()
                    and int(input_batch.seq_lens.shape[0]) >= num_reqs
                    and num_rejected.device == device
                    and num_rejected.dtype == torch.int32
                    and num_rejected.ndim == 1
                    and num_rejected.is_contiguous()
                    and int(num_rejected.shape[0]) >= num_reqs
                    and self.sample_src_positions.device == device
                    and self.sample_src_positions.dtype == torch.int64
                    and self.sample_src_positions.ndim == 1
                    and self.sample_src_positions.is_contiguous()
                    and int(self.sample_src_positions.shape[0]) >= num_reqs
                    and (
                        not self.advance_draft_positions
                        or (
                            self.input_buffers.positions.device == device
                            and self.input_buffers.positions.dtype == torch.int64
                            and self.input_buffers.positions.ndim == 1
                            and self.input_buffers.positions.is_contiguous()
                            and int(self.input_buffers.positions.shape[0]) >= num_reqs
                        )
                    )
                )
            )
        ):
            rc = lib.launch_qsa_mtp_prepare_decode_inputs_310p(
                int(torch.npu.current_stream().npu_stream),
                int(self.draft_tokens.data_ptr()) if num_reqs > 0 else 0,
                int(input_batch.seq_lens.data_ptr()) if num_reqs > 0 else 0,
                int(num_rejected.data_ptr()) if num_reqs > 0 else 0,
                int(self.input_buffers.input_ids.data_ptr()) if num_reqs > 0 else 0,
                int(self.sample_src_positions.data_ptr()) if num_reqs > 0 else 0,
                int(self.input_buffers.positions.data_ptr()) if (num_reqs > 0 and self.advance_draft_positions) else 0,
                int(self.input_buffers.seq_lens.data_ptr()),
                int(self.input_buffers.query_start_loc.data_ptr()),
                int(num_reqs),
                int(self.draft_tokens.stride(0)) if num_reqs > 0 else 0,
                int(self.input_buffers.seq_lens.shape[0]),
                int(self.input_buffers.query_start_loc.shape[0]),
                1 if self.advance_draft_positions else 0,
                int(self.max_model_len),
            )
            if rc == 0:
                if num_tokens_padded > num_reqs:
                    _neutralize_tail_1d_npu(self.input_buffers.input_ids[:num_tokens_padded], num_reqs, 0)
                return

        if num_reqs > 0:
            draft0 = self.draft_tokens[:num_reqs, 0].to(dtype=self.input_buffers.input_ids.dtype)
            _safe_copy_1d_npu(self.input_buffers.input_ids, draft0, num_reqs)
            self.sample_src_positions[:num_reqs].add_(1)
            if self.advance_draft_positions:
                pos = self.input_buffers.positions[:num_reqs]
                pos.add_(1)
                pos.clamp_max_(self.max_model_len - 1)
        if num_tokens_padded > num_reqs:
            _neutralize_tail_1d_npu(self.input_buffers.input_ids[:num_tokens_padded], num_reqs, 0)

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

    orig_propose = getattr(cls, "propose", None)
    if callable(orig_propose) and not getattr(orig_propose, "_qwen4_async_mtp_patched", False):
        @functools.wraps(orig_propose)
        def _propose_async_310p(self, *args, **kwargs):
            get_commit = getattr(spec_utils_310p, "get_async_mtp_commit", None)
            if callable(get_commit) and get_commit() is not None:
                # Async MTP step 0 prepares inputs on device; skip AscendMTPSpeculator310's
                # pre-step0 blocking num_rejected.detach().to("cpu")!
                return super(cls, self).propose(*args, **kwargs)
            return orig_propose(self, *args, **kwargs)

        _propose_async_310p._qwen4_async_mtp_patched = True  # type: ignore[attr-defined]
        cls.propose = _propose_async_310p

    def _multi_step_decode_qwen4(
        self,
        num_reqs: int,
        skip_attn: bool,
        batch_desc,
        num_tokens_across_dp,
        seq_lens_cpu_upper_bound=None,
        num_speculative_steps: int | None = None,
    ) -> None:
        global _MTP_DRAFT_FASTPATH_LOGGED
        import numpy as np
        import torch
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer

        assert seq_lens_cpu_upper_bound is not None
        assert num_speculative_steps is not None
        use_full = batch_desc.cg_mode == CUDAGraphMode.FULL

        # Obtain host idx_mapping_np without D2H sync (already on host in input_batch).
        idx_mapping_np = None
        if getattr(self, "input_batch", None) is not None:
            ib_idx = getattr(self.input_batch, "idx_mapping_np", None)
            if ib_idx is not None and len(ib_idx) >= num_reqs:
                idx_mapping_np = np.asarray(ib_idx[:num_reqs], dtype=np.int32)

        # Fast 100% lossless Ascend C++ path for FULL ACLGraph QSA draft decode:
        # replaces per-step compute_slot_mappings + 3x _build_qsa_metadata_torch +
        # _sync_captured_metadata_tensors (~35 ops) + update_draft_inputs_cpu (~9 ops)
        # with 2 single-launch Ascend C++ kernels around each ACLGraph replay!
        lib = _mtp_ascendc_lib
        is_dummy_run = bool(getattr(getattr(self, "input_batch", None), "is_dummy_run", False))
        if (
            lib is not None
            and use_full
            and not skip_attn
            and not is_dummy_run
            and self.advance_draft_positions
            and num_reqs > 0
            and not _is_torch_compiling()
            and self.device.type == "npu"
            and self.input_buffers.positions.device == self.device
            and self.input_buffers.positions.dtype == torch.int64
            and self.input_buffers.positions.ndim == 1
            and self.input_buffers.positions.is_contiguous()
            and int(self.input_buffers.positions.shape[0]) >= num_reqs
            and self.input_buffers.seq_lens.device == self.device
            and self.input_buffers.seq_lens.dtype == torch.int32
            and self.input_buffers.seq_lens.ndim == 1
            and self.input_buffers.seq_lens.is_contiguous()
            and int(self.input_buffers.seq_lens.shape[0]) >= num_reqs
            and self.current_draft_step.device == self.device
            and self.current_draft_step.dtype == torch.int64
            and hasattr(self, "_step_draft_tokens_310p")
            and hasattr(self, "_step_hidden_states_310p")
        ):
            plans = getattr(self, "_qsa_draft_plans_310p", None)
            if plans is None:
                plans = {}
                self._qsa_draft_plans_310p = plans
            if batch_desc not in plans:
                plans[batch_desc] = _resolve_qsa_draft_plan(self, batch_desc)
            plan: _QsaDraftStepPlan | None = plans[batch_desc]
            if plan is not None and num_reqs <= plan.num_tokens:
                if idx_mapping_np is None:
                    idx_mapping_np = self._as_numpy_host(self.idx_mapping[:num_reqs])
            if (
                plan is not None
                and num_reqs <= plan.num_tokens
                and idx_mapping_np is not None
                and int(idx_mapping_np.min()) >= 0
            ):
                # Gather live block tables ONCE before step loop (cached ~2us when unchanged).
                live_bts = self.block_tables.gather_block_tables(idx_mapping_np, plan.num_tokens)
                bt_main = plan.main_meta.block_table
                bt_raw = plan.raw_meta.block_table
                bt_comp = plan.comp_meta.block_table
                for cap_bt, live_bt in (
                    (bt_main, live_bts[plan.g_main]),
                    (bt_raw, live_bts[plan.g_raw]),
                    (bt_comp, live_bts[plan.g_comp]),
                ):
                    if cap_bt.data_ptr() != live_bt.data_ptr():
                        r_n = plan.num_tokens
                        src_2d = live_bt[:r_n]
                        if (r_n * int(cap_bt.shape[1]) * cap_bt.element_size()) % 32 == 0 or r_n == int(cap_bt.shape[0]):
                            cap_bt[:r_n].copy_(src_2d, non_blocking=True)
                        else:
                            cap_bt.index_copy_(0, _cached_arange(cap_bt.device, r_n), src_2d)

                if not _MTP_DRAFT_FASTPATH_LOGGED:
                    _MTP_DRAFT_FASTPATH_LOGGED = True
                    print(
                        "[mtp_qwen4_310p] Activated Ascend C++ fused MTP QSA draft step "
                        f"(T={plan.num_tokens}, main_kbs={plan.main_kbs}, raw_circ={plan.raw_circ_size}, "
                        f"comp_stor={plan.comp_stor_blk}, comp_ratio={plan.comp_ratio}, comp_kbs={plan.comp_kbs})",
                        flush=True,
                    )

                stream_ptr = 0
                seq_in_ptr = int(self.input_buffers.seq_lens.data_ptr())
                pos_in_ptr = int(self.input_buffers.positions.data_ptr())
                cur_step_ptr = int(self.current_draft_step.data_ptr())
                bt_main_ptr = int(bt_main.data_ptr()) if bt_main.numel() > 0 else 0
                bt_raw_ptr = int(bt_raw.data_ptr()) if bt_raw.numel() > 0 else 0
                bt_comp_ptr = int(bt_comp.data_ptr()) if bt_comp.numel() > 0 else 0
                bt_main_s0, bt_main_c = (int(bt_main.stride(0)), int(bt_main.shape[1])) if bt_main_ptr else (0, 0)
                bt_raw_s0, bt_raw_c = (int(bt_raw.stride(0)), int(bt_raw.shape[1])) if bt_raw_ptr else (0, 0)
                bt_comp_s0, bt_comp_c = (int(bt_comp.stride(0)), int(bt_comp.shape[1])) if bt_comp_ptr else (0, 0)

                assert self.decode_cudagraph_manager is not None
                self._pending_draft_attn_metadata = None
                self._pending_draft_slot_mappings = None

                for step in range(1, num_speculative_steps):
                    spec_utils_310p.set_draft_step_host(step)
                    update_meta = 1 if (self.advance_draft_positions or step == 1) else 0
                    # Drain torch_npu async task queue before raw C++ stream launch.
                    stream_ptr = int(torch.npu.current_stream().npu_stream)
                    rc = lib.launch_qsa_mtp_prepare_draft_step_310p(
                        stream_ptr,
                        seq_in_ptr,
                        pos_in_ptr,
                        bt_main_ptr,
                        bt_raw_ptr,
                        bt_comp_ptr,
                        cur_step_ptr,
                        plan.main_slot_ptr,
                        plan.main_slot_aux_ptr,
                        plan.raw_seq_ptr,
                        plan.raw_qsl_ptr,
                        plan.raw_t2r_ptr,
                        plan.raw_lp_ptr,
                        plan.raw_vis_ptr,
                        plan.raw_slot_ptr,
                        plan.comp_seq_ptr,
                        plan.comp_qsl_ptr,
                        plan.comp_t2r_ptr,
                        plan.comp_lp_ptr,
                        plan.comp_vis_ptr,
                        plan.comp_slot_ptr,
                        plan.comp_kw_ptr,
                        int(num_reqs),
                        plan.num_tokens,
                        int(step),
                        update_meta,
                        bt_main_s0,
                        bt_main_c,
                        plan.main_kbs,
                        bt_raw_s0,
                        bt_raw_c,
                        plan.raw_circ_size,
                        bt_comp_s0,
                        bt_comp_c,
                        plan.comp_stor_blk,
                        plan.comp_ratio,
                        plan.comp_kbs,
                        plan.max_k_work,
                        plan.main_slot_is_int64,
                    )
                    if rc != 0:
                        raise RuntimeError(f"launch_qsa_mtp_prepare_draft_step_310p failed with rc={rc}")
                    self.decode_cudagraph_manager.run_fullgraph(batch_desc)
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
                return

        # Fallback non-AscendC multi-step decode path reads _last_num_rejected_cpu;
        # flush deferred postprocess_sampled commit now (step 0 already enqueued!).
        get_commit = getattr(spec_utils_310p, "get_async_mtp_commit", None)
        if callable(get_commit):
            commit = get_commit()
            if commit is not None:
                commit()
                spec_utils_310p.set_async_mtp_commit(None)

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
            "vllm_ascend.patch.worker.patch_spec_decode_310",
            _patch_spec_decode_310_rebind,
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
