# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Contributors to the Qwen4-310P bring-up.
"""Unified Ascend 310P3 bring-up registration & runtime glue for Qwen4-35B-A3B.

Target container: ``quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`` (MRv2, Python 3.11,
no Triton, no hardware BF16, PCIe P2P disabled on KunLun 2280).

Design highlights:
- **Zero premature NPU init in parent/API processes**: when invoked from
  ``sitecustomize.py`` (``eager=False``), this module registers lightweight
  ``sys.meta_path`` post-import hooks so worker-only modules
  (``NPUCommunicator``, ``GroupCoordinatorPatch``, ``NPUModelRunner310V2``,
  ``vllm_ascend.models.qwen4_exp``) are patched at the exact moment each process
  imports them, without initializing ACL/NPU before ``multiprocessing.spawn``.
- **Triton-free pre-import shims**: pre-populates ``sys.modules`` for the
  ``vllm_ascend.ops.triton.qwen4_exp.*`` / ``triton_ple`` / ``qsa_rmsnorm_mrope``
  modules before ``vllm_ascend.models.qwen4_exp`` imports them on 310P.
- **Full vLLM + vllm-ascend glue**:
  1. ``shm_hccl_v034_patch`` (host-SHM collectives via ``libshm_hccl_v4.so``)
  2. ``qwen4_moe`` -> ``Qwen4ExpConfig`` + ``Qwen4MoeForConditionalGeneration``
     registration across config, engram, registry, and platform validation
  3. ``qwen4_frontend_310p`` (``Qwen4Renderer``, ``tokenizer_mode="qwen4"``,
     ``--reasoning-parser qwen4``, ``--tool-call-parser qwen4``)
  4. Upstream ``torch.bfloat16``-only guards relaxed to ``torch.float16``
  5. Peer 310P op replacements: ``hc_310p``, ``ple_310p``, ``qsa_310p``
  6. ``NPUModelRunner310V2`` Qwen4 ND KV-cache slab allocation +
     ``Ascend310PQwen4ExpModelState`` (CPU-first, Triton-free MRoPE + PLE n-gram)
"""

from __future__ import annotations

import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import logging
import os
import sys
import types
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

_INSTALLED = False
_INSTALLED_STATUS: dict[str, str] = {}
_WIRED_PEERS: set[str] = set()
_QWEN4_MOE_ARCH = "Qwen4MoeForConditionalGeneration"


def _is_310p_runtime() -> bool:
    """Detect Ascend 310P without prematurely initializing torch_npu."""
    if os.getenv("QWEN4_FORCE_310P", "0") == "1":
        return True
    if os.getenv("QWEN4_FORCE_310P", "") == "0":
        return False
    # If torch_npu / hardware_profile is already loaded, query it directly.
    if "vllm_ascend.device.hardware_profile" in sys.modules:
        try:
            hp_mod = sys.modules["vllm_ascend.device.hardware_profile"]
            return not hp_mod.get_current_hardware_profile().supports(
                hp_mod.HardwareCapability.STANDARD_WORKER_PATCHES
            )
        except Exception:
            pass
    # On 310P images, triton is explicitly uninstalled by Dockerfile.310p.
    if importlib.util.find_spec("triton") is None:
        return True
    return True


def _import_peer_module(short_name: str) -> types.ModuleType | None:
    """Import a sibling 310P patch module by either package or flat PYTHONPATH."""
    candidates = [
        f"qwen4.patches.{short_name}",
        short_name,
    ]
    if __package__:
        candidates.insert(0, f"{__package__}.{short_name}")
    seen: set[str] = set()
    for mod_name in candidates:
        if mod_name in seen:
            continue
        seen.add(mod_name)
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name and (exc.name == mod_name or mod_name.startswith(exc.name + ".")):
                continue
            raise
    return None


def _ensure_stub_module(fullname: str, attrs: dict[str, Any] | None = None) -> types.ModuleType:
    """Register or update a pure-Python module in ``sys.modules`` before Triton imports."""
    mod = sys.modules.get(fullname)
    if mod is None:
        mod = types.ModuleType(fullname)
        mod.__file__ = f"<qwen4_310p_shim:{fullname}>"
        sys.modules[fullname] = mod
        parent_name, _, child_name = fullname.rpartition(".")
        if parent_name and parent_name in sys.modules:
            setattr(sys.modules[parent_name], child_name, mod)
    if attrs:
        for key, value in attrs.items():
            setattr(mod, key, value)
    return mod


def _unimplemented_triton_stub(fullname: str, symbol: str):
    def _stub(*args, **kwargs):
        raise RuntimeError(
            f"Triton kernel {fullname}.{symbol} was invoked on Ascend 310P without a 310P replacement."
        )

    _stub.__name__ = symbol
    return _stub


# ---------------------------------------------------------------------------
# 0. Re-entrancy-safe post-import hook manager
# ---------------------------------------------------------------------------


class _PostImportLoader(importlib.abc.Loader):
    def __init__(
        self,
        orig_loader: Any,
        fullname: str,
        finder: "_PostImportFinder",
    ) -> None:
        self._orig_loader = orig_loader
        self._fullname = fullname
        self._finder = finder

    def create_module(self, spec):
        if hasattr(self._orig_loader, "create_module"):
            return self._orig_loader.create_module(spec)
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        for pre_cb in self._finder.consume_pre(self._fullname):
            pre_cb(module)
        self._orig_loader.exec_module(module)
        for post_cb in self._finder.consume_post(self._fullname):
            post_cb(module)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig_loader, name)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    """Run registered callbacks right before/after target modules execute.

    Callbacks are intentionally NOT popped inside ``find_spec`` because callers
    such as ``importlib.util.find_spec`` / ``ModelRegistry`` probe ``find_spec``
    without executing the loader.
    """

    def __init__(self) -> None:
        self._pre_callbacks: dict[str, list[Callable[[types.ModuleType], None]]] = {}
        self._callbacks: dict[str, list[Callable[[types.ModuleType], None]]] = {}
        self._in_progress: set[str] = set()

    def register(self, fullname: str, callback: Callable[[types.ModuleType], None]) -> None:
        if fullname in sys.modules:
            callback(sys.modules[fullname])
            return
        self._callbacks.setdefault(fullname, []).append(callback)

    def register_pre(self, fullname: str, callback: Callable[[types.ModuleType], None]) -> None:
        if fullname in sys.modules:
            callback(sys.modules[fullname])
            return
        self._pre_callbacks.setdefault(fullname, []).append(callback)

    def consume_pre(self, fullname: str) -> list[Callable[[types.ModuleType], None]]:
        return self._pre_callbacks.pop(fullname, [])

    def consume_post(self, fullname: str) -> list[Callable[[types.ModuleType], None]]:
        return self._callbacks.pop(fullname, [])

    def find_spec(self, fullname: str, path=None, target=None):
        if (fullname not in self._callbacks and fullname not in self._pre_callbacks) or fullname in self._in_progress:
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
                    spec.loader = _PostImportLoader(spec.loader, fullname, self)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


_HOOK_FINDER: _PostImportFinder | None = None


def _get_hook_finder() -> _PostImportFinder:
    global _HOOK_FINDER
    if _HOOK_FINDER is None:
        _HOOK_FINDER = _PostImportFinder()
        sys.meta_path.insert(0, _HOOK_FINDER)
    return _HOOK_FINDER


def _on_module_imported(fullname: str, callback: Callable[[types.ModuleType], None]) -> None:
    _get_hook_finder().register(fullname, callback)


# ---------------------------------------------------------------------------
# 1. Config, Engram, and ModelRegistry backports (vllm#71659 + vllm-ascend#24591)
# ---------------------------------------------------------------------------


def _patch_hf_config_parser(vllm_hf_config: types.ModuleType) -> None:
    hf_parser_cls = getattr(vllm_hf_config, "HFConfigParser", None)
    if hf_parser_cls is None or getattr(hf_parser_cls.parse, "_qwen4_310p_patched", False):
        return

    orig_parse = hf_parser_cls.parse

    @functools.wraps(orig_parse)
    def _patched_parse(
        self,
        model,
        trust_remote_code: bool,
        revision: str | None = None,
        code_revision: str | None = None,
        **kwargs,
    ):
        try:
            from transformers import PreTrainedConfig

            probe_kwargs = {k: v for k, v in kwargs.items() if k != "trust_remote_code"}
            config_dict, _ = PreTrainedConfig.get_config_dict(
                model,
                revision=revision,
                code_revision=code_revision,
                **probe_kwargs,
            )
        except Exception:
            return orig_parse(
                self,
                model,
                trust_remote_code,
                revision=revision,
                code_revision=code_revision,
                **kwargs,
            )

        if config_dict.get("model_type") == "qwen4_moe":
            from transformers import Qwen4ExpConfig

            adapted = dict(config_dict)
            for section in ("text", "vision"):
                sec_key = f"{section}_config"
                if isinstance(adapted.get(sec_key), dict):
                    sec_copy = dict(adapted[sec_key])
                    sec_copy["model_type"] = f"qwen4_exp_{section}"
                    adapted[sec_key] = sec_copy
            adapted["model_type"] = "qwen4_exp"
            cfg_kwargs = {k: v for k, v in kwargs.items() if k != "trust_remote_code"}
            cfg_kwargs.setdefault("name_or_path", str(model))
            cfg = Qwen4ExpConfig.from_dict(adapted, **cfg_kwargs)
            return adapted, cfg

        return orig_parse(
            self,
            model,
            trust_remote_code,
            revision=revision,
            code_revision=code_revision,
            **kwargs,
        )

    _patched_parse._qwen4_310p_patched = True  # type: ignore[attr-defined]
    hf_parser_cls.parse = _patched_parse  # type: ignore[method-assign]


def _patch_engram_module(vllm_engram: types.ModuleType) -> None:
    ngram_fields = getattr(vllm_engram, "_NGRAM_LAYER_FIELDS", None)
    if isinstance(ngram_fields, dict):
        ngram_fields.setdefault(_QWEN4_MOE_ARCH, "ple_layer_ids")


def _patch_vllm_config_module(vllm_cfg_mod: types.ModuleType) -> None:
    for attr_name in dir(vllm_cfg_mod):
        val = getattr(vllm_cfg_mod, attr_name, None)
        if isinstance(val, (set, frozenset)) and "Qwen4ExpForConditionalGeneration" in val:
            if _QWEN4_MOE_ARCH not in val:
                setattr(vllm_cfg_mod, attr_name, val | {_QWEN4_MOE_ARCH})

    vllm_config_cls = getattr(vllm_cfg_mod, "VllmConfig", None)
    if vllm_config_cls is not None and hasattr(vllm_config_cls, "_resolve_and_verify_engram_config"):
        orig_resolve = vllm_config_cls._resolve_and_verify_engram_config
        if not getattr(orig_resolve, "_qwen4_310p_patched", False):

            @functools.wraps(orig_resolve)
            def _patched_resolve_engram(self):
                mc = getattr(self, "model_config", None)
                spec = getattr(self, "speculative_config", None)
                target_mc = spec.target_model_config if (spec is not None and mc is spec.draft_model_config) else mc
                if (
                    target_mc is not None
                    and getattr(target_mc, "architecture", None) == _QWEN4_MOE_ARCH
                    and self.parallel_config.use_ubatching
                ):
                    raise ValueError("Qwen4 PLE does not support microbatching.")
                return orig_resolve(self)

            _patched_resolve_engram._qwen4_310p_patched = True  # type: ignore[attr-defined]
            vllm_config_cls._resolve_and_verify_engram_config = _patched_resolve_engram  # type: ignore[method-assign]


def _patch_model_config_map(model_cfg_mod: types.ModuleType) -> None:
    models_map = getattr(model_cfg_mod, "_MODELS", None)
    if models_map is None:
        models_map = getattr(model_cfg_mod, "MODELS_CONFIG_MAP", None)
    qwen4_cfg_cls = getattr(model_cfg_mod, "Qwen4ExpForConditionalGenerationConfig", None)
    if isinstance(models_map, dict) and qwen4_cfg_cls is not None:
        models_map.setdefault(_QWEN4_MOE_ARCH, qwen4_cfg_cls)


def _patch_vllm_registry(vllm_reg: types.ModuleType) -> None:
    mm_models = getattr(vllm_reg, "_MULTIMODAL_MODELS", None)
    if isinstance(mm_models, dict) and _QWEN4_MOE_ARCH not in mm_models:
        mm_models[_QWEN4_MOE_ARCH] = ("vllm.models.qwen4_exp", "Qwen4ExpForConditionalGeneration")
    registry = getattr(vllm_reg, "ModelRegistry", None)
    if registry is not None:
        registry.register_model(
            _QWEN4_MOE_ARCH,
            "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration",
        )


def _patch_ascend_models_register(ascend_models: types.ModuleType) -> None:
    orig_register = getattr(ascend_models, "register_model", None)
    if orig_register is None or getattr(orig_register, "_qwen4_310p_patched", False):
        return

    @functools.wraps(orig_register)
    def _patched_register_model():
        res = orig_register()
        from vllm import ModelRegistry

        ModelRegistry.register_model(
            _QWEN4_MOE_ARCH,
            "vllm_ascend.models.qwen4_exp:AscendQwen4ExpForConditionalGeneration",
        )
        return res

    _patched_register_model._qwen4_310p_patched = True  # type: ignore[attr-defined]
    ascend_models.register_model = _patched_register_model


def _patch_ascend_platform(ascend_platform: types.ModuleType) -> None:
    orig_validate = getattr(ascend_platform, "_validate_engram_config", None)
    if orig_validate is None or getattr(orig_validate, "_qwen4_310p_patched", False):
        return

    @functools.wraps(orig_validate)
    def _patched_validate_engram(vllm_config):
        engram_config = getattr(vllm_config, "engram_config", None)
        mc = vllm_config.model_config
        spec = vllm_config.speculative_config
        if spec is not None and mc is spec.draft_model_config:
            mc = spec.target_model_config
        if mc is not None and getattr(mc, "architecture", None) == _QWEN4_MOE_ARCH:
            if engram_config is not None:
                if getattr(engram_config, "disk_offload", False):
                    raise ValueError("Qwen PLE disk offload is not supported on Ascend")
                if engram_config.cpu_offload and (engram_config.embedding_across_dp or engram_config.use_thp):
                    raise ValueError("Qwen PLE UVA offload requires ETP=TP without THP")
            return
        return orig_validate(vllm_config)

    _patched_validate_engram._qwen4_310p_patched = True  # type: ignore[attr-defined]
    ascend_platform._validate_engram_config = _patched_validate_engram


def patch_qwen4_moe_config_and_registry(*, eager: bool = False) -> str:
    """Register ``qwen4_moe`` / ``Qwen4MoeForConditionalGeneration`` hooks."""
    hooks = (
        ("vllm.transformers_utils.config", _patch_hf_config_parser),
        ("vllm.config.engram", _patch_engram_module),
        ("vllm.config.vllm", _patch_vllm_config_module),
        ("vllm.model_executor.models.config", _patch_model_config_map),
        ("vllm.model_executor.models.registry", _patch_vllm_registry),
        ("vllm_ascend.models", _patch_ascend_models_register),
        ("vllm_ascend.platform", _patch_ascend_platform),
    )
    for mod_name, fn in hooks:
        _on_module_imported(mod_name, fn)
        if eager:
            try:
                fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("Eager config/registry patch for %s failed: %s", mod_name, exc)
    return "ok"


# ---------------------------------------------------------------------------
# 2. Pre-import Triton-free module shims & peer op installers
# ---------------------------------------------------------------------------


def _install_pre_import_triton_shims() -> None:
    """Prevent top-level ``import triton`` crashes when ``vllm_ascend.models.qwen4_exp`` loads.

    Only leaf Qwen4 Triton modules are inserted into ``sys.modules``; parent
    packages (``vllm_ascend.ops.triton``, etc.) are intentionally left intact so
    other 310P-safe modules under ``vllm_ascend.ops.triton.*`` (such as
    ``pcp_kv_cache``) still resolve normally from disk.
    """
    shim_specs: dict[str, tuple[str, ...]] = {
        "vllm_ascend.ops.triton.qwen4_exp.hc": (
            "grouped_gemma_rmsnorm",
            "hc_silu",
            "hc_gate_mix",
            "hc_combine",
            "hc_combine_norm",
            "combine_final",
        ),
        "vllm_ascend.ops.triton.qwen4_exp.ple_lookup": (
            "lookup",
            "ple_host_lookup",
            "ple_lookup",
        ),
        "vllm_ascend.ops.triton.qwen4_exp.ple_lookup_quantized": (
            "lookup_quantized",
            "ple_host_lookup_quantized",
            "ple_lookup_quantized",
        ),
        "vllm_ascend.ops.triton_ple": (
            "ple_conv_prefill",
            "ple_conv_decode",
            "ple_conv_spec",
        ),
        "vllm_ascend.ops.triton.linearnorm.qsa_rmsnorm_mrope": (
            "triton_qsa_rmsnorm_mrope",
            "triton_split_qkv_rmsnorm_mrope",
        ),
        "vllm_ascend.ops.triton.qwen4_exp.qsa": (
            "pack_qsa_group_indices_npu",
            "can_fuse_qsa_compress_norm_store",
            "qsa_compress_groups_with_ratio",
            "qsa_store_cache_rows",
            "qsa_select_paged_tokens",
            "qsa_sparse_paged_attention",
        ),
        "vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation": (
            "prepare_qsa_gbsa_inputs",
        ),
        "vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare": (
            "prepare_qsa_lightning_v2_inputs",
        ),
        "vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton": (
            "prepare_qsa_visible_lengths",
        ),
    }

    for mod_name, symbols in shim_specs.items():
        if mod_name in sys.modules:
            continue
        attrs = {sym: _unimplemented_triton_stub(mod_name, sym) for sym in symbols}
        _ensure_stub_module(mod_name, attrs)


def _bind_peer_exports_fallback(mod_short: str, mod: types.ModuleType) -> None:
    if mod_short == "hc_310p":
        target = _ensure_stub_module("vllm_ascend.ops.triton.qwen4_exp.hc")
        for sym in (
            "grouped_gemma_rmsnorm",
            "hc_silu",
            "hc_gate_mix",
            "hc_combine",
            "hc_combine_norm",
            "combine_final",
        ):
            if hasattr(mod, sym):
                setattr(target, sym, getattr(mod, sym))
    elif mod_short == "ple_310p":
        target_conv = _ensure_stub_module("vllm_ascend.ops.triton_ple")
        for sym in ("ple_conv_prefill", "ple_conv_decode", "ple_conv_spec"):
            if hasattr(mod, sym):
                setattr(target_conv, sym, getattr(mod, sym))
        target_lkp = _ensure_stub_module("vllm_ascend.ops.triton.qwen4_exp.ple_lookup")
        for sym in ("lookup", "ple_host_lookup", "ple_lookup"):
            if hasattr(mod, sym):
                setattr(target_lkp, sym, getattr(mod, sym))
        target_qlkp = _ensure_stub_module("vllm_ascend.ops.triton.qwen4_exp.ple_lookup_quantized")
        for sym in ("lookup_quantized", "ple_host_lookup_quantized", "ple_lookup_quantized"):
            if hasattr(mod, sym):
                setattr(target_qlkp, sym, getattr(mod, sym))
    elif mod_short == "qsa_310p":
        target_qsa = _ensure_stub_module("vllm_ascend.ops.triton.qwen4_exp.qsa")
        for sym in (
            "pack_qsa_group_indices_npu",
            "can_fuse_qsa_compress_norm_store",
            "qsa_compress_groups_with_ratio",
            "qsa_store_cache_rows",
            "qsa_select_paged_tokens",
            "qsa_sparse_paged_attention",
        ):
            if hasattr(mod, sym):
                setattr(target_qsa, sym, getattr(mod, sym))
        if hasattr(mod, "prepare_qsa_visible_lengths"):
            _ensure_stub_module(
                "vllm_ascend.ops.triton.qwen4_exp.prepare_qsa_visible_lengths_triton",
                {"prepare_qsa_visible_lengths": getattr(mod, "prepare_qsa_visible_lengths")},
            )


def _wire_peer_ops(*, strict_ops: bool = False) -> dict[str, str]:
    """Import and activate ``hc_310p``, ``ple_310p``, and ``qsa_310p`` patches."""
    results: dict[str, str] = {}
    peer_specs = (
        ("hc_310p", ("install_hc_310p_patches", "install_hc_310p", "patch_hc_310p", "install")),
        ("ple_310p", ("install_ple_310p_patches", "install_ple_310p", "patch_ple_310p", "install")),
        ("qsa_310p", ("install_qsa_310p_patches", "install_qsa_310p", "patch_qsa_310p", "install")),
    )
    for mod_short, entrypoints in peer_specs:
        mod = _import_peer_module(mod_short)
        if mod is None:
            msg = f"not_found:{mod_short}"
            if strict_ops:
                raise ModuleNotFoundError(f"Required 310P operator patch module {mod_short!r} not found.")
            logger.warning("Optional peer patch %s not found yet; leaving shims in place.", mod_short)
            results[mod_short] = msg
            continue

        # Call pre-import stub installer first if peer provides one (e.g. qsa_310p.install_qsa_triton_stubs)
        pre_fn = getattr(mod, f"install_{mod_short.split('_')[0]}_triton_stubs", None)
        if callable(pre_fn):
            pre_fn()

        called = False
        for fn_name in entrypoints:
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                fn()
                results[mod_short] = f"ok:{fn_name}"
                _WIRED_PEERS.add(mod_short)
                called = True
                break
        if not called:
            _bind_peer_exports_fallback(mod_short, mod)
            results[mod_short] = "ok:symbol_bind"
            _WIRED_PEERS.add(mod_short)

    # Ensure 910B-only cann_ops_transformer TextGatedResidual is disabled on 310P
    # both at __init__ and prepare_textgr_weights time (zero cann_ops_transformer import),
    # while preserving hc_310p._prepare_textgr_weights_310p (which caches gamma+1 buffers).
    hc_fused = sys.modules.get("vllm_ascend.models.qwen4_exp.hc_fused")
    if hc_fused is not None:
        cls = getattr(hc_fused, "AscendTextGatedResidual", None)
        if cls is not None:
            if getattr(cls.prepare_textgr_weights, "__name__", "") != "_prepare_textgr_weights_310p":
                cls.prepare_textgr_weights = lambda self: setattr(self, "_textgr_enabled", False)
            if not getattr(cls.__init__, "_qwen4_310p_disabled", False):
                orig_tgr_init = cls.__init__

                @functools.wraps(orig_tgr_init)
                def _disabled_tgr_init(self, *args, **kwargs):
                    orig_tgr_init(self, *args, **kwargs)
                    self._textgr_enabled = False

                _disabled_tgr_init._qwen4_310p_disabled = True  # type: ignore[attr-defined]
                cls.__init__ = _disabled_tgr_init

    return results


# ---------------------------------------------------------------------------
# 3. Upstream Qwen4Exp float16 compatibility on Ascend 310P3 (no hardware BF16)
# ---------------------------------------------------------------------------


def _patch_common_hc_fp16(common_hc: types.ModuleType) -> None:
    import torch

    hc_cfg_cls = getattr(common_hc, "HyperConnectionConfig", None)
    if hc_cfg_cls is None or getattr(hc_cfg_cls, "_qwen4_310p_fp16_patched", False):
        return
    orig_init = hc_cfg_cls.__init__

    @functools.wraps(orig_init)
    def _fp16_hc_cfg_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if getattr(self, "params_dtype", None) == torch.bfloat16:
            self.params_dtype = torch.float16

    hc_cfg_cls.__init__ = _fp16_hc_cfg_init
    hc_cfg_cls._qwen4_310p_fp16_patched = True


def _patch_common_qsa_indexer_fp16(common_qsa_idx: types.ModuleType) -> None:
    import torch

    idx_backend = getattr(common_qsa_idx, "QSAIndexerBackend", None)
    if idx_backend is not None:
        dtypes = list(getattr(idx_backend, "supported_dtypes", []))
        if torch.float16 not in dtypes:
            dtypes.insert(0, torch.float16)
            idx_backend.supported_dtypes = dtypes
        kv_dtypes = list(getattr(idx_backend, "supported_kv_cache_dtypes", []))
        if "float16" not in kv_dtypes:
            kv_dtypes.insert(0, "float16")
            idx_backend.supported_kv_cache_dtypes = kv_dtypes

    raw_cache_cls = getattr(common_qsa_idx, "QSARawKeyCache", None)
    if raw_cache_cls is not None and not getattr(raw_cache_cls.__init__, "_qwen4_310p_fp16_patched", False):
        orig_raw_init = raw_cache_cls.__init__

        @functools.wraps(orig_raw_init)
        def _fp16_raw_init(self, *args, **kwargs):
            if kwargs.get("dtype") == torch.bfloat16:
                kwargs["dtype"] = torch.float16
            return orig_raw_init(self, *args, **kwargs)

        _fp16_raw_init._qwen4_310p_fp16_patched = True  # type: ignore[attr-defined]
        raw_cache_cls.__init__ = _fp16_raw_init


def _patch_amd_qsa_fp16(amd_qsa: types.ModuleType) -> None:
    import torch

    cache_dtypes = getattr(amd_qsa, "_QSA_CACHE_DTYPES", None)
    if isinstance(cache_dtypes, tuple) and "float16" not in cache_dtypes:
        amd_qsa._QSA_CACHE_DTYPES = ("auto", "float16") + tuple(d for d in cache_dtypes if d != "auto")
    qsa_backend = getattr(amd_qsa, "Qwen4ExpQSABackend", None)
    if qsa_backend is not None:
        dtypes = list(getattr(qsa_backend, "supported_dtypes", []))
        if torch.float16 not in dtypes:
            dtypes.insert(0, torch.float16)
            qsa_backend.supported_dtypes = dtypes
        kv_dtypes = list(getattr(qsa_backend, "supported_kv_cache_dtypes", []))
        if "float16" not in kv_dtypes:
            kv_dtypes.insert(0, "float16")
            qsa_backend.supported_kv_cache_dtypes = kv_dtypes

    qsa_attn_cls = getattr(amd_qsa, "Qwen4ExpQSAAttention", None)
    if qsa_attn_cls is not None and not getattr(qsa_attn_cls.__init__, "_qwen4_310p_fp16_patched", False):
        orig_attn_init = qsa_attn_cls.__init__

        @functools.wraps(orig_attn_init)
        def _fp16_attn_init(self, *args, **kwargs):
            vllm_config = kwargs.get("vllm_config")
            mc = getattr(vllm_config, "model_config", None)
            saved_dtype = None
            if mc is not None and mc.dtype == torch.float16:
                saved_dtype = mc.dtype
                mc.dtype = torch.bfloat16
            try:
                orig_attn_init(self, *args, **kwargs)
            finally:
                if saved_dtype is not None:
                    mc.dtype = saved_dtype
            if getattr(self, "kv_cache_torch_dtype", None) == torch.bfloat16:
                self.kv_cache_torch_dtype = torch.float16

        _fp16_attn_init._qwen4_310p_fp16_patched = True  # type: ignore[attr-defined]
        qsa_attn_cls.__init__ = _fp16_attn_init


def _patch_amd_qsa_indexer_fp16(amd_qsa_idx: types.ModuleType) -> None:
    import torch

    indexer_cls = getattr(amd_qsa_idx, "QSAIndexer", None)
    if indexer_cls is None or getattr(indexer_cls.__init__, "_qwen4_310p_fp16_patched", False):
        return
    orig_idx_init = indexer_cls.__init__

    @functools.wraps(orig_idx_init)
    def _fp16_idx_init(self, *args, **kwargs):
        vllm_config = kwargs.get("vllm_config")
        mc = getattr(vllm_config, "model_config", None)
        saved_dtype = None
        if mc is not None and mc.dtype == torch.float16:
            saved_dtype = mc.dtype
            mc.dtype = torch.bfloat16
        try:
            orig_idx_init(self, *args, **kwargs)
        finally:
            if saved_dtype is not None:
                mc.dtype = saved_dtype
        if getattr(self, "indexer_dtype", None) == torch.bfloat16:
            self.indexer_dtype = torch.float16
        comp_cache = getattr(self, "compressed_key_cache", None)
        if comp_cache is not None and getattr(comp_cache, "dtype", None) == torch.bfloat16:
            comp_cache.dtype = torch.float16
        raw_cache = getattr(self, "raw_key_cache", None)
        if raw_cache is not None and getattr(raw_cache, "dtype", None) == torch.bfloat16:
            raw_cache.dtype = torch.float16

    _fp16_idx_init._qwen4_310p_fp16_patched = True  # type: ignore[attr-defined]
    indexer_cls.__init__ = _fp16_idx_init


def patch_qwen4_fp16_dtype_support(*, eager: bool = False) -> str:
    """Allow ``torch.float16`` throughout ``vllm.models.qwen4_exp`` on 310P."""
    hooks = (
        ("vllm.models.qwen4_exp.common.hyperconnection", _patch_common_hc_fp16),
        ("vllm.models.qwen4_exp.common.qsa_indexer", _patch_common_qsa_indexer_fp16),
        ("vllm.models.qwen4_exp.amd.qsa", _patch_amd_qsa_fp16),
        ("vllm.models.qwen4_exp.amd.qsa_indexer", _patch_amd_qsa_indexer_fp16),
    )
    for mod_name, fn in hooks:
        _on_module_imported(mod_name, fn)
        if eager:
            try:
                fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("Eager fp16 guard patch for %s failed: %s", mod_name, exc)
    return "ok"


# ---------------------------------------------------------------------------
# 4. Ascend 310P3 MRv2 ModelState & KV-cache allocation for Qwen4Exp
# ---------------------------------------------------------------------------


def _build_ascend_310p_qwen4_model_state_cls():
    """Construct ``Ascend310PQwen4ExpModelState`` (CPU-first, Triton-free)."""
    import numpy as np
    import torch
    from vllm.utils.platform_utils import is_pin_memory_available
    from vllm_ascend._310p.worker.v2.model_state import Ascend310PMambaHybridModelState

    class Ascend310PQwen4ExpModelState(Ascend310PMambaHybridModelState):
        """310P MRv2 model state for Qwen4Exp / Qwen4Moe.

        Inherits Triton-free 310P MRoPE, 310P sampler, and CPU-first Mamba state
        management from :class:`Ascend310PMambaHybridModelState`, and adds
        CPU-first PLE n-gram context preparation without 910B GBSA/Lightning
        input adapters.
        """

        def __init__(self, vllm_config, model, encoder_cache, device) -> None:
            super().__init__(vllm_config, model, encoder_cache, device)
            text_cfg = self.model_config.hf_text_config
            ple_ids = getattr(text_cfg, "ple_layer_ids", None)
            self.uses_ngram_embedding = bool(ple_ids)
            if not self.uses_ngram_embedding:
                self.ngram_context_len = 0
                self.ngram_eos_token_id = 0
                return

            self.ngram_context_len = int(getattr(text_cfg, "ngram_size", 3)) - 1
            if self.ngram_context_len <= 0:
                raise ValueError("N-gram embedding requires context length >= 1.")
            eos_id = getattr(text_cfg, "eos_token_id", 0)
            if isinstance(eos_id, (list, tuple)):
                eos_id = eos_id[0]
            self.ngram_eos_token_id = int(eos_id)

            pin = is_pin_memory_available()
            self._ple_ring_size = 4
            self._ple_ring_cursor = 0
            self._ngram_context_cpu_ring = [
                torch.full(
                    (self.max_num_reqs, self.ngram_context_len),
                    self.ngram_eos_token_id,
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=pin,
                )
                for _ in range(self._ple_ring_size)
            ]
            self._ngram_context_np_ring = [t.numpy() for t in self._ngram_context_cpu_ring]
            self._ngram_context_cpu = self._ngram_context_cpu_ring[0]
            self._ngram_context_np = self._ngram_context_np_ring[0]
            self.ngram_context = torch.full(
                (self.max_num_reqs, self.ngram_context_len),
                self.ngram_eos_token_id,
                dtype=torch.int32,
                device=self.device,
            )
            self._ple_qsl_cpu_ring = [
                torch.zeros(
                    self.max_num_reqs + 1,
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=pin,
                )
                for _ in range(self._ple_ring_size)
            ]
            self._ple_qsl_np_ring = [t.numpy() for t in self._ple_qsl_cpu_ring]
            self._ple_qsl_cpu = self._ple_qsl_cpu_ring[0]
            self._ple_qsl_np = self._ple_qsl_np_ring[0]
            self.ple_query_start_loc = torch.zeros(
                self.max_num_reqs + 1,
                dtype=torch.int32,
                device=self.device,
            )
            self._ple_h2d_events = (
                [torch.npu.Event() for _ in range(self._ple_ring_size)]
                if self.device.type == "npu"
                else None
            )
            self._ple_h2d_recorded = [False] * self._ple_ring_size

        def _acquire_ple_ring_slot(self) -> int:
            slot = self._ple_ring_cursor
            self._ple_ring_cursor = (slot + 1) % self._ple_ring_size
            if self._ple_h2d_events is not None and self._ple_h2d_recorded[slot]:
                self._ple_h2d_events[slot].synchronize()
                self._ple_h2d_recorded[slot] = False
            self._ngram_context_cpu = self._ngram_context_cpu_ring[slot]
            self._ngram_context_np = self._ngram_context_np_ring[slot]
            self._ple_qsl_cpu = self._ple_qsl_cpu_ring[slot]
            self._ple_qsl_np = self._ple_qsl_np_ring[slot]
            return slot

        def _record_ple_ring_slot(self, slot: int) -> None:
            if self._ple_h2d_events is not None and not torch.npu.is_current_stream_capturing():
                self._ple_h2d_events[slot].record()
                self._ple_h2d_recorded[slot] = True

        def _prepare_ngram_context_cpu(self, input_batch, req_states) -> torch.Tensor:
            num_reqs = int(input_batch.num_reqs)
            self._ngram_context_np.fill(self.ngram_eos_token_id)
            if num_reqs > 0:
                idx_mapping_np = input_batch.idx_mapping_np
                all_tokens_np = req_states.all_token_ids.np
                computed_np = req_states.num_computed_tokens_np
                ctx_len = self.ngram_context_len
                for batch_idx in range(num_reqs):
                    req_idx = int(idx_mapping_np[batch_idx])
                    if req_idx < 0:
                        continue
                    end_pos = int(computed_np[req_idx])
                    if end_pos <= 0:
                        continue
                    start_pos = end_pos - ctx_len
                    if start_pos >= 0:
                        self._ngram_context_np[batch_idx, :] = all_tokens_np[req_idx, start_pos:end_pos]
                    else:
                        valid = end_pos
                        self._ngram_context_np[batch_idx, ctx_len - valid :] = all_tokens_np[req_idx, :end_pos]
            self.ngram_context.copy_(self._ngram_context_cpu, non_blocking=True)
            return self.ngram_context

        def prepare_inputs(self, input_batch, req_states) -> dict[str, Any]:
            model_inputs = super().prepare_inputs(input_batch, req_states)
            if not self.uses_ngram_embedding:
                return model_inputs

            slot = self._acquire_ple_ring_slot()
            num_reqs_padded = int(input_batch.num_reqs_after_padding)
            qsl_np = input_batch.query_start_loc_np
            n_copy = min(num_reqs_padded + 1, int(qsl_np.shape[0]), int(self._ple_qsl_np.shape[0]))
            self._ple_qsl_np[:n_copy] = qsl_np[:n_copy]
            if n_copy < self._ple_qsl_np.shape[0]:
                self._ple_qsl_np[n_copy:] = int(input_batch.num_tokens)
            self.ple_query_start_loc.copy_(self._ple_qsl_cpu, non_blocking=True)

            ngram_ctx = self._prepare_ngram_context_cpu(input_batch, req_states)
            self._record_ple_ring_slot(slot)
            model_inputs.update(
                query_start_loc=self.ple_query_start_loc[: num_reqs_padded + 1],
                ngram_context=ngram_ctx,
            )
            return model_inputs

        def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
            model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
            if not self.uses_ngram_embedding:
                return model_inputs

            slot = self._acquire_ple_ring_slot()
            self._ple_qsl_np[0] = 0
            tokens_per_req, extra = divmod(int(num_tokens), int(num_reqs))
            q_lens = np.full(num_reqs, tokens_per_req, dtype=np.int32)
            if extra > 0:
                q_lens[-extra:] += 1
            self._ple_qsl_np[1 : num_reqs + 1] = np.cumsum(q_lens, dtype=np.int32)
            if num_reqs + 1 < self._ple_qsl_np.shape[0]:
                self._ple_qsl_np[num_reqs + 1 :] = int(num_tokens)
            self.ple_query_start_loc.copy_(self._ple_qsl_cpu, non_blocking=True)

            self._ngram_context_np.fill(self.ngram_eos_token_id)
            self.ngram_context.copy_(self._ngram_context_cpu, non_blocking=True)
            self._record_ple_ring_slot(slot)
            model_inputs.update(
                query_start_loc=self.ple_query_start_loc[: num_reqs + 1],
                ngram_context=self.ngram_context,
            )
            return model_inputs

        def initialize_spec_cpu_length_sync(self, runner: Any) -> None:
            del runner
            # PR #24091 audited for 310P: NPUModelRunner310V2 does NOT run the
            # 910B num_computed_tokens_event D2H snapshot; it updates CPU counts
            # directly in _post_update_cpu, which PLE _prepare_ngram_context_cpu
            # and GDN _align_mode rely on. Keep False on 310P.
            self._skip_spec_cpu_length_sync = False

        def can_skip_spec_cpu_length_sync(self) -> bool:
            return False

    return Ascend310PQwen4ExpModelState


def _patch_310p_model_runner_module(mr310_mod: types.ModuleType) -> None:
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.v1.kv_cache_interface import AttentionSpec, UniformTypeKVCacheSpecs
    from vllm_ascend._310p.attention.attention_v1 import AscendAttentionBackend310
    from vllm_ascend.models.qwen4_exp.cache_config import build_qwen4_kv_cache_layout
    from vllm_ascend.worker.v2.attn_utils import allocate_kv_cache_main

    runner_cls = mr310_mod.NPUModelRunner310V2

    if not getattr(runner_cls._adjust_kernel_block_sizes, "_qwen4_310p_patched", False):
        orig_adjust = runner_cls._adjust_kernel_block_sizes

        @functools.wraps(orig_adjust)
        def _patched_adjust_kernel_block_sizes(self, kv_cache_config) -> None:
            has_non_310p_attn = False
            for group_id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
                group_spec = kv_cache_group.kv_cache_spec
                specs = (
                    tuple(group_spec.kv_cache_specs.values())
                    if isinstance(group_spec, UniformTypeKVCacheSpecs)
                    else (group_spec,)
                )
                if not any(isinstance(spec, AttentionSpec) for spec in specs):
                    continue
                backend = self.attn_groups[group_id][0].backend
                if not issubclass(backend, AscendAttentionBackend310):
                    has_non_310p_attn = True
                    supported = backend.get_supported_kernel_block_sizes()
                    if supported and isinstance(supported[0], int):
                        self.kernel_block_sizes[group_id] = supported[0]
            if not has_non_310p_attn:
                orig_adjust(self, kv_cache_config)

        _patched_adjust_kernel_block_sizes._qwen4_310p_patched = True  # type: ignore[attr-defined]
        runner_cls._adjust_kernel_block_sizes = _patched_adjust_kernel_block_sizes

    if not getattr(runner_cls._allocate_kv_cache_tensors, "_qwen4_310p_patched", False):
        orig_alloc = runner_cls._allocate_kv_cache_tensors

        @functools.wraps(orig_alloc)
        def _patched_allocate_kv_cache_tensors(self, kv_cache_config, shared_layers):
            qwen4_layout = build_qwen4_kv_cache_layout(
                kv_cache_config.kv_cache_groups,
                kv_cache_config.num_blocks,
            )
            if qwen4_layout is None:
                return orig_alloc(self, kv_cache_config, shared_layers)

            if not hasattr(self, "_attn_kv_copy_params"):
                self._attn_kv_copy_params = []
            if not hasattr(self, "_attn_kv_storage_ptrs"):
                self._attn_kv_storage_ptrs = set()

            layout_resolver = getattr(self.cache_config, "get_resolved_kv_cache_layout", None)
            resolved_layout = layout_resolver() if callable(layout_resolver) else None
            with set_current_vllm_config(self.vllm_config):
                kv_caches = allocate_kv_cache_main(
                    kv_cache_config,
                    self.device,
                    resolved_layout,
                    self.kernel_block_sizes,
                )

            from vllm.v1.kv_cache_interface import MambaSpec

            layer_specs = {}
            layer_group_ids = {}
            for gid, grp in enumerate(kv_cache_config.kv_cache_groups):
                gspec = grp.kv_cache_spec
                for lname in grp.layer_names:
                    layer_specs[lname] = (
                        gspec.kv_cache_specs[lname] if isinstance(gspec, UniformTypeKVCacheSpecs) else gspec
                    )
                    layer_group_ids[lname] = gid

            # Ascend 310P C++ custom ops (`npu_causal_conv1d_310` and
            # `npu_recurrent_gated_delta_rule_310`) index slot `i` assuming
            # contiguous dim-0 stride and ignore `as_strided` gaps in Qwen4's
            # shared r1/r2 slab, silently corrupting GDN conv/SSM states on
            # decode step 1+. Materialize dedicated contiguous state buffers for
            # any non-contiguous MambaSpec (GDN/PLE) state tensor.
            contiguous_mamba_replaced = 0
            for lname, cache in list(kv_caches.items()):
                spec = layer_specs.get(lname)
                if isinstance(spec, MambaSpec):
                    if isinstance(cache, torch.Tensor) and not cache.is_contiguous():
                        kv_caches[lname] = torch.zeros(cache.shape, dtype=cache.dtype, device=cache.device)
                        contiguous_mamba_replaced += 1
                    elif isinstance(cache, (list, tuple)):
                        replaced_any = False
                        new_items = []
                        for t in cache:
                            if isinstance(t, torch.Tensor) and not t.is_contiguous():
                                new_items.append(torch.zeros(t.shape, dtype=t.dtype, device=t.device))
                                replaced_any = True
                                contiguous_mamba_replaced += 1
                            else:
                                new_items.append(t)
                        if replaced_any:
                            kv_caches[lname] = tuple(new_items) if isinstance(cache, tuple) else new_items
                    continue

                if (
                    isinstance(spec, AttentionSpec)
                    and isinstance(cache, tuple)
                    and len(cache) == 2
                    and isinstance(cache[0], torch.Tensor)
                ):
                    gid = layer_group_ids.get(lname, 0)
                    kbs = self.kernel_block_sizes[gid] if gid < len(self.kernel_block_sizes) else 128
                    bpk = max(1, (spec.block_size // kbs) if spec is not None else 1)
                    ptr = cache[0].untyped_storage().data_ptr() + cache[0].storage_offset()
                    if ptr not in self._attn_kv_storage_ptrs:
                        self._attn_kv_storage_ptrs.add(ptr)
                        self._attn_kv_copy_params.append((cache[0], cache[1], bpk))

            logger.info(
                "Allocated Qwen4Exp ND KV cache slabs on Ascend 310P "
                "(%d layers, %d blocks, %d contiguous Mamba state buffers).",
                len(kv_caches),
                kv_cache_config.num_blocks,
                contiguous_mamba_replaced,
            )
            return kv_caches

        _patched_allocate_kv_cache_tensors._qwen4_310p_patched = True  # type: ignore[attr-defined]
        runner_cls._allocate_kv_cache_tensors = _patched_allocate_kv_cache_tensors


def _patch_ascend_qwen4_model_module(ascend_qwen4_model: types.ModuleType) -> None:
    state_cls = _build_ascend_310p_qwen4_model_state_cls()
    for cls_name in ("AscendQwen4ExpForCausalLM", "AscendQwen4ExpForConditionalGeneration"):
        cls = getattr(ascend_qwen4_model, cls_name, None)
        if cls is not None:
            cls.get_model_state_cls = staticmethod(lambda _cls=state_cls: _cls)


def _patch_ascend_qwen4_model_state_module(ascend_qwen4_ms: types.ModuleType) -> None:
    ascend_qwen4_ms.AscendQwen4ExpModelState = _build_ascend_310p_qwen4_model_state_cls()


def _patch_310p_kv_block_zeroer_module(zeroer_mod: types.ModuleType) -> None:
    """Allow Qwen4 multi-tensor / single-tensor QSA/indexer KV caches in 310P zeroer
    with PR #24229 coalesced ``aclrtMemsetAsync`` fast path (toggled by ``QWEN4_KV_MEMSET_ASYNC=1``).
    """
    import ctypes
    import torch
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    zeroer_cls = getattr(zeroer_mod, "AscendKVBlockZeroer310", None)
    if zeroer_cls is None or getattr(zeroer_cls, "_qwen4_310p_patched", False):
        return

    _ACL_FORMAT_ND = 2
    _ACL_FORMAT_FRACTAL_NZ = 29
    _acl_memset_cache: list[Any] = [False, None]  # [initialized, fn]

    def _get_acl_memset():
        if _acl_memset_cache[0]:
            return _acl_memset_cache[1]
        _acl_memset_cache[0] = True
        if os.getenv("QWEN4_KV_MEMSET_ASYNC", "1") != "1":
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
        except (AttributeError, OSError) as exc:
            logger.warning("aclrtMemsetAsync unavailable; using slice zero_(): %s", exc)
            return None

    def _can_use_direct_memset(kv: torch.Tensor) -> tuple[bool, int, int]:
        """Return (eligible, base_ptr, block_bytes) only when dim-0 physical layout is proven contiguous."""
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

    def _init_meta_qwen4(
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

    def _zero_block_ids_qwen4(self, block_ids: list[int]) -> None:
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

    zeroer_cls.init_meta = _init_meta_qwen4
    zeroer_cls.zero_block_ids = _zero_block_ids_qwen4
    zeroer_cls._qwen4_310p_patched = True


def _patch_vllm_attention_metadata_module(meta_mod: types.ModuleType) -> None:
    """Replace Triton ``compute_token_to_req_indices`` with pure-torch_npu searchsorted."""
    import torch

    orig_fn = getattr(meta_mod, "compute_token_to_req_indices", None)
    if orig_fn is None or getattr(orig_fn, "_qwen4_310p_patched", False):
        return

    def _compute_token_to_req_indices_310p(
        query_start_loc: torch.Tensor,
        out: torch.Tensor,
        num_mapped_tokens: int,
        num_tokens: int,
    ) -> torch.Tensor:
        if num_tokens <= 0:
            return out[:0]
        num_reqs = int(query_start_loc.shape[0]) - 1
        device = query_start_loc.device
        # Use 32B-aligned int32 copy width (multiple of 8 elements) to avoid
        # Ascend 310P contiguous sub-slice DMA spill past the end of `out[:num_tokens]`.
        aligned = min(int(out.shape[0]), ((num_tokens + 7) // 8) * 8)
        tokens = torch.arange(aligned, device=device, dtype=query_start_loc.dtype)
        if num_reqs <= 0:
            req = torch.zeros_like(tokens, dtype=out.dtype)
        else:
            req = torch.searchsorted(query_start_loc[1:], tokens, right=True)
            req = req.clamp(max=num_reqs - 1).to(out.dtype)
            if num_mapped_tokens < aligned:
                req = torch.where(tokens < num_mapped_tokens, req, torch.zeros_like(req))
        out[:aligned].copy_(req)
        return out[:num_tokens]

    _compute_token_to_req_indices_310p._qwen4_310p_patched = True  # type: ignore[attr-defined]
    meta_mod.compute_token_to_req_indices = _compute_token_to_req_indices_310p


def patch_310p_model_runner_and_state(*, eager: bool = False) -> str:
    """Register 310P MRv2 runner & model state hooks."""
    hooks = (
        ("vllm.v1.attention.ops.metadata", _patch_vllm_attention_metadata_module),
        ("vllm_ascend._310p.kv_block_zeroer", _patch_310p_kv_block_zeroer_module),
        ("vllm_ascend._310p.worker.v2.model_runner", _patch_310p_model_runner_module),
        ("vllm_ascend.models.qwen4_exp.model", _patch_ascend_qwen4_model_module),
        ("vllm_ascend.models.qwen4_exp.model_state", _patch_ascend_qwen4_model_state_module),
    )
    for mod_name, fn in hooks:
        _on_module_imported(mod_name, fn)
        if eager:
            try:
                fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("Eager 310P runner/state patch for %s failed: %s", mod_name, exc)
    return "ok"


# ---------------------------------------------------------------------------
# 5. Lazy SHM HCCL & Frontend hook installers
# ---------------------------------------------------------------------------


def _register_shm_hccl_hooks(*, eager: bool = False) -> str:
    if os.getenv("QWEN4_DISABLE_SHM_HCCL", "0") == "1":
        return "disabled"

    def _apply(_mod=None):
        shm_mod = _import_peer_module("shm_hccl_v034_patch")
        if shm_mod is not None:
            shm_mod.install_shm_hccl_v034_patch()

    _on_module_imported("vllm_ascend.distributed.device_communicators.npu_communicator", _apply)
    _on_module_imported("vllm_ascend.patch.worker.patch_distributed", _apply)
    if eager:
        _apply()
    return "ok"


def _register_frontend_hooks(*, eager: bool = False) -> str:
    def _apply(_mod=None):
        fe_mod = _import_peer_module("qwen4_frontend_310p")
        if fe_mod is not None and hasattr(fe_mod, "apply_qwen4_frontend_patch"):
            fe_mod.apply_qwen4_frontend_patch()

    _on_module_imported("vllm.config", _apply)
    if eager:
        _apply()
    return "ok"


# ---------------------------------------------------------------------------
# 6. Unified entry point
# ---------------------------------------------------------------------------


def install_all(*, strict_ops: bool = False, eager: bool = False) -> dict[str, str]:
    """Install all Ascend 310P3 Qwen4 patches idempotently.

    When ``eager=False`` (the default used by ``sitecustomize.py``), hooks are
    installed via ``sys.meta_path`` so parent/API processes never initialize
    NPU devices before spawning workers. Pass ``eager=True`` in standalone tests
    or worker scripts to apply every patch immediately.
    """
    global _INSTALLED, _INSTALLED_STATUS
    if _INSTALLED and not strict_ops and not eager:
        return dict(_INSTALLED_STATUS)

    status: dict[str, str] = {}
    is_310p = _is_310p_runtime()

    # 1. Host-SHM HCCL bypass (deferred until worker imports NPUCommunicator/patch_distributed)
    status["shm_hccl"] = _register_shm_hccl_hooks(eager=eager)

    # 2. Pre-import Triton shims (pure Python, zero torch_npu import)
    if is_310p:
        _install_pre_import_triton_shims()
        status["triton_shims"] = "ok"
    else:
        status["triton_shims"] = "skipped_non_310p"

    # 3. Config, Engram, ModelRegistry backports
    status["config_registry"] = patch_qwen4_moe_config_and_registry(eager=eager)

    # 4. Qwen4 native frontend (tokenizer_mode, renderer, reasoning & tool parsers)
    status["frontend"] = _register_frontend_hooks(eager=eager)

    # 5. Relax bfloat16-only upstream guards on 310P
    if is_310p:
        status["fp16_guards"] = patch_qwen4_fp16_dtype_support(eager=eager)
    else:
        status["fp16_guards"] = "skipped_non_310p"

    # 6. Wire peer 310P operator replacements (HC, PLE, QSA) when qwen4_exp loads (or eagerly)
    if is_310p:
        if eager:
            status.update(_wire_peer_ops(strict_ops=strict_ops))
        else:
            def _lazy_wire_peers(_mod):
                # Break upstream vllm_ascend circular import (ple_embedding ->
                # device_op -> ops.triton.pcp_kv_cache -> ops.__init__ -> device_op)
                # by ensuring vllm_ascend.ops is initialized before qwen4_exp.model loads.
                if "vllm_ascend.ops" not in sys.modules:
                    try:
                        importlib.import_module("vllm_ascend.ops")
                    except Exception as exc:
                        logger.warning("Pre-importing vllm_ascend.ops failed: %s", exc)
                _wire_peer_ops(strict_ops=strict_ops)

            _on_module_imported("vllm_ascend.models.qwen4_exp", _lazy_wire_peers)
            _get_hook_finder().register_pre("vllm_ascend.models.qwen4_exp.model", _lazy_wire_peers)
            _on_module_imported("vllm_ascend.models.qwen4_exp.hc_fused", _lazy_wire_peers)
            _on_module_imported("vllm_ascend.models.qwen4_exp.ple", _lazy_wire_peers)
            _on_module_imported("vllm_ascend.models.qwen4_exp.ple_embedding", _lazy_wire_peers)
            _on_module_imported("vllm_ascend.models.qwen4_exp.model", _lazy_wire_peers)
            status["peer_ops"] = "hooked"

    # 7. Patch NPUModelRunner310V2 & Ascend310PQwen4ExpModelState
    if is_310p:
        status["runner_310p"] = patch_310p_model_runner_and_state(eager=eager)

    # 8. Optional native Ascend C++ MoE/GDN fused kernels (zero premature torch import when eager=False!)
    if is_310p and os.getenv("QWEN4_MOE_GDN_ASCENDC", "1") == "1":
        def _apply_moe_gdn(_mod=None):
            mg_mod = _import_peer_module("moe_gdn_310p")
            if mg_mod is not None and hasattr(mg_mod, "install_moe_gdn_310p_patches"):
                mg_mod.install_moe_gdn_310p_patches(eager=False)

        if eager:
            mg_mod = _import_peer_module("moe_gdn_310p")
            if mg_mod is not None and hasattr(mg_mod, "install_moe_gdn_310p_patches"):
                status.update(mg_mod.install_moe_gdn_310p_patches(eager=True))
            else:
                status["moe_gdn_310p"] = "not_found"
        else:
            for target_mod in (
                "vllm_ascend._310p.attention.gdn_310",
                "vllm_ascend._310p.ops.layernorm",
                "vllm_ascend._310p.fused_moe.fused_moe",
            ):
                _on_module_imported(target_mod, _apply_moe_gdn)
            status["moe_gdn_310p"] = "hooked"

    _INSTALLED = True
    _INSTALLED_STATUS = status
    logger.debug("Registered Qwen4 310P patches (eager=%s): %s", eager, status)
    return dict(status)


__all__ = [
    "install_all",
    "patch_310p_model_runner_and_state",
    "patch_qwen4_fp16_dtype_support",
    "patch_qwen4_moe_config_and_registry",
]
