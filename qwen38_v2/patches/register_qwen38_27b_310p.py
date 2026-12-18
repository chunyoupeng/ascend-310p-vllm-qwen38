# SPDX-License-Identifier: Apache-2.0
"""Unified Ascend 310P3 registration & plugin hook registry for Qwen3.8-27B (v0.34.0rc1-310p).

Target container: ``quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`` (MRv2, Python 3.11,
no Triton, no hardware BF16, PCIe P2P disabled on KunLun 2280).

Responsibilities:
1. Re-entrancy-safe ``sys.meta_path`` post-import hook manager (``on_module_imported``,
   ``on_module_pre_imported``) — zero premature NPU init before ``multiprocessing.spawn``.
2. Core model & quantization compatibility patches for ``Qwen3.8-27B-w8a8-gdn-310p``:
   - ``AscendModelSlimConfig310.get_quant_method``: allow ``W8A8_DYNAMIC`` on
     ``ParallelLMHead`` (subclass of ``VocabParallelEmbedding``) via ``AscendEmbeddingMethod``.
   - ``AscendW8A8DynamicLinearMethod310.apply``: guard empty-batch ``x.shape[0] == 0``.
   - ``AscendUnquantizedEmbeddingMethod310``: optional load-time INT8 compression for
     ``embed_tokens`` (``QWEN38_INT8_EMBED=1``, saves ~318 MB HBM/card).
   - ``Qwen3_5ForConditionalGeneration``: expose ``set_aux_hidden_state_layers`` &
     ``get_eagle3_aux_hidden_state_layers`` delegating to ``self.language_model`` for DFlash2.
3. Core runtime & prefix-cache patch wiring:
   - ``runtime_27b_310p`` (SHMv7 HCCL bypass, Kunpeng-920 NUMA cpu_binding fix,
     ``NPUWorker310`` ``--kv-cache-memory-bytes`` fix, ``profile_run`` NaN guard,
     GemmaRMSNorm ``(1+w)`` precompute, DFlash2 MRv2 speculator + ``SparseDraftProbs``
     lossless rejection sampler + ``RejectionSampler310V2`` zeroed ``input_ids_cpu`` fix).
   - ``prefix_cache_27b_310p`` (cyclic-safe CoW slab dedup, Mamba align-mode fixes,
     coalesced ``aclrtMemsetAsync`` block zeroer).
4. Clean env-flag-toggleable Plugin Hook Registry so Track 2 (``gdn_ascendc_27b``),
   Track 3 (``dense_attn_ascendc_27b``), and Track 4 (``dflash2_opt_27b``,
   ``sampling_27b_310p``) plug straight in with zero merge conflicts!
"""

from __future__ import annotations

import functools
import gc
import importlib
import importlib.abc
import importlib.util
import logging
import os
import sys
import types
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_INSTALLED = False
_INSTALLED_STATUS: dict[str, str] = {}


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _import_peer_module(short_name: str) -> types.ModuleType | None:
    """Import a sibling patch module by package path or flat PYTHONPATH."""
    candidates = [
        f"qwen38_v2.patches.{short_name}",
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


# ---------------------------------------------------------------------------
# 0. Re-entrancy-safe post-import hook manager
# ---------------------------------------------------------------------------


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any, fullname: str, finder: "_PostImportFinder") -> None:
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


def on_module_imported(fullname: str, callback: Callable[[types.ModuleType], None]) -> None:
    """Invoke ``callback(module)`` immediately if loaded, else right after import."""
    _get_hook_finder().register(fullname, callback)


def on_module_pre_imported(fullname: str, callback: Callable[[types.ModuleType], None]) -> None:
    """Invoke ``callback(module)`` right before target module executes."""
    _get_hook_finder().register_pre(fullname, callback)


# ---------------------------------------------------------------------------
# 1. Core Qwen3.8-27B W8A8_DYNAMIC & Qwen3_5 compatibility patches
# ---------------------------------------------------------------------------


def _patch_modelslim_config_310p(mod: types.ModuleType) -> None:
    """Allow W8A8_DYNAMIC ParallelLMHead (VocabParallelEmbedding) on 310P v0.34."""
    cls = getattr(mod, "AscendModelSlimConfig310", None)
    if cls is None or getattr(cls, "_qwen38_310p_lmhead_patched", False):
        return

    orig_get_quant = cls.get_quant_method
    create_scheme = getattr(mod, "create_scheme_for_layer")
    get_quant_type = getattr(mod, "get_quant_type_for_layer")
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from vllm_ascend.quantization.method_adapters import AscendEmbeddingMethod

    @functools.wraps(orig_get_quant)
    def _patched_get_quant_method(self, layer, prefix: str):
        if isinstance(layer, VocabParallelEmbedding):
            vllm_config = get_current_vllm_config()
            model_type = vllm_config.model_config.hf_config.model_type
            self._update_packed_modules_mapping(model_type)
            mapped_prefix = self.quant_prefix_mapper(model_type, prefix)
            quant_type = get_quant_type(self.quant_description, mapped_prefix, self.packed_modules_mapping)
            if quant_type is not None:
                scheme = create_scheme(quant_type, mapped_prefix, "linear")
                logger.info(
                    "[qwen38_27b_310p] Using AscendEmbeddingMethod(%s) for %s (prefix=%s)",
                    quant_type,
                    type(layer).__name__,
                    mapped_prefix,
                )
                return AscendEmbeddingMethod(scheme)
        return orig_get_quant(self, layer, prefix)

    cls.get_quant_method = _patched_get_quant_method
    cls._qwen38_310p_lmhead_patched = True
    logger.info("[qwen38_27b_310p] Patched AscendModelSlimConfig310 for W8A8_DYNAMIC ParallelLMHead.")


def _patch_w8a8_dynamic_310p(mod: types.ModuleType) -> None:
    """Guard empty batch x.shape[0] == 0 on AscendW8A8DynamicLinearMethod310.apply."""
    cls = getattr(mod, "AscendW8A8DynamicLinearMethod310", None)
    if cls is None or getattr(cls, "_qwen38_310p_empty_guard_patched", False):
        return

    import torch

    orig_apply = cls.apply

    @functools.wraps(orig_apply)
    def _guarded_apply(self, layer, x, bias=None, tp_rank=0):
        if x.shape[0] == 0:
            return torch.empty((*x.shape[:-1], layer.weight_scale.shape[0]), dtype=x.dtype, device=x.device)
        return orig_apply(self, layer, x, bias=bias, tp_rank=tp_rank)

    cls.apply = _guarded_apply
    cls._qwen38_310p_empty_guard_patched = True


def _patch_vocab_parallel_embedding_310p(mod: types.ModuleType) -> None:
    """Optional load-time INT8 embed_tokens compression (saves ~318 MB HBM/card)."""
    if not _env_flag("QWEN38_INT8_EMBED", "1"):
        return
    cls = getattr(mod, "AscendUnquantizedEmbeddingMethod310", None)
    if cls is None or getattr(cls, "_qwen38_310p_int8_embed_patched", False):
        return

    import torch
    import torch.nn.functional as F
    from vllm_ascend.ops.vocab_parallel_embedding import AscendParallelLMHead
    from vllm_ascend.utils import maybe_trans_nz

    orig_proc = cls.process_weights_after_loading
    orig_apply = getattr(cls, "apply", None)

    @functools.wraps(orig_proc)
    def _proc_int8_embed(self, layer):
        if isinstance(layer, AscendParallelLMHead):
            layer.weight.data = maybe_trans_nz(layer.weight.data)
            layer.weight_nz = layer.weight
            return
        w = getattr(layer, "weight", None)
        if isinstance(w, torch.Tensor) and w.dtype == torch.float16 and w.shape[-1] % 2 == 0 and w.device.type == "npu":
            with torch.no_grad():
                w_data = w.data
                scale = (w_data.abs().amax(dim=-1, keepdim=True).to(torch.float32) / 127.0).clamp_(min=1e-8)
                w_i8 = torch.clamp(torch.round(w_data.to(torch.float32) / scale), -127, 127).to(torch.int8).contiguous()
                layer.weight_scale = torch.nn.Parameter(scale.to(torch.float16).contiguous(), requires_grad=False)
                # View int8 bytes as float16 [vocab, dim//2] so aclnnEmbedding works in Eager & NPUGraph.
                layer.weight = torch.nn.Parameter(w_i8.view(torch.float16), requires_grad=False)
                # Zero temporary buffers before returning to NPUCachingAllocator (prevents profile_run NaN).
                w_data.zero_()
                scale.zero_()
                del w_data, scale, w_i8
            gc.collect()
            torch.npu.empty_cache()
            return
        return orig_proc(self, layer)

    def _int8_embedding(self, layer, x):
        if hasattr(layer, "weight_scale"):
            raw = F.embedding(x, layer.weight)
            q = raw.view(torch.int8).view(*x.shape, layer.embedding_dim).to(layer.weight_scale.dtype)
            s = F.embedding(x, layer.weight_scale)
            return q * s
        return F.embedding(x, layer.weight)

    cls.process_weights_after_loading = _proc_int8_embed
    cls.embedding = _int8_embedding
    if callable(orig_apply):
        @functools.wraps(orig_apply)
        def _safe_apply(self, layer, x, bias=None):
            if not hasattr(layer, "weight_nz"):
                layer.weight_nz = maybe_trans_nz(layer.weight)
            return F.linear(x, layer.weight_nz, bias)

        cls.apply = _safe_apply
    cls._qwen38_310p_int8_embed_patched = True
    logger.info("[qwen38_27b_310p] Enabled INT8 load-time embed_tokens compression (saves ~318MB HBM/card).")


def _patch_qwen35_aux_hidden_states(mod: types.ModuleType) -> None:
    """Expose set_aux_hidden_state_layers on Qwen3_5ForConditionalGeneration for DFlash2."""
    for cls_name in ("Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"):
        cls = getattr(mod, cls_name, None)
        if cls is None or getattr(cls, "_qwen38_aux_patched", False):
            continue

        if not hasattr(cls, "set_aux_hidden_state_layers"):
            def _set_aux(self, layers: tuple[int, ...]) -> None:
                self.language_model.set_aux_hidden_state_layers(tuple(layers))

            cls.set_aux_hidden_state_layers = _set_aux

        if not hasattr(cls, "get_eagle3_aux_hidden_state_layers"):
            def _get_aux(self) -> tuple[int, ...]:
                return self.language_model.get_eagle3_aux_hidden_state_layers()

            cls.get_eagle3_aux_hidden_state_layers = _get_aux

        cls._qwen38_aux_patched = True


# ---------------------------------------------------------------------------
# 2. Clean Plugin Hook Registry for Track 2 / Track 3 / Track 4
# ---------------------------------------------------------------------------


@dataclass
class PluginSpec:
    """Declarative plugin descriptor for Track 2 / 3 / 4 optimization modules."""

    name: str
    module_short: str
    env_flag: str
    default_enabled: str = "1"
    target_modules: tuple[str, ...] = ()
    entrypoints: tuple[str, ...] = ()
    status: str = "uninitialized"
    loaded_modules: set[str] = field(default_factory=set)


_PLUGIN_REGISTRY: dict[str, PluginSpec] = {}


def register_plugin(spec: PluginSpec) -> None:
    """Register a toggleable optimization plugin."""
    _PLUGIN_REGISTRY[spec.name] = spec


def get_registered_plugins() -> dict[str, dict[str, Any]]:
    """Return a snapshot of all registered plugins and their current activation status."""
    return {
        name: {
            "module_short": p.module_short,
            "env_flag": p.env_flag,
            "enabled": _env_flag(p.env_flag, p.default_enabled),
            "target_modules": p.target_modules,
            "entrypoints": p.entrypoints,
            "status": p.status,
        }
        for name, p in _PLUGIN_REGISTRY.items()
    }


def _activate_plugin(spec: PluginSpec, *, eager: bool = False, strict: bool = False) -> str:
    if not _env_flag(spec.env_flag, spec.default_enabled):
        spec.status = "disabled"
        return spec.status

    def _invoke(_mod=None) -> str:
        if spec.status.startswith("ok:"):
            return spec.status
        mod = _import_peer_module(spec.module_short)
        if mod is None:
            spec.status = f"not_found:{spec.module_short}"
            if strict:
                raise ModuleNotFoundError(
                    f"Required plugin module {spec.module_short!r} for {spec.name!r} not found."
                )
            return spec.status
        for fn_name in spec.entrypoints:
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                try:
                    fn(eager=eager)
                except TypeError:
                    fn()
                spec.status = f"ok:{fn_name}"
                logger.info("[qwen38_27b_310p] Activated plugin %s via %s.%s()", spec.name, spec.module_short, fn_name)
                return spec.status
        spec.status = f"no_entrypoint:{spec.module_short}"
        return spec.status

    # All Track 2/3/4 plugin modules implement pure-stdlib lazy install_*_patches(eager=False)
    # that register their own sys.meta_path hooks with zero premature torch/torch_npu imports.
    # Invoking directly guarantees zero missed module import orders!
    return _invoke()


def _register_default_plugins() -> None:
    """Register Track 2, Track 3, and Track 4 plugin slots (zero merge conflicts)."""
    default_specs = (
        # Track 2: Native Ascend C++ GDN decode + prefill kernels (48 GDN layers!)
        PluginSpec(
            name="gdn_ascendc_27b",
            module_short="gdn_ascendc_27b",
            env_flag="QWEN38_GDN_ASCENDC",
            default_enabled="1",
            target_modules=(
                "vllm_ascend._310p.attention.gdn_310",
                "vllm_ascend._310p.ops.fla.gdn_310",
                "vllm_ascend._310p.ops.fla.chunk_gated_delta_rule",
                "vllm_ascend._310p.ops.fla.fused_gdn_gating",
                "vllm.model_executor.models.qwen3_5",
            ),
            entrypoints=(
                "install_gdn_ascendc_27b_patches",
                "install_gdn_ascendc_27b",
                "install",
            ),
        ),
        # Track 3: Native Ascend C++ Dense Full-Attn + MLP + GemmaRMSNorm/MRoPE/W8A8 kernels
        PluginSpec(
            name="dense_attn_ascendc_27b",
            module_short="dense_attn_ascendc_27b",
            env_flag="QWEN38_DENSE_ATTN_ASCENDC",
            default_enabled="1",
            target_modules=(
                "vllm_ascend._310p.attention.attention_v1",
                "vllm_ascend._310p.ops.layernorm",
                "vllm_ascend._310p.ops.rotary_embedding",
                "vllm_ascend._310p.quantization.methods.w8a8_dynamic",
                "vllm.model_executor.models.qwen3_5",
            ),
            entrypoints=(
                "install_dense_attn_ascendc_27b_patches",
                "install_dense_attn_ascendc_27b",
                "install",
            ),
        ),
        # Track 4A: DFlash2 5-layer drafter optimizations (selective W8A8, conv/norm, async overlap)
        PluginSpec(
            name="dflash2_opt_27b",
            module_short="dflash2_opt_27b",
            env_flag="QWEN38_DFLASH2_OPT",
            default_enabled="1",
            target_modules=(
                "vllm_ascend._310p.worker.v2.model_runner",
                "vllm_ascend.worker.v2.spec_decode",
            ),
            entrypoints=(
                "install_dflash2_opt_27b_patches",
                "install_dflash2_opt_27b",
                "install",
            ),
        ),
        # Track 4B: Native Ascend C++ SparseDraftProbs + non-greedy rejection sampling
        PluginSpec(
            name="sampling_27b_310p",
            module_short="sampling_27b_310p",
            env_flag="QWEN38_SAMPLING_27B",
            default_enabled="1",
            target_modules=(
                "vllm_ascend._310p.worker.v2.model_runner",
                "vllm_ascend._310p.worker.v2.rejection_sampler",
            ),
            entrypoints=(
                "install_sampling_27b_310p_patches",
                "install_sampling_27b_310p",
                "install",
            ),
        ),
    )
    for spec in default_specs:
        if spec.name not in _PLUGIN_REGISTRY:
            register_plugin(spec)


# ---------------------------------------------------------------------------
# 3. Unified installer
# ---------------------------------------------------------------------------


def install_all(*, strict_ops: bool = False, eager: bool = False) -> dict[str, str]:
    """Install all Ascend 310P3 Qwen3.8-27B patches & plugin hooks idempotently."""
    global _INSTALLED, _INSTALLED_STATUS
    if _INSTALLED and not strict_ops and not eager:
        return dict(_INSTALLED_STATUS)

    status: dict[str, str] = {}
    _register_default_plugins()

    # 1. Core Qwen3.8-27B W8A8_DYNAMIC & Qwen3_5 compatibility hooks
    core_hooks = (
        ("vllm_ascend._310p.quantization.modelslim_config", _patch_modelslim_config_310p),
        ("vllm_ascend._310p.quantization.methods.w8a8_dynamic", _patch_w8a8_dynamic_310p),
        ("vllm_ascend._310p.ops.vocab_parallel_embedding", _patch_vocab_parallel_embedding_310p),
        ("vllm.model_executor.models.qwen3_5", _patch_qwen35_aux_hidden_states),
    )
    for mod_name, fn in core_hooks:
        on_module_imported(mod_name, fn)
        if eager:
            try:
                fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("[qwen38_27b_310p] Eager core hook for %s failed: %s", mod_name, exc)
    status["core_qwen38_compat"] = "ok"

    # 1b. Optional Track 3 SHM-HCCL 27B env tuning (must run before NPUCommunicator init)
    if _env_flag("QWEN38_SHM_HCCL_27B_CONFIG", "1"):
        shm_cfg = _import_peer_module("shm_hccl_27b_config")
        if shm_cfg is not None and callable(getattr(shm_cfg, "apply_shm_hccl_27b_env", None)):
            shm_cfg.apply_shm_hccl_27b_env()
            status["shm_hccl_27b_config"] = "ok"

    # 2. Core runtime stack (SHMv7, cpu_binding, kv_cache_memory, NaN guard, DFlash2, RejectionSampler)
    if _env_flag("QWEN38_RUNTIME_27B_310P", "1"):
        rt_mod = _import_peer_module("runtime_27b_310p")
        if rt_mod is not None and hasattr(rt_mod, "install_runtime_27b_310p_patches"):
            status.update(rt_mod.install_runtime_27b_310p_patches(eager=eager))
        else:
            status["runtime_27b_310p"] = "not_found"
    else:
        status["runtime_27b_310p"] = "disabled"

    # 3. Prefix caching fixes (CoW slab dedup, Mamba align-mode PR #24705, aclrtMemsetAsync PR #24229)
    if _env_flag("QWEN38_PREFIX_CACHE_310P", "1"):
        pc_mod = _import_peer_module("prefix_cache_27b_310p")
        if pc_mod is not None and hasattr(pc_mod, "install_prefix_cache_27b_310p_patches"):
            status.update(pc_mod.install_prefix_cache_27b_310p_patches(eager=eager))
        else:
            status["prefix_cache_27b_310p"] = "not_found"
    else:
        status["prefix_cache_27b_310p"] = "disabled"

    # 4. Track 2 / Track 3 / Track 4 pluggable optimization modules
    for name, spec in _PLUGIN_REGISTRY.items():
        status[name] = _activate_plugin(spec, eager=eager, strict=strict_ops)

    if os.getenv("QWEN38_SPLIT_KV") == "1":
        split = _import_peer_module("v4_split_attn")
        if split is None:
            raise ModuleNotFoundError("QWEN38_SPLIT_KV=1 requires v4_split_attn.py")
        split.install(on_module_imported)
        status["v4_split_attn"] = "ok"

    if os.getenv("QWEN38_DDTREE") == "1":
        ddtree = _import_peer_module("ddtree_27b")
        if ddtree is None:
            raise ModuleNotFoundError("QWEN38_DDTREE=1 requires ddtree_27b.py")
        status["ddtree_27b"] = ddtree.install(on_module_imported)

    if os.getenv("QWEN38_HICACHE") == "1":
        hicache = _import_peer_module("hicache_27b_310p")
        if hicache is None:
            raise ModuleNotFoundError("QWEN38_HICACHE=1 requires hicache_27b_310p.py")
        hicache.install(on_module_imported)
        status["hicache_27b_310p"] = "ok"

    _INSTALLED = True
    _INSTALLED_STATUS = status
    logger.debug("[qwen38_27b_310p] Installed status (eager=%s): %s", eager, status)
    return dict(status)


def get_install_status() -> dict[str, str]:
    return dict(_INSTALLED_STATUS)


__all__ = [
    "PluginSpec",
    "get_install_status",
    "get_registered_plugins",
    "install_all",
    "on_module_imported",
    "on_module_pre_imported",
    "register_plugin",
]
