# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer 1.5 DFlash-2 for the 310P v0.34 Worker V2 runner.

Reuse the repository's block-diffusion model, ring cache, TP-sharded linear
loader and ACLGraph implementation, but bind them to this plugin's private
module namespace. In particular the proposal and verifier MUST share the
same SparseDraftProbs class, RNGs and staging buffers. Patching the public
Qwen module would make behavior depend on import order in another plugin.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
from pathlib import Path

from . import sampling_muse_310p as sampling
from .prefix_cache_muse_310p import install_prefix_cache_muse_310p_patches

logger = logging.getLogger(__name__)
_INSTALLED = False
AUX_LAYERS = (2, 14, 26, 38, 50)


def load_config(model_dir, width=None):
    """Validate native checkpoint dimensions before any device allocation."""
    with (Path(model_dir) / "config.json").open() as f:
        cfg = json.load(f)
    expected = dict(
        architectures=["DFlash2DraftModel"],
        hidden_size=6656,
        intermediate_size=19968,
        num_hidden_layers=5,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=202048,
        is_causal=False,
        sliding_window=2048,
        use_sliding_window=True,
        layer_types=["sliding_attention"] * 5,
    )
    expected_dc = dict(
        block_size=16,
        mask_token_id=201818,
        conv_kernel_size=2,
        conv_group_size=16,
        selector_top_k=16,
        selector_rank=256,
        target_layer_ids=[i - 1 for i in AUX_LAYERS],
    )
    dc = cfg.get("dflash_config", {})
    for data, required in [(cfg, expected), (dc, expected_dc)]:
        for key, value in required.items():
            if data.get(key) != value:
                raise ValueError(
                    f"Muse DFlash2: invalid {key}: expected {value}, got {data.get(key)}"
                )
    if cfg.get("rope_parameters", {}).get("rope_theta") != 500000:
        raise ValueError("Muse DFlash2 requires NEOX theta=500000")
    width = int(
        width if width is not None else os.getenv("MUSE_DFLASH2_BLOCK_SIZE", "16")
    )
    if width not in (8, 16):
        raise ValueError("MUSE_DFLASH2_BLOCK_SIZE must be 8 or 16")
    # Width 8 is an explicit short-block experiment, not a different checkpoint.
    dc["block_size"] = width
    return cfg


def _private_runner():
    source = importlib.util.find_spec("qwen38_v2.patches.dflash2_opt_27b")
    if source is None or source.origin is None:
        raise ImportError("Add the repository root to PYTHONPATH for DFlash2")
    spec = importlib.util.spec_from_file_location(__name__ + "._runner", source.origin)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._load_dflash2_config = load_config
    module.SparseDraftProbs = sampling.SparseDraftProbs
    module._get_req_cpu_rng = sampling._get_req_cpu_rng
    module._get_staging_ring = sampling._get_staging_ring
    module.get_dflash2_ascendc_lib = sampling.get_dflash2_muse_ascendc_lib
    return module


_runner = _private_runner()


class DFlash2ModelMuse310P(_runner.DFlash2ModelOpt310P):
    """FP16 shared embeddings/head; per-channel W8A8 or original BF16 files."""

    def __init__(self, model_dir, device, embed_tokens, lm_head, **kwargs):
        meta = Path(model_dir) / "quant_meta.json"
        if meta.exists():
            # Pre-quantized layers carry *.weight_scale. Use the same activation
            # and down-proj scale selection as the corresponding online mode.
            mode = {"attn_mlp": "selective", "mlp": "mlp"}[
                json.loads(meta.read_text())["assistant_mode"]
            ]
        else:
            mode = os.getenv("MUSE_DFLASH2_W8A8_MODE", "fp16")
        if mode not in ("fp16", "mlp", "selective"):
            raise ValueError(f"Invalid assistant W8A8 mode: {mode}")
        super().__init__(
            model_dir, device, embed_tokens, lm_head, w8a8_mode=mode, **kwargs
        )
        if self.tp_size != 4 or self.num_kv_heads != 2 or self.num_q_heads != 8:
            raise ValueError(
                "Muse DFlash2 requires TP4 (8 local query, 2 local KV heads)"
            )
        if self.asc_lib is None:
            raise RuntimeError(
                "Missing DFlash2 kernels; run bash muse_glimmer/csrc/build_dflash2_muse_310p.sh"
            )


class DFlash2SpeculatorMuse310P(_runner.DFlash2Speculator310P):
    def load_model(self, target_model):
        # The assistant consumes raw shared embeddings, not target.embed_norm.
        # Its own checkpoint controls its *proposal* scale. Only the verifier
        # uses the target output_multiplier + tanh cap, exactly once.
        super().load_model(target_model)
        target_model.set_aux_hidden_state_layers(AUX_LAYERS)
        if self.model.aux_hidden_state_layers != AUX_LAYERS:
            raise RuntimeError("Muse DFlash2 auxiliary layer mismatch")
        logger.info(
            "Muse DFlash2: aux=%s width=%d TP4 SWA=%d",
            AUX_LAYERS,
            self.block_size,
            self.W,
        )

    def add_request(self, req_index):
        # A reused request ID is not an identity witness, even on prefix hits.
        self._slot_req_id[req_index] = None

    def _init_flat_ring(self):
        import torch

        # Both widths occupy whole DMA blocks. Context graph input uses one
        # slot offset per row, including the anchor row.
        self._slot_bases = (
            (
                torch.arange(self.max_slots, device=self.device, dtype=torch.int32)
                * self.W
            )
            .view(-1, 1)
            .expand(-1, self.block_size)
            .contiguous()
        )
        heads = self.model.num_layers * self.model.num_kv_heads
        self._head_bases = (
            torch.arange(heads, device=self.device, dtype=torch.int64) * self.W
        ).view(-1, 1)


_runner.DFlash2ModelOpt310P = DFlash2ModelMuse310P
_runner.DFlash2Speculator310P = DFlash2SpeculatorMuse310P


def _use_upstream_inspector(module):
    # The Ascend registration imports Kimi KDA -> fla_npu even for a Qwen3
    # assistant. The 310P image omits that unrelated dependency. Restore the
    # stock vLLM class for *metadata inspection only*: the actual drafter is
    # constructed by the MRv2 factory below, not via the GPU model loader.
    register = module.register_model

    def register_model():
        register()
        module.ModelRegistry.register_model(
            "DFlash2DraftModel",
            "vllm.model_executor.models.qwen3_dflash2:DFlash2Qwen3ForCausalLM",
        )

    module.register_model = register_model


def _allow_dflash_sampler(module):
    # The image checks method a second time in the *sampler* factory, after
    # NPUModelRunner310V2._validate_config. All it needs there is the same
    # 310P rejection sampler. Keep the scheduler and actual proposer on dflash.
    cls = module._Ascend310PModelStateMixin
    original = cls.custom_sampler

    def custom_sampler(self, sampler):
        config = getattr(self, "vllm_config", None)
        spec = getattr(config, "speculative_config", None)
        if getattr(
            spec, "method", None
        ) != "dflash" or not _runner._resolve_dflash2_model_dir(config):
            return original(self, sampler)
        spec.method = "mtp"
        try:
            return original(self, sampler)
        finally:
            spec.method = "dflash"

    cls.custom_sampler = custom_sampler


def _restore_host_prefill_lengths(module):
    # MRv2 speculation can hand the target's global PrefillNoCache phase a
    # device length vector. ATB SelfAttention requires hostData; never mutate
    # metadata reused by SWA/splitfuse or captured verification graphs.
    from copy import copy

    cls = module.AscendAttentionBackendImpl310
    original = cls.forward_prefill_310

    def prefill(self, query, key, value, attn_metadata, output):
        if attn_metadata.seq_lens.device.type != "cpu":
            attn_metadata = copy(attn_metadata)
            attn_metadata.seq_lens = attn_metadata.seq_lens.cpu()
        return original(self, query, key, value, attn_metadata, output)

    cls.forward_prefill_310 = prefill


def install_hooks(on_module_imported):
    global _INSTALLED
    if _INSTALLED:
        return
    on_module_imported("vllm_ascend.models", _use_upstream_inspector)
    on_module_imported(
        "vllm_ascend._310p.attention.attention_v1", _restore_host_prefill_lengths
    )
    on_module_imported("vllm_ascend._310p.worker.v2.model_state", _allow_dflash_sampler)
    if os.getenv("MUSE_DFLASH2_PREFIX_HISTORY") == "1":
        from . import draft_prefix_muse

        _runner._DRAFT_PREFIX = draft_prefix_muse
        draft_prefix_muse.install(on_module_imported)
    install_prefix_cache_muse_310p_patches(on_module_imported=on_module_imported)
    on_module_imported(
        "vllm_ascend.worker.v2.spec_decode", _runner._patch_init_speculator_dflash2_310p
    )
    on_module_imported(
        "vllm_ascend._310p.worker.v2.model_runner",
        _runner._patch_model_runner_dflash2_310p,
    )
    sampling.install_sampling_muse_310p_patches(on_module_imported=on_module_imported)
    _INSTALLED = True
