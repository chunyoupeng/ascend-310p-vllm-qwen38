# SPDX-License-Identifier: Apache-2.0
"""Independent opt-in for fused text QK/RoPE, output gate and RMSNorm.

Register through MUSE_GLIMMER_PLUGINS=muse_glimmer.csrc.vector_plugin.
Use only with the repository's Muse text overlay and TP4. Do not intercept
ViT, DFlash, global attention backend classes or torch_npu operators.

Default: accelerate captured decode only. The eager prefill path retains
native reduction order to keep per-token quantization bins stable. Set
MUSE_VECTOR_POLICY=norm for eager hidden RMSNorm only, or all for the
experimental fused QK/RoPE and gate prefill path as well.
"""


def _patch(module, *, decode_only=False, prefill_norm=False):
    import torch
    from . import dispatcher  # noqa: F401

    attn = module.MuseGlimmerAttention
    rms = module.MuseGlimmerRMSNorm
    original_forward = attn.forward
    original_rms = rms.forward

    def prefer_native(x):
        # Capture mode is independent of the prompt, its length and whether
        # logprobs were requested. All eager paths follow the same policy.
        return decode_only and (
            x.device.type != "npu" or not torch.npu.is_current_stream_capturing()
        )

    def forward(self, positions, hidden_states):
        if (
            prefer_native(hidden_states)
            or hidden_states.device.type != "npu"
            or hidden_states.dtype != torch.float16
            or hidden_states.ndim != 2
            or not len(hidden_states)
            or not self.use_qk_norm
            or (self.num_heads, self.num_kv_heads, self.head_dim) != (8, 1, 128)
        ):
            return original_forward(self, positions, hidden_states)
        cs = None
        if self.rotary_emb is not None:
            cache = getattr(self.rotary_emb, "cos_sin_cache", None)
            if (
                cache is None
                or cache.ndim != 2
                or cache.size(1) != 128
                or positions.numel() != len(hidden_states)
                or cache.device != positions.device
            ):
                return original_forward(self, positions, hidden_states)
            cs = cache.index_select(0, positions.reshape(-1)).half().contiguous()
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = torch.ops.muse_310p.qk(
            qkv.contiguous(), cs, self.scale_query_by, self.qk_norm.eps
        )
        y = self.attn(q, k, v)
        if self.use_output_gate:
            gate, _ = self.output_gate_proj(hidden_states)
            y = torch.ops.muse_310p.gate(y.contiguous(), gate.contiguous())
        return self.o_proj(y)[0]

    def norm(self, hidden_states):
        weight = self.weight
        if (
            (not prefill_norm and prefer_native(hidden_states))
            or hidden_states.device.type != "npu"
            or hidden_states.dtype != torch.float16
            or hidden_states.ndim != 2
            or hidden_states.size(1) != 6656
            or not len(hidden_states)
            or not hidden_states.is_contiguous()
            or (weight is not None and weight.dtype != torch.float16)
        ):
            return original_rms(self, hidden_states)
        return torch.ops.muse_310p.rms(
            hidden_states, weight, self.eps, self.weight_offset
        )

    attn.forward = forward
    rms.forward = norm


def install():
    from register_muse_glimmer_310p import on_module_imported

    import os

    policy = os.getenv("MUSE_VECTOR_POLICY", "decode")
    if policy not in ("all", "decode", "norm"):
        raise ValueError("MUSE_VECTOR_POLICY must be all, decode or norm")
    on_module_imported(
        "muse_glimmer_310p",
        lambda m: _patch(m, decode_only=policy != "all", prefill_norm=policy == "norm"),
    )
