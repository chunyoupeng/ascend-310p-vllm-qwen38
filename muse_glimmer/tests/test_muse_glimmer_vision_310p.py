# SPDX-License-Identifier: Apache-2.0
"""Offline CPU unit tests for Muse Glimmer 1.5 30B ViT-G/14 310P3 patches & MM pipeline.

Runs inside ``vllm-ascend:v0.34.0rc1-310p`` CPU-only (no NPU cards, no 60 GB
checkpoint required):

    PYTHONPATH=muse_glimmer/patches:. MUSE_GLIMMER_310P_PATCHES=1 \\
      MUSE_GLIMMER_PLUGINS=muse_glimmer.mm.vit_310p \\
      TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m pytest -q \\
      muse_glimmer/tests/test_muse_glimmer_vision_310p.py
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from muse_glimmer.mm.vit_310p import (
    _shard_vision_mlps,
    compute_pixel_shuffle_permutation_cpu,
    compute_sparse_permutation_cpu,
    patch_mm_encoder_attention_310,
    patch_vision_encoder,
    run_attn_fp16_safe_fp32,
    run_mlp_fp16_safe_fp32,
    tail_overlaps_encoder_inputs,
)


# ---------------------------------------------------------------------------
# 1. Lazy plugin startup check (MUST NOT import torch at import time)
# ---------------------------------------------------------------------------


def test_tp_mlp_reassembles_dense_and_preserves_tail(monkeypatch):
    torch.manual_seed(7)
    fc, proj = nn.Linear(8, 16), nn.Linear(16, 8)
    x = torch.randn(13, 8)

    class Column(nn.Linear):
        def __init__(self, hidden, intermediate, *, bias, gather_output, prefix):
            assert not gather_output and prefix == 'vision.transformer.0.mlp.c_fc'
            super().__init__(hidden, intermediate // 4, bias)

        def forward(self, inputs):
            return super().forward(inputs), None

    class Row(nn.Linear):
        def __init__(self, intermediate, hidden, *, bias, input_is_parallel, prefix):
            assert input_is_parallel and prefix == 'vision.transformer.0.mlp.c_proj'
            super().__init__(intermediate // 4, hidden, bias)

        def forward(self, inputs):
            return super().forward(inputs), None

    monkeypatch.setitem(sys.modules, 'vllm.model_executor.layers.linear', NS(
        ColumnParallelLinear=Column, RowParallelLinear=Row,
    ))
    partials = []
    tail = [NS(mlp=object()), NS(mlp=object())]
    original = [b.mlp for b in tail]
    for rank in range(4):
        block = NS(mlp=NS(c_fc=fc), attn=NS(use_data_parallel=False))
        _shard_vision_mlps(NS(transformer=[block, *tail]), 'vision', 2)
        block.mlp.load_state_dict({
            'c_fc.weight': fc.weight.chunk(4)[rank],
            'c_fc.bias': fc.bias.chunk(4)[rank],
            'c_proj.weight': proj.weight.chunk(4, dim=1)[rank],
            'c_proj.bias': proj.bias if rank == 0 else torch.zeros_like(proj.bias),
        })
        partials.append(block.mlp(x))
    assert [b.mlp for b in tail] == original
    torch.testing.assert_close(sum(partials), proj(F.gelu(fc(x))))
    block.attn.use_data_parallel = True
    with pytest.raises(ValueError, match='tensor-parallel'):
        _shard_vision_mlps(NS(transformer=[block, *tail]), 'vision', 2)


def test_plugin_import_does_not_import_torch():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env = dict(os.environ)
    env["PYTHONPATH"] = repo_root
    script = """
import sys
import muse_glimmer.mm
import muse_glimmer.mm.vit_310p
assert 'torch' not in sys.modules, 'vit_310p eagerly imported torch!'
assert 'torch_npu' not in sys.modules, 'vit_310p eagerly imported torch_npu!'
"""
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


# ---------------------------------------------------------------------------
# 2. Layer 49 FP16 Overflow Reproduction & Exact Power-of-2 Cube Recovery
# ---------------------------------------------------------------------------


def test_layer49_fp16_overflow_repro_and_safe_mlp_recovery():
    """Reproduce Muse-Glimmer-1.5-30B Layer 49's 193K spike: naive FP16 overflows
    to Inf -> ln_post=NaN, while ``run_mlp_fp16_safe_fp32`` + FP32 ``ln_post``
    recovers exact FP32/BF16 parity with zero Inf/NaN.
    """
    torch.manual_seed(7)
    hidden, inter = 128, 512

    class _FakeMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.c_fc = nn.Linear(hidden, inter, bias=True)
            self.c_proj = nn.Linear(inter, hidden, bias=True)

        def forward(self, x):
            return self.c_proj(F.gelu(self.c_fc(x)))

    mlp_f32 = _FakeMLP()
    with torch.no_grad():
        # Construct realistic high-gain Layer 49 weights that spike c_proj output to ~195,000
        mlp_f32.c_fc.weight.normal_(0.0, 0.35)
        mlp_f32.c_fc.bias.fill_(15.0)
        mlp_f32.c_proj.weight.normal_(0.0, 0.5)
        mlp_f32.c_proj.weight[0, :].abs_()
        mlp_f32.c_proj.weight[0, :].mul_(25.0)
        mlp_f32.c_proj.bias.fill_(27.0)

    x_f32 = torch.randn(16, hidden, dtype=torch.float32) * 12.0 + 6.0
    ln_post = nn.LayerNorm(hidden, eps=1e-5)

    # FP32 reference: verify our synthetic layer genuinely spikes > 65,504 (like real Layer 49!)
    with torch.no_grad():
        ref_mlp = mlp_f32(x_f32)
        ref_res = x_f32 + ref_mlp
        assert ref_res.abs().max().item() > 80_000.0, "Test setup must exceed FP16 max 65504"
        ref_out = ln_post(ref_res)
        assert torch.isfinite(ref_out).all()

    # Naive FP16: MUST overflow to Inf and produce NaN after ln_post
    mlp_f16 = _FakeMLP()
    mlp_f16.load_state_dict(mlp_f32.state_dict())
    mlp_f16 = mlp_f16.to(torch.float16)
    with torch.no_grad():
        naive_mlp = mlp_f16(x_f32.to(torch.float16))
        naive_res = x_f32.to(torch.float16) + naive_mlp
        assert not torch.isfinite(naive_res).all(), "Naive FP16 should overflow at >65504"
        naive_ln = F.layer_norm(
            naive_res.float(), (hidden,), ln_post.weight.float(), ln_post.bias.float(), 1e-5
        )
        assert torch.isnan(naive_ln).any(), "Overflowing residual must corrupt ln_post with NaN"

    # Our dav-m200-safe power-of-2 scaled FP16 Cube + Vector FP32 path:
    with torch.no_grad():
        safe_mlp = run_mlp_fp16_safe_fp32(
            mlp_f16, x_f32, compute_dtype=torch.float16, fc_scale=8.0, proj_scale=16.0
        )
        safe_res = x_f32 + safe_mlp
        assert torch.isfinite(safe_res).all(), "Safe FP32 residual must have zero Inf/NaN"
        safe_out = F.layer_norm(
            safe_res, (hidden,), ln_post.weight.float(), ln_post.bias.float(), 1e-5
        )
        assert torch.isfinite(safe_out).all()
        cos = F.cosine_similarity(safe_out.reshape(-1), ref_out.reshape(-1), dim=0).item()
        max_err = (safe_out - ref_out).abs().max().item()
        assert cos > 0.9999, f"Expected cos > 0.9999, got {cos}"
        assert max_err < 0.02, f"Expected max_err < 0.02, got {max_err}"


def test_safe_attn_o_proj_bias_exact_identity():
    """Verify power-of-2 scaling around ``o_proj`` preserves exact bias semantics
    for both ``skip_bias_add=False`` (RowParallelLinear default) and ``skip_bias_add=True``.
    """
    torch.manual_seed(11)
    T, H, num_heads, head_dim = 12, 64, 4, 16

    class _RowLinear(nn.Module):
        def __init__(self, skip_bias_add: bool):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(H, H) * 0.2)
            self.bias = nn.Parameter(torch.randn(H) * 5.0)
            self.skip_bias_add = skip_bias_add

        def forward(self, x):
            y = F.linear(x, self.weight)
            if self.skip_bias_add:
                return y, self.bias
            return y + self.bias, None

    class _QKV(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(3 * H, H) * 0.1)

        def forward(self, x):
            return F.linear(x, self.w), None

    def _id_rope(x, c, s):
        return x

    def _sdpa(query, key, value, **kw):
        # query: [1, T, num_heads, head_dim]
        q = query.transpose(1, 2).float()
        k = key.transpose(1, 2).float()
        v = value.transpose(1, 2).float()
        att = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * (head_dim**-0.5), dim=-1)
        return torch.matmul(att, v).transpose(1, 2).to(query.dtype)

    for skip_bias in (False, True):
        attn = NS(
            num_heads=num_heads,
            head_dim=head_dim,
            qkv_proj=_QKV().to(torch.float16),
            o_proj=_RowLinear(skip_bias_add=skip_bias).to(torch.float16),
            apply_rotary_emb=_id_rope,
            attn=_sdpa,
        )
        x_f32 = torch.randn(T, H)
        cos = torch.ones(T, head_dim // 2)
        sin = torch.zeros(T, head_dim // 2)
        out_safe = run_attn_fp16_safe_fp32(
            attn, x_f32, cos, sin, None, None, None, compute_dtype=torch.float16, out_scale=16.0
        )
        out_unscaled = run_attn_fp16_safe_fp32(
            attn, x_f32, cos, sin, None, None, None, compute_dtype=torch.float16, out_scale=1.0
        )
        # When skip_bias_add=True, unscaled raw o_proj returns (y, bias) without adding bias,
        # whereas out_safe folds bias in FP32. Check exact match against full reference.
        expected = out_unscaled + (attn.o_proj.bias.float() if skip_bias else 0.0)
        assert (out_safe - expected).abs().max().item() < 1e-2


# ---------------------------------------------------------------------------
# 3. Sparse Window Permutation & Inverse Parity (square, non-square, odd 34x34)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gh,gw,bh,bw,expected_seqlens",
    [
        (32, 32, 32, 32, [1024]),
        (64, 64, 32, 32, [1024, 1024, 1024, 1024]),
        (34, 34, 32, 32, [1024, 64, 64, 4]),  # odd boundary window with seq_len=4!
        (74, 120, 32, 32, [1024, 1024, 1024, 768, 1024, 1024, 1024, 768, 320, 320, 320, 240]),
        (142, 28, 32, 32, [896, 896, 896, 896, 392]),
    ],
)
def test_sparse_permutation_exact_parity_with_reference(gh, gw, bh, bw, expected_seqlens):
    perm, inv, seqlens = compute_sparse_permutation_cpu(gh, gw, bh, bw)
    assert list(seqlens) == expected_seqlens
    assert sum(seqlens) == gh * gw
    assert len(perm) == len(inv) == gh * gw

    # Verify inverse is exact bijection
    x = torch.arange(gh * gw)
    p_t = torch.tensor(perm, dtype=torch.long)
    i_t = torch.tensor(inv, dtype=torch.long)
    assert torch.equal(x.index_select(0, p_t).index_select(0, i_t), x)

    # Compare against stock v0.34 F.pad(-1) reference algorithm
    ph = math.ceil(gh / bh) * bh
    pw = math.ceil(gw / bw) * bw
    ref = torch.arange(gh * gw).view(gh, gw)
    ref = F.pad(ref, (0, pw - gw, 0, ph - gh), value=-1).flatten()
    ref = ref.view(ph // bh, bh, pw // bw, bw).permute(0, 2, 1, 3).reshape(-1)
    ref_perm = ref[ref != -1]
    assert torch.equal(p_t, ref_perm)


# ---------------------------------------------------------------------------
# 4. Pixel Shuffle Permutation Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gh,gw,merge", [(4, 4, 2), (34, 34, 2), (74, 120, 2), (24, 42, 2)])
def test_pixel_shuffle_permutation_exact_parity(gh, gw, merge):
    perm = torch.tensor(compute_pixel_shuffle_permutation_cpu(gh, gw, merge), dtype=torch.long)
    ref = (
        torch.arange(gh * gw)
        .view(gh // merge, merge, gw // merge, merge)
        .permute(0, 2, 1, 3)
        .reshape(-1)
    )
    assert torch.equal(perm, ref)


# ---------------------------------------------------------------------------
# 5. Bilinear Position Embedding Parity vs F.grid_sample(align_corners=False, zeros)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gh,gw", [(32, 32), (64, 64), (34, 34), (24, 42), (74, 120)])
def test_chunked_pos_emb_matches_grid_sample_exactly(gh, gw, monkeypatch):
    """Verify patched chunked ``_get_pos_emb`` matches HF ``F.grid_sample``."""
    monkeypatch.setenv("MUSE_VIT_POS_EMB_CHUNK", "256")
    torch.manual_seed(3)
    H = 64
    ph, pw = 32, 32

    class _DummyEnc(nn.Module):
        def __init__(self, config, prefix=""):
            super().__init__()
            self.hidden_size = H
            self.pos_emb_height = ph
            self.pos_emb_width = pw
            self.head_dim = 16
            self.merge_size = 2
            self.positional_embedding_vlm = nn.Parameter(torch.randn(ph * pw, H))

        def _get_attention_metadata(self, seq_lens, device):
            return None, None, None

    fake_mod = NS(MuseGlimmerVisionEncoder=_DummyEnc)
    patch_vision_encoder(fake_mod)

    enc = _DummyEnc(NS(vision_config=NS(rope_parameters={"rope_theta": 10000.0})))
    got = enc._get_pos_emb(gh, gw, torch.device("cpu"))

    # Exact PyTorch F.grid_sample reference (align_corners=False, padding_mode="zeros")
    tbl = enc.positional_embedding_vlm.view(ph, pw, H).permute(2, 0, 1).unsqueeze(0)
    ys = (torch.arange(gh, dtype=torch.float32) + 0.5) * (2.0 / gh) - 1.0
    xs = (torch.arange(gw, dtype=torch.float32) + 0.5) * (2.0 / gw) - 1.0
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    ref = (
        F.grid_sample(tbl, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        .squeeze(0)
        .permute(1, 2, 0)
        .reshape(gh * gw, H)
    )
    assert (got - ref).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# 6. 2D Axial RoPE Parity with HF MuseGlimmerVisionRotaryEmbedding
# ---------------------------------------------------------------------------


def test_2d_rope_matches_hf_axial_layout():
    """Verify v0.34 patched ``_make_2d_rope`` matches HF flip(-1)+1 [freq_w, freq_h]."""
    head_dim = 96
    gh, gw = 6, 10
    theta = 10000.0

    class _DummyEnc(nn.Module):
        def __init__(self, config, prefix=""):
            super().__init__()
            self.head_dim = head_dim
            self.hidden_size = 1536
            self.pos_emb_height = 32
            self.pos_emb_width = 32
            self.merge_size = 2

        def _get_attention_metadata(self, seq_lens, device):
            return None, None, None

    fake_mod = NS(MuseGlimmerVisionEncoder=_DummyEnc)
    patch_vision_encoder(fake_mod)
    enc = _DummyEnc(NS(vision_config=NS(rope_parameters={"rope_theta": theta})))
    cos, sin = enc._make_2d_rope(gh, gw, torch.device("cpu"))
    assert cos.shape == (gh * gw, head_dim // 2)
    assert sin.shape == (gh * gw, head_dim // 2)

    # HF reference: position_ids = (h, w).flip(-1) + 1 = (w+1, h+1)
    spatial_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
    h_ids = torch.arange(gh).unsqueeze(1).expand(gh, gw).reshape(-1)
    w_ids = torch.arange(gw).unsqueeze(0).expand(gh, gw).reshape(-1)
    pos = torch.stack([h_ids, w_ids], dim=-1).flip(-1).float() + 1.0  # col0=w+1, col1=h+1
    freqs = pos[..., None] * inv_freq
    ref_freqs = torch.cat([freqs[:, 0], freqs[:, 1]], dim=-1)
    assert (cos - torch.cos(ref_freqs)).abs().max().item() < 1e-6
    assert (sin - torch.sin(ref_freqs)).abs().max().item() < 1e-6


# ---------------------------------------------------------------------------
# 7. AscendMMEncoderAttention310 Zero-D2H sequence_lengths Patch
# ---------------------------------------------------------------------------


def test_mm_encoder_attention_310_reuses_cpu_sequence_lengths(monkeypatch):
    """Verify patched ``AscendMMEncoderAttention310.forward_oot`` uses CPU
    ``sequence_lengths`` directly without touching ``cu_seqlens`` or D2H copies.
    """
    captured = {}

    class _FakeTorchNpu:
        @staticmethod
        def _npu_flash_attention_unpad_v2(
            *, query, key, value, seq_len, scale_value, num_heads, num_kv_heads, out, kernel_type
        ):
            captured["seq_len"] = seq_len
            captured["q_shape"] = tuple(query.shape)
            captured["kernel_type"] = kernel_type
            out.copy_(value)

    monkeypatch.setitem(sys.modules, "torch_npu", _FakeTorchNpu)

    class _FakeAttn310:
        def __init__(self):
            self.num_heads = 4
            self.num_kv_heads = 4
            self.head_size = 96
            self.enable_pad = True
            self.scale_value = 96.0**-0.5
            self.support_approximate_calculation = True

        def _reshape_qkv_to_3d(self, q, k, v, bsz, q_len, kv_len):
            return (
                q.view(bsz * q_len, self.num_heads, self.head_size),
                k.view(bsz * kv_len, self.num_kv_heads, self.head_size),
                v.view(bsz * kv_len, self.num_kv_heads, self.head_size),
            )

        def forward_oot(self, *a, **kw):
            raise RuntimeError("unpatched")

    fake_mod = NS(AscendMMEncoderAttention310=_FakeAttn310, MAX_PAD_SIZE=128)
    patch_mm_encoder_attention_310(fake_mod)

    attn = _FakeAttn310()
    q = torch.randn(1, 10, 4, 96, dtype=torch.float16)
    k = torch.randn(1, 10, 4, 96, dtype=torch.float16)
    v = torch.randn(1, 10, 4, 96, dtype=torch.float16)
    seq_lens = torch.tensor([6, 4], dtype=torch.int32, device="cpu")

    # Pass a poisoned cu_seqlens that would fail if touched!
    class _PoisonedCuSeqlens:
        device = NS(type="npu")

        def to(self, *a, **kw):
            raise AssertionError("Should not D2H cu_seqlens when CPU sequence_lengths is supplied!")

    out = attn.forward_oot(q, k, v, cu_seqlens=_PoisonedCuSeqlens(), sequence_lengths=seq_lens)
    assert out.shape == (1, 10, 4, 96)
    assert torch.equal(out, v)
    assert captured["seq_len"] is seq_lens
    assert captured["q_shape"] == (10, 4, 128)  # 96 padded to 128
    assert captured["kernel_type"] == 2


# ---------------------------------------------------------------------------
# 8. All 809 Vision/Adapter/Projection Keys Mapped by hf_to_vllm_mapper
# ---------------------------------------------------------------------------


def test_all_809_vision_checkpoint_keys_map_cleanly():
    """Verify every one of the 809 vision keys in Muse-Glimmer-1.5-30B maps to
    the exact v0.34 ``MuseGlimmerForCausalLM`` parameter name & shard id.
    """
    from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM

    mapper = MuseGlimmerForCausalLM.hf_to_vllm_mapper

    keys: list[str] = [
        "model.vision_tower.patch_embedder.patch_embedding.weight",
        "model.vision_tower.patch_embedder.position_embedding_table.weight",
        "model.vision_tower.ln_pre.weight",
        "model.vision_tower.ln_pre.bias",
        "model.vision_tower.ln_post.weight",
        "model.vision_tower.ln_post.bias",
        "model.vision_adapter.fc1.weight",
        "model.vision_adapter.fc2.weight",
        "model.vision_projection.weight",
    ]
    for i in range(50):
        for sub in (
            "attn.q_proj.weight",
            "attn.q_proj.bias",
            "attn.k_proj.weight",
            "attn.k_proj.bias",
            "attn.v_proj.weight",
            "attn.v_proj.bias",
            "attn.proj.weight",
            "attn.proj.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
        ):
            keys.append(f"model.vision_tower.layers.{i}.{sub}")
    assert len(keys) == 809

    mapped = {k: mapper._map_name_with_shard(k) for k in keys}
    assert mapped["model.vision_tower.patch_embedder.patch_embedding.weight"] == (
        "vision_encoder.conv1_linear.weight",
        None,
    )
    assert mapped["model.vision_tower.patch_embedder.position_embedding_table.weight"] == (
        "vision_encoder.positional_embedding_vlm",
        None,
    )
    assert mapped["model.vision_adapter.fc1.weight"] == ("vision_adapter.c_fc.weight", None)
    assert mapped["model.vision_adapter.fc2.weight"] == ("vision_adapter.c_proj.weight", None)
    assert mapped["model.vision_projection.weight"] == ("vision_projection.weight", None)
    assert mapped["model.vision_tower.layers.49.attn.q_proj.weight"] == (
        "vision_encoder.transformer.49.attn.qkv_proj.weight",
        "q",
    )
    assert mapped["model.vision_tower.layers.49.attn.k_proj.bias"] == (
        "vision_encoder.transformer.49.attn.qkv_proj.bias",
        "k",
    )
    assert mapped["model.vision_tower.layers.49.attn.proj.weight"] == (
        "vision_encoder.transformer.49.attn.o_proj.weight",
        None,
    )
    assert mapped["model.vision_tower.layers.49.mlp.fc1.weight"] == (
        "vision_encoder.transformer.49.mlp.c_fc.weight",
        None,
    )
    assert mapped["model.vision_tower.layers.49.mlp.fc2.bias"] == (
        "vision_encoder.transformer.49.mlp.c_proj.bias",
        None,
    )
    assert mapped["model.vision_tower.layers.49.norm2.weight"] == (
        "vision_encoder.transformer.49.ln_2.weight",
        None,
    )
    # Zero unmapped keys or leftover HF prefixes
    for orig, res in mapped.items():
        assert res is not None, f"Unexpectedly dropped {orig}"
        new_name, _ = res
        assert not new_name.startswith("model.vision_"), f"Prefix leaked on {orig} -> {new_name}"


# ---------------------------------------------------------------------------
# 9. Mid-Chunk Checkpoint MM Encoder Cache-Miss Guard (v12 regression)
# ---------------------------------------------------------------------------


def test_tail_overlaps_encoder_inputs_guard():
    sched = NS(is_encoder_decoder=False, num_prefill_lookahead=0)
    # Case 1: text-only request -> never overlaps
    assert not tail_overlaps_encoder_inputs(sched, NS(has_encoder_inputs=False), 35328, 35742)
    # Case 2: image starts inside tail [35328, 35742) -> MUST return True
    req_in = NS(
        has_encoder_inputs=True,
        mm_features=[NS(mm_position=NS(offset=35350, length=256))],
    )
    assert tail_overlaps_encoder_inputs(sched, req_in, 35328, 35742)
    # Case 3: image straddles boundary 35328 -> MUST return True
    req_straddle = NS(
        has_encoder_inputs=True,
        mm_features=[NS(mm_position=NS(offset=35200, length=256))],
    )
    assert tail_overlaps_encoder_inputs(sched, req_straddle, 35328, 35742)
    # Case 4: image ends strictly at 35328 -> safe to merge (False)
    req_before = NS(
        has_encoder_inputs=True,
        mm_features=[NS(mm_position=NS(offset=35072, length=256))],
    )
    assert not tail_overlaps_encoder_inputs(sched, req_before, 35328, 35742)
    # Case 5: missing mm_features -> fail-safe True
    assert tail_overlaps_encoder_inputs(
        sched, NS(has_encoder_inputs=True, mm_features=None), 35328, 35742
    )
    # Case 6: lookahead window reaches an image right after tail_end -> True
    sched_la = NS(is_encoder_decoder=False, num_prefill_lookahead=64)
    req_la = NS(
        has_encoder_inputs=True,
        mm_features=[NS(mm_position=NS(offset=35760, length=128))],
    )
    assert tail_overlaps_encoder_inputs(sched_la, req_la, 35328, 35742)


# ---------------------------------------------------------------------------
# 10. End-to-End Mini VisionEncoder Forward (FP16 Tail Spike -> Zero NaN)
# ---------------------------------------------------------------------------


def test_mini_vision_encoder_end_to_end_patched_forward(monkeypatch):
    """Run a 3-layer miniature ViT through the patched ``MuseGlimmerVisionEncoder.forward``
    with a forced >100K spike in the final layer and multi-group video + odd-window image.
    """
    monkeypatch.setenv("MUSE_VIT_SAFE_TAIL_LAYERS", "1")
    torch.manual_seed(19)
    H, inter, heads, hd = 32, 64, 4, 8
    patch_dim = 2 * 3 * 2 * 2

    class _FakeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads = heads
            self.head_dim = hd
            self.qkv_proj_l = nn.Linear(H, 3 * H, bias=True)
            self.o_proj_l = nn.Linear(H, H, bias=True)

        def qkv_proj(self, x):
            return self.qkv_proj_l(x), None

        @property
        def o_proj(self):
            outer = self

            class _Wrap:
                bias = outer.o_proj_l.bias

                def __call__(self, x):
                    return outer.o_proj_l(x), None

            return _Wrap()

        def apply_rotary_emb(self, x, cos, sin):
            # x: [2, T, heads, hd]
            xf = x.float()
            x1, x2 = xf.chunk(2, dim=-1)
            c = cos.unsqueeze(0).unsqueeze(2).float()
            s = sin.unsqueeze(0).unsqueeze(2).float()
            return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(x.dtype)

        def attn(self, query, key, value, cu_seqlens, max_seqlen, sequence_lengths):
            # Split by sequence_lengths and run exact SDPA
            outs = []
            off = 0
            for sl in sequence_lengths.tolist():
                q = query[:, off : off + sl].transpose(1, 2).float()
                k = key[:, off : off + sl].transpose(1, 2).float()
                v = value[:, off : off + sl].transpose(1, 2).float()
                p = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * (hd**-0.5), dim=-1)
                outs.append(torch.matmul(p, v).transpose(1, 2).to(query.dtype))
                off += sl
            return torch.cat(outs, dim=1)

        def forward(self, hidden_states, cos, sin, cu, msl, sls):
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.view(hidden_states.shape[0], 3, self.num_heads, self.head_dim).unbind(1)
            q, k = self.apply_rotary_emb(torch.stack([q, k]).contiguous(), cos, sin).unbind(0)
            out = self.attn(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), cu, msl, sls)
            out = out.reshape(hidden_states.shape[0], -1)
            y, _ = self.o_proj(out)
            return y

    class _FakeMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.c_fc = nn.Linear(H, inter, bias=True)
            self.c_proj = nn.Linear(inter, H, bias=True)

        def forward(self, x):
            return self.c_proj(F.gelu(self.c_fc(x)))

    class _FakeBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln_1 = nn.LayerNorm(H)
            self.attn = _FakeAttn()
            self.ln_2 = nn.LayerNorm(H)
            self.mlp = _FakeMLP()

        def forward(self, hs, cos, sin, cu, msl, sls):
            b, s, d = hs.shape
            f = hs.view(b * s, d)
            f = f + self.attn(self.ln_1(f), cos, sin, cu, msl, sls)
            f = f + self.mlp(self.ln_2(f))
            return f.view(b, s, d)

    class _MiniEnc(nn.Module):
        def __init__(self, config, prefix=""):
            super().__init__()
            self.hidden_size = H
            self.merge_size = 2
            self.pos_emb_height = 4
            self.pos_emb_width = 4
            self.head_dim = hd
            self.layer_types = ["window_attention", "window_attention", "full_attention"]
            self.conv1_linear = nn.Linear(patch_dim, H, bias=False)
            self.positional_embedding_vlm = nn.Parameter(torch.randn(16, H) * 0.1)
            self.ln_pre = nn.LayerNorm(H)
            self.transformer = nn.ModuleList([_FakeBlock() for _ in range(3)])
            self.ln_post = nn.LayerNorm(H)

        def _get_attention_metadata(self, seq_lens, device):
            return None, None, None

    fake_mod = NS(MuseGlimmerVisionEncoder=_MiniEnc)
    patch_vision_encoder(fake_mod)

    cfg = NS(vision_config=NS(rope_parameters={"rope_theta": 10000.0}))
    enc = _MiniEnc(cfg)
    # Inject Layer-49-style overflow spike (>100K) in last block's MLP!
    with torch.no_grad():
        last_mlp = enc.transformer[-1].mlp
        last_mlp.c_fc.weight.fill_(1.5)
        last_mlp.c_fc.bias.fill_(25.0)
        last_mlp.c_proj.weight.fill_(2.5)
        last_mlp.c_proj.bias.fill_(30.0)
        enc.transformer[-1].ln_2.weight.fill_(15.0)

    # Batch of 1 odd-window image (6x6 -> windows [16,8,8,4]) + 2-group video (4x4 each)
    grid_thw = torch.tensor([[1, 6, 6], [2, 4, 4]], dtype=torch.long)
    total_patches = 36 + 2 * 16
    pv = torch.randn(total_patches, patch_dim)

    enc_f32 = enc
    with torch.no_grad():
        out_f32 = enc_f32(pv, grid_thw)
        assert out_f32.shape == ((36 + 32) // 4, H * 4)
        assert torch.isfinite(out_f32).all()

    enc_f16 = _MiniEnc(cfg)
    enc_f16.load_state_dict(enc_f32.state_dict())
    enc_f16 = enc_f16.to(torch.float16)
    with torch.no_grad():
        out_f16 = enc_f16(pv.to(torch.float16), grid_thw)
        assert out_f16.shape == out_f32.shape
        assert out_f16.dtype == torch.float16
        assert torch.isfinite(out_f16).all(), "Patched FP16 VisionEncoder must NEVER emit Inf/NaN!"
        cos = F.cosine_similarity(out_f16.float().reshape(-1), out_f32.reshape(-1), dim=0).item()
        assert cos > 0.999, f"Expected FP16 vs FP32 cos > 0.999, got {cos}"

        # Verify temporal-group micro-batching (used to prevent 32K-token video OOM
        # on 21.5 GiB Ascend 310P3) produces bit-exact identical output.
        enc_f16._muse_max_patches_per_chunk = 32
        out_f16_chunked = enc_f16(pv.to(torch.float16), grid_thw)
        assert torch.equal(out_f16_chunked, out_f16), (
            f"Chunked ViT forward differed: max_abs={(out_f16_chunked - out_f16).abs().max().item()}"
        )
