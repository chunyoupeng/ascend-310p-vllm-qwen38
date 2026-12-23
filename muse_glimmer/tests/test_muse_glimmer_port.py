# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the 0.34 image. No cards, network or checkpoint required.

PYTHONPATH=muse_glimmer/patches MUSE_GLIMMER_310P_PATCHES=1 \
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q muse_glimmer/tests/test_muse_glimmer_port.py
"""

import json
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from vllm.model_executor.models import muse_glimmer as model
from vllm.transformers_utils.config import get_config
from vllm.transformers_utils.configs import (
    MuseGlimmerAssistantConfig,
    MuseGlimmerConfig,
    MuseGlimmerTextConfig,
)

import muse_glimmer_310p as port
from muse_swa_310p import paged_window


def test_spawn_startup_lazy_and_opt_in():
    for flag in ("0", "1"):
        env = dict(os.environ, MUSE_GLIMMER_310P_PATCHES=flag, MUSE_GLIMMER_PLUGINS="")
        script = f"""
import sys
assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules
assert ('register_muse_glimmer_310p' in sys.modules) == {flag == "1"}
"""
        subprocess.run([sys.executable, "-c", script], env=env, check=True)


def test_vllm_registry_round_trip(tmp_path):
    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "text_config": {
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
            "qk_scale_factor": 3.87,
            "max_position_embeddings": 1048576,
        },
        "vision_config": {"merge_size": 2},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    c = get_config(str(tmp_path), trust_remote_code=False)
    assert isinstance(c, MuseGlimmerConfig)
    assert c.text_config.max_position_embeddings == 1048576
    assert c.text_config.no_rope_layers == [1, 1, 1, 0] * 13
    assert c.vision_config.merge_size == c.vision_config.merge_kernel_size == 2
    assert (c.projector_hidden_size, c.out_hidden_size) == (4096, 6144)
    assert model.MuseGlimmerForConditionalGeneration is model.MuseGlimmerForCausalLM
    assert model.MuseGlimmerForCausalLM.supports_eagle3
    assert model.MuseGlimmerForCausalLM.get_placeholder_str("image", 0) == "<|patch|>"
    with pytest.raises(ValueError, match="Conflicting"):
        MuseGlimmerTextConfig(layer_rope_theta=[500000.0] * 52, no_rope_layers=[0] * 52)


def test_assistant_config():
    c = MuseGlimmerAssistantConfig(
        num_hidden_layers=5, sliding_window=2048, layer_types=["sliding_attention"] * 5
    )
    assert c.vocab_size == 202048 and c.sliding_window == 2048
    assert not c.dflash_config["causal"]


@pytest.mark.parametrize(
    "offset,weight,eps",
    [(0, False, 1e-5), (0, True, 1e-5), (1, True, 1e-8), (1, True, 1e-5)],
)
def test_reference_norm(offset, weight, eps):
    dim = 6656 if weight else 128
    norm = model.MuseGlimmerRMSNorm(dim, eps, weight, offset).half()
    x = torch.randn(4, dim).half()
    x[0].zero_()
    x[1].fill_(60000)
    x[2].mul_(1e-4)
    expected = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    if weight:
        norm.weight.data.normal_()
        expected *= norm.weight.float() + offset
    else:
        assert not list(norm.parameters())
    y = norm(x)
    assert torch.isfinite(y).all()
    assert torch.equal(y, expected.half())


def test_attention_tp4_and_gate(monkeypatch):
    torch.manual_seed(4)
    qkv = torch.randn(3, 1280).half()
    gate = torch.randn(3, 1024).half()
    captured = {}

    class MockAttention:
        def __init__(self, heads, dim, scale, **kwargs):
            assert (heads, dim, scale, kwargs["num_kv_heads"]) == (8, 128, 128**-0.5, 1)
            self.window = kwargs["per_layer_sliding_window"]
            self.cache = kwargs["cache_config"]
            self.impl = None

        def __call__(self, q, k, v):
            captured.update(q=q, k=k, v=v)
            return q

    def rope(dim, **kwargs):
        assert dim == 128 and kwargs["is_neox_style"]
        assert kwargs["rope_parameters"]["rope_theta"] == 500000
        return NS(
            cos_sin_cache=torch.cat((-torch.ones(3, 64), torch.zeros(3, 64)), dim=1)
        )

    def qkv_proj(hidden, head_size, q, kv, **kwargs):
        assert (hidden, head_size, q, kv) == (6656, 128, 32, 2)
        return lambda x: (qkv, None)

    monkeypatch.setattr(port, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(port, "QKVParallelLinear", qkv_proj)
    monkeypatch.setattr(
        port, "ColumnParallelLinear", lambda *a, **kw: lambda x: (gate, None)
    )
    monkeypatch.setattr(port, "RowParallelLinear", lambda *a, **kw: lambda x: (x, None))
    monkeypatch.setattr(port, "get_rope", rope)
    monkeypatch.setattr(port, "Attention", MockAttention)
    config = MuseGlimmerTextConfig(qk_scale_factor=3.87)
    cache = NS(sliding_window=2048)
    for index in range(52):
        a = model.MuseGlimmerAttention(
            config, cache_config=cache, prefix=f"model.layers.{index}.self_attn"
        )
        assert a.q_size == 1024 and a.kv_size == 128
        assert a.use_rope == (index % 4 != 3)
        assert a.attn.window == (2048 if a.use_rope else None)
        assert a.attn.cache.sliding_window == a.attn.window
        if index not in (0, 3):
            continue
        y = a(torch.arange(3), torch.empty(3, 6656))
        q, k, v = qkv.split([1024, 128, 128], dim=-1)

        def normalize(t):
            f = t.float().reshape(-1, 128)
            return (f * torch.rsqrt(f.square().mean(-1, True) + 1e-5)).half().view_as(t)

        sign = -1 if a.use_rope else 1
        assert torch.equal(captured["q"], sign * (normalize(q) * 3.87))
        assert torch.equal(captured["k"], sign * normalize(k))
        assert torch.equal(captured["v"], v)
        assert torch.equal(y, gate.sigmoid() * captured["q"])
    assert cache.sliding_window == 2048


def test_sandwich_and_logits(monkeypatch):
    class Pass(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()

        def forward(self, hidden_states, **kwargs):
            return hidden_states

    monkeypatch.setattr(model, "MuseGlimmerAttention", Pass)
    monkeypatch.setattr(model, "MuseGlimmerMLP", Pass)
    layer = model.MuseGlimmerDecoderLayer(MuseGlimmerTextConfig(hidden_size=16)).half()
    norms = [
        layer.input_layernorm,
        layer.post_attention_layernorm,
        layer.pre_feedforward_layernorm,
        layer.post_feedforward_layernorm,
    ]
    assert [n.eps for n in norms] == [1e-5, 1e-8] * 2
    assert all(n.weight_offset == 1 for n in norms)
    x = torch.randn(3, 16).half()
    y, residual = layer(torch.arange(3), x, None)
    expected = x + norms[1](norms[0](x))
    assert torch.equal(residual, expected)
    assert torch.equal(y, expected + norms[3](norms[2](expected)))
    logits = torch.linspace(-1e4, 1e4, 1024)
    ctx = NS(
        logits_processor=lambda head, x: x,
        lm_head=None,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
    )
    out = model.MuseGlimmerForCausalLM.compute_logits(ctx, logits)
    assert torch.equal(out, 20.0 * torch.tanh(logits * ctx.output_multiplier / 20.0))


@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("cached", [True, False])
def test_window_2048_noncontiguous_pages_and_mixed_batch(block, cached):
    torch.manual_seed(13)
    # One request crosses the boundary, another decodes at a much later page.
    dim, heads, window = 128, 8, 2048
    lengths, counts = [2177, 4807], [132, 1]
    n = sum(counts)
    tables = torch.randperm(160, dtype=torch.int32).view(2, 80)
    k, v = torch.randn(2, 160, dim // 16, block, 16)
    q = torch.randn(n + 1, heads, dim)
    ref, tails = [], [[], []]
    offset = 0
    for row, (length, count) in enumerate(zip(lengths, counts)):
        dense = []
        for j, cache in enumerate((k, v)):
            x = cache[tables[row]].transpose(1, 2).reshape(-1, dim)[:length]
            tails[j].append(x[-count:])
            dense.append(x)
        for i in range(count):
            end = length - count + i + 1
            start = max(0, end - window)
            scores = (q[offset + i] @ dense[0][start:end].T) * dim**-0.5
            ref.append(scores.softmax(-1) @ dense[1][start:end])
        offset += count
    impl = NS(
        num_heads=heads,
        num_kv_heads=1,
        head_size=dim,
        scale=dim**-0.5,
        key_cache=k,
        value_cache=v,
        sliding_window=window,
    )
    meta = NS(
        seq_lens_list=lengths,
        actual_seq_lengths_q=[counts[0], n],
        block_tables=tables,
        num_actual_tokens=n,
    )
    current = [None, None] if cached else [torch.cat(t) for t in tails]
    result = paged_window(impl, q, *current, meta, torch.empty_like(q))
    torch.testing.assert_close(result[:n], torch.stack(ref), atol=1e-6, rtol=1e-5)
    assert not result[n].count_nonzero()


@pytest.mark.parametrize(
    "source,target,shard",
    [
        ("self_attn.gate_proj", "self_attn.output_gate_proj", None),
        ("self_attn.k_proj", "self_attn.qkv_proj", "k"),
        ("self_attn.v_proj", "self_attn.qkv_proj", "v"),
        ("self_attn.q_proj", "self_attn.qkv_proj", "q"),
        ("mlp.gate_proj", "mlp.gate_up_proj", 0),
        ("mlp.up_proj", "mlp.gate_up_proj", 1),
        ("post_attention_layernorm", "post_attention_layernorm", None),
    ],
)
def test_weight_map(source, target, shard):
    mapper = model.MuseGlimmerForCausalLM.hf_to_vllm_mapper
    for suffix in ("weight", "weight_scale", "weight_offset"):
        key = f"model.language_model.layers.2.{source}.{suffix}"
        assert mapper._map_name_with_shard(key) == (
            f"model.layers.2.{target}.{suffix}",
            shard,
        )


def test_neox_half_rotation_uses_gathered_positions():
    # Different dimensions across heads catch accidental GPT-J interleaving,
    # broadcasting Q's head count onto K, and rotating the NoPE layers.
    cos = torch.randn(21, 64).half()
    sin = torch.randn(21, 64).half()
    pos = torch.tensor([10, 2, 20, 1, 2])
    q, k = torch.randn(5, 1024).half(), torch.randn(5, 128).half()
    cache = NS(cos_sin_cache=torch.cat((cos, sin), dim=1))
    qout, kout = port._apply_neox(cache, pos, q, k)
    for src, dst in ((q, qout), (k, kout)):
        x = src.view(len(pos), -1, 128)
        rotated = torch.cat((-x[..., 64:], x[..., :64]), dim=-1)
        expected = x * cos[pos, None].repeat(1, 1, 2) + rotated * sin[pos, None].repeat(
            1, 1, 2
        )
        assert torch.equal(expected.reshape_as(src), dst)


def test_prompt_logprob_no_triton_mixed_slots():
    from vllm.v1.worker.gpu.sample import prompt_logprob as lp

    # Slot 2's 3-row continuation starts after a previous 2-token chunk;
    # slot 0 reaches max length. Final look-ahead is bounded and discarded.
    ids = lp.get_prompt_logprobs_token_ids(
        9,
        torch.tensor([0, 3, 9]),
        torch.tensor([2, 0]),
        torch.tensor([0, 0, 2]),
        torch.arange(18).reshape(3, 6),
    )
    assert ids.tolist() == [15, 16, 17, 1, 2, 3, 4, 5, 0]


@pytest.mark.parametrize("raw", [True, False])
def test_prompt_logprob_chunking_and_ties(raw):
    from vllm.v1.worker.gpu.sample import prompt_logprob as lp

    hidden = torch.randn(38, 104).half()
    hidden[0, :3] = 10.0
    ids = torch.arange(38)
    chosen, scores, ranks = lp.compute_prompt_logprobs_with_chunking(
        ids, hidden, lambda x: x, 3, "raw_logits" if raw else "raw_logprobs"
    )
    assert chosen.shape == (38, 4)
    assert torch.equal(chosen[:, 0].long(), ids)
    ref = hidden.float() if raw else hidden.float().log_softmax(-1)
    torch.testing.assert_close(ref.gather(1, chosen.long()), scores)
    assert torch.equal(ranks, (hidden >= hidden[ids, ids, None]).sum(-1))
    assert ranks[0] == 3


def test_reasoning_usage_counts_only_self_body_tokens():
    from vllm.reasoning.muse_glimmer_reasoning_parser import MuseGlimmerReasoningParser

    class Tokenizer:
        def get_vocab(self):
            return {"<|message|>": 1, "<|eom|>": 2, "<|start|>": 3, "<|eot|>": 4}

        def decode(self, ids):
            return {5: "assistant to=self", 6: "assistant to=user", 7: " to=tool"}[
                ids[0]
            ]

    parser = MuseGlimmerReasoningParser(Tokenizer())
    ids = [5, 1, 10, 11, 2, 3, 7, 1, 10, 2, 3, 6, 1, 11, 4]
    assert parser.count_reasoning_tokens(ids) == 2
    assert parser.count_reasoning_tokens(ids + [3, 5, 1, 10]) == 3
