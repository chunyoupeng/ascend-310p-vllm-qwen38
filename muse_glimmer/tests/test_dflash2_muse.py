# SPDX-License-Identifier: Apache-2.0
"""Offline tests: TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q ..."""

import json
import os
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from muse_glimmer.patches.dflash2 import dflash2_muse_310p as d
from muse_glimmer.patches.dflash2 import prefix_cache_muse_310p as pc
from muse_glimmer.patches.dflash2 import sampling_muse_310p as s


@pytest.fixture
def checkpoint(tmp_path):
    cfg = dict(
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
        rope_parameters={"rope_theta": 500000},
        layer_types=["sliding_attention"] * 5,
        dflash_config=dict(
            block_size=16,
            mask_token_id=201818,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_top_k=16,
            selector_rank=256,
            target_layer_ids=[1, 13, 25, 37, 49],
        ),
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path


def test_lazy():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
from muse_glimmer.patches.dflash2.dflash2_muse_310p import install_hooks
hooks=[]
install_hooks(lambda n,f: hooks.append((n,f)))
assert 'torch' not in sys.modules
assert 'torch_npu' not in sys.modules
assert len([n for n,f in hooks if n.endswith('model_runner')])==3""",
        ],
        check=True,
        env={**os.environ, "MUSE_GLIMMER_310P_PATCHES": "0"},
    )


@pytest.mark.parametrize(
    "key,val",
    [
        ("num_key_value_heads", 2),
        ("is_causal", True),
        ("sliding_window", 4096),
        ("layer_types", ["full_attention"] * 5),
    ],
)
def test_bad_config(checkpoint, key, val):
    path = checkpoint / "config.json"
    cfg = json.loads(path.read_text())
    cfg[key] = val
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match=key):
        d.load_config(checkpoint)


@pytest.mark.parametrize("width", [8, 16])
def test_slots_and_sparse_walk(checkpoint, width, monkeypatch):
    monkeypatch.setenv("MUSE_DFLASH2_BLOCK_SIZE", str(width))
    n = width - 1
    cfg = NS(
        speculative_config=NS(num_speculative_tokens=n),
        model_config=NS(enforce_eager=True),
    )
    spec = d.DFlash2SpeculatorMuse310P(cfg, "cpu", NS(max_num_reqs=4), str(checkpoint))
    assert spec.aux_hidden_state_layers == (2, 14, 26, 38, 50)
    assert spec.W == 2048 and spec.K == 16
    assert spec._q_ids_buf.shape == (4, width) and (spec._q_ids_buf == 201818).all()
    idx = torch.tensor([3, 1])
    ids = (
        torch.arange(16, dtype=torch.int32).view(1, 1, 16).expand(2, n, -1).contiguous()
    )
    scores = torch.randn(2, n, 16, 16, generator=torch.Generator().manual_seed(22))
    sampler = NS(
        _temperature_np=np.full(4, 0.6),
        _top_p_np=np.full(4, 0.95),
        _top_k_np=np.full(4, 20),
    )
    dt, dp, valid = spec._walk_selector_path_npu(
        ids, scores, idx.numpy(), sampler, np.zeros(2, dtype=bool)
    )
    assert (
        valid.tolist() == [1, 1] and (dp.gather(-1, dt.long().unsqueeze(-1)) > 0).all()
    )
    torch.testing.assert_close(dp.sum(-1), torch.ones_like(dp[..., 0]))
    spec._store_sparse_draft_probs(idx, ids, dp, dt, valid)
    batch = NS(
        num_reqs=2,
        idx_mapping_np=idx.numpy(),
        idx_mapping=idx,
        cu_num_logits_np=np.array([0, width, 2 * width]),
    )
    full = s._extract_sparse_draft_probs(spec, batch, 2 * width)
    assert isinstance(full, s.SparseDraftProbs)
    assert full.valid_mask.tolist() == ([1] * n + [0]) * 2
    assert full.draft_tokens.tolist() == dt[0].tolist() + [-1] + dt[1].tolist() + [-1]
    batch.cu_num_logits_np = np.array([0, 3, 4])
    mixed = s._extract_sparse_draft_probs(spec, batch, 4)
    assert mixed.valid_mask.tolist() == [1, 1, 0, 0]
    assert mixed.draft_tokens[:2].tolist() == dt[0, :2].tolist()
    spec._slot_req_id[3] = "reused"
    spec.add_request(3)
    assert spec._slot_req_id[3] is None
    assert spec._ring_columns(torch.tensor([2047, 2048, 100000, 200000])).tolist() == [
        2047,
        0,
        1696,
        1344,
    ]
    with pytest.raises(ValueError):
        d.load_config(checkpoint, 12)


@pytest.mark.parametrize("width", [8, 16])
def test_accept_identical(width):
    x = np.linspace(-4.0, 4.0, 40)
    params = dict(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
    )
    ids, probs = s.filter_target_logits_cpu(x, **params)
    emitted, num = s.lossless_sparse_reject_cpu_ref(
        np.tile(x, (width, 1)),
        np.full(width - 1, ids[0]),
        np.tile(ids, (width - 1, 1)),
        np.tile(probs, (width - 1, 1)),
        **params,
    )
    assert num == width - 1 and len(emitted) == width
    assert emitted[:num] == [ids[0]] * num


@pytest.mark.parametrize("top_k,top_p", [(0, 1.0), (20, 0.95)])
def test_rejection_distribution(top_k, top_p):
    x = np.array([6, 5, 3, 2, 1, -1], dtype=float)
    params = dict(
        temperature=0.6,
        top_p=top_p,
        top_k=top_k,
        output_multiplier=0.19611613513818404,
        final_logit_softcapping=20.0,
    )
    ids, probs = s.filter_target_logits_cpu(x, **params)
    expected = np.zeros_like(x)
    expected[ids] = probs
    rng = np.random.default_rng(17)
    draws = []
    for token in rng.choice([1, 5], size=5000, p=[0.8, 0.2]):
        emitted, _ = s.lossless_sparse_reject_cpu_ref(
            np.stack([x, x]),
            np.array([token]),
            np.array([[1, 5]]),
            np.array([[0.8, 0.2]]),
            **params,
            rng=rng,
        )
        draws.append(emitted[0])
    np.testing.assert_allclose(
        np.bincount(draws, minlength=len(x)) / len(draws), expected, atol=0.025
    )


def test_postprocess_once():
    x = torch.linspace(-150, 150, 202048).reshape(4, -1).half()
    mult = 0.19611613513818404
    local = s.apply_muse_logit_post(x.topk(20).values, mult, 20.0)
    torch.testing.assert_close(
        local, (20 * torch.tanh(x.float() * mult / 20)).topk(20).values
    )


@pytest.mark.parametrize("direct", ["0", "1"])
@pytest.mark.parametrize(
    "pairs", [[(0, 1), (1, 0)], [(0, 1), (1, 2)], [(0, 2), (1, 3)]]
)
def test_swa_global_cow(monkeypatch, direct, pairs):
    monkeypatch.setenv("MUSE_PREFIX_COW_DIRECT", direct)
    slab = torch.arange(2 * 4 * 2 * 8 * 64 * 16).reshape(2, 8, 8, 64, 16)
    before = slab.clone()
    copies = [NS(src_block_id=a, dst_block_id=b) for a, b in pairs]
    count = pc._copy_kv_cache_blocks_cyclic_safe(
        [slab], [(slab[0], slab[1], 2)], 4, copies
    )
    assert count == 2
    for src, dst in pairs:
        assert torch.equal(
            slab[:, dst * 2 : (dst + 1) * 2], before[:, src * 2 : (src + 1) * 2]
        )


def test_registry_inspection_only():
    calls = []
    module = NS(
        register_model=lambda: calls.append("existing"),
        ModelRegistry=NS(register_model=lambda *args: calls.append(args)),
    )
    d._use_upstream_inspector(module)
    module.register_model()
    assert calls == [
        "existing",
        (
            "DFlash2DraftModel",
            "vllm.model_executor.models.qwen3_dflash2:DFlash2Qwen3ForCausalLM",
        ),
    ]


def test_rejection_fallback_uses_live_device_ids():
    """Regression: CPU mirror is zero because MRv2 patches drafts on device."""

    class Reject:
        sampler = NS(_temperature_np=np.array([0.6]))

        def __call__(self, logits, batch, draft_logits):
            return batch.input_ids_cpu.tolist()

    s._patch_rejection_sampler_310p_fix(NS(RejectionSampler310V2=Reject))
    batch = NS(
        input_ids_cpu=torch.zeros(6, dtype=torch.int32),
        input_ids=torch.tensor([1, 4, 17, 35, 6, 7], dtype=torch.int32),
        logits_indices=torch.tensor([1, 2, 3]),
        logits_indices_np=np.array([1, 2, 3]),
        idx_mapping_np=np.array([0]),
    )
    assert Reject()(None, batch, None) == [0, 4, 17, 35, 0, 0]


def test_gumbel_support_boundaries():
    noise = torch.arange(15).reshape(3, 5).float()
    ids = torch.tensor([[0, 4, -10, 88], [2, -7, 8, 8], [0, 4, 7, -2]])
    mask = (ids >= 0) & (ids < 5)
    s._exclude_candidates(
        noise, ids.clamp(0, 4), mask, torch.tensor([True, True, False])
    )
    assert torch.isneginf(noise).nonzero().tolist() == [[0, 0], [0, 4], [1, 2]]
    assert noise[2].tolist() == list(range(10, 15))


def test_sampler_factory_restores_config_on_failure(checkpoint, monkeypatch):
    monkeypatch.setenv("DFLASH2_MODEL_DIR", str(checkpoint))
    spec = NS(method="dflash")

    class State:
        vllm_config = NS(speculative_config=spec)

        def custom_sampler(self, sampler):
            assert spec.method == "mtp"
            raise RuntimeError("factory")

    d._allow_dflash_sampler(NS(_Ascend310PModelStateMixin=State))
    with pytest.raises(RuntimeError, match="factory"):
        State().custom_sampler(None)
    assert spec.method == "dflash"


@pytest.mark.parametrize("boundary", [100000, 200000])
def test_draft_ring_restore_rejects_stale_nonce_and_different_tokens(
    boundary, monkeypatch
):
    from muse_glimmer.patches.dflash2 import draft_prefix_muse as history

    monkeypatch.setenv("MUSE_DFLASH2_PREFIX_SLOTS", "1")
    win = 2048
    tokens = np.arange(boundary + 4, dtype=np.int32)[None, :]
    state = NS(
        all_token_ids=NS(np=tokens),
        req_id_to_index={"new": 0},
        index_to_req_id={0: "new"},
        prompt_len=NS(np=[boundary + 4]),
    )
    pos = torch.arange(boundary - win, boundary, dtype=torch.int32).unsqueeze(0)
    pos[0, -1] = boundary + 1  # rejected speculative row must not be saved
    spec = NS(
        req_states=state,
        k_ring=torch.ones(1, 5, 2, win, 1),
        v_ring=torch.full((1, 5, 2, win, 1), 2.0),
        ring_pos=pos,
        W=win,
        max_slots=1,
        _slot_req_id=["new"],
        _ctx_start_cpu=[0],
        _ring_max_end_cpu=[0],
    )
    nonce = b"x" * 32
    history._save_slot_to_pool(spec, 0, boundary, nonce, max_written_pos=boundary + 2)
    batch = NS(
        num_reqs=1,
        req_ids=["new"],
        idx_mapping_np=[0],
        num_computed_tokens_np=[boundary],
        seq_lens_np=[boundary + 4],
        prefill_len_np=[boundary + 4],
        num_tokens=4,
    )

    def restore(identity):
        history.transfer(
            spec, batch, ("new", boundary, boundary + 4, None, identity), save=False
        )

    spec.k_ring.zero_()
    spec.v_ring.zero_()
    spec.ring_pos.fill_(-1)
    restore(b"z" * 32)
    assert not spec.k_ring.any()
    tokens[0, 5] = -1
    restore(nonce)
    assert not spec.k_ring.any()
    tokens[0, 5] = 5
    restore(nonce)
    assert torch.all(spec.k_ring[:, :, :, 2:-1] == 1)
    assert torch.all(spec.v_ring[:, :, :, 2:-1] == 2)
    assert (spec.ring_pos[0, [0, 1, -1]] == -1).all()
    history.reset_worker_pool(spec)
    spec.k_ring.zero_()
    restore(nonce)
    assert not spec.k_ring.any()


def test_atb_host_lengths_do_not_change_graph_metadata():
    class Impl:
        def forward_prefill_310(self, q, k, v, metadata, out):
            assert metadata.seq_lens.device.type == "cpu"
            return metadata.seq_lens.tolist()

    d._restore_host_prefill_lengths(NS(AscendAttentionBackendImpl310=Impl))
    device_lengths = NS(device=NS(type="npu"), cpu=lambda: torch.tensor([166, 17]))
    metadata = NS(seq_lens=device_lengths)
    assert Impl().forward_prefill_310(None, None, None, metadata, None) == [166, 17]
    assert metadata.seq_lens is device_lengths


@pytest.mark.parametrize("width", [8, 16])
def test_launcher_graph_sizes_and_g4_controls(tmp_path, width):
    import shutil
    from pathlib import Path

    source = Path(__file__).resolve().parents[1] / "scripts/run_muse_dflash2_310p.sh"
    launcher = tmp_path / "muse_glimmer/scripts" / source.name
    launcher.parent.mkdir(parents=True)
    shutil.copy(source, launcher)
    for file in [
        "quant_model_description.json",
        "model.safetensors",
        "muse_glimmer/patches/muse_kv_310p.py",
        "muse_glimmer/csrc/libdflash2_muse_ascendc_310p.so",
        "muse_glimmer/csrc/build/libmuse_mm.so",
        "muse_glimmer/csrc/build/libmuse_vector.so",
        "muse_glimmer/csrc/build/libcomm_muse.so",
        "muse_glimmer/csrc/build/libmuse_attention.so",
    ]:
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("stub")
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    docker.chmod(0o700)
    env = dict(
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        MODEL=str(tmp_path),
        ASSISTANT=str(tmp_path),
        CACHE=str(tmp_path / "cache"),
        MUSE_DFLASH2_BLOCK_SIZE=str(width),
        MUSE_DFLASH2_G4="1",
        MUSE_DFLASH2_MM="1",
        PREFIX="1",
        MUSE_KV_BYTES="4294967296",
    )
    args = subprocess.check_output(
        ["bash", str(launcher)], env=env, text=True
    ).splitlines()
    assert (
        args[args.index("--host") + 1] == "127.0.0.1"
        and args[args.index("--port") + 1] == "18004"
    )
    assert "--enable-prefix-caching" in args and "--no-async-scheduling" in args
    assert args[args.index("--kv-cache-memory-bytes") + 1] == "4294967296"
    flags = next(a for a in args if a.startswith("MUSE_GLIMMER_PLUGINS="))
    assert all(
        plugin in flags
        for plugin in [
            "dflash2",
            "numa_plugin",
            "vector_plugin",
            "mm_plugin",
            "muse_kv_310p",
        ]
    )
    assert (
        json.loads(args[args.index("--speculative-config") + 1])[
            "num_speculative_tokens"
        ]
        == width - 1
    )
    assert json.loads(args[args.index("--compilation-config") + 1]) == dict(
        mode=0,
        cudagraph_mode="FULL_DECODE_ONLY",
        cudagraph_capture_sizes=[width, 2 * width, 4 * width],
    )


def test_draft_prefix_finish_reuse_outside_inference_mode(monkeypatch):
    from muse_glimmer.patches.dflash2 import draft_prefix_muse as history

    monkeypatch.setenv("MUSE_DFLASH2_PREFIX_SLOTS", "1")
    win = 2048
    boundary = 4096
    tokens = np.arange(boundary + 4, dtype=np.int32)[None, :]
    state = NS(
        all_token_ids=NS(np=tokens),
        req_id_to_index={"r1": 0},
        index_to_req_id={0: "r1"},
        prompt_len=NS(np=[boundary + 4]),
    )
    with torch.inference_mode():
        k_ring = torch.ones(1, 5, 2, win, 1)
        v_ring = torch.full((1, 5, 2, win, 1), 2.0)
        ring_pos = torch.arange(boundary - win, boundary, dtype=torch.int32).unsqueeze(0)
        spec = NS(
            req_states=state,
            k_ring=k_ring,
            v_ring=v_ring,
            ring_pos=ring_pos,
            W=win,
            max_slots=1,
            _slot_req_id=["r1"],
            _ctx_start_cpu=[0],
            _ring_max_end_cpu=[boundary],
        )
        history._save_slot_to_pool(spec, 0, boundary, b"a" * 32)
    # Simulate exec_wrap consuming finish_tickets outside @torch.inference_mode()
    # when the 1-slot pool evicts and reuses the buffer allocated inside inference_mode().
    assert not torch.is_inference_mode_enabled()
    history.transfer_finish(spec, ("r1", boundary, b"b" * 32))
    _, _, kh, vh, ph = spec._draft_pool[b"b" * 32]
    assert not kh.is_inference() and not vh.is_inference() and not ph.is_inference()
    with torch.inference_mode():
        spec.k_ring.zero_()
        batch = NS(
            num_reqs=1,
            req_ids=["r1"],
            idx_mapping_np=[0],
            num_computed_tokens_np=[boundary],
            seq_lens_np=[boundary + 4],
            prefill_len_np=[boundary + 4],
            num_tokens=4,
        )
        history.transfer(spec, batch, ("r1", boundary, boundary + 4, None, b"b" * 32), save=False)
        assert torch.all(spec.k_ring == 1.0)
