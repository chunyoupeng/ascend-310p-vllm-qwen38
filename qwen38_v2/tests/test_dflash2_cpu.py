# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for the 310P DFlash2 host logic (no vLLM import)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from qwen38_v2.patches import dflash2_opt_27b as draft
from qwen38_v2.patches import gdn_ascendc_27b as gdn
from qwen38_v2.patches import sampling_27b_310p as sampling


def test_ragged_checkpoint_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gdn, "torch", torch)
    rows = torch.arange(30, dtype=torch.int32).view(3, 10)[:, :8]
    offsets = torch.tensor([0, 3, 3, 8])
    cache = {}
    cu, _, slots, lengths, accepted = gdn._get_cached_decode_meta(
        cache, rows, offsets, rows[:, 0], torch.tensor([6, 1, 2]), 8
    )
    assert lengths.tolist() == [3, 0, 5]
    assert accepted.tolist() == [6, 0, 2]
    assert slots.is_contiguous() and torch.equal(slots, rows)
    assert gdn._pack_state_rows(slots, cu, 8).tolist() == [0, 1, 2, 20, 21, 22, 23, 24]

    lib = Mock()
    launch = lib.launch_gdn_recurrent_decode_strided_fp16
    launch.return_value = 0
    monkeypatch.setattr(gdn, "get_gdn_27b_lib", lambda: lib)
    monkeypatch.setattr(gdn, "_current_npu_stream_ptr", lambda: 0)
    x = torch.empty(8, 1, 128)
    state = torch.empty(30, 1, 128, 128)
    for ids, width in [(slots, 8), (torch.arange(8, dtype=torch.int32), 0)]:
        gdn.gdn_recurrent_decode_ascendc(x, x, x, x, x, state, cu, ids, num_accepted_tokens=accepted)
        args = launch.call_args.args
        assert args[8] == ids.data_ptr()
        assert args[12:20] == (8, 3, 1, 1, 30, width, 1, 0)


def test_partial_prefill_preserves_seeded_stream() -> None:
    streams = [np.random.default_rng(757), np.random.default_rng(752)]
    temps = np.array([0.6, 0.6])
    for _ in range(13):
        a, s = sampling._draw_uniforms_cpu_batch(
            streams, temps, 2, 8, need_sample=True, chunked=np.array([1, 0])
        )
        assert not a[0].any() and not s[0].any()
        assert a[1].any() and s[1].any()
    a, s = sampling._draw_uniforms_cpu_batch(
        streams, temps, 2, 8, need_sample=True, chunked=np.zeros(2)
    )
    ref = np.random.default_rng(757).random((2, 8)).astype(np.float32)
    np.testing.assert_array_equal(np.stack((a[0], s[0])), ref)


def test_prefill_skips_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    class Runner:
        def sample(self, *_args):
            raise AssertionError('unexpected fallback')

    unexpected = Mock(side_effect=AssertionError("no TP communication during skipped sampling"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(
        get_tensor_model_parallel_rank=unexpected, get_tensor_model_parallel_world_size=unexpected,
        tensor_model_parallel_all_gather=unexpected,
    ))
    sampler = Mock()
    sampler._batch_max_num_logprobs.return_value = None
    for k in ('_use_penalty', '_use_allowed', '_use_logit_bias', '_use_bad_words'):
        setattr(sampler, k, np.zeros(2, dtype=bool))
    runner = Runner()
    runner.model = object()
    runner.sampler = sampler
    head = Mock(side_effect=AssertionError('unused projection'))
    monkeypatch.setattr(sampling, '_resolve_lm_head_and_logits_proc', lambda _: (head, None))
    monkeypatch.setattr(sampling, '_build_sampler_return_npu_non_spec', lambda _, ids, *_args: ids)
    sampling._patch_sharded_sample_27b_310p(SimpleNamespace(NPUModelRunner310V2=Runner))
    batch = SimpleNamespace(num_reqs=1, idx_mapping_np=np.array([1]), cu_num_logits_np=np.array([0, 1]),
                            num_draft_tokens=0, seq_lens_np=np.array([52736]), prefill_len_np=np.array([52757]))
    assert runner.sample(torch.empty(0), batch, None).tolist() == [[-1]]
    head.assert_not_called()


def test_speculators_config(tmp_path: Path) -> None:
    cfg = dict(speculators_model_type='dflash2', block_size=8, mask_token_id=248077,
               draft_vocab_size=248320, conv_kernel_size=2, conv_group_size=16,
               selector_rank=256, selector_top_k=16, aux_hidden_state_layer_ids=[5, 19, 33, 47, 61],
               speculators_config={'verifier': {'name_or_path': 'Qwen/Qwen3.8-27B'}},
               transformer_layer_config=dict(head_dim=256, num_attention_heads=20, num_key_value_heads=4))
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(cfg))
    parsed = draft._load_dflash2_config(tmp_path)
    assert parsed['head_dim'] == 256 and parsed['num_attention_heads'] == 20
    assert parsed['dflash_config']['mask_token_id'] == 248077
    assert parsed['dflash_config']['target_layer_ids'] == cfg['aux_hidden_state_layer_ids']
    assert parsed['vocab_size'] == 248320
    path.write_text(json.dumps(parsed))
    assert draft._load_dflash2_config(tmp_path) == parsed
    path.write_text(json.dumps(dict(cfg, block_size=16)))
    with pytest.raises(ValueError, match='8-token'):
        draft._load_dflash2_config(tmp_path)
    path.write_text(json.dumps(dict(cfg, sample_from_anchor=True)))
    with pytest.raises(ValueError, match='anchor'):
        draft._load_dflash2_config(tmp_path)


def _stub_spec() -> draft.DFlash2Speculator310P:
    spec = object.__new__(draft.DFlash2Speculator310P)
    spec.device = torch.device('cpu')
    spec.req_states = SimpleNamespace(draft_tokens=torch.zeros(16, 7, dtype=torch.int32))
    spec.model = Mock(vocab_size=248320, asc_lib=None)
    spec.num_spec_tokens = 7
    spec.W = 2048
    spec.max_slots = 16
    spec._slot_req_id = [None] * 16
    spec._ctx_start_cpu = np.zeros(16, dtype=np.int32)
    spec.K = 16
    spec._slot_is_prob = torch.zeros(16, 8, dtype=torch.int32)
    spec._slot_cand_ids = torch.zeros(16, 8, 16, dtype=torch.int32)
    spec._slot_draft_tokens = torch.full((16, 8), -1, dtype=torch.int32)
    spec._slot_draft_probs = torch.zeros(16, 8, 16)
    spec.k_ring = torch.zeros(16, 1, 1, spec.W, 1)
    spec.v_ring = torch.zeros_like(spec.k_ring)
    spec.ring_pos = torch.full((16, spec.W), -1, dtype=torch.int32)
    spec._q_offs = torch.arange(8, dtype=torch.int32).unsqueeze(0)
    spec._q_ids_buf = torch.full((16, 8), 248070, dtype=torch.int64)
    spec._meta_cpu = torch.zeros(2, 16, dtype=torch.int64)
    spec._meta_gpu = torch.zeros_like(spec._meta_cpu)
    spec._graphs_contig = {}
    spec._graphs_indexed = {}
    spec._graph_sizes = []
    spec._sampler_ref = None
    spec.enable_prob_draft = False
    return spec


@pytest.mark.parametrize(("slots", "counts"), [
    ([15], [8]), ([4, 5], [8, 8]), ([15, 4, 5], [8, 8, 8]), ([5, 4, 15], [1, 3, 8]),
])
def test_sparse_rows(slots: list[int], counts: list[int]) -> None:
    spec = _stub_spec()
    spec.enable_prob_draft = True
    idx = torch.tensor(slots)
    ids = torch.arange(len(slots) * 7 * 16, dtype=torch.int32).view(-1, 7, 16)
    probs = torch.softmax(ids.float(), dim=-1)
    tokens = ids[:, :, 3].contiguous()
    flags = (idx != 5).int()
    spec._store_sparse_draft_probs(idx, ids, probs, tokens, flags)
    batch = SimpleNamespace(num_reqs=len(slots), idx_mapping=idx, idx_mapping_np=idx.numpy(),
                            cu_num_logits_np=np.cumsum([0, *counts]))
    sp = spec.get_sparse_draft_probs(batch, sum(counts))
    assert sp is not None
    if slots in ([15], [4, 5]):
        assert sp.cand_ids.data_ptr() == spec._slot_cand_ids[slots[0]].data_ptr()
        assert sp.cand_probs.data_ptr() == spec._slot_draft_probs[slots[0]].data_ptr()
        assert sp.draft_tokens.data_ptr() == spec._slot_draft_tokens[slots[0]].data_ptr()
        assert sp.valid_mask.data_ptr() == spec._slot_is_prob[slots[0]].data_ptr()
    start = 0
    for i, count in enumerate(counts):
        bonus = start + count - 1
        assert torch.equal(sp.cand_ids[start:bonus], ids[i, :count-1])
        assert torch.equal(sp.cand_probs[start:bonus], probs[i, :count-1])
        assert torch.equal(sp.draft_tokens[start:bonus], tokens[i, :count-1])
        assert (sp.valid_mask[start:bonus] == flags[i]).all()
        assert sp.valid_mask[bonus] == 0 and sp.draft_tokens[bonus] == -1
        assert not sp.cand_ids[bonus].any() and not sp.cand_probs[bonus].any()
        start += count
    spec.reset_req_slot(slots[0])
    assert not spec._slot_is_prob[slots[0]].any()


def _propose(spec: draft.DFlash2Speculator310P, start: int, end: int, req: str) -> torch.Tensor:
    batch = SimpleNamespace(num_reqs=1, num_tokens=end-start, idx_mapping=torch.tensor([15]),
                            idx_mapping_np=np.array([15]), query_start_loc_np=np.array([0, end-start]),
                            query_start_loc=torch.tensor([0, end-start]), positions=torch.arange(start, end),
                            seq_lens_np=np.array([end]), prefill_len_np=np.array([52757]), req_ids=[req])
    return spec.propose(batch, None, None, None, [], torch.tensor([int(end >= 52757)]), torch.tensor([0]),
                        torch.arange(16), torch.zeros(16), None, None)


@pytest.mark.parametrize('enable_ctx_views', [False, True])
def test_prefill_preserves_ring_and_uses_correct_graph(enable_ctx_views: bool) -> None:
    spec = _stub_spec()
    spec.enable_ctx_views = enable_ctx_views
    commit = Mock()
    token = draft._ASYNC_DFLASH2_COMMIT.set(commit)
    try:
        skipped = _propose(spec, 0, 4096, 'cold')
        assert skipped.shape == (1, 7) and skipped.dtype == torch.int32
        spec.model.project_context_kv.assert_not_called()
        spec.model.forward_blocks.assert_not_called()
        commit.assert_called_once_with()
        assert draft._ASYNC_DFLASH2_COMMIT.get() is None
    finally:
        draft._ASYNC_DFLASH2_COMMIT.reset(token)

    def project(_aux, pos, token_indices):
        kv = pos.float().reshape(1, 1, -1, 1)
        return kv, -kv

    spec.model.project_context_kv.side_effect = project
    _propose(spec, 52224, 52736, 'warm')
    assert (spec.ring_pos[15] >= 0).sum().item() == 512
    spec.model.forward_blocks.assert_not_called()
    replay = Mock()
    spec._graphs_contig[1, 0] = {'graph': Mock()}
    spec._graphs_contig[1, 15] = dict(graph=replay, q_ids=torch.zeros(1, 8), q_pos=torch.zeros(1, 8),
                                      anchor_pos=torch.zeros(1, 1), ctx_start=torch.zeros(1, 1),
                                      anchor_tok=torch.zeros(1), cand_ids=torch.ones(1, 7, 16, dtype=torch.int32),
                                      scores=torch.zeros(1, 7, 16, 16))
    assert _propose(spec, 52736, 52757, 'warm').tolist() == [[1] * 7]
    replay.replay.assert_called_once_with()
    spec._graphs_contig[1, 0]['graph'].replay.assert_not_called()
    assert spec._graphs_contig[1, 15]['ctx_start'].item() == 52224
    assert (spec.ring_pos[15] >= 0).sum().item() == 533
    _propose(spec, 52736, 52757, 'reused')
    assert (spec.ring_pos[15] >= 0).sum().item() == 21
    assert spec._graphs_contig[1, 15]['ctx_start'].item() == 52736
    assert (spec.ring_pos[0] == -1).all()
