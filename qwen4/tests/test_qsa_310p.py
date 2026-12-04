# SPDX-License-Identifier: Apache-2.0
"""Unit and hardware verification tests for Ascend 310P3 QSA operators.

Compares ``qwen4/patches/qsa_310p.py`` directly against the gold-standard
mathematical references from upstream ``tests/models/qwen4_exp/test_qsa_reference.py``
across prefill, decode, multi-request variable ``seq_lens`` (100, 2048, 5000, 10000),
MTP multi-token query (``q_len=4``), MTP ``skip_topk`` index reuse, padded negative
indices, strided descriptor-backed KV caches, and ``NPUGraph`` capture/replay.

Run on ljsan2 ``/dev/davinci2`` ONLY:
    python3 qwen4/tests/test_qsa_310p.py
"""

from __future__ import annotations

import math
import os
import sys
import time
from types import SimpleNamespace

import torch

try:
    import torch_npu

    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch_npu.npu.config.allow_internal_format = False
    DEVICE = torch.device(os.environ.get("QSA_TEST_DEVICE", "npu:0"))
    if DEVICE.type == "npu" and DEVICE.index is not None:
        torch.npu.set_device(DEVICE.index)
    HAS_NPU = True
except ImportError:
    DEVICE = torch.device("cpu")
    HAS_NPU = False

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from qwen4.patches.qsa_310p import (  # noqa: E402
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    apply_qsa_rmsnorm_310p,
    apply_qsa_rope_310p,
    pack_qsa_group_indices_310p,
    prepare_qsa_gbsa_inputs_310p,
    prepare_qsa_visible_lengths_310p,
    qsa_compress_groups_with_ratio_310p,
    qsa_gbsa_attention_310p,
    qsa_rmsnorm_mrope_310p,
    qsa_select_paged_tokens_310p,
    qsa_store_cache_rows_310p,
    qsa_store_cache_rows_vllm_310p,
)


# ---------------------------------------------------------------------------
# Upstream gold-standard mathematical references (from test_qsa_reference.py)
# ---------------------------------------------------------------------------


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if af.norm().item() == 0.0 and bf.norm().item() == 0.0:
        return 1.0
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def _qsa_mqa_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_lengths: torch.Tensor,
) -> torch.Tensor:
    num_pages = k_cache.shape[0]
    page_size = k_cache.shape[1]
    rows = q.shape[0]
    max_blocks = page_table.shape[1] * page_size
    logits = torch.full((rows, max_blocks), float("-inf"), dtype=torch.float32, device=q.device)
    for r in range(rows):
        vis = int(visible_lengths[r].item())
        if vis <= 0:
            continue
        req = int(token_to_req[r].item())
        if req < 0 or req >= page_table.shape[0]:
            continue
        req_pages = page_table[req].long()
        n_p = min((vis + page_size - 1) // page_size, req_pages.shape[0])
        safe_p = req_pages[:n_p].clamp(0, num_pages - 1)
        keys = k_cache[safe_p, :, 0, :].reshape(n_p * page_size, -1)[:vis].float()
        scores = torch.einsum("hd,nd->nh", q[r].float(), keys)
        logits[r, :vis] = torch.relu(scores).sum(dim=-1) / math.sqrt(q.shape[-1])
    return logits


def _qsa_select_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
) -> torch.Tensor:
    rows = q.shape[0]
    block_topk = token_topk // compress_ratio
    row_seq_lens = torch.where(
        (token_to_req >= 0) & (token_to_req < sequence_lengths.shape[0]),
        sequence_lengths[token_to_req.clamp(0, sequence_lengths.shape[0] - 1).long()],
        0,
    )
    visible_blocks = torch.minimum(
        torch.div(query_positions + 1, compress_ratio, rounding_mode="floor"),
        torch.div(row_seq_lens, compress_ratio, rounding_mode="floor"),
    ).clamp_min(0)
    logits = _qsa_mqa_paged_reference(q, k_cache, page_table, token_to_req, visible_blocks)
    output = torch.full((rows, block_topk), -1, dtype=torch.int32, device=q.device)
    for row in range(rows):
        length = int(visible_blocks[row].item())
        width = min(length, block_topk)
        if width > 0:
            output[row, :width] = torch.topk(logits[row, :length], width).indices.to(torch.int32)
    return output


def _compact_to_expanded_tokens_reference(
    compact_indices: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int = 4,
) -> torch.Tensor:
    """Expand compact [R, groups + 3] into [R, groups * 4 + 3] respecting MTP tail rule."""
    rows = compact_indices.shape[0]
    groups = compact_indices.shape[1] - (compress_ratio - 1)
    # Build on CPU to avoid 310P3's 32-byte rounded DMA overwrite on unaligned 1D NPU slice assignment.
    out_cpu = torch.full((rows, groups * compress_ratio + compress_ratio - 1), -1, dtype=torch.int32)
    ci_cpu = compact_indices.detach().cpu()
    pos_cpu = logical_positions.detach().cpu()
    lens_cpu = seq_lens.detach().cpu()
    t2r_cpu = token_to_req.detach().cpu()
    num_reqs = lens_cpu.shape[0]
    for r in range(rows):
        req = int(t2r_cpu[r].item())
        if req < 0:
            req += num_reqs
        if req < 0 or req >= num_reqs:
            continue
        length = int(lens_cpu[req].item())
        pos = int(pos_cpu[r].item())
        cur_vis = min(max(pos + 1, 0), length)
        tails = [int(x) for x in ci_cpu[r, groups:].tolist() if 0 <= int(x) < length]
        vis = max(t + 1 for t in tails) if tails else (cur_vis // compress_ratio) * compress_ratio
        toks: list[int] = []
        for g in ci_cpu[r, :groups].tolist():
            g = int(g)
            if 0 <= g < vis // compress_ratio:
                for off in range(compress_ratio):
                    toks.append(g * compress_ratio + off)
        toks.extend(tails)
        if toks:
            out_cpu[r, : len(toks)] = torch.tensor(toks, dtype=torch.int32)
    return out_cpu.to(compact_indices.device)


def _qsa_sparse_paged_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """Exact FP32 dense reference from upstream test_qsa_reference.py."""
    output = torch.zeros(q.shape, dtype=q.dtype, device=q.device)
    repeats = q.shape[1] // k_cache.shape[2]
    page_size = k_cache.shape[1]
    num_reqs = block_table.shape[0]
    for row in range(q.shape[0]):
        logical = logical_indices[row]
        logical = logical[logical >= 0].long()
        if not logical.numel():
            continue
        request = int(token_to_req[row].item())
        if request < 0:
            request += num_reqs
        pages = block_table[request, logical // page_size].long()
        offsets = logical % page_size
        keys = k_cache[pages, offsets].float().repeat_interleave(repeats, dim=1)
        values = v_cache[pages, offsets].float().repeat_interleave(repeats, dim=1)
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys)
        probabilities = torch.softmax(scores * softmax_scale, dim=-1)
        output[row] = torch.einsum("hk,khd->hd", probabilities, values).to(q.dtype)
    return output


def _make_strided_kv_caches(
    num_pages: int,
    page_size: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build interleaved strided K/V cache views exactly like ``make_qsa_kernel_page_cache``."""
    backing = torch.randn((num_pages, 2, page_size, num_kv_heads, head_dim), dtype=dtype, device=device) * 0.3
    k_cache = backing[:, 0]  # stride(0) == 2 * page_size * num_kv_heads * head_dim!
    v_cache = backing[:, 1]
    assert not k_cache.is_contiguous()
    return k_cache, v_cache


def _make_strided_compressed_cache(
    num_pages: int,
    page_size: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    backing = torch.randn((num_pages, page_size + 16, 1, head_dim), dtype=dtype, device=device) * 0.5
    cache = backing[:, :page_size]
    assert not cache.is_contiguous()
    return cache


class _DummyRotaryEmb(torch.nn.Module):
    def __init__(self, max_pos: int, rotary_dim: int, mrope_section: list[int] | None = None):
        super().__init__()
        self.rotary_dim = rotary_dim
        self.is_neox_style = True
        self.mrope_interleaved = mrope_section is not None
        self.mrope_section = mrope_section or []
        half = rotary_dim // 2
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, dtype=torch.float32) / half))
        t = torch.arange(max_pos, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_sin_cache", torch.cat((freqs.cos(), freqs.sin()), dim=-1))

    def _match_cos_sin_cache_dtype(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.cos_sin_cache.to(device=tensor.device, dtype=tensor.dtype)


# ---------------------------------------------------------------------------
# Test 1: GemmaRMSNorm + 1D / Interleaved MRoPE
# ---------------------------------------------------------------------------


def test_qsa_rmsnorm_mrope_1d_and_mrope() -> None:
    torch.manual_seed(42)
    T, H, D, rope_dim = 17, 4, 128, 64
    x = torch.randn((T, H, D), dtype=torch.float16, device=DEVICE) * 2.0
    w = torch.randn((D,), dtype=torch.float16, device=DEVICE) * 0.2
    eps = 1e-6
    rotary_1d = _DummyRotaryEmb(1024, rope_dim, mrope_section=None).to(DEVICE)
    rotary_3d = _DummyRotaryEmb(1024, rope_dim, mrope_section=[11, 11, 10]).to(DEVICE)

    # Include negative & OOB padded positions!
    pos_1d = torch.tensor([-1, 0, 5, 100, 999999] + list(range(10, 22)), dtype=torch.int64, device=DEVICE)
    pos_3d = torch.stack([pos_1d, pos_1d + 3, pos_1d + 7], dim=0)

    # 1D RoPE
    out_1d = qsa_rmsnorm_mrope_310p(
        x, w, rotary_1d._match_cos_sin_cache_dtype(x), eps, [], rope_dim, positions=pos_1d
    )
    norm_mod = SimpleNamespace(weight=w, variance_epsilon=eps)
    ref_1d = apply_qsa_rope_310p(rotary_1d, pos_1d, apply_qsa_rmsnorm_310p(norm_mod, x))
    assert torch.isfinite(out_1d).all()
    cos_1d = _cosine_sim(out_1d, ref_1d)
    assert cos_1d > 0.99999, f"1D norm+RoPE cos={cos_1d}"

    # 3D Interleaved MRoPE against explicit FP32 reference
    out_3d = qsa_rmsnorm_mrope_310p(
        x, w, rotary_3d._match_cos_sin_cache_dtype(x), eps, [11, 11, 10], rope_dim, positions=pos_3d
    )
    # Explicit reference
    xf = x.float()
    nf = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps) * (w.float() + 1.0)
    cs = rotary_3d.cos_sin_cache[pos_3d.clamp(0, 1023)].float()
    c, s = cs.chunk(2, dim=-1)
    mc, ms = c[0].clone(), s[0].clone()
    mc[..., 1:33:3] = c[1, ..., 1:33:3]
    mc[..., 2:30:3] = c[2, ..., 2:30:3]
    ms[..., 1:33:3] = s[1, ..., 1:33:3]
    ms[..., 2:30:3] = s[2, ..., 2:30:3]
    f, sec = nf[..., :32], nf[..., 32:64]
    ref_3d = torch.cat((f * mc.unsqueeze(1) - sec * ms.unsqueeze(1), sec * mc.unsqueeze(1) + f * ms.unsqueeze(1), nf[..., 64:]), dim=-1).to(torch.float16)
    assert torch.isfinite(out_3d).all()
    cos_3d = _cosine_sim(out_3d, ref_3d)
    assert cos_3d > 0.99999, f"MRoPE norm+RoPE cos={cos_3d}"
    print(f"[PASS] test_qsa_rmsnorm_mrope_1d_and_mrope: cos_1d={cos_1d:.7f}, cos_3d={cos_3d:.7f}")


# ---------------------------------------------------------------------------
# Test 2: Strided Cache Row Store (incl. slot 0 + -1 collision & int64)
# ---------------------------------------------------------------------------


def test_qsa_store_cache_rows_strided_and_slot0_collision() -> None:
    torch.manual_seed(7)
    k_cache, _ = _make_strided_kv_caches(4, 16, 2, 32, torch.float16, DEVICE)
    orig_k = k_cache.clone()
    rows = torch.randn((7, 2, 32), dtype=torch.float16, device=DEVICE)

    # Case A: invalid slots (-1, 999) + NO valid write to slot 0 -> slot 0 MUST stay untouched!
    slots_no_zero = torch.tensor([-1, 5, -1, 17, 999, 63, -5], dtype=torch.int64, device=DEVICE)
    qsa_store_cache_rows_310p(k_cache, slots_no_zero, rows)
    assert torch.equal(k_cache[0, 0], orig_k[0, 0]), "Slot 0 was corrupted by invalid slots!"
    assert torch.equal(k_cache[0, 5], rows[1])
    assert torch.equal(k_cache[1, 1], rows[3])
    assert torch.equal(k_cache[3, 15], rows[5])

    # Case B: BOTH invalid slots (-1) AND a genuine valid write to slot 0!
    slots_with_zero = torch.tensor([-1, 0, -1, 20, -1, 999, 2], dtype=torch.int64, device=DEVICE)
    qsa_store_cache_rows_310p(k_cache, slots_with_zero, rows)
    assert torch.equal(k_cache[0, 0], rows[1]), "Valid slot 0 write was overwritten by invalid slot!"
    assert torch.equal(k_cache[1, 4], rows[3])
    assert torch.equal(k_cache[0, 2], rows[6])

    # Case C: int64 strided rope_position_cache view inside fp16 raw_key_cache slab!
    # Also verify adjacent raw_key_cache[0, 1] is NOT clobbered by 24B->32B DMA spill!
    raw_slab = torch.zeros((4, 8, 1, 140), dtype=torch.float16, device=DEVICE)
    raw_view = raw_slab[:, :4]
    raw_view[0, 1, 0, :128] = 3.25
    rope_cache = raw_view[..., 128:].view(torch.int64)
    rope_cache[0, 0, 0] = torch.tensor([777, 888, 999], dtype=torch.int64, device=DEVICE)
    r_rows = torch.tensor([[[1, 2, 3]], [[4, 5, 6]], [[7, 8, 9]]], dtype=torch.int64, device=DEVICE)
    qsa_store_cache_rows_310p(rope_cache, torch.tensor([-1, 5, -1], dtype=torch.int64, device=DEVICE), r_rows)
    assert rope_cache[0, 0, 0].cpu().tolist() == [777, 888, 999]
    assert rope_cache[1, 1, 0].cpu().tolist() == [4, 5, 6]
    assert (raw_view[0, 1, 0, :128] == 3.25).all(), "24B rope_cache[0,0] write spilled into raw_key_cache[0,1]!"
    print("[PASS] test_qsa_store_cache_rows_strided_and_slot0_collision")


# ---------------------------------------------------------------------------
# Test 3: Streaming Compression & Compressor State Store (exact port of upstream)
# ---------------------------------------------------------------------------


def test_qsa_streaming_compression_and_state_store() -> None:
    head_dim = 16
    current_pairs = [
        *((0, position) for position in range(2, 9)),
        *((1, position) for position in range(5, 11)),
    ]

    def key_row(request: int, position: int) -> torch.Tensor:
        return torch.arange(head_dim, dtype=torch.float32) * 0.1 + request * 10.0 + position * 0.5

    def position_row(request: int, position: int) -> torch.Tensor:
        return torch.tensor(
            [request * 1000 + position, request * 1000 + position + 100, request * 1000 + position + 200],
            dtype=torch.int64,
        )

    raw_keys = torch.stack([key_row(r, p) for r, p in current_pairs]).unsqueeze(1).to(device=DEVICE, dtype=torch.float16)
    raw_positions = torch.stack([position_row(r, p) for r, p in current_pairs]).unsqueeze(1).to(DEVICE)
    token_to_req = torch.tensor([r for r, _ in current_pairs], dtype=torch.int32, device=DEVICE)
    logical_positions = torch.tensor([p for _, p in current_pairs], dtype=torch.int64, device=DEVICE)
    query_start_loc = torch.tensor([0, 7, 13], dtype=torch.int32, device=DEVICE)
    ring_table = torch.tensor([[1], [0]], dtype=torch.int32, device=DEVICE)
    ring_cache = torch.zeros((2, 4, 1, head_dim), dtype=torch.float16, device=DEVICE)
    rope_cache = torch.zeros((2, 4, 1, 3), dtype=torch.int64, device=DEVICE)
    for req, pos, blk in ((0, 0, 1), (0, 1, 1), (1, 4, 0)):
        ring_cache[blk, pos % 4, 0] = key_row(req, pos).to(device=DEVICE, dtype=torch.float16)
        rope_cache[blk, pos % 4, 0] = position_row(req, pos).to(DEVICE)

    compressed_slots = torch.full((len(current_pairs),), -1, dtype=torch.int64, device=DEVICE)
    valid_rows = torch.tensor([1, 5, 9], dtype=torch.int64, device=DEVICE)
    compressed_slots[valid_rows] = torch.arange(3, device=DEVICE)

    pooled, first_positions = qsa_compress_groups_with_ratio_310p(
        raw_keys, raw_positions, ring_cache, ring_table,
        token_to_req, query_start_loc, logical_positions, compressed_slots,
        compress_ratio=4, rope_cache=rope_cache,
    )
    pooled_no_rope, scalar_first_positions = qsa_compress_groups_with_ratio_310p(
        raw_keys, raw_positions, ring_cache, ring_table,
        token_to_req, query_start_loc, logical_positions, compressed_slots,
        compress_ratio=4,
    )

    groups = [
        [(0, p) for p in range(0, 4)],
        [(0, p) for p in range(4, 8)],
        [(1, p) for p in range(4, 8)],
    ]
    expected_pooled = torch.stack(
        [torch.stack([key_row(*pair) for pair in g]).mean(dim=0) for g in groups]
    ).unsqueeze(1).to(device=DEVICE, dtype=torch.float16)
    expected_pos = torch.stack([position_row(0, 0), position_row(0, 4), position_row(1, 4)]).to(DEVICE)
    expected_scalar_pos = torch.tensor([[0, 0, 0], [4, 4, 4], [4, 4, 4]], dtype=torch.int64, device=DEVICE)

    torch.testing.assert_close(pooled[valid_rows], expected_pooled, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(pooled_no_rope[valid_rows], expected_pooled, atol=1e-2, rtol=1e-2)
    assert torch.equal(first_positions[valid_rows], expected_pos)
    assert torch.equal(scalar_first_positions[valid_rows], expected_scalar_pos)

    # Ring cache update with -1 and 0 in same slot_mapping
    ring_slots = torch.tensor([-1, -1, -1, 5, 6, 7, 4, -1, -1, 3, 0, 1, 2], dtype=torch.int64, device=DEVICE)
    qsa_store_cache_rows_310p(ring_cache, ring_slots, raw_keys)
    qsa_store_cache_rows_310p(rope_cache, ring_slots, raw_positions)
    for req, positions, blk in ((0, range(5, 9), 1), (1, range(7, 11), 0)):
        for pos in positions:
            torch.testing.assert_close(
                ring_cache[blk, pos % 4, 0], key_row(req, pos).to(device=DEVICE, dtype=torch.float16)
            )
            assert torch.equal(rope_cache[blk, pos % 4, 0], position_row(req, pos).to(DEVICE))
    print("[PASS] test_qsa_streaming_compression_and_state_store")


# ---------------------------------------------------------------------------
# Test 4: MQA Compressed-Block Indexer Selection (Decode, Prefill, Edge Cases)
# ---------------------------------------------------------------------------


def test_qsa_indexer_selection_decode_prefill_variable_seqlens() -> None:
    torch.manual_seed(123)
    H_idx, D_idx = 4, 128
    compress_ratio, token_topk = 4, 2048
    block_topk = token_topk // compress_ratio  # 512
    comp_page_size = 128  # 512 raw tokens per page / 4

    # 4 requests: seq_lens = [100, 2048, 5000, 10000] (last spans > 2048 blocks -> multi-chunk streaming topk!)
    seq_lens_list = [100, 2048, 5000, 10000]
    num_reqs = len(seq_lens_list)
    pages_per_req = [(s // compress_ratio + comp_page_size - 1) // comp_page_size for s in seq_lens_list]
    max_pages = max(pages_per_req) + 2  # extra padded -1 columns!
    total_pages = sum(pages_per_req) + 4

    comp_cache = _make_strided_compressed_cache(total_pages, comp_page_size, D_idx, torch.float16, DEVICE)
    block_table = torch.full((num_reqs, max_pages), -1, dtype=torch.int32, device=DEVICE)
    cursor = 1  # leave block 0 as null block
    for r, n_p in enumerate(pages_per_req):
        block_table[r, :n_p] = torch.arange(cursor, cursor + n_p, dtype=torch.int32, device=DEVICE)
        cursor += n_p

    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=DEVICE)

    # --- 4A: Decode (1 token/req + 1 padded graph row with pos=-1) ---
    q_dec = torch.randn((num_reqs + 1, H_idx, D_idx), dtype=torch.float16, device=DEVICE) * 0.5
    q_dec[0].zero_()  # Also test q == 0 edge case (0.0 > -inf)!
    pos_dec = torch.tensor([s - 1 for s in seq_lens_list] + [-1], dtype=torch.int64, device=DEVICE)
    t2r_dec = torch.tensor([0, 1, 2, 3, 0], dtype=torch.int32, device=DEVICE)
    qsl_dec = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32, device=DEVICE)
    meta_dec = SimpleNamespace(
        num_actual_tokens=num_reqs + 1,
        block_table=block_table,
        slot_mapping=torch.zeros(num_reqs + 1, dtype=torch.int64, device=DEVICE),
        token_to_req=t2r_dec,
        logical_positions=pos_dec,
        query_start_loc=qsl_dec,
        seq_lens=seq_lens,
        num_prefills=0,
        max_query_len=1,
        max_seq_len=max(seq_lens_list),
    )
    out_dec = qsa_select_paged_tokens_310p(
        q_dec, comp_cache, meta_dec, token_topk, compress_ratio, skip_topk_when_all_visible=False
    )
    ref_blocks = _qsa_select_paged_reference(
        q_dec, comp_cache, block_table, t2r_dec, pos_dec, seq_lens, token_topk, compress_ratio
    )
    ref_packed = pack_qsa_group_indices_310p(ref_blocks, pos_dec, seq_lens, t2r_dec, compress_ratio, token_topk)

    # Check padded row is all -1
    assert (out_dec[num_reqs] == -1).all(), "Padded row must be all -1!"
    # Check exact tail slots for all rows
    assert torch.equal(out_dec[:, block_topk : block_topk + 3], ref_packed[:, block_topk : block_topk + 3])
    # Check selected block set overlap (>99.5% due to FP16 vs FP32 matmul tie boundary on random vectors)
    for r in range(num_reqs):
        got_set = set(int(x) for x in out_dec[r, :block_topk].tolist() if int(x) >= 0)
        ref_set = set(int(x) for x in ref_packed[r, :block_topk].tolist() if int(x) >= 0)
        assert len(got_set) == len(ref_set)
        overlap = len(got_set & ref_set) / max(len(ref_set), 1)
        assert overlap >= 0.99, f"Decode req {r} (seq_len={seq_lens_list[r]}) topk overlap={overlap:.4f}"

    # --- 4B: Zero complete blocks edge case (seq_lens = [1, 2, 3]) ---
    tiny_lens = torch.tensor([1, 2, 3], dtype=torch.int32, device=DEVICE)
    tiny_pos = torch.tensor([0, 1, 2], dtype=torch.int64, device=DEVICE)
    tiny_t2r = torch.tensor([0, 1, 2], dtype=torch.int32, device=DEVICE)
    tiny_meta = SimpleNamespace(
        num_actual_tokens=3,
        block_table=block_table[:3, :1],
        slot_mapping=torch.zeros(3, dtype=torch.int64, device=DEVICE),
        token_to_req=tiny_t2r,
        logical_positions=tiny_pos,
        query_start_loc=torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=DEVICE),
        seq_lens=tiny_lens,
        num_prefills=0,
        max_query_len=1,
        max_seq_len=3,
    )
    out_tiny = qsa_select_paged_tokens_310p(q_dec[:3], comp_cache, tiny_meta, token_topk, compress_ratio)
    assert (out_tiny[:, :block_topk] == -1).all()
    assert out_tiny[0, block_topk : block_topk + 3].cpu().tolist() == [0, -1, -1]
    assert out_tiny[1, block_topk : block_topk + 3].cpu().tolist() == [0, 1, -1]
    assert out_tiny[2, block_topk : block_topk + 3].cpu().tolist() == [0, 1, 2]

    # --- 4C: Multi-request Prefill (chunked queries from seq_lens = [100, 2048, 5000]) ---
    prefill_lens = [100, 2048, 5000]
    q_lens = [32, 48, 40]  # suffix queries for each request
    total_q = sum(q_lens)
    q_pre = torch.randn((total_q, H_idx, D_idx), dtype=torch.float16, device=DEVICE) * 0.5
    qsl_list = [0]
    t2r_list, pos_list = [], []
    for r, (sl, ql) in enumerate(zip(prefill_lens, q_lens)):
        qsl_list.append(qsl_list[-1] + ql)
        t2r_list.extend([r] * ql)
        pos_list.extend(range(sl - ql, sl))
    t2r_pre = torch.tensor(t2r_list, dtype=torch.int32, device=DEVICE)
    pos_pre = torch.tensor(pos_list, dtype=torch.int64, device=DEVICE)
    qsl_pre = torch.tensor(qsl_list, dtype=torch.int32, device=DEVICE)
    meta_pre = SimpleNamespace(
        num_actual_tokens=total_q,
        block_table=block_table[:3],
        slot_mapping=torch.zeros(total_q, dtype=torch.int64, device=DEVICE),
        token_to_req=t2r_pre,
        logical_positions=pos_pre,
        query_start_loc=qsl_pre,
        seq_lens=seq_lens[:3],
        num_prefills=3,
        max_query_len=max(q_lens),
        max_seq_len=max(prefill_lens),
    )
    out_pre = qsa_select_paged_tokens_310p(q_pre, comp_cache, meta_pre, token_topk, compress_ratio)
    ref_pre_blocks = _qsa_select_paged_reference(
        q_pre, comp_cache, block_table[:3], t2r_pre, pos_pre, seq_lens[:3], token_topk, compress_ratio
    )
    ref_pre_packed = pack_qsa_group_indices_310p(
        ref_pre_blocks, pos_pre, seq_lens[:3], t2r_pre, compress_ratio, token_topk
    )
    assert torch.equal(out_pre[:, block_topk : block_topk + 3], ref_pre_packed[:, block_topk : block_topk + 3])
    min_overlap = 1.0
    for row in range(total_q):
        got_set = set(int(x) for x in out_pre[row, :block_topk].tolist() if int(x) >= 0)
        ref_set = set(int(x) for x in ref_pre_packed[row, :block_topk].tolist() if int(x) >= 0)
        assert len(got_set) == len(ref_set)
        ov = len(got_set & ref_set) / max(len(ref_set), 1)
        min_overlap = min(min_overlap, ov)
    assert min_overlap >= 0.99, f"Prefill min topk overlap={min_overlap:.4f}"
    print(f"[PASS] test_qsa_indexer_selection_decode_prefill_variable_seqlens: prefill min_overlap={min_overlap:.5f}")


# ---------------------------------------------------------------------------
# Test 5: Paged Block-Sparse GQA Attention (Decode, Prefill, MTP q_len=4, skip_topk)
# ---------------------------------------------------------------------------


def test_qsa_sparse_paged_attention_full_scenarios() -> None:
    torch.manual_seed(999)
    D = 256
    page_size = GBSA_PAGE_SIZE  # 128
    compress_ratio, token_topk = 4, 2048
    block_topk = token_topk // compress_ratio
    packed_width = block_topk + compress_ratio - 1  # 515
    scale = D ** -0.5

    seq_lens_list = [100, 2048, 5000]
    num_reqs = len(seq_lens_list)
    pages_per_req = [(s + page_size - 1) // page_size for s in seq_lens_list]
    max_pages = max(pages_per_req) + 2
    total_pages = sum(pages_per_req) + 4

    block_table = torch.full((num_reqs, max_pages), -1, dtype=torch.int32, device=DEVICE)
    cursor = 1
    for r, n_p in enumerate(pages_per_req):
        block_table[r, :n_p] = torch.arange(cursor, cursor + n_p, dtype=torch.int32, device=DEVICE)
        cursor += n_p
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=DEVICE)

    # Test both TP=4 (H_q=4, H_kv=1) and TP=1 (H_q=16, H_kv=2)
    for H_q, H_kv in ((4, 1), (16, 2)):
        k_cache, v_cache = _make_strided_kv_caches(total_pages, page_size, H_kv, D, torch.float16, DEVICE)

        # --- 5A: Decode variable seq_lens [100, 2048, 5000] + padded row (pos=-1) ---
        rows = num_reqs + 1
        q = torch.randn((rows, H_q, D), dtype=torch.float16, device=DEVICE) * 0.5
        pos = torch.tensor([99, 2047, 4999, -1], dtype=torch.int64, device=DEVICE)
        t2r = torch.tensor([0, 1, 2, 0], dtype=torch.int32, device=DEVICE)
        blk_idx = torch.full((rows, block_topk), -1, dtype=torch.int32, device=DEVICE)
        blk_idx[0, :25] = torch.arange(25, dtype=torch.int32, device=DEVICE)
        blk_idx[1, :512] = torch.arange(512, dtype=torch.int32, device=DEVICE)
        # Random 512 distinct blocks out of 1250 for seq_len=5000
        perm_5000 = torch.randperm(5000 // 4, device=DEVICE)[:512].to(torch.int32)
        blk_idx[2, :512] = perm_5000
        compact = pack_qsa_group_indices_310p(blk_idx, pos, seq_lens, t2r, compress_ratio, token_topk)

        out = torch.empty_like(q)
        qsa_gbsa_attention_310p(q, k_cache, v_cache, compact, block_table, t2r, pos, seq_lens, out)
        expanded_ref = _compact_to_expanded_tokens_reference(compact, pos, seq_lens, t2r, compress_ratio)
        ref = _qsa_sparse_paged_attention_reference(q, k_cache, v_cache, expanded_ref, block_table, t2r, scale)
        assert torch.isfinite(out).all()
        assert (out[3] == 0).all(), "Padded row must produce exact zero output!"
        cos_dec = _cosine_sim(out[:3], ref[:3])
        assert cos_dec > 0.9999, f"Decode (H_q={H_q}, H_kv={H_kv}) cos={cos_dec}"

        # --- 5B: MTP multi-token query (q_len=4 per request) ---
        q_len = 4
        rows_mtp = num_reqs * q_len
        q_mtp = torch.randn((rows_mtp, H_q, D), dtype=torch.float16, device=DEVICE) * 0.5
        t2r_mtp = torch.tensor([r for r in range(num_reqs) for _ in range(q_len)], dtype=torch.int32, device=DEVICE)
        pos_mtp = torch.tensor(
            [sl - q_len + i for sl in seq_lens_list for i in range(q_len)], dtype=torch.int64, device=DEVICE
        )
        blk_mtp = torch.full((rows_mtp, block_topk), -1, dtype=torch.int32, device=DEVICE)
        for row in range(rows_mtp):
            vis_b = (int(pos_mtp[row].item()) + 1) // 4
            if vis_b <= block_topk:
                blk_mtp[row, :vis_b] = torch.arange(vis_b, dtype=torch.int32, device=DEVICE)
            else:
                blk_mtp[row, :block_topk] = torch.randperm(vis_b, device=DEVICE)[:block_topk].to(torch.int32)
        compact_mtp = pack_qsa_group_indices_310p(blk_mtp, pos_mtp, seq_lens, t2r_mtp, compress_ratio, token_topk)
        out_mtp = torch.empty_like(q_mtp)
        qsa_gbsa_attention_310p(q_mtp, k_cache, v_cache, compact_mtp, block_table, t2r_mtp, pos_mtp, seq_lens, out_mtp)
        ref_mtp = _qsa_sparse_paged_attention_reference(
            q_mtp, k_cache, v_cache,
            _compact_to_expanded_tokens_reference(compact_mtp, pos_mtp, seq_lens, t2r_mtp, compress_ratio),
            block_table, t2r_mtp, scale,
        )
        cos_mtp = _cosine_sim(out_mtp, ref_mtp)
        assert cos_mtp > 0.9999, f"MTP q_len=4 (H_q={H_q}, H_kv={H_kv}) cos={cos_mtp}"

        # --- 5C: MTP skip_topk index reuse (step 0 -> step 1 with advancing pos/seq_lens!) ---
        # Case 1: nonempty tail (pos 10 -> pos 11), Case 2: empty tail (pos 7 -> pos 8)
        skip_lens_step0 = torch.tensor([11, 8], dtype=torch.int32, device=DEVICE)
        skip_pos_step0 = torch.tensor([10, 7], dtype=torch.int64, device=DEVICE)
        skip_t2r = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
        skip_blk = torch.full((2, block_topk), -1, dtype=torch.int32, device=DEVICE)
        skip_blk[0, :2] = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
        skip_blk[1, :2] = torch.tensor([0, 1], dtype=torch.int32, device=DEVICE)
        saved_compact = pack_qsa_group_indices_310p(
            skip_blk, skip_pos_step0, skip_lens_step0, skip_t2r, compress_ratio, token_topk
        )
        # Now advance to step 1 while reusing saved_compact unchanged!
        skip_lens_step1 = torch.tensor([12, 9], dtype=torch.int32, device=DEVICE)
        skip_pos_step1 = torch.tensor([11, 8], dtype=torch.int64, device=DEVICE)
        q_skip = torch.randn((2, H_q, D), dtype=torch.float16, device=DEVICE) * 0.5
        out_skip = torch.empty_like(q_skip)
        qsa_gbsa_attention_310p(
            q_skip, k_cache, v_cache, saved_compact, block_table[:2], skip_t2r, skip_pos_step1, skip_lens_step1, out_skip
        )
        ref_skip = _qsa_sparse_paged_attention_reference(
            q_skip, k_cache, v_cache,
            _compact_to_expanded_tokens_reference(saved_compact, skip_pos_step1, skip_lens_step1, skip_t2r, compress_ratio),
            block_table[:2], skip_t2r, scale,
        )
        cos_skip = _cosine_sim(out_skip, ref_skip)
        assert cos_skip > 0.9999, f"MTP skip_topk (H_q={H_q}, H_kv={H_kv}) cos={cos_skip}"

        # --- 5D: Mixed Prefill (req 0: dense causal 64 tok @ seq_len=100; req 1: dense causal 64 tok @ seq_len=2048;
        #         req 2: sparse 48 tok @ seq_len=5000) ---
        q_lens_pre = [64, 64, 48]
        total_pre = sum(q_lens_pre)
        q_pre = torch.randn((total_pre, H_q, D), dtype=torch.float16, device=DEVICE) * 0.5
        t2r_pre = torch.tensor([r for r, ql in enumerate(q_lens_pre) for _ in range(ql)], dtype=torch.int32, device=DEVICE)
        pos_pre = torch.tensor(
            [sl - ql + i for sl, ql in zip(seq_lens_list, q_lens_pre) for i in range(ql)], dtype=torch.int64, device=DEVICE
        )
        blk_pre = torch.full((total_pre, block_topk), -1, dtype=torch.int32, device=DEVICE)
        for row in range(total_pre):
            vis_b = (int(pos_pre[row].item()) + 1) // 4
            if vis_b <= block_topk:
                blk_pre[row, :vis_b] = torch.arange(vis_b, dtype=torch.int32, device=DEVICE)
            else:
                blk_pre[row, :block_topk] = torch.randperm(vis_b, device=DEVICE)[:block_topk].to(torch.int32)
        compact_pre = pack_qsa_group_indices_310p(blk_pre, pos_pre, seq_lens, t2r_pre, compress_ratio, token_topk)
        out_pre = torch.empty_like(q_pre)
        qsa_gbsa_attention_310p(q_pre, k_cache, v_cache, compact_pre, block_table, t2r_pre, pos_pre, seq_lens, out_pre)
        # Check against exact reference on sampled rows from every request!
        sample_rows = [0, 31, 63, 64, 95, 127, 128, 150, 175]
        s_idx = torch.tensor(sample_rows, dtype=torch.long, device=DEVICE)
        ref_pre_sub = _qsa_sparse_paged_attention_reference(
            q_pre[s_idx], k_cache, v_cache,
            _compact_to_expanded_tokens_reference(compact_pre[s_idx], pos_pre[s_idx], seq_lens, t2r_pre[s_idx], compress_ratio),
            block_table, t2r_pre[s_idx], scale,
        )
        cos_pre = _cosine_sim(out_pre[s_idx], ref_pre_sub)
        assert cos_pre > 0.9999, f"Mixed Prefill (H_q={H_q}, H_kv={H_kv}) cos={cos_pre}"

        # --- 5E: Synthetic sparse mask on short seq_len=100 (verifies Pigeonhole fallback!) ---
        compact_sub_sparse = compact_pre[:32].clone()
        compact_sub_sparse[:, 5:block_topk] = -1  # Drop all groups >= 5!
        out_sub_sp = torch.empty_like(q_pre[:32])
        qsa_gbsa_attention_310p(
            q_pre[:32], k_cache, v_cache, compact_sub_sparse, block_table, t2r_pre[:32], pos_pre[:32], seq_lens, out_sub_sp
        )
        ref_sub_sp = _qsa_sparse_paged_attention_reference(
            q_pre[:32], k_cache, v_cache,
            _compact_to_expanded_tokens_reference(compact_sub_sparse, pos_pre[:32], seq_lens, t2r_pre[:32], compress_ratio),
            block_table, t2r_pre[:32], scale,
        )
        cos_sub_sp = _cosine_sim(out_sub_sp, ref_sub_sp)
        assert cos_sub_sp > 0.9999, f"Synthetic sparse on short seq (H_q={H_q}, H_kv={H_kv}) cos={cos_sub_sp}"

        print(
            f"[PASS] test_qsa_sparse_paged_attention (H_q={H_q}, H_kv={H_kv}): "
            f"dec={cos_dec:.6f}, mtp={cos_mtp:.6f}, skip={cos_skip:.6f}, pre={cos_pre:.6f}, sub_sp={cos_sub_sp:.6f}"
        )


# ---------------------------------------------------------------------------
# Test 6: Full Decode E2E Pipeline inside NPUGraph Capture & Replay + Benchmark
# ---------------------------------------------------------------------------


def test_qsa_end_to_end_npugraph_replay_and_bench() -> None:
    if not HAS_NPU:
        print("[SKIP] test_qsa_end_to_end_npugraph_replay_and_bench (no NPU)")
        return

    torch.manual_seed(2026)
    B = 4  # 3 live decode requests + 1 padded graph row
    H_q, H_kv, D = 4, 1, 256
    H_idx, D_idx = 4, 128
    compress_ratio, token_topk = 4, 2048
    block_topk = token_topk // compress_ratio
    packed_width = block_topk + compress_ratio - 1
    page_size = 128

    # Seq lens: 100, 2048, 5000 (max 40 main pages, 10 compressed pages)
    seq_lens = torch.tensor([100, 2048, 5000], dtype=torch.int32, device=DEVICE)
    main_max_pages = 42
    comp_max_pages = 12
    k_cache, v_cache = _make_strided_kv_caches(120, page_size, H_kv, D, torch.float16, DEVICE)
    comp_cache = _make_strided_compressed_cache(40, 128, D_idx, torch.float16, DEVICE)
    ring_cache = torch.randn((8, 4, 1, D_idx), dtype=torch.float16, device=DEVICE) * 0.5

    main_bt = torch.full((3, main_max_pages), -1, dtype=torch.int32, device=DEVICE)
    comp_bt = torch.full((3, comp_max_pages), -1, dtype=torch.int32, device=DEVICE)
    ring_bt = torch.tensor([[1], [2], [3]], dtype=torch.int32, device=DEVICE)
    mc, cc = 1, 1
    for r, sl in enumerate((100, 2048, 5000)):
        mp = (sl + page_size - 1) // page_size
        cp = ((sl // 4) + 127) // 128
        main_bt[r, :mp] = torch.arange(mc, mc + mp, dtype=torch.int32, device=DEVICE)
        comp_bt[r, :cp] = torch.arange(cc, cc + cp, dtype=torch.int32, device=DEVICE)
        mc += mp
        cc += cp

    rotary = _DummyRotaryEmb(8192, 64, mrope_section=[11, 11, 10]).to(DEVICE)
    k_norm_w = torch.randn((D_idx,), dtype=torch.float16, device=DEVICE) * 0.1
    cos_sin = rotary._match_cos_sin_cache_dtype(ring_cache)

    # Static buffers for NPUGraph capture & replay
    q_idx_buf = torch.randn((B, H_idx, D_idx), dtype=torch.float16, device=DEVICE) * 0.5
    raw_k_buf = torch.randn((B, 1, D_idx), dtype=torch.float16, device=DEVICE) * 0.5
    raw_pos_buf = torch.tensor([[[99, 99, 99]], [[2047, 2047, 2047]], [[4999, 4999, 4999]], [[0, 0, 0]]], dtype=torch.int64, device=DEVICE)
    q_main_buf = torch.randn((B, H_q, D), dtype=torch.float16, device=DEVICE) * 0.5
    k_main_buf = torch.randn((B, H_kv, D), dtype=torch.float16, device=DEVICE) * 0.5
    v_main_buf = torch.randn((B, H_kv, D), dtype=torch.float16, device=DEVICE) * 0.5
    t2r_buf = torch.tensor([0, 1, 2, 0], dtype=torch.int32, device=DEVICE)
    qsl_buf = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=DEVICE)
    pos_buf = torch.tensor([99, 2047, 4999, -1], dtype=torch.int64, device=DEVICE)
    comp_slots_buf = torch.tensor([128 + 24, 256 + 127, -1, -1], dtype=torch.int64, device=DEVICE)
    ring_slots_buf = torch.tensor([4 + 3, 8 + 3, 12 + 3, -1], dtype=torch.int64, device=DEVICE)
    main_slots_buf = torch.tensor([128 + 99, 2 * 128 + 127, 20 * 128 + 7, -1], dtype=torch.int64, device=DEVICE)
    topk_buf = torch.full((B, token_topk + compress_ratio - 1), -1, dtype=torch.int32, device=DEVICE)
    out_buf = torch.zeros((B, H_q, D), dtype=torch.float16, device=DEVICE)

    comp_meta = SimpleNamespace(
        num_actual_tokens=B,
        block_table=comp_bt,
        slot_mapping=comp_slots_buf,
        token_to_req=t2r_buf,
        logical_positions=pos_buf,
        query_start_loc=qsl_buf,
        seq_lens=seq_lens,
        num_prefills=0,
        max_query_len=1,
        max_seq_len=5000,
    )

    def _run_step() -> None:
        pooled, first_pos = qsa_compress_groups_with_ratio_310p(
            raw_k_buf, raw_pos_buf, ring_cache, ring_bt,
            t2r_buf, qsl_buf, pos_buf, comp_slots_buf, compress_ratio,
        )
        normed = qsa_rmsnorm_mrope_310p(
            pooled, k_norm_w, cos_sin, 1e-6, [], 64, positions=first_pos[:, 0]
        )
        qsa_store_cache_rows_310p(comp_cache, comp_slots_buf, normed)
        qsa_store_cache_rows_310p(ring_cache, ring_slots_buf, raw_k_buf)
        qsa_select_paged_tokens_310p(q_idx_buf, comp_cache, comp_meta, token_topk, compress_ratio, topk_buf)
        qsa_store_cache_rows_310p(k_cache, main_slots_buf, k_main_buf)
        qsa_store_cache_rows_310p(v_cache, main_slots_buf, v_main_buf)
        qsa_gbsa_attention_310p(
            q_main_buf, k_cache, v_cache, topk_buf[:, :packed_width],
            main_bt, t2r_buf, pos_buf, seq_lens, out_buf,
        )

    # Warmup & capture NPUGraph
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        _run_step()
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        _run_step()
    torch.npu.synchronize()

    # Feed fresh inputs and compare graph replay vs eager!
    q_idx_buf.copy_(torch.randn_like(q_idx_buf) * 0.5)
    q_main_buf.copy_(torch.randn_like(q_main_buf) * 0.5)
    out_buf.zero_()
    graph.replay()
    torch.npu.synchronize()
    graph_out = out_buf.clone()

    out_buf.zero_()
    _run_step()
    torch.npu.synchronize()
    eager_out = out_buf.clone()

    assert torch.isfinite(graph_out).all()
    assert (graph_out[3] == 0).all(), "Graph replay padded row must be zero!"
    cos_g = _cosine_sim(graph_out[:3], eager_out[:3])
    assert cos_g > 0.99999, f"NPUGraph replay vs eager cos={cos_g}"

    # Quick latency benchmark (20 replay iterations)
    t0 = time.perf_counter()
    iters = 20
    for _ in range(iters):
        graph.replay()
    torch.npu.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"[PASS] test_qsa_end_to_end_npugraph_replay_and_bench: cos={cos_g:.7f}, graph_replay={dt_ms:.3f} ms/layer (B={B})")


# ---------------------------------------------------------------------------
# Test 7: Auxiliary preparation helpers (visible_lengths, gbsa_inputs)
# ---------------------------------------------------------------------------


def test_qsa_aux_prep_helpers() -> None:
    seq_lens = torch.tensor([100, 2048], dtype=torch.int32, device=DEVICE)
    pos = torch.tensor([50, 120, -1, 2047], dtype=torch.int64, device=DEVICE)
    t2r = torch.tensor([0, 0, 0, 1], dtype=torch.int32, device=DEVICE)
    vis = torch.empty(4, dtype=torch.int32, device=DEVICE)
    prepare_qsa_visible_lengths_310p(pos, seq_lens, t2r, vis, 4)
    assert vis.cpu().tolist() == [51, 100, 0, 2048]

    bt = torch.tensor([[1, 2, -1], [3, 4, 5]], dtype=torch.int32, device=DEVICE)
    ci = torch.full((4, 10 + 3), -1, dtype=torch.int32, device=DEVICE)
    ci[0, :3] = torch.tensor([2, -1, 5], dtype=torch.int32, device=DEVICE)  # non-contiguous prefix!
    ci[0, 10:12] = torch.tensor([48, 49], dtype=torch.int32, device=DEVICE)
    sparse_idx, sparse_cnt, vis_out, cu_q, row_bt = prepare_qsa_gbsa_inputs_310p(ci, pos, seq_lens, t2r, bt, 2)
    assert sparse_cnt[0, 0].item() == 2
    assert sparse_idx[0, 0, :3].cpu().tolist() == [2, 5, -1]
    assert vis_out[0].item() == 50
    assert cu_q.cpu().tolist() == [0, 1, 2, 3, 4]
    assert row_bt.shape == (4, 3)
    print("[PASS] test_qsa_aux_prep_helpers")


# ---------------------------------------------------------------------------
# Test 8: Single-row 32B DMA safety & v0.34.0rc1-310p patch binding check
# ---------------------------------------------------------------------------


def test_qsa_v034_patch_binding_and_single_row_32b_safety() -> None:
    # 8A. Verify rows=1 selection into [1, 2051] never clobbers cols 515:2051 on 310P3
    H_idx, D_idx = 4, 128
    comp_cache = _make_strided_compressed_cache(4, 128, D_idx, torch.float16, DEVICE)
    q1 = torch.randn((1, H_idx, D_idx), dtype=torch.float16, device=DEVICE) * 0.5
    bt1 = torch.tensor([[1, -1]], dtype=torch.int32, device=DEVICE)
    meta1 = SimpleNamespace(
        num_actual_tokens=1,
        block_table=bt1,
        slot_mapping=torch.zeros(1, dtype=torch.int64, device=DEVICE),
        token_to_req=torch.tensor([0], dtype=torch.int32, device=DEVICE),
        logical_positions=torch.tensor([99], dtype=torch.int64, device=DEVICE),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=DEVICE),
        seq_lens=torch.tensor([100], dtype=torch.int32, device=DEVICE),
        num_prefills=0,
        max_query_len=1,
        max_seq_len=100,
    )
    out1 = torch.full((1, 2051), -1, dtype=torch.int32, device=DEVICE)
    qsa_select_paged_tokens_310p(q1, comp_cache, meta1, 2048, 4, out1)
    assert (out1[0, 515:] == -1).all(), "32B DMA overwrite leaked into out[0, 515:]!"
    assert out1[0, :25].cpu().tolist() == list(range(25))
    assert (out1[0, 25:515] == -1).all()

    # 8B. Verify v0.34.0rc1-310p patch installation & FP16 backend/op registration
    from qwen4.patches.qsa_310p import install_qsa_310p_patches

    install_qsa_310p_patches()
    try:
        import vllm.models.qwen4_exp.common.qsa_indexer as common_idx
        import vllm.models.qwen4_exp.amd.qsa as amd_qsa
        import vllm.models.qwen4_exp.amd.qsa_indexer as amd_idx
        import vllm_ascend.models.qwen4_exp.qsa as ascend_qsa
        import vllm_ascend.models.qwen4_exp.gbsa as ascend_gbsa
        import vllm_ascend.models.qwen4_exp.lightning_indexer as ascend_li
        import vllm_ascend.models.qwen4_exp.attention_dispatch as ascend_disp
    except ImportError as e:
        print(f"[SKIP] v0.34.0rc1 binding check (not in v0.34 container): {e}")
        return

    # Idempotent re-call after import
    install_qsa_310p_patches()

    assert torch.float16 in common_idx.QSAIndexerBackend.supported_dtypes
    assert "float16" in common_idx.QSAIndexerBackend.supported_kv_cache_dtypes
    assert torch.float16 in amd_qsa.Qwen4ExpQSABackend.supported_dtypes
    assert torch.float16 in ascend_qsa.AscendQSABackend.supported_dtypes
    assert "float16" in ascend_qsa.AscendQSABackend.supported_kv_cache_dtypes
    assert ascend_li.qsa_select_paged_tokens_lightning_v2 is qsa_select_paged_tokens_310p
    assert ascend_gbsa.qsa_gbsa_attention is qsa_gbsa_attention_310p
    assert ascend_qsa.qsa_gbsa_attention is qsa_gbsa_attention_310p
    assert ascend_qsa.qsa_select_paged_tokens_lightning_v2 is qsa_select_paged_tokens_310p
    assert ascend_qsa.qsa_store_cache_rows is qsa_store_cache_rows_vllm_310p
    assert ascend_qsa.qsa_compress_groups_with_ratio is qsa_compress_groups_with_ratio_310p
    assert ascend_qsa.apply_qsa_rope is apply_qsa_rope_310p
    assert amd_idx.apply_qsa_rope is apply_qsa_rope_310p
    assert amd_idx.apply_qsa_rmsnorm is apply_qsa_rmsnorm_310p
    assert ascend_disp.qsa_gbsa_attention is qsa_gbsa_attention_310p

    # Exercise registered custom op torch.ops.vllm.triton_qsa_rmsnorm_mrope in FP16
    if hasattr(getattr(torch.ops, "vllm", None), "triton_qsa_rmsnorm_mrope"):
        t_in = torch.randn((4, 4, 128), dtype=torch.float16, device=DEVICE)
        w_in = torch.zeros((128,), dtype=torch.float16, device=DEVICE)
        cs_in = torch.randn((16, 64), dtype=torch.float16, device=DEVICE)
        p_in = torch.arange(4, dtype=torch.int64, device=DEVICE)
        t_out = torch.ops.vllm.triton_qsa_rmsnorm_mrope(t_in, w_in, cs_in, 1e-6, [], 64, p_in)
        assert t_out.shape == t_in.shape and t_out.dtype == torch.float16 and torch.isfinite(t_out).all()

    # 8C. Verify fast vLLM null-block-0 store preserves all non-zero valid slots & ignores -1
    k_c, _ = _make_strided_kv_caches(4, 16, 1, 32, torch.float16, DEVICE)
    r_vals = torch.randn((3, 1, 32), dtype=torch.float16, device=DEVICE)
    qsa_store_cache_rows_vllm_310p(k_c, torch.tensor([-1, 17, 35], dtype=torch.int64, device=DEVICE), r_vals)
    assert torch.equal(k_c[1, 1], r_vals[1])
    assert torch.equal(k_c[2, 3], r_vals[2])

    print("[PASS] test_qsa_v034_patch_binding_and_single_row_32b_safety")


# ---------------------------------------------------------------------------
# Test 9: Ascend C++ Fused Paths, B=4 MTP=3 (rows=16), 100x NPUGraph Replay & 10L Bench
# ---------------------------------------------------------------------------


def test_qsa_ascendc_full_10layer_bench_and_stress() -> None:
    if not HAS_NPU:
        print("[SKIP] test_qsa_ascendc_full_10layer_bench_and_stress (no NPU)")
        return

    from qwen4.patches import qsa_310p as qsa_mod

    lib = qsa_mod._load_qsa_ascendc_lib()  # noqa: SLF001
    if lib is None:
        print("[SKIP] test_qsa_ascendc_full_10layer_bench_and_stress (libqsa_ascendc_310p.so not active)")
        return

    torch.manual_seed(202604)
    H_q, H_kv, D = 4, 1, 256
    H_idx, D_idx = 4, 128
    compress_ratio, token_topk = 4, 2048
    block_topk = token_topk // compress_ratio
    packed_width = block_topk + compress_ratio - 1
    scale = D ** -0.5

    # 9A. Fused _qsa_split_qkv_norm_rope_impl vs pure-PyTorch fallback (1D & 3D MRoPE)
    rotary = _DummyRotaryEmb(32768, 64, mrope_section=[11, 11, 10]).to(DEVICE)
    qkv = torch.randn((4, (2 * H_q + 2 * H_kv) * D), dtype=torch.float16, device=DEVICE) * 1.5
    qw = torch.randn((D,), dtype=torch.float16, device=DEVICE) * 0.2
    kw = torch.randn((D,), dtype=torch.float16, device=DEVICE) * 0.2
    cs = rotary._match_cos_sin_cache_dtype(qkv)
    pos_3d = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]], dtype=torch.int64, device=DEVICE)
    q_c, k_c, v_c, g_c = qsa_mod._qsa_split_qkv_norm_rope_impl(  # noqa: SLF001
        qkv, qw, kw, cs, pos_3d, H_q, H_kv, D, 64, 1e-6, 1e-6, [11, 11, 10]
    )
    prev_env = os.environ.get("QWEN4_QSA_ASCENDC")
    os.environ["QWEN4_QSA_ASCENDC"] = "0"
    try:
        q_p, k_p, v_p, g_p = qsa_mod._qsa_split_qkv_norm_rope_impl(  # noqa: SLF001
            qkv, qw, kw, cs, pos_3d, H_q, H_kv, D, 64, 1e-6, 1e-6, [11, 11, 10]
        )
    finally:
        if prev_env is None:
            os.environ.pop("QWEN4_QSA_ASCENDC", None)
        else:
            os.environ["QWEN4_QSA_ASCENDC"] = prev_env
    assert _cosine_sim(q_c, q_p) > 0.99999 and _cosine_sim(k_c, k_p) > 0.99999
    assert torch.equal(v_c, v_p) and torch.equal(g_c, g_p)

    # 9B. Fused compress+norm+MRoPE+store vs unfused reference
    comp_c_fused = _make_strided_compressed_cache(16, 32, D_idx, torch.float16, DEVICE)
    comp_c_ref = comp_c_fused.clone()
    ring_c = torch.randn((4, 8, 1, D_idx), dtype=torch.float16, device=DEVICE) * 0.5
    rope_c = torch.randint(0, 1000, (4, 8, 1, 3), dtype=torch.int64, device=DEVICE)
    rbt = torch.tensor([[1]], dtype=torch.int32, device=DEVICE)
    rk = torch.randn((4, 1, D_idx), dtype=torch.float16, device=DEVICE) * 0.5
    rpos = torch.randint(0, 1000, (4, 1, 3), dtype=torch.int64, device=DEVICE)
    t2r4 = torch.zeros(4, dtype=torch.int32, device=DEVICE)
    qsl4 = torch.tensor([0, 4], dtype=torch.int32, device=DEVICE)
    lpos4 = torch.tensor([100, 101, 102, 103], dtype=torch.int64, device=DEVICE)
    cslots4 = torch.tensor([-1, -1, -1, 32 + 25], dtype=torch.int64, device=DEVICE)
    ki_w = torch.randn((D_idx,), dtype=torch.float16, device=DEVICE) * 0.2
    qsa_compress_groups_with_ratio_310p(
        rk, rpos, ring_c, rbt, t2r4, qsl4, lpos4, cslots4, 4, rope_c,
        norm_weight=ki_w, rotary_cache=cs, compressed_cache=comp_c_fused, norm_eps=1e-6,
    )
    os.environ["QWEN4_QSA_ASCENDC"] = "0"
    try:
        qsa_compress_groups_with_ratio_310p(
            rk, rpos, ring_c, rbt, t2r4, qsl4, lpos4, cslots4, 4, rope_c,
            norm_weight=ki_w, rotary_cache=cs, compressed_cache=comp_c_ref, norm_eps=1e-6,
        )
    finally:
        if prev_env is None:
            os.environ.pop("QWEN4_QSA_ASCENDC", None)
        else:
            os.environ["QWEN4_QSA_ASCENDC"] = prev_env
    cos_comp = _cosine_sim(comp_c_fused[1, 25], comp_c_ref[1, 25])
    assert cos_comp > 0.99999, f"Fused compress+norm+MRoPE+store cos={cos_comp}"

    # 9C. B=4 concurrent MTP=3 verify (rows=16, 4 reqs x 4 tokens, variable seq_lens)
    b4_lens = [100, 2048, 5000, 10000]
    page_size = 128
    comp_ps = 32
    m_pages = sum((s + page_size - 1) // page_size for s in b4_lens) + 8
    c_pages = sum(((s // 4) + comp_ps - 1) // comp_ps for s in b4_lens) + 8
    kc4, vc4 = _make_strided_kv_caches(m_pages, page_size, H_kv, D, torch.float16, DEVICE)
    cc4 = _make_strided_compressed_cache(c_pages, comp_ps, D_idx, torch.float16, DEVICE)
    m_bt4 = torch.full((4, 82), -1, dtype=torch.int32, device=DEVICE)
    c_bt4 = torch.full((4, 82), -1, dtype=torch.int32, device=DEVICE)
    mc, cc_i = 1, 1
    for r, s in enumerate(b4_lens):
        mp = (s + page_size - 1) // page_size
        cp = ((s // 4) + comp_ps - 1) // comp_ps
        m_bt4[r, :mp] = torch.arange(mc, mc + mp, dtype=torch.int32, device=DEVICE)
        c_bt4[r, :cp] = torch.arange(cc_i, cc_i + cp, dtype=torch.int32, device=DEVICE)
        mc += mp
        cc_i += cp
    sl4 = torch.tensor(b4_lens, dtype=torch.int32, device=DEVICE)
    t2r16 = torch.tensor([r for r in range(4) for _ in range(4)], dtype=torch.int32, device=DEVICE)
    pos16 = torch.tensor([s - 4 + i for s in b4_lens for i in range(4)], dtype=torch.int64, device=DEVICE)
    qsl16 = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32, device=DEVICE)
    qi16 = torch.randn((16, H_idx, D_idx), dtype=torch.float16, device=DEVICE) * 0.5
    qm16 = torch.randn((16, H_q, D), dtype=torch.float16, device=DEVICE) * 0.5
    meta16 = SimpleNamespace(
        num_actual_tokens=16, block_table=c_bt4, slot_mapping=torch.zeros(16, dtype=torch.int64, device=DEVICE),
        token_to_req=t2r16, logical_positions=pos16, query_start_loc=qsl16, seq_lens=sl4,
        num_prefills=0, max_query_len=4, max_seq_len=max(b4_lens),
    )
    topk16 = torch.full((16, token_topk + 3), -1, dtype=torch.int32, device=DEVICE)
    qsa_select_paged_tokens_310p(qi16, cc4, meta16, token_topk, compress_ratio, topk16)
    out16 = torch.empty_like(qm16)
    qsa_gbsa_attention_310p(qm16, kc4, vc4, topk16[:, :packed_width], m_bt4, t2r16, pos16, sl4, out16)
    ref16 = _qsa_sparse_paged_attention_reference(
        qm16, kc4, vc4, _compact_to_expanded_tokens_reference(topk16[:, :packed_width], pos16, sl4, t2r16, 4),
        m_bt4, t2r16, scale,
    )
    cos_b4_mtp = _cosine_sim(out16, ref16)
    assert cos_b4_mtp > 0.99999, f"B=4 MTP=3 (rows=16) cos={cos_b4_mtp}"

    # 9E. Release-gate row-boundary & redzone check for BOTH output_width=515 AND 2051
    #     across R in (1, 2, 3, 4, 16) and every logical_pos % 4 in {0, 1, 2, 3}!
    for width in (515, 2051):
        for r_cnt in (1, 2, 3, 4, 16):
            for pos_mod in (0, 1, 2, 3):
                base_pos = 100 + pos_mod
                sl_rb = torch.tensor([base_pos + r_cnt + 4], dtype=torch.int32, device=DEVICE)
                bt_rb = torch.full((1, 16), -1, dtype=torch.int32, device=DEVICE)
                bt_rb[0, :4] = torch.arange(1, 5, dtype=torch.int32, device=DEVICE)
                t2r_rb = torch.zeros(r_cnt, dtype=torch.int32, device=DEVICE)
                pos_rb = torch.arange(base_pos, base_pos + r_cnt, dtype=torch.int64, device=DEVICE)
                q_rb = torch.randn((r_cnt, H_idx, D_idx), dtype=torch.float16, device=DEVICE) * 0.5
                meta_rb = SimpleNamespace(
                    num_actual_tokens=r_cnt, block_table=bt_rb,
                    slot_mapping=torch.zeros(r_cnt, dtype=torch.int64, device=DEVICE),
                    token_to_req=t2r_rb, logical_positions=pos_rb,
                    query_start_loc=torch.tensor([0, r_cnt], dtype=torch.int32, device=DEVICE),
                    seq_lens=sl_rb, num_prefills=0, max_query_len=r_cnt, max_seq_len=256,
                )
                # Sentinel redzone buffer: [r_cnt + 2, width] filled with 77777; pass middle [1:r_cnt+1]
                rz = torch.full((r_cnt + 2, width), 77777, dtype=torch.int32, device=DEVICE)
                out_rb = rz[1 : r_cnt + 1]
                qsa_select_paged_tokens_310p(q_rb, cc4, meta_rb, token_topk, compress_ratio, out_rb)
                assert (rz[0] == 77777).all() and (rz[-1] == 77777).all(), f"Redzone clobbered (width={width}, R={r_cnt})!"
                ref_rb = pack_qsa_group_indices_310p(
                    _qsa_select_paged_reference(q_rb, cc4, bt_rb, t2r_rb, pos_rb, sl_rb, token_topk, compress_ratio),
                    pos_rb, sl_rb, t2r_rb, compress_ratio, token_topk,
                )
                assert torch.equal(out_rb[:, 512:515], ref_rb[:, 512:515]), f"Tail mismatch width={width} R={r_cnt} mod={pos_mod}"
                if width > 515:
                    assert (out_rb[:, 515:] == -1).all(), f"Padding error width={width} R={r_cnt}"
                for rr in range(r_cnt):
                    vis_g = (int(pos_rb[rr].item()) + 1) // 4
                    assert out_rb[rr, :vis_g].cpu().tolist() == list(range(vis_g))
                    assert (out_rb[rr, vis_g:512] == -1).all()

    # 9F. Host ABI guard checks (invalid shapes must return -1 without launching)
    s_ptr = qsa_mod._current_npu_stream_ptr()  # noqa: SLF001
    assert lib.launch_qsa_indexer_select_fp16(s_ptr, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 32, 4, 32, 4, 4096, 128, 4, 4, 2051, 1) == -1
    assert lib.launch_qsa_indexer_select_fp16(s_ptr, 0, 0, 0, 0, 0, 0, 0, 0, 2, 1, 4, 4, 32, 4, 4096, 128, 4, 4, 515, 1) == -1
    assert lib.launch_qsa_rmsnorm_rope_fp16(s_ptr, 0, 0, 0, 0, 0, 1, 4, 99, 64, 16, 1e-6, 0, 0, 0) == -1
    assert lib.launch_qsa_sparse_gqa_fp16(s_ptr, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 16, 1, 4, 128, 512, 1, 4, 515, 4, 0, 0, 0, 0, 0, 0, 0.0625) == -1

    # 9G. NPUGraph live input & metadata mutation check (seq_len mutates 512 -> 8192 on same captured graph!)
    max_pages = 256  # 32K context static block_table
    kc_b, vc_b = _make_strided_kv_caches(max_pages + 4, 128, H_kv, D, torch.float16, DEVICE)
    cc_b = _make_strided_compressed_cache(max_pages + 4, 32, D_idx, torch.float16, DEVICE)
    rc_b = torch.randn((8, 8, 1, D_idx), dtype=torch.float16, device=DEVICE) * 0.2
    rp_b = torch.zeros((8, 8, 1, 3), dtype=torch.int64, device=DEVICE)
    rbt_b = torch.tensor([[1]], dtype=torch.int32, device=DEVICE)

    mut_sl = torch.tensor([512], dtype=torch.int32, device=DEVICE)
    mut_mbt = torch.full((1, max_pages), -1, dtype=torch.int32, device=DEVICE)
    mut_cbt = torch.full((1, max_pages), -1, dtype=torch.int32, device=DEVICE)
    mut_mbt[0, :64] = torch.arange(1, 65, dtype=torch.int32, device=DEVICE)
    mut_cbt[0, :64] = torch.arange(1, 65, dtype=torch.int32, device=DEVICE)
    mut_qkv = torch.randn((4, (2 * H_q + 2 * H_kv) * D), dtype=torch.float16, device=DEVICE) * 0.3
    mut_qi = torch.randn((4, H_idx, D_idx), dtype=torch.float16, device=DEVICE) * 0.3
    mut_p1 = torch.arange(508, 512, dtype=torch.int64, device=DEVICE)
    mut_p3 = mut_p1.unsqueeze(0).expand(3, -1).contiguous()
    mut_t2r = torch.zeros(4, dtype=torch.int32, device=DEVICE)
    mut_qsl = torch.tensor([0, 4], dtype=torch.int32, device=DEVICE)
    mut_tk = torch.full((4, token_topk + 3), -1, dtype=torch.int32, device=DEVICE)
    mut_out = torch.zeros((4, H_q, D), dtype=torch.float16, device=DEVICE)
    mut_meta = SimpleNamespace(
        num_actual_tokens=4, block_table=mut_cbt, slot_mapping=torch.zeros(4, dtype=torch.int64, device=DEVICE),
        token_to_req=mut_t2r, logical_positions=mut_p1, query_start_loc=mut_qsl, seq_lens=mut_sl,
        num_prefills=0, max_query_len=4, max_seq_len=32768,
    )
    qi_w0 = torch.zeros(D_idx, dtype=torch.float16, device=DEVICE)

    def _mut_step() -> None:
        qm, _, _, _ = qsa_mod._qsa_split_qkv_norm_rope_impl(  # noqa: SLF001
            mut_qkv, qw, kw, cs, mut_p3, H_q, H_kv, D, 64, 1e-6, 1e-6, [11, 11, 10]
        )
        qi_n = qsa_rmsnorm_mrope_310p(mut_qi, qi_w0, cs, 1e-6, [11, 11, 10], 64, positions=mut_p3)
        qsa_select_paged_tokens_310p(qi_n, cc_b, mut_meta, token_topk, 4, mut_tk)
        qsa_gbsa_attention_310p(qm.view(4, H_q, D), kc_b, vc_b, mut_tk[:, :packed_width], mut_mbt, mut_t2r, mut_p1, mut_sl, mut_out)

    st_m = torch.npu.Stream()
    with torch.npu.stream(st_m):
        _mut_step()
    torch.npu.synchronize()
    g_mut = torch.npu.NPUGraph()
    with torch.npu.graph(g_mut, stream=st_m):
        _mut_step()
    torch.npu.synchronize()

    # Mutate seq_len 512 -> 8192 + new random QKV/QI + new positions, replay graph, compare vs eager!
    mut_sl.fill_(8192)
    mut_p1.copy_(torch.arange(8188, 8192, dtype=torch.int64, device=DEVICE))
    mut_p3.copy_(mut_p1.unsqueeze(0).expand(3, -1))
    mut_qkv.copy_(torch.randn_like(mut_qkv) * 0.4)
    mut_qi.copy_(torch.randn_like(mut_qi) * 0.4)
    mut_out.zero_()
    g_mut.replay()
    torch.npu.synchronize()
    got_mut = mut_out.clone()
    mut_out.zero_()
    _mut_step()
    torch.npu.synchronize()
    cos_mut = _cosine_sim(got_mut, mut_out)
    assert cos_mut > 0.99999, f"NPUGraph live mutation 512->8192 cos={cos_mut}"

    # 9H. 10-layer QSA End-to-End NPUGraph 100x Replay + Before/After Benchmark

    def _bench_10l_mode(rows: int, seq_len: int, ascendc: bool) -> float:
        os.environ["QWEN4_QSA_ASCENDC"] = "1" if ascendc else "0"
        sl_t = torch.tensor([seq_len], dtype=torch.int32, device=DEVICE)
        mbt = torch.full((1, max_pages), -1, dtype=torch.int32, device=DEVICE)
        cbt = torch.full((1, max_pages), -1, dtype=torch.int32, device=DEVICE)
        mp = (seq_len + 127) // 128
        cp = ((seq_len // 4) + 31) // 32
        mbt[0, :mp] = torch.arange(1, 1 + mp, dtype=torch.int32, device=DEVICE)
        cbt[0, :cp] = torch.arange(1, 1 + cp, dtype=torch.int32, device=DEVICE)
        qkv_t = torch.randn((rows, (2 * H_q + 2 * H_kv) * D), dtype=torch.float16, device=DEVICE) * 0.3
        qi_t = torch.randn((rows, H_idx, D_idx), dtype=torch.float16, device=DEVICE) * 0.3
        rk_t = torch.randn((rows, 1, D_idx), dtype=torch.float16, device=DEVICE) * 0.3
        p1 = torch.arange(seq_len - rows, seq_len, dtype=torch.int64, device=DEVICE)
        p3 = p1.unsqueeze(0).expand(3, -1).contiguous()
        rpos_t = p1.view(rows, 1, 1).expand(rows, 1, 3).contiguous()
        t2r_t = torch.zeros(rows, dtype=torch.int32, device=DEVICE)
        qsl_t = torch.tensor([0, rows], dtype=torch.int32, device=DEVICE)
        cslots = torch.tensor([32 + ((seq_len - rows + i) // 4) if ((seq_len - rows + i + 1) % 4 == 0) else -1 for i in range(rows)], dtype=torch.int64, device=DEVICE)
        rslots = torch.tensor([8 + ((seq_len - rows + i) % 8) for i in range(rows)], dtype=torch.int64, device=DEVICE)
        mslots = torch.tensor([128 + ((seq_len - rows + i) % 128) for i in range(rows)], dtype=torch.int64, device=DEVICE)
        tk_buf = torch.full((rows, token_topk + 3), -1, dtype=torch.int32, device=DEVICE)
        o_buf = torch.zeros((rows, H_q, D), dtype=torch.float16, device=DEVICE)
        meta_b = SimpleNamespace(
            num_actual_tokens=rows, block_table=cbt, slot_mapping=cslots,
            token_to_req=t2r_t, logical_positions=p1, query_start_loc=qsl_t, seq_lens=sl_t,
            num_prefills=0, max_query_len=rows, max_seq_len=32768,
        )
        qi_w = torch.zeros(D_idx, dtype=torch.float16, device=DEVICE)
        qn_m = SimpleNamespace(weight=qw, variance_epsilon=1e-6)
        kn_m = SimpleNamespace(weight=kw, variance_epsilon=1e-6)
        qin_m = SimpleNamespace(weight=qi_w, variance_epsilon=1e-6)

        def _one_layer() -> None:
            if ascendc:
                qm, km, vm, _ = qsa_mod._qsa_split_qkv_norm_rope_impl(  # noqa: SLF001
                    qkv_t, qw, kw, cs, p3, H_q, H_kv, D, 64, 1e-6, 1e-6, [11, 11, 10]
                )
                qi_n = qsa_rmsnorm_mrope_310p(qi_t, qi_w, cs, 1e-6, [11, 11, 10], 64, positions=p3)
                qsa_compress_groups_with_ratio_310p(
                    rk_t, rpos_t, rc_b, rbt_b, t2r_t, qsl_t, p1, cslots, 4, rp_b,
                    norm_weight=ki_w, rotary_cache=cs, compressed_cache=cc_b, norm_eps=1e-6,
                )
                qsa_store_cache_rows_vllm_310p(rc_b, rslots, rk_t)
                qsa_store_cache_rows_vllm_310p(rp_b, rslots, rpos_t)
                qsa_select_paged_tokens_310p(qi_n, cc_b, meta_b, token_topk, 4, tk_buf)
                lib.launch_qsa_store_kv_fp16(
                    qsa_mod._current_npu_stream_ptr(),  # noqa: SLF001
                    kc_b.data_ptr(), vc_b.data_ptr(), mslots.data_ptr(), km.data_ptr(), vm.data_ptr(),
                    rows, kc_b.shape[0], kc_b.shape[1], H_kv * D,
                    kc_b.stride(0), kc_b.stride(1), vc_b.stride(0), vc_b.stride(1),
                )
                qsa_gbsa_attention_310p(
                    qm.view(rows, H_q, D), kc_b, vc_b, tk_buf[:, :packed_width], mbt, t2r_t, p1, sl_t, o_buf
                )
            else:
                qg, k0, v0 = qkv_t.split([H_q * D * 2, H_kv * D, H_kv * D], dim=-1)
                q0, _ = qg.view(rows, H_q, 2 * D).chunk(2, dim=-1)
                qm = apply_qsa_rope_310p(rotary, p3, apply_qsa_rmsnorm_310p(qn_m, q0.reshape(rows, H_q, D)))
                km = apply_qsa_rope_310p(rotary, p3, apply_qsa_rmsnorm_310p(kn_m, k0.view(rows, H_kv, D)))
                qi_n = apply_qsa_rope_310p(rotary, p3, apply_qsa_rmsnorm_310p(qin_m, qi_t))
                pooled, fpos = qsa_compress_groups_with_ratio_310p(
                    rk_t, rpos_t, rc_b, rbt_b, t2r_t, qsl_t, p1, cslots, 4, rp_b
                )
                normed = apply_qsa_rope_310p(rotary, fpos.transpose(0, 1), apply_qsa_rmsnorm_310p(qin_m, pooled))
                qsa_store_cache_rows_vllm_310p(cc_b, cslots, normed)
                qsa_store_cache_rows_vllm_310p(rc_b, rslots, rk_t)
                qsa_store_cache_rows_vllm_310p(rp_b, rslots, rpos_t)
                qsa_select_paged_tokens_310p(qi_n, cc_b, meta_b, token_topk, 4, tk_buf)
                qsa_store_cache_rows_vllm_310p(kc_b, mslots, km)
                qsa_store_cache_rows_vllm_310p(vc_b, mslots, v0.view(rows, H_kv, D))
                qsa_gbsa_attention_310p(qm, kc_b, vc_b, tk_buf[:, :packed_width], mbt, t2r_t, p1, sl_t, o_buf)

        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            _one_layer()
        torch.npu.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            for _ in range(10):
                _one_layer()
        torch.npu.synchronize()
        # 100x replay stability check + timing
        for _ in range(10):
            g.replay()
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            g.replay()
        torch.npu.synchronize()
        assert torch.isfinite(o_buf).all()
        return (time.perf_counter() - t0) * 1000.0 / 100.0

    try:
        print(f"[PASS] test_qsa_ascendc_stress: fused_comp_cos={cos_comp:.7f}, B4_MTP3_rows16_cos={cos_b4_mtp:.7f}")
        for label, rows in (("B=1 decode (q=1)", 1), ("B=1 MTP=3  (q=4)", 4)):
            for seq_len in (512, 2048, 8192, 16384):
                ms_py = _bench_10l_mode(rows, seq_len, ascendc=False)
                ms_cpp = _bench_10l_mode(rows, seq_len, ascendc=True)
                print(
                    f"[BENCH 10L] {label} seq={seq_len:5d} | PyTorch={ms_py:6.2f} ms -> "
                    f"AscendC={ms_cpp:5.2f} ms ({ms_py / max(ms_cpp, 1e-6):5.2f}x speedup, -{ms_py - ms_cpp:5.2f} ms)"
                )
    finally:
        if prev_env is None:
            os.environ.pop("QWEN4_QSA_ASCENDC", None)
        else:
            os.environ["QWEN4_QSA_ASCENDC"] = prev_env


def main() -> None:
    print(f"Running QSA 310P test suite on device={DEVICE} (HAS_NPU={HAS_NPU})")
    test_qsa_rmsnorm_mrope_1d_and_mrope()
    test_qsa_store_cache_rows_strided_and_slot0_collision()
    test_qsa_streaming_compression_and_state_store()
    test_qsa_indexer_selection_decode_prefill_variable_seqlens()
    test_qsa_sparse_paged_attention_full_scenarios()
    test_qsa_end_to_end_npugraph_replay_and_bench()
    test_qsa_aux_prep_helpers()
    test_qsa_v034_patch_binding_and_single_row_32b_safety()
    test_qsa_ascendc_full_10layer_bench_and_stress()
    print("ALL QSA 310P TESTS PASSED!")


if __name__ == "__main__":
    main()
