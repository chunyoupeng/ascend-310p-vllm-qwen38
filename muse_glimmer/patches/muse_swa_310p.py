# SPDX-License-Identifier: Apache-2.0
"""Exact-window eager fallback for the 0.34 *310P* attention implementation.

Unlike its parent class, AscendAttentionBackendImpl310 ignores sliding_window
in paged, flash and splitfuse paths. Run native below the boundary, otherwise
read only live NZ pages and compute a banded causal reference. This is a
correctness baseline, NOT an ACLGraph kernel: metadata lists change per step.
"""

import torch


def _gather(cache, pages, begin, end):
    """NZ [page, D/16, block_size, 16] -> [tokens, D], single local KV head."""
    if cache.ndim != 4 or cache.shape[-1] != 16:
        raise ValueError(f"Expected 310P NZ cache; got {cache.shape}")
    block = cache.shape[2]
    ids = pages[begin // block : (end + block - 1) // block]
    x = cache.index_select(0, ids)
    x = x.transpose(1, 2).contiguous().view(-1, cache.shape[1] * 16)
    start = begin % block
    return x[start : start + end - begin]


def _window_attention(q, k, v, window, scale):
    """Group all Q heads in a single GEMM per tile; Q is suffix-aligned."""
    n, heads, dim = q.shape
    past = len(k) - n
    out = torch.empty_like(q)
    for start in range(0, n, 128):
        stop = min(start + 128, n)
        first = max(0, past + start - window + 1)
        last = past + stop
        tile = q[start:stop].reshape(-1, dim)
        scores = (tile @ k[first:last].T).float() * scale
        scores = scores.view(stop - start, heads, last - first)
        if stop - start > 1:
            positions = torch.arange(first, last, device=q.device, dtype=torch.int32)
            distance = positions[-(stop - start) :, None] - positions[None, :]
            mask = (distance < 0) | (distance >= window)
            scores.masked_fill_(mask[:, None, :], float("-inf"))
        weights = scores.softmax(-1).to(q.dtype).view(-1, last - first)
        out[start:stop] = (weights @ v[first:last]).view(-1, heads, dim)
    return out


def paged_window(impl, query, key, value, metadata, output):
    """Called *after* reshape_and_cache, on 310P using TP=4, PP=1."""
    if impl.num_kv_heads != 1:
        raise ValueError("Muse 310P SWA reference expects one local KV head (TP=4)")
    window = impl.sliding_window
    dim = impl.head_size
    q = query.view(-1, impl.num_heads, dim)
    out = output.view_as(q)
    start = 0
    for i, (end, seq_len) in enumerate(
        zip(metadata.actual_seq_lengths_q, metadata.seq_lens_list, strict=True)
    ):
        end = min(end, metadata.num_actual_tokens)
        if end <= start:
            continue
        past = seq_len - (end - start)
        if past < 0:
            raise ValueError("Invalid Muse qLen / seqLen metadata")
        first = max(0, past - window + 1)

        # Current K,V are available directly. Avoid reading invalidated pages
        # of a long prefill from the scheduler's sliding-window cache.
        def kv(cache, current):
            if current is None:
                return _gather(cache, metadata.block_tables[i], first, seq_len)
            tail = current[start:end].reshape(-1, dim)
            if past == first:
                return tail
            prefix = _gather(cache, metadata.block_tables[i], first, past)
            return torch.cat((prefix, tail), dim=0)

        k = kv(impl.key_cache, key)
        v = kv(impl.value_cache, value)
        out[start:end] = _window_attention(q[start:end], k, v, window, impl.scale)
        start = end
    if start != metadata.num_actual_tokens:
        raise ValueError("Missing Muse query metadata")
    out[start:].zero_()
    return output


def install_window(impl):
    """Scope the fallback to this model's SWA layers, not draft/vision ops."""
    if type(impl).__name__ != "AscendAttentionBackendImpl310":
        return
    native = impl.forward_impl

    def forward_impl(query, key, value, kv_cache, attn_metadata, output):
        if query.device.type == "npu" and torch.npu.is_current_stream_capturing():
            raise RuntimeError(
                "Muse SWA fallback requires --enforce-eager (no ACLGraph)"
            )
        if max(attn_metadata.seq_lens_list, default=0) <= impl.sliding_window:
            return native(query, key, value, kv_cache, attn_metadata, output)
        return paged_window(impl, query, key, value, attn_metadata, output)

    impl.forward_impl = forward_impl
