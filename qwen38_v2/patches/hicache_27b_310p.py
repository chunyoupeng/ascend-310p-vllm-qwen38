# SPDX-License-Identifier: Apache-2.0
"""Host pinned-DRAM HiCache secondary tri-state prefix pool for Qwen3.8-27B TP4 on 310P3.

Opt-in via ``QWEN38_HICACHE=1`` (default ``0``). Budgets controlled by:
  - ``QWEN38_HICACHE_MAX_GIB`` (default ``8.0`` GiB/rank; 1x 20K prefix ~ 356 MiB/rank)
  - ``QWEN38_HICACHE_MIN_TOKENS`` (default ``4096``, aligned to 512-token Mamba boundary)

Backs up and restores the synchronized 512-aligned tri-state tuple:
  1. 16-layer Full-Attention NZ64 (K, V) pages (32 KiB/page each, 32B-aligned)
  2. 48-layer GDN Mamba (conv_state, ssm_state) checkpoint slot at H_512
  3. Optional DFlash2 2048-token draft ring (k_ring, v_ring, ring_pos, low)

310P3 hardware redlines respected:
  - Uses ``pin_memory=True`` host allocations (never ``aclrtHostRegister``).
  - Uses 1D ``index_select`` / ``index_copy_`` and 32B-aligned contiguous page runs
    (never 2D fancy indexing or unaligned slice ``copy_``).
  - Enforces full prefix SHA256 + cache_salt cryptographic identity & D2H event fence.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import functools
import hashlib
import logging
import os
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)
MAMBA_ALIGN = 512
KV_PAGE_SIZE = 64
PAGES_PER_ALIGN = MAMBA_ALIGN // KV_PAGE_SIZE  # 8 NZ64 pages per 512-token boundary


def is_hicache_enabled() -> bool:
    return os.getenv("QWEN38_HICACHE", "0") == "1"


def compute_prefix_identity(
    token_ids: np.ndarray | Sequence[int],
    boundary: int,
    cache_salt: str | None = None,
) -> tuple[str, int, bytes]:
    """Compute collision-resistant (salt_digest_hex, boundary_512, prefix_sha256) key."""
    if boundary <= 0 or (boundary % MAMBA_ALIGN) != 0:
        raise ValueError(f"HiCache boundary must be a positive multiple of {MAMBA_ALIGN}, got {boundary}")
    arr = np.asarray(token_ids[:boundary], dtype=np.int32)
    if arr.shape != (boundary,):
        raise ValueError(f"Expected at least {boundary} prefix tokens, got {arr.shape}")
    arr_c = np.ascontiguousarray(arr)
    salt_tag = hashlib.sha256((cache_salt or "").encode("utf-8")).hexdigest()[:16]
    digest = hashlib.sha256(arr_c.view(np.uint8)).digest()
    return salt_tag, int(boundary), digest


def _alloc_pinned_like(src, torch, *, pin: bool):
    use_pin = bool(pin and src.device.type == "npu")
    try:
        return torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=use_pin)
    except RuntimeError:
        return torch.empty(src.shape, dtype=src.dtype, device="cpu", pin_memory=False)


def _coalesce_runs(ids: Sequence[int]) -> list[tuple[int, int, int]]:
    """Coalesce page/block IDs into (host_offset, dev_start, run_len) contiguous runs."""
    runs: list[tuple[int, int, int]] = []
    for idx, bid in enumerate(ids):
        b = int(bid)
        if runs:
            h0, d0, length = runs[-1]
            if b == d0 + length and idx == h0 + length:
                runs[-1] = (h0, d0, length + 1)
                continue
        runs.append((idx, b, 1))
    return runs


@dataclass
class HiCacheEntry:
    key: tuple[str, int, bytes]
    boundary: int
    attn_kv_host: list[tuple[Any, Any]]
    gdn_state_host: list[tuple[Any, ...]]
    draft_ring_host: tuple[int, Any, Any, Any] | None
    nbytes: int
    ready_event: Any = None

    def is_ready(self) -> bool:
        if self.ready_event is None:
            return True
        query_fn = getattr(self.ready_event, "query", None)
        return bool(query_fn()) if callable(query_fn) else True


class HiCachePool:
    """Per-rank pinned host DRAM LRU pool for 512-aligned Qwen3.8-27B tri-state prefixes."""

    def __init__(
        self,
        *,
        max_bytes: int | None = None,
        min_tokens: int | None = None,
        pin_memory: bool = True,
    ) -> None:
        max_gib = float(os.getenv("QWEN38_HICACHE_MAX_GIB", "8.0"))
        self.max_bytes = int(max_bytes if max_bytes is not None else max_gib * (1024**3))
        self.min_tokens = int(min_tokens if min_tokens is not None else os.getenv("QWEN38_HICACHE_MIN_TOKENS", "4096"))
        self.pin_memory = pin_memory
        self.used_bytes = 0
        self._entries: OrderedDict[tuple[str, int, bytes], HiCacheEntry] = OrderedDict()
        self._d2h_stream: Any = None
        self.hits = 0
        self.misses = 0
        self.saves = 0
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._entries)

    def _evict_for(self, needed_bytes: int) -> bool:
        if needed_bytes > self.max_bytes:
            return False
        while self._entries and (self.used_bytes + needed_bytes > self.max_bytes):
            _, victim = self._entries.popitem(last=False)
            self.used_bytes -= victim.nbytes
            self.evictions += 1
        return (self.used_bytes + needed_bytes) <= self.max_bytes

    def _ensure_side_stream(self, device, torch):
        if device.type != "npu" or not hasattr(torch, "npu"):
            return None
        if self._d2h_stream is None and hasattr(torch.npu, "Stream"):
            self._d2h_stream = torch.npu.Stream()
        return self._d2h_stream

    def save_tri_state(
        self,
        *,
        token_ids: np.ndarray | Sequence[int],
        boundary: int,
        attn_layers: Sequence[tuple[Any, Any]],
        page_ids: Sequence[int],
        gdn_layers: Sequence[Sequence[Any]],
        mamba_block_id: int,
        draft_snapshot: tuple[int, Any, Any, Any] | None = None,
        cache_salt: str | None = None,
    ) -> bool:
        """Asynchronously back up [0 : boundary] tri-state from HBM to pinned host DRAM."""
        import torch

        aligned = (int(boundary) // MAMBA_ALIGN) * MAMBA_ALIGN
        if aligned < self.min_tokens or aligned <= 0:
            return False
        num_pages = aligned // KV_PAGE_SIZE
        if len(page_ids) < num_pages or mamba_block_id < 0:
            return False
        key = compute_prefix_identity(token_ids, aligned, cache_salt=cache_salt)
        if key in self._entries:
            self._entries.move_to_end(key)
            return True

        pages = [int(p) for p in page_ids[:num_pages]]
        if any(p < 0 for p in pages):
            return False

        # Estimate exact byte footprint before allocating/evicting.
        est_bytes = 0
        for k_cache, v_cache in attn_layers:
            page_elems = int(k_cache[0].numel())
            est_bytes += num_pages * page_elems * k_cache.element_size()
            est_bytes += num_pages * int(v_cache[0].numel()) * v_cache.element_size()
        for states in gdn_layers:
            for st in states:
                est_bytes += int(st[mamba_block_id].numel()) * st.element_size()
        if draft_snapshot is not None:
            _, dk, dv, dpos = draft_snapshot
            est_bytes += sum(int(t.numel()) * t.element_size() for t in (dk, dv, dpos))

        if not self._evict_for(est_bytes):
            return False

        ref_dev = attn_layers[0][0].device if attn_layers else torch.device("cpu")
        side = self._ensure_side_stream(ref_dev, torch)
        ready_ev = None
        if side is not None and hasattr(torch.npu, "Event"):
            main_ev = torch.npu.Event()
            main_ev.record(torch.npu.current_stream())
            side.wait_event(main_ev)

        idx_1d = torch.tensor(pages, dtype=torch.int64, device=ref_dev)
        attn_host: list[tuple[Any, Any]] = []
        gdn_host: list[tuple[Any, ...]] = []
        draft_host: tuple[int, Any, Any, Any] | None = None

        ctx = torch.npu.stream(side) if side is not None else _nullcontext()
        with ctx:
            for k_cache, v_cache in attn_layers:
                # 1D index_select avoids 310P3 2D AICPU fallback and guarantees 32B page alignment.
                k_sel = k_cache.index_select(0, idx_1d)
                v_sel = v_cache.index_select(0, idx_1d)
                kh = _alloc_pinned_like(k_sel, torch, pin=self.pin_memory)
                vh = _alloc_pinned_like(v_sel, torch, pin=self.pin_memory)
                kh.copy_(k_sel, non_blocking=True)
                vh.copy_(v_sel, non_blocking=True)
                attn_host.append((kh, vh))

            for states in gdn_layers:
                layer_snaps = []
                for st in states:
                    src_blk = st[mamba_block_id]
                    if (src_blk.numel() * src_blk.element_size()) % 32 != 0:
                        src_blk = src_blk.contiguous()
                    sh = _alloc_pinned_like(src_blk, torch, pin=self.pin_memory)
                    sh.copy_(src_blk, non_blocking=True)
                    layer_snaps.append(sh)
                gdn_host.append(tuple(layer_snaps))

            if draft_snapshot is not None:
                low, dk, dv, dpos = draft_snapshot
                valid = (dpos >= low) & (dpos < aligned)
                mask = valid.view(1, 1, -1, 1)
                dk_clean = torch.where(mask, dk, torch.zeros_like(dk))
                dv_clean = torch.where(mask, dv, torch.zeros_like(dv))
                dp_clean = torch.where(valid, dpos, torch.full_like(dpos, -1))
                dkh = _alloc_pinned_like(dk_clean, torch, pin=self.pin_memory)
                dvh = _alloc_pinned_like(dv_clean, torch, pin=self.pin_memory)
                dph = _alloc_pinned_like(dp_clean, torch, pin=self.pin_memory)
                dkh.copy_(dk_clean, non_blocking=True)
                dvh.copy_(dv_clean, non_blocking=True)
                dph.copy_(dp_clean, non_blocking=True)
                draft_host = (int(low), dkh, dvh, dph)

            if side is not None and hasattr(torch.npu, "Event"):
                ready_ev = torch.npu.Event()
                ready_ev.record(side)

        entry = HiCacheEntry(
            key=key,
            boundary=aligned,
            attn_kv_host=attn_host,
            gdn_state_host=gdn_host,
            draft_ring_host=draft_host,
            nbytes=est_bytes,
            ready_event=ready_ev,
        )
        self._entries[key] = entry
        self.used_bytes += est_bytes
        self.saves += 1
        return True

    def find_longest_match(
        self,
        token_ids: np.ndarray | Sequence[int],
        max_tokens: int,
        cache_salt: str | None = None,
    ) -> HiCacheEntry | None:
        """Locate the longest ready 512-aligned tri-state snapshot strictly < max_tokens."""
        top = ((int(max_tokens) - 1) // MAMBA_ALIGN) * MAMBA_ALIGN
        for boundary in range(top, self.min_tokens - 1, -MAMBA_ALIGN):
            key = compute_prefix_identity(token_ids, boundary, cache_salt=cache_salt)
            entry = self._entries.get(key)
            if entry is not None and entry.is_ready():
                self._entries.move_to_end(key)
                return entry
        return None

    def restore_tri_state(
        self,
        *,
        token_ids: np.ndarray | Sequence[int],
        boundary: int,
        attn_layers: Sequence[tuple[Any, Any]],
        dst_page_ids: Sequence[int],
        gdn_layers: Sequence[Sequence[Any]],
        dst_mamba_block_id: int,
        dst_draft_ring: tuple[Any, Any, Any] | None = None,
        cache_salt: str | None = None,
    ) -> tuple[bool, int | None]:
        """Restore verified tri-state from pinned host DRAM into freshly allocated HBM blocks."""
        import torch

        if boundary <= 0 or (boundary % MAMBA_ALIGN) != 0:
            self.misses += 1
            return False, None
        key = compute_prefix_identity(token_ids, boundary, cache_salt=cache_salt)
        entry = self._entries.get(key)
        if entry is None or not entry.is_ready():
            self.misses += 1
            return False, None
        num_pages = boundary // KV_PAGE_SIZE
        if (
            len(dst_page_ids) < num_pages
            or dst_mamba_block_id < 0
            or len(attn_layers) != len(entry.attn_kv_host)
            or len(gdn_layers) != len(entry.gdn_state_host)
        ):
            self.misses += 1
            return False, None

        pages = [int(p) for p in dst_page_ids[:num_pages]]
        if any(p < 0 for p in pages):
            self.misses += 1
            return False, None

        runs = _coalesce_runs(pages)
        use_bulk_scatter = len(runs) > 4 and len(set(pages)) == num_pages
        dst_idx_1d = None
        for (k_cache, v_cache), (kh, vh) in zip(attn_layers, entry.attn_kv_host):
            page_bytes = int(k_cache[0].numel()) * k_cache.element_size()
            if page_bytes % 32 != 0:
                raise RuntimeError(f"310P3 redline: KV page byte size {page_bytes} is not 32B-aligned")
            if use_bulk_scatter:
                if dst_idx_1d is None or dst_idx_1d.device != k_cache.device:
                    dst_idx_1d = torch.tensor(pages, dtype=torch.int64, device=k_cache.device)
                k_dev = kh.to(device=k_cache.device, non_blocking=True)
                v_dev = vh.to(device=v_cache.device, non_blocking=True)
                k_cache.index_copy_(0, dst_idx_1d, k_dev)
                v_cache.index_copy_(0, dst_idx_1d, v_dev)
            else:
                for h0, d0, rlen in runs:
                    k_cache[d0 : d0 + rlen].copy_(kh[h0 : h0 + rlen], non_blocking=True)
                    v_cache[d0 : d0 + rlen].copy_(vh[h0 : h0 + rlen], non_blocking=True)

        for states, snaps in zip(gdn_layers, entry.gdn_state_host):
            for st, sh in zip(states, snaps):
                blk_bytes = int(st[dst_mamba_block_id].numel()) * st.element_size()
                if blk_bytes % 32 != 0:
                    raise RuntimeError(f"310P3 redline: GDN block byte size {blk_bytes} is not 32B-aligned")
                st[dst_mamba_block_id].copy_(sh, non_blocking=True)

        restored_low: int | None = None
        if dst_draft_ring is not None and entry.draft_ring_host is not None:
            dk_dst, dv_dst, dpos_dst = dst_draft_ring
            low, dkh, dvh, dph = entry.draft_ring_host
            dk_dst.copy_(dkh, non_blocking=True)
            dv_dst.copy_(dvh, non_blocking=True)
            dpos_dst.copy_(dph, non_blocking=True)
            restored_low = int(low)

        self._entries.move_to_end(key)
        self.hits += 1
        return True, restored_low


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


_GLOBAL_POOL: HiCachePool | None = None


def get_hicache_pool() -> HiCachePool:
    global _GLOBAL_POOL
    if _GLOBAL_POOL is None:
        _GLOBAL_POOL = HiCachePool()
    return _GLOBAL_POOL


def install(on_module_imported=None) -> dict[str, str]:
    if not is_hicache_enabled():
        return {"hicache_27b_310p": "disabled"}
    pool = get_hicache_pool()
    logger.warning(
        "[HiCache-310P] Armed host pinned-DRAM secondary tri-state pool (max_GiB=%.2f, min_tokens=%d)",
        pool.max_bytes / (1024**3),
        pool.min_tokens,
    )
    return {"hicache_27b_310p": "ok"}
