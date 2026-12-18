# SPDX-License-Identifier: Apache-2.0
"""v12 Mid-Chunk Checkpoint coordinator for 512-aligned Mamba tail elimination.

Eliminates tiny trailing prefill chunks (e.g. the 32-token tail after 19,968 in
20,000-token cold prefill) while keeping 100% exact 512-aligned prefix-cache
semantics:

1. Scheduler (`v7_long_prefill.py`): when `QWEN38_V12_MID_CHUNK_CKPT=1` and a
   single prefill step leaves a trailing unaligned tail `0 < tail <= max_tail`
   (default 511) that fits within `budget` (<= 4096), merge the tail into the
   preceding chunk (e.g. 20K chunk 5 runs 3616 rows instead of 3584 + 32, and
   warm 30K + ~2.4K incremental turns run in a single merged chunk).
2. ModelState (`prefix_cache_27b_310p.py`): during `preprocess_state` (100%
   host numpy arrays, zero device syncs), detect that the step crosses a
   512-aligned Mamba boundary `aligned = (computed_after // mamba_bs) * mamba_bs`
   with `num_comp < aligned < computed_after` and publish a `MidChunkCkptPlan`
   identifying `ckpt_offset = aligned - num_comp` and the exact physical
   `ckpt_slot` for every GDN layer.
3. GDN kernels (`v11_conv_nz.cpp`, `v8_conv.cpp`/`v10_conv.cpp`, `v11_ho.cpp`
   via `v9_halfstate.py` and `gdn_ascendc_27b.py`): save the exact 3-row raw
   conv history and FP32 SSM state at `ckpt_offset` mid-kernel into `ckpt_slot`
   without breaking kernel launch, then continue the remaining tail rows into
   the working slot.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_MAX_TAIL = 511
_CURRENT_PLAN: MidChunkCkptPlan | None = None


def is_enabled() -> bool:
    return os.getenv('QWEN38_V12_MID_CHUNK_CKPT', '0').strip().lower() in ('1', 'true', 'yes', 'on')


def max_merge_tail() -> int:
    val = int(os.getenv('QWEN38_V12_MERGE_TAIL_MAX', str(DEFAULT_MAX_TAIL)))
    if not (1 <= val <= 511):
        raise ValueError(f'QWEN38_V12_MERGE_TAIL_MAX must be in 1..511, got {val}')
    return val


def compute_mid_chunk_merge(
    num_computed: int,
    num_prompt: int,
    budget: int,
    *,
    mamba_block_size: int = 512,
    max_tail: int | None = None,
) -> tuple[int, int] | None:
    """Return ``(merged_tokens, ckpt_offset)`` when trailing tail can merge, else ``None``.

    Conditions:
    - ``mamba_block_size >= 64`` and ``mamba_block_size % 64 == 0``
    - ``0 < tail <= max_tail`` where ``aligned = (num_prompt // mamba_block_size) * mamba_block_size``
    - ``num_computed < aligned`` (has not yet passed the checkpoint boundary)
    - ``remaining = num_prompt - num_computed <= min(budget, 4096)``
    - ``ckpt_offset = aligned - num_computed >= mamba_block_size`` and ``ckpt_offset % 64 == 0``
    """
    if max_tail is None:
        max_tail = max_merge_tail()
    if (mamba_block_size < 64 or (mamba_block_size % 64) != 0
            or num_computed < 0 or num_prompt <= num_computed or budget <= 0):
        return None
    aligned = (num_prompt // mamba_block_size) * mamba_block_size
    tail = num_prompt - aligned
    if tail <= 0 or tail > max_tail:
        return None
    if num_computed >= aligned:
        return None
    remaining = num_prompt - num_computed
    if remaining > min(budget, 4096):
        return None
    ckpt_offset = aligned - num_computed
    if ckpt_offset < mamba_block_size or (ckpt_offset % 64) != 0:
        return None
    return remaining, ckpt_offset


@dataclass
class MidChunkCkptPlan:
    total_rows: int
    ckpt_offset: int
    ckpt_slot_by_layer: dict[str, int]
    work_slot_by_layer: dict[str, int] = field(default_factory=dict)
    _slot_tensors: dict[tuple[Any, int], Any] = field(default_factory=dict, repr=False)

    def get_layer_ckpt(self, layer_name: str, device: Any, torch_mod: Any) -> tuple[int, int, Any] | None:
        slot_id = self.ckpt_slot_by_layer.get(layer_name)
        if slot_id is None or slot_id < 0:
            return None
        key = (device, slot_id)
        tensor = self._slot_tensors.get(key)
        if tensor is None:
            tensor = torch_mod.tensor([slot_id], dtype=torch_mod.int32, device=device)
            self._slot_tensors[key] = tensor
        return self.ckpt_offset, slot_id, tensor


def set_step_plan(plan: MidChunkCkptPlan | None) -> None:
    global _CURRENT_PLAN
    _CURRENT_PLAN = plan


def get_step_plan() -> MidChunkCkptPlan | None:
    return _CURRENT_PLAN


def clear_step_plan() -> None:
    global _CURRENT_PLAN
    _CURRENT_PLAN = None


def build_step_plan_from_mamba_state(
    *,
    num_reqs: int,
    num_computed: int,
    q_len: int,
    mamba_block_size: int,
    mamba_group_ids: Any,
    block_tables_np: tuple[Any, ...],
    kv_cache_config: Any,
    null_block_id: int = 0,
) -> MidChunkCkptPlan | None:
    """Build a zero-sync mid-chunk checkpoint plan from host Mamba block tables.

    Fires only for single-request prefill steps that cross a 512-aligned Mamba
    boundary and continue into a partial tail block (`num_computed < aligned < computed_after`).
    """
    if not is_enabled() or num_reqs != 1 or q_len <= 0 or mamba_block_size < 64 or (mamba_block_size % 64) != 0:
        return None
    computed_after = num_computed + q_len
    aligned = (computed_after // mamba_block_size) * mamba_block_size
    if not (num_computed < aligned < computed_after):
        return None
    ckpt_offset = aligned - num_computed
    if ckpt_offset < 64 or (ckpt_offset % 64) != 0:
        return None
    ckpt_col = aligned // mamba_block_size - 1
    work_col = (computed_after + mamba_block_size - 1) // mamba_block_size - 1
    if ckpt_col < 0 or work_col < 0 or ckpt_col == work_col:
        return None
    if kv_cache_config is None or not mamba_group_ids:
        return None

    ckpt_slot_by_layer: dict[str, int] = {}
    work_slot_by_layer: dict[str, int] = {}
    for group_id in mamba_group_ids:
        bt_group = block_tables_np[group_id]
        if bt_group.shape[0] < 1:
            continue
        block_ids = bt_group[0]
        num_cols = int(block_ids.shape[0])
        if ckpt_col >= num_cols or work_col >= num_cols:
            return None
        ckpt_block = int(block_ids[ckpt_col])
        work_block = int(block_ids[work_col])
        if ckpt_block == null_block_id or work_block == null_block_id or ckpt_block == work_block:
            return None
        group = kv_cache_config.kv_cache_groups[group_id]
        for layer_name in group.layer_names:
            ckpt_slot_by_layer[layer_name] = ckpt_block
            work_slot_by_layer[layer_name] = work_block

    if not ckpt_slot_by_layer:
        return None
    return MidChunkCkptPlan(
        total_rows=q_len,
        ckpt_offset=ckpt_offset,
        ckpt_slot_by_layer=ckpt_slot_by_layer,
        work_slot_by_layer=work_slot_by_layer,
    )
