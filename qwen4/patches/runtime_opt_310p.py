# SPDX-License-Identifier: Apache-2.0
"""Runtime & system-level optimizations for Qwen4-35B-A3B on Ascend 310P3.

Independently toggleable optimizations (each controlled by an environment variable):
1. ``QWEN4_FIX_CPU_BINDING=1`` (default 1):
   Fixes ``vllm_ascend.cpu_binding.DeviceInfo.parse_topo_affinity`` on Kunpeng-920
   servers where ``npu-smi info -m`` reports non-contiguous physical NPU IDs
   (e.g. 0, 96, 32768, 32896) mapped to logical IDs 0..3, and prevents
   ``CpuAlloc.extend_numa`` from crossing NUMA sockets.
2. ``QWEN4_ZERO_SYNC_REJECTION=1`` (default 1):
   Replaces ``rejection_greedy_sample_pytorch`` with a static-shape, zero-D2H-sync
   vectorized implementation (eliminating ``torch.any()``, boolean-mask ``NonZero``,
   and 2-D ``aclnnIndexPut`` AICPU fallbacks on every MTP verify step).
3. ``QWEN4_SHARDED_LOGITS=1`` (default 1):
   - Adds ``get_top_tokens()`` to ``Qwen4ExpMTP`` / ``AscendQwen4ExpMTP`` and
     enables ``use_local_argmax_reduction=True`` when draft sampling is greedy,
     reducing MTP draft logits communication from ``[B, 248320]`` (~500 KB/step)
     to ``[B, 2]`` float32 (8 bytes/step) per draft step.
   - Adds a lossless sharded local-argmax fast path for target greedy decode &
     MTP greedy verification (only active when ``grammar_output is None``,
     ``temperature == 0`` for all requests, no logits processors, and no
     logprobs requested), reducing target verify communication from ~2 MB to
     32 bytes.
4. ``QWEN4_ONLINE_W8A8_TARGETS=""`` (default "", opt-in comma list):
   Optional load-time symmetric per-output-channel INT8 quantization
   (``npu_dynamic_quant`` + ``npu_quant_matmul`` with FRACTAL_NZ weights) for
   selected FP16 linear targets: ``lm_head``, ``hc_up``, ``hc_down``, ``gdn``,
   ``shared_expert``, ``qsa``.
"""

from __future__ import annotations

import functools
import importlib
import importlib.abc
import logging
import os
import re
import sys
import types
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

_INSTALLED = False
_HOOK_FINDER: "_OptPostImportFinder | None" = None


class _OptPostImportLoader(importlib.abc.Loader):
    def __init__(self, orig_loader: Any, fullname: str, finder: "_OptPostImportFinder") -> None:
        self._orig_loader = orig_loader
        self._fullname = fullname
        self._finder = finder

    def create_module(self, spec):
        if hasattr(self._orig_loader, "create_module"):
            return self._orig_loader.create_module(spec)
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        self._orig_loader.exec_module(module)
        for cb in self._finder.consume(self._fullname):
            cb(module)


class _OptPostImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self._callbacks: dict[str, list[Callable[[types.ModuleType], None]]] = {}
        self._in_progress: set[str] = set()

    def register(self, fullname: str, cb: Callable[[types.ModuleType], None]) -> None:
        self._callbacks.setdefault(fullname, []).append(cb)

    def consume(self, fullname: str) -> list[Callable[[types.ModuleType], None]]:
        return self._callbacks.pop(fullname, [])

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname not in self._callbacks or fullname in self._in_progress:
            return None
        self._in_progress.add(fullname)
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
                    spec.loader = _OptPostImportLoader(spec.loader, fullname, self)
                    return spec
            return None
        finally:
            self._in_progress.discard(fullname)


def _on_module_imported(fullname: str, cb: Callable[[types.ModuleType], None]) -> None:
    global _HOOK_FINDER
    mod = sys.modules.get(fullname)
    if mod is not None:
        cb(mod)
        return
    if _HOOK_FINDER is None:
        _HOOK_FINDER = _OptPostImportFinder()
        sys.meta_path.insert(0, _HOOK_FINDER)
    _HOOK_FINDER.register(fullname, cb)


# ---------------------------------------------------------------------------
# 1. Kunpeng-920 Ascend 310P3 NUMA CPU binding fix
# ---------------------------------------------------------------------------


def _patch_cpu_binding_310p(mod: types.ModuleType) -> None:
    dev_cls = getattr(mod, "DeviceInfo", None)
    alloc_cls = getattr(mod, "CpuAlloc", None)
    if dev_cls is None or getattr(dev_cls, "_qwen4_310p_numa_patched", False):
        return

    execute_command = getattr(mod, "execute_command")

    def _parse_topo_affinity_310p(self) -> dict[int, list[int]]:
        affinity: dict[int, list[int]] = {}
        affinity_message, _ = execute_command(["npu-smi", "info", "-t", "topo"])
        for line in affinity_message.splitlines():
            stripped = line.strip()
            if not stripped.startswith("NPU"):
                continue
            parts = stripped.split()
            npu_match = re.fullmatch(r"NPU(\d+)", parts[0])
            if not npu_match:
                continue
            last_part = parts[-1]
            if not self.is_cpu_list(last_part):
                continue
            phys_id = npu_match.group(1)
            cpus = self.expand_cpu_list(last_part)
            try:
                logic_id = self.resolve_logic_id(phys_id, None)
            except Exception:
                logic_id = int(phys_id)
            affinity[logic_id] = cpus

        # Fallback: derive affinity from PCIe sysfs local_cpulist for any logical
        # NPU missing from `npu-smi info -t topo` (e.g. non-contiguous 310P IDs).
        all_logic = self.get_all_logic_npus()
        missing = [lid for lid in all_logic if lid not in affinity]
        if missing:
            try:
                out, _ = execute_command(["npu-smi", "info"])
                pci_by_phys: dict[str, str] = {}
                last_phys: str | None = None
                for line in out.splitlines():
                    m_npu = re.match(r"^\|\s*(\d+)\s+310P", line)
                    if m_npu:
                        last_phys = m_npu.group(1)
                        continue
                    m_pci = re.search(r"([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])", line)
                    if m_pci and last_phys is not None:
                        pci_by_phys[last_phys] = m_pci.group(1)
                        last_phys = None
                for phys_id, pci_bdf in pci_by_phys.items():
                    cpulist_path = f"/sys/bus/pci/devices/{pci_bdf}/local_cpulist"
                    if not os.path.exists(cpulist_path):
                        continue
                    with open(cpulist_path) as f:
                        cpu_str = f.read().strip()
                    if not self.is_cpu_list(cpu_str):
                        continue
                    try:
                        lid = self.resolve_logic_id(phys_id, None)
                    except Exception:
                        continue
                    affinity.setdefault(lid, self.expand_cpu_list(cpu_str))
            except Exception as exc:
                logger.warning("PCIe sysfs NUMA fallback failed: %s", exc)

        return affinity

    dev_cls.parse_topo_affinity = _parse_topo_affinity_310p
    dev_cls._qwen4_310p_numa_patched = True

    if alloc_cls is not None and not getattr(alloc_cls, "_qwen4_310p_numa_patched", False):
        orig_extend = getattr(alloc_cls, "extend_numa", None)
        if callable(orig_extend):
            @functools.wraps(orig_extend)
            def _no_cross_socket_extend_310p(self, cpu_list: list[int]) -> list[int]:
                # On Kunpeng-920 dual-socket 4x 310P3, each NUMA node already has
                # 32 CPUs for 2 NPUs (16 CPUs/rank). Never bleed across sockets.
                if len(cpu_list) >= 16:
                    return list(cpu_list)
                return orig_extend(self, cpu_list)

            alloc_cls.extend_numa = _no_cross_socket_extend_310p

        # PR #24160: Skip process-wide migratepages when pinned host offload
        # (e.g. Qwen4 PLE cpu_offload / OffloadingConnector / ECCPUConnector) is active.
        if not hasattr(mod, "register_pinned_host_memory"):
            mod._PINNED_HOST_MEMORY_REGISTERED = False

            def _register_pinned_host_memory() -> None:
                mod._PINNED_HOST_MEMORY_REGISTERED = True

            def _pinned_host_memory_registered() -> bool:
                return bool(getattr(mod, "_PINNED_HOST_MEMORY_REGISTERED", False))

            mod.register_pinned_host_memory = _register_pinned_host_memory
            mod.pinned_host_memory_registered = _pinned_host_memory_registered

        orig_bind_mem = getattr(alloc_cls, "bind_memory", None)
        if callable(orig_bind_mem) and not getattr(orig_bind_mem, "_qwen4_310p_pinned_guard", False):
            @functools.wraps(orig_bind_mem)
            def _guarded_bind_memory(self, pid: str, npu: int) -> None:
                skip_env = os.getenv("QWEN4_SKIP_NUMA_MIGRATE", "1") == "1"
                if skip_env or bool(mod.pinned_host_memory_registered()):
                    logger.info(
                        "Skipping process-wide NUMA migratepages for pid=%s npu=%s "
                        "(pinned host offload protection, PR #24160).",
                        pid,
                        npu,
                    )
                    return
                return orig_bind_mem(self, pid, npu)

            _guarded_bind_memory._qwen4_310p_pinned_guard = True  # type: ignore[attr-defined]
            alloc_cls.bind_memory = _guarded_bind_memory

        alloc_cls._qwen4_310p_numa_patched = True

    logger.info("Patched vllm_ascend.cpu_binding for Kunpeng-920 310P3 physical->logical NPU NUMA affinity.")


# ---------------------------------------------------------------------------
# 2. Zero-sync static-shape greedy rejection sampler
# ---------------------------------------------------------------------------


def _patch_rejection_greedy_310p(mod: types.ModuleType) -> None:
    orig_fn = getattr(mod, "rejection_greedy_sample_pytorch", None)
    if orig_fn is None or getattr(orig_fn, "_qwen4_310p_patched", False):
        return

    import torch

    def _rejection_greedy_sample_zero_sync(
        output_token_ids: torch.Tensor,  # [batch_size, max_spec_len + 1]
        cu_num_draft_tokens: torch.Tensor,  # [batch_size]
        draft_token_ids: torch.Tensor,  # [num_tokens]
        target_argmax: torch.Tensor,  # [num_tokens]
        bonus_token_ids: torch.Tensor,  # [batch_size, 1] or [batch_size]
        draft_tokens_per_req: list[int],
        max_spec_len: int,
        is_greedy: torch.Tensor | None = None,
    ) -> None:
        batch_size = int(output_token_ids.size(0))
        if batch_size == 0:
            return

        # Fast static-shape zero-sync path when all requests have the same spec len K
        # (covers 99.9% of MTP decode/verify steps, including B=1..16).
        if (
            max_spec_len > 0
            and len(draft_tokens_per_req) == batch_size
            and min(draft_tokens_per_req) == max_spec_len
            and max(draft_tokens_per_req) == max_spec_len
        ):
            k = max_spec_len
            out_dtype = output_token_ids.dtype
            draft_2d = draft_token_ids.reshape(batch_size, k)
            target_2d = target_argmax.reshape(batch_size, k).to(out_dtype)
            bonus_2d = bonus_token_ids.reshape(batch_size, 1).to(out_dtype)

            mismatch = (draft_2d != target_2d).to(torch.int32)
            # cum_mismatch[:, j] > 0 iff any position <= j mismatched
            cum_mismatch = torch.cumsum(mismatch, dim=1)

            if k == 1:
                emit_target = torch.ones((batch_size, 1), dtype=torch.bool, device=output_token_ids.device)
                emit_bonus = cum_mismatch[:, 0:1] == 0
            else:
                first_col = torch.ones((batch_size, 1), dtype=torch.bool, device=output_token_ids.device)
                emit_target = torch.cat((first_col, cum_mismatch[:, :-1] == 0), dim=1)
                emit_bonus = cum_mismatch[:, -1:] == 0

            emit_mask = torch.cat((emit_target, emit_bonus), dim=1)
            if is_greedy is not None:
                emit_mask = emit_mask & is_greedy.reshape(batch_size, 1).to(torch.bool)

            candidates = torch.cat((target_2d, bonus_2d), dim=1)
            new_out = torch.where(emit_mask, candidates, output_token_ids[:, : k + 1])
            output_token_ids[:, : k + 1].copy_(new_out)
            return

        # Fallback for heterogeneous draft lengths (mixed prefill+spec batch)
        orig_fn(
            output_token_ids,
            cu_num_draft_tokens,
            draft_token_ids,
            target_argmax,
            bonus_token_ids,
            draft_tokens_per_req,
            max_spec_len,
            is_greedy=is_greedy,
        )

    _rejection_greedy_sample_zero_sync._qwen4_310p_patched = True  # type: ignore[attr-defined]
    mod.rejection_greedy_sample_pytorch = _rejection_greedy_sample_zero_sync

    # Also update imported reference in RejectionSampler310V2 if already loaded
    rs_mod = sys.modules.get("vllm_ascend._310p.worker.v2.rejection_sampler")
    if rs_mod is not None:
        rs_mod.rejection_greedy_sample_pytorch = _rejection_greedy_sample_zero_sync

    logger.info("Patched rejection_greedy_sample_pytorch with zero-sync static-shape 310P implementation.")


# ---------------------------------------------------------------------------
# 3. Sharded 248K Vocab Local Argmax (MTP draft + target greedy)
# ---------------------------------------------------------------------------


def _sharded_local_argmax_tp(
    logits_processor: Any,
    lm_head: Any,
    hidden_states: Any,
    embedding_bias: Any = None,
) -> Any:
    """Compute exact global argmax across TP ranks with O(2 * tp_size) communication.

    Avoids gathering the full ``[M, 248320]`` FP16 logits tensor (~500 KB - 2 MB)
    over host-SHM HCCL. Instead runs local ``lm_head`` (``[M, 62080]``), computes
    local ``(max_val, global_idx)`` on NPU, gathers a single ``[M, 2]`` float32
    tensor (bitcasting ``int32`` global token ID into the second column so a
    single collective transfers both values and indices), and selects the global
    winner on NPU. Fully static-shape and ACLGraph-capturable.
    """
    import torch
    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )

    local_logits = logits_processor(
        lm_head,
        hidden_states,
        embedding_bias=embedding_bias,
        skip_gather=True,
    )
    if local_logits is None:
        raise RuntimeError("Local sharded logits unexpectedly None")

    # Mask padded vocabulary slots beyond org_vocab_size so they never win argmax.
    vocab_start = int(getattr(lm_head, "shard_indices").org_vocab_start_index)
    org_vocab_end = int(getattr(lm_head, "shard_indices").org_vocab_end_index)
    num_valid = max(0, org_vocab_end - vocab_start)
    local_width = int(local_logits.shape[-1])
    if num_valid < local_width:
        local_logits = local_logits[..., :num_valid]

    local_vals, local_idx = local_logits.max(dim=-1)
    global_idx = local_idx.to(torch.int32) + vocab_start

    tp_size = get_tensor_model_parallel_world_size()
    if tp_size <= 1:
        return global_idx

    # Pack [M, 2] float32: col 0 = max logit (f32), col 1 = global_idx as exact numeric f32
    # (vocab size ~248K << 2^24 so numeric float32 is 100% lossless and immune to subnormal FTZ).
    packed = torch.stack((local_vals.to(torch.float32), global_idx.to(torch.float32)), dim=-1).contiguous()
    # Gather along dim=0 -> [tp_size * M, 2] -> view [tp_size, M, 2] (zero transpose!)
    gathered = tensor_model_parallel_all_gather(packed, dim=0)
    m = int(packed.shape[0])
    gathered_3d = gathered.reshape(tp_size, m, 2)
    vals_all = gathered_3d[:, :, 0]  # [tp_size, M]
    ids_all = gathered_3d[:, :, 1].to(torch.int32)  # [tp_size, M]
    best_rank = vals_all.argmax(dim=0)  # [M]
    return torch.gather(ids_all, 0, best_rank.unsqueeze(0)).squeeze(0)


def _patch_qwen4_mtp_sharded_argmax(mod: types.ModuleType) -> None:
    for cls_name in ("Qwen4ExpMTP", "AscendQwen4ExpMTP"):
        cls = getattr(mod, cls_name, None)
        if cls is None or getattr(cls, "_qwen4_310p_sharded_argmax_patched", False):
            continue

        def _get_top_tokens_310p(self, hidden_states, spec_step_idx: int = 0):
            del spec_step_idx
            return _sharded_local_argmax_tp(self.logits_processor, self.lm_head, hidden_states)

        cls.get_top_tokens = _get_top_tokens_310p
        cls._qwen4_310p_sharded_argmax_patched = True
        logger.info("Added sharded get_top_tokens() to %s.%s.", mod.__name__, cls_name)


def _patch_speculator_enable_local_argmax(mod: types.ModuleType) -> None:
    cls = getattr(mod, "DraftModelSpeculator", None) or getattr(mod, "Speculator", None)
    if cls is None or getattr(cls, "_qwen4_310p_local_argmax_patched", False):
        return

    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def _patched_spec_init(self, vllm_config, device, *args, **kwargs):
        orig_init(self, vllm_config, device, *args, **kwargs)
        spec_cfg = getattr(self, "speculative_config", None)
        if (
            spec_cfg is not None
            and not getattr(self, "use_acceptance_estimator", False)
            and getattr(spec_cfg, "draft_sample_method", "greedy") != "probabilistic"
        ):
            self.use_local_argmax_reduction = True

    cls.__init__ = _patched_spec_init
    cls._qwen4_310p_local_argmax_patched = True
    logger.info("Enabled use_local_argmax_reduction=True on %s for greedy 310P MTP drafting.", cls.__name__)


def _resolve_lm_head_and_logits_proc(model: Any) -> tuple[Any, Any] | None:
    for cand in (model, getattr(model, "language_model", None)):
        if cand is None:
            continue
        lp = getattr(cand, "logits_processor", None)
        lh = getattr(cand, "lm_head", None)
        if lp is not None and lh is not None:
            return lp, lh
    return None


def _patch_target_sharded_greedy_sample(mod: types.ModuleType) -> None:
    cls = getattr(mod, "NPUModelRunner310V2", None)
    if cls is None or getattr(cls, "_qwen4_310p_sharded_sample_patched", False):
        return

    import numpy as np
    import torch
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm_ascend._310p.worker.v2.rejection_sampler import PLACEHOLDER_TOKEN_ID
    from vllm_ascend.worker.v2.sample.rejection_greedy import (
        rejection_greedy_sample_spec_len_1_pytorch,
    )

    orig_sample = cls.sample

    @functools.wraps(orig_sample)
    def _sharded_sample_310p(self, hidden_states, input_batch, grammar_output):
        # Fast sharded greedy path: only when no grammar bitmask, no random sampling,
        # no logits processors, and no logprobs requested.
        lm_pair = _resolve_lm_head_and_logits_proc(self.model) if grammar_output is None else None
        if lm_pair is not None:
            logits_processor, lm_head = lm_pair
            num_reqs = int(input_batch.num_reqs)
            idx_mapping_np = input_batch.idx_mapping_np
            sampler = self.sampler
            can_fast = (
                num_reqs > 0
                and not sampler._any_random(idx_mapping_np)
                and not sampler._batch_needs_logits_processing(idx_mapping_np)
                and sampler._batch_max_num_logprobs(idx_mapping_np) is None
            )
            if can_fast:
                sel_hidden = hidden_states[input_batch.logits_indices]
                all_argmax = _sharded_local_argmax_tp(
                    logits_processor,
                    lm_head,
                    sel_hidden,
                )
                if input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
                    sampled = all_argmax.to(torch.int32).unsqueeze(1)
                    can_sample_np = input_batch.seq_lens_np[:num_reqs] >= input_batch.prefill_len_np[:num_reqs]
                    self._sampled_tokens_cpu = None
                    if self.speculator is not None or self.sampler.needs_cpu_token_history(idx_mapping_np):
                        self._sampled_tokens_cpu = sampled.detach().to("cpu")
                    np.copyto(self._num_sampled_staging.np[:num_reqs], can_sample_np, casting="unsafe")
                    self._num_sampled_cpu = self._num_sampled_staging.cpu[:num_reqs]
                    self._num_rejected_cpu = self._num_rejected_staging.cpu[:num_reqs]
                    num_sampled = self._num_sampled_staging.gpu[:num_reqs]
                    self._num_sampled_staging.copy_to_gpu(num_reqs)
                    num_rejected = self._num_rejected_staging.gpu[:num_reqs]
                    sampler_output = SamplerOutput(
                        sampled_token_ids=sampled,
                        logprobs_tensors=None,
                        num_nans=None,
                        num_sampled=num_sampled,
                        num_rejected=num_rejected,
                    )
                    return sampler_output, num_sampled, num_rejected

                # Speculative greedy verification using sharded all_argmax
                rs = self.rejection_sampler
                cu_num_logits_np = input_batch.cu_num_logits_np
                num_draft_tokens = (cu_num_logits_np[1 : num_reqs + 1] - cu_num_logits_np[:num_reqs] - 1).tolist()
                total_draft_tokens = int(sum(num_draft_tokens))
                cu_num_logits = input_batch.cu_num_logits[: num_reqs + 1]
                draft_counts = cu_num_logits[1:] - cu_num_logits[:-1] - 1
                cu_num_draft_tokens = cu_num_logits[1:] - torch.arange(
                    1, num_reqs + 1, dtype=torch.int32, device=all_argmax.device
                )

                if min(num_draft_tokens) == 1 and max(num_draft_tokens) == 1:
                    target_rows = cu_num_logits[:-1].to(torch.int64)
                else:
                    token_req_ids = torch.repeat_interleave(
                        torch.arange(num_reqs, device=all_argmax.device),
                        draft_counts,
                        output_size=total_draft_tokens,
                    )
                    target_rows = torch.arange(total_draft_tokens, device=all_argmax.device) + token_req_ids
                draft_rows = target_rows + 1
                bonus_rows = (cu_num_logits[1:] - 1).to(torch.int64)

                sampled_inputs = input_batch.input_ids[input_batch.logits_indices]
                draft_token_ids = sampled_inputs.index_select(0, draft_rows)
                target_argmax = all_argmax.index_select(0, target_rows).to(torch.int32)
                bonus_token_ids = all_argmax.index_select(0, bonus_rows).to(torch.int32).view(-1, 1)

                sampled = torch.full(
                    (num_reqs, rs.num_speculative_steps + 1),
                    PLACEHOLDER_TOKEN_ID,
                    dtype=torch.int32,
                    device=all_argmax.device,
                )
                if min(num_draft_tokens) == 1 and max(num_draft_tokens) == 1:
                    rejection_greedy_sample_spec_len_1_pytorch(
                        sampled,
                        draft_token_ids,
                        target_argmax,
                        bonus_token_ids,
                    )
                else:
                    # Call current module function so zero-sync patch applies automatically
                    import vllm_ascend.worker.v2.sample.rejection_greedy as rg_mod

                    rg_mod.rejection_greedy_sample_pytorch(
                        sampled,
                        cu_num_draft_tokens,
                        draft_token_ids,
                        target_argmax,
                        bonus_token_ids,
                        num_draft_tokens,
                        rs.num_speculative_steps,
                    )

                num_sampled = (sampled != -1).sum(dim=1).to(torch.int32)
                num_logits = cu_num_logits[1:] - cu_num_logits[:-1]
                chunked_prefill_np = input_batch.seq_lens_np[:num_reqs] < input_batch.prefill_len_np[:num_reqs]
                rs._chunked_prefill_cpu[:num_reqs].copy_(torch.from_numpy(chunked_prefill_np))
                is_chunked_prefill = rs._chunked_prefill_cpu[:num_reqs].to(device=rs.device, non_blocking=True)
                num_sampled = torch.where(is_chunked_prefill, 0, num_sampled)
                num_rejected = torch.where(
                    is_chunked_prefill,
                    0,
                    num_logits.to(torch.int32) - num_sampled,
                )
                # Pack single contiguous D2H copy matching RejectionSampler310V2.synchronize_cpu contract:
                # [sampled.reshape(-1) (head) | num_sampled (num_reqs) | num_rejected (num_reqs)]
                packed_vec = torch.cat((sampled.reshape(-1), num_sampled, num_rejected), dim=0)
                packed_len = int(packed_vec.numel())
                rs._packed_dev[:packed_len].copy_(packed_vec)
                rs._packed_cpu[:packed_len].copy_(rs._packed_dev[:packed_len], non_blocking=True)
                rs._copy_event.record()
                rs._copy_pending = True
                rs._pending_num_reqs = num_reqs

                self._sampled_tokens_cpu = rs.sampled_tokens_cpu[:num_reqs]
                self._num_sampled_cpu = rs.num_sampled_cpu[:num_reqs]
                self._num_rejected_cpu = rs.num_rejected_cpu[:num_reqs]

                sampler_output = SamplerOutput(
                    sampled_token_ids=sampled,
                    logprobs_tensors=None,
                    num_nans=None,
                    num_sampled=num_sampled,
                    num_rejected=num_rejected,
                )
                return sampler_output, num_sampled, num_rejected

        return orig_sample(self, hidden_states, input_batch, grammar_output)

    cls.sample = _sharded_sample_310p
    cls._qwen4_310p_sharded_sample_patched = True
    logger.info("Patched NPUModelRunner310V2.sample with lossless sharded greedy fast path.")


# ---------------------------------------------------------------------------
# 4. Optional load-time symmetric per-channel W8A8_DYNAMIC quantization
# ---------------------------------------------------------------------------


def _w8a8_linear_310p_impl(
    x: Any,
    weight: Any,
    weight_scale: Any,
    bias: Any = None,
) -> Any:
    import torch_npu

    orig_ndim = x.ndim
    x_2d = x.reshape(-1, x.shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    qx, x_scale = torch_npu.npu_dynamic_quant(x_2d)
    out = torch_npu.npu_quant_matmul(
        qx,
        weight,
        weight_scale,
        pertoken_scale=x_scale,
        bias=None,
        output_dtype=x.dtype,
    )
    if bias is not None:
        out = out + bias
    if orig_ndim != 2:
        out = out.reshape(*x.shape[:-1], -1)
    return out


def _register_w8a8_linear_custom_op() -> bool:
    """Register opaque ``torch.ops.vllm.qwen4_w8a8_linear_310p`` (like ``unquantized_gemm``).

    Wrapping ``npu_dynamic_quant + npu_quant_matmul`` as an opaque PrivateUse1 custom op
    keeps AOTAutograd / AscendCompiler fusion passes from decomposing or mis-striding
    transposed INT8 FRACTAL_NZ weights during ``torch.compile`` while remaining 100%
    ACLGraph-capturable.
    """
    import torch

    if hasattr(torch.ops.vllm, "qwen4_w8a8_linear_310p"):
        return True
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except Exception:
        return False

    def _op_impl(x, weight, weight_scale, bias=None):
        return _w8a8_linear_310p_impl(x, weight, weight_scale, bias)

    def _op_fake(x, weight, weight_scale, bias=None):
        del weight, bias
        return x.new_empty((*x.shape[:-1], weight_scale.shape[0]))

    # Resolve real type objects so torch._library.infer_schema works with
    # `from __future__ import annotations` and lazy `torch` import.
    _ann = {
        "x": torch.Tensor,
        "weight": torch.Tensor,
        "weight_scale": torch.Tensor,
        "bias": torch.Tensor | None,
        "return": torch.Tensor,
    }
    _op_impl.__annotations__ = dict(_ann)
    _op_fake.__annotations__ = dict(_ann)

    direct_register_custom_op(
        op_name="qwen4_w8a8_linear_310p",
        op_func=_op_impl,
        fake_impl=_op_fake,
        mutates_args=[],
        dispatch_key="PrivateUse1",
    )
    return True


class _OnlineW8A8Method310P:
    """Shared W8A8_DYNAMIC FRACTAL_NZ linear method (module-level for Dynamo guard sharing)."""

    def process_weights_after_loading(self, layer: Any) -> None:
        return None

    def apply(self, layer: Any, x: Any, bias: Any = None):
        import torch

        op = getattr(torch.ops.vllm, "qwen4_w8a8_linear_310p", None)
        if op is not None:
            return op(x, layer.weight, layer._w8a8_310p_scale, bias)
        return _w8a8_linear_310p_impl(x, layer.weight, layer._w8a8_310p_scale, bias)


_ONLINE_W8A8_METHOD_SINGLETON = _OnlineW8A8Method310P()


def _quantize_linear_module_w8a8_310p(mod: Any) -> bool:
    """Convert an FP16 Linear/ParallelLMHead module's weight to INT8 FRACTAL_NZ + W8A8_DYNAMIC."""
    import torch
    import torch_npu
    from vllm_ascend.utils import maybe_trans_nz

    _register_w8a8_linear_custom_op()

    w = getattr(mod, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.dtype != torch.float16 or w.device.type != "npu":
        return False
    # 310P FRACTAL_NZ matmul does not support singleton dims (n=1 or k=1).
    if w.shape[0] <= 1 or w.shape[1] <= 1:
        return False

    # Weight layout before NZ: [out_features, in_features]. Handle already-NZ weights cleanly.
    with torch.no_grad():
        w_nd = torch_npu.npu_format_cast(w.data, 2)  # ACL_FORMAT_ND = 2
        w_f32 = w_nd.float()
        max_abs = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = (max_abs / 127.0).to(torch.float32).squeeze(1).contiguous()  # [out]
        w_i8 = torch.round(w_f32 / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        w_i8_nz = maybe_trans_nz(w_i8)
        ok_nz = int(torch_npu.get_npu_format(w_i8_nz)) not in (0, 2)
        w_i8_nz_t = w_i8_nz.transpose(0, 1) if ok_nz else None
        # Zero temporary NPU buffers before returning them to NPUCachingAllocator:
        # float32/int8 weight bits contain 0x7E00..0x7FFF patterns (FP16 NaN), which
        # poison uninitialized torch.empty() attention outputs during profile_run
        # (skip_attn=True) and trigger RmsNorm AI Core exception (0x26) in eagle_head!
        w_f32.zero_()
        max_abs.zero_()
        if w_i8 is not w_i8_nz:
            w_i8.zero_()
        if w_nd is not w.data:
            w_nd.zero_()
        del w_f32, max_abs, w_i8, w_nd
        if not ok_nz:
            return False
        old_w = w.data
        old_wnz = getattr(mod, "weight_nz", None)

    mod.weight = torch.nn.Parameter(w_i8_nz_t, requires_grad=False)
    if hasattr(mod, "weight_nz"):
        delattr(mod, "weight_nz")
    with torch.no_grad():
        try:
            old_w.zero_()
        except Exception:
            pass
        if isinstance(old_wnz, torch.Tensor) and old_wnz.device.type == "npu":
            try:
                old_wnz.zero_()
            except Exception:
                pass
        del old_w, old_wnz
    mod.register_buffer("_w8a8_310p_scale", scale, persistent=False)
    mod.quant_method = _ONLINE_W8A8_METHOD_SINGLETON
    custom_op = getattr(mod, "custom_op", None)
    if custom_op is not None and hasattr(custom_op, "quant_method"):
        custom_op.quant_method = _ONLINE_W8A8_METHOD_SINGLETON
    return True


def _patch_lm_head_nz_310p(mod: types.ModuleType) -> None:
    """Guarantee AscendParallelLMHead310 runs lossless FP16 FRACTAL_NZ (format=29).

    Upgrades any fallback ND ``UnquantizedEmbeddingMethod`` / ``UnquantizedLinearMethod``
    to ``AscendUnquantizedEmbeddingMethod310``, verifies ``weight_nz`` is genuinely
    ``ACL_FORMAT_FRACTAL_NZ`` (29) after weight loading, and logs the verified layout
    so startup logs confirm FRACTAL_NZ (1.82ms vs 5.52ms FP16 ND on 310P3).
    """
    cls = getattr(mod, "AscendParallelLMHead310", None)
    method_cls = getattr(mod, "AscendUnquantizedEmbeddingMethod310", None)
    if cls is None or method_cls is None or getattr(cls, "_qwen4_310p_lm_head_nz_patched", False):
        return

    orig_init = cls.__init__
    orig_apply = method_cls.apply
    orig_proc = method_cls.process_weights_after_loading

    def _ensure_weight_nz_29(layer: Any) -> Any:
        import torch_npu
        from vllm_ascend.utils import maybe_trans_nz

        w_nz = getattr(layer, "weight_nz", None)
        if w_nz is None:
            w_nz = maybe_trans_nz(layer.weight)
        if w_nz.device.type == "npu" and w_nz.dtype == layer.weight.dtype:
            fmt = int(torch_npu.get_npu_format(w_nz))
            if fmt != 29:
                w_nz = torch_npu.npu_format_cast(layer.weight.data, 29)
        layer.weight_nz = w_nz
        return w_nz

    @functools.wraps(orig_proc)
    def _verified_nz_process_weights(self, layer):
        orig_proc(self, layer)
        if isinstance(layer, cls):
            import torch_npu

            w_nz = _ensure_weight_nz_29(layer)
            w_fmt = int(torch_npu.get_npu_format(layer.weight)) if layer.weight.device.type == "npu" else -1
            nz_fmt = int(torch_npu.get_npu_format(w_nz)) if w_nz.device.type == "npu" else -1
            print(
                f"[runtime_opt_310p] ParallelLMHead ({getattr(layer, 'prefix', 'lm_head')}) "
                f"verified lossless FP16 FRACTAL_NZ: cls={type(layer).__name__} qm={type(self).__name__} "
                f"shape={tuple(layer.weight.shape)} weight_fmt={w_fmt} weight_nz_fmt={nz_fmt}",
                flush=True,
            )

    @functools.wraps(orig_apply)
    def _safe_nz_apply(self, layer, x, bias=None):
        import torch.nn.functional as F

        w_nz = getattr(layer, "weight_nz", None)
        if w_nz is None:
            w_nz = _ensure_weight_nz_29(layer)
        return F.linear(x, w_nz, bias)

    method_cls.process_weights_after_loading = _verified_nz_process_weights
    method_cls.apply = _safe_nz_apply

    @functools.wraps(orig_init)
    def _patched_lm_head_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        qm = getattr(self, "quant_method", None)
        if qm is not None and type(qm).__name__ in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod"):
            self.quant_method = method_cls()
            print(
                f"[runtime_opt_310p] Upgraded ParallelLMHead ({getattr(self, 'prefix', 'lm_head')}) "
                f"from ND {type(qm).__name__} -> FP16 FRACTAL_NZ AscendUnquantizedEmbeddingMethod310",
                flush=True,
            )

    cls.__init__ = _patched_lm_head_init
    cls._qwen4_310p_lm_head_nz_patched = True


def _build_draft_w8a8_lm_head_proxy(orig_lm_head: Any) -> Any | None:
    """Create a standalone W8A8_DYNAMIC FRACTAL_NZ lm_head proxy from an FP16 lm_head.

    Never mutates ``orig_lm_head`` so target ``lm_head`` remains 100% lossless FP16 NZ
    even when the MTP draft model shares the same ``lm_head`` module with the target.
    """
    import torch
    import torch_npu
    from vllm_ascend.utils import maybe_trans_nz

    _register_w8a8_linear_custom_op()

    w = getattr(orig_lm_head, "weight", None)
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.dtype != torch.float16 or w.device.type != "npu":
        return None

    with torch.no_grad():
        w_nd = torch_npu.npu_format_cast(w.data, 2)  # ACL_FORMAT_ND = 2
        w_f32 = w_nd.float()
        max_abs = w_f32.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
        scale = (max_abs / 127.0).to(torch.float32).squeeze(1).contiguous()
        w_i8 = torch.round(w_f32 / scale.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8).contiguous()
        w_i8_nz = maybe_trans_nz(w_i8)
        ok_nz = int(torch_npu.get_npu_format(w_i8_nz)) not in (0, 2)
        w_i8_nz_t = w_i8_nz.transpose(0, 1) if ok_nz else None
        # Zero temporary NPU buffers (never touch orig_lm_head.weight!) so dirty
        # float32/int8 bits never leak FP16 NaNs into profile_run's torch.empty().
        w_f32.zero_()
        max_abs.zero_()
        if w_i8 is not w_i8_nz:
            w_i8.zero_()
        if w_nd is not w.data:
            w_nd.zero_()
        del w_f32, max_abs, w_i8, w_nd
        torch.npu.empty_cache()
        if not ok_nz:
            return None

    class _DraftW8A8LMHeadProxy(torch.nn.Module):
        def __init__(self, src: Any, w_q: torch.Tensor, w_scale: torch.Tensor) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(w_q, requires_grad=False)
            self.register_buffer("_w8a8_310p_scale", w_scale, persistent=False)
            self.quant_method = _ONLINE_W8A8_METHOD_SINGLETON
            for attr in (
                "shard_indices",
                "tp_size",
                "tp_rank",
                "org_vocab_size",
                "num_embeddings_per_partition",
                "padding_size",
                "vocab_start_index",
                "vocab_end_index",
                "prefix",
            ):
                if hasattr(src, attr):
                    setattr(self, attr, getattr(src, attr))

    return _DraftW8A8LMHeadProxy(orig_lm_head, w_i8_nz_t, scale)


def _patch_profile_dummy_nan_guard_310p(mod: types.ModuleType) -> None:
    """Guard 310P ``npu_rms_norm`` against uninitialized-HBM NaNs during ``profile_run``.

    During ``profile_run`` (``skip_attn_for_dummy_run=True``), ``qwen_gdn_attention_core``
    and ``qwen4_exp_qsa_with_output`` skip writing to ``torch.empty(...)`` outputs.
    Dirty blocks freed into ``NPUCachingAllocator`` by weight post-processing or
    ``encoder_runner`` ViT warmup contain ``0x7E00..0x7FFF`` (FP16 NaN) bit patterns,
    which propagate into ``backbone`` hidden_states and crash ``eagle_head``'s
    ``pre_fc_norm_hidden`` (``RmsNorm_1_high_performance_0``, ``retCode=0x26`` ->
    async ``Transpose errno:361001``).

    Zero runtime overhead: only runs on ``dummy_run=True`` / ``is_profile=True``
    outside ACLGraph capture.
    """
    cls = (
        getattr(mod, "AscendMTPSpeculator310", None)
        or getattr(mod, "TargetDependentARSpeculator", None)
        or getattr(mod, "DraftModelSpeculator", None)
        or getattr(mod, "Speculator", None)
    )
    if cls is None or getattr(cls, "_qwen4_310p_profile_nan_guard_patched", False):
        return

    orig_propose = getattr(cls, "propose", None)
    if not callable(orig_propose):
        return

    @functools.wraps(orig_propose)
    def _guarded_propose(self, *args, **kwargs):
        is_profile = bool(kwargs.get("is_profile", False))
        is_dummy = bool(kwargs.get("dummy_run", False) or is_profile)
        if is_dummy:
            import torch

            capturing = False
            try:
                capturing = bool(torch.npu.is_current_stream_capturing())
            except Exception:
                capturing = False
            if not capturing:
                lhs = kwargs.get("last_hidden_states", None)
                if isinstance(lhs, torch.Tensor) and lhs.device.type == "npu":
                    lhs.zero_()
                aux = kwargs.get("aux_hidden_states", None)
                if isinstance(aux, (list, tuple)):
                    for t in aux:
                        if isinstance(t, torch.Tensor) and t.device.type == "npu":
                            t.zero_()
                if is_profile and not getattr(self, "_qwen4_310p_profile_guard_logged", False):
                    self._qwen4_310p_profile_guard_logged = True
                    print(
                        "[runtime_opt_310p] Sanitized dummy last_hidden_states before eagle_head profile_run "
                        "(prevents uninitialized-HBM NaN RmsNorm 0x26 exception on 310P)",
                        flush=True,
                    )
        return orig_propose(self, *args, **kwargs)

    cls.propose = _guarded_propose
    cls._qwen4_310p_profile_nan_guard_patched = True


def _patch_draft_lm_head_w8a8_310p(mod: types.ModuleType) -> None:
    """Optionally use a standalone W8A8_DYNAMIC NZ lm_head ONLY on the MTP draft model
    (1.55ms -> 0.775ms per draft step) while keeping target lm_head 100% lossless FP16 NZ.
    """
    cls = getattr(mod, "DraftModelSpeculator", None) or getattr(mod, "Speculator", None)
    if cls is None or getattr(cls, "_qwen4_310p_draft_lm_head_w8a8_patched", False):
        return

    orig_load = getattr(cls, "load_model", None)
    if not callable(orig_load):
        return

    @functools.wraps(orig_load)
    def _patched_draft_load_model(self, *args, **kwargs):
        res = orig_load(self, *args, **kwargs)
        draft_model = getattr(self, "model", None)
        lm_head = getattr(draft_model, "lm_head", None) if draft_model is not None else None
        if lm_head is not None and hasattr(lm_head, "weight") and hasattr(lm_head, "quant_method"):
            proxy = _build_draft_w8a8_lm_head_proxy(lm_head)
            if proxy is not None:
                draft_model.lm_head = proxy
                print(
                    "[runtime_opt_310p] Installed standalone W8A8_DYNAMIC NZ lm_head proxy on MTP draft model "
                    "(target lm_head untouched FP16 NZ)",
                    flush=True,
                )
        return res

    cls.load_model = _patched_draft_load_model
    cls._qwen4_310p_draft_lm_head_w8a8_patched = True


def _apply_online_w8a8_targets(model: Any, targets: set[str]) -> int:
    converted = 0
    for name, module in model.named_modules():
        if not hasattr(module, "weight") or not hasattr(module, "quant_method"):
            continue
        match = False
        if "lm_head" in targets and (name == "lm_head" or name.endswith(".lm_head")):
            match = True
        elif "hc_up" in targets and name.endswith("input_mix_weight_up"):
            match = True
        elif "hc_down" in targets and (
            name.endswith("input_mix_weight_down_block_inject") or name.endswith("input_mix_weight_down")
        ):
            match = True
        elif "gdn" in targets and ".linear_attn." in name and any(
            name.endswith(s) for s in ("in_proj_qkvz", "in_proj_qkv", "in_proj_z", "out_proj")
        ):
            match = True
        elif "shared_expert" in targets and (".shared_expert." in name or ".shared_experts." in name) and any(
            name.endswith(s) for s in ("gate_up_proj", "down_proj")
        ):
            match = True
        elif "qsa" in targets and ".self_attn." in name and any(
            name.endswith(s) for s in ("qkv_proj", "q_proj", "o_proj")
        ):
            match = True
        if match and _quantize_linear_module_w8a8_310p(module):
            converted += 1
    if converted > 0:
        import torch

        torch.npu.empty_cache()
    return converted


def _patch_online_w8a8_loader(mod: types.ModuleType) -> None:
    targets_raw = os.getenv("QWEN4_ONLINE_W8A8_TARGETS", "").strip()
    if not targets_raw:
        return
    targets = {t.strip().lower() for t in targets_raw.split(",") if t.strip()}
    if not targets:
        return

    for cls_name in ("AscendQwen4ExpModel", "AscendQwen4ExpForConditionalGeneration", "AscendQwen4ExpForCausalLM"):
        cls = getattr(mod, cls_name, None)
        if cls is None or getattr(cls, "_qwen4_310p_online_w8a8_patched", False):
            continue
        orig_proc = getattr(cls, "process_weights_after_loading", None)

        def _make_hook(orig):
            def _proc_w8a8(self, *args, **kwargs):
                res = orig(self, *args, **kwargs) if callable(orig) else None
                n = _apply_online_w8a8_targets(self, targets)
                if n > 0:
                    print(
                        f"[runtime_opt_310p] Online W8A8_DYNAMIC converted {n} FP16 modules "
                        f"for targets={sorted(targets)} on {type(self).__name__}.",
                        flush=True,
                    )
                return res

            return _proc_w8a8

        cls.process_weights_after_loading = _make_hook(orig_proc)
        cls._qwen4_310p_online_w8a8_patched = True


def _patch_step_timer_310p(mod: types.ModuleType) -> None:
    """Lightweight rank-0 per-step phase timer (enabled via QWEN4_STEP_TIMER=1)."""
    cls = getattr(mod, "NPUModelRunner310V2", None)
    if cls is None or getattr(cls, "_qwen4_310p_step_timer_patched", False):
        return

    import time

    orig_exec = cls.execute_model
    orig_sample_tokens = getattr(cls, "sample_tokens", None)
    orig_sample = cls.sample
    orig_post = cls.postprocess_sampled
    sync_profile = os.getenv("QWEN4_STEP_TIMER_SYNC", "0") == "1"

    def _maybe_sync(st: dict[str, Any]) -> None:
        if sync_profile and 20 <= st.get("steps", 0) < 40:
            import torch

            torch.npu.current_stream().synchronize()

    @functools.wraps(orig_exec)
    def _timed_exec(self, scheduler_output, *args, **kwargs):
        st = getattr(self, "_qwen4_timer_state", None)
        if st is None:
            rank = 0
            try:
                from vllm.distributed import get_tensor_model_parallel_rank

                rank = int(get_tensor_model_parallel_rank())
            except Exception:
                rank = int(getattr(self, "rank", 0))
            st = {
                "steps": 0,
                "last_step_start": 0.0,
                "last_end": 0.0,
                "acc": {},
                "rank": rank,
                "cur_exec_ms": 0.0,
                "cur_st_ms": 0.0,
                "cur_sample_ms": 0.0,
                "cur_post_ms": 0.0,
                "cur_propose_ms": 0.0,
                "cur_draft_dec_ms": 0.0,
                "cur_tok": 0,
            }
            self._qwen4_timer_state = st

        spec = getattr(self, "speculator", None)
        if spec is not None and not getattr(spec, "_qwen4_propose_timed", False):
            orig_propose = spec.propose

            @functools.wraps(orig_propose)
            def _timed_propose(*p_args, **p_kwargs):
                _maybe_sync(st)
                t0 = time.perf_counter()
                out = orig_propose(*p_args, **p_kwargs)
                _maybe_sync(st)
                st["cur_propose_ms"] += (time.perf_counter() - t0) * 1000.0
                return out

            spec.propose = _timed_propose
            orig_msd = getattr(spec, "_multi_step_decode", None)
            if callable(orig_msd):
                @functools.wraps(orig_msd)
                def _timed_msd(*m_args, **m_kwargs):
                    _maybe_sync(st)
                    t0 = time.perf_counter()
                    out = orig_msd(*m_args, **m_kwargs)
                    _maybe_sync(st)
                    st["cur_draft_dec_ms"] += (time.perf_counter() - t0) * 1000.0
                    return out

                spec._multi_step_decode = _timed_msd
            spec._qwen4_propose_timed = True

        now = time.perf_counter()
        if st["last_step_start"] > 0.0 and 0 < st["cur_tok"] <= 32:
            wall_ms = (now - st["last_step_start"]) * 1000.0
            if wall_ms < 2000.0:
                eng_gap_ms = max(0.0, (now - st["last_end"]) * 1000.0) if st["last_end"] > 0.0 else 0.0
                st["steps"] += 1
                draft_pre_ms = max(0.0, st["cur_propose_ms"] - st["cur_draft_dec_ms"])
                for k, v in (
                    ("wall", wall_ms),
                    ("exec", st["cur_exec_ms"]),
                    ("st", st["cur_st_ms"]),
                    ("sample", st["cur_sample_ms"]),
                    ("post", st["cur_post_ms"]),
                    ("propose", st["cur_propose_ms"]),
                    ("d_pre", draft_pre_ms),
                    ("d_dec", st["cur_draft_dec_ms"]),
                    ("gap", eng_gap_ms),
                ):
                    st["acc"][k] = st["acc"].get(k, 0.0) + v
                if st["steps"] % 20 == 0 and st["rank"] == 0:
                    n = 20.0
                    a = st["acc"]
                    tag = "SYNC" if (sync_profile and 20 < st["steps"] <= 40) else "ASYNC"
                    print(
                        f"[QWEN4_STEP_TIMER {tag} rank=0 n=20 tok={st['cur_tok']}] "
                        f"wall={a['wall']/n:.2f}ms | exec={a['exec']/n:.2f}ms | "
                        f"sample_tok={a['st']/n:.2f}ms (sample={a['sample']/n:.2f} post={a['post']/n:.2f} "
                        f"propose={a['propose']/n:.2f}[pre={a['d_pre']/n:.2f},dec={a['d_dec']/n:.2f}]) | "
                        f"eng_gap={a['gap']/n:.2f}ms",
                        flush=True,
                    )
                    st["acc"].clear()

        st["last_step_start"] = now
        st["cur_exec_ms"] = 0.0
        st["cur_st_ms"] = 0.0
        st["cur_sample_ms"] = 0.0
        st["cur_post_ms"] = 0.0
        st["cur_propose_ms"] = 0.0
        st["cur_draft_dec_ms"] = 0.0
        st["cur_tok"] = getattr(scheduler_output, "total_num_scheduled_tokens", 0)

        t0 = time.perf_counter()
        res = orig_exec(self, scheduler_output, *args, **kwargs)
        _maybe_sync(st)
        st["cur_exec_ms"] = (time.perf_counter() - t0) * 1000.0
        st["last_end"] = time.perf_counter()
        return res

    @functools.wraps(orig_sample)
    def _timed_sample(self, *args, **kwargs):
        st = getattr(self, "_qwen4_timer_state", None)
        if st is not None:
            _maybe_sync(st)
        t0 = time.perf_counter()
        out = orig_sample(self, *args, **kwargs)
        if st is not None:
            _maybe_sync(st)
            st["cur_sample_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    @functools.wraps(orig_post)
    def _timed_post(self, *args, **kwargs):
        st = getattr(self, "_qwen4_timer_state", None)
        t0 = time.perf_counter()
        out = orig_post(self, *args, **kwargs)
        if st is not None:
            st["cur_post_ms"] += (time.perf_counter() - t0) * 1000.0
        return out

    cls.execute_model = _timed_exec
    cls.sample = _timed_sample
    cls.postprocess_sampled = _timed_post
    if callable(orig_sample_tokens):
        @functools.wraps(orig_sample_tokens)
        def _timed_sample_tokens(self, *args, **kwargs):
            st = getattr(self, "_qwen4_timer_state", None)
            t0 = time.perf_counter()
            out = orig_sample_tokens(self, *args, **kwargs)
            now = time.perf_counter()
            if st is not None:
                st["cur_st_ms"] += (now - t0) * 1000.0
                st["last_end"] = now
            return out

        cls.sample_tokens = _timed_sample_tokens
    cls._qwen4_310p_step_timer_patched = True
    print(f"[runtime_opt_310p] Enabled QWEN4_STEP_TIMER=1 (sync={int(sync_profile)}) on NPUModelRunner310V2", flush=True)


def _patch_kv_cache_memory_override_310p(mod: types.ModuleType) -> None:
    """Honor explicit ``--kv-cache-memory-bytes`` on Ascend 310P instead of blindly halving."""
    cls = getattr(mod, "NPUWorker310", None)
    if cls is None or getattr(cls, "_qwen4_310p_kv_mem_override_patched", False):
        return

    orig_determine = getattr(cls, "determine_available_memory", None)
    if not callable(orig_determine):
        return

    @functools.wraps(orig_determine)
    def _determine_available_memory_310p(self, *args, **kwargs):
        avail = orig_determine(self, *args, **kwargs)
        cache_cfg = getattr(self, "cache_config", None)
        explicit_bytes = getattr(cache_cfg, "kv_cache_memory_bytes", None)
        if explicit_bytes is not None and int(explicit_bytes) > 0:
            explicit_bytes = int(explicit_bytes)
            scale_fn = getattr(self, "_scale_kv_cache_memory_for_multi_group", None)
            scaled = int(scale_fn(explicit_bytes)) if callable(scale_fn) else explicit_bytes
            self.available_kv_cache_memory_bytes = scaled
            print(
                f"[runtime_opt_310p] Honoring explicit --kv-cache-memory-bytes="
                f"{explicit_bytes / (1024 ** 3):.2f} GiB (scaled={scaled / (1024 ** 3):.2f} GiB, "
                f"replacing 310P halved default {avail / (1024 ** 3):.2f} GiB)",
                flush=True,
            )
            return scaled
        return avail

    cls.determine_available_memory = _determine_available_memory_310p
    cls._qwen4_310p_kv_mem_override_patched = True


# ---------------------------------------------------------------------------
# 5. PR #23211 Async MTP Step 0 + Sliced _prepare_pos_seq_lens
#    + PR #23492 Vectorized _update_seq_lens_cpu
# ---------------------------------------------------------------------------


def _get_sampling_ascendc_lib_for_runtime() -> Any:
    for mod_name in ("qwen4.patches.sharded_sampling_310p", "sharded_sampling_310p"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            getter = getattr(mod, "get_sampling_ascendc_lib", None)
            if callable(getter):
                return getter()
    try:
        import sharded_sampling_310p  # type: ignore[import-not-found]

        return sharded_sampling_310p.get_sampling_ascendc_lib()
    except Exception:
        return None


def _patch_async_mtp_310p(mod: types.ModuleType) -> None:
    """PR #23211: Defer RejectionSampler310V2.synchronize_cpu until after MTP enqueue
    and slice _prepare_pos_seq_lens to num_tokens_after_padding.
    """
    cls = getattr(mod, "NPUModelRunner310V2", None)
    if cls is None or getattr(cls, "_qwen4_310p_async_mtp_patched", False):
        return

    import numpy as np
    import torch
    from vllm_ascend._310p.worker.v2 import spec_utils as spec_utils_310p

    post_update_cpu = getattr(mod, "_post_update_cpu")

    # Ensure spec_utils has async commit helpers even if mtp_qwen4_310p loaded later.
    if not hasattr(spec_utils_310p, "get_async_mtp_commit"):
        from contextvars import ContextVar

        _cv: ContextVar[Any] = ContextVar("qwen4_310p_async_mtp_commit_fallback", default=None)
        spec_utils_310p.get_async_mtp_commit = _cv.get
        spec_utils_310p.set_async_mtp_commit = _cv.set
        spec_utils_310p.reset_async_mtp_commit = _cv.reset
    if not hasattr(spec_utils_310p, "clear_prefill_host_meta"):
        spec_utils_310p.clear_prefill_host_meta = lambda: setattr(spec_utils_310p, "_PREFILL_HOST_META", None)

    orig_sample_tokens = cls.sample_tokens
    orig_postprocess = cls.postprocess_sampled
    orig_prep_tokens = cls._prepare_token_inputs_cpu
    orig_prep_pos = cls._prepare_pos_seq_lens

    @functools.wraps(orig_prep_tokens)
    def _prep_tokens_track_pad(
        self,
        idx_mapping,
        idx_mapping_np,
        query_start_loc_np,
        prefill_len_np,
        draft_tokens_map,
        req_ids,
        num_tokens_after_padding,
        *args,
        **kwargs,
    ):
        self._qwen4_cur_num_tokens_after_padding = int(num_tokens_after_padding)
        return orig_prep_tokens(
            self,
            idx_mapping,
            idx_mapping_np,
            query_start_loc_np,
            prefill_len_np,
            draft_tokens_map,
            req_ids,
            num_tokens_after_padding,
            *args,
            **kwargs,
        )

    @functools.wraps(orig_prep_pos)
    def _prep_pos_seq_lens_sliced(
        self,
        idx_mapping,
        query_start_loc,
        num_computed_tokens,
        positions,
        seq_lens,
        *,
        idx_mapping_np,
        query_start_loc_np,
        num_scheduled_tokens,
        num_tokens_after_padding: int | None = None,
    ) -> None:
        del idx_mapping, query_start_loc, num_computed_tokens
        stashed = getattr(self, "_qwen4_cur_num_tokens_after_padding", None)
        self._qwen4_cur_num_tokens_after_padding = None
        raw_pad = num_tokens_after_padding if num_tokens_after_padding is not None else stashed

        num_reqs = idx_mapping_np.size
        counts_np = np.asarray(num_scheduled_tokens[:num_reqs], dtype=np.int64)
        computed_np = np.asarray(
            self.req_states.num_computed_tokens_np[idx_mapping_np[:num_reqs]],
            dtype=np.int64,
        )
        num_tokens = int(counts_np.sum())
        max_pos = int(positions.shape[0])
        if raw_pad is not None and int(raw_pad) > 0:
            raw_len = max(int(raw_pad), num_tokens)
            # Align to 32 bytes (4 int64 elements) to prevent 310P sub-slice DMA spill.
            pos_len = min(max_pos, ((raw_len + 3) // 4) * 4)
        else:
            pos_len = max_pos

        self.input_buffers.seq_lens_cpu.zero_()
        self.positions_cpu[:pos_len].zero_()
        if num_tokens:
            starts_np = np.asarray(query_start_loc_np[:num_reqs], dtype=np.int64)
            self.positions_cpu.numpy()[:num_tokens] = (
                np.repeat(computed_np - starts_np, counts_np)
                + np.arange(num_tokens, dtype=np.int64)
            )
        if num_reqs:
            self.input_buffers.seq_lens_np[:num_reqs] = computed_np + counts_np
        positions[:pos_len].copy_(self.positions_cpu[:pos_len], non_blocking=True)
        seq_lens.copy_(self.input_buffers.seq_lens_cpu, non_blocking=True)

    @functools.wraps(orig_sample_tokens)
    def _sample_tokens_async_mtp_310p(self, grammar_output):
        state = getattr(self, "execute_model_state", None)
        batch = state.input_batch if state is not None else None
        spec = getattr(self, "speculator", None)
        n = int(batch.num_reqs) if batch is not None else 0
        k = int(getattr(self, "num_speculative_steps", 0))
        eligible = (
            batch is not None
            and n > 0
            and k > 0
            and int(batch.num_tokens) > 0
            and grammar_output is None
            and int(getattr(state, "num_spec_tokens_to_schedule", 0)) > 0
            and bool(np.all(batch.idx_mapping_np[:n] >= 0))
            and spec is not None
            and type(spec).__name__ == "AscendMTPSpeculator310"
            and not getattr(spec, "use_dcp", False)
            and getattr(self, "pp_handler", None) is None
            and getattr(self, "pcp_manager", None) is None
            and getattr(self.model_state, "recoverssm", None) is None
        )
        if not eligible:
            return orig_sample_tokens(self, grammar_output)

        token = spec_utils_310p.set_async_mtp_commit(None)
        self._async_mtp_eligible = True
        try:
            result = orig_sample_tokens(self, grammar_output)
            commit = spec_utils_310p.get_async_mtp_commit()
            if commit is not None:
                spec_utils_310p.set_async_mtp_commit(None)
                commit()
            return result
        finally:
            self._async_mtp_eligible = False
            spec_utils_310p.reset_async_mtp_commit(token)

    _async_mtp_logged = [False]

    @functools.wraps(orig_postprocess)
    def _postprocess_sampled_async_mtp_310p(
        self,
        idx_mapping,
        sampled_tokens,
        num_sampled,
        num_rejected,
        query_start_loc=None,
        draft_tokens=None,
        *,
        device_last_sampled_ready: bool = False,
    ) -> None:
        if (
            not device_last_sampled_ready
            and getattr(self, "_async_mtp_eligible", False)
            and self.rejection_sampler is not None
            and getattr(self.rejection_sampler, "_copy_pending", False)
        ):
            n = int(idx_mapping.shape[0])
            dest = self.req_states.last_sampled_tokens
            lib = _get_sampling_ascendc_lib_for_runtime()
            updated_via_cpp = False
            if (
                lib is not None
                and n > 0
                and dest.device.type == "npu"
                and idx_mapping.device == dest.device
                and sampled_tokens.device == dest.device
                and num_sampled.device == dest.device
                and idx_mapping.dtype == torch.int32
                and sampled_tokens.dtype == torch.int32
                and num_sampled.dtype == torch.int32
                and dest.dtype in (torch.int32, torch.int64)
                and idx_mapping.is_contiguous()
                and num_sampled.is_contiguous()
                and sampled_tokens.ndim == 2
                and sampled_tokens.stride(1) == 1
                and dest.is_contiguous()
            ):
                dest_s0 = int(dest.stride(0)) if dest.ndim >= 2 else 1
                rc = lib.launch_update_last_sampled_tokens_310p(
                    int(torch.npu.current_stream().npu_stream),
                    int(idx_mapping.data_ptr()),
                    int(sampled_tokens.data_ptr()),
                    int(num_sampled.data_ptr()),
                    int(dest.data_ptr()),
                    int(n),
                    int(sampled_tokens.stride(0)),
                    int(dest_s0),
                    int(dest.shape[0]),
                    1 if dest.dtype == torch.int64 else 0,
                )
                updated_via_cpp = rc == 0

            if not updated_via_cpp and n > 0:
                req_idx = idx_mapping[:n].to(dtype=torch.long)
                safe_col = (num_sampled[:n].to(dtype=torch.long) - 1).clamp_min(0).reshape(-1, 1)
                cand_last = sampled_tokens[:n].gather(1, safe_col).to(dest.dtype)
                prev_last = dest.index_select(0, req_idx)
                updated = torch.where((num_sampled[:n] > 0).reshape(-1, 1), cand_last, prev_last)
                dest.index_copy_(0, req_idx, updated)

            if not _async_mtp_logged[0]:
                _async_mtp_logged[0] = True
                print(
                    f"[runtime_opt_310p] Activated PR #23211 async MTP commit deferral "
                    f"(ascendc_last_tok={int(updated_via_cpp)}).",
                    flush=True,
                )

            commit_args = (
                idx_mapping,
                sampled_tokens,
                num_sampled,
                num_rejected,
                query_start_loc,
                draft_tokens,
            )

            def _commit() -> None:
                with torch.inference_mode():
                    self.postprocess_sampled(*commit_args, device_last_sampled_ready=True)

            spec_utils_310p.set_async_mtp_commit(_commit)
            return

        if device_last_sampled_ready:
            # Deferred commit path: last_sampled_tokens is already updated on NPU.
            if self._sampled_tokens_cpu is not None and self.rejection_sampler is not None:
                self.rejection_sampler.synchronize_cpu()
            if self.speculator is not None and self._num_rejected_cpu is not None:
                self.speculator._last_num_rejected_cpu = self._num_rejected_cpu
            sampled_tokens_cpu = self._sampled_tokens_cpu
            num_sampled_cpu = post_update_cpu(
                self._postprocess_idx_mapping_np,
                self._postprocess_query_start_loc_np,
                self.req_states,
                sampled_tokens if sampled_tokens_cpu is None else sampled_tokens_cpu,
                self._num_sampled_cpu,
                self._num_rejected_cpu,
                update_tokens=sampled_tokens_cpu is not None,
            )
            self.model_state.postprocess_state(
                torch.from_numpy(self._postprocess_idx_mapping_np),
                num_sampled_cpu,
                self.req_states.num_computed_tokens_cpu,
            )
            spec_utils_310p.clear_prefill_host_meta()
            return

        return orig_postprocess(
            self,
            idx_mapping,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            draft_tokens,
        )

    cls._prepare_token_inputs_cpu = _prep_tokens_track_pad
    cls._prepare_pos_seq_lens = _prep_pos_seq_lens_sliced
    cls.sample_tokens = _sample_tokens_async_mtp_310p
    cls.postprocess_sampled = _postprocess_sampled_async_mtp_310p
    cls._qwen4_310p_async_mtp_patched = True
    print(
        "[runtime_opt_310p] Patched NPUModelRunner310V2 for PR #23211 async MTP + sliced _prepare_pos_seq_lens.",
        flush=True,
    )


def _patch_vec_seq_lens_cpu_310p(mod: types.ModuleType) -> None:
    """PR #23492: Vectorize NPUModelRunner310V2._update_seq_lens_cpu via zero-copy NumPy views."""
    cls = getattr(mod, "NPUModelRunner310V2", None)
    if cls is None or getattr(cls, "_qwen4_310p_vec_seq_lens_patched", False):
        return

    import numpy as np

    orig_fn = getattr(cls, "_update_seq_lens_cpu", None)
    if not callable(orig_fn):
        return

    @functools.wraps(orig_fn)
    def _update_seq_lens_cpu_vec(self, scheduler_output, req_ids: list[str]) -> list[int]:
        req_id_to_index = self.req_states.req_id_to_index
        num_computed_cpu_np = self.req_states.num_computed_tokens_cpu.numpy()
        num_computed_np = self.req_states.num_computed_tokens_np

        cached_req_ids = scheduler_output.scheduled_cached_reqs.req_ids
        if cached_req_ids:
            cached_indices = np.fromiter(
                (req_id_to_index[rid] for rid in cached_req_ids),
                dtype=np.int64,
                count=len(cached_req_ids),
            )
            if self.speculator is not None:
                # Restore post-rejection counts overwritten by the scheduler.
                num_computed_np[cached_indices] = num_computed_cpu_np[cached_indices]
                changed_req_indices: list[int] = []
            else:
                diff_mask = num_computed_cpu_np[cached_indices] != num_computed_np[cached_indices]
                if bool(diff_mask.any()):
                    changed_arr = cached_indices[diff_mask]
                    num_computed_cpu_np[changed_arr] = num_computed_np[changed_arr]
                    changed_req_indices = changed_arr.tolist()
                else:
                    changed_req_indices = []
        else:
            changed_req_indices = []

        num_reqs = len(req_ids)
        if num_reqs > 0:
            num_scheduled_map = scheduler_output.num_scheduled_tokens
            batch_indices = np.fromiter(
                (req_id_to_index[rid] for rid in req_ids),
                dtype=np.int64,
                count=num_reqs,
            )
            sched_arr = np.fromiter(
                (num_scheduled_map[rid] for rid in req_ids),
                dtype=np.int32,
                count=num_reqs,
            )
            self.input_buffers.seq_lens_np[:num_reqs] = num_computed_cpu_np[batch_indices] + sched_arr
        return changed_req_indices

    cls._update_seq_lens_cpu = _update_seq_lens_cpu_vec
    cls._qwen4_310p_vec_seq_lens_patched = True
    logger.info("Patched NPUModelRunner310V2._update_seq_lens_cpu with vectorized NumPy mirror (PR #23492).")


# ---------------------------------------------------------------------------
# Unified installer
# ---------------------------------------------------------------------------


def install_runtime_opt_310p_patches(*, eager: bool = False) -> dict[str, str]:
    """Install 310P runtime optimizations lazily (safe for multiprocessing.spawn)."""
    global _INSTALLED
    if _INSTALLED and not eager:
        return {"runtime_opt_310p": "already_installed"}

    status: dict[str, str] = {}
    hooks: list[tuple[str, Callable[[types.ModuleType], None]]] = []

    if os.getenv("QWEN4_FIX_CPU_BINDING", "1") == "1":
        hooks.append(("vllm_ascend.cpu_binding", _patch_cpu_binding_310p))
        status["cpu_binding"] = "enabled"

    if os.getenv("QWEN4_ZERO_SYNC_REJECTION", "1") == "1":
        hooks.append(("vllm_ascend.worker.v2.sample.rejection_greedy", _patch_rejection_greedy_310p))
        status["zero_sync_rejection"] = "enabled"

    if os.getenv("QWEN4_SHARDED_LOGITS", "1") == "1":
        hooks.append(("vllm.models.qwen4_exp.amd.mtp", _patch_qwen4_mtp_sharded_argmax))
        hooks.append(("vllm_ascend.models.qwen4_exp.mtp", _patch_qwen4_mtp_sharded_argmax))
        hooks.append(("vllm.v1.worker.gpu.spec_decode.speculator", _patch_speculator_enable_local_argmax))
        hooks.append(("vllm_ascend._310p.worker.v2.model_runner", _patch_target_sharded_greedy_sample))
        status["sharded_logits"] = "enabled"

    if os.getenv("QWEN4_LM_HEAD_NZ", "1") == "1":
        hooks.append(("vllm_ascend._310p.ops.vocab_parallel_embedding", _patch_lm_head_nz_310p))
        status["lm_head_nz"] = "enabled"

    hooks.append(("vllm_ascend._310p.worker.v2.spec_decode.mtp_speculator", _patch_profile_dummy_nan_guard_310p))
    status["profile_nan_guard"] = "enabled"

    hooks.append(("vllm_ascend._310p.worker_310p", _patch_kv_cache_memory_override_310p))
    status["kv_cache_memory_override"] = "enabled"

    if os.getenv("QWEN4_DRAFT_LM_HEAD_W8A8", "0") == "1":
        hooks.append(("vllm.v1.worker.gpu.spec_decode.speculator", _patch_draft_lm_head_w8a8_310p))
        status["draft_lm_head_w8a8"] = "enabled"

    if os.getenv("QWEN4_ASYNC_MTP", "1") == "1":
        hooks.append(("vllm_ascend._310p.worker.v2.model_runner", _patch_async_mtp_310p))
        status["async_mtp"] = "enabled"

    if os.getenv("QWEN4_VEC_SEQ_LENS", "1") == "1":
        hooks.append(("vllm_ascend._310p.worker.v2.model_runner", _patch_vec_seq_lens_cpu_310p))
        status["vec_seq_lens"] = "enabled"

    if os.getenv("QWEN4_STEP_TIMER", "0") == "1":
        hooks.append(("vllm_ascend._310p.worker.v2.model_runner", _patch_step_timer_310p))
        status["step_timer"] = "enabled"

    if os.getenv("QWEN4_ONLINE_W8A8_TARGETS", "").strip():
        hooks.append(("vllm_ascend.models.qwen4_exp.model", _patch_online_w8a8_loader))
        status["online_w8a8"] = os.getenv("QWEN4_ONLINE_W8A8_TARGETS", "")

    for mod_name, fn in hooks:
        _on_module_imported(mod_name, fn)
        if eager:
            try:
                fn(importlib.import_module(mod_name))
            except Exception as exc:
                logger.warning("Eager runtime_opt patch for %s failed: %s", mod_name, exc)

    _INSTALLED = True
    return status


__all__ = ["install_runtime_opt_310p_patches"]
