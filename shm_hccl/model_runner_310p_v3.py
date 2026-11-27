#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from functools import partial
from typing import Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch_npu
from vllm.config import CUDAGraphMode
from vllm.distributed.parallel_state import get_pp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    EncoderOnlyAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata
from vllm.v1.worker.cp_utils import get_total_cp_world_size

from vllm_ascend._310p.block_table import MultiGroupBlockTable as MultiGroupBlockTable310
from vllm_ascend._310p.kv_block_zeroer import AscendKVBlockZeroer310
from vllm_ascend._310p.npu_input_batch import NPUInputBatch310 as NPUInputBatch
from vllm_ascend._310p.ops.rotary_embedding import prepare_mrope_cos_sin_slices_from_runner
from vllm_ascend._310p.sample.rejection_sampler import AscendRejectionSampler310
from vllm_ascend._310p.sample.sampler import AscendSampler310
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.spec_decode.utils import (
    update_num_computed_tokens_for_batch_change,
)
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ, is_rc_device, lmhead_tp_enable
from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
from vllm_ascend.worker.utils import copy_snapshot_to_gpu

_NGRAM_GRAPH_UNIFORM_DECODE_QUERY_LEN = 1
_ATTENTION_BLOCK_SIZE_LIMIT = 128 * 128

# Patch vLLM's AsyncGPUModelRunnerOutput so sampled_token_ids D2H uses a pre-allocated
# pinned-memory ring buffer. On Ascend 310P (torch_npu), `.to("cpu", non_blocking=True)`
# allocates pageable memory and silently blocks synchronously until the NPU stream drains
# (~100 ms/step), destroying --async-scheduling overlap and leaving a 10-15 ms NPU bubble.
def _install_pinned_async_output_patch_310p() -> None:
    import vllm.v1.worker.gpu_model_runner as _gmr_mod
    import vllm_ascend.worker.model_runner_v1 as _mrv1_mod

    cls = _gmr_mod.AsyncGPUModelRunnerOutput
    if getattr(cls, "_pinned_d2h_310p_patched", False):
        return

    _orig_init = cls.__init__
    _ring_slots = 8
    _ring_cache: dict[tuple[int, torch.dtype], tuple[torch.Tensor, int]] = {}

    def _pinned_init(
        self,
        model_runner_output,
        sampled_token_ids: torch.Tensor,
        logprobs_tensors,
        invalid_req_indices: list[int],
        async_output_copy_stream,
        vocab_size: int,
        routed_experts=None,
    ):
        if logprobs_tensors is not None or routed_experts is not None or sampled_token_ids.ndim != 2:
            return _orig_init(
                self,
                model_runner_output,
                sampled_token_ids,
                logprobs_tensors,
                invalid_req_indices,
                async_output_copy_stream,
                vocab_size,
                routed_experts,
            )
        self._model_runner_output = model_runner_output
        self._invalid_req_indices = invalid_req_indices
        self.async_copy_ready_event = torch.npu.Event()
        self._sampled_token_ids = sampled_token_ids
        self.vocab_size = vocab_size
        self._logprobs_tensors = None
        self._routed_experts = None
        self._logprobs_tensors_cpu = None
        self._routed_experts_cpu = None

        rows, cols = sampled_token_ids.shape
        key = (cols, sampled_token_ids.dtype)
        entry = _ring_cache.get(key)
        if entry is None or entry[0].shape[1] < rows:
            cap_rows = max(rows, 32)
            ring = torch.empty((_ring_slots, cap_rows, cols), dtype=sampled_token_ids.dtype, pin_memory=True)
            slot = 0
        else:
            ring, slot = entry
        _ring_cache[key] = (ring, (slot + 1) % _ring_slots)
        dst = ring[slot, :rows]

        default_stream = torch.npu.current_stream()
        with torch.npu.stream(async_output_copy_stream):
            async_output_copy_stream.wait_stream(default_stream)
            dst.copy_(sampled_token_ids, non_blocking=True)
            self.async_copy_ready_event.record()
        self.sampled_token_ids_cpu = dst

    cls.__init__ = _pinned_init
    cls._pinned_d2h_310p_patched = True
    _mrv1_mod.AsyncGPUModelRunnerOutput = cls


_install_pinned_async_output_patch_310p()


# Fix B: 32-slot pinned H2D ring buffer (eliminates transient NPUCachingHostAllocator UAF
# when Stream 0 is busy behind async DFlash2 ACLGraph replay).
_H2D_RING_SLOTS = 32
_h2d_ring_cache: dict[tuple[torch.dtype, int], tuple[torch.Tensor, int]] = {}
_snap_ring_cache: dict[tuple[tuple[int, ...], torch.dtype], tuple[torch.Tensor, int]] = {}


def _upload_1d_pinned_ring(
    data: Any,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        arr = data.detach().cpu().numpy()
    elif isinstance(data, np.ndarray):
        arr = data
    else:
        np_dt = np.int64 if dtype == torch.int64 else (np.int32 if dtype == torch.int32 else np.int64)
        arr = np.asarray(data, dtype=np_dt)
    if dtype is None:
        if arr.dtype == np.int32:
            dtype = torch.int32
        elif arr.dtype == np.int64:
            dtype = torch.int64
        else:
            dtype = torch.from_numpy(arr).dtype
    np_target = np.int64 if dtype == torch.int64 else (np.int32 if dtype == torch.int32 else arr.dtype)
    if arr.dtype != np_target:
        arr = arr.astype(np_target, copy=False)
    arr = np.ascontiguousarray(arr).reshape(-1)
    n = int(arr.size)
    if n == 0:
        return torch.empty((0,), dtype=dtype, device=device)
    cap = max(64, 1 << (n - 1).bit_length())
    key = (dtype, cap)
    entry = _h2d_ring_cache.get(key)
    if entry is None:
        ring = torch.empty((_H2D_RING_SLOTS, cap), dtype=dtype, pin_memory=True)
        slot = 0
    else:
        ring, slot = entry
    _h2d_ring_cache[key] = (ring, (slot + 1) % _H2D_RING_SLOTS)
    buf = ring[slot, :n]
    buf.numpy()[:] = arr
    out = torch.empty((n,), dtype=dtype, device=device)
    out.copy_(buf, non_blocking=True)
    return out


def _copy_snapshot_to_gpu_ring(buffer) -> torch.Tensor:
    shape = tuple(buffer.cpu.shape)
    dtype = buffer.cpu.dtype
    key = (shape, dtype)
    entry = _snap_ring_cache.get(key)
    if entry is None:
        ring = torch.empty((_H2D_RING_SLOTS, *shape), dtype=dtype, pin_memory=True)
        slot = 0
    else:
        ring, slot = entry
    _snap_ring_cache[key] = (ring, (slot + 1) % _H2D_RING_SLOTS)
    snap = ring[slot]
    snap.copy_(buffer.cpu)
    return buffer.gpu.copy_(snap, non_blocking=True)


def _install_pinned_h2d_ring_patch_310p() -> None:
    import vllm_ascend.worker.model_runner_v1 as _va_mrv1
    import vllm_ascend.worker.utils as _va_wutils

    _va_wutils.copy_snapshot_to_gpu = _copy_snapshot_to_gpu_ring
    _va_mrv1.copy_snapshot_to_gpu = _copy_snapshot_to_gpu_ring
    globals()["copy_snapshot_to_gpu"] = _copy_snapshot_to_gpu_ring


_install_pinned_h2d_ring_patch_310p()


class NPUModelRunner310(NPUModelRunner):
    """
    310P model runner with a distinct ACL graph capture/replay contract from 910B:

    - Capture: ACLGraphWrapper records the full forward inside ``torch.npu.graph``.
      310P attention calls NPU ops directly (paged / splitfuse), without mainline
      ``full_graph_fia`` / ``full_graph_pa`` graph_task registration.
    - Replay: refresh shared runner buffers (block_table, seq_lens, query_start_loc,
      slot_mapping via CPU prepare + copy_to_gpu) so tensor addresses stay stable,
      then ``aclgraph.replay()``.
    """

    # Inherited from parent runner; annotated here to satisfy strict type checks.
    uniform_decode_query_len: int
    _spec_dummy_capture: bool = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self, "num_accepted_tokens_event", None) is not None:
            self.num_accepted_tokens_event = torch.npu.Event()
        self.input_batch = NPUInputBatch(
            max_num_reqs=self.max_num_reqs,
            max_model_len=max(self.model_config.max_model_len, self.max_encoder_len),
            max_num_batched_tokens=self.max_num_tokens,
            device=self.device,
            pin_memory=self.pin_memory,
            vocab_size=self.model_config.get_vocab_size(),
            block_sizes=[self.block_size],
            kernel_block_sizes=[[self.cache_config.block_size]],
            is_spec_decode=bool(self.vllm_config.speculative_config),
            logitsprocs=self.input_batch.logitsprocs,
            is_pooling_model=self.is_pooling_model,
            num_speculative_tokens=(
                self.vllm_config.speculative_config.num_speculative_tokens if self.vllm_config.speculative_config else 0
            ),
            cp_kv_cache_interleave_size=self.parallel_config.cp_kv_cache_interleave_size,
        )
        self._acl_format = ACL_FORMAT_FRACTAL_NZ
        logger.info_once("Weight layout uses FRACTAL_NZ.")
        self.sampler = AscendSampler310()
        if getattr(self, "rejection_sampler", None) is not None:
            self.rejection_sampler = AscendRejectionSampler310(self.sampler)
        if self.speculative_config is not None and self.speculative_config.method == "ngram":
            # 310P ngram requires decode-only graph shapes to be built with q_len=1.
            # Keep dispatcher's internal query_len in sync to avoid key-init assert.
            self.cudagraph_dispatcher.uniform_decode_query_len = _NGRAM_GRAPH_UNIFORM_DECODE_QUERY_LEN
            logger.info_once("Ngram speculative decoding uses uniform_decode_query_len=1 for graph capture.")
        import os as _os_df
        self._dflash2_model_dir: str | None = _os_df.environ.get("DFLASH2_MODEL_DIR", "").strip() or None
        self._dflash2: Any = None

    def _prepare_gemma_rmsnorms(self) -> None:
        try:
            from vllm_ascend._310p.ops import layernorm as _ln_mod
            prep_fn = getattr(_ln_mod, "prepare_gemma_rmsnorm_weights_310p", None)
            if prep_fn is not None and self.model is not None:
                n = prep_fn(self.model)
                if n > 0:
                    logger.info("[layernorm_310p] Precomputed (1+w) buffers on %d AscendGemmaRMSNorm310 modules", n)
        except Exception as exc:
            logger.warning("[layernorm_310p] Failed to precompute GemmaRMSNorm weights: %s", exc)

    def load_model(self) -> None:
        if not self._dflash2_model_dir:
            super().load_model()
            self._prepare_gemma_rmsnorms()
            return
        import os as _os_df
        # Skip loading unused MTP weights; load target model only, then attach DFlash2.
        orig_drafter = self.drafter
        self.drafter = None
        try:
            super().load_model()
        finally:
            self.drafter = orig_drafter
        self._prepare_gemma_rmsnorms()
        from vllm_ascend._310p.dflash2_310p import DFlash2Proposer310P

        enable_prob = _os_df.environ.get("DFLASH2_PROB_DRAFT", "1") == "1"
        self._dflash2 = DFlash2Proposer310P(
            runner=self,
            model_dir=self._dflash2_model_dir,
            enable_aclgraph=False,
            enable_prob_draft=enable_prob,
        )
        self.drafter = self._dflash2

        # Patch weak_ref_tensors recursively so ACLGraphWrapper properly weak-refs
        # nested (hidden_states, [aux_0, ..., aux_4]) outputs without retaining buffers.
        import vllm_ascend.utils as _va_utils
        import vllm_ascend.compilation.acl_graph as _va_aclg

        if not getattr(_va_utils, "_dflash2_recursive_weak_ref", False):
            _orig_wrt = _va_utils.weak_ref_tensor

            def _recursive_weak_ref_tensors(tensors):
                if isinstance(tensors, torch.Tensor):
                    return _orig_wrt(tensors)
                if isinstance(tensors, list):
                    return [_recursive_weak_ref_tensors(t) for t in tensors]
                if isinstance(tensors, tuple):
                    return tuple(_recursive_weak_ref_tensors(t) for t in tensors)
                if isinstance(tensors, IntermediateTensors):
                    return IntermediateTensors({k: _orig_wrt(v) for k, v in tensors.tensors.items()})
                return tensors

            _va_utils.weak_ref_tensors = _recursive_weak_ref_tensors
            _va_aclg.weak_ref_tensors = _recursive_weak_ref_tensors
            _va_utils._dflash2_recursive_weak_ref = True

        logger.info(
            "[DFlash2-310P] Attached DFlash2Proposer310P (dir=%s, prob_draft=%s, num_spec=%d)",
            self._dflash2_model_dir, enable_prob, self._dflash2.num_spec_tokens,
        )

    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        if self._dflash2 is None:
            return super().initialize_kv_cache(kv_cache_config)
        # DFlash2 owns its self-contained ring-buffer KV cache and does not use
        # vLLM's paged KV manager; bypass upstream AscendDflashProposer isinstance assert.
        orig_drafter = self.drafter
        self.drafter = None
        try:
            return super().initialize_kv_cache(kv_cache_config)
        finally:
            self.drafter = orig_drafter

    def capture_model(self) -> int:
        cuda_graph_size = super().capture_model()
        if self._dflash2 is not None:
            import os as _os_df
            if _os_df.environ.get("DFLASH2_ACLGRAPH", "1") == "1":
                self._dflash2.capture_graphs()
        return cuda_graph_size

    def _sample(self, logits, spec_decode_metadata):
        if self._dflash2 is None or spec_decode_metadata is None:
            return super()._sample(logits, spec_decode_metadata)
        self.input_batch.update_async_output_token_ids()
        sampling_metadata = self.input_batch.sampling_metadata
        if lmhead_tp_enable() and logits is not None:
            logits = logits[: len(spec_decode_metadata.logits_indices)]
        from vllm_ascend.ascend_config import get_ascend_config
        if get_ascend_config().enable_reduce_sample:
            if sampling_metadata.top_k is not None:
                valid_k = self.input_batch.top_k_cpu[self.input_batch.top_k_cpu < logits.shape[1]]
                if valid_k.size > 0:
                    self.rejection_sampler.prepare_sampling(valid_k.max())
                else:
                    self.rejection_sampler.prepare_sampling(None)
            else:
                self.rejection_sampler.prepare_sampling(None)
        draft_probs = self._dflash2.get_cached_draft_probs(self.input_batch, spec_decode_metadata)
        return self.rejection_sampler(
            spec_decode_metadata,
            draft_probs,
            logits,
            sampling_metadata,
        )

    def propose_draft_token_ids(
        self,
        valid_sampled_token_ids,
        sampling_metadata,
        scheduler_output,
        spec_decode_metadata,
        spec_decode_common_attn_metadata,
        positions,
        num_scheduled_tokens,
        hidden_states,
        aux_hidden_states=None,
        sample_hidden_states=None,
        target_model_batch_desc=None,
    ):
        if self._dflash2 is not None:
            assert aux_hidden_states is not None, "DFlash2 requires aux_hidden_states from target model"
            return self._dflash2.propose(
                sampled_token_ids=valid_sampled_token_ids,
                sampling_metadata=sampling_metadata,
                scheduler_output=scheduler_output,
                spec_decode_metadata=spec_decode_metadata,
                common_attn_metadata=spec_decode_common_attn_metadata,
                positions=positions,
                num_scheduled_tokens=num_scheduled_tokens,
                aux_hidden_states=aux_hidden_states,
            )
        return super().propose_draft_token_ids(
            valid_sampled_token_ids,
            sampling_metadata,
            scheduler_output,
            spec_decode_metadata,
            spec_decode_common_attn_metadata,
            positions,
            num_scheduled_tokens,
            hidden_states,
            aux_hidden_states=aux_hidden_states,
            sample_hidden_states=sample_hidden_states,
            target_model_batch_desc=target_model_batch_desc,
        )

    def _update_states(self, scheduler_output: SchedulerOutput):
        deferred = super()._update_states(scheduler_output)
        if scheduler_output.finished_req_ids:
            # condense() rewrites block_table.np (move_row). Drain the previous
            # step's ACL graph replay on the NPU stream before the condensed
            # CPU layout is uploaded and read as attn_metadata.block_tables.
            # Main-line Ascend relies on the end-of-_prepare_inputs Triton
            # slot-mapping kernel (reads block_table.gpu) for stream ordering;
            # 310P uses CPU NumPy for slot_mapping and needs this barrier on
            # layout-change steps only.
            torch.npu.current_stream().synchronize()
        return deferred

    @contextmanager
    def temporary_modify_uniform_decode_query_len(self):
        # This is only needed for the 310P ngram path where dispatcher uses q_len=1
        # while runner's default uniform_decode_query_len remains 1 + num_spec_tokens.
        # TODO: remove this temporary override after upstream supports independent
        # decode capture query_len for backend-specific paths.
        if self.speculative_config is None or self.speculative_config.method != "ngram":
            yield
            return

        original_uniform_decode_query_len = self.uniform_decode_query_len
        self.uniform_decode_query_len = _NGRAM_GRAPH_UNIFORM_DECODE_QUERY_LEN
        try:
            yield
        finally:
            self.uniform_decode_query_len = original_uniform_decode_query_len

    def _determine_batch_execution_and_padding(
        self,
        num_tokens: int,
        num_reqs: int,
        num_scheduled_tokens_np: np.ndarray,
        max_num_scheduled_tokens: int,
        use_cascade_attn: bool,
        allow_microbatching: bool = False,
        force_eager: bool = False,
        force_uniform_decode: bool | None = None,
        force_has_lora: bool | None = None,
        force_num_active_loras: int | None = None,
        num_encoder_reqs: int = 0,
    ):
        is_all_decode = np.all(self.input_batch.num_computed_tokens_cpu[:num_reqs] > 0)

        if self.attn_state in (AscendAttentionState.ChunkedPrefill, AscendAttentionState.PrefillCacheHit):
            force_eager = True

        # Spec decoding graph replay is only valid for uniform spec-decode batches (q_len = 1 + K).
        if self.speculative_config is not None and (
            self.attn_state != AscendAttentionState.SpecDecoding
            or max_num_scheduled_tokens != self.uniform_decode_query_len
            or num_tokens != max_num_scheduled_tokens * num_reqs
        ):
            force_eager = True

        if force_uniform_decode is None and self.attn_state == AscendAttentionState.DecodeOnly:
            decode_query_len = _NGRAM_GRAPH_UNIFORM_DECODE_QUERY_LEN
            if (
                max_num_scheduled_tokens == decode_query_len
                and num_tokens == max_num_scheduled_tokens * num_reqs
                and is_all_decode
            ):
                # Respect explicit caller override: only force when unset.
                force_uniform_decode = True

        return super()._determine_batch_execution_and_padding(
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_scheduled_tokens_np=num_scheduled_tokens_np,
            max_num_scheduled_tokens=max_num_scheduled_tokens,
            use_cascade_attn=use_cascade_attn,
            allow_microbatching=allow_microbatching,
            force_eager=force_eager,
            force_uniform_decode=force_uniform_decode,
            force_has_lora=force_has_lora,
            force_num_active_loras=force_num_active_loras,
            num_encoder_reqs=num_encoder_reqs,
        )

    def _build_attention_metadata(self, *args: Any, **kwargs: Any):
        # Parent dummy_run assigns ChunkedPrefill for non-MLA MTP (910B FIA graph).
        # 310P must capture SpecDecoding + splitfuse for SpecDecoding uniform decode graphs.
        if self._spec_dummy_capture:
            self.attn_state = AscendAttentionState.SpecDecoding
        else:
            num_reqs = kwargs.get("num_reqs", args[1] if len(args) > 1 else None)
            num_reqs_padded = kwargs.get("num_reqs_padded", args[4] if len(args) > 4 else None)
            if (
                num_reqs is not None
                and num_reqs_padded is not None
                and num_reqs_padded > num_reqs
                and self.attn_state == AscendAttentionState.SpecDecoding
            ):
                q_len = int(self.uniform_decode_query_len)
                self.optimistic_seq_lens_cpu[num_reqs:num_reqs_padded].fill_(q_len)
                self.seq_lens[num_reqs:num_reqs_padded].fill_(q_len)
        return super()._build_attention_metadata(*args, **kwargs)

    def _pad_query_start_loc_for_fia(
        self,
        query_start_loc: torch.Tensor,
        num_tokens_padded: int,
        num_reqs_padded: int,
        num_reqs: int,
        cudagraph_runtime_mode: CUDAGraphMode | None = None,
        batch_desc_num_reqs: int | None = None,
    ) -> int:
        # Keep this aligned with the dispatcher because batch_desc.num_reqs is
        # generated by dispatcher._create_padded_batch_descriptor().
        # For 310P ngram we intentionally set dispatcher q_len=1, while runner's
        # default uniform_decode_query_len may remain 1 + num_spec_tokens.
        uniform_decode_query_len = self.cudagraph_dispatcher.uniform_decode_query_len

        if num_tokens_padded == num_reqs_padded * uniform_decode_query_len:
            # Uniform-batch case: num_reqs must be no greater than num_reqs_padded
            assert num_reqs <= num_reqs_padded

            last_loc = query_start_loc.np[num_reqs]
            query_start_loc.np[num_reqs + 1 : num_reqs_padded + 1] = (
                self.arange_np[1 : num_reqs_padded + 1 - num_reqs] * uniform_decode_query_len + last_loc
            )
        else:
            # Mixed-batch case: num_reqs must equal num_reqs_padded
            assert num_reqs == num_reqs_padded

            # Insert a dummy request instead of setting query_start_loc[num_reqs] = num_tokens_padded directly
            query_start_loc.np[num_reqs_padded + 1] = num_tokens_padded
            num_reqs_padded = num_reqs_padded + 1

        copy_snapshot_to_gpu(query_start_loc)
        return num_reqs_padded

    def _build_attn_state(self, num_reqs, num_scheduled_tokens, num_valid_tokens):
        attn_state = super()._build_attn_state(num_reqs, num_scheduled_tokens, num_valid_tokens)
        if (
            self.speculative_config is not None
            and not np.all(self.input_batch.num_computed_tokens_cpu[:num_reqs] == 0)
            and np.all(num_scheduled_tokens == self.uniform_decode_query_len)
        ):
            attn_state = AscendAttentionState.SpecDecoding
            self.attn_state = attn_state
        return attn_state

    def _prepare_inputs(  # type: ignore[override]
        self,
        scheduler_output: SchedulerOutput,
        num_scheduled_tokens: np.ndarray,
    ) -> tuple[torch.Tensor, SpecDecodeMetadata | None, int]:
        """
        310P cannot use the Triton slot-mapping kernel or the generic NPU Add
        kernels used by the base runner for decode metadata. Keep those pieces
        on CPU and upload the prepared tensors.
        """
        total_num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        assert total_num_scheduled_tokens > 0
        num_reqs = self.input_batch.num_reqs
        assert num_reqs > 0

        self.input_batch.block_table.commit_block_table(num_reqs)

        req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)

        if not scheduler_output.scheduled_spec_decode_tokens:
            num_valid_tokens = num_scheduled_tokens
        else:
            num_valid_tokens = np.array(
                [
                    scheduler_output.num_scheduled_tokens[i]
                    - len(scheduler_output.scheduled_spec_decode_tokens.get(i, []))
                    for i in self.input_batch.req_ids
                ],
                dtype=np.int32,
            )
        attn_state = self._build_attn_state(num_reqs, num_scheduled_tokens, num_valid_tokens)

        with_prefill = attn_state not in [AscendAttentionState.DecodeOnly, AscendAttentionState.SpecDecoding]
        self.with_prefill = with_prefill

        cu_num_tokens = self._get_cumsum_and_arange(num_scheduled_tokens, self.query_pos.np)
        prev_req_id_to_index = self.input_batch.prev_req_id_to_index
        self._compute_prev_positions(num_reqs)

        if self.num_accepted_tokens_event is not None:
            self.num_accepted_tokens_event.synchronize()
            # Keep accepted-token ownership by request when async scheduling
            # condenses/reorders the 310P input batch.
            self._sync_num_accepted_tokens(num_reqs, has_prev_mapping=bool(prev_req_id_to_index))
            self.num_accepted_tokens.np[num_reqs:].fill(1)
            self.num_accepted_tokens.copy_to_gpu()
        else:
            if is_rc_device():
                self.num_accepted_tokens.np[num_reqs:].fill(1)
                self.num_accepted_tokens.copy_to_gpu()
            else:
                self.num_accepted_tokens.np.fill(1)
                self.num_accepted_tokens.gpu.fill_(1)

        if not hasattr(self, "_prev_num_computed_tokens_cpu"):
            self._prev_num_computed_tokens_cpu = np.zeros(self.max_num_reqs, dtype=np.int32)

        need_async_num_computed_update = (
            self.use_async_spec_decode and self.valid_sampled_token_count_gpu is not None and prev_req_id_to_index
        )

        if need_async_num_computed_update:
            if (
                self.valid_sampled_token_count_event is not None
                and self.valid_sampled_token_count_cpu is not None
            ):
                # Async-safe CPU correction: valid_sampled_token_count_cpu was
                # copied on a side stream immediately after sampling (BEFORE draft
                # forward), so synchronizing its event never drains the drafter!
                self.valid_sampled_token_count_event.synchronize()
                prev_pos_np = self.prev_positions.np[:num_reqs]
                gather_idx = np.maximum(prev_pos_np, 0)
                valid_counts_np = self.valid_sampled_token_count_cpu.numpy()[gather_idx].astype(np.int32)
                prev_computed_np = self._prev_num_computed_tokens_cpu[gather_idx]
                prev_drafts_np = self.prev_num_draft_tokens.np[gather_idx]
                participating = (prev_pos_np >= 0) & (prev_drafts_np > 0)
                cpu_vals = self.input_batch.num_computed_tokens_cpu[:num_reqs]
                corrected = np.where(participating, prev_computed_np + valid_counts_np, cpu_vals).astype(np.int32)
                self.input_batch.num_computed_tokens_cpu[:num_reqs] = corrected
                self.num_computed_tokens[:num_reqs].copy_(
                    self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs],
                    non_blocking=True,
                )
                if self.num_accepted_tokens_event is None or self.cache_config.mamba_cache_mode != "align":
                    accepted = np.where(
                        participating, valid_counts_np, self.num_accepted_tokens.np[:num_reqs]
                    )
                    self.num_accepted_tokens.np[:num_reqs] = accepted
                    self.input_batch.num_accepted_tokens_cpu[:num_reqs] = accepted
                    self.num_accepted_tokens.copy_to_gpu(num_reqs)
            else:
                self.prev_positions.copy_to_gpu(num_reqs)
                self.prev_num_draft_tokens.copy_to_gpu()
                cpu_values = self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs].to(
                    device=self.device, non_blocking=True
                )
                update_num_computed_tokens_for_batch_change(
                    self.num_computed_tokens,
                    self.num_accepted_tokens.gpu[:num_reqs],
                    self.prev_positions.gpu[:num_reqs],
                    self.valid_sampled_token_count_gpu,
                    self.prev_num_draft_tokens.gpu,
                    cpu_values,
                )
                # Make sure D2H is synchronized.
                self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs].copy_(
                    self.num_computed_tokens[:num_reqs], non_blocking=False
                )
        else:
            self.num_computed_tokens[:num_reqs].copy_(
                self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs],
                non_blocking=True,
            )
        self._prev_num_computed_tokens_cpu[:num_reqs] = self.input_batch.num_computed_tokens_cpu[:num_reqs]
        # Make sure when you update the positions and slot mapping, num_computed_tokens_cpu
        # has been corrected.
        positions_np = self._positions_np_buf[:total_num_scheduled_tokens]
        np.add(
            self.input_batch.num_computed_tokens_cpu[req_indices],
            self.query_pos.np[: cu_num_tokens[-1]],
            out=positions_np,
        )
        block_table = cast(MultiGroupBlockTable310, self.input_batch.block_table)
        block_table.compute_slot_mapping(
            req_indices,
            positions_np[:total_num_scheduled_tokens],
        )

        if self.use_cp:
            self.pcp_manager.init_batch_info(
                num_scheduled_tokens,
                self.input_batch.num_reqs,
                self.input_batch.num_computed_tokens_cpu,
                self.input_batch.num_prompt_tokens,
            )

        if self.speculative_config and self.use_cp:
            self.pcp_manager.generate_pcp_mtp_input(
                total_num_scheduled_tokens,
                scheduler_output.num_scheduled_tokens,
                with_prefill,
                self.input_batch,
                self.arange_np,
                req_indices,
                positions_np,
                cu_num_tokens,
                self._draft_token_ids,  # type: ignore[has-type]
                scheduler_output,
                self.num_spec_tokens,
            )

        if self.pcp_size > 1:
            num_scheduled_tokens[:num_reqs], position_pcp = self.pcp_manager.update_tokens_for_pcp(
                num_scheduled_tokens[:num_reqs], self.arange_np
            )
            total_num_scheduled_tokens = sum(num_scheduled_tokens[:num_reqs])
            req_indices = np.repeat(self.arange_np[:num_reqs], num_scheduled_tokens)
            cu_num_tokens = self._get_cumsum_and_arange(num_scheduled_tokens, self.query_pos.np)
            positions_np = self._positions_np_buf[:total_num_scheduled_tokens]
            np.add(
                self.input_batch.num_computed_tokens_cpu[req_indices],
                position_pcp[:total_num_scheduled_tokens],
                out=positions_np,
            )
        if self.pcp_size > 1 and self.pcp_manager.pcp_use_hybrid_attn:
            assert self.pcp_manager.num_scheduled_tokens_padded is not None
            self.query_lens = torch.from_numpy(self.pcp_manager.num_scheduled_tokens_padded)
        else:
            self.query_lens = torch.from_numpy(num_scheduled_tokens)

        token_indices = positions_np + req_indices * self.input_batch.token_ids_cpu.shape[1]
        token_indices_tensor = torch.from_numpy(token_indices)
        torch.index_select(
            self.input_batch.token_ids_cpu_tensor.flatten(),
            0,
            token_indices_tensor,
            out=self.input_ids.cpu[:total_num_scheduled_tokens],
        )
        if self.enable_prompt_embeds:
            is_token_ids = self.input_batch.is_token_ids_tensor.flatten()
            torch.index_select(
                is_token_ids, 0, token_indices_tensor, out=self.is_token_ids.cpu[:total_num_scheduled_tokens]
            )

        if self.input_batch.req_prompt_embeds and (self.is_multimodal_model or self.enable_prompt_embeds):
            output_idx = 0
            for req_idx in range(num_reqs):
                num_sched = num_scheduled_tokens[req_idx]

                if req_idx not in self.input_batch.req_prompt_embeds:
                    output_idx += num_sched
                    continue

                if num_sched <= 0:
                    output_idx += num_sched
                    continue

                req_embeds = self.input_batch.req_prompt_embeds[req_idx]
                if self.pcp_size > 1:
                    req_positions_np = positions_np[output_idx : output_idx + num_sched]
                    dst_slice = self.inputs_embeds.cpu[output_idx : output_idx + num_sched]
                    self.pcp_manager.fill_prompt_embeds_for_pcp(
                        req_embeds=req_embeds,
                        req_positions_np=req_positions_np,
                        dst_slice=dst_slice,
                    )
                else:
                    start_pos = self.input_batch.num_computed_tokens_cpu[req_idx]

                    if start_pos >= req_embeds.shape[0]:
                        output_idx += num_sched
                        continue

                    end_pos = start_pos + num_sched
                    actual_end = min(end_pos, req_embeds.shape[0])
                    actual_num_sched = actual_end - start_pos

                    if actual_num_sched > 0:
                        self.inputs_embeds.cpu[output_idx : output_idx + actual_num_sched].copy_(
                            req_embeds[start_pos:actual_end]
                        )

                output_idx += num_sched

        self.query_start_loc.np[0] = 0
        self.query_start_loc.np[1 : num_reqs + 1] = cu_num_tokens
        if is_rc_device():
            self.query_start_loc.np[num_reqs + 1 :].fill(-1)
        copy_snapshot_to_gpu(self.query_start_loc)

        if self._has_gdn:
            self.gdn_query_start_loc.np[0] = 0
            self.gdn_query_start_loc.np[1 : num_reqs + 1] = cu_num_tokens
            self.gdn_query_start_loc.np[num_reqs + 1 :].fill(cu_num_tokens[-1])
            copy_snapshot_to_gpu(self.gdn_query_start_loc)

        torch.add(
            self.input_batch.num_computed_tokens_cpu_tensor[:num_reqs],
            torch.from_numpy(num_scheduled_tokens),
            out=self.optimistic_seq_lens_cpu[:num_reqs],
        )
        self.optimistic_seq_lens_cpu[num_reqs:].fill_(0)

        if not is_rc_device():
            self.query_start_loc.gpu[num_reqs + 1 :].fill_(-1)

        self._prepare_input_ids(scheduler_output, num_reqs, total_num_scheduled_tokens, cu_num_tokens)
        if self.uses_mrope:
            self._calc_mrope_positions(scheduler_output)
            # Copy each row contiguously: non-contiguous 2D slice [:, :N] triggers a
            # synchronous full-stream drain (~50 ms) on torch_npu, whereas per-row 1D
            # contiguous slices stay truly asynchronous (~0.29 ms).
            for _r in range(self.mrope_positions.cpu.shape[0]):
                self.mrope_positions.gpu[_r, :total_num_scheduled_tokens].copy_(
                    self.mrope_positions.cpu[_r, :total_num_scheduled_tokens],
                    non_blocking=True,
                )
        elif self.uses_xdrope_dim > 0:
            self._calc_xdrope_positions(scheduler_output)
            for _r in range(self.xdrope_positions.cpu.shape[0]):
                self.xdrope_positions.gpu[_r, :total_num_scheduled_tokens].copy_(
                    self.xdrope_positions.cpu[_r, :total_num_scheduled_tokens],
                    non_blocking=True,
                )

        num_tokens = [self.requests[r].num_tokens for r in self.input_batch.req_ids]
        num_tokens_np = np.array(num_tokens, dtype=np.int32)
        base_num_reqs = self.input_batch.num_reqs
        num_reqs = base_num_reqs
        tokens_original = None
        if self.pcp_size > 1:
            tokens_original = [scheduler_output.num_scheduled_tokens[i] for i in self.input_batch.req_ids]
            original_seq_lens_np = self.input_batch.num_computed_tokens_cpu[:num_reqs] + np.array(
                tokens_original, dtype=np.int32
            )
            discard_requests_mask = original_seq_lens_np < num_tokens_np
        else:
            discard_requests_mask = self.optimistic_seq_lens_cpu[:num_reqs].numpy() < num_tokens_np

        discard_request_indices = np.nonzero(discard_requests_mask)[0]
        self.num_discarded_requests = len(discard_request_indices)
        self.discard_request_indices.np[: self.num_discarded_requests] = discard_request_indices
        self.discard_request_indices.copy_to_gpu(self.num_discarded_requests)

        self.req_indices.np[:total_num_scheduled_tokens] = req_indices
        self.req_indices.copy_to_gpu(total_num_scheduled_tokens)

        self.query_pos.copy_to_gpu(total_num_scheduled_tokens)
        self.num_scheduled_tokens.np[:num_reqs] = num_scheduled_tokens
        self.num_scheduled_tokens.copy_to_gpu(num_reqs)
        num_scheduled_tokens_gpu = self.num_scheduled_tokens.gpu[:num_reqs]
        self.positions[:total_num_scheduled_tokens].copy_(
            self._positions_cpu_buf[:total_num_scheduled_tokens],
            non_blocking=True,
        )
        if need_async_num_computed_update:
            self.seq_lens[:num_reqs] = self.num_computed_tokens[:num_reqs] + num_scheduled_tokens_gpu
            if is_rc_device():
                tail_len = self.seq_lens.shape[0] - num_reqs
                if tail_len > 0:
                    self.seq_lens[num_reqs:].copy_(
                        self.optimistic_seq_lens_cpu[num_reqs:].to(self.device, non_blocking=True),
                    )
        else:
            if is_rc_device():
                self.seq_lens.copy_(
                    self.optimistic_seq_lens_cpu[: self.seq_lens.shape[0]],
                    non_blocking=True,
                )
            else:
                self.seq_lens[:num_reqs].copy_(
                    self.optimistic_seq_lens_cpu[:num_reqs],
                    non_blocking=True,
                )
        if not is_rc_device():
            self.seq_lens[num_reqs:].fill_(0)

        if (
            self._needs_seq_lens_cpu_sync
            and self.use_async_spec_decode
            and self.valid_sampled_token_count_gpu is not None
            and prev_req_id_to_index
        ):
            # Correct optimistic_seq_lens_cpu on CPU using the asynchronously
            # copied valid-sampled-token counts; avoids an extra NPU->CPU copy
            # of seq_lens and the event.synchronize() in attention metadata.
            # The shared helper synchronizes on the D2H copy event before the
            # host read to avoid consuming stale counts (see its docstring).
            self._correct_optimistic_seq_lens_cpu(num_reqs)

        use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
        if not use_spec_decode:
            spec_decode_metadata = None
            num_draft_tokens = None
            num_sampled_tokens = np.ones(num_reqs, dtype=np.int32)
            if self.use_cp:
                logits_indices = self.pcp_manager.get_logits_indices(cu_num_tokens, num_reqs, tokens_original)
                logits_indices = _upload_1d_pinned_ring(logits_indices, self.device)
            else:
                logits_indices = self.query_start_loc.gpu[1 : num_reqs + 1] - 1
        else:
            num_draft_tokens = np.zeros(num_reqs, dtype=np.int32)
            new_schedule_reqs = [x.req_id for x in scheduler_output.scheduled_new_reqs]
            num_decode_draft_tokens = np.full(num_reqs, -1, dtype=np.int32)
            for (
                req_id,
                draft_token_ids,
            ) in scheduler_output.scheduled_spec_decode_tokens.items():
                req_idx = self.input_batch.req_id_to_index[req_id]
                draft_len = len(draft_token_ids)
                num_draft_tokens[req_idx] = draft_len
                if (self.is_kv_consumer and req_id in new_schedule_reqs) or (
                    self.input_batch.num_computed_tokens_cpu[req_idx] >= self.input_batch.num_prompt_tokens[req_idx]
                ):
                    num_decode_draft_tokens[req_idx] = draft_len
                else:
                    num_decode_draft_tokens[req_idx] = -1

            spec_decode_metadata = self._calc_spec_decode_metadata(
                num_draft_tokens,
                cu_num_tokens,
                num_pcp_pads=self.pcp_manager.num_pcp_pads_cpu[:num_reqs] if self.pcp_size > 1 else None,
            )
            logits_indices = spec_decode_metadata.logits_indices
            num_sampled_tokens = num_draft_tokens + 1

            self.num_decode_draft_tokens.np[:num_reqs] = num_decode_draft_tokens
            self.num_decode_draft_tokens.np[num_reqs:].fill(-1)
            self.num_decode_draft_tokens.copy_to_gpu()

        self.logits_indices = logits_indices

        if self.lora_config:
            assert np.sum(num_sampled_tokens) <= self.vllm_config.scheduler_config.max_num_batched_tokens
            self.set_active_loras(self.input_batch, num_scheduled_tokens, num_sampled_tokens)
        if lmhead_tp_enable():
            max_num_reqs_across_dp = self.max_num_reqs * self.uniform_decode_query_len
            logits_indices = nn.functional.pad(logits_indices, (0, max_num_reqs_across_dp - logits_indices.shape[0]))

        if (
            self.pcp_size > 1
            and self.supports_mm_inputs
            and get_pp_group().is_first_rank
            and not self.model_config.is_encoder_decoder
        ):
            self.pcp_manager.cache_local_schedule_layout(
                num_scheduled_tokens=num_scheduled_tokens,
                num_reqs=base_num_reqs,
                total_num_scheduled_tokens=total_num_scheduled_tokens,
            )

        return (
            logits_indices,
            spec_decode_metadata,
            total_num_scheduled_tokens,
        )

    @torch.inference_mode()
    def _dummy_run(
        self,
        num_tokens: int,
        with_prefill: bool = False,
        cudagraph_runtime_mode=None,
        force_attention: bool = False,
        uniform_decode: bool = False,
        is_profile: bool = False,
        create_mixed_batch: bool = False,
        allow_microbatching: bool = True,
        skip_eplb: bool = False,
        remove_lora: bool = True,
        is_graph_capturing: bool = False,
        num_active_loras: int = 0,
        profile_seq_lens: int | None = None,
    ):
        temporary_context = self.temporary_modify_uniform_decode_query_len() if uniform_decode else nullcontext()
        # All the spec decoding cases has to run splitfuse op on 310P.
        is_spec_graph_capture = (
            uniform_decode
            and not is_profile
            and self.speculative_config is not None
            and not self.vllm_config.model_config.use_mla
        )
        with temporary_context:
            self._spec_dummy_capture = is_spec_graph_capture
            try:
                return super()._dummy_run(
                    num_tokens=num_tokens,
                    with_prefill=with_prefill,
                    cudagraph_runtime_mode=cudagraph_runtime_mode,
                    force_attention=force_attention,
                    uniform_decode=uniform_decode,
                    is_profile=is_profile,
                    create_mixed_batch=create_mixed_batch,
                    allow_microbatching=allow_microbatching,
                    skip_eplb=skip_eplb,
                    remove_lora=remove_lora,
                    is_graph_capturing=is_graph_capturing,
                    num_active_loras=num_active_loras,
                    profile_seq_lens=profile_seq_lens,
                )
            finally:
                self._spec_dummy_capture = False

    def _model_forward(
        self,
        num_tokens_padded: int,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **model_kwargs: dict[str, Any],
    ):
        if self.uses_mrope:
            assert positions is not None
            prepare_mrope_cos_sin_slices_from_runner(self, positions)

        assert self.model is not None
        forward_context = get_forward_context()
        assert forward_context is not None
        model_inputs: dict[str, Any] = {
            "input_ids": input_ids,
            "positions": positions,
            "intermediate_tensors": intermediate_tensors,
            "inputs_embeds": inputs_embeds,
            **model_kwargs,
        }
        run_model = partial(self.model, **model_inputs)
        from vllm_ascend.compilation.acl_graph import get_graph_params

        _gp = get_graph_params()
        _has_graph_param_updates = _gp is not None and bool(_gp.events.get(num_tokens_padded))
        update_before_replay = (
            _has_graph_param_updates
            and self.speculative_config is not None
            and not self.enable_enpu
            and forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL
            and not forward_context.capturing
            and hasattr(self, "update_stream")
        )

        if self.enable_enpu or update_before_replay:
            if update_before_replay:
                torch.npu.current_stream().synchronize()
            self._update_full_graph_params_if_needed(
                forward_context,
                num_tokens_padded,
                positions,
            )
            if update_before_replay:
                torch.npu.current_stream().wait_stream(self.update_stream)
            hidden_states = run_model()
        else:
            hidden_states = run_model()
            if _has_graph_param_updates:
                self._update_full_graph_params_if_needed(
                    forward_context,
                    num_tokens_padded,
                    positions,
                )

        if forward_context.flash_comm_v1_enabled and not isinstance(hidden_states, IntermediateTensors):
            hidden_states = self._all_gather_hidden_states_and_aux(hidden_states)
        return hidden_states

    def _check_and_update_cudagraph_mode(
        self,
        attention_backends,
        kv_cache_groups,
    ) -> None:
        # 910B does not need this branch because runner/dispatcher query_len are
        # naturally consistent there. 310P ngram needs temporary alignment.
        orig_drafter = self.drafter
        if self._dflash2 is not None:
            self.drafter = None
        try:
            with self.temporary_modify_uniform_decode_query_len():
                super()._check_and_update_cudagraph_mode(attention_backends, kv_cache_groups)
        finally:
            self.drafter = orig_drafter

    def _init_kv_zero_meta(self) -> None:
        """310P uses torch zeroing because Triton is not available."""
        self._kv_block_zeroer = AscendKVBlockZeroer310(self.device, self.pin_memory)
        self._kv_block_zeroer.init_meta(
            attn_groups_iter=self._kv_cache_spec_attn_group_iterator(),
            kernel_block_sizes=self.kernel_block_sizes,
            cache_dtype=self.cache_config.cache_dtype,
            runner_only_attn_layers=self.runner_only_attn_layers,
            static_forward_context=(self.compilation_config.static_forward_context),
        )

    def initialize_kv_cache_tensors(self, kv_cache_config: KVCacheConfig) -> dict[str, torch.Tensor]:
        """
        Override the base class method.
        Initialize the memory buffer for KV cache.

        Args:
            kv_cache_config: The KV cache config
        Returns:
            Dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer for KV cache.
        """
        # 310P limitation: KV transfer is not supported
        if self.vllm_config.kv_transfer_config is not None:
            logger.error("KV cache transfer is not supported.")
            raise ValueError("KV cache transfer is not supported for 310P.")
        if self.use_sparse:
            logger.error("Deepseek Sparse Attention is not supported.")
            raise ValueError("Deepseek Sparse Attention is not supported for 310P.")
        if self.model_config.use_mla:
            logger.error("MLAAttention is not supported.")
            raise ValueError("MLAAttention is not supported for 310P.")
        # Initialize the memory buffer for KV cache
        kv_caches = self._allocate_kv_cache_tensors(kv_cache_config)
        # Set up cross-layer KV cache sharing
        for layer_name, target_layer_name in self.shared_kv_cache_layers.items():
            logger.debug("%s reuses KV cache of %s", layer_name, target_layer_name)
            kv_caches[layer_name] = kv_caches[target_layer_name]

        from vllm.v1.worker.utils import bind_kv_cache

        bind_kv_cache(kv_caches, self.compilation_config.static_forward_context, self.kv_caches)
        return kv_caches

    def _allocate_kv_cache_tensors(self, kv_cache_config: KVCacheConfig) -> dict[str, torch.Tensor]:
        """
        Initializes the KV cache size. The buffer needs to be reshaped to the desired shape before being used by
        the models.

        Args:
            kv_cache_config: The KV cache config
        Returns:
            dict[str, torch.Tensor]: A map between layer names to their
            corresponding memory buffer.
        """
        # init kv cache tensors
        kv_cache: dict[str, list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor]] = {}
        # get kv cache spec for each layer
        layer_kv_cache_spec: dict[str, KVCacheSpec] = {}
        for group_kv_cache_spec in kv_cache_config.kv_cache_groups:
            for layer_name in group_kv_cache_spec.layer_names:
                layer_kv_cache_spec[layer_name] = group_kv_cache_spec.kv_cache_spec
        # Allocate kv cache buffers according to the kv_cache_config and kv_cache_spec
        for kv_cache_tensor in kv_cache_config.kv_cache_tensors:
            for idx in range(len(kv_cache_tensor.shared_by)):
                layer_name = kv_cache_tensor.shared_by[idx]
                if layer_name in self.runner_only_attn_layers:
                    continue
                if "linear_attn" in layer_name and layer_name not in kv_cache:
                    cache_spec = layer_kv_cache_spec[layer_name]
                    assert isinstance(cache_spec, MambaSpec)
                    assert kv_cache_tensor.size % cache_spec.page_size_bytes == 0
                    num_blocks = kv_cache_tensor.size // cache_spec.page_size_bytes
                    assert num_blocks >= kv_cache_config.num_blocks
                    raw_tensor = torch.zeros(kv_cache_tensor.size, dtype=torch.int8, device=self.device)
                    state_tensors = []
                    target_idx = 0
                    start_idx = 0
                    for shape, dtype in zip(cache_spec.shapes, cache_spec.dtypes):
                        target_shape = (num_blocks, *shape)
                        target_idx += math.prod(target_shape) * get_dtype_size(dtype)
                        tensor = raw_tensor[start_idx:target_idx].view(dtype).view(target_shape)
                        start_idx = target_idx
                        state_tensors.append(tensor)
                    for layer_name_inner in kv_cache_tensor.shared_by:
                        if "linear_attn" in layer_name_inner:
                            kv_cache[layer_name_inner] = state_tensors
                elif "attn" in layer_name and layer_name not in kv_cache:
                    kv_cache_spec = layer_kv_cache_spec[layer_name]
                    assert isinstance(kv_cache_spec, AttentionSpec)
                    assert kv_cache_tensor.size % kv_cache_spec.page_size_bytes == 0
                    num_blocks = kv_cache_tensor.size // kv_cache_spec.page_size_bytes
                    assert num_blocks >= kv_cache_config.num_blocks
                    # Page attention operation on 310P limits block_size * head_size <= 128 * 128
                    supported_sizes = [
                        support_size
                        for support_size in self.attn_backend.get_supported_kernel_block_sizes()
                        if support_size * kv_cache_spec.head_size <= _ATTENTION_BLOCK_SIZE_LIMIT
                    ]
                    if supported_sizes:
                        block_size = supported_sizes[0]
                        block_size_chunk = kv_cache_spec.block_size // block_size
                        kv_cache_shape = self.attn_backend.get_kv_cache_shape(
                            num_blocks * block_size_chunk,
                            block_size,
                            kv_cache_spec.num_kv_heads,
                            kv_cache_spec.head_size,
                        )
                    else:
                        kv_cache_shape = self.attn_backend.get_kv_cache_shape(
                            num_blocks, kv_cache_spec.block_size, kv_cache_spec.num_kv_heads, kv_cache_spec.head_size
                        )
                    k_shape = kv_cache_shape[1:]
                    v_shape = k_shape
                    dtype = kv_cache_spec.dtype
                    k_cache = torch_npu.empty_with_format(
                        size=k_shape, dtype=dtype, device=self.device, acl_format=self._acl_format
                    )
                    v_cache = torch_npu.empty_with_format(
                        size=v_shape, dtype=dtype, device=self.device, acl_format=self._acl_format
                    )
                    for layer_name_inner in kv_cache_tensor.shared_by:
                        # shared the kvcache between the self_attn specs in the same group
                        if "attn" in layer_name_inner and "linear_attn" not in layer_name_inner:
                            kv_cache[layer_name_inner] = (k_cache, v_cache)
        layer_names = set()
        for group in kv_cache_config.kv_cache_groups:
            for layer_name in group.layer_names:
                if layer_name in self.runner_only_attn_layers:
                    continue
                layer_names.add(layer_name)
        assert layer_names == set(kv_cache.keys()), "Some layers are not correctly initialized"
        return kv_cache

    # Override this function because of tensor.copy_(other) accuracy issue.
    # TODO: This override will be removed after tensor.copy_(other) accuracy issue is resolved.
    def _prepare_input_ids(
        self,
        scheduler_output: SchedulerOutput,
        num_reqs: int,
        total_num_scheduled_tokens: int,
        cu_num_tokens: np.ndarray,
    ) -> None:
        """Prepare the input IDs for the current batch.

        Carefully handles the `prev_sampled_token_ids` which can be cached
        from the previous engine iteration, in which case those tokens on the
        GPU need to be copied into the corresponding slots into input_ids."""

        if self.input_batch.prev_sampled_token_ids is None:
            # Normal scheduling case
            self.input_ids.copy_to_gpu(total_num_scheduled_tokens)
            if self.enable_prompt_embeds:
                self.inputs_embeds.copy_to_gpu(total_num_scheduled_tokens)
                self.is_token_ids.copy_to_gpu(total_num_scheduled_tokens)
            return

        # Async scheduling case, where some decode requests from the previous
        # iteration won't have entries in input_ids_cpu and need to be copied
        # on the NPU from prev_sampled_token_ids.
        prev_req_id_to_index = self.input_batch.prev_req_id_to_index
        assert prev_req_id_to_index is not None
        sample_flattened_indices: list[int] = []
        spec_flattened_indices: list[int] = []
        prev_common_req_indices: list[int] = []
        prev_draft_token_indices: list[int] = []
        indices_match = True
        max_flattened_index = -1
        total_num_spec_tokens = 0
        scheduled_spec_tokens = scheduler_output.scheduled_spec_decode_tokens

        for req_id, cur_index in self.input_batch.req_id_to_index.items():
            if (prev_index := prev_req_id_to_index.get(req_id)) is not None:
                prev_common_req_indices.append(prev_index)
                draft_len = len(scheduled_spec_tokens.get(req_id, ()))
                total_num_spec_tokens += draft_len
                flattened_index = int(cu_num_tokens[cur_index]) - 1
                sample_flattened_indices.append(flattened_index - draft_len)
                spec_flattened_indices.extend(range(flattened_index - draft_len + 1, flattened_index + 1))
                start = prev_index * self.num_spec_tokens
                prev_draft_token_indices.extend(range(start, start + draft_len))
                indices_match &= prev_index == flattened_index
                max_flattened_index = max(max_flattened_index, flattened_index)
        num_common_tokens = len(sample_flattened_indices)
        total_without_spec = total_num_scheduled_tokens - total_num_spec_tokens
        if num_common_tokens < total_without_spec:
            self.input_ids.copy_to_gpu(total_num_scheduled_tokens)
            if self.enable_prompt_embeds:
                self.inputs_embeds.copy_to_gpu(total_num_scheduled_tokens)
                self.is_token_ids.copy_to_gpu(total_num_scheduled_tokens)
        if num_common_tokens == 0:
            return
        if indices_match and max_flattened_index == (num_common_tokens - 1):
            # NOTE: Override the copy_ function here
            indices = torch.arange(num_common_tokens, device=self.input_ids.gpu.device)
            source = self.input_batch.prev_sampled_token_ids[:num_common_tokens, 0]
            self.input_ids.gpu.index_copy_(0, indices, source)
            if self.enable_prompt_embeds:
                self.is_token_ids.gpu[:num_common_tokens] = True
            return
        # Upload the index tensors via persistent pinned H2D ring buffer (Fix B).
        sampled_tokens_index_tensor = _upload_1d_pinned_ring(
            sample_flattened_indices, self.device, dtype=torch.int64
        )
        prev_common_req_indices_tensor = _upload_1d_pinned_ring(
            prev_common_req_indices, self.device, dtype=torch.int64
        )
        self.input_ids.gpu.scatter_(
            dim=0,
            index=sampled_tokens_index_tensor,
            src=self.input_batch.prev_sampled_token_ids[prev_common_req_indices_tensor, 0],
        )
        # Scatter the draft tokens after the sampled tokens are scattered.
        if self._draft_token_ids is None or not spec_flattened_indices:
            return
        assert isinstance(self._draft_token_ids, torch.Tensor)
        draft_tokens_index_tensor = _upload_1d_pinned_ring(
            spec_flattened_indices, self.device, dtype=torch.int64
        )
        prev_draft_token_indices_tensor = _upload_1d_pinned_ring(
            prev_draft_token_indices, self.device, dtype=torch.int64
        )
        draft_token_ids = self._draft_token_ids.to(dtype=torch.int32)
        self.input_ids.gpu.scatter_(
            dim=0,
            index=draft_tokens_index_tensor,
            src=draft_token_ids.flatten()[prev_draft_token_indices_tensor],
        )

    def _calc_spec_decode_metadata(
        self,
        num_draft_tokens: np.ndarray,
        cu_num_scheduled_tokens: np.ndarray,
        num_pcp_pads: np.ndarray | None,
    ) -> SpecDecodeMetadata:
        num_sampled_tokens = num_draft_tokens + 1
        cu_num_sampled_tokens = self._get_cumsum_and_arange(
            num_sampled_tokens, self._arange_scratch, cumsum_dtype=np.int32
        )
        logits_indices = np.repeat(cu_num_scheduled_tokens - num_sampled_tokens, num_sampled_tokens)
        logits_indices += self._arange_scratch[: cu_num_sampled_tokens[-1]]

        if self.pcp_size > 1:
            assert num_pcp_pads is not None
            if self.pcp_manager.pcp_use_hybrid_attn:
                if self.pcp_manager.num_prefill_reqs > 0:
                    cu_num_scheduled_tokens = (
                        self.pcp_manager.adjust_cu_num_scheduled_tokens_for_pcp(
                            cu_num_scheduled_tokens, num_pcp_pads
                        )
                    )
            else:
                cu_num_scheduled_tokens = cu_num_scheduled_tokens * self.pcp_size - num_pcp_pads
            logits_indices_pcp = np.repeat(cu_num_scheduled_tokens - num_sampled_tokens, num_sampled_tokens)
            logits_indices_pcp += self._arange_scratch[: cu_num_sampled_tokens[-1]]
            logits_indices_pcp = _upload_1d_pinned_ring(logits_indices_pcp, self.device)

        bonus_logits_indices = cu_num_sampled_tokens - 1

        cu_num_draft_tokens = np.cumsum(num_draft_tokens, dtype=np.int32)
        total_num_draft_tokens = cu_num_draft_tokens[-1]
        cumsums_offsets = np.repeat(cu_num_draft_tokens - num_draft_tokens, num_draft_tokens)
        arange = self.arange_np[:total_num_draft_tokens] - cumsums_offsets
        target_logits_indices = np.repeat(cu_num_sampled_tokens - num_sampled_tokens, num_draft_tokens)
        target_logits_indices += arange

        cu_num_draft_tokens = _upload_1d_pinned_ring(cu_num_draft_tokens, self.device)
        cu_num_sampled_tokens = _upload_1d_pinned_ring(cu_num_sampled_tokens, self.device)
        logits_indices = _upload_1d_pinned_ring(logits_indices, self.device)
        target_logits_indices = _upload_1d_pinned_ring(target_logits_indices, self.device)
        bonus_logits_indices = _upload_1d_pinned_ring(bonus_logits_indices, self.device)

        draft_token_ids = self.input_ids.gpu[logits_indices]
        draft_token_ids = draft_token_ids[target_logits_indices + 1]
        if self.pcp_size > 1:
            logits_indices = logits_indices_pcp
        return SpecDecodeMetadata(
            draft_token_ids=draft_token_ids,
            num_draft_tokens=num_draft_tokens.tolist(),
            cu_num_draft_tokens=cu_num_draft_tokens,
            cu_num_sampled_tokens=cu_num_sampled_tokens,
            target_logits_indices=target_logits_indices,
            bonus_logits_indices=bonus_logits_indices,
            logits_indices=logits_indices,
        )

    def may_reinitialize_input_batch(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Re-initialize the input batch if the block sizes are different from
        `[self.cache_config.block_size]`. This usually happens when there
        are multiple KV cache groups.

        Args:
            kv_cache_config: The KV cache configuration.
        """
        # Generate kernel_block_sizes that matches each block_size
        # For attention backends that support virtual block splitting,
        # use the supported block sizes from the backend
        # For other backends (like Mamba), use [0] (no splitting)
        block_sizes = []
        self.kernel_block_sizes = []
        kv_cache_specs = []
        for kv_cache_group_id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
            kv_cache_spec = kv_cache_group.kv_cache_spec
            if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
                kv_cache_spec = next(iter(kv_cache_spec.kv_cache_specs.values()))
            if isinstance(kv_cache_spec, EncoderOnlyAttentionSpec):
                continue
            kv_cache_specs.append(kv_cache_spec)
            block_sizes.append(kv_cache_spec.block_size)
            if isinstance(kv_cache_spec, AttentionSpec):
                try:
                    attn_groups = self.attn_groups[kv_cache_group_id]
                    backend = attn_groups[0].backend
                    # Page attention operation on 310P limits block_size * head_size <= 128 * 128
                    supported_sizes = [
                        support_size
                        for support_size in backend.get_supported_kernel_block_sizes()
                        if support_size * kv_cache_spec.head_size <= _ATTENTION_BLOCK_SIZE_LIMIT
                    ]
                    kernel_block_size_list = supported_sizes if supported_sizes else [self.cache_config.block_size]
                except IndexError:
                    kernel_block_size_list = [self.cache_config.block_size]
                self.kernel_block_sizes.append(kernel_block_size_list)
            else:
                self.kernel_block_sizes.append([0])

        max_num_blocks = []
        max_model_len = max(self.max_model_len, self.max_encoder_len)
        total_cp_world_size = get_total_cp_world_size()
        for kv_cache_spec in kv_cache_specs:
            max_num_blocks_per_req = cdiv(max_model_len, kv_cache_spec.block_size * total_cp_world_size)
            if isinstance(kv_cache_spec, MambaSpec):
                mamba_blocks_per_req = (
                    max_num_blocks_per_req if self.cache_config.enable_prefix_caching else 1
                ) + kv_cache_spec.num_speculative_blocks
                max_num_blocks_per_req = max(max_num_blocks_per_req, mamba_blocks_per_req)
            max_num_blocks.append(max_num_blocks_per_req)

        if (
            block_sizes != [self.cache_config.block_size]
            or self.kernel_block_sizes != [[self.cache_config.block_size]]
            or len(kv_cache_config.kv_cache_groups) > 1
        ):
            assert self.offload_config.uva.cpu_offload_gb == 0, (
                "Cannot re-initialize the input batch when CPU weight "
                "offloading is enabled. See https://github.com/vllm-project/vllm/pull/18298 "  # noqa: E501
                "for more details."
            )
            self.input_batch = NPUInputBatch(
                max_num_reqs=self.max_num_reqs,
                max_model_len=max_model_len,
                max_num_batched_tokens=self.max_num_tokens,
                device=self.device,
                pin_memory=self.pin_memory,
                vocab_size=self.model_config.get_vocab_size(),
                block_sizes=block_sizes,
                is_spec_decode=bool(self.vllm_config.speculative_config),
                logitsprocs=self.input_batch.logitsprocs,
                is_pooling_model=self.is_pooling_model,
                num_speculative_tokens=(
                    self.vllm_config.speculative_config.num_speculative_tokens
                    if self.vllm_config.speculative_config
                    else 0
                ),
                kernel_block_sizes=self.kernel_block_sizes,
                max_num_blocks_per_req=max_num_blocks,
                kv_cache_groups=kv_cache_config.kv_cache_groups,
                cp_kv_cache_interleave_size=self.parallel_config.cp_kv_cache_interleave_size,
            )


import os as _os_prof

if _os_prof.environ.get("PROF_DECODE", "0") == "1":
    import time as _time_prof

    _orig_exec = NPUModelRunner310.execute_model
    _orig_fwd = NPUModelRunner310._model_forward
    _orig_sample = NPUModelRunner310._sample
    _orig_propose = NPUModelRunner310.propose_draft_token_ids
    _orig_sample_tokens = NPUModelRunner310.sample_tokens

    def _prof_init(self):
        if not hasattr(self, "_prof_ring"):
            self._prof_ring = []
            self._prof_step = 0
            self._prof_last_t = None
            self._prof_cur = None

    def _prof_exec(self, *args, **kwargs):
        _prof_init(self)
        now = _time_prof.perf_counter()
        dt_wall = (now - self._prof_last_t) * 1000.0 if self._prof_last_t is not None else 0.0
        self._prof_last_t = now
        ev = {
            "step": self._prof_step,
            "wall_ms": dt_wall,
            "e_exec0": torch.npu.Event(enable_timing=True),
            "e_fwd0": torch.npu.Event(enable_timing=True),
            "e_fwd1": torch.npu.Event(enable_timing=True),
            "e_exec1": torch.npu.Event(enable_timing=True),
            "e_samp0": torch.npu.Event(enable_timing=True),
            "e_samp1": torch.npu.Event(enable_timing=True),
            "e_drft0": torch.npu.Event(enable_timing=True),
            "e_drft1": torch.npu.Event(enable_timing=True),
            "e_st1": torch.npu.Event(enable_timing=True),
            "has_fwd": False, "has_samp": False, "has_drft": False,
            "ntok": 0, "cg": "",
        }
        self._prof_cur = ev
        self._prof_step += 1
        ev["e_exec0"].record()
        t0 = _time_prof.perf_counter()
        res = _orig_exec(self, *args, **kwargs)
        ev["exec_host_ms"] = (_time_prof.perf_counter() - t0) * 1000.0
        ev["e_exec1"].record()
        return res

    def _prof_fwd(self, num_tokens_padded, *args, **kwargs):
        ev = getattr(self, "_prof_cur", None)
        if ev is not None:
            ev["ntok"] = num_tokens_padded
            fc = get_forward_context()
            ev["cg"] = str(getattr(fc, "cudagraph_runtime_mode", ""))
            ev["e_fwd0"].record()
            ev["has_fwd"] = True
        out = _orig_fwd(self, num_tokens_padded, *args, **kwargs)
        if ev is not None:
            ev["e_fwd1"].record()
        return out

    def _prof_sample(self, *args, **kwargs):
        ev = getattr(self, "_prof_cur", None)
        if ev is not None:
            ev["e_samp0"].record()
            ev["has_samp"] = True
        out = _orig_sample(self, *args, **kwargs)
        if ev is not None:
            ev["e_samp1"].record()
        return out

    def _prof_propose(self, *args, **kwargs):
        ev = getattr(self, "_prof_cur", None)
        if ev is not None:
            ev["e_drft0"].record()
            ev["has_drft"] = True
        out = _orig_propose(self, *args, **kwargs)
        if ev is not None:
            ev["e_drft1"].record()
        return out

    def _prof_sample_tokens(self, *args, **kwargs):
        ev = getattr(self, "_prof_cur", None)
        t0 = _time_prof.perf_counter()
        out = _orig_sample_tokens(self, *args, **kwargs)
        if ev is not None:
            ev["st_host_ms"] = (_time_prof.perf_counter() - t0) * 1000.0
            ev["e_st1"].record()
            self._prof_ring.append(ev)
            if len(self._prof_ring) >= 12 and getattr(self, "rank", 0) == 0:
                old = self._prof_ring.pop(0)
                if old["has_fwd"] and old["has_samp"] and old["has_drft"] and old["ntok"] <= 64:
                    try:
                        old["e_st1"].synchronize()
                        prep_npu = old["e_exec0"].elapsed_time(old["e_fwd0"])
                        fwd_npu = old["e_fwd0"].elapsed_time(old["e_fwd1"])
                        lm_npu = old["e_fwd1"].elapsed_time(old["e_exec1"])
                        samp_npu = old["e_samp0"].elapsed_time(old["e_samp1"])
                        drft_npu = old["e_drft0"].elapsed_time(old["e_drft1"])
                        tot_npu = old["e_exec0"].elapsed_time(old["e_st1"])
                        if old["step"] % 10 == 0:
                            logger.info(
                                "[PROF step=%d ntok=%d cg=%s] wall=%.1fms | NPU=%.1fms (prep=%.1f fwd=%.1f lm=%.1f samp=%.1f drft=%.1f) | host_exec=%.1f host_st=%.1f",
                                old["step"], old["ntok"], old["cg"], old["wall_ms"],
                                tot_npu, prep_npu, fwd_npu, lm_npu, samp_npu, drft_npu,
                                old.get("exec_host_ms", 0.0), old.get("st_host_ms", 0.0),
                            )
                    except Exception:
                        pass
        return out

    NPUModelRunner310.execute_model = _prof_exec
    NPUModelRunner310._model_forward = _prof_fwd
    NPUModelRunner310._sample = _prof_sample
    NPUModelRunner310.propose_draft_token_ids = _prof_propose
    NPUModelRunner310.sample_tokens = _prof_sample_tokens
