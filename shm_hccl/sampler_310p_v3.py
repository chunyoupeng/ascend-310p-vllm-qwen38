import torch
import torch.nn.functional as F
import vllm.envs as envs
from vllm._custom_ops import apply_repetition_penalties
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.layers.utils import get_token_bin_counts_and_mask
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.utils.torch_utils import make_tensor_with_pad
from vllm.v1.outputs import SamplerOutput
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.rejection_sampler import PLACEHOLDER_TOKEN_ID
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

import vllm_ascend.sample.rejection_sampler as _rs_mod
import vllm_ascend.sample.sampler as _samp_mod
from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.sample.rejection_sampler import AscendRejectionSampler
from vllm_ascend.sample.sampler import (
    DEFAULT_LOGPROBS_MODE,
    AscendSampler,
    AscendTopKTopPSampler,
)

_DEFAULT_NPU_GEN_310P: torch.Generator | None = None
_NPU_GENERATOR_CACHE_310P: dict[int, tuple[torch.Generator, int]] = {}
_PROMPT_META_CACHE_310P: dict[
    tuple[int, tuple[int, ...], int, int], tuple[torch.Tensor, bool, torch.Tensor | None]
] = {}


class SparseDraftProbs:
    """Compact top-C draft proposal distribution for exact lossless speculative rejection sampling.

    Passes AscendRejectionSampler's shape/contiguity assertions without materializing a dense
    [num_tokens, vocab_size] tensor. Every row carries its own valid_mask and drafted token ID so
    any mismatch or greedy row transparently falls back to lossless IS_NGRAM verification on-device
    with zero CPU-NPU synchronization.
    """

    __slots__ = ("cand_ids", "cand_probs", "draft_tokens", "valid_mask", "ndim", "shape")

    def __init__(
        self,
        cand_ids: torch.Tensor,
        cand_probs: torch.Tensor,
        draft_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> None:
        self.cand_ids = cand_ids.contiguous()          # [N, C] int64
        self.cand_probs = cand_probs.contiguous()      # [N, C] float32
        self.draft_tokens = draft_tokens.contiguous()  # [N] int64
        self.valid_mask = valid_mask.contiguous()      # [N] bool
        self.ndim = 2
        self.shape = self.cand_probs.shape

    def is_contiguous(self) -> bool:
        return True


def _get_default_npu_generator_310p(device: torch.device) -> torch.Generator:
    global _DEFAULT_NPU_GEN_310P
    if _DEFAULT_NPU_GEN_310P is None or _DEFAULT_NPU_GEN_310P.device != device:
        _DEFAULT_NPU_GEN_310P = torch.Generator(device=device)
        _DEFAULT_NPU_GEN_310P.manual_seed(20260417)
    return _DEFAULT_NPU_GEN_310P


def _get_npu_generator_310p(i: int, generator: torch.Generator, device: torch.device) -> torch.Generator:
    cache_entry = _NPU_GENERATOR_CACHE_310P.get(i)
    if cache_entry is None or cache_entry[1] != id(generator):
        npu_generator = torch.Generator(device=device)
        try:
            npu_generator.manual_seed(generator.initial_seed())
        except Exception:
            npu_generator.manual_seed(20260417 + i)
        cache_entry = (npu_generator, id(generator))
        _NPU_GENERATOR_CACHE_310P[i] = cache_entry
    return cache_entry[0]


def fill_exponential_310p(
    q: torch.Tensor,
    generators: dict[int, torch.Generator],
    has_draft_mask: torch.Tensor | None = None,
) -> None:
    """Fill q with exponential values directly on NPU using synchronized NPU RNG."""
    default_gen = _get_default_npu_generator_310p(q.device)
    if not generators:
        q.exponential_(generator=default_gen)
        return
    if len(generators) != q.shape[0] or has_draft_mask is not None:
        q.exponential_(generator=default_gen)
    if has_draft_mask is not None:
        has_draft_mask_cpu = has_draft_mask.cpu()
        for i, generator in generators.items():
            npu_gen = _get_npu_generator_310p(i, generator, q.device)
            if bool(has_draft_mask_cpu[i]):
                q[i].exponential_(generator=npu_gen)
    else:
        for i, generator in generators.items():
            npu_gen = _get_npu_generator_310p(i, generator, q.device)
            q[i].exponential_(generator=npu_gen)


def generate_uniform_probs_310p(
    num_tokens: int,
    num_draft_tokens: list[int],
    generators: dict[int, torch.Generator],
    device: torch.device,
) -> torch.Tensor:
    """TP-synchronized FP32 uniform random numbers on NPU (avoids AICPU FP64 & TP RNG desync)."""
    default_gen = _get_default_npu_generator_310p(device)
    uniform_probs = torch.empty((num_tokens,), dtype=torch.float32, device=device)
    uniform_probs.uniform_(1e-6, 1.0, generator=default_gen)
    if generators:
        start_idx = 0
        for req_idx, n in enumerate(num_draft_tokens):
            if n == 0:
                continue
            end_idx = start_idx + n
            gen = generators.get(req_idx)
            if gen is not None:
                npu_gen = _get_npu_generator_310p(req_idx, gen, device)
                uniform_probs[start_idx:end_idx].uniform_(1e-6, 1.0, generator=npu_gen)
            start_idx = end_idx
    return uniform_probs


def _random_sample_310p(
    probs: torch.Tensor,
    generators: dict[int, torch.Generator],
) -> torch.Tensor:
    """310P-specific random sampling with NPU exponential generation for q."""
    q = torch.empty_like(probs)
    fill_exponential_310p(q, generators)
    return probs.div_(q).argmax(dim=-1).view(-1)


def filter_and_sample_candidates_310p(
    cand_logits: torch.Tensor,
    cand_ids: torch.Tensor,
    temperature: torch.Tensor,
    is_prob: torch.Tensor,
    top_k: torch.Tensor | None,
    top_p: torch.Tensor | None,
    rand_q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Static-shape ACLGraph-safe candidate filtering + sampling over [B, C] candidates.

    Args:
        cand_logits: [B, C] float32/float16 candidate logits.
        cand_ids: [B, C] int64 global token IDs.
        temperature: [B, 1] float32 (already clamped >= 1e-5).
        is_prob: [B] bool (True for T > 0 probabilistic drafting, False for greedy).
        top_k: [B] int64 or None.
        top_p: [B, 1] float32 or None.
        rand_q: [B, C] float32 Exp(1) random draws (TP-synchronized).

    Returns:
        next_tokens: [B] int64 sampled token IDs.
        draft_probs: [B, C] float32 normalized proposal distribution (sums to 1 per row).
    """
    logits_f32 = cand_logits.to(torch.float32)
    greedy_pos = logits_f32.argmax(dim=-1, keepdim=True)
    greedy_tok = cand_ids.gather(1, greedy_pos).squeeze(1)

    scaled = logits_f32 / temperature
    probs = scaled.softmax(dim=-1, dtype=torch.float32)
    probs_sort, _ = probs.sort(dim=-1, descending=False)
    total_cand = probs_sort.size(1)

    masked = scaled
    if top_k is not None:
        kk = top_k.clamp(min=1, max=total_cand)
        top_k_count = (total_cand - kk).unsqueeze(1)
        top_k_cutoff = probs_sort.gather(-1, top_k_count)
        no_top_k_mask = ((top_k <= 0) | (top_k >= total_cand)).unsqueeze(1)
        top_k_cutoff = top_k_cutoff.masked_fill(no_top_k_mask, -float("inf"))
        masked = masked.masked_fill(probs < top_k_cutoff, -float("inf"))

    if top_p is not None:
        cumprob = torch.cumsum(probs_sort, dim=-1)
        top_p_mask = cumprob <= (1.0 - top_p)
        top_p_count = top_p_mask.sum(dim=-1, keepdim=True).clamp(max=total_cand - 1)
        top_p_cutoff = probs_sort.gather(-1, top_p_count)
        masked = masked.masked_fill(probs < top_p_cutoff, -float("inf"))

    draft_probs = masked.softmax(dim=-1, dtype=torch.float32)
    prob_pos = (draft_probs / torch.clamp_min(rand_q, 1e-10)).argmax(dim=-1, keepdim=True)
    prob_tok = cand_ids.gather(1, prob_pos).squeeze(1)
    next_tok = torch.where(is_prob, prob_tok, greedy_tok)
    return next_tok, draft_probs


def _to_local_shard_tokens_310p(tokens: torch.Tensor, vocab_size: int, start_idx: int) -> torch.Tensor:
    if start_idx == 0:
        in_shard = (tokens >= 0) & (tokens < vocab_size)
        return torch.where(in_shard, tokens, vocab_size)
    local_t = tokens - start_idx
    in_shard = (local_t >= 0) & (local_t < vocab_size)
    return torch.where(in_shard, local_t, vocab_size)


def _get_prompt_meta_310p(
    prompt_token_ids: torch.Tensor,
    presence_penalties: torch.Tensor,
    frequency_penalties: torch.Tensor,
    repetition_penalties: torch.Tensor,
    vocab_size: int,
    start_idx: int,
) -> tuple[bool, torch.Tensor | None]:
    key = (id(prompt_token_ids), tuple(prompt_token_ids.shape), vocab_size, start_idx)
    cached = _PROMPT_META_CACHE_310P.get(key)
    if cached is not None and cached[0] is prompt_token_ids:
        return cached[1], cached[2]
    if len(_PROMPT_META_CACHE_310P) >= 8:
        _PROMPT_META_CACHE_310P.clear()
    has_explicit = bool(
        (repetition_penalties > 1.001).any()
        or (repetition_penalties < 0.999).any()
        or (presence_penalties != 0.0).any()
        or (frequency_penalties != 0.0).any()
    )
    if has_explicit:
        local_prompt = _to_local_shard_tokens_310p(prompt_token_ids, vocab_size, start_idx)
        _, prompt_mask = get_token_bin_counts_and_mask(local_prompt, vocab_size, prompt_token_ids.shape[0])
    else:
        prompt_mask = None
    _PROMPT_META_CACHE_310P[key] = (prompt_token_ids, has_explicit, prompt_mask)
    return has_explicit, prompt_mask


def _apply_penalties_sharded_310p(
    logits: torch.Tensor,
    prompt_token_ids: torch.Tensor,
    presence_penalties: torch.Tensor,
    frequency_penalties: torch.Tensor,
    repetition_penalties: torch.Tensor,
    output_token_ids: list[list[int]],
    repeat_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    num_seqs, vocab_size = logits.shape
    if num_seqs == 0:
        return logits

    if get_ascend_config().enable_reduce_sample:
        rank = get_tp_group().rank_in_group
        start_idx = rank * vocab_size
    else:
        start_idx = 0

    has_explicit_penalties, base_prompt_mask = _get_prompt_meta_310p(
        prompt_token_ids,
        presence_penalties,
        frequency_penalties,
        repetition_penalties,
        vocab_size,
        start_idx,
    )
    if not has_explicit_penalties or base_prompt_mask is None:
        return logits

    if repeat_indices is not None:
        prompt_mask = base_prompt_mask[repeat_indices]
        presence_penalties = presence_penalties[repeat_indices]
        frequency_penalties = frequency_penalties[repeat_indices]
        repetition_penalties = repetition_penalties[repeat_indices]
    else:
        prompt_mask = base_prompt_mask

    if not output_token_ids or all(len(x) == 0 for x in output_token_ids):
        output_bin_counts = torch.zeros((num_seqs, vocab_size), dtype=torch.long, device=logits.device)
        output_mask = torch.zeros((num_seqs, vocab_size), dtype=torch.bool, device=logits.device)
    else:
        output_tokens_t = make_tensor_with_pad(
            output_token_ids,
            pad=-1,
            device="cpu",
            dtype=torch.int64,
            pin_memory=is_pin_memory_available(),
        ).to(logits.device, non_blocking=True)
        local_output_t = _to_local_shard_tokens_310p(output_tokens_t, vocab_size, start_idx)
        output_bin_counts, output_mask = get_token_bin_counts_and_mask(
            local_output_t, vocab_size, num_seqs
        )

    apply_repetition_penalties(logits, prompt_mask, output_mask, repetition_penalties)
    logits -= frequency_penalties.unsqueeze(dim=1) * output_bin_counts
    logits -= presence_penalties.unsqueeze(dim=1) * output_mask
    return logits


@staticmethod
def _ascend_sampler_apply_penalties_310p(
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    output_token_ids: list[list[int]],
) -> torch.Tensor:
    if sampling_metadata.no_penalties:
        return logits
    assert sampling_metadata.prompt_token_ids is not None
    return _apply_penalties_sharded_310p(
        logits,
        sampling_metadata.prompt_token_ids,
        sampling_metadata.presence_penalties,
        sampling_metadata.frequency_penalties,
        sampling_metadata.repetition_penalties,
        output_token_ids,
        repeat_indices=None,
    )


@staticmethod
def _ascend_rejection_sampler_apply_penalties_310p(
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    metadata: SpecDecodeMetadata,
    repeat_indices: torch.Tensor,
    output_token_ids: list[list[int]],
) -> torch.Tensor:
    if sampling_metadata.no_penalties:
        return logits
    assert sampling_metadata.prompt_token_ids is not None
    return _apply_penalties_sharded_310p(
        logits,
        sampling_metadata.prompt_token_ids,
        sampling_metadata.presence_penalties,
        sampling_metadata.frequency_penalties,
        sampling_metadata.repetition_penalties,
        output_token_ids,
        repeat_indices=repeat_indices,
    )


def _prepare_sampling_rejection_310p(self, top_k):
    self.top_k = top_k if top_k is not None else None
    if hasattr(self, "sampler") and hasattr(self.sampler, "prepare_sampling"):
        self.sampler.prepare_sampling(top_k)


def _sample_recovered_tokens_310p(
    max_spec_len: int,
    num_draft_tokens: list[int],
    cu_num_draft_tokens: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_probs: torch.Tensor | SparseDraftProbs | None,
    target_probs: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    device: torch.device,
    use_block_verify: bool = False,
    target_indices: torch.Tensor | None = None,
    global_vocab_size: int | None = None,
    enable_reduce_sampling: bool = False,
) -> torch.Tensor:
    num_tokens, vocab_size = target_probs.shape
    q = torch.empty((num_tokens, vocab_size), dtype=torch.float32, device=device)
    default_gen = _get_default_npu_generator_310p(device)
    q.exponential_(generator=default_gen)
    if sampling_metadata.generators:
        start_idx = 0
        for req_idx, n in enumerate(num_draft_tokens):
            if n == 0:
                continue
            end_idx = start_idx + n
            gen = sampling_metadata.generators.get(req_idx)
            if gen is not None:
                npu_gen = _get_npu_generator_310p(req_idx, gen, device)
                q[start_idx:end_idx].exponential_(generator=npu_gen)
            start_idx = end_idx

    recovered_token_ids = torch.empty_like(draft_token_ids)
    _sample_recovered_tokens_pytorch_310p(
        recovered_token_ids,
        cu_num_draft_tokens,
        draft_token_ids,
        draft_probs,
        target_probs,
        q,
        vocab_size,
        IS_NGRAM=draft_probs is None,
        target_indices=target_indices,
        enable_reduce_sampling=enable_reduce_sampling,
    )
    return recovered_token_ids


def _sample_recovered_tokens_pytorch_310p(
    output_token_ids,
    cu_num_draft_tokens,
    draft_token_ids,
    draft_probs,
    target_probs,
    q,
    vocab_size,
    IS_NGRAM=False,
    target_indices=None,
    enable_reduce_sampling=False,
):
    device = output_token_ids.device
    num_tokens = output_token_ids.shape[0]
    if num_tokens == 0:
        return

    if q.shape[0] == num_tokens:
        q_values = q
    elif q.shape[0] == 1:
        q_values = q.expand(num_tokens, vocab_size)
    else:
        cu_start = torch.nn.functional.pad(cu_num_draft_tokens[:-1], (1, 0), value=0)
        token_indices = torch.arange(num_tokens, device=device)[:, None]
        in_range_mask = (token_indices >= cu_start[None, :]) & (token_indices < cu_num_draft_tokens[None, :])
        token_to_batch = torch.argmax(in_range_mask.int(), dim=1)
        q_values = q[token_to_batch]

    if isinstance(draft_probs, SparseDraftProbs):
        valid_draft = draft_token_ids != PLACEHOLDER_TOKEN_ID
        tok_match = draft_probs.draft_tokens == draft_token_ids.to(torch.long)
        use_sparse = draft_probs.valid_mask & tok_match & valid_draft

        if enable_reduce_sampling:
            draft_mask = (
                target_indices == draft_token_ids.to(target_indices.dtype).unsqueeze(1)
            ) & valid_draft.unsqueeze(1)
            prob_ngram = target_probs.masked_fill(draft_mask, 0.0)
            prob_ngram = torch.where(prob_ngram.sum(dim=-1, keepdim=True) > 0.0, prob_ngram, target_probs)

            match_tc = target_indices.to(torch.long).unsqueeze(2) == draft_probs.cand_ids.unsqueeze(1)
            q_on_target = (match_tc.to(torch.float32) * draft_probs.cand_probs.unsqueeze(1)).sum(dim=2)
            prob_sparse = torch.clamp_min(target_probs - q_on_target, 0.0)
            prob_sparse = torch.where(prob_sparse.sum(dim=-1, keepdim=True) > 1e-12, prob_sparse, target_probs)
        else:
            prob_ngram = target_probs.clone()
            safe_ids = draft_token_ids.to(torch.long).clamp(0, vocab_size - 1).unsqueeze(1)
            draft_mask = torch.zeros_like(prob_ngram, dtype=torch.bool).scatter_(1, safe_ids, valid_draft.unsqueeze(1))
            prob_ngram.masked_fill_(draft_mask, 0.0)
            prob_ngram = torch.where(prob_ngram.sum(dim=-1, keepdim=True) > 0.0, prob_ngram, target_probs)

            q_dense = torch.zeros_like(target_probs)
            q_dense.scatter_add_(1, draft_probs.cand_ids.clamp(0, vocab_size - 1), draft_probs.cand_probs)
            prob_sparse = torch.clamp_min(target_probs - q_dense, 0.0)
            prob_sparse = torch.where(prob_sparse.sum(dim=-1, keepdim=True) > 1e-12, prob_sparse, target_probs)

        prob = torch.where(use_sparse.unsqueeze(1), prob_sparse, prob_ngram)
    elif enable_reduce_sampling:
        if IS_NGRAM:
            valid_draft = (draft_token_ids != PLACEHOLDER_TOKEN_ID).unsqueeze(1)
            draft_mask = (target_indices == draft_token_ids.to(target_indices.dtype).unsqueeze(1)) & valid_draft
            prob = target_probs.masked_fill(draft_mask, 0.0)
            prob = torch.where(prob.sum(dim=-1, keepdim=True) > 0.0, prob, target_probs)
        else:
            flat_indices = target_indices.flatten()
            token_offsets = torch.arange(num_tokens, device=device)[:, None] * draft_probs.shape[1]
            flat_token_offsets = token_offsets.expand_as(target_indices).flatten()
            draft_probs_flat = draft_probs.flatten()
            valid_mask = flat_indices < draft_probs.shape[1]
            flat_draft_probs_at_indices = torch.where(
                valid_mask, draft_probs_flat[flat_token_offsets + flat_indices], 0.0
            )
            draft_probs_at_indices = flat_draft_probs_at_indices.view(num_tokens, vocab_size)
            prob = torch.clamp_min(target_probs - draft_probs_at_indices, 0.0)
    else:
        if IS_NGRAM:
            prob = target_probs.clone()
            valid_draft = draft_token_ids != PLACEHOLDER_TOKEN_ID
            safe_ids = draft_token_ids.to(torch.long).clamp(0, vocab_size - 1).unsqueeze(1)
            draft_mask = torch.zeros_like(prob, dtype=torch.bool).scatter_(1, safe_ids, valid_draft.unsqueeze(1))
            prob.masked_fill_(draft_mask, 0.0)
            prob = torch.where(prob.sum(dim=-1, keepdim=True) > 0.0, prob, target_probs)
        else:
            prob = torch.clamp_min(target_probs - draft_probs, 0.0)

    q_values_safe = torch.clamp_min(q_values, 1e-10)
    prob_over_q = prob / q_values_safe

    if enable_reduce_sampling:
        indices = torch.argmax(prob_over_q, dim=1)
        output_token_ids[:] = target_indices.gather(1, indices.unsqueeze(1)).squeeze(1)
    else:
        output_token_ids[:] = torch.argmax(prob_over_q, dim=1)


def _rejection_random_sample_pytorch_310p(
    output_token_ids,
    cu_num_draft_tokens,
    draft_token_ids,
    draft_probs,
    target_probs,
    bonus_token_ids,
    recovered_token_ids,
    uniform_probs,
    is_greedy,
    max_spec_len,
    vocab_size,
    IS_NGRAM=False,
    target_indices=None,
    enable_reduce_sampling=False,
    ENTROPY_VERIFY=False,
    POSTERIOR_THRESHOLD=0.95,
    POSTERIOR_ALPHA=0.4,
    EPSILON=1e-10,
    ori_target_probs=None,
):
    batch_size = output_token_ids.shape[0]
    device = output_token_ids.device

    cu_start = torch.nn.functional.pad(cu_num_draft_tokens[:-1], (1, 0), value=0)
    num_draft_per_batch = cu_num_draft_tokens - cu_start

    max_draft_len = max_spec_len
    pos_indices = torch.arange(max_draft_len, device=device)[None, :]

    valid_mask = pos_indices < num_draft_per_batch[:, None]
    global_token_indices = (cu_start[:, None] + pos_indices).clamp(0, draft_token_ids.shape[0] - 1)
    draft_tokens = draft_token_ids[global_token_indices]
    placeholder_mask = draft_tokens == PLACEHOLDER_TOKEN_ID
    safe_draft_tokens = draft_tokens.masked_fill(placeholder_mask, 0)

    if enable_reduce_sampling:
        flat_global_indices = global_token_indices.flatten()
        flat_draft_tokens = draft_tokens.flatten().unsqueeze(1)
        flat_target_indices = target_indices[flat_global_indices]
        flat_target_probs = target_probs[flat_global_indices]
        is_in_candidates = flat_target_indices == flat_draft_tokens
        target_token_probs = (flat_target_probs * is_in_candidates).sum(dim=1).view(batch_size, max_draft_len)
    else:
        flat_indices = global_token_indices.flatten()
        flat_draft_tokens = safe_draft_tokens.flatten()
        target_token_probs = target_probs[flat_indices, flat_draft_tokens].view(batch_size, max_draft_len)

    uniform_token_probs = uniform_probs[global_token_indices]
    recovered_tokens = recovered_token_ids[global_token_indices]

    if isinstance(draft_probs, SparseDraftProbs):
        flat_gi = global_token_indices.flatten()
        flat_dt = safe_draft_tokens.flatten().to(torch.long)
        c_ids = draft_probs.cand_ids[flat_gi]
        c_probs = draft_probs.cand_probs[flat_gi]
        c_toks = draft_probs.draft_tokens[flat_gi]
        c_valid = draft_probs.valid_mask[flat_gi]
        q_draft_flat = ((c_ids == flat_dt.unsqueeze(1)).to(torch.float32) * c_probs).sum(dim=1)
        use_sparse_2d = (c_valid & (c_toks == flat_dt)).view(batch_size, max_draft_len)
        q_draft_2d = q_draft_flat.view(batch_size, max_draft_len)
        accept_sparse = (q_draft_2d > 0.0) & (target_token_probs >= uniform_token_probs * q_draft_2d)
        accept_ngram = target_token_probs >= uniform_token_probs
        acceptance_condition = torch.where(use_sparse_2d, accept_sparse, accept_ngram)
    elif IS_NGRAM:
        acceptance_condition = target_token_probs >= uniform_token_probs
    else:
        flat_indices = global_token_indices.flatten()
        flat_draft_tokens = safe_draft_tokens.flatten()
        draft_token_probs = draft_probs[flat_indices, flat_draft_tokens].view(batch_size, max_draft_len)
        acceptance_condition = (draft_token_probs > 0.0) & (
            target_token_probs >= uniform_token_probs * draft_token_probs
        )
    acceptance_condition = acceptance_condition & (~placeholder_mask)

    first_rejection = (~acceptance_condition) & valid_mask
    default_pos = torch.full((batch_size, 1), max_draft_len, dtype=torch.long, device=device)
    first_reject_pos = torch.where(
        first_rejection.any(dim=1, keepdim=True),
        first_rejection.int().argmax(dim=1, keepdim=True),
        default_pos,
    )
    pos_mask = pos_indices >= first_reject_pos
    should_skip = pos_mask & valid_mask

    final_acceptance = acceptance_condition & (~should_skip)
    non_greedy_mask = ~is_greedy
    update_mask = non_greedy_mask[:, None] & valid_mask & (~should_skip)

    first_reject_mask = (pos_indices == first_reject_pos) & valid_mask & non_greedy_mask[:, None]
    final_update_mask = update_mask | first_reject_mask
    final_tokens = torch.where(
        first_reject_mask,
        recovered_tokens,
        torch.where(final_acceptance, draft_tokens, output_token_ids[:, :max_draft_len]),
    )

    output_token_ids[:, :max_draft_len] = torch.where(
        final_update_mask, final_tokens, output_token_ids[:, :max_draft_len]
    )

    no_rejection = first_reject_pos.squeeze(1) >= num_draft_per_batch
    should_add_bonus = non_greedy_mask & no_rejection
    bonus_positions = num_draft_per_batch
    seq_len = output_token_ids.shape[1]
    all_positions = torch.arange(seq_len, device=device)[None, :]
    valid_bonus_pos = bonus_positions < (max_spec_len + 1)
    final_bonus_mask = should_add_bonus & valid_bonus_pos
    bonus_pos_mask = (all_positions == bonus_positions[:, None]) & final_bonus_mask[:, None]
    bonus_values_expanded = bonus_token_ids.view(-1, 1).expand(-1, seq_len)
    output_token_ids[:] = torch.where(bonus_pos_mask, bonus_values_expanded, output_token_ids)


def _expand_pytorch_310p(
    output_ptr,
    input_ptr,
    cu_num_tokens_ptr,
    replace_from,
    replace_to,
    MAX_NUM_TOKENS,
):
    device = cu_num_tokens_ptr.device
    batch_size = input_ptr.shape[0]
    num_tokens = output_ptr.shape[0]
    if batch_size == 0 or num_tokens == 0:
        return
    if batch_size == 1:
        val = torch.where(input_ptr == replace_from, replace_to, input_ptr)
        output_ptr[:] = val[0]
        return
    cu_start = torch.nn.functional.pad(cu_num_tokens_ptr[:-1], (1, 0), value=0)
    token_indices = torch.arange(num_tokens, device=device)[:, None]
    in_range = (token_indices >= cu_start[None, :]) & (token_indices < cu_num_tokens_ptr[None, :])
    replaced_input = torch.where(input_ptr == replace_from, replace_to, input_ptr).float()
    token_values = torch.einsum("tb,b->t", in_range.float(), replaced_input)
    needs_update = in_range.any(dim=1)
    output_ptr[:] = torch.where(needs_update, token_values, output_ptr)


def _greedy_sample_310p(logits: torch.Tensor) -> torch.Tensor:
    if not get_ascend_config().enable_reduce_sample:
        return logits.argmax(dim=-1).view(-1)
    tp_group = get_tp_group()
    if tp_group.world_size <= 1:
        return logits.argmax(dim=-1).view(-1)
    B, V_local = logits.shape
    rank = tp_group.rank_in_group
    local_max_logits, local_max_indices = logits.max(dim=-1)
    local_global_idx = local_max_indices + (rank * V_local)
    pair = torch.stack((local_max_logits.to(torch.float32), local_global_idx.to(torch.float32)), dim=-1)
    gathered = tp_group.all_gather(pair, dim=0).view(tp_group.world_size, B, 2)
    best_rank = gathered[:, :, 0].argmax(dim=0)
    return gathered[:, :, 1].gather(0, best_rank.unsqueeze(0)).squeeze(0).to(torch.long)


_orig_apply_top_k_top_p_310p = _samp_mod.apply_top_k_top_p


def _apply_top_k_top_p_310p(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    top_k: int | None = None,
):
    if get_ascend_config().enable_reduce_sample:
        tp_group = get_tp_group()
        B, V_local = logits.shape
        rank = tp_group.rank_in_group
        if p is None and k is None and top_k is None:
            k_for_topk = V_local
        else:
            eff_top_k = top_k if top_k is not None else (64 if k is not None else 128)
            k_for_topk = min(eff_top_k, V_local)

        local_vals, local_idx = torch.topk(logits, k=k_for_topk, dim=-1)
        local_global_idx = local_idx + (rank * V_local)
        if tp_group.world_size > 1 and k_for_topk <= 512:
            packed = torch.cat((local_vals.to(torch.float32), local_global_idx.to(torch.float32)), dim=-1)
            gathered = tp_group.all_gather(packed, dim=0).view(tp_group.world_size, B, 2 * k_for_topk)
            gathered_vals = (
                gathered[:, :, :k_for_topk]
                .permute(1, 0, 2)
                .reshape(B, tp_group.world_size * k_for_topk)
            )
            if local_vals.dtype != torch.float32:
                gathered_vals = gathered_vals.to(local_vals.dtype)
            gathered_idx = (
                gathered[:, :, k_for_topk:]
                .permute(1, 0, 2)
                .reshape(B, tp_group.world_size * k_for_topk)
                .to(torch.long)
            )
        else:
            gathered_vals = tp_group.all_gather(local_vals, dim=-1)
            gathered_idx = tp_group.all_gather(local_global_idx, dim=-1)

        if p is None and k is None:
            return gathered_vals, gathered_idx

        probs = gathered_vals.softmax(dim=-1, dtype=torch.float32)
        probs_sort, _ = probs.sort(dim=-1, descending=False)
        total_cand = probs_sort.size(1)
        if k is not None:
            k_long = k.to(torch.long)
            kk = k_long.clamp(min=1, max=total_cand)
            top_k_count = (total_cand - kk).unsqueeze(1)
            top_k_cutoff = probs_sort.gather(-1, top_k_count)
            no_top_k_mask = ((k_long <= 0) | (k_long >= total_cand)).unsqueeze(1)
            top_k_cutoff.masked_fill_(no_top_k_mask, -float("inf"))
            gathered_vals.masked_fill_(probs < top_k_cutoff, -float("inf"))
        if p is not None:
            cumprob = torch.cumsum(probs_sort, dim=-1)
            top_p_mask = cumprob <= (1.0 - p.to(torch.float32).unsqueeze(1))
            top_p_count = top_p_mask.sum(dim=-1, keepdim=True).clamp(max=total_cand - 1)
            top_p_cutoff = probs_sort.gather(-1, top_p_count)
            gathered_vals.masked_fill_(probs < top_p_cutoff, -float("inf"))
        return gathered_vals, gathered_idx
    return _orig_apply_top_k_top_p_310p(logits, k, p, top_k)


def _rejection_greedy_sample_pytorch_310p(
    output_token_ids: torch.Tensor,
    cu_num_draft_tokens: torch.Tensor,
    draft_token_ids: torch.Tensor,
    target_argmax: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    draft_tokens_per_req: list[int],
    max_spec_len: int,
    is_greedy: torch.Tensor | None = None,
) -> None:
    batch_size = output_token_ids.size(0)
    device = output_token_ids.device
    if batch_size == 0:
        return
    if draft_token_ids.numel() == 0 or max_spec_len == 0:
        if is_greedy is None:
            output_token_ids[:, 0] = bonus_token_ids.view(-1).to(output_token_ids.dtype)
        else:
            output_token_ids[:, 0] = torch.where(
                is_greedy, bonus_token_ids.view(-1).to(output_token_ids.dtype), output_token_ids[:, 0]
            )
        return

    cu_start = F.pad(cu_num_draft_tokens[:-1], (1, 0), value=0)
    num_draft = (cu_num_draft_tokens - cu_start).to(torch.long)  # [B]
    pos = torch.arange(max_spec_len, device=device, dtype=torch.long).unsqueeze(0)  # [1, K]
    valid = pos < num_draft.unsqueeze(1)  # [B, K]
    g_idx = (cu_start.to(torch.long).unsqueeze(1) + pos).clamp(0, draft_token_ids.shape[0] - 1)

    draft_2d = draft_token_ids[g_idx].to(output_token_ids.dtype)
    target_2d = target_argmax[g_idx].to(output_token_ids.dtype)
    mismatch = (draft_2d != target_2d) & valid

    sentinel = num_draft.unsqueeze(1)
    cand_pos = torch.where(mismatch, pos, max_spec_len + 1)
    first_mismatch = torch.minimum(cand_pos.min(dim=1, keepdim=True).values, sentinel)  # [B, 1]

    greedy_col = (
        torch.ones((batch_size, 1), dtype=torch.bool, device=device)
        if is_greedy is None
        else is_greedy.unsqueeze(1)
    )
    keep_target = (pos <= first_mismatch) & valid & greedy_col
    output_token_ids[:, :max_spec_len] = torch.where(keep_target, target_2d, output_token_ids[:, :max_spec_len])

    all_matched = (first_mismatch >= sentinel) & greedy_col
    all_pos = torch.arange(max_spec_len + 1, device=device, dtype=torch.long).unsqueeze(0)
    bonus_mask = all_matched & (all_pos == sentinel)
    bonus_col = bonus_token_ids.view(batch_size, 1).to(output_token_ids.dtype)
    output_token_ids[:] = torch.where(bonus_mask, bonus_col, output_token_ids)


_orig_rejection_forward_310p = AscendRejectionSampler.forward


def _fused_non_greedy_rejection_310p(
    self,
    metadata: SpecDecodeMetadata,
    draft_probs: torch.Tensor | SparseDraftProbs | None,
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
) -> SamplerOutput:
    """Single-pass fused non-greedy rejection sampling for 310P reduce-sampling.

    Eliminates duplicate topk(V_local) + all_gather + FP32 full-vocab clone between
    bonus token sampling and target verification by performing one FP16 topk + one
    all_gather over all [B + N] rows simultaneously (valid since logits / T is
    strictly monotonic for T > 0), then applying temperature/top-k/top-p only on
    the compact [B + N, TP * K] candidate tensor.
    """
    device = logits.device
    batch_size = len(metadata.num_draft_tokens)
    num_draft_total = int(metadata.draft_token_ids.shape[0])
    bonus_idx = metadata.bonus_logits_indices
    target_idx = metadata.target_logits_indices

    L = logits.shape[0]
    if L == batch_size + num_draft_total:
        all_logits = logits
        bonus_pos = bonus_idx
        target_pos = target_idx
    else:
        all_indices = torch.cat((bonus_idx, target_idx), dim=0)
        all_logits = logits[all_indices]
        bonus_pos = torch.arange(batch_size, device=device, dtype=torch.long)
        target_pos = torch.arange(batch_size, batch_size + num_draft_total, device=device, dtype=torch.long)
        L = batch_size + num_draft_total

    # Build row -> request index mapping for temperature / top_k / top_p.
    if batch_size == 1:
        row_temp = sampling_metadata.temperature[0:1].to(torch.float32).clamp(min=1e-5).unsqueeze(1)  # [1, 1]
        row_k = sampling_metadata.top_k[0:1].expand(L) if sampling_metadata.top_k is not None else None
        row_p = sampling_metadata.top_p[0:1].expand(L) if sampling_metadata.top_p is not None else None
    else:
        cu_draft = metadata.cu_num_draft_tokens
        cu_start = F.pad(cu_draft[:-1], (1, 0), value=0)
        tok_pos = torch.arange(num_draft_total, device=device)[:, None]
        in_range = (tok_pos >= cu_start[None, :]) & (tok_pos < cu_draft[None, :])
        target_req_idx = in_range.int().argmax(dim=1)
        row_req_idx = torch.empty(L, dtype=torch.long, device=device)
        row_req_idx[bonus_pos] = torch.arange(batch_size, device=device, dtype=torch.long)
        row_req_idx[target_pos] = target_req_idx
        row_temp = sampling_metadata.temperature[row_req_idx].to(torch.float32).clamp(min=1e-5).unsqueeze(1)
        row_k = sampling_metadata.top_k[row_req_idx] if sampling_metadata.top_k is not None else None
        row_p = sampling_metadata.top_p[row_req_idx] if sampling_metadata.top_p is not None else None

    # 1. Single FP16 local top-k + single TP all_gather across all [L] rows.
    tp_group = get_tp_group()
    V_local = all_logits.shape[1]
    rank = tp_group.rank_in_group
    top_k_hint = getattr(self, "top_k", None)
    eff_top_k = (
        int(top_k_hint)
        if (top_k_hint is not None and int(top_k_hint) > 0)
        else (64 if row_k is not None else 128)
    )
    k_for_topk = min(eff_top_k, V_local)

    local_vals, local_idx = torch.topk(all_logits, k=k_for_topk, dim=-1)
    local_global_idx = local_idx + (rank * V_local)
    if tp_group.world_size > 1 and k_for_topk <= 512:
        packed = torch.cat((local_vals.to(torch.float32), local_global_idx.to(torch.float32)), dim=-1)
        gathered = tp_group.all_gather(packed, dim=0).view(tp_group.world_size, L, 2 * k_for_topk)
        cand_vals = (
            gathered[:, :, :k_for_topk]
            .permute(1, 0, 2)
            .reshape(L, tp_group.world_size * k_for_topk)
        )
        cand_idx = (
            gathered[:, :, k_for_topk:]
            .permute(1, 0, 2)
            .reshape(L, tp_group.world_size * k_for_topk)
            .to(torch.long)
        )
    elif tp_group.world_size > 1:
        cand_vals = tp_group.all_gather(local_vals.to(torch.float32), dim=-1)
        cand_idx = tp_group.all_gather(local_global_idx, dim=-1).to(torch.long)
    else:
        cand_vals = local_vals.to(torch.float32)
        cand_idx = local_global_idx.to(torch.long)

    # 2. Temperature scaling + top-k/top-p filtering on compact [L, TP * K] tensor.
    # Note: aclnnNanToNum is unsupported on Ascend 310P (EZ1001); FP16 logits cast to
    # FP32 are finite and softmax uses max-subtraction for stability.
    cand_vals = cand_vals / row_temp
    if row_k is not None or row_p is not None:
        probs_pre = cand_vals.softmax(dim=-1, dtype=torch.float32)
        probs_sort, _ = probs_pre.sort(dim=-1, descending=False)
        total_cand = probs_sort.size(1)
        if row_k is not None:
            k_long = row_k.to(torch.long)
            kk = k_long.clamp(min=1, max=total_cand)
            top_k_count = (total_cand - kk).unsqueeze(1)
            top_k_cutoff = probs_sort.gather(-1, top_k_count)
            no_top_k_mask = ((k_long <= 0) | (k_long >= total_cand)).unsqueeze(1)
            top_k_cutoff.masked_fill_(no_top_k_mask, -float("inf"))
            cand_vals.masked_fill_(probs_pre < top_k_cutoff, -float("inf"))
        if row_p is not None:
            cumprob = torch.cumsum(probs_sort, dim=-1)
            top_p_mask = cumprob <= (1.0 - row_p.to(torch.float32).unsqueeze(1))
            top_p_count = top_p_mask.sum(dim=-1, keepdim=True).clamp(max=total_cand - 1)
            top_p_cutoff = probs_sort.gather(-1, top_p_count)
            cand_vals.masked_fill_(probs_pre < top_p_cutoff, -float("inf"))

    all_probs = cand_vals.softmax(dim=-1, dtype=torch.float32)

    # 3. Sample bonus tokens from compact [B, C].
    bonus_probs = all_probs[bonus_pos]
    bonus_cand_idx = cand_idx[bonus_pos]
    bonus_choice = _random_sample_310p(bonus_probs, sampling_metadata.generators)
    bonus_token_ids = bonus_cand_idx.gather(1, bonus_choice.unsqueeze(1)).squeeze(1).to(torch.int32)

    # 4. Lossless rejection sampling + residual recovery on target [N, C].
    target_probs = all_probs[target_pos]
    target_cand_idx = cand_idx[target_pos]
    cand_width = target_probs.shape[1]

    uniform_probs = generate_uniform_probs_310p(
        num_draft_total, metadata.num_draft_tokens, sampling_metadata.generators, device
    )
    recovered_token_ids = _sample_recovered_tokens_310p(
        metadata.max_spec_len,
        metadata.num_draft_tokens,
        metadata.cu_num_draft_tokens,
        metadata.draft_token_ids,
        draft_probs,
        target_probs,
        sampling_metadata,
        device,
        target_indices=target_cand_idx,
        enable_reduce_sampling=True,
    )

    output_token_ids = torch.full(
        (batch_size, metadata.max_spec_len + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int32,
        device=device,
    )
    is_greedy = torch.zeros((batch_size,), dtype=torch.bool, device=device)
    _rejection_random_sample_pytorch_310p(
        output_token_ids,
        metadata.cu_num_draft_tokens,
        metadata.draft_token_ids,
        draft_probs,
        target_probs,
        bonus_token_ids,
        recovered_token_ids,
        uniform_probs,
        is_greedy,
        metadata.max_spec_len,
        cand_width,
        IS_NGRAM=draft_probs is None,
        target_indices=target_cand_idx,
        enable_reduce_sampling=True,
    )
    return SamplerOutput(sampled_token_ids=output_token_ids, logprobs_tensors=None)


_LOGGED_REJ_PATH_310P: set[str] = set()


def _has_active_logitsprocs_310p(logitsprocs, *, include_argmax_invariant: bool) -> bool:
    """Return True only if any registered logits processor actually has active per-batch state."""
    if logitsprocs is None:
        return False
    groups = (
        (logitsprocs.non_argmax_invariant, logitsprocs.argmax_invariant)
        if include_argmax_invariant
        else (logitsprocs.non_argmax_invariant,)
    )
    for grp in groups:
        for proc in grp:
            cls_name = type(proc).__name__
            if cls_name == "MinTokensLogitsProcessor":
                if getattr(proc, "min_toks", None):
                    return True
            elif cls_name == "LogitBiasLogitsProcessor":
                if getattr(proc, "biases", None):
                    return True
            elif cls_name == "MinPLogitsProcessor":
                if getattr(proc, "min_p_count", 0):
                    return True
            else:
                return True
    return False


def _ascend_rejection_sampler_forward_310p(
    self,
    metadata: SpecDecodeMetadata,
    draft_probs: torch.Tensor | SparseDraftProbs | None,
    logits: torch.Tensor,
    sampling_metadata: SamplingMetadata,
):
    if (
        sampling_metadata.all_greedy
        and sampling_metadata.no_penalties
        and sampling_metadata.allowed_token_ids_mask is None
        and not sampling_metadata.bad_words_token_ids
        and not _has_active_logitsprocs_310p(sampling_metadata.logitsprocs, include_argmax_invariant=False)
        and sampling_metadata.max_num_logprobs is None
    ):
        all_argmax = _greedy_sample_310p(logits)
        bonus_token_ids = all_argmax[metadata.bonus_logits_indices]
        target_argmax = all_argmax[metadata.target_logits_indices]
        batch_size = len(metadata.num_draft_tokens)
        output_token_ids = torch.full(
            (batch_size, metadata.max_spec_len + 1),
            PLACEHOLDER_TOKEN_ID,
            dtype=torch.int32,
            device=logits.device,
        )
        _rejection_greedy_sample_pytorch_310p(
            output_token_ids,
            metadata.cu_num_draft_tokens,
            metadata.draft_token_ids,
            target_argmax,
            bonus_token_ids,
            metadata.num_draft_tokens,
            metadata.max_spec_len,
            is_greedy=None,
        )
        return SamplerOutput(sampled_token_ids=output_token_ids, logprobs_tensors=None)

    if (
        sampling_metadata.all_random
        and sampling_metadata.temperature is not None
        and sampling_metadata.no_penalties
        and sampling_metadata.allowed_token_ids_mask is None
        and not sampling_metadata.bad_words_token_ids
        and not _has_active_logitsprocs_310p(sampling_metadata.logitsprocs, include_argmax_invariant=True)
        and sampling_metadata.max_num_logprobs is None
        and get_ascend_config().enable_reduce_sample
        and (sampling_metadata.top_k is not None or sampling_metadata.top_p is not None)
        and metadata.max_spec_len > 0
        and metadata.draft_token_ids.numel() > 0
    ):
        if "fused_rand" not in _LOGGED_REJ_PATH_310P:
            _LOGGED_REJ_PATH_310P.add("fused_rand")
            from vllm.logger import logger as _vlogger
            _vlogger.info(
                "[sampler_310p_v3] Using FUSED non-greedy rejection path (sparse_draft=%s, top_k_hint=%s)",
                isinstance(draft_probs, SparseDraftProbs), getattr(self, "top_k", None),
            )
        return _fused_non_greedy_rejection_310p(self, metadata, draft_probs, logits, sampling_metadata)

    if "orig_fallback" not in _LOGGED_REJ_PATH_310P:
        _LOGGED_REJ_PATH_310P.add("orig_fallback")
        from vllm.logger import logger as _vlogger
        _vlogger.info(
            "[sampler_310p_v3] Fallback to orig rejection path: all_random=%s no_pen=%s top_k=%s top_p=%s logprobs=%s sparse=%s active_lp=%s n_draft=%d",
            sampling_metadata.all_random, sampling_metadata.no_penalties,
            sampling_metadata.top_k is not None, sampling_metadata.top_p is not None,
            sampling_metadata.max_num_logprobs, isinstance(draft_probs, SparseDraftProbs),
            _has_active_logitsprocs_310p(sampling_metadata.logitsprocs, include_argmax_invariant=True),
            int(metadata.draft_token_ids.numel()),
        )
    _rs_mod.sample_recovered_tokens = _sample_recovered_tokens_310p
    ascend_cfg = get_ascend_config()
    need_logprobs = (
        sampling_metadata.max_num_logprobs is not None
        or bool(sampling_metadata.logprob_token_ids)
    )
    if ascend_cfg.enable_reduce_sample and need_logprobs:
        tp_group = get_tp_group()
        if tp_group.world_size > 1:
            logits = tp_group.all_gather(logits, dim=-1)
        orig_flag = ascend_cfg.enable_reduce_sample
        ascend_cfg.enable_reduce_sample = False
        try:
            return _orig_rejection_forward_310p(self, metadata, draft_probs, logits, sampling_metadata)
        finally:
            ascend_cfg.enable_reduce_sample = orig_flag
    return _orig_rejection_forward_310p(self, metadata, draft_probs, logits, sampling_metadata)


AscendSampler.apply_penalties = _ascend_sampler_apply_penalties_310p
AscendSampler.greedy_sample = staticmethod(_greedy_sample_310p)
AscendRejectionSampler.apply_penalties = _ascend_rejection_sampler_apply_penalties_310p
AscendRejectionSampler.prepare_sampling = _prepare_sampling_rejection_310p
AscendRejectionSampler.forward = _ascend_rejection_sampler_forward_310p
_samp_mod.apply_top_k_top_p = _apply_top_k_top_p_310p
_rs_mod.apply_top_k_top_p = _apply_top_k_top_p_310p
_orig_rejection_sample_310p = _rs_mod.rejection_sample


def _rejection_sample_310p(
    draft_token_ids,
    num_draft_tokens,
    max_spec_len,
    cu_num_draft_tokens,
    draft_probs,
    target_logits_or_tuple,
    bonus_token_ids,
    sampling_metadata,
    *args,
    **kwargs,
):
    if (
        isinstance(target_logits_or_tuple, tuple)
        and target_logits_or_tuple[1] is not None
        and not sampling_metadata.all_random
    ):
        _, target_indices = target_logits_or_tuple
        orig_gs = _rs_mod.greedy_sample

        def _reduced_greedy_sample_310p(t_logits: torch.Tensor) -> torch.Tensor:
            best_pos = t_logits.argmax(dim=-1, keepdim=True)
            return target_indices.gather(dim=-1, index=best_pos).squeeze(-1).to(torch.long)

        _rs_mod.greedy_sample = _reduced_greedy_sample_310p
        try:
            return _orig_rejection_sample_310p(
                draft_token_ids,
                num_draft_tokens,
                max_spec_len,
                cu_num_draft_tokens,
                draft_probs,
                target_logits_or_tuple,
                bonus_token_ids,
                sampling_metadata,
                *args,
                **kwargs,
            )
        finally:
            _rs_mod.greedy_sample = orig_gs
    return _orig_rejection_sample_310p(
        draft_token_ids,
        num_draft_tokens,
        max_spec_len,
        cu_num_draft_tokens,
        draft_probs,
        target_logits_or_tuple,
        bonus_token_ids,
        sampling_metadata,
        *args,
        **kwargs,
    )


_rs_mod.rejection_sample = _rejection_sample_310p
_rs_mod.greedy_sample = _greedy_sample_310p
_rs_mod.rejection_greedy_sample_pytorch = _rejection_greedy_sample_pytorch_310p
_rs_mod.generate_uniform_probs = generate_uniform_probs_310p
_rs_mod.sample_recovered_tokens = _sample_recovered_tokens_310p
_rs_mod.sample_recovered_tokens_pytorch = _sample_recovered_tokens_pytorch_310p
_rs_mod.rejection_random_sample_pytorch = _rejection_random_sample_pytorch_310p
_rs_mod.expand_pytorch = _expand_pytorch_310p


class AscendTopKTopPSampler310(AscendTopKTopPSampler):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.apply_top_k_top_p = _apply_top_k_top_p_310p

    def forward_native(self, logits, generators, k, p):
        if envs.VLLM_BATCH_INVARIANT:
            return super().forward_native(logits, generators, k, p)
        if get_ascend_config().enable_reduce_sample:
            top_k = self.top_k if self.top_k is not None else 64
            cand_logits, cand_idx = self.apply_top_k_top_p(logits, k, p, top_k)
            logits_to_return = None
            if self.logprobs_mode == "processed_logits":
                logits_to_return = cand_logits
            elif self.logprobs_mode == "processed_logprobs":
                logits_to_return = cand_logits.log_softmax(dim=-1, dtype=torch.float32)

            probs = torch.softmax(cand_logits, dim=-1)
            pos = _random_sample_310p(probs, generators)  # [B]

            next_token = cand_idx.gather(dim=1, index=pos.unsqueeze(1)).squeeze(1)  # [B]
            return next_token, logits_to_return
        else:
            logits = self.apply_top_k_top_p(logits, k, p)
            logits_to_return = None
            if self.logprobs_mode == "processed_logits":
                logits_to_return = logits
            elif self.logprobs_mode == "processed_logprobs":
                logits_to_return = logits.log_softmax(dim=-1, dtype=torch.float32)

            probs = logits.softmax(dim=-1, dtype=torch.float32)
            return _random_sample_310p(probs, generators), logits_to_return


class AscendSampler310(AscendSampler):
    apply_penalties = _ascend_sampler_apply_penalties_310p

    def __init__(self, logprobs_mode=DEFAULT_LOGPROBS_MODE):
        super().__init__(logprobs_mode=logprobs_mode)

    def forward(
        self,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
        predict_bonus_token: bool = False,
        logprobs_mode_override: str | None = None,
    ):
        ascend_cfg = get_ascend_config()
        need_logprobs = (
            sampling_metadata.max_num_logprobs is not None
            or bool(sampling_metadata.logprob_token_ids)
        )
        if ascend_cfg.enable_reduce_sample and need_logprobs:
            tp_group = get_tp_group()
            if tp_group.world_size > 1:
                logits = tp_group.all_gather(logits, dim=-1)
            orig_flag = ascend_cfg.enable_reduce_sample
            ascend_cfg.enable_reduce_sample = False
            try:
                return super().forward(
                    logits,
                    sampling_metadata,
                    predict_bonus_token=predict_bonus_token,
                    logprobs_mode_override=logprobs_mode_override,
                )
            finally:
                ascend_cfg.enable_reduce_sample = orig_flag
        return super().forward(
            logits,
            sampling_metadata,
            predict_bonus_token=predict_bonus_token,
            logprobs_mode_override=logprobs_mode_override,
        )
