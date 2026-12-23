# SPDX-License-Identifier: Apache-2.0
"""MRv2 prompt scoring for 310P images without Triton.

Leave vLLM's request lifetime, chunk aggregation and prefix logic intact.
Only prompt_logprob's module-local kernel bindings are replaced. No work or
synchronization is added to requests that do not ask for prompt logprobs.
"""

import torch


def next_token_ids(
    num_tokens, query_start_loc, idx_mapping, num_computed_tokens, all_token_ids
):
    starts = query_start_loc.tolist()
    indices = idx_mapping.tolist()
    computed = num_computed_tokens.tolist()
    token_ids = torch.zeros(num_tokens, dtype=torch.int64, device="cpu")
    for i, req in enumerate(indices):
        lo, hi = starts[i : i + 2]
        if hi <= lo:
            continue
        # The caller discards the last row of the last prompt chunk. Bound
        # the read at max_model_len as that row may be past the buffer.
        first = computed[req] + 1
        targets = all_token_ids[req, first : first + hi - lo].cpu()
        token_ids[lo : lo + len(targets)] = targets
    return token_ids.to(idx_mapping.device)


def token_logprobs(logits, token_ids):
    cpu = logits.detach().cpu().float().log_softmax(-1)
    return cpu.gather(-1, token_ids.cpu().long()).to(logits.device)


def topk_scores(logits, num_logprobs, sampled_token_ids, *, logits_mode=False):
    from vllm.v1.outputs import LogprobsTensors

    # For the diagnostic path prefer stable FP32 CPU log_softmax and exact
    # tie-aware ranks over AICPU top-k with a 202048-entry vocabulary.
    cpu = logits.detach().cpu().float()
    ids = sampled_token_ids.cpu().long().reshape(-1, 1)
    # Unscored final rows can hold a stale decode sentinel.
    ids = ids.masked_fill((ids < 0) | (ids >= cpu.shape[1]), 0)
    ranks = (cpu >= cpu.gather(1, ids)).sum(-1)
    if num_logprobs:
        ids = torch.cat((ids, cpu.topk(num_logprobs, dim=1).indices), dim=1)
    scores = (cpu if logits_mode else cpu.log_softmax(-1)).gather(1, ids)
    return LogprobsTensors(
        logprob_token_ids=ids.to(logits.device),
        logprobs=scores.to(logits.device),
        selected_token_ranks=ranks.to(logits.device),
    )


def patch(module):
    # At TP4 16 x 50512 x FP32 per rank fits the SHM collective buffers;
    # do not let the stock 1024-row chunk materialize > 0.7 GiB of logits.
    module.CHUNK_SIZE = 16
    module.get_prompt_logprobs_token_ids = next_token_ids
    module.compute_token_logprobs = token_logprobs
    module.compute_topk_scores = topk_scores
