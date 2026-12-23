# 04 — vLLM `FULL_DECODE_ONLY` ACLGraph, Prefix Caching & Speculative Decoding

## 1. ACLGraph Capture & Dual Split-KV Graphs

- **Single-graph vs dual-graph decode**: Capture `FULL_DECODE_ONLY` ACLGraph across `M = [8, 16, 32]` (`descs=[(1,8),(2,8),(4,8)]` for DFlash2 `1+7` at `B=1/2/4`, or `[1, 2, 4, 8, 16, 32]` for MTP=3). Without `M=16/32` kernel generalization (`v5_mm.cpp`, `v4_attention_split.cpp`), `B=2/4` silently falls back to slow stock ops (`B=4` jumped `~90 -> 161.89 tok/s` once generalized).
- **Async scheduling & pinned H2D/D2H rings**: Under `--async-scheduling`, transient pinned host tensors can trigger `NPUCachingHostAllocator` use-after-free during async ACLGraph replay. Use a 32-slot persistent pinned ring buffer (`model_runner_310p_v3.py`) and pre-allocated `AsyncGPUModelRunnerOutput` D2H rings.
- **v0.34 MRv2 compatibility checklist**:
  - Patch `AscendModelSlimConfig310.get_quant_method` to return `AscendEmbeddingMethod(scheme)` for `W8A8_DYNAMIC` `ParallelLMHead`.
  - Return `req_states.draft_tokens.dtype` (`int64`) from `speculator.propose()` and implement the full `BaseSpeculator` lifecycle (`capture`, `num_query_per_req`, `draft_model.modules`).

## 2. Critical `vllm-ascend:v0.34.0rc1-310p` Bugs & Fixes

1. **`RejectionSampler310V2` 0% MTP acceptance at `temperature > 0`**:
   - Root cause: `_prepare_token_inputs_cpu` zeroes `self.input_ids_cpu` every step while writing draft tokens only to NPU `input_batch.input_ids`. Whenever `any_random=True`, `RejectionSampler310V2.__call__` reads `input_ids_cpu`, feeding `draft_token = 0` (0.0% acceptance!).
   - Fix: Zero-D2H-sync Ascend C sharded rejection sampler (`qwen4/patches/sharded_sampling_310p.py`, `qwen38_v2/patches/sampling_27b_310p.py`, `dflash2_sampling_ascendc_310p.cpp`), achieving `<= 1.4e-7` parity and `T=0.6` throughput matching greedy.
2. **Prefix Caching CoW slab deduplication & Mamba align-mode bugs (PR #24705)**:
   - Root cause: `_copy_kv_cache_blocks_310p` deduplicates on `k_cache.untyped_storage().data_ptr()` without `storage_offset()`, skipping CoW on shared-slab QSA main/compressed layers and corrupting cyclic swaps; `Ascend310PMambaHybridModelState` lacks `NULL_BLOCK_ID`, `req_idx < 0`, and `aligned_computed <= 0` guards.
   - Fix: `qwen4/patches/prefix_cache_310p.py` (`QWEN4_PREFIX_CACHE_310P=1`) + `qwen38_v2/patches/prefix_cache_27b_310p.py`. Also note `NPUWorker310` ignores `--kv-cache-memory-bytes` unless patched (`KV_CACHE_MEMORY=5376M` yields `~145K` tokens in `19.2/21.5 GB` HBM on Qwen4).
3. **Cold restart prefix retention**: Always launch v12 with `--prefix-cache-retention-interval 512` to prevent cold-node regression on 512-aligned Mamba checkpoints.

## 3. Speculative Decoding, Multi-Turn Draft Pool & `HiCache`

- **DFlash2 block-diffusion (`1+7`, `W=2048` ring KV)**: Use FP32 residual + power-of-2 scale absorption (`fc: 256×`, `o_proj: 64×`, `mlp_mid: 16×`, `down_proj: 64×`) to prevent BF16->FP16 overflow; run single-launch NPU `CandidateSelector` walk (`top_k=16`) + lossless `SparseDraftProbs` rejection sampling.
- **64-slot 512-aligned pinned DRAM draft pool (`draft_prefix_27b.py`)**: A single-slot pool only saved on penultimate multi-chunk prefill had `0.89%` hit rate in real multi-turn Agent traffic. Capturing `[max(0, H_512 - 2048) : H_512]` at every prefill/decode 512-boundary into a 64-slot pinned LRU pool (`640 MiB/rank`, `2.3 ms` H2D restore, triple-checked by prefix SHA256 + `cache_salt` + block gen) raised multi-turn restore rate to **100%** (`356/356`, `0` miss).
- **Two-stage CPU `SuffixDecoding` (`suffix_decoding_27b.py`)**: Double-L1 17-bit rolling Bloom + 4-gram prefilter (`15.5 us` at 100K) submits high-confidence suffix drafts via lossless one-hot Leviathan rejection, hitting `96–103 tok/s` on structured JSON/ID echoes (`QWEN38_SUFFIX_DECODING=0` default for strict short-prompt SHA256 bit-reproducibility).
- **Host-DRAM `HiCache` (`hicache_27b_310p.py`)**: Backs up 20K full state (`350.7 MiB/rank`: 16L KV + 48L GDN ckpt + 5L DFlash2 ring) asynchronously to pinned Kunpeng DRAM; restores in `57.99 ms` (contiguous) / `64.94 ms` (312 fragmented pages via 1D `index_copy_`, `146–163×` faster than cold prefill).

## 4. Prefill Scheduling, Mid-Chunk Checkpoints & Multimodal Guard

- **Decode concurrency unlock (`long_prefill_scheduler.py`)**: Never lock a request for its entire lifetime based on `num_prompt_tokens > 4096`. Isolate only while `remaining = num_prompt_tokens - num_computed_tokens > 0` (preventing ATB SplitFuse v2 mixed-batch corruption); once `remaining == 0`, immediately allow pure-decode batching.
- **Mid-chunk checkpoint (`v12_mid_chunk_ckpt.py` + `v11_ho.cpp`)**: Merge trailing chunks `<= 511` tokens into the preceding chunk (e.g., `20K` becomes `4096×4 + 3616` instead of `+ 3584 + 32`), flushing FP32 SSM + 3-row conv state at the exact `512`-aligned boundary inside the GDN kernel (`-350 ms` cold TTFT, zero prefix-cache change). **Mandatory multimodal guard**: Skip tail merge whenever the tail overlaps multimodal encoder input ranges (`v7_long_prefill.py` fix `ebfe792`).
- **Multi-node prefix-affinity router (`scripts/vllm_router.py`)**: Track a *set* of warmed backends per prefix instead of a single sticky host, spill over to idle healthy nodes when `active_long > 0`, apply `load_bias` only when `active_requests >= 1` on co-located CV nodes, and short-circuit `json.loads` on header-session hits.
