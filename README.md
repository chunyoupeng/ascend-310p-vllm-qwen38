# Ascend 310P Multi-Card vLLM & Qwen3.8-27B Deployment Suite (`ascend-310p-vllm-qwen38`)

High-performance multi-card Tensor Parallel (`TP=4`) inference suite for **Qwen3.8-27B** on **Kunpeng 920 + 4× Atlas 300I Pro (Ascend 310P3, 21.5 GB/card)** with `vllm-ascend:v0.23.0.post1-310p`.

## Key Features & Optimizations

1. **Host-Shared-Memory Lock-Free Collective Communication (`shm_hccl/shm_hccl_v2.cpp` & `libshm_hccl_v2.so`)**
   - Bypasses Ascend 310P PCIe P2P BAR limitations (`drv_devmm_host.ko ret=-14` / `207001`) via POSIX `/dev/shm` lock-free ring buffers (`1 MiB` ring slots, `80 MiB` bulk slots for single-pass 8K prefill `all_reduce`), 128-byte cache-line alignment, `aclrtLaunchHostFunc` ACL graph capture, and ARMv8.2-A FP16 NEON vectorized reduction.
   - Uses CANN `aclrtMallocHost` pinned DMA bounce buffers (`11.83 GiB/s` vs `8.09 GiB/s` unpinned), per-rank local NUMA tmpfs page first-touch, and coalesced single-DMA H2D `all_gather`.
   - Reduces 130× `all_reduce` latency per decode step from `71.47 ms` (`0.550 ms/op`) to **`11.42 ms` (`0.088 ms/op`, 6.26× speedup)**.

2. **Full `W8A8_DYNAMIC` GDN + `lm_head` + `mtp.fc` Quantization & On-the-Fly INT8 `embed_tokens`**
   - [`scripts/quantize_gdn_w8a8.py`](scripts/quantize_gdn_w8a8.py): Parallel 9-worker offline converter quantizing all 48 `linear_attn` (GDN `in_proj_qkvz` + `out_proj`) layers, `lm_head`, and `mtp.fc` from FP16 to per-channel symmetric INT8 (`W8A8_DYNAMIC`).
   - [`shm_hccl/vocab_parallel_embedding_310p.py`](shm_hccl/vocab_parallel_embedding_310p.py): Quantizes `embed_tokens` on-the-fly into INT8 packed inside `float16` views compatible with `aclnnEmbedding` and eliminates redundant NZ weight copies.
   - [`shm_hccl/llm_base_proposer.py`](shm_hccl/llm_base_proposer.py): Shares `lm_head` between the main model and the MTP Drafter.
   - Reduces per-card NPU weight memory from `10.99 GiB` to **`6.73 GiB`** (saving **`4.26 GiB/card`**, **`17.04 GiB` total** across 4 cards) and expands KV Cache capacity to **`265,045` tokens** (`128K` context + concurrency).

3. **5-Step Divide-and-Conquer Lower-Triangular Solver for Prefill (`shm_hccl/chunk_gated_delta_rule_310p.py`)**
   - Replaces the 63-step serial Python loop in GDN WY representation with a numerically bounded 5-step recursive block solver ($T_{21} = T_{22} A_{21} T_{11}$), avoiding FP16 Cube overflow on slow-decay heads while accelerating long-context prefill.

4. **Zero-Sync Single-Collective Sampler & Dual-Socket NUMA Binding (`shm_hccl/sampler_310p_v2.py`, `llm_base_proposer_v2.py`, `cpu_binding_310p.py`)**
   - Collapses sharded `greedy_sample` from 2× `dim=-1` `all_gather` into 1× transpose-free `dim=0` `[B, 2]` collective across both MTP draft and target verification, fuses `bonus + target` greedy verification into a single collective, and replaces `rejection_greedy_sample_pytorch` with a static-shape sync-free tensor kernel (eliminating 5 NPU-to-CPU stream syncs per step).
   - Fixes `apply_top_k_top_p` fallback when `self.top_k is None` on `temperature > 0` (avoiding `topk(62080)` and `9 MB` cross-card gathers) and coalesces candidate `(val, idx)` gathers.
   - Fixes physical Card ID (`NPU1,3,4,6`) to logical ID (`0,1,2,3`) mapping in `cpu_binding_310p.py` and prevents cross-socket `extend_numa`, pinning `TP0/1` to `NUMA 0` (`CPU 0-31`) and `TP2/3` to `NUMA 1` (`CPU 32-63`) with `migratepages`.
   - Uses `num_speculative_tokens = 3` by default (`cudagraph_capture_sizes = [4, 8, 12, 16, 24, 32, 48, 64]`, `270,434` KV cache tokens/node; pass `5` to `scripts/s1_gdn_w8a8_opt.sh 5` for low-entropy extractive workloads). On real `/v1/chat/completions` coding and creative tasks (`temperature=0.3, reasoning_effort=medium`), `MTP=3` outperforms `MTP=5` by `8%–19%` (`24.41` vs `20.55 tok/s` on `21.4K` real repo code audit; `25.38` vs `23.11 tok/s` on `6.7K` C++20 generation; `20.03` vs `18.61 tok/s` on `6.6K` English creative fiction).

5. **DFlash2 Block-Diffusion Speculative Decoding, SHMv4 Partitioned Collectives & Hardened Async Pipeline (`dflash2_310p.py`, `shm_hccl_v4.cpp`, `model_runner_310p_v3.py`, `sampler_310p_v3.py`, `gdn_310_v2.py`, `layernorm_310p.py`, `patch_mamba_utils_310p_v2.py`)**
   - **Self-Contained FP16 FRACTAL_NZ DFlash2 Drafter (`shm_hccl/dflash2_310p.py`)**: Runs `incoai/Qwen3.8-27B-DFlash2` (`5` layers, `block_size=8` / `7` draft tokens, `W=2048` static ring-buffer KV cache with permutation-invariant position masking, `top_k=16` low-rank bigram `CandidateSelector`) with FP32 residual stream + power-of-2 scale absorption (`fc: 256×`, `o_proj: 64×`, `mlp_mid: 16×`, `down_proj: 64×`) to eliminate BF16→FP16 overflow, fused `npu_apply_rotary_pos_emb`, specialized 2-tap grouped conv, `b1_slot0` ACLGraph (`[1, 2, 4, 8]`) with post-replay stream sync, `cand_ids`/`scores` cloning, full row-0 padding for `num_reqs < graph_b`, and token-ID clamping.
   - **SHMv4 Partitioned Collectives (`shm_hccl/shm_hccl_v4.cpp`, `libshm_hccl_v4.so`)**: Adds 4-way 128-byte cache-line-aligned partitioned `ring_out` reduction (`SHM_HCCL_PART_REDUCE=1`). Production defaults disable `SHM_HCCL_ASYNC_EAGER=0` (avoiding eager-mode raw device-pointer lifetime hazards in `aclrtLaunchHostFunc`) and `SHM_HCCL_FP16_REDUCE=0` (keeping FP32 TP=4 accumulation for numerical stability).
   - **Hardened `--async-scheduling`, Mamba/GDN & Sampler Fallbacks**:
     - Uses a 32-slot persistent pinned H2D ring buffer (`_upload_1d_pinned_ring` / `_copy_snapshot_to_gpu_ring` in `model_runner_310p_v3.py`) to prevent `NPUCachingHostAllocator` use-after-free on transient pinned tensors during async DFlash2 ACLGraph replay, alongside pre-allocated pinned `AsyncGPUModelRunnerOutput` D2H rings and contiguous per-row `mrope_positions` H2D copies.
     - Fills padded `SpecDecoding` `optimistic_seq_lens_cpu` / `seq_lens` for dynamic batch ramps (`B=1→6→1`), guards `num_accepted_tokens` updates under `mamba_cache_mode == "align"` across 512-token Mamba boundaries, fixes `flat_cpu.is_pinned()` + synchronous H2D in `gdn_310_v2.py` and pinned checks in `patch_mamba_utils_310p_v2.py`, and precomputes `(1+w)` across 161 `AscendGemmaRMSNorm310` modules (`layernorm_310p.py`).
     - Fixes `sampler_310p_v3.py` for single-pass fused lossless `SparseDraftProbs` rejection sampling (`_has_active_logitsprocs_310p`) plus `enable_reduce_sample` fallback correctness: maps reduced-logits `greedy_sample` argmax indices back through `target_indices.gather` on `T=0` / mixed batches, and all-gathers sharded logits when `logprobs` are requested.
   - **Reusable Launcher & Multi-Node Rolling Deployer**: `scripts/s1_gdn_w8a8_dflash2.sh` (defaults: `--max-num-batched-tokens 4096`, `--gpu-memory-utilization 0.85`, `temperature=1.0`, `SHM_HCCL_PART_REDUCE=1`, `SHM_HCCL_ASYNC_EAGER=0`, `SHM_HCCL_FP16_REDUCE=0`), `scripts/deploy_dflash2_node.sh <ssh_host> [--port 8000]`, and `scripts/rolling_deploy_dflash2.sh <nodes...>`.

## DFlash2 + SHMv4 Performance (`ljsan2`, `TP=4`, Lossless `T > 0.3` / `T = 1.0`)

Measured on `ljsan2` against the lossless `MTP=3` (`s1_gdn_w8a8_opt.sh`) baseline (`~19.0 tok/s` at `T=1.0`, `~21.3 tok/s` at `T=0.6`; `20K` baseline from table below):

| Benchmark (`Qwen3.8-27B`, `TP=4`) | Sampling | Decode TPS | Step (ms) | Mean Acc (`tok/step`) | Speedup vs `MTP=3` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`bench_suite.py` Avg (`coding`/`reasoning`/`math`)** | `T=1.0` | **`35.77–39.24 tok/s`** (math peak **`61.60`**) | **`93.3 ms`** | `3.34–3.70` | **`1.88×–2.07×`** |
| **`bench_suite.py` Avg (`coding`/`reasoning`/`math`)** | `T=0.6` | **`32.99–37.59 tok/s`** | **`93.3 ms`** | `3.12–3.52` | **`1.55×–1.76×`** |
| **`bench_suite.py` Avg (`coding`/`reasoning`/`math`)** | `T=0.3` | **`34.20–39.07 tok/s`** | **`93.3 ms`** | `3.23–3.68` | — |
| **`bench_20k.py` Uncached (`20.4K` prompt, `TTFT=29.4s`)** | `T=1.0` | **`34.57 tok/s`** | `101.5 ms` | `3.59` | — |
| **`bench_20k.py` Prefix-Cached (`20.4K` prompt, `TTFT=1.74s`)** | `T=1.0` | **`35.51 tok/s`** | `101.6 ms` | `3.61` | — |
| **`bench_20k.py` Uncached (`20.4K` prompt, `TTFT=29.5s`)** | `T=0.3` | **`47.19 tok/s`** | `101.5 ms` | `4.83` | **`1.71×`** (vs `27.57`) |
| **`bench_20k.py` Prefix-Cached (`20.4K` prompt, `TTFT=1.76s`)** | `T=0.3` | **`35.59 tok/s`** | `101.4 ms` | `3.67` | **`1.71×`** (vs `20.77`) |
| **`verify_quality_and_perf.py` `B=4` Concurrent** | `T=1.0` | **`75.4–77.9 tok/s` agg** (`rep=0.000`) | — | — | — |
| **`verify_quality_and_perf.py` `preserve_thinking` Agent Loop** | `T=1.0` | **`33.4–36.7 tok/s`** (`echo=False`, `rep=0.000`) | — | — | **`1.76×–1.93×`** |

## Single-Stream Performance (`TP=4`, `20K` Context Benchmark — Legacy `MTP` Reference)

Measured via [`shm_hccl/bench_20k.py`](shm_hccl/bench_20k.py) (`~20,440` prompt tokens, `250` output tokens):

| Scenario (`~20.4K` Prompt) | Baseline (`MTP=3`) | Optimized (`MTP=4`) | Optimized (`MTP=5`) | Speedup |
| :--- | :---: | :---: | :---: | :---: |
| **20K Uncached Greedy (`t=0`)** | `25.83 tok/s` | `29.11 tok/s` | **`32.48 tok/s`** (peak `35.24`) | **`+25.7%`** |
| **20K Uncached Default (`t=0.3`)** | `27.57 tok/s` | `31.25 tok/s` | **`32.88 tok/s`** (peak `33.06`) | **`+19.3%`** |
| **20K Prefix-Cached Greedy (`t=0`)** | `26.26 tok/s` | `30.93 tok/s` | **`33.96 tok/s`** (peak `34.63`) | **`+29.3%`** |
| **20K Prefix-Cached Default (`t=0.3`)** | `20.77 tok/s` | `26.89 tok/s` | **`32.78 tok/s`** (peak `36.45`) | **`+57.8%`** |

## Long-Context Baseline Sweep (`TP=4`, `MTP=3`)

| Context Length | Prompt Tokens | TTFT (Cold) | Decode TPS (`MTP=3`) | Mean Acceptance (`tok/chunk`) |
| :--- | :---: | :---: | :---: | :---: |
| **4K** | 4,117 | `6.24 s` | **`24.78 tok/s`** | `2.78` |
| **32K** | 32,789 | `50.81 s` | **`21.22 tok/s`** | `2.63` |
| **64K** | 65,557 | `114.23 s` | **`19.57 tok/s`** | `2.70` |
| **100K** | 102,421 | `201.01 s` | **`19.18 tok/s`** | `2.94` |

## Directory Structure

- `shm_hccl/`: C++ shared-memory HCCL libraries (`shm_hccl_v2.cpp`, `shm_hccl_v4.cpp`, `libshm_hccl_v4.so`), self-contained DFlash2 proposer (`dflash2_310p.py`), zero-sync async runner (`model_runner_310p_v3.py`, `patch_mamba_utils_310p_v2.py`), fused lossless sparse rejection sampler (`sampler_310p_v3.py`), and 310P GDN/LayerNorm/Embedding/W8A8 operators (`gdn_310_v2.py`, `layernorm_310p.py`, `chunk_gated_delta_rule_310p.py`, `vocab_parallel_embedding_310p.py`).
- `scripts/s1_gdn_w8a8_dflash2.sh`, `scripts/deploy_dflash2_node.sh`, `scripts/rolling_deploy_dflash2.sh`: Reusable DFlash2 + SHMv4 production launcher (port `8000` default, `num_spec=7`, `temperature=1.0`), single-node deployer, and zero-downtime multi-node rolling deployer (`scripts/s1_gdn_w8a8_opt.sh` retained as `MTP=3` rollback).
- `scripts/bench_suite.py`, `scripts/verify_quality_and_perf.py`, `scripts/bench_20k.py`: Temperature-sweep decode benchmark, 5-check quality/tool-calling/concurrency/`preserve_thinking` verifier, and 20K uncached/cached long-context benchmark.
- `scripts/vllm_router.py`: 4-node session/prefix-affinity gateway router (`x-session-id` + message-prefix sticky routing with `load_bias` deprioritizing co-located CV nodes).
- `scripts/quantize_gdn_w8a8.py`: Parallel offline safetensors quantizer (`Qwen3.8-27B-w8a8-310p` -> `Qwen3.8-27B-w8a8-gdn-310p`).
- `model_config/`: Updated `quant_model_description.json`, `generation_config.json`, and `config.json`.
- `昇腾310P多卡vLLM部署与HCCL绕过实战指南.md`: Full technical guide and root-cause analysis.
