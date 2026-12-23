# Qwen4-35B-A3B (`qwen4_exp`) on Ascend 310P3 (4× Atlas 300I Pro, TP=4)

Production Sprint v4 ALL-IN inference stack for **`Qwen/Qwen4-35B-A3B`** (`Qwen4MoeForConditionalGeneration` / `qwen4_exp`: 30 GDN + 10 QSA + 256-expert top-8 MoE + Hyper-Connections + 20.5B 3-gram PLE + MTP=3) on **4× Ascend 310P3** (Kunpeng-920 ARM64, no hardware BF16/FP8/Triton/PCIe P2P) running `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` (CANN `9.3.0`).

## Verified Sprint v4 ALL-IN Benchmarks (4× 310P3, 128K Context, `T=0.6`)

Default production configuration in `scripts/run_qwen4_35b_a3b_310p.sh`: `MAX_MODEL_LEN=131072`, `GPU_MEMORY_UTILIZATION=0.90`, `KV_CACHE_MEMORY=5376M` (`~145K` KV capacity in `~19.2 / 21.5 GB` peak HBM per card), `ENABLE_MTP=1 NUM_SPEC=3`, `ENABLE_PREFIX_CACHING=1`, `libshm_hccl_v7.so`, and all **5 native `dav-m200` Ascend C++ libraries** (`15,841` LOC total).

| Stage / Workload (`TP=4`) | Sampling | Single-Stream (`B=1`) | Aggregate / Latency | Quality & Parity |
|---|---|---:|---:|---|
| Stage 1: Eager baseline (`MTP=0`) | `T=0` | `1.46 tok/s` | `6.0 tok/s` (`B=4`) | 6/6 smoke PASS |
| Stage 2: `FULL_DECODE_ONLY` ACLGraph | `T=0` | `5.25 -> 7.30 tok/s` | `22.2` (`B=4`) / `39.6` (`B=9`) | Zero `\ufffd`, 8.2K needle 8/8 |
| **Sprint v4 ALL-IN (1204 MTP)** | **`T=0.6, p=0.95, k=20`** | **`45.37–45.97 tok/s`** (`54.4 ms/step`) | **`106.2–107.3 tok/s`** (`B=4`, `73.4 ms/step`) | Parity with greedy (`45.6 tok/s`); plain `T=0.6`: `44.93 tok/s` |
| **Sprint v4 + `1207` MTP Refresh** | **`T=0.6, p=0.95, k=20`** | **`41.8–59.4 tok/s`** (`code_py 59.43`, `acc 76.1%`) | **`90.4–107.3 tok/s`** (`B=4`) | 10/10 `bench_mtp_ljsan1.py` PASS; 4-node seed=42 bit-identical `acc=77.1%` (`56.1–60.4 tok/s`) |
| **Long-Context `B=1` (`32K`) / `B=4` (`9.3K`)** | `T=0.6` | **`39.8–46.6 tok/s`** (`32K`) | **`99.47 tok/s`** (`9.3K B=4`) | 4/4 needle hits, zero CoW cross-request contamination |
| **Cold Prefill (`37K` / `74K`)** | — | `983 / 963 pf tok/s` | **`37.60 s`** (`-13.6%`) / **`76.64 s`** (`-15.7%`) | `QWEN4_PREFILL_QSA_CUBE4=1` + `GDN_FWD_ASCENDC=1` |
| **Warm Multi-Turn Prefix Cache (`8K / 32K / 110.5K`)** | — | — | **`0.80 s` (`11.0×`) / `1.48 s` (`22.8×`) / `2.28 s` (`87.9×`)** | `110.5K` `200.4 s -> 2.28 s` at `99.6%` hit (`PR #24705` CoW fix) |

## Five Native Ascend C++ Libraries (`qwen4/csrc/`, 15,841 LOC)

Built via `bash qwen4/csrc/build_all_310p.sh` (`bisheng -xcce --cce-aicore-arch=dav-m200`):

- **`qsa_ascendc_310p.cpp` (4,742 LOC)**: UB-resident QSA Sparse Attention, Cube grouped-K compressed block indexer (`QWEN4_QSA_IDX_GROUPED_K=1`), fused QSA metadata/RoPE, single-node ACLGraph dispatch.
- **`prefill_ascendc_310p.cpp` (4,731 LOC)**: Prefill QSA Cube4 (`QWEN4_PREFILL_QSA_CUBE4=1`), 8-core `ReLU + sum + RpSort16/MrgSort4` Top-512 indexer, GDN `wy_prep`, 4×16×16 FP32 `solve_tril`, and fused GDN FwdHO.
- **`hc_ascendc_310p.cpp` (2,636 LOC)**: Single-launch UB-resident Hyper-Connection fusion (`hc_combine_norm`, `hc_gate_mix`, `hc_silu`) with FP32 accumulation, MTE2/MTE3 double buffering, and W8A8 input fusion (`QWEN4_HC_W8A8_FUSE=1`).
- **`moe_gdn_ascendc_310p.cpp` (2,620 LOC)**: Fused MoE top-8 routing + counting sort + scatter + cumsum, hybrid shared-expert Cube/overlap (`QWEN4_MOE_SHARED_CUBE=1`, `QWEN4_MOE_SHARED_OVERLAP=1`), GDN post-conv/gated-RMSNorm, and PLE gating.
- **`sampling_ascendc_310p.cpp` (1,112 LOC)**: Zero-D2H-sync TP-sharded non-greedy sampling (`T=0.6, top_p=0.95, top_k=20`) + exact Leviathan probabilistic MTP rejection + async MTP step-0 input update (`<= 1.4e-7` parity).

## Directory Structure

- `infra/`: `pull_image_310p.sh`, `fast_dl_qwen4.py`, `quantize_qwen4_w8a8.py` (selective `W8A8_DYNAMIC` for routed/MTP experts + online W8A8 for `shared_expert,gdn,qsa`, keeping `in_proj_ba`, HC, vision, KV, and 20.5B host-offloaded PLE in FP16; `80.89 GB` across 33 shards).
- `patches/`: `sitecustomize.py` / `register_qwen4_310p.py`, `shm_hccl_v034_patch.py`, `hc_310p.py`, `ple_310p.py` (`aclrtLaunchHostFunc` + `np.take` `21 us` host PLE lookup), `qsa_310p.py`, `mtp_qwen4_310p.py` (3-stage ACLGraph + Async MTP), `sharded_sampling_310p.py`, `prefix_cache_310p.py`, `runtime_opt_310p.py`, `qwen4_frontend_310p.py` (944-token UTF-8 streaming buffer + tool-call parser).
- `scripts/`: `run_qwen4_35b_a3b_310p.sh` (Sprint v4 default launcher), `deploy_and_verify_310p.sh`, `rolling_update_model_shards.sh` (zero-loss MTP shard refresh), `smoke_test_qwen4.py`, `tunnel_qwen4_local.sh`.
- `tests/`: Unit & numerical parity suites (`test_qsa_310p.py`, `test_moe_gdn_310p.py`, `test_hc_w8a8_fuse_310p.py`, `test_async_mtp_sampling_310p.py`, `test_gdn_prefill_fwd_310p.py`), UTF-8 tokenizer audit (`audit_tokenizer_utf8_310p.py`), and E2E quality/long-context suites (`verify_qwen4_quality_and_encoding.py`, `slice1..4`, `bench_long_ctx_128k_310p.py`, `bench_prefix_cache_310p.py`, `bench_mtp_ljsan1.py`).

## Verified 310P3 Redlines & Upstream Bugs Fixed

1. **NEVER INT8-quantize GDN 16-ch `in_proj_ba` (`QWEN4_GDN_MERGE_BA=0`)**: Merging/quantizing `in_proj_ba` into `in_proj_qkvz` passes 64-step synthetic cosine (`0.999985`) yet shifts real 4-card Chinese tool-call token-0 logprobs by **`+2.71 nats`** (`-3.781 -> -1.075`), triggering spurious refusal hallucinations. Keep `in_proj_ba` in FP16.
2. **`RejectionSampler310V2` 0% MTP acceptance at `T > 0` (`v0.34.0rc1-310p`)**: `_prepare_token_inputs_cpu` zeroes `input_ids_cpu` every step while writing draft IDs only to NPU, causing `0.0%` random-sampling MTP acceptance; additionally `NPU_TOP_K_TOP_P` was omitted from 310P `hardware_profile.py` (`+14.1 ms/step` PyTorch sort). Fixed in `patches/sharded_sampling_310p.py` + `csrc/sampling_ascendc_310p.cpp`.
3. **Prefix Caching CoW slab dedup & Mamba align-mode bugs (`vllm-ascend#24705`)**: `_copy_kv_cache_blocks_310p` deduplicated on `data_ptr()` without `storage_offset()`, skipping CoW on shared-slab QSA layers and corrupting cyclic swaps; `NPUWorker310` also ignored `--kv-cache-memory-bytes`. Fixed in `patches/prefix_cache_310p.py`.
4. **`profile_run` uninitialized `torch.empty` NaN (`RmsNorm retCode=0x26`)**: Under online W8A8 + ViT warmup, skipped dummy-run outputs inherit FP16 NaN bit patterns from recycled allocator pages and crash `eagle_head` `RmsNorm`. Fixed in `patches/runtime_opt_310p.py` by zeroing dummy hidden states and registering an opaque `PrivateUse1` W8A8 custom op.
5. **310P3 hardware traps**: Sub-32B contiguous `.copy_()` overwrites up to 31 trailing bytes; GDN vendor ops ignore `as_strided` `stride(0)`; `aclrtLaunchHostFunc` callbacks lack `InferenceMode` TLS; 2D fancy indexing falls back to AICPU (~10× slower than 1D `as_strided + index_select`). See `../skills/ascend-310p-opt/` for the full reference cards.

## Quick Build & Launch

```bash
# 1. Build all 5 dav-m200 Ascend C++ libraries inside the v0.34.0rc1-310p container
bash qwen4/csrc/build_all_310p.sh

# 2. Launch Sprint v4 ALL-IN (128K context, Prefix Caching, Async MTP=3) on isolated port
ENFORCE_EAGER=0 ENABLE_MTP=1 NUM_SPEC=3 PORT=18004 \
  bash qwen4/scripts/run_qwen4_35b_a3b_310p.sh

# 3. Verify smoke + production T=0.6 MTP acceptance & throughput
python3 qwen4/scripts/smoke_test_qwen4.py --base-url http://127.0.0.1:18004
python3 qwen4/tests/bench_mtp_ljsan1.py --base-url http://127.0.0.1:18004/v1
```
