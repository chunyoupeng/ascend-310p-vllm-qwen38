# Ascend 310P3 Multi-Card Production vLLM Inference Suite (`ascend-310p-vllm-qwen38`)

Production multi-card (`TP=4`) vLLM serving suite for **Qwen3.8-27B** (Sprint v12, 204.8K context) and **Qwen4-35B-A3B / `qwen4_exp`** (Sprint v4, 128K context) on **4× Atlas 300I Pro (Ascend 310P3, 21.5 GB/card, `dav-m200`)** + dual-socket **Kunpeng-920** (64-core ARM64) running `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` (CANN `9.3.0`).

Unlike Ascend 910B/910C, 310P3 has **8 AI Cores, 256 KB UB, no hardware BF16/FP8, no Triton-Ascend, and no PCIe P2P DMA**. This repository overcomes every constraint with **~30K LOC of hand-written `dav-m200` Ascend C++ kernels (including 12 files of custom Cube `Mmad` + Vector pipelines)**, **~11K LOC of lock-free Host-SHM NEON/OpenMP collectives**, full vLLM production serving (continuous batching, PagedAttention, Prefix Caching + CoW fixes, lossless DFlash2/MTP speculative decoding, multi-node prefix-affinity routing), and a 4-tier silicon acceptance pipeline.

## Headline Results (4× Ascend 310P3, TP=4, Production `T >= 0.6`)

### 1. Qwen3.8-27B (64L Hybrid: 48 GDN + 16 Full-Attn, 204,800 Context, DFlash2 `1+7`)

| Workload / Gate | Legacy / Baseline | Current v12 (`ljsan4` / `ljsan2`) | Gain & Verification |
|---|---:|---:|---|
| **20K Cold TTFT** (`20,000` tok, `T=0.6`, `<60°C`, 3-run median) | `22.388 s` (`v5`) / `9.994 s` (`v11-D`) | **`9.458 s`** / **`9.515 s`** (`9.395 s` prefill) | **`2.37×` vs `v5`** (`-536 ms` vs `v11-D`), `0` cache hit, 204.8K cap intact |
| **Multi-Turn Agent Incremental TTFT** (`30K` hist + `~2.4K` unaligned) | `2.391 s` (`v11-D`) | **`1.785 s`** / **`1.779 s`** | **`1.34×`**, 12/12 auth-code recall |
| **Multi-Turn 64-Slot Draft Pool Restore** | `0.89%` live (`0.0%` bench) | **`100.0%`** (`356/356`, `0` miss) | `640 MiB/rank` pinned DRAM LRU, `2.3 ms` H2D restore |
| **Short Decode (`B=1`, `T=0.6, p=0.95, k=20`)** | `26.32 tok/s` (`v0.23`) | **`42.2–44.1 tok/s`** (`80.5 ms/step`) | **`1.63×`**, 6/6 SHA256 & step-count bit-exact vs anchor |
| **Concurrent Pure Decode (`B=1 / B=2 / B=4`)** | `~90 tok/s` (`B=4` fallback) | **`65.9 / 100.9 / 161.9 tok/s`** (code) · `101.0` (prose) | **`2.41×–2.46×`** via `M=[8,16,32]` dual graphs + `512 KiB` SHM |
| **100K Long-Context Decode (`99,988` tok)** | `92.60 ms/step` (dense KV) | **`84.17 / 84.83 ms/step`** (`40.5 tok/s`) | **`-9.1%`** via lossless-weight `Quest Top-256`, 100K 3-needle `100%` |
| **Structured `SuffixDecoding` (opt-in)** | `~42 tok/s` | **`96.3–102.5 tok/s`** (`7.66 tok/draft`) | **`2.3×–2.4×`** lossless Leviathan rejection (`QWEN38_SUFFIX_DECODING=1`) |
| **Host-DRAM `HiCache` 20K Restore (`350.7 MiB/card`)** | `9.99 s` cold recompute | **`57.99 ms`** contig / **`64.94 ms`** 312-page random | **`146×–163×`** vs cold prefill (`5.27–5.91 GiB/s`, `max_diff=0.0`) |
| **Official GPQA Diamond (198/198, `xhigh`, `max_tokens=131072`)** | Official BF16 `89.2%` | **`87.88%`** (`174/198`, 95% CI `[82.6%, 91.7%]`) | Zero measurable W8A8 accuracy loss, `0` truncations |

### 2. Qwen4-35B-A3B (`qwen4_exp`: 30 GDN + 10 QSA + 256-Expert MoE + 20.5B PLE, 128K Context, MTP=3)

| Workload (Sprint v4 ALL-IN, `1207` MTP weights) | Stage 1 Eager Baseline | Sprint v4 Production | Notes |
|---|---:|---:|---|
| **`B=1` Decode (`T=0.6, top_p=0.95, top_k=20`)** | `1.46 tok/s` | **`45.4–59.4 tok/s`** (`54.4 ms/step`, `acc 64.9–76.1%`) | Parity with greedy (`45.6 tok/s`); fixed `RejectionSampler310V2` `T>0` bug |
| **`B=4` Concurrent Decode (`T=0.6`)** | `6.0 tok/s` | **`106.2–107.3 tok/s`** agg (`31.7–33.6/stream`) | `9.3K` long-ctx `B=4`: `99.5 tok/s`, 4/4 needle, zero CoW leak |
| **Warm Multi-Turn Prefix Cache (`110.5K`, `99.6%` hit)** | `200.4 s` cold | **`2.28 s`** (`8K`: `0.80 s`, `32K`: `1.48 s`) | **`87.9×`** (`10×–88×`); fixed CoW slab dedup bug (`vllm-ascend#24705`) |

See [`qwen4/README.md`](qwen4/README.md) for the full Qwen4 architecture, kernel stack, and 310P3 redlines.

## Empirical 310P3 Roofline & SOL% Ledger

Generated via `python3 scripts/roofline_310p.py --report` (single-card 310P3 ceilings: `204.8 GB/s` spec / `164.0 GB/s` STREAM-effective HBM, `64 TF/s` FP16 / `128 TOPS` INT8 Cube, `11.83 GiB/s` pinned host DMA):

| Workload | Wall (ms) | Throughput | HBM/card | Bound (AI) | STREAM MBU% | Emp MFU% | Silicon Floor | SHM AR | Bubble | Silicon SOL% | System SOL% |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen38-v12-b1-short` (`Q=8`) | `80.50` | `42.9 tok/s` | `7.45 GB` | memory (`15.9`) | `56.4%` | `1.5%` | `45.43 ms` | `15.61 ms` | `19.47 ms` | `56.4%` | **`75.8%`** |
| `qwen38-v12-b1-100k-quest` | `84.17` | `40.5 tok/s` | `7.74 GB` | memory (`15.7`) | `56.1%` | `1.5%` | `47.19 ms` | `15.61 ms` | `21.38 ms` | `56.1%` | **`74.6%`** |
| `qwen38-v12-b4-code` (`M=32`) | `102.00` | `161.9 tok/s` | `7.54 GB` | memory (`63.0`) | `45.1%` | `4.8%` | `45.98 ms` | `34.45 ms` | `21.57 ms` | `45.1%` | **`78.8%`** |
| `qwen38-v12-20k-prefill` | `9394.80` | `2128.8 tok/s` | `39.07 GB` | compute (`7054`) | `2.5%` | `30.6%` | `2870.8 ms` | `1950.0 ms` | `4574.0 ms` | `30.6%` | **`51.3%`** |
| `qwen4-v4-b1-decode` (`Q=4`) | `54.50` | `54.1 tok/s` | `1.20 GB` | memory (`8.0`) | `13.4%` | `0.2%` | `7.32 ms` | `9.50 ms` | `37.68 ms` | `13.4%` | **`30.9%`** |

## Core Engineering Pillars

1. **Hand-Written `dav-m200` Cube+Vector Ascend C++ Kernels (~30K LOC across 12 Cube `Mmad` files + pure-Vector fusion)**:
   - `qwen38_v2/csrc/` (13,945 LOC): `v5_mm.cpp` (W8A8 `FRACTAL_NZ` `M=[8,16,32]` + experimental 3-stage W4A8), `v11_attention_prefill.cpp` & `v4_attention_split.cpp` (full-custom NZ64 paged FlashAttention + `Quest Top-256` page-envelope sparsity), `gdn_27b_ascendc_310p.cpp` & `v11_ho.cpp` (L1-resident `H[128,128]` Cube `Mmad` FwdHO + mid-chunk Mamba checkpoints + UB parent-state stack), `v11_solve64.cpp` (single-core 64×64 FP32 triangular solver), `v11_qbm.cpp` (`aclopCompileAndExecute("QuantBatchMatmulV3")` zero-`TransData` NZ29), `dense_attn_27b_ascendc_310p.cpp` & `v11_dense4.cpp`, `dflash2_sampling_ascendc_310p.cpp` (2,997 LOC: `CandidateSelector` walk + zero-D2H-sync lossless `SparseDraftProbs` rejection sampling).
   - `qwen4/csrc/` (15,841 LOC): `qsa_ascendc_310p.cpp`, `prefill_ascendc_310p.cpp` (QSA Cube4 + GDN-HO), `moe_gdn_ascendc_310p.cpp`, `hc_ascendc_310p.cpp`, `sampling_ascendc_310p.cpp`.
2. **Lock-Free Host-SHM Collectives (`shm_hccl/shm_hccl_v7.cpp` & `shm_hccl_v8.cpp`)**:
   - Bypasses 310P3 lack of PCIe P2P (`drv_devmm_host.ko ret=-14` / SDMA `507013`) via POSIX `/dev/shm` lock-free rings, `aclrtMallocHost` pinned bounce DMA (`11.83 GiB/s`), `512 KiB` small-packet pinned slots, `V11_LOCAL` (skip local `1/4` copy + ARMv8.2-A NEON FP32 reduction + `STNP` non-temporal stores), tiled `SHM_HCCL_V8_MIN_ROWS=512` prefill overlap, and Kunpeng-920 NUMA + 724 MSI IRQ isolation (`qwen38_v2/scripts/bind_310p_irq.sh`). Cuts 138× decode AllReduce from `71.47 ms` to `15.61 ms` (`80 KiB`).
3. **Production Serving & Multi-Node Gateway**:
   - 4-node cluster (`ljsan1–4`) behind prefix-affinity spillover router `scripts/vllm_router.py` (multi-node warmed prefix sets, idle-node spillover, header-session `json.loads` short-circuit, co-located CV `load_bias`), `LongPrefillScheduler` pure-decode concurrency unlock, mid-chunk checkpoint with multimodal encoder overlap guard (`v7_long_prefill.py`), and `--prefix-cache-retention-interval 512`.

## Quick Start: Progressive 310P3 Skill, Verification & Regression

Drop the progressive-disclosure Ascend 310P3 optimization playbook (`skills/ascend-310p-opt/SKILL.md` + 6 on-demand reference cards) into any coding agent workspace:

```bash
cp -r skills/ascend-310p-opt /path/to/your-project/.claude/skills/
```

Run offline CPU regression (router, Roofline/KL verifier, 92 Qwen3.8 test suites, SHM benchmarks — **270+ tests**):

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python 3.12 \
  --with numpy --with torch --with pytest --with safetensors --with aiohttp \
  python -m pytest -q -p no:cacheprovider \
  scripts/test_vllm_router.py scripts/test_roofline_and_kl.py \
  qwen38_v2/tests shm_hccl/test_bench_v7_large.py shm_hccl/test_bench_v8_dma.py \
  --ignore=qwen38_v2/tests/test_gdn_27b_ascendc.py \
  --ignore=qwen38_v2/tests/test_dense_attn_27b_ascendc.py \
  --ignore=qwen38_v2/tests/test_dflash2_opt_27b.py
```

Run 310P3 Roofline ledger or Token-Forcing Logprob Parity (`k3_kl`) gate:

```bash
python3 scripts/roofline_310p.py --report
# On an idle 310P3 container: python3 scripts/roofline_310p.py --bench-hw --out hw_310p.json

python3 scripts/token_forcing_kl.py dump \
  --base-url http://127.0.0.1:18004/v1 --model Qwen3.8-27B \
  --prompts prompts.jsonl --out ref_logprobs.jsonl
python3 scripts/token_forcing_kl.py compare \
  --ref ref_logprobs.jsonl --cand-url http://127.0.0.1:18004/v1 \
  --model Qwen3.8-27B --max-k3-kl 0.05 --require-zero-nonfinite
```

## Repository Map (Active vs. Archived)

- **`qwen38_v2/`** *(Active Production v12)*: `csrc/` (Ascend C++ kernels), `patches/` (vLLM v0.34 hooks, DFlash2, 64-slot draft pool, `SuffixDecoding`, `HiCache`, mid-chunk ckpt), `scripts/` (v12 build/launch/IRQ binding), `eval/` (GPQA Diamond harness), `tests/` (92 unit/parity/QA suites), and full sprint logs (`SPRINT_V12.md` is the latest v12 anchor; `SPRINT_V4.md`–`SPRINT_V11.md` & `V11_*.md` document the full progression).
- **`qwen4/`** *(Active Sprint v4)*: Complete Qwen4-35B-A3B (`qwen4_exp`) stack — `csrc/`, `patches/`, `infra/`, `scripts/`, `tests/`, and `qwen4/README.md`.
- **`shm_hccl/`**: Active production comms are `shm_hccl_v7.cpp` + `shm_hccl_v8.cpp` (`libcomm_v12.so`, `build_shm.sh`, `test_v7_q8_team.cpp`, `test_v8_pipe.cpp`); `shm_hccl.cpp` and `shm_hccl_v2..v6.cpp` are retained as historical reference/rollback implementations.
- **`scripts/`**: Active gateway & verification tools (`vllm_router.py`, `test_vllm_router.py`, `roofline_310p.py`, `token_forcing_kl.py`, `test_roofline_and_kl.py`, `quantize_gdn_w8a8.py`); `s1_gdn_w8a8*.sh` and `deploy_dflash2_node.sh` are retained for legacy `v0.23` rollback.
- **`skills/ascend-310p-opt/`**: Reusable progressive-disclosure Ascend 310P3 optimization skill (`SKILL.md` + 6 reference cards).
- **`HANDOFF_V12_SWARM.md` / `昇腾310P多卡vLLM部署与HCCL绕过实战指南.md`**: Operational SOP, 4-tier acceptance checklist, and deep-dive Chinese deployment guide.
