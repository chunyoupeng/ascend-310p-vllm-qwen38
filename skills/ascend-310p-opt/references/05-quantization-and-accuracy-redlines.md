# 05 — Selective W8A8 Quantization & Accuracy Redlines on 310P3

## 1. Non-Negotiable Precision Redlines

1. **NEVER INT8-quantize GDN 16-channel `in_proj_ba` (`QWEN4_GDN_MERGE_BA=0`)**:
   - Merging/quantizing GDN decay/update gate `in_proj_ba` into `in_proj_qkvz` passes synthetic 64-step cosine similarity (`0.999985`) and saves only `0.18–0.28 ms/step`, yet in real 4-card E2E shifts token-0 logprobs on Chinese tool calling by **+2.71 nats** (refusal token jumps `-3.781 -> -1.075`), causing spurious tool-call refusal hallucinations. Always keep `in_proj_ba` in **FP16**.
2. **NEVER quantize DFlash2 `qkv_proj` or `kernel_projection` or `CandidateSelector`**:
   - Measured cosine degradation: `qkv_proj` drops to `0.929`, `kernel_projection` drops to `0.967`. Safe modes are `QWEN38_DFLASH2_W8A8_MODE=fp16` (`cos=0.99993`, default) or `mlp`-only W8A8 (`cos=0.9966`; target distribution remains strictly lossless under `SparseDraftProbs` rejection).
3. **Keep TP=4 AllReduce in FP32 (`SHM_HCCL_FP16_REDUCE=0`)**:
   - FP16 cross-card reduction introduces drift across 64 layers; pairwise FP32 NEON reduction maintains bit-exact parity.
4. **Keep KV cache & online softmax accumulators in FP16 / FP32**:
   - On Qwen3.8-27B, `W8A8_DYNAMIC` (`FRACTAL_NZ` fmt=29) covers 64L dense + 48L GDN (`in_proj_qkvz`, `out_proj`) + `lm_head` + `mtp.fc` + on-the-fly INT8 `embed_tokens`, cutting weight HBM from `10.99 -> 6.73 GiB/card` (`-17.04 GiB` across TP=4) while preserving `204,800` context.
   - On Qwen4-35B-A3B, keep routed/MTP experts + online-converted `shared_expert/gdn(except ba)/qsa` in W8A8_DYNAMIC, keep `in_proj_ba`/HC/visual/KV/20.5B host-offloaded PLE in FP16.

## 2. Empirical `dav-m200` Latency Ceilings for Sub-8-Bit Quantization

Do not assume lower bit-width means lower latency on `dav-m200` (which lacks hardware `INT4->INT8` MTE/Cube unpack and vector bit-shift instructions):

| Candidate | Memory Saving | Real 310P3 Microbench vs Native | Production Verdict |
|---|---|---|---|
| **Group-128 MLP `W4A8`** (`v5_mm.cpp`, 3-stage double-buffered unpack) | `-2.14 GB/card` (`28 -> 21.54 GB` total) | `gate_up 354.35 us` / `down 183.05 us` vs native W8A8 `265.73 / 143.95 us` (**`0.78–0.80×`** speed) | Default **`QWEN38_MLP_W4A8=0`**; opt-in only when HBM capacity is the hard wall. |
| **Native `INT8 KV`** (`v4_attention_split.cpp`, UB dequant) | Doubles KV cap (`245K -> ~480K`) | `100K` single-layer `1,195.6 us` vs native FP16 `919.3 us` (**`0.77×`** speed) | Default **`QWEN38_SPLIT_KV_INT8=0`**; use lossless-weight **`Quest Top-256`** (`565.3 us`, **`1.63×`**) for `<= 245K`. |
| **Draft `lm_head` 48K vocab prune** | Cuts 7-row draft head `2.245 -> 0.613 ms` | Hidden by `QWEN38_ASYNC_DFLASH2=1` (`79.45 -> 79.65 ms` E2E), drops acceptance `3.31 -> 2.60` (`-22.8%` TPS) | Default **`QWEN38_DFLASH2_VOCAB_PRUNE=0`**. |

## 3. Production Sampling & Official Capability Alignment

- **Never use greedy (`T=0`) as a proxy for production throughput**: Always benchmark `T=0.6, top_p=0.95, top_k=20`, plain `T=0.6`, and `T=1.0` alongside `T=0`. Sampling bugs (like `RejectionSampler310V2` 0% accept or missing `npu_top_k_top_p`) are completely invisible under greedy decoding.
- **Official GPQA Diamond quantization audit (`qwen38_v2/eval/eval_gpqa_diamond.py`)**:
  - Protocol: 198 questions, official Thinking sampling (`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`, `reasoning_effort=xhigh`).
  - **Critical `max_tokens` rule**: Always set `--max-tokens 131072` (never `65536`, which truncates long reasoning chains and causes a fake `-3.5 pp` drop).
  - Verified Qwen3.8-27B W8A8 310P3 result: **`174/198 = 87.88%`** (Wilson 95% CI `[82.60%, 91.72%]` vs official BF16 `89.2%`, within noise, zero truncation).
  - Run long remote evals detached via `setsid nohup python3 -u ... </dev/null >/tmp/eval.log 2>&1 &` so SSH disconnect `BrokenPipeError` cannot silently kill worker threads; poll with bracket-escaped `pgrep -f "[e]val_gpqa_diamond.py"`.
