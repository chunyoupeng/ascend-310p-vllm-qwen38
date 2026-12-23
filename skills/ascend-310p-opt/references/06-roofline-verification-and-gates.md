# 06 — 310P3 Roofline / SOL%, Token-Forcing KL & 4-Tier Acceptance Gates

## 1. Empirical Roofline, STREAM MBU & SOL% (`scripts/roofline_310p.py`)

Measure empirical hardware ceilings first on an idle isolated card (`python3 scripts/roofline_310p.py --bench-hw --out hw_310p.json`), then generate the per-step memory/compute ledger (`python3 scripts/roofline_310p.py --report`):

- **Ascend 310P3 (`dav-m200`) single-card baseline**:
  - Theoretical HBM bandwidth: `204.8 GB/s`; empirical real-workload STREAM-effective HBM bandwidth: `~164 GB/s` (`~80%` of spec, grounded in Qwen3.8-27B v11/v12 reading `7.42 GB/card` of W8A8 weights in `45.2 ms` per decode step).
  - Theoretical Cube peak: `64 TFLOPS` FP16 / `128 TOPS` INT8; empirical INT8 GEMM on 20K prefill: `~2.57 s` for INT8 Cube projections across 64 layers.
- **Qwen3.8-27B v12 Decode (`B=1, Q=8`, `80.5 ms/step`, `42.8 tok/s`)**:
  - Weight HBM floor: `7.42 GB / 164 GB/s = 45.2 ms` (`56.1%` of wall time; `44.9%` theoretical MBU, `56.1%` STREAM MBU on weights alone).
  - Host-SHM comm + graph-switch bubbles: `~31–32 ms` (of which 138× `80 KiB` SHM AllReduce takes `15.6 ms` under `V11_LOCAL`).
  - **Roofline takeaway**: `B=1` short decode is split ~`56%` HBM weight wall + ~`19%` PCIe/SHM AllReduce + ~`25%` kernel/graph overhead; at `100K` context, `+1.64 GB` FP16 NZ64 KV adds `~12 ms` (`Quest Top-256` recovers `~8.4 ms/step`).

## 2. Token-Forcing Logprob Parity (`scripts/token_forcing_kl.py`)

Whenever modifying kernels, quantization, attention masks, or GDN recurrence, validate logprob parity on real prompt sequences (not just synthetic random-tensor cosine):

```bash
# 1. Capture golden reference prompt logprobs from baseline server
python3 scripts/token_forcing_kl.py dump \
  --base-url http://127.0.0.1:18004/v1 --model Qwen3.8-27B \
  --prompts prompts.jsonl --out ref_logprobs.jsonl

# 2. Compare candidate server against golden reference (computes k1_kl, k3_kl, top1_exact, nonfinite)
python3 scripts/token_forcing_kl.py compare \
  --ref ref_logprobs.jsonl \
  --cand-url http://127.0.0.1:18004/v1 --model Qwen3.8-27B \
  --max-k3-kl 0.05 --require-zero-nonfinite
```

- **`k3_kl`** (`mean(exp(logp_cand - logp_ref) - 1 - (logp_cand - logp_ref))`): Schulman unbiased non-negative KL estimator; catches subtle distribution shifts (such as the `in_proj_ba` `+2.71 nat` refusal shift) that pass synthetic cosine checks.

## 3. Four-Tier Real-Card Acceptance Gates

Never promote an optimization based on `/health` 200 or single-op microbenchmarks alone:

1. **Offline Gate (mandatory before SSH/silicon)**:
   - Python CPU unit tests (`264+` tests, including rational-number exhaustive speculative distribution proofs `test_v12_ddtree_rational.py`).
   - ARM64 C++ comm tests (`g++ -O3 -march=armv8.2-a+fp16 -fopenmp shm_hccl/test_v7_q8_team.cpp` & `test_v8_pipe.cpp` across `OMP_THREAD_LIMIT=1,4,10`).
2. **Tier 1 — Live Mapping & Log Audit**:
   - Inspect `/proc/<pid>/maps` on all 4 TP ranks to confirm exact `.so` paths and SHA256 (no stale copies shadowing from `lab/`).
   - Confirm `0` `ERROR`/`Traceback`, `0` `halfstate rejected`, and expected graph/kernel capture markers on all 4 ranks.
3. **Tier 2 — Thermal-Controlled Cold TTFT & Bit-Exact Parity**:
   - Cool all 4 cards below `60°C` (`80–83°C` causes `200–320 ms` throttling).
   - Measure 3 salted cold 20K runs from HTTP POST to **first non-empty `delta.content`** (never HTTP headers or empty SSE frames), verifying `prefix_cache_hit == 0` and `preemptions == 0`.
   - Verify 6/6 short-prompt SHA256, step counts, and per-position acceptance counts (for lossless kernel/comm changes).
4. **Tier 3 & Tier 4 — Isolation, Concurrency, Multi-Turn & Cross-Node Reproduction**:
   - Multi-salt & prefix-edit isolation (`check_v5_prefix_isolation.py`, zero cross-salt false hits).
   - 20K/30K 3-point recall + reverse follow-up, `6K/20K + 4` mixed runs, `B=16` staggered `0/35/120 ms` concurrency (`288/288`), multi-turn 30K+`~2.4K` unaligned Agent rolling benchmark, and `verify_27b_deep_quality.py` `7/7`.
   - Independently reproduce on **two distinct nodes** (e.g., `ljsan4` + `ljsan2`) and archive raw JSONL + SHA256 before merging.

## 4. Documented Falsified Dead Ends (Do Not Retry Without Architecture Change)

- `v6_block_verify` (single-chain linear block verify)
- `QWEN38_V9_LOOKAHEAD=1` (`+250 ms` regression)
- `QWEN38_V11_EARLY_AR=1` (side-stream early AR had zero net TTFT win)
- `QWEN38_V11_DENSE_NZ_DOWN=1`
- `SHM_HCCL_Q8_EARLY_TEAM`
- `aclrtHostRegisterV2` direct DMA over `/dev/shm` (`3.421 -> 6.955 ms` regression at 2048 rows)
- Replacing custom prefill/split-KV kernels with stock `PFA`, `ATB Prefix`, or stock SplitFuse v2 quantized KV
