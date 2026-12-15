# V11 full-attention experiment (opt-in only)

The first table is **v9/P**, not v10/Y. Rank 0 `op_summary_20261215010146.csv`, all 16 layers per block (including the 16th layer, unlike the 75 interior cycles). The Y patch splits gate/output projection after attention, not QKV/RoPE/FA/cache writes. The final two Q8 decode iterations are excluded from the table. Durations are per-layer means in ms; `V` and `MAC` are overlapping per-core PMU times, not additive.

|Q|KV|FA/PA|V|MAC|causal effective TF/s|RoPE|cache|Q ND→NZ|O NZ→ND|gate|
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
|4096|4096|7.177|5.279|.740|7.18|1.718|.158|.185|.166|.591|
|4096|8192|24.130|21.096|2.872|6.41|1.717|.158|.184|.140|.590|
|4096|12288|35.753|31.322|4.307|7.21|1.717|.158|.184|.134|.591|
|4096|16384|47.375|41.548|5.743|7.62|1.717|.158|.184|.130|.591|
|3584|19968|50.266|44.123|6.125|7.96|1.503|.142|.150|.096|.520|
|32|20000|.712|.608|.077|5.52|.017|.004|.006|.008|.010|

* Static RoPE/gate have `N/A` shapes in CSV. Inferred from kernels: FP16 ND `[Q,3584]` (six interleaved Q/gate heads + K,V) → ND Q/gate `[Q,1536]`, K/V `[Q,256]` each; FP16 ND attention/gate `[Q,1536]` → INT8 projection input + FP32 dynamic scales. The 134.490/46.430 ms file-wide totals include 32 Q8 calls each. Large blocks: scalar ratios .912/.936 vs vector .487/.788. Batched Q/K normalization across seven heads may attack scalar overhead, but even zero cost can't cover 0.2 s. Don't change reductions or MRoPE to pursue this first.
* `ReshapeAndCacheNzKernel`: K,V FP16 ND `[Q,1,256]`, slots INT32 ND `[Q]`, updates FP16 FRACTAL_NZ `[4096,16,64,16]` each. Q/O converted between FP16 ND `[1,Q,1536]` and NZ `[1,96,Q,16]`. Block 1 also converts K and V ND `[1,4096,256]` → NZ `[1,16,4096,16]` (~.029 ms each). `UnpadFlashAttentionNzEncoderKernel` uses these Q/K/V and FP16 NZ mask `[1,128,2048,16]`. `PagedAttentionDecoderNzMaskKernel` uses NZ Q and both paged caches, INT32 ND table `[1,3200]` and length `[1]`, FP16 ND mask `[2048,2048]`. Both output NZ, all eight cores. Host query lengths not exposed as a PA device tensor.
* Causal work = `4×6×256×Q×(KV−(Q−1)/2)` FLOPs. MAC doubling from 8192 to 16384 KV at fixed Q is consistent with full rectangles, whereas block 1 MAC is close to a causal triangle. PA vector/active = .935, MAC/active = .127–.130, MTE2/active = .129–.136. Encoder vector/active = .970. CSV `cube_utilization` numerically matches `aicore_time / task_duration`; not percent of theoretical TFLOPS. Simply replacing PA with encoder at 7.18 causal TF/s would take ~2.73 s. Even matching the encoder *active* rate (9.48 TF/s) with perfect balancing would take ~2.07 s, before gathers.

## Candidate selection

1. Stock 310P `attention_v1.py`: `_npu_flash_attention_v3` takes only one `seq_len`, NZ compressed additive mask (`-inf`, mask_type=3); SplitFuse v2 has CPU query lengths and separate device context lengths, ND compressed `-10000`, mask_type=5. They are not interchangeable. ATB headers list PA/PREFIX_ENCODER and `libop_plugin_atb.so` registers `_npu_flash_attention_prefix_v2.out` and `npu_self_attention_prefix_encoder`. Signatures alone don't establish 310P NZ/D256 support or correct causal offsets. In CANN 9.3.0.P257 the 310P `prompt_flash_attention.json` lists ND FP16 + BOOL; x310 kernel source indexes BSH/BNSD, not a raw BSND view. Probe PFA with explicit right-aligned BOOL `j>KV-Q+i`, `sparse_mode=0`, `next_tokens=KV-Q`. Do not assume sparse mode 3 is ATB mask type 3. No sparse mode 99 (approximate). Actual `torch_npu.npu_prompt_flash_attention` schema lacks `inner_precise` despite the ACLNN V3 header. Verify precision independently before considering adoption. Probe timings exclude assembling K,V (each 10.24 MB at 20K) and explicit mask (up to ~72 MB in the default cases), so are optimistic. See the actual failures below.
2. `csrc/v11_attention_prefill.cpp` is a direct NZ64 paged experiment with **no changes to graph selection, runtime or cache writes**. For aligned B1 chunks only, assign 64 query rows of one head per job, three jobs/core per 256 query rows. Skip future tiles, apply a 64×64 diagonal mask + discard later quarters, use one online softmax across the full prefix. Per tile `m'=max(m,max(s))`, `a=exp(m-m')`, `p=32768 exp(s-m')`, `l'=a l+sum(p)`, `o'=a o+pV`; only Cube operands and final store FP16, FP32 stats, dot products and accumulator. Scaling cancels at `o/l` and preserves tiny probabilities as in v4; no separately normalized partitions. Two K slabs and V transpose feed 128-wide steps; Q stays in L0A, next K/V prefetched into L1, next QK scheduled ahead of current PV merge. `Ascend310P3.ini`: UB usage 222.5/256 KiB, L1 576/1024 KiB, L0A/B 64/64 KiB each, L0C 128/256 KiB; L2 16 MiB. No assumed 20K L2 residency. The kernel requires valid page metadata. Out-of-range IDs cannot be dereferenced; in that invalid-input case it clears the output instead of exposing uninitialized memory. This is not an error-reporting ABI.

## Node 2 single-card measurements (2026-12-15, not TTFT)

Isolated `v0.34.0rc1-310p`, CANN 9.3.0.P257, build `dav-m200`. Stock includes layout conversions. Results are ABBA event medians in ms/layer, two ABBA rounds × five iterations. A was the initial implementation, I the selected one. Compare each to its own control.

|Q|KV|stock A|A|stock I|I|I causal TF/s|
|--:|--:|--:|--:|--:|--:|--:|
|4096|4096|7.6410|4.7329|7.6422|3.9263|13.13|
|4096|8192|24.5470|12.7472|24.5561|10.4422|14.81|
|4096|12288|36.1932|20.7680|36.2265|17.0240|15.14|
|4096|16384|47.8592|28.7712|47.8929|24.0692|14.99|
|3584|19968|50.6955|31.7710|50.7300|26.6202|15.04|

16-layer sum of micro differences: A 1090.328 ms, I **1359.454 ms** (stock 2672.76 → I 1313.31 ms). No tail or decode savings counted. This does **not** establish an end-to-end Y delta. I passed both probes at all five shapes; worst absolute error vs FP32 0.00105548 and worst relative L2 0.000291755, exact zero in all future marker lanes and bitwise repeatability. Output is **not bitwise equal to stock**: e.g. 4,604,976 FP16 differences on the 4096×16384 random case, max difference 0.000091553. Requires model-level validation.

* `msprof --aic-metrics=PipeUtilization`, Q4096/KV16384. A 28.69 ms: vector 23.731 ms (.879), MAC 4.990 (.185), scalar 26.48 (.981), MTE2 .246. Unroll and full-size repeat operations B ~27.86, skew UB C ~27.51, split accumulator multiply/add D ~27.48, scheduling and bank variants E–G 27.54–27.84. Move next QK into current softmax H ~25.04; H+D → I ~23.6–24.0. I final representative 23.955 ms: vector 20.344 (.904), MAC 4.990 (.222), scalar 22.119 (.983), MTE1 5.241 (.233), MTE2 4.491 (.200), MTE3 .521 (.023). Keep FP32 `Exp` and explicit common power-of-two scaling. Five blocks still visit 19,383,975,936 scores (19.849 TF); <1 s including the 32-row tail would require >20.07 executed TF/s, not demonstrated.
* PFA 4096 square 7.17 vs stock 7.64 ms, excludes gathering and mask construction. 4096×8192 **fails** ACLNN 561103/EZ0027: mask must be NULL when Qs and Kvs differ. Don't suppress the mask. A separate probe of ATB `_npu_flash_attention_prefix_v2.out` at 4096×8192 with NZ cache and compressed NZ mask, `kernel_type=1, mask_type=3`, failed `SelfAttentionOperation CreateOperation`. Neither is an established replacement.
* Node 2 scratch `/home/models/q38-v11-attn/`: `Try1.log`, `Final.log`, `FinalI.csv`, `PFA.log`, `Prefix.log`. Final `.so` SHA256 `0388a2a449beceac22298550d6c1776d82cd229a54cf2d601d17ca07ff7067a4`.

## Reproduce from repository root

Only on an authorized, isolated idle card in the matching image. No deployment, model, service or router needed.

```bash
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_attention_prefill.cpp /tmp/v11fa.so
python3 -Bu qwen38_v2/tests/bench_v11_attn_prefill.py --device 0 --library /tmp/v11fa.so
# Optional, separate process: stock PFA optimistic bound. Unsupported execution is not a pass.
python3 -Bu qwen38_v2/tests/bench_v11_attn_prefill.py --device 0 --candidate pfa --chunk 4096 8192
```

The harness uses shuffled physical pages and native cache writes, compares all rows and heads to a CPU FP32 reference, requires exact zero in future marker lanes, max absolute and relative L2 error each ≤.003, checks repeated bit patterns and reports FP16 bit differences vs stock separately. ABBA NPU event medians exclude staging. Summed 16-layer micro deltas are not TTFT. CPU `python -B -m unittest qwen38_v2.tests.test_v11_attn_prefill qwen38_v2.tests.test_v11_attn_hook` covers tile alignment/balance, mask offsets, online recurrence, marker sensitivity, tiny tails, registration, ABI and dispatch guards.

## Isolated integration only

After the v5 registry, add `import v11_attn_prefill; v11_attn_prefill.install()` in the experiment's `usercustomize.py` with `patches/v11_attn_prefill.py` importable. Enable only with `QWEN38_V11_ATTN_PREFILL=1 QWEN38_V11_ATTN_PREFILL_LIB=/absolute/path/to/v11fa.so`. Keep `TASK_QUEUE_ENABLE=1` as in the image. Fetch `.npu_stream` anew immediately before each raw launch to flush pending ATB cache writes; never cache it across Torch calls. Build a fresh process and graph cache, never hot-replace. The hook wraps `forward_impl` **after** stock cache writes. It reads the builder's host `seq_lens_list` and `actual_seq_lengths_q` with no new device sync, and selects only single-request eager causal `PrefillNoCache` or `ChunkedPrefill`, Q 4096/3584, aligned full KV ≤204800, unpadded, original geometry and NZ64. Check `[V11-ATTN]` markers for each state and row size on every worker. Keep native ATB and v4 graph routes for nonmatching inputs. Revalidate decode, sampling, 204800 context, recall, mixed requests and cold Y A/B before considering adoption.

## Second pass on node 2: keep attention I, add optional RoPE

With `TASK_QUEUE_ENABLE=1`, the dispatcher smoke test (`Hook1.log`, actual shuffled cache writes, synthetic metadata) saw fresh output without any intervening synchronization at 4096/4096, 4096/8192 and 3584/19968. The cache-write/restore pairs repeated three times. Always fetch `.npu_stream` at the point of launch, not before any queued Torch calls.

No new FA kernel recommended. Q4096/K16384 scratch micro-tests vs I ~24 ms: replacing native FP32 Exp with base-2 range reduction and degree 4/5/6 Horner took 28.04/29.97/31.85 ms, FP32 FusedMulAdd 30.46/33.45/36.41 ms. `ShiftLeft` is unsupported on dav-m200, so the probe used INT32 multiplication by 2^23. A vector gather table with local FP32 interpolation took 36–40 ms. Pairing two 256-key tiles under one maximum, denominator and FP32 L0C PV accumulator reduced active vector time to 18.02 ms but increased wall time to 25.01 ms. Moving `log(32768)` into the maximum changed exponent rounding for little gain; retain explicit power-of-two rescaling. These are screening results only, not equivalence claims or runtime options.

`csrc/v11_rope.cpp` builds alongside the unchanged v5 dense source. It retains the baseline wrapper as a fallback. The selected geometry groups four rows and batches 28 Q/K heads, using two vector reductions (4 × 64, then 4) in the same order as dav-m200 `ReduceSum`. FP32 Gemma RMSNorm, original position clamping, multimodal sections, FP32 partial NeoX rotation, original FP16 Q/K store and gate/V copies are retained. The opt-in Python binding only redirects the existing QKV/MRoPE opaque op for eager 4096/3584. All other dense kernels and captures use the original DSO. Enable with the updated `patches/dense_attn_ascendc_27b.py` and `QWEN38_V11_ROPE_LIB=/absolute/path/to/rope.so` in a fresh worker; **do not replace** `QWEN38_DENSE_ATTN_LIB`. Check `[V11-ROPE] armed` on each worker. Unset the new variable to disable on the next run.

Node 2 `RopeA.log`: all Q, K, V, gate FP16 patterns bitwise equal to the rebuilt v5 source for 32/32 cases (seeds 27, 38; 4096, 3584, 32, 8 rows; 1D, 3-axis text, mixed interleaved and split MRoPE). Text ABBA medians in ms: 4096 1.721085→0.452535, 1.720175→0.455754; 3584 1.506034→0.397105, 1.504699→0.397000. Estimated micro savings over 64+16 invocations ~98.8 ms. The third seed via the actual Python DSO binding also passed for text at both large sizes (`RopeHook.log`). No end-to-end speedup assumed. `rope.so` SHA256 `7f15ea2b1e5067707fe7c4dc809606838e108c67894d6524ef37c6601150a500`.

```bash
# Repository root, matching CANN, authorized idle card only.
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/dense_attn_27b_ascendc_310p.cpp /tmp/old.so
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_rope.cpp /tmp/rope.so
TASK_QUEUE_ENABLE=1 python3 -Bu qwen38_v2/tests/bench_v11_rope.py --device 0 --baseline /tmp/old.so --candidate /tmp/rope.so
python3 -B -m unittest qwen38_v2.tests.test_v11_rope
```

## Final node 2 pass: FA2 and FP32 gate (TQ1)

The current `csrc/v11_attention_prefill.cpp` is FA2. The earlier I kernel for comparison is the same file from commit `a4f7b39`. FA2 keeps I's FP32 denominator tree, native Exp, 2^15 scaling and PV accumulation order. Compact **only** the maximum across each 16-column fractal first (UB now 226.5 KiB), then issue the first K=128 PV as soon as the first half's scaled probabilities are ready, overlapping its MMAD and the second V transpose with the second half's vector work. At Q4096/KV16384 the corresponding PP12 screening profile showed 22.286 ms wall / 19.881 ms vector / 20.604 ms scalar / 4.990 ms MAC / 4.140 ms MTE2. Scalar and vector times overlap; a high scalar ratio isn't recoverable time. Unrolling or adding L0C buffers alone did not materially help. Changing the sum reduction or folding the scale into a shifted exponent changed bits and was not selected.

Node 2 `FA2.log`: both probes at all five shapes bitwise identical to I, repeatable, zero future markers, worst FP32 absolute .00105548, relative L2 .000291755. ABBA I→FA2 ms/layer in chunk order: 3.9197→3.7467, 10.4215→9.9042, 16.9400→16.0901, 24.0577→22.6406, 26.5789→25.0690; **71.476 ms** micro reduction over 16 layers.

`csrc/v11_attn_gate.cpp`: two input and output queue slots, eight rows per batch, two vector maxima over all eight rows before one scalar synchronization, packed NZ writes or ND. Keep FP32 sigmoid, division and scaling, and the original half→INT8 rounding. For finite inputs an extra post-scaling clamp cannot change the half cast (see source). Faster variants that moved clipping/sign steps into the half path were not selected. `FinalGate.log`: two seeds × four row counts × both layouts, all 16 cases bitwise for scales and activation bytes, including guard checks, zero rows and every finite half pattern in both input roles. ABBA mean of the two seed medians, µs: 2048 NZ 312.60→205.05, 1792 NZ 273.43→181.21, 4096 ND 591.44→403.23, 3584 ND 519.69→355.33. At 120, 30, 4 and 1 sites respectively about **16.59 ms** gross; neither micro delta is a TTFT result.

```bash
# Same authorized idle card and image. Supply absolute paths to I and v5 controls.
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_attention_prefill.cpp /tmp/v11fa2.so
bash qwen38_v2/csrc/build_dense_attn_27b_310p.sh qwen38_v2/csrc/v11_attn_gate.cpp /tmp/v11gate.so
TASK_QUEUE_ENABLE=1 python3 -Bu qwen38_v2/tests/bench_v11_attn_prefill.py --device 0 --library /tmp/v11fa2.so --control /tmp/v11faI.so
TASK_QUEUE_ENABLE=1 python3 -Bu qwen38_v2/tests/bench_v11_attn_gate.py --device 0 --baseline /tmp/old.so --candidate /tmp/v11gate.so
```

Use the updated `patches/dense_attn_ascendc_27b.py` and absolute `QWEN38_V11_ATTN_GATE_LIB` for the optional `[V11-GATE] armed` large-row kernel. Set the existing `QWEN38_V11_ATTN_PREFILL_LIB` to the FA2 path. Keep both the base dense and RoPE DSOs. The gate opt-in excludes capture, decode, small/non-target rows and other geometry. Restart to change; never hot-swap. Node 2 hashes: `v11fa2.so` `3c4281bf426ce483149af2ae2578d03ed385782cceac9f35e0f54ab0609e53b1`, `v11gate.so` `cb7eca295a8adefd5e17dfc1ed3ffcb20f6c71a2499d49568ba4774bd0cde98b`.
