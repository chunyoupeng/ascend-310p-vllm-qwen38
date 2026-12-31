# MiniCPM-o 5.5 / 310P3 TP4 operator audit and lab

**Opt-in, not a replacement service.** Stage 1 uses W8A8 dynamic routed experts, FP16 elsewhere, FP16 SSM (stock 310P) and FP32 SHM accumulation. No DSO is loaded by default. The BF16 index has **no MTP weights** (693 LLM tensors, layers 0–39 only) even though the config advertises one layer. Do not enable speculative decoding from that config field. Do not reuse Qwen4 MTP weights.

## Reproduce

From repository root, inside the matching `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` image with CANN 9.3:

```sh
# CPU tests: no device or driver mount. Plain local torch works as well.
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -B -m unittest -v minicpm_o55.tests.test_kernel_310p minicpm_o55.tests.test_kernel_stage2
python3 -B minicpm_o55/csrc/roofline_310p.py --context 4096 --prefill 20000 --chunk 4096
# Needs bisheng, not any device. Pick a NEW directory; never overwrite a live DSO.
LAB=$(mktemp -d /tmp/o55.XXXXXX)
O55_BUILD_PREFILL=1 bash minicpm_o55/csrc/build_310p.sh "$LAB"
# Only after obtaining exclusive NPU access. No server or model weights required.
TASK_QUEUE_ENABLE=1 OMP_NUM_THREADS=2 python3 -Bu -m minicpm_o55.tests.test_kernel_310p \
    --npu "$LAB" --device 0 --iters 15
```

The builder links `qwen4/csrc/moe_gdn_ascendc_310p.cpp` unmodified as `libo55_moe.so`; set `O55_BUILD_MOE=0` for a standalone canvas-only build (the full hardware test requires both DSOs). Neither Qwen4 `sitecustomize.py` nor Qwen3.8 `sitecustomize.py` should be on `PYTHONPATH`.

**Integration:** in an isolated worker, call `from minicpm_o55.csrc.ops_310p import install; install()` in every worker *after* vLLM imports are available, *before* model construction. Only `O55_CANVAS_310P=1 O55_KERNEL_DIR=/absolute/build/dir` opts in. Check `[O55-310P] enabled` on all ten full-attention layers on all four ranks, the actual DSO in `/proc/<pid>/maps`, and recapture with a fresh graph cache after every variant. Disable by restarting without the flag. No hot swapping. This test covered kernels, **not** the optional vLLM hook end-to-end.

`load_ops(directory)` exposes standalone opaque PrivateUse1/Meta `torch.ops.o55_310p` bindings through `ops_310p.py`. Use FP16 ND on the current NPU, 32-byte aligned. The binding reads a fresh `.npu_stream` at each bare launch. No device sync or `.item()` in the forward path.

* `canvas_qkv(qkv[M,2560], qw[256], kw[256], cos_sin[P,64] FP32, positions int64) -> q[M,1024], k[M,256], v[M,256], gate[M,1024]`. TP4 input order `[(q,gate) × 4, k, v]`, raw Gemma weights (adds 1), epsilon 1e−6. `build_cos_sin(P)` builds the shared table on CPU, ~64 MiB/rank at 262144. Positions `[M]` or `[3,M]` T/H/W with unit token stride; padded leading stride accepted. Use the checkpoint's **canvas** layout, not Qwen-VL's image grid. HF's fourth/text mask axis is **not** a rotary axis. Feed `mrope_canvas.get_rope_index` positions and apply the returned delta to later decode positions. Interleave `[11,11,10]` over the first 64 channels only. Valid positions must satisfy `0 <= p < P`; invalid graph padding maps to position 0 and cannot read past the table.
* `output_gate(attn[M,1024], gate[M,1024])` runs after attention, before `o_proj`; FP32 sigmoid, FP16 round, FP16 multiply. Both kernels use a Vector Newton refinement: raw dav-m200 Reciprocal failed a .002 gate bound at M=1 (max .00390625). No BF16/FP8/Triton or FP32 Cube matmul.
* `route_top8(x[M,2048], logits[M,256])` for 1..32 tokens returns `(sorted_x[8M,2048], inverse[8M] int32, cumulative_groups[256] int64, normalized_weights[M,8])` for TP only, softmax renormalization, no expert maps, no input weighting. The inverse maps `token*8 + slot` to sorted row, not the reverse. Odd rows have 32-byte padded physical weight storage. `npu_quant_grouped_matmul_dequant` consumes `cumulative_groups` for gate/up, Swiglu, down. This API alone does **not** patch MoE in vLLM. Ties at the top-8 boundary need model-level comparison before enabling in serving.

## Single-card results (not TP4 or a TPS claim)

`ljsan1` NPU0, TQ1, JIT disabled, 15 iterations, ABBA/BAAB median of four samples/side, standalone graph replay for M≤32, eager otherwise. Timed QKV + post-attention gate, **excluding** attention, projection GEMMs and generation of the baseline's cached phase tensors. Includes graph submission/dispatch; data are hot and host contention affects measurements. Baseline uses `npu_rms_norm`, `npu_apply_rotary_pos_emb` and torch sigmoid×mul. Candidate performs FP32 rotary internally. Tested SHA256 `libo55_canvas.so` `1efc227bec0d22c59cca973e4ee24f8b2513bdea369c71202a25321d50489e28`, `libo55_moe.so` `ecdd81c0326d77d4096abbecfdab305e47b61d3504cf0a952528d40f92140758`.

|M|stock µs|canvas + gate µs|route only µs (no control)|
|--:|--:|--:|--:|
|1|79.568|48.169|72.366|
|3|86.064|61.378|80.477|
|4|87.647|60.120|81.889|
|8|88.063|56.693|93.991|
|16|91.563|63.265|96.884|
|32|97.322|64.864|134.193|
|33|741.429|523.483|—|
|4096|2306.151|713.751|—|

All rows passed 1D and strided 3D mixed positions (including 262143), Q/K worst absolute error .00390625 vs CPU FP32 oracle cast to half, V/gate copy exact, post-gate ≤.002. Six graph shapes passed replay vs eager on changed input buffers, including route ordering/cumsum and normalized weights (≤.0002 vs CPU, no boundary ties). Different rounding from stock: require token-forcing KL and multimodal parity before promotion. A first run with JIT left on exceeded the time budget compiling vendor controls; the benchmark explicitly disables JIT.

## Byte model, not a speed prediction

`roofline_310p.py` emits JSON with components and accepts `--gbps`, `--ar-us` and `--dense-w8`. Per card, 164 GB/s STREAM proxy, 96 TOPS INT8 and 48 TFLOPS FP16 from `scripts/roofline_310p.py`, **not** fresh measurements. `FULL_DECODE_ONLY` removes host work but does not remove memory traffic or TP synchronization. Model weights loaded once per active matrix/forward, no activation/quant-scale traffic, no L2 credit, no speculative checkpoint writes, no extra kernel costs. 256 routed experts, top 8, local I=128: uniform independent rows touch `256*(1-(1-8/256)^M)` distinct experts on average. Actual overlap can vary widely; replace with route histograms. KV is replicated (2 physical heads, 4 TP ranks) and costs `10*2*256*2 = 10240` bytes/token/rank. Each GDN rank has 4 K heads, 8 V heads, D128, FP16 state + 3 FP16 convolution rows. A complete live GDN checkpoint is ~7.85 MiB/rank/sequence. The checkpoint requests FP32 SSM (~15.35 MiB; model with `--fp32-ssm`), but `_310p/attention/gdn_310.py` overrides this to FP16 for the vendor recurrent op. Do not change storage precision without switching that kernel too.

At context 4096, B1: GDN QKVZ + out + BA 505 MB, full Q/K/V/gate + out 147 MB, routed 252 MB, shared 63 MB, replicated routers 42 MB, padded FP16 LM head 254 MB, GDN state read/write 16 MB, KV 42 MB. Approx. 1.321 GB/card; B4 ~2.205 GB. A 100K context alone reads ~1.024 GB/card/sequence in attention. Each extra 4096 tokens adds ~.256 ms per sequence at 164 GB/s assuming ideal KV reuse across verification rows.

|Drafts (hypothetical except 0)|B1 verify rows|B1 HBM ms|B4 verify rows|B4 HBM ms|SUM calls / budget ms at assumed 100 µs|
|--:|--:|--:|--:|--:|--:|
|0|1|8.06|4|13.45|80 / 8.0|
|1|2|11.29|8|20.53|82 / 8.2|
|2|3|14.47|12|27.01|84 / 8.4|
|3|4|17.61|16|32.94|86 / 8.6|

Counterfactual MTP includes each serial Qwen3.5 draft's FP16 FC, one full attention + MoE and FP16 LM head read. No acceptance assumption. SUMs at residual boundaries only, 4096 bytes/row, excluding embedding/sampling/gather, scheduling, executor gaps and overlap. **Do not add these columns and report achieved TPS.**

20K causal cold prefill, five chunks: 40-layer routed 10.07 TOP and ~40.27 GB weights repeated over chunks, 30-layer GDN projections 10.07 TF + FP16 BA .039 TF, 10-layer full projections 2.94 TF + causal QK/PV 8.19 TF, shared+routers ~2.10 TF. The ideal 105 ms routed compute is below the 246 ms weight read budget; small grouped GEMMs and layout traffic deserve profiling. At the FP16 proxy ~486 ms for the rest of Cube ops; online softmax and WY/triangular solve are not covered. 400 SUMs carry 6.55 GB/rank *each direction*, ~516 ms per direction at 11.83 GiB/s pinned DMA before possible overlap. Do not substitute prefill on a shorter sequence or warm prefix for cold TTFT.

## Stage 2b: independent gates, in order

The adapters are **disabled by default** and tested on CPU for registration and guards. They have not been measured or validated in this model's TP4 service. Use the Stage 1 post-import manager in the worker (not the CPU gateway); the following replaces the direct `install()` call shown above, avoiding an early torch import:

```python
from minicpm_o55.csrc.stage2_310p import register
register(on_module_imported)
```

Pass `O55_STAGE2` and `O55_CANVAS_310P` to the **container**. Empty/unset `O55_STAGE2` enables nothing. Comma-separated flags:

|Flag|Effect / prerequisite|
|---|---|
|`audit`|Logs captured graph descriptors + first full replay for each, **not** a graph enabler. Remove `--enforce-eager` for a separate `FULL_DECODE_ONLY` experiment with `[1,2,4]` capture sizes and a new cache. Keep no-spec, no-prefix baseline settings.|
|`filter`|Only the MRv2 top-k/p filter (`sample` package and `sampler` binding); leaves RNG, logprobs and rejection sampler unchanged.|
|`gdn_decode`|`libo55_moe.so` post-conv prep and gated norm. Vendor conv and recurrence still require contiguous per-layer FP16 state. The pinned image’s `worker/v2/model_runner.py:1047` explicitly uses a contiguous per-state stride inside its private raw buffer; recheck on upgrades.|
|`gdn_prefill`|`libo55_prefill.so` WY/solve/FwdHO in `gdn_310`; built with `O55_BUILD_PREFILL=1`. No QSA installer.|
|`moe`|TP-only routed W8 fast path, shared FP16, no overlap or shared Cube in this first experiment. Stock fallback for >32 rows and unsupported layouts.|
|`w8_gdn`, `w8_attn`, `w8_shared`|Independent load-time online conversion of 60 GDN QKVZ/out, 20 FA QKV/out or 80 shared gate-up/down projections. Entire shape inventory checked before conversion. No BA, LM head, norms, embedding or gate. Abort and restart on any error.|

The switches reuse exactly `qwen4/patches/{moe_gdn,prefill_opt,runtime_opt,sharded_sampling}_310p.py` from this repo, not that model's global installers. Stage those Python files together with `minicpm_o55/csrc` and the DSO build. `O55_KERNEL_DIR` defaults to `minicpm_o55/csrc/build`. Rebuilt GDN prefill DSO SHA256 `0cfcb08cddb3436ee4a8137d839ccd80f3c72bdf647633d8c81d48fc983e473d` on the same image. The prefill DSO was built and checked for ABI symbols only; the single-card results above apply to canvas, gate and route, not these optional hooks. Confirm per-rank `armed`/`converted`/`first full replay` logs and actual kernel hits in profiling before interpreting an A/B.

1. Measure Stage 1 before changing anything: same checkpoint, TP4, active request count and sampling. Check graph capture descriptors for 1/2/4 rows and replay, SHM v7 pinned bounce and FP32 SUM (`SHM_HCCL_FP16_REDUCE=0`), no CPU fallback, no GDN state stride alias. Profile graph vs eager; no defensible fixed dispatch estimate until profiled. Start graph testing with plain text; verify per-request canvas/embeddings and speech hidden-state hooks are replay-safe before enabling those requests.
2. Check the 310P native `npu_top_k_top_p` path, not just greedy. Sibling full-vocab sort regression ~14.1 ms/step; **zero** expected if stock already native. `qwen4/patches/sharded_sampling_310p.py` has a focused filter hook. Do not import its speculative runner wholesale. `sampling_ascendc_310p.cpp` rejection and draft-input kernels are dormant without verified MTP. Test no top-k, p-only, seeded, heterogeneous and logprob requests.
3. `qwen4/csrc/moe_gdn_ascendc_310p.cpp`: TP-local E256/K8, H2048, I128 fit the route + two grouped GEMMs + unpermute/shared-gate path. Keep shared **FP16** initially. Shared Cube gate/up + down require W8A8 NZ and scales; side-stream overlap is separate and must not duplicate the SUM. GDN post-conv accepts K4/V8/D128, contiguous FP16 `[B,A]` width 16, gated norm after recurrence. `prefill_ascendc_310p.cpp` WY + diagonal FP32 solve + FwdHO only, **not** QSA indexer. Qwen3.8 `gdn_27b_ascendc_310p.cpp` fused conv and strided recurrent wrappers are alternatives after validating ring slot indexing. Do **not** reuse Qwen3.8 fixed K4/V12 GDN NZ layouts. Envelope: eliminating 280–640 launches × assumed 5–10 µs ≈ 1.4–6.4 ms/step, not demonstrated. Preserve decode/prefill state, unaligned tails, cache reuse and prefix isolation.
4. Dense W8 (excluding BA, routers, norms, embeddings and LM head): ~356 MB or 2.17 ms/step ideal streaming reduction. Validate each projection family independently. `qwen38_v2/csrc/v11_qbm.cpp` has **incompatible shape guards**; only reuse ND logical + NZ physical storage descriptors and true `QuantBatchMatmulV3` (`aclnn` NZ tags can still contain ND data). New pairs `(K,N)=(2048,3072),(2048,2560),(1024,2048)` need aligned 64-row buckets and valid-row trimming before cache writes. Never feed zero padding through GDN recurrence.
5. `O55_CANVAS_310P=1` measured isolated savings ~.31 ms for ten B1 calls, ~15.9 ms for ten 4096-row calls. Qwen3.8 `v11_rope.cpp` and `v11_attn_gate.cpp` assume six query heads and 1536 channels, not four and 1024; use this module instead. `v11_attention_prefill.cpp`/`v4_attention_split.cpp` also hard-code six heads or Q8; retain stock dense attention until re-tiled for Q4/KV1/D256. No QSA/PLE/HC or sparse approximation.
6. Measure media stages independently. FP16 vision 27×1152 ViT, 14-pixel patches (448² → 1024 patches per tile), 2×2 merger then resampler (16× total), variable slice counts: bucket by actual grids, preserve per-image masks and canvas. Whisper 24×1024: CPU mel/FFT, convolution, SDPA with streaming cache and exact pool-5 boundaries. TTS Llama 20×768/12 heads D64: profile autoregressive dispatch/KV and 6562-way audio-token sampling before graphing; never apply text rotary or W8 expert hooks. Token2Wav flow, ONNX and complex ISTFT/FP64 phase are separate CPU candidates; no model-independent TPS estimate.

For every variant do **A/B/B/A** cold and warm controls with matched temperatures and salts, B1 and B4, T=.6 with k20/p.95 and unconstrained, greedy and T=1 diagnostics; measure nonempty first delta, decode excluding TTFT, prefix misses and preemptions. Run `scripts/token_forcing_kl.py` (zero nonfinite, k3≤.05) and Chinese/English, tool, image, audio, speech and long-state checks. Unset failing or slower paths; no silent fallback after a cache mutation.
