# Muse Glimmer 1.5 30B — 50L ViT-G/14 (1.8B) & Multimodal Ascend 310P3 Audit

**Target stack**: 4× Atlas 300I Pro (Ascend 310P3, `dav-m200`, 21.5 GB HBM/card, no hardware BF16), CANN 9.3.0, `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` (vLLM `0.34.0`, `transformers 5.19`).\
**Model**: `meta-models/Muse-Glimmer-1.5-30B` (`model-00012-of-00012.safetensors`, 809 vision/adapter/projection tensors, BF16).

## 1. Architecture Summary

- **Vision Tower (`MuseGlimmerVisionEncoder`)**: 50 layers, `hidden_size=1536`, `intermediate_size=8960` (GELU), `num_attention_heads=16` (`head_dim=96`, TP=4 -> 4 heads/rank), `patch_size=14`, `patch_temporal=2`, `merge_size=2`, `pos_emb_height=pos_emb_width=32`, `layer_norm_eps=1e-5`, 2D axial RoPE (`theta=10000.0`).
- **Attention Pattern**: 37 `window_attention` layers (`32×32` patch windows = up to `1024` patches/window) + 13 `full_attention` layers (3:1 cadence + final layer 49 full; up to `16,384` patches for a max `4096`-token image).
- **Downsampling & Projection**: 2×2 pixel shuffle (`1536 -> 6144`) -> `MuseGlimmerVisionAdapter` (`6144 -> 4096 -> 4096`, GELU, no bias) -> `vision_projection` (`4096 -> 6656`, no bias) -> `perception_emb_norm` (weightless FP32 RMSNorm, `eps=1e-5`).
- **HBM Footprint (FP16)**:
  - `MuseGlimmerVisionAttention` (`qkv_proj` + `o_proj`, TP=4 sharded): `~0.24 GB/card`
  - `MuseGlimmerVisionMLP` (`c_fc` + `c_proj`, currently replicated `nn.Linear` in v0.34): `~2.75 GB/card`
  - `vision_adapter` + `vision_projection`: `~0.14 GB/card`
  - Estimated ViT weight footprint: `~3.13 GB/card` in FP16. The theoretical 100K target-only KV *read traffic* (~0.71 GB/card) is not the allocator footprint. ViT, DFlash-2, workspace and graph capacity at 100K must be measured together before claiming that configuration fits.

## 2. Operator-by-Operator Audit & Silicon Verification (`ljsan1` `npu:0`)

| # | Operator / Stage | Stock v0.34 Behavior on 310P3 | Silicon / Real-Weight Finding | Severity | Fix in `muse_glimmer.mm.vit_310p` |
|---|---|---|---|---|---|
| 1 | **50L Residual + MLP Tail (Layer 49)** | Pure FP16 (`--dtype float16`, no BF16 on 310P3) | Real weights (`norm2.weight=19.25`, `k_proj.bias=34.25`, `fc2.bias=27.0`): L0..48 `max_abs <= 5,220`, **Layer 49 spikes to `193,387.9`** (> 2.95× FP16 max `65,504`). On CPU FP16 this overflows to `Inf` -> `ln_post(Inf)` = **100% NaN**; on real `dav-m200` 310P3 FP16 Cube it **silently saturates/clips** `193,388 -> 65,504` (losing 66% of peak signal without throwing an error!). Post-`ln_post` drops to `vo=9.23`, `adapter=7.90`, `proj=106.14`, `norm=29.19`. Note `dav-m200` Cube also silently downgrades FP32 matmuls to FP16. | **CRITICAL (Showstopper)** | Exact power-of-2 pre-downscale (`c_fc /8`, `c_proj & o_proj /16` on FP16 Cube, deferring `o_proj.bias` via `skip_bias_add=True` to avoid FP16 cancellation) + Vector FP32 post-upscale + FP32 residual accumulation across tail blocks (`MUSE_VIT_SAFE_TAIL_LAYERS=2`) + FP32 `ln_post`. Verified on `davinci0` (`1024×1536->8960->1536`): **`6.01 ms`, `max_err=0.00174` vs CPU FP32**. |
| 2 | **2D Axial RoPE (`ApplyRotaryEmb` -> `npu_rotary_mul`)** | `AscendApplyRotaryEmb(is_neox_style=True, enable_fp32_compute=True)` on `[2, N, 4, 96]` | Verified on `davinci0`: `N=1024` `0.74ms`, `N=16384` `5.28ms`, **`max_err=0.000000`**, `finite=True` (vs FP16 `max_err=0.0083`). Stock `_make_2d_rope` hardcodes `theta=10000.0`. | Low | Keep `enable_fp32_compute=True`; read `rope_theta` from `vision_config.rope_parameters` and cache `(cos, sin)` by `(grid_h, grid_w)`. |
| 3 | **Window & Full Attention (`AscendMMEncoderAttention310`)** | Pads `head_dim` `96 -> 128`, calls `_npu_flash_attention_unpad_v2(kernel_type=2)`. Calls `torch.diff(cu_seqlens).to("cpu")` every layer! | Verified on `davinci0`: PASS on all shapes including odd `34×34` windows `[1024,64,64,4]` (`1.39ms`, `max_err=0.00053`), `[100,36,4]` (`0.37ms`, `max_err=0.00080`), `16×1024` (`4.48ms`), `full_4096` (`3.77ms`), `full_16384` (`52.64ms`, `max_err=0.00001`). **50× D2H `cu_seqlens` wastes `20.08ms/image`!** | **Medium (Perf)** | Precompute CPU `int32` `sequence_lengths` once in `_get_attention_metadata` and consume directly in `AscendMMEncoderAttention310.forward_oot` (`20.08ms -> 0.62ms`, **32× faster**). |
| 4 | **Sparse Window Permute & Unpermute** | NPU `indices[indices != -1]` (dynamic bool mask) + `inverse[perm] = arange` + `hidden[:, perm]` (3D slice indexing) | Verified on `davinci0`: NPU bool-mask+scatter first-shape `107.21ms` vs CPU+sync-H2D `0.61-1.56ms` (**68× faster**). `hidden[:, perm]` on `[1,16384,1536]` hits AICPU `7.65ms` vs `index_select(1, perm)` MTE `GatherV2` **`0.62ms`** (**12.3× faster**). | **High (Perf + H2D race)** | LRU-cached CPU `compute_sparse_permutation_cpu` + single `non_blocking=False` H2D copy (prevents 310P RC async H2D race) + `index_select`. |
| 5 | **Bilinear Position Embedding (`_get_pos_emb`)** | `(positional_embedding_vlm[indices] * weights[..., None]).sum(0)` | Matches HF `F.grid_sample(align_corners=False, padding_mode='zeros')` bit-for-bit, but materializes `[4, 16384, 1536]` FP16+FP32 = **603 MB peak HBM** at 4096 tokens. | Medium (HBM) | Chunked FP32 accumulation (`MUSE_VIT_POS_EMB_CHUNK=4096`), cutting peak temporary HBM `603 MB -> ~150 MB` with `0.000000` FP32 parity. |
| 6 | **Pixel Shuffle (`_pixel_shuffle_downsample`)** | Rebuilds permutation on NPU + `hidden.squeeze(0)[perm]` | Matches HF `get_vision_pixel_shuffle_index`; indexing benefits from MTE `index_select`. | Low | CPU-cached `compute_pixel_shuffle_permutation_cpu` + `index_select(0, perm)`. |
| 7 | **LayerNorm & GELU (`ln_1`, `ln_2`, `ln_pre`, `ln_post`, `F.gelu`)** | FP16 ops on CANN 9.3.0 | Verified on `davinci0`: `LayerNorm` FP16 stays finite (`max_err=0.00098`) up to input `scale=5000` (internal FP32 variance); `F.gelu` FP16 `max_err=0.000973`. | Safe | Keep FP16 for L0..47; run `ln_1`/`ln_2`/`F.gelu`/`ln_post` in Vector FP32 for tail layers 48-49. |
| 8 | **Image & Video Processor (`transformers 5.19`)** | `MuseGlimmerProcessor`, `MuseGlimmerImageProcessor`, `MuseGlimmerVideoProcessor` | Verified on real checkpoint: images (`896×896`, `476×476`, `1680×1050`, `400×2000`) and videos (`n=1,4,5,8` frames with `temporal_patch_size=2` odd-frame padding) all produce exact patch grids and token counts. Note container `torchvision < 0.27` logs a fallback from `LANCZOS` to `BICUBIC` (minor pixel approximation, non-fatal). | Info | Documented; keep v0.34 + `transformers 5.19` processor path. |
| 9 | **Mid-Chunk Checkpoint MM Cache-Miss Guard** | Merging trailing `<=511` prefill tail overlapping `mm_features` raises `Encoder cache miss` (`ebfe792`) | Must be enforced in any custom chunked-prefill scheduler for Muse Glimmer. | High (Reliability) | Exported `tail_overlaps_encoder_inputs(scheduler, req, tail_start, tail_end)` helper and unit-tested. |
| 10 | **Checkpoint Weight Mapping (809 Vision Keys)** | `MuseGlimmerForCausalLM.hf_to_vllm_mapper` | Verified all 809 keys in `model-00012-of-00012.safetensors` map cleanly to `vision_encoder.*`, `vision_adapter.*`, `vision_projection.*` (including stacked `q/k/v_proj -> qkv_proj` for weights & biases). | Verified | Guarded by unit test over all 809 key patterns. |
| 11 | **Long-Video / High-Budget Encoder Profiling OOM (`NPUWorkspaceAllocator`)** | Stock `MuseGlimmerVisionEncoder.forward()` concatenates all temporal groups into one `[1, total_patches, 1536]` batch. | Caught on real 4×310P3 (`ljsan1`, `MAX_LEN=32768`, `BATCH_TOKENS=4096`): `encoder_runner` profiles 1 max-size 32,768-token video (`131,072` patches), where `c_fc` `[131072, 8960]` FP16 alone allocates `2.35 GB` and total activations exceed remaining HBM (`12.42 GB` weights / `21.02 GB` total) -> **`NPUWorkspaceAllocator` OOM**! | **CRITICAL (Video / High-Batch OOM)** | Bit-exact temporal-group micro-batching by patch budget (`MUSE_VIT_MAX_PATCHES_PER_CHUNK=8192`, since each group has isolated global/sparse attention spans). Cuts peak ViT activation HBM from `>7 GB` down to `~220-450 MB` with `max_abs == 0.0` exact parity. |

## 3. Activation

Add `muse_glimmer.mm.vit_310p` to `MUSE_GLIMMER_PLUGINS` alongside `muse_shm_310p`:

```bash
PYTHONPATH=<repo>/muse_glimmer/patches:<repo> \
MUSE_GLIMMER_310P_PATCHES=1 \
MUSE_GLIMMER_PLUGINS=muse_shm_310p,muse_glimmer.mm.vit_310p \
...
```

Environment overrides (all optional):
- `MUSE_VIT_SAFE_TAIL_LAYERS=2` (number of final ViT blocks protected with power-of-2 Cube scaling + Vector FP32 residual + FP32 `ln_post`)
- `MUSE_VIT_FC_SCALE=8.0` / `MUSE_VIT_RESIDUAL_DOWNSCALE=16.0` (exact power-of-2 scales)
- `MUSE_VIT_POS_EMB_CHUNK=4096` (patch chunk size for `_get_pos_emb`)
- `MUSE_VIT_MAX_PATCHES_PER_CHUNK=8192` (patch budget for bit-exact temporal-group micro-batching in `MuseGlimmerVisionEncoder.forward`, preventing 32K-token video `NPUWorkspaceAllocator` OOM on 21.5 GiB 310P3)
- `MUSE_VIT_CPU_SEQLENS=1` (pass CPU `int32` `sequence_lengths` to skip 50 D2H syncs)

## 4. End-to-End 4×310P3 Multimodal Acceptance (`ljsan1`, W8A8 LLM + FP16 ViT-G/14)

Server: `Muse-Glimmer-1.5-30B-w8a8-310p` (`--quantization ascend --dtype float16 --max-model-len 32768 --max-num-batched-tokens 4096`), `MUSE_GLIMMER_PLUGINS=muse_shm_310p,muse_glimmer.mm.vit_310p`, `T=0.6, top_p=0.95, top_k=20`.

- **Startup & 32K Video Encoder Profiling**:
  - Without temporal-group micro-batching: `NPUWorkspaceAllocator` OOM (`21.02 GiB` exhausted during 32,768-token max-video dummy profile).
  - With `MUSE_VIT_MAX_PATCHES_PER_CHUNK=8192`: **PASS** — `12.42 GiB/card` weights, `2.73 GiB` peak activation, `38,622` KV cache tokens (or `79,692` tokens with `BATCH_TOKENS=1024`).
- **Historical multimodal smoke observations (pre-strict benchmark)**:
  - These first-token figures are **not** TTFT to the first visible answer. The old scorer could also count strings in reasoning rather than the answer. The scores below are historical, not a pass under the stricter checks. Successful HTTP responses alone do not prove that all internal activations were finite.
  - `gui_ocr_1680x1050` (`2,414` prompt tokens, `4.29s` first-token TTFT): **5/5 PASS** (`NODE-310P-04`, `8472`, `14.8MS`, `DEPLOY V2.9`, `ROLLBACK` exact).
  - `chart_bar_1120x840` (`1,380` prompt tokens, `2.48s` first-token TTFT): **4/4 PASS** (`Q3=91` max, `Q1=24` min exact).
  - `video_8frames_mp4` (`990` prompt tokens, `2.20s` first-token TTFT): **PASS** (correctly identified left-to-right motion across Zones 1->4 and Red/Blue/Green/Yellow sequence).
  - `odd_video_5frames_mp4` (`773` prompt tokens, `2.56s` first-token TTFT): **HTTP 200 PASS** (exercised `temporal_patch_size=2` odd-frame padding cleanly).
  - `multi_image_2res_ocr` (`899` prompt tokens, `2.85s` first-token TTFT): **2/2 PASS** (`RED-42` on `560×420` + `BLUE-99` on `700×490` exact).
- **Operational Note**: `chat_template.jinja` defaults to `reasoning_effort='xhigh'`. The template renders `Reasoning strength: 512.` (low: 8, medium: 32, high: 256). These numbers are **not hard limits** on the number of reasoning tokens. Even `low` may have a significant first-delta to first-content gap.

## 5. Repeating the strict checks

Run on an isolated endpoint (Prometheus deltas are server-wide). Use `--enable-prompt-tokens-details` at server launch for explicit per-request cache evidence. The client needs `ffmpeg` with `libx264` to exercise `video_url`; sending a sequence of images is diagnostic only and cannot pass the video gate. Keep the default fixture dimensions and allow one image and one 8-frame video per prompt.

```bash
python -m muse_glimmer.bench.bench_muse_vs_qwen38 \
  --url http://127.0.0.1:18004 --suites mm,agent,quality --reasoning-effort low \
  --out-json /tmp/muse-visible.json --out-md /tmp/muse-visible.md
# 32K instance: do not request 60K/100K. Omit --prefill-lengths only with enough KV.
python -m muse_glimmer.bench.bench_muse_vs_qwen38 \
  --url http://127.0.0.1:18004 --suites decode,prefill,roofline --prefill-lengths 20000 \
  --reasoning-effort low --out-json /tmp/muse-timing.json --out-md /tmp/muse-timing.md
```

Use `--with-dflash2 --draft-block-size 8` or `16` only with that assistant enabled. Draft counters bracket a whole batch. A missing or zero acceptance result fails the speculative gate. The ledger uses analytical weight, KV, and SHM estimates and historical Qwen references, not a simultaneous control run. The optional `scripts/roofline_310p.py` is not tracked at the base revision; a local estimator is bundled. Cold samples require at least one cache indicator, no reported cache hits, a zero preemption counter delta, prompt length within 4%, and a visible answer. No body means null body TTFT, never a reasoning-time fallback. The CLI returns nonzero on failed gates after saving the report. For thermal acceptance and a random retrieval check, use `muse_glimmer.tests.bench_muse_graph` separately on the serving host.

## 6. Strict G4 verification (ljsan4, TP=4, 2026-12-20)

These are single streamed samples, **not** a temperature-controlled performance gate. The run used the 876b678 launcher, 2d5cd9d attention/Vector/SHM, `f4cd229` client + `78158d4` extra cases, no DFlash, and no MM matmul plugin. The server loaded 12.42 GiB/card of model weights, reported 80,120 KV tokens, captured all four ACLGraph sizes (0.10 GiB/card), and served only loopback HTTP. Inside the four workers, `/proc/<pid>/maps` showed the same three library inodes and `Cpus_allowed_list` remained `2-13 / 18-29 / 34-45 / 50-61` despite a subsequent platform CPU-binding warning.

Settings: `MAX_LEN=32768 BATCH_TOKENS=2048 MAX_NUM_SEQS=4 GPU_MEM=.90 ENFORCE_EAGER=0`, prompt-token details enabled, prefix caching disabled, `MUSE_VECTOR_POLICY=decode`, SHM `OMP_MIN_ELEMS=16384 / OMP_MAX_ELEMS=65536`, large overlap enabled, two images or one eight-frame video permitted. Plugin order: `muse_shm_310p,muse_glimmer.csrc.numa_plugin,muse_glimmer.csrc.plugin,muse_glimmer.csrc.vector_plugin,muse_glimmer.mm.vit_310p`. The launcher at this revision required explicitly changing its image limit from 1 to 2 and passing the three extra environment variables. With a one-image limit omit the two-grid check.

Run the MM, Agent and quality suites in §5 and also `python -m muse_glimmer.bench.bench_mm_extras`. For the measured run both videos were H.264 MP4 at 448×336, 2 fps; `ffprobe` verified 8 and 5 source frames. The odd clip checks observable end-to-end behavior, not internal frame sampling. Client: T=0.6, p=0.95, k=20, reasoning effort low. Only `delta.content` is scored; the first delta includes reasoning or tool calls and is **not** substituted for a missing answer. Each time starts at the client's HTTP POST.

| Input | Prompt → generated | First delta (s) | First visible content (s) | Observed visible answer |
|---|---:|---:|---:|---|
| GUI 1680×1050 | 2425 → 221 | 5.786 | 14.620 | 5/5: NODE-310P-04, 8472, 14.8MS, DEPLOY V2.9, ROLLBACK |
| Bars 1120×840 | 1390 → 110 | 2.973 | 7.395 | 4/4: highest Q3 91, lowest Q1 24 |
| Video, 8 frames | 991 → 322 | 2.665 | 14.305 | Left to right, zones 1→4, red/blue/green/yellow |
| Video, 5 frames | 783 → 142 | 1.788 | 11.524 | Exact start/end: `1,4` |
| Two grids, 560×420 then 700×490 | 902 → 101 | 2.063 | 8.567 | Exact ordered labels: `RED-42, BLUE-99` |
| Agent turn 1 | 760 → 131 | 1.064 | — | Two parallel `read_metric` calls, valid JSON: `npu_temp`, `hbm_free` |
| Agent turn 2 | 925 → 68 | 1.231 | 1.954 | Correct mock values 52°C and 8.4 GiB; verdict Healthy |

Both agent turns had separate reasoning output. No model-internal reasoning text is saved. No nonfinite errors were observed in server logs; this is not an instrumented finite check of every internal activation. These requests do not establish numerical parity against another backend.

The seven additional quality calls returned an English `OrderedDict` LRU class with `get` and `put` (structural check only, not executed), 3/3 correct facts in the 6,284-token Chinese document, and 0/5 detected Chinese refusals. **One answer was incomplete:** the last Chinese SWA/NoPE question hit 640 generated tokens and ended in the middle of a formula. This is **not** a clean pass of the overall quality gate. The initial `f4cd229` score did not check completion status; the client now separates incomplete answers from refusals and rejects incomplete quality runs.

Each of the 14 responses had reported `cached_tokens=0` and no detected framing leaks. The visible-only JSONL on `ljsan4:/tmp/muse-mm-strict-f4cd229/visible.jsonl` has SHA-256 `3e0331b51481cdc158bfa1f254dcaca55bc721db3ad99fbffa6741efdb325fad`. It includes answer text, prompt/completion counts, separate timings, tool calls and reasoning **character counts** only. The run used `--reasoning-effort low` as template input and did not issue requests to the production endpoint. For future runs use launcher revision 888f824 or newer with `MM_IMAGE_LIMIT=2` instead of editing the launcher.
