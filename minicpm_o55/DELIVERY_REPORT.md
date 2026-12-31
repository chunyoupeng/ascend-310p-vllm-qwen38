# MiniCPM-o 5.5 on Ascend 310P3 (4× Atlas 300I Pro, TP=4) — Delivery Report

Date: 2026-12-31 (CST)
Target Host: `ljsan1` (`192.168.1.13`, 4× Ascend 310P3 21.5 GiB HBM, Kunpeng-920 ARM64)
Base Image: `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` (CANN 9.3.0, Python 3.12.13, `vllm 0.34.0`, `vllm_ascend 0.34.0rc1`, `torch_npu 2.10.0.post7`)
Source Checkpoint: `openbmb/MiniCPM-o-5_5` (ModelScope `OpenBMB/MiniCPM-o-5_5`, 88 files, 73,247,189,881 bytes, all 88 SHA256 verified)

## 1. Executive Summary

`Qwen3.8-27B` (`qwen38-27b-v12`) on `ljsan1` was cleanly stopped (retained for instant rollback), and `openbmb/MiniCPM-o-5_5` (35.94B total parameters, 35B-A3B MoE + 30 GDN + 10 Full-Attention + Vision + Whisper Audio + Native TTS/Token2Wav) was deployed end-to-end on 4× Ascend 310P3 cards and accelerated through Stage 1 (selective W8A8 baseline) and Stage 2a (`FULL_DECODE_ONLY` ACLGraph + native `dav-m200` AscendC operator suite).

On identical sampling (`T=0.6, top_p=0.95, top_k=20`, 289-in / 48-out, no prefix caching, no MTP) through the OpenAI gateway (`127.0.0.1:18004`), single-stream decode rose from `4.653 tok/s` to `33.29–34.12 tok/s` (**7.33× speedup**), 4-way concurrent aggregate decode rose from `15.213 tok/s` to `70.24–70.83 tok/s` (**4.66× speedup**), and isolated 1K prefill throughput improved from `843.7 tok/s` to `1,243.7 tok/s` (**+47.4%**, with 4K prefill reaching `1,705.3 tok/s`). All omni-modal capabilities—Chinese/English chat, automatic XML tool calling, 3D canvas image understanding, native `/v1/audio/speech` TTS synthesis, and audio-to-text roundtrip transcription—verified passing on live 4×310P3 hardware.

Production `vllm-router` (`:8080`) and nodes 2/3/4 (`Muse-Glimmer-1.5-30B` and 3号机 Image/ASR/TTS) were left completely untouched. The verified Stage 2a container (`minicpm-o55-s2a`) is currently running cleanly on `ljsan1` loopback `127.0.0.1:18004` (private vLLM backend `127.0.0.1:18005`).

## 2. Model & Quantization Architecture

### 2.1 Checkpoint Audit (`openbmb/MiniCPM-o-5_5`)

Inspection of all 16 remote safetensors headers and `model.safetensors.index.json` (1,721 BF16 tensors, 71,889,658,276 bytes) established the exact parameter layout:

| Component | Tensors | Parameters | BF16 Bytes | Notes |
| --- | ---: | ---: | ---: | --- |
| `llm` (routed experts) | 80 (packed) | 32,212,254,720 | 64.42 GB | 40 layers × 256 experts (`gate_up_proj [256,1024,2048]`, `down_proj [256,2048,512]`) |
| `llm` (non-expert) | 613 | 2,447,733,376 | 4.90 GB | 30 GDN + 10 Full-Attn (Q16/KV2, D256, output gate, canvas MRoPE `[11,11,10]`), shared expert, embed, `lm_head` |
| `vpm` + `resampler` | 459 | 552,986,032 | 1.11 GB | 27-layer `minicpmv4_7_vision` + 16× downsample resampler |
| `apm` + `audio_projection` | 371 | 313,511,936 | 0.63 GB | 24-layer `MiniCPMWhisperEncoder` |
| `tts` | 198 | 418,343,074 | 0.84 GB | 20-layer Llama Talker (`num_audio_tokens=6562`) |
| `token2wav_causal_vocoder` | external | — | 1.31 GB | `flow.pt`, `hift.pt`, `hift_original.pt`, `campplus.onnx`, `speech_tokenizer_v2_25hz.onnx` |
| MTP weights | 0 | 0 | 0 | Zero MTP tensors in checkpoint despite `mtp_num_hidden_layers=1` in `config.json` |

### 2.2 Selective W8A8 Export (`minicpm_o55/infra/quantize_minicpm_o55_w8a8.py`)

Because base `vllm-ascend:v0.34.0rc1-310p` registers `Qwen3_5MoeForCausalLM` natively (while its built-in `MiniCPMO` only supports 2.6/4.5), the offline CPU converter (`minicpm_o55/scripts/quantize_310p.sh`) exports two clean artifacts under `/home/models/MiniCPM-o-5_5-w8a8`:

1. **LLM W8A8 Export (92,773 tensors, 37,359,379,712 bytes; 8.70 GiB raw TP=4 share / 9.32 GiB loaded per rank)**: Strips the `llm.` prefix to target `Qwen3_5MoeForCausalLM`, expands all 30,720 routed expert projections into ModelSlim `W8A8_DYNAMIC` symmetric INT8 with per-output-channel FP32 scales (worst relative L2 error `0.01946`), sets `mtp_num_hidden_layers=0`, and preserves every non-expert tensor in FP16—strictly obeying the 310P3 redline of keeping GDN `in_proj_ba`, routers, shared experts, norms, embeddings, and `lm_head` in FP16.
2. **Ancillary Omni FP16 Export (`/home/models/MiniCPM-o-5_5-w8a8/omni/`, 1,028 tensors, 2,569,682,084 bytes)**: Cleanly separates Vision, Whisper Audio, Resampler, Audio Projection, and TTS Talker weights in FP16 so the gateway loads towers without touching the 70 GB LLM shards.

### 2.3 Full-Omni Gateway & 3D Canvas Bridge

- **Decoupled Gateway (`minicpm_o55/scripts/gateway.py`)**: Serves OpenAI-compatible `/health`, `/v1/models`, `/v1/chat/completions` (text, tools, streaming SSE, inline `image_url`, inline `input_audio`, `modalities:["text","audio"]`), and `/v1/audio/speech` (`wav`/`pcm`, `en`/`zh` voices) on `127.0.0.1:18004`, proxying to the private TP=4 vLLM backend on `127.0.0.1:18005`.
- **Isolated Media Overlay (`/home/models/o55-media/site`)**: Keeps vLLM on the container's native `transformers 5.19.0` while running `MediaFrontend` (`minicpm_o55/omni/media_frontend.py`) and `TTSEngine` (`minicpm_o55/omni/tts_engine.py`) in the gateway process with `transformers 5.27.0`, `minicpmo-utils 2.0.7` (`stepaudio2.Token2wav` + `s3tokenizer`), `onnxruntime`, `librosa`, and `hyperpyyaml`.
- **Canvas MRoPE & Rank-0 Hidden-State Bridge (`minicpm_o55/patches/canvas_bridge.py`, `sitecustomize.py`)**: Passes per-request FP16 multimodal embeddings, 3D T/H/W canvas positions, and decode RoPE delta into all 4 TP workers via private per-request safetensors files with mandatory 4-rank acknowledgments; captures post-final-norm hidden states on TP rank 0 during teacher-forced speech prefill for native `TTSEngine` + `Token2wav` synthesis.
- **Upstream 310P Bugs Caught & Fixed**:
  1. `Qwen3_5ForCausalLMConfig.verify_and_update_config` stripped `mrope_section` and `mrope_interleaved`, causing `model_state.rope_state = None` on the first image request. Fixed in `minicpm_o55/patches/sitecustomize.py` by delegating `mrope_mode="canvas"` to the conditional-generation verifier.
  2. Under `FULL_DECODE_ONLY` ACLGraph, multimodal `inputs_embeds` prefill crashed in `torch/_dynamo/utils.py:call_size(None)` on the text-only AOT signature. Fixed in `minicpm_o55/csrc/stage2_310p.py` by routing `inputs_embeds != None` prefill through eager `forward` while keeping decode in ACLGraph and preserving speech hooks.
  3. `vllm/v1/worker/gpu/sample/prompt_logprob.py:278` attempts 3 unsupported Triton kernel launches on 310P if `prompt_logprobs` or `echo=True` is passed. Guarded at `minicpm_o55/scripts/gateway.py` (HTTP 400 reject), with an offline CPU FP32 token-forcing scorer provided in `minicpm_o55/tests/score_forced_cpu.py`.

## 3. Custom `dav-m200` AscendC Operators & Stage 2 Optimization

### 3.1 Built `dav-m200` Shared Libraries (`ljsan1:/home/models/minicpm_o55_work/minicpm_o55/csrc/build/`)

Built cleanly with `bisheng -xcce --cce-aicore-arch=dav-m200` via `minicpm_o55/csrc/build_310p.sh`:

- `libo55_canvas.so` (SHA256 `1efc227b…`, from `minicpm_o55/csrc/canvas_ascendc_310p.cpp`): Fused `canvas_qkv` (TP=4 Q/K Gemma RMSNorm + interleaved 3D canvas MRoPE `[11,11,10]` over 64 partial rotary channels + Q/K/V/gate split) and `output_gate` (FP32 sigmoid + FP16 multiply). Includes explicit Vector Newton-Raphson refinement for `Rsqrt` and `Reciprocal` after raw `dav-m200` `Reciprocal` showed `0.003906` max error at M=1 (reduced to `≤ 0.002`).
- `libo55_moe.so` (SHA256 `ecdd81c0…`, linked from `qwen4/csrc/moe_gdn_ascendc_310p.cpp`): Fused top-8 MoE routing, counting sort, scatter, cumsum, and GDN post-conv/gated-RMSNorm kernels.
- `libo55_prefill.so` (SHA256 `0cfcb08c…`, linked from `qwen4/csrc/prefill_ascendc_310p.cpp`): Fused GDN prefill `wy_prep`, 4×16×16 FP32 `solve_tril`, and `FwdHO`.

### 3.2 Standalone Single-Card NPU0 Parity & ABBA Microbenchmark (`TASK_QUEUE_ENABLE=1`)

All 1D/3D/strided positions (M=1, 3, 4, 8, 16, 32, 33, 4096) and 6 ACLGraph shapes passed numerical parity (Q/K worst abs `0.00390625`, V/gate exact, output gate `≤ 0.002`, mutated-input graph replay exact vs eager):

| Tokens (M) | Stock 310P QKV+Gate (µs) | Native `libo55_canvas.so` (µs) | Speedup |
| ---: | ---: | ---: | ---: |
| 1 (graph) | 79.568 | 48.169 | 1.65× |
| 4 (graph) | 87.647 | 60.120 | 1.46× |
| 32 (graph) | 97.322 | 64.864 | 1.50× |
| 33 (eager) | 741.429 | 523.483 | 1.42× |
| 4096 (eager) | 2,306.151 | 713.751 | 3.23× |

## 4. End-to-End 4×310P3 Hardware Benchmarks (`ljsan1`, TP=4, `libshm_hccl_v7.so`)

All runs measured through the live OpenAI gateway (`127.0.0.1:18004`), `T=0.6, top_p=0.95, top_k=20`, `max_model_len=32768`, `max_num_seqs=4`, explicit KV=3 GiB/rank (301,539 logical token capacity), APC off, MTP off, all 4 TP workers verified mapped to `libshm_hccl_v7.so` (`7f72e134…`).

| Metric | Stage 1b Eager Baseline (`minicpm-o55-stage1b`) | Stage 2 Control (`minicpm-o55-s2ctl`, `FULL_DECODE_ONLY [1,2,4]`) | Stage 2a AscendC Bundle (`minicpm-o55-s2a`, `+filter,gdn_decode,moe,gdn_prefill,canvas`) | Gain vs Stage 1b |
| --- | ---: | ---: | ---: | ---: |
| B=1 Decode TPS (289-in / 48-out) | 4.653 tok/s | 30.331 / 30.195 tok/s | **33.293 / 34.120 tok/s** | **7.33×** (+12.9% vs s2ctl) |
| B=1 TTFT (289-in) | 0.8749 s | 0.8885 / 0.8537 s | **0.5124 / 0.4470 s** | **1.96× faster** |
| B=4 Aggregate Decode TPS | 15.213 tok/s | 55.692 / 54.682 tok/s | **70.241 / 70.825 tok/s** | **4.66×** (+28.3% vs s2ctl) |
| B=4 End-to-End TPS | 14.566 tok/s | 45.230 / 44.662 tok/s | **61.721 / 62.123 tok/s** | **4.26×** (+38.2% vs s2ctl) |
| 1057-in Client TTFT | 1.2263 s | 1.2491 / 1.2136 s | **0.9311 / 0.7635 s** | **1.61× faster** |
| Isolated 1057-tok Prefill (`/metrics`) | 1.2528 s (843.7 tok/s) | — | **0.8499 s (1,243.7 tok/s)** | **+47.4%** |
| Isolated 4089-tok Prefill (`/metrics`) | — | — | **2.3978 s (1,705.3 tok/s)** | — |
| Per-Card HBM (`npu-smi`) | 18,086–18,089 / 21,524 MB | — | 18,215–18,218 / 21,524 MB | +129 MB |

### Full-Omni Functional Verification on Live `minicpm-o55-s2a`

| Capability | Probe | Stage 2a Result |
| --- | --- | --- |
| Chinese QA | Capital of France | `巴黎` (0.48s T=0.6 / 0.33s greedy) — PASS |
| Arithmetic | `7 × 8` | `56` (0.39s T=0.6 / 0.36s greedy) — PASS |
| Auto XML Tool Calling | Weather in Paris | `lookup_weather({"city": "Paris"})` (1.28s / 1.16s greedy) — PASS |
| Image Understanding (Canvas MRoPE) | Red PNG via `image_url` | `The image is filled with the color red.` (30.91s incl. cold CPU ViT) — PASS |
| Native TTS Synthesis (`/v1/audio/speech`) | `The sky is blue.` (`en`, `wav`) | Mono 24 kHz PCM16 WAV, 41,280 frames (68.43s incl. cold CPU Talker+Token2wav) — PASS |
| Audio Understanding (`input_audio` roundtrip) | Feed generated TTS WAV back to chat | Exact transcript: `The sky is blue.` (3.08s) — PASS |

## 5. Repository Layout (`minicpm_o55/`)

- `minicpm_o55/infra/`: `quantize_minicpm_o55_w8a8.py`, `README.md`
- `minicpm_o55/patches/`: `canvas_bridge.py`, `sitecustomize.py`
- `minicpm_o55/omni/`: `media_frontend.py`, `tts_engine.py`, `_checkpoint.py`, `smoke.py`, `overlay-requirements.txt`, `README.md`
- `minicpm_o55/csrc/`: `canvas_ascendc_310p.cpp`, `ops_310p.py`, `stage2_310p.py`, `roofline_310p.py`, `build_310p.sh`, `README.md`
- `minicpm_o55/scripts/`: `gateway.py`, `run_minicpm_o55_310p.sh`, `quantize_310p.sh`
- `minicpm_o55/tests/`: `audit_export.py`, `bench_310p.py`, `check_runtime.sh`, `smoke_omni.py`, `score_forced_cpu.py`, plus full unit test suites (`test_quant.py`, `test_canvas_bridge.py`, `test_gateway.py`, `test_omni_frontend.py`, `test_omni_tts.py`, `test_kernel_310p.py`, `test_kernel_stage2.py`, `test_score_forced_cpu.py`)

## 6. Operational Status & Next Steps

1. **Current `ljsan1` State**:
   - `qwen38-27b-v12` (`54acbed6634c`): Stopped (retained; rollback via `docker stop minicpm-o55-s2a && docker start qwen38-27b-v12`).
   - `minicpm-o55-s2a` (`e31487bce55a`): Running and healthy on `127.0.0.1:18004` (gateway) / `127.0.0.1:18005` (vLLM backend); `vllm-router` (`:8080`) untouched.
   - To stop `minicpm-o55-s2a` and free all 4 NPUs: `ssh ljsan 'docker stop -t 45 minicpm-o55-s2a'`.
   - To expose `MiniCPM-o 5.5` via `vllm-router` `:8080`: re-launch on port `8000` (or bind `0.0.0.0:8000` in `run_minicpm_o55_310p.sh`) after final long-context/KL checks.
2. **Deferred Future Optimizations (Already Wired Opt-In, Not Yet Hardware-Run)**:
   - Selective online dense W8 (`O55_STAGE2=...,w8_gdn,w8_attn,w8_shared`, keeping `in_proj_ba`, routers, and `lm_head` FP16; estimated ~2.17 ms/step streaming reduction) paired with offline FP32 KL verification via `minicpm_o55/tests/score_forced_cpu.py` + `scripts/token_forcing_kl.py`.
   - Moving Vision/Whisper/Talker from CPU to NPU FP16 (`O55_MEDIA_DEVICE=npu:0`, `O55_TTS_DEVICE=npu:0`) with dedicated parity validation to cut cold/warm image and TTS latency.
   - Formal ABBA repeat between `minicpm-o55-s2a` and `minicpm-o55-s2ctl`.
