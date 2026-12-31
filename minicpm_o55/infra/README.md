# MiniCPM-o 5.5 — Stage 1 on four Ascend 310P3 cards

**Scope.** This is a single-node, isolated, eager baseline for `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`. It does not modify the router or replace a stopped container. Run the commands from the deployment tree on the target host. Do not start a second container on an occupied NPU. Only load a trusted, verified local model checkout: the official tokenizer, processor, and tower factories execute checkpoint Python.

## Files and commands

Copy `minicpm_o55/` and these three repository dependencies into `/home/models/minicpm_o55_work/`, preserving their relative paths:

- `qwen4/patches/shm_hccl_v034_patch.py`
- `qwen38_v2/patches/register_qwen38_27b_310p.py`
- `qwen38_v2/patches/runtime_27b_310p.py`

The launcher also needs `/home/models/shm_hccl/libshm_hccl_v7.so`, the original BF16 repository at `/home/models/MiniCPM-o-5_5`, and for speech the dependency overlay at `/home/models/o55-media/site` (gateway process only). See `../omni/` for frontend dependencies.

```bash
cd /home/models/minicpm_o55_work
# CPU only. Check all source SHA256s against the upstream manifest before conversion.
bash minicpm_o55/scripts/quantize_310p.sh --workers 4
python3 minicpm_o55/tests/audit_export.py
# Must have exclusive access to davinci0/2/4/6. Never auto-replaces a container.
bash minicpm_o55/scripts/run_minicpm_o55_310p.sh
docker logs -f minicpm-o55-stage1
bash minicpm_o55/tests/check_runtime.sh
python3 minicpm_o55/tests/smoke_omni.py --cases text,tool
python3 minicpm_o55/tests/smoke_omni.py --cases image,speech,audio --save-wav /tmp/o55.wav
python3 minicpm_o55/tests/bench_310p.py --tokens 64 --repeat 32 --batches 1 4
```

The CPU-only converter writes to a temporary staging directory, verifies each output's safetensors keys, and atomically publishes `/home/models/MiniCPM-o-5_5-w8a8` only on success. It refuses an existing destination. A cold rotating disk can be slower with more concurrent shard readers. `audit_export.py` independently verifies **every** baseline tensor name, shape, dtype, byte range, ModelSlim entry, and index total. `--dense` is an experimental alternative recipe for a *different* destination; the audit intentionally requires the conservative experts-only baseline.

## Why the split

The installed vLLM `MiniCPMO` accepts 2.6 and 4.5 only. The 5.5 upstream implementation constructs a `qwen3_5_moe_text` decoder in its `llm` attribute. Removing just that prefix and setting `architectures=["Qwen3_5MoeForCausalLM"]` targets the installed non-CUDA vLLM implementation. Its loader fuses `in_proj_qkv/z`, `in_proj_b/a`, and Q/K/V using its existing mappings. Preserve all 40 layers (30 GDN, 10 gated full attention), 16 query / 2 replicated KV heads with head_dim 256, partial interleaved MRoPE `[11,11,10]`, tokenizer, original tools Jinja, and EOS IDs. Although `mtp_num_hidden_layers=1` appears in the original config, there are **zero MTP tensors**. The generated config sets this to zero and no speculative draft is launched.

Each packed `[256,1024,2048]` gate/up becomes two independent `[512,2048]` matrices per expert and each `[256,2048,512]` down becomes `[2048,512]`. Use per-output-channel `max(abs(row))/127`, nearest rounding, symmetric signed INT8 with FP32 `[out,1]` scale and zero offset. Only these 30,720 routed projections get `W8A8_DYNAMIC` in the baseline. Dense layers, all norms, router, shared expert, embeddings, LM head, towers, and especially the GDN `in_proj_a/b` (vLLM `in_proj_ba`) stay FP16. `omni/` under the quantized output is a separate FP16 tower index, never part of the vLLM text loader. The **original** token2wav assets are not re-quantized. TP reductions use FP32 accumulation and KV is FP16.

## Gateway and constraints

- Default public API is loopback `127.0.0.1:18004`: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/audio/speech`. The private vLLM backend is loopback `18005` only. `/health` reports **backend** readiness, not the result of image, audio, or TTS checks. Text including tools and SSE is proxied natively. The gateway strips client-supplied request IDs.
- Image `image_url` data URIs and `input_audio` inline WAV use native processor + vision/Whisper + resampler/projection through `MediaFrontend`. The gateway publishes finite FP16 embeddings, original token IDs, T/H/W canvas positions and delta to a private temporary safetensors file. Each worker validates the prompt ID list, replaces prefill embeddings chunk by chunk, and stages canvas positions + decode delta in the 310P MRv2 state. Worker acknowledgments are mandatory. Prefix caching stays **off**: different images can have identical placeholder IDs. No global feature slot or cross-request prefix reuse.
- `POST /v1/audio/speech` takes `{ "model":"openbmb/MiniCPM-o-5_5", "input":"The sky is blue.", "voice":"en", "response_format":"wav" }` (`en`/`zh` bundled voices; `wav` or `pcm`). For chat `modalities:["text","audio"]`, synthesize the final answer in a second pass. The native Talker needs token embeddings **and** normalized semantic projections. Use a teacher-forced prefill with the reference prompt and `tts_bos`; rank 0 captures post-final-norm hidden states for the speech span only. Verify contiguous alignment, then call `TTSEngine` and native Token2wav. The default uses host towers; `MEDIA_DEVICE` and `TTS_DEVICE` are independently configurable. Do not assume NPU encoder/decoder support without parity testing. Token2wav's FP64/complex ops are host-only.
- Stage 1 media is serialized, `n=1`, nonstreaming without tools. No duplex session emulation or voice fallback. Keep access restricted to trusted local callers. The smoke suite transcribes the actual generated waveform, not text copied from the TTS input. To test audio independently, use `--cases audio --audio example.wav --expect-audio 'expected phrase'`.
- SSE benchmark reports request TTFT (including frontend and queueing), effective output TPS from first to last content, and aggregate wall-clock TPS at T=0.6, p=.95, k=20. It is **not** a kernel profiler or a pure prefill measurement. Check all four `/proc` mappings and inspect long-form quality before any cutover.

**Important runtime detail:** `Qwen3_5ForCausalLMConfig.verify_and_update_config` in this image removes `mrope_section` and `mrope_interleaved` even when the source config contains both. The `sitecustomize` hook for `mrope_mode=canvas` delegates to the *conditional generation verifier* (same SSM validation, no destructive RoPE edits) without changing the actual decoder class. The four-rank media acknowledgment check fails closed if the resulting MRv2 state has no RoPE table. A successful text probe alone would not catch this.

**Optional Stage 2 lab controls** (off by default): `ENFORCE_EAGER=0 O55_STAGE2=audit NAME=minicpm-o55-graph` selects `FULL_DECODE_ONLY` at batch sizes 1,2,4 and logs capture/replay via `../csrc/stage2_310p.py`. See `../csrc/README.md` for its other flags and DSO dependencies. Stop the existing lab container first and use a fresh name. Compare identical sampling, no prefix caching, same input and generation lengths, and the same full media tests before enabling any optional code.

## Stage 1b measured baseline (single host, no router)

`minicpm-o55-stage1b`, four `Worker_TP*` mappings for SHM v7 SHA256 `7f72e134405f577dde5dc9b0302d44387aa73fee6702a73e86bed5b6fe364762`, default eager arguments. All source hashes verified before conversion. Audit: 92,773 text tensors (37,359,379,712 bytes), 1,028 tower tensors (2,569,682,084 bytes), worst expert relative L2 0.01946. Actual text-model load 9.32 GiB/rank; 3 GiB KV/rank, reported capacity 301,539 logical tokens, configured max 32,768/request and 4 sequences. `npu-smi` after benchmark: 18,086–18,089 / 21,524 MB per card including system usage.

- Eager SSE, one run, `--tokens 48 --repeat 32 --batches 1 4`, 289 input tokens: B1 TTFT 0.8749 s, decode 4.653 tok/s; B4 TTFT 0.8234–2.2385 s, aggregate decode 15.213 tok/s (14.566 end-to-end). Asynchronous arrivals were staggered; these are client-level rates.
- Uncached B1 `--tokens 8 --repeat 128 --batches 1` (1,057 prompt tokens): 1.2263 s TTFT. Isolated rerun TTFT 1.2804 s; `:18005/metrics` delta of `vllm:request_prefill_time_seconds_sum` was 1.2528 s, count +1, `vllm:request_prefill_kv_computed_tokens_sum` +1,057.
- HTTP through the gateway: Chinese QA `巴黎`, arithmetic `56`, parsed `lookup_weather({"city":"Paris"})`, red PNG recognized (32.99 s including cold CPU tower). Native speech `The sky is blue.` took 87.74 s cold, output mono 24 kHz PCM16, 43,200 frames. The same WAV passed back through `input_audio` yielded that exact transcript in 4.59 s. These are smoke results, not a general quality/voice evaluation or a real-time speech claim.
