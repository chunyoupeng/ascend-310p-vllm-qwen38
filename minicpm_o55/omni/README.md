# MiniCPM-o 5.5 media and speech bridge

Run this in the **gateway process only**, not in vLLM's interpreter. The local checkpoint must be trusted: this package imports its Python modules, loads local custom processors and reads the supplied HyperPyYAML configs. The BF16 5.5 release uses `stepaudio2.Token2wav` from `minicpmo-utils`, **not** the AWQ repo's Python code. No network downloads are needed at runtime. The main model directory is required even when `weights_dir` points to the optional FP16 `omni/` ancillary export: the processor, word embeddings, reference WAVs and vocoders still come from the original release.

## CPU gateway overlay, ARM64

Tested base `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`: Python 3.12, torch/torchaudio 2.10.0+cpu, torchvision 0.25, torch_npu 2.10.0.post7, transformers 5.19, numpy 1.26.4, scipy 1.13.1, soundfile 0.14, pillow 13, av 19, einops 0.8.2, safetensors 0.8, tokenizers 0.23.3, huggingface_hub 2.5. The base transformers can import the model but lacks the `cache` interface used here. `overlay-requirements.txt` adds 5.27.0, kernels, StepAudio2 + S3, ONNX/ORT, HyperPyYAML, librosa and their missing dependencies. These are deliberate **inference-only** pins: retain the image's torch/torchaudio, pillow, numpy and einops. PyAV handles video frames; decord, moviepy, ffmpeg CLI, CUDA kernels and accelerate aren't needed for this path. `librosa` is only used for its mel filter, not the full upstream multimedia distribution.

Build from the same ARM64 image, in the repository root with `/home/models` mounted, without any device mounts. The `wheels` directory can be prepared on a connected ARM host and copied over. `minicpmo-utils` 2.0.7 ships as an sdist; the image has setuptools/wheel for the offline build.

```bash
export OVERLAY=/home/models/o55-media
mkdir -p "$OVERLAY/wheels"
python -m pip download --no-deps -d "$OVERLAY/wheels" -r minicpm_o55/omni/overlay-requirements.txt
python -m pip install --no-index --no-deps --no-build-isolation \
  --find-links "$OVERLAY/wheels" -t "$OVERLAY/site" -r minicpm_o55/omni/overlay-requirements.txt
```

The verified ARM64 wheels and installed overlay on `ljsan1` are `/home/models/o55-media/{wheels,site}`. Do not set this `PYTHONPATH` globally. CPU-only example (no NPU or driver mounts):

```bash
export PYTHONPATH="$PWD:$OVERLAY/site" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
export O55_SRC=/home/models/MiniCPM-o-5_5 TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m unittest discover -v -s minicpm_o55/tests -p 'test_omni*.py'
python -m minicpm_o55.omni.smoke "$O55_SRC" --tts
```

`smoke` defaults to CPU and hides the unavailable `torch_npu` package before transformers imports there. With an exclusive NPU allocation and driver mounts only, unset `TORCH_DEVICE_BACKEND_AUTOLOAD` and use `--device npu:0` for an independent smoke test. Do not allocate a second container on an occupied NPU. The smoke diagnostic uses synthetic hidden states solely to check that the Talker, reference prompt and vocoders run. For real speech, pass `--hidden FILE` with `hidden` from the rank-0 teacher-forced prefill of the exact diagnostic phrase, or exercise the integrated `/v1/audio/speech` endpoint. CPU startup is I/O-heavy; avoid warming encoders and vocoders during other large checkpoint writes.

## Gateway contract

- `MediaFrontend(model_dir, device='cpu').prepare(messages, ...)` uses HF's image slicing, `16x` merger, Whisper log mel + chunk mask, projection and canvas code. One unpadded prompt per request. `PreparedPrompt` includes `token_ids`, CPU FP16 `embeddings[S,2048]`, int64 `position_ids[3,S]` in T/H/W order, and `rope_delta`. Do not send HF's extra causal text row as a rotary axis. Use `logical_position + rope_delta` for all three decode axes. CPU may use `dtype=torch.float32` internally for troubleshooting. Encoders load lazily, using strict state-dict keys with no language-model construction.
- Input: text, PIL images, mono 16 kHz float arrays, OpenAI `image_url`/`input_audio` with inline base64, and `video_url` MP4 data URIs. Video takes the first 16 sampled frames (about 1 fps); send audio separately. No fetching arbitrary URLs or opening request-supplied paths. Audio is decoded via libsndfile and resampled; raw/headerless PCM is not accepted. Keep inputs within the gateway body/context limits as well as the frontend limits.
- `p, start, end = f.prepare_speech(text, voice='zh')` uses the supplied reference both in the voice cloning system message and in Token2wav. Capture **post-final-norm** rank-0 LLM rows `[start:end]` while prefilling `p`. Do not shift one position or substitute token embeddings. `TTSEngine(model_dir).synthesize(p.token_ids[start:end], hidden, voice='zh', response_format='wav')` returns mono 24 kHz WAV (or `pcm`/`pcm16` raw signed little-endian). Only `en` and `zh` map to bundled voices. The OpenAI gateway wraps the result for `/v1/audio/speech` and chat audio.
- `engine.stream(ids, hidden, voice='en')` yields raw PCM16 bytes as codes arrive, using causal HiFT with 25 new codes + 3 lookahead. This is a Python streaming interface, not an HTTP SSE route. Whole-utterance output uses original HiFT. The mutable stream cache is serialized and reset per request. Talker generation fails on an empty sequence or a missing EOS at the code cap; shorten the input rather than returning truncated speech. StepAudio2 remains on CPU (FP32 and float64 phase, complex ISTFT and ONNX CPU), even when the Talker runs on an NPU.
