# Muse Glimmer 1.5 on vLLM 0.34 / Ascend 310P3

Target: `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` (vLLM `62d4bc3`,
vllm-ascend `f76408ca5`, Transformers 5.19). This is an **opt-in** port of
vLLM PR #51655 `6adad08767583f52eb4d2122111af0bf638ed5e6`, not a replacement
for the entire vLLM installation. The scripts assume an idle, dedicated host
with 4×310P3 (`davinci0,2,4,6`), not a shared production node.

## Eager correctness baseline

From the repo root, build or supply the host-SHM transport. The launcher
requires `qwen38_v2/patches/runtime_27b_310p.py` from this repository. Only
the communicator installer is called (not the Qwen model/sampler patches).

```bash
# Either use muse_glimmer/csrc/build/libcomm_muse.so or an explicit v12 path:
export SHM_HCCL_LIB_PATH=/home/models/q38-v12-prod/lab/libcomm_v12.so
NAME=muse-fp16 bash muse_glimmer/scripts/run_muse_eager_310p.sh
docker logs -f muse-fp16
# In another shell, after startup (not just /health):
python3 muse_glimmer/tests/probe_eager_server.py
python3 muse_glimmer/eval/token_forcing_kl.py dump \
  --base-url http://127.0.0.1:18004/v1 --model Muse-Glimmer-1.5-30B \
  --prompts muse_glimmer/eval/prompts_muse_parity.jsonl \
  --out /tmp/muse_ref_fp16_logprobs.jsonl

# Stop just the test process before switching models. No docker rm, global
# cache cleaning, driver changes or removal of production rollback containers.
docker stop muse-fp16
NAME=muse-int8 MODEL=/home/models/Muse-Glimmer-1.5-30B-w8a8-310p \
  MAX_LEN=32768 bash muse_glimmer/scripts/run_muse_eager_310p.sh
# Wait for startup, then:
python3 muse_glimmer/eval/token_forcing_kl.py compare \
  --ref /tmp/muse_ref_fp16_logprobs.jsonl --cand-url http://127.0.0.1:18004/v1 \
  --model Muse-Glimmer-1.5-30B --max-k3-kl 0.05 --require-zero-nonfinite
```

The launcher binds only `127.0.0.1:18004`, uses private 4 GiB `/dev/shm` and
a separate cache per container name. FP16 uses `--language-model-only` to
fit; the presence of `quant_model_description.json` selects the multimodal
`--quantization ascend` path instead. With no explicit plugin list the latter
also enables `muse_glimmer.mm.vit_310p`, one image and one video (8 profiling
frames), matching the validated W8A8 setup. Set `MM_IMAGE_LIMIT=2` to enable
dual-image requests, as used for the mixed-resolution OCR checks. If
overriding the plugin list, retain
`muse_shm_310p` and the ViT plugin for a multimodal deployment. All runs require `--dtype float16`.
The short arithmetic, tool-calling and >2048-token retrieval probes are smoke
tests, not a substitute for logprob parity or an attention benchmark.

## Hook contract

Mount the repo and set these variables **before starting Python**:

```bash
export PYTHONPATH="$PWD/muse_glimmer/patches:$PWD:${PYTHONPATH:-}"
export MUSE_GLIMMER_310P_PATCHES=1
export MUSE_GLIMMER_PLUGINS=muse_shm_310p
```

Comma-separated extra plugin modules must expose `install()` and must not
import torch/vLLM at startup. Use `from register_muse_glimmer_310p import
on_module_imported` and `on_module_imported(fully_qualified_name, callback)`;
callbacks receive the loaded module in registration order. `sitecustomize`
installs the hooks in API, registry and spawned worker processes alike.

- Both architecture names are already in the image registry. Keep its
  `MuseGlimmerForCausalLM` (also exposed as `MuseGlimmerForConditionalGeneration`),
  ViT, packed mapper, `SupportsEagle3`, output multiplier and softcap. Use
  v0.34's split media API and flat patches + `*_grid_thw` from the released
  Transformers processors; the PR's four-argument `_call_hf_processor` and
  raw image tensors are incompatible. The parser entry points reuse the
  image's updated Muse parsers in Glimmer compatibility mode.
- Restore the PR's native/flat and nested config loading, weightless QK and
  embedding RMSNorm, `(1+w)` sandwich norm (FP32 including `eps=1e-8`), and
  conditional gate/QK flags. 32 Q, 2 KV, TP=4 gives 8 local Q and 1 local KV
  head, with KV duplication by `QKVParallelLinear`. Per-channel gate shape
  is `[T,1024]`, not `[T,8]`. Do not redivide the HF `3.87` by `sqrt(128)`.
- `AscendAttentionBackendImpl310` ignores SWA, unlike its 910 parent. For
  requests crossing the 2048-token boundary the eager fallback reads live
  pages only and computes suffix-aligned tiled attention. Use **TP=4,
  `--enforce-eager --no-async-scheduling`** for this reference path. It is
  not suitable for graph replay or performance claims. vLLM-Ascend may
  override `--block-size 64` with 128 on chunked prefill; both are supported
  by this reference. Do not use a fixed NZ64 kernel on an NZ128 cache.

The launcher is eager by default. For isolated graph experiments only,
`ENFORCE_EAGER=0` selects `FULL_DECODE_ONLY` capture sizes 1–4 and defaults
`MAX_NUM_SEQS=4`. The graph JSON sets `mode: 0` to disable torch.compile
(Dynamo does not trace the device-pointer checks in older 310P wrappers),
not to disable ACLGraph itself. This requires a built `libmuse_attention.so` and explicitly
including `muse_glimmer.csrc.plugin` in `MUSE_GLIMMER_PLUGINS`. Validate each
changed configuration against the same golden snapshot before using it.
The launcher passes `SHM_HCCL_OMP_MIN_ELEMS=16384`,
`SHM_HCCL_OMP_MAX_ELEMS=65536`, and `MUSE_VECTOR_POLICY=decode` into Docker
by default. The last variable applies only when `muse_glimmer.csrc.vector_plugin`
is explicitly loaded. `decode` retains the native prefill reductions. Override
these defaults on the host for controlled experiments, not by editing the image.

The MRv2 prompt logprob path in this image contains unguarded Triton calls.
`muse_prompt_logprobs.py` replaces the three prompt-only helpers, keeping
vLLM's batching, next-token alignment, and chunk aggregation. It scores FP32
logprobs on CPU in 16-row chunks; this path is for diagnostics, not speed.

## CPU tests in the target image

Mount driver libraries read-only for torch_npu's dynamic dependencies. No
NPU devices or network are required. Omit the SHM plugin for CPU-only tests.

```bash
PYTHONPATH="$PWD/muse_glimmer/patches:$PWD:${PYTHONPATH:-}" \
MUSE_GLIMMER_310P_PATCHES=1 MUSE_GLIMMER_PLUGINS='' HF_HUB_OFFLINE=1 \
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 \
python -m pytest -q muse_glimmer/tests/test_muse_glimmer_port.py
```

## Observed eager validation (single 4×310P3 host)

The 12 prompts in `eval/prompts_muse_parity.jsonl` scored 1211 tokens.
The stock W8A8 linear kernels + ViT plugin + reference SWA versus FP16 text
baseline yielded `k3_kl=0.0298034844`, 0 nonfinite, 94.38% top-1 agreement
and max absolute logprob difference 2.66275. These numbers are specific to
this sample, not a claim of bit-exactness or a result for custom kernels.
Both runs used the same v12 SHM library (SHA256
`1bbffd78471e54ec5f1e0c5f072624dd935deaf0f9a147d13f15eb23f7496ea7`).

The W8A8 server with `MAX_LEN=32768` passed Chinese arithmetic, English
`get_weather(city=Paris)`, a generated red-rectangle image and first-line
reference-number recall in a 32121-token prompt. Reproduce the probes with
`python3 muse_glimmer/tests/probe_eager_server.py --image --window-lines 3550`.
These probes measure correctness; elapsed times include any queueing. No
200K or ACLGraph validation is implied by the 32K eager run.

## Explicit 200K text-only KV plan (optional)

The v0.34 `NPUWorker310` override normally ignores `--kv-cache-memory-bytes`,
halves profiled free space, then scales down for the four KV groups. To keep
profiling but honor explicit **physical, per-card** bytes, add `muse_kv_310p`
to the plugin list. It scales the explicit budget to the planner once and
rejects a value above the profiled, unhalved budget. Without an explicit CLI
value the conservative stock sizing remains in effect. Workspace, graph and
other allocations still need additional headroom; do not apply the text-only
value to a different model, multimodal run or drafter without profiling.

Example with stock projections and vector ops, the custom SWA kernel and
existing v12 SHM (run from the repository root on a free test node):

```bash
# Build the attention kernel inside the 310P image first:
bash muse_glimmer/csrc/build.sh attention
# Then launch on the host:
NAME=muse-arch-long MODEL=/home/models/Muse-Glimmer-1.5-30B-w8a8-310p \
  SHM_HCCL_LIB_PATH=/home/models/q38-v12-prod/lab/libcomm_v12.so \
  MAX_LEN=204800 BATCH_TOKENS=4096 GPU_MEM=.90 ENFORCE_EAGER=0 \
  MUSE_GLIMMER_PLUGINS=muse_shm_310p,muse_kv_310p,muse_glimmer.csrc.plugin \
  bash muse_glimmer/scripts/run_muse_eager_310p.sh \
    --language-model-only --kv-cache-memory-bytes 6442450944
```

Measured with the SWA plugin at `3a34529` on the target image: physical 6 GiB
per rank → planner 1.50 GiB → reported capacity 221,563 tokens; four decode
graphs took 0.34 GiB per rank. The same short 1211-token FP16 logprob gate
returned `k3_kl=0.03082158`, top-1 agreement 95.21%, zero nonfinite values.
This short gate is not a long-context test. Use a fresh salted prompt, require
nonempty answer text and correct recall, and check per-request cached-token
counts and server-side preemption counters separately for the long run.

A separate single-node run with `bench_muse_graph --lengths 200000
--cool-seconds 60` (seed `1959333144`) sent **200,563 prompt tokens** and
received 29 generated tokens. The first-line random number was recalled
exactly in the answer, with `cached_tokens=0`, no prefix hits and no
preemptions. This establishes single-request text capacity, not general
long-context accuracy. **Not a formal speed result:** pre-run temperatures
were `[55,63,60,64] °C` (`cooled=false`), rising to 86 °C during prefill.
First nonempty delta was 363.596 s, first actual answer text 365.658 s and
end-to-end latency 365.750 s. After retrieval the stricter `d8ec246`
logprob checker reproduced the short-prompt result above; the 200K prompt
itself was not scored for KL.
