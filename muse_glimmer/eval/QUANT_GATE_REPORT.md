# Muse Glimmer 1.5 30B — Ascend 310P3 W8A8 Quantization, Distribution & Quality Gate Report

Branch: `swarm/sw-mxv9igbv-9j67/quant-neon`

## 1. Offline W8A8_DYNAMIC Quantization Artifacts (Verified `passed: true`)

| Model | Source (BF16) | Output (`*-w8a8-310p`) | Compression | Quantized Layers | Protected (`FLOAT` / FP16+FP32) | BF16 Remaining | SQNR (Mean / Worst) | Static Verifier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Muse-Glimmer-1.5-30B`** | `59.55 GB` (12 shards) | `35.83 GB` (`27` files, `35,860,178,898 B`) | **`0.602×`** | `364` (52L × `{q,k,v,o}` + `mlp.{gate,up,down}`) | `1,072` (`lm_head`, `embed_tokens`, 52× `self_attn.gate_proj`, 209 norms, 809 ViT-G/14 + adapter + projection) | **`0`** | `39.08 dB` / `32.39 dB` (resumed run only) | **`passed: true`** |
| **`Muse-Glimmer-1.5-30B-assistant`** | `5.54 GB` (1 file) | `3.22 GB` (`9` files, `3,215,274,214 B`) | **`0.580×`** | `35` (5L × `{q,k,v,o}` + `mlp.{gate,up,down}`) | `46` (`fc`, `candidate_selector.*`, `*_conv.*`, all norms) | **`0`** | `39.61 dB` / `37.38 dB` | **`passed: true`** |

- The main conversion was interrupted after four shards. On resume, only the remaining eight shards were measured for the table's SQNR and protected-weight peak. Earlier individual shard logs included an SQNR minimum of `31.18 dB`; `39.08 dB` is **not** a 364-layer mean.
- For new conversions, use a separate, non-overlapping `--dst` directory. `--skip-existing` checks safetensors file length, names, dtypes, shapes, and the requested quantization policy without reading all source weights. **Only resume the same immutable source revision**: header checks do not detect data changes with an identical tensor schema. `quant_report.json` lists `resumed_shards` and `measured_w8a8_layers`; statistics exclude resumed shards and are null when nothing was measured.
- Main model format: ModelSlim `--quantization ascend` (`quant_model_description.json` with original HF checkpoint keys mapped via `MuseGlimmerForCausalLM.hf_to_vllm_mapper.get_rename_mapper()`), `weight` `int8 [out, in]`, `weight_scale` `float32 [out, 1]` strictly positive & finite, `weight_offset` `float32 [out, 1]` all zeros, `config.json` `dtype="float16"`, `max_float_abs = 5.4062`.
- Per-card HBM measured on `ljsan4` (`TP=4`, 4× Atlas 300I Pro, 21.5 GiB/card):
  - Full Multimodal (`W8A8 LLM + 50L FP16 ViT-G/14`): **`12.42 GiB/card`** (leaves `79,692` KV tokens at `MAX_LEN=32768`).
  - Text-only (`--language-model-only` on `ljsan2`): **`9.50 GiB/card`** (leaves `149,436` KV tokens in ACLGraph `G2`).

## 2. Cluster LAN Distribution (`VERIFIED_OK`, Zero Touch on `ljsan3`)

Distributed in parallel via `muse_glimmer/scripts/distribute_muse_models.sh` (`ljsan4 -> ljsan2 (192.168.1.14) & ljsan1 (192.168.1.13)`, SSH port `9221`). The initial rsync verification covered file counts and aggregate sizes:

- `Muse-Glimmer-1.5-30B-w8a8-310p`: `27 files / 35,860,178,898 bytes` matched identically on `ljsan4`, `ljsan2`, `ljsan1`.
- `Muse-Glimmer-1.5-30B-assistant-w8a8-310p`: `9 files / 3,215,274,214 bytes` matched identically on `ljsan4`, `ljsan2`, `ljsan1`.
- `Muse-Glimmer-1.5-30B-assistant` (BF16): `7 files / 5,544,365,883 bytes` matched identically on `ljsan4`, `ljsan2`, `ljsan1`.

**Subsequent full weight verification:** on each of `ljsan1`, `ljsan2`, `ljsan4`, read all 12 W8A8 target shards, the W8A8 assistant and the original BF16 assistant with `sha256sum`. All 14 path/digest pairs agreed on all three hosts (42 files read). The sorted [MODEL_WEIGHTS.sha256](MODEL_WEIGHTS.sha256) manifest itself has SHA-256 `d111c750e526bded809ee250133e5a96f4438fcf08735a4617476c208243638d`. This checks the deployed safetensors files, not configs, upstream provenance or the undelivered BF16 target.

```bash
# On a test host, from the repository root:
manifest="$PWD/muse_glimmer/eval/MODEL_WEIGHTS.sha256"
(cd /home/models && sha256sum -c "$manifest")
```

## 3. Accuracy Gate 1: FP16 vs W8A8 Token-Forcing KL (`k3_kl <= 0.05`, Zero Nonfinite)

Evaluated across `muse_glimmer/eval/prompts_muse_parity.jsonl` (`12` diverse prompts: Chinese technical/finance, English STEM/math, Python/C++/SQL code, JSON tool schema; `1,211` scored tokens):

| Configuration | Reference | `k3_kl` (Gate `<= 0.05`) | `nonfinite` | `top1_exact_rate` | `mean_abs_diff` | `p95 / p99` | `rel_l2` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ljsan4` Native W8A8 + ViT (`muse-arch-int8`)** | `ljsan4` FP16 (`02e8bddf`) | **`0.029803`** | **`0`** | **`94.38%`** | `0.10526` | `0.4717 / 0.9357` | `0.0770` | **PASS** |
| **`ljsan2` W8A8 + SWA/SHM ACLGraph (`G2`)** | `ljsan4` FP16 (`02e8bddf`) | **`0.030822`** | **`0`** | **`95.21%`** | `0.10634` | — | — | **PASS** |
| `ljsan2` W8A8 + SWA/SHM + `vector_plugin` (`G3`) | `ljsan4` FP16 (`02e8bddf`) | `0.070635` | `0` | `95.87%` | `0.11507` | — | — | FAIL (Vector enabled during prefill) |
| `ljsan2` W8A8 (`G4`: Vector only during graph decode) | `ljsan4` FP16 (`02e8bddf`) | `0.029803` | `0` | `94.38%` | `0.10526` | `0.4717 / 0.9357` | `0.0770` | PASS (prompt only) |
| `ljsan2` W8A8 (`G5`: Vector norm) | `ljsan4` FP16 (`02e8bddf`) | `0.045245` | `0` | `95.05%` | `0.10607` | — | — | PASS (prompt only) |

`k3_kl` here is the fixed-corpus mean `expm1(candidate_logp - ref_logp) - (candidate_logp - ref_logp)`, not a full-vocabulary KL measurement. It is a regression gate on **teacher-forced prompt scoring only**. G4 matched the native W8A8 prompt logprobs exactly; no conclusion about ACLGraph decode or DFlash acceptance follows. The separate native W8A8→G5 comparison was `0.050327` and is diagnostic only. Top-1 agreement compares returned token strings, not token IDs.

The native W8A8 vs FP16 result was rechecked offline with the strict snapshot checks. SHA-256: FP16 `02e8bddf530d8876c9b962290c50134c48ae907776004ff51e97fffb8e9771f6`, W8A8 `f7c9aa580b994a9b49389b076afb4728752e21d1e26819360206ebffb3c04003`.

```bash
python3 muse_glimmer/eval/token_forcing_kl.py compare \
  --ref /tmp/muse_ref_fp16_logprobs.jsonl --cand /tmp/muse_cand_w8a8_logprobs.jsonl
```

## 4. G4 multimodal generation checks: template default 1/3, low 3/3

`ljsan4` used the same 32K multimodal W8A8 + FP16 ViT instance (`muse-ljsan4-verify`, G4 decode-only Vector, 2,048-token prefill chunks). Its 12 prompt-score snapshots are byte-identical to the native W8A8 JSONL above, including top-1 token strings. See [G4_STRICT_RESULTS.json](G4_STRICT_RESULTS.json) for checks, commit IDs, and hashes of the raw evidence under `/tmp/muse-quant-g4-d8ec246` on that host.

Sampling for both runs: `temperature=0.6, top_p=0.95, top_k=20`, 2,048 output tokens including reasoning (384 for the tool call). Only final `content` was scored. Each cell is one sample; each suite was serial, but the low run overlapped an unrelated smoke client, so these are not throughput measurements.

| Check | Template default (`xhigh`) | Explicit `low` |
| --- | --- | --- |
| Chinese SWA explanation + pseudocode | FAIL: `length`, 2,048 tokens, no final body | PASS: `stop`, 1,601 tokens, 2,914 visible characters |
| English Dijkstra code | FAIL: `length`, 2,048 tokens, no usable code | PASS: `stop`, 370 tokens, 1,116 visible characters, `def` + `heapq` |
| Structured tool | PASS: one `get_weather` call, Beijing | PASS: one `get_weather` call, Beijing |

For short response budgets, try `chat_template_kwargs={"reasoning_effort":"low"}`. This sets effort, not a hard reasoning-token cap. Code markers are a formatting smoke test, not proof of algorithm correctness. The two results are reported separately; the successful low run does not erase default-mode truncations.

```bash
python3 muse_glimmer/eval/eval_muse_quality.py suite --model "$SERVED_MODEL" --max-tokens 2048
python3 muse_glimmer/eval/eval_muse_quality.py suite --model "$SERVED_MODEL" --max-tokens 2048 --reasoning-effort low
```

**No GPQA Diamond score.** The earlier 9/10 used locally authored STEM questions and a scorer that accepted reasoning-only answers. That score is withdrawn. The replacement STEM smoke run was cancelled before completion; no result was computed. For a formal evaluation, provide an authorized Diamond JSONL export (`Question`, `Correct Answer`, `Incorrect Answer 1` through `Incorrect Answer 3`, or `question`, `choices`, `answer` in A–D format). Use `gpqa --dataset "$GPQA_DIAMOND_JSONL" --limit 10 --min-accuracy "$REQUIRED_ACCURACY" --model "$SERVED_MODEL"` with the evaluator above. Without a dataset, only `stem_smoke` is reported. Truncated or missing answers count as misses.

## 5. Offline CPU Unit Tests

Verified inside `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` (`TORCH_DEVICE_BACKEND_AUTOLOAD=0`):
```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m unittest muse_glimmer/tests/test_quantize_muse_w8a8.py -v
# Ran 5 tests in 14.913s — OK
```

After the scorer and resume hardening, local Python 3.12 CPU regression tests (without live vLLM imports):

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m pytest -q muse_glimmer/tests/{test_quantize_muse_w8a8,test_muse_quant_gates}.py
# 18 passed, 5 subtests passed
```
