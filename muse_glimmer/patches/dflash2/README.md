# DFlash-2 / Muse Glimmer 1.5 on 310P3

Opt-in only. Run from the repository root; the launcher uses the 310P v0.34
image, four devices, an independent container/cache, TP4 and loopback port
18004. It does **not** stop other services or decide whether the NPUs are free.
Use one experimental container at a time. This is a text-only launcher.

```bash
# In the target CANN 9.3 310P image with the repo mounted read-write:
bash muse_glimmer/csrc/build.sh comm attention
bash muse_glimmer/csrc/build_dflash2_muse_310p.sh
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m pytest -q muse_glimmer/tests/test_dflash2_muse.py

# On an idle host, after the above binaries were built:
MUSE_DFLASH2_BLOCK_SIZE=8 NAME=muse-dflash-q8 bash muse_glimmer/scripts/run_muse_dflash2_310p.sh
# Wait for /health. Do not send any other traffic while collecting counters.
python3 -m muse_glimmer.bench.bench_dflash2_310p --tokens 128 --batch 1 4
# Separately, with the first instance stopped, for a 1+15 comparison:
MUSE_DFLASH2_BLOCK_SIZE=16 NAME=muse-dflash-q16 bash muse_glimmer/scripts/run_muse_dflash2_310p.sh
```

Default checkpoints are `/home/models/Muse-Glimmer-1.5-30B-w8a8-310p` and
`/home/models/Muse-Glimmer-1.5-30B-assistant-w8a8-310p`. `MODEL` and
`ASSISTANT` select alternative host paths. The assistant can also be the
original BF16 checkpoint (converted on load). The assistant's `fc` and
selector are not quantized. The K/V projection for context reuses the
corresponding K/V checkpoint weights and their scales; do not expect a
separate `fused_ctx_kv_proj` tensor on disk.

The launcher uses the native `dflash` configuration, *not* a target MTP
head. vLLM handles registration and scheduling. For this opt-in process:

- Restore stock vLLM's `DFlash2DraftModel` inspector rather than the Ascend
  Kimi/FLA implementation, unavailable in this 310P image. The 310P runner
  and sampler factories each check `method == 'mtp'`; the compatibility
  hooks satisfy the checks locally and restore the real method afterwards.
- Use a private binding of `qwen38_v2/patches/dflash2_opt_27b.py` for the
  5-layer block model and ring. Keep shared raw embeddings and LM head,
  NEOX theta=500000 and post-layer taps `(2,14,26,38,50)`. The target's
  multiplier and cap are applied once to the verifier's logits, *not* to
  the proposal unless the assistant itself configures those transforms.
- Draft attention (`8Q/2KV`, TP-local) attends non-causally to the current
  block plus valid context positions `[anchor-2048, anchor)`. No target
  single-KV kernel runs on this path. Each request has its own 10 MiB FP16
  ring (`2 * 5 * 2 * 2048 * 128 * 2` bytes) plus position tags. A reused
  slot is invalidated on admission, even if its request ID was reused.
- Width 16 is native; width 8 is an inference-time ablation on the same
  checkpoint. The target captures B1/2/4 in `FULL_DECODE_ONLY`, `mode=0`
  (M8/16/32 or M16/32/64). The draft has separate contiguous and indexed
  graph paths and an optional B1 context graph. Do not assume capture from
  startup flags alone: check for capture failures and count actual graphs.
  The launcher disables MM by default. The initial plugin’s activation NZ conversion
  uses an uncapturable `Identity` ACL op on M8/16/32. Only enable
  `MUSE_DFLASH2_MM=1` after building the ND-input revision (`b59e1eb` or
  newer) via `bash muse_glimmer/csrc/build.sh mm`.
- For B>1, `decode_tps` sums individual SSE decode rates; `wall_tps` uses
  total output tokens / batch wall time including prefill. `acceptance` is
  accepted/drafted tokens, `accepted_per_draft` excludes the mandatory token,
  `step_tokens` includes it. Prometheus deltas cover the whole isolated batch
  once. Bounded top-k and pure temperature must both be tested, not greedy.

## Prefix / long contexts

`PREFIX=1` opts into scheduler and worker history, plus offset-aware CoW
and cache zeroing. Up to 64 draft snapshots/rank are held in host memory
(~640 MiB/rank plus position metadata), not in the target page allocator.
The scheduler requires a live full-attention block generation witness;
worker restore additionally checks the nonce, boundary and exact token
identity. A miss is allowed: never assume target-prefix reuse implies a
matching draft snapshot. Probe with a fresh random prompt and divergent tails:

```bash
# Only on an otherwise idle instance launched with PREFIX=1:
python3 -m muse_glimmer.bench.probe_dflash2_prefix --repeats 460
# Also requires actual KV capacity >= the tokenized prompt + output reserve:
python3 -m muse_glimmer.bench.probe_dflash2_prefix --repeats 11100
```

Do not extrapolate the 100K/200K CPU ring tests to real model capacity. Use
the live server's reported cache budget and measured usage fields; a larger
`MAX_LEN` by itself cannot enlarge the KV pool. The full-attention lower bound
alone is 6656 bytes/token/rank, and the 310P runner further scales the hybrid
budget and reserves workspace. Dynamic batch, chunk size, memory utilization
and the presence of a vision encoder all affect capacity.

Optional integrations: `MUSE_DFLASH2_G4=1` requires the NUMA and vector
plugins plus `bash muse_glimmer/csrc/build.sh vector`. The default G4 vector
policy only changes captured decode. `MUSE_KV_BYTES=<positive integer>` requires
`muse_kv_310p` and specifies the cache's physical bytes per card, not the
scaled scheduler budget. Request only a profiled amount leaving workspace for
verification and graph capture; do not exceed the device's *startup* free
memory when selecting `GPU_MEM` either.

## Measured TP4 comparison

The matched runs in `muse_glimmer/bench/results/dflash2_g4_q{8,16}.json`
used kernel `9f70c72`, target `16be793`, benchmark dependency `f4cd229`,
`MUSE_VECTOR_POLICY=decode`, NUMA binding before SHM first-touch, and OMP
thresholds 16384/65536. All four workers mapped the SHM, attention, vector,
ND MM and DFlash libraries. M64 uses the stock target matmul fallback.
Capture covered 3/3 graph sizes, taking ~0.31 GiB/rank at width 8 and
~0.36–0.37 GiB/rank at width 16. The same Chinese arithmetic, Paris tool
call and `add(a,b)` Python AST smoke checks passed for both. No framing
leaks were detected in the eight decode batches.

```bash
# First build comm, attention, mm, vector and the DFlash library as above.
# Launch each WIDTH separately, after stopping the prior private instance.
WIDTH=8  # or 16
MUSE_DFLASH2_BLOCK_SIZE=$WIDTH MUSE_DFLASH2_G4=1 MUSE_DFLASH2_MM=1 \
  GPU_MEM=.92 MAX_LEN=32768 BATCH_TOKENS=4096 PREFIX=0 \
  bash muse_glimmer/scripts/run_muse_dflash2_310p.sh
python3 -m muse_glimmer.bench.bench_dflash2_310p --tokens 128 --batch 1 4
```

| Q | T=.6 policy | B | accepted/proposed | tokens/step | decode tok/s (sum) | wall tok/s |
|--:|:--|--:|--:|--:|--:|--:|
| 8 | p=.95, k=20 | 1 | 101/189 | 4.741 | 57.64 | 45.86 |
| 8 | p=.95, k=20 | 4 | 386/896 | 4.016 | 133.05 | 91.06 |
| 8 | untruncated | 1 | 95/224 | 3.969 | 45.83 | 37.93 |
| 8 | untruncated | 4 | 370/1029 | 3.517 | 89.25 | 72.54 |
| 16 | p=.95, k=20 | 1 | 96/525 | 3.743 | 36.05 | 29.44 |
| 16 | p=.95, k=20 | 4 | 396/1860 | 4.194 | 94.19 | 72.76 |
| 16 | untruncated | 1 | 100/420 | 4.571 | 34.50 | 30.07 |
| 16 | untruncated | 4 | 390/1800 | 4.250 | 93.40 | 68.85 |

**Choose 1+7 first for this workload.** It won all four wall-time comparisons.
These are single 128-output-token samples per stream, not steady-state or
thermal certification. At B4 the sum of per-stream decode rates does not
measure aggregate batch wall throughput. Accepted tokens can include the
final verified suffix clipped by the output cap. Acceptance varies with
prompt, generated continuation and batch composition.

The other two JSON files are earlier runs **without** the G4 vector/MM
plugins. Do not pool them into the matched comparison. In particular the
long-context evidence is a separate 1+15 run: `PREFIX=1 MAX_LEN=101120
BATCH_TOKENS=1536 GPU_MEM=.928`, reported capacity 150,123 tokens. With one
random cache salt per test and different tail values per branch:

| prompt tokens | cached | output tokens | total request s |
|--:|--:|--:|--:|
| 4,322 | 0 | 97 | 8.840 |
| 4,341 | 4,224 | 111 | 2.597 |
| 4,322 | 4,224 | 83 | 1.829 |
| 100,082 | 0 | 107 | 171.725 |
| 100,101 | 99,968 | 97 | 4.030 |
| 100,082 | 99,968 | 83 | 2.618 |

All six responses contained the expected reference and ticket numbers and
no other branch's ticket. The reported times include generation, **not**
TTFT. The usage counters establish target prefix reuse, not an independent
hit rate for the assistant's optional history pool.
