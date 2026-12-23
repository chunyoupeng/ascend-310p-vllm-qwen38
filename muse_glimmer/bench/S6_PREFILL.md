# Muse-Glimmer-1.5-30B on 310P3: cold prefill experiments

## Acceptance and scope

Single-request W8A8, TP4 per host, DFlash2 1+7, ViT TP on the first 48 MLPs, `reasoning_effort=low`, temperature 0.6, top-p 0.95, top-k 20, seed 6251. `bench_cold_20k.py` calibrates a 20,000-token text prompt including its chat template. The timed interval ends on the first nonempty visible answer, not an HTTP header, reasoning or empty SSE delta. The answer must be `OK`, with a normal stop, no framing leaks, no prefix hits, 20,000 computed tokens and no preemptions. The first request warms operators only. Each of three subsequent requests needs a fresh KV salt and all four temperatures below 60 °C. A diagnostic run skips the thermal wait and cannot pass the SLA.

## Result: single HTTP request on three hosts

The three-host loopback gateway on C reached a **5.943 s median to first visible content** and 5.253 s median server prefill, with one of three visible responses above 6 s. This result uses 12 NPUs, not a single TP4 replica. It does not measure public Internet latency. It is not a per-request SLA.

| Sample | Server prefill (s) | POST → first content (s) | Maximum initial temperature |
| --- | ---: | ---: | ---: |
| 1 | 4.967 | 5.633 | 59 °C |
| 2 | 5.616 | 6.297 | 59 °C |
| 3 | 5.253 | 5.943 | 59 °C |

See `results/s6_wave_20k.json`, field `single_post` (not `client_fanout`). The client on C submits one ordinary chat request. Its stopwatch includes gateway tokenization, helper dispatch, all KV transfers and the decode to the first visible answer. The full-prompt cached/computed counters come from C. The independent rank logs verify A/B/C actually processed [6912, 6912, 6176] tokens over all 52 layers for each request; per-head replica digests were checked in the separate audit warmup. All three calls produced the required answer, 34 completion tokens, 6 draft rounds and 27 accepted draft tokens. All times exclude the audit warmup.

## Single-host measurements

`results/s6_cold_20k.json` contains the samples, temperatures, draft counters and separate quality probes. The table includes only completed cooled runs. Different machines are not matched comparisons.

| Host | Mode | Fast RMS / overlapped SWA | Server prefill median (s) | First visible answer (s) | Median (s) |
| --- | --- | --- | ---: | --- | ---: |
| 1 | off | no | 17.812 | 18.436 / 18.160 / 19.158 | 18.436 |
| 4 | pipeline | no | 12.315 | 12.925 / 12.921 / 12.922 | 12.922 |
| 4 | three | yes | 11.797 | 12.381 / 12.428 / 12.401 | 12.401 |
| 4 | stagger | yes | 11.141 | 11.780 / 11.717 / 11.744 | 11.744 |

The 6 s goal is not met by these runs. `stagger` starts the first blocking TP reduction on a separate stream after its own output gate/projection is ready. The remaining projection can run concurrently. The three MLP spans keep their separate dependencies. A whole attention operation still writes the KV cache; in the wider lab variant the sliding-window query slices each use their own absolute causal end. Decode and graph capture do not use the prefill schedule.

Isolated launcher settings for the 4/d case, in addition to the lab's private `ROOT`, `NAME`, `CACHE`, model paths and existing libraries:

```bash
export HOST=127.0.0.1 PORT=18004 RESTART_POLICY=no
export MAX_LEN=172032 MUSE_KV_BYTES=5200000000 BATCH_TOKENS=4096 PREFIX=1
export MUSE_VIT_TP_MLP=1 ENABLE_VISION=1 MUSE_DFLASH2_BLOCK_SIZE=8
export MUSE_VECTOR_POLICY=norm MUSE_PREFILL_MODE=stagger MUSE_PROFILE_4K=1
export MUSE_RMS_FAST=1 MUSE_OVERLAP_SWA=1
# Build in the matching CANN image and verify both libraries before launch.
bash muse_glimmer/csrc/build.sh rms_fast attention_overlap
bash muse_glimmer/scripts/launch_prod_muse.sh
# After /health, from the NPU host in the lab root:
python3 -B -m muse_glimmer.bench.bench_cold_20k --cool-seconds 460
python3 -B -m muse_glimmer.bench.gate_s6_quality --seed 6251
python3 -B -m muse_glimmer.bench.probe_long_vision --text-tokens 168000 --seed 673058
```

Check actual `--max-num-batched-tokens` in Docker and all four worker mode logs. An unset shell variable defaults to 4096. The actual 2048 run (1/d) was slower than 4096 (1/c). 1/f is a separate 6912-token workspace with 150,528 context and 4,950,000,000 bytes per card. The 2/a cooled test timed out; its warmup is not a timed sample.

On 4/d the initial card temperatures were [50,57,56,59], [50,58,56,59] and [51,58,56,59] °C. All seven quality checks passed. The 170,698-token mixed request returned the random text needle and OCR value with no hits or preemptions, 189.515 s to visible content and 72 accepted draft tokens. Four teacher-forced prompts on 1/off and 2/stagger, lengths 1536/2048/3616/4096, yielded byte-identical snapshots for 11,292 scored positions (`results/s6_stagger_kl.json`). This checks against the same W8A8 model, not a full-precision golden model. Unaligned lengths such as 1137 or 1299 fall back and are not evidence for the optimized route.

### Production profile r2 (single host per request)

The deployed profile is `muse_glimmer/scripts/launch_stagger_r2.sh` with `PORT=8004` on ljsan2 and `PORT=8000` on ljsan4. It uses separate `/home/models/muse-vision-tp4-r2` roots, `muse-glimmer-tp4-r2` containers and caches. Both r1 containers are stopped and retained for rollback. Never run r1 and r2 on the same cards. Drain and confirm zero connections and requests before switching. Do not start a second instance against an active backend.

The single-host production configuration preserves 172,032 context including output, four sequence slots, 4096-token chunks, DFlash2 1+7, vision and prefix caching. No wave transport or profiling plugin. This is **not** the three-host 5.943 s result. See `results/stagger_r2_rollout.json` for direct deployment checks, not a new cooled SLA run.

| Host | 20K low cold prefill / first content | 13,849 high cold / reused first event | 13,849 high cold / reused first visible content |
| --- | --- | --- | --- |
| 2 | 11.386 / 12.006 s | 8.100 / 0.475 s | 14.903 / 7.280 s |
| 4 | 11.317 / 11.920 s | 8.081 / 0.470 s | 14.896 / 7.285 s |

The high-effort test is a synthetic length match, not a replay of a private Pi conversation. Both reused 13,824 tokens and generated 357 tokens. A 256-token output cap truncated the initial high-effort probe; the deployment check allowed 4096. A first event can be reasoning. These measurements do not imply a decode speedup. Both hosts passed seven quality checks and four simultaneous answer checks.

## Rejected paths and diagnostic budgets

- `results/s6_kernel_ab.json`: gate sigmoid had finite FP16 mismatches. Keep native gate and native global attention. Only SWA uses the new overlap kernel.
- `results/s6_mlp_310p.json`: native SwiGLU rejected NZ. An explicit ND conversion preserved bits but made the measured weighted chain 42.565 ms slower. Do not infer MLP benefit from a single projection or the 4096-row case.
- `results/s6_budget_310p.json`: synthetic warmed single-rank serial medians weighted by actual calls, 8.178 s excluding global attention. The 1.737 s standalone W0 comparator is not the production ATB operator. Neither sum is a physical lower bound.
- `results/s6_wave_tcp.json`: actual LAN, simulated compute sleeps, no model. `results/s6_page_copy.json` and `results/s6_token_copy.json`: single-rank device transfers without network. Per-page DMA is expensive; token-major packing and one native scatter reduced NZ128 2048-token round trip from 14.854 to 1.516 ms.

## Three-host prototype

Lab only. Each process has its own TP4 instance, scheduler, KV page map and cache ownership. A and B use page-aligned prefix segments; C keeps the whole prompt for decoding. Prefix reuse is disabled, `MAX_NUM_SEQS=1`, and only explicitly tagged cold text requests use the cooperative path. Every local query keeps its original absolute position. For the 13 global layers transfer all earlier K/V; for the other 39 layers transfer only the preceding 2048 positions. K is already normalized and rotated where applicable. Do not rotate it twice. Two independent KV heads are transmitted, with a local fan-out to each replica pair.

`bench_wave_20k.py` starts its timer before either helper POST. Scheduler prefix lengths are cumulative, not independent compute counts. Do not sum those metrics as throughput. Require per-session logs from all 12 ranks, with 52 layers each, nonoverlapping coverage and verified KV replica pairs. The diagnostic client alone cannot certify temperature, quality, or the SLA. Do not publish partial pages, share production caches, or route normal traffic to these labs.

### Reproduction

Use three drained hosts with the same model, draft, launcher and library versions. Do not use the active service ports. Create a fresh 32-byte random key with `umask 077; openssl rand -out .wave-key 32` in a private directory outside the repository. Copy it over SSH to the other two labs, mode 0600, and remove those copies after shutdown. Set the same comma-separated private IPv4 addresses in A,B,C order everywhere. Actual assignment: A=ljsan2, B=ljsan4, C=ljsan1. Each needs four free 310P3 cards. Use separate cache directories, no existing containers under the experimental name, and keep rollback available.

```bash
# Per host, with ROLE=A, B or C, HOSTS=a.b.c.d,... and KEY set by the operator.
export HOST=127.0.0.1 PORT=18004 RESTART_POLICY=no
export MUSE_WAVE_ROLE="$ROLE" MUSE_WAVE_HOSTS="$HOSTS" MUSE_WAVE_KEY="$KEY"
export MUSE_WAVE_LIMITS=6912,6912,6912 MUSE_WAVE_PORT=18164
export BATCH_TOKENS=6912 MAX_LEN=150528 MUSE_KV_BYTES=4950000000 MAX_NUM_SEQS=1 PREFIX=0
export MUSE_VIT_TP_MLP=1 ENABLE_VISION=1 MUSE_DFLASH2_BLOCK_SIZE=8
export MUSE_VECTOR_POLICY=norm MUSE_PREFILL_MODE=stagger MUSE_PROFILE_4K=0
export MUSE_RMS_FAST=1 MUSE_OVERLAP_SWA=1
bash muse_glimmer/scripts/launch_prod_muse.sh
# After all three are healthy, run one bounded sidecar per node in the lab root:
python3 -B -m muse_glimmer.bench.wave_gateway "$ROLE" --hosts ${HOSTS//,/ } --key-file "$KEY"
```

The KV protocol uses TCP 18164–18165 between neighbors and additional loopback ports up to 18169. Only the two helpers listen for authenticated prefix dispatch on private port 18174. C provides a **loopback-only** chat endpoint at `http://127.0.0.1:18005/v1`. Each client POST includes a complete chat prompt. The gateway checks the template length, starts the two prefix helpers after receipt, and relays the terminal response. Use plain text, the primary model ID and `chat_template_kwargs={"reasoning_effort":"low"}`. Only eligible text requests with templated lengths 16,896 through 20,736 divisible by 32 use these settings. No text is padded or removed by the gateway. Look for `X-Muse-Wave`; unsupported shapes, images and longer prompts go through the terminal model instead. This is not a general load balancer or a concurrent-serving deployment. A broken peer can abort a TP worker; restart isolated labs before retrying.

Use three private SSH control sockets with loopback forwards to port 18004. The following command assumes the local ports and control sockets are in the tested order. The controller collects temperatures and rank logs via SSH. With `--terminal-root` the timer runs inside C before a single HTTP POST; without the gateway arguments this measures the separate client-fanout variant.

```bash
python3 -B -m muse_glimmer.bench.gate_wave_20k \
  --hosts ljsan2 ljsan4 ljsan1 --controls "$MUX_A" "$MUX_B" "$MUX_C" \
  --ports 19162 19164 19161 --container "$NAME" \
  --gateway-port 18005 --terminal-root "$LAB_ROOT_ON_C"
# On C, verify two additional 20K waves and a genuine tool-response backfill:
python3 -B -m muse_glimmer.bench.gate_wave_quality --port 18005 --seed 6251
# Same gateway on C, regular checks and exact mixed total (includes image):
python3 -B - <<'PY'
from muse_glimmer.bench import gate_s6_quality as q
q.URL = q.vision.URL = 'http://127.0.0.1:18005'
quality = q.run(6251)
print(quality)
assert quality['passed']
mixed = q.vision.probe(147400, 673058, 8, prompt_tokens=150080)
print(mixed)
assert mixed['passed']
PY
```

The maximum context includes generated tokens. A document-length target is approximate, not a substitute for full multimodal tokenization. The probe's optional `--prompt-tokens` counts the complete image plus template, only extends the original text, rejects insufficient generation space, and rechecks actual response usage. The 149,821-token request correctly answered but was too short for 150K acceptance. Another request at 150,422 left only 106 output positions and hit the length limit before visible content. Both observations are kept separately in the results. The calibrated 150,080-token run then passed through the same gateway with zero cached tokens, hits or preemptions, correct random reference and screenshot OCR, 71 completion tokens, normal stop, and 55 of 112 draft tokens accepted. First visible content was at 155.120 s. This is a capacity/quality test on C, not a 20K latency sample or a claim of distributed vision acceleration.

The final offline regression was 141 passed, 36 hardware-dependent skips, 51 subtests passed. Reproduce from the repository root:

```bash
PYTHONPATH=muse_glimmer/patches:qwen38_v2/tests:. uv run --offline --no-project \
  --python 3.12 --with torch --with numpy --with pytest python -B -m pytest -p no:cacheprovider -q \
  muse_glimmer/tests/test_{bench_cold_20k,prefill_pipeline,muse_kernels,bench_muse_vs_qwen38}.py \
  qwen38_v2/tests/test_bench_v7_prefill.py muse_glimmer/tests/test_gate_s6_quality.py \
  muse_glimmer/tests/test_wave_{wire,schedule,runtime,gateway}.py muse_glimmer/tests/test_probe_long_vision.py
```

The independent client-fanout experiment recorded 5.592 / 5.926 / 7.765 s to visible text, median 5.926 s; server prefill median 4.906 s. One run exceeded six seconds. These are not three separate user-visible answers and do not establish a per-request latency guarantee. The two 20K audit prompts recovered three facts at document offsets 1923/9941/17580 and the function argument from the first partition. The 20,080-token backfill was deliberately sent without editing chat history and ran on C alone. See `results/s6_wave_20k.json`.
