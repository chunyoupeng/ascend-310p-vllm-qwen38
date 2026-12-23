# Muse 30B 310P3 TP4 kernel integration log

Single isolated 4×310P3 host, CANN 9.3.0.P257, vLLM 0.34 / MRv2,
`--language-model-only --dtype float16 --quantization ascend`, 4096-token
chunks, NZ128, no prefix caching or async scheduling. No drafter. For graph
experiments `MAX_LEN=102400 MAX_NUM_SEQS=4 GPU_MEM=.90`, decode graphs only
(`mode=0`, sizes 1/2/3/4); unpadded prefill remains eager. The 8/16/32-row
custom decode GEMM therefore did **not** account for the 1/4-row numbers.

Use `bash muse_glimmer/csrc/build.sh` first. The G4 plugin list for a dedicated
Kunpeng 920 (CPUs 0-31 on node 0, 32-63 on node 1; logical NPU 0/1 and 2/3
on nodes 0 and 1 respectively) is:

```bash
MUSE_GLIMMER_PLUGINS=muse_shm_310p,muse_glimmer.csrc.numa_plugin,muse_glimmer.csrc.plugin,muse_glimmer.csrc.vector_plugin,muse_glimmer.csrc.mm_plugin
```

Set `SHM_HCCL_OMP_MIN_ELEMS=16384 SHM_HCCL_OMP_MAX_ELEMS=65536` **inside the
container**, plus the transport settings from the launcher. Early pinning is
opt-in, changes the worker thread's affinity before its SHM first touch and
does not modify host interrupts. Check the host topology before using it.
The IRQ check on the experiment host found all 724 MSI interrupts already on
0-1,16-17,32-33,48-49; no IRQ changes were made.

## Correctness versus throughput

The short prompt gate used 12 prompts / 1211 scored tokens, against the
FP16 reference SHA256 `02e8bddf530d8876c9b962290c50134c48ae907776004ff51e97fffb8e9771f6`.
All configurations had zero nonfinite values. A prompt-logprob gate measures
**prefill**, not decode graph replay. Validate replay independently via the
operator tests and real generated answers.

| configuration | FP16→candidate k3 | B1 / B4 top-p .95 top-k 20 | B1 / B4 unrestricted |
|---|---:|---:|---:|
| G2: custom SWA, no vector substitution, late binding | .030822 | 13.58 / 40.42 | 13.92 / 41.67 |
| G3: custom SWA for long prefill/decode, fused vectors also in prefill, late binding | **.070635 FAIL** | 14.55 / 43.55 | 14.90 / 44.90 |
| G4: custom SWA for long prefill/decode, fused vectors only during decode capture, early binding | .029803 | 14.57 / 44.46 | 15.07 / 45.80 |

Both sampling modes use **T=.6**. B1 is SSE decode rate excluding TTFT;
B4 is aggregate end-to-end request wall throughput including TTFT, 128 tokens
per request. The corresponding G4 B1 whole-request rates are 13.65 / 14.00.
G4 matched the native W8A8 prompt score snapshot exactly, with top-1 94.38%
versus FP16. G2/G3/G4 answered 37+58, called `get_weather(city=Paris)` and
recalled the first reference number after a 3861-token prompt. G3's good
functional results do not waive its failed KL gate. The G4 default vector
policy (`decode`) does not branch on prompt content, length or logprob flags.

## Cold requests (exploratory, not thermal-controlled)

Random salt and a fresh six-digit reference number, T=.6, top-p=.95,
top-k=20, low reasoning effort. All five rows below retrieved the correct
number with no reported cache hits or preemptions. Fourth-card starting
temperature exceeded the 60°C cutoff; these are not formal cold TTFT gates.
First delta can be reasoning; first body is the first nonempty answer.

| run | tokens | first delta s | first body s | max start °C |
|---|---:|---:|---:|---:|
| G2 | 20184 | 27.398 | 30.054 | 63 |
| G2 | 60073 | 89.445 | 92.209 | 62 |
| G2 | 100169 | 162.752 | 166.043 | 64 |
| G3 | 20159 | 22.288 | 24.779 | 70 |
| G4 | 20205 | 20.562 | 22.394 | 77 |

## 4K stage breakdown and SHM A/B

`profile_plugin` exclusive measurements, rank 0 only, ms, chunk
`[16384:20480)` including synchronization overhead. Both hit the V8 pipeline
and all 39 SWA kernels. Do not sum across ranks.

| stage | calls | G3 | G4 |
|---|---:|---:|---:|
| SHM | 105 | 2381.985 | 935.000 |
| sandwich RMS | 208 | 321.779 | 1340.261 |
| W8 quant | 208 | 181.140 | 181.310 |
| W8 matmul | 208 | 811.411 | 812.816 |
| SWA kernel + other | 39 | 291.993 | 296.199 |
| global attention | 13 | 583.034 | 584.097 |
| FP16 output-gate projection | 52 | 93.423 | 93.805 |
| QK, gating and other attention | 52 | 158.484 | 190.597 |
| other MLP | 52 | 118.243 | 120.687 |
| remaining model work | 1 | 155.731 | 157.263 |
| **total** | | **5097.224** | **4712.034** |

In G3 `/proc/*/numa_maps` showed every rank's SHM pages on node 0 even
after post-start CPU binding. G4 placed >98% of each rank's initial mapped
pages on its local node. This reduced measured AR time from 22.69 to
8.90 ms/operation, while reverting prefill RMS cost about 1.02 s per chunk.

Isolated `bench_muse_comm` A/B, same library and host, microseconds per AR:

| `SHM_HCCL_LARGE_OVERLAP` | 8 | 16 | 32 | 512 | 2048 | 4096 |
|---|---:|---:|---:|---:|---:|---:|
| 0 (pipeline disabled) | 118.04 | 175.98 | 330.76 | 2833.57 | 8854.05 | 17530.50 |
| 1 (V8 pipeline) | 115.17 | 175.15 | 325.46 | 1063.10 | 4066.15 | 7888.44 |

Both settings passed all six pairwise FP32 SUM, suffix-guard and dispatch
checks on all ranks. Keep overlap enabled on this host.

## G5 opt-in: hidden RMS during prefill

With the G4 setup, set `MUSE_VECTOR_POLICY=norm` **inside the container**.
This fuses only width-6656 RMS during eager prefill. QK normalization,
NEOX, output gate and in-window prefill retain the reference implementations.
FULL_DECODE_ONLY graph capture still uses all three vector operations. The
policy does not inspect prompt content or whether logprobs are requested.

On the same 12 prompts (1211 tokens), the strict scorer found
`k3=0.0452445080`, `nonfinite=0`, `mean_abs=0.106069` and `top1=95.045%`
against FP16, passing the 0.05 threshold. The separate comparison to native
W8A8 gave `k3=0.0503268267`, **not** a bitwise or sub-0.05 match. Keep
`MUSE_VECTOR_POLICY=decode` as the conservative default. `all` is the G3
experimental path that failed the FP16 gate. These policy names only apply
if `muse_glimmer.csrc.vector_plugin` is enabled.

G5 captured four graphs in 4 seconds (0.21 GiB per rank). With a single
fresh 20,177-token request, initial card temperatures `[51,53,49,59]`°C,
seed 1755879116, 27 completion tokens, T=.6/p=.95/k=20 and low reasoning
effort, first nonempty delta was **15.357 s**, first nonempty answer body
**16.893 s**, total **16.966 s**. The six-digit reference was correct with
zero cached tokens, prefix hits and preemptions. This is one cooled sample,
**not** a sustained median or a claim to have reached a 12–15 s target.
The 37+58, Paris tool-call and 3861-token retrieval probes also passed.

At 128 output tokens per request, G5 B1 decode / B4 aggregate wall rates
were **14.59 / 44.66 tok/s** with top-p=.95/top-k=20, and **14.98 / 45.90**
with top-p=1/top-k disabled, both T=.6. B1 wall rates were 13.65 and 13.99.
Graph decode used custom QK, gate, RMS and SWA. These measurement shapes
do not exercise the M=8/16/32 INT8 verification projection; separately,
15 matrix shapes × ND and NZ activations were bitwise equal to the test
reference, and a dynamic-quant→ND projection graph captured and replayed
without an `aclop Identity` conversion. Rebuild `libmuse_mm.so` after
updating the plugin; the direct ND path requires `launch_muse_mm_nd`.

The same synchronized 4K profile as above on G5 showed **3687.041 ms**
(rank 0), down from 4712.034 ms on G4. The RMS component fell from
1340.261 to 319.782 ms. SHM was 935.577 ms, W8 quant / matmul 183.068 /
815.417 ms, SWA kernel / other 256.979 / 36.126 ms, global 583.721 ms,
FP16 output gate 93.259 ms, QK and other attention 187.197 ms, MLP other
118.077 ms, remaining model work 157.838 ms. All 39 long SWA layers used
the custom kernel. The profiled request was separate from the cooled test.
