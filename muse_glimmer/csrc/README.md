# Muse TP4 kernels (310P3, dav-m200)

These are **opt-in experiments**, not a new vLLM attention backend. They do not
edit the container image or the Qwen implementation. Build in the repo root in
`quay.io/ascend/vllm-ascend:v0.34.0rc1-310p` (tested CANN 9.3.0.P257, ARM64):

```bash
# Build all four DSOs or pass any subset of: mm vector attention comm
bash muse_glimmer/csrc/build.sh
# ARM64 CPU-only v8 SUM/dispatch/voting suite, OMP_THREAD_LIMIT=1,4,10
bash muse_glimmer/csrc/build.sh test_comm
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q muse_glimmer/tests/test_muse_kernels.py
# Only on an isolated, idle host:
MUSE_TEST_NPU=1 python -m pytest -qs muse_glimmer/tests/test_muse_kernels.py
python -m muse_glimmer.tests.bench_muse_kernels
# Dedicated /dev/shm (>=2 GiB), idle 4-NPU Kunpeng with CPUs 0-63:
OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=10 OMP_DYNAMIC=FALSE \
  torchrun --standalone --nproc-per-node=4 -m muse_glimmer.tests.bench_muse_comm
```

`MUSE_KERNEL_DIR` overrides the default `muse_glimmer/csrc/build` in both
`build.sh` and `ops.py`. Keep this directory writable when building, and
read-only when serving. With the text overlay and its launcher:

```bash
export MUSE_GLIMMER_PLUGINS=muse_shm_310p,muse_glimmer.csrc.plugin,muse_glimmer.csrc.vector_plugin,muse_glimmer.csrc.mm_plugin
export SHM_HCCL_LIB_PATH="$PWD/muse_glimmer/csrc/build/libcomm_muse.so"
```

Start with the text baseline and add one plugin at a time. Keep all four
ranks on the **same** SHM library, never mix v12 and Muse layouts in one
shared memory region. `prepare_comm.py` specializes the existing v7/v8
sources in a private directory, including the CPU test; 512 KiB decode slots
cover 32 rows (416 KiB), 2×26 MiB pinned halves cover 4096 rows (52 MiB).
Use the launcher's FP32 SUM, pinned DMA, V8 pipeline and V11 local settings.

## Contracts and restrictions

* `plugin` only intercepts the text overlay's SWA instances, **after** the
  stock cache writer. `ops.attention` also supports full NoPE (`window=0`)
  standalone; the plugin leaves global layers with the native backend.
  Q is pre-scaled FP16 `[B*R,1024]`, same R per request (1..4096), K and V
  separately `[pages,8,64|128,16]` **including current tokens**, logical
  block table INT32 `[B,width]`, lengths INT32 `[B]`, both on NPU. Causal
  visibility is `k <= q` and, for SWA, `k > q-2048`. Old SWA pages may have
  been evicted; table indices must still be absolute, not a compact ring.
  Incomplete edge pages are zero-filled in L1 to prevent poisoned V lanes
  propagating NaN even at zero probability. Invalid lengths or visible page
  IDs zero the request; this is a padding guard, not a recovery mechanism.
  Only use graph capture for fixed uniform decode with persistent device
  metadata; eager mixed lengths use the overlay's reference path. Warm up
  eagerly on each current NPU before capture. The raw launches must not be
  traced by torch.compile. No tree/noncausal drafter mask is implemented.
* `vector_plugin`: fused weightless QK RMS + query pre-scale + optional NEOX
  rotary transform on `[T,1280]`, using `[T,128]` cos|sin selected by position.
  The attention kernel applies the separate `1/sqrt(128)` score multiplier.
  Gate is elementwise `[T,1024]`, not one scalar per head. `ops.rms` supports
  embedding/no weight, sandwich `offset=1`, final `offset=0`, and optional
  residual after FP16 rounding. `ops.softcap` includes the output multiplier
  and takes raw finite FP32 logits; use explicitly, **not** in addition to
  upstream scaling or a sharded sampling epilogue.
* `mm_plugin` uses `npu_dynamic_quant` and dispatches only TP4 text W8A8
  QKV/O and gate_up/down with M=8/16/32. `ops.mm` expects ND or NZ29 INT8
  `[M,K]`, `[N,K].T`, contiguous FP32 `[N]` channel scales, FP32 `[M]`
  token scales (stride 1 or 8). NT=32 for M32 K6656 avoids L1 overflow;
  otherwise NT=64, scheduling a partial last wave on N1280/N9984. Default
  protected output gate, embedding and vocabulary weights remain FP16.
* W4A8 G128 is **not enabled**. The MLP alone reads 5,183,373,312 INT8
  weights/rank. Ideal 4-bit packing with one FP32 scale per group would
  save ~2.26 GiB/rank, before padding. The existing Qwen pair unpack would
  truncate 39 down groups (odd) and overrun its 40-group UB allocation for
  the 52 gate_up groups. 310P has no native INT4 unpack; the prior Qwen
  implementation was slower than W8A8. No Muse W4A8 speedup is claimed.

## Measured microbenchmarks, not model throughput

Isolated 310P3, graph median over five rounds. Decode records 32 operations
per replay, prefill one. Reusing identical weights may benefit from cache,
especially on small projections. M16 gate_up/down/QKV/O = 385.82/194.85/
22.42/16.06 µs; RMS/QK+RoPE/gate = 7.21/5.46/5.47 µs. For 20480 cached tokens:

| page | rows | SWA 2048 | Global |
|---|---:|---:|---:|
| 64 | 16 | 51.31 µs | 381.07 µs |
| 128 | 16 | 50.26 µs | 376.44 µs |
| 64 | 4096 | 6.314 ms | 49.827 ms |
| 128 | 4096 | 6.314 ms | 49.816 ms |

Eager SHM FP32 pairwise SUM including final barrier: 8/16/32 rows =
111.60/168.88/320.30 µs; 512/2048/4096 rows = 1.081/4.117/7.914 ms. All
six sizes passed bitwise SUM, suffix guard and dispatch-count checks on TP4.

All 15 INT8 shapes matched the synthetic reference bitwise. Maximum measured
absolute errors vs CPU: paged attention 0.001547, QK+RoPE 0.001954,
sandwich 0.003907, gate 0.000245, softcap 0.00000763. Arithmetic is not
bitwise equivalent to a different FP32 reduction tree. Dynamic-length
SWA graph replay matched this kernel's eager path bit-for-bit. These checks
do **not** substitute for model-level token-forcing KL, multi-turn cache
isolation, multimodal tests and T=0.6 end-to-end benchmarks.

## ACLGraph and prefill diagnostics

Use `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4]}'`
for the non-speculative TP4 graph gate. `mode=0` disables Dynamo, **not**
ACLGraph. The text projection, norm, QK and gate hooks also have opaque
`torch.library` registrations and fake implementations; that does not certify
a separate compiled serving mode. Eager prefill whose entire history fits
inside SWA uses the stock exact fused path. Graph decode always uses the
length tensor on device, including when first captured below the boundary.
The query pre-scale follows torch_npu scalar semantics: `3.87` rounds to
`3.869140625` in FP16; the NeoX multiplies materialize FP16 before add/sub.

With the MM team's `muse_glimmer/bench/bench_muse_vs_qwen38.py` available,
run `python -m muse_glimmer.tests.bench_muse_graph --decode` on the serving
host. This requires a max context above the requested lengths. It emits JSON
lines. A missing answer body, preemption, cache hit, failed retrieval or
pre-run temperature >=60°C fails the corresponding cold gate.

For lab-only synchronous profiling, append `muse_glimmer.csrc.profile_plugin`
to the plugin list **at startup**, use 4096-row prefill chunks, and warm up
first. Touch `/tmp/muse-profile-4k` inside the isolated container and submit
a fresh single 21K-token request with no shared prefix. Each worker writes
`/tmp/muse-4k-<pid>.json` once, for the chunk starting at position 16384.
These are exclusive timings; synchronizing around every section prevents
normal overlap. Do not add time across the four ranks to estimate latency.

The optional NZ→NZ prefill experiment is separate from `mm_plugin`:

```bash
bash muse_glimmer/csrc/build.sh qbm swiglu
# CANN JIT needs a writable working directory. Run only on an idle card.
DEVICE=0 python -m muse_glimmer.tests.bench_muse_qbm
```

At M=64 and 4096 the FP16 gate/up QBM output matched `npu_quant_matmul`
bitwise. At M=4096 the raw NZ gate/up improved from 12.145 to 10.262 ms,
but the end-to-end MLP microbenchmark including the activation layout cast
and fused dynamic SwiGLU **regressed** from 16.247 to 21.027 ms, and about
0.05% of quantized activation bytes differed by one. This is not a lossless
substitution; no serving hook enables this path. Test new variants against
both bitwise parity and wall time before considering deployment.
