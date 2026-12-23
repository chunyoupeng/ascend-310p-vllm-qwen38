---
name: ascend-310p-opt
description: Progressive-disclosure Ascend 310P3 (dav-m200, CANN 9.3.0, vllm-ascend v0.34.0rc1-310p) inference optimization playbook covering hand-written Cube+Vector Ascend C kernels, 256 KB UB tiling, Host-SHM HCCL bypass, ACLGraph/Prefix Caching/Speculative Decoding, selective W8A8 redlines, and 4-tier silicon verification.
---

# Ascend 310P3 Optimization Skill (`ascend-310p-opt`)

## 1. Hardware & Software Baseline (`Atlas 300I Pro / Ascend 310P3`)

- **Compute (`dav-m200`)**: **8 AI Cores** (unified Cube + Vector per core), **64 TFLOPS FP16 / 128 TOPS INT8** Cube peak per card; **no hardware BF16**, **no FP8**, **no Triton-Ascend**.
- **On-Chip SRAM**: **256 KB Unified Buffer (UB)**, **1 MB L1**, **64 KB L0A / 64 KB L0B**, **256 KB L0C** per AI Core (32-byte alignment required for DMA/vector ops; Cube fractal unit `16×16` FP16 or `16×32` INT8).
- **Memory & Host**: **21.5 GB HBM** per card (`204.8 GB/s` theoretical, `~164 GB/s` empirical STREAM-effective on real W8A8 decode, `86 GB` across TP=4); dual-socket **Kunpeng-920** (64 ARM64 cores, 2 NUMA nodes).
- **Interconnect Constraint**: **No PCIe P2P DMA** (`drv_devmm_host.ko ret=-14`, SDMA `507013`, `aclrtHostRegister` `207000`); TP=4 collectives must bypass HCCL via lock-free Host `/dev/shm` + `aclrtMallocHost` pinned DMA (`11.83 GiB/s`) + ARMv8.2-A NEON FP32 reduction.
- **Stack**: `quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`, CANN `9.3.0`, `bisheng -xcce --cce-aicore-arch=dav-m200`.
- **Precision & Serving Redlines**: Selective `W8A8_DYNAMIC` (`FRACTAL_NZ` fmt=29) for heavy linear projections, strict **FP16** for GDN `in_proj_ba` & KV cache, **FP32** for TP=4 AllReduce accumulation & online softmax, production sampling **temperature >= 0.6** (never claim speedup from greedy-only runs or shortened context).

## 2. Progressive-Disclosure Routing (Load ONLY What You Need)

Profile first (`torch_npu.profiler`, `msprof`, or `scripts/roofline_310p.py`) to locate whether a step is bound by HBM weight reads, KV reads, Cube compute, Host-SHM comm, or host dispatch bubbles, then open **only** the matching card under `references/`:

| Symptom / Optimization Target | Read This Card |
|---|---|
| Writing & compiling **Ascend C (`dav-m200`) Cube+Vector (`Mmad`)** kernels, `FRACTAL_NZ` (fmt=29), `aclopCompileAndExecute`, `TASK_QUEUE_ENABLE=1` | `references/01-ascendc-build-and-cube-pipeline.md` |
| **256 KB UB** layout, double buffering, `Brcb`, silent 32B `.copy_()` overwrite, 2D fancy-index AICPU fallback, `profile_run` NaN `0x26` | `references/02-ub-tiling-and-310p-pitfalls.md` |
| Multi-card **Host-SHM AllReduce** (`V11_LOCAL`, `STNP`, 512 KiB pinned slots), `aclrtLaunchHostFunc` TLS traps, Kunpeng-920 NUMA & IRQ binding | `references/03-shm-hccl-and-numa-isolation.md` |
| `FULL_DECODE_ONLY` **ACLGraph**, `RejectionSampler310V2` `T>0` 0% accept bug, Prefix Caching CoW (PR #24705), DFlash2/MTP, `HiCache`, mid-chunk checkpoints | `references/04-vllm-aclgraph-prefix-cache-and-spec.md` |
| Selective **W8A8** sensitivity (`in_proj_ba` +2.71 nat refusal bug, DFlash2 `qkv_proj`), W4A8/INT8-KV ceilings on `dav-m200`, GPQA Diamond protocol | `references/05-quantization-and-accuracy-redlines.md` |
| **310P3 Roofline / STREAM MBU / SOL%**, Token-Forcing `k3_kl`, rational-number distribution proofs, 4-tier real-card gates & falsified dead ends | `references/06-roofline-verification-and-gates.md` |

## 3. Execution Discipline

1. **Isolate hardware**: 310P3 enforces one container per card (`EL0020`). Drain live traffic before touching a node, keep at least one production node serving, run experiments on `127.0.0.1:18004` with dedicated build/compile caches, and never remove stopped rollback containers.
2. **Pass offline CPU + ARM64 unit tests before touching silicon**: Validate mathematical equivalence, rational speculative distributions, and OpenMP C++ comm tests first.
3. **Never trust `/health` 200 alone**: Verify `/proc/<pid>/maps` `.so` SHA256 on all 4 TP ranks, cool cards below `60°C` before cold TTFT runs (to avoid `80–83°C` thermal throttling), verify bit-exact parity or Token-Forcing `k3_kl`, and reproduce wins across two independent nodes.
4. **Record and prune dead ends**: If a microbenchmark win disappears under async overlap or hurts acceptance/quality in E2E (e.g., draft vocab pruning, MLP W4A8 latency, INT8 KV latency), default it off and document why.
