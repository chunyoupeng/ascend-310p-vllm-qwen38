#!/usr/bin/env python3
"""Ascend 310P3 (dav-m200) Empirical Roofline, STREAM MBU & SOL% Ledger.

Supports two modes:
1. Analytical report (`--report`): computes theoretical & empirical STREAM MBU%,
   compute MFU%, Speed-of-Light (SOL%), Host-SHM comm share, and remaining
   recoverable bubble time for verified Qwen3.8-27B (v12) and Qwen4-35B-A3B
   (Sprint v4) TP=4 workloads on 4x Atlas 300I Pro (Ascend 310P3).
2. On-device hardware ceiling probe (`--bench-hw`): measures single-card
   STREAM Copy/Triad GB/s and FP16 Cube GEMM TFLOPS on an idle Ascend 310P3
   running torch_npu, saving JSON consumable by `--hw-json`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class HardwareProfile:
    name: str
    cards_per_node: int
    hbm_gib_per_card: float
    spec_hbm_gbps: float
    empirical_stream_gbps: float
    spec_fp16_tflops: float
    empirical_fp16_tflops: float
    spec_int8_tops: float
    empirical_int8_tops: float
    pcie_pinned_dma_gibps: float

    @property
    def fp16_ridge_spec(self) -> float:
        return (self.spec_fp16_tflops * 1e3) / self.spec_hbm_gbps

    @property
    def fp16_ridge_empirical(self) -> float:
        return (self.empirical_fp16_tflops * 1e3) / self.empirical_stream_gbps

    @property
    def int8_ridge_empirical(self) -> float:
        return (self.empirical_int8_tops * 1e3) / self.empirical_stream_gbps


DEFAULT_310P3 = HardwareProfile(
    name="Atlas 300I Pro (Ascend 310P3, dav-m200)",
    cards_per_node=4,
    hbm_gib_per_card=21.5,
    spec_hbm_gbps=204.8,
    # Grounded in HANDOFF_V12_SWARM.md §2: 7.42 GB/card W8A8 weights read in 45.2 ms -> 164.16 GB/s.
    empirical_stream_gbps=164.0,
    spec_fp16_tflops=64.0,
    empirical_fp16_tflops=48.0,
    spec_int8_tops=128.0,
    empirical_int8_tops=96.0,
    # Grounded in README.md §1: aclrtMallocHost pinned bounce DMA 11.83 GiB/s.
    pcie_pinned_dma_gibps=11.83,
)


@dataclass(frozen=True)
class WorkloadSpec:
    id: str
    model: str
    phase: str  # "decode" | "prefill"
    precision: str  # "int8" | "fp16"
    description: str
    tp_size: int
    tokens_per_step: float  # effective emitted tokens (decode) or prompt tokens (prefill)
    query_rows_per_step: int  # Q rows processed per forward step (e.g. 8 for DFlash2 1+7, 20000 for prefill)
    weight_gb_per_card: float
    kv_gb_per_card: float
    compute_gops_per_card: float  # GFLOP (fp16) or GOPS (int8) per card per step
    shm_ar_count: int
    shm_ar_ms: float
    wall_ms: float
    source_ref: str


VERIFIED_WORKLOADS: List[WorkloadSpec] = [
    WorkloadSpec(
        id="qwen38-v12-b1-short",
        model="Qwen3.8-27B (v12)",
        phase="decode",
        precision="int8",
        description="B=1 short decode (Q=8 DFlash2 1+7, T=0.6)",
        tp_size=4,
        tokens_per_step=3.45,
        query_rows_per_step=8,
        weight_gb_per_card=7.42,
        kv_gb_per_card=0.03,
        compute_gops_per_card=118.7,
        shm_ar_count=138,
        shm_ar_ms=15.605,
        wall_ms=80.5,
        source_ref="HANDOFF_V12_SWARM.md §2, SPRINT_V12.md §1.1/§3.1",
    ),
    WorkloadSpec(
        id="qwen38-v11-b1-100k-dense",
        model="Qwen3.8-27B (v11)",
        phase="decode",
        precision="int8",
        description="B=1 100K decode full FP16 NZ64 KV (baseline)",
        tp_size=4,
        tokens_per_step=3.45,
        query_rows_per_step=8,
        weight_gb_per_card=7.42,
        kv_gb_per_card=1.638,
        compute_gops_per_card=131.8,
        shm_ar_count=138,
        shm_ar_ms=17.489,
        wall_ms=92.6,
        source_ref="HANDOFF_V12_SWARM.md §2, SPRINT_V12.md §1.2",
    ),
    WorkloadSpec(
        id="qwen38-v12-b1-100k-quest",
        model="Qwen3.8-27B (v12)",
        phase="decode",
        precision="int8",
        description="B=1 100K decode Quest Top-256 sparse KV",
        tp_size=4,
        tokens_per_step=3.41,
        query_rows_per_step=8,
        weight_gb_per_card=7.42,
        kv_gb_per_card=0.319,  # 256/1563 pages (~0.268 GB) + 3.1% page envelope summary (~0.051 GB)
        compute_gops_per_card=121.3,
        shm_ar_count=138,
        shm_ar_ms=15.605,
        wall_ms=84.17,
        source_ref="SPRINT_V12.md §1.2/§3.4 (ljsan4 84.17 ms, 40.52 tok/s)",
    ),
    WorkloadSpec(
        id="qwen38-v12-b4-code",
        model="Qwen3.8-27B (v12)",
        phase="decode",
        precision="int8",
        description="B=4 concurrent decode (M=32 dual graph, 512 KiB SHM)",
        tp_size=4,
        tokens_per_step=16.51,  # 161.89 tok/s * 0.102 s
        query_rows_per_step=32,
        weight_gb_per_card=7.42,
        kv_gb_per_card=0.12,
        compute_gops_per_card=474.9,
        shm_ar_count=138,
        shm_ar_ms=34.451,
        wall_ms=102.0,
        source_ref="SPRINT_V12.md §1.2/§3.1/§3.4 (ljsan4 161.89 tok/s agg)",
    ),
    WorkloadSpec(
        id="qwen38-v12-20k-prefill",
        model="Qwen3.8-27B (v12)",
        phase="prefill",
        precision="int8",
        description="20,000-token cold prefill (4096x4 + 3616 mid-ckpt)",
        tp_size=4,
        tokens_per_step=20000.0,
        query_rows_per_step=20000,
        weight_gb_per_card=37.1,  # 5 chunks * 7.42 GB weight reads
        kv_gb_per_card=1.97,  # 16L paged KV write + causal self-attn KV reads across 5 chunks
        # 25.6B active linear params * 2 * 20K / 4 TP = 256,000 GOPS + ~19,600 GFLOP full-attn
        compute_gops_per_card=275600.0,
        shm_ar_count=640,  # 5 chunks * 128 AR
        shm_ar_ms=1950.0,  # exposed comm + sync budget from V11_COMM / v12
        wall_ms=9394.8,
        source_ref="SPRINT_V12.md §1.1 (ljsan4 9.3948 s prefill / 9.4581 s TTFT)",
    ),
    WorkloadSpec(
        id="qwen4-v4-b1-decode",
        model="Qwen4-35B-A3B (Sprint v4)",
        phase="decode",
        precision="int8",
        description="B=1 decode (Q=4 MTP=3, 1207 weights, T=0.6)",
        tp_size=4,
        tokens_per_step=2.95,
        query_rows_per_step=4,
        # ~3.0B active linear params + MTP draft head, selective W8A8/FP16 across TP=4 (~1.15 GB/card)
        weight_gb_per_card=1.15,
        kv_gb_per_card=0.05,
        compute_gops_per_card=9.6,
        shm_ar_count=84,
        shm_ar_ms=9.5,
        wall_ms=54.5,
        source_ref="qwen4 Sprint v4 ALL-IN (54.36-54.58 ms/step, 45.4-59.4 tok/s)",
    ),
]


@dataclass(frozen=True)
class RooflineMetrics:
    id: str
    model: str
    phase: str
    description: str
    wall_ms: float
    throughput_tok_s: float
    total_hbm_gb_per_card: float
    arithmetic_intensity: float
    bound: str  # "memory" | "compute"
    achieved_hbm_gbps: float
    mbu_spec_pct: float
    mbu_stream_pct: float
    achieved_compute_tops: float
    mfu_spec_pct: float
    mfu_emp_pct: float
    hbm_floor_stream_ms: float
    compute_floor_emp_ms: float
    shm_ar_ms: float
    residual_bubble_ms: float
    silicon_sol_pct: float
    system_sol_pct: float  # includes unavoidable Host-SHM no-P2P comm floor


def compute_roofline(hw: HardwareProfile, wl: WorkloadSpec) -> RooflineMetrics:
    if wl.wall_ms <= 0.0:
        raise ValueError(f"wall_ms must be positive, got {wl.wall_ms}")
    wall_s = wl.wall_ms / 1000.0
    total_hbm_gb = wl.weight_gb_per_card + wl.kv_gb_per_card
    if total_hbm_gb <= 0.0:
        raise ValueError(f"total_hbm_gb must be positive, got {total_hbm_gb}")

    spec_peak = hw.spec_int8_tops if wl.precision == "int8" else hw.spec_fp16_tflops
    emp_peak = hw.empirical_int8_tops if wl.precision == "int8" else hw.empirical_fp16_tflops

    achieved_hbm_gbps = total_hbm_gb / wall_s
    mbu_spec_pct = 100.0 * achieved_hbm_gbps / hw.spec_hbm_gbps
    mbu_stream_pct = 100.0 * achieved_hbm_gbps / hw.empirical_stream_gbps

    achieved_compute_tops = (wl.compute_gops_per_card / 1000.0) / wall_s
    mfu_spec_pct = 100.0 * achieved_compute_tops / spec_peak
    mfu_emp_pct = 100.0 * achieved_compute_tops / emp_peak

    hbm_floor_stream_ms = (total_hbm_gb / hw.empirical_stream_gbps) * 1000.0
    compute_floor_emp_ms = ((wl.compute_gops_per_card / 1000.0) / emp_peak) * 1000.0
    ai = wl.compute_gops_per_card / total_hbm_gb  # OP/Byte (GOPS / GB == OP/B)

    silicon_floor_ms = max(hbm_floor_stream_ms, compute_floor_emp_ms)
    bound = "compute" if compute_floor_emp_ms >= hbm_floor_stream_ms else "memory"

    silicon_sol_pct = min(100.0, 100.0 * silicon_floor_ms / wl.wall_ms)
    system_floor_ms = silicon_floor_ms + wl.shm_ar_ms
    system_sol_pct = min(100.0, 100.0 * system_floor_ms / wl.wall_ms)
    residual_bubble_ms = max(0.0, wl.wall_ms - system_floor_ms)

    return RooflineMetrics(
        id=wl.id,
        model=wl.model,
        phase=wl.phase,
        description=wl.description,
        wall_ms=wl.wall_ms,
        throughput_tok_s=wl.tokens_per_step / wall_s,
        total_hbm_gb_per_card=total_hbm_gb,
        arithmetic_intensity=ai,
        bound=bound,
        achieved_hbm_gbps=achieved_hbm_gbps,
        mbu_spec_pct=mbu_spec_pct,
        mbu_stream_pct=mbu_stream_pct,
        achieved_compute_tops=achieved_compute_tops,
        mfu_spec_pct=mfu_spec_pct,
        mfu_emp_pct=mfu_emp_pct,
        hbm_floor_stream_ms=hbm_floor_stream_ms,
        compute_floor_emp_ms=compute_floor_emp_ms,
        shm_ar_ms=wl.shm_ar_ms,
        residual_bubble_ms=residual_bubble_ms,
        silicon_sol_pct=silicon_sol_pct,
        system_sol_pct=system_sol_pct,
    )


def render_markdown(hw: HardwareProfile, metrics: List[RooflineMetrics]) -> str:
    lines: List[str] = [
        f"## Ascend 310P3 Empirical Roofline & SOL% Report ({hw.name})",
        "",
        (
            f"Single-card ceilings: HBM `{hw.spec_hbm_gbps:.1f} GB/s` spec / "
            f"`{hw.empirical_stream_gbps:.1f} GB/s` STREAM-effective; "
            f"Cube `{hw.spec_fp16_tflops:.0f} TF/s` FP16 (`{hw.empirical_fp16_tflops:.0f}` emp) / "
            f"`{hw.spec_int8_tops:.0f} TOPS` INT8 (`{hw.empirical_int8_tops:.0f}` emp); "
            f"Pinned Host-DMA `{hw.pcie_pinned_dma_gibps:.2f} GiB/s`."
        ),
        "",
        (
            "| Workload | Wall (ms) | Throughput | HBM/card | Bound (AI) | "
            "STREAM MBU% | Emp MFU% | Silicon Floor | SHM AR | Bubble | Silicon SOL% | System SOL% |"
        ),
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in metrics:
        silicon_floor = max(m.hbm_floor_stream_ms, m.compute_floor_emp_ms)
        lines.append(
            f"| `{m.id}` ({m.description}) | {m.wall_ms:.2f} | {m.throughput_tok_s:.1f} tok/s | "
            f"{m.total_hbm_gb_per_card:.2f} GB | {m.bound} ({m.arithmetic_intensity:.1f}) | "
            f"{m.mbu_stream_pct:.1f}% | {m.mfu_emp_pct:.1f}% | "
            f"{silicon_floor:.2f} ms | {m.shm_ar_ms:.2f} ms | {m.residual_bubble_ms:.2f} ms | "
            f"{m.silicon_sol_pct:.1f}% | {m.system_sol_pct:.1f}% |"
        )
    return "\n".join(lines)


def run_hw_microbench(device_id: int = 0, iters: int = 30, warmup: int = 5) -> Dict[str, Any]:
    """Measure empirical STREAM Copy/Triad and FP16 GEMM on a live Ascend 310P3."""
    import torch
    import torch_npu  # type: ignore[import-not-found]

    device = torch.device(f"npu:{device_id}")
    torch.npu.set_device(device)

    # 1. STREAM Copy (256 MiB read + 256 MiB write = 512 MiB / iter)
    n_elems = 128 * 1024 * 1024  # 128M fp16 = 256 MiB
    src = torch.ones(n_elems, dtype=torch.float16, device=device)
    dst = torch.empty_like(src)
    for _ in range(warmup):
        dst.copy_(src)
    torch.npu.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src)
    torch.npu.synchronize(device)
    dt_copy = (time.perf_counter() - t0) / iters
    copy_gbps = (2.0 * n_elems * 2.0) / 1e9 / dt_copy

    # 2. STREAM Triad (a = b + 2.0 * c -> 2 read + 1 write = 3 * 256 MiB)
    b = torch.ones(n_elems, dtype=torch.float16, device=device)
    c = torch.ones(n_elems, dtype=torch.float16, device=device)
    for _ in range(warmup):
        torch.add(b, c, alpha=2.0, out=dst)
    torch.npu.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        torch.add(b, c, alpha=2.0, out=dst)
    torch.npu.synchronize(device)
    dt_triad = (time.perf_counter() - t0) / iters
    triad_gbps = (3.0 * n_elems * 2.0) / 1e9 / dt_triad
    del src, dst, b, c
    torch.npu.empty_cache()

    # 3. FP16 Cube GEMM (4096 x 4096 x 4096)
    m = n = k = 4096
    a_mat = torch.randn((m, k), dtype=torch.float16, device=device)
    b_mat = torch.randn((k, n), dtype=torch.float16, device=device)
    for _ in range(warmup):
        _ = torch.matmul(a_mat, b_mat)
    torch.npu.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = torch.matmul(a_mat, b_mat)
    torch.npu.synchronize(device)
    dt_gemm = (time.perf_counter() - t0) / iters
    fp16_tflops = (2.0 * m * n * k) / 1e12 / dt_gemm

    return {
        "device": f"npu:{device_id}",
        "stream_copy_gbps": round(copy_gbps, 2),
        "stream_triad_gbps": round(triad_gbps, 2),
        "empirical_stream_gbps": round(max(copy_gbps, triad_gbps), 2),
        "empirical_fp16_tflops": round(fp16_tflops, 2),
        "empirical_int8_tops": round(fp16_tflops * 2.0, 2),
    }


def load_hw_profile(hw_json: Optional[str], stream_gbps: Optional[float]) -> HardwareProfile:
    base = asdict(DEFAULT_310P3)
    if hw_json:
        data = json.loads(Path(hw_json).read_text(encoding="utf-8"))
        for key in ("empirical_stream_gbps", "empirical_fp16_tflops", "empirical_int8_tops"):
            if key in data and data[key] is not None:
                base[key] = float(data[key])
    if stream_gbps is not None:
        base["empirical_stream_gbps"] = float(stream_gbps)
    return HardwareProfile(**base)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Ascend 310P3 Roofline / STREAM MBU / SOL% tool")
    parser.add_argument("--report", action="store_true", help="Print analytical Roofline/SOL%% ledger")
    parser.add_argument("--bench-hw", action="store_true", help="Run live 310P3 STREAM/GEMM microbench")
    parser.add_argument("--device", type=int, default=0, help="NPU device index for --bench-hw")
    parser.add_argument("--hw-json", type=str, default=None, help="Load empirical ceilings JSON")
    parser.add_argument("--stream-gbps", type=float, default=None, help="Override empirical STREAM GB/s")
    parser.add_argument("--filter", type=str, default=None, help="Substring filter on workload id")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--out", type=str, default=None, help="Optional output file path")
    args = parser.parse_args(argv)

    if not args.report and not args.bench_hw:
        args.report = True

    if args.bench_hw:
        res = run_hw_microbench(device_id=args.device)
        text = json.dumps(res, indent=2)
        if args.out:
            Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0

    hw = load_hw_profile(args.hw_json, args.stream_gbps)
    workloads = [w for w in VERIFIED_WORKLOADS if not args.filter or args.filter in w.id]
    metrics = [compute_roofline(hw, w) for w in workloads]
    if args.format == "json":
        payload = {"hardware": asdict(hw), "workloads": [asdict(m) for m in metrics]}
        output = json.dumps(payload, indent=2, ensure_ascii=False)
    else:
        output = render_markdown(hw, metrics)

    if args.out:
        Path(args.out).write_text(output + "\n", encoding="utf-8")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
