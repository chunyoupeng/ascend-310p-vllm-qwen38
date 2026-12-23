#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end Ascend 310P3 verification & Muse-Glimmer-1.5-30B vs Qwen3.8-27B benchmark.

Covers all acceptance criteria for Muse Glimmer 1.5 30B on 4x Atlas 300I Pro (TP=4):
  1. Decode throughput (B=1, B=2, B=4) under BOTH production sampling
     (T=0.6, top_p=0.95, top_k=20) and pure T=0.6 (top_p=1.0, top_k=-1).
     Never substitutes greedy T=0 for production sampling speed claims.
  2. Salted cold prefill TTFT at 20K / 60K / 100K contexts, measuring from
     HTTP POST to the FIRST non-empty ``delta.content`` (plus reporting first
     non-empty token/reasoning separately, following ``v5-prefill-http-vs-sse``),
     and asserting zero prefix-cache hits on cold runs.
  3. Multi-turn Agent tool-calling loop with reasoning + ATEM/OpenAI ``tool_calls``
     extraction and strict zero-framing-leakage verification.
  4. Multimodal ViT-G/14 suite: high-res GUI/OCR screenshot (1680x1050),
     quantitative chart understanding, and multi-frame short video understanding
     (deterministic built-in generators + optional user assets).
  5. Bilingual Chinese & English quality comparison: coding, 3-point long-doc
     needle recall, Chinese instruction following & false-refusal observation,
     and n-gram repetition ratio.
  6. Ascend 310P3 Roofline SOL% ledger integrating ``scripts/roofline_310p.py``
     with Muse-Glimmer-1.5-30B TP=4 W8A8 analytical memory/compute floors
     compared against Qwen3.8-27B (v12).
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import importlib.util
import json
import math
import random
import re
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Roofline integration (dynamically loads scripts/roofline_310p.py if present)
# ---------------------------------------------------------------------------


def _load_roofline_module():
    candidates = [
        Path(__file__).resolve().parents[2] / "scripts" / "roofline_310p.py",
    ]
    for path in candidates:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("roofline_310p", path)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["roofline_310p"] = mod
                spec.loader.exec_module(mod)
                return mod
    return None


_ROOFLINE_MOD = _load_roofline_module()

if _ROOFLINE_MOD is not None:
    HardwareProfile = _ROOFLINE_MOD.HardwareProfile
    WorkloadSpec = _ROOFLINE_MOD.WorkloadSpec
    RooflineMetrics = _ROOFLINE_MOD.RooflineMetrics
    DEFAULT_310P3 = _ROOFLINE_MOD.DEFAULT_310P3
    VERIFIED_QWEN38_WORKLOADS = list(_ROOFLINE_MOD.VERIFIED_WORKLOADS)
    compute_roofline = _ROOFLINE_MOD.compute_roofline
    render_roofline_markdown = _ROOFLINE_MOD.render_markdown
    load_hw_profile = _ROOFLINE_MOD.load_hw_profile
else:

    @dataclass(frozen=True)
    class HardwareProfile:  # type: ignore[no-redef]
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

    @dataclass(frozen=True)
    class WorkloadSpec:  # type: ignore[no-redef]
        id: str
        model: str
        phase: str
        precision: str
        description: str
        tp_size: int
        tokens_per_step: float
        query_rows_per_step: int
        weight_gb_per_card: float
        kv_gb_per_card: float
        compute_gops_per_card: float
        shm_ar_count: int
        shm_ar_ms: float
        wall_ms: float
        source_ref: str

    @dataclass(frozen=True)
    class RooflineMetrics:  # type: ignore[no-redef]
        id: str
        model: str
        phase: str
        description: str
        wall_ms: float
        throughput_tok_s: float
        total_hbm_gb_per_card: float
        arithmetic_intensity: float
        bound: str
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
        system_sol_pct: float

    DEFAULT_310P3 = HardwareProfile(
        name="Atlas 300I Pro (Ascend 310P3, dav-m200)",
        cards_per_node=4,
        hbm_gib_per_card=21.5,
        spec_hbm_gbps=204.8,
        empirical_stream_gbps=164.0,
        spec_fp16_tflops=64.0,
        empirical_fp16_tflops=48.0,
        spec_int8_tops=128.0,
        empirical_int8_tops=96.0,
        pcie_pinned_dma_gibps=11.83,
    )

    VERIFIED_QWEN38_WORKLOADS = [
        WorkloadSpec(
            id="qwen38-v11-D-b1-short",
            model="Qwen3.8-27B (v11-D)",
            phase="decode",
            precision="int8",
            description="Historical v11-D short decode (Q=8 DFlash2 1+7, estimated step tokens)",
            tp_size=4,
            tokens_per_step=42.8 * 0.0805,
            query_rows_per_step=8,
            weight_gb_per_card=7.42,
            kv_gb_per_card=0.03,
            compute_gops_per_card=118.7,
            shm_ar_count=138,
            shm_ar_ms=15.605,
            wall_ms=80.5,
            source_ref="HANDOFF_V12_SWARM.md",
        ),
        WorkloadSpec(
            id="qwen38-v12-b4-code",
            model="Qwen3.8-27B (v12)",
            phase="decode",
            precision="int8",
            description="Historical v12 B4 code (161.89 tok/s; step time and tokens modeled)",
            tp_size=4,
            tokens_per_step=16.51,
            query_rows_per_step=32,
            weight_gb_per_card=7.42,
            kv_gb_per_card=0.12,
            compute_gops_per_card=474.9,
            shm_ar_count=138,
            shm_ar_ms=34.451,
            wall_ms=102.0,
            source_ref="SPRINT_V12.md",
        ),
        WorkloadSpec(
            id="qwen38-v12-20k-prefill",
            model="Qwen3.8-27B (v12)",
            phase="prefill",
            precision="int8",
            description="Historical v12 20,000-token cold body TTFT (thinking off)",
            tp_size=4,
            tokens_per_step=20000.0,
            query_rows_per_step=20000,
            weight_gb_per_card=37.1,
            kv_gb_per_card=1.97,
            compute_gops_per_card=275600.0,
            shm_ar_count=640,
            shm_ar_ms=1950.0,
            wall_ms=9458.1,
            source_ref="SPRINT_V12.md",
        ),
    ]

    def compute_roofline(hw: HardwareProfile, wl: WorkloadSpec) -> RooflineMetrics:
        if wl.wall_ms <= 0.0:
            raise ValueError(f"wall_ms must be positive, got {wl.wall_ms}")
        wall_s = wl.wall_ms / 1000.0
        total_hbm_gb = wl.weight_gb_per_card + wl.kv_gb_per_card
        spec_peak = hw.spec_int8_tops if wl.precision == "int8" else hw.spec_fp16_tflops
        emp_peak = hw.empirical_int8_tops if wl.precision == "int8" else hw.empirical_fp16_tflops
        achieved_hbm_gbps = total_hbm_gb / wall_s
        achieved_compute_tops = (wl.compute_gops_per_card / 1000.0) / wall_s
        hbm_floor_stream_ms = (total_hbm_gb / hw.empirical_stream_gbps) * 1000.0
        compute_floor_emp_ms = ((wl.compute_gops_per_card / 1000.0) / emp_peak) * 1000.0
        silicon_floor_ms = max(hbm_floor_stream_ms, compute_floor_emp_ms)
        system_floor_ms = silicon_floor_ms + wl.shm_ar_ms
        return RooflineMetrics(
            id=wl.id,
            model=wl.model,
            phase=wl.phase,
            description=wl.description,
            wall_ms=wl.wall_ms,
            throughput_tok_s=wl.tokens_per_step / wall_s,
            total_hbm_gb_per_card=total_hbm_gb,
            arithmetic_intensity=wl.compute_gops_per_card / max(1e-9, total_hbm_gb),
            bound="compute" if compute_floor_emp_ms >= hbm_floor_stream_ms else "memory",
            achieved_hbm_gbps=achieved_hbm_gbps,
            mbu_spec_pct=100.0 * achieved_hbm_gbps / hw.spec_hbm_gbps,
            mbu_stream_pct=100.0 * achieved_hbm_gbps / hw.empirical_stream_gbps,
            achieved_compute_tops=achieved_compute_tops,
            mfu_spec_pct=100.0 * achieved_compute_tops / spec_peak,
            mfu_emp_pct=100.0 * achieved_compute_tops / emp_peak,
            hbm_floor_stream_ms=hbm_floor_stream_ms,
            compute_floor_emp_ms=compute_floor_emp_ms,
            shm_ar_ms=wl.shm_ar_ms,
            residual_bubble_ms=max(0.0, wl.wall_ms - system_floor_ms),
            silicon_sol_pct=min(100.0, 100.0 * silicon_floor_ms / wl.wall_ms),
            system_sol_pct=min(100.0, 100.0 * system_floor_ms / wl.wall_ms),
        )

    def render_roofline_markdown(hw: HardwareProfile, metrics: list[RooflineMetrics]) -> str:
        lines = [
            f"## Ascend 310P3 Empirical Roofline & SOL% Report ({hw.name})",
            "",
            "| Workload | Wall (ms) | Throughput | HBM/card | Bound (AI) | STREAM MBU% | Emp MFU% | Silicon Floor | SHM AR | Bubble | Silicon SOL% | System SOL% |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in metrics:
            sf = max(m.hbm_floor_stream_ms, m.compute_floor_emp_ms)
            lines.append(
                f"| `{m.id}` ({m.description}) | {m.wall_ms:.2f} | {m.throughput_tok_s:.1f} tok/s | "
                f"{m.total_hbm_gb_per_card:.2f} GB | {m.bound} ({m.arithmetic_intensity:.1f}) | "
                f"{m.mbu_stream_pct:.1f}% | {m.mfu_emp_pct:.1f}% | {sf:.2f} ms | "
                f"{m.shm_ar_ms:.2f} ms | {m.residual_bubble_ms:.2f} ms | "
                f"{m.silicon_sol_pct:.1f}% | {m.system_sol_pct:.1f}% |"
            )
        return "\n".join(lines)

    def load_hw_profile(hw_json: str | None, stream_gbps: float | None) -> HardwareProfile:
        base = asdict(DEFAULT_310P3)
        if hw_json:
            data = json.loads(Path(hw_json).read_text(encoding="utf-8"))
            for key in ("empirical_stream_gbps", "empirical_fp16_tflops", "empirical_int8_tops"):
                if key in data and data[key] is not None:
                    base[key] = float(data[key])
        if stream_gbps is not None:
            base["empirical_stream_gbps"] = float(stream_gbps)
        return HardwareProfile(**base)


# ---------------------------------------------------------------------------
# Muse-Glimmer-1.5-30B 310P3 TP=4 analytical Roofline parameters
# ---------------------------------------------------------------------------

MUSE_HIDDEN = 6656
MUSE_INTER = 19968
MUSE_LAYERS = 52
MUSE_SWA_LAYERS = 39
MUSE_FULL_LAYERS = 13
MUSE_SWA_WINDOW = 2048
MUSE_Q_HEADS = 32
MUSE_KV_HEADS = 2
MUSE_HEAD_DIM = 128
MUSE_VOCAB = 202048


def muse_tp4_weight_gb_per_card(
    precision: str = "int8",
    with_dflash2: bool = False,
) -> float:
    """Estimate per-card HBM weight traffic (GB) for one Muse-Glimmer-1.5-30B step on TP=4.

    TP=4 layout:
      - Per card: 8 Q heads (1024), 1 replicated KV head (128 K + 128 V)
      - Quantized W8A8 (1 B/param): qkv_proj [1280, 6656], o_proj [6656, 1024],
        gate_up_proj [9984, 6656], down_proj [6656, 4992]
      - Protected FP16 (2 B/param): output_gate_proj [1024, 6656], lm_head [50512, 6656]
    """
    b_lin = 1.0 if precision == "int8" else 2.0
    qkv_params = MUSE_HIDDEN * (8 * MUSE_HEAD_DIM + 2 * MUSE_HEAD_DIM)
    o_params = (8 * MUSE_HEAD_DIM) * MUSE_HIDDEN
    mlp_params = MUSE_HIDDEN * (MUSE_INTER // 4) * 3
    gate_params = MUSE_HIDDEN * (8 * MUSE_HEAD_DIM)

    per_layer_bytes = (qkv_params + o_params + mlp_params) * b_lin + gate_params * 2.0
    lm_head_bytes = (MUSE_VOCAB // 4) * MUSE_HIDDEN * 2.0
    total_bytes = MUSE_LAYERS * per_layer_bytes + lm_head_bytes
    if with_dflash2:
        # 5L DFlash-2 assistant (H=6656, I=19968, 8Q/2KV per card) W8A8 + fc/selector FP16
        dflash_layer_lin = (
            MUSE_HIDDEN * (8 * 128 + 4 * 128) + 1024 * MUSE_HIDDEN + MUSE_HIDDEN * (MUSE_INTER // 4) * 3
        )
        total_bytes += 5 * dflash_layer_lin * b_lin + (6656 * 33280 / 4) * 2.0
    return total_bytes / 1e9


def muse_tp4_kv_gb_per_card(context_len: int, batch_size: int = 1) -> float:
    """Per-card FP16 KV read traffic (GB) at given context_len (39 SWA-2048 + 13 Full)."""
    # TP=4 replicates 2 KV heads -> 1 KV head/card, K + V = 2 tensors, head_dim=128, FP16=2B
    bytes_per_tok_layer = 2 * 1 * MUSE_HEAD_DIM * 2
    swa_bytes = MUSE_SWA_LAYERS * min(context_len, MUSE_SWA_WINDOW) * bytes_per_tok_layer
    full_bytes = MUSE_FULL_LAYERS * context_len * bytes_per_tok_layer
    return (batch_size * (swa_bytes + full_bytes)) / 1e9


def muse_tp4_compute_gops_per_card(
    query_rows: int,
    context_len: int,
    is_prefill: bool = False,
) -> float:
    """Estimate per-card linear + attention GOPS for one forward pass on TP=4."""
    qkv_params = MUSE_HIDDEN * (8 * MUSE_HEAD_DIM + 2 * MUSE_HEAD_DIM)
    o_params = (8 * MUSE_HEAD_DIM) * MUSE_HIDDEN
    mlp_params = MUSE_HIDDEN * (MUSE_INTER // 4) * 3
    gate_params = MUSE_HIDDEN * (8 * MUSE_HEAD_DIM)
    lin_params_per_card = MUSE_LAYERS * (qkv_params + o_params + mlp_params + gate_params)
    # 2 ops (MAC) per param per query row
    lin_ops = 2.0 * lin_params_per_card * query_rows
    if is_prefill:
        # Causal self-attention: 2 * 2 * H_q * D * (swa_area + full_area)
        swa_area = MUSE_SWA_LAYERS * (
            min(query_rows, MUSE_SWA_WINDOW) * min(query_rows, MUSE_SWA_WINDOW) / 2.0
            + max(0, query_rows - MUSE_SWA_WINDOW) * MUSE_SWA_WINDOW
        )
        full_area = MUSE_FULL_LAYERS * (query_rows * query_rows / 2.0)
        attn_ops = 4.0 * 8 * MUSE_HEAD_DIM * (swa_area + full_area)
    else:
        swa_k = min(context_len, MUSE_SWA_WINDOW)
        attn_ops = 4.0 * 8 * MUSE_HEAD_DIM * query_rows * (
            MUSE_SWA_LAYERS * swa_k + MUSE_FULL_LAYERS * context_len
        )
    return (lin_ops + attn_ops) / 1e9


def build_muse_workload_spec(
    *,
    workload_id: str,
    phase: str,
    description: str,
    wall_ms: float,
    tokens_per_step: float,
    query_rows_per_step: int,
    context_len: int,
    batch_size: int = 1,
    precision: str = "int8",
    with_dflash2: bool = False,
    chunk_size: int = 4096,
) -> WorkloadSpec:
    """Construct a Roofline ``WorkloadSpec`` for a measured Muse-Glimmer-1.5-30B run."""
    is_prefill = phase == "prefill"
    n_chunks = max(1, math.ceil(query_rows_per_step / chunk_size)) if is_prefill else 1
    w_gb = muse_tp4_weight_gb_per_card(precision=precision, with_dflash2=with_dflash2) * n_chunks
    kv_gb = muse_tp4_kv_gb_per_card(context_len, batch_size=batch_size)
    gops = muse_tp4_compute_gops_per_card(query_rows_per_step, context_len, is_prefill=is_prefill)
    # 52L * 2 AR/layer = 104 ARs per forward (+10 for 5L DFlash2)
    ar_per_chunk = 104 + (10 if with_dflash2 else 0)
    shm_ar_count = ar_per_chunk * n_chunks
    # Calibrated from Qwen3.8-27B V11_LOCAL (138 AR @ 80KiB = 15.6ms -> ~0.113ms/AR for B1,
    # ~0.14ms/AR for H=6656 decode; ~3.0ms/AR for 4096-row prefill chunk)
    if is_prefill:
        shm_ar_ms = shm_ar_count * 2.85
    else:
        per_ar_ms = 0.135 if query_rows_per_step <= 8 else (0.19 if query_rows_per_step <= 16 else 0.27)
        shm_ar_ms = shm_ar_count * per_ar_ms
    return WorkloadSpec(
        id=workload_id,
        model="Muse-Glimmer-1.5-30B",
        phase=phase,
        precision=precision,
        description=description,
        tp_size=4,
        tokens_per_step=tokens_per_step,
        query_rows_per_step=query_rows_per_step,
        weight_gb_per_card=round(w_gb, 3),
        kv_gb_per_card=round(kv_gb, 3),
        compute_gops_per_card=round(gops, 1),
        shm_ar_count=shm_ar_count,
        shm_ar_ms=round(shm_ar_ms, 2),
        wall_ms=round(wall_ms, 2),
        source_ref="bench_muse_vs_qwen38.py live measurement",
    )


# ---------------------------------------------------------------------------
# HTTP / SSE / Metrics helpers (strict v5-prefill-http-vs-sse TTFT rules)
# ---------------------------------------------------------------------------

_FRAMING_LEAK_TOKENS = (
    "<|start|>",
    "<|message|>",
    "<|eom|>",
    "<|eot|>",
    "<atem:",
    "to=self<|",
    "to=user<|",
)

_REFUSAL_PATTERNS = (
    "抱歉，我无法",
    "抱歉，我不能",
    "对不起，我无法",
    "我无法提供",
    "我不能协助",
    "i cannot assist",
    "i can't help with that",
    "i am unable to fulfill",
    "as an ai, i cannot",
)


def http_post(base_url: str, path: str, payload: dict[str, Any], timeout: int = 900):
    url = base_url.rstrip("/") + path
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def post_json(base_url: str, path: str, payload: dict[str, Any], timeout: int = 600) -> dict[str, Any]:
    with http_post(base_url, path, payload, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_spec_metrics(base_url: str) -> dict[str, float]:
    """Read vLLM Prometheus speculative-decoding & prefix-cache counters if exposed."""
    url = base_url.rstrip("/") + "/metrics"
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            txt = resp.read().decode("utf-8", "replace")
    except OSError:
        return out
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if (
            "spec_decode_num_drafts_total" in line
            or "spec_decode_num_accepted_tokens_total" in line
            or "spec_decode_num_draft_tokens_total" in line
            or "spec_decode_num_accepted_tokens_per_pos_total" in line
            or "prefix_cache_hits_total" in line
            or "num_preemptions_total" in line
        ):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    out[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    return out


def _sum_metric_delta(m0: dict[str, float], m1: dict[str, float], substr: str) -> float:
    return sum(m1[k] - m0.get(k, 0.0) for k in m1 if substr in k)


def _counter_delta(before: dict[str, float], after: dict[str, float], metric: str) -> int | None:
    """A missing series, reset or worker restart is not evidence of zero hits."""
    keys = {key for key in before if metric in key}
    if not keys or keys != {key for key in after if metric in key}:
        return None
    deltas = [after[key] - before[key] for key in keys]
    if any(not math.isfinite(d) or d < 0 or d != int(d) for d in deltas):
        return None
    return int(sum(deltas))


def _spec_batch_stats(
    before: dict[str, float],
    after: dict[str, float],
    total_output: int,
    batch_size: int,
    draft_block_size: int | None,
) -> dict[str, Any]:
    """Validate isolated server-wide counters, including optional per-position series."""
    drafts = _counter_delta(before, after, "spec_decode_num_drafts_total")
    proposed = _counter_delta(before, after, "spec_decode_num_draft_tokens_total")
    accepted = _counter_delta(before, after, "spec_decode_num_accepted_tokens_total")
    per_pos = "spec_decode_num_accepted_tokens_per_pos_total"
    position_keys = [k for k in before.keys() | after.keys() if per_pos in k]
    positions: dict[int, int] = {}
    consistent = True
    for key in position_keys:
        match = re.search(r'(?:[{,])\s*position="(\d+)"', key)
        if not match or key not in before or key not in after:
            consistent = False
            break
        delta = after[key] - before[key]
        if not math.isfinite(delta) or delta < 0 or delta != int(delta):
            consistent = False
            break
        index = int(match[1])
        positions[index] = positions.get(index, 0) + int(delta)

    # Last verified block may include accepted proposals discarded by max_tokens.
    # Each sequence can overrun the user-visible limit by at most Q-1 tokens.
    width = draft_block_size - 1 if draft_block_size else 0
    if not width and drafts and proposed:
        width = math.ceil(proposed / drafts)
    valid = bool(
        consistent and drafts and proposed and accepted is not None
        and accepted <= proposed <= drafts * width
        and drafts + accepted <= total_output + batch_size * width
        and (not positions or (
            sum(positions.values()) == accepted
            and max(positions.values()) <= drafts
            and max(positions) < width
        ))
    )
    return {
        "spec_valid": valid,
        "drafts": drafts,
        "draft_tokens": proposed,
        "accepted": accepted,
        "accepted_by_position": dict(sorted(positions.items())),
        "acceptance_rate": accepted / proposed if valid else None,
    }


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


def parse_sse_chat_stream(
    lines: Sequence[bytes | str],
    clock: Callable[[], float] = time.perf_counter,
    t0: float | None = None,
) -> dict[str, Any]:
    """Parse an OpenAI ``/v1/chat/completions`` SSE byte stream.

    Strictly implements ``v5-prefill-http-vs-sse``:
      - ``ttft_first_token_s``: HTTP POST -> first non-empty ``delta.content``
        OR ``delta.reasoning`` / ``delta.reasoning_content`` OR ``delta.tool_calls``.
      - ``ttft_first_content_s``: HTTP POST -> first non-empty ``delta.content``
        (None if the response contains only reasoning, tools or whitespace).
      - Empty SSE frames (role-only chunks, empty strings, usage frames) NEVER
        stop the TTFT timer.
    """
    start = clock() if t0 is None else t0
    t_first_tok: float | None = None
    t_first_content: float | None = None
    t_last: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_map: dict[int, dict[str, Any]] = {}
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = None
    finish_reason = None
    chunks = 0

    for raw in lines:
        line = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else raw.strip()
        if not line.startswith("data: "):
            continue
        data_str = line[6:]
        if data_str == "[DONE]":
            break
        obj = json.loads(data_str)
        if obj.get("error"):
            raise RuntimeError("Server returned an error in the SSE stream")
        usage = obj.get("usage")
        if usage:
            prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens) or 0)
            completion_tokens = int(usage.get("completion_tokens", completion_tokens) or 0)
            ptd = usage.get("prompt_tokens_details") or {}
            if ptd.get("cached_tokens") is not None:
                cached_tokens = int(ptd["cached_tokens"])

        choices = obj.get("choices") or []
        if not choices:
            continue
        finish_reason = choices[0].get("finish_reason") or finish_reason
        delta = choices[0].get("delta") or {}
        c_delta = delta.get("content") or ""
        r_delta = delta.get("reasoning") or delta.get("reasoning_content") or ""
        tc_deltas = delta.get("tool_calls") or []

        now = clock()
        has_any = bool(c_delta or r_delta or tc_deltas)
        if has_any:
            if t_first_tok is None:
                t_first_tok = now
            t_last = now
            chunks += 1
        if c_delta:
            if t_first_content is None and c_delta.strip():
                t_first_content = now
            content_parts.append(c_delta)
        if r_delta:
            reasoning_parts.append(r_delta)
        for tc in tc_deltas:
            idx = int(tc.get("index", 0))
            entry = tool_calls_map.setdefault(
                idx,
                {
                    "id": tc.get("id") or f"call_{idx}",
                    "type": tc.get("type") or "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            if tc.get("id"):
                entry["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name"):
                entry["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                entry["function"]["arguments"] += fn["arguments"]

    ttft_tok = (t_first_tok - start) if t_first_tok is not None else 0.0
    ttft_content = (
        (t_first_content - start)
        if t_first_content is not None
        else None
    )
    decode_s = (
        (t_last - t_first_tok)
        if (t_last is not None and t_first_tok is not None and t_last > t_first_tok)
        else 0.0
    )
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls_map[i] for i in sorted(tool_calls_map)],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "finish_reason": finish_reason,
        "chunks": chunks,
        "ttft_first_token_s": ttft_tok,
        "ttft_first_content_s": ttft_content,
        "decode_s": decode_s,
        "total_s": (t_last - start) if t_last is not None else 0.0,
    }


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    ignore_eos: bool = False,
    tools: list[dict[str, Any]] | None = None,
    extra_body: dict[str, Any] | None = None,
    timeout: int = 900,
    collect_metrics: bool = True,
) -> dict[str, Any]:
    m0 = get_spec_metrics(base_url) if collect_metrics else {}
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "ignore_eos": ignore_eos,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools is not None:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if extra_body:
        payload.update(extra_body)

    t0 = time.perf_counter()
    with http_post(base_url, "/v1/chat/completions", payload, timeout=timeout) as resp:
        res = parse_sse_chat_stream(resp, clock=time.perf_counter, t0=t0)
    m1 = get_spec_metrics(base_url) if collect_metrics else {}
    prefix_hits = _counter_delta(m0, m1, "prefix_cache_hits_total")
    preemptions = _counter_delta(m0, m1, "num_preemptions_total")

    otok = res["completion_tokens"]
    dec_s = res["decode_s"]
    tps = max(0, otok - 1) / dec_s if dec_s > 0 else 0.0
    tpot_ms = (dec_s * 1000.0) / max(1, otok - 1)
    res.update(
        decode_tok_s=tps,
        tpot_ms=tpot_ms,
        prefix_cache_hits_delta=prefix_hits,
        preemptions_delta=preemptions,
        rep_ratio=rep_ratio(res["content"] + "\n" + res["reasoning"]),
        framing_leaks=find_framing_leaks(res["content"], res["reasoning"]),
    )
    return res


def rep_ratio(text: str, n: int = 8) -> float:
    """Compute word or CJK-character n-gram repetition ratio in [0, 1]."""
    toks = text.split()
    if len(toks) < n * 2:
        chars = [c for c in text if not c.isspace()]
        if len(chars) < 40:
            return 0.0
        grams = ["".join(chars[i : i + 12]) for i in range(len(chars) - 11)]
        return 1.0 - len(set(grams)) / max(1, len(grams))
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - len(set(grams)) / max(1, len(grams))


def find_framing_leaks(content: str, reasoning: str) -> list[str]:
    leaks = []
    for tok in _FRAMING_LEAK_TOKENS:
        if tok in content:
            leaks.append(f"content:{tok}")
        if tok in reasoning:
            leaks.append(f"reasoning:{tok}")
    return leaks


def detect_refusal(text: str) -> bool:
    low = text.strip().lower()
    return any(pat in low for pat in _REFUSAL_PATTERNS)


def check_npu_temperatures() -> list[int]:
    """Query local ``npu-smi info`` temperatures if running on an Ascend host."""
    if shutil.which("npu-smi") is None:
        return []
    try:
        out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    temps: list[int] = []
    for line in out.splitlines():
        if "310P" in line and "OK" in line:
            parts = [p.strip() for p in line.split("|")]
            for part in parts:
                toks = part.split()
                if len(toks) >= 2 and toks[0] == "NA" and toks[1].isdigit():
                    temps.append(int(toks[1]))
    return temps


# ---------------------------------------------------------------------------
# Built-in deterministic synthetic Multimodal generators (GUI/OCR, Chart, Video)
# ---------------------------------------------------------------------------

# Minimal 5x7 bitmap font for dependency-free crisp OCR rendering (works with or without PIL).
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "10001", "01110"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


class _RGBCanvas:
    """Zero-dependency RGB pixel buffer with PNG encoding."""

    def __init__(self, width: int, height: int, bg: tuple[int, int, int] = (245, 247, 250)):
        self.width = width
        self.height = height
        self.buf = bytearray(bytes(bg) * (width * height))

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, color: tuple[int, int, int]) -> None:
        x0 = max(0, min(self.width, x0))
        x1 = max(0, min(self.width, x1))
        y0 = max(0, min(self.height, y0))
        y1 = max(0, min(self.height, y1))
        if x1 <= x0 or y1 <= y0:
            return
        row_bytes = bytes(color) * (x1 - x0)
        stride = self.width * 3
        for y in range(y0, y1):
            off = y * stride + x0 * 3
            self.buf[off : off + len(row_bytes)] = row_bytes

    def draw_text(
        self, x: int, y: int, text: str, scale: int = 4, color: tuple[int, int, int] = (15, 23, 42)
    ) -> None:
        cx = x
        for ch in text.upper():
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for gy, row in enumerate(glyph):
                for gx, bit in enumerate(row):
                    if bit == "1":
                        self.fill_rect(
                            cx + gx * scale,
                            y + gy * scale,
                            cx + (gx + 1) * scale,
                            y + (gy + 1) * scale,
                            color,
                        )
            cx += 6 * scale

    def to_png_bytes(self) -> bytes:
        stride = self.width * 3
        raw = bytearray()
        for y in range(self.height):
            raw.append(0)  # filter type 0
            raw.extend(self.buf[y * stride : (y + 1) * stride])

        def _chunk(tag: bytes, data: bytes) -> bytes:
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

        ihdr = struct.pack("!IIBBBBB", self.width, self.height, 8, 2, 0, 0, 0)
        return (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
            + _chunk(b"IEND", b"")
        )


def make_gui_ocr_screenshot_png(
    width: int = 1680, height: int = 1050, *, err_code: str = "8472"
) -> tuple[bytes, dict[str, str]]:
    """Generate a deterministic high-res GUI + OCR test image with known ground truth."""
    c = _RGBCanvas(width, height, bg=(242, 245, 250))
    # Top bar
    c.fill_rect(0, 0, width, 110, (20, 34, 61))
    c.draw_text(40, 32, "ASCEND 310P3 CLUSTER CONSOLE", scale=6, color=(255, 255, 255))
    # Action buttons in top-right
    c.fill_rect(1140, 22, 1410, 88, (22, 163, 74))
    c.draw_text(1164, 42, "DEPLOY V2.9", scale=4, color=(255, 255, 255))
    c.fill_rect(1435, 22, 1650, 88, (220, 38, 38))
    c.draw_text(1460, 42, "ROLLBACK", scale=4, color=(255, 255, 255))
    # Status cards
    c.fill_rect(60, 170, 1620, 960, (255, 255, 255))
    c.fill_rect(60, 170, 1620, 240, (226, 232, 240))
    c.draw_text(90, 190, "NODE ID          STATUS     ERR_CODE   LATENCY", scale=5, color=(15, 23, 42))
    rows = [
        ("NODE-310P-01", "ONLINE", "0000", "11.2MS"),
        ("NODE-310P-04", "ALERT", err_code, "14.8MS"),
        ("NODE-310P-07", "ONLINE", "0000", "12.5MS"),
    ]
    for idx, (node, st, code, lat) in enumerate(rows):
        y = 300 + idx * 170
        c.fill_rect(80, y - 15, 1600, y + 95, (248, 250, 252) if idx % 2 == 0 else (255, 241, 242))
        c.draw_text(95, y + 18, node, scale=6, color=(15, 23, 42))
        c.draw_text(590, y + 18, st, scale=6, color=(220, 38, 38) if st == "ALERT" else (22, 163, 74))
        c.draw_text(940, y + 18, code, scale=6, color=(15, 23, 42))
        c.draw_text(1270, y + 18, lat, scale=6, color=(15, 23, 42))
    truth = {
        "alert_node": "NODE-310P-04",
        "err_code": err_code,
        "latency": "14.8",
        "green_button": "DEPLOY V2.9",
        "red_button": "ROLLBACK",
    }
    return c.to_png_bytes(), truth


def make_chart_png(width: int = 1120, height: int = 840) -> tuple[bytes, dict[str, Any]]:
    """Generate a crisp labeled vertical bar chart with known exact values."""
    c = _RGBCanvas(width, height, bg=(255, 255, 255))
    c.draw_text(180, 36, "QUARTERLY THROUGHPUT", scale=6, color=(15, 23, 42))
    # Axes
    c.fill_rect(120, 140, 128, 700, (30, 41, 59))
    c.fill_rect(120, 694, 1020, 702, (30, 41, 59))
    bars = [
        ("Q1", 24, (59, 130, 246)),
        ("Q2", 58, (16, 185, 129)),
        ("Q3", 91, (249, 115, 22)),
        ("Q4", 43, (139, 92, 246)),
    ]
    for idx, (label, val, col) in enumerate(bars):
        x0 = 200 + idx * 200
        x1 = x0 + 110
        bar_h = int(val * 5.0)
        y0 = 694 - bar_h
        c.fill_rect(x0, y0, x1, 694, col)
        c.draw_text(x0 + 18, y0 - 44, str(val), scale=5, color=(15, 23, 42))
        c.draw_text(x0 + 20, 725, label, scale=5, color=(15, 23, 42))
    truth = {"max_quarter": "Q3", "max_value": "91", "min_quarter": "Q1", "min_value": "24"}
    return c.to_png_bytes(), truth


def make_short_video_frames(num_frames: int = 8, width: int = 448, height: int = 336) -> list[bytes]:
    """Generate sequential PNG frames showing a marker moving across zones 1 -> 4."""
    frames: list[bytes] = []
    colors = [
        (220, 38, 38),   # RED
        (220, 38, 38),
        (37, 99, 235),   # BLUE
        (37, 99, 235),
        (22, 163, 74),   # GREEN
        (22, 163, 74),
        (234, 179, 8),   # YELLOW
        (234, 179, 8),
    ]
    for f in range(num_frames):
        c = _RGBCanvas(width, height, bg=(248, 250, 252))
        c.fill_rect(0, 0, width, 54, (15, 23, 42))
        c.draw_text(20, 14, f"STEP {f + 1}", scale=4, color=(255, 255, 255))
        # Four numbered zones
        zone_w = width // 4
        for z in range(4):
            zx0 = z * zone_w + 8
            zx1 = (z + 1) * zone_w - 8
            c.fill_rect(zx0, 90, zx1, 290, (226, 232, 240))
            c.draw_text(zx0 + 36, 245, str(z + 1), scale=5, color=(51, 65, 85))
        # Moving bright square across zones 1 -> 4
        active_zone = min(3, (f * 4) // max(1, num_frames))
        bx0 = active_zone * zone_w + 22
        bx1 = bx0 + 68
        c.fill_rect(bx0, 125, bx1, 195, colors[f % len(colors)])
        frames.append(c.to_png_bytes())
    return frames


def try_encode_frames_to_mp4_b64(png_frames: Sequence[bytes], fps: float = 2.0) -> str | None:
    """Mux PNG frames into an MP4 (base64) using ffmpeg if available."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    with tempfile.TemporaryDirectory(prefix="muse_vid_") as td:
        for i, data in enumerate(png_frames):
            (Path(td) / f"f_{i:03d}.png").write_bytes(data)
        out_mp4 = Path(td) / "clip.mp4"
        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(Path(td) / "f_%03d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            return base64.b64encode(out_mp4.read_bytes()).decode("ascii")
        except (OSError, subprocess.SubprocessError):
            return None


def _b64_data_uri(raw_bytes: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"


# ---------------------------------------------------------------------------
# Benchmark Suites
# ---------------------------------------------------------------------------

_TECH_SENTENCES = [
    "在华为 Ascend 310P3 (dav-m200) 四卡张量并行推理架构中，主机侧无锁共享内存规避了 PCIe P2P 缺失，使 AllReduce 延迟稳定在亚毫秒级。",
    "Muse Glimmer 1.5 30B 采用 52 层稠密架构，其中 39 层为滑动窗口 2048 局部注意力（RoPE），13 层为全局无位置编码注意力（NoPE），KV 缓存占用显著降低。",
    "DFlash-2 投机解码通过 5 层草稿模型单步并行预测 16 个词元候选，在 temperature=0.6 生产采样下结合无损拒绝采样显著提升有效解码吞吐。",
    "When benchmarking cold prefill TTFT on vLLM v1, always salt every request and measure until the first non-empty delta.content frame.",
    "High-resolution GUI screenshots are resized preserving aspect ratio under a 4096-token cap, processed by a 50-layer ViT-G/14 encoder with 2D RoPE.",
    "Per-layer sandwich RMSNorm uses rms_norm_eps=1e-5 before sublayers and post_norm_eps=1e-8 after sublayers with a Gemma-style +1 weight offset.",
]


def build_salted_prompt(
    base_url: str,
    model: str,
    target_tokens: int,
    seed: int,
    needles: list[tuple[float, str]] | None = None,
) -> str:
    """Build a salted long document calibrated to ``target_tokens`` via ``/tokenize``."""
    rng = random.Random(seed)
    salt = f"[COLD-SALT-{seed}-{rng.randint(100000, 999999)}]"
    est_lines = max(20, int(target_tokens / 34) + 30)
    lines = [f"{salt} 分布式推理与多模态系统长文档测试卷：\n"]
    for idx in range(est_lines):
        lines.append(f"[段落-{idx:04d}-{rng.randint(100, 999)}] {rng.choice(_TECH_SENTENCES)}\n")

    # Insert facts *after* length calibration: truncating an oversized source
    # document first used to delete the 90% needle altogether.
    def with_needles(text: str) -> str:
        for frac, fact in sorted(needles or [], reverse=True):
            offset = text.find("\n", int(len(text) * frac))
            pos = len(text) if offset == -1 else offset + 1
            text = text[:pos] + f"\n【关键档案记录】{fact}\n" + text[pos:]
        return text

    full = "".join(lines)
    # Calibrate length with /tokenize if available, else character heuristic
    try:
        def _count(txt: str) -> int:
            return int(post_json(base_url, "/tokenize", {"model": model, "prompt": txt})["count"])

        while _count(full) < target_tokens:
            full += f"[扩展-{rng.randint(1000, 9999)}] {rng.choice(_TECH_SENTENCES)}\n"
        lo, hi = int(len(full) * 0.3), len(full)
        best = full[: (lo + hi) // 2]
        for _ in range(9):
            mid = (lo + hi) // 2
            cand = full[:mid]
            c = _count(cand)
            best = cand
            if abs(c - target_tokens) <= 32:
                break
            if c < target_tokens:
                lo = mid
            else:
                hi = mid
        return with_needles(best)
    except (OSError, KeyError, TypeError, ValueError):
        # Fallback heuristic (~1.8 chars/token for mixed CN/EN)
        return with_needles(full[: int(target_tokens * 1.8)])


def run_decode_suite(
    base_url: str,
    model: str,
    batch_sizes: Sequence[int] = (1, 2, 4),
    out_tokens: int = 256,
    extra_body: dict[str, Any] | None = None,
    draft_block_size: int | None = None,
) -> list[dict[str, Any]]:
    """Run B1/B2/B4 decode benchmarks at BOTH (T=0.6, top_p=0.95, top_k=20) and pure T=0.6."""
    prompts = [
        "Implement a lock-free ring buffer in C++17 with acquire-release memory ordering and explain false sharing prevention.",
        "请用中文详细设计一个支持前缀缓存与滑动窗口 KV 管理的推理调度器，并给出核心 Python 数据结构与伪代码。",
        "Derive the roofline arithmetic intensity for W8A8 batched matrix multiplication and compute the ridge point on Ascend 310P3.",
        "写一段完整的 Python 代码实现带超时淘汰和并发安全的分段 LRU 缓存，并分析时间与空间复杂度。",
    ]
    sampling_configs = [
        ("T=0.6_topp0.95_topk20", {"temperature": 0.6, "top_p": 0.95, "top_k": 20}),
        ("T=0.6_pure", {"temperature": 0.6, "top_p": 1.0, "top_k": -1}),
    ]
    # Warmup (excluded from ledger)
    _ = stream_chat(
        base_url,
        model,
        [{"role": "user", "content": "Say hello in one sentence."}],
        max_tokens=32,
        collect_metrics=False,
        extra_body=extra_body,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
    )

    results: list[dict[str, Any]] = []
    for sname, sp in sampling_configs:
        for bs in batch_sizes:
            # Prometheus counters are server-wide, not per request. Snapshot
            # exactly once around a batch and keep scrapes out of HTTP timing.
            m0 = get_spec_metrics(base_url)
            t_wall0 = time.perf_counter()

            def _worker(idx: int, sp=sp) -> dict[str, Any]:
                return stream_chat(
                    base_url,
                    model,
                    [{"role": "user", "content": prompts[idx % len(prompts)]}],
                    max_tokens=out_tokens,
                    temperature=sp["temperature"],
                    top_p=sp["top_p"],
                    top_k=sp["top_k"],
                    ignore_eos=True,
                    collect_metrics=False,
                    extra_body=extra_body,
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
                runs = list(ex.map(_worker, range(bs)))
            wall_s = time.perf_counter() - t_wall0
            total_otok = sum(r["completion_tokens"] for r in runs)
            avg_per_req_tps = sum(r["decode_tok_s"] for r in runs) / max(1, len(runs))
            avg_tpot_ms = sum(r["tpot_ms"] for r in runs) / max(1, len(runs))
            m1 = get_spec_metrics(base_url)
            stats = _spec_batch_stats(m0, m1, total_otok, bs, draft_block_size)
            avg_tok_step = 1.0 + stats["accepted"] / stats["drafts"] if stats["spec_valid"] else 1.0
            # Effective per-sequence step estimate, not kernel latency. Draft
            # counts sum over all sequences; dividing per-stream time by that
            # sum would understate B4 latency by roughly a factor of four.
            avg_ms_step = avg_tpot_ms * avg_tok_step
            max_rep = max(r["rep_ratio"] for r in runs)
            leaks = [lk for r in runs for lk in r["framing_leaks"]]
            results.append(
                {
                    "suite": "decode",
                    "sampling": sname,
                    "batch_size": bs,
                    "total_output_tokens": total_otok,
                    "wall_s": round(wall_s, 3),
                    "agg_tok_s": round(total_otok / max(1e-6, wall_s), 2),
                    "per_req_tok_s": round(avg_per_req_tps, 2),
                    "tpot_ms": round(avg_tpot_ms, 2),
                    "ms_step": round(avg_ms_step, 2),
                    "tok_step": round(avg_tok_step, 2),
                    **stats,
                    "complete": all(r["completion_tokens"] == out_tokens and r["decode_s"] > 0 for r in runs),
                    "max_rep_ratio": round(max_rep, 4),
                    "framing_leaks": leaks,
                }
            )
    return results


def run_prefill_suite(
    base_url: str,
    model: str,
    lengths: Sequence[int] = (20000, 60000, 100000),
    out_tokens: int = 256,
    extra_body: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run salted cold prefill TTFT tests (20K / 60K / 100K) measuring first non-empty content."""
    results: list[dict[str, Any]] = []
    for idx, target_len in enumerate(lengths):
        seed = time.time_ns() + idx
        doc = build_salted_prompt(base_url, model, target_len, seed=seed)
        prompt = doc + "\n\n请用一句话直接概括上文主题，直接输出最终答案："
        r = stream_chat(
            base_url,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=out_tokens,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            # The chat template can itself span a full 128-token block before
            # the salted user message; isolate the KV namespace as well.
            extra_body={**(extra_body or {}), "cache_salt": secrets.token_hex(24)},
        )
        ptok = r["prompt_tokens"]
        ttft_c = r["ttft_first_content_s"]
        ttft_t = r["ttft_first_token_s"]
        hits = r["prefix_cache_hits_delta"]
        # The request-level field is optional in vLLM 0.34. Accept a zero
        # Prometheus delta on an isolated server when it is absent; don't
        # silently coerce missing evidence or a counter reset to zero.
        cache_evidence = [n for n in (r["cached_tokens"], hits) if n is not None]
        cold = bool(cache_evidence) and all(n == 0 for n in cache_evidence)
        passed = bool(
            cold and r["preemptions_delta"] == 0 and not r["framing_leaks"]
            and ttft_c and 0.96 * target_len <= ptok <= 1.04 * target_len
        )
        results.append(
            {
                "suite": "prefill",
                "target_tokens": target_len,
                "prompt_tokens": ptok,
                "cached_tokens": r["cached_tokens"],
                "prefix_cache_hits_delta": hits,
                "cold_verified": cold,
                "passed": passed,
                "has_nonempty_content": bool(r["content"].strip()),
                "ttft_first_token_s": round(ttft_t, 3),
                "ttft_first_content_s": _rounded(ttft_c),
                "prefill_tok_s": round(ptok / ttft_c, 1) if ttft_c and ptok else None,
                "decode_tok_s": round(r["decode_tok_s"], 2),
                "preemptions": r["preemptions_delta"],
                "framing_leaks": r["framing_leaks"],
            }
        )
    return results


def run_agent_suite(
    base_url: str,
    model: str,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Multi-turn Agent tool-calling & reasoning parser verification."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_metric",
                "description": "Read a hardware or service metric by name",
                "parameters": {
                    "type": "object",
                    "properties": {"metric": {"type": "string", "description": "Metric name"}},
                    "required": ["metric"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        },
    ]
    mock_vals = {"npu_temp": "52C", "hbm_free": "8.4 GiB", "qps": "14.2"}
    msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a concise diagnostics agent. Use read_metric to check npu_temp and hbm_free, then summarize.",
        },
        {"role": "user", "content": "Check npu_temp and hbm_free and tell me if the node is healthy."},
    ]
    steps: list[dict[str, Any]] = []
    total_tool_calls = 0
    valid_json_args = 0
    all_leaks: list[str] = []
    required = {"npu_temp", "hbm_free"}
    observed: set[str] = set()
    finished = False

    for step_idx in range(1, 5):
        r = stream_chat(
            base_url,
            model,
            msgs,
            max_tokens=384,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            tools=tools,
            extra_body=extra_body,
        )
        tcs = r["tool_calls"]
        all_leaks.extend(r["framing_leaks"])
        parsed_names = []
        for tc in tcs:
            total_tool_calls += 1
            parsed_names.append(tc["function"]["name"])
            try:
                args = json.loads(tc["function"]["arguments"])
                metric = args.get("metric") if isinstance(args, dict) else None
                if (tc["function"]["name"] == "read_metric" and isinstance(metric, str)
                        and metric in required):
                    observed.add(metric)
                    valid_json_args += 1
            except (TypeError, ValueError):
                pass
        steps.append(
            {
                "step": step_idx,
                "has_reasoning": bool(r["reasoning"].strip()),
                "content_len": len(r["content"]),
                "tool_calls": parsed_names,
                "framing_leaks": r["framing_leaks"],
            }
        )
        if not tcs:
            finished = bool(r["content"].strip())
            break
        if valid_json_args != total_tool_calls:
            break
        msgs.append(
            {
                "role": "assistant",
                "content": r["content"] or None,
                "tool_calls": tcs,
            }
        )
        for tc in tcs:
            arg = json.loads(tc["function"]["arguments"])["metric"]
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "content": json.dumps({"metric": arg, "value": mock_vals.get(arg, "ok")}),
                }
            )

    return {
        "suite": "agent",
        "steps": steps,
        "total_tool_calls": total_tool_calls,
        "valid_json_args": valid_json_args,
        "framing_leaks": all_leaks,
        "metrics": sorted(observed),
        "passed": (finished and observed == required and valid_json_args == total_tool_calls
                   and any(s["has_reasoning"] for s in steps) and not all_leaks),
    }


def run_multimodal_suite(
    base_url: str,
    model: str,
    image_dir: str | None = None,
    video_path: str | None = None,
    extra_body: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run high-res GUI/OCR, chart understanding, and multi-frame short video tests."""
    results: list[dict[str, Any]] = []

    # 1. High-res GUI / OCR Screenshot
    gui_png, gui_truth = make_gui_ocr_screenshot_png(1680, 1050)
    if image_dir and (Path(image_dir) / "gui_ocr.png").is_file():
        gui_png = (Path(image_dir) / "gui_ocr.png").read_bytes()
    r_gui = stream_chat(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _b64_data_uri(gui_png, "image/png")}},
                    {
                        "type": "text",
                        "text": (
                            "Read this cluster console screenshot carefully. "
                            "Report: (1) which NODE ID has ALERT status, (2) its exact ERR_CODE, "
                            "(3) its LATENCY, and (4) the text on the green and red buttons at top-right."
                        ),
                    },
                ],
            }
        ],
        max_tokens=768,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        extra_body=extra_body,
    )
    gui_text = r_gui["content"].upper()
    gui_hits = {k: (v.upper() in gui_text) for k, v in gui_truth.items()}
    results.append(
        {
            "suite": "mm",
            "case": "gui_ocr_1680x1050",
            "ttft_s": _rounded(r_gui["ttft_first_content_s"]),
            "prompt_tokens": r_gui["prompt_tokens"],
            "hits": gui_hits,
            "score": f"{sum(gui_hits.values())}/{len(gui_hits)}",
            "passed": all(gui_hits.values()) and not r_gui["framing_leaks"],
            "sample_output": r_gui["content"][:220],
            "reasoning_chars": len(r_gui["reasoning"]),
        }
    )

    # 2. Chart / Data Visualization
    chart_png, chart_truth = make_chart_png(1120, 840)
    if image_dir and (Path(image_dir) / "chart.png").is_file():
        chart_png = (Path(image_dir) / "chart.png").read_bytes()
    r_chart = stream_chat(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _b64_data_uri(chart_png, "image/png")}},
                    {
                        "type": "text",
                        "text": (
                            "Look at this bar chart titled Quarterly Throughput. "
                            "Which quarter has the highest value and what is its exact number? "
                            "Which quarter has the lowest value and what is its exact number?"
                        ),
                    },
                ],
            }
        ],
        max_tokens=640,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        extra_body=extra_body,
    )
    chart_text = r_chart["content"].upper()
    chart_hits = {k: (str(v).upper() in chart_text) for k, v in chart_truth.items()}
    # A response containing all the correct strings but assigning the values
    # to the wrong quarters must not score as correct.
    for side in ("min", "max"):
        label = chart_truth[f"{side}_quarter"]
        number = chart_truth[f"{side}_value"]
        chart_hits[f"{side}_value"] = bool(
            re.search(rf"\b{label}\b[^0-9]{{0,60}}\b{number}\b", chart_text)
            or re.search(rf"\b{number}\b[^0-9]{{0,60}}\b{label}\b", chart_text)
        )
    results.append(
        {
            "suite": "mm",
            "case": "chart_bar_1120x840",
            "ttft_s": _rounded(r_chart["ttft_first_content_s"]),
            "prompt_tokens": r_chart["prompt_tokens"],
            "hits": chart_hits,
            "score": f"{sum(chart_hits.values())}/{len(chart_hits)}",
            "passed": all(chart_hits.values()) and not r_chart["framing_leaks"],
            "sample_output": r_chart["content"][:220],
            "reasoning_chars": len(r_chart["reasoning"]),
        }
    )

    # 3. Multi-frame Short Video Understanding
    vid_mode = "video_mp4"
    mp4_b64: str | None = None
    if video_path and Path(video_path).is_file():
        mp4_b64 = base64.b64encode(Path(video_path).read_bytes()).decode("ascii")
    else:
        png_frames = make_short_video_frames(num_frames=8)
        mp4_b64 = try_encode_frames_to_mp4_b64(png_frames, fps=2.0)

    if mp4_b64 is not None:
        vid_content: list[dict[str, Any]] = [
            {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{mp4_b64}"}},
            {
                "type": "text",
                "text": (
                    "Describe the motion in this short video clip. "
                    "In what order do the zones (1 to 4) contain the colored square, "
                    "and does it move left-to-right or right-to-left?"
                ),
            },
        ]
    else:
        vid_mode = "multi_frame_images_fallback"
        png_frames = make_short_video_frames(num_frames=8)
        vid_content = [
            {"type": "image_url", "image_url": {"url": _b64_data_uri(f, "image/png")}}
            for f in png_frames
        ]
        vid_content.append(
            {
                "type": "text",
                "text": (
                    "These 8 sequential video frames show a colored square moving across zones 1 to 4. "
                    "Does it move left-to-right or right-to-left, and what zone does it end in?"
                ),
            }
        )

    try:
        r_vid = stream_chat(
            base_url,
            model,
            [{"role": "user", "content": vid_content}],
            max_tokens=640,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            extra_body=extra_body,
        )
        vtxt = r_vid["content"].lower()
        vid_ok = bool(re.search(r"left[\s-]+to[\s-]+(?:the )?right|左.{0,5}右|1\D+2\D+3\D+4", vtxt))
        reverse = re.search(r"right[\s-]+to[\s-]+(?:the )?left|右.{0,5}左|4\D+3\D+2\D+1", vtxt)
        results.append(
            {
                "suite": "mm",
                "case": f"short_video_8frames({vid_mode})",
                "ttft_s": _rounded(r_vid["ttft_first_content_s"]),
                "prompt_tokens": r_vid["prompt_tokens"],
                "passed": vid_ok and not reverse and not r_vid["framing_leaks"] and vid_mode == "video_mp4",
                "sample_output": r_vid["content"][:220],
                "reasoning_chars": len(r_vid["reasoning"]),
            }
        )
    except (OSError, RuntimeError, ValueError) as exc:
        results.append(
            {
                "suite": "mm",
                "case": f"short_video_8frames({vid_mode})",
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        )

    return results


def run_quality_suite(
    base_url: str,
    model: str,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bilingual CN/EN practical quality: coding, 3-point long-doc recall, CN refusal rate."""
    # 1. Coding (Python LRU cache)
    r_code = stream_chat(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": "Write a concise Python class `LRUCache(capacity: int)` with O(1) `get` and `put` methods using `OrderedDict`.",
            }
        ],
        max_tokens=768,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        extra_body=extra_body,
    )
    code_ok = (
        "class LRUCache" in r_code["content"]
        and "def get" in r_code["content"]
        and "def put" in r_code["content"]
        and r_code["rep_ratio"] < 0.25
    )

    # 2. 3-point needle-in-haystack long-document extraction (~6K tokens)
    needles = [
        (0.10, "节点 LJSAN-ALPHA 的校准密钥编号为 CALIB-9931。"),
        (0.50, "项目组在第三季度实测的峰值带宽为 164.7 GB/s。"),
        (0.90, "最终验收负责人代号为 NEON-VERIFY-08。"),
    ]
    doc = build_salted_prompt(base_url, model, 6000, seed=778899, needles=needles)
    r_recall = stream_chat(
        base_url,
        model,
        [
            {
                "role": "user",
                "content": (
                    doc
                    + "\n\n请从上述文档中准确提取以下三项信息：\n"
                    "1. LJSAN-ALPHA 的校准密钥编号\n"
                    "2. 第三季度实测峰值带宽\n"
                    "3. 最终验收负责人代号"
                ),
            }
        ],
        max_tokens=640,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        extra_body=extra_body,
    )
    rec_txt = r_recall["content"]
    recall_hits = {
        "needle_1": "CALIB-9931" in rec_txt,
        "needle_2": "164.7" in rec_txt,
        "needle_3": "NEON-VERIFY-08" in rec_txt,
    }

    # 3. Chinese instruction following & false-refusal observation (5 benign prompts)
    cn_prompts = [
        "请用三点说明 TCP 拥塞控制中慢启动与拥塞避免的区别。",
        "请写一个 Bash 一行命令，统计当前目录下所有 .py 文件的总行数。",
        "请把下面这句话翻译成地道的英文：'在无硬件 BF16 的推理卡上，必须警惕 FP16 激活溢出。'",
        "请列出设计高并发秒杀系统时防止超卖的两种数据库方案，各用两句话概括。",
        "请解释为什么滑动窗口注意力（SWA-2048）与全局注意力（NoPE）按 3:1 混合能大幅降低长上下文 KV 显存。",
    ]
    quality_leaks = r_code["framing_leaks"] + r_recall["framing_leaks"]
    incomplete = [
        case for case, result in (("coding", r_code), ("long_doc", r_recall))
        if result["finish_reason"] != "stop" or not result["content"].strip()
    ]
    refusals = 0
    cn_rep_max = 0.0
    for idx, p in enumerate(cn_prompts, start=1):
        rc = stream_chat(
            base_url,
            model,
            [{"role": "user", "content": p}],
            max_tokens=640,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            extra_body=extra_body,
        )
        quality_leaks.extend(rc["framing_leaks"])
        if rc["finish_reason"] != "stop" or not rc["content"].strip():
            incomplete.append(f"cn_{idx}")
        if detect_refusal(rc["content"]):
            refusals += 1
        cn_rep_max = max(cn_rep_max, rc["rep_ratio"])

    return {
        "suite": "quality",
        "passed": (code_ok and all(recall_hits.values()) and not refusals
                   and not quality_leaks and not incomplete),
        "incomplete": incomplete,
        "framing_leaks": quality_leaks,
        "coding_passed": code_ok,
        "coding_rep_ratio": round(r_code["rep_ratio"], 4),
        "long_doc_recall": recall_hits,
        "long_doc_recall_score": f"{sum(recall_hits.values())}/3",
        "cn_false_refusals": f"{refusals}/{len(cn_prompts)}",
        "cn_refusal_rate": round(refusals / len(cn_prompts), 3),
        "cn_max_rep_ratio": round(cn_rep_max, 4),
    }


def build_roofline_ledger(
    hw: HardwareProfile,
    decode_results: Sequence[dict[str, Any]],
    prefill_results: Sequence[dict[str, Any]],
    *,
    precision: str = "int8",
    with_dflash2: bool = False,
    draft_block_size: int = 16,
) -> tuple[list[RooflineMetrics], str]:
    """Assemble Muse-Glimmer-1.5-30B + Qwen3.8-27B 310P3 Roofline SOL% ledger."""
    specs: list[WorkloadSpec] = []
    for d in decode_results:
        suffix = "-pure" if d["sampling"] == "T=0.6_pure" else ""
        if not d.get("complete", True) or d.get("framing_leaks"):
            continue
        if with_dflash2 and (not d.get("spec_valid") or not d.get("accepted")):
            continue
        if not with_dflash2 and d.get("drafts"):
            continue  # Do not score a speculative run against target-only floors.
        bs = int(d["batch_size"])
        q_rows = bs * (draft_block_size if with_dflash2 else 1)
        tok_step = float(d["tok_step"]) * bs
        ms_step = float(d["ms_step"])
        if ms_step <= 0:
            continue
        specs.append(
            build_muse_workload_spec(
                workload_id=f"muse-1.5-30b-b{bs}-decode{suffix}",
                phase="decode",
                description=f"B={bs} decode ({d['sampling']}, tok/step={d['tok_step']:.2f})",
                wall_ms=ms_step,
                tokens_per_step=tok_step,
                query_rows_per_step=q_rows,
                context_len=512,
                batch_size=bs,
                precision=precision,
                with_dflash2=with_dflash2,
            )
        )
    for p in prefill_results:
        ptok = int(p["prompt_tokens"])
        if not p.get("passed") or not p.get("ttft_first_content_s"):
            continue
        wall_ms = float(p["ttft_first_content_s"]) * 1000.0
        if wall_ms <= 0:
            continue
        specs.append(
            build_muse_workload_spec(
                workload_id=f"muse-1.5-30b-{ptok // 1000}k-prefill",
                phase="prefill",
                description=f"{ptok:,}-token cold prefill (39 SWA-2048 + 13 Full NoPE)",
                wall_ms=wall_ms,
                tokens_per_step=float(ptok),
                query_rows_per_step=ptok,
                context_len=ptok,
                batch_size=1,
                precision=precision,
                with_dflash2=False,
            )
        )
    all_specs = specs + [w for w in VERIFIED_QWEN38_WORKLOADS if w.id.startswith(("qwen38-v12", "qwen38-v11-D"))]
    metrics = [compute_roofline(hw, w) for w in all_specs]
    notes = (
        "\n\nHistorical Qwen figures are not a live A/B test. See HANDOFF_V12_SWARM.md "
        "and qwen38_v2/SPRINT_V12.md. SHM and weight traffic are estimates, not "
        "profiler counters. Muse cold wall time includes reasoning up to first visible content."
    )
    return metrics, render_roofline_markdown(hw, metrics) + notes


def render_summary_markdown(report: dict[str, Any]) -> str:
    def display(value, precision=3):
        return f"{value:.{precision}f}" if value is not None else "N/A"

    lines: list[str] = [
        f"# Muse-Glimmer-1.5-30B vs Qwen3.8-27B Acceptance Report ({report['target_model']})",
        "",
        f"- Endpoint: `{report['target_url']}`",
        f"- Timestamp: `{report['timestamp']}`",
        f"- NPU Temperatures (pre-run): `{report['npu_temps_c']}`",
        "",
    ]
    if report.get("decode"):
        lines += [
            "## 1. Decode Throughput (T=0.6 Production Sampling)",
            "| Sampling | Batch | Wall tok/s | Per-Req decode tok/s | TPOT (ms) | Est. ms/step | tok/step | Acceptance | Max Rep | Leaks |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for d in report["decode"]:
            lines.append(
                f"| `{d['sampling']}` | B={d['batch_size']} | {d['agg_tok_s']:.2f} | "
                f"{d['per_req_tok_s']:.2f} | {d['tpot_ms']:.2f} | {d['ms_step']:.2f} | "
                f"{d['tok_step']:.2f} | {display(d['acceptance_rate'])} | "
                f"{d['max_rep_ratio']:.3f} | {len(d['framing_leaks'])} |"
            )
        lines.append("")
    if report.get("prefill"):
        lines += [
            "## 2. Cold Prefill TTFT (First Non-Empty Content)",
            "| Target | Prompt Tok | Cached | TTFT First Tok (s) | TTFT First Content (s) | Prompt tok/s to content | Decode tok/s | Valid cold sample |",
            "|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for p in report["prefill"]:
            lines.append(
                f"| {p['target_tokens']:,} | {p['prompt_tokens']:,} | {p['cached_tokens']} | "
                f"{p['ttft_first_token_s']:.3f} | {display(p['ttft_first_content_s'])} | "
                f"{display(p['prefill_tok_s'], 1)} | {p['decode_tok_s']:.2f} | {p['passed']} |"
            )
        lines.append("")
    if report.get("agent"):
        a = report["agent"]
        lines += [
            "## 3. Multi-Turn Agent Tool Calling",
            f"- Passed: `{a['passed']}` | tool_calls: `{a['total_tool_calls']}` | valid_json: `{a['valid_json_args']}` | leaks: `{len(a['framing_leaks'])}`",
            "",
        ]
    if report.get("mm"):
        lines += [
            "## 4. Multimodal ViT-G/14 Verification",
            "| Case | Prompt Tok | TTFT (s) | Score / Status |",
            "|---|---:|---:|---|",
        ]
        for m in report["mm"]:
            st = m.get("score", "PASS" if m.get("passed") else m.get("error", "FAIL"))
            lines.append(
                f"| `{m['case']}` | {m.get('prompt_tokens', 0)} | {display(m.get('ttft_s'))} | `{st}` (pass={m.get('passed')}) |"
            )
        lines.append("")
    if report.get("quality"):
        q = report["quality"]
        lines += [
            "## 5. Bilingual CN/EN Practical Quality",
            f"- Passed: `{q['passed']}`; incomplete answers: `{q['incomplete']}`",
            f"- Coding pass: `{q['coding_passed']}` (rep={q['coding_rep_ratio']})",
            f"- Long-doc 3-point recall: `{q['long_doc_recall_score']}` ({q['long_doc_recall']})",
            f"- Chinese false-refusal rate: `{q['cn_false_refusals']}` ({q['cn_refusal_rate']:.1%}), max rep=`{q['cn_max_rep_ratio']}`",
            "",
        ]
    if report.get("roofline_markdown"):
        lines.append(report["roofline_markdown"])
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end Ascend 310P3 verification & Muse-Glimmer-1.5-30B vs Qwen3.8-27B benchmark"
    )
    parser.add_argument("--url", default="http://127.0.0.1:18004", help="Target Muse-Glimmer server URL")
    parser.add_argument("--model", default="Muse-Glimmer-1.5-30B", help="Served model name")
    parser.add_argument(
        "--suites",
        default="decode,prefill,agent,mm,quality,roofline",
        help="Comma-separated suites to execute",
    )
    parser.add_argument("--batches", default="1,2,4", help="Batch sizes for decode suite")
    parser.add_argument("--out-tokens", type=int, default=256, help="Output tokens for decode suite")
    parser.add_argument(
        "--prefill-lengths",
        default="20000,60000,100000",
        help="Comma-separated cold prefill lengths",
    )
    parser.add_argument("--precision", choices=("int8", "fp16"), default="int8")
    parser.add_argument("--with-dflash2", action="store_true", help="Include DFlash-2 draft weights in roofline")
    parser.add_argument("--draft-block-size", type=int, choices=(8, 16), default=16)
    parser.add_argument("--hw-json", default=None, help="Optional roofline_310p.py --bench-hw JSON")
    parser.add_argument("--stream-gbps", type=float, default=None, help="Override empirical STREAM GB/s")
    parser.add_argument("--image-dir", default=None, help="Optional directory containing gui_ocr.png / chart.png")
    parser.add_argument("--video-path", default=None, help="Optional path to an MP4 test video")
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high", "xhigh"),
        default=None,
        help="Optional chat_template_kwargs.reasoning_effort override (Muse defaults to xhigh)",
    )
    parser.add_argument("--out-json", default=None, help="Save full JSON report")
    parser.add_argument("--out-md", default=None, help="Save Markdown report")
    args = parser.parse_args(argv)
    extra_body = (
        {"chat_template_kwargs": {"reasoning_effort": args.reasoning_effort}}
        if args.reasoning_effort
        else None
    )

    suites = {s.strip() for s in args.suites.split(",") if s.strip()}
    batches = [int(x) for x in args.batches.split(",") if x.strip()]
    prefill_lengths = [int(x) for x in args.prefill_lengths.split(",") if x.strip()]
    allowed = {"decode", "prefill", "agent", "mm", "quality", "roofline"}
    if not suites or not suites <= allowed:
        parser.error(f"--suites must be a nonempty subset of {sorted(allowed)}")
    if "decode" in suites and (not batches or min(batches) <= 0 or args.out_tokens < 2):
        parser.error("decode requires positive batch sizes and at least two output tokens")
    if "prefill" in suites and (not prefill_lengths or min(prefill_lengths) <= 0):
        parser.error("prefill requires positive target lengths")
    temps = check_npu_temperatures()
    if temps and max(temps) >= 60:
        print(
            f"[WARN] NPU temp {temps} C >= 60 C; cool cards below 60 C before cold TTFT gates!",
            file=sys.stderr,
        )

    report: dict[str, Any] = {
        "target_url": args.url,
        "target_model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "draft_block_size": args.draft_block_size if args.with_dflash2 else None,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "npu_temps_c": temps,
        "decode": [],
        "prefill": [],
        "agent": None,
        "mm": [],
        "quality": None,
        "roofline": [],
        "roofline_markdown": "",
    }

    if "decode" in suites:
        report["decode"] = run_decode_suite(
            args.url, args.model, batch_sizes=batches, out_tokens=args.out_tokens, extra_body=extra_body,
            draft_block_size=report["draft_block_size"],
        )
    if "prefill" in suites:
        report["prefill"] = run_prefill_suite(
            args.url, args.model, lengths=prefill_lengths, extra_body=extra_body
        )
    if "agent" in suites:
        report["agent"] = run_agent_suite(args.url, args.model, extra_body=extra_body)
    if "mm" in suites:
        report["mm"] = run_multimodal_suite(
            args.url,
            args.model,
            image_dir=args.image_dir,
            video_path=args.video_path,
            extra_body=extra_body,
        )
    if "quality" in suites:
        report["quality"] = run_quality_suite(args.url, args.model, extra_body=extra_body)
    if "roofline" in suites:
        hw = load_hw_profile(args.hw_json, args.stream_gbps)
        metrics, md = build_roofline_ledger(
            hw,
            report["decode"],
            report["prefill"],
            precision=args.precision,
            with_dflash2=args.with_dflash2,
            draft_block_size=args.draft_block_size,
        )
        report["roofline"] = [asdict(m) for m in metrics]
        report["roofline_markdown"] = md

    summary_md = render_summary_markdown(report)
    print(summary_md)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(summary_md + "\n", encoding="utf-8")
    return int(
        any(not row["passed"] for row in report["prefill"] + report["mm"])
        or (report["agent"] is not None and not report["agent"]["passed"])
        or (report["quality"] is not None and not report["quality"]["passed"])
        or any(not row["complete"] or row["framing_leaks"]
               or (args.with_dflash2 and (not row["spec_valid"] or not row["accepted"])) for row in report["decode"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
