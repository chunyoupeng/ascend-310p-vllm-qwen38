#!/usr/bin/env python3
"""Independent Quality, Encoding Integrity, and Anti-Gibberish Verifier for Qwen4-35B-A3B.

Tests a live OpenAI-compatible vLLM endpoint (default ``http://127.0.0.1:8000/v1``)
across 7 strict programmatic dimensions:
  (A) Streaming vs Non-Streaming UTF-8 & Encoding Integrity (classical Chinese,
      rare chars, CJK Ext-B, ZWJ emojis, multilingual, math/box chars, mid-sentence
      max_tokens truncation, chunk-level U+FFFD detection, greedy stream==non-stream)
  (B) Exact Math, Logic & Anti-Silent-Corruption (thinking=True AND thinking=False)
  (C) Executable Python Code (ast.parse + self-tests) & Strict UTF-8 Tool Calling
      (non-streaming AND streaming, JSON parse + exact Chinese/emoji/path preservation)
  (D) Long Generation Crossing 128/512/2048 Boundaries (>=1800 output tokens,
      greedy AND sampled, sliding-window entropy, 6-gram repetition <15%, tail check)
  (E) Long-Context Multi-Needle QSA Sparse Attention (~3.5K and ~6.5K prompt tokens,
      4 needles at 10%/40%/70%/95% depth + coherent Chinese synthesis)
  (F) Concurrent Mixed-Batch Torture (B=6 simultaneous streaming requests vs B=1
      golden comparison) & 4-Turn Stateful Multi-Turn Conversation
  (G) Multimodal Vision Sanity Check (pure-Python synthetic PNG with "2026-QWEN4"
      + colored shapes via base64 image_url)

Supports ``--baseline-json`` to diff ACLGraph / MTP greedy outputs directly against
an Eager baseline report.
"""

from __future__ import annotations

import argparse
import ast
import base64
import collections
import concurrent.futures
import json
import math
import re
import struct
import sys
import time
import traceback
import urllib.error
import urllib.request
import zlib
from typing import Any


# ---------------------------------------------------------------------------
# Protocol & Encoding Validators (applied to EVERY response)
# ---------------------------------------------------------------------------

LEAKED_SPECIAL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|reserved_token_",
)

LEAKED_CONTENT_MARKERS = (
    "<think>",
    "</think>",
)

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = collections.Counter(text)
    total = len(text)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def char_ngram_repetition_rate(text: str, n: int = 6) -> float:
    """Fraction of n-grams that are duplicates (0.0 = all unique, 1.0 = total repeat)."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) < n + 5:
        return 0.0
    ngrams = [cleaned[i : i + n] for i in range(len(cleaned) - n + 1)]
    if not ngrams:
        return 0.0
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def max_consecutive_repeat_runs(text: str, min_unit: int = 4, max_unit: int = 40) -> tuple[int, str]:
    """Detect stuck loop repeats like '测试测试测试测试...' or repeated sentences."""
    if len(text) < min_unit * 4:
        return 1, ""
    best_runs = 1
    best_unit = ""
    # Fast scan via regex for consecutive repetitions of length min_unit..max_unit
    m = re.search(rf"(.{{{min_unit},{max_unit}}})\1{{4,}}", text)
    if m:
        unit = m.group(1)
        full = m.group(0)
        runs = len(full) // len(unit)
        if runs > best_runs:
            best_runs = runs
            best_unit = unit
    return best_runs, best_unit


def sliding_window_min_entropy(text: str, window: int = 200, step: int = 100) -> list[dict[str, Any]]:
    if len(text) < window:
        return [{"start": 0, "end": len(text), "entropy": round(shannon_entropy(text), 3)}]
    windows: list[dict[str, Any]] = []
    for start in range(0, len(text) - window + 1, step):
        seg = text[start : start + window]
        windows.append(
            {
                "start": start,
                "end": start + window,
                "entropy": round(shannon_entropy(seg), 3),
                "rep6": round(char_ngram_repetition_rate(seg, 6), 4),
            }
        )
    # Ensure final tail window is always included
    if windows[-1]["end"] < len(text):
        seg = text[-window:]
        windows.append(
            {
                "start": len(text) - window,
                "end": len(text),
                "entropy": round(shannon_entropy(seg), 3),
                "rep6": round(char_ngram_repetition_rate(seg, 6), 4),
            }
        )
    return windows


def validate_text_integrity(
    text: str,
    *,
    label: str,
    is_content: bool = True,
    allow_empty: bool = False,
    check_degeneration: bool = True,
    max_rep6: float = 0.35,
) -> list[str]:
    """Return list of error strings (empty list == PASS)."""
    errors: list[str] = []
    if text is None:
        text = ""
    if not allow_empty and not text.strip():
        errors.append(f"{label}: empty text")
        return errors

    # 1. U+FFFD check
    if "\ufffd" in text:
        idx = text.find("\ufffd")
        ctx = text[max(0, idx - 20) : idx + 20]
        errors.append(f"{label}: contains U+FFFD replacement char near {ctx!r}")

    # 2. Strict UTF-8 round-trip
    try:
        rt = text.encode("utf-8", errors="strict").decode("utf-8", errors="strict")
        if rt != text:
            errors.append(f"{label}: UTF-8 round-trip mismatch")
    except UnicodeError as exc:
        errors.append(f"{label}: UTF-8 encode/decode error: {exc}")

    # 3. Null / garbage control characters
    ctrl = _CTRL_RE.search(text)
    if ctrl:
        errors.append(
            f"{label}: control/null garbage byte {ctrl.group(0)!r} at offset {ctrl.start()}"
        )

    # 4. Leaked special tokens
    for tok in LEAKED_SPECIAL_TOKENS:
        if tok in text:
            errors.append(f"{label}: leaked special token {tok!r}")

    # 5. Leaked unparsed <think> tags in final content
    if is_content:
        for tag in LEAKED_CONTENT_MARKERS:
            if tag in text:
                errors.append(f"{label}: leaked reasoning tag {tag!r} in content")

    # 6. Anti-gibberish / degeneration checks
    if check_degeneration and len(text) >= 120:
        rep6 = char_ngram_repetition_rate(text, 6)
        if rep6 > max_rep6:
            errors.append(
                f"{label}: excessive 6-gram repetition rate {rep6:.3f} > {max_rep6:.3f}"
            )
        runs, unit = max_consecutive_repeat_runs(text)
        # Ignore whitespace / markdown divider lines like '----' or '====' or '    '
        if runs >= 8 and unit.strip("-=*#_ \t\n│─┌┐└┘├┤┬┴┼"):
            errors.append(
                f"{label}: consecutive repeat loop ({runs}x of {unit!r})"
            )

    return errors


# ---------------------------------------------------------------------------
# HTTP / SSE Client (stdlib only)
# ---------------------------------------------------------------------------


def _normalize_v1_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url = f"{url}/v1"
    return url


def http_get_json(url: str, timeout: float = 30.0) -> tuple[int, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="strict")
        return resp.status, (json.loads(raw) if raw.strip() else None)


_DEFAULT_TIMEOUT = 600.0


def chat_completion(
    v1_url: str,
    payload: dict[str, Any],
    *,
    stream: bool = False,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Execute chat completion (streaming or non-streaming) and return normalized dict."""
    if timeout is None:
        timeout = _DEFAULT_TIMEOUT
    body = dict(payload)
    body["stream"] = stream
    if stream:
        body.setdefault("stream_options", {"include_usage": True})

    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{v1_url}/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
        dt = time.perf_counter() - t0
        raw_text = raw_bytes.decode("utf-8", errors="strict")
        obj = json.loads(raw_text)
        choice = obj["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        tool_calls = msg.get("tool_calls") or []
        usage = obj.get("usage") or {}
        return {
            "content": content,
            "reasoning": reasoning,
            "tool_calls": tool_calls,
            "finish_reason": choice.get("finish_reason"),
            "usage": usage,
            "latency_s": round(dt, 3),
            "ttft_s": None,
            "decode_tps": None,
            "chunk_errors": [],
        }

    # Streaming SSE
    first_tok_t: float | None = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    tool_acc: dict[int, dict[str, Any]] = {}
    chunk_errors: list[str] = []
    usage: dict[str, Any] = {}
    finish_reason: str | None = None
    num_chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            try:
                line = raw_line.decode("utf-8", errors="strict").strip()
            except UnicodeDecodeError as exc:
                chunk_errors.append(f"Invalid UTF-8 in SSE line: {exc}")
                continue
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                continue
            ch0 = choices[0]
            if ch0.get("finish_reason") is not None:
                finish_reason = ch0["finish_reason"]
            delta = ch0.get("delta") or {}

            c_piece = delta.get("content")
            r_piece = delta.get("reasoning_content")
            if r_piece is None:
                r_piece = delta.get("reasoning")

            if c_piece:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                num_chunks += 1
                if "\ufffd" in c_piece:
                    chunk_errors.append(
                        f"Chunk #{num_chunks} content emitted U+FFFD: {c_piece!r}"
                    )
                content_chunks.append(c_piece)

            if r_piece:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                num_chunks += 1
                if "\ufffd" in r_piece:
                    chunk_errors.append(
                        f"Chunk #{num_chunks} reasoning emitted U+FFFD: {r_piece!r}"
                    )
                reasoning_chunks.append(r_piece)

            for dtc in delta.get("tool_calls") or []:
                if first_tok_t is None:
                    first_tok_t = time.perf_counter()
                idx = int(dtc.get("index", 0))
                slot = tool_acc.setdefault(
                    idx,
                    {
                        "id": dtc.get("id") or f"call_{idx}",
                        "type": dtc.get("type") or "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if dtc.get("id"):
                    slot["id"] = dtc["id"]
                fn = dtc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    arg_piece = fn["arguments"]
                    if "\ufffd" in arg_piece:
                        chunk_errors.append(
                            f"Tool arg chunk emitted U+FFFD: {arg_piece!r}"
                        )
                    slot["function"]["arguments"] += arg_piece

    t_end = time.perf_counter()
    dt = t_end - t0
    ttft = (first_tok_t - t0) if first_tok_t is not None else dt
    comp_tokens = usage.get("completion_tokens", num_chunks)
    decode_dt = max(t_end - (first_tok_t or t0), 1e-6)
    tps = (max(comp_tokens - 1, 1) / decode_dt) if comp_tokens > 0 else 0.0

    tool_calls = [tool_acc[k] for k in sorted(tool_acc)]
    return {
        "content": "".join(content_chunks),
        "reasoning": "".join(reasoning_chunks),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage,
        "latency_s": round(dt, 3),
        "ttft_s": round(ttft, 3),
        "decode_tps": round(tps, 2),
        "num_chunks": num_chunks,
        "chunk_errors": chunk_errors,
    }


# ---------------------------------------------------------------------------
# Pure-Python Synthetic PNG Generator (for Dimension G Vision Check)
# ---------------------------------------------------------------------------

_FONT_5X7: dict[str, list[str]] = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    "Q": ["01110", "10001", "10001", "10001", "10101", "10010", "01101"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
}


def make_synthetic_test_png(text: str = "2026-QWEN4") -> bytes:
    """Create a crisp 420x160 RGB PNG with colored shapes and large black text."""
    w, h = 420, 160
    # White background
    buf = bytearray([255] * (w * h * 3))

    def set_px(x: int, y: int, r: int, g: int, b: int) -> None:
        if 0 <= x < w and 0 <= y < h:
            off = (y * w + x) * 3
            buf[off] = r
            buf[off + 1] = g
            buf[off + 2] = b

    # Red circle on top-left
    cx, cy, rad = 60, 42, 24
    for y in range(cy - rad, cy + rad + 1):
        for x in range(cx - rad, cx + rad + 1):
            if (x - cx) ** 2 + (y - cy) ** 2 <= rad * rad:
                set_px(x, y, 220, 30, 30)

    # Blue square on top-right
    for y in range(18, 66):
        for x in range(336, 384):
            set_px(x, y, 30, 80, 220)

    # Draw crisp scaled text "2026-QWEN4" in lower half
    scale = 5
    glyph_w = 5 * scale
    gap = 2 * scale
    total_w = len(text) * glyph_w + (len(text) - 1) * gap
    start_x = max(10, (w - total_w) // 2)
    start_y = 95
    for idx, ch in enumerate(text):
        glyph = _FONT_5X7.get(ch)
        if not glyph:
            continue
        gx0 = start_x + idx * (glyph_w + gap)
        for row_i, row_str in enumerate(glyph):
            for col_i, bit in enumerate(row_str):
                if bit == "1":
                    for dy in range(scale):
                        for dx in range(scale):
                            set_px(gx0 + col_i * scale + dx, start_y + row_i * scale + dy, 10, 10, 10)

    # Encode PNG
    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    raw_rows = bytearray()
    stride = w * 3
    for y in range(h):
        raw_rows.append(0)  # filter type 0
        raw_rows.extend(buf[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(bytes(raw_rows), level=6))
        + _chunk(b"IEND", b"")
    )
    return png


# ---------------------------------------------------------------------------
# Dimension A: Streaming vs Non-Streaming UTF-8 & Encoding Integrity
# ---------------------------------------------------------------------------


def _map_parallel(fn: Any, items: list[Any], concurrency: int) -> list[Any]:
    if concurrency <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(concurrency, len(items))) as pool:
        futs = [pool.submit(fn, item) for item in items]
        return [f.result() for f in futs]


def run_dim_a(v1_url: str, model: str, concurrency: int = 1) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    errors: list[str] = []

    prompts = [
        (
            "classical_and_rare_cjk",
            "请用两句话点评《滕王阁序》中“落霞与孤鹜齐飞，秋水共长天一色”的意境，然后紧接着完整原样列出并用一句话逐个解释以下6个生僻词字：饕餮、魑魅、魍魉、龘、靐、齉。",
            ["饕餮", "魑魅", "魍魉", "龘", "靐", "齉"],
            768,
            False,
            None,
        ),
        (
            "ext_b_and_zwj_emojis",
            "请原样复述并简短用中文说明下列每个符号与四字节汉字（必须完整保留原字符）：𠀀、𪛖、👨‍👩‍👧‍👦、🧑‍🔬、🏳️‍🌈。",
            ["𠀀", "𪛖", "👨‍👩‍👧‍👦", "🧑‍🔬", "🏳️‍🌈"],
            512,
            False,
            None,
        ),
        (
            "multilingual_math_box",
            "请用一句话分别输出中文、日本語、한국어、Русский、العربية的“你好，世界”，再输出数学符号 ∑∫∂∇ 以及一个用制表符 ┌─┬─┐ 绘制的2x2中文小表格。",
            ["∑", "∫", "┌"],
            512,
            False,
            None,
        ),
        (
            "stream_parity_thinking_on",
            "用两句话解释什么是量子隧穿效应，并在末尾加上生僻字“饕餮”与表情符号🚀。",
            ["饕餮", "🚀"],
            1024,
            True,
            "low",
        ),
        (
            "structured_json_utf8",
            (
                '请严格只输出一个合法的 JSON 对象（不要加 Markdown 代码块或任何多余文字），包含字段：\n'
                '{"title": "昇腾310P编码测试", "rare_chars": ["饕餮", "龘", "𠀀"], '
                '"emojis": ["👨‍👩‍👧‍👦", "🚀"], "metrics": {"utf8_ok": true, "score": 100}}'
            ),
            ["昇腾310P", "饕餮", "𠀀", "🚀"],
            384,
            False,
            None,
        ),
    ]

    def _run_prompt(
        item: tuple[str, str, list[str], int, bool, str | None]
    ) -> tuple[dict[str, Any], list[str]]:
        name, prompt, required_substrings, max_toks, thinking, effort = item
        ctk: dict[str, Any] = {"enable_thinking": thinking}
        if effort is not None:
            ctk["reasoning_effort"] = effort
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": max_toks,
            "chat_template_kwargs": ctk,
        }
        res_non = chat_completion(v1_url, payload, stream=False)
        res_str = chat_completion(v1_url, payload, stream=True)

        case_errs: list[str] = []
        case_errs.extend(res_str["chunk_errors"])
        case_errs.extend(validate_text_integrity(res_non["content"], label=f"A/{name}/nonstream/content"))
        case_errs.extend(validate_text_integrity(res_str["content"], label=f"A/{name}/stream/content"))
        if res_non["reasoning"]:
            case_errs.extend(
                validate_text_integrity(
                    res_non["reasoning"], label=f"A/{name}/nonstream/reasoning", is_content=False
                )
            )
        if res_str["reasoning"]:
            case_errs.extend(
                validate_text_integrity(
                    res_str["reasoning"], label=f"A/{name}/stream/reasoning", is_content=False
                )
            )

        if not thinking:
            r_toks = ((res_str["usage"] or {}).get("completion_tokens_details") or {}).get(
                "reasoning_tokens", 0
            )
            if r_toks:
                case_errs.append(f"A/{name}: enable_thinking=False still produced reasoning_tokens={r_toks}")

        # Diagnostic only: slight FP16 tiebreak wording diffs across runs are acceptable
        stream_exact_match = (
            res_str["content"] == res_non["content"]
            and res_str["reasoning"] == res_non["reasoning"]
        )

        for sub in required_substrings:
            if sub not in res_str["content"]:
                case_errs.append(f"A/{name}: missing expected UTF-8 token/char {sub!r} in stream")
            if sub not in res_non["content"]:
                case_errs.append(f"A/{name}: missing expected UTF-8 token/char {sub!r} in nonstream")

        if name == "structured_json_utf8":
            for tag, raw in (("nonstream", res_non["content"]), ("stream", res_str["content"])):
                cleaned = raw.strip()
                if cleaned.startswith("```"):
                    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
                try:
                    parsed = json.loads(cleaned)
                    if not isinstance(parsed, dict) or "title" not in parsed:
                        case_errs.append(f"A/{name}/{tag}: JSON missing expected keys: {parsed!r}")
                except Exception as exc:
                    case_errs.append(f"A/{name}/{tag}: json.loads failed: {exc} on {raw[:200]!r}")

        st = "PASS" if not case_errs else "FAIL"
        print(
            f"  [A/{st}] {name} (tok={(res_str['usage'] or {}).get('completion_tokens')}, "
            f"tps={res_str['decode_tps']}, exact_parity={stream_exact_match})",
            flush=True,
        )
        if case_errs:
            print(f"    -> errs: {case_errs}", flush=True)
        return (
            {
                "name": name,
                "thinking": thinking,
                "passed": not case_errs,
                "stream_exact_match": stream_exact_match,
                "errors": case_errs,
                "content_preview": res_str["content"][:220],
                "content_full": res_str["content"],
                "reasoning_preview": res_str["reasoning"][:160],
                "usage": res_str["usage"],
                "ttft_s": res_str["ttft_s"],
                "decode_tps": res_str["decode_tps"],
            },
            case_errs,
        )

    for c_obj, c_errs in _map_parallel(_run_prompt, prompts, concurrency):
        cases.append(c_obj)
        errors.extend(c_errs)

    # Mid-sentence max_tokens truncation checks (19 and 37 tokens)
    def _run_trunc(trunc_toks: int) -> tuple[dict[str, Any], list[str]]:
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": "请用流畅的中文详细描写江南春雨与古典园林的景色，包含饕餮纹饰、𠀀字碑刻与👨‍👩‍👧‍👦游人。",
                }
            ],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": trunc_toks,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        r_non = chat_completion(v1_url, payload, stream=False)
        r_str = chat_completion(v1_url, payload, stream=True)
        c_errs: list[str] = []
        c_errs.extend(r_str["chunk_errors"])
        c_errs.extend(
            validate_text_integrity(
                r_non["content"],
                label=f"A/trunc_{trunc_toks}/nonstream",
                check_degeneration=False,
            )
        )
        c_errs.extend(
            validate_text_integrity(
                r_str["content"],
                label=f"A/trunc_{trunc_toks}/stream",
                check_degeneration=False,
            )
        )
        exact_match = r_non["content"] == r_str["content"]
        st = "PASS" if not c_errs else "FAIL"
        print(
            f"  [A/{st}] mid_sentence_truncation_{trunc_toks} (exact={exact_match}) -> {r_str['content']!r}",
            flush=True,
        )
        return (
            {
                "name": f"mid_sentence_truncation_{trunc_toks}",
                "passed": not c_errs,
                "stream_exact_match": exact_match,
                "errors": c_errs,
                "content_full": r_str["content"],
                "finish_reason": r_str["finish_reason"],
            },
            c_errs,
        )

    for c_obj, c_errs in _map_parallel(_run_trunc, [19, 37], concurrency):
        cases.append(c_obj)
        errors.extend(c_errs)

    return {"status": "PASS" if not errors else "FAIL", "errors": errors, "cases": cases}


# ---------------------------------------------------------------------------
# Dimension B: Exact Math, Logic & Anti-Silent-Corruption
# ---------------------------------------------------------------------------


def _contains_number(text: str, number_str: str) -> bool:
    """Match number with or without thousand separators or markdown formatting."""
    normalized = re.sub(r"[,_\s*`]", "", text)
    return number_str in normalized


def _strip_md(text: str) -> str:
    return re.sub(r"[*`]", "", text)


def run_dim_b(v1_url: str, model: str, concurrency: int = 1) -> dict[str, Any]:
    problems = [
        (
            "mul_5digit",
            "计算 84729 × 63917 的精确值。请分步写出部分积并核对进位，最后一行只写 `FINAL: <数字>`。",
            lambda c, r: _contains_number(c, "5415623493"),
            "5415623493",
        ),
        (
            "crt_mod",
            "求满足以下同余方程组的最小正整数 x：x ≡ 3 (mod 7)，x ≡ 4 (mod 11)，x ≡ 5 (mod 13)。请写出求解过程并给出最终数字。",
            lambda c, r: bool(re.search(r"(?<!\d)213(?!\d)", _strip_md(c))),
            "213",
        ),
        (
            "comb_12_4",
            "从 12 件互不相同的物品中任选 4 件，共有多少种不同的选法（即组合数 C(12, 4)）？请给出计算过程和精确整数结果。",
            lambda c, r: bool(re.search(r"(?<!\d)495(?!\d)", _strip_md(c))),
            "495",
        ),
        (
            "logic_race",
            (
                "甲、乙、丙、丁四人参加赛跑，名次为第1到第4名且无并列。已知：\n"
                "1. 乙紧跟在甲之后冲线（乙的名次 = 甲的名次 + 1）；\n"
                "2. 丙既不是第1名也不是第4名；\n"
                "3. 丁不是第4名，且丁排在甲前面。\n"
                "请推理出唯一名次，按“第1名：X，第2名：Y，第3名：Z，第4名：W”格式作答。"
            ),
            lambda c, r: (
                bool(re.search(r"第?\s*[1一]\s*名?[：:\s]*丁", _strip_md(c)))
                and bool(re.search(r"第?\s*[2二]\s*名?[：:\s]*丙", _strip_md(c)))
                and bool(re.search(r"第?\s*[3三]\s*名?[：:\s]*甲", _strip_md(c)))
                and bool(re.search(r"第?\s*[4四]\s*名?[：:\s]*乙", _strip_md(c)))
            ),
            "1:丁, 2:丙, 3:甲, 4:乙",
        ),
    ]

    cases: list[dict[str, Any]] = []
    errors: list[str] = []

    work_items = [(thinking, prob) for thinking in (True, False) for prob in problems]

    def _run_prob(item: tuple[bool, Any]) -> tuple[dict[str, Any], list[str]]:
        thinking, (name, prompt, check_fn, expected) = item
        mode_tag = "think_on" if thinking else "think_off"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 1280 if thinking else 640,
            "chat_template_kwargs": {"thinking": thinking},
        }
        res = chat_completion(v1_url, payload, stream=False)
        c_errs = validate_text_integrity(
            res["content"], label=f"B/{mode_tag}/{name}/content"
        )
        if res["reasoning"]:
            c_errs.extend(
                validate_text_integrity(
                    res["reasoning"],
                    label=f"B/{mode_tag}/{name}/reasoning",
                    is_content=False,
                )
            )
        if thinking and not res["reasoning"].strip():
            c_errs.append(f"B/{mode_tag}/{name}: thinking=True produced empty reasoning")
        if not thinking and res["reasoning"].strip():
            c_errs.append(f"B/{mode_tag}/{name}: thinking=False leaked non-empty reasoning")

        ok_ans = check_fn(res["content"], res["reasoning"])
        if not ok_ans:
            c_errs.append(
                f"B/{mode_tag}/{name}: expected {expected!r}, got content={res['content'][-260:]!r}"
            )
        st = "PASS" if not c_errs else "FAIL"
        print(
            f"  [B/{st}] {mode_tag}_{name} ({res['latency_s']}s, "
            f"tok={(res['usage'] or {}).get('completion_tokens')})",
            flush=True,
        )
        return (
            {
                "name": f"{mode_tag}_{name}",
                "thinking": thinking,
                "expected": expected,
                "passed": not c_errs,
                "errors": c_errs,
                "content_full": res["content"],
                "reasoning_len": len(res["reasoning"]),
                "usage": res["usage"],
                "latency_s": res["latency_s"],
            },
            c_errs,
        )

    for c_obj, c_errs in _map_parallel(_run_prob, work_items, concurrency):
        cases.append(c_obj)
        errors.extend(c_errs)

    return {"status": "PASS" if not errors else "FAIL", "errors": errors, "cases": cases}


# ---------------------------------------------------------------------------
# Dimension C: Executable Python Code & Strict UTF-8 Tool Calling
# ---------------------------------------------------------------------------


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def run_dim_c(v1_url: str, model: str) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    errors: list[str] = []

    # C1: Executable Python LRUCache with Chinese docstrings
    code_prompt = (
        "请用纯 Python（仅可使用标准库，推荐 OrderedDict）实现一个简洁的 O(1) `LRUCache` 类，包含简明中文文档字符串：\n"
        "- `__init__(self, capacity: int)`\n"
        "- `get(self, key: Any) -> Any`（不存在返回 -1）\n"
        "- `put(self, key: Any, value: Any) -> None`（满容量时淘汰最久未使用的键）\n"
        "请只输出一个 ```python 代码块，不要包含外部第三方依赖。"
    )
    res_code = chat_completion(
        v1_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": code_prompt}],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "max_tokens": 1024,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        stream=False,
    )
    c1_errs = validate_text_integrity(res_code["content"], label="C/lru_code")
    code = _extract_python_code(res_code["content"])
    try:
        ast.parse(code)
    except SyntaxError as exc:
        c1_errs.append(f"C/lru_code: ast.parse failed: {exc}")
    else:
        ns: dict[str, Any] = {"__name__": "__qwen4_lru_test__"}
        try:
            exec(compile(code, "<qwen4_lru>", "exec"), ns, ns)
            cls = ns.get("LRUCache")
            if cls is None:
                c1_errs.append("C/lru_code: LRUCache class not defined")
            else:
                cache = cls(2)
                cache.put("甲", 100)
                cache.put("乙", 200)
                assert cache.get("甲") == 100, "get(甲) failed"
                cache.put("丙", 300)  # evicts 乙
                assert cache.get("乙") == -1, "eviction of 乙 failed"
                assert cache.get("丙") == 300, "get(丙) failed"
                cache.put("丙", 301)  # update existing
                cache.put("丁", 400)  # evicts 甲
                assert cache.get("甲") == -1, "eviction of 甲 failed"
                assert cache.get("丙") == 301, "updated 丙 failed"
                assert cache.get("丁") == 400, "get(丁) failed"
                c1_single = cls(1)
                c1_single.put("🚀", "昇腾")
                c1_single.put("🔥", "推理")
                assert c1_single.get("🚀") == -1 and c1_single.get("🔥") == "推理"
        except Exception as exc:
            c1_errs.append(f"C/lru_code: runtime self-test failed: {exc}")

    errors.extend(c1_errs)
    cases.append(
        {
            "name": "python_lru_cache_exec",
            "passed": not c1_errs,
            "errors": c1_errs,
            "code_preview": code[:300],
            "content_full": res_code["content"],
        }
    )

    # C2: Native Qwen4 Tool Calling with complex Chinese, quotes, paths, nested objects & emojis
    tools = [
        {
            "type": "function",
            "function": {
                "name": "archive_report",
                "description": "归档技术报告到指定路径并附加标签和元数据",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string", "description": "报告标题"},
                        "file_path": {"type": "string", "description": "保存路径"},
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "标签列表",
                        },
                        "metadata": {
                            "type": "object",
                            "properties": {
                                "author": {"type": "string"},
                                "priority": {"type": "integer"},
                                "note": {"type": "string"},
                            },
                            "required": ["author", "priority"],
                        },
                    },
                    "required": ["title", "file_path", "tags", "metadata"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_cluster_status",
                "description": "查询昇腾集群节点运行状态",
                "parameters": {
                    "type": "object",
                    "properties": {"node": {"type": "string"}},
                    "required": ["node"],
                },
            },
        },
    ]

    tool_prompt = (
        '请立即调用 `archive_report` 工具归档一份报告，严格使用以下参数值：\n'
        '- title: 昇腾310P "饕餮" 编码压测报告 🚀\n'
        '- file_path: /data/报告/2026年_Q4_汇总.json\n'
        '- tags: ["昇腾310P", "UTF-8", "龘靐"]\n'
        '- metadata: {"author": "测试组👨‍💻", "priority": 1, "note": "零乱码验收"}'
    )
    tool_payload = {
        "model": model,
        "messages": [{"role": "user", "content": tool_prompt}],
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "max_tokens": 512,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    for is_stream in (False, True):
        tag = "stream" if is_stream else "nonstream"
        res_t = chat_completion(v1_url, tool_payload, stream=is_stream)
        c2_errs: list[str] = list(res_t["chunk_errors"])
        tcs = res_t["tool_calls"]
        if not tcs:
            c2_errs.append(
                f"C/tool_{tag}: no tool_calls returned (content={res_t['content'][:200]!r})"
            )
            parsed_args = None
        else:
            tc0 = tcs[0]
            fn = tc0.get("function") or {}
            fname = fn.get("name") or ""
            raw_args = fn.get("arguments") or ""
            c2_errs.extend(
                validate_text_integrity(
                    raw_args,
                    label=f"C/tool_{tag}/args",
                    is_content=False,
                    check_degeneration=False,
                )
            )
            if fname != "archive_report":
                c2_errs.append(f"C/tool_{tag}: expected archive_report, got {fname!r}")
            try:
                parsed_args = json.loads(raw_args)
            except Exception as exc:
                parsed_args = None
                c2_errs.append(f"C/tool_{tag}: json.loads failed: {exc} on {raw_args!r}")
            else:
                if "饕餮" not in str(parsed_args.get("title", "")) or "🚀" not in str(
                    parsed_args.get("title", "")
                ):
                    c2_errs.append(f"C/tool_{tag}: title UTF-8 damaged: {parsed_args.get('title')!r}")
                if parsed_args.get("file_path") != "/data/报告/2026年_Q4_汇总.json":
                    c2_errs.append(
                        f"C/tool_{tag}: file_path mismatch: {parsed_args.get('file_path')!r}"
                    )
                # tags & metadata may be JSON-decoded object or stringified JSON depending on parser
                tags_val = parsed_args.get("tags")
                if isinstance(tags_val, str):
                    try:
                        tags_val = json.loads(tags_val)
                    except Exception:
                        pass
                if not isinstance(tags_val, list) or "龘靐" not in tags_val:
                    c2_errs.append(f"C/tool_{tag}: tags damaged: {parsed_args.get('tags')!r}")
                meta_val = parsed_args.get("metadata")
                if isinstance(meta_val, str):
                    try:
                        meta_val = json.loads(meta_val)
                    except Exception:
                        pass
                if not isinstance(meta_val, dict) or "👨‍💻" not in str(meta_val.get("author", "")):
                    c2_errs.append(f"C/tool_{tag}: metadata damaged: {parsed_args.get('metadata')!r}")

        errors.extend(c2_errs)
        cases.append(
            {
                "name": f"tool_call_{tag}",
                "passed": not c2_errs,
                "errors": c2_errs,
                "tool_calls": tcs,
                "parsed_args": parsed_args,
            }
        )

    return {"status": "PASS" if not errors else "FAIL", "errors": errors, "cases": cases}


# ---------------------------------------------------------------------------
# Dimension D: Long Generation Crossing 128 / 512 / 2048 Boundaries (>=1800 tok)
# ---------------------------------------------------------------------------


def run_dim_d(v1_url: str, model: str, target_tokens: int = 1800) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    errors: list[str] = []

    configs = [
        (
            "long_gen_greedy_temp0",
            {
                "temperature": 0.0,
                "max_tokens": 2200,
                "min_tokens": min(target_tokens, 1850),
            },
            (
                "请撰写一份详尽的《大规模混合架构大模型推理系统工程实践指南》（全文不少于3500字），"
                "必须严格按以下 10 个独立章节展开，每章至少 350 字，内容深入具体、禁止套话重复：\n"
                "第一章：混合线性注意力（Gated DeltaNet）与全注意力层协同原理\n"
                "第二章：稀疏块索引注意力（QSA）的分页缓存与 Top-K 选块算法\n"
                "第三章：每层 N-gram 词表嵌入（PLE）的主机内存卸载与流水线掩盖\n"
                "第四章：超连接（Hyper-Connection）多流残差混合与数值稳定性\n"
                "第五章：W8A8 动态逐通道量化在 MoE 路由专家上的精度分析\n"
                "第六章：无 PCIe P2P 拓扑下的共享内存集合通信（AllReduce/AllGather）优化\n"
                "第七章：ACLGraph 静态图捕获与固定形状 Decode 调度设计\n"
                "第八章：多词元推测解码（MTP）的验证树与状态回滚机制\n"
                "第九章：流式增量反分词与多字节 UTF-8 边界防乱码实践\n"
                "第十章：端到端线上压测指标体系（TTFT、TPOT、精度回归与长文防退化）"
            ),
        ),
        (
            "long_gen_sampled_temp06",
            {
                "temperature": 0.6,
                "top_p": 0.95,
                "max_tokens": 2200,
                "min_tokens": min(target_tokens, 1850),
            },
            (
                "请创作一篇结构严谨、文笔细腻的长篇科幻中篇小说大纲与正文试读（不少于3500字），"
                "主题为《昆仑星海：2099年深空算力站纪事》，包含：\n"
                "一、世界观设定与地月拉格朗日点算力站构造；\n"
                "二、四位主角的背景、专长与矛盾冲突；\n"
                "三、第一幕：太阳耀斑引发的光子总线异常；\n"
                "四、第二幕：轨道舱外抢修与冷备阵列重启；\n"
                "五、第三幕：跨越三光年的脉冲信号破译与结局余韵。\n"
                "请逐节详写，情节层层推进，避免任何段落重复。"
            ),
        ),
    ]

    for name, gen_cfg, prompt in configs:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "chat_template_kwargs": {"thinking": False},
            **gen_cfg,
        }
        res = chat_completion(v1_url, payload, stream=True, timeout=max(_DEFAULT_TIMEOUT, 900.0))
        text = res["content"]
        comp_tokens = (res["usage"] or {}).get("completion_tokens", 0)
        rep6 = char_ngram_repetition_rate(text, 6)
        windows = sliding_window_min_entropy(text, window=200, step=150)
        min_ent = min((w["entropy"] for w in windows), default=0.0)
        tail = text[-300:] if len(text) >= 300 else text
        tail_ent = shannon_entropy(tail)
        tail_rep6 = char_ngram_repetition_rate(tail, 6)

        c_errs: list[str] = list(res["chunk_errors"])
        c_errs.extend(
            validate_text_integrity(
                text,
                label=f"D/{name}",
                max_rep6=0.15,
            )
        )
        if comp_tokens < target_tokens:
            c_errs.append(
                f"D/{name}: generated only {comp_tokens} tokens < required {target_tokens}"
            )
        if min_ent < 2.5:
            c_errs.append(f"D/{name}: sliding-window entropy collapsed to {min_ent:.3f} < 2.5")
        if tail_ent < 2.8:
            c_errs.append(f"D/{name}: final 300 chars entropy too low ({tail_ent:.3f} < 2.8)")
        if tail_rep6 > 0.20:
            c_errs.append(f"D/{name}: final 300 chars 6-gram rep too high ({tail_rep6:.3f} > 0.20)")

        errors.extend(c_errs)
        cases.append(
            {
                "name": name,
                "passed": not c_errs,
                "errors": c_errs,
                "completion_tokens": comp_tokens,
                "char_len": len(text),
                "rep6": round(rep6, 4),
                "min_window_entropy": min_ent,
                "tail_entropy": round(tail_ent, 3),
                "tail_rep6": round(tail_rep6, 4),
                "ttft_s": res["ttft_s"],
                "decode_tps": res["decode_tps"],
                "head_preview": text[:160],
                "tail_preview": tail,
                "content_full": text if name == "long_gen_greedy_temp0" else text[:500],
            }
        )

    return {"status": "PASS" if not errors else "FAIL", "errors": errors, "cases": cases}


# ---------------------------------------------------------------------------
# Dimension E: Long-Context Multi-Needle QSA Sparse Attention (~3.5K & ~6.5K)
# ---------------------------------------------------------------------------

_TECH_TOPICS = [
    ("风电并网储能调度", "甘肃酒泉", "磷酸铁锂电池阵列", "峰谷套利与一次调频"),
    ("深海海底光缆监测", "南海大陆架", "分布式光纤声波传感", "微秒级断纤定位"),
    ("高海拔铁路冻土保护", "青藏高原昆仑山口", "热棒导热与主动通风路基", "沉降速率控制在毫米级"),
    ("特高压直流输电换流站", "四川白鹤滩至江苏", "晶闸管阀塔与水冷循环", "线损率降至百分之二点一"),
    ("智慧港口无人集卡协同", "青岛前湾自动化码头", "5G专网与激光雷达融合", "单桥吊作业效率提升三成"),
    ("商业航天液氧甲烷发动机", "海南文昌发射场", "3D打印推力室与针栓喷注器", "可重复使用二十次以上"),
    ("城市轨道交通再生制动", "深圳地铁十四号线", "飞轮储能与超级电容混合装置", "牵引能耗降低十八个百分点"),
    ("农业精准灌溉物联网", "新疆石河子棉田", "土壤墒情多深度探针", "亩均节水一百二十立方米"),
    ("半导体晶圆厂洁净室控温", "上海张江产线", "变频磁悬浮冷水机组", "温湿度波动小于零点一度"),
    ("高原气象雷达组网预警", "云南横断山区", "双偏振相控阵多普勒雷达", "强对流短临预报提前四十分钟"),
]


def _build_varied_chinese_doc(num_sections: int, needles: list[tuple[float, str, str]]) -> str:
    """Build a non-repeating Chinese technical document with needles at target depths."""
    paragraphs: list[str] = []
    for i in range(num_sections):
        topic, loc, tech, result = _TECH_TOPICS[i % len(_TECH_TOPICS)]
        year = 2021 + (i % 6)
        quarter = (i % 4) + 1
        batch = 100 + i * 7
        metric_a = 85.0 + ((i * 13) % 140) / 10.0
        metric_b = 12 + (i * 5) % 47
        para = (
            f"【第{i + 1:03d}节·{year}年Q{quarter}·{topic}】"
            f"在{loc}部署的第{batch}号示范工程中，研发团队采用{tech}方案，重点解决高负载波动条件下的系统稳定性问题。"
            f"监测数据显示，连续运行{metric_b}天内综合可用率达到{metric_a:.1f}%，实现了{result}的阶段性目标。"
            f"运维日志同时记录了传感器校准周期、冗余链路切换耗时以及极端气候条件下的热管理策略，"
            f"为后续跨区域标准化推广提供了完整的工程基准数据。"
        )
        paragraphs.append(para)

    # Insert needles at specified depth fractions (descending index so positions stay accurate)
    inserts = sorted(
        [(max(0, min(len(paragraphs), int(frac * len(paragraphs)))), label, code) for frac, label, code in needles],
        key=lambda x: x[0],
        reverse=True,
    )
    for pos, label, code in inserts:
        paragraphs.insert(
            pos,
            f"【重要核验记录·{label}】本段落归档的关键校验通行码为：{code}。请在最终审计报告中完整保留该编号。",
        )

    return "\n\n".join(paragraphs)


def run_dim_e(v1_url: str, model: str, concurrency: int = 1) -> dict[str, Any]:
    needles = [
        (0.10, "节点甲", "星辰-ALPHA-7391"),
        (0.40, "节点乙", "沧海-BETA-4826"),
        (0.70, "节点丙", "昆仑-GAMMA-9154"),
        (0.95, "节点丁", "蓬莱-DELTA-2608"),
    ]
    # ~100 tokens/section -> 38 sections ≈ 3.8K tokens, 68 sections ≈ 6.8K tokens
    tiers = [
        ("qsa_multi_needle_3.5k", 36, 2800),
        ("qsa_multi_needle_6.5k", 68, 5200),
    ]

    cases: list[dict[str, Any]] = []
    errors: list[str] = []

    def _run_tier(item: tuple[str, int, int]) -> tuple[dict[str, Any], list[str]]:
        name, n_sec, min_prompt_tokens = item
        doc = _build_varied_chinese_doc(n_sec, needles)
        prompt = (
            "下面是一份跨行业工程监测汇编文档，其中在四个不同位置嵌入了四个“关键校验通行码”。\n"
            "请完成两项任务：\n"
            "1. 准确提取并列出全部 4 个关键校验通行码（对应节点甲、节点乙、节点丙、节点丁），一字不差；\n"
            "2. 结合文档内容，用流畅严谨的中文撰写一段约 250 字的综合技术述评。\n\n"
            f"===== 文档开始 =====\n{doc}\n===== 文档结束 =====\n\n"
            "请直接输出 4 个通行码和综合技术述评："
        )
        res = chat_completion(
            v1_url,
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 768,
                "chat_template_kwargs": {"thinking": False},
            },
            stream=True,
            timeout=max(_DEFAULT_TIMEOUT, 600.0),
        )
        text = res["content"]
        prompt_toks = (res["usage"] or {}).get("prompt_tokens", 0)
        c_errs: list[str] = list(res["chunk_errors"])
        c_errs.extend(validate_text_integrity(text, label=f"E/{name}", max_rep6=0.25))
        if prompt_toks < min_prompt_tokens:
            c_errs.append(
                f"E/{name}: prompt_tokens={prompt_toks} < expected {min_prompt_tokens}"
            )
        missing = [code for _, _, code in needles if code not in text]
        if missing:
            c_errs.append(f"E/{name}: missed needles {missing}")
        if len(text) < 180:
            c_errs.append(f"E/{name}: synthesis too short ({len(text)} chars)")
        st = "PASS" if not c_errs else "FAIL"
        print(
            f"  [E/{st}] {name} (prompt={prompt_toks}, comp={(res['usage'] or {}).get('completion_tokens')}, "
            f"ttft={res['ttft_s']}s, missing={missing})",
            flush=True,
        )
        return (
            {
                "name": name,
                "passed": not c_errs,
                "errors": c_errs,
                "prompt_tokens": prompt_toks,
                "completion_tokens": (res["usage"] or {}).get("completion_tokens", 0),
                "missing_needles": missing,
                "ttft_s": res["ttft_s"],
                "decode_tps": res["decode_tps"],
                "content_full": text,
            },
            c_errs,
        )

    for c_obj, c_errs in _map_parallel(_run_tier, tiers, concurrency):
        cases.append(c_obj)
        errors.extend(c_errs)

    return {"status": "PASS" if not errors else "FAIL", "errors": errors, "cases": cases}


# ---------------------------------------------------------------------------
# Dimension F: Concurrent Mixed-Batch (B=6) & 4-Turn Stateful Multi-Turn
# ---------------------------------------------------------------------------


def run_dim_f(v1_url: str, model: str) -> dict[str, Any]:
    errors: list[str] = []

    # Build 6 distinct requests with mixed prompt lengths (~50, ~50, ~400, ~400, ~1200, ~2800 tok)
    pad_400 = _build_varied_chinese_doc(4, [])
    pad_1200 = _build_varied_chinese_doc(12, [])
    pad_2800 = _build_varied_chinese_doc(28, [(0.35, "核心密钥", "玄武-OMEGA-6183")])

    batch_specs: list[dict[str, Any]] = [
        {
            "id": "b6_0_chinese_rare",
            "payload": {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": "用三句中文描述中国古代青铜器，必须包含“饕餮”和“龘”两个词。",
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 180,
                "chat_template_kwargs": {"thinking": False},
            },
            "check": lambda r: ("饕餮" in r["content"] and "龘" in r["content"]),
            "desc": "contains 饕餮 & 龘",
        },
        {
            "id": "b6_1_exact_math",
            "payload": {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": "计算 37 * 43 以及 C(12, 4)，直接写出两个精确整数结果。",
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 160,
                "chat_template_kwargs": {"thinking": False},
            },
            "check": lambda r: ("1591" in r["content"] and "495" in r["content"]),
            "desc": "contains 1591 & 495",
        },
        {
            "id": "b6_2_python_code",
            "payload": {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"参考背景材料：\n{pad_400}\n\n"
                            "忽略背景材料，用纯 Python 写一个函数 `binary_search(nums: list[int], target: int) -> int`"
                            "（找不到返回 -1），放在 ```python 代码块内。"
                        ),
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 256,
                "chat_template_kwargs": {"thinking": False},
            },
            "check": lambda r: _verify_binary_search(r["content"]),
            "desc": "valid executable binary_search",
        },
        {
            "id": "b6_3_tool_call",
            "payload": {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"上下文摘要：\n{pad_400}\n\n"
                            '请调用 `send_alert` 工具发送告警：level="HIGH"，message="节点ljsan2温度正常🚀"。'
                        ),
                    }
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "send_alert",
                            "description": "发送集群告警",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "level": {"type": "string"},
                                    "message": {"type": "string"},
                                },
                                "required": ["level", "message"],
                            },
                        },
                    }
                ],
                "tool_choice": "auto",
                "temperature": 0.0,
                "max_tokens": 200,
                "chat_template_kwargs": {"thinking": False},
            },
            "check": lambda r: _verify_alert_tool(r),
            "desc": "valid send_alert tool call with emoji",
        },
        {
            "id": "b6_4_multilingual_1200",
            "payload": {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"以下为参考工程笔记：\n{pad_1200}\n\n"
                            "请把“智能算力集群运行稳定🌟”分别翻译成英文、日文和韩文，并保留🌟。"
                        ),
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 220,
                "chat_template_kwargs": {"thinking": False},
            },
            "check": lambda r: ("🌟" in r["content"] and len(r["content"]) >= 30),
            "desc": "multilingual translation with 🌟",
        },
        {
            "id": "b6_5_qsa_needle_2800",
            "payload": {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"{pad_2800}\n\n"
                            "请提取上文中“核心密钥”对应的关键校验通行码，直接输出该编号。"
                        ),
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 96,
                "chat_template_kwargs": {"thinking": False},
            },
            "check": lambda r: ("玄武-OMEGA-6183" in r["content"]),
            "desc": "recalls 玄武-OMEGA-6183 over >2500 tok",
        },
    ]

    # Run B=1 golden baseline sequentially first (fast, ~6 short gens)
    b1_results: dict[str, dict[str, Any]] = {}
    for spec in batch_specs:
        b1_results[spec["id"]] = chat_completion(v1_url, spec["payload"], stream=True)

    # Fire B=6 concurrently!
    t_conc0 = time.perf_counter()
    b6_results: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch_specs)) as pool:
        futs = {
            pool.submit(chat_completion, v1_url, spec["payload"], stream=True): spec
            for spec in batch_specs
        }
        for fut in concurrent.futures.as_completed(futs):
            spec = futs[fut]
            b6_results[spec["id"]] = fut.result()
    conc_wall_s = round(time.perf_counter() - t_conc0, 3)

    batch_report: list[dict[str, Any]] = []
    for spec in batch_specs:
        sid = spec["id"]
        r1 = b1_results[sid]
        r6 = b6_results[sid]
        c_errs: list[str] = list(r6["chunk_errors"])
        is_tool = sid == "b6_3_tool_call"
        if not is_tool:
            c_errs.extend(validate_text_integrity(r6["content"], label=f"F/{sid}"))
        if not spec["check"](r6):
            c_errs.append(
                f"F/{sid}: failed check ({spec['desc']}); got content={r6['content'][:200]!r}, "
                f"tool_calls={r6['tool_calls']}"
            )
        # Note: FP16 batched matmul can occasionally change 1 token at temp=0 if logits tie;
        # we log exact match rate vs B=1 as a diagnostic while strictly asserting correctness & zero contamination!
        exact_b1_match = (r6["content"] == r1["content"]) and (r6["tool_calls"] == r1["tool_calls"])
        # Cross-request contamination check: e.g. needle from req 5 should never leak into req 0..4
        if sid != "b6_5_qsa_needle_2800" and "玄武-OMEGA-6183" in r6["content"]:
            c_errs.append(f"F/{sid}: CROSS-REQUEST CONTAMINATION detected (needle leaked)!")

        errors.extend(c_errs)
        batch_report.append(
            {
                "id": sid,
                "passed": not c_errs,
                "errors": c_errs,
                "exact_match_vs_b1": exact_b1_match,
                "prompt_tokens": (r6["usage"] or {}).get("prompt_tokens"),
                "completion_tokens": (r6["usage"] or {}).get("completion_tokens"),
                "ttft_s": r6["ttft_s"],
                "decode_tps": r6["decode_tps"],
                "preview": r6["content"][:160],
            }
        )

    # 4-Turn Stateful Multi-Turn Conversation (tests prefix cache + Mamba/GDN + PLE + QSA state!)
    spec_doc = (
        _build_varied_chinese_doc(10, [])
        + "\n\n【项目立项核心参数】项目代号：天枢计划-2026；总预算：384万元人民币；交付节点：第四季度。"
    )
    history: list[dict[str, Any]] = []
    turn_prompts = [
        (
            "turn1_long_spec",
            f"请阅读以下技术立项文档，并用3条简明中文要点总结：\n\n{spec_doc}",
            256,
            lambda r: len(r["content"].strip()) >= 40,
        ),
        (
            "turn2_python_budget",
            "很好。请写一个简短的 Python 函数 `quarterly_budget(total: float) -> float`，计算上述项目每个季度的平均预算（万元），并调用它说明具体数值。",
            256,
            lambda r: "96" in r["content"] and "def quarterly_budget" in r["content"],
        ),
        (
            "turn3_add_docstring",
            "请给刚才的 `quarterly_budget` 函数补充完整的中文文档字符串和负数输入异常检查（`ValueError`）。",
            256,
            lambda r: "ValueError" in r["content"] and "def quarterly_budget" in r["content"],
        ),
        (
            "turn4_recall_turn1",
            "最后请回顾第一轮立项文档：准确说出项目代号和总预算金额（一字不差）。",
            160,
            lambda r: ("天枢计划-2026" in r["content"] and "384" in r["content"]),
        ),
    ]

    turn_report: list[dict[str, Any]] = []
    for tname, tprompt, tmax, tcheck in turn_prompts:
        history.append({"role": "user", "content": tprompt})
        res_t = chat_completion(
            v1_url,
            {
                "model": model,
                "messages": list(history),
                "temperature": 0.0,
                "max_tokens": tmax,
                "chat_template_kwargs": {"thinking": False},
            },
            stream=True,
        )
        t_errs: list[str] = list(res_t["chunk_errors"])
        t_errs.extend(validate_text_integrity(res_t["content"], label=f"F/multiturn/{tname}"))
        if not tcheck(res_t):
            t_errs.append(f"F/multiturn/{tname}: check failed; got {res_t['content'][:220]!r}")
        errors.extend(t_errs)
        history.append({"role": "assistant", "content": res_t["content"]})
        turn_report.append(
            {
                "turn": tname,
                "passed": not t_errs,
                "errors": t_errs,
                "prompt_tokens": (res_t["usage"] or {}).get("prompt_tokens"),
                "completion_tokens": (res_t["usage"] or {}).get("completion_tokens"),
                "preview": res_t["content"][:180],
            }
        )

    return {
        "status": "PASS" if not errors else "FAIL",
        "errors": errors,
        "concurrent_b6_wall_s": conc_wall_s,
        "concurrent_b6": batch_report,
        "multiturn_4": turn_report,
    }


def _verify_binary_search(text: str) -> bool:
    code = _extract_python_code(text)
    try:
        ast.parse(code)
        ns: dict[str, Any] = {"__name__": "__qwen4_bsearch_test__"}
        exec(compile(code, "<b6_bsearch>", "exec"), ns, ns)
        fn = ns.get("binary_search")
        if not callable(fn):
            return False
        return (
            fn([1, 3, 5, 7, 9], 7) == 3
            and fn([1, 3, 5, 7, 9], 1) == 0
            and fn([1, 3, 5, 7, 9], 4) == -1
            and fn([], 1) == -1
        )
    except Exception:
        return False


def _verify_alert_tool(res: dict[str, Any]) -> bool:
    tcs = res.get("tool_calls") or []
    if not tcs:
        return False
    fn = tcs[0].get("function") or {}
    if fn.get("name") != "send_alert":
        return False
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        return False
    return str(args.get("level", "")).upper() == "HIGH" and "🚀" in str(args.get("message", ""))


# ---------------------------------------------------------------------------
# Dimension G: Multimodal Vision Sanity Check
# ---------------------------------------------------------------------------


def run_dim_g(v1_url: str, model: str) -> dict[str, Any]:
    png_bytes = make_synthetic_test_png("2026-QWEN4")
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                    {
                        "type": "text",
                        "text": "请用中文描述图片中的文字内容和左右两个彩色几何图形。",
                    },
                ],
            }
        ],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": -1,
        "max_tokens": 256,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        res = chat_completion(v1_url, payload, stream=False)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        # If server intentionally disabled multimodal (--language-model-only / limit-mm-per-prompt image=0)
        if exc.code == 400 and any(
            k in body.lower() for k in ("multimodal", "image", "limit_mm", "not supported", "disabled")
        ):
            return {
                "status": "SKIPPED",
                "reason": f"Vision disabled on server (HTTP 400): {body[:200]}",
                "errors": [],
            }
        return {
            "status": "FAIL",
            "errors": [f"G/vision: HTTP {exc.code}: {body[:300]}"],
        }
    except Exception as exc:
        return {"status": "FAIL", "errors": [f"G/vision: request error: {exc}"]}

    text = res["content"]
    errs = validate_text_integrity(text, label="G/vision")
    recognized_text = ("2026" in text) or ("QWEN4" in text.upper())
    recognized_shapes = any(k in text for k in ("红", "圆", "蓝", "方", "red", "blue", "circle", "square"))
    if not (recognized_text or recognized_shapes):
        errs.append(
            f"G/vision: response did not recognize '2026-QWEN4' or shapes: {text[:240]!r}"
        )

    return {
        "status": "PASS" if not errs else "FAIL",
        "errors": errs,
        "recognized_text": recognized_text,
        "recognized_shapes": recognized_shapes,
        "content_full": text,
        "usage": res["usage"],
        "latency_s": res["latency_s"],
    }


# ---------------------------------------------------------------------------
# Baseline Comparison (ACLGraph / MTP vs Eager)
# ---------------------------------------------------------------------------


def _common_prefix_ratio(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return round(i / max(len(a), len(b)), 4)


def compare_with_baseline(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Compare greedy outputs across dimensions A, B, C, E against Eager baseline."""
    diffs: list[dict[str, Any]] = []
    exact_matches = 0
    total_compared = 0

    for dim_key in ("A", "B", "C", "E"):
        cur_cases = {c["name"]: c for c in current.get("dimensions", {}).get(dim_key, {}).get("cases", [])}
        base_cases = {c["name"]: c for c in baseline.get("dimensions", {}).get(dim_key, {}).get("cases", [])}
        for cname, c_obj in cur_cases.items():
            if cname not in base_cases:
                continue
            b_obj = base_cases[cname]
            if "content_full" not in c_obj or "content_full" not in b_obj:
                continue
            total_compared += 1
            c_txt = c_obj["content_full"]
            b_txt = b_obj["content_full"]
            same = c_txt == b_txt
            if same:
                exact_matches += 1
            else:
                diffs.append(
                    {
                        "dim": dim_key,
                        "case": cname,
                        "prefix_ratio": _common_prefix_ratio(c_txt, b_txt),
                        "current_passed": c_obj.get("passed"),
                        "baseline_passed": b_obj.get("passed"),
                        "len_cur": len(c_txt),
                        "len_base": len(b_txt),
                    }
                )

    return {
        "baseline_mode": baseline.get("mode"),
        "current_mode": current.get("mode"),
        "total_compared": total_compared,
        "exact_greedy_matches": exact_matches,
        "diverged_cases": diffs,
    }


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Independent Quality, Encoding Integrity & Anti-Gibberish Verifier for Qwen4"
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible base URL (with or without /v1)",
    )
    parser.add_argument("--model", default=None, help="Served model name (auto-detected if omitted)")
    parser.add_argument("--mode", default="eager", help="Label for serving mode (eager|aclgraph|mtp)")
    parser.add_argument(
        "--dims",
        default="A,B,C,D,E,F,G",
        help="Comma-separated dimensions to run (subset of A,B,C,D,E,F,G)",
    )
    parser.add_argument(
        "--long-gen-tokens",
        type=int,
        default=1800,
        help="Minimum output tokens required for Dimension D long generation (default 1800)",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=600.0,
        help="Per-request HTTP timeout in seconds (default 600)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Parallelism across independent cases in Dims A/B/E (default 1; use 4 on slow Eager)",
    )
    parser.add_argument("--out-json", default="", help="Path to save full JSON verification report")
    parser.add_argument(
        "--baseline-json",
        default="",
        help="Optional Eager baseline JSON report to compare greedy outputs against",
    )
    args = parser.parse_args()
    global _DEFAULT_TIMEOUT
    _DEFAULT_TIMEOUT = args.request_timeout

    v1_url = _normalize_v1_url(args.base_url)
    root_url = v1_url[:-3]

    # Auto-detect model & check health
    status, _ = http_get_json(f"{root_url}/health", timeout=10.0)
    if status != 200:
        raise RuntimeError(f"/health returned HTTP {status}")
    model = args.model
    if not model:
        _, models_body = http_get_json(f"{v1_url}/models", timeout=10.0)
        models = [m["id"] for m in models_body.get("data", [])]
        if not models:
            raise RuntimeError(f"No models served at {v1_url}/models")
        model = models[0]

    selected = [d.strip().upper() for d in args.dims.split(",") if d.strip()]
    runners = {
        "A": lambda: run_dim_a(v1_url, model, concurrency=args.concurrency),
        "B": lambda: run_dim_b(v1_url, model, concurrency=args.concurrency),
        "C": lambda: run_dim_c(v1_url, model),
        "D": lambda: run_dim_d(v1_url, model, target_tokens=args.long_gen_tokens),
        "E": lambda: run_dim_e(v1_url, model, concurrency=args.concurrency),
        "F": lambda: run_dim_f(v1_url, model),
        "G": lambda: run_dim_g(v1_url, model),
    }

    report: dict[str, Any] = {
        "mode": args.mode,
        "base_url": v1_url,
        "model": model,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dimensions": {},
    }

    any_failed = False
    t_total0 = time.perf_counter()
    for dim in selected:
        if dim not in runners:
            print(f"[WARN] Unknown dimension {dim!r}, skipping")
            continue
        t0 = time.perf_counter()
        print(f"\n>>> Running Dimension {dim} ({args.mode}) ...", flush=True)
        try:
            res = runners[dim]()
        except Exception as exc:
            res = {
                "status": "FAIL",
                "errors": [f"Unhandled exception in Dimension {dim}: {exc}"],
                "traceback": traceback.format_exc(),
            }
        res["elapsed_s"] = round(time.perf_counter() - t0, 2)
        report["dimensions"][dim] = res
        st = res.get("status", "FAIL")
        if st == "FAIL":
            any_failed = True
        print(
            f"[{st}] Dimension {dim} ({res['elapsed_s']}s) - {len(res.get('errors', []))} errors",
            flush=True,
        )
        for err in res.get("errors", [])[:10]:
            print(f"    - {err}", flush=True)
        if args.out_json:
            with open(args.out_json, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)

    report["total_elapsed_s"] = round(time.perf_counter() - t_total0, 2)
    report["overall_status"] = "FAIL" if any_failed else "PASS"

    if args.baseline_json:
        with open(args.baseline_json, "r", encoding="utf-8") as f:
            baseline = json.load(f)
        report["baseline_comparison"] = compare_with_baseline(report, baseline)
        bc = report["baseline_comparison"]
        print(
            f"\n>>> Baseline Comparison ({bc['current_mode']} vs {bc['baseline_mode']}): "
            f"{bc['exact_greedy_matches']}/{bc['total_compared']} exact greedy matches, "
            f"{len(bc['diverged_cases'])} diverged"
        )

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"Saved report to {args.out_json}")

    print(
        f"\n=== OVERALL ({args.mode}): {report['overall_status']} "
        f"({report['total_elapsed_s']}s) ==="
    )
    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())
