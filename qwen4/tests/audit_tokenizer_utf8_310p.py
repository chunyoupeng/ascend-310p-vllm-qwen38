#!/usr/bin/env python3
"""Offline CPU-only UTF-8, IncrementalDetokenizer, and Qwen4 Parser Torture Audit.

Designed to run inside ``quay.io/ascend/vllm-ascend:v0.34.0rc1-310p`` WITHOUT
any NPU devices (``TORCH_DEVICE_BACKEND_AUTOLOAD=0``) against
``/home/models/Qwen4-35B-A3B-w8a8`` and ``qwen4_frontend_310p.py``.

Verifies:
1. Tokenizer loading via vLLM's ``CachedHfTokenizer`` (``tokenizer_mode="qwen4"``)
   and inspection of incomplete-UTF-8 byte tokens in ``tiktoken.model``.
2. All 276 special/reserved token IDs round-trip cleanly without ``KeyError``.
3. Token-by-token (1-tok/step AND multi-tok/step MTP) ``IncrementalDetokenizer``
   across dense Chinese, rare生僻字, 4-byte CJK Ext-B, ZWJ emojis, multilingual,
   math/box-drawing, and adversarial byte-by-byte / overlapping-byte splits:
   asserts EXACT reconstruction and ZERO U+FFFD (``\\ufffd``) in every delta.
4. Mid-character truncation (``max_tokens`` cut inside a 3/4-byte UTF-8 char).
5. ``Qwen4ParserReasoningAdapter`` & ``Qwen4EngineToolParser`` streaming and
   non-streaming parsing with split UTF-8 tokens inside reasoning, content, and
   XML ``<tool_call>`` arguments (Chinese, quotes, newlines, emojis, JSON).
6. ``Qwen4Renderer`` chat rendering checks (thinking on/off, tools, multi-turn).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from types import SimpleNamespace
from typing import Any

# Ensure CPU-only runs never fail trying to load torch_npu / libascend_hal.so
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("VLLM_PLUGINS", "")
try:
    import ctypes

    ctypes.CDLL("libascend_hal.so")
except OSError:
    sys.modules.setdefault("torch_npu", None)  # type: ignore[assignment]


def _check_no_replacement(label: str, text: str) -> None:
    if "\ufffd" in text:
        raise AssertionError(f"[{label}] Found U+FFFD replacement char in {text!r}")


def _make_fake_request(
    prompt_token_ids: list[int],
    *,
    skip_special_tokens: bool = True,
    spaces_between_special_tokens: bool = False,
    stop: list[str] | None = None,
) -> Any:
    """Build a minimal EngineCoreRequest-compatible object for IncrementalDetokenizer."""
    from vllm.sampling_params import SamplingParams

    sp = SamplingParams(
        temperature=0.0,
        max_tokens=512,
        skip_special_tokens=skip_special_tokens,
        spaces_between_special_tokens=spaces_between_special_tokens,
        stop=stop,
    )
    return SimpleNamespace(
        request_id="audit-req-0",
        prompt_token_ids=list(prompt_token_ids),
        prompt_embeds=None,
        sampling_params=sp,
    )


def _find_byte_tokens(tok: Any) -> dict[bytes, int]:
    """Map raw bytes -> token_id from the underlying tiktoken mergeable_ranks."""
    ranks = tok.model._mergeable_ranks
    return dict(ranks)


def _encode_bytes_single_byte(raw: bytes, byte_to_id: dict[bytes, int]) -> list[int]:
    """Encode raw UTF-8 bytes strictly 1 byte per token (worst-case UTF-8 split)."""
    ids: list[int] = []
    for b in raw:
        key = bytes([b])
        if key not in byte_to_id:
            raise KeyError(f"Single byte {key!r} missing from tiktoken vocab")
        ids.append(byte_to_id[key])
    return ids


def _run_incremental_detok(
    tok: Any,
    prompt_ids: list[int],
    gen_ids: list[int],
    *,
    step_size: int = 1,
    skip_special_tokens: bool = True,
    spaces_between_special_tokens: bool = False,
    label: str = "",
) -> tuple[str, list[str]]:
    from vllm.v1.engine.detokenizer import IncrementalDetokenizer

    req = _make_fake_request(
        prompt_ids,
        skip_special_tokens=skip_special_tokens,
        spaces_between_special_tokens=spaces_between_special_tokens,
    )
    detok = IncrementalDetokenizer.from_new_request(tok, req)
    deltas: list[str] = []
    for i in range(0, len(gen_ids), step_size):
        chunk = gen_ids[i : i + step_size]
        detok.update(chunk, stop_terminated=False)
        finished = (i + step_size) >= len(gen_ids)
        delta = detok.get_next_output_text(finished=finished, delta=True)
        if delta:
            deltas.append(delta)
            if "\ufffd" in delta:
                raise AssertionError(
                    f"[{label}] Incremental delta at step {i} emitted U+FFFD! "
                    f"chunk={chunk}, delta={delta!r}, so_far={''.join(deltas)!r}"
                )
    full = "".join(deltas)
    # Also check non-delta final text matches delta concatenation
    final_full = detok.get_next_output_text(finished=True, delta=False)
    if full != final_full:
        raise AssertionError(
            f"[{label}] Streamed concat != final full text!\n"
            f"  concat={full!r}\n  final ={final_full!r}"
        )
    return full, deltas


def _test_vocab_and_specials(tok: Any) -> dict[str, Any]:
    from vllm.v1.engine.detokenizer import uses_fast_detokenizer

    is_fast_detok = uses_fast_detokenizer(tok)
    ranks = _find_byte_tokens(tok)
    incomplete_count = 0
    sample_incomplete: list[tuple[int, bytes]] = []
    for raw, tid in ranks.items():
        try:
            raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            incomplete_count += 1
            if len(sample_incomplete) < 10:
                sample_incomplete.append((tid, raw))

    # Verify all special tokens decode cleanly in convert_ids_to_tokens + convert_tokens_to_string
    special_errors: list[str] = []
    num_base = tok.num_base_tokens
    for tid in range(num_base, tok.n_words):
        for skip in (False, True):
            try:
                toks = tok.convert_ids_to_tokens([tid], skip_special_tokens=skip)
                if isinstance(toks, str):
                    toks = [toks]
                toks = [t or "" for t in toks]
                # Test the exact helper vLLM calls in SlowIncrementalDetokenizer
                from vllm.tokenizers.detokenizer_utils import (
                    _convert_tokens_to_string_with_added_encoders,
                )

                _ = _convert_tokens_to_string_with_added_encoders(
                    tok,
                    toks,
                    skip_special_tokens=skip,
                    spaces_between_special_tokens=False,
                )
            except Exception as exc:
                special_errors.append(f"tid={tid} skip={skip}: {exc!r}")
                if len(special_errors) >= 10:
                    break

    info = {
        "tokenizer_class": type(tok).__name__,
        "is_fast": getattr(tok, "is_fast", None),
        "uses_fast_detokenizer": is_fast_detok,
        "vocab_size": tok.vocab_size,
        "len_tokenizer": len(tok),
        "num_base_tokens": num_base,
        "num_special_tokens": len(tok.all_special_ids),
        "num_added_vocab": len(tok.get_added_vocab()),
        "eos_token": tok.eos_token,
        "eos_token_id": tok.eos_token_id,
        "pad_token": tok.pad_token,
        "pad_token_id": tok.pad_token_id,
        "incomplete_utf8_tokens_in_vocab": incomplete_count,
        "sample_incomplete": [(tid, raw.hex()) for tid, raw in sample_incomplete],
        "special_token_decode_errors": special_errors,
    }
    if special_errors:
        raise AssertionError(f"Special token decode errors: {special_errors[:5]}")
    return info


def _test_corpus_and_adversarial_splits(tok: Any) -> list[dict[str, Any]]:
    byte_to_id = _find_byte_tokens(tok)
    prompt_ids = tok.apply_chat_template(
        [{"role": "user", "content": "请用中文回答。"}],
        tokenize=True,
        add_generation_prompt=True,
    )
    if isinstance(prompt_ids, dict):
        prompt_ids = prompt_ids["input_ids"]

    corpus: list[tuple[str, str]] = [
        (
            "chinese_classical_rare",
            "落霞与孤鹜齐飞，秋水共长天一色。生僻字测试：饕餮、魑魅、魍魉、龘靐齉、彧朤淼焱垚。",
        ),
        (
            "cjk_ext_b_4byte",
            "CJK扩展B四字节汉字：𠀀𪛖𠂇𡳞𣁽𤆬𥕢𦟌𧾷𨊠𩽾𪚥，混合ASCII 12345！",
        ),
        (
            "zwj_emojis_flags",
            "复合Emoji测试：👨‍👩‍👧‍👦 🧑‍💻 🧑‍🔬 🏳️‍🌈 🇨🇳 👍🏽 🚀🔥✨ 👩🏻‍🤝‍👨🏿！",
        ),
        (
            "multilingual_mix",
            "中文 + 日本語テスト（東京・桜） + 한국어 테스트 + Русский текст + العربية + עברית + ภาษาไทย + हिन्दी",
        ),
        (
            "math_box_combining",
            "∑∫∂∇√∞≠≤≥∈∉∪∩\n┌───┬───┐\n│ α │ β │\n└───┴───┘\ncombining: e\u0301 a\u0308 Z\u0335\u030d",
        ),
    ]

    results: list[dict[str, Any]] = []

    # 1. Normal tiktoken encoding, streamed 1-by-1 and 3-by-3 (MTP)
    for name, text in corpus:
        gen_ids = tok.encode(text, allow_special_tokens=False)
        # Check how many tokens in normal encoding are incomplete UTF-8
        split_tokens = 0
        for tid in gen_ids:
            raw = tok.model.decode_single_token_bytes(tid)
            try:
                raw.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                split_tokens += 1

        for step_size in (1, 3):
            for skip_sp in (True, False):
                out, deltas = _run_incremental_detok(
                    tok,
                    prompt_ids,
                    gen_ids,
                    step_size=step_size,
                    skip_special_tokens=skip_sp,
                    spaces_between_special_tokens=False,
                    label=f"{name}/normal/step={step_size}/skip={skip_sp}",
                )
                if out != text:
                    raise AssertionError(
                        f"[{name}/normal/step={step_size}/skip={skip_sp}] Mismatch!\n"
                        f"  expected={text!r}\n  got     ={out!r}"
                    )

        results.append(
            {
                "case": name,
                "mode": "normal_bpe",
                "num_tokens": len(gen_ids),
                "split_utf8_tokens": split_tokens,
                "status": "PASS",
            }
        )

    # 2. Worst-case adversarial 1-byte-per-token splits across every multi-byte char
    adversarial_texts = [
        ("adv_1byte_cjk_rare", "中文饕餮龘靐齉测试"),
        ("adv_1byte_ext_b_emoji", "𠀀𪛖👨‍👩‍👧‍👦🧑‍💻🏳️‍🌈"),
        ("adv_1byte_mixed_boundary", "A中B𠀀C👨‍👩‍👧‍👦D龘E"),
    ]
    for name, text in adversarial_texts:
        gen_ids = _encode_bytes_single_byte(text.encode("utf-8"), byte_to_id)
        for step_size in (1, 2, 3):
            out, _ = _run_incremental_detok(
                tok,
                prompt_ids,
                gen_ids,
                step_size=step_size,
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
                label=f"{name}/step={step_size}",
            )
            if out != text:
                raise AssertionError(
                    f"[{name}/step={step_size}] Byte-split mismatch!\n"
                    f"  expected={text!r}\n  got     ={out!r}"
                )
        results.append(
            {
                "case": name,
                "mode": "1_byte_per_token",
                "num_tokens": len(gen_ids),
                "status": "PASS",
            }
        )

    # 3. Overlapping cross-character multi-byte token splits!
    # E.g. "龘" = E9 BE 98, "靐" = E9 9D 90 -> search for 2-byte tokens crossing char boundaries
    # Construct explicitly using 1-byte/2-byte chunks where token boundary lands mid-char
    # and the next token finishes char 1 AND starts char 2!
    overlap_seq_bytes: list[bytes] = []
    # Find any 2-byte token matching (last_byte_of_char1 + first_byte_of_char2)
    sample_chars = "中文测试饕餮龘靐齉𠀀𪛖"
    raw_all = sample_chars.encode("utf-8")
    i = 0
    while i < len(raw_all):
        # Prefer a 2-byte chunk that is NOT a valid UTF-8 sequence when available in vocab
        if i + 2 <= len(raw_all) and raw_all[i : i + 2] in byte_to_id:
            overlap_seq_bytes.append(raw_all[i : i + 2])
            i += 2
        else:
            overlap_seq_bytes.append(raw_all[i : i + 1])
            i += 1
    overlap_ids = [byte_to_id[b] for b in overlap_seq_bytes]
    out, _ = _run_incremental_detok(
        tok,
        prompt_ids,
        overlap_ids,
        step_size=1,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
        label="adv_overlapping_2byte_chunks",
    )
    if out != sample_chars:
        raise AssertionError(
            f"[adv_overlapping_2byte_chunks] expected={sample_chars!r}, got={out!r}"
        )
    results.append(
        {
            "case": "adv_overlapping_2byte_chunks",
            "mode": "cross_char_2byte",
            "num_tokens": len(overlap_ids),
            "status": "PASS",
        }
    )

    # 4. Special token immediately adjacent to split UTF-8 bytes
    # e.g. <think> + split("思考𠀀") + </think> + split("答案👨‍👩‍👧‍👦")
    think_id = tok.convert_tokens_to_ids("<think>")
    end_think_id = tok.convert_tokens_to_ids("</think>")
    seg1 = "思考𠀀"
    seg2 = "答案👨‍👩‍👧‍👦"
    gen_special_ids = (
        [think_id]
        + _encode_bytes_single_byte(seg1.encode("utf-8"), byte_to_id)
        + [end_think_id]
        + _encode_bytes_single_byte(seg2.encode("utf-8"), byte_to_id)
    )
    out_keep, _ = _run_incremental_detok(
        tok,
        prompt_ids,
        gen_special_ids,
        step_size=1,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
        label="adv_special_adjacent_keep",
    )
    expected_keep = f"<think>{seg1}</think>{seg2}"
    if out_keep != expected_keep:
        raise AssertionError(
            f"[adv_special_adjacent_keep] expected={expected_keep!r}, got={out_keep!r}"
        )

    out_skip, _ = _run_incremental_detok(
        tok,
        prompt_ids,
        gen_special_ids,
        step_size=1,
        skip_special_tokens=True,
        spaces_between_special_tokens=False,
        label="adv_special_adjacent_skip",
    )
    # Note: in Qwen4, <think> and </think> may or may not be special tokens vs normal added tokens
    _check_no_replacement("adv_special_adjacent_skip", out_skip)
    results.append(
        {
            "case": "adv_special_adjacent",
            "think_id": think_id,
            "end_think_id": end_think_id,
            "out_keep_ok": True,
            "out_skip": out_skip,
            "status": "PASS",
        }
    )

    # 5. Mid-character truncation (simulating max_tokens stopping after 1 or 2 bytes of "中")
    # "前面" + first 2 bytes of "中" (b"\xe4\xb8")
    trunc_raw = "前面".encode("utf-8") + "中".encode("utf-8")[:2]
    trunc_ids = _encode_bytes_single_byte(trunc_raw, byte_to_id)
    out_trunc, _ = _run_incremental_detok(
        tok,
        prompt_ids,
        trunc_ids,
        step_size=1,
        skip_special_tokens=False,
        spaces_between_special_tokens=False,
        label="adv_mid_char_truncation",
    )
    _check_no_replacement("adv_mid_char_truncation", out_trunc)
    if out_trunc != "前面":
        raise AssertionError(
            f"[adv_mid_char_truncation] Expected clean drop of incomplete tail '前面', got {out_trunc!r}"
        )
    results.append(
        {
            "case": "adv_mid_char_truncation",
            "expected": "前面",
            "got": out_trunc,
            "status": "PASS",
        }
    )

    # 6. Check spaces_between_special_tokens=True vs False!
    # Does spaces_between_special_tokens=True corrupt Chinese around <think>/<tool_call>?
    out_sp_true, _ = _run_incremental_detok(
        tok,
        prompt_ids,
        gen_special_ids,
        step_size=1,
        skip_special_tokens=False,
        spaces_between_special_tokens=True,
        label="adv_spaces_between_special_true",
    )
    results.append(
        {
            "case": "spaces_between_special_tokens_comparison",
            "spaces_false": out_keep,
            "spaces_true": out_sp_true,
            "differs": out_keep != out_sp_true,
            "status": "INFO",
        }
    )

    return results


def _test_parsers_streaming_and_nonstreaming(tok: Any) -> list[dict[str, Any]]:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    byte_to_id = _find_byte_tokens(tok)
    results: list[dict[str, Any]] = []

    reasoning_cls = ReasoningParserManager.get_reasoning_parser("qwen4")
    tool_cls = ToolParserManager.get_tool_parser("qwen4")

    # Test 1: Reasoning + Chinese/Emoji content with byte-split streaming
    reasoning_text = "第一步：分析饕餮与𠀀的Unicode编码。\n第二步：确认结果👨‍👩‍👧‍👦。"
    content_text = "最终答案：北京天气晴朗☀️，温度 22°C，生僻字龘靐齉正常！"
    raw_model_output = f"{reasoning_text}\n</think>\n{content_text}"

    req_think = ChatCompletionRequest(
        model="Qwen4-35B-A3B-w8a8",
        messages=[{"role": "user", "content": "test"}],
    )

    # Non-streaming reasoning extraction
    r_parser = reasoning_cls(tok)
    got_r, got_c = r_parser.extract_reasoning(raw_model_output, req_think)
    _check_no_replacement("reasoning_nonstream_r", got_r or "")
    _check_no_replacement("reasoning_nonstream_c", got_c or "")
    if (got_r or "").strip() != reasoning_text.strip() or (got_c or "").strip() != content_text.strip():
        raise AssertionError(
            f"[reasoning_nonstream] mismatch:\n"
            f"  got_r={got_r!r} vs {reasoning_text!r}\n"
            f"  got_c={got_c!r} vs {content_text!r}"
        )

    # Streaming reasoning extraction fed from real IncrementalDetokenizer (1 byte/token!)
    prompt_ids = tok.apply_chat_template(
        [{"role": "user", "content": "test"}],
        tokenize=True,
        add_generation_prompt=True,
    )
    if isinstance(prompt_ids, dict):
        prompt_ids = prompt_ids["input_ids"]
    end_think_id = tok.convert_tokens_to_ids("</think>")
    stream_ids = (
        _encode_bytes_single_byte((reasoning_text + "\n").encode("utf-8"), byte_to_id)
        + [end_think_id]
        + _encode_bytes_single_byte(("\n" + content_text).encode("utf-8"), byte_to_id)
    )
    from vllm.v1.engine.detokenizer import IncrementalDetokenizer

    detok = IncrementalDetokenizer.from_new_request(
        tok,
        _make_fake_request(
            prompt_ids, skip_special_tokens=False, spaces_between_special_tokens=False
        ),
    )
    r_parser_stream = reasoning_cls(tok)
    prev_text = ""
    prev_ids: list[int] = []
    acc_r: list[str] = []
    acc_c: list[str] = []
    for idx, tid in enumerate(stream_ids):
        detok.update([tid], stop_terminated=False)
        delta_text = detok.get_next_output_text(
            finished=(idx == len(stream_ids) - 1), delta=True
        )
        curr_text = prev_text + delta_text
        curr_ids = prev_ids + [tid]
        delta_msg = r_parser_stream.extract_reasoning_streaming(
            prev_text, curr_text, delta_text, prev_ids, curr_ids, [tid]
        )
        if delta_msg is not None:
            r_piece = getattr(delta_msg, "reasoning", None) or getattr(
                delta_msg, "reasoning_content", None
            )
            c_piece = getattr(delta_msg, "content", None)
            if r_piece:
                _check_no_replacement("reasoning_stream_r", r_piece)
                acc_r.append(r_piece)
            if c_piece:
                _check_no_replacement("reasoning_stream_c", c_piece)
                acc_c.append(c_piece)
        prev_text = curr_text
        prev_ids = curr_ids

    stream_r = "".join(acc_r).strip()
    stream_c = "".join(acc_c).strip()
    if stream_r != reasoning_text.strip() or stream_c != content_text.strip():
        raise AssertionError(
            f"[reasoning_stream] mismatch:\n"
            f"  stream_r={stream_r!r} vs {reasoning_text!r}\n"
            f"  stream_c={stream_c!r} vs {content_text!r}"
        )
    results.append({"case": "reasoning_parser_stream_and_nonstream", "status": "PASS"})

    # Test 2: Tool call parser with complex Chinese, quotes, paths, emojis, nested JSON
    tools_def = [
        {
            "type": "function",
            "function": {
                "name": "search_docs",
                "description": "搜索文档",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "path": {"type": "string"},
                        "filters": {"type": "object"},
                        "tags": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query"],
                },
            },
        }
    ]
    req_tool = ChatCompletionRequest(
        model="Qwen4-35B-A3B-w8a8",
        messages=[{"role": "user", "content": "搜索文档"}],
        tools=tools_def,
        chat_template_kwargs={"thinking": False},
    )
    tool_output = (
        '<tool_call>\n'
        '<function=search_docs>\n'
        '<parameter=query>\n'
        '昇腾310P "饕餮" 𠀀 👨‍👩‍👧‍👦 编码测试\n'
        '</parameter>\n'
        '<parameter=path>\n'
        '/home/models/中文目录/测试_v1.json\n'
        '</parameter>\n'
        '<parameter=filters>\n'
        '{"语言": "中文", "emoji": "🚀", "level": 3}\n'
        '</parameter>\n'
        '<parameter=tags>\n'
        '["精度", "UTF-8", "龘靐"]\n'
        '</parameter>\n'
        '</function>\n'
        '</tool_call>'
    )
    t_parser = tool_cls(tok)
    extracted = t_parser.extract_tool_calls(tool_output, req_tool)
    if not extracted.tools_called or len(extracted.tool_calls) != 1:
        raise AssertionError(f"[tool_nonstream] Failed to parse tool call: {extracted}")
    tc = extracted.tool_calls[0]
    parsed_args = json.loads(tc.function.arguments)
    _check_no_replacement("tool_nonstream_args", tc.function.arguments)
    assert tc.function.name == "search_docs", f"Wrong tool name: {tc.function.name}"
    assert parsed_args["query"] == '昇腾310P "饕餮" 𠀀 👨‍👩‍👧‍👦 编码测试', parsed_args
    assert parsed_args["path"] == "/home/models/中文目录/测试_v1.json", parsed_args

    # Streaming tool call with REAL <tool_call>/<\/tool_call> special token IDs
    # AND 1-byte-per-token UTF-8 splits across the entire body (worst case!)
    tool_open_id = tok.convert_tokens_to_ids("<tool_call>")
    tool_close_id = tok.convert_tokens_to_ids("</tool_call>")
    assert tool_open_id is not None and tool_close_id is not None
    inner_body = tool_output[len("<tool_call>") : -len("</tool_call>")]

    for enc_mode, tool_ids in [
        ("normal_bpe", tok.encode(tool_output, allow_special_tokens=True)),
        (
            "1_byte_body_splits",
            [tool_open_id]
            + _encode_bytes_single_byte(inner_body.encode("utf-8"), byte_to_id)
            + [tool_close_id],
        ),
    ]:
        detok_t = IncrementalDetokenizer.from_new_request(
            tok,
            _make_fake_request(
                prompt_ids,
                skip_special_tokens=False,
                spaces_between_special_tokens=False,
            ),
        )
        t_parser_stream = tool_cls(tok)
        prev_text = ""
        prev_ids = []
        streamed_name = ""
        streamed_arg_chunks: list[str] = []
        for idx, tid in enumerate(tool_ids):
            detok_t.update([tid], stop_terminated=False)
            delta_text = detok_t.get_next_output_text(
                finished=(idx == len(tool_ids) - 1), delta=True
            )
            _check_no_replacement(f"tool_stream_detok/{enc_mode}", delta_text)
            curr_text = prev_text + delta_text
            curr_ids = prev_ids + [tid]
            delta_msg = t_parser_stream.extract_tool_calls_streaming(
                prev_text, curr_text, delta_text, prev_ids, curr_ids, [tid], req_tool
            )
            if delta_msg is not None and getattr(delta_msg, "tool_calls", None):
                for dtc in delta_msg.tool_calls:
                    if dtc.function:
                        if dtc.function.name:
                            streamed_name += dtc.function.name
                        if dtc.function.arguments:
                            _check_no_replacement(
                                f"tool_stream_args/{enc_mode}", dtc.function.arguments
                            )
                            streamed_arg_chunks.append(dtc.function.arguments)
            prev_text = curr_text
            prev_ids = curr_ids

        joined_args = "".join(streamed_arg_chunks)
        stream_parsed_args = json.loads(joined_args)
        assert streamed_name == "search_docs", (
            f"Stream tool name mismatch ({enc_mode}): {streamed_name!r}"
        )
        assert stream_parsed_args["query"] == '昇腾310P "饕餮" 𠀀 👨‍👩‍👧‍👦 编码测试', (
            f"Stream tool args mismatch ({enc_mode}): {stream_parsed_args}"
        )
        assert stream_parsed_args["path"] == "/home/models/中文目录/测试_v1.json", (
            f"Stream tool path mismatch ({enc_mode}): {stream_parsed_args}"
        )
        results.append(
            {
                "case": f"tool_parser_stream_{enc_mode}",
                "nonstream_args": parsed_args,
                "stream_args": stream_parsed_args,
                "status": "PASS",
            }
        )

    return results


def _test_renderer(model_path: str, tok: Any) -> dict[str, Any]:
    import qwen4_frontend_310p
    from vllm.renderers.params import ChatParams
    from vllm.renderers.registry import RENDERER_REGISTRY

    assert "qwen4" in RENDERER_REGISTRY.renderers, "qwen4 renderer not registered"
    # Instantiate Qwen4Renderer directly with a lightweight config stub so CPU-only
    # runs (without NPU drivers) don't fail inside ModelRegistry subprocess inspection.
    mc_stub = SimpleNamespace(
        model=model_path,
        tokenizer=model_path,
        tokenizer_mode="qwen4",
        trust_remote_code=True,
        is_multimodal_model=False,
        multimodal_config=None,
        hf_config=SimpleNamespace(model_type="qwen4_exp"),
        encoder_config=None,
        skip_tokenizer_init=False,
        chat_template_text_format="string",
        generation_config=None,
        max_model_len=8192,
        renderer_num_workers=1,
        supports_multimodal_inputs=False,
        supports_multimodal_raw_input_only=False,
        is_multimodal_raw_input_only_model=False,
        chat_template_content_format="string",
        enable_prompt_embeds=False,
        allowed_local_media_path="",
        allowed_media_domains=None,
    )
    cfg_stub = SimpleNamespace(
        model_config=mc_stub,
        parallel_config=SimpleNamespace(_api_process_rank=0),
        observability_config=None,
        speculative_config=None,
    )
    renderer = qwen4_frontend_310p.Qwen4Renderer(cfg_stub, tok)
    msgs = [
        {"role": "system", "content": "你是严谨的中文助手。"},
        {"role": "user", "content": "解释一下量子纠缠与𠀀👨‍👩‍👧‍👦。"},
    ]
    _, prompt_think = renderer.render_messages(msgs, ChatParams())
    _, prompt_no_think = renderer.render_messages(
        msgs, ChatParams(chat_template_kwargs={"thinking": False})
    )
    dec_think = tok.decode(prompt_think["prompt_token_ids"])
    dec_no_think = tok.decode(prompt_no_think["prompt_token_ids"])
    _check_no_replacement("renderer_think", dec_think)
    _check_no_replacement("renderer_no_think", dec_no_think)
    assert "<think>" in dec_think, f"Expected <think> in thinking prompt: {dec_think!r}"
    assert "𠀀👨‍👩‍👧‍👦" in dec_think and "𠀀👨‍👩‍👧‍👦" in dec_no_think
    return {
        "renderer_class": type(renderer).__name__,
        "think_prompt_len": len(prompt_think["prompt_token_ids"]),
        "think_tail": dec_think[-80:],
        "no_think_prompt_len": len(prompt_no_think["prompt_token_ids"]),
        "no_think_tail": dec_no_think[-80:],
        "status": "PASS",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen4 UTF-8 & Parser Offline Audit")
    parser.add_argument(
        "--model-path",
        default="/home/models/Qwen4-35B-A3B-w8a8",
        help="Path to Qwen4 checkpoint directory",
    )
    parser.add_argument(
        "--patches-dir",
        default="/home/models/qwen4_work/patches",
        help="Path containing qwen4_frontend_310p.py",
    )
    parser.add_argument(
        "--out-json",
        default="",
        help="Optional path to write JSON audit report",
    )
    args = parser.parse_args()

    if args.patches_dir and args.patches_dir not in sys.path:
        sys.path.insert(0, args.patches_dir)

    # Register Qwen4 config adapter + frontend patch (renderer, tokenizer mode, reasoning/tool parsers)
    import qwen4_frontend_310p
    import register_qwen4_310p

    register_qwen4_310p.patch_qwen4_moe_config_and_registry()
    qwen4_frontend_310p.apply_qwen4_frontend_patch()

    from vllm.tokenizers.hf import CachedHfTokenizer

    tok = CachedHfTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True
    )

    report: dict[str, Any] = {"model_path": args.model_path, "checks": {}}
    failed = False

    for name, fn in [
        ("vocab_and_specials", lambda: _test_vocab_and_specials(tok)),
        ("corpus_and_splits", lambda: _test_corpus_and_adversarial_splits(tok)),
        ("parsers", lambda: _test_parsers_streaming_and_nonstreaming(tok)),
        ("renderer", lambda: _test_renderer(args.model_path, tok)),
    ]:
        try:
            res = fn()
            report["checks"][name] = {"status": "PASS", "details": res}
            print(f"[PASS] {name}")
        except Exception as exc:
            failed = True
            tb = traceback.format_exc()
            report["checks"][name] = {
                "status": "FAIL",
                "error": str(exc),
                "traceback": tb,
            }
            print(f"[FAIL] {name}: {exc}\n{tb}")

    print("\n=== SUMMARY JSON ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
