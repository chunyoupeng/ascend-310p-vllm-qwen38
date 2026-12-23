#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Loopback-only functional probes for run_muse_eager_310p.sh, no raw reasoning log."""

import argparse
import base64
import json
import struct
import time
import urllib.error
import urllib.request
import zlib

URL = "http://127.0.0.1:18004/v1/chat/completions"
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a given city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def image_prompt():
    """Generate a white PNG with a solid red rectangle, no network or Pillow."""

    def chunk(tag, data):
        crc = struct.pack(">I", zlib.crc32(tag + data))
        return struct.pack(">I", len(data)) + tag + data + crc

    width, height = 336, 224
    rows = []
    for y in range(height):
        pixels = b"".join(
            b"\xff\0\0" if 50 < x < 286 and 38 < y < 186 else b"\xff" * 3
            for x in range(width)
        )
        rows.append(b"\0" + pixels)
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")
    url = "data:image/png;base64," + base64.b64encode(png).decode()
    return [
        {"type": "image_url", "image_url": {"url": url}},
        {
            "type": "text",
            "text": "What color is the large rectangle in the center? Reply with a single English word.",
        },
    ]


def probe(name, prompt, **kwargs):
    body = {
        "model": "Muse-Glimmer-1.5-30B",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "chat_template_kwargs": {"reasoning_effort": "low"},
        "max_tokens": 160,
        **kwargs,
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=600) as response:
            out = json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode()) from exc
    elapsed = time.monotonic() - start
    choice = out["choices"][0]
    msg = choice["message"]
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    text = (msg.get("content") or "").strip()
    calls = msg.get("tool_calls") or []
    if name == "tool":
        fn = calls[0]["function"] if calls else {}
        ok = (
            fn.get("name") == "get_weather"
            and json.loads(fn["arguments"]).get("city") == "Paris"
        )
    elif name == "image":
        ok = text.casefold().rstrip(".") == "red"
    elif name == "window":
        ok = text == "719834" and out["usage"]["prompt_tokens"] > 2048
    else:
        ok = text == "95"
    ok = ok and choice["finish_reason"] in ("stop", "tool_calls")
    print(
        json.dumps(
            {
                "probe": name,
                "ok": ok,
                "seconds": round(elapsed, 3),
                "usage": out["usage"],
                "finish": choice["finish_reason"],
                "reasoning_chars": len(reasoning),
                "tool_calls": len(calls),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return ok, bool(reasoning)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--short", action="store_true", help="Skip >2048 token probe")
    parser.add_argument(
        "--image", action="store_true", help="Require the full vision tower"
    )
    parser.add_argument(
        "--window-lines",
        type=int,
        default=410,
        help="410 for 3861 tokens; 3550 for 32121 tokens with the released template",
    )
    args = parser.parse_args()
    checks = [
        probe("zh", "请计算 37+58，答案只输出阿拉伯数字。"),
        probe(
            "tool",
            "Use the get_weather tool to get the current weather in Paris.",
            tools=[TOOL],
            tool_choice="auto",
        ),
    ]
    if args.image:
        checks.append(probe("image", image_prompt(), max_tokens=128))
    if not args.short:
        checks.append(
            probe(
                "window",
                "Remember the reference number 719834.\n"
                + "This sample does not change the reference number.\n"
                * args.window_lines
                + "\nWhat is the reference number? Output just the digits.",
            )
        )
    if not all(ok for ok, _ in checks) or not any(
        has_reasoning for _, has_reasoning in checks
    ):
        raise SystemExit("Failed content, tool-call or reasoning-field checks")


if __name__ == "__main__":
    main()
