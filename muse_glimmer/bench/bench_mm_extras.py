# SPDX-License-Identifier: Apache-2.0
"""Optional MM checks for 5-frame temporal padding and multiple image grids.

Requires --limit-mm-per-prompt '{"image":2,"video":{"count":1,"num_frames":8}}'.
Run ``python -m muse_glimmer.bench.bench_mm_extras`` on a client with ffmpeg,
or provide a pre-encoded fixture from make_short_video_frames(5) via --video5.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from pathlib import Path

from muse_glimmer.bench import bench_muse_vs_qwen38 as bench


def _image(width, height, text, color):
    canvas = bench._RGBCanvas(width, height, bg=(255, 255, 255))
    canvas.draw_text(
        (width - 60 * len(text)) // 2, height // 2 - 35, text, scale=10, color=color
    )
    uri = bench._b64_data_uri(canvas.to_png_bytes(), "image/png")
    return {"type": "image_url", "image_url": {"url": uri}}


def run_extra_cases(url, model, options, video5: bytes):
    cases = [
        (
            "odd_video_5frames_mp4",
            [
                {
                    "type": "video_url",
                    "video_url": {"url": bench._b64_data_uri(video5, "video/mp4")},
                }
            ],
            (
                "Watch this video. State the first and last zone numbers of the moving square, "
                "in temporal order. Answer with just two digits separated by a comma."
            ),
            r"1\s*,\s*4",
        ),
        (
            "multi_image_2res_ocr",
            [
                _image(560, 420, "RED-42", (204, 20, 20)),
                _image(700, 490, "BLUE-99", (18, 42, 205)),
            ],
            "Transcribe the text of each image in order. Output only the two labels, separated by a comma.",
            r"RED-42\s*,\s*BLUE-99",
        ),
    ]
    rows = []
    for case, media, question, pattern in cases:
        response = bench.stream_chat(
            url,
            model,
            [{"role": "user", "content": [*media, {"type": "text", "text": question}]}],
            max_tokens=256,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            extra_body=options,
        )
        visible = response["content"].strip()
        rows.append(
            {
                "case": case,
                "passed": bool(
                    re.fullmatch(pattern, visible) and not response["framing_leaks"]
                ),
                "ttft_s": bench._rounded(response["ttft_first_content_s"]),
                "prompt_tokens": response["prompt_tokens"],
                "sample_output": visible[:220],
                "framing_leaks": response["framing_leaks"],
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video5", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:18004")
    parser.add_argument("--model", default="Muse-Glimmer-1.5-30B")
    args = parser.parse_args()
    if args.video5:
        clip = args.video5.read_bytes()
    else:
        encoded = bench.try_encode_frames_to_mp4_b64(bench.make_short_video_frames(5))
        if not encoded:
            parser.error("provide --video5 or install ffmpeg with libx264")
        clip = base64.b64decode(encoded)
    options = {"chat_template_kwargs": {"reasoning_effort": "low"}}
    rows = run_extra_cases(args.url, args.model, options, clip)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return int(not all(row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
