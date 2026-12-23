# SPDX-License-Identifier: Apache-2.0
"""Specialize the repository's v12 SHM source in a private build directory."""

from pathlib import Path
import re
import sys


def prepare(out: Path):
    source = Path(__file__).resolve().parents[2] / "shm_hccl"
    if source == out.resolve():
        raise ValueError("Refusing to modify the SHM source tree")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("shm_hccl_v7.cpp", "shm_hccl_v8.cpp", "test_v8_pipe.cpp"):
        code = (source / name).read_text()
        # Replace whole decimal literals, including C++ unsigned long suffixes.
        code = re.sub(r"\b5120(?=UL\b|\b)", "6656", code)
        code = re.sub(r"\b10240\b", "13312", code)
        if name == "shm_hccl_v7.cpp":
            key = "#define LARGE_SLOT_BYTES (20UL * 1024UL * 1024UL)"
            if code.count(key) != 1 or "numel % 6656UL" not in code:
                raise ValueError("Incompatible SHM dispatch or slot layout")
            # FP16[4096,6656] spans exactly two 26 MiB halves. Keep 512 KiB
            # pinned decode slots: 32x6656x2 = 416 KiB, 64 rows use ring.
            code = code.replace(key, key.replace("20UL", "26UL"))
        if name == "shm_hccl_v8.cpp":
            # 52 MiB is divisible by 32 tiles x 4 ranks x 32 KiB.
            code += """
static_assert(kPipeBytes == 4096UL * 6656 * 2);
static_assert(kPipeBytes == 2 * LARGE_SLOT_BYTES);
static_assert(SMALL_SLOT_BYTES >= 32UL * 6656 * 2);
"""
            code = code.replace("kBlock = 64UL * 1024", "kBlock = 32UL * 1024")
        (out / name).write_text(code)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
