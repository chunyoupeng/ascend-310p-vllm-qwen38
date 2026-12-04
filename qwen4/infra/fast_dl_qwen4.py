#!/usr/bin/env python3
"""Multi-connection resumable downloader for Qwen/Qwen4-35B-A3B-FP8 on ljsan2.

Defaults to ModelScope (`modelscope.cn`, ~9+ MB/s per stream on ljsan2) with
optional fallback to `hf-mirror.com`. Uses 16 MB Range chunks with <=16 worker
threads (respecting CPU/IO caps on ljsan2), per-file `.parts` resume checkpoints,
and exact file size (+ optional SHA256) verification.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CHUNK_SIZE = 16 * 1024 * 1024  # 16 MB work-stealing chunks
SMALL_FILE_THRESHOLD = 32 * 1024 * 1024
USER_AGENT = "Mozilla/5.0 (X11; Linux aarch64) fast_dl_qwen4/1.0"


def fetch_modelscope_files(repo: str, revision: str = "master") -> list[dict]:
    url = (
        f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files"
        f"?Revision={urllib.parse.quote(revision)}&Recursive=True"
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
    if data.get("Code") != 200:
        raise RuntimeError(f"ModelScope API error: {data}")
    files = []
    for f in data["Data"]["Files"]:
        if f.get("Type") != "blob":
            continue
        rel = f["Path"]
        dl_url = (
            f"https://www.modelscope.cn/models/{repo}/resolve/{revision}/"
            + urllib.parse.quote(rel, safe="/")
        )
        files.append(
            {
                "path": rel,
                "size": int(f["Size"]),
                "sha256": f.get("Sha256") or "",
                "url": dl_url,
            }
        )
    return files


def fetch_hfmirror_files(repo: str, revision: str = "main") -> list[dict]:
    url = f"https://hf-mirror.com/api/models/{repo}/tree/{revision}?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as r:
        items = json.loads(r.read())
    files = []
    for it in items:
        if it.get("type") != "file":
            continue
        rel = it["path"]
        size = int(it.get("lfs", {}).get("size", it.get("size", 0)))
        sha256 = it.get("lfs", {}).get("oid", "")
        dl_url = (
            f"https://hf-mirror.com/{repo}/resolve/{revision}/"
            + urllib.parse.quote(rel, safe="/")
        )
        files.append({"path": rel, "size": size, "sha256": sha256, "url": dl_url})
    return files


def verify_sha256(path: Path, expected: str) -> bool:
    if not expected or len(expected) != 64:
        return True
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest().lower() == expected.lower()


def download_small_file(entry: dict, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    expected = entry["size"]
    if out_path.exists() and out_path.stat().st_size == expected and expected > 0:
        return 0
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    for attempt in range(6):
        try:
            req = urllib.request.Request(entry["url"], headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp_path, "wb") as f:
                while True:
                    b = r.read(256 * 1024)
                    if not b:
                        break
                    f.write(b)
            if expected == 0 or tmp_path.stat().st_size == expected:
                tmp_path.replace(out_path)
                return out_path.stat().st_size
        except Exception as e:
            if attempt == 5:
                raise RuntimeError(f"Failed small file {entry['path']}: {e}") from e
            time.sleep(1.0 + attempt)
    return 0


def download_large_file(
    entry: dict,
    out_path: Path,
    workers: int,
    verify_hash: bool,
) -> tuple[int, float]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = entry["size"]
    state_path = Path(str(out_path) + ".parts")

    # Already complete?
    if out_path.exists() and not state_path.exists() and out_path.stat().st_size == total:
        if not verify_hash or verify_sha256(out_path, entry["sha256"]):
            return 0, 0.0

    n_chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE
    if not out_path.exists() or out_path.stat().st_size != total:
        with open(out_path, "wb") as f:
            f.truncate(total)
        if state_path.exists():
            state_path.unlink()

    done_set: set[int] = set()
    if state_path.exists():
        try:
            done_set = set(json.load(open(state_path)))
        except Exception:
            done_set = set()

    todo = [i for i in range(n_chunks) if i not in done_set]
    if not todo:
        if verify_hash and not verify_sha256(out_path, entry["sha256"]):
            out_path.unlink(missing_ok=True)
            state_path.unlink(missing_ok=True)
            raise RuntimeError(f"SHA256 mismatch on {entry['path']}")
        state_path.unlink(missing_ok=True)
        return 0, 0.0

    t0 = time.time()
    got_bytes = [0]
    url = entry["url"]

    def dl_chunk(idx: int) -> tuple[int, int]:
        start = idx * CHUNK_SIZE
        end = min(total - 1, start + CHUNK_SIZE - 1)
        need = end - start + 1
        for attempt in range(10):
            try:
                req = urllib.request.Request(
                    url,
                    headers={
                        "User-Agent": USER_AGENT,
                        "Range": f"bytes={start}-{end}",
                    },
                )
                buf = bytearray()
                with urllib.request.urlopen(req, timeout=45) as r:
                    if r.status not in (200, 206):
                        raise RuntimeError(f"HTTP {r.status}")
                    while len(buf) < need:
                        b = r.read(256 * 1024)
                        if not b:
                            break
                        buf.extend(b)
                if len(buf) == need:
                    with open(out_path, "r+b") as f:
                        f.seek(start)
                        f.write(buf)
                    return idx, need
            except Exception as e:
                if attempt == 9:
                    raise RuntimeError(f"chunk {idx} of {entry['path']} failed: {e}") from e
                time.sleep(1.0 + attempt * 0.6)
        raise RuntimeError(f"chunk {idx} of {entry['path']} failed")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(dl_chunk, i): i for i in todo}
        last_save = time.time()
        for fut in concurrent.futures.as_completed(futs):
            idx, n = fut.result()
            done_set.add(idx)
            got_bytes[0] += n
            if time.time() - last_save >= 5.0 or len(done_set) == n_chunks:
                with open(state_path, "w") as sf:
                    json.dump(sorted(done_set), sf)
                last_save = time.time()

    dt = max(0.01, time.time() - t0)
    if verify_hash and entry["sha256"]:
        if not verify_sha256(out_path, entry["sha256"]):
            out_path.unlink(missing_ok=True)
            state_path.unlink(missing_ok=True)
            raise RuntimeError(f"SHA256 verification failed for {entry['path']}")

    state_path.unlink(missing_ok=True)
    return got_bytes[0], dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast multi-connection downloader for Qwen4-35B-A3B-FP8.")
    parser.add_argument("--repo", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--out", default="/home/models/Qwen4-35B-A3B-FP8")
    parser.add_argument("--source", choices=("modelscope", "hf-mirror"), default="modelscope")
    parser.add_argument("--workers", type=int, default=16, help="Max concurrent connections (capped at 16)")
    parser.add_argument("--verify-sha256", action="store_true", help="Verify SHA256 for large files after download")
    parser.add_argument("--only-shards", default="", help="Optional comma-separated substring filter (e.g. 00032,00033)")
    args = parser.parse_args()

    workers = max(1, min(16, args.workers))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching file list for {args.repo} from {args.source}...", flush=True)
    if args.source == "modelscope":
        files = fetch_modelscope_files(args.repo)
    else:
        files = fetch_hfmirror_files(args.repo)

    if args.only_shards:
        filters = [s.strip() for s in args.only_shards.split(",") if s.strip()]
        files = [f for f in files if any(flt in f["path"] for flt in filters)]

    small = [f for f in files if f["size"] < SMALL_FILE_THRESHOLD]
    large = sorted([f for f in files if f["size"] >= SMALL_FILE_THRESHOLD], key=lambda x: x["path"])
    total_bytes = sum(f["size"] for f in files)
    print(
        f"Found {len(files)} files ({len(small)} small, {len(large)} large), "
        f"total={total_bytes/1e9:.2f} GB, workers={workers}",
        flush=True,
    )

    t_start = time.time()
    # 1. Small files in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, workers)) as ex:
        futs = {ex.submit(download_small_file, e, out_dir / e["path"]): e for e in small}
        small_dl = 0
        for fut in concurrent.futures.as_completed(futs):
            small_dl += fut.result()
    print(f"Small files ready ({len(small)} files, downloaded {small_dl/1e6:.1f} MB)", flush=True)

    # 2. Large files sequentially, each using `workers` Range connections
    cum_dl = 0
    for idx, entry in enumerate(large, 1):
        out_path = out_dir / entry["path"]
        got, dt = download_large_file(entry, out_path, workers=workers, verify_hash=args.verify_sha256)
        cum_dl += got
        if got == 0:
            print(f"  [{idx:2d}/{len(large)}] SKIP (complete) {entry['path']} ({entry['size']/1e9:.2f} GB)", flush=True)
        else:
            mbps = got / dt / 1e6
            avg_mbps = cum_dl / max(0.1, time.time() - t_start) / 1e6
            print(
                f"  [{idx:2d}/{len(large)}] DONE {entry['path']} ({got/1e9:.2f} GB in {dt:.1f}s @ {mbps:.1f} MB/s, avg={avg_mbps:.1f} MB/s)",
                flush=True,
            )

    print(
        f"ALL_DOWNLOADS_COMPLETE: {len(files)} files in {time.time() - t_start:.1f}s "
        f"(downloaded {cum_dl/1e9:.2f} GB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
