#!/usr/bin/env bash
# Fast pull quay.io/ascend/vllm-ascend:v0.34.0rc1-310p on ljsan2 (ARM64 / Atlas 300I Pro).
# Primary mirror: quay.nju.edu.cn (~26+ MB/s single stream from ljsan2, zero auth overhead).
# Fallback: direct quay.io (cdn01.quay.io Akamai S3 presigned URLs) with 24-connection
# chunked Range prefetch into containerd's content store, then docker pull + docker tag.
set -euo pipefail

TAG="${TAG:-v0.34.0rc1-310p}"
IMAGE_TARGET="quay.io/ascend/vllm-ascend:${TAG}"
IMAGE_NJU="quay.nju.edu.cn/ascend/vllm-ascend:${TAG}"
SUDO_PASS="${SUDO_PASS:-}"

run_sudo() {
    if [ -n "$SUDO_PASS" ]; then
        printf '%s\n' "$SUDO_PASS" | sudo -S "$@"
    elif docker info >/dev/null 2>&1 && [ "$1" = "docker" ]; then
        "$@"
    else
        sudo "$@"
    fi
}

echo "=== [1/2] Pulling ${IMAGE_NJU} ==="
if run_sudo docker pull "${IMAGE_NJU}"; then
    echo "=== [2/2] Tagging ${IMAGE_NJU} -> ${IMAGE_TARGET} ==="
    run_sudo docker tag "${IMAGE_NJU}" "${IMAGE_TARGET}"
    echo "PULL_IMAGE_310P_COMPLETE: ${IMAGE_TARGET}"
    exit 0
fi

echo "=== NJU mirror failed; falling back to direct quay.io multi-connection blob prefetch ==="
BLOB_TMP_DIR="${BLOB_TMP_DIR:-/home/models/qwen4_work/blobs}"
WORKERS="${WORKERS:-24}"
mkdir -p "$BLOB_TMP_DIR"

python3 - "$TAG" "$BLOB_TMP_DIR" "$WORKERS" "$SUDO_PASS" <<'PYEOF'
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

tag = sys.argv[1]
tmp_dir = sys.argv[2]
workers = int(sys.argv[3])
sudo_pass = sys.argv[4]
blob_store = "/var/lib/containerd/io.containerd.content.v1.content/blobs/sha256"
CHUNK = 16 * 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


no_redir = urllib.request.build_opener(NoRedirect)


def fetch_manifest():
    url = f"https://quay.io/v2/ascend/vllm-ascend/manifests/{tag}"
    req = urllib.request.Request(
        url,
        headers={
            "Accept": (
                "application/vnd.docker.distribution.manifest.list.v2+json, "
                "application/vnd.oci.image.index.v1+json, "
                "application/vnd.docker.distribution.manifest.v2+json"
            )
        },
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        mf = json.loads(r.read())
    if "manifests" in mf:
        for m in mf["manifests"]:
            if m.get("platform", {}).get("architecture") == "arm64":
                d = m["digest"]
                req2 = urllib.request.Request(
                    f"https://quay.io/v2/ascend/vllm-ascend/manifests/{d}",
                    headers={"Accept": m["mediaType"]},
                )
                with urllib.request.urlopen(req2, timeout=30) as r2:
                    mf = json.loads(r2.read())
                break
    return mf


def resolve_cdn_url(digest):
    url = f"https://quay.io/v2/ascend/vllm-ascend/blobs/{digest}"
    req = urllib.request.Request(url, method="GET")
    try:
        r = no_redir.open(req, timeout=30)
        r.close()
        return url
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
            return e.headers["Location"]
        raise


def download_blob(digest, expected_size):
    h = digest.split(":")[1]
    out_path = os.path.join(tmp_dir, f"{h}.blob")
    state_path = os.path.join(tmp_dir, f"{h}.parts")
    n_chunks = (expected_size + CHUNK - 1) // CHUNK
    if not os.path.exists(out_path) or os.path.getsize(out_path) != expected_size:
        with open(out_path, "wb") as f:
            f.truncate(expected_size)
    done_set = set(json.load(open(state_path))) if os.path.exists(state_path) else set()
    todo = [i for i in range(n_chunks) if i not in done_set]
    if todo:
        holder = [resolve_cdn_url(digest), time.time()]
        t0 = time.time()
        got = [0]

        def dl_chunk(idx):
            s = idx * CHUNK
            e = min(expected_size - 1, s + CHUNK - 1)
            need = e - s + 1
            for att in range(10):
                try:
                    if time.time() - holder[1] > 300:
                        holder[0] = resolve_cdn_url(digest)
                        holder[1] = time.time()
                    req = urllib.request.Request(holder[0], headers={"Range": f"bytes={s}-{e}"})
                    buf = bytearray()
                    with urllib.request.urlopen(req, timeout=45) as r:
                        while len(buf) < need:
                            b = r.read(256 * 1024)
                            if not b:
                                break
                            buf.extend(b)
                    if len(buf) == need:
                        with open(out_path, "r+b") as f:
                            f.seek(s)
                            f.write(buf)
                        return idx, need
                except Exception:
                    if att in (2, 5):
                        holder[0] = resolve_cdn_url(digest)
                        holder[1] = time.time()
                    time.sleep(1 + att * 0.5)
            raise RuntimeError(f"chunk {idx} failed")

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(dl_chunk, i): i for i in todo}
            last = time.time()
            for fut in concurrent.futures.as_completed(futs):
                idx, n = fut.result()
                done_set.add(idx)
                got[0] += n
                if time.time() - last >= 10 or len(done_set) == n_chunks:
                    dt = max(0.1, time.time() - t0)
                    print(f"  {h[:12]}: {len(done_set)}/{n_chunks} @ {got[0]/dt/1e6:.1f} MB/s", flush=True)
                    json.dump(sorted(done_set), open(state_path, "w"))
                    last = time.time()

    hasher = hashlib.sha256()
    with open(out_path, "rb") as f:
        while b := f.read(8 * 1024 * 1024):
            hasher.update(b)
    if hasher.hexdigest() != h:
        raise RuntimeError(f"SHA256 mismatch for {h}")
    dest = os.path.join(blob_store, h)
    def run_sudo(cmd_args):
        if sudo_pass:
            subprocess.run(["sudo", "-S", *cmd_args], input=f"{sudo_pass}\n", text=True, check=True)
        else:
            subprocess.run(["sudo", *cmd_args], check=True)

    run_sudo(["mv", out_path, dest])
    run_sudo(["chmod", "444", dest])
    if os.path.exists(state_path):
        os.remove(state_path)


mf = fetch_manifest()
if sudo_pass:
    existing = set(
        subprocess.run(
            ["sudo", "-S", "ls", blob_store], input=f"{sudo_pass}\n", text=True, capture_output=True, check=True
        ).stdout.split()
    )
else:
    existing = set(subprocess.check_output(["sudo", "ls", blob_store], text=True).split())
for l in sorted(mf["layers"], key=lambda x: x["size"], reverse=True):
    if l["size"] >= 50 * 1024 * 1024 and l["digest"].split(":")[1] not in existing:
        download_blob(l["digest"], l["size"])
PYEOF

run_sudo docker pull "${IMAGE_TARGET}"
rm -rf "$BLOB_TMP_DIR"
echo "PULL_IMAGE_310P_COMPLETE: ${IMAGE_TARGET}"
