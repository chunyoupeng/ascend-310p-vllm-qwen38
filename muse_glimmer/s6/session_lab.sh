#!/usr/bin/env bash
# R2 Q6 relocation. Reserve the current stage and physical host before running.
set -euo pipefail
umask 077
lab=/home/models/muse-r2-session1223
cd "$lab/bench"
host=$(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}')
dmi=$(sudo -n sha256sum /sys/class/dmi/id/product_uuid | cut -c1-12)
case $host:$dmi in
  192.168.1.14/24:14bf87b53987|192.168.1.16/24:988fd6425089) ;;
  *) echo 'unexpected session lab identity' >&2; exit 2 ;;
esac
[[ ! -L $lab && ! -L $lab/bench ]]
check_sources() {
  (cd "$lab" && sha256sum --check --quiet - <<'SHA'
43eb00cac3baa4c40b10a73865272297a4377f6a31242244431e44c0049e60ce  engine/muse_glimmer/scripts/launch_prod_muse.sh
ba07758ae5950dacb84906e1a4b59d5dafbf0ea7aaa8fa6e3c887e3b6c557a24  engine/muse_glimmer/patches/dflash2/dflash2_muse_310p.py
5edfab34581091b5a6ce41991753b2879a3c41f46288cf06236740e8d833dd31  engine/qwen38_v2/patches/dflash2_opt_27b.py
305a36a70f5b8989cdc2a37ff514fef18765e144c51e3afa0b7663109a5f967e  engine/muse_glimmer/csrc/build/libmuse_mm.so
6165b36aad655b3dbaf71e40443020654d7fc1a1755050610bc04a804a80663e  mm-short/muse_glimmer/csrc/build/libmuse_mm.so
SHA
  )
}
case ${1:-} in
  prepare|seal)
    [[ ! -e $lab/engine-k5 ]]
    if [[ $1 == prepare ]]; then
      mkdir "$lab/engine" "$lab/evidence"
      cp -a /home/models/muse-vision-tp4-r2/{muse_glimmer,qwen38_v2,shm_hccl} "$lab/engine/"
    fi
    check_sources
    git -C "$lab/engine" apply --check "$PWD/muse_glimmer/dflash/width.patch" "$PWD/muse_glimmer/dflash/mm_short.patch"
    sha256sum muse_glimmer/{bench_session,bench_decode,bench_prefill,cooldown,client}.py \
      muse_glimmer/s6/session_{ab.py,tokens.py,lab.sh,qk.py,qk_run.py} muse_glimmer/s6/bench_hot_qk.py \
      muse_glimmer/dflash/{launch.sh,width.patch,mm_short.patch,overlap.py,overlap.patch} > "$lab/evidence/client-qk.sha256"
    ;;
  engine)
    check_sources
    sha256sum --check --quiet "$lab/evidence/client-qk.sha256"
    export MUSE_DIAG_SESSION=1 MUSE_SHORT_MM=1 MUSE_DIAG_OVERLAP=1 MUSE_DIAG_PHASES=0 MUSE_DIAG_QK=1
    exec bash muse_glimmer/dflash/launch.sh 5
    ;;
  measure|qk)
    cid=${2:?enter the actual local 12-digit container ID}
    effort=${3:?low or high}
    [[ $cid =~ ^[0-9a-f]{12}$ && $effort =~ ^(low|high)$ ]]
    sha256sum --check --quiet "$lab/evidence/client-qk.sha256"
    cmp muse_glimmer/s6/session_qk.py "$lab/engine-k5/muse_glimmer/s6/session_qk.py"
    cmp muse_glimmer/s6/bench_hot_qk.py "$lab/engine-k5/muse_glimmer/s6/bench_hot_qk.py"
    ref="$PWD/muse_glimmer/evidence/1223/decode/k5-capture.log"
    (cd "$lab/engine-k5" && grep -E '^[0-9a-f]{64}  ' "$ref" | sha256sum --check --quiet -)
    baseline="$lab/evidence/k5-$effort"
    suffix=$baseline
    if [[ $1 == qk ]]; then suffix="$baseline-qk"; fi
    set -C
    export MUSE_LAB_MAX_C=68
    {
      date -u; printf '%s %s\n' "$host" "$dmi"
      docker ps --format '{{.ID}} {{.Names}}' | grep -Fx "$cid muse-r2-dflash-k5"
      docker logs "$cid" 2>&1 | tr '\r' '\n' | grep -E 'NPU KV cache size|\[Muse DFlash graphs\]|Capturing CUDA graphs.*3/3' > "$suffix.capture"
      python3 - "$ref" "$suffix.capture" <<'PY'
import json, sys
from pathlib import Path

def graphs(file):
    marker = '[Muse DFlash graphs] '
    return sorted([json.loads(s.split(marker, 1)[1]) for s in Path(file).read_text().splitlines() if marker in s],
                  key=lambda row: row['rank'])

expected, actual = map(graphs, sys.argv[1:])
if [(r['rank'], r['width']) for r in actual] != [(i, 6) for i in range(4)] or actual != expected:
    raise SystemExit('unexpected Q6 draft capture')
PY
      ss -Hltpn 'sport = :18004' | grep -F '127.0.0.1:18004'
      [[ -z $(ss -Hnt state established '( sport = :18004 or dport = :18004 )') ]]
      curl -sf --max-time 3 http://127.0.0.1:18004/health >/dev/null
      docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$cid" | grep -E '^MUSE_(GLIMMER_PLUGINS|DFLASH2_PREFIX_HISTORY|PREFIX_CACHE_310P|PREFILL_MODE|DFLASH2_BLOCK_SIZE)='
      docker exec "$cid" test ! -e /tmp/muse-overlap.start
      docker exec "$cid" test ! -e /tmp/muse-session-tokens
      python3 -B -c 'from muse_glimmer.bench_session import snapshot,SESSION_METRICS; print(snapshot(18004, extra=SESSION_METRICS))'
    } > "$suffix.host"
    python3 -B -u - <<'PY' > "$suffix.gate"
import time
from muse_glimmer.cooldown import wait_until_cool
for _ in range(60):
    gate = wait_until_cool(timeout=5)
    print(gate)
    if gate.ready and max(gate.temperatures_c['local'].values()) <= 63:
        break
    if not gate.ready and gate.error != 'cooldown timeout':
        raise SystemExit('unhealthy or failed temperature probe')
    time.sleep(5)
else:
    raise SystemExit('first request needs all cards <=63 C')
PY
    if [[ $1 == qk ]]; then
      timeout -k 15 2400 python3 -B -u -m muse_glimmer.s6.session_qk_run --container-id "$cid" \
        --baseline "$baseline.jsonl" > "$suffix.jsonl" 2> "$suffix.err"
    else
      timeout -k 15 2700 python3 -B -u -m muse_glimmer.s6.session_ab --isolated-host hw \
        --container-id "$cid" --effort "$effort" > "$suffix.jsonl" 2> "$suffix.err"
    fi
    docker exec "$cid" test ! -e /tmp/muse-session-tokens
    python3 -B -c 'from muse_glimmer.bench_session import snapshot,SESSION_METRICS; print(snapshot(18004, extra=SESSION_METRICS))' > "$suffix.final"
    ;;
  *) echo 'Usage: session_lab.sh prepare | seal | engine | measure|qk <container-id> <low|high>' >&2; exit 2 ;;
esac
