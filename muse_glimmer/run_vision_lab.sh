#!/usr/bin/env bash
# Run in a private copy on the isolated TP4 host, after draining other traffic.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
: "${LAB_CONTAINER:?name of the isolated engine}" "${LAB_IP:?verified private IPv4 address}"
case "$LAB_CONTAINER" in muse-r2-lab*|muse-r2-dflash-k7|muse-s6-1223*) ;; *) exit 2 ;; esac
[[ $(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}') == "$LAB_IP/24" ]]
[[ $(docker inspect -f '{{.State.Running}}' "$LAB_CONTAINER") == true ]]
mkdir "$1"
out=$1
shift
unset MUSE_CAPACITY_VERIFIED
if [[ " $* " == *' --capacity-guard '* ]]; then
  [[ $LAB_CONTAINER == muse-r2-lab-long204800 && $LAB_IP == 192.168.1.16 && ${MUSE_LAB_MAX_C:-} == 68 ]]
  python3 -B -m muse_glimmer.s6.capacity_check > "$out/verified-engine.json"
  export MUSE_CAPACITY_VERIFIED=1
fi
for ((i=0; i<80; ++i)); do
  if curl -fs --max-time 2 http://127.0.0.1:18004/health >/dev/null; then break; fi
  [[ $(docker inspect -f '{{.State.Running}}' "$LAB_CONTAINER") == true ]]
  sleep 5
done
curl -fs --max-time 2 http://127.0.0.1:18004/health >/dev/null
[[ $(ss -H -lnt 'sport = :18004' | awk '{print $4}') == 127.0.0.1:18004 ]]
[[ -z $(ss -H -nt state established 'sport = :18004') ]]
python3 -B - <<'PY'
from muse_glimmer.bench_vision import snapshot, EXTRA, QUERIES, CACHED
snapshot(18004, extra=(*EXTRA, QUERIES, CACHED))
PY
start=$(date -u +%FT%T.%NZ)
printf '%s %s %s\n' "$LAB_CONTAINER" "$LAB_IP" "$start" > "$out/host.txt"
result=timing
monitor=''
thermal() {
  date -u +%FT%T.%NZ
  timeout 5 npu-smi info | grep '310P3'
}
collect() {
  if [[ -n $monitor ]]; then
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    thermal >> "$out/thermal.log" || echo 'temperature probe failed' >> "$out/thermal.log"
  fi
  docker logs -t --since "$start" "$LAB_CONTAINER" 2>&1 | grep -F '[Muse ViT timing]' > "$out/vision.log" || true
  if [[ ${MUSE_CAPACITY_VERIFIED:-0} == 1 ]]; then
    docker logs -t --since "$start" "$LAB_CONTAINER" 2>&1 | grep -F '[Muse capacity' > "$out/guard.log" || true
  fi
}
trap collect EXIT
if [[ " $* " == *' --capacity-only '* ]]; then
  result=capacity
  (for ((i=0; i<420; ++i)); do thermal; sleep 10; done) > "$out/thermal.log" &
  monitor=$!
fi
python3 -B -m muse_glimmer.bench_vision --isolated-host "$(hostname)" --port 18004 \
  --model Muse-Glimmer-1.5-30B --screenshot muse_glimmer/fixtures/screen.png --ocr 735842 \
  --chart muse_glimmer/fixtures/chart.png --label South --rounds 3 "$@" > "$out/$result.jsonl"
