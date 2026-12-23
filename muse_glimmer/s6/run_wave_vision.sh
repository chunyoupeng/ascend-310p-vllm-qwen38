#!/usr/bin/env bash
# Run under timeout from the private vision client root on C. Do not launch engines.
set -euo pipefail
umask 077
case "${1:-}" in timing) mode=() ;; quality) mode=(--quality-only) ;; *) exit 2 ;; esac
case "${2:-}" in low|high) ;; *) exit 2 ;; esac
out=${3:?new private evidence directory}
root=/home/models/muse-s6-1223b/evidence
a=192.168.1.14 b=192.168.1.16 c=192.168.1.13
if [[ ${LAB_RELOCATED:-0} == 1 ]]; then
  root=/home/models/muse-s6-1223c/evidence
  a=192.168.1.15 b=192.168.1.14 c=192.168.1.16
  export MUSE_LAB_KNOWN_HOSTS=/home/models/muse-s6-1223c/helper-hosts
fi
port=${GATEWAY_PORT:-18009}
case "$port" in
  18009) ;;
  18014) [[ $c == 192.168.1.16 ]]; mode+=(--helper-page-shift 2 2) ;;
  *) exit 2 ;;
esac
[[ $(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}') == "$c/24" ]]
exec 9>"$root/routes.lock"
flock -n 9
mkdir "$out"
for p in 18004 "$port" 19004 19005; do
  curl -fsS --max-time 4 "http://127.0.0.1:$p/health" >/dev/null
done
offset=$(stat -c %s "$root/wave.log")
trap 'tail -c "+$((offset+1))" "$root/wave.log" > "$out/wave.log"' EXIT
MUSE_LAB_MAX_C=68 python3 -B -u -m muse_glimmer.bench_wave_vision --isolated-host hw \
  --port 18004 --gateway "$port" --helper "$a" --helper-port 19004 \
  --helper "$b" --helper-port 19005 --log "$root/wave.log" \
  --model Muse-Glimmer-1.5-30B --page 128 --lengths 20000 --efforts "$2" --rounds 3 \
  "${mode[@]}" >"$out/$1.jsonl"
