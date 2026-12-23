#!/usr/bin/env bash
# Run under an external timeout on the isolated C host after all three health checks pass.
set -euo pipefail
umask 077
if [[ $# -lt 4 ]]; then echo 'Usage: run_abc.sh paired|wave PORT low|high LENGTH...' >&2; exit 2; fi
case $1 in paired) selection=() ;; wave) selection=(--wave-only) ;; *) exit 2 ;; esac
shift_args=()
case $2 in
  18005) st=0; rx=0 ;;
  18006) st=1; rx=0 ;;
  18007) st=1; rx=1 ;;
  18008) st=0; rx=1 ;;
  18011) st=1; rx=0; shift_args=(--helper-page-shift 5 0) ;;
  18012) st=1; rx=0; shift_args=(--helper-page-shift 8 0) ;;
  18013) st=0; rx=0; shift_args=(--helper-page-shift 2 2) ;;
  *) exit 2 ;;
esac
port=$2 effort=$3
shift 3
root=${LAB_ROOT:?set LAB_ROOT to the isolated S6 directory}
a=192.168.1.14 b=192.168.1.16 c=192.168.1.13 reserved=192.168.1.15
if [[ ${LAB_RELOCATED:-0} == 1 ]]; then
  a=192.168.1.15 b=192.168.1.14 c=192.168.1.16 reserved=192.168.1.13
  export MUSE_LAB_KNOWN_HOSTS=$root/helper-hosts
fi
[[ $root =~ ^/home/models/muse-s6-1223[a-z0-9_-]+$ && $(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}') == "$c/24" ]]
cd "$root/${MEASUREMENTS:-measurements}"
exec 9>"$root/evidence/routes.lock"
flock -n 9
for p in 18004 19004 19005 "$port"; do
  curl --max-time 4 -fsS "http://127.0.0.1:$p/health" >/dev/null
done
exec python3 -B -u -m muse_glimmer.bench_routes --isolated-host hw --reserved "$reserved" \
  --helper "$a" --helper-port 19004 --helper "$b" --helper-port 19005 \
  --port 18004 --gateway "$port" --page 128 --tail-alignment 1 --log "$root/evidence/wave.log" \
  --expect-stagger-tail "$st" --expect-recv-ahead "$rx" "${selection[@]}" "${shift_args[@]}" \
  --model Muse-Glimmer-1.5-30B --lengths "$@" --efforts "$effort" --rounds 3
