#!/usr/bin/env bash
# Run from the uploaded overlay root on one isolated host. No drain or stop operations.
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")/.." && pwd)
base=/home/models/muse-s6-1221
lab=${LAB_ROOT:?set LAB_ROOT to a new /home/models/muse-s6-1223... directory}
[[ $lab =~ ^/home/models/muse-s6-1223[a-z0-9_-]+$ && ! -L $lab ]] || exit 2
export ROOT=$lab/engine CACHE=$lab/cache NAME=${NAME:-${lab##*/}}
export MUSE_WAVE_KEY=$lab/wave.key MUSE_WAVE_PORT=18164 MUSE_WAVE_TAIL_ALIGNMENT=1
export MUSE_WAVE_HOSTS=192.168.1.14,192.168.1.16,192.168.1.13 MUSE_WAVE_LIMITS=6912,6912,6912
ip_cidr=$(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}')
max_len=150528
if [[ ${LAB_RELOCATED:-0} == 1 ]]; then
  export MUSE_WAVE_HOSTS=192.168.1.15,192.168.1.14,192.168.1.16
  case $ip_cidr in
    192.168.1.15/24)
      export MUSE_WAVE_ROLE=A
      base=$src/../baseline
      export MODEL=/home/models/muse-r2-lab1223/Muse-Glimmer-1.5-30B-w8a8-310p
      export ASSISTANT=/home/models/muse-r2-lab1223/Muse-Glimmer-1.5-30B-assistant-w8a8-310p ;;
    192.168.1.14/24) export MUSE_WAVE_ROLE=B; max_len=153600 ;;
    192.168.1.16/24) export MUSE_WAVE_ROLE=C ;;
    *) echo 'Unexpected physical host' >&2; exit 2 ;;
  esac
else
  case $ip_cidr in
    192.168.1.14/24) export MUSE_WAVE_ROLE=A ;;
    192.168.1.16/24) export MUSE_WAVE_ROLE=B ;;
    192.168.1.13/24) export MUSE_WAVE_ROLE=C ;;
    *) echo 'Unexpected physical host' >&2; exit 2 ;;
  esac
fi
if [[ $1 == prepare ]]; then
  mkdir "$lab" "$ROOT"
  cp -a "$base"/{muse_glimmer,qwen38_v2,shm_hccl} "$ROOT/"
  cd "$ROOT"
  patches=("$src"/s6/{dynamic,wire,launcher,stagger_tail}.patch)
  git apply --check "${patches[@]}"
  git apply "${patches[@]}"
  mkdir muse_glimmer/s6
  cp "$src"/s6/layout.py muse_glimmer/s6/
  if [[ ${LAB_PROFILE:-0} == 1 ]]; then
    for patch in wave_profile vision recv_ahead stagger_ab chunk_trace; do
      git apply "$src/s6/$patch.patch"
    done
    if [[ ${LAB_SHIFT:-0} == 1 ]]; then
      git apply "$src/s6/shift.patch"
      git apply "$src/s6/fence_trace.patch"
    fi
    cp "$src"/s6/{wave_vision,vit_profile}.py muse_glimmer/s6/
  fi
  cp "$src"/{prefill,bench_prefill,bench_routes,bench_decode,client,cooldown,decode}.py muse_glimmer/
  python3 -B -m muse_glimmer.bench.wave_gateway --help >/dev/null
  sha256sum muse_glimmer/{csrc/wave_{schedule,runtime,wire}.py,bench/wave_gateway.py,s6/*.py,csrc/prefill_pipeline.py,scripts/launch_prod_muse.sh} > "$lab/source.sha256"
  exit 0
fi
cd "$ROOT"
sha256sum -c "$lab/source.sha256" --quiet
[[ -f $MUSE_WAVE_KEY && $(stat -c '%a:%s' "$MUSE_WAVE_KEY") == 600:32 ]] || exit 2
case $1 in
  engine)
    [[ ${ISOLATED_ROLE:-} == "$MUSE_WAVE_ROLE" && $NAME =~ ^muse-s6-1223[a-z0-9_-]+$ ]] || exit 2
    listeners=$(ss -H -lnt 'sport = :18004 or sport = :8004')
    [[ -z $listeners ]] || { echo 'Existing serving or experiment listener' >&2; exit 1; }
    forward=$(ss -H -lntp 'sport = :8000')
    if [[ -n $forward ]]; then
      # Only .14 has the original 8000 -> 8004 forwarder. Leave it in place.
      [[ $ip_cidr == 192.168.1.14/24 && $forward != *$'\n'* && $forward =~ pid=([0-9]+), ]]
      [[ $(ps -p "${BASH_REMATCH[1]}" -o args=) == 'python3 /tmp/tcp_fwd_8000_8004.py' ]]
    fi
    active=$(ss -H -nt state established 'sport = :8000 or sport = :8004 or sport = :18004')
    [[ -z $active ]] || { echo 'Outstanding serving or experiment connections' >&2; exit 1; }
    export HOST=127.0.0.1 PORT=18004 PREFIX=0 MAX_NUM_SEQS=1 RESTART_POLICY=no
    export MUSE_PREFILL_MODE=stagger MUSE_RMS_FAST=1 MUSE_OVERLAP_SWA=1 MUSE_VIT_TP_MLP=1
    export MAX_LEN=$max_len MUSE_KV_BYTES=4950000000 BATCH_TOKENS=6912
    export MUSE_STAGGER_TAIL=${MUSE_STAGGER_TAIL:-0}
    exec bash muse_glimmer/scripts/launch_prod_muse.sh ;;
  gateway)
    options=()
    if [[ ${WAVE_VISION:-0} == 1 ]]; then options+=(--vision); fi
    port=${GATEWAY_PORT:-18005}
    [[ $port =~ ^180(0[5-9]|1[0-5])$ ]] || exit 2
    exec python3 -B -u -m muse_glimmer.bench.wave_gateway "$MUSE_WAVE_ROLE" \
      --hosts ${MUSE_WAVE_HOSTS//,/ } --rows ${MUSE_WAVE_LIMITS//,/ } --key-file "$MUSE_WAVE_KEY" \
      --port "$port" "${options[@]}" ;;
  *) echo 'Usage: lab.sh prepare|engine|gateway' >&2; exit 2 ;;
esac
