#!/usr/bin/env bash
# Only explicitly isolated hosts. First release the TP4 and stop routed traffic.
set -euo pipefail
case ${1:-} in 0|3|5|7) k=$1 ;; *) echo 'usage: launch.sh 0|3|5|7' >&2; exit 2 ;; esac
lab=/home/models/muse-r2-lab1223
ip_cidr=$(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}')
case $ip_cidr in
  192.168.1.15/24) weights=$lab ;;
  192.168.1.13/24) weights=/home/models ;;
  192.168.1.14/24|192.168.1.16/24) weights=/home/models; lab=/home/models/muse-r2-session1223 ;;
  *) exit 2 ;;
esac
listeners=$(ss -H -lnt 'sport = :18004 or sport = :8004')
[[ -z $listeners ]] || { echo 'Existing serving or experiment listener' >&2; exit 1; }
forward=$(ss -H -lntp 'sport = :8000')
if [[ -n $forward ]]; then
  # The original .14 forwarder is not an experimental backend. Never stop it.
  [[ $ip_cidr == 192.168.1.14/24 && $forward != *$'\n'* && $forward =~ pid=([0-9]+), ]] || exit 1
  [[ $(ps -p "${BASH_REMATCH[1]}" -o args=) == 'python3 /tmp/tcp_fwd_8000_8004.py' ]] || exit 1
fi
active=$(ss -H -nt state established 'sport = :8000 or sport = :8004 or sport = :18004')
[[ -z $active ]] || { echo 'Outstanding serving or experiment connections' >&2; exit 1; }
[[ $(npu-smi info | grep -c 'No running processes found in NPU') == 4 ]] || exit 1
export NAME="muse-r2-dflash-k$k" CACHE="$lab/cache-k$k" ROOT="$lab/engine-k$k"
export HOST=127.0.0.1 PORT=18004 RESTART_POLICY=no
export MODEL="$weights/Muse-Glimmer-1.5-30B-w8a8-310p"
export ASSISTANT="$weights/Muse-Glimmer-1.5-30B-assistant-w8a8-310p"
export MAX_LEN=172032 MUSE_KV_BYTES=5200000000 BATCH_TOKENS=4096 MAX_NUM_SEQS=4
export MUSE_DFLASH2_BLOCK_SIZE=$((k+1)) PREFIX=1 MUSE_VECTOR_POLICY=norm
export ENABLE_VISION=1 MUSE_VIT_TP_MLP=1 MM_VIDEO_LIMIT=0
export MUSE_PREFILL_MODE=stagger MUSE_RMS_FAST=1 MUSE_OVERLAP_SWA=1
patch=$(realpath "$(dirname "$0")/width.patch")
mkdir "$ROOT"
cp -a "$lab/engine/." "$ROOT/"
cd "$ROOT"
git apply --check "$patch"
git apply "$patch"
if [[ ${MUSE_DIAG_OVERLAP:-0} == 1 ]]; then
  git apply "${patch%/*}/overlap.patch"
  cp "${patch%/*}/overlap.py" muse_glimmer/patches/dflash2/
fi
if [[ ${MUSE_SHORT_MM:-0} == 1 ]]; then
  git apply "${patch%/*}/mm_short.patch"
  cp "$lab/mm-short/muse_glimmer/csrc/build/libmuse_mm.so" muse_glimmer/csrc/build/
fi
plugins=''
if [[ ${MUSE_DIAG_SESSION:-0} == 1 ]]; then
  mkdir -p muse_glimmer/s6
  cp "${patch%/*}/../s6/session_tokens.py" muse_glimmer/s6/
  plugins+=",muse_glimmer.s6.session_tokens"
fi
if [[ ${MUSE_DIAG_QK:-0} == 1 ]]; then
  mkdir -p muse_glimmer/s6
  cp "${patch%/*}/../s6/"{session_qk,bench_hot_qk}.py muse_glimmer/s6/
  cp "${patch%/*}/../cooldown.py" muse_glimmer/
  plugins+=",muse_glimmer.s6.session_qk"
fi
if [[ ${MUSE_DIAG_PHASES:-0} == 1 ]]; then
  mkdir -p muse_glimmer/dflash
  cp "${patch%/*}/phases.py" muse_glimmer/dflash/
  plugins+=",muse_glimmer.dflash.phases"
fi
if [[ -n $plugins ]]; then
  python3 - "$plugins" <<'PY'
import sys
from pathlib import Path
p = Path('muse_glimmer/scripts/launch_prod_muse.sh')
source = p.read_text()
anchor = 'PLUGINS+=",muse_kv_310p"'
if source.count(anchor) != 1:
    raise ValueError('unexpected R2 plugin list')
p.write_text(source.replace(anchor, anchor + f'\n  PLUGINS+="{sys.argv[1]}"'))
PY
fi
exec bash muse_glimmer/scripts/launch_prod_muse.sh
