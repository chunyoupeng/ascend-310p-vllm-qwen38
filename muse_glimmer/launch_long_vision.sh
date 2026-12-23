#!/usr/bin/env bash
# Dedicated TP4 capacity lab. No service stops, no changes to the reference R2 tree.
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
lab=/home/models/muse-vision-long1223
base=/home/models/muse-vision-tp4-r2
export ROOT=$lab/engine CACHE=$lab/cache
export HOST=127.0.0.1 PORT=18004 NAME=muse-r2-lab-long204800 RESTART_POLICY=no
[[ $(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}') == 192.168.1.16/24 ]]
launcher=$ROOT/muse_glimmer/scripts/launch_prod_muse.sh
original=43eb00cac3baa4c40b10a73865272297a4377f6a31242244431e44c0049e60ce
if [[ ${1:-} == prepare ]]; then
  echo "$original  $base/muse_glimmer/scripts/launch_prod_muse.sh" | sha256sum --check --quiet
  mkdir "$lab" "$ROOT" "$CACHE"
  cp -a "$base"/{muse_glimmer,qwen38_v2,shm_hccl} "$ROOT/"
  mkdir "$ROOT/muse_glimmer/s6"
  exit 0
fi
[[ -d $ROOT && ! -L $ROOT && ! -L $lab && -z $(docker ps -aq --filter "name=^/${NAME}$") ]]
if [[ ${1:-} == install ]]; then
  echo "$original  $launcher" | sha256sum --check --quiet
  cp "$src"/s6/{capacity_guard,vit_profile}.py "$ROOT/muse_glimmer/s6/"
  cp "$src/cooldown.py" "$ROOT/muse_glimmer/"
  python3 - "$launcher" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
source = p.read_text()
plugins = 'PLUGINS+=",muse_kv_310p"'
flag = '-e MUSE_PREFIX_CACHE_310P="$PREFIX"'
if source.count(plugins) != 1 or source.count(flag) != 1 or '--no-async-scheduling' not in source:
    raise ValueError('unexpected R2 launcher')
p.write_text(source.replace(plugins, plugins + '\n  PLUGINS+=",muse_glimmer.s6.vit_profile,muse_glimmer.s6.capacity_guard"')
                   .replace(flag, '-e MUSE_LAB_MAX_C=68 ' + flag))
PY
  bash -n "$launcher"
  sha256sum "$launcher" "$ROOT"/muse_glimmer/{s6/*.py,cooldown.py} > "$lab/guard.sha256"
  exit 0
fi
[[ ${1:-} == engine && -z $(docker ps -q) ]]
sha256sum --check --quiet "$lab/guard.sha256"
[[ -z $(ss -H -lnt 'sport = :8000 or sport = :8004 or sport = :18004') ]]
[[ -z $(ss -H -nt state established 'sport = :8000 or sport = :8004 or sport = :18004') ]]
[[ -z ${MUSE_WAVE_ROLE:-} && -z ${MUSE_PROFILE_4K:-} ]]
export MAX_LEN=204800 MUSE_KV_BYTES=6100000000 BATCH_TOKENS=4096 MAX_NUM_SEQS=1
export MUSE_DFLASH2_BLOCK_SIZE=8 PREFIX=0 MUSE_VECTOR_POLICY=norm
export ENABLE_VISION=1 MUSE_VIT_TP_MLP=1 MM_VIDEO_LIMIT=0
export MUSE_PREFILL_MODE=stagger MUSE_RMS_FAST=1 MUSE_OVERLAP_SWA=1
exec bash "$launcher"
