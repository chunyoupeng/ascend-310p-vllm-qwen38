#!/usr/bin/env bash
# Launch only a disposable copy of the R2 TP4 profile; never stop or replace an engine.
set -euo pipefail
lab=${LAB_ROOT:?set LAB_ROOT to the private experiment directory}
export ROOT="$lab/engine" NAME="muse-r2-lab1223" CACHE="$lab/cache"
export HOST=127.0.0.1 PORT=18004 RESTART_POLICY=no
[[ "$lab" == /home/models/muse-r2-lab1223 && ! -L "$ROOT" && -d "$ROOT" ]]
[[ -z "$(ss -Htlpn 'sport = :18004')" && -z "$(docker ps -aq --filter "name=^/${NAME}$")" ]]
case "${1:-base}" in
  base) ;;
  session_profile|vit_profile)
    [[ -s "$ROOT/muse_glimmer/s6/$1.py" ]]
    python3 - "$ROOT/muse_glimmer/scripts/launch_prod_muse.sh" "$1" <<'PY'
import sys
from pathlib import Path
path = Path(sys.argv[1])
source = path.read_text()
marker = 'PLUGINS+=",muse_kv_310p"'
if source.count(marker) != 1 or 'muse_glimmer.s6.' in source:
    raise ValueError('expected an unmodified R2 launcher')
path.write_text(source.replace(marker, marker + '\n  PLUGINS+=",muse_glimmer.s6.' + sys.argv[2] + '"'))
PY
    ;;
  *) exit 2 ;;
esac
exec bash "$ROOT/muse_glimmer/scripts/launch_stagger_r2.sh"
