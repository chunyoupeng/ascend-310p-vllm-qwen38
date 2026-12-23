#!/usr/bin/env bash
# One reviewed trial, never auto-restart after it. Run from the private bench root.
set -euo pipefail
case ${1:-} in 0|3|5|7) k=$1 ;; *) exit 2 ;; esac
case ${2:-} in low|high) effort=$2 ;; *) exit 2 ;; esac
file=${3:?output JSONL for this one group}
case $(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}') in
    192.168.1.13/24) export MUSE_LAB_MAX_C=60 ;;
    192.168.1.15/24) export MUSE_LAB_MAX_C=75 ;;
    *) exit 2 ;;
esac
[[ $(docker inspect --format '{{.State.Running}}' "muse-r2-dflash-k$k") == true ]]
[[ $(ss -Htlpn 'sport = :18004' | awk '{print $4}') == 127.0.0.1:18004 ]]
[[ -z $(ss -Htn state established 'sport = :18004') ]]
python3 -B - <<'PY'
import os, subprocess, time
from muse_glimmer.cooldown import wait_until_cool
reviewed = os.getenv('MUSE_REVIEWED_LONG') == '1'
if reviewed and (os.getenv('MUSE_LAB_MAX_C') != '60' or os.getenv('MUSE_LONG_DIAG') == '1'):
    raise SystemExit('reviewed trial must be uninstrumented and on the strict gate')
for _ in range(30 if reviewed else 1):
    sample = wait_until_cool(timeout=6 if reviewed else 600)
    print(sample, flush=True)
    if not sample.ready:
        raise SystemExit('cooldown failed')
    if max(sample.temperatures_c['local'].values()) <= (52 if reviewed else 63):
        break
    time.sleep(10)
else:
    raise SystemExit('not cold enough for another isolated long request')
for board in sample.temperatures_c['local']:
    check = subprocess.check_output(['npu-smi','info','-t','health','-i',str(board),'-c','0'],text=True,timeout=5)
    fields = dict(tuple(x.strip() for x in line.split(':',1)) for line in check.splitlines() if ':' in line)
    print(board, fields, flush=True)
    if fields.get('Health Status') != 'OK' or fields.get('Error Code') != 'NA':
        raise SystemExit('board health requires inspection')
PY
if [[ ${MUSE_LONG_DIAG:-0} == 1 ]]; then
    [[ $effort == low && ! -e $file && $MUSE_LAB_MAX_C == 60 ]]
    bash muse_glimmer/dflash/diagnose.sh "$k" long >"$file" &
else
    docker exec "muse-r2-dflash-k$k" bash -c 'test ! -e /tmp/muse-session-tokens && test ! -e /tmp/muse-overlap.start'
    python3 -B -m muse_glimmer.dflash.next_round "$file" "$k" "$effort" &
fi
trial=$!
# Read-only sampling while the one request is in flight. Never issue another POST.
for i in {1..360}; do
    if ! kill -0 "$trial" 2>/dev/null; then break; fi
    date -u
    if [[ ${MUSE_REVIEWED_LONG:-0} == 1 ]]; then
        if ! timeout 5 npu-smi info | python3 -B -c '
import sys
from muse_glimmer.cooldown import parse_temperatures
text = sys.stdin.read()
print(*[s for s in text.splitlines() if "310P3" in s], sep="\n", flush=True)
raise SystemExit(max(parse_temperatures(text).values()) > 80)'; then
            echo 'Health or temperature guard tripped; closing only this client.' >&2
            kill -TERM "$trial" 2>/dev/null || true
            wait "$trial" || true
            for j in {1..20}; do
                if curl -m 2 -fsS http://127.0.0.1:18004/metrics | awk '/^vllm:num_requests_(running|waiting)\{/ {n++; s+=$NF} END{exit !(n==2 && s==0)}'; then
                    echo 'running=waiting=0 after stop' >&2; exit 3
                fi
                sleep 1
            done
            echo 'Queue cleanup not confirmed' >&2; exit 4
        fi
        sleep 2
    else
        timeout 5 npu-smi info | grep 310P3
        sleep 10
    fi
done
wait "$trial"
date -u
timeout 5 npu-smi info | grep 310P3
for board in 0 96 32768 32896; do
    echo "board=$board"
    timeout 5 npu-smi info -t health -i "$board" -c 0
done
