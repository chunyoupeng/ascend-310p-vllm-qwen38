#!/usr/bin/env bash
# Run in the lab bench root under a bounded outer `timeout`, after launch.sh.
set -euo pipefail
case ${1:-} in 0|3|5|7) k=$1 ;; *) exit 2 ;; esac
name=muse-r2-dflash-k$k
[[ " $(hostname -I) " == *' 192.168.1.15 '* ]]
for i in {1..270}; do
    [[ $(docker inspect --format '{{.State.Running}}' "$name") == true ]]
    if curl --max-time 2 -fs http://127.0.0.1:18004/health >/dev/null; then break; fi
    sleep 4
done
curl --max-time 2 -fsS http://127.0.0.1:18004/health >/dev/null
[[ $(ss -Htlpn 'sport = :18004' | awk '{print $4}') == 127.0.0.1:18004 ]]
[[ -z $(ss -Htn state established 'sport = :18004') ]]
python3 -B -m muse_glimmer.bench_decode --isolated-host "$(hostname)" \
    --model Muse-Glimmer-1.5-30B --port 18004 --prompt 13849 --tokens 4096 \
    --width "$k" --cases long --efforts low high --rounds 3
