#!/usr/bin/env bash
# Run under timeout 1200 from the lab bench root. Instrument exactly one isolated request.
set -euo pipefail
case ${1:-} in 3|5|7) k=$1 ;; *) exit 2 ;; esac
case ${2:-retrieval} in
    retrieval) task=retrieval; out=k$k-overlap.jsonl; limit=68 ;;
    long) task=long; out=k$k-overlap-long.jsonl; limit=60 ;;
    phases) task=phases; out=k$k-phases.log; limit=60 ;;
    *) exit 2 ;;
esac
[[ ! -e $out ]]
name=muse-r2-dflash-k$k
[[ " $(hostname -I) " == *' 192.168.1.13 '* ]]
for i in {1..180}; do
    [[ $(docker inspect --format '{{.State.Running}}' "$name") == true ]]
    if curl -m 2 -fs http://127.0.0.1:18004/health >/dev/null; then break; fi
    sleep 4
done
curl -m 2 -fsS http://127.0.0.1:18004/health >/dev/null
[[ $(ss -Htlpn 'sport = :18004' | awk '{print $4}') == 127.0.0.1:18004 ]]
[[ -z $(ss -Htn state established 'sport = :18004') ]]
docker exec "$name" bash -c 'test ! -e /tmp/muse-session-tokens && test ! -e /tmp/muse-overlap.start && test ! -e /tmp/muse-decode-phases'
if [[ $task == phases ]]; then
    since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    trap 'docker exec "$name" unlink /tmp/muse-decode-phases' EXIT
    docker exec "$name" touch /tmp/muse-decode-phases
    MUSE_LAB_MAX_C=$limit python3 -B -m muse_glimmer.dflash.quality "$k" retrieval high
    docker logs --since "$since" "$name" 2>&1 | grep -F '[Muse decode phase] ' >"$out"
    exit 0
fi
if [[ $task == long ]] && docker exec "$name" test -s /tmp/muse-overlap.jsonl; then
    [[ $(docker exec "$name" sha256sum /tmp/muse-overlap.jsonl | cut -d' ' -f1) == $(sha256sum "k$k-overlap.jsonl" | cut -d' ' -f1) ]]
    docker exec "$name" mv -n /tmp/muse-overlap.jsonl /tmp/muse-overlap.retrieval.jsonl
fi
docker exec "$name" test ! -e /tmp/muse-overlap.jsonl
trap 'docker exec "$name" unlink /tmp/muse-overlap.start' EXIT
docker exec "$name" touch /tmp/muse-overlap.start
MUSE_LAB_MAX_C=$limit python3 -B -m muse_glimmer.dflash.quality "$k" "$task" low
docker exec "$name" test -s /tmp/muse-overlap.jsonl
docker cp "$name:/tmp/muse-overlap.jsonl" "$out"
