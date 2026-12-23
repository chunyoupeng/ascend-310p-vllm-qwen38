#!/usr/bin/env bash
# Execute under timeout on C. Keep both metrics forwards and all three log streams alive together.
set -euo pipefail
umask 077
log=${1:?new combined wave log}
helper=${2:?helper container}
decoder=${3:?decoder container}
[[ $helper =~ ^muse-s6-1223[a-z0-9_-]+$ && $decoder =~ ^muse-s6-1223[a-z0-9_-]+$ ]]
peers=(192.168.1.14:19004 192.168.1.16:19005)
ssh_opts=()
decoder_ip=192.168.1.13
if [[ ${LAB_RELOCATED:-0} == 1 ]]; then
  peers=(192.168.1.15:19004 192.168.1.14:19005)
  decoder_ip=192.168.1.16
  ssh_opts=(-o "UserKnownHostsFile=${MUSE_LAB_KNOWN_HOSTS:?verified helper public keys required}")
fi
[[ $(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}') == "$decoder_ip/24" ]]
set -C
: > "$log"
set +C
pids=()
trap 'for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done' EXIT
trap 'exit 143' TERM INT
# O_APPEND, single grep write per record. Do not persist prompts or unrelated engine logs.
keep='\[Muse (wave|vision|ViT timing|chunk|fence)\] '
docker logs --follow --tail 0 "$decoder" > >(grep --line-buffered -E "$keep" >> "$log") 2>&1 &
pids+=("$!")
for endpoint in "${peers[@]}"; do
  ssh -nT "${ssh_opts[@]}" -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 -o ExitOnForwardFailure=yes \
      -o ServerAliveInterval=10 -o ServerAliveCountMax=2 -p 9221 \
      -L "127.0.0.1:${endpoint#*:}:127.0.0.1:18004" "${endpoint%:*}" \
      "docker logs --follow --tail 0 $helper 2>&1" > >(grep --line-buffered -E "$keep" >> "$log") &
  pids+=("$!")
done
wait -n
exit 1
