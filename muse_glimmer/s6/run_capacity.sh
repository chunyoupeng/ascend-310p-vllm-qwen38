#!/usr/bin/env bash
# Run from C3 under timeout. Serialize B's single-host 150K check with ABC traffic.
set -euo pipefail
umask 077
client=${1:?private client directory on B}
[[ $client =~ ^/tmp/muse-vision-long14-[[:alnum:]]{6}$ ]]
[[ $(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}') == 192.168.1.16/24 ]]
root=/home/models/muse-s6-1223c
exec 9>"$root/evidence/routes.lock"
flock -n 9
ssh -nT -p 9221 -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 \
    -o UserKnownHostsFile="$root/helper-hosts" -o ServerAliveInterval=10 -o ServerAliveCountMax=3 \
    192.168.1.14 "cd $client && LAB_CONTAINER=muse-s6-1223c LAB_IP=192.168.1.14 MUSE_LAB_MAX_C=60 \
    timeout 1300 bash muse_glimmer/run_vision_lab.sh s6c-150k --lengths 150000 --tokens 2048 \
    --cases single --efforts low --capacity-only"
