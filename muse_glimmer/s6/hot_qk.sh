#!/usr/bin/env bash
# Run from an isolated overlay root only after the owner has released ljsan1 TP4.
set -euo pipefail
[[ $PWD == /tmp/muse-hot-qk-* && ! -L muse_glimmer ]]
[[ $(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}') == 192.168.1.13/24 ]]
[[ -z $(docker ps -q) && $(npu-smi info | grep -c 'No running processes found in NPU') == 4 ]]
source_py=/home/models/muse-r2-lab1223/engine/muse_glimmer/patches/muse_glimmer_310p.py
[[ $(sha256sum "$source_py" | cut -d' ' -f1) == e3d55e7e569d0f102d7ced2dd76b2f29fca0a31b17408b2ec95990fdb8b1c389 ]]
export MUSE_LAB_MAX_C=68
python3 -B -m muse_glimmer.cooldown --timeout 120
# All four devices stay visible for the same in-container health/temperature guard.
# Only device 0 is initialized by the kernels. No weights or serving sockets.
docker run --rm --network none --hostname localhost --name muse-hot-qk-1223 \
  --device /dev/davinci0 --device /dev/davinci2 --device /dev/davinci4 --device /dev/davinci6 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v "$PWD/muse_glimmer:/lab/muse_glimmer:ro" -v "$source_py:/overlay.py:ro" \
  -e MUSE_LAB_MAX_C=68 -e OMP_NUM_THREADS=1 -e TASK_QUEUE_ENABLE=1 \
  -w /tmp --entrypoint bash quay.io/ascend/vllm-ascend:v0.34.0rc1-310p -ec '
    export PYTHONPATH="/lab:${PYTHONPATH:-}"
    exec timeout -k 5 300 python3 -B -u -m muse_glimmer.s6.bench_hot_qk "$@"
  ' -- "$@"
