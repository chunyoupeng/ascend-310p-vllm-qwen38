#!/usr/bin/env bash
# Idle .15 only. No model, no router, no host networking. Run from an isolated upload root.
set -euo pipefail
umask 077
[[ $(ip -o -4 addr show dev enp125s0f3 scope global | awk '{print $4}') == 192.168.1.15/24 ]]
[[ $(sudo -n sha256sum /sys/class/dmi/id/product_uuid | cut -c1-12) == fb2b7deff9e5 ]]
containers=$(docker ps -q)
[[ -z $containers && ! -e libcomm_muse.so && ! -e start.npu ]]
npu-smi info > start.npu
[[ $(grep -c 'No running processes found in NPU' start.npu) == 4 ]]
if [[ -n ${SHM_GRAPH_WIDTH:-} ]]; then
  [[ $SHM_GRAPH_WIDTH =~ ^[468]$ ]]
  MUSE_LAB_MAX_C=60 python3 -B -m muse_glimmer.cooldown --timeout 480
fi
export MUSE_LAB_MAX_C=68
python3 -B -m muse_glimmer.cooldown --timeout 45
src=/home/models/muse-r2-lab1223/engine/muse_glimmer/csrc/build
cp "$src/libcomm_muse.so" .
sha256sum libcomm_muse.so "$src"/shm/shm_hccl_v{7,8}.cpp muse_glimmer/dflash/bench_shm.py
[[ $(sha256sum libcomm_muse.so | cut -c1-64) == a3b3b6e189f4cbe35071262a497aa1797e93617baebb53d65ee303e503246e86 ]]
docker run --rm --network none --hostname localhost --shm-size=4g --name muse-shm-graph1223 \
  --device /dev/davinci0 --device /dev/davinci2 --device /dev/davinci4 --device /dev/davinci6 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v "$PWD:/lab:ro" -w /tmp -e PYTHONDONTWRITEBYTECODE=1 -e MUSE_LAB_MAX_C -e SHM_GRAPH_WIDTH \
  -e OMP_DYNAMIC=FALSE -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=10 -e TASK_QUEUE_ENABLE=1 \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-310p bash -ec '
    export PYTHONPATH="/lab:${PYTHONPATH:-}"
    exec timeout -k 8 360 torchrun --nnodes=1 --master-addr=127.0.0.1 --master-port=29500 \
      --rdzv-id="graph-muse-$$" --nproc-per-node=4 -m muse_glimmer.dflash.bench_shm'
