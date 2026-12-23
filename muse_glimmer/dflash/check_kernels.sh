#!/usr/bin/env bash
# Functional validation, not a performance run. Requires explicitly released ljsan3.
set -euo pipefail
lab=/home/models/muse-r2-lab1223
[[ " $(hostname -I) " == *' 192.168.1.15 '* ]]
[[ -z $(docker ps -q) ]]
[[ $(npu-smi info | grep -c 'No running processes found in NPU') == 4 ]]
MUSE_LAB_MAX_C=68 python3 -B -m muse_glimmer.cooldown --timeout 180
docker run --rm --network none --name muse-r2-kernel-check \
  --device /dev/davinci0 --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v "$lab/mm-short:/lab:ro" -v "$lab/block/muse_glimmer/csrc:/block:ro" \
  -v "$lab/bench/qwen38_v2/tests/check_v6_block_kernel.py:/check_block.py:ro" \
  -e PYTHONDONTWRITEBYTECODE=1 -e MUSE_TEST_NPU=1 -w /tmp --entrypoint bash \
  quay.io/ascend/vllm-ascend:v0.34.0rc1-310p -c '
    set -eu
    export PYTHONPATH="/lab:${PYTHONPATH:-}"
    python3 -B /check_block.py /block/libdflash2_muse_ascendc_310p.so /block/libdflash2_muse_block_310p.so --device 0
    python3 -B -m pytest -p no:cacheprovider -qx /lab/muse_glimmer/tests/test_muse_kernels.py -k test_mm
  '
