#!/usr/bin/env bash
# CPU only. Safe to run while another container holds an NPU lock.
set -euo pipefail
ROOT=${ROOT:-/home/models/minicpm_o55_work}
IMAGE=${IMAGE:-quay.io/ascend/vllm-ascend:v0.34.0rc1-310p}
docker run --rm --network none --user "$(id -u):$(id -g)" -v /home/models:/home/models \
  -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e HOME=/tmp -w "$ROOT" "$IMAGE" python -u -m minicpm_o55.infra.quantize_minicpm_o55_w8a8 "$@"
