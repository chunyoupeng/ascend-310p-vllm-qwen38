#!/usr/bin/env bash
# Reusable sync + Ascend C++ build + launch + quality/TPS verifier for Qwen4-35B-A3B on Ascend 310P3.
#
# Usage:
#   bash qwen4/scripts/deploy_and_verify_310p.sh <ssh_host> [--port 8004] [--num-spec 3] [--shm-v5] [--skip-bench]
set -euo pipefail

HOST="${1:?Usage: $0 <ssh_host> [--port 8004] [--num-spec 3] [--shm-v5] [--skip-bench]}"
shift || true

PORT="8004"
NUM_SPEC="3"
ENABLE_MTP="1"
MAX_MODEL_LEN="131072"
GPU_MEMORY_UTILIZATION="0.90"
KV_CACHE_MEMORY="5376M"
USE_SHM_V5="1"
SHM_HCCL_STATS="0"
ONLINE_W8A8="shared_expert,gdn,qsa"
DRAFT_LM_HEAD_W8A8="1"
PREFILL_OPT="1"
SHARDED_SAMPLING="1"
SKIP_BENCH="0"
CLEAR_COMPILE_CACHE="1"
CONTAINER_NAME="qwen4-35b-a3b-310p"

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --num-spec) NUM_SPEC="$2"; shift 2 ;;
    --max-model-len) MAX_MODEL_LEN="$2"; shift 2 ;;
    --gpu-util) GPU_MEMORY_UTILIZATION="$2"; shift 2 ;;
    --kv-cache-memory) KV_CACHE_MEMORY="$2"; shift 2 ;;
    --no-mtp) ENABLE_MTP="0"; shift ;;
    --shm-v4) USE_SHM_V5="0"; shift ;;
    --shm-v5) USE_SHM_V5="1"; shift ;;
    --shm-stats) SHM_HCCL_STATS="1"; shift ;;
    --online-w8a8) ONLINE_W8A8="$2"; shift 2 ;;
    --keep-cache) CLEAR_COMPILE_CACHE="0"; shift ;;
    --skip-bench) SKIP_BENCH="1"; shift ;;
    --container) CONTAINER_NAME="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE="quay.io/ascend/vllm-ascend:v0.34.0rc1-310p"

echo "=== [1/4] Syncing qwen4/ and shm_hccl_v7.cpp to ${HOST} ==="
SYNC_TGZ="/tmp/qwen4_deploy_sync_${HOST}_$$.tgz"
trap 'rm -f "${SYNC_TGZ}"' EXIT
COPYFILE_DISABLE=1 tar -C "${REPO_ROOT}/qwen4" \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='*.so' \
  -czf "${SYNC_TGZ}" csrc infra patches scripts tests README.md
scp -q "${SYNC_TGZ}" "${HOST}:/tmp/qwen4_deploy_sync.tgz"
if [ -f "${REPO_ROOT}/shm_hccl/shm_hccl_v7.cpp" ]; then
  scp -q "${REPO_ROOT}/shm_hccl/shm_hccl_v7.cpp" "${HOST}:/home/models/shm_hccl/shm_hccl_v7.cpp"
fi
if [ -f "${REPO_ROOT}/shm_hccl/shm_hccl_v6.cpp" ]; then
  scp -q "${REPO_ROOT}/shm_hccl/shm_hccl_v6.cpp" "${HOST}:/home/models/shm_hccl/shm_hccl_v6.cpp"
fi
if [ -f "${REPO_ROOT}/shm_hccl/shm_hccl_v034_patch.py" ]; then
  scp -q "${REPO_ROOT}/shm_hccl/shm_hccl_v034_patch.py" "${HOST}:/home/models/shm_hccl/shm_hccl_v034_patch.py"
fi
ssh "${HOST}" "
  set -euo pipefail
  mkdir -p /home/models/qwen4_work /home/models/shm_hccl
  docker run --rm -v /home/models/qwen4_work:/w ${IMAGE} rm -rf /w/patches/__pycache__ /w/tests/__pycache__ /w/scripts/__pycache__
  tar -C /home/models/qwen4_work -xzf /tmp/qwen4_deploy_sync.tgz
"

echo "=== [2/4] Building all Ascend C++ (dav-m200) kernels & libshm_hccl_v7.so on ${HOST} ==="
ssh "${HOST}" "
  set -euo pipefail
  docker run --rm -v /home/models:/home/models ${IMAGE} bash -c '
    bash /home/models/qwen4_work/csrc/build_all_310p.sh
    TORCH_NPU_LIB=/usr/local/python3.12.13/lib/python3.12/site-packages/torch_npu/lib
    for ver in v7 v6; do
      if [ -f /home/models/shm_hccl/shm_hccl_\${ver}.cpp ]; then
        g++ -O3 -march=armv8.2-a+fp16 -fopenmp -fPIC -shared /home/models/shm_hccl/shm_hccl_\${ver}.cpp -o /home/models/shm_hccl/libshm_hccl_\${ver}.so \
          -I/usr/local/Ascend/ascend-toolkit/latest/include \
          -L/usr/local/Ascend/ascend-toolkit/latest/lib64 -lascendcl \
          -L\"\${TORCH_NPU_LIB}\" -Wl,-rpath,\"\${TORCH_NPU_LIB}\" -ltorch_npu -lpthread
      fi
    done
  '
"

SHM_LIB="/home/models/shm_hccl/libshm_hccl_v4.so"
if [ "${USE_SHM_V5}" = "1" ]; then
  SHM_LIB="/home/models/shm_hccl/libshm_hccl_v7.so"
fi

echo "=== [3/4] Launching ${CONTAINER_NAME} on ${HOST}:${PORT} (MTP=${ENABLE_MTP} K=${NUM_SPEC} SHM=${SHM_LIB}) ==="
ssh "${HOST}" "
  set -euo pipefail
  if [ '${CLEAR_COMPILE_CACHE}' = '1' ]; then
    docker run --rm -v /home/models/.vllm_cache:/c ${IMAGE} rm -rf /c/torch_compile_cache
  fi
  PORT='${PORT}' \
  CONTAINER_NAME='${CONTAINER_NAME}' \
  MAX_MODEL_LEN='${MAX_MODEL_LEN}' \
  GPU_MEMORY_UTILIZATION='${GPU_MEMORY_UTILIZATION}' \
  KV_CACHE_MEMORY='${KV_CACHE_MEMORY}' \
  ENFORCE_EAGER=0 \
  ENABLE_MTP='${ENABLE_MTP}' \
  NUM_SPEC='${NUM_SPEC}' \
  SHM_LIB='${SHM_LIB}' \
  QWEN4_ONLINE_W8A8_TARGETS='${ONLINE_W8A8}' \
  QWEN4_DRAFT_LM_HEAD_W8A8='${DRAFT_LM_HEAD_W8A8}' \
  QWEN4_PREFILL_OPT_310P='${PREFILL_OPT}' \
  QWEN4_SHARDED_SAMPLING='${SHARDED_SAMPLING}' \
  bash /home/models/qwen4_work/scripts/run_qwen4_35b_a3b_310p.sh
"

echo "=== [4/4] Waiting for ${HOST}:${PORT}/health ==="
ssh -o ServerAliveInterval=15 -o ServerAliveCountMax=60 "${HOST}" "
  set -euo pipefail
  for i in \$(seq 1 180); do
    if curl -sf http://127.0.0.1:${PORT}/health >/dev/null 2>&1; then
      echo \"READY on ${HOST}:${PORT} at iter \${i}\"
      break
    fi
    st=\$(docker inspect -f '{{.State.Running}}' '${CONTAINER_NAME}' 2>/dev/null || echo false)
    if [ \"\$st\" != 'true' ]; then
      echo 'ERROR: container exited!' >&2
      docker logs --tail 80 '${CONTAINER_NAME}' >&2
      exit 1
    fi
    sleep 4
  done
  echo '--- CPU Affinity ---'
  for p in \$(pgrep -f 'VLLM::Worker_TP'); do echo -n \"PID \$p: \"; taskset -cp \$p; done
"

if [ "${SKIP_BENCH}" = "0" ]; then
  echo "=== Running smoke_test_qwen4.py + bench_mtp_ljsan1.py on ${HOST}:${PORT} ==="
  ssh "${HOST}" "
    set -euo pipefail
    python3 /home/models/qwen4_work/scripts/smoke_test_qwen4.py --base-url http://127.0.0.1:${PORT}
    python3 /home/models/qwen4_work/tests/bench_mtp_ljsan1.py --base-url http://127.0.0.1:${PORT}/v1 --out-json /tmp/qwen4_verify_${HOST}.json
  "
fi
