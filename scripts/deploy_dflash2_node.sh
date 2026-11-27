#!/usr/bin/env bash
# Reusable single-command deployer for Qwen3.8-27B + DFlash2 + SHMv4 + GDNv2 + FusedSampler on Ascend 310P nodes.
#
# Usage:
#   bash scripts/deploy_dflash2_node.sh <ssh_host> [--port 8000] [--no-launch] [--prof]
#
# Examples:
#   bash scripts/deploy_dflash2_node.sh ljsan2 --port 8001 --no-launch
#   bash scripts/deploy_dflash2_node.sh ljsan2 --port 8000
#   bash scripts/deploy_dflash2_node.sh ljsan3 --port 8000   # requires /home/models/Qwen3.8-27B-DFlash2 on target
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <ssh_host> [--port 8000] [--no-launch] [--prof] [--gpu-mem-util 0.85] [--kv-mem BYTES] [--max-batch-toks N]" >&2
  exit 2
fi

HOST="$1"
shift

PORT="8000"
LAUNCH="1"
PROF="0"
GPU_MEM_UTIL=""
KV_MEM=""
MAX_BATCH_TOKS=""
IMAGE="${IMAGE:-quay.io/ascend/vllm-ascend:v0.23.0.post1-310p}"

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --no-launch) LAUNCH="0"; shift ;;
    --prof) PROF="1"; shift ;;
    --gpu-mem-util) GPU_MEM_UTIL="$2"; shift 2 ;;
    --kv-mem) KV_MEM="$2"; shift 2 ;;
    --max-batch-toks) MAX_BATCH_TOKS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHM_LOCAL="${REPO_DIR}/shm_hccl"
SCRIPTS_LOCAL="${REPO_DIR}/scripts"

echo "[1/4] Syncing patch modules & scripts to ${HOST}:/home/models/ ..."
ssh "${HOST}" 'mkdir -p /home/models/shm_hccl && sudo -n chown -R "$(id -un):$(id -gn)" /home/models/shm_hccl 2>/dev/null || true'

scp -pq \
  "${SHM_LOCAL}/cpu_binding_310p.py" \
  "${SHM_LOCAL}/dflash2_310p.py" \
  "${SHM_LOCAL}/model_runner_310p_v3.py" \
  "${SHM_LOCAL}/sampler_310p_v3.py" \
  "${SHM_LOCAL}/npu_communicator.py" \
  "${SHM_LOCAL}/patch_distributed.py" \
  "${SHM_LOCAL}/llm_base_proposer_v2.py" \
  "${SHM_LOCAL}/vocab_parallel_embedding_310p.py" \
  "${SHM_LOCAL}/layernorm_310p.py" \
  "${SHM_LOCAL}/modelslim_config_310p.py" \
  "${SHM_LOCAL}/w8a8_dynamic_310p.py" \
  "${SHM_LOCAL}/chunk_gated_delta_rule_310p.py" \
  "${SHM_LOCAL}/fused_gdn_gating_310p.py" \
  "${SHM_LOCAL}/gdn_310_v2.py" \
  "${SHM_LOCAL}/patch_mamba_utils_310p_v2.py" \
  "${SHM_LOCAL}/shm_hccl_v4.cpp" \
  "${SHM_LOCAL}/build_shm.sh" \
  "${HOST}:/home/models/shm_hccl/"

scp -pq \
  "${SCRIPTS_LOCAL}/s1_gdn_w8a8_dflash2.sh" \
  "${SCRIPTS_LOCAL}/bench_suite.py" \
  "${SCRIPTS_LOCAL}/verify_quality_and_perf.py" \
  "${SCRIPTS_LOCAL}/bench_20k.py" \
  "${HOST}:/home/models/"

ssh "${HOST}" 'chmod +x /home/models/s1_gdn_w8a8_dflash2.sh /home/models/bench_suite.py /home/models/verify_quality_and_perf.py /home/models/bench_20k.py /home/models/shm_hccl/build_shm.sh'

echo "[2/4] Ensuring libshm_hccl_v4.so is compiled on ${HOST} ..."
ssh "${HOST}" "
if [ ! -f /home/models/shm_hccl/libshm_hccl_v4.so ] || [ /home/models/shm_hccl/shm_hccl_v4.cpp -nt /home/models/shm_hccl/libshm_hccl_v4.so ]; then
  docker run --rm --entrypoint bash -v /home/models/shm_hccl:/work ${IMAGE} \
    /work/build_shm.sh /work/shm_hccl_v4.cpp /work/libshm_hccl_v4.so
else
  echo 'libshm_hccl_v4.so is up to date.'
fi
"

echo "[3/4] Checking DFlash2 checkpoint on ${HOST} ..."
ssh "${HOST}" 'test -f /home/models/Qwen3.8-27B-DFlash2/model.safetensors && test -f /home/models/Qwen3.8-27B-DFlash2/config.json' || {
  echo "ERROR: /home/models/Qwen3.8-27B-DFlash2 not found on ${HOST}. Copy from ljsan2:/home/models/Qwen3.8-27B-DFlash2 first." >&2
  exit 1
}

if [ "${LAUNCH}" = "0" ]; then
  echo "[4/4] --no-launch specified; sync & build complete."
  exit 0
fi

CONTAINER_NAME="$([ "${PORT}" = "8000" ] && echo qwen38-27b-async || echo qwen38-27b-exp)"
ENV_ARGS="PORT=${PORT} CONTAINER_NAME=${CONTAINER_NAME} PROF_DECODE=${PROF}"
[ -n "${GPU_MEM_UTIL}" ] && ENV_ARGS="${ENV_ARGS} GPU_MEMORY_UTILIZATION=${GPU_MEM_UTIL}"
[ -n "${KV_MEM}" ] && ENV_ARGS="${ENV_ARGS} KV_CACHE_MEMORY=${KV_MEM}"
[ -n "${MAX_BATCH_TOKS}" ] && ENV_ARGS="${ENV_ARGS} MAX_NUM_BATCHED_TOKENS=${MAX_BATCH_TOKS}"

echo "[4/4] Launching ${CONTAINER_NAME} on ${HOST}:${PORT} ..."
ssh "${HOST}" "${ENV_ARGS} bash /home/models/s1_gdn_w8a8_dflash2.sh"
