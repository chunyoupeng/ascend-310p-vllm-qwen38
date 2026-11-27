#!/bin/bash
# Reusable Ascend 310P (TP=4) launcher for Qwen3.8-27B + DFlash2 + SHMv4 + GDNv2 + FusedSampler.
# Usage:
#   bash s1_gdn_w8a8_dflash2.sh                         # production port 8000 (qwen38-27b-async)
#   PORT=8001 CONTAINER_NAME=qwen38-27b-exp bash s1_gdn_w8a8_dflash2.sh
#   DFLASH_DIR=/home/models/Qwen3.8-27B-DFlash2-w8a8 bash s1_gdn_w8a8_dflash2.sh
set -e

PORT="${PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-$([ "$PORT" = "8000" ] && echo qwen38-27b-async || echo qwen38-27b-exp)}"
MODEL_DIR="${MODEL_DIR:-/home/models/Qwen3.8-27B-w8a8-gdn-310p}"
DFLASH_DIR="${DFLASH_DIR:-/home/models/Qwen3.8-27B-DFlash2}"
SHM_DIR="${SHM_DIR:-/home/models/shm_hccl}"
SHM_LIB="${SHM_LIB:-${SHM_DIR}/libshm_hccl_v4.so}"
SHM_HCCL_ASYNC_EAGER="${SHM_HCCL_ASYNC_EAGER:-0}"
SHM_HCCL_PART_REDUCE="${SHM_HCCL_PART_REDUCE:-1}"
SHM_HCCL_FP16_REDUCE="${SHM_HCCL_FP16_REDUCE:-0}"
DFLASH2_PROB_DRAFT="${DFLASH2_PROB_DRAFT:-1}"
DFLASH2_ACLGRAPH="${DFLASH2_ACLGRAPH:-1}"
KV_CACHE_MEMORY="${KV_CACHE_MEMORY:-5368709120}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-204800}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
PROF_DECODE="${PROF_DECODE:-0}"
NUM_SPEC=7
Q_LEN=8
CAPTURE_SIZES="${CAPTURE_SIZES:-[8, 16, 24, 32, 48, 64]}"
IMAGE="${IMAGE:-quay.io/ascend/vllm-ascend:v0.23.0.post1-310p}"

echo "Launching ${CONTAINER_NAME} on port=${PORT} with DFlash2=${DFLASH_DIR}, SHM=${SHM_LIB}, capture=${CAPTURE_SIZES}"

mkdir -p /home/models/.vllm_cache
if [ "$PORT" = "8000" ]; then
  sudo -n systemctl stop car-counter.service 2>/dev/null || systemctl stop car-counter.service 2>/dev/null || true
  docker stop qwen38-27b >/dev/null 2>&1 || true
  docker rm -f qwen38-27b-exp >/dev/null 2>&1 || true
fi
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
rm -f /dev/shm/vllm_shm_*

docker run -d --name "${CONTAINER_NAME}" \
  --network host --ipc host --pid host --shm-size 4294967296 --workdir /workspace \
  --device /dev/davinci0 --device /dev/davinci2 \
  --device /dev/davinci4 --device /dev/davinci6 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /home/models:/home/models \
  -v /home/models/.vllm_cache:/root/.cache/vllm \
  -v "${SHM_DIR}/cpu_binding_310p.py:/vllm-workspace/vllm-ascend/vllm_ascend/cpu_binding.py" \
  -v "${SHM_DIR}/sampler_310p_v3.py:/vllm-workspace/vllm-ascend/vllm_ascend/_310p/sample/sampler.py" \
  -v "${SHM_DIR}/patch_mamba_utils_310p_v2.py:/vllm-workspace/vllm-ascend/vllm_ascend/patch/worker/patch_mamba_utils.py" \
  -v "${SHM_DIR}/dflash2_310p.py:/vllm-workspace/vllm-ascend/vllm_ascend/_310p/dflash2_310p.py" \
  -v "${SHM_DIR}/npu_communicator.py:/vllm-workspace/vllm-ascend/vllm_ascend/distributed/device_communicators/npu_communicator.py" \
  -v "${SHM_DIR}/patch_distributed.py:/vllm-workspace/vllm-ascend/vllm_ascend/patch/worker/patch_distributed.py" \
  -v "${SHM_DIR}/llm_base_proposer_v2.py:/vllm-workspace/vllm-ascend/vllm_ascend/spec_decode/llm_base_proposer.py" \
  -v "${SHM_DIR}/vocab_parallel_embedding_310p.py:/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/vocab_parallel_embedding.py" \
  -v "${SHM_DIR}/layernorm_310p.py:/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/layernorm.py" \
  -v "${SHM_DIR}/modelslim_config_310p.py:/vllm-workspace/vllm-ascend/vllm_ascend/_310p/quantization/modelslim_config.py" \
  -v "${SHM_DIR}/w8a8_dynamic_310p.py:/vllm-workspace/vllm-ascend/vllm_ascend/_310p/quantization/methods/w8a8_dynamic.py" \
  -v "${SHM_DIR}/chunk_gated_delta_rule_310p.py:/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/fla/chunk_gated_delta_rule.py" \
  -v "${SHM_DIR}/fused_gdn_gating_310p.py:/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/fla/fused_gdn_gating.py" \
  -v "${SHM_DIR}/gdn_310_v2.py:/vllm-workspace/vllm-ascend/vllm_ascend/_310p/ops/fla/gdn_310.py" \
  -v "${SHM_DIR}/model_runner_310p_v3.py:/vllm-workspace/vllm-ascend/vllm_ascend/_310p/model_runner_310p.py" \
  -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e "SHM_HCCL_LIB_PATH=${SHM_LIB}" \
  -e "SHM_HCCL_ASYNC_EAGER=${SHM_HCCL_ASYNC_EAGER}" \
  -e "SHM_HCCL_PART_REDUCE=${SHM_HCCL_PART_REDUCE}" \
  -e "SHM_HCCL_FP16_REDUCE=${SHM_HCCL_FP16_REDUCE}" \
  -e "DFLASH2_MODEL_DIR=${DFLASH_DIR}" \
  -e "DFLASH2_PROB_DRAFT=${DFLASH2_PROB_DRAFT}" \
  -e "DFLASH2_ACLGRAPH=${DFLASH2_ACLGRAPH}" \
  -e "PROF_DECODE=${PROF_DECODE}" \
  "${IMAGE}" \
  vllm serve "${MODEL_DIR}" \
    --served-model-name Qwen/Qwen3.8-27B Qwen3.8-27B \
    --host 0.0.0.0 --port "${PORT}" \
    --tensor-parallel-size 4 \
    --quantization ascend \
    --dtype float16 \
    --mamba-ssm-cache-dtype float16 \
    --max-model-len "${MAX_MODEL_LEN}" \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --kv-cache-memory "${KV_CACHE_MEMORY}" \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --override-generation-config '{"temperature": 1.0}' \
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --async-scheduling \
    --speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${NUM_SPEC}}" \
    --compilation-config "{\"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\": ${CAPTURE_SIZES}}" \
    --additional-config '{"enable_reduce_sample": true, "ascend_compilation_config": {"enable_npugraph_ex": false, "fuse_allreduce_rms": false}}' \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3

docker ps --format "{{.Names}}|{{.Status}}"

if [ "$PORT" = "8000" ] && systemctl is-enabled --quiet car-counter.service 2>/dev/null; then
  nohup bash -c 'for _ in $(seq 1 240); do curl -sf http://127.0.0.1:8000/health >/dev/null && { sudo -n systemctl start car-counter.service 2>/dev/null || systemctl start car-counter.service; exit 0; }; sleep 3; done' >/dev/null 2>&1 &
fi
