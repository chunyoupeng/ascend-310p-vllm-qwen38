#!/usr/bin/env bash
# Isolated Stage 1. No removal of rollback containers, host IPC or router edits.
set -euo pipefail
ROOT=${ROOT:-/home/models/minicpm_o55_work}
MODEL_DIR=${MODEL_DIR:-/home/models/MiniCPM-o-5_5-w8a8}
SOURCE=${SOURCE:-/home/models/MiniCPM-o-5_5}
IMAGE=${IMAGE:-quay.io/ascend/vllm-ascend:v0.34.0rc1-310p}
NAME=${NAME:-minicpm-o55-stage1}
SHM_LIB=${SHM_LIB:-/home/models/shm_hccl/libshm_hccl_v7.so}
PORT=${PORT:-18004}
BACKEND_PORT=${BACKEND_PORT:-18005}
for f in "$MODEL_DIR"/{config.json,quant_model_description.json,model.safetensors.index.json} \
    "$SOURCE/modeling_minicpmo.py" "$SHM_LIB" "$ROOT/minicpm_o55/patches/sitecustomize.py" \
    "$ROOT/qwen4/patches/shm_hccl_v034_patch.py" "$ROOT/qwen38_v2/patches/"{runtime_27b_310p,register_qwen38_27b_310p}.py; do
    test -s "$f" || { echo "Missing: $f" >&2; exit 1; }
done
args=(vllm serve "$MODEL_DIR" --served-model-name openbmb/MiniCPM-o-5_5 MiniCPM-o-5_5
  --host 127.0.0.1 --port "$BACKEND_PORT" --tensor-parallel-size 4
  --dtype float16 --mamba-ssm-cache-dtype float16 --quantization ascend
  --kv-cache-memory-bytes "${KV_CACHE_MEMORY:-3072M}" --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.86}"
  --max-model-len "${MAX_MODEL_LEN:-32768}" --max-num-batched-tokens "${MAX_BATCH_TOKENS:-2048}"
  --max-num-seqs "${MAX_NUM_SEQS:-4}" --safetensors-load-strategy prefetch --trust-remote-code
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3
  --no-enable-prefix-caching)
case "${ENFORCE_EAGER:-1}" in
  1) args+=(--enforce-eager) ;;
  0) args+=(--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}') ;;
  *) echo 'ENFORCE_EAGER must be 0 or 1' >&2; exit 1 ;;
esac
if [[ -n "${O55_STAGE2:-}" || "${O55_CANVAS_310P:-0}" == 1 ]]; then
    test -s "$ROOT/minicpm_o55/csrc/stage2_310p.py" || { echo 'Missing Stage 2 module' >&2; exit 1; }
fi
mkdir -p "$ROOT/cache"
docker run -d --name "$NAME" --init --network host --shm-size 16g --workdir /tmp -e O55_ROOT="$ROOT" \
  --device /dev/davinci0 --device /dev/davinci2 --device /dev/davinci4 --device /dev/davinci6 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /home/models:/home/models:ro -v "$ROOT/cache:/root/.cache" \
  -e HF_HUB_OFFLINE=1 -e PYTORCH_NPU_ALLOC_CONF=expandable_segments:True \
  -e O55_STAGE2="${O55_STAGE2:-}" -e O55_CANVAS_310P="${O55_CANVAS_310P:-0}" \
  -e SHM_HCCL_LIB_PATH="$SHM_LIB" -e SHM_HCCL_FP16_REDUCE=0 -e SHM_HCCL_PINNED_D2H=1 \
  -e SHM_HCCL_ASYNC_EAGER=0 -e SHM_HCCL_PART_REDUCE=1 -e SHM_HCCL_PART_MIN=65536 \
  -e O55_SOURCE="$SOURCE" -e O55_WEIGHTS="$MODEL_DIR/omni" -e O55_BACKEND="http://127.0.0.1:$BACKEND_PORT" \
  -e O55_LISTEN="${LISTEN:-127.0.0.1}" -e O55_PORT="$PORT" \
  -e O55_MEDIA_DEVICE="${MEDIA_DEVICE:-cpu}" -e O55_TTS_DEVICE="${TTS_DEVICE:-cpu}" \
  -e O55_OVERLAY="${OVERLAY:-/home/models/o55-media/site}" \
  "$IMAGE" bash -ec '
    umask 077
    mkdir -p /tmp/o55-bridge
    O55_WORKER_PATCHES=1 PYTHONPATH="$O55_ROOT/minicpm_o55/patches:$O55_ROOT:${PYTHONPATH:-}" "$@" &
    engine=$!
    OMP_NUM_THREADS=8 PYTHONPATH="$O55_ROOT:$O55_OVERLAY:${PYTHONPATH:-}" \
      python -m uvicorn minicpm_o55.scripts.gateway:app --host "$O55_LISTEN" --port "$O55_PORT" &
    gateway=$!
    trap "kill $engine $gateway 2>/dev/null || true" EXIT
    wait -n "$engine" "$gateway"
  ' -- "${args[@]}"
echo "Follow logs: docker logs -f $NAME"
