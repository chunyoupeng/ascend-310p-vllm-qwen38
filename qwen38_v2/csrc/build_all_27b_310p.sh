#!/bin/bash
# Build all Qwen3.8-27B Ascend 310P3 native libraries (3 Ascend C++ dav-m200 .so
# libraries + optional updated libshm_hccl_v7.so) inside v0.34.0rc1-310p.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHM_SRC="${1:-/home/models/shm_hccl/shm_hccl_v7.cpp}"
SHM_OUT="${2:-/home/models/shm_hccl/libshm_hccl_v7.so}"

echo "=== [1/4] Building libgdn_27b_ascendc_310p.so ==="
bash "${SCRIPT_DIR}/build_gdn_27b_310p.sh"

echo "=== [2/4] Building libdense_attn_27b_310p.so ==="
bash "${SCRIPT_DIR}/build_dense_attn_27b_310p.sh"
if [[ "${QWEN38_SPLIT_KV:-0}" == 1 ]]; then
  bash "${SCRIPT_DIR}/build_dense_attn_27b_310p.sh" \
    "${SCRIPT_DIR}/v4_attention_split.cpp" "${SCRIPT_DIR}/libv4_split.so"
fi

if [[ "${QWEN38_V5_MM:-0}" == 1 ]]; then
  bash "${SCRIPT_DIR}/build_dense_attn_27b_310p.sh" \
    "${SCRIPT_DIR}/v5_mm.cpp" "${SCRIPT_DIR}/libv5_mm.so"
fi

echo "=== [3/4] Building libdflash2_sampling_ascendc_310p.so ==="
bash "${SCRIPT_DIR}/build_dflash2_sampling_310p.sh"

if [ -f "${SHM_SRC}" ]; then
  echo "=== [4/4] Building ${SHM_OUT} from ${SHM_SRC} ==="
  source /usr/local/Ascend/ascend-toolkit/set_env.sh >/dev/null 2>&1 || true
  TORCH_NPU_LIB="$(python3 -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("torch_npu").origin).parent / "lib")')"
  g++ -O3 -march=armv8.2-a+fp16 -fopenmp -shared -fPIC "${SHM_SRC}" \
    -L/usr/local/Ascend/ascend-toolkit/latest/lib64 \
    -L"${TORCH_NPU_LIB}" \
    -lascendcl -ltorch_npu -lpthread -lrt -ldl \
    -Wl,-rpath,"/usr/local/Ascend/ascend-toolkit/latest/lib64:${TORCH_NPU_LIB}" \
    -o "${SHM_OUT}"
  ls -lh "${SHM_OUT}"
else
  echo "=== [4/4] Skipping libshm_hccl_v7.so (${SHM_SRC} not found) ==="
fi

echo "=== All Qwen3.8-27B 310P3 native libraries built ==="
ls -lh "${SCRIPT_DIR}"/lib*_310p.so "${SHM_OUT}" 2>/dev/null || true
