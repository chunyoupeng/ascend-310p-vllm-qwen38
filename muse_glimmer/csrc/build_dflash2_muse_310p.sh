#!/usr/bin/env bash
# Native Ascend C++ (dav-m200 / Atlas 300I Pro 310P3) builder for
# Muse Glimmer 1.5 30B DFlash-2 (H=6656, block_size=16/8) & Lossless
# SparseDraftProbs Sampling kernels.
#
# Usage (inside quay.io/ascend/vllm-ascend:v0.34.0rc1-310p):
#   bash muse_glimmer/csrc/build_dflash2_muse_310p.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="${SCRIPT_DIR}/dflash2_muse_ascendc_310p.cpp"
OUT="${SCRIPT_DIR}/libdflash2_muse_ascendc_310p.so"

CANN_HOME="${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}"
if [[ ! -d "${CANN_HOME}" ]]; then
    CANN_HOME="/usr/local/Ascend/ascend-toolkit/latest"
fi
if [[ -f "${CANN_HOME}/set_env.sh" ]]; then
    # shellcheck disable=SC1090
    source "${CANN_HOME}/set_env.sh" >/dev/null 2>&1 || true
fi

BISHENG="$(command -v bisheng || echo "${CANN_HOME}/bin/bisheng")"
if [[ ! -x "${BISHENG}" ]]; then
    echo "ERROR: bisheng compiler not found under ${CANN_HOME}" >&2
    exit 1
fi

TIKCFW="${CANN_HOME}/aarch64-linux/tikcpp/tikcfw"
echo "[build_dflash2_muse_310p] Using bisheng=${BISHENG} CANN=${CANN_HOME}"
echo "[build_dflash2_muse_310p] Compiling ${SRC} -> ${OUT} ..."

"${BISHENG}" -xcce -std=c++17 --cce-aicore-arch=dav-m200 -O2 -fPIC -shared \
    -DQWEN38_V6_BLOCK_VERIFY=0 \
    -I"${TIKCFW}" \
    -I"${TIKCFW}/impl" \
    -I"${TIKCFW}/interface" \
    -I"${CANN_HOME}/include" \
    -L"${CANN_HOME}/lib64" \
    -Wl,-rpath,"${CANN_HOME}/lib64" \
    -lruntime -lascendcl \
    "${SRC}" -o "${OUT}"

ls -lh "${OUT}"
echo "[build_dflash2_muse_310p] Built ${OUT} successfully."
