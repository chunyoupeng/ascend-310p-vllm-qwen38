#!/usr/bin/env bash
# Unified Ascend C++ (dav-m200 / Atlas 300I Pro 310P3) builder for all Qwen4 kernels.
# Compiles every *_ascendc_310p.cpp in qwen4/csrc/ into lib<name>.so via bisheng.
#
# Usage (inside quay.io/ascend/vllm-ascend:v0.34.0rc1-310p):
#   bash /home/models/qwen4_work/csrc/build_all_310p.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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
echo "[build_all_310p] Using bisheng=${BISHENG} CANN=${CANN_HOME}"

shopt -s nullglob
SOURCES=("${SCRIPT_DIR}"/*_ascendc_310p.cpp)
if [[ "${#SOURCES[@]}" -eq 0 ]]; then
    echo "ERROR: No *_ascendc_310p.cpp files found in ${SCRIPT_DIR}" >&2
    exit 1
fi

PIDS=()
OUTS=()
for src in "${SOURCES[@]}"; do
    base="$(basename "${src}" .cpp)"
    out="${SCRIPT_DIR}/lib${base}.so"
    OUTS+=("${out}")
    echo "[build_all_310p] Compiling ${base}.cpp -> lib${base}.so ..."
    "${BISHENG}" -xcce -std=c++17 --cce-aicore-arch=dav-m200 -O2 -fPIC -shared \
        -I"${TIKCFW}" \
        -I"${TIKCFW}/impl" \
        -I"${TIKCFW}/interface" \
        -I"${CANN_HOME}/include" \
        -L"${CANN_HOME}/lib64" \
        -Wl,-rpath,"${CANN_HOME}/lib64" \
        -lruntime -lascendcl \
        "${src}" -o "${out}" &
    PIDS+=("$!")
done

FAIL=0
for p in "${PIDS[@]}"; do
    wait "${p}" || FAIL=1
done
if [[ "${FAIL}" -ne 0 ]]; then
    echo "ERROR: One or more Ascend C++ kernel builds failed." >&2
    exit 1
fi

ls -lh "${OUTS[@]}"
echo "[build_all_310p] ALL ${#OUTS[@]} Ascend C++ libraries built successfully."
