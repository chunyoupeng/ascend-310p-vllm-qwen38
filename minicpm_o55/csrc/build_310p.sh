#!/usr/bin/env bash
# Build in a fresh directory, never overwrite a library in a captured worker.
set -eo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$src/build"}
mkdir -p "$out"
out=$(cd "$out" && pwd)
for lib in libo55_canvas.so libo55_moe.so libo55_prefill.so; do
    if [[ -e "$out/$lib" ]]; then echo "Choose a new build directory ($lib exists)." >&2; exit 1; fi
done
cann=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
if [[ -f "$cann/set_env.sh" ]]; then source "$cann/set_env.sh" >/dev/null; fi
set -u
tik="$cann/aarch64-linux/tikcpp/tikcfw"
cd "$out"
build() {
    bisheng -xcce -std=c++17 --cce-aicore-arch=dav-m200 -O2 -fPIC -shared \
        -I"$tik" -I"$tik/impl" -I"$tik/interface" -I"$cann/include" \
        -L"$cann/lib64" -Wl,-rpath,"$cann/lib64" -lruntime -lascendcl "$1" -o "$2"
}
build "$src/canvas_ascendc_310p.cpp" libo55_canvas.so
# Link the audited Qwen4 route ABI unchanged. No PLE, HC, QSA or Qwen4 Python
# hooks are installed. The standalone canvas build also works without it.
if [[ ${O55_BUILD_MOE:-1} == 1 ]]; then
    build "$src/../../qwen4/csrc/moe_gdn_ascendc_310p.cpp" libo55_moe.so
fi
if [[ ${O55_BUILD_PREFILL:-0} == 1 ]]; then
    build "$src/../../qwen4/csrc/prefill_ascendc_310p.cpp" libo55_prefill.so
fi
sha256sum libo55_*.so
