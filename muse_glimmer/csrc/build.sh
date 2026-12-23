#!/usr/bin/env bash
# Inside the 310P CANN 9.3 image: bash muse_glimmer/csrc/build.sh [mm|vector|attention|comm|test_comm|qbm|swiglu|rms_fast|gate_prefill|attention_overlap]
set -eo pipefail
cd "$(dirname "$0")"
root=${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}
tik=$root/aarch64-linux/tikcpp/tikcfw
out=${MUSE_KERNEL_DIR:-$PWD/build}
mkdir -p "$out"
out=$(cd "$out" && pwd)
if [ $# -eq 0 ]; then set -- mm vector attention comm; fi
for lib in "$@"; do
    case "$lib" in
        comm|test_comm)
            python3 prepare_comm.py "$out/shm"
            if [ "$lib" = comm ]; then
                bash ../../shm_hccl/build_shm.sh "$out/shm/shm_hccl_v8.cpp" "$out/libcomm_muse.so"
            else
                g++ -O3 -march=armv8.2-a+fp16 -fopenmp "$out/shm/test_v8_pipe.cpp" -o "$out/test_comm"
                for n in 1 4 10; do OMP_THREAD_LIMIT=$n "$out/test_comm"; done
            fi ;;
        qbm)
            g++ -std=c++17 -O3 -fPIC -shared qbm.cpp -I"$root/include" -L"$root/lib64" \
                -lacl_op_compiler -lascendcl -Wl,-rpath,"$root/lib64" -o "$out/libmuse_qbm.so"
            sha256sum "$out/libmuse_qbm.so" ;;
        mm|vector|attention|swiglu|rms_fast|gate_prefill|attention_overlap)
            bisheng -xcce -std=c++17 --cce-aicore-arch=dav-m200 -O2 -fPIC -shared \
                -I"$tik" -I"$tik/impl" -I"$tik/interface" -I"$root/include" \
                -L"$root/lib64" -Wl,-rpath,"$root/lib64" -lruntime -lascendcl \
                "$lib.cpp" -o "$out/libmuse_$lib.so"
            sha256sum "$out/libmuse_$lib.so" ;;
        *) echo "Unknown library $lib" >&2; exit 2 ;;
    esac
done
