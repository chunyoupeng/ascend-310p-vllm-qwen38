#!/usr/bin/env bash
# Run only in a private scratch copy containing cooldown.py and both session_*.patch files.
set -eu -o pipefail
image=quay.io/ascend/vllm-ascend:v0.34.0rc1-310p
[[ "$PWD" == /tmp/muse-session-ring-* && ! -L muse_glimmer ]]
case ${1:-} in
build)
  : "${R2:?set R2 to the original R2 engine for read-only copies}"
  dir=muse_glimmer/csrc/build/shm
  profile=muse_glimmer/tests/bench_muse_comm.py
  test ! -e "$dir"
  mkdir -p "$dir" muse_glimmer/tests
  cp "$R2/$dir"/shm_hccl_v{7,8}.cpp "$dir/"
  cp "$R2/$profile" "$profile"
  cp "$R2/muse_glimmer/csrc/build/libcomm_muse.so" baseline.so
  sha256sum "$dir"/*.cpp "$profile" baseline.so
  git apply --check muse_glimmer/s6/session_{ring,comm_bench}.patch
  git apply muse_glimmer/s6/session_{ring,comm_bench}.patch
  docker run --rm --network none --cpuset-cpus 1 --cpus 1 --user "$(id -u):$(id -g)" \
    -v "$PWD:/lab" -w /lab "$image" bash -ec '
      lib=$(python3 -c "from importlib.util import find_spec;from pathlib import Path;print(Path(find_spec(\"torch_npu\").origin).parent/\"lib\")")
      toolkit=/usr/local/Ascend/ascend-toolkit/latest/lib64
      g++ -O3 -march=armv8.2-a+fp16 -shared -fPIC -fopenmp muse_glimmer/csrc/build/shm/shm_hccl_v8.cpp \
        -L"$toolkit" -L"$lib" -lascendcl -ltorch_npu -Wl,-rpath,"$toolkit:$lib" -o candidate.so'
  sha256sum "$dir"/*.cpp "$profile" candidate.so
  ;;
bench)
  # Require explicit dedicated resources and a fresh four-card temperature gate.
  [[ -z $(docker ps -q) && -f baseline.so && -f candidate.so ]]
  python3 -B -m muse_glimmer.cooldown --timeout 45
  docker run --rm --network none --hostname localhost --shm-size=4g --name muse-session-ring-lab \
    --device /dev/davinci0 --device /dev/davinci2 --device /dev/davinci4 --device /dev/davinci6 \
    --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
    -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v /usr/local/dcmi:/usr/local/dcmi:ro \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
    -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
    -v "$PWD:/lab:ro" -w /lab -e RING_LAB=/lab -e PYTHONPATH=/lab -e PYTHONDONTWRITEBYTECODE=1 \
    -e MUSE_LAB_MAX_C="${MUSE_LAB_MAX_C:-60}" -e OMP_DYNAMIC=FALSE -e OMP_NUM_THREADS=1 -e OMP_THREAD_LIMIT=10 "$image" \
    timeout -k 5 85 torchrun --nnodes=1 --master-addr=127.0.0.1 --master-port=29500 \
      --rdzv-id="muse-session-$$" --nproc-per-node=4 -m muse_glimmer.tests.bench_muse_comm
  ;;
*) exit 2 ;;
esac
