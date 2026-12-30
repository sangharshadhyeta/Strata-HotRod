#!/bin/bash
# QDH gate: build the stage binary. Stops 8095, checks out qdh-stage DETACHED in /home/Projects/hotrod/Strata-qdh2 (its build-cuda
# is the one that exists: CMakeCache present), builds targets strata and subfit_fit there with build_tree.sh's toolchain,
# env, build.lock and 12 G cap (incremental; configure only if CMakeCache is missing), copies the products to
#   /mnt/nvme/strata-data/qdh/bin-stage/build-cuda/{strata,libstrata_kq.so,subfit_fit}
# then checks out qdh-phase2-q4 back, and restores serving. Errors: the unique ' error' lines, as build_tree.sh logs them.
# Downtime on 8095: from the stop at the start to the restore at the end (build time + one 35B start).
# Locks: 8095.lock (shared with the main session), then build.lock (the build, as build_tree.sh).
# LEARNED STATE (15 Dec): this script starts no test engine (its only start is the serving restore). learned_begin and the
# end-of-run hash check (common.sh) are kept anyway: the live learned folders are hashed before and after the run.
HERE=$(dirname "$(readlink -f "$0")")
. "$HERE/common.sh"
take_lock
setup_out build_stage
trap finish EXIT

S=/home/Projects/hotrod/Strata-qdh2
B=$S/build-cuda
BACK=qdh-phase2-q4
switched=0
cleanup_extra() {
  if [ "$switched" = 1 ]; then
    cd "$S" && git checkout "$BACK" && stamp "checked out $BACK back in $S"
  fi
}

stop_server
learned_begin
cd "$S" || exit 1
if [ -n "$(git status --porcelain)" ]; then
  stamp "ABORT: $S has local changes; not switching"; exit 1
fi
git checkout --detach qdh-stage || { stamp "ABORT: checkout of qdh-stage failed"; exit 1; }
switched=1
stamp "$S at $(git rev-parse --short HEAD) (qdh-stage)"

source /opt/rh/gcc-toolset-13/enable
export PATH=/home/Projects/hotrod/Strata/.venv/bin:$PATH
if [ ! -f "$B/CMakeCache.txt" ]; then
  cmake -S "$S" -B "$B" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/g++ \
    -DCMAKE_C_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/cc -DCMAKE_CXX_COMPILER=/opt/rh/gcc-toolset-13/root/usr/bin/g++ \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_ENABLE_SYCL=OFF -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_GGML_DIR=/home/Projects/hotrod/Strata/third_party/llama.cpp -DSTRATA_MMQ_KQUANTS=ON > "$OUT/configure.log" 2>&1
  stamp "configure exit $?"
fi
flock "$T/build.lock" systemd-run --scope --quiet -p MemoryMax=12G -p MemorySwapMax=0 \
  cmake --build "$B" -j6 --target strata subfit_fit -- -k > "$OUT/build.log" 2>&1
rc=$?
stamp "build exit $rc, errors: $(grep -a -c ' error' "$OUT/build.log")"
grep -a " error" "$OUT/build.log" | sort -u | head -60 | cut -c1-330

SUBFIT=$(find "$B" -name subfit_fit -type f -perm -u+x 2>/dev/null | head -1)
if [ "$rc" = 0 ] && [ -x "$B/strata" ] && [ -n "$SUBFIT" ]; then
  mkdir -p "$BIN_STAGE/build-cuda"
  cp -p "$B/strata" "$B/libstrata_kq.so" "$SUBFIT" "$BIN_STAGE/build-cuda/"
  stamp "copied to $BIN_STAGE/build-cuda: $(ls "$BIN_STAGE/build-cuda" | tr '\n' ' ')"
else
  stamp "NOT COPIED: build exit $rc, subfit_fit found: '${SUBFIT:-none}'"
fi
gpu_done                      # the checkout is put back and serving restored, lock released
stamp "build_stage done"
