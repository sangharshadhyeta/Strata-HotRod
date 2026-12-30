#!/usr/bin/env bash
# Build the actual HotRod executable in the common build directory, offline.
set -euo pipefail
cd "$(dirname "$0")/.."
old=${HOTROD_ROOT:-"$HOME/Strata-HotRod"}
ggml=${STRATA_GGML_DIR:-"$old/third_party/llama.cpp"}
if [[ ! -f "$ggml/ggml/CMakeLists.txt" && -f "$old/build/CMakeCache.txt" ]]; then
    ggml=$(sed -n 's/^STRATA_GGML_DIR:[^=]*=//p' "$old/build/CMakeCache.txt" | head -n1)
fi
if [[ -z "$ggml" || ! -f "$ggml/ggml/CMakeLists.txt" ]]; then
    echo "Existing ggml sources missing. Set STRATA_GGML_DIR to your llama.cpp source root. No download attempted." >&2
    exit 2
fi
nvcc=$(command -v nvcc || true)
[[ -x "$nvcc" ]] || { echo "nvcc not found on PATH" >&2; exit 2; }
if [[ -f build/CMakeCache.txt ]]; then
    # Retain the existing shared build's GPU architectures, compiler and model flags.
    cmake -S . -B build -DSTRATA_NEMOCHONK=ON -DSTRATA_NATIVE_EXPERTS=ON
else
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
        -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NEMOCHONK=ON \
        -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-89}" -DCMAKE_CUDA_COMPILER="$nvcc" \
        -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DSTRATA_GGML_DIR="$(realpath "$ggml")"
fi
cmake --build build --target strata --parallel "${JOBS:-4}"
if [[ $# == 1 ]]; then
    build/strata nemo "$1" --check
fi
