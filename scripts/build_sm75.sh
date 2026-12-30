#!/usr/bin/env bash
# Builds joules_bench the way every pre-M5 build was made by accident (compute_75 PTX,
# JIT-compiled by the driver), into build_sm75/, for the native-vs-JIT comparison.
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/bin:/bin:$PATH
cd "$(dirname "$0")/.."
cmake -S . -B build_sm75 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=75 >/dev/null
cmake --build build_sm75 -j --target joules_bench gemm_profile 2>&1 | grep -E 'error' || true
ls -la build_sm75/joules_bench build_sm75/gemm_profile
