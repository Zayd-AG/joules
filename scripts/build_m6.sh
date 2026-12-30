#!/usr/bin/env bash
# Build into build_m6/ at low CPU priority (used while a measurement sweep runs from build/).
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/bin:/bin:$PATH
cd "$(dirname "$0")/.."
nice -n 19 cmake -S . -B build_m6 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc >/dev/null
nice -n 19 cmake --build build_m6 -j 2 --target test_alloc alloc_bench 2>&1 | grep -E 'error|warning' || true
ls build_m6/test_alloc build_m6/alloc_bench
