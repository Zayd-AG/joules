#!/usr/bin/env bash
# Configure + build Joules. Usage: scripts/build.sh [extra cmake args]
set -euo pipefail
export PATH=/usr/local/cuda/bin:/usr/bin:/bin:$PATH
cd "$(dirname "$0")/.."
cmake -S . -B build -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc "$@"
cmake --build build -j
