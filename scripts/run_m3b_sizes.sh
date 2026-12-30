#!/usr/bin/env bash
# M3b: extra tuning sweeps at other problem sizes (max mode), for leave-one-size-out evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
for s in "${@:-2048 1024}"; do
  for size in $s; do
    ./build/joules_tune --size "$size" --mode max --cap 200 \
      --confirm-extra gemm_v5b_128x128x8_8x8_g8,gemm_v5_128x128x8_8x8 2> "results/m3b_tune_${size}_max.log"
    grep -E 'background|winners|COINCIDE|DIFFER' "results/m3b_tune_${size}_max.log"
  done
done
