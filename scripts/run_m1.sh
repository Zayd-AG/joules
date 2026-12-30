#!/usr/bin/env bash
# M1: benchmark matrix + repeatability.
#   scripts/run_m1.sh [mode-label]
# Writes results/m1_bench.jsonl and results/m1_repeat.jsonl (overwrites both).
# Keep the GPU otherwise idle while this runs (no games, video, or other CUDA work).
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-max}"
BENCH=./build/joules_bench
mkdir -p results

: > results/m1_bench.jsonl
for size in 2048 4096; do
  for k in gemm_v0 gemm_v1 cublas; do
    echo "== bench $k size=$size" >&2
    $BENCH --kernel "$k" --size "$size" --mode "$MODE" >> results/m1_bench.jsonl
  done
done

# Repeatability: 10 independent process runs per kernel (fresh context, fresh
# idle measurement each time). This catches run-to-run drift that the 5
# in-process trials can't, e.g. clock/thermal state differing between runs.
: > results/m1_repeat.jsonl
for k in gemm_v1 cublas; do
  for i in $(seq 1 10); do
    echo "== repeat $k run $i/10" >&2
    $BENCH --kernel "$k" --size 2048 --mode "$MODE" --trials 3 --idle-s 2 --no-check >> results/m1_repeat.jsonl
  done
done
echo "done" >&2
