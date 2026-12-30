#!/usr/bin/env bash
# M4: run the GEMM tuning sweep under whatever power mode is currently applied.
# Called by scripts/set_mode.ps1 -Sweep (which sets the mode first), or by hand:
#   scripts/run_m4_mode.sh <mode-label>
# The label is metadata; joules_tune records the real limit and clocks it observes.
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:?usage: run_m4_mode.sh <mode-label>}"
SIZE="${SIZE:-4096}"
mkdir -p results

# Always fully measure the max-mode winner and M2's default v5 tile in every
# mode, so the regret table compares like with like.
EXTRA=gemm_v5b_128x128x8_8x8_g8,gemm_v5_128x128x8_8x8

./build/joules_tune --size "$SIZE" --mode "$MODE" --cap 200 --confirm-extra "$EXTRA" \
  2> "results/m4_tune_${MODE}.log"
tail -n 20 "results/m4_tune_${MODE}.log"
