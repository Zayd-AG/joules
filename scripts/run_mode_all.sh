#!/usr/bin/env bash
# Everything measured under one power mode, with the native sm_120 build (M5 re-run).
# Called by scripts/set_mode.ps1 -Sweep (which applies the mode first), or by hand:
#   scripts/run_mode_all.sh <mode-label>
#
#   every mode: GEMM tuning sweep at 4096 (M3/M4)  -> results/tune_all_4096x4096x4096_<mode>.csv
#               M5 workloads: reduce, softmax, hgemm, attention, transformer layer
#                                                    -> results/m5_<op>_<mode>.jsonl
#   max only:   M2 ladder benchmark + Nsight profiles, peak microbenchmarks,
#               tuning sweeps at 2048 and 1024 (M3b), the layer's per-op breakdown
set -uo pipefail
cd "$(dirname "$0")/.."
MODE="${1:?usage: run_mode_all.sh <mode-label>}"
mkdir -p results
step() { echo "[$(date +%H:%M:%S)] $MODE: $*"; }

grep -q 'code=\[compute_120,sm_120\]' build/CMakeFiles/joules_core.dir/flags.make || { echo "build/ is not an sm_120 build" >&2; exit 1; }

if [[ "$MODE" == max ]]; then
  step "M2 ladder + profiles (about 10 min)"
  bash scripts/run_m2.sh max 2> results/m2_run.log || echo "M2 run failed, see results/m2_run.log"
  step "peak microbenchmarks"
  ./build/joules_ops --op peak --mode max > results/m5_peak.jsonl 2> results/m5_peak.log
fi

step "GEMM tuning sweep at 4096 (about 10 min)"
./build/joules_tune --size 4096 --mode "$MODE" --cap 200 \
  --confirm-extra gemm_v5b_128x128x8_8x8_g8,gemm_v5_128x128x8_8x8 2> "results/m4_tune_${MODE}.log"
grep -E 'background|winners|COINCIDE|DIFFER' "results/m4_tune_${MODE}.log"

if [[ "$MODE" == max ]]; then
  step "tuning sweeps at 2048 and 1024 (about 15 min)"
  bash scripts/run_m3b_sizes.sh
fi

for op in reduce softmax hgemm attn; do
  step "M5 $op"
  ./build/joules_ops --op "$op" --mode "$MODE" --trials 3 > "results/m5_${op}_${MODE}.jsonl" 2> "results/m5_${op}_${MODE}.log"
done
step "M5 transformer layer"
BD=0; [[ "$MODE" == max ]] && BD=1
./build/joules_ops --op layer --mode "$MODE" --trials 3 --breakdown "$BD" > "results/m5_layer_${MODE}.jsonl" \
  2> "results/m5_layer_${MODE}.log"
grep -E 'background|layer_' "results/m5_layer_${MODE}.log"
step "done"
