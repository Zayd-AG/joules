#!/usr/bin/env bash
# M2: benchmark the whole GEMM ladder, then profile each kernel once with Nsight Compute.
#   scripts/run_m2.sh [mode-label]       (keep the GPU otherwise idle)
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-max}"
NCU=/usr/local/cuda/bin/ncu
mkdir -p results

if [[ "${SKIP_BENCH:-0}" != 1 ]]; then
  : > results/m2_bench.jsonl
  for size in 2048 4096; do
    for k in gemm_v0 gemm_v1 gemm_v2 gemm_v3 gemm_v4 gemm_v5 cublas; do
      echo "== bench $k size=$size" >&2
      ./build/joules_bench --kernel "$k" --size "$size" --mode "$MODE" >> results/m2_bench.jsonl
    done
  done
fi

if [[ "${SKIP_PROFILE:-0}" == 1 ]]; then exit 0; fi

# Profile: one launch per kernel at 4096 (skip the warmup launch of each).
# Counters chosen to answer "why is this variant faster?":
#   dram/L2 bytes          -> how much traffic tiling removed
#   shared ld instructions -> how much register blocking cut smem traffic
#   bank conflicts         -> whether smem access patterns serialize
#   inst executed          -> instruction count (vectorization)
#   warps active, regs     -> occupancy vs. register pressure
#   fma pipe active        -> how busy the math units are
METRICS=gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,lts__t_bytes.sum,\
smsp__sass_inst_executed_op_shared_ld.sum,smsp__sass_inst_executed_op_shared_st.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
smsp__inst_executed.sum,sm__warps_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,\
sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed

for k in gemm_v0 gemm_v1 gemm_v2 gemm_v3 gemm_v4 gemm_v5 cublas; do
  echo "== profile $k" >&2
  # --launch-skip 1: the first launch of each kernel in gemm_profile is the warmup.
  $NCU --launch-skip 1 --launch-count 1 --metrics "$METRICS" --csv --page raw \
       ./build/gemm_profile --size 4096 --kernel "$k" 2>/dev/null \
    | grep -v '^==PROF==' | grep -v '^ran ' > "results/m2_ncu_${k}.csv"
done
echo "done" >&2
