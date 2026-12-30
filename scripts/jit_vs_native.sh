#!/usr/bin/env bash
# M5 finding: every pre-M5 build shipped compute_75 PTX (JIT-compiled by the driver)
# instead of native sm_120 code. Benchmarks + profiles the FP32 GEMM ladder both ways.
#   results/m5_jit_vs_native.jsonl, results/m5_ncu_{jit,native}_<kernel>.csv
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=results/m5_jit_vs_native.jsonl
: > "$OUT"
for k in gemm_v3 gemm_v4 gemm_v5 gemm_v5b cublas; do
  for b in build_sm75 build; do
    tag=$([[ $b == build ]] && echo native || echo jit)
    ./$b/joules_bench --kernel "$k" --size 4096 --trials 3 --mode "$tag" 2>/dev/null >> "$OUT"
    echo "$k $tag: $(tail -1 "$OUT" | grep -o '"gflops":[0-9.]*')" >&2
  done
done
for k in gemm_v4 gemm_v5 gemm_v5b; do
  scripts/ncu_one.sh "$k" 4096 "results/m5_ncu_jit_${k}.csv" build_sm75
  scripts/ncu_one.sh "$k" 4096 "results/m5_ncu_native_${k}.csv" build
done
echo done >&2
