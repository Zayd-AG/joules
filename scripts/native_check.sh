#!/usr/bin/env bash
# Re-check FP32 GEMM numbers after the sm_120 native-build fix (M5).
cd "$(dirname "$0")/.."
for k in gemm_v5 gemm_v4 cublas; do
  echo "$k: $(./build/joules_bench --kernel $k --size 4096 --trials 3 --mode native_check 2>&1 | grep -E 'throughput|efficiency' | tr -s ' ' | tr '\n' ' ')"
done
