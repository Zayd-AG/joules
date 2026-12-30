#!/usr/bin/env bash
# Profile one kernel at one size with the M2 metric set.
#   scripts/ncu_one.sh <kernel> <size> <out.csv> [build dir, default build]
set -euo pipefail
cd "$(dirname "$0")/.."
eval "$(sed -n '/^METRICS=/,/dram__throughput/p' scripts/run_m2.sh)"
/usr/local/cuda/bin/ncu --launch-skip 1 --launch-count 1 --metrics "$METRICS" --csv --page raw \
  "./${4:-build}/gemm_profile" --size "$2" --kernel "$1" 2>/dev/null | grep -v '^==PROF==' | grep -v '^ran ' > "$3"
