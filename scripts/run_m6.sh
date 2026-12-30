#!/usr/bin/env bash
# M6: allocator tests (plain, then under compute-sanitizer memcheck and racecheck), then alloc_bench.
#   results/m6_tests.txt, results/m6_sanitizer.txt, results/m6_alloc_bench.jsonl (+ .log)
# Run with the GPU otherwise idle.
set -uo pipefail
cd "$(dirname "$0")/.."
B=${BUILD:-build_m6}
CS=/usr/local/cuda/bin/compute-sanitizer
./$B/test_alloc > results/m6_tests.txt 2>&1; cat results/m6_tests.txt
{
  # api errors off: the OOM test makes a 1 TiB cudaMalloc fail on purpose
  export JOULES_UNDER_SANITIZER=1  # see the control case in tests/test_alloc.cu
  echo "== memcheck"; $CS --tool memcheck --report-api-errors no --leak-check full ./$B/test_alloc | grep -E "=====|ALL|FAIL"
  echo "== racecheck"; $CS --tool racecheck ./$B/test_alloc | grep -E "=====|ALL|FAIL"
  echo "== synccheck"; $CS --tool synccheck ./$B/test_alloc | grep -E "=====|ALL|FAIL"
} > results/m6_sanitizer.txt 2>&1
cat results/m6_sanitizer.txt
[[ "${SKIP_BENCH:-0}" == 1 ]] && exit 0
./$B/alloc_bench > results/m6_alloc_bench.jsonl 2> results/m6_alloc_bench.log
cat results/m6_alloc_bench.log
