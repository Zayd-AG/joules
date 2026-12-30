# M1 results — measurement harness + naive GEMM

**Setup:** RTX 5070 Ti (CC 12.0, 70 SMs, 48 MiB L2), driver 621.24, CUDA 13.3, WSL2 Ubuntu 26.04. Mode `max` (300 W limit, no clock lock). FP32, row-major, alpha = 1, beta = 0. Energy = integrated instantaneous NVML power (see the M0 findings in SPEC.md). Each number is the median of 5 in-process trials of ≥ 2 s each.

> **Numbers updated.** The first version of this report was measured (a) on the accidental compute_75 JIT build (see `M5_RESULTS.md`) and (b) with something else using the GPU: idle power read 58–68 W, against 39–45 W on a quiet GPU, and cuBLAS, which the build bug doesn't affect, reached only 21.8 TFLOP/s instead of 31.5. The benchmark table below is the native, 0%-background re-measurement from the M2 run (`m2_bench.jsonl`). The repeatability test is kept from the first run: it validates the measurement protocol, not kernel speed. The old raw data is still in `m1_bench.jsonl`.

**Raw data:** `m2_bench.jsonl` (native benchmark), `m1_repeat.jsonl` (repeatability), `m1_correctness.txt`. **Reproduce:** `scripts/run_m1.sh`; summarize with `scripts/summarize.py`.

## Correctness
14/14 cases pass against cuBLAS (tolerance 1e-3 max relative error; worst observed 4.7e-5). They include:
- sizes that aren't tile multiples (1000×777×513, 33×65×17, 1×1×1);
- beta = 0 with C pre-filled with NaN (C must not be read);
- alpha = 0.5, beta = 2.

## Benchmark (native build, 0% background GPU use)

| kernel | size | ms | GFLOP/s | % cuBLAS | J per GEMM | avg W | GFLOP/J | GFLOP/J (dynamic) |
|---|---|---|---|---|---|---|---|---|
| v0 naive | 2048 | 45.1 | 381 | 1.3% | 4.63 | 102 | 3.7 | 6.0 |
| v1 coalesced | 2048 | 5.56 | 3,089 | 10.6% | 1.28 | 231 | 13.4 | 16.2 |
| cuBLAS | 2048 | 0.589 | 29,182 | 100% | 0.177 | 300 (capped) | 97.3 | 114.1 |
| v0 naive | 4096 | 359 | 382 | 1.2% | 46.5 | 129 | 3.0 | 4.5 |
| v1 coalesced | 4096 | 56.4 | 2,438 | 7.7% | 13.0 | 231 | 10.6 | 13.0 |
| cuBLAS | 4096 | 4.36 | 31,497 | 100% | 1.31 | 300 (capped) | 105.0 | 123.6 |

"Dynamic" subtracts the idle power measured just before each run (39–45 W). Every CV is ≤ 1.6% (time) and ≤ 1.1% (energy).

## Repeatability (M1 acceptance test)
10 independent process runs per kernel at 2048³, each with a fresh CUDA context and its own idle measurement. Measured on the first build, under the background load described above; that makes it a harder test, not an easier one.

| kernel | time CV | energy CV | target | result |
|---|---|---|---|---|
| gemm_v1 | 1.71% | 1.28% | < 3% / < 5% | PASS |
| cuBLAS | 1.44% | 0.87% | < 3% / < 5% | PASS |

No run reported thermal throttling. On the quiet native re-run, CVs within a run are lower still (above).

## Observations
1. **Faster was also far more efficient.** cuBLAS draws 30% more power than v1 (300 vs 231 W) but finishes 9.4× sooner, so it uses **7.3× less energy per GEMM**. Power rises much less than speed: a lot of the energy goes to memory traffic and to keeping the board on, not to arithmetic. M4 tests how this "race to idle" pattern changes under clock locks.
2. **Coalescing alone gave 8.1× the speed and 3.6× less energy** (v0 → v1 at 2048), with no change to the math. The only change was which thread computes which output element.
3. **v1 loses 21% of its throughput from 2048 to 4096; cuBLAS doesn't.** At 2048, A + B + C = 3 × 16 MiB = 48 MiB, which roughly fits in the 48 MiB L2. At 4096 the working set is 192 MiB, so v1's repeated reads of B go to DRAM. cuBLAS tiles through shared memory and registers. M2's Nsight Compute profile confirms the DRAM traffic (v1 reads 7.4 GB at 4096³; cuBLAS reads 0.29 GB).
4. **cuBLAS sits at the 300 W limit even at stock clocks.** The tuned library is power-limited at full clocks, so power modes affect it most (M4).
5. NVML also reports a clock-event reason bit `0x400` that the CUDA 13.3 `nvml.h` doesn't document. It's set at idle too, so it is recorded but not interpreted.
