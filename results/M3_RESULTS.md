# M3 results — v5b and the autotuner

**Setup:** RTX 5070 Ti, CUDA 13.3, WSL2, mode `max` (default 300 W limit), FP32, 4096³, **native sm_120 build**. 0% background GPU use, no thermal throttling.

> **These numbers replace the first M3 report.** That report was measured on an accidental compute_75 build that the driver JIT-compiled (see `M5_RESULTS.md`). The JIT build inflated v5's register count and hid most of v5's real speed, which made v5b's code changes look like they were worth 2× when they are worth about 11%. Its most quoted claim — that fixing shared-memory bank conflicts was the big win — **does not hold up**: see the attribution section below. The old data is frozen in `jit_build/`.

**Raw data:**
- `tune_all_4096x4096x4096_max.csv`: every screened and confirmed row, with tile parameters, registers, shared memory, spills and occupancy
- `m4_tune_max.log` (the native 4096 `max` sweep was run as the first mode of the power-mode sweep)
- `m5_ncu_native_gemm_v5b.csv`, `m5_ncu_jit_gemm_v5b.csv`, `m2_ncu_gemm_v5.csv`
- `tune_cache.tsv`

**Plot:** `m3_pareto_4096_max.svg`. **Reproduce:** `./build/joules_tune --size 4096 --mode max --cap 200`, then `python3 scripts/plot_pareto.py results/tune_all_4096x4096x4096_max.csv`.

## Headline

| | GFLOP/s | % cuBLAS | GFLOP/J | J per GEMM |
|---|---|---|---|---|
| v5, M2 default tile (128×128×8, 8×8) | 24,161 | 76.9% | 80.5 | 1.71 |
| v5, best tile found by the tuner (64×256×32, 8×8), screen | 25,145 | 80.1% | — | — |
| **v5b, best = default (128×128×8, 8×8, swizzle 8)** | **26,928** | **85.7%** | **89.7** | **1.53** |
| cuBLAS (`cutlass_80_simt_sgemm_256x128_8x4`) | 31,406 | 100% | 104.7 | 1.31 |

**The ≥ 70% stretch target is met: 85.7% of cuBLAS** (95.3% at 2048³, where `v5b_256x128x16` wins at 27,532 GFLOP/s). Energy per GEMM is 10% lower than M2's v5.

What each part is worth, measured separately:
- **Tile shape alone is worth 4% for v5** (24,161 → 25,145). With a native build, the M2 default tile was already a good choice. (Under the JIT build it looked like 2×, because JIT register allocation punished some tiles far more than others.)
- **The v5b code changes add 11% over v5 at the same tile**, and make the space less sensitive to tile choice: the median v5b config reaches 23,561 GFLOP/s vs 18,477 for v5, and the worst v5b config (19,041) beats 54% of v5 configs.

## v5b: which of the three fixes mattered

v5b made three changes suggested by the M2 profile. Nsight Compute, 4096³, one launch each:

| kernel | time ms (ncu) | DRAM read MB | L2 MB | smem loads (M) | bank conflicts, loads (M) | instructions (M) | regs | occupancy | FMA pipe busy |
|---|---|---|---|---|---|---|---|---|---|
| v5 | 5.95 | 623 | 4,409 | 134 | 270 | 2,444 | 111 | 32% | 59% |
| **v5b** | **5.18** | **444** | 4,375 | 134 | **1.2** | 2,511 | 127 | 32% | **68%** |
| cuBLAS | 4.48 | 287 | 3,529 | 102 | 0 | 2,400 | 210 | 17% | 77% |

1. **Conflict-free shared-memory layout.** v5 gave each thread 8 contiguous columns, so a quarter-warp's `float4` reads landed 8 floats apart and every bank was hit twice. v5b splits each thread's micro-tile into `float4` strips spaced `4·BN/TN` apart, so a quarter-warp reads 32 consecutive floats; padding each A row by 4 floats removes the transposed-store conflicts. **Load conflicts: 270 M → 1.2 M.**
2. **Double buffering.** Two shared-memory stages: the next tile's global loads go into registers before computing on the current stage, leaving one `__syncthreads` per k-tile instead of two.
3. **Block swizzle.** Groups of 8 blocks walk down a column of C tiles before moving right, so concurrently running blocks share B tiles in L2. **DRAM reads: 623 → 444 MB.**

**The ablation says the swizzle carries almost all of the gain.** The tuner includes v5b with the swizzle turned off (`_g1`), same tile:

| kernel (128×128×8, 8×8), screen | time ms | GFLOP/s |
|---|---|---|
| v5 | 5.66 | 24,297 |
| v5b without swizzle (conflict-free + double-buffered) | 5.59 | 24,604 (+1.3%) |
| v5b with swizzle | 5.07 | 27,120 (+11.6%) |

Removing 270 M bank conflicts and adding double buffering together buy **1.3%**. The swizzle, by cutting DRAM traffic 29%, buys the other ~10%. With 111 registers and 32% occupancy the native v5 already hides most shared-memory latency, so conflicts cost little; a kernel this close to the power cap is limited by memory traffic instead.

**Correction to the first report:** it said the conflict fix and double buffering took FMA utilization from 27% to 68%. Under JIT, v5 ran 141 registers at 17% occupancy, where every serialized shared load stalled the pipe. The native compiler had already fixed most of that. The JIT-era measurement confounded bank conflicts with occupancy; the native ablation separates them.

**Remaining gap to cuBLAS (14%):** 55% more DRAM traffic (444 vs 287 MB), 5% more instructions and 9 points less FMA utilization. cuBLAS uses a 256×128 tile with a 4-stage pipeline (the `_8x4` suffix). Our larger tiles spill registers or lose occupancy (below), so closing the gap needs warp-level tiling, which is out of scope for M3. M5's tensor-core HGEMM takes a different route instead.

## The autotuner (`joules_tune`)

- **Search space:** BM, BN ∈ {64, 128, 256}; BK ∈ {8, 16, 32}; TM, TN ∈ {4, 8}, for both v5 and v5b, plus 2 swizzle-off v5b points for the ablation. A **compile-time constraint filter** drops invalid points before they are instantiated (64–512 threads, whole loads per thread, shared memory ≤ 99 KiB, a register-pressure bound). That leaves **117 kernels (69 v5, 48 v5b)**. All pass correctness: 0 failures, worst relative error 4.7e-5.
- **Two-stage search ("racing").** Stage 1 screens every config with a short protocol (3 trials × 0.4 s after 1.5 s warmup) in shuffled order, so slow drift doesn't favour early configs. Stage 2 re-measures the finalists with the full 5 × 2 s protocol: the screen-stage Pareto set, the top 3 by time, energy and EDP, the top 3 under `--cap`, and two baselines (v5 default and cuBLAS). **Winners come only from confirmed measurements.** About 6 minutes of screening plus 2 of confirming.
- **Objectives:** time, energy, energy-delay product, and throughput under a power cap.
- **Cache:** `tune_cache.tsv`, keyed by (GPU UUID, driver, kernel, M, N, K, mode, protocol). The protocol string includes the warmup and the **build tag (`_sm120`)**, so results from the JIT build or a different protocol can never mix with native ones.
- **Budget mode** (`--budget N`): random sampling plus local refinement over one-parameter neighbours; the baseline M3b's learned model competes against.

### Result at `max`: time-optimal = energy-optimal

| objective | winner |
|---|---|
| time | v5b 128×128×8, 8×8, g8 |
| energy | same |
| EDP | same |
| throughput under 200 W | none: every config draws more than 200 W at 4096³ |

They coincide, and the Pareto plot shows why. **108 of 117 configs, including every config faster than 17.1 TFLOP/s, run pinned at the 300 W limit.** At a fixed power, energy = 300 W × time, so configs lie on a line through the origin and the fastest is also the cheapest; the Pareto frontier collapses to one point.

This is the hypothesis M4 tests: with SM clocks locked lower, kernels drop below the power limit, energy stops being proportional to time, and the time-optimal and energy-optimal configs can diverge.

### Spills
Four configs use local memory (register spills of 8–64 bytes per thread). None are winners. The worst, `v5b_128x256x32_8x8` (64 bytes), still reaches 24.6 TFLOP/s.

## Measurement bug found and fixed: short warmups under-read power

This was found during the first (JIT-era) sweep; it is a property of the GPU's power reporting, not of the kernels, so the fix carries over unchanged.

The first sweep used a 0.2 s screen warmup. **The screen stage under-read energy by up to 21% compared with the full protocol for the same kernel**: one config screened at 194 W but confirmed at 300 W. That produced a fake "efficient, low-power" frontier (kept as `tune_all_4096_max_warmup0.2.csv` and `m3_pareto_4096_max_warmup0.2_ARTIFACT.svg`).

| condition (same kernel) | measured power | time |
|---|---|---|
| from idle, 0.2 s warmup | 247–248 W | 6.65–6.71 ms |
| from idle, 2.0 s warmup | 294–296 W | 6.52–6.53 ms |
| right after a power-capped kernel, 0.2 s warmup | 291–295 W | 6.52–6.53 ms |
| full protocol (0.5 s warmup + 5 × 2 s) | 300 W | 6.51 ms |

- **First hypothesis, rejected:** the driver holds clocks down for a while after hitting the power limit. Screening right after a capped kernel read correctly.
- **Actual cause:** from idle, board power (or its reading) takes over a second to settle. In the sweep, each config's correctness check left the GPU idle just before its screen.
- **Fix:** 1.5 s screen warmup. Screen and confirm then agree within 1.4% on energy and 0.9% on time, and median screen CV fell from 4.4% to 0.2% (time) and 8.3% to 0.4% (energy).

**Lesson:** any energy number from a window under about 2 s needs at least 1.5 s of warmup at load. This is the default everywhere now, and the warmup is part of the cache key.
