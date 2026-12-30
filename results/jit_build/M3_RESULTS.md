# M3 results — v5b and the autotuner

**Setup:** as M2 (RTX 5070 Ti, CUDA 13.3, WSL2, mode `max` = default 300 W limit, FP32, 4096³). 0% background GPU use; idle 35–40 W; max 68 °C, no thermal throttling.

**Raw data:**
- `tune_all_4096x4096x4096_max.csv`: every screened and confirmed row, with tile parameters, registers, shared memory, spills and occupancy.
- `m3_tune_4096_max.log`
- `m3_ncu_gemm_v5b.csv`
- `m3_correctness.txt`
- `tune_cache.tsv`

**Plot:** `m3_pareto_4096_max.svg`.

**Reproduce:** `./build/joules_tune --size 4096 --mode max --cap 200`, then `python3 scripts/plot_pareto.py results/tune_all_4096x4096x4096_max.csv`.

## Headline

| | GFLOP/s | % cuBLAS | GFLOP/J | J per GEMM |
|---|---|---|---|---|
| v5, M2 default tile (128×128×8, 8×8) | 11,868 | 37.2% | 59.8 | 2.30 |
| v5, best tile found by the tuner (64×256×32, 8×8), screen | 23,852 | 74.8% | — | — |
| **v5b, best = default (128×128×8, 8×8, swizzle 8)** | **27,361** | **85.9%** | **91.2** | **1.51** |
| cuBLAS (`cutlass_80_simt_sgemm_256x128_8x4`) | 31,866 | 100% | 106.2 | 1.29 |

**The M2 target (≥ 50% of cuBLAS at 4096³) is now met: 85.9%.** This also beats the ≥ 70% stretch target. Energy per GEMM fell 34% relative to M2's v5.

Two separate effects, measured separately:
- **Tile shape alone, with no code changes, is worth 2.0×.** Tuning v5's tile parameters took it from 11,868 to 23,852 GFLOP/s. The M2 default tile was a poor choice for v5.
- **The v5b code changes add 15% on top of the best v5 tile**, and they make the space much less sensitive to tile choice. The median v5b config reaches 23,343 GFLOP/s vs 16,060 for v5, and the worst v5b config (18,641) beats 75% of v5 configs.

## v5b: the three fixes from the M2 profile, verified with Nsight Compute

| kernel | time ms (ncu) | DRAM read MB | L2 MB | smem loads (M) | bank conflicts ld / st (M) | instructions (M) | regs | occupancy | FMA pipe busy |
|---|---|---|---|---|---|---|---|---|---|
| v5 | 12.69 | 1,117 | 4,454 | 134 | 268 / 18.2 | 2,696 | 141 | 17% | 27% |
| **v5b** | **5.17** | **392** | 4,369 | 134 | **0.1 / 2.4** | 2,486 | 128 | 32% | **68%** |
| cuBLAS | 4.48 | 298 | 3,537 | 102 | 0 / 0 | 2,400 | 210 | 17% | 77% |

1. **Conflict-free shared-memory layout.** v5 gave each thread 8 contiguous columns, so a quarter-warp's `float4` reads landed 8 floats apart and every bank was hit twice. v5b splits each thread's micro-tile into `float4` strips spaced `4·BN/TN` apart, so a quarter-warp reads 32 consecutive floats. The transposed A store also conflicted; padding each A row by 4 floats shifts the conflicting writes 16 banks apart. **Load conflicts: 268 M → 0.1 M.**
2. **Double buffering.** Two shared-memory stages. The next tile's global loads are issued into registers before computing on the current stage, then written to the other stage. That leaves one `__syncthreads` per k-tile instead of two. **FMA pipe busy: 27% → 68%.** cuBLAS reaches 77%.
3. **Block swizzle.** Blocks launch in a 1D grid, and groups of 8 walk down a column of C tiles before moving right, so concurrently running blocks share B tiles in L2. **DRAM reads: 1,117 → 392 MB** (cuBLAS 298, ideal 128). Ablation, same tile with swizzle on vs off, confirmed protocol: 5.023 vs 5.241 ms, **4.3% faster**.

Register use also fell (141 → 128), which doubled the resident blocks per SM (occupancy 17% → 32%).

**Remaining gap to cuBLAS (14%):** 30% more DRAM traffic, 3.5% more instructions, and 9 points less FMA utilization. cuBLAS uses a 256×128 tile with a 4-stage pipeline (the `_8x4` suffix). Our larger tiles spilled registers (see below), so closing this gap needs warp-level tiling, which is out of scope for M3.

## The autotuner (`joules_tune`)

- **Search space:** BM, BN ∈ {64, 128, 256}; BK ∈ {8, 16, 32}; TM, TN ∈ {4, 8}, for both v5 and v5b, plus 2 swizzle-off v5b points for the ablation. A **compile-time constraint filter** drops invalid points before they are instantiated:
  - thread count between 64 and 512
  - whole loads per thread
  - shared memory ≤ 99 KiB
  - a register-pressure bound

  That leaves **117 kernels (69 v5, 48 v5b)**. All pass correctness: 883 cases, 0 failures, worst relative error 4.7e-5.
- **Two-stage search ("racing").** Stage 1 screens every config with a short protocol (3 trials × 0.4 s, 1.5 s warmup) in a shuffled order, so slow drift doesn't favor early configs. Stage 2 re-measures the finalists with the full 5 × 2 s protocol:
  - the screen-stage Pareto set
  - the top 3 by time, by energy and by EDP
  - the top 3 under `--cap`
  - two baselines

  **Winners come only from confirmed measurements.** Total time: 349 s of screening plus about 2 minutes of confirming.
- **Objectives:** time, energy, energy-delay product, and throughput under a power cap.
- **Cache:** `tune_cache.tsv`, keyed by (GPU UUID, driver, kernel, M, N, K, mode, protocol). Re-runs skip points already measured under the same conditions. The protocol, warmup included, is part of the key, so results from different protocols never mix.
- **Budget mode** (`--budget N`): random sampling plus local refinement over one-parameter neighbors. It is the baseline M3b's learned model will compete against.

### Result at `max` mode: time-optimal = energy-optimal

| objective | winner |
|---|---|
| time | v5b 128×128×8, 8×8, g8 |
| energy | same |
| EDP | same |
| throughput under 200 W | v5 128×128×8, 8×8 (the M2 default tile): 11,868 GFLOP/s at 198 W |

They coincide, and the plot shows why. **78 of 117 configs, including every config faster than 15.8 TFLOP/s, run pinned at the 300 W limit.** At a fixed power, energy = 300 W × time, so the configs lie on a straight line through the origin and the fastest is also the cheapest. The Pareto frontier collapses to a single point.

This is the hypothesis M4 tests. With SM clocks locked lower, kernels drop below the power limit, energy stops being proportional to time, and the time-optimal and energy-optimal configs can diverge.

### Spills
Nine configs use local memory: register spills of 8–120 bytes per thread, all with 8×8 micro-tiles on 256-wide tiles. None are among the winners. The worst v5b spillers (104–120 bytes) still reach 22.7–23.2 TFLOP/s.

## Measurement bug found and fixed: short warmups under-read power

The first sweep used a 0.2 s screen warmup. **The screen stage under-read energy by up to 21% compared with the full protocol for the same kernel.** For example, `v5_128x256x32_8x8` screened at 194 W and 98.5 GFLOP/J, but confirmed at 300 W and 70.4 GFLOP/J. That produced a fake "efficient, low-power" frontier (kept as `tune_all_4096_max_warmup0.2.csv` and `m3_pareto_4096_max_warmup0.2_ARTIFACT.svg`).

Diagnosis, with controlled experiments (`--only` runs one config, or a fixed sequence):

| condition | measured power | time |
|---|---|---|
| from idle, 0.2 s warmup | 247–248 W | 6.65–6.71 ms |
| from idle, 2.0 s warmup | 294–296 W | 6.52–6.53 ms |
| right after a power-capped kernel, 0.2 s warmup | 291–295 W | 6.52–6.53 ms |
| full protocol (0.5 s warmup + 5 × 2 s) | 300 W | 6.51 ms |

- **First hypothesis, rejected:** that the driver holds clocks down for a while after hitting the power limit. Screening right after a capped kernel read correctly.
- **Actual cause:** from idle, board power, or the reading of it, takes over a second to settle. In the sweep, each config's correctness check (a 64 MB download and CPU compare) left the GPU idle just before its screen.
- **Fix:** 1.5 s screen warmup. **After the fix, screen and confirm agree within 1.4% on energy and 0.9% on time.** Median screen CV fell from 4.4% to 0.2% for time and from 8.3% to 0.4% for energy, so the GPU's clocks were also still ramping in the short window.

**Lesson for M4 and beyond:** any energy number from a window under about 2 s needs at least 1.5 s of warmup at load. This is now the default, and the warmup is part of the cache key.
