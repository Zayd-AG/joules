# M2 results — the GEMM ladder (v0 → v5)

**Setup:** RTX 5070 Ti (sm_120), CUDA 13.3, WSL2, mode `max` (300 W default limit), FP32. **Native sm_120 build** (see the note below). Raw data: `m2_bench.jsonl`, `m2_ncu_<kernel>.csv`, `m2_run.log`. Reproduce with `scripts/run_m2.sh` (`SKIP_PROFILE=1` for the benchmark only). Tables come from `scripts/summarize.py` and `scripts/ncu_table.py`.

> **These numbers replace the first M2 report.** Every build before M5 was compiled for compute_75 by mistake (a CMake ordering bug: `CMAKE_CUDA_ARCHITECTURES` was set after `project()`, which had already defaulted it to 75). The driver then JIT-compiled the PTX for sm_120 at load time and allocated registers differently: v5 used 141 registers instead of 111, which halved its occupancy and its speed. The bug and a JIT-vs-native comparison are in `M5_RESULTS.md`; the old numbers are frozen in `jit_build/`. Everything here was re-measured on the native build during the power-mode sweep.

**Data quality:** background GPU use 0% on every row but one (1%), idle power 39–45 W, time CV ≤ 0.6% on every row except v0 at 2048 (1.6%). The Nsight Compute table is unaffected by background load (ncu serializes kernels and locks clocks while profiling).

## Correctness
All runnable cases pass against cuBLAS (worst relative error 4.7e-5; `test_gemm --quick` re-run on the native build). Three cases are skipped: v5 requires K and N to be multiples of 4 (aligned `float4` loads), which it declares through `GemmImpl::supports`.

## Throughput and energy

| kernel | 2048: GFLOP/s | % cuBLAS | GFLOP/J | 4096: GFLOP/s | % cuBLAS | GFLOP/J | avg W (4096) |
|---|---|---|---|---|---|---|---|
| v0 naive | 381 | 1.3% | 6.0 | 382 | 1.2% | 4.5 | 129 |
| v1 coalesced | 3,089 | 10.6% | 16.2 | 2,438 | 7.7% | 13.0 | 231 |
| v2 smem 32×32 | 3,879 | 13.3% | 28.0 | 3,403 | 10.8% | 22.0 | 197 |
| v3 1D regblock 64×64, TM=8 | 11,375 | 39.0% | 53.5 | 11,138 | 35.4% | 46.6 | 282 |
| v4 2D regblock 128×128, 8×8 | 12,886 | 44.2% | 72.5 | 8,879 | 28.2% | 51.0 | 218 |
| v5 vectorized | 24,341 | **83.4%** | 94.5 | 24,215 | **76.9%** | 94.3 | 300 (capped) |
| cuBLAS | 29,182 | 100% | 114.1 | 31,497 | 100% | 123.6 | 300 (capped) |

GFLOP/J is total board energy, idle included. Dynamic-only values are in the raw JSONL (`gflop_per_J_dyn`).

**Target (≥ 50% of cuBLAS at 4096³): met by v5, at 76.9%** (83.4% at 2048). Under the JIT build v5 reached only 37%, and the first report wrongly called the target missed.

## Why each step helped (Nsight Compute, 4096³, one launch each)

| kernel | time ms | DRAM read MB | L2 MB | smem loads (M) | smem bank conflicts (M) | instructions (M) | regs/thread | occupancy | FMA pipe busy |
|---|---|---|---|---|---|---|---|---|---|
| v0 | 417 | 7,616 | 19,437 | 0 | 0 | 9,960 | 38 | 66% | 1.5% |
| v1 | 63.2 | 7,360 | 17,305 | 0 | 0 | 9,962 | 40 | 67% | 5.7% |
| v2 | 45.4 | 7,305 | 17,299 | 2,684 | 0 | 6,138 | 45 | 67% | 7.9% |
| v3 | 13.6 | 2,101 | 8,408 | 805 | 0.1 | 3,569 | 49 | 66% | 25.3% |
| v4 | 16.5 | 635 | 4,792 | 134 | 269 | 3,099 | 128 | 32% | 23.6% |
| v5 | 5.95 | 623 | 4,409 | 134 | 270 | 2,444 | 111 | 32% | 59.0% |
| cuBLAS | 4.48 | **287** | 3,529 | 102 | **0** | 2,400 | 210 | 17% | **76.8%** |

(The ideal compulsory DRAM read is A + B = 128 MB.)

**v0 → v1 (6.6×): coalescing.** The instruction count is identical (same math), and DRAM bytes barely change. What changed is how many memory transactions each warp-wide load needs: 32 threads reading 32 scattered addresses need up to 32 transactions; 32 adjacent addresses need one. The cost was transaction count, not bytes.

**v1 → v2 (only 1.4×): a surprise worth explaining in interviews.** Manual 32×32 shared-memory tiling barely changed DRAM or L2 traffic (7.36 → 7.31 GB). The hardware L1 cache was *already* tiling v1's access pattern: a warp reuses one row of A (broadcast) and a contiguous strip of B, which L1 holds. Tiling only pays when the tile is bigger than what the cache captures for free. v2's gain came from fewer instructions (10.0 → 6.1 G), not less traffic.

**v2 → v3 (3.3×): register blocking and bigger tiles.** Each thread produces 8 outputs. Shared-memory loads fell 3.3× (2,684 → 805 M), the 64×64 tile cut DRAM reads 3.5× (7.3 → 2.1 GB), and instructions fell 42%. FMA busy went from 7.9% to 25.3%.

**v3 → v4 (0.8×, a regression): 2D micro-tiles at a price.** 8×8 outputs per thread cut smem loads another 6× and DRAM reads 3.3× (2.1 GB → 635 MB). Yet v4 is *slower* than v3:
- **Registers jumped to 128/thread**, halving occupancy (66% → 32%), so fewer warps are resident to hide latency.
- **Bank conflicts appeared: 269 M**, two per shared-memory load. Threads read `Bs[k][tc + j]` with `tc = (tid % 16) * 8`, a stride of 8 floats, so every fourth thread hits the same bank and the loads serialize.
- With fewer warps to switch between, each serialized load stalls the pipe: FMA busy fell slightly (25% → 24%) even though the work per load went up. Stall-reason counters were not collected, so this is the most likely explanation rather than a measured one. Under the JIT build v4 was 1.5× *faster* than v3, because JIT inflated v3's instruction count; the ranking of these two kernels depends on the compiler.

**v4 → v5 (2.8×): vectorization.** `float4` loads cut instructions 21% (3,099 → 2,444 M), registers fell to 111, and FMA busy jumped from 24% to 59%. The bank conflicts are unchanged (270 M) because the thread→column mapping is the same: vectorizing doesn't fix a bad access pattern, but with half the instructions the remaining conflicts are hidden much better.

## The remaining gap to cuBLAS (23% at 4096)
cuBLAS here is `cutlass_80_simt_sgemm_256x128_8x4`, a CUTLASS SIMT kernel built for Ampere; FP32 GEMM has no Blackwell-specific path. Compared with v5 it has:
1. **2.2× less DRAM traffic** (287 vs 623 MB, closer to the 128 MB minimum): bigger 256×128 tiles and, most likely, block ordering that lets neighbouring blocks share data in L2.
2. **Zero bank conflicts** (vs 270 M), from a conflict-free warp layout.
3. **FMA units 77% busy vs 59%**: most likely a multi-stage shared-memory pipeline (the `_8x4` suffix), so the math never waits for loads.

These became the three changes in v5b (M3): a conflict-free mapping, double buffering and a block swizzle, plus a tile-size sweep. M3 measures how much each one is actually worth.

## Energy observations
- **Every fast kernel is power-capped.** v5 and cuBLAS both run pinned at the 300 W limit, so their energy is simply 300 W × time and efficiency tracks speed one-for-one: v5 reaches 77% of cuBLAS's speed and 76% of its GFLOP/J. Slower kernels (v1, v2, v4) draw well under the cap. This is the starting point for M4: lowering the clock takes kernels off the cap, and then configs can differ in energy for the same speed.
- The GEMM ladder cut energy per 4096³ GEMM **27×** (v0 → v5: 46.5 J → 1.70 J).
