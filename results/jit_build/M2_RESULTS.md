# M2 results — the GEMM ladder (v0 → v5)

**Setup:** as M1 (RTX 5070 Ti, CUDA 13.3, WSL2, mode `max`, FP32). Raw data: `m2_bench.jsonl`, `m2_ncu_<kernel>.csv`, `m2_correctness.txt`. Reproduce with `scripts/run_m2.sh` (`SKIP_PROFILE=1` for the benchmark only). Tables come from `scripts/summarize.py` and `scripts/ncu_table.py`.

> **Data quality.** The first M2 run was contaminated by other apps using the GPU: 7–10% utilization while our benchmark was idle. That raw data is kept as `m2_bench_provisional.jsonl`. The same contamination explains why every M1 number, cuBLAS included, came out 13–27% slow. Since then `joules_bench` records background utilization (`bg_util_pct`) and warns above 2%. **The table below is from a clean re-run:**
> - 0% background use on every row
> - idle power 38–40 W
> - time CV ≤ 0.7% and energy CV ≤ 0.9% on every row
> - no thermal throttling (max 68 °C)
>
> The Nsight Compute table was not affected: ncu serializes kernels and locks clocks while profiling.

## Correctness
54/54 runnable cases pass vs cuBLAS (worst 4.7e-5 relative error). 3 are skipped: v5 requires K and N to be multiples of 4 (aligned `float4` loads), which it declares through `GemmImpl::supports`.

## Throughput and energy (clean re-run)

| kernel | 2048: GFLOP/s | % cuBLAS | GFLOP/J | 4096: GFLOP/s | % cuBLAS | GFLOP/J | avg W (4096) |
|---|---|---|---|---|---|---|---|
| v0 naive | 386 | 1.3% | 6.4 | 383 | 1.2% | 4.7 | 122 |
| v1 coalesced | 3,118 | 10.6% | 19.0 | 2,438 | 7.6% | 14.1 | 213 |
| v2 smem 32×32 | 3,821 | 13.0% | 28.7 | 3,349 | 10.5% | 21.9 | 193 |
| v3 1D regblock 64×64, TM=8 | 8,569 | 29.0% | 45.5 | 6,780 | 21.2% | 41.1 | 205 |
| v4 2D regblock 128×128, 8×8 | 11,872 | 40.2% | 73.3 | 10,062 | 31.5% | 68.5 | 187 |
| v5 vectorized | 14,257 | **48.3%** | 83.9 | 11,871 | **37.1%** | 76.5 | 195 |
| cuBLAS | 29,500 | 100% | 113.3 | 31,985 | 100% | 123.1 | 300 (capped) |

GFLOP/J is total board energy, idle included. Dynamic-only values are in the raw JSONL (`gflop_per_J_dyn`).

**Target (≥ 50% of cuBLAS at 4096³): missed. v5 reaches 37.1%** (48.3% at 2048). The causes are identified below and feed into M3.

## Why each step helped (Nsight Compute, 4096³, one launch each)

| kernel | time ms | DRAM read MB | L2 MB | smem loads (M) | smem bank conflicts (M) | instructions (M) | regs/thread | occupancy | FMA pipe busy |
|---|---|---|---|---|---|---|---|---|---|
| v0 | 417 | 8,163 | 21,384 | 0 | 0 | 9,298 | 40 | 66% | 0.8% |
| v1 | 61.1 | 7,395 | 17,354 | 0 | 0 | 9,298 | 40 | 67% | 5.4% |
| v2 | 46.7 | 7,343 | 17,336 | 2,684 | 0 | 6,668 | 47 | 67% | 7.6% |
| v3 | 21.9 | 2,106 | 8,546 | 805 | 8.5 | 6,121 | 59 | 66% | 17.5% |
| v4 | 14.8 | 1,129 | 4,859 | 134 | 268 | 3,297 | 156 | 17% | 26.0% |
| v5 | 12.7 | 1,117 | 4,454 | 134 | 268 | 2,696 | 141 | 17% | 27.3% |
| cuBLAS | 4.48 | **298** | 3,537 | 102 | **0** | 2,400 | 210 | 17% | **76.9%** |

(The ideal compulsory DRAM read is A + B = 128 MB.)

**v0 → v1 (6.8×): coalescing.** The instruction count is identical (same math), and DRAM bytes barely change. What changed is how many memory transactions each warp-wide load needs. When 32 threads read 32 scattered addresses, the hardware issues up to 32 separate transactions; 32 adjacent addresses take one. The cost was transaction count, not bytes.

**v1 → v2 (only 1.3×): a surprise worth explaining in interviews.** Manual 32×32 shared-memory tiling barely changed DRAM or L2 traffic (7.4 → 7.3 GB). The hardware L1 cache was *already* tiling v1's access pattern: a warp reuses one row of A (broadcast) and a contiguous strip of B, which the L1 holds. Tiling only pays off when the tile is bigger than what the cache captures for free. v2's gain came from fewer instructions (9.3 → 6.7 G), not less traffic.

**v2 → v3 (2.1×): register blocking + bigger tiles.** Each thread now produces 8 outputs. Shared-memory loads fell 3.3× (2,684 → 805 M), and the 64×64 tile cut DRAM reads 3.5× (7.3 → 2.1 GB). The FMA units went from 7.6% to 17.5% busy.

**v3 → v4 (1.5×): 2D micro-tiles, at a price.** 8×8 outputs per thread cut smem loads another 6× (805 → 134 M) and halved DRAM traffic again. But:
- **Registers jumped to 156/thread, so occupancy fell from 66% to 17%.** Fewer warps are resident to hide latency. This is the classic ILP-vs-occupancy trade-off, and here ILP won.
- **Bank conflicts appeared: 268 M** (2 per smem load). Threads in a warp read `Bs[k][tc + j]` with `tc = (tid % 16) * 8`, a stride of 8 floats. Every 4th thread hits the same bank, so loads serialize.

**v4 → v5 (1.17×): vectorization.** `float4` loads cut instructions 18% (3,297 → 2,696 M). The bank conflicts are unchanged (268 M) because the thread→column mapping is the same. Vectorizing doesn't fix a bad access pattern.

## The remaining gap to cuBLAS
cuBLAS here is `cutlass_80_simt_sgemm_256x128_8x4`. That is a CUTLASS SIMT kernel built for Ampere; FP32 GEMM has no Blackwell-specific path. Compared with v5 it has:
1. **3.7× less DRAM traffic** (298 vs 1,117 MB, close to the 128 MB minimum). It uses bigger 256×128 tiles, and it most likely orders blocks so that neighbours share data in L2 (block swizzling/rasterization).
2. **Zero bank conflicts** (vs 268 M), from a conflict-free warp layout.
3. **FMA units 77% busy vs 27%.** It most likely double-buffers shared memory, loading tile k+1 while computing tile k, so the math never waits for loads.

Each of these is a concrete next step, and several are parameters the M3 autotuner can sweep:

| fix | expected effect | where |
|---|---|---|
| conflict-free thread→column mapping (interleave each thread's float4 columns) | removes the 268 M conflicts | v5b, M3 |
| larger tiles (128×256, BK=16) | less DRAM/L2 traffic | M3 sweep |
| block swizzle for L2 locality | DRAM traffic closer to 300 MB | v5b |
| double-buffered shared memory | overlap load/compute | v5b |

## Energy observations
- **Efficiency tracks speed, but not one-for-one.** v5 runs at 37% of cuBLAS's speed but reaches 62% of its energy efficiency (76.5 vs 123.1 GFLOP/J), because it draws much less power (195 W vs 300 W). cuBLAS runs pinned at the 300 W limit (power-cap reason bit set). This is the first hint for M4: under a power cap, a slower kernel that draws less power may close much of the efficiency gap.
- The GEMM ladder cut energy per GEMM **19×** (v0 → v5 at 4096: 43.8 J → 2.26 J).
