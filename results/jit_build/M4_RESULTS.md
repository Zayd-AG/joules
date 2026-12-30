# M4 results — power modes and config regret

**Setup:** RTX 5070 Ti, CUDA 13.3, WSL2, FP32 GEMM 4096³, the full M3 tuning space (117 configs) in each of six power modes. Modes are set by `scripts/set_mode.ps1 -Sweep` (admin): SM clock locks (`nvidia-smi -lgc`) plus power limit (`-pl`), reset to defaults afterwards. The reset was verified: 2580 MHz boost and a 300 W limit under load.

Quality on every mode:
- 0% background GPU use
- no thermal throttling
- 0 correctness failures
- screen and confirm protocols as in M3 (1.5 s warmup fix)

**Raw data:** `tune_all_4096x4096x4096_<mode>.csv`, `m4_tune_<mode>.log`.
**Tables and plot:** `m4_regret.md` (`scripts/m4_regret.py`), `m4_efficiency.svg` (`scripts/plot_m4.py`).

The `max` row reuses the M3 measurements from the cache (same GPU, driver, mode and protocol), so that mode took seconds.

## Headline: the config regret table

Regret = extra energy (or time) you pay by reusing the config tuned at `max` (v5b 128×128×8, 8×8, swizzle 8) instead of re-tuning for the mode.

| mode | measured power | SM clock | energy-optimal config | best GFLOP/J | max-winner GFLOP/J | **energy regret** | time regret | fastest = most efficient? | cuBLAS GFLOP/J |
|---|---|---|---|---|---|---|---|---|---|
| max | 300 W (capped) | 2550 | v5b 128×128×8 | 91.2 | 91.2 | **0%** | 0% | yes | 106.2 |
| pl250 | 250 W (capped) | 2355 | v5b 128×128×8 | 100.9 | 100.9 | **0%** | 0% | yes | 117.7 |
| c2000 | 166 W | 1950 | v5b 128×256×16 | 118.4 | 111.2 | **+6.5%** | +0.2% | **no** | 131.5 |
| c1500 | 125 W | 1485 | v5b 128×256×16 | **122.6** | 113.2 | **+8.2%** | +0.7% | **no** | **135.9** |
| c1000 | 92 W | 997 | v5b 128×256×16 | 113.9 | 109.4 | **+4.1%** | +1.3% | **no** | 129.0 |
| c600 | 66 W | 600 | v5b 128×256×16 | 97.1 | 92.6 | **+4.8%** | 0% | **no** | 108.1 |

## Findings

**1. The power cap hides energy differences between configs.** In `max` and `pl250`, every fast config sits at the power limit, so energy = limit × time and the fastest config is automatically the most efficient. Once the SM clock is locked below what the limit allows, configs run *below* the cap and draw different power for the same work. At `c2000`, the three fastest configs finish within 0.2% of each other in time but differ by 8% in energy (1.236–1.334 J). At `c1500` the spread is 20% (1.214–1.458 J).

**2. Re-tuning per power mode saves 4–8% energy at almost no speed cost.** The `max` winner is never more than 1.3% slower than the fastest config in any mode, but it costs 4.1–8.2% more energy than the energy-optimal one. Tuning for time and assuming energy follows is only safe while the GPU is power-capped.

**3. One config is energy-optimal in every clock-locked mode: v5b 128×256×16.** It is also the energy-delay-product winner at `c1500`, `c1000` and `c600`. It is 4–7% slower than the fastest config but draws 10–18% less power. A plausible mechanism, not yet profiled per mode: its larger tile cuts DRAM and L2 traffic per FLOP, and memory traffic costs energy independent of the SM clock. That would also explain why memory-frugal tiles matter more once SM power drops. Confirming this needs Nsight Compute DRAM counters per mode.

**4. Energy efficiency peaks at about 1500 MHz, not at the lowest clock.** Best GFLOP/J rises from 91.2 at `max` to **122.6 at `c1500` (+34%)**, then falls to 97.1 at `c600`. The dynamic energy per GEMM (total minus idle power × time) for the energy-optimal config explains why:

| mode | time per GEMM | total J | dynamic J | idle power × time |
|---|---|---|---|---|
| max | 5.02 ms | 1.507 | 1.309 | 0.20 |
| pl250 | 5.45 ms | 1.363 | 1.151 | 0.21 |
| c2000 | 7.00 ms | 1.161 | 0.910 | 0.25 |
| c1500 | 8.97 ms | 1.121 | 0.824 | 0.30 |
| c1000 | 13.1 ms | 1.207 | 0.813 | 0.39 |
| c600 | 21.5 ms | 1.416 | 0.810 | 0.61 |

Dynamic energy falls with clock and voltage, then flattens below about 1500 MHz. Below that point the voltage is presumably at its floor, so slowing down no longer saves dynamic energy. The GPU's 28–39 W baseline, paid for longer as each GEMM slows, then dominates. This is the classic "race-to-idle vs. slow-and-steady" trade-off, and on this GPU its optimum is near 1500 MHz: 41% less power (125 vs 300 W) for 44% more time per GEMM, and 26% less energy per GEMM.

**5. cuBLAS keeps its efficiency lead in every mode** (+9–15% GFLOP/J over our best). It follows the same curve, peaking at 135.9 GFLOP/J at `c1500`. Our gap to cuBLAS in efficiency is smaller than our gap in speed was at `max` (14%).

## Caveats
- Power is measured at the board level (NVML instantaneous power, integrated). "Dynamic" energy subtracts the idle power measured at the start of each mode, which itself falls with clock locks (39 → 28 W), so the split is approximate.
- The memory clock was left at default (14 GHz) in every mode. A Jetson-like budget would also lower it. That's a possible M4 extension.
- One problem size (4096³). The regret could differ for smaller or skinny GEMMs, where the M3b model's leave-one-size-out evaluation applies.
- Softmax and reduction sweeps move to M5 with those kernels.
