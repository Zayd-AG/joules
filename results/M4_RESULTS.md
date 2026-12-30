# M4 results — power modes and config regret

**Setup:** RTX 5070 Ti, CUDA 13.3, WSL2, **native sm_120 build**, FP32 GEMM 4096³, the full M3 tuning space (117 configs) in each of six power modes. Modes are set by `scripts/set_mode.ps1 -Sweep` (admin): SM clock locks (`nvidia-smi -lgc`) plus power limit (`-pl`), reset to defaults afterwards (verified: 300 W limit, no clock lock).

> **Re-measured on the native build.** The first M4 sweep ran on the accidental JIT build (see `M5_RESULTS.md`); its data is frozen in `jit_build/`. The conclusions held and one got stronger: on the native build the *fastest* config and the *most energy-efficient* config differ in every clock-locked mode.

Quality in every mode: 0% background GPU use, no thermal throttling (max 74 °C at `max`), 0 correctness failures, M3's screen and confirm protocols with the 1.5 s warmup.

**Raw data:** `tune_all_4096x4096x4096_<mode>.csv`, `m4_tune_<mode>.log`. **Tables and plot:** `m4_regret.md` (`scripts/m4_regret.py`), `m4_efficiency.svg` (`scripts/plot_m4.py`).

## Headline: the config regret table

Regret = extra energy (or time) you pay by reusing the config tuned at `max` (v5b 128×128×8, 8×8, swizzle 8) instead of re-tuning for the mode.

| mode | measured power | SM clock (MHz) | energy-optimal config | best GFLOP/J | max-winner GFLOP/J | **energy regret** | fastest config | fastest = most efficient? | cuBLAS GFLOP/J |
|---|---|---|---|---|---|---|---|---|---|
| max | 300 W (capped) | 2512 | v5b 128×128×8 | 89.7 | 89.7 | **0%** | v5b 128×128×8 | yes | 104.7 |
| pl250 | 250 W (capped) | 2340 | v5b 128×128×8 | 99.7 | 99.7 | **0%** | v5b 128×128×8 | yes | 116.4 |
| c2000 | 170 W | 1980 | v5b 256×128×32 | 116.7 | 110.5 | **+5.6%** | v5b 64×128×8 | **no** | 131.0 |
| c1500 | 128 W | 1485 | v5b 256×128×16 | **119.9** | 111.2 | **+7.8%** | v5b 64×128×8 | **no** | **134.2** |
| c1000 | 92 W | 997 | v5b 256×128×16 | 114.2 | 110.0 | **+3.9%** | v5b 64×128×8 | **no** | 128.8 |
| c600 | 66 W | 600 | v5b 256×128×16 | 98.0 | 93.2 | **+5.2%** | v5b 64×128×8 | **no** | 107.4 |

## Findings

**1. The power cap hides energy differences between configs.** In `max` and `pl250`, every fast config sits at the power limit, so energy = limit × time and the fastest config is automatically the most efficient. Once the SM clock is locked below what the limit allows, configs run *below* the cap and draw different power for the same work. At `c1500` the five fastest configs (screen) span 1.218–1.326 J, a 9% energy spread.

**2. Time-optimal and energy-optimal configs diverge once off the cap.** In all four clock-locked modes the fastest config is `v5b 64×128×8` and the most efficient is a 256×128 tile:

| mode | fastest config: time / energy | energy-optimal config: time / energy | trade-off |
|---|---|---|---|
| c2000 | 6.29 ms / 1.348 J | 6.92 ms / 1.177 J | 10% slower, 13% less energy |
| c1500 | 8.26 ms / 1.346 J | 8.94 ms / 1.147 J | 8% slower, 15% less energy |
| c1000 | 12.07 ms / 1.385 J | 13.05 ms / 1.203 J | 8% slower, 13% less energy |
| c600 | 20.24 ms / 1.588 J | 21.36 ms / 1.402 J | 6% slower, 12% less energy |

**Tuning for time and assuming energy follows costs 12–15% extra energy in every clock-locked mode.** Reusing the `max` winner sits in between: 4–8% energy regret and 1–5% time regret.

**3. One config family is energy-optimal in every clock-locked mode: v5b 256×128 (BK 16 or 32).** A plausible mechanism, not yet profiled per mode: the large tile cuts DRAM and L2 traffic per FLOP, and memory traffic costs energy independent of the SM clock, so memory-frugal tiles matter more once SM power drops. The small 64×128 tile is fastest at low clocks because it makes more blocks (better load balance across 70 SMs) but moves more data. Confirming this needs Nsight Compute DRAM counters per mode.

**4. Energy efficiency peaks at about 1500 MHz, not at the lowest clock.** Best GFLOP/J rises from 89.7 at `max` to **119.9 at `c1500` (+34%)**, then falls to 98.0 at `c600`. Dynamic energy per GEMM (total minus idle power × time) for each mode's energy-optimal config:

| mode | time per GEMM | total J | dynamic J | idle power × time |
|---|---|---|---|---|
| max | 5.10 ms | 1.532 | 1.313 | 0.22 |
| pl250 | 5.51 ms | 1.378 | 1.153 | 0.23 |
| c2000 | 6.92 ms | 1.177 | 0.924 | 0.25 |
| c1500 | 8.94 ms | 1.147 | 0.847 | 0.30 |
| c1000 | 13.05 ms | 1.203 | 0.818 | 0.39 |
| c600 | 21.36 ms | 1.402 | 0.811 | 0.59 |

Dynamic energy falls with clock and voltage, then flattens below about 1500 MHz, where the voltage is presumably at its floor and slowing down no longer saves dynamic energy. The GPU's 28–43 W baseline, paid for longer as each GEMM slows, then dominates. This is the classic "race-to-idle vs. slow-and-steady" trade-off; on this GPU its optimum is near 1500 MHz: 57% less power (128 vs 300 W) for 75% more time per GEMM, and 25% less energy per GEMM.

**5. cuBLAS keeps its efficiency lead in every mode** (+12–17% GFLOP/J over our best). It follows the same curve, peaking at 134.2 GFLOP/J at `c1500`, and it too drops off the cap in clock-locked modes (188 W at c2000).

## Caveats
- Power is board-level (NVML instantaneous power, integrated). "Dynamic" energy subtracts the idle power measured at the start of each mode, which itself falls with clock locks (43 → 28 W), so the split is approximate.
- The memory clock was left at default in every mode. A Jetson-like budget would also lower it — a possible extension.
- One problem size (4096³). M5 repeats the mode sweep for reductions, softmax, tensor-core GEMM, attention and a full transformer layer.
