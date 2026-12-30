# Joules — energy-aware CUDA kernel autotuning and a caching GPU allocator

Joules is a C++17/CUDA toolkit with three parts:
- it measures how much **energy** a GPU kernel uses;
- it tunes kernels to minimize time, energy, energy-delay product (EDP), or time under a power cap;
- it shows how the best choice shifts when the GPU runs in a lower-power mode.

It also includes a stream-aware caching device allocator benchmarked against `cudaMalloc` and `cudaMallocAsync`. Every number below was measured on one RTX 5070 Ti, and the reports in [`results/`](results/) explain how each was obtained.

**Why:** embedded GPUs such as Jetson Orin and Thor run in fixed power modes (Thor: 40–130 W). A kernel tuned at full power is usually re-used everywhere. This project measures what that costs and what to do instead, using a desktop GPU with locked clocks and power limits to emulate the modes.

## Headline results

| | result | report |
|---|---|---|
| **Power modes** | Off the power cap, the fastest config is never the most energy-efficient: tuning for time wastes **12–15% energy** in every clock-locked mode, and reusing the full-power winner wastes 4–8%. GEMM efficiency peaks at ~1500 MHz, **+34% GFLOP/J** over full power. | [M4](results/M4_RESULTS.md) |
| **Transformer layer** | One Llama-7B decoder layer (2048-token prefill): **1.31 → 0.96 mJ/token (−27%)** by locking the SM clock at 2000 MHz; the same setting is the energy optimum for every workload tested. | [M5](results/M5_RESULTS.md) |
| **FP32 SGEMM** | Naive (1.2% of cuBLAS) → hand-tuned **85.7% of cuBLAS** at 4096³ (26.9 TFLOP/s), 27× less energy per GEMM than naive. | [M2](results/M2_RESULTS.md), [M3](results/M3_RESULTS.md) |
| **Tensor cores** | FP16 `mma.sync` + `ldmatrix` + `cp.async` GEMM at **78 TFLOP/s, 84% of cuBLAS**. | [M5](results/M5_RESULTS.md) |
| **Fused attention** | FlashAttention-2-style kernel: **6.7× faster and 6.3× less energy** than unfused attention at S = 4096. | [M5](results/M5_RESULTS.md) |
| **Learned cost model** | Gradient-boosted trees predict energy per FLOP; model-guided search reaches within 1% of the optimum measuring **3.4× fewer** configs than random search, and picks configs for unseen power modes within 0.6%. | [M3b](results/M3B_RESULTS.md) |
| **Allocator** | 36–49 ns per alloc/free, **7× faster than `cudaMallocAsync`** and 53× faster than `cudaMalloc` on a training trace; clean under memcheck, racecheck and synccheck. `cudaMallocAsync` still wins the multi-stream trace (0.95 vs 1.25 ms/step) — see why in the report. | [M6](results/M6_RESULTS.md) |

### The config-regret table (FP32 GEMM 4096³, 117 configs per mode)

| mode | power | best GFLOP/J | energy regret of reusing the full-power winner | fastest config = most efficient? |
|---|---|---|---|---|
| max (300 W) | 300 W, capped | 89.7 | 0% | yes |
| pl250 | 250 W, capped | 99.7 | 0% | yes |
| SM clock 2000 MHz | 170 W | 116.7 | +5.6% | no |
| SM clock 1500 MHz | 128 W | **119.9** | +7.8% | no |
| SM clock 1000 MHz | 92 W | 114.2 | +3.9% | no |
| SM clock 600 MHz | 66 W | 98.0 | +5.2% | no |

While the GPU sits at its power limit, energy = limit × time, so the fastest config is automatically the cheapest. Once clocks are locked below the limit, kernels draw different power for the same work and the rankings split.

![GFLOP/J across power modes](results/m4_efficiency.svg)
![Energy per token across power modes](results/m5_energy_per_token.svg)
![Roofline](results/m5_roofline.svg)

## What's inside

**Measurement** (`include/joules/power.hpp`, `bench.hpp`)
- A background NVML power sampler, integrated over each timed window. The board's energy counter proved unreliable under WSL.
- Each measurement: idle-power baseline, warmup, then repeated trials; median and coefficient of variation are reported.
- Throttling, power-cap and background-GPU-use flags are recorded on every measurement.
- Repeatability: < 2% CV across 10 separate processes.

**Kernels** (`src/kernels/`)
- FP32 GEMM ladder v0–v5b: coalescing, shared-memory tiling, 1D/2D register blocking, `float4` loads, a conflict-free shared-memory layout, double buffering and block swizzle.
- FP16 tensor-core GEMM written in inline PTX.
- Online softmax, reductions, FlashAttention-2-style fused attention, and a full Llama-7B decoder layer.
- Microbenchmarks for the measured roofline ceilings.

**Autotuner** (`apps/joules_tune.cpp`)
- 117 compile-time template instantiations, filtered by shared-memory, register and divisibility constraints.
- Two-stage racing: every config gets a short screen, then the finalists are re-measured with the full protocol.
- Four objectives: time, energy, EDP, and time under a power cap.
- Results are cached by GPU, driver, build and protocol.

**Learned cost model** (`scripts/costmodel.py`, scikit-learn)
- Gradient-boosted trees and an MLP, trained on compiled-kernel features plus power-mode knobs.
- Evaluated on held-out power modes and held-out problem sizes, plus a simulated model-guided search.

**Power modes** (`scripts/set_mode.ps1`, admin): applies `nvidia-smi -pl` / `-lgc`, verifies the mode took effect, runs the whole sweep, and resets the GPU afterwards.

**Caching allocator** (`include/joules/allocator.hpp`)
- Small and large pools, best-fit with splitting and coalescing.
- `record_stream` with event-deferred frees, so a block isn't reused while another stream still uses it.
- On out-of-memory: release cached segments and retry once.
- Statistics, and an invariant checker the tests run after every operation.

## Things that went wrong, and what they taught

- **Every build before M5 was JIT-compiled for the wrong GPU.** CMake's CUDA architecture was set after `project()`, so all kernels shipped as compute_75 PTX. The driver's JIT gave one kernel 141 registers instead of 111, which halved its speed. The bug was found when `cp.async` refused to compile. All results were re-measured on a native build; the old ones are frozen in [`results/jit_build/`](results/jit_build/). The sweep script now refuses to run on a non-sm_120 build.
- **That bug had also produced a wrong explanation.** The first M3 report credited removing shared-memory bank conflicts for v5b's gain. Turning each change off in turn on the native build showed the block swizzle (29% less DRAM traffic) carries almost all of it.
- **Short measurement windows under-read power by up to 21%** when started from idle. The protocol now warms up for ≥ 1.5 s.
- **A tensor-core peak benchmark read 2× too high** because the compiler deleted half the work. The SASS showed it.

## Limitations

- A desktop GPU with locked clocks is an emulation of Jetson power modes, not a Jetson: memory clocks, power rails and idle power differ.
- NVML reports board-level power from roughly 10 ms samples. Per-op numbers come from running each op in a loop on its own.
- WSL2 on Windows: no driver-side profiling of some counters, and power control has to happen from Windows.
- One GPU, one driver, mostly square problem sizes. Model transfer to new sizes is the weak spot (8.6% regret).

## Build and run

Requires WSL2 Ubuntu with the CUDA Toolkit ≥ 12.8 (install the toolkit only; never a Linux driver inside WSL), CMake ≥ 3.24, and a Python venv with scikit-learn for the analysis scripts.

```bash
scripts/build.sh                                  # native sm_120 build
ctest --test-dir build --output-on-failure        # correctness: GEMM, ops, allocator
./build/joules_bench --kernel gemm_v5 --size 4096 --mode max
./build/joules_tune  --size 4096 --mode max --cap 200
./build/joules_ops   --op attn --mode max
scripts/run_m6.sh                                 # allocator tests, sanitizers, benchmarks
```

To sweep every power mode, run this from an elevated PowerShell on Windows. It applies each mode, runs `scripts/run_mode_all.sh` inside WSL, and resets the GPU at the end:

```powershell
scripts/set_mode.ps1 -Sweep
```

**CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs without a GPU. It does two things:
- compiles everything natively for sm_120 and checks that the kernels really are sm_120 code;
- regenerates every committed table and plot from the committed measurements, failing if any is stale.

The GPU tests (`ctest`, compute-sanitizer) run locally.

Design and milestones: [SPEC.md](SPEC.md). Per-milestone reports: [`results/M1_RESULTS.md`](results/M1_RESULTS.md) … [`M6_RESULTS.md`](results/M6_RESULTS.md).
