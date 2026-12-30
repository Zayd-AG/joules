# Joules — Energy-Aware CUDA Kernel Autotuner & Caching Allocator

**One-line pitch:** a C++17/CUDA toolkit that finds the GPU kernel configuration doing the most work *per joule* under a given power cap, and a stream-aware caching device allocator, both measured with NVML energy counters and Nsight Compute.

**Why it matters to NVIDIA:** the Systems Software intern role lists "GPU system software components (runtime, math libraries) with focus on power and performance" for both integrated (Jetson Orin/Thor) and discrete GPUs. Jetson parts ship with fixed power modes (e.g. Thor: 40–130 W). The fastest kernel config at full power is often *not* the most efficient one under a cap. Joules measures that gap.

---

## 1. Goals and non-goals

### Goals
1. Hand-written CUDA kernels (GEMM, softmax, reduction), each in several variants that progressively apply architecture-level optimizations.
2. An accurate, reproducible **energy measurement harness**: time with CUDA events, energy from NVML, a background sampler thread, idle-power subtraction, and repeated trials.
3. An **autotuner** that sweeps compile-time kernel parameters and picks the winner for one of four objectives: min time, min energy/op, min energy-delay product (EDP), or max throughput under a power cap.
4. **Power-mode emulation** on a desktop GPU (power limit + locked clocks) to mimic Jetson-style modes. The headline result shows how the optimal config shifts across modes.
5. A **caching device allocator** (size-class bins, block splitting and coalescing, per-stream pools, safe cross-stream reuse, thread-safe), benchmarked against `cudaMalloc` and `cudaMallocAsync`.
6. A results write-up with plots (Pareto frontiers, roofline) explaining *why* each variant wins, backed by profiler counters.

### Non-goals
- Beating cuBLAS. cuBLAS is the correctness reference and the performance ceiling. Getting within a stated % of it is enough.
- Multi-GPU and distributed work.
- A general-purpose JIT. Kernel configs are compile-time template instantiations.

---

## 2. Environment

| Item | Value |
|---|---|
| GPU | GeForce RTX 5070 Ti (Blackwell, compute capability 12.0 → `sm_120`), 16 GB, default power limit 300 W |
| Host OS | Windows 11 + WSL2 Ubuntu 26.04 (driver lives on Windows; WSL sees `/usr/lib/wsl/lib/libcuda.so`) |
| Toolkit | CUDA Toolkit ≥ 12.8 (13.x preferred) from NVIDIA's `wsl-ubuntu` repo. **Never install a Linux driver inside WSL.** |
| Build | CMake ≥ 3.24, `CMAKE_CUDA_ARCHITECTURES=120`, C++17, `-O3 -lineinfo` |
| Libraries | CUDA runtime, cuBLAS (reference), NVML (`libnvidia-ml.so` from the WSL driver libs) |
| Analysis | Python 3 + pandas + matplotlib; Nsight Compute (`ncu`) for counters |

**Known environment risks** (each needs checking in M0):
- `nvmlDeviceGetTotalEnergyConsumption` may be unsupported under WSL. If so, fall back to integrating `nvmlDeviceGetPowerUsage` samples (trapezoidal rule).
- `nvidia-smi -pl` and `-lgc` need admin and must run from **Windows** (an elevated PowerShell), not WSL.
- Nsight Compute in WSL needs GPU performance counters enabled for all users (NVIDIA Control Panel → Developer → Manage GPU Performance Counters). If unavailable, run `ncu` on native Windows against a Windows build.
- Host GCC 15 may be newer than nvcc supports. Use `-allow-unsupported-compiler` or install `g++-14`.

---

## 3. Architecture

```
joules/
├── CMakeLists.txt
├── include/joules/
│   ├── power.hpp        # PowerSampler, EnergyMeter
│   ├── timer.hpp        # CUDA-event timer
│   ├── bench.hpp        # measurement protocol (warmup, trials, stats)
│   ├── registry.hpp     # kernel config registry for the autotuner
│   ├── allocator.hpp    # CachingAllocator
│   └── check.hpp        # CUDA_CHECK / NVML_CHECK / CUBLAS_CHECK macros
├── src/
│   ├── power.cpp
│   ├── bench.cpp
│   ├── allocator.cpp
│   └── kernels/
│       ├── gemm.cu       # v0–v6 GEMM variants, templated
│       ├── softmax.cu
│       └── reduce.cu
├── apps/
│   ├── joules_bench.cpp  # run one kernel/config, emit JSON
│   ├── joules_tune.cpp   # autotuner CLI
│   ├── alloc_bench.cpp   # allocator benchmarks
│   └── power_probe.cpp   # M0: report NVML capabilities + idle power
├── tests/                # correctness tests vs cuBLAS / CPU reference
├── scripts/
│   ├── set_mode.ps1      # apply/reset emulated power modes (run as admin on Windows)
│   ├── plot_pareto.py
│   └── plot_roofline.py
└── results/              # committed CSV/JSON + generated PNGs
```

### M0 findings (2026-12-28, RTX 5070 Ti, driver 621.24, CUDA 13.3, WSL2)
- **The NVML energy counter is unusable under WSL2.** At a steady ~55 W idle it reported 48–100 W in successive 250 ms windows, and 6–8× too high over 5 s windows (367–462 W idle, ~510 W under load on a 300 W card). **The instantaneous power field (`NVML_FI_DEV_POWER_INSTANT`) is sane** and agrees with Windows `nvidia-smi`. Decision: integrated instantaneous power is the default energy source. The counter is recorded only for comparison (`--use-energy-counter` to opt in).
- Power readings update every ~100 ms, so the default trial length is now 2 s (≥ 20 updates).
- **Power-limit range is only 250–300 W** on this card, so `-pl` alone can't emulate Jetson-class budgets. Power modes in 3.5 must rely mainly on **SM clock locking** (`-lgc`), with the power limit as a secondary lever.

### 3.1 Energy measurement (`power.hpp`)
- `PowerSampler`: a `std::thread` polls NVML at a configurable interval (default 5 ms) into a lock-free ring buffer of `(t_ns, power_mW)`. Start and stop are bracketed around the measured region.
- `EnergyMeter::measure(fn)` returns `{seconds, joules_total, joules_dynamic, avg_W, peak_W, samples}`.
  - **Primary source (revised after M0):** trapezoidal integration of instantaneous power samples.
  - **Optional:** the delta of `nvmlDeviceGetTotalEnergyConsumption` (mJ). It's always recorded, but used only with `--use-energy-counter` on platforms where `power_probe` reports it consistent.
  - `joules_dynamic = joules_total − idle_W × seconds`, where `idle_W` is measured once per session after a 2 s quiet period.
- NVML's power readings are averaged over roughly 10–100 ms windows, so **each measurement repeats the kernel until the window is ≥ 1 s**. Energy per launch = total / launches.

### 3.2 Measurement protocol (`bench.hpp`)
1. Warm up for 200 ms (reaches boost clocks and steady temperature).
2. Run K = 5 trials. Each trial is a timed region of ≥ 1 s, with CUDA events around the whole batch.
3. Report the median and IQR for time/launch, J/launch, GFLOP/s, GFLOP/J, and avg W.
4. Record context: SM clock, memory clock, temperature, power limit, and throttle reasons (`nvmlDeviceGetCurrentClocksEventReasons`). A run with thermal throttling is flagged.
5. Output one JSON line per (kernel, config, problem size, power mode).

### 3.3 Kernels
All kernels use FP32 unless noted. Sizes are parameterized. Correctness is checked against cuBLAS (GEMM) or a CPU double-precision reference (softmax, reduction) within a relative tolerance (1e-3 FP32).

**GEMM** (`C = αAB + βC`, row-major, M=N=K ∈ {1024, 2048, 4096}):
| Variant | Technique | What it teaches |
|---|---|---|
| v0 naive | one thread per output element | baseline; uncoalesced loads |
| v1 coalesced | thread→element mapping fixed so warps read contiguous memory | memory coalescing |
| v2 smem tiled | `BM×BN` tiles of A and B staged in shared memory | data reuse, `__syncthreads` |
| v3 1D reg-block | each thread computes `TM` outputs | registers vs smem bandwidth |
| v4 2D reg-block | each thread computes a `TM×TN` micro-tile | arithmetic intensity |
| v5 vectorized | `float4` global loads, transposed A tile in smem | load-instruction count, bank conflicts |
| v6 (stretch) tensor cores | WMMA / `mma.sync` with FP16 in, FP32 accumulate | tensor-core path |

Tunable template params for v2–v5: `BM, BN, BK, TM, TN, threads/block`. The valid space is filtered by shared-memory limits, register pressure, and divisibility, giving about 50–200 configs.

**Softmax** (row-wise, rows × cols ∈ {4096×1024, 8192×4096}): naive 3-pass, one warp per row with shuffles, an online (single-pass) softmax, and vectorized loads. Tunables: rows/block, cols/thread.

**Reduction** (sum of 2^24–2^28 floats): interleaved, sequential addressing, first-add-during-load, warp shuffle, and grid-stride with N elements/thread. Tunables: block size, elements/thread.

### 3.4 Autotuner (`joules_tune`)
- The **registry** maps `"gemm_v4"` to a list of `{param tuple, launch function}` generated by template instantiation at build time (an X-macro list or a constexpr param table).
- **Search:** exhaustive by default (the space is small enough). `--budget N` switches to random sampling plus local refinement around the best point.
- **Objectives:** `time`, `energy`, `edp` (J·s), and `throughput@cap=W`.
- **Output:** the full results table (CSV), the winner per objective, and the **Pareto frontier** of (time, energy).
- **Cache:** results are keyed by (GPU UUID, driver, kernel, size, power mode, protocol) in `results/tune_cache.tsv`, so re-runs skip measured points.
- **Two-stage racing:** screen everything with a short protocol (3 × 0.4 s, 1.5 s warmup, shuffled order), then confirm the screen Pareto set plus top-k per objective with the full protocol. Winners come from confirmed rows only.

### 3.5 Power-mode emulation (`scripts/set_mode.ps1`, run as admin on Windows)
Revised after M0: the power limit only goes down to 250 W, so the modes are defined by SM clock locks. Each mode's *measured* power under GEMM load is what gets reported.

| Mode name | Power limit | SM clock lock | Mimics |
|---|---|---|---|
| `max` | 300 W | none (boost up to 3090 MHz) | desktop default |
| `pl250` | 250 W (minimum allowed) | none | lightest power-limit-only cap |
| `c2000` | 250 W | 2000 MHz | moderate cap |
| `c1500` | 250 W | 1500 MHz | Thor top mode (power budget measured, not assumed) |
| `c1000` | 250 W | 1000 MHz | Thor low/mid mode |
| `c600` | 250 W | 600 MHz (or the lowest supported clock) | aggressive efficiency | Joules always **reads back** the actual limit and clocks through NVML and stores them with the results. It does not trust the mode name. Reset with `nvidia-smi -rgc` and `-pl <default>`.

### 3.6 Caching allocator (`allocator.hpp`)
- **API:** `void* alloc(size_t, cudaStream_t)`, `void free(void*)`, `void record_stream(void*, cudaStream_t)`, `void empty_cache()`, `Stats stats()`.
- **Size classes:** round up to 512 B. Small pool (≤ 1 MiB) carves from 2 MiB segments. Large pool rounds to 2 MiB and allocates exact segments.
- **Bins:** a best-fit `std::set` ordered by (size, ptr) per (pool, stream).
- **Split/merge:** split a block when the remainder is ≥ 512 B (small pool) or ≥ 1 MiB (large pool). On free, coalesce with free neighbours in the same segment (doubly linked list of blocks per segment).
- **Stream safety:** a block is reused immediately on its own stream. If it was used on other streams (`record_stream`), record a `cudaEvent` on each one at free time. The block returns to the pool only after all events complete (polled on the next `alloc`).
- **OOM path:** on a failed `cudaMalloc`, free cached segments (`empty_cache`) and retry once, then throw.
- **Threading:** one `std::mutex` around the pools at first. Stretch: a per-thread small-block cache to cut lock contention.
- **Stats:** bytes allocated, bytes reserved, peak, segment count, `cudaMalloc` calls, cache hit rate, and fragmentation = 1 − allocated/reserved.

**Allocator benchmarks (`alloc_bench`):**
1. Microbenchmark: a loop of alloc/free over fixed sizes (512 B, 64 KiB, 4 MiB, 64 MiB), measuring ns/op.
2. Trace replay: a synthetic "training step" trace (many short-lived activations of varying size, plus a few long-lived weights), multi-stream.
3. Multithreaded: 1, 2, 4, and 8 host threads, each with its own stream.
4. Compared against raw `cudaMalloc`/`cudaFree` and `cudaMallocAsync`/`cudaFreeAsync` (CUDA's built-in stream-ordered pool). **Report honestly** if `cudaMallocAsync` wins, and explain why.

---

## 4. Milestones

Each milestone ends with a commit, a short `results/` entry, and passing tests. The estimates assume about 10–15 hours per week.

### M0 — Toolchain & power probe (1–2 days)
- [x] Install CUDA Toolkit (≥ 12.8) in WSL. *(13.3 installed: CC 12.0, 70 SMs, 48 MiB L2, 99 KiB opt-in smem/block.)*
- [x] `power_probe`: print which NVML queries are supported (power, total energy, clocks, limits, throttle reasons) and the idle power over 5 s. *(Output in `results/m0_env.txt`; energy counter found unreliable, see M0 findings.)*
- [ ] Check whether `nvidia-smi -lgc` and `-pl` work from admin PowerShell. *(Power-limit range read via NVML: 250–300 W.)*
- **Done when:** `power_probe` output is committed as `results/m0_env.txt` and every Section 2 risk is resolved or has a workaround noted.

### M1 — Measurement harness + naive GEMM (2–3 days)
- [x] CMake project, `check.hpp` macros, CUDA-event timer.
- [x] `PowerSampler` + `EnergyMeter` implementing the protocol in 3.1–3.2.
- [x] GEMM v0 and v1, a cuBLAS reference, and a correctness test. *(14/14 pass.)*
- [x] `joules_bench --kernel gemm_v1 --size 2048` emits JSON.
- **Validation:** run the same config 10 times. The coefficient of variation should be < 3% for time and < 5% for energy. Sanity check: avg W × time ≈ J.
- **Done when:** both kernels are correct and the variance targets are met. **✅ Done 2026-12-28:** v1 1.71% / 1.28%, cuBLAS 1.44% / 0.87%. See `results/M1_RESULTS.md`.

### M2 — Full GEMM ladder (4–5 days)
- [x] v2–v5 templated on tile parameters, all passing correctness at 3 sizes. *(54/54 pass.)*
- [x] A results table showing GFLOP/s, GFLOP/J, and % of cuBLAS per variant at 4096³. *(Clean re-run: 0% background use, all CVs < 1%.)*
- [x] Nsight Compute on each variant: achieved occupancy, DRAM throughput, smem bank conflicts. Short notes on why each step helps. *(See `results/M2_RESULTS.md`. Warp stall reasons still to add.)*
- **Target:** v5 reaches ≥ 50% of cuBLAS SGEMM throughput at 4096³ (stretch: ≥ 70%). **Met on the native build: 76.9% at 4096, 83.4% at 2048.** (The 37.1% first reported came from the accidental JIT build; see M5.)

### M3 — Autotuner (3–4 days)
- [x] Registry + constraint filter (smem, registers, divisibility). *(117 kernels: 69 v5 + 48 v5b, filtered at compile time; all 883 correctness cases pass.)*
- [x] `joules_tune` with the four objectives, the cache, and CSV and Pareto output. *(Two-stage racing: short screen, then the full protocol on finalists. Cache is `results/tune_cache.tsv` rather than JSON: greppable, append-only.)*
- [x] `plot_pareto.py`: time vs energy scatter with the frontier highlighted. *(Stdlib-only SVG.)*
- [x] v5b: conflict-free smem layout, double buffering, block swizzle. **26.9 TFLOP/s = 85.7% of cuBLAS at 4096³**, 11% over v5 at the same tile. Ablation: the block swizzle gives ~10%; removing bank conflicts and double buffering add only 1.3%.
- **Done when:** a GEMM v4/v5 sweep at the `max` mode produces a frontier, and the time-optimal and energy-optimal configs are identified (they may coincide; record it either way). **Done: at `max` they coincide.** 108/117 configs sit at the 300 W limit, so energy ∝ time and the frontier is one point. See `results/M3_RESULTS.md`.
- Finding: short screen windows under-read power (up to 21%) unless warmed up ≥ 1.5 s. The default and the cache key were updated.

### M3b — Learned cost model (2 days) *(AI component, modeled on TVM's autotuner)*
- [x] Features per config: tile sizes, threads/block, registers/thread, smem/block and spills (from `cudaFuncGetAttributes`), occupancy, data reuse, waves/tail effect, problem size, and the power mode's knobs.
- [x] Train gradient-boosted trees (baseline) and an MLP (scikit-learn rather than PyTorch: 936 rows) to predict log(energy/FLOP). *(MLP needed target standardization: ρ 0.59 → 0.93.)*
- [x] Model-guided search (simulated against measured data, 50 seeds).
- [x] Leave-one-size-out and leave-one-power-mode-out evaluation. **Unseen mode: ρ 0.937, +0.6% top-1 regret** (reusing the `max` ranking: +4.0%). **Unseen size: ρ 0.88, but +8.6% top-1 regret** with only 3 sizes; more sizes needed.
- **Done:** `results/m3b_search.svg`. Configs measured to get within 5% of the optimum: 15.5% of the space for random search vs **10.4% model-guided** and 8.0% with history. To get within 1%: 52.2% vs 15.2% vs 9.5% (3.4× fewer measurements). See `results/M3B_RESULTS.md`.

### M4 — Power modes: the headline experiment (2–3 days)
- [x] `set_mode.ps1` applies, verifies, and resets each mode. *(`-Sweep` ran all six modes unattended in about 50 min; reset verified.)*
- [x] Re-run the sweep under every mode for GEMM. *(Softmax and reduction come with M5.)*
- [x] A **"config regret" table** (`scripts/m4_regret.py`): reusing the `max` winner costs **+3.9% to +7.8% energy** in the clock-locked modes and 0% in the power-capped ones.
- [x] Plot GFLOP/J vs power mode per variant (`results/m4_efficiency.svg`).
- **Done.** Findings in `results/M4_RESULTS.md`:
  - the power cap hides energy differences between configs;
  - in every clock-locked mode the fastest config (v5b 64×128×8) is not the most efficient: tuning for time costs 12–15% extra energy;
  - the v5b 256×128 family is energy-optimal in every clock-locked mode;
  - efficiency peaks at about 1500 MHz (+34% GFLOP/J vs `max`) because static power dominates at lower clocks.

### M5 — AI workloads: softmax, attention, tensor cores (4 days)
- [x] Softmax (4 variants × rows/block) and reduction (5 variants × block size, elements/thread), tested against CPU references. *(`joules_ops`, not `joules_tune`: there are 17 and 10 configs, so they are measured exhaustively.)*
- [x] GEMM v6: FP16 `mma.sync.m16n8k16` + `ldmatrix` + multi-stage `cp.async`, FP32 accumulate. 78.0 TFLOP/s = 84% of cuBLAS at 4096³, with 1–12% more energy than cuBLAS across modes (2.5% at 300 W).
- [x] Fused attention forward pass (QKᵀ → online softmax → ·V, FlashAttention-style tiling) for head dim 64/128, checked against a naive 3-kernel reference.
- [x] **Energy per token** for one transformer layer (Llama-style shapes: QKV and output projections, attention, MLP) at each power mode from M4. *(1.31 mJ/token at 300 W → 0.96 at 2000 MHz, 27% less; fused attention saves 17–20% per token in every mode.)*
- [x] Classify each kernel as memory-bound or compute-bound using a roofline (`plot_roofline.py`, with peak bandwidth and FLOP/s measured by microbenchmarks rather than spec sheets).

- **Found in M5: the build had never been native.** `CMAKE_CUDA_ARCHITECTURES` was set after `project()`, so every build since M1 shipped compute_75 PTX that the driver JIT-compiled. v5b and cuBLAS moved under 1%, but gemm_v5 got 141 registers instead of 111, which halved its occupancy and speed (11.9 → 24.5 TFLOP/s native). Fixed in CMake; the tuner cache now keys on the build; the old results are frozen in `results/jit_build/`; M2–M4 and M3b were re-measured by `scripts/run_mode_all.sh` under each power mode and their reports rewritten.
- **Done.** See `results/M5_RESULTS.md`.

### M6 — Caching allocator (4–5 days)
- [x] Implementation per 3.6, with unit tests: split/merge invariants, stream-safety (a deliberately racing kernel must not corrupt reused memory), OOM retry, and stats accounting. *(16/16 pass; the control without `record_stream` corrupts 100% of the copy.)*
- [x] Run tests under `compute-sanitizer --tool memcheck` and `racecheck`. *(Plus synccheck: 0 errors, 0 leaks, 0 hazards.)*
- [x] `alloc_bench`: all 4 benchmarks vs `cudaMalloc` and `cudaMallocAsync`. *(36–49 ns per pair, 7× faster than `cudaMallocAsync`; but `cudaMallocAsync` wins the training trace, 0.95 vs 1.25 ms/step, 2% vs 15.6% fragmentation.)*
- **Done when:** results are committed, including the fragmentation numbers from the trace replay. **Done:** see `results/M6_RESULTS.md`.

### M7 — Write-up & polish (2–3 days)
- [x] README: motivation (Jetson power modes), method, headline plots, the regret table, allocator results, and limitations (desktop GPU ≠ Jetson, NVML resolution, WSL).
- [x] GitHub Actions: build plus CPU-only unit tests (no GPU in CI); GPU tests documented as local. *(`.github/workflows/ci.yml`: native sm_120 compile check with nvcc, and a check that every committed table and plot regenerates byte for byte from the committed data. Not yet run on GitHub: the repo hasn't been pushed.)*
- [ ] A 2–3 minute demo GIF or video of `joules_tune` running.
- [x] Final resume bullets with measured numbers. *(See `RESUME_BULLETS.md`.)*

**Total:** about 3–4 weeks.

### Stretch goals
- GEMM v6 with tensor cores (`mma.sync` FP16/BF16), and whether the energy-optimal choice changes when tensor cores are involved.
- **Runtime governor:** a library call `joules::pick(kernel, size)` that reads the *current* power limit through NVML at runtime and dispatches the config tuned for that mode (an adaptive runtime, like a mini cuBLAS heuristic).
- Port to a real Jetson Orin Nano (about $250 dev kit, or a lab or friend's board) and compare against the emulation.
- Compare a cuTile/Triton-generated kernel against the hand-written ones.

---

## 5. Resume bullets
Final versions, filled with measured numbers, are in [RESUME_BULLETS.md](RESUME_BULLETS.md).

## 6. Interview talking points this project prepares
Memory coalescing, shared-memory bank conflicts, occupancy vs ILP, roofline, DVFS and power/perf trade-offs, NVML counter resolution, stream semantics and event-based synchronization, allocator fragmentation, thread safety, and measurement methodology (variance, warmup, throttling).
