#pragma once
// Measurement protocol (SPEC section 3.2):
//   warmup -> calibrate launches/trial so each trial lasts >= min_trial_s
//   -> K trials, each timed with CUDA events and metered with NVML.
// NVML power/energy readings update at 10-100 ms granularity, so a single
// kernel launch can't be metered directly: we meter a long batch and divide.

#include <chrono>
#include <functional>
#include <vector>

#include <cuda_runtime.h>

#include "joules/power.hpp"

namespace joules {

struct BenchConfig {
  double warmup_s = 0.5;
  double min_trial_s = 2.0;  // M0: NVML readings update every ~100 ms -> >= 20 updates per trial
  int trials = 5;
  std::chrono::microseconds sample_interval{10000};
  // M0 finding: under WSL2 the NVML total-energy counter is erratic (48-100 W
  // per 250 ms window at a steady ~53 W idle), so integrated instantaneous
  // power is the default source. The counter is still recorded for comparison.
  bool use_energy_counter = false;
};

struct TrialResult {
  long launches = 0;
  double event_s = 0;           // GPU time for the batch (CUDA events)
  double wall_s = 0;            // host wall time spanning the energy reads
  double joules_counter = -1;   // from NVML energy counter, -1 if unavailable
  double joules_sampled = 0;    // from integrated power samples
  double joules = 0;            // the one we use: counter if available, else sampled
  double avg_W = 0, peak_W = 0;
  size_t samples = 0;

  double s_per_launch() const { return event_s / launches; }
  double j_per_launch() const { return joules / launches; }
  double j_dyn_per_launch(double idle_W) const { return (joules - idle_W * wall_s) / launches; }
};

struct BenchResult {
  std::vector<TrialResult> trials;
  GpuSnapshot before, after;
  bool used_counter = false;
};

using LaunchFn = std::function<void(cudaStream_t)>;

// Average board power while the GPU is idle (with a CUDA context alive).
double measure_idle_W(const Nvml& nvml, double seconds, bool use_energy_counter = false);

BenchResult run_bench(const Nvml& nvml, const LaunchFn& launch, cudaStream_t stream,
                      const BenchConfig& cfg);

struct Summary {
  double median = 0, q1 = 0, q3 = 0, mean = 0, stdev = 0;
  double cv() const { return mean != 0 ? stdev / mean : 0; }  // coefficient of variation
  double iqr() const { return q3 - q1; }
};
Summary summarize(std::vector<double> xs);

}  // namespace joules
