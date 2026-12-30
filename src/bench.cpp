#include "joules/bench.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

#include "joules/check.hpp"
#include "joules/util.hpp"

namespace joules {

double measure_idle_W(const Nvml& nvml, double seconds, bool use_energy_counter) {
  CUDA_CHECK(cudaDeviceSynchronize());
  std::this_thread::sleep_for(std::chrono::milliseconds(500));  // let power settle

  PowerSampler sampler(nvml, std::chrono::milliseconds(10));
  const auto e0 = nvml.energy_mJ();
  const int64_t t0 = now_ns();
  sampler.start();
  std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
  const int64_t t1 = now_ns();
  const auto e1 = nvml.energy_mJ();
  const auto samples = sampler.stop();

  const double wall = (t1 - t0) * 1e-9;
  if (use_energy_counter && e0 && e1) return (*e1 - *e0) * 1e-3 / wall;
  return integrate_joules(samples, t0, t1) / wall;
}

BenchResult run_bench(const Nvml& nvml, const LaunchFn& launch, cudaStream_t stream,
                      const BenchConfig& cfg) {
  BenchResult res;
  CudaEvent ev_start, ev_stop;

  // 1. Warmup: reach boost clocks and a steady temperature.
  const int64_t w0 = now_ns();
  while ((now_ns() - w0) * 1e-9 < cfg.warmup_s) {
    for (int i = 0; i < 8; ++i) launch(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  // 2. Calibrate: double the batch until it takes >= 50 ms, then extrapolate.
  long batch = 1;
  float ms = 0.f;
  for (;;) {
    CUDA_CHECK(cudaEventRecord(ev_start.get(), stream));
    for (long i = 0; i < batch; ++i) launch(stream);
    CUDA_CHECK(cudaEventRecord(ev_stop.get(), stream));
    CUDA_CHECK(cudaEventSynchronize(ev_stop.get()));
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start.get(), ev_stop.get()));
    if (ms >= 50.f || batch >= (1L << 22)) break;
    batch *= 2;
  }
  const double s_per_launch = (ms * 1e-3) / batch;
  const long n = std::max(1L, static_cast<long>(std::ceil(cfg.min_trial_s / s_per_launch)));

  res.before = nvml.snapshot();
  res.used_counter = cfg.use_energy_counter && nvml.has_energy_counter();

  // 3. Trials.
  for (int t = 0; t < cfg.trials; ++t) {
    PowerSampler sampler(nvml, cfg.sample_interval);
    const auto e0 = nvml.energy_mJ();
    const int64_t t0 = now_ns();
    sampler.start();

    CUDA_CHECK(cudaEventRecord(ev_start.get(), stream));
    for (long i = 0; i < n; ++i) launch(stream);
    CUDA_CHECK(cudaEventRecord(ev_stop.get(), stream));
    CUDA_CHECK(cudaEventSynchronize(ev_stop.get()));

    const int64_t t1 = now_ns();
    const auto e1 = nvml.energy_mJ();
    const auto samples = sampler.stop();

    TrialResult tr;
    tr.launches = n;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start.get(), ev_stop.get()));
    tr.event_s = ms * 1e-3;
    tr.wall_s = (t1 - t0) * 1e-9;
    tr.joules_sampled = integrate_joules(samples, t0, t1);
    if (e0 && e1) tr.joules_counter = (*e1 - *e0) * 1e-3;
    tr.joules = (res.used_counter && tr.joules_counter >= 0) ? tr.joules_counter : tr.joules_sampled;
    tr.avg_W = tr.joules / tr.wall_s;
    tr.samples = samples.size();
    for (const auto& s : samples) tr.peak_W = std::max(tr.peak_W, s.mW * 1e-3);
    res.trials.push_back(tr);
  }

  res.after = nvml.snapshot();
  CUDA_CHECK(cudaGetLastError());
  return res;
}

Summary summarize(std::vector<double> xs) {
  Summary s;
  if (xs.empty()) return s;
  std::sort(xs.begin(), xs.end());
  // Linear interpolation between closest ranks.
  auto q = [&](double p) {
    const double idx = p * (xs.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1, xs.size() - 1);
    return xs[lo] + (idx - lo) * (xs[hi] - xs[lo]);
  };
  s.median = q(0.5);
  s.q1 = q(0.25);
  s.q3 = q(0.75);
  for (double x : xs) s.mean += x;
  s.mean /= xs.size();
  for (double x : xs) s.stdev += (x - s.mean) * (x - s.mean);
  s.stdev = xs.size() > 1 ? std::sqrt(s.stdev / (xs.size() - 1)) : 0.0;
  return s;
}

}  // namespace joules
