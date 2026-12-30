#pragma once
// NVML wrapper and a background power sampler.
//
// Two independent energy sources are kept on purpose:
//   1. The driver's cumulative energy counter (mJ), when supported. Primary.
//   2. Power samples taken by a background thread, integrated with the
//      trapezoidal rule. A fallback, and a cross-check on source 1.
// If the two disagree badly, the measurement is suspect.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <nvml.h>

namespace joules {

int64_t now_ns();  // steady_clock, nanoseconds

struct PowerSample {
  int64_t t_ns;
  unsigned mW;
};

// Point-in-time GPU state, recorded before and after each benchmark so that
// a result can be traced back to the clocks/limits it actually ran under.
struct GpuSnapshot {
  std::optional<unsigned> sm_mhz, mem_mhz, temp_c, power_limit_mW;
  std::optional<unsigned long long> clock_event_reasons;

  bool thermally_throttled() const;  // thermal / HW slowdown bits set
  bool power_capped() const;         // SW power-cap bit set (expected under capped modes)
};

class Nvml {
 public:
  explicit Nvml(int cuda_device = 0);  // matches the NVML device to the CUDA device by PCI bus id
  ~Nvml();
  Nvml(const Nvml&) = delete;
  Nvml& operator=(const Nvml&) = delete;

  nvmlDevice_t device() const { return dev_; }
  const std::string& name() const { return name_; }
  const std::string& uuid() const { return uuid_; }
  const std::string& driver_version() const { return driver_; }

  // Instantaneous power if the driver exposes it (NVML_FI_DEV_POWER_INSTANT),
  // otherwise nvmlDeviceGetPowerUsage, which on recent GPUs is a ~1 s average.
  std::optional<unsigned> power_mW() const;
  bool power_is_instant() const { return power_instant_; }

  std::optional<unsigned long long> energy_mJ() const;
  bool has_energy_counter() const { return has_energy_; }

  GpuSnapshot snapshot() const;

  // GPU utilization % over the driver's last sample window. Read while *we*
  // are idle, a nonzero value means another process (game, browser, overlay)
  // is using the GPU and will steal time slices from the benchmark.
  std::optional<unsigned> utilization_pct() const;

 private:
  nvmlDevice_t dev_{};
  std::string name_, uuid_, driver_;
  bool power_instant_ = false;
  bool has_energy_ = false;
};

class PowerSampler {
 public:
  PowerSampler(const Nvml& nvml, std::chrono::microseconds interval);
  ~PowerSampler();
  PowerSampler(const PowerSampler&) = delete;
  PowerSampler& operator=(const PowerSampler&) = delete;

  void start();
  // Stops the thread and returns its samples. The join() makes the vector
  // safe to read without locks: only the sampler thread wrote to it.
  std::vector<PowerSample> stop();

 private:
  const Nvml& nvml_;
  std::chrono::microseconds interval_;
  std::thread thread_;
  std::atomic<bool> running_{false};
  std::vector<PowerSample> samples_;
};

// Energy in joules over [t0_ns, t1_ns] from power samples (trapezoidal rule;
// the first/last sample is held flat out to the window edges).
double integrate_joules(const std::vector<PowerSample>& samples, int64_t t0_ns, int64_t t1_ns);

}  // namespace joules
