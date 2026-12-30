// M0: what can this machine measure, and how finely?
//
// Prints device properties, which NVML queries work (WSL supports fewer than
// native Linux), power limits, idle power, and, under load, how often the
// NVML power and energy readings actually change. That update period sets
// the minimum trial length for trustworthy per-kernel energy numbers.

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

#include "joules/bench.hpp"
#include "joules/burn.hpp"
#include "joules/check.hpp"
#include "joules/power.hpp"
#include "joules/util.hpp"

using namespace joules;

static const char* yn(bool b) { return b ? "yes" : "NO"; }

template <typename T>
static void print_opt(const char* label, const std::optional<T>& v, const char* unit, double scale = 1.0) {
  if (v)
    std::printf("  %-28s %.1f %s\n", label, static_cast<double>(*v) * scale, unit);
  else
    std::printf("  %-28s (unsupported)\n", label);
}

static double median_ms(std::vector<int64_t> change_times_ns) {
  if (change_times_ns.size() < 3) return -1;
  std::vector<double> d;
  for (size_t i = 1; i < change_times_ns.size(); ++i)
    d.push_back((change_times_ns[i] - change_times_ns[i - 1]) * 1e-6);
  return summarize(d).median;
}

int main() {
  int dev = 0;
  CUDA_CHECK(cudaSetDevice(dev));
  cudaDeviceProp p{};
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  int bus_width = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&bus_width, cudaDevAttrGlobalMemoryBusWidth, dev));
  int runtime = 0, driver = 0;
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaDriverGetVersion(&driver));

  std::printf("== CUDA device %d ==\n", dev);
  std::printf("  %-28s %s\n", "name", p.name);
  std::printf("  %-28s %d.%d\n", "compute capability", p.major, p.minor);
  std::printf("  %-28s %d / %d\n", "CUDA runtime / driver", runtime, driver);
  std::printf("  %-28s %d\n", "SMs", p.multiProcessorCount);
  std::printf("  %-28s %.2f GiB\n", "global memory", p.totalGlobalMem / double(1 << 30));
  std::printf("  %-28s %d bits\n", "memory bus width", bus_width);
  std::printf("  %-28s %.1f MiB\n", "L2 cache", p.l2CacheSize / double(1 << 20));
  std::printf("  %-28s %zu KiB (opt-in max %zu KiB)\n", "shared mem / block",
              p.sharedMemPerBlock / 1024, p.sharedMemPerBlockOptin / 1024);
  std::printf("  %-28s %zu KiB\n", "shared mem / SM", p.sharedMemPerMultiprocessor / 1024);
  std::printf("  %-28s %d / %d\n", "registers / block, / SM", p.regsPerBlock, p.regsPerMultiprocessor);
  std::printf("  %-28s %d\n", "max threads / SM", p.maxThreadsPerMultiProcessor);

  Nvml nvml(dev);
  std::printf("\n== NVML ==\n");
  std::printf("  %-28s %s\n", "name", nvml.name().c_str());
  std::printf("  %-28s %s\n", "uuid", nvml.uuid().c_str());
  std::printf("  %-28s %s\n", "driver", nvml.driver_version().c_str());
  std::printf("  %-28s %s\n", "instantaneous power field", yn(nvml.power_is_instant()));
  std::printf("  %-28s %s\n", "total energy counter", yn(nvml.has_energy_counter()));
  print_opt("power now", nvml.power_mW(), "W", 1e-3);

  unsigned lo = 0, hi = 0, def = 0;
  if (nvmlDeviceGetPowerManagementLimitConstraints(nvml.device(), &lo, &hi) == NVML_SUCCESS)
    std::printf("  %-28s %.0f .. %.0f W\n", "power limit range", lo * 1e-3, hi * 1e-3);
  else
    std::printf("  %-28s (unsupported)\n", "power limit range");
  if (nvmlDeviceGetPowerManagementDefaultLimit(nvml.device(), &def) == NVML_SUCCESS)
    std::printf("  %-28s %.0f W\n", "default power limit", def * 1e-3);

  unsigned mx = 0;
  if (nvmlDeviceGetMaxClockInfo(nvml.device(), NVML_CLOCK_SM, &mx) == NVML_SUCCESS)
    std::printf("  %-28s %u MHz\n", "max SM clock", mx);
  if (nvmlDeviceGetMaxClockInfo(nvml.device(), NVML_CLOCK_MEM, &mx) == NVML_SUCCESS)
    std::printf("  %-28s %u MHz\n", "max mem clock", mx);

  const GpuSnapshot s = nvml.snapshot();
  print_opt("SM clock now", s.sm_mhz, "MHz");
  print_opt("mem clock now", s.mem_mhz, "MHz");
  print_opt("temperature", s.temp_c, "C");
  print_opt("enforced power limit", s.power_limit_mW, "W", 1e-3);
  if (s.clock_event_reasons)
    std::printf("  %-28s 0x%llx\n", "clock event reasons", *s.clock_event_reasons);
  else
    std::printf("  %-28s (unsupported)\n", "clock event reasons");

  // ---- Idle power: energy counter vs. integrated samples, as a cross-check.
  std::printf("\n== Idle power (5 s) ==\n");
  {
    PowerSampler sampler(nvml, std::chrono::milliseconds(10));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    const auto e0 = nvml.energy_mJ();
    const int64_t t0 = now_ns();
    sampler.start();
    std::this_thread::sleep_for(std::chrono::seconds(5));
    const int64_t t1 = now_ns();
    const auto e1 = nvml.energy_mJ();
    const auto samples = sampler.stop();
    const double wall = (t1 - t0) * 1e-9;
    const double sampled_W = integrate_joules(samples, t0, t1) / wall;
    std::printf("  %-28s %.2f W (%zu samples)\n", "from power samples", sampled_W, samples.size());
    if (e0 && e1) {
      const double counter_W = (*e1 - *e0) * 1e-3 / wall;
      const double ratio = counter_W / sampled_W;
      std::printf("  %-28s %.2f W  (counter/samples = %.2f -> %s)\n", "from energy counter", counter_W, ratio,
                  (ratio > 0.9 && ratio < 1.1) ? "consistent" : "UNRELIABLE, use samples");
    }
  }

  // ---- Update period under load.
  std::printf("\n== Reading update period under load (3 s) ==\n");
  {
    const int blocks = p.multiProcessorCount * 16;
    DeviceBuffer<float> scratch(static_cast<size_t>(blocks) * 256);
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreate(&st));

    std::atomic<bool> go{true};
    std::thread loader([&] {
      while (go.load()) {
        launch_burn(scratch.get(), blocks, 1 << 14, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
      }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(500));  // ramp up

    std::vector<int64_t> p_changes, e_changes;
    std::optional<unsigned> last_p;
    std::optional<unsigned long long> last_e;
    double p_sum = 0;
    long p_n = 0;
    const auto e_start = nvml.energy_mJ();
    const int64_t t0 = now_ns();
    while ((now_ns() - t0) < 3'000'000'000LL) {
      const auto pw = nvml.power_mW();
      const auto en = nvml.energy_mJ();
      const int64_t t = now_ns();
      if (pw) { p_sum += *pw * 1e-3; ++p_n; }
      if (pw && pw != last_p) { p_changes.push_back(t); last_p = pw; }
      if (en && en != last_e) { e_changes.push_back(t); last_e = en; }
      std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    const int64_t t1 = now_ns();
    const auto e_end = nvml.energy_mJ();
    go.store(false);
    loader.join();
    CUDA_CHECK(cudaStreamDestroy(st));

    const double pm = median_ms(p_changes), em = median_ms(e_changes);
    if (pm > 0) std::printf("  %-28s ~%.1f ms\n", "power reading changes every", pm);
    else        std::printf("  %-28s too few changes to tell\n", "power reading");
    if (em > 0) std::printf("  %-28s ~%.1f ms\n", "energy counter changes every", em);
    else        std::printf("  %-28s too few changes to tell\n", "energy counter");
    if (p_n) std::printf("  %-28s %.1f W\n", "avg power under load", p_sum / p_n);
    if (e_start && e_end)
      std::printf("  %-28s %.1f W\n", "  (energy counter says)", (*e_end - *e_start) * 1e-3 / ((t1 - t0) * 1e-9));
    const double worst = std::max(pm, em);
    if (worst > 0)
      std::printf("  -> recommended --min-trial-s >= %.2f (>= 20 update periods)\n", 20 * worst * 1e-3);
  }
  return 0;
}
