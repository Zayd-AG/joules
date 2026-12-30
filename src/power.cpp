#include "joules/power.hpp"

#include <algorithm>
#include <cstdio>

#include "joules/check.hpp"

namespace joules {

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// ---------------------------------------------------------------- GpuSnapshot

bool GpuSnapshot::thermally_throttled() const {
  if (!clock_event_reasons) return false;
  // NVML 13 renamed the SW reasons to *Event*, but the HW ones still only
  // exist under the older *Throttle* names.
  const unsigned long long bad = nvmlClocksEventReasonSwThermalSlowdown |
                                 nvmlClocksThrottleReasonHwThermalSlowdown |
                                 nvmlClocksThrottleReasonHwSlowdown |
                                 nvmlClocksThrottleReasonHwPowerBrakeSlowdown;
  return (*clock_event_reasons & bad) != 0;
}

bool GpuSnapshot::power_capped() const {
  return clock_event_reasons && (*clock_event_reasons & nvmlClocksEventReasonSwPowerCap) != 0;
}

// ----------------------------------------------------------------------- Nvml

namespace {

std::optional<unsigned long long> field_value_u64(nvmlDevice_t dev, unsigned field_id) {
  nvmlFieldValue_t fv{};
  fv.fieldId = field_id;
  if (nvmlDeviceGetFieldValues(dev, 1, &fv) != NVML_SUCCESS || fv.nvmlReturn != NVML_SUCCESS)
    return std::nullopt;
  switch (fv.valueType) {
    case NVML_VALUE_TYPE_UNSIGNED_INT: return fv.value.uiVal;
    case NVML_VALUE_TYPE_UNSIGNED_LONG: return fv.value.ulVal;
    case NVML_VALUE_TYPE_UNSIGNED_LONG_LONG: return fv.value.ullVal;
    case NVML_VALUE_TYPE_SIGNED_LONG_LONG: return static_cast<unsigned long long>(fv.value.sllVal);
    case NVML_VALUE_TYPE_SIGNED_INT: return static_cast<unsigned long long>(fv.value.siVal);
    case NVML_VALUE_TYPE_DOUBLE: return static_cast<unsigned long long>(fv.value.dVal);
    default: return std::nullopt;
  }
}

}  // namespace

Nvml::Nvml(int cuda_device) {
  NVML_CHECK(nvmlInit());

  char bus_id[64] = {};
  CUDA_CHECK(cudaDeviceGetPCIBusId(bus_id, sizeof bus_id, cuda_device));
  if (nvmlDeviceGetHandleByPciBusId(bus_id, &dev_) != NVML_SUCCESS) {
    // WSL can report bus ids that NVML won't match; with one GPU, index 0 is it.
    std::fprintf(stderr, "[joules] NVML could not match PCI bus id %s; using NVML device 0\n", bus_id);
    NVML_CHECK(nvmlDeviceGetHandleByIndex(0, &dev_));
  }

  char buf[NVML_DEVICE_NAME_V2_BUFFER_SIZE] = {};
  if (nvmlDeviceGetName(dev_, buf, sizeof buf) == NVML_SUCCESS) name_ = buf;
  char ubuf[NVML_DEVICE_UUID_V2_BUFFER_SIZE] = {};
  if (nvmlDeviceGetUUID(dev_, ubuf, sizeof ubuf) == NVML_SUCCESS) uuid_ = ubuf;
  char dbuf[NVML_SYSTEM_DRIVER_VERSION_BUFFER_SIZE] = {};
  if (nvmlSystemGetDriverVersion(dbuf, sizeof dbuf) == NVML_SUCCESS) driver_ = dbuf;

#ifdef NVML_FI_DEV_POWER_INSTANT
  power_instant_ = field_value_u64(dev_, NVML_FI_DEV_POWER_INSTANT).has_value();
#endif
  unsigned long long e = 0;
  has_energy_ = nvmlDeviceGetTotalEnergyConsumption(dev_, &e) == NVML_SUCCESS;
}

Nvml::~Nvml() { nvmlShutdown(); }

std::optional<unsigned> Nvml::power_mW() const {
#ifdef NVML_FI_DEV_POWER_INSTANT
  if (power_instant_) {
    if (auto v = field_value_u64(dev_, NVML_FI_DEV_POWER_INSTANT)) return static_cast<unsigned>(*v);
  }
#endif
  unsigned mw = 0;
  if (nvmlDeviceGetPowerUsage(dev_, &mw) == NVML_SUCCESS) return mw;
  return std::nullopt;
}

std::optional<unsigned long long> Nvml::energy_mJ() const {
  unsigned long long e = 0;
  if (has_energy_ && nvmlDeviceGetTotalEnergyConsumption(dev_, &e) == NVML_SUCCESS) return e;
  return std::nullopt;
}

GpuSnapshot Nvml::snapshot() const {
  GpuSnapshot s;
  unsigned v = 0;
  if (nvmlDeviceGetClockInfo(dev_, NVML_CLOCK_SM, &v) == NVML_SUCCESS) s.sm_mhz = v;
  if (nvmlDeviceGetClockInfo(dev_, NVML_CLOCK_MEM, &v) == NVML_SUCCESS) s.mem_mhz = v;
  nvmlTemperature_t temp{};
  temp.version = nvmlTemperature_v1;
  temp.sensorType = NVML_TEMPERATURE_GPU;
  if (nvmlDeviceGetTemperatureV(dev_, &temp) == NVML_SUCCESS && temp.temperature >= 0)
    s.temp_c = static_cast<unsigned>(temp.temperature);
  if (nvmlDeviceGetEnforcedPowerLimit(dev_, &v) == NVML_SUCCESS) s.power_limit_mW = v;
  unsigned long long r = 0;
  if (nvmlDeviceGetCurrentClocksEventReasons(dev_, &r) == NVML_SUCCESS) s.clock_event_reasons = r;
  return s;
}

std::optional<unsigned> Nvml::utilization_pct() const {
  nvmlUtilization_t u{};
  if (nvmlDeviceGetUtilizationRates(dev_, &u) == NVML_SUCCESS) return u.gpu;
  return std::nullopt;
}

// --------------------------------------------------------------- PowerSampler

PowerSampler::PowerSampler(const Nvml& nvml, std::chrono::microseconds interval)
    : nvml_(nvml), interval_(interval) {}

PowerSampler::~PowerSampler() {
  if (running_.load()) stop();
}

void PowerSampler::start() {
  samples_.clear();
  samples_.reserve(4096);
  running_.store(true, std::memory_order_release);
  thread_ = std::thread([this] {
    // sleep_until keeps the sampling grid regular even when an NVML call is slow.
    auto next = std::chrono::steady_clock::now();
    while (running_.load(std::memory_order_acquire)) {
      if (auto p = nvml_.power_mW()) samples_.push_back({now_ns(), *p});
      next += interval_;
      std::this_thread::sleep_until(next);
    }
    if (auto p = nvml_.power_mW()) samples_.push_back({now_ns(), *p});
  });
}

std::vector<PowerSample> PowerSampler::stop() {
  running_.store(false, std::memory_order_release);
  if (thread_.joinable()) thread_.join();
  return std::move(samples_);
}

double integrate_joules(const std::vector<PowerSample>& all, int64_t t0, int64_t t1) {
  std::vector<PowerSample> s;
  s.reserve(all.size());
  for (const auto& p : all)
    if (p.t_ns >= t0 && p.t_ns <= t1) s.push_back(p);
  if (s.empty() || t1 <= t0) return 0.0;

  auto watts = [](const PowerSample& p) { return p.mW * 1e-3; };
  double j = watts(s.front()) * (s.front().t_ns - t0) * 1e-9;  // left edge, held flat
  for (size_t i = 1; i < s.size(); ++i)
    j += 0.5 * (watts(s[i - 1]) + watts(s[i])) * (s[i].t_ns - s[i - 1].t_ns) * 1e-9;
  j += watts(s.back()) * (t1 - s.back().t_ns) * 1e-9;  // right edge, held flat
  return j;
}

}  // namespace joules
