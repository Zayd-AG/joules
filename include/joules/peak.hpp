#pragma once
// Roofline ceilings, measured (M5). See src/kernels/peak.cu.

#include <cstddef>
#include <functional>
#include <string>

#include <cuda_runtime.h>

namespace joules {

struct PeakKernel {
  std::string name;
  double flops = 0;  // per launch
  double bytes = 0;  // DRAM bytes moved per launch
  std::function<void(cudaStream_t)> launch;
};

PeakKernel peak_copy(const float* x, float* y, size_t n);  // n % 4 == 0
PeakKernel peak_fp32(float* scratch);                     // scratch >= 256 floats
PeakKernel peak_fp16_tc(float* scratch);                  // scratch >= 1024 floats

}  // namespace joules
