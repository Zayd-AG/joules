// A compute-bound "space heater" kernel used by power_probe to put the GPU
// under steady load while we measure how often NVML's readings update.

#include "joules/burn.hpp"
#include "joules/check.hpp"

namespace joules {

namespace {
__global__ void burn_kernel(float* out, int iters) {
  float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f;
  for (int i = 0; i < iters; ++i) {
    a = fmaf(a, b, c);
    b = fmaf(b, c, a);
    c = fmaf(c, a, b);
  }
  // Data-dependent store so the compiler can't drop the loop.
  if (a + b + c == 12345.f) out[blockIdx.x * blockDim.x + threadIdx.x] = a;
}
}  // namespace

void launch_burn(float* scratch, int blocks, int iters, cudaStream_t s) {
  burn_kernel<<<blocks, 256, 0, s>>>(scratch, iters);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace joules
