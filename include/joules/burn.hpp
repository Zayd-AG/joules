#pragma once
#include <cuda_runtime.h>

namespace joules {
// Compute-bound load generator. `scratch` needs blocks*256 floats.
void launch_burn(float* scratch, int blocks, int iters, cudaStream_t s);
}  // namespace joules
