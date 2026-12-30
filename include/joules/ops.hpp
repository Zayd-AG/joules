#pragma once
// Non-GEMM workloads (SPEC 3.3, M5): reduction and row-wise softmax.
// Each variant is registered with its tunables baked into the name
// (e.g. "reduce_r4_b256_e8"), like the GEMM tuning space.

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace joules {

// ----------------------------------------------------------------- reduction
// out[0] = sum(x[0..n)). `scratch` must hold reduce_scratch_floats(n) floats.
struct ReduceImpl {
  std::string name;
  std::function<void(const float* x, size_t n, float* out, float* scratch, cudaStream_t)> run;
};
size_t reduce_scratch_floats(size_t n);
std::vector<ReduceImpl> reduce_registry();

// ------------------------------------------------------------------- softmax
// y[r, :] = softmax(x[r, :]) for each of `rows` rows of `cols` floats (row-major).
// `scratch` must hold 2*rows floats (used by the multi-kernel naive variant).
struct SoftmaxImpl {
  std::string name;
  std::function<void(const float* x, float* y, int rows, int cols, float* scratch, cudaStream_t)> run;
  std::function<bool(int rows, int cols)> supports;  // empty = any shape
  bool can_run(int rows, int cols) const { return !supports || supports(rows, cols); }
};
std::vector<SoftmaxImpl> softmax_registry();

}  // namespace joules
