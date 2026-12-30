#pragma once
// SGEMM, row-major:  C[M x N] = alpha * A[M x K] * B[K x N] + beta * C
// BLAS semantics: when beta == 0, C is write-only (never read, so NaNs in C
// don't propagate).

#include <functional>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace joules {

struct GemmArgs {
  int M = 0, N = 0, K = 0;
  float alpha = 1.f, beta = 0.f;
  const float* A = nullptr;
  const float* B = nullptr;
  float* C = nullptr;

  double flops() const { return 2.0 * M * N * K; }
};

using GemmLaunch = std::function<void(const GemmArgs&, cudaStream_t)>;
using GemmSupports = std::function<bool(const GemmArgs&)>;

struct GemmImpl {
  std::string name;
  GemmLaunch launch;
  // Shape/alignment requirements. Empty = supports every shape.
  // (Vectorized kernels need K and N to be multiples of 4 for aligned float4 loads.)
  GemmSupports supports;

  bool can_run(const GemmArgs& a) const { return !supports || supports(a); }
};

// cuBLAS reference (FP32, no TF32: CUBLAS_DEFAULT_MATH).
void gemm_cublas(cublasHandle_t h, const GemmArgs& a, cudaStream_t s);

// All implementations, including "cublas". The handle must outlive the registry.
std::vector<GemmImpl> gemm_registry(cublasHandle_t h);
const GemmImpl* find_gemm(const std::vector<GemmImpl>& reg, const std::string& name);

}  // namespace joules
