#pragma once
// Tensor-core GEMM (M5): C[M x N] (FP32) = A[M x K] (FP16) * B[K x N] (FP16), row-major,
// FP32 accumulation. Same contract as cublasGemmEx(FP16, FP16, FP32 out, COMPUTE_32F).

#include <string>
#include <vector>
#include <functional>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace joules {

struct HgemmArgs {
  int M = 0, N = 0, K = 0;
  const half* A = nullptr;
  const half* B = nullptr;
  float* C = nullptr;
  double flops() const { return 2.0 * M * N * K; }
};

struct HgemmImpl {
  std::string name;
  std::function<void(const HgemmArgs&, cudaStream_t)> launch;
  std::function<bool(const HgemmArgs&)> supports;  // empty = any shape
  bool can_run(const HgemmArgs& a) const { return !supports || supports(a); }
};

// Variants (see src/kernels/hgemm.cu), plus "cublas_hgemm". The handle must outlive the registry.
std::vector<HgemmImpl> hgemm_registry(cublasHandle_t h);

// x (FP32) -> y (FP16), n elements.
void to_half(const float* x, half* y, size_t n, cudaStream_t s);

}  // namespace joules
