#pragma once
// Attention forward (M5): O = softmax(scale * Q K^T [+ causal mask]) V, per (batch*head).
// Q, K, V, O: [BH, S, D] row-major FP16. Softmax and all accumulation in FP32.

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace joules {

struct AttnArgs {
  int BH = 0, S = 0, D = 0;
  bool causal = false;
  const half* Q = nullptr;
  const half* K = nullptr;
  const half* V = nullptr;
  half* O = nullptr;
  void* workspace = nullptr;  // >= attn_workspace_bytes(*this) for the unfused variants
  // Useful FLOPs: QK^T and PV, halved when causal (mask work is not counted).
  double flops() const { return 4.0 * BH * double(S) * S * D * (causal ? 0.5 : 1.0); }
};

struct AttnImpl {
  std::string name;
  std::function<void(const AttnArgs&, cudaStream_t)> launch;
  std::function<bool(const AttnArgs&)> supports;  // empty = any shape
  bool can_run(const AttnArgs& a) const { return !supports || supports(a); }
};

// Bytes of scratch the unfused variants need (the S x S score matrix per head).
size_t attn_workspace_bytes(const AttnArgs& a);

//   attn_naive          3 simple kernels (scores, softmax, PV), the correctness reference
//   attn_unfused        cuBLAS batched GEMM -> mask+softmax -> cuBLAS batched GEMM:
//                       a reasonable unfused pipeline that writes S x S scores to DRAM
//   attn_flash          fused FlashAttention-2-style kernel (D = 64 or 128)
std::vector<AttnImpl> attn_registry(cublasHandle_t h);

}  // namespace joules
