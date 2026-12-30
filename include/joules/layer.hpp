#pragma once
// One Llama-style decoder layer, prefill (M5 "energy per token").
// Shapes default to Llama-2-7B: hidden 4096, 32 heads x 128, SwiGLU MLP 11008, T tokens.
//
//   x (FP32 residual) -> RMSNorm -> QKV proj -> split heads -> causal attention
//     -> merge heads -> O proj -> x += ; RMSNorm -> gate|up proj -> SwiGLU -> down proj -> x +=
//
// Simplifications (stated in the write-up): no RoPE, GEMMs write FP32 and separate small
// kernels convert/normalize (production stacks fuse these into GEMM epilogues), weights random.

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace joules {

struct LayerShape {
  int T = 2048, H = 4096, heads = 32, hd = 128, F = 11008;
};

struct LayerOp {
  std::string name;  // e.g. "qkv_proj"
  double flops = 0;
  std::function<void(cudaStream_t)> launch;
};

// Which kernels implement the layer:
//   "ours"           hgemm_v6 (best tile from M5) + attn_flash + our elementwise kernels
//   "cublas_flash"   cuBLAS GemmEx + attn_flash
//   "cublas_unfused" cuBLAS GemmEx + attn_unfused (scores through DRAM)
class TransformerLayer {
 public:
  TransformerLayer(const LayerShape& shape, cublasHandle_t h);
  ~TransformerLayer();
  std::vector<LayerOp> ops(const std::string& backend) const;
  double flops() const;
  const LayerShape& shape() const { return shape_; }

 private:
  struct Buffers;
  LayerShape shape_;
  cublasHandle_t handle_;
  std::unique_ptr<Buffers> b_;
};

}  // namespace joules
