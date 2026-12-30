// Microbenchmarks for the roofline (M5): the machine's measured ceilings,
// rather than spec-sheet numbers.
//   peak_copy     y = x with float4, 2 x bytes moved          -> DRAM bandwidth (read+write)
//   peak_read     sum of x with float4 (reduce r4)            -> DRAM read bandwidth
//   peak_fp32     8 independent FMA chains per thread          -> FP32 FLOP/s (no memory traffic)
//   peak_fp16_tc  WMMA 16x16x16 FP16 in / FP32 acc on register
//                 fragments, 4 independent accumulators/warp  -> tensor-core FLOP/s

#include <mma.h>

#include "joules/check.hpp"
#include "joules/peak.hpp"

namespace joules {
namespace {

__global__ void copy4(const float4* __restrict__ x, float4* __restrict__ y, size_t n4) {
  const size_t stride = size_t(gridDim.x) * blockDim.x;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += stride) y[i] = x[i];
}

constexpr int kChains = 8;
__global__ void fp32_fma(float* out, int iters) {
  float a[kChains];
#pragma unroll
  for (int c = 0; c < kChains; ++c) a[c] = threadIdx.x * 1e-3f + c;
  const float b = 0.9999f, d = 1e-4f;
  for (int i = 0; i < iters; ++i)
#pragma unroll
    for (int c = 0; c < kChains; ++c) a[c] = fmaf(a[c], b, d);  // 8 independent chains hide FMA latency
  float s = 0.f;
#pragma unroll
  for (int c = 0; c < kChains; ++c) s += a[c];
  if (s == 12345.f) out[threadIdx.x] = s;  // data-dependent store keeps the loop alive
}

constexpr int kAcc = 4;
// Pitfall found by reading the SASS: the first version summed only acc[k].x[0], so the
// compiler deleted the unused n-half of every product and issued 2 HMMA.1688 per
// 16x16x16 instead of 4 -> a "peak" inflated 2x. Every accumulator element must reach
// the output. (Inputs come from memory so nothing is constant-folded either.)
__global__ void fp16_tc(const half* __restrict__ src, float* out, int iters) {
  using namespace nvcuda;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fb;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[kAcc];
  wmma::load_matrix_sync(fa, src, 16);
  wmma::load_matrix_sync(fb, src + 256, 16);
#pragma unroll
  for (int k = 0; k < kAcc; ++k) wmma::fill_fragment(acc[k], 0.f);
  for (int i = 0; i < iters; ++i)
#pragma unroll
    for (int k = 0; k < kAcc; ++k) wmma::mma_sync(acc[k], fa, fb, acc[k]);
  float s = 0.f;
#pragma unroll
  for (int k = 0; k < kAcc; ++k)
    for (int e = 0; e < acc[k].num_elements; ++e) s += acc[k].x[e];
  if (s == 12345.f) out[threadIdx.x] = s;
}

}  // namespace

PeakKernel peak_copy(const float* x, float* y, size_t n) {
  return {"peak_copy", 0.0, 2.0 * n * sizeof(float), [=](cudaStream_t s) {
            copy4<<<70 * 16, 256, 0, s>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<float4*>(y), n / 4);
            CUDA_CHECK(cudaGetLastError());
          }};
}

PeakKernel peak_fp32(float* scratch) {
  constexpr int blocks = 70 * 8, threads = 256, iters = 4096;
  const double flops = 2.0 * kChains * double(iters) * blocks * threads;
  return {"peak_fp32", flops, 0.0, [=](cudaStream_t s) {
            fp32_fma<<<blocks, threads, 0, s>>>(scratch, iters);
            CUDA_CHECK(cudaGetLastError());
          }};
}

PeakKernel peak_fp16_tc(float* scratch) {
  constexpr int blocks = 70 * 8, threads = 128, iters = 2048;  // 4 warps per block
  const double flops = 2.0 * 16 * 16 * 16 * kAcc * double(iters) * blocks * (threads / 32);
  // 512 halves of input, made from the scratch buffer's first 256 floats (any values work)
  const half* src = reinterpret_cast<const half*>(scratch);
  return {"peak_fp16_tc", flops, 0.0, [=](cudaStream_t s) {
            fp16_tc<<<blocks, threads, 0, s>>>(src, scratch + 512, iters);
            CUDA_CHECK(cudaGetLastError());
          }};
}

}  // namespace joules
