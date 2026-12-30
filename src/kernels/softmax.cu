// Row-wise softmax ladder: y = exp(x - max) / sum(exp(x - max)), FP32.
// The interesting cost is how many times each row is read from memory.
//
//   s0 naive     3 kernels, ONE THREAD PER ROW: row max -> sum of exp -> write.
//                Adjacent threads read addresses `cols` apart (uncoalesced), and
//                the row is read 3 times.
//   s1 warp/row  one warp per row, lanes stride across the row (coalesced),
//                3 passes in one kernel, warp shuffles for max and sum.
//   s2 online    one warp per row, max and sum in ONE pass with the online
//                rescaling trick (d = d * exp(m_old - m_new) + exp(x - m_new)),
//                then a write pass: 2 reads instead of 3.
//   s3 cached    one warp per row, float4 loads, the whole row held in
//                registers: 1 read + 1 write per element (the minimum). Needs
//                cols % 128 == 0 and cols <= 4096 (<= 32 float4 per lane).
// Tunable: warps (rows) per block W for s1-s3.

#include <cfloat>
#include <cstdio>

#include "joules/check.hpp"
#include "joules/ops.hpp"

namespace joules {
namespace {

unsigned div_up(int a, int b) { return static_cast<unsigned>((a + b - 1) / b); }

// ---- s0: three naive kernels
__global__ void s0_max(const float* __restrict__ x, int rows, int cols, float* __restrict__ m) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float v = -FLT_MAX;
  for (int c = 0; c < cols; ++c) v = fmaxf(v, x[size_t(r) * cols + c]);
  m[r] = v;
}
__global__ void s0_sum(const float* __restrict__ x, int rows, int cols, const float* __restrict__ m,
                       float* __restrict__ d) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float v = 0.f;
  for (int c = 0; c < cols; ++c) v += expf(x[size_t(r) * cols + c] - m[r]);
  d[r] = v;
}
__global__ void s0_write(const float* __restrict__ x, float* __restrict__ y, int rows, int cols,
                         const float* __restrict__ m, const float* __restrict__ d) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float inv = 1.f / d[r];
  for (int c = 0; c < cols; ++c) y[size_t(r) * cols + c] = expf(x[size_t(r) * cols + c] - m[r]) * inv;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// ---- s1: warp per row, 3 passes
template <int W>
__global__ void __launch_bounds__(W * 32) s1_warp(const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  const int r = blockIdx.x * W + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (r >= rows) return;
  const float* xr = x + size_t(r) * cols;
  float m = -FLT_MAX;
  for (int c = lane; c < cols; c += 32) m = fmaxf(m, xr[c]);
  m = warp_max(m);
  float d = 0.f;
  for (int c = lane; c < cols; c += 32) d += expf(xr[c] - m);
  const float inv = 1.f / warp_sum(d);
  for (int c = lane; c < cols; c += 32) y[size_t(r) * cols + c] = expf(xr[c] - m) * inv;
}

// ---- s2: warp per row, online max+sum in one pass, then write
template <int W>
__global__ void __launch_bounds__(W * 32) s2_online(const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  const int r = blockIdx.x * W + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (r >= rows) return;
  const float* xr = x + size_t(r) * cols;
  float m = -FLT_MAX, d = 0.f;
  for (int c = lane; c < cols; c += 32) {
    const float v = xr[c];
    const float mn = fmaxf(m, v);
    d = d * expf(m - mn) + expf(v - mn);  // rescale the running sum to the new max
    m = mn;
  }
  // combine lanes: each lane has its own (m, d)
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float mo = __shfl_xor_sync(0xffffffffu, m, o), dob = __shfl_xor_sync(0xffffffffu, d, o);
    const float mn = fmaxf(m, mo);
    d = d * expf(m - mn) + dob * expf(mo - mn);
    m = mn;
  }
  const float inv = 1.f / d;
  for (int c = lane; c < cols; c += 32) y[size_t(r) * cols + c] = expf(xr[c] - m) * inv;
}

// ---- s3: warp per row, float4, row cached in registers (N4 float4 per lane)
template <int W, int N4>
__global__ void __launch_bounds__(W * 32) s3_cached(const float* __restrict__ x, float* __restrict__ y, int rows, int cols) {
  const int r = blockIdx.x * W + threadIdx.x / 32, lane = threadIdx.x & 31;
  if (r >= rows) return;
  const float4* xr = reinterpret_cast<const float4*>(x + size_t(r) * cols);
  float4* yr = reinterpret_cast<float4*>(y + size_t(r) * cols);
  float4 v[N4];
  float m = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < N4; ++i) {
    v[i] = xr[i * 32 + lane];  // lanes read consecutive float4s: 512 contiguous bytes per warp
    m = fmaxf(m, fmaxf(fmaxf(v[i].x, v[i].y), fmaxf(v[i].z, v[i].w)));
  }
  m = warp_max(m);
  float d = 0.f;
#pragma unroll
  for (int i = 0; i < N4; ++i) {
    v[i].x = __expf(v[i].x - m);
    v[i].y = __expf(v[i].y - m);
    v[i].z = __expf(v[i].z - m);
    v[i].w = __expf(v[i].w - m);
    d += (v[i].x + v[i].y) + (v[i].z + v[i].w);
  }
  const float inv = 1.f / warp_sum(d);
#pragma unroll
  for (int i = 0; i < N4; ++i) yr[i * 32 + lane] = make_float4(v[i].x * inv, v[i].y * inv, v[i].z * inv, v[i].w * inv);
}

template <int W>
void add_warp_variants(std::vector<SoftmaxImpl>& v) {
  char b[64];
  std::snprintf(b, sizeof b, "softmax_s1_w%d", W);
  v.push_back({b, [](const float* x, float* y, int rows, int cols, float*, cudaStream_t s) {
                 s1_warp<W><<<div_up(rows, W), W * 32, 0, s>>>(x, y, rows, cols);
                 CUDA_CHECK(cudaGetLastError());
               }, {}});
  std::snprintf(b, sizeof b, "softmax_s2_w%d", W);
  v.push_back({b, [](const float* x, float* y, int rows, int cols, float*, cudaStream_t s) {
                 s2_online<W><<<div_up(rows, W), W * 32, 0, s>>>(x, y, rows, cols);
                 CUDA_CHECK(cudaGetLastError());
               }, {}});
  std::snprintf(b, sizeof b, "softmax_s3_w%d", W);
  v.push_back({b, [](const float* x, float* y, int rows, int cols, float*, cudaStream_t s) {
                 const unsigned g = div_up(rows, W);
                 switch (cols / 128) {
                   case 1: s3_cached<W, 1><<<g, W * 32, 0, s>>>(x, y, rows, cols); break;
                   case 2: s3_cached<W, 2><<<g, W * 32, 0, s>>>(x, y, rows, cols); break;
                   case 4: s3_cached<W, 4><<<g, W * 32, 0, s>>>(x, y, rows, cols); break;
                   case 8: s3_cached<W, 8><<<g, W * 32, 0, s>>>(x, y, rows, cols); break;
                   case 16: s3_cached<W, 16><<<g, W * 32, 0, s>>>(x, y, rows, cols); break;
                   case 32: s3_cached<W, 32><<<g, W * 32, 0, s>>>(x, y, rows, cols); break;
                   default: std::fprintf(stderr, "softmax_s3: unsupported cols %d\n", cols); std::abort();
                 }
                 CUDA_CHECK(cudaGetLastError());
               },
               [](int, int cols) {
                 const int n4 = cols / 128;
                 return cols % 128 == 0 && (n4 == 1 || n4 == 2 || n4 == 4 || n4 == 8 || n4 == 16 || n4 == 32);
               }});
}

}  // namespace

std::vector<SoftmaxImpl> softmax_registry() {
  std::vector<SoftmaxImpl> v;
  v.push_back({"softmax_s0_naive", [](const float* x, float* y, int rows, int cols, float* sc, cudaStream_t s) {
                 const unsigned g = div_up(rows, 256);
                 s0_max<<<g, 256, 0, s>>>(x, rows, cols, sc);
                 s0_sum<<<g, 256, 0, s>>>(x, rows, cols, sc, sc + rows);
                 s0_write<<<g, 256, 0, s>>>(x, y, rows, cols, sc, sc + rows);
                 CUDA_CHECK(cudaGetLastError());
               }, {}});
  add_warp_variants<1>(v);
  add_warp_variants<4>(v);
  add_warp_variants<8>(v);
  return v;
}

}  // namespace joules
