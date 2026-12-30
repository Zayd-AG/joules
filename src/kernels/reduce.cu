// Reduction ladder (sum of n floats), after Mark Harris's classic sequence.
// Every variant except r4 is multi-pass: each block writes one partial sum,
// and the same kernel is re-launched on the partials until one value is left.
//
//   r0 interleaved  tid % (2s) == 0 does the adds   -> warps diverge, half the
//                   threads idle from the first step
//   r1 sequential   tid < s does the adds            -> no divergence inside active
//                   warps; contiguous smem access
//   r2 add-on-load  each thread adds 2 elements while loading
//                                                    -> half the blocks, no idle
//                   threads in the first step
//   r3 shuffles     block reduce = warp __shfl_down_sync + one smem slot per warp
//                                                    -> 5 barriers fewer
//   r4 grid-stride  float4 loads, E float4s per thread, one atomicAdd per block
//                                                    -> single pass, bandwidth-bound
// Tunables: block size (all), float4s per thread E (r4).

#include <cstdio>

#include "joules/check.hpp"
#include "joules/ops.hpp"

namespace joules {
namespace {

unsigned div_up(size_t a, size_t b) { return static_cast<unsigned>((a + b - 1) / b); }

template <int B>
__global__ void __launch_bounds__(B) r0_interleaved(const float* __restrict__ x, size_t n, float* __restrict__ out) {
  __shared__ float s[B];
  const unsigned tid = threadIdx.x;
  const size_t i = size_t(blockIdx.x) * B + tid;
  s[tid] = i < n ? x[i] : 0.f;
  __syncthreads();
  for (unsigned st = 1; st < B; st *= 2) {
    if (tid % (2 * st) == 0) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

template <int B>
__global__ void __launch_bounds__(B) r1_sequential(const float* __restrict__ x, size_t n, float* __restrict__ out) {
  __shared__ float s[B];
  const unsigned tid = threadIdx.x;
  const size_t i = size_t(blockIdx.x) * B + tid;
  s[tid] = i < n ? x[i] : 0.f;
  __syncthreads();
  for (unsigned st = B / 2; st > 0; st >>= 1) {
    if (tid < st) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

template <int B>
__global__ void __launch_bounds__(B) r2_addload(const float* __restrict__ x, size_t n, float* __restrict__ out) {
  __shared__ float s[B];
  const unsigned tid = threadIdx.x;
  const size_t i = size_t(blockIdx.x) * (2 * B) + tid;
  float v = i < n ? x[i] : 0.f;
  if (i + B < n) v += x[i + B];
  s[tid] = v;
  __syncthreads();
  for (unsigned st = B / 2; st > 0; st >>= 1) {
    if (tid < st) s[tid] += s[tid + st];
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = s[0];
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

// Block-wide sum via shuffles; result valid in thread 0.
template <int B>
__device__ __forceinline__ float block_sum(float v) {
  __shared__ float warp_part[B / 32];
  v = warp_sum(v);
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  if (lane == 0) warp_part[wid] = v;
  __syncthreads();
  v = threadIdx.x < B / 32 ? warp_part[threadIdx.x] : 0.f;
  if (wid == 0) v = warp_sum(v);
  return v;
}

template <int B>
__global__ void __launch_bounds__(B) r3_shuffle(const float* __restrict__ x, size_t n, float* __restrict__ out) {
  const size_t i = size_t(blockIdx.x) * (2 * B) + threadIdx.x;
  float v = i < n ? x[i] : 0.f;
  if (i + B < n) v += x[i + B];
  v = block_sum<B>(v);
  if (threadIdx.x == 0) out[blockIdx.x] = v;
}

// Single pass: grid-stride over float4s, E float4s per thread per grid step.
template <int B, int E>
__global__ void __launch_bounds__(B) r4_gridstride(const float* __restrict__ x, size_t n, float* __restrict__ out) {
  const size_t n4 = n / 4;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  const size_t stride = size_t(gridDim.x) * B;
  float v = 0.f;
  for (size_t i = size_t(blockIdx.x) * B + threadIdx.x; i < n4; i += stride * E) {
    float4 a[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {  // issue all E loads before using any -> memory-level parallelism
      const size_t j = i + e * stride;
      a[e] = j < n4 ? x4[j] : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int e = 0; e < E; ++e) v += (a[e].x + a[e].y) + (a[e].z + a[e].w);
  }
  // tail (n not a multiple of 4): handled by block 0
  if (blockIdx.x == 0)
    for (size_t i = n4 * 4 + threadIdx.x; i < n; i += B) v += x[i];
  v = block_sum<B>(v);
  if (threadIdx.x == 0) atomicAdd(out, v);
}

// Multi-pass driver for r0..r3. `per_block` = elements consumed per block.
template <typename K>
void multipass(K kernel, int B, int per_block, const float* x, size_t n, float* out, float* scratch,
               cudaStream_t s) {
  const float* src = x;
  float* bufs[2] = {scratch, scratch + div_up(n, per_block) + 1};
  int which = 0;
  for (;;) {
    const unsigned blocks = div_up(n, per_block);
    float* dst = blocks == 1 ? out : bufs[which];
    kernel<<<blocks, B, 0, s>>>(src, n, dst);
    CUDA_CHECK(cudaGetLastError());
    if (blocks == 1) return;
    src = dst;
    n = blocks;
    which ^= 1;
  }
}

template <int B>
void add_multipass(std::vector<ReduceImpl>& v) {
  char b[64];
  std::snprintf(b, sizeof b, "reduce_r0_b%d", B);
  v.push_back({b, [](const float* x, size_t n, float* o, float* sc, cudaStream_t s) {
                 multipass(r0_interleaved<B>, B, B, x, n, o, sc, s);
               }});
  std::snprintf(b, sizeof b, "reduce_r1_b%d", B);
  v.push_back({b, [](const float* x, size_t n, float* o, float* sc, cudaStream_t s) {
                 multipass(r1_sequential<B>, B, B, x, n, o, sc, s);
               }});
  std::snprintf(b, sizeof b, "reduce_r2_b%d", B);
  v.push_back({b, [](const float* x, size_t n, float* o, float* sc, cudaStream_t s) {
                 multipass(r2_addload<B>, B, 2 * B, x, n, o, sc, s);
               }});
  std::snprintf(b, sizeof b, "reduce_r3_b%d", B);
  v.push_back({b, [](const float* x, size_t n, float* o, float* sc, cudaStream_t s) {
                 multipass(r3_shuffle<B>, B, 2 * B, x, n, o, sc, s);
               }});
}

template <int B, int E>
void add_r4(std::vector<ReduceImpl>& v) {
  char b[64];
  std::snprintf(b, sizeof b, "reduce_r4_b%d_e%d", B, E);
  v.push_back({b, [](const float* x, size_t n, float* o, float*, cudaStream_t s) {
                 CUDA_CHECK(cudaMemsetAsync(o, 0, sizeof(float), s));
                 // Enough blocks to fill the GPU several times over, capped by the work available.
                 int dev = 0, sms = 0;
                 CUDA_CHECK(cudaGetDevice(&dev));
                 CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
                 const unsigned want = div_up(n / 4 + 1, size_t(B) * E);
                 const unsigned blocks = want < unsigned(sms) * 8 ? (want ? want : 1) : unsigned(sms) * 8;
                 r4_gridstride<B, E><<<blocks, B, 0, s>>>(x, n, o);
                 CUDA_CHECK(cudaGetLastError());
               }});
}

}  // namespace

size_t reduce_scratch_floats(size_t n) { return 2 * (n / 64 + 64); }

std::vector<ReduceImpl> reduce_registry() {
  std::vector<ReduceImpl> v;
  add_multipass<128>(v);
  add_multipass<256>(v);
  add_multipass<512>(v);
  add_r4<128, 4>(v);
  add_r4<256, 2>(v);
  add_r4<256, 4>(v);
  add_r4<256, 8>(v);
  add_r4<512, 4>(v);
  return v;
}

}  // namespace joules
