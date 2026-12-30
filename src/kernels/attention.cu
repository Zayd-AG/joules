// Attention forward (M5). See include/joules/attention.hpp.
//
// attn_flash<D>: FlashAttention-2-style fused kernel.
//   - grid (S/64, BH); 4 warps per block, each owns 16 query rows; key/value tiles of 64.
//   - Q tile loaded once (cp.async -> smem -> ldmatrix -> registers).
//   - K/V tiles double-buffered with cp.async: tile j+1 loads while tile j is computed.
//   - S = Q K^T with mma.m16n8k16 (K rows are the "col" B operand directly; ldmatrix).
//   - online softmax in registers (running max m, running sum l, rescale O by exp2(m_old-m_new)),
//     in base 2 with log2(e) folded into the scale.
//   - P is re-packed from the S accumulator layout straight into A-operand registers
//     (the C fragment of one m16n8k16 is half of the A fragment of the next): P never
//     touches shared or global memory.
//   - O += P V with ldmatrix.trans on V; O divided by l at the end, written as FP16.
//   - causal: key tiles beyond the diagonal are skipped entirely; the diagonal tile is masked.
// The S x S score matrix never exists in memory: DRAM traffic is O(S*D) per head instead of O(S^2).

#include <cfloat>
#include <cmath>
#include <mutex>

#include "joules/attention.hpp"
#include "joules/check.hpp"
#include "mma_ptx.cuh"

namespace joules {
namespace {
using namespace ptx;

constexpr int BR = 64, BC = 64, NT = 128;

__device__ __forceinline__ unsigned pack_half2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);  // a -> low 16 bits (the lower column index)
  return *reinterpret_cast<unsigned*>(&h);
}

template <int D>
__global__ void __launch_bounds__(NT) flash_fwd(const half* __restrict__ Q, const half* __restrict__ K,
                                                const half* __restrict__ V, half* __restrict__ O, int S,
                                                float scale_log2, bool causal) {
  constexpr int LD = D + 8;  // padded row (halves): ldmatrix conflict-free, rows 16-byte aligned
  extern __shared__ __align__(16) half smem[];
  half* Qs = smem;
  half* Ks = Qs + BR * LD;  // [2][BC][LD]
  half* Vs = Ks + 2 * BC * LD;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane / 4, q = lane % 4;
  // causal blocks do unequal work (block i visits i+1 tiles): launch the heavy ones first
  const int qb = causal ? (gridDim.x - 1 - blockIdx.x) : blockIdx.x;
  const int q0 = qb * BR;
  const size_t head = size_t(blockIdx.y) * S * D;
  const half* Qg = Q + head + size_t(q0) * D;
  const half* Kg = K + head;
  const half* Vg = V + head;

  auto load_rows = [&](half* dst, const half* src, int rows) {
    for (int i = tid; i < rows * D / 8; i += NT) {
      const int r = i / (D / 8), c = (i % (D / 8)) * 8;
      cp_async16(dst + r * LD + c, src + size_t(r) * D + c);
    }
  };
  const int n_tiles = causal ? qb + 1 : S / BC;

  load_rows(Qs, Qg, BR);
  load_rows(Ks, Kg, BC);
  load_rows(Vs, Vg, BC);
  cp_async_commit();

  unsigned qf[D / 16][4];
  float o[D / 8][4] = {};
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};  // rows g and g+8 of this warp's 16

  for (int j = 0; j < n_tiles; ++j) {
    cp_async_wait<0>();
    __syncthreads();  // tile j visible to all; everyone finished tile j-1 (its buffer is refilled next)
    if (j + 1 < n_tiles) {
      const int st = (j + 1) & 1;
      load_rows(Ks + st * BC * LD, Kg + size_t(j + 1) * BC * D, BC);
      load_rows(Vs + st * BC * LD, Vg + size_t(j + 1) * BC * D, BC);
    }
    cp_async_commit();
    if (j == 0) {
#pragma unroll
      for (int kk = 0; kk < D / 16; ++kk)
        ldmatrix_x4(qf[kk], Qs + (warp * 16 + (lane % 16)) * LD + kk * 16 + (lane / 16) * 8);
    }
    const half* ks = Ks + (j & 1) * BC * LD;
    const half* vs = Vs + (j & 1) * BC * LD;

    // ---- S = Q K^T (16 x 64 per warp)
    float s[BC / 8][4] = {};
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk)
#pragma unroll
      for (int jn = 0; jn < BC / 8; jn += 2) {
        unsigned t[4];  // (n0-7,d0-7) (n0-7,d8-15) (n8-15,d0-7) (n8-15,d8-15)
        ldmatrix_x4(t, ks + (jn * 8 + (lane % 8) + (lane / 16) * 8) * LD + kk * 16 + ((lane / 8) % 2) * 8);
        mma16816(s[jn], qf[kk], t[0], t[1]);
        mma16816(s[jn + 1], qf[kk], t[2], t[3]);
      }

    // ---- scale, causal mask on the diagonal tile, online softmax
    const bool diag = causal && j == qb;
    float rmax[2] = {-INFINITY, -INFINITY};
#pragma unroll
    for (int jn = 0; jn < BC / 8; ++jn)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        float x = s[jn][e] * scale_log2;
        if (diag) {
          const int key = jn * 8 + 2 * q + (e & 1), row = warp * 16 + g + (e >= 2 ? 8 : 0);
          if (key > row) x = -INFINITY;
        }
        s[jn][e] = x;
        rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
      }
    float corr[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 1));
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(0xffffffffu, rmax[r], 2));
      const float mn = fmaxf(m[r], rmax[r]);
      corr[r] = exp2f(m[r] - mn);  // m = -inf on the first tile -> 0
      m[r] = mn;
      l[r] *= corr[r];
    }
#pragma unroll
    for (int dn = 0; dn < D / 8; ++dn) {
      o[dn][0] *= corr[0];
      o[dn][1] *= corr[0];
      o[dn][2] *= corr[1];
      o[dn][3] *= corr[1];
    }
    unsigned pf[BC / 16][4];
#pragma unroll
    for (int jn = 0; jn < BC / 8; ++jn) {
      const float p0 = exp2f(s[jn][0] - m[0]), p1 = exp2f(s[jn][1] - m[0]);
      const float p2 = exp2f(s[jn][2] - m[1]), p3 = exp2f(s[jn][3] - m[1]);
      l[0] += p0 + p1;  // per-thread partial; the quad's partials are combined once at the end
      l[1] += p2 + p3;
      // C layout of n-frag jn == half of the A fragment of k-step jn/2
      pf[jn / 2][(jn & 1) * 2 + 0] = pack_half2(p0, p1);
      pf[jn / 2][(jn & 1) * 2 + 1] = pack_half2(p2, p3);
    }

    // ---- O += P V
#pragma unroll
    for (int t = 0; t < BC / 16; ++t)
#pragma unroll
      for (int dn = 0; dn < D / 8; dn += 2) {
        unsigned b[4];
        ldmatrix_x4_trans(b, vs + (t * 16 + (lane % 8) + ((lane / 8) % 2) * 8) * LD + dn * 8 + (lane / 16) * 8);
        mma16816(o[dn], pf[t], b[0], b[1]);
        mma16816(o[dn + 1], pf[t], b[2], b[3]);
      }
  }
  cp_async_wait<0>();

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
    l[r] = 1.f / l[r];
  }
  half* Og = O + head + size_t(q0 + warp * 16) * D;
#pragma unroll
  for (int dn = 0; dn < D / 8; ++dn) {
    const int c = dn * 8 + 2 * q;
    *reinterpret_cast<__half2*>(Og + size_t(g) * D + c) = __floats2half2_rn(o[dn][0] * l[0], o[dn][1] * l[0]);
    *reinterpret_cast<__half2*>(Og + size_t(g + 8) * D + c) = __floats2half2_rn(o[dn][2] * l[1], o[dn][3] * l[1]);
  }
}

template <int D>
void launch_flash(const AttnArgs& a, cudaStream_t s) {
  constexpr int smem = (BR + 4 * BC) * (D + 8) * 2;
  static std::once_flag once;
  std::call_once(once, [] {
    CUDA_CHECK(cudaFuncSetAttribute(flash_fwd<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  });
  const float scale_log2 = 1.4426950408889634f / std::sqrt(float(D));
  flash_fwd<D><<<dim3(a.S / BR, a.BH), NT, smem, s>>>(a.Q, a.K, a.V, a.O, a.S, scale_log2, a.causal);
  CUDA_CHECK(cudaGetLastError());
}

// ------------------------------------------------------------------ naive reference
__global__ void naive_scores(const half* __restrict__ Q, const half* __restrict__ K, float* __restrict__ Sc, int S,
                             int D, float scale, bool causal) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int bh = blockIdx.y;
  if (idx >= size_t(S) * S) return;
  const int i = idx / S, j = idx % S;
  float v = -INFINITY;
  if (!causal || j <= i) {
    v = 0.f;
    const half* q = Q + (size_t(bh) * S + i) * D;
    const half* k = K + (size_t(bh) * S + j) * D;
    for (int d = 0; d < D; ++d) v += __half2float(q[d]) * __half2float(k[d]);
    v *= scale;
  }
  Sc[size_t(bh) * S * S + idx] = v;
}

// One warp per row: FP32 scores (already masked with -inf) -> FP16 probabilities.
__global__ void softmax_rows_to_half(const float* __restrict__ Sc, half* __restrict__ P, size_t rows, int S) {
  const size_t r = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const float* x = Sc + r * S;
  float m = -INFINITY;
  for (int c = lane; c < S; c += 32) m = fmaxf(m, x[c]);
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
  float d = 0.f;
  for (int c = lane; c < S; c += 32) d += __expf(x[c] - m);
  for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
  const float inv = 1.f / d;
  for (int c = lane; c < S; c += 32) P[r * S + c] = __float2half(__expf(x[c] - m) * inv);
}

__global__ void naive_pv(const half* __restrict__ P, const half* __restrict__ V, half* __restrict__ O, int S, int D) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int bh = blockIdx.y;
  if (idx >= size_t(S) * D) return;
  const int i = idx / D, d = idx % D;
  const half* p = P + (size_t(bh) * S + i) * S;
  const half* v = V + size_t(bh) * S * D + d;
  float acc = 0.f;
  for (int j = 0; j < S; ++j) acc += __half2float(p[j]) * __half2float(v[size_t(j) * D]);
  O[size_t(bh) * S * D + idx] = __float2half(acc);
}

// Causal mask for the cuBLAS path: scores above the diagonal -> -inf (a separate pass,
// as an unfused pipeline would do it).
__global__ void mask_upper(float* __restrict__ Sc, int S) {
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size_t(S) * S) return;
  if (int(idx % S) > int(idx / S)) Sc[size_t(blockIdx.y) * S * S + idx] = -INFINITY;
}

struct Workspace {
  float* scores;
  half* probs;
};
Workspace split_ws(const AttnArgs& a) {
  float* sc = static_cast<float*>(a.workspace);
  return {sc, reinterpret_cast<half*>(sc + size_t(a.BH) * a.S * a.S)};
}

}  // namespace

size_t attn_workspace_bytes(const AttnArgs& a) { return size_t(a.BH) * a.S * a.S * (sizeof(float) + sizeof(half)); }

std::vector<AttnImpl> attn_registry(cublasHandle_t h) {
  std::vector<AttnImpl> v;
  v.push_back({"attn_naive",
               [](const AttnArgs& a, cudaStream_t s) {
                 const Workspace w = split_ws(a);
                 const size_t ss = size_t(a.S) * a.S;
                 naive_scores<<<dim3(unsigned((ss + 255) / 256), a.BH), 256, 0, s>>>(
                     a.Q, a.K, w.scores, a.S, a.D, 1.f / std::sqrt(float(a.D)), a.causal);
                 const size_t rows = size_t(a.BH) * a.S;
                 softmax_rows_to_half<<<unsigned((rows * 32 + 255) / 256), 256, 0, s>>>(w.scores, w.probs, rows, a.S);
                 naive_pv<<<dim3(unsigned((size_t(a.S) * a.D + 255) / 256), a.BH), 256, 0, s>>>(w.probs, a.V, a.O,
                                                                                                  a.S, a.D);
                 CUDA_CHECK(cudaGetLastError());
               },
               {}});
  v.push_back({"attn_unfused",
               [h](const AttnArgs& a, cudaStream_t s) {
                 const Workspace w = split_ws(a);
                 const long long sd = (long long)a.S * a.D, ss = (long long)a.S * a.S;
                 CUBLAS_CHECK(cublasSetStream(h, s));
                 // scores (row-major S x S) = scale * Q K^T  <=>  col-major: K^T(op T) x Q^T
                 const float scale = 1.f / std::sqrt(float(a.D)), zero = 0.f, one = 1.f;
                 CUBLAS_CHECK(cublasGemmStridedBatchedEx(h, CUBLAS_OP_T, CUBLAS_OP_N, a.S, a.S, a.D, &scale, a.K,
                                                         CUDA_R_16F, a.D, sd, a.Q, CUDA_R_16F, a.D, sd, &zero,
                                                         w.scores, CUDA_R_32F, a.S, ss, a.BH, CUBLAS_COMPUTE_32F,
                                                         CUBLAS_GEMM_DEFAULT));
                 if (a.causal)
                   mask_upper<<<dim3(unsigned((ss + 255) / 256), a.BH), 256, 0, s>>>(w.scores, a.S);
                 const size_t rows = size_t(a.BH) * a.S;
                 softmax_rows_to_half<<<unsigned((rows * 32 + 255) / 256), 256, 0, s>>>(w.scores, w.probs, rows, a.S);
                 CUDA_CHECK(cudaGetLastError());
                 // O (row-major S x D) = P V  <=>  col-major: V^T x P^T
                 CUBLAS_CHECK(cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, a.D, a.S, a.S, &one, a.V,
                                                         CUDA_R_16F, a.D, sd, w.probs, CUDA_R_16F, a.S, ss, &zero,
                                                         a.O, CUDA_R_16F, a.D, sd, a.BH, CUBLAS_COMPUTE_32F,
                                                         CUBLAS_GEMM_DEFAULT));
               },
               {}});
  v.push_back({"attn_flash",
               [](const AttnArgs& a, cudaStream_t s) {
                 if (a.D == 64) launch_flash<64>(a, s);
                 else launch_flash<128>(a, s);
               },
               [](const AttnArgs& a) { return (a.D == 64 || a.D == 128) && a.S % 64 == 0; }});
  return v;
}

}  // namespace joules
