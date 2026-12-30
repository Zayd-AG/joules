// Tensor-core GEMM ladder (M5). FP16 inputs, FP32 accumulate and output.
//
//   hgemm_v6a_wmma   each warp computes a 32x32 tile with WMMA, loading fragments
//                    straight from global memory (no shared memory). The "just use
//                    the tensor cores" baseline: compute is fast, but every operand is
//                    re-read from L2/DRAM by every warp that needs it.
//   hgemm_v6_*       the real kernel: raw PTX `mma.sync.m16n8k16` with
//                    - block tile BMxBNx32 staged through shared memory,
//                    - `cp.async` 16-byte global->smem copies in a STAGES-deep pipeline
//                      (loads for tile k+STAGES-1 fly while tile k is computed),
//                    - `ldmatrix` (x4, and x4.trans for B) to build mma fragments,
//                    - rows padded by 8 halves (16 B) so ldmatrix is bank-conflict free,
//                    - the same block swizzle as v5b (GROUP=8) for L2 reuse.
// Requires M % BM == 0, N % BN == 0, K % 32 == 0 (checked by `supports`).

#include <mma.h>

#include <cstdio>
#include <mutex>

#include "joules/check.hpp"
#include "joules/hgemm.hpp"
#include "mma_ptx.cuh"

namespace joules {
namespace {
using namespace ptx;

// ------------------------------------------------------------------ v6a: WMMA from global
__global__ void v6a_wmma(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C, int M,
                         int N, int K) {
  using namespace nvcuda;
  const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int tiles_n = N / 32;
  const int tm = warp / tiles_n, tn = warp % tiles_n;
  if (tm * 32 >= M) return;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.f);
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b[2];
  for (int k = 0; k < K; k += 16) {
    for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], A + size_t(tm * 32 + i * 16) * K + k, K);
    for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], B + size_t(k) * N + tn * 32 + j * 16, N);
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
  }
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      wmma::store_matrix_sync(C + size_t(tm * 32 + i * 16) * N + tn * 32 + j * 16, acc[i][j], N,
                              wmma::mem_row_major);
}

// ------------------------------------------------------------------ v6: mma.sync pipeline
template <int BM, int BN, int WM, int WN, int STAGES>
struct V6Shape {
  static constexpr int BK = 32, PAD = 8;
  static constexpr int LDA = BK + PAD, LDB = BN + PAD;  // halves; rows stay 16-byte aligned
  static constexpr int WARPS = (BM / WM) * (BN / WN), NT = WARPS * 32;
  static constexpr int MF = WM / 16, NF = WN / 8;  // mma tiles per warp
  static constexpr int A_STAGE = BM * LDA, B_STAGE = BK * LDB;
  static constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * 2;
  static_assert(NF % 2 == 0, "B fragments are loaded in pairs (ldmatrix.x4.trans)");
  static_assert((BM * BK / 8) % NT == 0 && (BK * BN / 8) % NT == 0, "whole 16-byte copies per thread");
};

template <int BM, int BN, int WM, int WN, int STAGES, int GROUP>
__global__ void __launch_bounds__(V6Shape<BM, BN, WM, WN, STAGES>::NT)
    v6_mma(const half* __restrict__ A, const half* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
  using S = V6Shape<BM, BN, WM, WN, STAGES>;
  extern __shared__ __align__(16) half smem[];
  half* As = smem;
  half* Bs = smem + STAGES * S::A_STAGE;

  // block swizzle (as v5b): walk GROUP tile-rows at a time so concurrent blocks share A/B in L2
  const int num_m = M / BM, num_n = N / BN, pid = blockIdx.x;
  const int width = GROUP * num_n, first_m = (pid / width) * GROUP;
  const int gsize = min(num_m - first_m, GROUP);
  const int bm = first_m + (pid % width) % gsize, bn = (pid % width) / gsize;

  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / (BN / WN), wn = warp % (BN / WN);
  const half* Ag = A + size_t(bm) * BM * K;
  const half* Bg = B + size_t(bn) * BN;

  auto load_tile = [&](int stage, int k0) {
    half* as = As + stage * S::A_STAGE;
    half* bs = Bs + stage * S::B_STAGE;
#pragma unroll
    for (int i = tid; i < BM * S::BK / 8; i += S::NT) {  // A: BM rows x 4 chunks
      const int r = i / (S::BK / 8), c = (i % (S::BK / 8)) * 8;
      cp_async16(as + r * S::LDA + c, Ag + size_t(r) * K + k0 + c);
    }
#pragma unroll
    for (int i = tid; i < S::BK * BN / 8; i += S::NT) {  // B: 32 rows x BN/8 chunks
      const int r = i / (BN / 8), c = (i % (BN / 8)) * 8;
      cp_async16(bs + r * S::LDB + c, Bg + size_t(k0 + r) * N + c);
    }
  };

  float acc[S::MF][S::NF][4] = {};
  const int KT = K / S::BK;

  // prologue: fill STAGES-1 stages
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_tile(s, s * S::BK);
    cp_async_commit();
  }

  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<STAGES - 2>();  // tile kt has landed
    __syncthreads();              // ...for every thread, and everyone is done with the stage we refill next
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) load_tile(nk % STAGES, nk * S::BK);
      cp_async_commit();
    }
    const half* as = As + (kt % STAGES) * S::A_STAGE;
    const half* bs = Bs + (kt % STAGES) * S::B_STAGE;
#pragma unroll
    for (int kk = 0; kk < S::BK; kk += 16) {
      unsigned af[S::MF][4], bf[S::NF][2];
#pragma unroll
      for (int i = 0; i < S::MF; ++i) {
        const int r = wm * WM + i * 16 + (lane % 16), c = kk + (lane / 16) * 8;
        ldmatrix_x4(af[i], as + r * S::LDA + c);
      }
#pragma unroll
      for (int j = 0; j < S::NF; j += 2) {
        // matrices: (k0-7,n0-7) (k8-15,n0-7) (k0-7,n8-15) (k8-15,n8-15)
        const int r = kk + (lane % 8) + ((lane / 8) % 2) * 8, c = wn * WN + j * 8 + (lane / 16) * 8;
        unsigned t[4];
        ldmatrix_x4_trans(t, bs + r * S::LDB + c);
        bf[j][0] = t[0];
        bf[j][1] = t[1];
        bf[j + 1][0] = t[2];
        bf[j + 1][1] = t[3];
      }
#pragma unroll
      for (int i = 0; i < S::MF; ++i)
#pragma unroll
        for (int j = 0; j < S::NF; ++j) mma16816(acc[i][j], af[i], bf[j][0], bf[j][1]);
    }
  }
  cp_async_wait<0>();

  // epilogue: c0,c1 at (row g, cols 2q..2q+1), c2,c3 at row g+8
  const int g = lane / 4, q = lane % 4;
#pragma unroll
  for (int i = 0; i < S::MF; ++i)
#pragma unroll
    for (int j = 0; j < S::NF; ++j) {
      const int row = bm * BM + wm * WM + i * 16 + g, col = bn * BN + wn * WN + j * 8 + q * 2;
      *reinterpret_cast<float2*>(C + size_t(row) * N + col) = make_float2(acc[i][j][0], acc[i][j][1]);
      *reinterpret_cast<float2*>(C + size_t(row + 8) * N + col) = make_float2(acc[i][j][2], acc[i][j][3]);
    }
}

template <int BM, int BN, int WM, int WN, int STAGES>
HgemmImpl make_v6(const char* name) {
  using S = V6Shape<BM, BN, WM, WN, STAGES>;
  auto launch = [](const HgemmArgs& a, cudaStream_t s) {
    auto kern = v6_mma<BM, BN, WM, WN, STAGES, 8>;
    static std::once_flag once;
    std::call_once(once, [&] {
      CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, S::SMEM_BYTES));
    });
    kern<<<(a.M / BM) * (a.N / BN), S::NT, S::SMEM_BYTES, s>>>(a.A, a.B, a.C, a.M, a.N, a.K);
    CUDA_CHECK(cudaGetLastError());
  };
  auto supports = [](const HgemmArgs& a) { return a.M % BM == 0 && a.N % BN == 0 && a.K % S::BK == 0; };
  return {name, launch, supports};
}

__global__ void to_half_kernel(const float* __restrict__ x, half* __restrict__ y, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    y[i] = __float2half(x[i]);
}

}  // namespace

void to_half(const float* x, half* y, size_t n, cudaStream_t s) {
  to_half_kernel<<<1024, 256, 0, s>>>(x, y, n);
  CUDA_CHECK(cudaGetLastError());
}

std::vector<HgemmImpl> hgemm_registry(cublasHandle_t h) {
  std::vector<HgemmImpl> v;
  v.push_back({"hgemm_v6a_wmma",
               [](const HgemmArgs& a, cudaStream_t s) {
                 const long warps = long(a.M / 32) * (a.N / 32);
                 v6a_wmma<<<unsigned((warps * 32 + 255) / 256), 256, 0, s>>>(a.A, a.B, a.C, a.M, a.N, a.K);
                 CUDA_CHECK(cudaGetLastError());
               },
               [](const HgemmArgs& a) { return a.M % 32 == 0 && a.N % 32 == 0 && a.K % 16 == 0; }});
  // name: block tile, warp tile, pipeline stages
  v.push_back(make_v6<128, 128, 64, 32, 3>("hgemm_v6_128x128_w64x32_s3"));
  v.push_back(make_v6<128, 128, 64, 64, 3>("hgemm_v6_128x128_w64x64_s3"));
  v.push_back(make_v6<128, 128, 64, 32, 4>("hgemm_v6_128x128_w64x32_s4"));
  v.push_back(make_v6<128, 256, 64, 64, 3>("hgemm_v6_128x256_w64x64_s3"));
  v.push_back(make_v6<256, 128, 64, 64, 3>("hgemm_v6_256x128_w64x64_s3"));
  v.push_back(make_v6<64, 128, 32, 64, 4>("hgemm_v6_64x128_w32x64_s4"));
  v.push_back(make_v6<64, 64, 32, 32, 4>("hgemm_v6_64x64_w32x32_s4"));
  v.push_back({"cublas_hgemm",
               [h](const HgemmArgs& a, cudaStream_t s) {
                 const float one = 1.f, zero = 0.f;
                 CUBLAS_CHECK(cublasSetStream(h, s));
                 // row-major C = A B  <=>  column-major C^T = B^T A^T
                 CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, a.N, a.M, a.K, &one, a.B, CUDA_R_16F, a.N,
                                           a.A, CUDA_R_16F, a.K, &zero, a.C, CUDA_R_32F, a.N, CUBLAS_COMPUTE_32F,
                                           CUBLAS_GEMM_DEFAULT));
               },
               {}});
  return v;
}

}  // namespace joules
