#pragma once
// v5 GEMM kernel template, shared by gemm.cu (default config) and the M3
// tuning space (gemm_tune_v5.cu). See gemm.cu for the ladder overview.

#include <cuda_runtime.h>

namespace joules {
namespace kern {

inline unsigned div_up_u(int a, int b) { return static_cast<unsigned>((a + b - 1) / b); }

// ------------------------------------------------------------------------ v5

// Same micro-tile scheme as v4, with fewer, wider memory instructions:
//  - Global loads of A and B use float4 (16 bytes/instruction instead of 4).
//  - The A tile is stored TRANSPOSED in shared memory (As[k][m]). In v4, a
//    thread's TM values of A were in different rows (As[tr+i][k], stride BK),
//    so they needed TM separate loads. Transposed, they're contiguous
//    (As[k][tr..tr+TM)), so they load as TM/4 float4s, like B.
//  - C is written with float4 stores.
// Requirement: K % 4 == 0 and N % 4 == 0, so every float4 is 16-byte aligned
// and lies either entirely inside or entirely outside the matrix.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    gemm_v5_vec(int M, int N, int K, float alpha, const float* __restrict__ A,
                const float* __restrict__ B, float beta, float* __restrict__ C) {
  static_assert(BK % 4 == 0 && BN % 4 == 0 && TM % 4 == 0 && TN % 4 == 0, "float4 tiling");
  constexpr int NT = (BM / TM) * (BN / TN);
  __shared__ __align__(16) float As[BK][BM];  // transposed
  __shared__ __align__(16) float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int tr = (tid / (BN / TN)) * TM;
  const int tc = (tid % (BN / TN)) * TN;
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);

  float acc[TM][TN] = {};
  float ra[TM], rb[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    // A tile: BM rows x BK cols, read as float4 along k, written transposed.
    for (int i = tid; i < BM * BK / 4; i += NT) {
      const int r = i / (BK / 4), c = (i % (BK / 4)) * 4;
      const float4 v = (bm + r < M && k0 + c < K)
                           ? *reinterpret_cast<const float4*>(&A[static_cast<size_t>(bm + r) * K + k0 + c])
                           : zero;
      As[c + 0][r] = v.x;
      As[c + 1][r] = v.y;
      As[c + 2][r] = v.z;
      As[c + 3][r] = v.w;
    }
    // B tile: BK rows x BN cols, float4 in and float4 out.
    for (int i = tid; i < BK * BN / 4; i += NT) {
      const int r = i / (BN / 4), c = (i % (BN / 4)) * 4;
      const float4 v = (k0 + r < K && bn + c < N)
                           ? *reinterpret_cast<const float4*>(&B[static_cast<size_t>(k0 + r) * N + bn + c])
                           : zero;
      *reinterpret_cast<float4*>(&Bs[r][c]) = v;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int i = 0; i < TM; i += 4) *reinterpret_cast<float4*>(&ra[i]) = *reinterpret_cast<const float4*>(&As[k][tr + i]);
#pragma unroll
      for (int j = 0; j < TN; j += 4) *reinterpret_cast<float4*>(&rb[j]) = *reinterpret_cast<const float4*>(&Bs[k][tc + j]);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += ra[i] * rb[j];
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = bm + tr + i;
    if (row >= M) continue;
#pragma unroll
    for (int j = 0; j < TN; j += 4) {
      const int col = bn + tc + j;
      if (col >= N) continue;  // N % 4 == 0, so the whole float4 is in or out
      float4* dst = reinterpret_cast<float4*>(&C[static_cast<size_t>(row) * N + col]);
      float4 out = make_float4(alpha * acc[i][j], alpha * acc[i][j + 1], alpha * acc[i][j + 2], alpha * acc[i][j + 3]);
      if (beta != 0.f) {
        const float4 old = *dst;
        out.x += beta * old.x;
        out.y += beta * old.y;
        out.z += beta * old.z;
        out.w += beta * old.w;
      }
      *dst = out;
    }
  }
}

}  // namespace kern
}  // namespace joules
