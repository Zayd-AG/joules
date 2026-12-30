#pragma once
// v5b: v5 plus the three fixes the M2 Nsight Compute profile pointed to
// (results/M2_RESULTS.md, "Why cuBLAS is still 3x faster").
//
//  1. Conflict-free shared-memory reads. In v5 a thread's TN columns were
//     contiguous (tc = (tid % 16) * 8), so 8 threads of a quarter-warp issuing
//     float4 loads hit float offsets 0, 8, 16, ... 56 -> banks {0,8,16,24} twice
//     -> 2-way conflicts on every B read. Here the micro-tile is split into
//     float4 strips spaced BN/(TN/4) apart: thread cx reads columns
//     q*(4*BN/TN) + cx*4, so a quarter-warp reads 32 consecutive floats
//     (all 32 banks, once). Same trick for A rows.
//     The transposed A store (As[k][m]) also conflicted 2-way: the two threads
//     that load one row (BK=8 -> 2 float4s per row) wrote to the same bank.
//     Padding each As row by 4 floats shifts the second one by 16 banks.
//  2. Double buffering. Two shared-memory stages: while the warps compute on
//     stage s, the next tile's global loads are already in flight into
//     registers, then get written to stage s^1. One __syncthreads per k-tile
//     instead of two, and global latency overlaps the FMAs.
//  3. Block swizzle (GROUP > 1). Blocks are launched in a 1D grid and mapped
//     so that GROUP consecutive blocks walk DOWN a column of C tiles before
//     moving right. Blocks running at the same time then share B tiles (and
//     A rows) in L2, cutting DRAM traffic. GROUP = 1 is the plain raster order.
//
// Requirements: K % 4 == 0 and N % 4 == 0 (float4 alignment), like v5.

#include <cuda_runtime.h>

namespace joules {
namespace kern {

template <int BM, int BN, int BK, int TM, int TN>
struct V5bShape {
  static constexpr int NT = (BM / TM) * (BN / TN);   // threads per block
  static constexpr int APAD = 4;                     // floats of padding per As row
  static constexpr int LDA = BM + APAD;              // As row stride (floats)
  static constexpr int A_F4 = BM * BK / 4;           // float4s per A tile
  static constexpr int B_F4 = BK * BN / 4;           // float4s per B tile
  static constexpr int A_PER = A_F4 / NT;            // float4 loads per thread per tile
  static constexpr int B_PER = B_F4 / NT;
  static constexpr int STAGE_FLOATS = BK * LDA + BK * BN;
  static constexpr int SMEM_BYTES = 2 * STAGE_FLOATS * 4;

  // Compile-time constraint filter for the tuning space.
  static constexpr bool valid() {
    return BM % TM == 0 && BN % TN == 0 && TM % 4 == 0 && TN % 4 == 0 && BK % 4 == 0 &&
           NT >= 64 && NT <= 512 &&                       // reasonable block sizes
           A_F4 % NT == 0 && B_F4 % NT == 0 &&            // every thread loads the same count
           A_PER >= 1 && B_PER >= 1 &&
           SMEM_BYTES <= 99 * 1024 &&                     // sm_120 opt-in limit per block
           TM * TN + 4 * (A_PER + B_PER) + TM + TN <= 200;  // keep clear of register spills
  }
};

template <int BM, int BN, int BK, int TM, int TN, int GROUP>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    gemm_v5b(int M, int N, int K, float alpha, const float* __restrict__ A, const float* __restrict__ B,
             float beta, float* __restrict__ C) {
  using S = V5bShape<BM, BN, BK, TM, TN>;
  constexpr int NT = S::NT, LDA = S::LDA;
  constexpr int ROW_STRIDE = 4 * BM / TM;  // distance between a thread's float4 row strips
  constexpr int COL_STRIDE = 4 * BN / TN;  // distance between a thread's float4 column strips

  extern __shared__ __align__(16) float smem[];
  // stage s: As = smem + s*STAGE, laid out [BK][LDA]; Bs follows, [BK][BN]
  auto As = [&](int s) { return smem + s * S::STAGE_FLOATS; };
  auto Bs = [&](int s) { return smem + s * S::STAGE_FLOATS + BK * LDA; };

  // ---- block swizzle: 1D grid -> (tile row pm, tile col pn)
  const int num_m = (M + BM - 1) / BM, num_n = (N + BN - 1) / BN;
  int pm, pn;
  if constexpr (GROUP > 1) {
    const int pid = blockIdx.x;
    const int width = GROUP * num_n;           // blocks in one group of GROUP tile-rows
    const int first_m = (pid / width) * GROUP;
    const int gsize = min(num_m - first_m, GROUP);
    pm = first_m + (pid % width) % gsize;
    pn = (pid % width) / gsize;
  } else {
    pm = blockIdx.x / num_n;
    pn = blockIdx.x % num_n;
  }
  const int bm = pm * BM, bn = pn * BN;

  const int tid = threadIdx.x;
  const int cx = tid % (BN / TN);  // column group of this thread
  const int ry = tid / (BN / TN);  // row group

  const float4 zero = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 a_reg[S::A_PER], b_reg[S::B_PER];

  auto load_global = [&](int k0) {
#pragma unroll
    for (int t = 0; t < S::A_PER; ++t) {
      const int f = tid + t * NT;
      const int r = f / (BK / 4), c = (f % (BK / 4)) * 4;
      a_reg[t] = (bm + r < M && k0 + c < K)
                     ? *reinterpret_cast<const float4*>(&A[static_cast<size_t>(bm + r) * K + k0 + c])
                     : zero;
    }
#pragma unroll
    for (int t = 0; t < S::B_PER; ++t) {
      const int f = tid + t * NT;
      const int r = f / (BN / 4), c = (f % (BN / 4)) * 4;
      b_reg[t] = (k0 + r < K && bn + c < N)
                     ? *reinterpret_cast<const float4*>(&B[static_cast<size_t>(k0 + r) * N + bn + c])
                     : zero;
    }
  };
  auto store_smem = [&](int s) {
    float* as = As(s);
    float* bs = Bs(s);
#pragma unroll
    for (int t = 0; t < S::A_PER; ++t) {
      const int f = tid + t * NT;
      const int r = f / (BK / 4), c = (f % (BK / 4)) * 4;
      as[(c + 0) * LDA + r] = a_reg[t].x;  // transposed store, padded rows
      as[(c + 1) * LDA + r] = a_reg[t].y;
      as[(c + 2) * LDA + r] = a_reg[t].z;
      as[(c + 3) * LDA + r] = a_reg[t].w;
    }
#pragma unroll
    for (int t = 0; t < S::B_PER; ++t) {
      const int f = tid + t * NT;
      const int r = f / (BN / 4), c = (f % (BN / 4)) * 4;
      *reinterpret_cast<float4*>(&bs[r * BN + c]) = b_reg[t];
    }
  };

  float acc[TM][TN] = {};
  float ra[TM], rb[TN];

  load_global(0);
  store_smem(0);
  __syncthreads();

  int stage = 0;
  for (int k0 = 0; k0 < K; k0 += BK) {
    const bool has_next = k0 + BK < K;
    if (has_next) load_global(k0 + BK);  // in flight while we compute below

    const float* as = As(stage);
    const float* bs = Bs(stage);
#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int p = 0; p < TM / 4; ++p)
        *reinterpret_cast<float4*>(&ra[p * 4]) =
            *reinterpret_cast<const float4*>(&as[k * LDA + p * ROW_STRIDE + ry * 4]);
#pragma unroll
      for (int q = 0; q < TN / 4; ++q)
        *reinterpret_cast<float4*>(&rb[q * 4]) =
            *reinterpret_cast<const float4*>(&bs[k * BN + q * COL_STRIDE + cx * 4]);
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += ra[i] * rb[j];
    }

    // Writing the other stage is safe: the barrier at the end of the previous
    // iteration guarantees every warp has finished reading it.
    if (has_next) store_smem(stage ^ 1);
    __syncthreads();
    stage ^= 1;
  }

  // ---- epilogue: float4 stores, BLAS beta == 0 semantics
#pragma unroll
  for (int p = 0; p < TM / 4; ++p)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int row = bm + p * ROW_STRIDE + ry * 4 + e;
      if (row >= M) continue;
#pragma unroll
      for (int q = 0; q < TN / 4; ++q) {
        const int col = bn + q * COL_STRIDE + cx * 4;
        if (col >= N) continue;  // N % 4 == 0 -> whole float4 in or out
        const float* a = &acc[p * 4 + e][q * 4];
        float4 out = make_float4(alpha * a[0], alpha * a[1], alpha * a[2], alpha * a[3]);
        float4* dst = reinterpret_cast<float4*>(&C[static_cast<size_t>(row) * N + col]);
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
