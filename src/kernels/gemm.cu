// GEMM ladder (SPEC 3.3). Every variant computes the same thing:
//   C[M x N] = alpha * A[M x K] * B[K x N] + beta * C     (row-major, FP32)
// Each step fixes the main bottleneck of the step before it.
//
//   v0 naive       one thread / output, warps read A with stride K   -> uncoalesced
//   v1 coalesced   swap thread->output mapping                       -> coalesced, but every
//                  operand is re-read from L2/DRAM K times
//   v2 smem tiled  stage 32x32 tiles in shared memory                -> each global load reused 32x
//   v3 1D regblock each thread computes TM outputs down a column     -> one smem load of B feeds TM FMAs
//   v4 2D regblock each thread computes a TM x TN micro-tile         -> TM+TN smem loads feed TM*TN FMAs
//   v5 vectorized  float4 global/smem loads, A tile stored transposed -> 4x fewer load instructions
//
// All kernels handle arbitrary M, N, K by guarding loads (zero-fill) and stores.

#include "joules/gemm.hpp"

#include "joules/check.hpp"
#include "joules/gemm_tune.hpp"
#include "gemm_v5.cuh"

namespace joules {
namespace {

__device__ __forceinline__ void store_c(float* C, size_t idx, float acc, float alpha, float beta) {
  // BLAS semantics: beta == 0 means C is write-only (NaNs in C must not propagate).
  C[idx] = (beta == 0.f) ? alpha * acc : alpha * acc + beta * C[idx];
}

unsigned div_up(int a, int b) { return static_cast<unsigned>((a + b - 1) / b); }

// ------------------------------------------------------------------------ v0

// threadIdx.x -> ROW. Adjacent threads in a warp handle adjacent rows, so each
// A load in the k loop is strided by K floats (uncoalesced), and C stores are
// strided by N.
__global__ void gemm_v0_naive(int M, int N, int K, float alpha, const float* __restrict__ A,
                              const float* __restrict__ B, float beta, float* __restrict__ C) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k)
    acc += A[static_cast<size_t>(row) * K + k] * B[static_cast<size_t>(k) * N + col];
  store_c(C, static_cast<size_t>(row) * N + col, acc, alpha, beta);
}

// ------------------------------------------------------------------------ v1

// Same math, threadIdx.x -> COLUMN. A warp now shares one row of A (a
// broadcast) and reads 32 consecutive floats of B and writes 32 consecutive
// floats of C: full 128-byte transactions.
__global__ void gemm_v1_coalesced(int M, int N, int K, float alpha, const float* __restrict__ A,
                                  const float* __restrict__ B, float beta, float* __restrict__ C) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;
  float acc = 0.f;
  for (int k = 0; k < K; ++k)
    acc += A[static_cast<size_t>(row) * K + k] * B[static_cast<size_t>(k) * N + col];
  store_c(C, static_cast<size_t>(row) * N + col, acc, alpha, beta);
}

// ------------------------------------------------------------------------ v2

// A block of T x T threads computes a T x T tile of C. It walks along K in
// steps of T: all threads cooperatively copy one T x T tile of A and one of B
// into shared memory, synchronize, then each thread does T FMAs reading only
// shared memory. Every float fetched from global memory is now used T times
// instead of once, cutting global traffic by ~T.
//
// Bank behaviour in the inner loop (T = 32, one warp = one value of ty):
//   As[ty][k]  - all 32 threads read the same address -> broadcast, no conflict
//   Bs[k][tx]  - 32 consecutive floats -> 32 different banks, no conflict
template <int T>
__global__ void __launch_bounds__(T* T)
    gemm_v2_smem(int M, int N, int K, float alpha, const float* __restrict__ A,
                 const float* __restrict__ B, float beta, float* __restrict__ C) {
  __shared__ float As[T][T];
  __shared__ float Bs[T][T];
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int row = blockIdx.y * T + ty;
  const int col = blockIdx.x * T + tx;

  float acc = 0.f;
  for (int k0 = 0; k0 < K; k0 += T) {
    As[ty][tx] = (row < M && k0 + tx < K) ? A[static_cast<size_t>(row) * K + k0 + tx] : 0.f;
    Bs[ty][tx] = (k0 + ty < K && col < N) ? B[static_cast<size_t>(k0 + ty) * N + col] : 0.f;
    __syncthreads();  // tile fully loaded before anyone reads it
#pragma unroll
    for (int k = 0; k < T; ++k) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();  // everyone done reading before the next tile overwrites it
  }
  if (row < M && col < N) store_c(C, static_cast<size_t>(row) * N + col, acc, alpha, beta);
}

// ------------------------------------------------------------------------ v3

// v2 does 2 shared-memory loads per FMA, so it's limited by shared-memory
// bandwidth, not arithmetic. Fix: give each thread TM outputs stacked in a
// column. Per k step a thread loads B once into a register and reuses it for
// TM FMAs, so the ratio goes from 2 loads/FMA to (1 + TM)/TM.
//
// Block computes a BM x BN tile with BM*BN/TM threads.
// Thread t owns column (t % BN) and rows (t / BN)*TM ... +TM-1.
template <int BM, int BN, int BK, int TM>
__global__ void __launch_bounds__(BM* BN / TM)
    gemm_v3_1d(int M, int N, int K, float alpha, const float* __restrict__ A,
               const float* __restrict__ B, float beta, float* __restrict__ C) {
  constexpr int NT = BM * BN / TM;
  __shared__ float As[BM][BK];
  __shared__ float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int tc = tid % BN;         // column within tile
  const int tr = (tid / BN) * TM;  // first row within tile
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

  float acc[TM] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = tid; i < BM * BK; i += NT) {
      const int r = i / BK, c = i % BK;
      As[r][c] = (bm + r < M && k0 + c < K) ? A[static_cast<size_t>(bm + r) * K + k0 + c] : 0.f;
    }
    for (int i = tid; i < BK * BN; i += NT) {
      const int r = i / BN, c = i % BN;
      Bs[r][c] = (k0 + r < K && bn + c < N) ? B[static_cast<size_t>(k0 + r) * N + bn + c] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) {
      const float b = Bs[k][tc];  // one smem load...
#pragma unroll
      for (int i = 0; i < TM; ++i) acc[i] += As[tr + i][k] * b;  // ...reused TM times
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = bm + tr + i, col = bn + tc;
    if (row < M && col < N) store_c(C, static_cast<size_t>(row) * N + col, acc[i], alpha, beta);
  }
}

// ------------------------------------------------------------------------ v4

// Each thread computes a TM x TN micro-tile (an outer product per k step):
// load TM values of A and TN values of B into registers, then do TM*TN FMAs.
// With TM = TN = 8: 16 smem loads feed 64 FMAs (0.25 loads/FMA vs v3's 1.125).
// The 64 accumulators live in registers, which is why register pressure and
// occupancy become the tuning trade-off from here on.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void __launch_bounds__((BM / TM) * (BN / TN))
    gemm_v4_2d(int M, int N, int K, float alpha, const float* __restrict__ A,
               const float* __restrict__ B, float beta, float* __restrict__ C) {
  constexpr int NT = (BM / TM) * (BN / TN);
  __shared__ float As[BM][BK];
  __shared__ float Bs[BK][BN];

  const int tid = threadIdx.x;
  const int tr = (tid / (BN / TN)) * TM;  // micro-tile origin within the block tile
  const int tc = (tid % (BN / TN)) * TN;
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

  float acc[TM][TN] = {};
  float ra[TM], rb[TN];

  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = tid; i < BM * BK; i += NT) {
      const int r = i / BK, c = i % BK;
      As[r][c] = (bm + r < M && k0 + c < K) ? A[static_cast<size_t>(bm + r) * K + k0 + c] : 0.f;
    }
    for (int i = tid; i < BK * BN; i += NT) {
      const int r = i / BN, c = i % BN;
      Bs[r][c] = (k0 + r < K && bn + c < N) ? B[static_cast<size_t>(k0 + r) * N + bn + c] : 0.f;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; ++k) {
#pragma unroll
      for (int i = 0; i < TM; ++i) ra[i] = As[tr + i][k];
#pragma unroll
      for (int j = 0; j < TN; ++j) rb[j] = Bs[k][tc + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += ra[i] * rb[j];
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int row = bm + tr + i, col = bn + tc + j;
      if (row < M && col < N) store_c(C, static_cast<size_t>(row) * N + col, acc[i][j], alpha, beta);
    }
}

// ------------------------------------------------------------------------ v5
// (kernel template lives in gemm_v5.cuh so the M3 tuning space can share it)
using kern::gemm_v5_vec;


// ------------------------------------------------------------------- launchers

void launch_v0(const GemmArgs& a, cudaStream_t s) {
  dim3 block(32, 32), grid(div_up(a.M, 32), div_up(a.N, 32));
  gemm_v0_naive<<<grid, block, 0, s>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  CUDA_CHECK(cudaGetLastError());
}

void launch_v1(const GemmArgs& a, cudaStream_t s) {
  dim3 block(32, 32), grid(div_up(a.N, 32), div_up(a.M, 32));
  gemm_v1_coalesced<<<grid, block, 0, s>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  CUDA_CHECK(cudaGetLastError());
}

template <int T>
void launch_v2(const GemmArgs& a, cudaStream_t s) {
  dim3 block(T, T), grid(div_up(a.N, T), div_up(a.M, T));
  gemm_v2_smem<T><<<grid, block, 0, s>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int BK, int TM>
void launch_v3(const GemmArgs& a, cudaStream_t s) {
  dim3 block(BM * BN / TM), grid(div_up(a.N, BN), div_up(a.M, BM));
  gemm_v3_1d<BM, BN, BK, TM><<<grid, block, 0, s>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int BK, int TM, int TN>
void launch_v4(const GemmArgs& a, cudaStream_t s) {
  dim3 block((BM / TM) * (BN / TN)), grid(div_up(a.N, BN), div_up(a.M, BM));
  gemm_v4_2d<BM, BN, BK, TM, TN><<<grid, block, 0, s>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int BK, int TM, int TN>
void launch_v5(const GemmArgs& a, cudaStream_t s) {
  dim3 block((BM / TM) * (BN / TN)), grid(div_up(a.N, BN), div_up(a.M, BM));
  gemm_v5_vec<BM, BN, BK, TM, TN><<<grid, block, 0, s>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  CUDA_CHECK(cudaGetLastError());
}

bool aligned4(const GemmArgs& a) { return a.K % 4 == 0 && a.N % 4 == 0; }

}  // namespace

void gemm_cublas(cublasHandle_t h, const GemmArgs& a, cudaStream_t s) {
  // cuBLAS is column-major. Row-major C = A*B is column-major C^T = B^T * A^T,
  // and a row-major matrix reinterpreted as column-major *is* its transpose,
  // so pass B then A with no transpose flags and swapped M/N.
  CUBLAS_CHECK(cublasSetStream(h, s));
  CUBLAS_CHECK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, a.N, a.M, a.K, &a.alpha, a.B, a.N, a.A,
                           a.K, &a.beta, a.C, a.N));
}

std::vector<GemmImpl> gemm_registry(cublasHandle_t h) {
  CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));  // pure FP32, no TF32
  // Default configs per variant. M3 registers the full parameter sweep.
  return {
      {"gemm_v0", launch_v0, {}},
      {"gemm_v1", launch_v1, {}},
      {"gemm_v2", launch_v2<32>, {}},
      {"gemm_v3", launch_v3<64, 64, 8, 8>, {}},
      {"gemm_v4", launch_v4<128, 128, 8, 8, 8>, {}},
      {"gemm_v5", launch_v5<128, 128, 8, 8, 8>, aligned4},
      gemm_v5b_default(),
      {"cublas", [h](const GemmArgs& a, cudaStream_t s) { gemm_cublas(h, a, s); }, {}},
  };
}

const GemmImpl* find_gemm(const std::vector<GemmImpl>& reg, const std::string& name) {
  for (const auto& g : reg)
    if (g.name == name) return &g;
  return nullptr;
}

}  // namespace joules
