// v5b tuning space: BM, BN in {64,128,256}, BK in {8,16,32}, TM, TN in {4,8},
// block swizzle group 8, plus a few group-1 points for the swizzle ablation.
// V5bShape<>::valid() drops invalid points at compile time.

#include <cstdio>
#include <mutex>
#include <string>

#include "joules/check.hpp"
#include "joules/gemm_tune.hpp"
#include "gemm_v5.cuh"  // div_up_u
#include "gemm_v5b.cuh"

namespace joules {
namespace {

bool aligned4(const GemmArgs& a) { return a.K % 4 == 0 && a.N % 4 == 0; }

template <int BM, int BN, int BK, int TM, int TN, int G>
void launch(const GemmArgs& a, cudaStream_t s) {
  using S = kern::V5bShape<BM, BN, BK, TM, TN>;
  auto* fn = kern::gemm_v5b<BM, BN, BK, TM, TN, G>;
  // Dynamic shared memory above 48 KiB needs an explicit opt-in, once per kernel.
  static std::once_flag once;
  std::call_once(once, [&] {
    CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, S::SMEM_BYTES));
  });
  const unsigned blocks = kern::div_up_u(a.M, BM) * kern::div_up_u(a.N, BN);
  fn<<<blocks, S::NT, S::SMEM_BYTES, s>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int BK, int TM, int TN, int G>
KernelInfo info() {
  using S = kern::V5bShape<BM, BN, BK, TM, TN>;
  auto* fn = kern::gemm_v5b<BM, BN, BK, TM, TN, G>;
  CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, S::SMEM_BYTES));
  cudaFuncAttributes fa{};
  CUDA_CHECK(cudaFuncGetAttributes(&fa, fn));
  int blocks = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, S::NT, S::SMEM_BYTES));
  int dev = 0, max_threads = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
  KernelInfo k;
  k.regs_per_thread = fa.numRegs;
  k.smem_bytes = static_cast<int>(fa.sharedSizeBytes) + S::SMEM_BYTES;
  k.local_bytes = static_cast<int>(fa.localSizeBytes);
  k.blocks_per_sm = blocks;
  k.occupancy = double(blocks * S::NT) / max_threads;
  return k;
}

std::string name(int BM, int BN, int BK, int TM, int TN, int G) {
  char buf[96];
  std::snprintf(buf, sizeof buf, "gemm_v5b_%dx%dx%d_%dx%d_g%d", BM, BN, BK, TM, TN, G);
  return buf;
}

template <int BM, int BN, int BK, int TM, int TN, int G>
void add(std::vector<TunableGemm>& v) {
  using S = kern::V5bShape<BM, BN, BK, TM, TN>;
  if constexpr (S::valid()) {
    TunableGemm t;
    t.impl = {name(BM, BN, BK, TM, TN, G), launch<BM, BN, BK, TM, TN, G>, aligned4};
    t.params = {"gemm_v5b", BM, BN, BK, TM, TN, G, S::NT};
    t.info = info<BM, BN, BK, TM, TN, G>;
    v.push_back(std::move(t));
  }
}

template <int BM, int BN, int BK>
void add_t(std::vector<TunableGemm>& v) {
  add<BM, BN, BK, 4, 4, 8>(v);
  add<BM, BN, BK, 4, 8, 8>(v);
  add<BM, BN, BK, 8, 4, 8>(v);
  add<BM, BN, BK, 8, 8, 8>(v);
}
template <int BM, int BN>
void add_k(std::vector<TunableGemm>& v) {
  add_t<BM, BN, 8>(v);
  add_t<BM, BN, 16>(v);
  add_t<BM, BN, 32>(v);
}
template <int BM>
void add_n(std::vector<TunableGemm>& v) {
  add_k<BM, 64>(v);
  add_k<BM, 128>(v);
  add_k<BM, 256>(v);
}

}  // namespace

std::vector<TunableGemm> gemm_tune_space_v5b() {
  std::vector<TunableGemm> v;
  add_n<64>(v);
  add_n<128>(v);
  add_n<256>(v);
  // Swizzle ablation: the same tiles without the block swizzle.
  add<128, 128, 8, 8, 8, 1>(v);
  add<128, 128, 16, 8, 8, 1>(v);
  add<128, 256, 8, 8, 8, 1>(v);
  add<256, 128, 8, 8, 8, 1>(v);
  return v;
}

GemmImpl gemm_v5b_default() {
  static_assert(kern::V5bShape<128, 128, 8, 8, 8>::valid());
  return {"gemm_v5b", launch<128, 128, 8, 8, 8, 8>, aligned4};
}

}  // namespace joules
