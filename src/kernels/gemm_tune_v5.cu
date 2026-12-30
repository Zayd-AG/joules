// v5 tuning space: the M2 v5 kernel over BM, BN in {64,128,256}, BK in {8,16,32},
// TM, TN in {4,8}. Tuning v5 and v5b side by side separates "what the tile
// shape buys" from "what the v5b code changes buy".

#include <cstdio>
#include <string>

#include "joules/check.hpp"
#include "joules/gemm_tune.hpp"
#include "gemm_v5.cuh"

namespace joules {
namespace {

bool aligned4(const GemmArgs& a) { return a.K % 4 == 0 && a.N % 4 == 0; }

template <int BM, int BN, int BK, int TM, int TN>
struct V5Shape {
  static constexpr int NT = (BM / TM) * (BN / TN);
  static constexpr int SMEM_BYTES = BK * (BM + BN) * 4;  // static shared memory
  static constexpr bool valid() {
    return BM % TM == 0 && BN % TN == 0 && TM % 4 == 0 && TN % 4 == 0 && BK % 4 == 0 && BN % 4 == 0 &&
           NT >= 64 && NT <= 512 && SMEM_BYTES <= 48 * 1024 && (BM * BK / 4) >= NT / 4 &&
           TM * TN <= 64;
  }
};

template <int BM, int BN, int BK, int TM, int TN>
void launch(const GemmArgs& a, cudaStream_t s) {
  dim3 block(V5Shape<BM, BN, BK, TM, TN>::NT), grid(kern::div_up_u(a.N, BN), kern::div_up_u(a.M, BM));
  kern::gemm_v5_vec<BM, BN, BK, TM, TN><<<grid, block, 0, s>>>(a.M, a.N, a.K, a.alpha, a.A, a.B, a.beta, a.C);
  CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int BK, int TM, int TN>
KernelInfo info() {
  using S = V5Shape<BM, BN, BK, TM, TN>;
  auto* fn = kern::gemm_v5_vec<BM, BN, BK, TM, TN>;
  cudaFuncAttributes fa{};
  CUDA_CHECK(cudaFuncGetAttributes(&fa, fn));
  int blocks = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, S::NT, 0));
  int dev = 0, max_threads = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, dev));
  KernelInfo k;
  k.regs_per_thread = fa.numRegs;
  k.smem_bytes = static_cast<int>(fa.sharedSizeBytes);
  k.local_bytes = static_cast<int>(fa.localSizeBytes);
  k.blocks_per_sm = blocks;
  k.occupancy = double(blocks * S::NT) / max_threads;
  return k;
}

template <int BM, int BN, int BK, int TM, int TN>
void add(std::vector<TunableGemm>& v) {
  using S = V5Shape<BM, BN, BK, TM, TN>;
  if constexpr (S::valid()) {
    char buf[96];
    std::snprintf(buf, sizeof buf, "gemm_v5_%dx%dx%d_%dx%d", BM, BN, BK, TM, TN);
    TunableGemm t;
    t.impl = {buf, launch<BM, BN, BK, TM, TN>, aligned4};
    t.params = {"gemm_v5", BM, BN, BK, TM, TN, 1, S::NT};
    t.info = info<BM, BN, BK, TM, TN>;
    v.push_back(std::move(t));
  }
}

template <int BM, int BN, int BK>
void add_t(std::vector<TunableGemm>& v) {
  add<BM, BN, BK, 4, 4>(v);
  add<BM, BN, BK, 4, 8>(v);
  add<BM, BN, BK, 8, 4>(v);
  add<BM, BN, BK, 8, 8>(v);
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

std::vector<TunableGemm> gemm_tune_space_v5() {
  std::vector<TunableGemm> v;
  add_n<64>(v);
  add_n<128>(v);
  add_n<256>(v);
  return v;
}

}  // namespace joules
