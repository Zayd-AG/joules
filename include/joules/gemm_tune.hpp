#pragma once
// Tunable GEMM search space (SPEC 3.4, M3).
//
// Every point in the space is a separate template instantiation, compiled at
// build time. A compile-time constraint filter (thread count, loads per
// thread, shared memory) drops invalid points before they are instantiated,
// so the registry only contains kernels that can launch.

#include <string>
#include <vector>

#include "joules/gemm.hpp"

namespace joules {

struct TuneParams {
  std::string variant;  // "gemm_v5" or "gemm_v5b"
  int BM = 0, BN = 0, BK = 0, TM = 0, TN = 0;
  int group = 1;  // block-swizzle group height (v5b only; 1 = plain row-major raster)
  int threads = 0;
};

// Static facts about the compiled kernel, used as features by the M3b cost model.
struct KernelInfo {
  int regs_per_thread = 0;
  int smem_bytes = 0;       // static + dynamic shared memory per block
  int local_bytes = 0;      // per-thread local memory (> 0 usually means register spills)
  int blocks_per_sm = 0;    // from the occupancy calculator
  double occupancy = 0;     // active warps / max warps per SM (theoretical)
};

struct TunableGemm {
  GemmImpl impl;            // impl.name encodes the params, e.g. gemm_v5b_128x128x8_8x8_g8
  TuneParams params;
  KernelInfo (*info)();     // queries cudaFuncGetAttributes / occupancy for this instantiation
};

std::vector<TunableGemm> gemm_tune_space_v5();
std::vector<TunableGemm> gemm_tune_space_v5b();

// Hand-picked default v5b config, registered as "gemm_v5b" in gemm_registry().
GemmImpl gemm_v5b_default();

}  // namespace joules
