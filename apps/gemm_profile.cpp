// Launch each GEMM variant exactly once (after one untimed warmup launch) so
// Nsight Compute can profile them without replaying thousands of benchmark
// launches. Each kernel runs inside an NVTX-free, named loop, so filter in ncu
// with --kernel-name regex:gemm_v or profile everything (cuBLAS included).
//
//   ncu --set full -o results/m2_profile ./build/gemm_profile --size 4096

#include <cstdio>
#include <cstdlib>
#include <string>

#include "joules/check.hpp"
#include "joules/gemm.hpp"
#include "joules/util.hpp"

using namespace joules;

int main(int argc, char** argv) {
  int size = 4096;
  std::string only;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--size" && i + 1 < argc) size = std::atoi(argv[++i]);
    else if (a == "--kernel" && i + 1 < argc) only = argv[++i];
    else { std::fprintf(stderr, "usage: %s [--size N] [--kernel NAME]\n", argv[0]); return 2; }
  }

  CUDA_CHECK(cudaSetDevice(0));
  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  const auto reg = gemm_registry(h);

  const size_t n2 = size_t(size) * size;
  DeviceBuffer<float> A(n2), B(n2), C(n2);
  A.upload(random_floats(n2, 1));
  B.upload(random_floats(n2, 2));
  const GemmArgs args{size, size, size, 1.f, 0.f, A.get(), B.get(), C.get()};

  for (const auto& g : reg) {
    if (!only.empty() && g.name != only) continue;
    if (!g.can_run(args)) continue;
    g.launch(args, nullptr);  // warmup (also profiled unless filtered with --launch-skip)
    g.launch(args, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::printf("ran %s\n", g.name.c_str());
  }
  CUBLAS_CHECK(cublasDestroy(h));
  return 0;
}
