// Correctness of every GEMM variant against cuBLAS, including:
//  - sizes that aren't multiples of the tile (exercises bounds checks)
//  - beta == 0 with C pre-filled with NaN (BLAS: C must not be read)
//  - general alpha/beta with C pre-filled with data

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "joules/check.hpp"
#include "joules/gemm.hpp"
#include "joules/gemm_tune.hpp"
#include "joules/util.hpp"

using namespace joules;

struct Case {
  int M, N, K;
  float alpha, beta;
};

int main(int argc, char** argv) {
  CUDA_CHECK(cudaSetDevice(0));
  cublasHandle_t h;
  CUBLAS_CHECK(cublasCreate(&h));
  // The ladder + every point of the M3 tuning spaces (--quick: ladder only).
  std::vector<GemmImpl> reg = gemm_registry(h);
  const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
  if (!quick) {
    for (auto& t : gemm_tune_space_v5()) reg.push_back(t.impl);
    for (auto& t : gemm_tune_space_v5b()) reg.push_back(t.impl);
  }

  const Case cases[] = {
      {64, 64, 64, 1.f, 0.f},     {1, 1, 1, 1.f, 0.f},        {1000, 777, 513, 1.f, 0.f},
      {33, 65, 17, 1.f, 0.f},     {512, 256, 1024, 0.5f, 2.f}, {1024, 1024, 1024, 1.f, 0.f},
      {2048, 2048, 2048, 1.f, 0.f},
      // float4-aligned but not a multiple of any tile size: exercises v5's edge guards.
      {1000, 776, 516, 1.f, 0.f}, {1000, 776, 516, 0.5f, 2.f}, {4, 4, 4, 1.f, 0.f},
  };
  int skipped = 0;
  const double tol = 1e-3;
  int failures = 0;

  for (const auto& c : cases) {
    const size_t sa = size_t(c.M) * c.K, sb = size_t(c.K) * c.N, sc = size_t(c.M) * c.N;
    DeviceBuffer<float> A(sa), B(sb), C(sc), R(sc);
    A.upload(random_floats(sa, 11));
    B.upload(random_floats(sb, 22));
    const auto c_init = random_floats(sc, 33);

    auto reset_c = [&](DeviceBuffer<float>& buf) {
      if (c.beta == 0.f)
        CUDA_CHECK(cudaMemset(buf.get(), 0xFF, sc * sizeof(float)));  // all-NaN
      else
        buf.upload(c_init);
    };

    reset_c(R);
    gemm_cublas(h, {c.M, c.N, c.K, c.alpha, c.beta, A.get(), B.get(), R.get()}, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto ref = R.download();

    for (const auto& impl : reg) {
      if (impl.name == "cublas") continue;
      const GemmArgs args{c.M, c.N, c.K, c.alpha, c.beta, A.get(), B.get(), C.get()};
      if (!impl.can_run(args)) {
        ++skipped;
        std::printf("%-6s %-30s M=%-5d N=%-5d K=%-5d (shape unsupported)\n", "SKIP", impl.name.c_str(), c.M, c.N, c.K);
        continue;
      }
      reset_c(C);
      impl.launch(args, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto out = C.download();

      double worst = 0;
      for (size_t i = 0; i < sc; ++i) {
        const double e = std::fabs(double(out[i]) - ref[i]) / (1.0 + std::fabs(double(ref[i])));
        if (!(e <= worst)) worst = e;  // NaN-propagating max
      }
      const bool ok = worst < tol;
      failures += !ok;
      std::printf("%-6s %-30s M=%-5d N=%-5d K=%-5d a=%.1f b=%.1f  max_rel_err=%.2e\n", ok ? "PASS" : "FAIL",
                  impl.name.c_str(), c.M, c.N, c.K, c.alpha, c.beta, worst);
    }
  }

  CUBLAS_CHECK(cublasDestroy(h));
  std::printf("\n%s (%d failure%s, %d skipped for unsupported shape)\n", failures ? "FAILED" : "ALL PASSED",
              failures, failures == 1 ? "" : "s", skipped);
  return failures ? 1 : 0;
}
