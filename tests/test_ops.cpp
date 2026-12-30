// Correctness of the reduction and softmax variants against CPU double-precision references.
//  - reduction: sizes that aren't multiples of the block size or of 4 (float4 tail)
//  - softmax: odd shapes, and large inputs (|x| up to 800) that overflow exp() unless
//    the row max is subtracted first

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "joules/attention.hpp"
#include "joules/check.hpp"
#include "joules/hgemm.hpp"
#include "joules/ops.hpp"
#include "joules/util.hpp"

using namespace joules;

int main() {
  CUDA_CHECK(cudaSetDevice(0));
  int failures = 0, passes = 0, skipped = 0;

  // ---- reduction
  for (size_t n : {size_t(1), size_t(1000), size_t(4097), (size_t(1) << 20) + 3, size_t(1) << 24}) {
    const auto h = random_floats(n, 7);
    double ref = 0, abs_sum = 0;
    for (float v : h) {
      ref += v;
      abs_sum += std::fabs(v);
    }
    DeviceBuffer<float> x(n), out(1), scratch(reduce_scratch_floats(n));
    x.upload(h);
    for (const auto& r : reduce_registry()) {
      CUDA_CHECK(cudaMemset(out.get(), 0xFF, sizeof(float)));  // NaN: the kernel must overwrite it
      r.run(x.get(), n, out.get(), scratch.get(), nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      const double got = out.download()[0];
      const double err = std::fabs(got - ref) / std::max(1.0, abs_sum);  // error relative to the magnitude summed
      const bool ok = err < 1e-5;
      ok ? ++passes : ++failures;
      if (!ok || n == (size_t(1) << 24))
        std::printf("%-6s %-22s n=%-9zu got=%.6f ref=%.6f rel_err=%.2e\n", ok ? "PASS" : "FAIL", r.name.c_str(), n,
                    got, ref, err);
    }
  }

  // ---- softmax
  struct Shape {
    int rows, cols;
    float scale;
  };
  for (const Shape sh : {Shape{4096, 1024, 8.f}, Shape{64, 4096, 8.f}, Shape{33, 1000, 8.f}, Shape{7, 128, 8.f},
                         Shape{5, 1, 8.f}, Shape{256, 2048, 800.f}}) {
    const size_t n = size_t(sh.rows) * sh.cols;
    auto h = random_floats(n, 9, -sh.scale, sh.scale);
    std::vector<double> ref(n);
    for (int r = 0; r < sh.rows; ++r) {
      double m = -1e300, d = 0;
      for (int c = 0; c < sh.cols; ++c) m = std::max(m, double(h[size_t(r) * sh.cols + c]));
      for (int c = 0; c < sh.cols; ++c) d += std::exp(h[size_t(r) * sh.cols + c] - m);
      for (int c = 0; c < sh.cols; ++c) ref[size_t(r) * sh.cols + c] = std::exp(h[size_t(r) * sh.cols + c] - m) / d;
    }
    DeviceBuffer<float> x(n), y(n), scratch(2 * size_t(sh.rows));
    x.upload(h);
    for (const auto& s : softmax_registry()) {
      if (!s.can_run(sh.rows, sh.cols)) {
        ++skipped;
        continue;
      }
      CUDA_CHECK(cudaMemset(y.get(), 0xFF, n * sizeof(float)));
      s.run(x.get(), y.get(), sh.rows, sh.cols, scratch.get(), nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto out = y.download();
      double worst = 0;
      for (size_t i = 0; i < n; ++i) {
        const double e = std::fabs(out[i] - ref[i]) / (1e-6 + 2e-4 * ref[i]);  // <= 1 passes
        if (!(e <= worst)) worst = e;
      }
      const bool ok = worst <= 1.0;
      ok ? ++passes : ++failures;
      if (!ok || (sh.rows == 4096))
        std::printf("%-6s %-22s %dx%d (|x|<=%g) worst=%.3f of tolerance\n", ok ? "PASS" : "FAIL", s.name.c_str(),
                    sh.rows, sh.cols, sh.scale, worst);
    }
  }

  // ---- tensor-core GEMM: small shapes vs a CPU double reference (on the FP16-rounded
  // inputs), large ones vs cuBLAS GemmEx (also FP16 in / FP32 accumulate)
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  const auto hreg = hgemm_registry(handle);
  struct GShape {
    int M, N, K;
    bool cpu;
  };
  for (const GShape g : {GShape{256, 256, 256, true}, GShape{128, 512, 96, true}, GShape{512, 256, 1024, true},
                         GShape{4096, 4096, 4096, false}, GShape{2048, 11008, 4096, false}}) {
    const size_t na = size_t(g.M) * g.K, nb = size_t(g.K) * g.N, nc = size_t(g.M) * g.N;
    const auto ha = random_floats(na, 3), hb = random_floats(nb, 4);
    DeviceBuffer<float> fa(na), fb(nb), c(nc), ref(nc);
    DeviceBuffer<half> a(na), b(nb);
    fa.upload(ha);
    fb.upload(hb);
    to_half(fa.get(), a.get(), na, nullptr);
    to_half(fb.get(), b.get(), nb, nullptr);
    std::vector<double> want(nc), mag(nc);  // mag = sum |a||b|: the scale rounding error is relative to
    if (g.cpu) {
      std::vector<float> ra(na), rb(nb);  // FP16-rounded copies of the inputs
      for (size_t i = 0; i < na; ++i) ra[i] = __half2float(__float2half(ha[i]));
      for (size_t i = 0; i < nb; ++i) rb[i] = __half2float(__float2half(hb[i]));
      for (int i = 0; i < g.M; ++i)
        for (int k = 0; k < g.K; ++k) {
          const double av = ra[size_t(i) * g.K + k];
          for (int j = 0; j < g.N; ++j) {
            want[size_t(i) * g.N + j] += av * rb[size_t(k) * g.N + j];
            mag[size_t(i) * g.N + j] += std::fabs(av * rb[size_t(k) * g.N + j]);
          }
        }
    } else {
      hreg.back().launch({g.M, g.N, g.K, a.get(), b.get(), ref.get()}, nullptr);  // cublas_hgemm
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto r = ref.download();
      for (size_t i = 0; i < nc; ++i) want[i] = r[i];
      // fresh |A||B| on the GPU would be overkill: bound it by K * max|a| * max|b| = K (inputs in [-1,1])
      std::fill(mag.begin(), mag.end(), double(g.K));
    }
    for (const auto& impl : hreg) {
      const HgemmArgs args{g.M, g.N, g.K, a.get(), b.get(), c.get()};
      if (!impl.can_run(args) || (!g.cpu && impl.name == "cublas_hgemm")) {
        ++skipped;
        continue;
      }
      CUDA_CHECK(cudaMemset(c.get(), 0xFF, nc * sizeof(float)));
      impl.launch(args, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      const auto out = c.download();
      double worst = 0;
      for (size_t i = 0; i < nc; ++i) {
        const double e = std::fabs(out[i] - want[i]) / (1e-6 + mag[i]);
        if (!(e <= worst)) worst = e;
      }
      const bool ok = worst < 1e-5;  // FP32 accumulation: ~K*2^-24 relative to sum|a||b|
      ok ? ++passes : ++failures;
      std::printf("%-6s %-28s %dx%dx%d vs %s  err/sum|ab|=%.2e\n", ok ? "PASS" : "FAIL", impl.name.c_str(), g.M,
                  g.N, g.K, g.cpu ? "CPU" : "cuBLAS", worst);
    }
  }
  // ---- attention: small shapes vs a CPU double reference, larger ones vs attn_naive.
  // Output is FP16 (values are weighted averages of V in [-1, 1]); P is rounded to FP16
  // before PV in every variant, so allow ~2^-9 absolute.
  const auto areg = attn_registry(handle);
  struct AShape {
    int BH, S, D;
    bool causal, cpu;
  };
  for (const AShape sh : {AShape{2, 128, 64, false, true}, AShape{2, 128, 64, true, true},
                          AShape{2, 192, 128, false, true}, AShape{2, 192, 128, true, true},
                          AShape{8, 1024, 128, true, false}, AShape{4, 2048, 64, false, false}}) {
    const size_t n = size_t(sh.BH) * sh.S * sh.D;
    std::vector<std::vector<float>> hq;  // Q, K, V as FP16-rounded floats
    DeviceBuffer<half> dq(n), dk(n), dv(n), dout(n), dref(n);
    DeviceBuffer<float> tmp(n);
    half* dst[3] = {dq.get(), dk.get(), dv.get()};
    for (int t = 0; t < 3; ++t) {
      auto f = random_floats(n, 20 + t, t == 2 ? -1.f : -2.f, t == 2 ? 1.f : 2.f);
      for (auto& x : f) x = __half2float(__float2half(x));
      tmp.upload(f);
      to_half(tmp.get(), dst[t], n, nullptr);
      hq.push_back(std::move(f));
    }
    AttnArgs args{sh.BH, sh.S, sh.D, sh.causal, dq.get(), dk.get(), dv.get(), dout.get(), nullptr};
    DeviceBuffer<char> ws(attn_workspace_bytes(args));
    args.workspace = ws.get();
    std::vector<double> want(n);
    if (sh.cpu) {
      const double scale = 1.0 / std::sqrt(double(sh.D));
      std::vector<double> sc(sh.S);
      for (int b = 0; b < sh.BH; ++b)
        for (int i = 0; i < sh.S; ++i) {
          double m = -1e300;
          const int last = sh.causal ? i : sh.S - 1;
          for (int j = 0; j <= last; ++j) {
            double v = 0;
            for (int d = 0; d < sh.D; ++d)
              v += double(hq[0][(size_t(b) * sh.S + i) * sh.D + d]) * hq[1][(size_t(b) * sh.S + j) * sh.D + d];
            sc[j] = v * scale;
            m = std::max(m, sc[j]);
          }
          double den = 0;
          for (int j = 0; j <= last; ++j) den += (sc[j] = std::exp(sc[j] - m));
          for (int d = 0; d < sh.D; ++d) {
            double acc = 0;
            for (int j = 0; j <= last; ++j) acc += sc[j] / den * hq[2][(size_t(b) * sh.S + j) * sh.D + d];
            want[(size_t(b) * sh.S + i) * sh.D + d] = acc;
          }
        }
    } else {
      AttnArgs r = args;
      r.O = dref.get();
      areg.front().launch(r, nullptr);  // attn_naive
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<half> hr(n);
      CUDA_CHECK(cudaMemcpy(hr.data(), dref.get(), n * sizeof(half), cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < n; ++i) want[i] = __half2float(hr[i]);
    }
    for (const auto& impl : areg) {
      if (!impl.can_run(args) || (!sh.cpu && impl.name == "attn_naive")) {
        ++skipped;
        continue;
      }
      CUDA_CHECK(cudaMemset(dout.get(), 0xFF, n * sizeof(half)));
      impl.launch(args, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<half> ho(n);
      CUDA_CHECK(cudaMemcpy(ho.data(), dout.get(), n * sizeof(half), cudaMemcpyDeviceToHost));
      double worst = 0;
      for (size_t i = 0; i < n; ++i) {
        const double e = std::fabs(__half2float(ho[i]) - want[i]);
        if (!(e <= worst)) worst = e;
      }
      const bool ok = worst < 4e-3;
      ok ? ++passes : ++failures;
      std::printf("%-6s %-14s BH=%d S=%-5d D=%-3d %-9s vs %-6s max_abs_err=%.2e\n", ok ? "PASS" : "FAIL",
                  impl.name.c_str(), sh.BH, sh.S, sh.D, sh.causal ? "causal" : "full", sh.cpu ? "CPU" : "naive",
                  worst);
    }
  }
  CUBLAS_CHECK(cublasDestroy(handle));

  std::printf("\n%s (%d passed, %d failed, %d skipped for unsupported shape)\n", failures ? "FAILED" : "ALL PASSED",
              passes, failures, skipped);
  return failures ? 1 : 0;
}
