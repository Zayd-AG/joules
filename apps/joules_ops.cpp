// joules_ops: time + energy for the non-GEMM workloads (M5), same protocol as joules_bench.
// Human summary -> stderr, one JSON line per kernel -> stdout.
//
//   joules_ops --op peak
//   joules_ops --op reduce  [--elems 67108864] [--variant r4]
//   joules_ops --op softmax [--rows 4096 --cols 1024] [--variant s3]
//   joules_ops --op hgemm   [--m 4096 --n 4096 --k 4096] [--variant v6]
//   joules_ops --op attn    [--bh 32 --s 2048 --d 128] [--causal 0|1]
//   joules_ops --op layer   [--s 2048] [--variant ours|cublas_flash|cublas_unfused] [--breakdown 0|1]
//                           one Llama-7B decoder layer over T=--s tokens; "op:" jobs are its parts
// Without --rows/--cols, softmax runs both SPEC shapes (4096x1024, 8192x4096).
// Without --s, attn runs S = 1024, 2048, 4096 (Llama-7B heads: BH=32, D=128, causal).

#include <cstdio>
#include <memory>
#include <cstdlib>
#include <string>
#include <vector>

#include "joules/attention.hpp"
#include "joules/bench.hpp"
#include "joules/check.hpp"
#include "joules/hgemm.hpp"
#include "joules/layer.hpp"
#include "joules/ops.hpp"
#include "joules/peak.hpp"
#include "joules/util.hpp"

using namespace joules;

namespace {

struct Options {
  std::string op = "peak", variant, mode = "unlabeled";
  size_t elems = size_t(1) << 26;
  int rows = 0, cols = 0;
  int gm = 4096, gn = 4096, gk = 4096;
  int bh = 32, s = 0, d = 128, causal = 1, breakdown = 1;
  BenchConfig cfg;
  double idle_s = 3.0;
};

[[noreturn]] void usage(const char* a0) {
  std::fprintf(stderr,
               "usage: %s --op peak|reduce|softmax|hgemm|attn [--variant SUBSTR] [--elems N] [--rows R --cols C]\n"
               "          [--m M --n N --k K] [--bh BH --s S --d D --causal 0|1]\n"
               "          [--mode LABEL] [--trials T] [--min-trial-s S] [--warmup-s S] [--idle-s S]\n",
               a0);
  std::exit(2);
}

Options parse(int argc, char** argv) {
  Options o;
  o.cfg.warmup_s = 1.0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) usage(argv[0]);
      return argv[++i];
    };
    if (a == "--op") o.op = next();
    else if (a == "--variant") o.variant = next();
    else if (a == "--mode") o.mode = next();
    else if (a == "--elems") o.elems = std::strtoull(next(), nullptr, 10);
    else if (a == "--rows") o.rows = std::atoi(next());
    else if (a == "--cols") o.cols = std::atoi(next());
    else if (a == "--m") o.gm = std::atoi(next());
    else if (a == "--n") o.gn = std::atoi(next());
    else if (a == "--k") o.gk = std::atoi(next());
    else if (a == "--bh") o.bh = std::atoi(next());
    else if (a == "--s") o.s = std::atoi(next());
    else if (a == "--d") o.d = std::atoi(next());
    else if (a == "--causal") o.causal = std::atoi(next());
    else if (a == "--breakdown") o.breakdown = std::atoi(next());
    else if (a == "--trials") o.cfg.trials = std::atoi(next());
    else if (a == "--min-trial-s") o.cfg.min_trial_s = std::atof(next());
    else if (a == "--warmup-s") o.cfg.warmup_s = std::atof(next());
    else if (a == "--idle-s") o.idle_s = std::atof(next());
    else usage(argv[0]);
  }
  return o;
}

struct Job {
  std::string name, shape;
  double flops, bytes;  // per launch; bytes = minimum DRAM traffic
  std::function<void(cudaStream_t)> launch;
};

}  // namespace

int main(int argc, char** argv) {
  const Options opt = parse(argc, argv);
  CUDA_CHECK(cudaSetDevice(0));
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  std::vector<DeviceBuffer<float>> bufs;  // keep allocations alive
  auto buf = [&](size_t n) -> float* {
    bufs.emplace_back(n);
    return bufs.back().get();
  };
  std::vector<Job> jobs;
  auto keep = [&](const std::string& name) { return opt.variant.empty() || name.find(opt.variant) != std::string::npos; };

  if (opt.op == "peak") {
    const size_t n = size_t(1) << 27;  // 512 MiB per buffer: far beyond the 48 MiB L2
    float* x = buf(n);
    float* y = buf(n);
    CUDA_CHECK(cudaMemset(x, 0, n * sizeof(float)));
    float* scratch = buf(1024);
    for (const PeakKernel& p : {peak_copy(x, y, n), peak_fp32(scratch), peak_fp16_tc(scratch)})
      if (keep(p.name)) jobs.push_back({p.name, p.name == "peak_copy" ? "n=134217728" : "-", p.flops, p.bytes, p.launch});
    // read bandwidth = the best single-pass reduction
    float* out = buf(1);
    for (const auto& r : reduce_registry())
      if (r.name == "reduce_r4_b256_e8" && keep("peak_read"))
        jobs.push_back({"peak_read", "n=134217728", double(n), double(n) * 4,
                        [=](cudaStream_t s) { r.run(x, n, out, nullptr, s); }});
  } else if (opt.op == "reduce") {
    const size_t n = opt.elems;
    float* x = buf(n);
    bufs.back().upload(random_floats(n, 7));
    float* out = buf(1);
    float* scratch = buf(reduce_scratch_floats(n));
    for (const auto& r : reduce_registry())
      if (keep(r.name))
        jobs.push_back({r.name, "n=" + std::to_string(n), double(n), double(n) * 4,
                        [=](cudaStream_t s) { r.run(x, n, out, scratch, s); }});
  } else if (opt.op == "softmax") {
    std::vector<std::pair<int, int>> shapes;
    if (opt.rows > 0 && opt.cols > 0) shapes = {{opt.rows, opt.cols}};
    else shapes = {{4096, 1024}, {8192, 4096}};
    for (auto [rows, cols] : shapes) {
      const size_t n = size_t(rows) * cols;
      float* x = buf(n);
      bufs.back().upload(random_floats(n, 9, -8.f, 8.f));
      float* y = buf(n);
      float* scratch = buf(2 * size_t(rows));
      for (const auto& sm : softmax_registry())
        if (keep(sm.name) && sm.can_run(rows, cols))
          // ~5 flops/element (sub, exp, add, mul, max); bytes = 1 read + 1 write
          jobs.push_back({sm.name, std::to_string(rows) + "x" + std::to_string(cols), 5.0 * n, 2.0 * n * 4,
                          [=](cudaStream_t s) { sm.run(x, y, rows, cols, scratch, s); }});
    }
  } else if (opt.op == "hgemm") {
    const size_t na = size_t(opt.gm) * opt.gk, nb = size_t(opt.gk) * opt.gn;
    float* tmp = buf(std::max(na, nb));
    std::vector<DeviceBuffer<half>> hb;
    hb.emplace_back(na);
    hb.emplace_back(nb);
    bufs.back().upload(random_floats(na, 3));
    to_half(tmp, hb[0].get(), na, nullptr);
    bufs.back().upload(random_floats(nb, 4));
    to_half(tmp, hb[1].get(), nb, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    float* c = buf(size_t(opt.gm) * opt.gn);
    static cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    static std::vector<DeviceBuffer<half>> keep_h;
    for (auto& x : hb) keep_h.push_back(std::move(x));
    const HgemmArgs args{opt.gm, opt.gn, opt.gk, keep_h[keep_h.size() - 2].get(), keep_h.back().get(), c};
    const std::string shape = std::to_string(opt.gm) + "x" + std::to_string(opt.gn) + "x" + std::to_string(opt.gk);
    for (const auto& impl : hgemm_registry(h))
      if (keep(impl.name) && impl.can_run(args))
        // bytes = compulsory traffic: read A and B once (FP16), write C once (FP32)
        jobs.push_back({impl.name, shape, args.flops(), 2.0 * (na + nb) + 4.0 * opt.gm * opt.gn,
                        [impl, args](cudaStream_t s) { impl.launch(args, s); }});
  } else if (opt.op == "attn") {
    static cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    static std::vector<DeviceBuffer<half>> hbufs;
    static std::vector<DeviceBuffer<char>> wbufs;
    const std::vector<int> seqs = opt.s > 0 ? std::vector<int>{opt.s} : std::vector<int>{1024, 2048, 4096};
    for (int S : seqs) {
      const size_t n = size_t(opt.bh) * S * opt.d;
      float* tmp = buf(n);
      half* qkv[4];
      for (int t = 0; t < 4; ++t) {
        hbufs.emplace_back(n);
        qkv[t] = hbufs.back().get();
        bufs.back().upload(random_floats(n, 20 + t, -2.f, 2.f));
        to_half(tmp, qkv[t], n, nullptr);
      }
      AttnArgs args{opt.bh, S, opt.d, opt.causal != 0, qkv[0], qkv[1], qkv[2], qkv[3], nullptr};
      const std::string shape = "bh" + std::to_string(opt.bh) + "_s" + std::to_string(S) + "_d" +
                                std::to_string(opt.d) + (args.causal ? "_causal" : "");
      for (const auto& impl : attn_registry(h)) {
        if (!keep(impl.name) || !impl.can_run(args) || impl.name == "attn_naive") continue;  // naive: test only
        AttnArgs a = args;
        if (impl.name != "attn_flash") {
          wbufs.emplace_back(attn_workspace_bytes(a));
          a.workspace = wbufs.back().get();
        }
        // bytes = compulsory traffic: Q, K, V read once, O written once
        jobs.push_back({impl.name, shape, a.flops(), 4.0 * n * 2, [impl, a](cudaStream_t s) { impl.launch(a, s); }});
      }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
  } else if (opt.op == "layer") {
    static cublasHandle_t h;
    CUBLAS_CHECK(cublasCreate(&h));
    LayerShape ls;
    if (opt.s > 0) ls.T = opt.s;
    static std::unique_ptr<TransformerLayer> layer;
    layer = std::make_unique<TransformerLayer>(ls, h);
    const std::string shape = "llama7b_T" + std::to_string(ls.T);
    for (const std::string be : {"ours", "cublas_flash", "cublas_unfused"}) {
      if (!keep(be)) continue;
      auto ops = layer->ops(be);
      double fl = 0;
      for (const auto& op : ops) fl += op.flops;
      jobs.push_back({"layer_" + be, shape, fl, 0.0, [ops](cudaStream_t s) {
                        for (const auto& op : ops) op.launch(s);
                      }});
      if (opt.breakdown && be != "cublas_unfused")
        for (const auto& op : ops)
          jobs.push_back({"op:" + be + ":" + op.name, shape, op.flops, 0.0, op.launch});
    }
  } else {
    usage(argv[0]);
  }
  if (jobs.empty()) {
    std::fprintf(stderr, "no kernels match --variant '%s'\n", opt.variant.c_str());
    return 2;
  }

  Nvml nvml(0);
  const double idle_W = measure_idle_W(nvml, opt.idle_s);
  const unsigned bg = nvml.utilization_pct().value_or(0);
  std::fprintf(stderr, "[ops] %s: %zu kernels, idle %.1f W, background GPU use %u%%%s\n", opt.op.c_str(), jobs.size(),
               idle_W, bg, bg > 2 ? "  WARNING: another app is using the GPU" : "");
  std::fprintf(stderr, "  %-28s %-24s %10s %9s %9s %9s %7s %6s\n", "kernel", "shape", "time ms", "GB/s", "GFLOP/s", "J",
               "W", "CV%");

  for (const auto& j : jobs) {
    const BenchResult r = run_bench(nvml, j.launch, stream, opt.cfg);
    std::vector<double> t, e, w;
    for (const auto& tr : r.trials) {
      t.push_back(tr.s_per_launch());
      e.push_back(tr.j_per_launch());
      w.push_back(tr.avg_W);
    }
    const Summary st = summarize(t), se = summarize(e), sw = summarize(w);
    const double gbs = j.bytes / st.median * 1e-9, gfs = j.flops / st.median * 1e-9;
    std::string extra;
    if (opt.op == "layer") {  // energy and time per token for one layer
      const int T = opt.s > 0 ? opt.s : LayerShape{}.T;
      char b[160];
      std::snprintf(b, sizeof b, ",\"tokens\":%d,\"mJ_per_token\":%.6f,\"us_per_token\":%.6f", T,
                    se.median / T * 1e3, st.median / T * 1e6);
      extra = b;
    }
    std::fprintf(stderr, "  %-28s %-24s %10.4f %9.1f %9.1f %9.5f %7.1f %6.2f%s\n", j.name.c_str(), j.shape.c_str(),
                 st.median * 1e3, gbs, gfs, se.median, sw.median, st.cv() * 100,
                 r.after.thermally_throttled() ? " THROTTLED" : "");
    std::printf(
        "{\"op\":\"%s\",\"kernel\":\"%s\",\"shape\":\"%s\",\"mode\":\"%s\",\"time_s\":%.6e,\"time_cv\":%.4f,"
        "\"energy_J\":%.6e,\"energy_cv\":%.4f,\"avg_W\":%.2f,\"idle_W\":%.2f,\"bg_util_pct\":%u,\"flops\":%.6e,"
        "\"bytes\":%.6e,\"gbps\":%.2f,\"gflops\":%.2f,\"sm_mhz\":%u,\"mem_mhz\":%u,\"temp_c\":%u,\"throttled\":%s,"
        "\"power_capped\":%s%s}\n",
        opt.op.c_str(), j.name.c_str(), j.shape.c_str(), opt.mode.c_str(), st.median, st.cv(), se.median, se.cv(),
        sw.median, idle_W, bg, j.flops, j.bytes, gbs, gfs, r.after.sm_mhz.value_or(0), r.after.mem_mhz.value_or(0),
        r.after.temp_c.value_or(0), r.after.thermally_throttled() ? "true" : "false",
        r.after.power_capped() ? "true" : "false", extra.c_str());
    std::fflush(stdout);
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
  return 0;
}
