// Benchmark one kernel at one problem size under the current power mode.
// Human-readable summary -> stderr, one JSON line -> stdout (append to a .jsonl).
//
//   joules_bench --kernel gemm_v1 --size 2048
//   joules_bench --kernel cublas --m 4096 --n 4096 --k 4096 --trials 7 --mode max >> results/m1.jsonl

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "joules/bench.hpp"
#include "joules/check.hpp"
#include "joules/gemm.hpp"
#include "joules/util.hpp"

using namespace joules;

namespace {

struct Options {
  std::string kernel = "gemm_v1";
  std::string mode = "unlabeled";  // power-mode label, recorded as metadata only
  int M = 2048, N = 2048, K = 2048;
  BenchConfig cfg;
  double idle_s = 3.0;
  bool check = true;
  bool list = false;
};

[[noreturn]] void usage(const char* argv0) {
  std::fprintf(stderr,
               "usage: %s [--kernel NAME] [--size S | --m M --n N --k K] [--trials T]\n"
               "          [--min-trial-s S] [--warmup-s S] [--interval-us U] [--idle-s S]\n"
               "          [--mode LABEL] [--no-check] [--use-energy-counter] [--list]\n",
               argv0);
  std::exit(2);
}

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) usage(argv[0]);
      return argv[++i];
    };
    if (a == "--kernel") o.kernel = next();
    else if (a == "--mode") o.mode = next();
    else if (a == "--size") o.M = o.N = o.K = std::atoi(next());
    else if (a == "--m") o.M = std::atoi(next());
    else if (a == "--n") o.N = std::atoi(next());
    else if (a == "--k") o.K = std::atoi(next());
    else if (a == "--trials") o.cfg.trials = std::atoi(next());
    else if (a == "--min-trial-s") o.cfg.min_trial_s = std::atof(next());
    else if (a == "--warmup-s") o.cfg.warmup_s = std::atof(next());
    else if (a == "--interval-us") o.cfg.sample_interval = std::chrono::microseconds(std::atoi(next()));
    else if (a == "--idle-s") o.idle_s = std::atof(next());
    else if (a == "--no-check") o.check = false;
    else if (a == "--use-energy-counter") o.cfg.use_energy_counter = true;
    else if (a == "--list") o.list = true;
    else usage(argv[0]);
  }
  if (o.M <= 0 || o.N <= 0 || o.K <= 0 || o.cfg.trials <= 0) usage(argv[0]);
  return o;
}

// Max over elements of |c - ref| / (1 + |ref|).
double max_rel_err(const std::vector<float>& c, const std::vector<float>& ref) {
  double worst = 0;
  for (size_t i = 0; i < c.size(); ++i) {
    const double e = std::fabs(double(c[i]) - ref[i]) / (1.0 + std::fabs(double(ref[i])));
    if (!(e <= worst)) worst = e;  // also catches NaN
  }
  return worst;
}

void json_opt(std::string& out, const char* key, const std::optional<unsigned>& v, double scale = 1.0) {
  char buf[96];
  if (v) std::snprintf(buf, sizeof buf, "\"%s\":%.1f,", key, *v * scale);
  else   std::snprintf(buf, sizeof buf, "\"%s\":null,", key);
  out += buf;
}

std::string snapshot_json(const GpuSnapshot& s) {
  std::string o = "{";
  json_opt(o, "sm_mhz", s.sm_mhz);
  json_opt(o, "mem_mhz", s.mem_mhz);
  json_opt(o, "temp_c", s.temp_c);
  json_opt(o, "power_limit_W", s.power_limit_mW, 1e-3);
  char buf[128];
  std::snprintf(buf, sizeof buf, "\"clock_event_reasons\":%llu,\"thermal_throttle\":%s,\"power_capped\":%s}",
                s.clock_event_reasons.value_or(0ULL), s.thermally_throttled() ? "true" : "false",
                s.power_capped() ? "true" : "false");
  return o + buf;
}

}  // namespace

int main(int argc, char** argv) {
  const Options opt = parse(argc, argv);

  CUDA_CHECK(cudaSetDevice(0));
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  const auto registry = gemm_registry(handle);

  if (opt.list) {
    for (const auto& g : registry) std::printf("%s\n", g.name.c_str());
    return 0;
  }
  const GemmImpl* impl = find_gemm(registry, opt.kernel);
  if (!impl) {
    std::fprintf(stderr, "unknown kernel '%s' (try --list)\n", opt.kernel.c_str());
    return 2;
  }

  const size_t szA = size_t(opt.M) * opt.K, szB = size_t(opt.K) * opt.N, szC = size_t(opt.M) * opt.N;
  DeviceBuffer<float> A(szA), B(szB), C(szC), Cref(szC);
  A.upload(random_floats(szA, 1));
  B.upload(random_floats(szB, 2));

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  GemmArgs args{opt.M, opt.N, opt.K, 1.f, 0.f, A.get(), B.get(), C.get()};
  if (!impl->can_run(args)) {
    std::fprintf(stderr, "%s does not support M=%d N=%d K=%d\n", opt.kernel.c_str(), opt.M, opt.N, opt.K);
    return 2;
  }

  double err = -1;
  if (opt.check && opt.kernel != "cublas") {
    impl->launch(args, stream);
    GemmArgs ref = args;
    ref.C = Cref.get();
    gemm_cublas(handle, ref, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    err = max_rel_err(C.download(), Cref.download());
    if (!(err < 1e-3)) {
      std::fprintf(stderr, "CORRECTNESS FAILURE: %s max rel err %.3e vs cuBLAS\n", opt.kernel.c_str(), err);
      return 1;
    }
  }

  Nvml nvml(0);
  std::fprintf(stderr, "[joules] measuring idle power for %.1f s...\n", opt.idle_s);
  const double idle_W = measure_idle_W(nvml, opt.idle_s, opt.cfg.use_energy_counter);
  // Read right after our idle window, so it reflects other processes only.
  const unsigned bg_util = nvml.utilization_pct().value_or(0);
  if (bg_util > 2)
    std::fprintf(stderr,
                 "[joules] WARNING: GPU %u%% busy while this benchmark was idle -> another app is using the GPU; "
                 "results will be noisy/slow. Close games, launchers, overlays, video.\n",
                 bg_util);

  std::fprintf(stderr, "[joules] %s  M=%d N=%d K=%d  mode=%s\n", opt.kernel.c_str(), opt.M, opt.N, opt.K,
               opt.mode.c_str());
  const BenchResult r = run_bench(nvml, [&](cudaStream_t s) { impl->launch(args, s); }, stream, opt.cfg);

  std::vector<double> t, j, jd, w, gflops, gfpj, gfpj_dyn, j_ratio;
  double peak = 0;
  for (const auto& tr : r.trials) {
    t.push_back(tr.s_per_launch());
    j.push_back(tr.j_per_launch());
    jd.push_back(tr.j_dyn_per_launch(idle_W));
    w.push_back(tr.avg_W);
    gflops.push_back(args.flops() / tr.s_per_launch() * 1e-9);
    gfpj.push_back(args.flops() / tr.j_per_launch() * 1e-9);
    gfpj_dyn.push_back(args.flops() / tr.j_dyn_per_launch(idle_W) * 1e-9);
    if (tr.joules_counter > 0) j_ratio.push_back(tr.joules_sampled / tr.joules_counter);
    peak = std::max(peak, tr.peak_W);
  }
  const Summary st = summarize(t), sj = summarize(j), sjd = summarize(jd), sw = summarize(w),
                sg = summarize(gflops), sgj = summarize(gfpj), sgjd = summarize(gfpj_dyn),
                sratio = summarize(j_ratio);

  std::fprintf(stderr,
               "  time/launch   %.4f ms  (IQR %.4f, CV %.2f%%)\n"
               "  throughput    %.1f GFLOP/s\n"
               "  energy/launch %.4f J total, %.4f J dynamic  (CV %.2f%%)\n"
               "  efficiency    %.2f GFLOP/J total, %.2f GFLOP/J dynamic\n"
               "  power         avg %.1f W, peak %.1f W, idle %.1f W\n"
               "  launches/trial %ld, energy source: %s",
               st.median * 1e3, st.iqr() * 1e3, st.cv() * 100, sg.median, sj.median, sjd.median,
               sj.cv() * 100, sgj.median, sgjd.median, sw.median, peak, idle_W, r.trials[0].launches,
               r.used_counter ? "NVML energy counter" : "integrated power samples");
  if (!j_ratio.empty()) std::fprintf(stderr, " (sampled/counter = %.3f)", sratio.median);
  std::fprintf(stderr, "\n");
  if (r.after.thermally_throttled())
    std::fprintf(stderr, "  WARNING: thermal/HW slowdown reported during run\n");

  std::string js = "{";
  char buf[1024];
  std::snprintf(buf, sizeof buf,
                "\"kernel\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,\"mode\":\"%s\",\"gpu\":\"%s\",\"uuid\":\"%s\","
                "\"driver\":\"%s\",\"max_rel_err\":%.3e,\"idle_W\":%.3f,\"bg_util_pct\":%u,\"trials\":%d,"
                "\"launches_per_trial\":%ld,\"energy_source\":\"%s\",",
                opt.kernel.c_str(), opt.M, opt.N, opt.K, opt.mode.c_str(), nvml.name().c_str(),
                nvml.uuid().c_str(), nvml.driver_version().c_str(), err, idle_W, bg_util, opt.cfg.trials,
                r.trials[0].launches, r.used_counter ? "counter" : "sampled");
  js += buf;
  std::snprintf(buf, sizeof buf,
                "\"time_s\":{\"median\":%.6e,\"q1\":%.6e,\"q3\":%.6e,\"cv\":%.4f},"
                "\"energy_J\":{\"median\":%.6e,\"q1\":%.6e,\"q3\":%.6e,\"cv\":%.4f},"
                "\"energy_dyn_J\":{\"median\":%.6e,\"cv\":%.4f},"
                "\"gflops\":%.2f,\"gflop_per_J\":%.3f,\"gflop_per_J_dyn\":%.3f,"
                "\"avg_W\":%.2f,\"peak_W\":%.2f,\"sampled_over_counter\":%.4f,",
                st.median, st.q1, st.q3, st.cv(), sj.median, sj.q1, sj.q3, sj.cv(), sjd.median, sjd.cv(),
                sg.median, sgj.median, sgjd.median, sw.median, peak, j_ratio.empty() ? -1.0 : sratio.median);
  js += buf;
  js += "\"before\":" + snapshot_json(r.before) + ",\"after\":" + snapshot_json(r.after) + "}";
  std::printf("%s\n", js.c_str());

  CUDA_CHECK(cudaStreamDestroy(stream));
  CUBLAS_CHECK(cublasDestroy(handle));
  return 0;
}
