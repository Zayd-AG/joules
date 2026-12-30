// joules_tune: energy-aware autotuner for the GEMM tuning spaces (SPEC 3.4, M3).
//
// Two-stage search ("racing"):
//   1. SCREEN every candidate with a short protocol (default 3 trials x 0.4 s).
//      Configs are measured in a shuffled order so slow thermal drift doesn't
//      systematically favour configs that happen to run early.
//   2. CONFIRM the promising ones with the full M1 protocol (5 trials x 2 s):
//      the screen-stage Pareto frontier plus the top-k by time, energy and EDP,
//      plus baselines (M2's v5 and cuBLAS) for reference.
// Winners and the final Pareto frontier come from confirmed measurements only.
//
// Objectives: time, energy (total board J per GEMM), edp (J*s), and
// throughput@cap (fastest config whose average power stays <= --cap W).
//
// Every measurement is cached in results/tune_cache.tsv, keyed by
// (GPU UUID, driver, kernel, M, N, K, mode, protocol), so re-runs skip points
// already measured under the same conditions.
//
//   joules_tune --size 4096 --mode max                      # exhaustive, v5 + v5b
//   joules_tune --size 4096 --space v5b --budget 30         # random + local refinement
//   joules_tune --size 4096 --cap 200 --out results/x.csv

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "joules/bench.hpp"
#include "joules/check.hpp"
#include "joules/gemm.hpp"
#include "joules/gemm_tune.hpp"
#include "joules/util.hpp"

using namespace joules;

namespace {

struct Options {
  std::string space = "all";  // v5 | v5b | all
  std::string mode = "max";
  int M = 4096, N = 4096, K = 4096;
  double cap_W = 0;            // 0 = no throughput@cap objective
  int screen_trials = 3;
  double screen_trial_s = 0.4;
  // M3 finding: from idle, board power takes > 1 s to settle, so a 0.2 s warmup
  // under-read power by ~16% in 0.4 s trials (time was barely affected).
  double screen_warmup_s = 1.5;
  std::string only;            // keep candidates whose name contains this substring
  std::string confirm_extra;   // comma-separated kernel names always promoted to the confirm stage
  int confirm_trials = 5;
  double confirm_trial_s = 2.0;
  int confirm_k = 3;           // top-k per objective promoted to the confirm stage
  int budget = 0;              // 0 = exhaustive
  std::string search_objective = "edp";  // what local refinement climbs (budget mode)
  unsigned seed = 1;
  std::string cache = "results/tune_cache.tsv";
  bool use_cache = true;
  std::string out;             // default results/tune_<space>_<M>x<N>x<K>_<mode>.csv
  bool list = false;
  double idle_s = 3.0;
};

[[noreturn]] void usage(const char* argv0) {
  std::fprintf(stderr,
               "usage: %s [--space v5|v5b|all] [--size S | --m M --n N --k K] [--mode LABEL]\n"
               "          [--cap W] [--budget N] [--search-objective time|energy|edp]\n"
               "          [--only SUBSTR] [--confirm-extra K1,K2] [--screen-warmup-s S] [--screen-trials T] [--screen-trial-s S] [--confirm-trials T] [--confirm-trial-s S]\n"
               "          [--confirm-k K] [--seed N] [--cache PATH] [--no-cache] [--out PATH] [--idle-s S] [--list]\n",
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
    if (a == "--space") o.space = next();
    else if (a == "--mode") o.mode = next();
    else if (a == "--size") o.M = o.N = o.K = std::atoi(next());
    else if (a == "--m") o.M = std::atoi(next());
    else if (a == "--n") o.N = std::atoi(next());
    else if (a == "--k") o.K = std::atoi(next());
    else if (a == "--cap") o.cap_W = std::atof(next());
    else if (a == "--budget") o.budget = std::atoi(next());
    else if (a == "--search-objective") o.search_objective = next();
    else if (a == "--screen-trials") o.screen_trials = std::atoi(next());
    else if (a == "--screen-trial-s") o.screen_trial_s = std::atof(next());
    else if (a == "--screen-warmup-s") o.screen_warmup_s = std::atof(next());
    else if (a == "--only") o.only = next();
    else if (a == "--confirm-extra") o.confirm_extra = next();
    else if (a == "--confirm-trials") o.confirm_trials = std::atoi(next());
    else if (a == "--confirm-trial-s") o.confirm_trial_s = std::atof(next());
    else if (a == "--confirm-k") o.confirm_k = std::atoi(next());
    else if (a == "--seed") o.seed = static_cast<unsigned>(std::atoi(next()));
    else if (a == "--cache") o.cache = next();
    else if (a == "--no-cache") o.use_cache = false;
    else if (a == "--out") o.out = next();
    else if (a == "--idle-s") o.idle_s = std::atof(next());
    else if (a == "--list") o.list = true;
    else usage(argv[0]);
  }
  if (o.space != "v5" && o.space != "v5b" && o.space != "all") usage(argv[0]);
  if (o.search_objective != "time" && o.search_objective != "energy" && o.search_objective != "edp")
    usage(argv[0]);
  if (o.out.empty()) {
    char buf[256];
    std::snprintf(buf, sizeof buf, "results/tune_%s_%dx%dx%d_%s.csv", o.space.c_str(), o.M, o.N, o.K,
                  o.mode.c_str());
    o.out = buf;
  }
  return o;
}

// ---------------------------------------------------------------- candidates

struct Candidate {
  GemmImpl impl;
  TuneParams params;      // empty variant for baselines
  KernelInfo info;
  bool baseline = false;
};

// One measurement of one candidate under one protocol.
struct Row {
  std::string kernel, stage;  // stage: "screen" | "confirm"
  std::string protocol;       // e.g. "3x0.40"
  double time_s = 0, energy_J = 0, energy_dyn_J = 0, avg_W = 0, peak_W = 0;
  double time_cv = 0, energy_cv = 0, max_rel_err = -1, idle_W = 0;
  unsigned sm_mhz = 0, temp_c = 0;
  bool throttled = false, power_capped = false;
  long launches = 0;
  std::string when;
  bool cached = false;

  double edp() const { return energy_J * time_s; }
};

// ------------------------------------------------------------------- cache
// TSV: key fields first, then values. Human-readable and greppable on purpose.

const char* kCacheHeader =
    "uuid\tdriver\tkernel\tM\tN\tK\tmode\tstage\tprotocol\ttime_s\tenergy_J\tenergy_dyn_J\tavg_W\tpeak_W\t"
    "time_cv\tenergy_cv\tmax_rel_err\tidle_W\tsm_mhz\ttemp_c\tthrottled\tpower_capped\tlaunches\twhen";

std::string cache_key(const std::string& uuid, const std::string& driver, const std::string& kernel,
                      const Options& o, const std::string& stage, const std::string& protocol) {
  std::ostringstream k;
  k << uuid << '\t' << driver << '\t' << kernel << '\t' << o.M << '\t' << o.N << '\t' << o.K << '\t' << o.mode
    << '\t' << stage << '\t' << protocol;
  return k.str();
}

std::vector<std::string> split_tabs(const std::string& line) {
  std::vector<std::string> f;
  std::string cur;
  for (char c : line) {
    if (c == '\t') {
      f.push_back(cur);
      cur.clear();
    } else {
      cur += c;
    }
  }
  f.push_back(cur);
  return f;
}

std::map<std::string, Row> load_cache(const std::string& path) {
  std::map<std::string, Row> m;
  std::ifstream in(path);
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line.rfind("uuid\t", 0) == 0) continue;
    const auto f = split_tabs(line);
    if (f.size() != 24) continue;
    Row r;
    r.kernel = f[2];
    r.stage = f[7];
    r.protocol = f[8];
    r.time_s = std::atof(f[9].c_str());
    r.energy_J = std::atof(f[10].c_str());
    r.energy_dyn_J = std::atof(f[11].c_str());
    r.avg_W = std::atof(f[12].c_str());
    r.peak_W = std::atof(f[13].c_str());
    r.time_cv = std::atof(f[14].c_str());
    r.energy_cv = std::atof(f[15].c_str());
    r.max_rel_err = std::atof(f[16].c_str());
    r.idle_W = std::atof(f[17].c_str());
    r.sm_mhz = static_cast<unsigned>(std::atoi(f[18].c_str()));
    r.temp_c = static_cast<unsigned>(std::atoi(f[19].c_str()));
    r.throttled = f[20] == "1";
    r.power_capped = f[21] == "1";
    r.launches = std::atol(f[22].c_str());
    r.when = f[23];
    r.cached = true;
    std::string key;
    for (int i = 0; i < 9; ++i) key += (i ? "\t" : "") + f[i];
    m[key] = r;
  }
  return m;
}

void append_cache(const std::string& path, const std::string& key, const Row& r) {
  const bool fresh = !std::ifstream(path).good();
  std::ofstream out(path, std::ios::app);
  if (fresh) out << kCacheHeader << '\n';
  char buf[512];
  std::snprintf(buf, sizeof buf, "\t%.6e\t%.6e\t%.6e\t%.3f\t%.3f\t%.5f\t%.5f\t%.3e\t%.3f\t%u\t%u\t%d\t%d\t%ld\t%s",
                r.time_s, r.energy_J, r.energy_dyn_J, r.avg_W, r.peak_W, r.time_cv, r.energy_cv, r.max_rel_err,
                r.idle_W, r.sm_mhz, r.temp_c, r.throttled ? 1 : 0, r.power_capped ? 1 : 0, r.launches,
                r.when.c_str());
  out << key << buf << '\n';
}

std::string now_iso() {
  const std::time_t t = std::time(nullptr);
  char buf[32];
  std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
  return buf;
}

double max_rel_err(const std::vector<float>& c, const std::vector<float>& ref) {
  double worst = 0;
  for (size_t i = 0; i < c.size(); ++i) {
    const double e = std::fabs(double(c[i]) - ref[i]) / (1.0 + std::fabs(double(ref[i])));
    if (!(e <= worst)) worst = e;  // also catches NaN
  }
  return worst;
}

// Pareto frontier of (time, energy): indices of rows no other row beats on both.
std::vector<size_t> pareto(const std::vector<const Row*>& rows) {
  std::vector<size_t> idx(rows.size());
  for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
    return rows[a]->time_s != rows[b]->time_s ? rows[a]->time_s < rows[b]->time_s
                                              : rows[a]->energy_J < rows[b]->energy_J;
  });
  std::vector<size_t> front;
  double best_e = INFINITY;
  for (size_t i : idx)
    if (rows[i]->energy_J < best_e) {
      front.push_back(i);
      best_e = rows[i]->energy_J;
    }
  return front;
}

double objective(const Row& r, const std::string& obj) {
  if (obj == "time") return r.time_s;
  if (obj == "energy") return r.energy_J;
  return r.edp();
}

// Configs differing from `a` in exactly one tunable parameter.
bool neighbours(const TuneParams& a, const TuneParams& b) {
  if (a.variant != b.variant) return false;
  const int d = (a.BM != b.BM) + (a.BN != b.BN) + (a.BK != b.BK) + (a.TM != b.TM) + (a.TN != b.TN) +
                (a.group != b.group);
  return d == 1;
}

}  // namespace

int main(int argc, char** argv) {
  const Options opt = parse(argc, argv);

  CUDA_CHECK(cudaSetDevice(0));
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  const auto registry = gemm_registry(handle);

  // ---- build the candidate list
  std::vector<Candidate> cands;
  auto add_space = [&](std::vector<TunableGemm> sp) {
    for (auto& t : sp) cands.push_back({std::move(t.impl), t.params, t.info(), false});
  };
  if (opt.space == "v5" || opt.space == "all") add_space(gemm_tune_space_v5());
  if (opt.space == "v5b" || opt.space == "all") add_space(gemm_tune_space_v5b());

  if (!opt.only.empty())
    cands.erase(std::remove_if(cands.begin(), cands.end(),
                               [&](const Candidate& c) {
                                 // comma-separated list of substrings; keep a candidate matching any of them
                                 std::stringstream ss(opt.only);
                                 std::string tok;
                                 while (std::getline(ss, tok, ','))
                                   if (!tok.empty() && c.impl.name.find(tok) != std::string::npos) return false;
                                 return true;
                               }),
                cands.end());

  if (opt.list) {
    std::printf("kernel\tthreads\tregs\tsmem\tlocal\tblocks/SM\toccupancy\n");
    for (const auto& c : cands)
      std::printf("%s\t%d\t%d\t%d\t%d\t%d\t%.2f\n", c.impl.name.c_str(), c.params.threads, c.info.regs_per_thread,
                  c.info.smem_bytes, c.info.local_bytes, c.info.blocks_per_sm, c.info.occupancy);
    std::fprintf(stderr, "%zu candidates\n", cands.size());
    return 0;
  }

  std::vector<Candidate> baselines;
  for (const char* b : {"gemm_v5", "cublas"})
    if (const GemmImpl* g = find_gemm(registry, b)) baselines.push_back({*g, {}, {}, true});

  // ---- buffers and reference result
  const size_t szA = size_t(opt.M) * opt.K, szB = size_t(opt.K) * opt.N, szC = size_t(opt.M) * opt.N;
  DeviceBuffer<float> A(szA), B(szB), C(szC), Cref(szC);
  A.upload(random_floats(szA, 1));
  B.upload(random_floats(szB, 2));
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  const GemmArgs args{opt.M, opt.N, opt.K, 1.f, 0.f, A.get(), B.get(), C.get()};
  {
    GemmArgs ref = args;
    ref.C = Cref.get();
    gemm_cublas(handle, ref, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  const std::vector<float> ref_host = Cref.download();

  Nvml nvml(0);
  std::fprintf(stderr, "[tune] %zu candidates (%s), %dx%dx%d, mode=%s. Measuring idle power...\n", cands.size(),
               opt.space.c_str(), opt.M, opt.N, opt.K, opt.mode.c_str());
  const double idle_W = measure_idle_W(nvml, opt.idle_s);
  const unsigned bg_util = nvml.utilization_pct().value_or(0);
  std::fprintf(stderr, "[tune] idle %.1f W, background GPU use %u%%\n", idle_W, bg_util);
  if (bg_util > 2)
    std::fprintf(stderr, "[tune] WARNING: another app is using the GPU (%u%%); results will be noisy.\n", bg_util);

  auto cache = opt.use_cache ? load_cache(opt.cache) : std::map<std::string, Row>{};
  const std::string uuid = nvml.uuid(), driver = nvml.driver_version();

  auto proto = [](int trials, double s) {
    char b[32];
    std::snprintf(b, sizeof b, "%dx%.2f", trials, s);
    return std::string(b);
  };
  std::string screen_proto = proto(opt.screen_trials, opt.screen_trial_s);
  {
    char b[32];
    std::snprintf(b, sizeof b, "w%.2f", opt.screen_warmup_s);
    screen_proto += b;  // warmup is part of the protocol: results with different warmups aren't comparable
  }
  std::string confirm_proto = proto(opt.confirm_trials, opt.confirm_trial_s);
  // The build is part of the protocol too: M5 found every earlier build shipped compute_75
  // PTX (driver-JIT'd), which changed some kernels' speed 2x. Never mix builds in the cache.
  screen_proto += "_" JOULES_BUILD_TAG;
  confirm_proto += "_" JOULES_BUILD_TAG;

  // Measure (or fetch from cache) one candidate under one stage's protocol.
  // Returns false if the kernel fails the correctness check.
  auto measure = [&](const Candidate& c, const std::string& stage, Row& out) -> bool {
    const bool confirm = stage == "confirm";
    const std::string protocol = confirm ? confirm_proto : screen_proto;
    const std::string key = cache_key(uuid, driver, c.impl.name, opt, stage, protocol);
    if (auto it = cache.find(key); it != cache.end()) {
      out = it->second;
      return out.max_rel_err >= 0 && out.max_rel_err < 1e-3;
    }
    if (!c.impl.can_run(args)) return false;

    Row r;
    r.kernel = c.impl.name;
    r.stage = stage;
    r.protocol = protocol;
    r.idle_W = idle_W;
    r.when = now_iso();

    // Correctness first: poison C with NaN, run once, compare to cuBLAS.
    if (c.impl.name != "cublas") {
      CUDA_CHECK(cudaMemsetAsync(C.get(), 0xFF, szC * sizeof(float), stream));
      c.impl.launch(args, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      r.max_rel_err = max_rel_err(C.download(), ref_host);
    } else {
      r.max_rel_err = 0;
    }
    if (!(r.max_rel_err < 1e-3)) {
      std::fprintf(stderr, "  %-34s CORRECTNESS FAILURE (max rel err %.2e), skipped\n", c.impl.name.c_str(),
                   r.max_rel_err);
      if (opt.use_cache) append_cache(opt.cache, key, r);
      cache[key] = r;
      return false;
    }

    BenchConfig cfg;
    cfg.trials = confirm ? opt.confirm_trials : opt.screen_trials;
    cfg.min_trial_s = confirm ? opt.confirm_trial_s : opt.screen_trial_s;
    cfg.warmup_s = confirm ? 0.5 : opt.screen_warmup_s;
    const BenchResult br = run_bench(nvml, [&](cudaStream_t s) { c.impl.launch(args, s); }, stream, cfg);

    std::vector<double> t, j, jd, w;
    for (const auto& tr : br.trials) {
      t.push_back(tr.s_per_launch());
      j.push_back(tr.j_per_launch());
      jd.push_back(tr.j_dyn_per_launch(idle_W));
      w.push_back(tr.avg_W);
      r.peak_W = std::max(r.peak_W, tr.peak_W);
    }
    const Summary st = summarize(t), sj = summarize(j), sjd = summarize(jd), sw = summarize(w);
    r.time_s = st.median;
    r.energy_J = sj.median;
    r.energy_dyn_J = sjd.median;
    r.avg_W = sw.median;
    r.time_cv = st.cv();
    r.energy_cv = sj.cv();
    r.launches = br.trials.front().launches;
    r.sm_mhz = br.after.sm_mhz.value_or(0);
    r.temp_c = br.after.temp_c.value_or(0);
    r.throttled = br.after.thermally_throttled();
    r.power_capped = br.after.power_capped();

    if (opt.use_cache) append_cache(opt.cache, key, r);
    cache[key] = r;
    out = r;
    return true;
  };

  auto log_row = [&](const Candidate& c, const Row& r, size_t i, size_t n) {
    std::fprintf(stderr, "  [%3zu/%zu] %-34s %8.3f ms %8.0f GFLOP/s %7.3f J %6.1f GFLOP/J %5.1f W%s%s\n", i, n,
                 c.impl.name.c_str(), r.time_s * 1e3, args.flops() / r.time_s * 1e-9, r.energy_J,
                 args.flops() / r.energy_J * 1e-9, r.avg_W, r.cached ? "  (cached)" : "",
                 r.throttled ? "  THROTTLED" : "");
  };

  // ---- stage 1: screen
  std::mt19937 rng(opt.seed);
  std::vector<size_t> order(cands.size());
  for (size_t i = 0; i < order.size(); ++i) order[i] = i;
  if (opt.only.empty()) std::shuffle(order.begin(), order.end(), rng);

  std::map<size_t, Row> screened;  // candidate index -> screen row
  std::set<size_t> failed;
  const auto t0 = std::chrono::steady_clock::now();

  auto screen_one = [&](size_t ci) {
    Row r;
    if (measure(cands[ci], "screen", r)) {
      screened[ci] = r;
      log_row(cands[ci], r, screened.size() + failed.size(), opt.budget > 0 ? size_t(opt.budget) : cands.size());
    } else {
      failed.insert(ci);
    }
  };

  if (opt.budget <= 0 || opt.budget >= int(cands.size())) {
    std::fprintf(stderr, "[tune] stage 1: screening all %zu configs (%s protocol)\n", cands.size(),
                 screen_proto.c_str());
    for (size_t ci : order) screen_one(ci);
  } else {
    // Random half of the budget, then local refinement around the best configs.
    const int n_random = std::max(1, opt.budget / 2);
    std::fprintf(stderr, "[tune] stage 1: budget %d = %d random + local refinement on %s\n", opt.budget, n_random,
                 opt.search_objective.c_str());
    size_t next_random = 0;
    while (int(screened.size() + failed.size()) < n_random && next_random < order.size())
      screen_one(order[next_random++]);
    while (int(screened.size() + failed.size()) < opt.budget) {
      std::vector<size_t> ranked;
      for (const auto& [ci, r] : screened) ranked.push_back(ci);
      std::sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) {
        return objective(screened[a], opt.search_objective) < objective(screened[b], opt.search_objective);
      });
      bool found = false;
      for (size_t best : ranked) {
        for (size_t ci = 0; ci < cands.size() && !found; ++ci)
          if (!screened.count(ci) && !failed.count(ci) && neighbours(cands[best].params, cands[ci].params)) {
            screen_one(ci);
            found = true;
          }
        if (found) break;
      }
      if (!found) {  // every neighbour of every measured point is done -> fall back to random
        while (next_random < order.size() &&
               (screened.count(order[next_random]) || failed.count(order[next_random])))
          ++next_random;
        if (next_random >= order.size()) break;
        screen_one(order[next_random++]);
      }
    }
  }
  const double screen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  // ---- stage 2: pick finalists
  std::set<size_t> finalists;
  {
    std::vector<size_t> ids;
    std::vector<const Row*> rows;
    for (const auto& [ci, r] : screened) {
      ids.push_back(ci);
      rows.push_back(&r);
    }
    for (size_t k : pareto(rows)) finalists.insert(ids[k]);
    for (const char* obj : {"time", "energy", "edp"}) {
      std::vector<size_t> s = ids;
      std::sort(s.begin(), s.end(),
                [&](size_t a, size_t b) { return objective(screened[a], obj) < objective(screened[b], obj); });
      for (int k = 0; k < opt.confirm_k && k < int(s.size()); ++k) finalists.insert(s[k]);
    }
    {  // configs the caller wants confirmed regardless (e.g. the max-mode winner, for M4 regret)
      std::stringstream ss(opt.confirm_extra);
      std::string tok;
      while (std::getline(ss, tok, ','))
        for (size_t ci : ids)
          if (cands[ci].impl.name == tok) finalists.insert(ci);
    }
    if (opt.cap_W > 0) {  // fastest screened configs that stay under the cap
      std::vector<size_t> s;
      for (size_t ci : ids)
        if (screened[ci].avg_W <= opt.cap_W) s.push_back(ci);
      std::sort(s.begin(), s.end(), [&](size_t a, size_t b) { return screened[a].time_s < screened[b].time_s; });
      for (int k = 0; k < opt.confirm_k && k < int(s.size()); ++k) finalists.insert(s[k]);
    }
  }
  std::fprintf(stderr, "[tune] stage 1 done in %.0f s: %zu screened, %zu failed. Stage 2: confirming %zu finalists"
               " + %zu baselines (%s protocol)\n",
               screen_s, screened.size(), failed.size(), finalists.size(), baselines.size(), confirm_proto.c_str());

  std::map<size_t, Row> confirmed;
  {
    size_t i = 0;
    for (size_t ci : finalists) {
      Row r;
      if (measure(cands[ci], "confirm", r)) {
        confirmed[ci] = r;
        log_row(cands[ci], r, ++i, finalists.size());
      }
    }
  }
  std::vector<std::pair<const Candidate*, Row>> base_rows;
  for (const auto& b : baselines) {
    Row r;
    if (measure(b, "confirm", r)) {
      base_rows.push_back({&b, r});
      log_row(b, r, base_rows.size(), baselines.size());
    }
  }
  const double idle_end_W = measure_idle_W(nvml, 2.0);

  // ---- winners and frontier (tuned configs only; baselines are reference points)
  std::vector<size_t> cids;
  std::vector<const Row*> crow;
  for (const auto& [ci, r] : confirmed) {
    cids.push_back(ci);
    crow.push_back(&r);
  }
  std::set<size_t> front;
  for (size_t k : pareto(crow)) front.insert(cids[k]);

  auto argbest = [&](const char* obj) -> long {
    long best = -1;
    for (const auto& [ci, r] : confirmed)
      if (best < 0 || objective(r, obj) < objective(confirmed[best], obj)) best = long(ci);
    return best;
  };
  const long w_time = argbest("time"), w_energy = argbest("energy"), w_edp = argbest("edp");
  long w_cap = -1;
  if (opt.cap_W > 0)
    for (const auto& [ci, r] : confirmed)
      if (r.avg_W <= opt.cap_W && (w_cap < 0 || r.time_s < confirmed[w_cap].time_s)) w_cap = long(ci);

  // ---- CSV: every screened and confirmed row, with params and kernel info
  {
    std::ofstream csv(opt.out);
    csv << "kernel,variant,kind,stage,BM,BN,BK,TM,TN,group,threads,regs,smem_bytes,local_bytes,blocks_per_sm,"
           "occupancy,M,N,K,mode,time_s,energy_J,energy_dyn_J,edp,avg_W,peak_W,gflops,gflop_per_J,time_cv,"
           "energy_cv,max_rel_err,sm_mhz,temp_c,throttled,power_capped,pareto,win_time,win_energy,win_edp,win_cap,"
           "idle_W\n";
    auto emit = [&](const Candidate& c, long ci, const Row& r) {
      const TuneParams& p = c.params;
      const bool conf = r.stage == "confirm";
      char buf[1024];
      std::snprintf(buf, sizeof buf,
                    "%s,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%d,%d,%d,%s,%.6e,%.6e,%.6e,%.6e,%.3f,%.3f,"
                    "%.2f,%.3f,%.5f,%.5f,%.3e,%u,%u,%d,%d,%d,%d,%d,%d,%d,%.3f\n",
                    c.impl.name.c_str(), c.baseline ? c.impl.name.c_str() : p.variant.c_str(),
                    c.baseline ? "baseline" : "tuned", r.stage.c_str(), p.BM, p.BN, p.BK, p.TM, p.TN, p.group,
                    p.threads, c.info.regs_per_thread, c.info.smem_bytes, c.info.local_bytes, c.info.blocks_per_sm,
                    c.info.occupancy, opt.M, opt.N, opt.K, opt.mode.c_str(), r.time_s, r.energy_J, r.energy_dyn_J,
                    r.edp(), r.avg_W, r.peak_W, args.flops() / r.time_s * 1e-9, args.flops() / r.energy_J * 1e-9,
                    r.time_cv, r.energy_cv, r.max_rel_err, r.sm_mhz, r.temp_c, r.throttled, r.power_capped,
                    conf && ci >= 0 && front.count(size_t(ci)) ? 1 : 0, conf && ci >= 0 && ci == w_time,
                    conf && ci >= 0 && ci == w_energy, conf && ci >= 0 && ci == w_edp, conf && ci >= 0 && ci == w_cap, r.idle_W);
      csv << buf;
    };
    for (const auto& [ci, r] : screened) emit(cands[ci], long(ci), r);
    for (const auto& [ci, r] : confirmed) emit(cands[ci], long(ci), r);
    for (const auto& [c, r] : base_rows) emit(*c, -1, r);
  }

  // ---- report
  std::fprintf(stderr, "\n[tune] confirmed results (%s), idle %.1f W -> %.1f W at end\n", confirm_proto.c_str(), idle_W,
               idle_end_W);
  std::fprintf(stderr, "  %-34s %9s %9s %8s %8s %7s %5s %4s  %s\n", "kernel", "ms", "GFLOP/s", "J", "GFLOP/J", "W",
               "regs", "occ", "flags");
  std::vector<std::pair<std::string, const Row*>> all;
  std::map<std::string, std::string> flags;
  for (const auto& [ci, r] : confirmed) {
    all.push_back({cands[ci].impl.name, &r});
    std::string f;
    if (front.count(ci)) f += "pareto ";
    if (long(ci) == w_time) f += "[time] ";
    if (long(ci) == w_energy) f += "[energy] ";
    if (long(ci) == w_edp) f += "[edp] ";
    if (long(ci) == w_cap) f += "[cap] ";
    if (r.time_cv > 0.03 || r.energy_cv > 0.03) f += "(noisy) ";
    flags[cands[ci].impl.name] = f;
  }
  for (const auto& [c, r] : base_rows) {
    all.push_back({c->impl.name, &r});
    flags[c->impl.name] = "baseline";
  }
  std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.second->time_s < b.second->time_s; });
  std::map<std::string, const Candidate*> by_name;
  for (const auto& c : cands) by_name[c.impl.name] = &c;
  for (const auto& [name, r] : all) {
    const Candidate* c = by_name.count(name) ? by_name[name] : nullptr;
    std::fprintf(stderr, "  %-34s %9.3f %9.0f %8.4f %8.1f %7.1f %5d %4.0f%%  %s\n", name.c_str(), r->time_s * 1e3,
                 args.flops() / r->time_s * 1e-9, r->energy_J, args.flops() / r->energy_J * 1e-9, r->avg_W,
                 c ? c->info.regs_per_thread : 0, c ? c->info.occupancy * 100 : 0, flags[name].c_str());
  }
  auto name_of = [&](long ci) { return ci < 0 ? std::string("(none)") : cands[ci].impl.name; };
  std::fprintf(stderr,
               "\n[tune] winners: time=%s  energy=%s  edp=%s%s%s\n"
               "[tune] time-optimal and energy-optimal configs %s.\n"
               "[tune] wrote %s\n",
               name_of(w_time).c_str(), name_of(w_energy).c_str(), name_of(w_edp).c_str(),
               opt.cap_W > 0 ? "  throughput@cap=" : "", opt.cap_W > 0 ? name_of(w_cap).c_str() : "",
               w_time == w_energy ? "COINCIDE" : "DIFFER", opt.out.c_str());

  CUDA_CHECK(cudaStreamDestroy(stream));
  CUBLAS_CHECK(cublasDestroy(handle));
  return 0;
}
