// alloc_bench (M6): the caching allocator vs cudaMalloc/cudaFree and
// cudaMallocAsync/cudaFreeAsync (CUDA's stream-ordered pool, release threshold = max so it
// keeps its cache like ours does).
//
//   alloc_bench [--bench micro|trace|threads|all]
//     micro    alloc+free pairs at 512 B, 64 KiB, 4 MiB, 64 MiB -> ns per pair
//     trace    synthetic training steps on 2 streams: long-lived weights, a forward pass that
//              stacks activations and frees temporaries, a backward pass that frees them in
//              reverse while making gradients that a second "communication" stream also uses
//              -> ms per step, peak reserved vs peak live bytes (fragmentation)
//     threads  1/2/4/8 host threads, each its own stream, mixed small sizes -> M pairs/s
// Human summary -> stderr; one JSON line per measurement -> stdout.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "joules/allocator.hpp"
#include "joules/check.hpp"

using namespace joules;
using Clock = std::chrono::steady_clock;

namespace {

double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

// Uniform interface over the three allocators.
struct Backend {
  virtual ~Backend() = default;
  virtual const char* name() const = 0;
  virtual void* alloc(size_t n, cudaStream_t s) = 0;
  virtual void free(void* p, cudaStream_t alloc_stream) = 0;
  // p is also used on stream `other`; free must not let it be reused before that work ends
  virtual void used_on(void* p, cudaStream_t alloc_stream, cudaStream_t other) = 0;
  virtual size_t reserved_peak() = 0;  // 0 = not observable
  virtual void reset_peak() {}
  virtual void trim() {}
};

struct Caching : Backend {
  CachingAllocator a;
  size_t peak_base = 0;
  const char* name() const override { return "caching"; }
  void* alloc(size_t n, cudaStream_t s) override { return a.alloc(n, s); }
  void free(void* p, cudaStream_t) override { a.free(p); }
  void used_on(void* p, cudaStream_t, cudaStream_t o) override { a.record_stream(p, o); }
  size_t reserved_peak() override { return a.stats().peak_reserved; }
  void trim() override { a.empty_cache(); }
};

struct Raw : Backend {
  const char* name() const override { return "cudaMalloc"; }
  void* alloc(size_t n, cudaStream_t) override {
    void* p;
    CUDA_CHECK(cudaMalloc(&p, n));
    return p;
  }
  void free(void* p, cudaStream_t) override { CUDA_CHECK(cudaFree(p)); }  // synchronizes the device
  void used_on(void*, cudaStream_t, cudaStream_t) override {}
  size_t reserved_peak() override { return 0; }
};

struct Async : Backend {
  cudaMemPool_t pool;
  // free on the allocating stream after it waits for every other stream that used the block
  std::unordered_map<void*, std::vector<cudaStream_t>> others;
  std::vector<cudaEvent_t> events;
  Async() {
    CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, 0));
    uint64_t thr = UINT64_MAX;
    CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thr));
  }
  ~Async() override {
    for (auto e : events) cudaEventDestroy(e);
  }
  const char* name() const override { return "cudaMallocAsync"; }
  void* alloc(size_t n, cudaStream_t s) override {
    void* p;
    CUDA_CHECK(cudaMallocAsync(&p, n, s));
    return p;
  }
  void free(void* p, cudaStream_t s) override {
    auto it = others.find(p);
    if (it != others.end()) {
      for (cudaStream_t o : it->second) {
        if (events.empty()) {
          cudaEvent_t e;
          CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
          events.push_back(e);
        }
        CUDA_CHECK(cudaEventRecord(events.back(), o));
        CUDA_CHECK(cudaStreamWaitEvent(s, events.back()));
      }
      others.erase(it);
    }
    CUDA_CHECK(cudaFreeAsync(p, s));
  }
  void used_on(void* p, cudaStream_t, cudaStream_t o) override { others[p].push_back(o); }
  size_t reserved_peak() override {
    uint64_t v = 0;
    CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &v));
    return v;
  }
  void reset_peak() override {
    uint64_t z = 0;
    CUDA_CHECK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &z));
  }
  void trim() override {
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemPoolTrimTo(pool, 0));
  }
};

std::unique_ptr<Backend> make(const std::string& n) {
  if (n == "caching") return std::make_unique<Caching>();
  if (n == "cudaMalloc") return std::make_unique<Raw>();
  return std::make_unique<Async>();
}
const char* kBackends[] = {"caching", "cudaMallocAsync", "cudaMalloc"};

// ---------------------------------------------------------------- 1. micro
void bench_micro() {
  cudaStream_t s;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  std::fprintf(stderr, "\n[micro] ns per alloc+free pair (median of 5 runs, after warmup)\n  %-10s", "size");
  for (auto* b : kBackends) std::fprintf(stderr, " %16s", b);
  std::fprintf(stderr, "\n");
  for (size_t sz : {size_t(512), size_t(64) << 10, size_t(4) << 20, size_t(64) << 20}) {
    std::fprintf(stderr, "  %-10s", sz >= (1 << 20) ? (std::to_string(sz >> 20) + " MiB").c_str()
                                     : sz >= 1024 ? (std::to_string(sz >> 10) + " KiB").c_str()
                                                  : (std::to_string(sz) + " B").c_str());
    for (auto* bn : kBackends) {
      auto b = make(bn);
      const int iters = std::string(bn) == "cudaMalloc" ? (sz >= (4u << 20) ? 300 : 2000) : 100000;
      for (int i = 0; i < 100; ++i) b->free(b->alloc(sz, s), s);  // warm: the first segment / pool growth
      std::vector<double> runs;
      for (int r = 0; r < 5; ++r) {
        const auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) b->free(b->alloc(sz, s), s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        runs.push_back(secs(t0, Clock::now()) / iters * 1e9);
      }
      std::sort(runs.begin(), runs.end());
      std::fprintf(stderr, " %16.1f", runs[2]);
      std::printf("{\"bench\":\"micro\",\"backend\":\"%s\",\"bytes\":%zu,\"ns_per_pair\":%.2f}\n", bn, sz, runs[2]);
      b->trim();
    }
    std::fprintf(stderr, "\n");
  }
  CUDA_CHECK(cudaStreamDestroy(s));
}

// ---------------------------------------------------------------- 2. trace replay
struct TraceOp {
  enum Kind { Alloc, Free, UseOther } kind;
  int id;
  size_t bytes;
  int stream;  // 0 = compute, 1 = communication
};

size_t log_uniform(std::mt19937& rng, size_t lo, size_t hi) {
  std::uniform_real_distribution<double> u(std::log(double(lo)), std::log(double(hi)));
  return size_t(std::exp(u(rng)));
}

std::vector<TraceOp> make_trace(int steps, size_t& peak_live) {
  std::mt19937 rng(2024);
  std::vector<TraceOp> t;
  int next = 0;
  for (int w = 0; w < 40; ++w) t.push_back({TraceOp::Alloc, next++, log_uniform(rng, 1 << 20, 64 << 20), 0});
  std::vector<int> pending_grads;
  for (int step = 0; step < steps; ++step) {
    std::vector<std::vector<int>> acts;
    for (int layer = 0; layer < 48; ++layer) {  // forward
      acts.emplace_back();
      for (int k = 0; k < 3; ++k) {
        t.push_back({TraceOp::Alloc, next, log_uniform(rng, 64 << 10, 32 << 20), 0});
        acts.back().push_back(next++);
      }
      const int tmp = next++;  // workspace, dies at once
      t.push_back({TraceOp::Alloc, tmp, log_uniform(rng, 1 << 20, 8 << 20), 0});
      t.push_back({TraceOp::Free, tmp, 0, 0});
    }
    for (int layer = 47; layer >= 0; --layer) {  // backward
      for (int id : acts[layer]) t.push_back({TraceOp::Free, id, 0, 0});
      const int g = next++;
      t.push_back({TraceOp::Alloc, g, log_uniform(rng, 256 << 10, 16 << 20), 0});
      t.push_back({TraceOp::UseOther, g, 0, 1});  // all-reduce on the comm stream
      pending_grads.push_back(g);
      if (rng() % 4 == 0) {  // small temporaries during backward
        const int tmp = next++;
        t.push_back({TraceOp::Alloc, tmp, log_uniform(rng, 512, 512 << 10), 0});
        t.push_back({TraceOp::Free, tmp, 0, 0});
      }
    }
    for (int g : pending_grads) t.push_back({TraceOp::Free, g, 0, 0});  // optimizer step done
    pending_grads.clear();
  }
  // peak live bytes, from the trace itself
  std::unordered_map<int, size_t> sz;
  size_t live = 0;
  peak_live = 0;
  for (const auto& op : t) {
    if (op.kind == TraceOp::Alloc) {
      sz[op.id] = op.bytes;
      live += op.bytes;
      peak_live = std::max(peak_live, live);
    } else if (op.kind == TraceOp::Free) {
      live -= sz[op.id];
    }
  }
  return t;
}

void bench_trace() {
  const int steps = 30;
  size_t peak_live = 0;
  const auto trace = make_trace(steps, peak_live);
  cudaStream_t st[2];
  for (auto& s : st) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  std::fprintf(stderr, "\n[trace] %zu ops over %d steps, peak live %.1f MiB\n", trace.size(), steps,
               peak_live / 1048576.0);
  std::fprintf(stderr, "  %-16s %12s %18s %14s %10s\n", "backend", "ms/step", "peak reserved MiB", "fragmentation",
               "hit rate");
  for (auto* bn : kBackends) {
    auto b = make(bn);
    b->reset_peak();
    std::unordered_map<int, void*> ptr;
    const auto t0 = Clock::now();
    for (const auto& op : trace) {
      switch (op.kind) {
        case TraceOp::Alloc:
          ptr[op.id] = b->alloc(op.bytes, st[0]);
          CUDA_CHECK(cudaMemsetAsync(ptr[op.id], 0, 256, st[0]));  // touch it: real work on the stream
          break;
        case TraceOp::UseOther:
          b->used_on(ptr[op.id], st[0], st[1]);
          CUDA_CHECK(cudaMemsetAsync(ptr[op.id], 1, 256, st[1]));
          break;
        case TraceOp::Free:
          b->free(ptr[op.id], st[0]);
          ptr.erase(op.id);
          break;
      }
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const double ms_step = secs(t0, Clock::now()) / steps * 1e3;
    size_t reserved = b->reserved_peak();
    double hit = -1;
    if (auto* c = dynamic_cast<Caching*>(b.get())) hit = c->a.stats().hit_rate();
    const double frag = reserved ? 1.0 - double(peak_live) / reserved : 0.0;
    std::fprintf(stderr, "  %-16s %12.3f %18s %13s %10s\n", bn, ms_step,
                 reserved ? std::to_string(int(reserved / 1048576.0 + 0.5)).c_str() : "n/a",
                 reserved ? (std::to_string(int(frag * 1000 + 0.5) / 10.0).substr(0, 4) + "%").c_str() : "n/a",
                 hit >= 0 ? (std::to_string(int(hit * 1000 + 0.5) / 10.0).substr(0, 4) + "%").c_str() : "-");
    std::printf("{\"bench\":\"trace\",\"backend\":\"%s\",\"steps\":%d,\"ops\":%zu,\"ms_per_step\":%.4f,"
                "\"peak_live_bytes\":%zu,\"peak_reserved_bytes\":%zu,\"fragmentation_at_peak\":%.4f,\"hit_rate\":%.4f}\n",
                bn, steps, trace.size(), ms_step, peak_live, reserved, frag, hit);
    for (auto& [id, p] : ptr) b->free(p, st[0]);  // the weights
    b->trim();
  }
  for (auto& s : st) CUDA_CHECK(cudaStreamDestroy(s));
}

// ---------------------------------------------------------------- 3. threads
void bench_threads() {
  std::fprintf(stderr, "\n[threads] million alloc+free pairs per second, all threads together\n  %-8s", "threads");
  for (auto* b : kBackends) std::fprintf(stderr, " %16s", b);
  std::fprintf(stderr, "\n");
  for (int nt : {1, 2, 4, 8}) {
    std::fprintf(stderr, "  %-8d", nt);
    for (auto* bn : kBackends) {
      auto b = make(bn);
      const int ops = std::string(bn) == "cudaMalloc" ? 2000 : 50000;
      std::vector<cudaStream_t> streams(nt);
      for (auto& s : streams) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
      auto work = [&](int t) {
        std::mt19937 rng(t);
        std::vector<void*> mine;
        for (int i = 0; i < ops; ++i) {
          if (mine.size() < 16 && (mine.empty() || rng() % 2)) {
            mine.push_back(b->alloc(512 + rng() % (256 << 10), streams[t]));
          } else {
            const size_t k = rng() % mine.size();
            b->free(mine[k], streams[t]);
            mine[k] = mine.back();
            mine.pop_back();
          }
        }
        for (void* p : mine) b->free(p, streams[t]);
      };
      for (int t = 0; t < nt; ++t) work(t);  // warm the pools
      std::vector<std::thread> ts;
      const auto t0 = Clock::now();
      for (int t = 0; t < nt; ++t) ts.emplace_back(work, t);
      for (auto& th : ts) th.join();
      CUDA_CHECK(cudaDeviceSynchronize());
      // every op is either an alloc or a free; pairs = ops / 2 per thread, roughly
      const double mps = nt * ops / 2.0 / secs(t0, Clock::now()) / 1e6;
      std::fprintf(stderr, " %16.3f", mps);
      std::printf("{\"bench\":\"threads\",\"backend\":\"%s\",\"threads\":%d,\"mpairs_per_s\":%.4f}\n", bn, nt, mps);
      for (auto& s : streams) CUDA_CHECK(cudaStreamDestroy(s));
      b->trim();
    }
    std::fprintf(stderr, "\n");
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string which = "all";
  for (int i = 1; i < argc; ++i)
    if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) which = argv[++i];
  CUDA_CHECK(cudaSetDevice(0));
  CUDA_CHECK(cudaFree(nullptr));  // create the context outside any timing
  if (which == "micro" || which == "all") bench_micro();
  if (which == "trace" || which == "all") bench_trace();
  if (which == "threads" || which == "all") bench_threads();
  return 0;
}
