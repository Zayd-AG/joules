// M6 allocator tests: split/merge invariants, stream safety (a deliberately racing
// kernel), OOM retry, stats accounting, and a multithreaded smoke test.
// Run under compute-sanitizer too (scripts/run_m6.sh).

#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <random>
#include <thread>
#include <vector>

#include "joules/allocator.hpp"
#include "joules/check.hpp"

using namespace joules;

namespace {
int failures = 0, passes = 0;
void expect(bool ok, const char* what) {
  ok ? ++passes : ++failures;
  std::printf("%-5s %s\n", ok ? "PASS" : "FAIL", what);
}

// Spins ~`ns` on the GPU, then copies src -> dst. While it spins, src must not be reused.
__global__ void slow_copy(const int* src, int* dst, int n, long long ns) {
  const long long t0 = clock64();
  // clock64 counts SM cycles; ~2.5 GHz -> ns * 2.5 cycles. Over-waiting is harmless.
  while (clock64() - t0 < ns * 3) {
  }
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
__global__ void fill(int* p, int n, int v) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = v;
}

void test_split_merge() {
  CachingAllocator a;
  void* p1 = a.alloc(1000, nullptr);   // 1024 B
  void* p2 = a.alloc(4096, nullptr);
  void* p3 = a.alloc(100000, nullptr);
  a.check_invariants();
  expect(a.stats().segments == 1, "three small allocs share one 2 MiB segment");
  expect(static_cast<char*>(p2) == static_cast<char*>(p1) + 1024 &&
             static_cast<char*>(p3) == static_cast<char*>(p2) + 4096,
         "blocks are carved contiguously, sizes rounded to 512 B");
  a.free(p2);
  a.check_invariants();
  void* p4 = a.alloc(2048, nullptr);  // best fit: the 4096 hole, not the big tail
  expect(p4 == p2, "best fit reuses the freed 4 KiB hole");
  a.free(p1);
  a.free(p4);
  a.free(p3);
  a.check_invariants();  // would throw if any two adjacent free blocks were left unmerged
  void* big = a.alloc(CachingAllocator::kSmallMax, nullptr);  // needs the merged space
  expect(big == p1 && a.stats().segments == 1, "freed blocks coalesce back into one segment");
  a.free(big);
  // large pool: 2.5 MiB -> 4 MiB segment, the 1.5 MiB tail is split off and serves the next
  // large request (1.25 MiB; note exactly 1 MiB would still be a *small* request)
  void* l1 = a.alloc(5 << 19, nullptr);
  void* l2 = a.alloc(5 << 18, nullptr);
  a.check_invariants();
  expect(static_cast<char*>(l2) == static_cast<char*>(l1) + (5 << 19), "large segment tail (>= 1 MiB) is split");
  a.free(l1);
  a.free(l2);
  a.empty_cache();
  a.check_invariants();
  expect(a.stats().reserved == 0 && a.stats().segments == 0, "empty_cache releases every free segment");
}

void test_reuse() {
  CachingAllocator a;
  void* p = a.alloc(64 << 10, nullptr);
  a.free(p);
  void* q = a.alloc(60 << 10, nullptr);
  const AllocStats s = a.stats();
  expect(q == p && s.cuda_malloc_calls == 1 && s.cache_hits == 1, "same-stream free -> immediate reuse, no cudaMalloc");
  a.free(q);
}

void test_stream_safety() {
  const int n = 1 << 20;  // 4 MiB of ints
  cudaStream_t s1, s2;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
  int* out = nullptr;
  CUDA_CHECK(cudaMalloc(&out, n * sizeof(int)));

  for (bool record : {true, false}) {
    CachingAllocator a;
    int* src = static_cast<int*>(a.alloc(n * sizeof(int), s1));
    fill<<<256, 256, 0, s1>>>(src, n, 7);
    cudaEvent_t ready;
    CUDA_CHECK(cudaEventCreate(&ready));
    CUDA_CHECK(cudaEventRecord(ready, s1));
    CUDA_CHECK(cudaStreamWaitEvent(s2, ready));
    slow_copy<<<256, 256, 0, s2>>>(src, out, n, 50'000'000);  // s2 reads src after ~50 ms
    if (record) a.record_stream(src, s2);
    a.free(src);
    // Reallocate on s1 and overwrite: races with the copy on s2 unless the block is held back.
    int* again = static_cast<int*>(a.alloc(n * sizeof(int), s1));
    fill<<<256, 256, 0, s1>>>(again, n, -1);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int> h(n);
    CUDA_CHECK(cudaMemcpy(h.data(), out, n * sizeof(int), cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (int v : h) bad += v != 7;
    if (record) {
      expect(again != src && bad == 0, "record_stream: block held back while s2 uses it, copy uncorrupted");
      void* third = a.alloc(n * sizeof(int), s1);  // events done now -> the block is back
      expect(third == src && a.stats().deferred_frees == 1, "held-back block returns once s2's event completes");
      a.free(third);
      a.free(again);
    } else {
      // negative control: shows the test can detect the race it guards against
      std::printf("      (control without record_stream: reused=%s, corrupted %zu of %d values)\n",
                  again == src ? "yes" : "no", bad, n);
      if (std::getenv("JOULES_UNDER_SANITIZER")) {
        // compute-sanitizer serializes kernels across streams, so the race can't happen
        // there: only check that the block was reused, which is what makes the race possible
        expect(again == src, "control (under sanitizer): without record_stream the block is reused at once");
      } else {
        expect(again == src && bad > 0, "control: without record_stream the block is reused and the copy corrupted");
      }
      a.free(again);
    }
    a.check_invariants();
    CUDA_CHECK(cudaEventDestroy(ready));
  }
  CUDA_CHECK(cudaFree(out));
  CUDA_CHECK(cudaStreamDestroy(s1));
  CUDA_CHECK(cudaStreamDestroy(s2));
}

void test_oom_retry() {
  cudaStream_t s2;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
  CachingAllocator a;
  a.set_reserve_limit(6 << 20);
  void* p = a.alloc(4 << 20, nullptr);
  a.free(p);  // cached, 4 MiB reserved
  // A different stream can't reuse it, and a second 4 MiB segment would pass the 6 MiB limit:
  // the allocator must release the cache and retry.
  void* q = a.alloc(4 << 20, s2);
  AllocStats st = a.stats();
  expect(q && st.oom_retries == 1 && st.segments == 1 && st.reserved == (4u << 20),
         "OOM: cached segment released, retry succeeds");
  bool threw = false;
  try {
    a.alloc(4 << 20, s2);  // q is live: nothing to release
  } catch (const OutOfMemory&) {
    threw = true;
  }
  expect(threw, "OOM with nothing cached throws OutOfMemory");
  a.check_invariants();
  a.free(q);
  // and a real device OOM: far more than the GPU has
  CachingAllocator b;
  threw = false;
  try {
    b.alloc(size_t(1) << 40, nullptr);
  } catch (const OutOfMemory&) {
    threw = true;
  }
  expect(threw && b.stats().oom_retries == 1, "real cudaMalloc failure -> one retry, then OutOfMemory");
  CUDA_CHECK(cudaGetLastError());  // the failed cudaMalloc must not leave a sticky error behind
  CUDA_CHECK(cudaStreamDestroy(s2));
}

void test_stats_random() {
  CachingAllocator a;
  std::mt19937 rng(42);
  std::vector<cudaStream_t> streams(3);
  for (auto& s : streams) CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  std::map<void*, size_t> live;  // ptr -> requested bytes
  size_t want_requested = 0;
  bool ok = true;
  for (int i = 0; i < 4000; ++i) {
    if (live.empty() || rng() % 100 < 55) {
      const int cls = rng() % 10;
      size_t sz = cls < 6 ? 1 + rng() % 8192 : cls < 9 ? 1 + rng() % (1 << 20) : (1 << 20) + rng() % (32 << 20);
      void* p = a.alloc(sz, streams[rng() % 3]);
      live[p] = sz;
      want_requested += sz;
    } else {
      auto it = live.begin();
      std::advance(it, rng() % live.size());
      want_requested -= it->second;
      a.free(it->first);
      live.erase(it);
    }
    if (i % 50 == 0) {
      try {
        a.check_invariants();
      } catch (const std::exception& e) {
        std::printf("      %s at op %d\n", e.what(), i);
        ok = false;
        break;
      }
      ok = ok && a.stats().requested == want_requested;
    }
  }
  const AllocStats s = a.stats();
  std::printf("      after 4000 random ops: %zu live, hit rate %.1f%%, %zu segments, fragmentation %.1f%%\n",
              live.size(), s.hit_rate() * 100, s.segments, s.fragmentation() * 100);
  expect(ok, "random alloc/free on 3 streams: invariants and byte counts hold throughout");
  for (auto& [p, _] : live) a.free(p);
  a.empty_cache();
  const AllocStats e = a.stats();
  expect(e.allocated == 0 && e.requested == 0 && e.reserved == 0 && e.cuda_malloc_calls == e.cuda_free_calls,
         "after freeing everything: 0 allocated, 0 reserved, every cudaMalloc matched by a cudaFree");
  for (auto& s : streams) CUDA_CHECK(cudaStreamDestroy(s));
}

void test_threads() {
  CachingAllocator a;
  std::atomic<int> errors{0};
  std::vector<std::thread> ts;
  for (int t = 0; t < 8; ++t)
    ts.emplace_back([&, t] {
      cudaStream_t s;
      CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
      std::mt19937 rng(t);
      std::vector<void*> mine;
      for (int i = 0; i < 5000; ++i) {
        if (mine.size() < 16 && (mine.empty() || rng() % 2)) {
          mine.push_back(a.alloc(512 + rng() % (256 << 10), s));
        } else {
          const size_t k = rng() % mine.size();
          a.free(mine[k]);
          mine[k] = mine.back();
          mine.pop_back();
        }
      }
      for (void* p : mine) a.free(p);
      CUDA_CHECK(cudaStreamSynchronize(s));
      CUDA_CHECK(cudaStreamDestroy(s));
    });
  for (auto& th : ts) th.join();
  try {
    a.check_invariants();
  } catch (...) {
    ++errors;
  }
  expect(errors == 0 && a.stats().allocated == 0, "8 threads x 5000 ops, own streams: consistent afterwards");
}

}  // namespace

int main() {
  CUDA_CHECK(cudaSetDevice(0));
  test_split_merge();
  test_reuse();
  test_stream_safety();
  test_oom_retry();
  test_stats_random();
  test_threads();
  std::printf("\n%s (%d passed, %d failed)\n", failures ? "FAILED" : "ALL PASSED", passes, failures);
  return failures ? 1 : 0;
}
