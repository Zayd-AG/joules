#pragma once
// Stream-aware caching device allocator (M6, SPEC 3.6). The same design family as
// PyTorch's CUDACachingAllocator, written from the spec:
//
//  - sizes round up to 512 B; requests <= 1 MiB come from a small pool that carves 2 MiB
//    segments, larger ones from a large pool (segments rounded to 2 MiB)
//  - free blocks live in best-fit sets ordered by (stream, size, address), one per pool
//  - a block is split when the remainder is >= 512 B (small) / >= 1 MiB (large); on free it
//    merges with free neighbours in its segment (blocks form a doubly linked list)
//  - a block is reused at once on its own stream; if record_stream() put it on other streams,
//    free() records an event on each and the block returns to the pool only once all have
//    completed (polled on every alloc)
//  - a failed cudaMalloc releases every cached free segment and retries once, then throws
//  - one mutex around everything
//
// Not thread-safe across allocator instances sharing memory (there is no sharing).

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <cuda_runtime.h>

namespace joules {

struct AllocStats {
  size_t allocated = 0;        // bytes in live blocks (after 512 B rounding)
  size_t requested = 0;        // bytes the callers asked for
  size_t reserved = 0;         // bytes in cudaMalloc'd segments
  size_t peak_allocated = 0, peak_reserved = 0;
  size_t segments = 0;
  uint64_t alloc_calls = 0, free_calls = 0;
  uint64_t cache_hits = 0;     // allocs served without cudaMalloc
  uint64_t cuda_malloc_calls = 0, cuda_free_calls = 0;
  uint64_t oom_retries = 0;    // cudaMalloc failures recovered by releasing the cache
  uint64_t deferred_frees = 0; // frees held back by cross-stream events
  double hit_rate() const { return alloc_calls ? double(cache_hits) / alloc_calls : 0.0; }
  // 1 - allocated / reserved: share of reserved memory not holding live data
  double fragmentation() const { return reserved ? 1.0 - double(allocated) / reserved : 0.0; }
};

struct OutOfMemory : std::runtime_error {
  using std::runtime_error::runtime_error;
};

class CachingAllocator {
 public:
  static constexpr size_t kRound = 512;
  static constexpr size_t kSmallMax = size_t(1) << 20;  // 1 MiB
  static constexpr size_t kSmallSegment = size_t(2) << 20;
  static constexpr size_t kLargeRound = size_t(2) << 20;
  static constexpr size_t kLargeSplitMin = size_t(1) << 20;

  CachingAllocator() = default;
  ~CachingAllocator();
  CachingAllocator(const CachingAllocator&) = delete;
  CachingAllocator& operator=(const CachingAllocator&) = delete;

  void* alloc(size_t bytes, cudaStream_t stream);
  void free(void* ptr);
  // ptr will also be used on `stream` (besides the one it was allocated on)
  void record_stream(void* ptr, cudaStream_t stream);
  // Release every cached segment that has no live block.
  void empty_cache();
  AllocStats stats() const;

  // ---- for tests
  // Pretend cudaMalloc fails once reserved bytes would exceed `bytes` (0 = no limit).
  void set_reserve_limit(size_t bytes);
  // Throws std::logic_error describing the first violated invariant.
  void check_invariants() const;

 private:
  struct Block;
  struct BySizeAddr {
    bool operator()(const Block* a, const Block* b) const;
  };
  using FreeSet = std::set<Block*, BySizeAddr>;

  struct Block {
    char* ptr = nullptr;
    size_t size = 0;
    size_t requested = 0;
    cudaStream_t stream = nullptr;
    bool small = false;
    bool allocated = false;
    bool in_free_set = false;
    int pending_events = 0;
    Block* prev = nullptr;  // neighbours in the same segment
    Block* next = nullptr;
    std::unordered_set<cudaStream_t> other_streams;
  };

  FreeSet& pool(bool small) { return small ? small_free_ : large_free_; }
  Block* find_free(bool small, cudaStream_t stream, size_t size);
  Block* new_segment(bool small, cudaStream_t stream, size_t seg_bytes);
  void split(Block* b, size_t size);
  void return_block(Block* b);  // put a no-longer-used block back, merging neighbours
  void process_events();
  void release_free_segments();
  cudaEvent_t get_event();

  mutable std::mutex mu_;
  FreeSet small_free_, large_free_;
  std::unordered_map<void*, Block*> live_;
  std::unordered_set<Block*> segment_heads_;
  std::deque<std::pair<cudaEvent_t, Block*>> pending_;
  std::vector<cudaEvent_t> spare_events_;
  AllocStats st_;
  size_t reserve_limit_ = 0;
};

}  // namespace joules
