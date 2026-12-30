// Stream-aware caching allocator (M6). See include/joules/allocator.hpp.

#include "joules/allocator.hpp"

#include <algorithm>
#include <sstream>

#include "joules/check.hpp"

namespace joules {

namespace {
size_t round_up(size_t x, size_t m) { return (x + m - 1) / m * m; }
}  // namespace

bool CachingAllocator::BySizeAddr::operator()(const Block* a, const Block* b) const {
  if (a->stream != b->stream) return reinterpret_cast<uintptr_t>(a->stream) < reinterpret_cast<uintptr_t>(b->stream);
  if (a->size != b->size) return a->size < b->size;
  return reinterpret_cast<uintptr_t>(a->ptr) < reinterpret_cast<uintptr_t>(b->ptr);
}

CachingAllocator::~CachingAllocator() {
  // Live blocks at destruction are the caller's bug; their segments are freed anyway.
  cudaDeviceSynchronize();
  for (auto& [ev, b] : pending_) cudaEventDestroy(ev);
  for (cudaEvent_t ev : spare_events_) cudaEventDestroy(ev);
  for (Block* head : segment_heads_) {
    cudaFree(head->ptr);
    for (Block* b = head; b;) {
      Block* n = b->next;
      delete b;
      b = n;
    }
  }
}

CachingAllocator::Block* CachingAllocator::find_free(bool small, cudaStream_t stream, size_t size) {
  FreeSet& fs = pool(small);
  Block key;
  key.stream = stream;
  key.size = size;
  key.ptr = nullptr;
  auto it = fs.lower_bound(&key);
  if (it == fs.end() || (*it)->stream != stream) return nullptr;
  Block* b = *it;
  fs.erase(it);
  b->in_free_set = false;
  return b;
}

CachingAllocator::Block* CachingAllocator::new_segment(bool small, cudaStream_t stream, size_t seg_bytes) {
  auto try_malloc = [&](void** p) -> cudaError_t {
    if (reserve_limit_ && st_.reserved + seg_bytes > reserve_limit_) return cudaErrorMemoryAllocation;
    ++st_.cuda_malloc_calls;
    return cudaMalloc(p, seg_bytes);
  };
  void* p = nullptr;
  cudaError_t err = try_malloc(&p);
  if (err == cudaErrorMemoryAllocation) {
    cudaGetLastError();  // clear the error the failed call left behind
    process_events();
    release_free_segments();
    ++st_.oom_retries;
    err = try_malloc(&p);
    if (err == cudaErrorMemoryAllocation) {
      cudaGetLastError();
      std::ostringstream m;
      m << "CachingAllocator: out of memory allocating " << seg_bytes << " B (reserved " << st_.reserved
        << " B, allocated " << st_.allocated << " B, after releasing the cache)";
      throw OutOfMemory(m.str());
    }
  }
  CUDA_CHECK(err);
  auto* b = new Block;
  b->ptr = static_cast<char*>(p);
  b->size = seg_bytes;
  b->stream = stream;
  b->small = small;
  segment_heads_.insert(b);
  st_.reserved += seg_bytes;
  st_.peak_reserved = std::max(st_.peak_reserved, st_.reserved);
  ++st_.segments;
  return b;
}

void CachingAllocator::split(Block* b, size_t size) {
  const size_t rest = b->size - size;
  if (rest < (b->small ? kRound : kLargeSplitMin)) return;  // keep the slack inside the block
  auto* r = new Block;
  r->ptr = b->ptr + size;
  r->size = rest;
  r->stream = b->stream;
  r->small = b->small;
  r->prev = b;
  r->next = b->next;
  if (b->next) b->next->prev = r;
  b->next = r;
  b->size = size;
  r->in_free_set = true;
  pool(r->small).insert(r);
}

void* CachingAllocator::alloc(size_t bytes, cudaStream_t stream) {
  std::lock_guard<std::mutex> lk(mu_);
  process_events();
  const size_t size = round_up(std::max<size_t>(bytes, 1), kRound);
  const bool small = size <= kSmallMax;
  Block* b = find_free(small, stream, size);
  const bool hit = b != nullptr;
  if (!hit) b = new_segment(small, stream, small ? kSmallSegment : round_up(size, kLargeRound));  // may throw
  // counted only once the allocation has succeeded: a failed request owns no block
  ++st_.alloc_calls;
  if (hit) ++st_.cache_hits;
  split(b, size);
  b->allocated = true;
  b->requested = bytes;
  live_[b->ptr] = b;
  st_.allocated += b->size;
  st_.requested += bytes;
  st_.peak_allocated = std::max(st_.peak_allocated, st_.allocated);
  return b->ptr;
}

void CachingAllocator::free(void* ptr) {
  if (!ptr) return;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = live_.find(ptr);
  if (it == live_.end()) throw std::invalid_argument("CachingAllocator::free: pointer not allocated here");
  Block* b = it->second;
  live_.erase(it);
  ++st_.free_calls;
  b->allocated = false;
  st_.allocated -= b->size;
  st_.requested -= b->requested;
  b->requested = 0;
  if (b->other_streams.empty()) {
    return_block(b);  // safe at once: work on b->stream is ordered before its next user
    return;
  }
  // Used on other streams: the memory may still be read/written there. Hold it back
  // until an event recorded *now* on each of those streams has completed.
  ++st_.deferred_frees;
  for (cudaStream_t s : b->other_streams) {
    cudaEvent_t ev = get_event();
    CUDA_CHECK(cudaEventRecord(ev, s));
    ++b->pending_events;
    pending_.emplace_back(ev, b);
  }
  b->other_streams.clear();
}

void CachingAllocator::record_stream(void* ptr, cudaStream_t stream) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = live_.find(ptr);
  if (it == live_.end()) throw std::invalid_argument("CachingAllocator::record_stream: unknown pointer");
  if (stream != it->second->stream) it->second->other_streams.insert(stream);
}

void CachingAllocator::return_block(Block* b) {
  // merge with free neighbours (a neighbour still waiting on events is not free)
  auto mergeable = [](const Block* n) { return n && !n->allocated && n->pending_events == 0; };
  FreeSet& fs = pool(b->small);
  if (mergeable(b->next)) {
    Block* n = b->next;
    fs.erase(n);
    b->size += n->size;
    b->next = n->next;
    if (n->next) n->next->prev = b;
    delete n;
  }
  if (mergeable(b->prev)) {
    Block* p = b->prev;  // the lower block survives, so a segment's head never changes
    fs.erase(p);
    p->size += b->size;
    p->next = b->next;
    if (b->next) b->next->prev = p;
    delete b;
    b = p;
  }
  b->in_free_set = true;
  fs.insert(b);
}

void CachingAllocator::process_events() {
  for (auto it = pending_.begin(); it != pending_.end();) {
    const cudaError_t q = cudaEventQuery(it->first);
    if (q == cudaErrorNotReady) {
      cudaGetLastError();
      ++it;
      continue;
    }
    CUDA_CHECK(q);
    spare_events_.push_back(it->first);
    Block* b = it->second;
    it = pending_.erase(it);
    if (--b->pending_events == 0) return_block(b);
  }
}

void CachingAllocator::release_free_segments() {
  for (auto it = segment_heads_.begin(); it != segment_heads_.end();) {
    Block* h = *it;
    if (!h->allocated && h->pending_events == 0 && !h->prev && !h->next) {  // whole segment free
      pool(h->small).erase(h);
      CUDA_CHECK(cudaFree(h->ptr));
      ++st_.cuda_free_calls;
      st_.reserved -= h->size;
      --st_.segments;
      delete h;
      it = segment_heads_.erase(it);
    } else {
      ++it;
    }
  }
}

void CachingAllocator::empty_cache() {
  std::lock_guard<std::mutex> lk(mu_);
  process_events();
  release_free_segments();
}

cudaEvent_t CachingAllocator::get_event() {
  if (!spare_events_.empty()) {
    cudaEvent_t e = spare_events_.back();
    spare_events_.pop_back();
    return e;
  }
  cudaEvent_t e;
  CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  return e;
}

AllocStats CachingAllocator::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return st_;
}

void CachingAllocator::set_reserve_limit(size_t bytes) {
  std::lock_guard<std::mutex> lk(mu_);
  reserve_limit_ = bytes;
}

void CachingAllocator::check_invariants() const {
  std::lock_guard<std::mutex> lk(mu_);
  auto fail = [](const std::string& m) { throw std::logic_error("allocator invariant: " + m); };
  size_t reserved = 0, allocated = 0, free_blocks = 0;
  for (const Block* h : segment_heads_) {
    if (h->prev) fail("segment head has a prev");
    size_t seg = 0;
    for (const Block* b = h; b; b = b->next) {
      if (b->next && b->next->prev != b) fail("broken prev/next links");
      if (b->next && b->ptr + b->size != b->next->ptr) fail("blocks not contiguous");
      if (b->next && (b->next->stream != b->stream || b->next->small != b->small)) fail("mixed segment");
      if (b->size % kRound) fail("size not a multiple of 512");
      const bool is_free = !b->allocated && b->pending_events == 0;
      if (is_free != b->in_free_set) fail("free-set membership mismatch");
      if (is_free) {
        ++free_blocks;
        if (b->next && !b->next->allocated && b->next->pending_events == 0) fail("two adjacent free blocks");
      }
      if (b->allocated) {
        allocated += b->size;
        if (!live_.count(b->ptr)) fail("allocated block missing from live map");
      }
      seg += b->size;
    }
    reserved += seg;
  }
  if (reserved != st_.reserved) fail("reserved bytes mismatch");
  if (allocated != st_.allocated) fail("allocated bytes mismatch");
  if (segment_heads_.size() != st_.segments) fail("segment count mismatch");
  if (free_blocks != small_free_.size() + large_free_.size()) fail("free sets hold stale blocks");
  if (live_.size() != st_.alloc_calls - st_.free_calls) fail("live count mismatch");
}

}  // namespace joules
