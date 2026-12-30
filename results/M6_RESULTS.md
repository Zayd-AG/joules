# M6 results — a stream-aware caching GPU allocator

**What it is:** `joules::CachingAllocator` (`include/joules/allocator.hpp`, `src/allocator.cpp`), a device-memory allocator in the style of PyTorch's CUDA caching allocator. `cudaMalloc` and `cudaFree` cost hundreds of microseconds and synchronize the device, so frameworks keep freed memory in a cache and hand it out again.

**Setup:** RTX 5070 Ti, CUDA 13.3, WSL2, native sm_120 build. **Raw data:** `m6_tests.txt`, `m6_sanitizer.txt`, `m6_alloc_bench.jsonl` / `.log`. **Reproduce:** `scripts/build_m6.sh`, then `scripts/run_m6.sh`.

## Design

- **Two pools.** Requests are rounded up to 512 B. Small requests (≤ 1 MiB) are carved from 2 MiB segments; large ones get their own segment rounded up to 2 MiB. Keeping them apart stops small, short-lived buffers from pinning large segments.
- **Best fit.** Free blocks sit in a `std::set` ordered by (stream, size, address); a lookup is one `lower_bound`. A block much bigger than the request is split, and the remainder goes back into the set (large blocks only split off remainders ≥ 1 MiB).
- **Coalescing.** Each segment's blocks form a doubly linked list in address order. A freed block merges with free neighbours, and the lower block always survives the merge, so a segment's head never changes.
- **Stream safety.** A block belongs to the stream it was allocated on and is reused only there, so kernels on that stream see it in order. If another stream also uses it, `record_stream(ptr, other)` makes the free *deferred*: an event is recorded on each other stream, and the block returns to the cache only once every event has completed. Events are pooled and reused, and pending ones are polled on each allocation.
- **Out of memory.** If `cudaMalloc` fails, the allocator releases every fully free cached segment and retries once, then throws `joules::OutOfMemory`.
- **Thread safety.** One mutex around all state.
- **Statistics:** bytes allocated, requested and reserved (current and peak), segment count, cache hits, `cudaMalloc`/`cudaFree` calls, OOM retries, deferred frees; hit rate and fragmentation (1 − allocated/reserved). `check_invariants()` walks every segment and cross-checks the lists, the free set and the counters.

## Correctness: 16/16 tests, clean under all three sanitizers

| test | what it checks |
|---|---|
| split / merge | three small allocs share one 2 MiB segment; blocks are carved contiguously and rounded to 512 B; best fit reuses a freed 4 KiB hole; frees coalesce back into one block; a large segment's tail is split off and served to the next large request; `empty_cache` returns every free segment |
| reuse | a same-stream free is reused at once, with no new `cudaMalloc` |
| **stream safety** | a slow kernel on stream 2 reads a block while stream 1 frees it and allocates again. With `record_stream` the block is held back, the copy is intact, and the block returns once stream 2's event completes. **Negative control without `record_stream`: the block is reused at once and all 1,048,576 values of the copy are corrupted.** |
| out of memory | with a 6 MiB reserve limit, a cached segment is released and the retry succeeds; with nothing cached it throws; a real 1 TiB `cudaMalloc` failure gets one retry, then `OutOfMemory` |
| random stress | 4,000 random alloc/free ops on 3 streams with invariants checked after every op; after freeing everything: 0 allocated, 0 reserved, every `cudaMalloc` matched by a `cudaFree` |
| threads | 8 threads × 5,000 ops, each on its own stream; consistent afterwards |

**compute-sanitizer:** memcheck (`--leak-check full`) 0 errors, 0 bytes leaked; racecheck 0 hazards; synccheck 0 errors. Under the sanitizer, kernels on different streams are serialized, so the negative control cannot corrupt data there. In that mode it only checks that the block is reused immediately, the condition that makes the race possible (`JOULES_UNDER_SANITIZER=1`, set by `run_m6.sh`).

**Bugs the tests found:**
1. A failed allocation still incremented the allocation counter, so the invariant check reported a live-count mismatch after the OOM test. Fixed: count only after the segment is obtained.
2. The large-split test asked for exactly 1 MiB, which the allocator correctly treats as a *small* request, so it never exercised the large pool. Fixed the test (2.5 MiB + 1.25 MiB).

## Performance vs `cudaMalloc` and `cudaMallocAsync`

Baselines: plain `cudaMalloc`/`cudaFree`, and CUDA's built-in stream-ordered pool (`cudaMallocAsync` on the default memory pool, release threshold set to unlimited so it also caches; cross-stream frees wait on an event).

### 1. One alloc + free pair (median of 5 runs, after warmup)

| size | ours | cudaMallocAsync | cudaMalloc |
|---|---|---|---|
| 512 B | **49 ns** | 338 ns | 282 µs |
| 64 KiB | **48 ns** | 334 ns | 304 µs |
| 4 MiB | **36 ns** | 338 ns | 325 µs |
| 64 MiB | **36 ns** | 335 ns | 1.02 ms |

A cache hit costs one mutex, a set lookup and some pointer updates: **about 7× faster than `cudaMallocAsync`**, which goes through the driver on every call, and 6,000–28,000× faster than `cudaMalloc`.

### 2. A synthetic training trace (the realistic test)

30 steps of a 48-layer model on two streams: 40 long-lived weights; a forward pass that stacks activations and frees temporaries; a backward pass that frees activations in reverse while producing gradients that a second "communication" stream also uses (an all-reduce); gradients freed at the optimizer step. 16,618 operations, 1,506 MiB live at peak, and a 256 B memset into every allocation so the GPU really touches the memory. Seed 2024.

| backend | ms per step | peak reserved | fragmentation at peak | cache hit rate |
|---|---|---|---|---|
| ours | 1.25 | 1,784 MiB | 15.6% | 98.4% |
| **cudaMallocAsync** | **0.95** | **1,536 MiB** | **2.0%** | — |
| cudaMalloc | 65.9 | — | — | — |

**`cudaMallocAsync` wins this test**, by 24% in time and with 248 MiB less memory reserved. Ours is 53× faster than plain `cudaMalloc`. Two reasons, both architectural:
- **Deferred frees hold memory longer.** Every gradient is used on the communication stream, so its free waits for an event to complete before the block can be reused. `cudaMallocAsync` instead makes the freeing stream *wait* for the other stream, which keeps the memory reusable in stream order straight away. Blocks waiting on events count as reserved but not allocated, which is part of our 15.6%.
- **Rounding and splitting granularity.** Large requests round up to 2 MiB and leave unsplit remainders under 1 MiB, so many mid-sized activations waste part of a segment. `cudaMallocAsync` manages physical memory below the virtual-address level and can pack more tightly.

The extra time most likely comes from polling: every allocation queries *all* pending events, and the backward pass keeps many gradients pending. This was not profiled. The obvious fixes are to poll only the oldest event per stream, and to replace deferral with `cudaStreamWaitEvent` when the caller allows it.

### 3. Many threads (million pairs per second, all threads together)

| threads | ours | cudaMallocAsync | cudaMalloc |
|---|---|---|---|
| 1 | **6.6** | 1.8 | 0.05 |
| 2 | **4.5** | 0.44 | 0.13 |
| 4 | **1.7** | 0.38 | 0.15 |
| 8 | **0.93** | 0.30 | 0.17 |

Ours stays 3–10× ahead of `cudaMallocAsync`, but **total throughput falls as threads are added**: every thread contends for one mutex, and 8 threads get 7× less done than 1. `cudaMallocAsync` also loses throughput as threads are added, so the driver serializes too. The fix is per-stream (or per-thread) pools with their own locks, falling back to a shared pool only on a miss. The spec lists it as a stretch goal.

## Takeaways
- A cache in front of `cudaMalloc` is essential: 53× faster on a training-like workload.
- A hand-written caching allocator beats CUDA's built-in pool on raw call cost, but **the built-in pool wins on the realistic multi-stream trace**, in both time and memory. The deciding factor is the cross-stream policy: deferring frees on events is simple and safe, but it holds memory longer than stream-ordered reuse. This matches why PyTorch added a `cudaMallocAsync` backend.
- Correctness here hinges on stream semantics. The negative control is what makes the stream-safety test convincing: it shows the exact corruption that `record_stream` prevents.

## Next steps
- Poll events per stream (oldest first), and offer stream-ordered reuse via `cudaStreamWaitEvent` as an alternative to deferral.
- Per-stream pools to remove the global lock.
- Finer large-pool rounding (e.g. 512 KiB above 2 MiB) and a size-class cap on splitting, then re-measure fragmentation on the trace.
- Plug the allocator into the M5 transformer layer, so the layer's buffers come from it.
