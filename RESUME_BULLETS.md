# Joules — resume entry

Every number here comes from `results/` and was measured on one RTX 5070 Ti with the native sm_120 build.

## Short version (fits a one-page resume)

**Joules — energy-aware CUDA autotuner & GPU allocator** · C++17, CUDA, PTX, NVML, Nsight Compute, Python/scikit-learn · *github link*
- Built a C++/CUDA autotuner that measures per-kernel energy via NVML and tunes 117 GEMM configs across 6 emulated Jetson-style power modes; showed that tuning for speed alone wastes 12–15% energy whenever the GPU runs below its power cap.
- Hand-optimized FP32 SGEMM from 1.2% to 85.7% of cuBLAS (26.9 TFLOP/s) and wrote a tensor-core HGEMM (inline-PTX `mma.sync`/`ldmatrix`/`cp.async`) at 84% of cuBLAS, profiling each step with Nsight Compute.
- Wrote a FlashAttention-2-style fused attention kernel (6.7× faster, 6.3× less energy than unfused) and measured a Llama-7B layer's energy per token across power modes: 27% less at a 2 GHz clock cap.
- Implemented a thread-safe, stream-aware caching GPU allocator (best-fit split/coalesce, event-deferred cross-stream frees, OOM retry): 7× faster than `cudaMallocAsync` per call, clean under compute-sanitizer memcheck/racecheck/synccheck.

## Longer variants (pick per application)

- **Learned cost model:** Trained a gradient-boosted-tree cost model on compiled-kernel features and power-mode knobs to predict energy per FLOP. It ranks configs in unseen power modes with Spearman ρ = 0.94 and picks within 0.6% of the optimum. Model-guided search reached within 1% of the best config using 3.4× fewer measurements than random search.
- **Debugging and measurement rigor:** Found that every early build shipped compute_75 PTX JIT-compiled by the driver; JIT register allocation (141 vs 111 registers) had halved one kernel's speed. Fixed the build, re-measured all results, and corrected an earlier conclusion: an ablation showed block swizzling, not bank-conflict removal, gave most of the 11% gain. Also caught power under-reads of up to 21% in short windows, and a 2× inflated tensor-core peak caused by dead-code elimination.
- **Roofline analysis:** Built measured roofline ceilings (818 GB/s, 46.9 TFLOP/s FP32, 101 TFLOP/s FP16 tensor) from microbenchmarks. A reduction kernel reaches 100% of DRAM bandwidth with 23% less energy than an equally fast variant, and register-cached online softmax hits 93% of the roof.
- **Allocator trade-off:** Benchmarked the allocator against `cudaMalloc`/`cudaMallocAsync` on a synthetic 2-stream training trace: 53× faster than `cudaMalloc`, but `cudaMallocAsync` wins (0.95 vs 1.25 ms/step, 2% vs 15.6% fragmentation) because stream-ordered reuse beats event-deferred frees. Documented the cause and the fixes.

## Talking points this prepares
- **GPU performance:** coalescing; shared-memory bank conflicts; occupancy vs register pressure; tiling and swizzling for L2 reuse; tensor-core fragment layouts.
- **Power and efficiency:** roofline analysis; DVFS and the race-to-idle trade-off; why power caps hide energy differences between configs.
- **Measurement:** NVML sampling resolution; warmup and variance; throttling detection.
- **Concurrency and memory:** CUDA streams and events; allocator fragmentation; lock contention.
- **ML:** learned cost models, as in TVM.
