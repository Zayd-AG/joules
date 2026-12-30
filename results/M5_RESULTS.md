# M5 results — AI workloads: reduction, softmax, tensor cores, attention, a transformer layer

**Setup:** RTX 5070 Ti (sm_120, 70 SMs, 48 MiB L2, 16 GB), CUDA 13.3, WSL2, native sm_120 build. Every workload was measured in all six M4 power modes in one sweep (`scripts/set_mode.ps1 -Sweep` → `scripts/run_mode_all.sh`). Same protocol as M3/M4 (1.0 s warmup, median of trials, CV reported). 0% background GPU use and no thermal throttling in every mode; the memory clock stayed at 13.8 GHz in every mode.

**Code:** `src/kernels/{reduce,softmax,peak,hgemm,attention,layer}.cu`, `src/kernels/mma_ptx.cuh`, driver `apps/joules_ops.cpp`.
**Raw data:** `m5_<op>_<mode>.jsonl/.log` for op ∈ {reduce, softmax, hgemm, attn, layer}, `m5_peak.jsonl`, `m5_jit_vs_native.jsonl`, `m5_ncu_{jit,native}_*.csv`.
**Tables and plots:** `m5_roofline.md` + `m5_roofline.svg` (`scripts/plot_roofline.py`), `m5_modes.md` + `m5_energy_per_token.svg` (`scripts/m5_modes.py`).
**Correctness:** `tests/test_ops.cpp` on the native build (`m5_correctness.txt`): 197 passed, 0 failed, 11 skipped (unsupported shapes), against CPU double-precision references and against cuBLAS. Every tensor-core HGEMM variant matches cuBLAS at 4096³ with zero measured error.

## Headline

| workload (300 W) | ours | baseline | result |
|---|---|---|---|
| reduction, 2^26 floats | r4 grid-stride: 817 GB/s, 60 mJ | r3 shuffle tree: 812 GB/s, 78 mJ | same speed, **23% less energy** |
| softmax, 8192×4096 | s3 register-cached: 759 GB/s, 66 mJ | s2 online: 583 GB/s, 94 mJ | 1.3× faster, **30% less energy**; 5× less than naive |
| FP16 GEMM, 4096³ (tensor cores) | 78.0 TFLOP/s, 441 mJ | cuBLAS 93.2 TFLOP/s, 431 mJ | **84% of cuBLAS**, 2.5% more energy |
| causal attention, 32 heads × S=4096, d=128 | fused (FlashAttention-2 style): 1.98 ms, 0.53 J | unfused cuBLAS + softmax: 13.4 ms, 3.34 J | **6.7× faster, 6.3× less energy** |
| Llama-7B layer, 2048-token prefill | 1.31 mJ/token (cuBLAS GEMMs + our attention) | 1.61 mJ/token (cuBLAS + unfused attention) | **18% less energy per token** |
| same layer at 2000 MHz | **0.96 mJ/token** | 1.31 at 300 W | **27% less energy**, 39% slower |

## Finding 0: every build before M5 was JIT-compiled for the wrong GPU

Writing the tensor-core kernel exposed it: `cp.async` failed to compile with "requires sm_80", on an sm_120 GPU. `CMakeLists.txt` set `CMAKE_CUDA_ARCHITECTURES` *after* `project()`, which had already defaulted it to nvcc's 75, so the old `if(NOT DEFINED …)` never fired. Every kernel since M1 shipped as compute_75 PTX that the driver JIT-compiled at load time. The fix moves the block above `project()`; the tuner's cache key now includes the build tag (`_sm120`), so JIT-era and native results can't mix.

A controlled comparison (`scripts/jit_vs_native.sh`: same source, built both ways, same session):

| kernel, 4096³ | JIT GFLOP/s | native GFLOP/s | registers JIT → native | occupancy JIT → native |
|---|---|---|---|---|
| v3 | 6,833 | 11,212 (+64%) | — | — |
| v4 | 10,051 | 8,963 (−11%) | 156 → 128 | 17% → 32% |
| v5 | 11,905 | **24,504 (2.06×)** | **141 → 111** | **17% → 32%** |
| v5b | 27,383 | 27,278 | 128 → 127 | 32% → 32% |
| cuBLAS | 31,798 | 31,765 | (precompiled SASS, unaffected) | — |

The JIT allocated 141 registers to v5, which allowed one block per SM instead of two; FMA-pipe utilization was 27% instead of 59%. Shared-memory bank conflicts were identical in both builds. Consequences, all corrected in the rewritten reports:
- **M2:** v5 met the ≥ 50% target (76.9%), not missed it (37%).
- **M3:** v5b's advantage over v5 is 11%, not 2.3×, and comes almost entirely from the block swizzle, not from removing bank conflicts. The first report's attribution was confounded by occupancy.
- **M3b/M4:** retrained and re-swept; conclusions held, and the M4 result got stronger.

All M1–M4 results were re-measured in this sweep; the JIT-era files are frozen in `jit_build/`. **Lesson:** check `cuobjdump --list-elf` (or `flags.make`) for the real target before trusting any number; the sweep script now refuses to run on a non-sm_120 build.

## Measured ceilings (300 W)

| ceiling | measured | kernel |
|---|---|---|
| DRAM read | **818 GB/s** | `peak_read`: float4 read of 512 MB |
| DRAM copy | 744 GB/s | `peak_copy` |
| FP32 FMA | **46.9 TFLOP/s** | `peak_fp32`: 8 independent FMA chains per thread |
| FP16 tensor core, FP32 accumulate | **101.3 TFLOP/s** | `peak_fp16_tc`: WMMA 16×16×16, 4 accumulators |

**Benchmark pitfall:** the first tensor-core peak read 204 TFLOP/s, twice the plausible figure. The SASS showed why: the kernel only stored `acc.x[0]`, so the compiler deleted the HMMAs that fed the other fragment elements and half of the "work" never ran. Summing every accumulator element fixed it. The fixed loop draws only **99 W** at 101 TFLOP/s: tensor-core math on register-resident data is cheap; moving data is what costs power.

Ridge points: FP32 57 FLOP/B; tensor cores 124 FLOP/B.

## 1. Reduction (2^26 floats, 256 MB)

| variant | GB/s | energy | avg W |
|---|---|---|---|
| r0 interleaved (divergent) | 405 | 142 mJ | 214 |
| r1 sequential addressing | 404 | 133 mJ | 200 |
| r2 first add during load | 754 | 84 mJ | 235 |
| r3 warp shuffles (multi-pass) | 809 | 79 mJ | 239 |
| **r4 grid-stride, float4, one pass** | **817** (100% of the read roof) | **60 mJ** | **184** |

(Block size 256; 128 and 512 in `m5_reduce_max.jsonl`.)

r0 → r2 is the classic ladder: halving idle threads doubles bandwidth. **r3 and r4 run at the same speed, at the DRAM roof, but r4 uses 23% less energy and draws 55 W less.** r3 launches one block per 512 elements, writes partial sums and needs a second pass; r4 launches only 8 blocks per SM, each streaming many float4s and finishing with one atomic. Both saturate DRAM, so the difference is the extra work around the loads: block scheduling, the second kernel and partial-sum traffic. **For a memory-bound kernel, "fastest" is not the end of tuning: once at the roof, the remaining lever is how much power you burn getting there.** The r4 configs (block 128–512, 2–8 float4s per thread) are all within 0.4% of each other.

## 2. Softmax (rows × cols, FP32)

| variant | 8192×4096: GB/s | energy | 4096×1024: GB/s |
|---|---|---|---|
| s0 naive (thread per row, 3 kernels) | 134 | 327 mJ | 79 |
| s1 warp per row, 3 passes | 567 | 97 mJ | 1,655 |
| s2 online softmax (max and sum in one pass) | 583 | 94 mJ | 1,677 |
| **s3 online + row cached in registers** | **759** (93% of roof) | **66 mJ** | **2,157** |

- **s2's online softmax saves a pass but barely helps** (3%): the second read of each row mostly hits in L2.
- **s3 reads each row from DRAM exactly once** (float4, held in registers: up to 4096 columns), cutting memory traffic from about 3 reads to 1 read + 1 write: 1.3× faster and 30% less energy than s2.
- At 4096×1024 (16 MB) the whole input fits in the 48 MiB L2, so the "bandwidth" (2.16 TB/s) exceeds DRAM's 818 GB/s.
- The best warps-per-block setting changes with the power mode (8 at `max`, 1 when clock-locked), but the spread is under 1%.

## 3. Tensor-core GEMM (FP16 in, FP32 accumulate, 4096³)

`hgemm_v6`: raw PTX `mma.sync.m16n8k16`, `ldmatrix.x4` (`.trans` for B), a 3–4 stage `cp.async` pipeline with 16-byte copies, shared-memory rows padded by 8 halves, block swizzle (group 8). Each warp computes a 64×64 (or 64×32) tile from 16×8 MMA fragments.

| kernel | TFLOP/s | % cuBLAS | energy | avg W |
|---|---|---|---|---|
| v6a: WMMA, operands from global memory | 45.4 | 49% | 843 mJ | 279 |
| v6, 64×64 block, 4 stages | 64.4 | 69% | 640 mJ | 300 |
| v6, 128×128, warp 64×64, 3 stages | 75.9 | 81% | 483 mJ | 267 |
| **v6, 128×256, warp 64×64, 3 stages** | **78.0** | **84%** | **441 mJ** | **250** |
| cuBLAS (`cublasGemmEx`, FP32 compute) | 93.2 | 100% | 431 mJ | 292 |

- **Shared-memory staging with `cp.async` + `ldmatrix` is worth 1.7× over WMMA from global memory.**
- **Bigger tiles save energy beyond their speed:** 128×256 is 3% faster than 128×128 but uses 9% less energy and draws 17 W less, because each byte fetched feeds more MMAs. The same pattern M4 found for FP32 tiles.
- **Against cuBLAS:** 84% of the speed and 1–12% more energy across the six modes (2.5% at 300 W). cuBLAS's kernel draws more power but finishes sooner; in clock-locked modes the gap narrows to 0.8–2.6%. (An earlier draft said ours used slightly *less* energy than cuBLAS; the full sweep doesn't support that.)
- 77% of the measured tensor peak. The likely next steps are a 4-stage pipeline at 128×256 and a warp-specialized producer/consumer split.

## 4. Fused attention (FlashAttention-2 style)

`attn_flash<D>`: one block of 4 warps per 64 query rows; K and V tiles of 64 rows are streamed through shared memory; S = QKᵀ and O += PV both run on `mma.sync`. Online softmax in base 2: the running max and sum are rescaled by `exp2(m_old − m_new)`, and P is re-packed from the S accumulator registers straight into the A fragments of the PV MMA (the C layout of one MMA is half of the A layout of the next), so **the S×S score matrix never exists in memory**. Causal: tiles above the diagonal are skipped, and the heaviest query blocks launch first.

32 heads (BH = 32), d = 128, causal, FP16:

| S | flash: time / energy / TFLOP/s | unfused (cuBLAS QKᵀ → softmax → cuBLAS PV): time / energy | speed-up | energy saved |
|---|---|---|---|---|
| 1024 | 0.158 ms / 35 mJ / 54.4 | 0.669 ms / 189 mJ | 4.2× | 5.3× |
| 2048 | 0.545 ms / 142 mJ / 63.1 | 2.80 ms / 767 mJ | 5.1× | 5.4× |
| 4096 | 1.98 ms / 534 mJ / 69.3 | 13.4 ms / 3,341 mJ | **6.7×** | **6.3×** |

The unfused version writes and re-reads a 32 × S × S score matrix (2.1 GB of FP32 scores plus 1 GB of FP16 probabilities at S = 4096), so it gets slower relative to flash as S grows. **In clock-locked modes the energy advantage grows further (up to 7.6× at 1000 MHz, S = 4096)** because the unfused version's memory traffic costs energy that a lower SM clock does not reduce. Flash reaches 54–68% of the tensor peak.

## 5. A Llama-7B decoder layer, end to end

`TransformerLayer` (T = 2048 tokens, hidden 4096, 32 heads × 128, FFN 11008, SwiGLU): RMSNorm → QKV projection → split heads → attention → merge heads → O projection → add + RMSNorm → gate/up projection → SwiGLU → down projection → residual add. Three backends: **ours** (our HGEMM + our flash attention), **cuBLAS + flash**, **cuBLAS + unfused**. Simplifications: no RoPE, and the GEMMs write FP32 with a separate conversion (counted in the elementwise ops).

**At 300 W:**

| backend | ms per layer | J per layer | mJ per token | × 32 layers |
|---|---|---|---|---|
| cuBLAS GEMMs + our flash attention | 10.08 | 2.69 | **1.313** | 42 mJ/token |
| all our kernels | 11.45 | 2.96 | 1.444 | 46 mJ/token |
| cuBLAS GEMMs + unfused attention | 12.33 | 3.29 | 1.606 | 51 mJ/token |

**Where the energy goes** (cuBLAS + flash, per-op breakdown): the four GEMMs are 87% (gate/up alone 33%), attention 5%, and the elementwise and layout ops (norms, head split/merge, SwiGLU, residual) 7.5%. At this sequence length attention is cheap once fused; GEMM efficiency decides the layer's energy. Our HGEMM matches cuBLAS on the QKV projection (650 vs 644 mJ) but loses on the wide gate/up projection (1.15 vs 0.89 J), where cuBLAS picks a kernel that runs at 231 W.

### The layer across power modes

| mode | cuBLAS + flash: mJ/token | ours | cuBLAS + unfused | flash vs unfused | ms per layer |
|---|---|---|---|---|---|
| 300 W | 1.313 | 1.444 | 1.606 | 18% less | 10.08 |
| 250 W | 1.278 | 1.421 | 1.559 | 18% less | 10.47 |
| **2000 MHz** | **0.960** | **1.007** | 1.172 | 18% less | 14.03 |
| 1500 MHz | 0.984 | 1.033 | 1.206 | 18% less | 18.48 |
| 1000 MHz | 1.082 | 1.130 | 1.345 | 20% less | 27.58 |
| 600 MHz | 1.370 | 1.459 | 1.644 | 17% less | 45.35 |

- **Most efficient: 2000 MHz, 27% less energy per token than 300 W, for 39% more time.** The FP32 GEMM alone peaked at 1500 MHz (M4); the layer peaks higher because its memory-bound ops slow down sharply at low SM clocks (below).
- **Our own stack closes most of the gap in clock-locked modes:** 10% more energy than cuBLAS + flash at 300 W, 5% at 2000–1000 MHz.
- **Fusing attention saves 17–20% per token in every mode.**

### Memory-bound kernels are not immune to the SM clock

With the memory clock unchanged (13.8 GHz in every mode), the reduction still slows as the SM clock drops: 0.33 ms at 300 W, 0.41 ms at 2000 MHz, 0.80 ms at 1000 MHz. Most likely the L2 and the SMs' ability to keep enough loads in flight are tied to the graphics clock. So memory-bound kernels also have an energy optimum near 2000 MHz, and below about 1500 MHz they get *worse* than at full power (reduction: 60 mJ at 300 W, 50 mJ at 2000 MHz, 67 mJ at 1000 MHz):

| lowest energy per workload | 300 W | 2000 MHz | 1500 MHz | 1000 MHz | 600 MHz |
|---|---|---|---|---|---|
| reduce 2^26 floats | 60.2 mJ | **49.6** | 53.6 | 67.2 | 66.5 |
| softmax 8192×4096 | 66.0 mJ | **49.3** | 52.4 | 62.7 | 60.9 |
| HGEMM 4096³ | 431 mJ | **302** | 309 | 336 | 424 |
| attention S = 4096 causal | 534 mJ | **353** | 360 | 384 | 501 |

**One clock setting is near-optimal for every workload here: 2000 MHz saves 18–34% energy across the board.** This is a cleaner result than M4's GEMM-only optimum at 1500 MHz, and it is what a per-workload power policy would act on.

## Roofline summary (300 W, `m5_roofline.svg`)

| family | best kernel | % of its roof | bound by |
|---|---|---|---|
| reduction | r4 grid-stride | 100% | memory |
| softmax (8192×4096) | s3 register-cached | 93% | memory |
| FP32 GEMM | cuBLAS / our v5 | 67% / 52% | compute |
| FP16 tensor GEMM | cuBLAS / our v6 | 92% / 77% | compute |
| attention | our flash (S = 4096) | 68% | compute |

The memory-bound kernels are at their roof, so their remaining lever is energy, not speed. The compute-bound kernels have headroom left in speed; the GEMMs lose most of theirs to memory traffic and pipeline stalls (M2, M3).

## Caveats
- Board-level power (NVML), integrated over 10 ms samples; per-op breakdowns in the layer come from running each op in a loop on its own, so they omit inter-op effects.
- The layer omits RoPE and KV caching, and uses one prefill length (2048). Decode (one token at a time) is memory-bound and would behave differently.
- The SM-clock explanation for memory-bound slow-downs is a hypothesis; confirming it needs L2 and memory-pipe counters per mode.
- One GPU and one driver (621.24).
