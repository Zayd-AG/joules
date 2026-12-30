# Roofline (max mode)

Measured ceilings: DRAM read 818 GB/s, FP32 46.9 TFLOP/s, FP16 tensor (FP32 accumulate) 101.3 TFLOP/s. Ridge points: FP32 57 FLOP/B, tensor 124 FLOP/B.

| family | kernel | intensity (FLOP/B) | GFLOP/s | roof | % of roof | bound by |
|---|---|---|---|---|---|---|
| reduction | reduce_r0_b128 | 0.25 | 104 | 205 | 51% | memory |
| reduction | reduce_r1_b128 | 0.25 | 105 | 205 | 51% | memory |
| reduction | reduce_r2_b128 | 0.25 | 195 | 205 | 96% | memory |
| reduction | reduce_r3_b128 | 0.25 | 200 | 205 | 98% | memory |
| reduction | reduce_r0_b256 | 0.25 | 101 | 205 | 50% | memory |
| reduction | reduce_r1_b256 | 0.25 | 101 | 205 | 49% | memory |
| reduction | reduce_r2_b256 | 0.25 | 189 | 205 | 92% | memory |
| reduction | reduce_r3_b256 | 0.25 | 202 | 205 | 99% | memory |
| reduction | reduce_r0_b512 | 0.25 | 92 | 205 | 45% | memory |
| reduction | reduce_r1_b512 | 0.25 | 91 | 205 | 44% | memory |
| reduction | reduce_r2_b512 | 0.25 | 170 | 205 | 83% | memory |
| reduction | reduce_r3_b512 | 0.25 | 203 | 205 | 99% | memory |
| reduction | reduce_r4_b128_e4 | 0.25 | 203 | 205 | 99% | memory |
| reduction | reduce_r4_b256_e2 | 0.25 | 204 | 205 | 100% | memory |
| reduction | reduce_r4_b256_e4 | 0.25 | 204 | 205 | 100% | memory |
| reduction | reduce_r4_b256_e8 | 0.25 | 204 | 205 | 100% | memory |
| reduction | reduce_r4_b512_e4 | 0.25 | 204 | 205 | 100% | memory |
| softmax | softmax_s0_naive | 0.63 | 84 | 511 | 16% | memory |
| softmax | softmax_s1_w1 | 0.63 | 355 | 511 | 69% | memory |
| softmax | softmax_s2_w1 | 0.63 | 364 | 511 | 71% | memory |
| softmax | softmax_s3_w1 | 0.63 | 474 | 511 | 93% | memory |
| softmax | softmax_s1_w4 | 0.63 | 256 | 511 | 50% | memory |
| softmax | softmax_s2_w4 | 0.63 | 323 | 511 | 63% | memory |
| softmax | softmax_s3_w4 | 0.63 | 470 | 511 | 92% | memory |
| softmax | softmax_s1_w8 | 0.63 | 257 | 511 | 50% | memory |
| softmax | softmax_s2_w8 | 0.63 | 324 | 511 | 63% | memory |
| softmax | softmax_s3_w8 | 0.63 | 473 | 511 | 92% | memory |
| SGEMM | gemm_v1 | 682.67 | 2,438 | 46,920 | 5% | compute |
| SGEMM | gemm_v2 | 682.67 | 3,403 | 46,920 | 7% | compute |
| SGEMM | gemm_v3 | 682.67 | 11,138 | 46,920 | 24% | compute |
| SGEMM | gemm_v4 | 682.67 | 8,879 | 46,920 | 19% | compute |
| SGEMM | gemm_v5 | 682.67 | 24,215 | 46,920 | 52% | compute |
| SGEMM | cublas | 682.67 | 31,497 | 46,920 | 67% | compute |
| HGEMM | hgemm_v6a_wmma | 1024.00 | 45,425 | 101,262 | 45% | compute |
| HGEMM | hgemm_v6_128x128_w64x32_s3 | 1024.00 | 75,264 | 101,262 | 74% | compute |
| HGEMM | hgemm_v6_128x128_w64x64_s3 | 1024.00 | 75,940 | 101,262 | 75% | compute |
| HGEMM | hgemm_v6_128x128_w64x32_s4 | 1024.00 | 76,054 | 101,262 | 75% | compute |
| HGEMM | hgemm_v6_128x256_w64x64_s3 | 1024.00 | 78,006 | 101,262 | 77% | compute |
| HGEMM | hgemm_v6_256x128_w64x64_s3 | 1024.00 | 75,424 | 101,262 | 74% | compute |
| HGEMM | hgemm_v6_64x128_w32x64_s4 | 1024.00 | 66,533 | 101,262 | 66% | compute |
| HGEMM | hgemm_v6_64x64_w32x32_s4 | 1024.00 | 64,437 | 101,262 | 64% | compute |
| HGEMM | cublas_hgemm | 1024.00 | 93,248 | 101,262 | 92% | compute |
| attention | attn_unfused s1024 | 256.00 | 12,839 | 101,262 | 13% | compute |
| attention | attn_flash s1024 | 256.00 | 54,376 | 101,262 | 54% | compute |
| attention | attn_unfused s2048 | 512.00 | 12,278 | 101,262 | 12% | compute |
| attention | attn_flash s2048 | 512.00 | 63,080 | 101,262 | 62% | compute |
| attention | attn_unfused s4096 | 1024.00 | 10,269 | 101,262 | 10% | compute |
| attention | attn_flash s4096 | 1024.00 | 69,300 | 101,262 | 68% | compute |
