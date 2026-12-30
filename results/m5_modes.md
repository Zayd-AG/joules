# M5 across power modes

One Llama-7B decoder layer, prefill of 2048 tokens. Energy is whole-board (NVML), per token, per layer; multiply by 32 for the full model.

| mode | cuBLAS GEMMs + our flash attention mJ/token | all our kernels mJ/token | cuBLAS GEMMs + unfused attention mJ/token | flash vs unfused | ms per layer (cuBLAS+flash) |
|---|---|---|---|---|---|
| 300 W | 1.313 | 1.444 | 1.606 | 18% less | 10.08 |
| 250 W | 1.278 | 1.421 | 1.559 | 18% less | 10.47 |
| 2000 MHz | 0.960 | 1.007 | 1.172 | 18% less | 14.03 |
| 1500 MHz | 0.984 | 1.033 | 1.206 | 18% less | 18.48 |
| 1000 MHz | 1.082 | 1.130 | 1.345 | 20% less | 27.58 |
| 600 MHz | 1.370 | 1.459 | 1.644 | 17% less | 45.35 |

Most efficient mode for the layer: **2000 MHz**, 0.960 mJ/token, 27% less energy than 300 W, 39% slower.


## Lowest energy per workload, by mode

| workload | 300 W | 250 W | 2000 MHz | 1500 MHz | 1000 MHz | 600 MHz |
|---|---|---|---|---|---|---|
| reduce 2^26 floats | 60.20 mJ (r4_b512_e4) | 60.72 mJ (r4_b512_e4) | 49.64 mJ (r4_b512_e4) | 53.55 mJ (r4_b128_e4) | 67.22 mJ (r4_b256_e4) | 66.48 mJ (r4_b128_e4) |
| softmax 8192x4096 | 65.98 mJ (s3_w8) | 66.35 mJ (s3_w8) | 49.29 mJ (s3_w1) | 52.41 mJ (s3_w1) | 62.66 mJ (s3_w1) | 60.85 mJ (s3_w1) |
| HGEMM 4096³ | 430.58 mJ (cublas_hgemm) | 392.38 mJ (cublas_hgemm) | 302.13 mJ (cublas_hgemm) | 308.91 mJ (cublas_hgemm) | 336.03 mJ (cublas_hgemm) | 424.28 mJ (cublas_hgemm) |
| attention S=4096 causal | 533.85 mJ (flash) | 505.60 mJ (flash) | 352.88 mJ (flash) | 360.47 mJ (flash) | 383.62 mJ (flash) | 501.44 mJ (flash) |
