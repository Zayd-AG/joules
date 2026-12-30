# M4 config regret, GEMM 4096^3

Reused config = the `max`-mode winner (`gemm_v5b_128x128x8_8x8_g8`). Regret = extra cost vs the best config tuned for that mode.

| mode | avg W | SM MHz | best-energy config (this mode) | GFLOP/J | max-winner GFLOP/J | **energy regret** | best-time config (this mode) | time regret | time- = energy-optimal? | cuBLAS GFLOP/J |
|---|---|---|---|---|---|---|---|---|---|---|
| max | 300 | 2550 | v5b_128x128x8_8x8_g8 | 91.2 | 91.2 | **+0.0%** | v5b_128x128x8_8x8_g8 | +0.0% | yes | 106.2 |
| pl250 | 250 | 2355 | v5b_128x128x8_8x8_g8 | 100.9 | 100.9 | **+0.0%** | v5b_128x128x8_8x8_g8 | +0.0% | yes | 117.7 |
| c2000 | 166 | 1950 | v5b_128x256x16_8x8_g8 | 118.4 | 111.2 | **+6.5%** | v5b_64x128x16_8x8_g8 | +0.2% | NO | 131.5 |
| c1500 | 125 | 1485 | v5b_128x256x16_8x8_g8 | 122.6 | 113.2 | **+8.2%** | v5b_64x128x16_8x8_g8 | +0.7% | NO | 135.9 |
| c1000 | 92 | 997 | v5b_128x256x16_8x8_g8 | 113.9 | 109.4 | **+4.1%** | v5b_64x128x16_8x8_g8 | +1.3% | NO | 129.0 |
| c600 | 66 | 600 | v5b_128x256x16_8x8_g8 | 97.1 | 92.6 | **+4.8%** | v5b_128x128x8_8x8_g8 | +0.0% | NO | 108.1 |
