# M4 config regret, GEMM 4096^3

Reused config = the `max`-mode winner (`gemm_v5b_128x128x8_8x8_g8`). Regret = extra cost vs the best config tuned for that mode.

| mode | avg W | SM MHz | best-energy config (this mode) | GFLOP/J | max-winner GFLOP/J | **energy regret** | best-time config (this mode) | time regret | time- = energy-optimal? | cuBLAS GFLOP/J |
|---|---|---|---|---|---|---|---|---|---|---|
| max | 300 | 2512 | v5b_128x128x8_8x8_g8 | 89.7 | 89.7 | **+0.0%** | v5b_128x128x8_8x8_g8 | +0.0% | yes | 104.7 |
| pl250 | 250 | 2340 | v5b_128x128x8_8x8_g8 | 99.7 | 99.7 | **+0.0%** | v5b_128x128x8_8x8_g8 | +0.0% | yes | 116.4 |
| c2000 | 170 | 1980 | v5b_256x128x32_8x8_g8 | 116.7 | 110.5 | **+5.6%** | v5b_64x128x8_8x8_g8 | +1.4% | NO | 131.0 |
| c1500 | 128 | 1485 | v5b_256x128x16_8x8_g8 | 119.9 | 111.2 | **+7.8%** | v5b_64x128x8_8x8_g8 | +3.1% | NO | 134.2 |
| c1000 | 92 | 997 | v5b_256x128x16_8x8_g8 | 114.2 | 110.0 | **+3.9%** | v5b_64x128x8_8x8_g8 | +4.8% | NO | 128.8 |
| c600 | 66 | 600 | v5b_256x128x16_8x8_g8 | 98.0 | 93.2 | **+5.2%** | v5b_64x128x8_8x8_g8 | +4.1% | NO | 107.4 |
