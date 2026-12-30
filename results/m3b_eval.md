# M3b — learned cost model: evaluation

Data: 936 measured (config, size, mode) points from joules_tune screen stages, 8 groups. Target: log(energy per FLOP). Features: BM, BN, BK, TM, TN, group, threads, is_v5b, regs, smem_kb, local_bytes, blocks_per_sm, occupancy, warps_per_sm, tile_intensity, log_tiles, waves, wave_eff, log_M, log_N, log_K, power_limit, clock_lock.

Regret = extra energy of the chosen config vs. the true best config in that group.

### Leave-one-mode-out (4096³): train on the other 5 modes

| held-out | configs | model | Spearman ρ (energy) | regret: trust top-1 | regret: best of top-5 |
|---|---|---|---|---|---|
| 4096x4096x4096/max | 117 | gbt | 0.982 | +0.0% | +0.0% |
| 4096x4096x4096/max | 117 | mlp | 0.986 | +0.0% | +0.0% |
| 4096x4096x4096/pl250 | 117 | gbt | 0.701 | +2.1% | +0.0% |
| 4096x4096x4096/pl250 | 117 | mlp | 0.728 | +9.7% | +0.0% |
| 4096x4096x4096/pl250 | 117 | reuse max-mode measurements | 0.991 | +0.0% | +0.0% |
| 4096x4096x4096/c2000 | 117 | gbt | 0.981 | +1.7% | +0.0% |
| 4096x4096x4096/c2000 | 117 | mlp | 0.914 | +0.0% | +0.0% |
| 4096x4096x4096/c2000 | 117 | reuse max-mode measurements | 0.673 | +5.1% | +0.0% |
| 4096x4096x4096/c1500 | 117 | gbt | 0.987 | +0.0% | +0.0% |
| 4096x4096x4096/c1500 | 117 | mlp | 0.967 | +0.0% | +0.0% |
| 4096x4096x4096/c1500 | 117 | reuse max-mode measurements | 0.699 | +7.0% | +0.0% |
| 4096x4096x4096/c1000 | 117 | gbt | 0.987 | +0.0% | +0.0% |
| 4096x4096x4096/c1000 | 117 | mlp | 0.987 | +0.0% | +0.0% |
| 4096x4096x4096/c1000 | 117 | reuse max-mode measurements | 0.726 | +3.8% | +0.0% |
| 4096x4096x4096/c600 | 117 | gbt | 0.981 | +0.0% | +0.0% |
| 4096x4096x4096/c600 | 117 | mlp | 0.980 | +3.9% | +0.0% |
| 4096x4096x4096/c600 | 117 | reuse max-mode measurements | 0.734 | +4.3% | +0.0% |

| model | mean ρ | mean top-1 regret | mean top-5 regret | worst top-5 regret |
|---|---|---|---|---|
| gbt | 0.937 | +0.6% | +0.0% | +0.0% |
| mlp | 0.927 | +2.3% | +0.0% | +0.0% |
| reuse max-mode measurements | 0.765 | +4.0% | +0.0% | +0.0% |

### Leave-one-size-out (max mode): train on the other sizes (and every mode at 4096)

| held-out | configs | model | Spearman ρ (energy) | regret: trust top-1 | regret: best of top-5 |
|---|---|---|---|---|---|
| 1024x1024x1024/max | 117 | gbt | 0.851 | +11.6% | +0.0% |
| 1024x1024x1024/max | 117 | mlp | 0.661 | +13.8% | +7.6% |
| 2048x2048x2048/max | 117 | gbt | 0.804 | +10.2% | +10.2% |
| 2048x2048x2048/max | 117 | mlp | 0.880 | +6.7% | +6.7% |
| 4096x4096x4096/max | 117 | gbt | 0.975 | +4.0% | +2.3% |
| 4096x4096x4096/max | 117 | mlp | 0.854 | +4.0% | +0.0% |

| model | mean ρ | mean top-1 regret | mean top-5 regret | worst top-5 regret |
|---|---|---|---|---|
| gbt | 0.877 | +8.6% | +4.2% | +10.2% |
| mlp | 0.798 | +8.2% | +4.8% | +7.6% |

### Most important features (permutation importance, full-data GBT on log energy/FLOP)

| feature | importance |
|---|---|
| clock_lock | 0.612 |
| TM | 0.177 |
| power_limit | 0.148 |
| is_v5b | 0.114 |
| regs | 0.099 |
| group | 0.047 |
| waves | 0.045 |
| smem_kb | 0.040 |
| tile_intensity | 0.039 |
| BN | 0.025 |

### Search simulation: configs measured to get within 5% (and 1%) of the true energy optimum

Median over 50 random seeds. Model-guided: measure 8 random configs, then repeatedly retrain and measure the model's top-4 predictions. *+prior* also trains on every other (size, mode) group (weight 0.3), i.e. what a tuner with a history would know.

| group | configs | random: ≤5% | guided: ≤5% | guided+prior: ≤5% | random: ≤1% | guided: ≤1% | guided+prior: ≤1% |
|---|---|---|---|---|---|---|---|
| 1024x1024x1024/max | 117 | 16 (13%) | 10 (9%) | 9 (8%) | 70 (59%) | 22 (18%) | 15 (13%) |
| 2048x2048x2048/max | 117 | 24 (21%) | 15 (13%) | 12 (10%) | 69 (59%) | 17 (15%) | 12 (10%) |
| 4096x4096x4096/max | 117 | 14 (12%) | 12 (10%) | 9 (8%) | 54 (47%) | 22 (19%) | 12 (11%) |
| 4096x4096x4096/pl250 | 117 | 14 (12%) | 11 (9%) | 9 (8%) | 54 (47%) | 24 (21%) | 12 (10%) |
| 4096x4096x4096/c2000 | 117 | 20 (17%) | 12 (10%) | 9 (8%) | 58 (50%) | 16 (13%) | 11 (9%) |
| 4096x4096x4096/c1500 | 117 | 24 (21%) | 13 (11%) | 9 (8%) | 44 (38%) | 14 (12%) | 9 (8%) |
| 4096x4096x4096/c1000 | 117 | 14 (12%) | 11 (9%) | 9 (8%) | 69 (59%) | 14 (12%) | 9 (8%) |
| 4096x4096x4096/c600 | 117 | 19 (16%) | 13 (11%) | 9 (8%) | 69 (59%) | 15 (13%) | 9 (8%) |

| strategy | mean share of space to reach ≤5% | to reach ≤1% |
|---|---|---|
| random | 15.5% | 52.2% |
| guided | 10.4% | 15.2% |
| guided+prior | 8.0% | 9.5% |

