# M3b — learned cost model: evaluation

Data: 936 measured (config, size, mode) points from joules_tune screen stages, 8 groups. Target: log(energy per FLOP). Features: BM, BN, BK, TM, TN, group, threads, is_v5b, regs, smem_kb, local_bytes, blocks_per_sm, occupancy, warps_per_sm, tile_intensity, log_tiles, waves, wave_eff, log_M, log_N, log_K, power_limit, clock_lock.

Regret = extra energy of the chosen config vs. the true best config in that group.

### Leave-one-mode-out (4096³): train on the other 5 modes

| held-out | configs | model | Spearman ρ (energy) | regret: trust top-1 | regret: best of top-5 |
|---|---|---|---|---|---|
| 4096x4096x4096/max | 117 | gbt | 0.972 | +0.0% | +0.0% |
| 4096x4096x4096/max | 117 | mlp | 0.974 | +0.0% | +0.0% |
| 4096x4096x4096/pl250 | 117 | gbt | 0.819 | +2.4% | +0.0% |
| 4096x4096x4096/pl250 | 117 | mlp | 0.864 | +2.4% | +0.0% |
| 4096x4096x4096/pl250 | 117 | reuse max-mode measurements | 0.979 | +0.0% | +0.0% |
| 4096x4096x4096/c2000 | 117 | gbt | 0.988 | +0.0% | +0.0% |
| 4096x4096x4096/c2000 | 117 | mlp | 0.932 | +0.0% | +0.0% |
| 4096x4096x4096/c2000 | 117 | reuse max-mode measurements | 0.805 | +6.2% | +0.0% |
| 4096x4096x4096/c1500 | 117 | gbt | 0.988 | +0.0% | +0.0% |
| 4096x4096x4096/c1500 | 117 | mlp | 0.967 | +0.0% | +0.0% |
| 4096x4096x4096/c1500 | 117 | reuse max-mode measurements | 0.814 | +8.9% | +0.0% |
| 4096x4096x4096/c1000 | 117 | gbt | 0.985 | +0.0% | +0.0% |
| 4096x4096x4096/c1000 | 117 | mlp | 0.986 | +0.0% | +0.0% |
| 4096x4096x4096/c1000 | 117 | reuse max-mode measurements | 0.837 | +3.9% | +0.0% |
| 4096x4096x4096/c600 | 117 | gbt | 0.986 | +0.0% | +0.0% |
| 4096x4096x4096/c600 | 117 | mlp | 0.985 | +0.0% | +0.0% |
| 4096x4096x4096/c600 | 117 | reuse max-mode measurements | 0.869 | +5.1% | +0.0% |

| model | mean ρ | mean top-1 regret | mean top-5 regret | worst top-5 regret |
|---|---|---|---|---|
| gbt | 0.956 | +0.4% | +0.0% | +0.0% |
| mlp | 0.951 | +0.4% | +0.0% | +0.0% |
| reuse max-mode measurements | 0.861 | +4.8% | +0.0% | +0.0% |

### Leave-one-size-out (max mode): train on the other sizes (and every mode at 4096)

| held-out | configs | model | Spearman ρ (energy) | regret: trust top-1 | regret: best of top-5 |
|---|---|---|---|---|---|
| 1024x1024x1024/max | 117 | gbt | 0.913 | +11.2% | +0.0% |
| 1024x1024x1024/max | 117 | mlp | 0.713 | +11.2% | +0.0% |
| 2048x2048x2048/max | 117 | gbt | 0.913 | +9.6% | +9.4% |
| 2048x2048x2048/max | 117 | mlp | 0.935 | +12.8% | +7.3% |
| 4096x4096x4096/max | 117 | gbt | 0.970 | +0.0% | +0.0% |
| 4096x4096x4096/max | 117 | mlp | 0.949 | +4.8% | +0.0% |

| model | mean ρ | mean top-1 regret | mean top-5 regret | worst top-5 regret |
|---|---|---|---|---|
| gbt | 0.932 | +6.9% | +3.1% | +9.4% |
| mlp | 0.866 | +9.6% | +2.4% | +7.3% |

### Most important features (permutation importance, full-data GBT on log energy/FLOP)

| feature | importance |
|---|---|
| clock_lock | 0.786 |
| is_v5b | 0.396 |
| TM | 0.125 |
| smem_kb | 0.079 |
| power_limit | 0.062 |
| waves | 0.035 |
| regs | 0.029 |
| BK | 0.024 |
| tile_intensity | 0.022 |
| BN | 0.021 |

### Search simulation: configs measured to get within 5% (and 1%) of the true energy optimum

Median over 50 random seeds. Model-guided: measure 8 random configs, then repeatedly retrain and measure the model's top-4 predictions. *+prior* also trains on every other (size, mode) group (weight 0.3), i.e. what a tuner with a history would know.

| group | configs | random: ≤5% | guided: ≤5% | guided+prior: ≤5% | random: ≤1% | guided: ≤1% | guided+prior: ≤1% |
|---|---|---|---|---|---|---|---|
| 1024x1024x1024/max | 117 | 20 (17%) | 12 (10%) | 9 (8%) | 28 (24%) | 14 (12%) | 10 (9%) |
| 2048x2048x2048/max | 117 | 52 (45%) | 16 (13%) | 12 (11%) | 52 (45%) | 16 (13%) | 12 (11%) |
| 4096x4096x4096/max | 117 | 18 (16%) | 14 (12%) | 9 (8%) | 54 (47%) | 22 (19%) | 10 (9%) |
| 4096x4096x4096/pl250 | 117 | 15 (13%) | 14 (12%) | 9 (8%) | 54 (47%) | 28 (24%) | 10 (9%) |
| 4096x4096x4096/c2000 | 117 | 28 (24%) | 13 (11%) | 9 (8%) | 52 (45%) | 14 (12%) | 9 (8%) |
| 4096x4096x4096/c1500 | 117 | 52 (45%) | 14 (12%) | 9 (8%) | 52 (45%) | 14 (12%) | 9 (8%) |
| 4096x4096x4096/c1000 | 117 | 20 (17%) | 13 (11%) | 9 (8%) | 52 (45%) | 14 (12%) | 9 (8%) |
| 4096x4096x4096/c600 | 117 | 52 (45%) | 16 (13%) | 9 (8%) | 52 (45%) | 16 (13%) | 9 (8%) |

| strategy | mean share of space to reach ≤5% | to reach ≤1% |
|---|---|---|
| random | 27.7% | 42.6% |
| guided | 11.8% | 14.7% |
| guided+prior | 8.1% | 8.4% |

