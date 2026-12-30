# M3b results — learned cost model

**What it is:** a model that predicts a GEMM config's energy per FLOP *before running it*. It is trained on configs the tuner has already measured, then used to decide what to measure next. This is the same idea as TVM's learned cost model, applied to energy instead of time.

- **Code:** `scripts/costmodel.py` (scikit-learn, in the project's `.venv`). Plot: `scripts/plot_m3b.py`.
- **Outputs:**
  - `m3b_eval.md`: full tables
  - `m3b_search.json`, `m3b_search.svg`: search curves
  - `m3b_tune_{1024,2048}_max.log`, `tune_all_{1024,2048}…_max.csv`: two new sweeps for the size-transfer test, both clean (0% background use, 0 correctness failures)

## Data, features, models
- **Data:** 936 measured points = 117 configs × 8 (size, mode) groups: 4096³ in all six M4 power modes, plus 1024³ and 2048³ at `max`. Screen-stage measurements, which M3 showed agree with the full protocol within 1.4%.
- **Target:** log(energy per FLOP), so different problem sizes are comparable.
- **Features** (all known before running the kernel):
  - tile parameters (BM, BN, BK, TM, TN, swizzle group, threads, variant);
  - compiled-kernel facts from the CUDA runtime (registers, shared memory, spill bytes, blocks/SM, occupancy);
  - derived quantities: tile data reuse BM·BN/(BM+BN), number of tiles, waves of blocks across the 70 SMs, wave efficiency (how full the last wave is), log M/N/K;
  - power-mode knobs (power limit, SM clock lock).
- **Models:** gradient-boosted trees (`HistGradientBoostingRegressor`) and a 2×64 MLP. I used scikit-learn's MLP instead of PyTorch, to avoid a 2 GB dependency for a 936-row dataset.

## 1. Does the model pick the right config for a power mode it has never seen?

Leave-one-mode-out at 4096³: train on five modes, then rank all 117 configs in the sixth.

| model | rank accuracy (Spearman ρ) | trust its #1 pick | measure its top 5, keep the best |
|---|---|---|---|
| **gradient-boosted trees** | **0.956** | **+0.4%** | **0.0%** (top 5 contains the true best in all 6 modes) |
| MLP | 0.95 | +0.4% | 0.0% |
| baseline: reuse the `max`-mode measurements | 0.861 | +4.8% | 0.0% |

**Yes.** In the modes where M4 found regret (c2000, c1500, c1000, c600), the trees' #1 pick is the true energy-optimal config every time. Reusing the `max` ranking costs +3.9 to +8.9% there. The model learns how each config's energy responds to the clock, which a fixed ranking can't capture.

The spec asked whether a model trained *only* at `max` could rank configs under `c1000`. Strictly, no. With one mode in training, the clock feature never varies, so the model can only reproduce the `max` ranking (measured: +3.9% regret at c1000, +8.9% at c1500, the same as the baseline). It needs at least a few modes to learn the clock interaction; then it generalizes to the held-out one.

**The MLP needed one fix to work at all.** With standardized inputs but a raw target (log J/FLOP ≈ −25, spread ±1), it reached only ρ = 0.59 and +39% regret. Standardizing the target too brought it to ρ = 0.95 and +0.4%, on par with the trees. This was a scaling problem, not a model-capacity problem.

## 2. Does it transfer to a problem size it has never seen? Partly.

Leave-one-size-out at `max`: train on the other two sizes, plus all modes at 4096.

| held-out size | ρ | trust #1 pick | best of top 5 | model's #1 pick | true best |
|---|---|---|---|---|---|
| 1024³ | 0.913 | +11.2% | 0.0% | v5b 128×256×16 (true rank 16) | v5b 128×128×32, 8×4 |
| 2048³ | 0.913 | +9.6% | +9.4% | v5b 64×128×16 (true rank 5) | v5b 128×256×16 |
| 4096³ | 0.970 | 0.0% | 0.0% | correct | v5b 128×128×8 |

The overall ranking transfers well (ρ ≥ 0.91), but **picking the single best config for a new size is unreliable**: 10–11% regret. With only three sizes, size effects are extrapolation. The best config changes with size: at 1024³ the GPU has only 64 tiles of 128×128 for 70 SMs, so smaller tiles or deeper K-tiles win. Two other sizes are too few to learn that. More sizes, including non-square ones, are the fix; see next steps.

## 3. Search efficiency: the use case

A simulated tuning loop, using the measured data as the ground truth. The model-guided strategy measures 8 random configs, then repeatedly retrains and measures its top-4 predictions. Each strategy was run 50 times with different random seeds.

| strategy | share of the 117-config space measured to get within 5% of the energy optimum | to get within 1% |
|---|---|---|
| random search | 27.7% | 42.6% |
| **model-guided, from scratch** | **11.8%** (≈ 14 configs) | **14.7%** (≈ 17) |
| model-guided + history of other modes and sizes | 8.1% (≈ 9) | 8.4% (≈ 10) |

- **From scratch, the model cuts the configs needed to get within 1% of the optimum by 2.9×.** In wall-clock terms: about 1 minute of screening instead of about 3, per (size, mode).
- **With a history** (training data from other modes and sizes, down-weighted to 0.3), the first batch after the 8 random seeds usually contains the optimum, so the tuner is nearly zero-shot.
- The hardest groups for random search are c1500, c600 and 2048, where the optimum sits at the median random position of 52. Model-guided search needs 12–16 configs there.

## Feature importance (permutation, on log energy/FLOP)
| feature | importance |
|---|---|
| clock_lock | 0.79 |
| is_v5b | 0.40 |
| TM | 0.13 |
| smem_kb | 0.08 |
| power_limit | 0.06 |
| waves | 0.04 |
| registers | 0.03 |

The clock dominates absolute energy, as M4 showed. Within a mode, the v5b-vs-v5 code changes, then micro-tile shape and shared-memory footprint, decide the ranking.

## Caveats and next steps
- 117 configs, one GPU, square sizes only. Size transfer is the weak spot. Next: sweep 6–8 sizes, including skinny transformer shapes such as 4096×1024×4096 and M = batch × tokens, then re-check leave-one-size-out.
- The search is simulated against screen measurements, not run live. A `--model` flag for `joules_tune` that runs this loop on the GPU is a natural follow-up.
- Ground-truth noise: screen CV ≈ 0.2–0.4%, so "within 1%" is about the resolution limit.
