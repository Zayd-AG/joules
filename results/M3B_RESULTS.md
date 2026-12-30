# M3b results — learned cost model

**What it is:** a model that predicts a GEMM config's energy per FLOP *before running it*. It is trained on configs the tuner has already measured, then used to decide what to measure next. This is the idea behind TVM's learned cost model, applied to energy instead of time.

> **Retrained on the native sm_120 data.** The first version of this report was trained on the accidental JIT build (see `M5_RESULTS.md`). All numbers below come from re-running `scripts/costmodel.py` on the native sweeps; the conclusions held, but several numbers moved, as noted.

- **Code:** `scripts/costmodel.py` (scikit-learn, in the project's `.venv`); plot: `scripts/plot_m3b.py`.
- **Outputs:** `m3b_eval.md` (full tables), `m3b_search.json` and `m3b_search.svg` (search curves). Inputs: `tune_all_{1024,2048}…_max.csv` and the six 4096³ mode sweeps, all clean (0% background use, 0 correctness failures, no throttling).

## Data, features, models
- **Data:** 936 measured points = 117 configs × 8 (size, mode) groups: 4096³ in all six M4 power modes, plus 1024³ and 2048³ at `max`. Screen-stage measurements, which agree with the full protocol within 1.4% (M3).
- **Target:** log(energy per FLOP), so problem sizes are comparable.
- **Features** (all known before running the kernel):
  - tile parameters (BM, BN, BK, TM, TN, swizzle group, threads, variant);
  - compiled-kernel facts from the CUDA runtime (registers, shared memory, spill bytes, blocks/SM, occupancy);
  - derived quantities: tile data reuse BM·BN/(BM+BN), number of tiles, waves of blocks across the 70 SMs, how full the last wave is, log M/N/K;
  - power-mode knobs (power limit, SM clock lock).
- **Models:** gradient-boosted trees (`HistGradientBoostingRegressor`) and a 2×64 MLP. scikit-learn's MLP rather than PyTorch, to avoid a 2 GB dependency for a 936-row dataset.

## 1. Does the model pick the right config for a power mode it has never seen?

Leave-one-mode-out at 4096³: train on five modes, rank all 117 configs in the sixth.

| model | mean rank accuracy (Spearman ρ) | trust its #1 pick | measure its top 5, keep the best |
|---|---|---|---|
| **gradient-boosted trees** | **0.937** | **+0.6%** | **0.0%** in all 6 modes |
| MLP | 0.927 | +2.3% | 0.0% |
| baseline: reuse the `max`-mode measurements | 0.765 | +4.0% | 0.0% |

**Yes, in the modes that matter.** In the four clock-locked modes, where M4 found real regret, the trees rank configs with ρ = 0.98–0.99 and their #1 pick is within 1.7% of the true optimum (exactly right at c1500, c1000 and c600). Reusing the `max` ranking costs +3.8 to +7.0% there and ranks configs with only ρ ≈ 0.7, because once kernels leave the power cap the energy ranking reshuffles. The model learns how each config's energy responds to the clock, which a fixed ranking can't.

The one weak case is **pl250 held out** (ρ = 0.70, +2.1% for the #1 pick). It is the only mode that differs from the training modes by power limit alone, so the model must extrapolate on that feature. Since pl250 is power-capped like `max`, simply reusing the `max` ranking is the better strategy there (ρ = 0.99). A tuner would use the cheap baseline while the GPU is power-capped and the model when it isn't.

The spec asked whether a model trained *only* at `max` could rank configs under `c1000`. Strictly, no: with one mode in training, the clock feature never varies, so the model can only reproduce the `max` ranking. It needs at least a few modes to learn the clock interaction; then it generalizes to held-out clock settings.

**The MLP needed one fix to work at all.** With standardized inputs but a raw target (log J/FLOP ≈ −25, spread ±1) it reached only ρ = 0.59 and +39% regret. Standardizing the target too brought it on par with the trees: a scaling problem, not a capacity problem.

## 2. Does it transfer to a problem size it has never seen? Partly.

Leave-one-size-out at `max`: train on the other two sizes, plus all modes at 4096.

| held-out size | ρ (trees) | trust #1 pick | best of top 5 | true best config |
|---|---|---|---|---|
| 1024³ | 0.851 | +11.6% | 0.0% | v5b 128×128×32, 8×4 |
| 2048³ | 0.804 | +10.2% | +10.2% | v5b 256×128×16, 8×8 |
| 4096³ | 0.975 | +4.0% | +2.3% | v5b 128×128×8, 8×8 |

The overall ranking transfers moderately (ρ 0.80–0.98), but **picking the single best config for a new size is unreliable: 4–12% regret.** With only three sizes, size effects are extrapolation. The best config really does change with size: at 1024³ there are only 64 tiles of 128×128 for 70 SMs, so deeper K-tiles and smaller micro-tiles win; at 2048³ a 256×128 tile wins. Two other sizes are too few to learn that. More sizes, including non-square transformer shapes, are the fix (see next steps).

## 3. Search efficiency: the use case

A simulated tuning loop, using the measured data as ground truth. Model-guided search measures 8 random configs, then repeatedly retrains and measures its top-4 predictions. Each strategy was run 50 times with different seeds.

| strategy | share of the 117-config space measured to get within 5% of the energy optimum | to get within 1% |
|---|---|---|
| random search | 15.5% (≈ 18 configs) | 52.2% (≈ 61) |
| **model-guided, from scratch** | **10.4%** (≈ 12) | **15.2%** (≈ 18) |
| model-guided + history of other modes and sizes | 8.0% (≈ 9) | 9.5% (≈ 11) |

- **From scratch, the model cuts the configs needed to get within 1% of the optimum by 3.4×** (it was 2.9× on the JIT data). In wall-clock terms: about 1 minute of screening instead of about 3.5, per (size, mode).
- **With a history** (other modes and sizes as training data, down-weighted to 0.3), the first batch after the 8 random seeds usually contains the optimum: the tuner is nearly zero-shot.
- Random search to within 1% is slow because the native data has many near-ties at the top (e.g. at `max` the three fastest configs are within 2%): finding the exact best by chance needs about half the space.

## Feature importance (permutation, on log energy/FLOP)
| feature | importance |
|---|---|
| clock_lock | 0.61 |
| TM | 0.18 |
| power_limit | 0.15 |
| is_v5b | 0.11 |
| registers | 0.10 |
| swizzle group | 0.05 |
| waves | 0.05 |

The clock dominates absolute energy, as M4 shows. Within a mode, micro-tile shape (TM), v5b-vs-v5 and register count decide the ranking. The swizzle group appears separately, consistent with M3's finding that the swizzle is most of v5b's gain.

## Caveats and next steps
- 117 configs, one GPU, square sizes only. Size transfer is the weak spot. Next: sweep 6–8 sizes including skinny transformer shapes (e.g. 4096×1024×4096 and M = batch × tokens), then re-check leave-one-size-out.
- The search is simulated against screen measurements, not run live. A `--model` flag for `joules_tune` that runs this loop on the GPU is a natural follow-up.
- Ground-truth noise: screen CV ≈ 0.2–0.4%, so "within 1%" is about the resolution limit.
