#!/usr/bin/env python3
"""M3b: learned cost model for the GEMM tuning space (TVM-style).

Predicts log(energy per FLOP) and log(time per FLOP) for a kernel config from
features known BEFORE running it: tile parameters, compiled-kernel facts
(registers, shared memory, spills, occupancy), problem size, and the power
mode's knobs (power limit, SM clock lock).

Ground truth: the joules_tune screen-stage rows (every config measured in every
(size, mode); M3 showed screen agrees with the full protocol within 1.4%).

Evaluations
  1. Held-out groups: leave-one-mode-out (4096^3) and leave-one-size-out (max).
     For each held-out group: Spearman rank correlation, and the regret of
     trusting the model's pick (and of measuring its top-5 and keeping the best).
     Baseline for mode transfer: reuse the max-mode measurements as the prediction.
  2. Search simulation (oracle = measured data): best energy found vs. number
     of configs measured, for random search vs. model-guided search
     (from scratch, and warm-started with data from the other groups).

    .venv/Scripts/python scripts/costmodel.py            -> results/m3b_eval.md, results/m3b_search.json
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import time

import numpy as np
from scipy.stats import spearmanr
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_SM = 70  # RTX 5070 Ti
MODES = {  # name -> (power limit W, SM clock lock MHz; 3090 = unlocked boost max)
    "max": (300, 3090), "pl250": (250, 3090), "c2000": (250, 2000),
    "c1500": (250, 1500), "c1000": (250, 1000), "c600": (250, 600),
}

FEATURES = [
    "BM", "BN", "BK", "TM", "TN", "group", "threads", "is_v5b",
    "regs", "smem_kb", "local_bytes", "blocks_per_sm", "occupancy", "warps_per_sm",
    "tile_intensity", "log_tiles", "waves", "wave_eff",
    "log_M", "log_N", "log_K",
    "power_limit", "clock_lock",
]


def load_rows(results_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "tune_all_*x*x*_*.csv"))):
        if not re.search(r"tune_\w+?_\d+x\d+x\d+_[a-z0-9]+\.csv$", os.path.basename(path)):
            continue
        for r in csv.DictReader(open(path, newline="")):
            if r["stage"] != "screen" or r["kind"] != "tuned" or r["mode"] not in MODES:
                continue
            rows.append(r)
    # one row per (kernel, size, mode): later files win (they're the same protocol anyway)
    uniq = {}
    for r in rows:
        uniq[(r["kernel"], r["M"], r["N"], r["K"], r["mode"])] = r
    return list(uniq.values())


def featurize(r):
    M, N, K = int(r["M"]), int(r["N"]), int(r["K"])
    BM, BN = int(r["BM"]), int(r["BN"])
    bps = max(1, int(r["blocks_per_sm"]))
    tiles = math.ceil(M / BM) * math.ceil(N / BN)
    slots = N_SM * bps
    waves = tiles / slots
    pl, clk = MODES[r["mode"]]
    f = {
        "BM": BM, "BN": BN, "BK": int(r["BK"]), "TM": int(r["TM"]), "TN": int(r["TN"]),
        "group": int(r["group"]), "threads": int(r["threads"]), "is_v5b": int(r["variant"] == "gemm_v5b"),
        "regs": int(r["regs"]), "smem_kb": int(r["smem_bytes"]) / 1024, "local_bytes": int(r["local_bytes"]),
        "blocks_per_sm": bps, "occupancy": float(r["occupancy"]), "warps_per_sm": bps * int(r["threads"]) / 32,
        "tile_intensity": BM * BN / (BM + BN),  # FLOPs per element loaded per k-step: data reuse
        "log_tiles": math.log2(tiles), "waves": waves,
        "wave_eff": tiles / (math.ceil(waves) * slots),  # tail effect: last wave partly empty
        "log_M": math.log2(M), "log_N": math.log2(N), "log_K": math.log2(K),
        "power_limit": pl, "clock_lock": clk,
    }
    return [f[k] for k in FEATURES]


class Dataset:
    def __init__(self, rows):
        self.rows = rows
        self.X = np.array([featurize(r) for r in rows], dtype=float)
        flops = np.array([2.0 * int(r["M"]) * int(r["N"]) * int(r["K"]) for r in rows])
        self.energy = np.array([float(r["energy_J"]) for r in rows])
        self.time = np.array([float(r["time_s"]) for r in rows])
        self.y_e = np.log(self.energy / flops)  # log J/FLOP: comparable across sizes
        self.y_t = np.log(self.time / flops)
        self.group = np.array([f'{r["M"]}x{r["N"]}x{r["K"]}/{r["mode"]}' for r in rows])
        self.kernel = np.array([r["kernel"] for r in rows])


def make_model(kind, seed=0):
    if kind == "gbt":
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=5, l2_regularization=1e-3, random_state=seed)
    if kind == "gbt_small":  # for the search loop: fewer rows, many refits
        return HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=7,
                                             min_samples_leaf=3, random_state=seed)
    if kind == "mlp":
        # The target (log J/FLOP ~ -25, spread over ~2 across modes) must be standardized too:
        # without it the MLP reached rho 0.59 / +39% top-1 regret on held-out modes; with it, 0.95 / +0.4%.
        return TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-2,
                                                                   learning_rate_init=3e-3, max_iter=4000,
                                                                   random_state=seed)),
            transformer=StandardScaler())
    raise ValueError(kind)


def pick_metrics(pred, true_energy):
    """How good is the config the model would choose?"""
    best = true_energy.min()
    order = np.argsort(pred)
    top1 = true_energy[order[0]] / best - 1
    top5 = true_energy[order[:5]].min() / best - 1  # measure the model's top-5, keep the best
    rho = spearmanr(pred, true_energy).statistic
    return rho, top1, top5


# --------------------------------------------------------------- 1. held-out groups

def heldout_eval(ds, lines):
    groups_mode = sorted({g for g in ds.group if g.startswith("4096x4096x4096/")},
                         key=lambda g: list(MODES).index(g.split("/")[1]))
    groups_size = sorted({g for g in ds.group if g.endswith("/max")}, key=lambda g: int(g.split("x")[0]))

    def run(title, holdouts, train_filter, baseline=None):
        nonlocal lines
        lines += [f"### {title}", "",
                  "| held-out | configs | model | Spearman ρ (energy) | regret: trust top-1 | regret: best of top-5 |",
                  "|---|---|---|---|---|---|"]
        summary = {}
        for g in holdouts:
            test = ds.group == g
            train = train_filter(g) & ~test
            n = int(test.sum())
            cands = []
            for kind in ("gbt", "mlp"):
                m = make_model(kind).fit(ds.X[train], ds.y_e[train])
                cands.append((kind, m.predict(ds.X[test])))
            if baseline:
                b = baseline(g, test)
                if b is not None:
                    cands.append(("reuse max-mode measurements", b))
            for kind, pred in cands:
                rho, t1, t5 = pick_metrics(pred, ds.energy[test])
                summary.setdefault(kind, []).append((rho, t1, t5))
                lines.append(f"| {g} | {n} | {kind} | {rho:.3f} | {t1*100:+.1f}% | {t5*100:+.1f}% |")
        lines += ["", "| model | mean ρ | mean top-1 regret | mean top-5 regret | worst top-5 regret |", "|---|---|---|---|---|"]
        for kind, v in summary.items():
            a = np.array(v)
            lines.append(f"| {kind} | {a[:,0].mean():.3f} | {a[:,1].mean()*100:+.1f}% | {a[:,2].mean()*100:+.1f}% | {a[:,2].max()*100:+.1f}% |")
        lines.append("")

    # baseline for mode transfer: predict energy in mode m by the same config's energy at max (same size)
    max_e = {k: e for k, g, e in zip(ds.kernel, ds.group, ds.energy) if g == "4096x4096x4096/max"}

    def reuse_max(g, test):
        if g.endswith("/max"):
            return None
        return np.array([math.log(max_e.get(k, np.nan)) for k in ds.kernel[test]])

    run("Leave-one-mode-out (4096³): train on the other 5 modes", groups_mode,
        lambda g: np.char.startswith(ds.group.astype(str), "4096x4096x4096/"), reuse_max)
    if len(groups_size) >= 2:
        run("Leave-one-size-out (max mode): train on the other sizes (and every mode at 4096)",
            groups_size, lambda g: np.ones(len(ds.group), dtype=bool))
    else:
        lines += ["(leave-one-size-out skipped: only one problem size available)", ""]


# --------------------------------------------------------------- 2. search simulation

def simulate(ds, group, strategy, seeds, init=8, batch=4, rng_base=0):
    """Return per-seed curves: best true energy found after n measurements (n = 1..len)."""
    idx = np.where(ds.group == group)[0]
    n = len(idx)
    true_e = ds.energy[idx]
    prior = np.where(ds.group != group)[0] if strategy == "guided+prior" else np.array([], dtype=int)
    if strategy == "guided+prior" and group.endswith("/max") and not group.startswith("4096"):
        prior = np.where(ds.group != group)[0]
    curves = []
    for s in range(seeds):
        rng = np.random.default_rng(rng_base + s)
        order = list(rng.permutation(n))
        measured = []
        if strategy == "random":
            measured = order
        else:
            measured = order[:init]
            remaining = [i for i in range(n) if i not in measured]
            while remaining:
                tr = idx[measured]
                X = ds.X[tr]
                y = ds.y_e[tr]
                if len(prior):
                    X = np.vstack([ds.X[prior], X])
                    y = np.concatenate([ds.y_e[prior], y])
                    w = np.concatenate([np.full(len(prior), 0.3), np.full(len(tr), 1.0)])  # own data counts more
                    m = make_model("gbt_small", s).fit(X, y, sample_weight=w)
                else:
                    m = make_model("gbt_small", s).fit(X, y)
                pred = m.predict(ds.X[idx[remaining]])
                pick = [remaining[i] for i in np.argsort(pred)[:batch]]
                measured += pick
                remaining = [i for i in remaining if i not in pick]
                if true_e[measured].min() == true_e.min():  # optimum found: rest of the curve is flat
                    measured += remaining
                    break
        best = np.minimum.accumulate(true_e[measured])
        curves.append(best / true_e.min())
    return np.array(curves)  # seeds x n, values = best found / true optimum


def search_eval(ds, lines, seeds):
    groups = sorted(set(ds.group), key=lambda g: (int(g.split("x")[0]), list(MODES).index(g.split("/")[1])))
    out = {}
    lines += ["### Search simulation: configs measured to get within 5% (and 1%) of the true energy optimum", "",
              f"Median over {seeds} random seeds. Model-guided: measure 8 random configs, then repeatedly retrain "
              "and measure the model's top-4 predictions. *+prior* also trains on every other (size, mode) group "
              "(weight 0.3), i.e. what a tuner with a history would know.", "",
              "| group | configs | random: ≤5% | guided: ≤5% | guided+prior: ≤5% | random: ≤1% | guided: ≤1% | guided+prior: ≤1% |",
              "|---|---|---|---|---|---|---|---|"]
    agg = {k: {"5": [], "1": []} for k in ("random", "guided", "guided+prior")}
    for g in groups:
        out[g] = {}
        cells5, cells1 = [], []
        for strat in ("random", "guided", "guided+prior"):
            t0 = time.time()
            c = simulate(ds, g, strat, seeds)
            out[g][strat] = {"mean": c.mean(0).tolist(), "p90": np.percentile(c, 90, axis=0).tolist()}
            need5 = np.median([np.argmax(row <= 1.05) + 1 for row in c])
            need1 = np.median([np.argmax(row <= 1.01) + 1 for row in c])
            agg[strat]["5"].append(need5 / c.shape[1])
            agg[strat]["1"].append(need1 / c.shape[1])
            cells5.append(f"{need5:.0f} ({need5 / c.shape[1] * 100:.0f}%)")
            cells1.append(f"{need1:.0f} ({need1 / c.shape[1] * 100:.0f}%)")
            print(f"  {g:22s} {strat:13s} ≤5%: {need5:.0f}  ≤1%: {need1:.0f}  ({time.time()-t0:.1f}s)", flush=True)
        lines.append(f"| {g} | {c.shape[1]} | " + " | ".join(cells5) + " | " + " | ".join(cells1) + " |")
    lines += ["", "| strategy | mean share of space to reach ≤5% | to reach ≤1% |", "|---|---|---|"]
    for k, v in agg.items():
        lines.append(f"| {k} | {np.mean(v['5'])*100:.1f}% | {np.mean(v['1'])*100:.1f}% |")
    lines.append("")
    return out


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--skip-search", action="store_true")
    a = ap.parse_args()

    rows = load_rows(a.results)
    ds = Dataset(rows)
    groups = sorted(set(ds.group))
    print(f"{len(rows)} rows, {len(groups)} (size, mode) groups: {', '.join(groups)}")

    lines = ["# M3b — learned cost model: evaluation", "",
             f"Data: {len(rows)} measured (config, size, mode) points from joules_tune screen stages, "
             f"{len(groups)} groups. Target: log(energy per FLOP). Features: {', '.join(FEATURES)}.", "",
             "Regret = extra energy of the chosen config vs. the true best config in that group.", ""]
    heldout_eval(ds, lines)

    # feature importance (permutation would be better; split gain is a quick look)
    from sklearn.inspection import permutation_importance
    m = make_model("gbt").fit(ds.X, ds.y_e)
    pi = permutation_importance(m, ds.X, ds.y_e, n_repeats=5, random_state=0)
    top = sorted(zip(FEATURES, pi.importances_mean), key=lambda t: -t[1])[:10]
    lines += ["### Most important features (permutation importance, full-data GBT on log energy/FLOP)", "",
              "| feature | importance |", "|---|---|"] + [f"| {f} | {v:.3f} |" for f, v in top] + [""]

    if not a.skip_search:
        print("search simulation...")
        out = search_eval(ds, lines, a.seeds)
        json.dump(out, open(os.path.join(a.results, "m3b_search.json"), "w"))

    dst = os.path.join(a.results, "m3b_eval.md")
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
