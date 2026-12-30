#!/usr/bin/env python3
"""M4 "config regret" table: what you lose by reusing the max-mode winner in other power modes.

For each mode, compare (confirmed measurements only):
  - the config tuned AT THAT MODE (best energy, best time), vs
  - the config tuned at `max` (gemm_v5b_128x128x8_8x8_g8), measured in that mode.
Regret = how much more energy (or time) the reused config costs, in %.

    python3 scripts/m4_regret.py [--size 4096] [--modes max,pl250,...]   -> results/m4_regret.md
"""
import argparse
import csv
import os

MAX_WINNER = "gemm_v5b_128x128x8_8x8_g8"


def load(path):
    rows = [r for r in csv.DictReader(open(path, newline="")) if r["stage"] == "confirm"]
    for r in rows:
        for k in ("time_s", "energy_J", "avg_W", "gflops", "gflop_per_J"):
            r[k] = float(r[k])
        r["edp"] = r["time_s"] * r["energy_J"]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--modes", default="max,pl250,c2000,c1500,c1000,c600")
    ap.add_argument("--out", default="results/m4_regret.md")
    a = ap.parse_args()

    lines = [
        f"# M4 config regret, GEMM {a.size}^3",
        "",
        f"Reused config = the `max`-mode winner (`{MAX_WINNER}`). Regret = extra cost vs the best config tuned for that mode.",
        "",
        "| mode | avg W | SM MHz | best-energy config (this mode) | GFLOP/J | max-winner GFLOP/J | **energy regret** "
        "| best-time config (this mode) | time regret | time- = energy-optimal? | cuBLAS GFLOP/J |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    missing = []
    for mode in a.modes.split(","):
        path = f"results/tune_all_{a.size}x{a.size}x{a.size}_{mode}.csv"
        if not os.path.exists(path):
            missing.append(mode)
            continue
        rows = load(path)
        tuned = [r for r in rows if r["kind"] == "tuned"]
        if not tuned:
            missing.append(mode)
            continue
        best_e = min(tuned, key=lambda r: r["energy_J"])
        best_t = min(tuned, key=lambda r: r["time_s"])
        reuse = next((r for r in tuned if r["kernel"] == MAX_WINNER), None)
        cub = next((r for r in rows if r["kernel"] == "cublas"), None)
        if reuse:
            e_reg = f"{(reuse['energy_J'] / best_e['energy_J'] - 1) * 100:+.1f}%"
            t_reg = f"{(reuse['time_s'] / best_t['time_s'] - 1) * 100:+.1f}%"
            reuse_gfj = f"{reuse['gflop_per_J']:.1f}"
        else:
            e_reg = t_reg = reuse_gfj = "n/a"
        short = lambda k: k.replace("gemm_", "")
        lines.append(
            f"| {mode} | {best_e['avg_W']:.0f} | {best_e['sm_mhz']} | {short(best_e['kernel'])} | {best_e['gflop_per_J']:.1f} "
            f"| {reuse_gfj} | **{e_reg}** | {short(best_t['kernel'])} | {t_reg} "
            f"| {'yes' if best_e['kernel'] == best_t['kernel'] else 'NO'} | {cub['gflop_per_J']:.1f} |"
            if cub else
            f"| {mode} | {best_e['avg_W']:.0f} | {best_e['sm_mhz']} | {short(best_e['kernel'])} | {best_e['gflop_per_J']:.1f} "
            f"| {reuse_gfj} | **{e_reg}** | {short(best_t['kernel'])} | {t_reg} "
            f"| {'yes' if best_e['kernel'] == best_t['kernel'] else 'NO'} | n/a |"
        )
    if missing:
        lines += ["", f"No data yet for: {', '.join(missing)}"]
    text = "\n".join(lines) + "\n"
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
