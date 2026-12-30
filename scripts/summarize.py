#!/usr/bin/env python3
"""Summarize joules_bench JSONL output (stdlib only).

  summarize.py results/m1_bench.jsonl                 # one row per run
  summarize.py --repeat results/m1_repeat.jsonl       # run-to-run variability per kernel
"""
import json
import statistics as st
import sys
from collections import defaultdict


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def table(rows):
    ref = {r["M"]: r["gflops"] for r in rows if r["kernel"] == "cublas"}
    hdr = f"{'kernel':<9}{'size':>6}{'ms':>10}{'GFLOP/s':>10}{'%cuBLAS':>9}{'J/launch':>10}" \
          f"{'avg W':>8}{'GFLOP/J':>9}{'dyn GFLOP/J':>12}{'SM MHz':>8}{'t CV%':>7}{'E CV%':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        pct = 100 * r["gflops"] / ref[r["M"]] if r["M"] in ref else float("nan")
        print(f"{r['kernel']:<9}{r['M']:>6}{r['time_s']['median'] * 1e3:>10.3f}{r['gflops']:>10.0f}"
              f"{pct:>8.1f}%{r['energy_J']['median']:>10.4f}{r['avg_W']:>8.1f}{r['gflop_per_J']:>9.1f}"
              f"{r['gflop_per_J_dyn']:>12.1f}{r['after']['sm_mhz'] or 0:>8.0f}"
              f"{100 * r['time_s']['cv']:>7.2f}{100 * r['energy_J']['cv']:>7.2f}")


def repeat(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["kernel"]].append(r)
    print(f"{'kernel':<9}{'runs':>5}  {'metric':<14}{'mean':>12}{'stdev':>12}{'CV%':>8}  target  verdict")
    for k, rs in by.items():
        for name, vals, target in [
            ("time_ms", [r["time_s"]["median"] * 1e3 for r in rs], 3.0),
            ("energy_J", [r["energy_J"]["median"] for r in rs], 5.0),
            ("avg_W", [r["avg_W"] for r in rs], None),
            ("idle_W", [r["idle_W"] for r in rs], None),
        ]:
            m, s = st.mean(vals), st.stdev(vals)
            cv = 100 * s / m
            verdict = "" if target is None else ("PASS" if cv < target else "FAIL")
            tgt = "" if target is None else f"<{target:.0f}%"
            print(f"{k:<9}{len(rs):>5}  {name:<14}{m:>12.4f}{s:>12.4f}{cv:>8.2f}  {tgt:<6}  {verdict}")
        throttled = sum(r["after"]["thermal_throttle"] for r in rs)
        print(f"{'':<16}thermal-throttled runs: {throttled}/{len(rs)}")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--repeat":
        repeat(load(sys.argv[2]))
    elif len(sys.argv) == 2:
        table(load(sys.argv[1]))
    else:
        sys.exit(__doc__)
