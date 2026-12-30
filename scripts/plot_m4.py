#!/usr/bin/env python3
"""M4 plots: energy efficiency and throughput vs power mode (stdlib SVG).

    python3 scripts/plot_m4.py [--size 4096] [--modes max,pl250,c2000,c1500,c1000,c600]
      -> results/m4_efficiency.svg

Left panel: GFLOP/J per mode. Right panel: GFLOP/s per mode. Series:
  - best config tuned for that mode (energy-optimal)
  - the max-mode winner reused in every mode (the gap to the line above = regret)
  - cuBLAS
  - M2's v5 default tile
Confirmed (full-protocol) measurements only.
"""
import argparse
import csv
import os

MAX_WINNER = "gemm_v5b_128x128x8_8x8_g8"
SERIES = [  # key, label, colour, dashed
    ("tuned", "best config tuned for this mode", "#d65a2a", False),
    ("reuse", "max-mode winner, reused", "#2a78d6", True),
    ("cublas", "cuBLAS", "#222222", False),
    ("v5", "M2 v5 default tile", "#8a8a8a", True),
]


def load(size, modes):
    data = {}
    for m in modes:
        p = f"results/tune_all_{size}x{size}x{size}_{m}.csv"
        if not os.path.exists(p):
            continue
        rows = [r for r in csv.DictReader(open(p, newline="")) if r["stage"] == "confirm"]
        for r in rows:
            for k in ("gflops", "gflop_per_J", "avg_W", "energy_J"):
                r[k] = float(r[k])
        tuned = [r for r in rows if r["kind"] == "tuned"]
        if not tuned:
            continue
        pick = {
            "tuned": min(tuned, key=lambda r: r["energy_J"]),
            "reuse": next((r for r in tuned if r["kernel"] == MAX_WINNER), None),
            "cublas": next((r for r in rows if r["kernel"] == "cublas"), None),
            "v5": next((r for r in rows if r["kernel"] == "gemm_v5"), None),
        }
        data[m] = pick
    return data


def panel(o, x0, y0, w, h, modes, data, metric, title, ylabel):
    vals = [data[m][k][metric] for m in modes for k, *_ in SERIES if data[m].get(k)]
    lo, hi = 0, max(vals) * 1.1
    X = lambda i: x0 + (i + 0.5) / len(modes) * w
    Y = lambda v: y0 + h - (v - lo) / (hi - lo) * h
    o(f'<text x="{x0}" y="{y0-14}" font-size="14" font-weight="600">{title}</text>')
    step = 10 ** len(str(int(hi / 5))) / 10
    for mult in (1, 2, 2.5, 5, 10):
        if hi / (step * mult) <= 6:
            step *= mult
            break
    t = 0.0
    while t <= hi:
        o(f'<line x1="{x0}" y1="{Y(t):.1f}" x2="{x0+w}" y2="{Y(t):.1f}" stroke="#eee"/>')
        o(f'<text x="{x0-6}" y="{Y(t)+4:.1f}" text-anchor="end" fill="#555">{t:g}</text>')
        t += step
    o(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#999"/>')
    for i, m in enumerate(modes):
        w_avg = data[m]["tuned"]["avg_W"]
        mhz = data[m]["tuned"]["sm_mhz"]
        o(f'<text x="{X(i):.1f}" y="{y0+h+16}" text-anchor="middle">{m}</text>')
        o(f'<text x="{X(i):.1f}" y="{y0+h+30}" text-anchor="middle" fill="#777" font-size="10">{mhz} MHz, {w_avg:.0f} W</text>')
    o(f'<text transform="translate({x0-45},{y0+h/2}) rotate(-90)" text-anchor="middle">{ylabel}</text>')
    for key, label, col, dashed in SERIES:
        pts = [(X(i), Y(data[m][key][metric])) for i, m in enumerate(modes) if data[m].get(key)]
        if len(pts) > 1:
            d = ' stroke-dasharray="6 4"' if dashed else ""
            o(f'<polyline points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="none" stroke="{col}" stroke-width="2"{d}/>')
        for x, y in pts:
            o(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{col}"/>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--modes", default="max,pl250,c2000,c1500,c1000,c600")
    ap.add_argument("--out", default="results/m4_efficiency.svg")
    a = ap.parse_args()
    data = load(a.size, a.modes.split(","))
    modes = [m for m in a.modes.split(",") if m in data]
    if not modes:
        raise SystemExit("no mode data found")

    W, H = 1100, 520
    out = []
    o = out.append
    o(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
      'font-family="system-ui, sans-serif" font-size="12"><rect width="100%" height="100%" fill="white"/>')
    o(f'<text x="70" y="28" font-size="16" font-weight="600">GEMM {a.size}³ FP32 across power modes '
      '(RTX 5070 Ti, SM clock locks + power limit)</text>')
    panel(o, 80, 70, 430, 330, modes, data, "gflop_per_J", "Energy efficiency (higher is better)", "GFLOP/J (board total)")
    panel(o, 620, 70, 430, 330, modes, data, "gflops", "Throughput", "GFLOP/s")
    lx, ly = 80, 460
    for i, (_, label, col, dashed) in enumerate(SERIES):
        x = lx + i * 250
        d = ' stroke-dasharray="6 4"' if dashed else ""
        o(f'<line x1="{x}" y1="{ly}" x2="{x+24}" y2="{ly}" stroke="{col}" stroke-width="2"{d}/>')
        o(f'<text x="{x+30}" y="{ly+4}">{label}</text>')
    o('</svg>')
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))
    print(f"wrote {a.out} ({len(modes)} modes)")


if __name__ == "__main__":
    main()
