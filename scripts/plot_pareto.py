#!/usr/bin/env python3
"""Time vs. energy scatter of a joules_tune CSV, with the Pareto frontier.

Writes a standalone SVG (stdlib only, no matplotlib needed).

    python3 scripts/plot_pareto.py results/tune_all_4096x4096x4096_max.csv
    python3 scripts/plot_pareto.py in.csv -o results/pareto.svg --title "4096^3, max mode"

Each tuned config appears once: its confirmed measurement if it reached the
confirm stage, otherwise its screen measurement (hollow marker). Baselines
(M2 v5, cuBLAS) are labelled reference points. The frontier is drawn through
confirmed tuned configs only, the same set joules_tune picks winners from.
"""
import argparse
import csv
import math
import os
import sys

COLORS = {"gemm_v5": "#2a78d6", "gemm_v5b": "#d65a2a"}  # blue, orange
BASE_COLOR = "#222222"
W, H = 900, 600
ML, MR, MT, MB = 80, 230, 50, 60  # margins; legend lives in the right margin


def load(path):
    rows = list(csv.DictReader(open(path, newline="")))
    for r in rows:
        r["ms"] = float(r["time_s"]) * 1e3
        r["J"] = float(r["energy_J"])
        for k in ("pareto", "win_time", "win_energy", "win_edp", "win_cap"):
            r[k] = r.get(k, "0") == "1"
    return rows


def nice_ticks(lo, hi, n=6):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t = math.ceil(lo / step) * step
    ticks = []
    while t <= hi + 1e-12:
        ticks.append(round(t, 10))
        t += step
    return ticks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("-o", "--out")
    ap.add_argument("--title")
    a = ap.parse_args()
    rows = load(a.csv)
    if not rows:
        sys.exit("empty CSV")

    confirmed = {r["kernel"]: r for r in rows if r["stage"] == "confirm"}
    points = list(confirmed.values())
    points += [r for r in rows if r["stage"] == "screen" and r["kernel"] not in confirmed]
    tuned = [r for r in points if r["kind"] == "tuned"]
    base = [r for r in points if r["kind"] == "baseline"]

    xs = [r["ms"] for r in points]
    ys = [r["J"] for r in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    px, py = (x1 - x0) * 0.06 or 0.1, (y1 - y0) * 0.08 or 0.1
    x0, x1, y0, y1 = max(0, x0 - px), x1 + px, max(0, y0 - py), y1 + py

    def X(v):
        return ML + (v - x0) / (x1 - x0) * (W - ML - MR)

    def Y(v):
        return H - MB - (v - y0) / (y1 - y0) * (H - MT - MB)

    out = []
    o = out.append
    o(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
      'font-family="system-ui, sans-serif" font-size="12">')
    o(f'<rect width="{W}" height="{H}" fill="white"/>')
    first = rows[0]
    title = a.title or f'GEMM {first["M"]}x{first["N"]}x{first["K"]}, mode {first["mode"]}: time vs energy'
    o(f'<text x="{ML}" y="28" font-size="16" font-weight="600">{title}</text>')

    # grid + axes
    for t in nice_ticks(x0, x1):
        o(f'<line x1="{X(t):.1f}" y1="{MT}" x2="{X(t):.1f}" y2="{H-MB}" stroke="#eee"/>')
        o(f'<text x="{X(t):.1f}" y="{H-MB+18}" text-anchor="middle" fill="#555">{t:g}</text>')
    for t in nice_ticks(y0, y1):
        o(f'<line x1="{ML}" y1="{Y(t):.1f}" x2="{W-MR}" y2="{Y(t):.1f}" stroke="#eee"/>')
        o(f'<text x="{ML-8}" y="{Y(t)+4:.1f}" text-anchor="end" fill="#555">{t:g}</text>')
    o(f'<rect x="{ML}" y="{MT}" width="{W-ML-MR}" height="{H-MT-MB}" fill="none" stroke="#999"/>')
    o(f'<text x="{(ML+W-MR)/2}" y="{H-18}" text-anchor="middle">time per GEMM (ms) — lower is faster</text>')
    o(f'<text transform="translate(22,{(MT+H-MB)/2}) rotate(-90)" text-anchor="middle">'
      'energy per GEMM (J, board total) — lower is better</text>')

    # frontier
    front = sorted([r for r in tuned if r["pareto"]], key=lambda r: r["ms"])
    if len(front) > 1:
        pts = " ".join(f"{X(r['ms']):.1f},{Y(r['J']):.1f}" for r in front)
        o(f'<polyline points="{pts}" fill="none" stroke="#111" stroke-width="1.5" stroke-dasharray="5 3"/>')

    # tuned points
    for r in tuned:
        c = COLORS.get(r["variant"], "#888")
        conf = r["stage"] == "confirm"
        rad = 5 if conf else 3.5
        fill = c if conf else "white"
        o(f'<circle cx="{X(r["ms"]):.1f}" cy="{Y(r["J"]):.1f}" r="{rad}" fill="{fill}" stroke="{c}" '
          f'stroke-width="1.3" opacity="{1 if conf else 0.75}"><title>{r["kernel"]}: {r["ms"]:.3f} ms, '
          f'{r["J"]:.3f} J, {float(r["avg_W"]):.0f} W ({r["stage"]})</title></circle>')

    # winner labels
    labels = {}
    for key, tag in (("win_time", "fastest"), ("win_energy", "least energy"), ("win_edp", "best EDP"),
                     ("win_cap", "fastest under cap")):
        for r in tuned:
            if r[key]:
                labels.setdefault(r["kernel"], []).append(tag)
    for i, (k, tags) in enumerate(labels.items()):
        r = confirmed[k]
        o(f'<text x="{X(r["ms"])+8:.1f}" y="{Y(r["J"])-8-12*i:.1f}" font-weight="600">'
          f'{k.replace("gemm_", "")} ({", ".join(tags)})</text>')

    # baselines
    for r in base:
        x, y = X(r["ms"]), Y(r["J"])
        o(f'<rect x="{x-5:.1f}" y="{y-5:.1f}" width="10" height="10" fill="{BASE_COLOR}">'
          f'<title>{r["kernel"]}: {r["ms"]:.3f} ms, {r["J"]:.3f} J</title></rect>')
        name = "cuBLAS" if r["kernel"] == "cublas" else r["kernel"].replace("gemm_", "") + " (M2 default)"
        o(f'<text x="{x+9:.1f}" y="{y+4:.1f}" fill="{BASE_COLOR}">{name}</text>')

    # legend
    lx, ly = W - MR + 20, MT + 10
    items = [("circle", COLORS["gemm_v5"], True, "v5 config (confirmed)"),
             ("circle", COLORS["gemm_v5b"], True, "v5b config (confirmed)"),
             ("circle", "#777", False, "screened only (short protocol)"),
             ("rect", BASE_COLOR, True, "baseline"),
             ("line", "#111", True, "Pareto frontier")]
    for i, (shape, c, filled, text) in enumerate(items):
        y = ly + i * 22
        if shape == "circle":
            o(f'<circle cx="{lx+6}" cy="{y}" r="5" fill="{c if filled else "white"}" stroke="{c}"/>')
        elif shape == "rect":
            o(f'<rect x="{lx+1}" y="{y-5}" width="10" height="10" fill="{c}"/>')
        else:
            o(f'<line x1="{lx-2}" y1="{y}" x2="{lx+14}" y2="{y}" stroke="{c}" stroke-dasharray="5 3" stroke-width="1.5"/>')
        o(f'<text x="{lx+20}" y="{y+4}">{text}</text>')
    o(f'<text x="{lx}" y="{ly+5*22+14}" fill="#666" font-size="11">Up-right = worse on both axes.</text>')
    o("</svg>")

    dst = a.out or os.path.splitext(a.csv)[0] + "_pareto.svg"
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))
    print(f"wrote {dst}  ({len(tuned)} tuned, {len(confirmed)} confirmed, {len(front)} on frontier)")


if __name__ == "__main__":
    main()
