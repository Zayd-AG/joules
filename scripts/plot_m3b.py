#!/usr/bin/env python3
"""M3b plot: best energy found vs. configs measured (random vs. model-guided search). Stdlib SVG.

    python3 scripts/plot_m3b.py [--json results/m3b_search.json] [--group 4096x4096x4096/c1500]
      -> results/m3b_search.svg

Left panel: one (size, mode) group. Right panel: mean over all groups.
Y = best energy found so far / true optimum (1.0 = found the best config). Mean over seeds.
"""
import argparse
import json

STRATS = [("random", "random search", "#8a8a8a"), ("guided", "model-guided (from scratch)", "#2a78d6"),
          ("guided+prior", "model-guided + history of other modes/sizes", "#d65a2a")]


def panel(o, x0, y0, w, h, curves, title, nmax=60, ymax=1.5):
    X = lambda n: x0 + (n - 1) / (nmax - 1) * w
    Y = lambda v: y0 + h - (min(v, ymax) - 1.0) / (ymax - 1.0) * h
    o(f'<text x="{x0}" y="{y0-12}" font-size="14" font-weight="600">{title}</text>')
    for v in (1.0, 1.05, 1.1, 1.2, 1.3, 1.4, 1.5):
        if v > ymax:
            continue
        o(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x0+w}" y2="{Y(v):.1f}" stroke="{"#f2c9b8" if v == 1.05 else "#eee"}"/>')
        o(f'<text x="{x0-6}" y="{Y(v)+4:.1f}" text-anchor="end" fill="#555">{v:.2f}</text>')
    for n in (1, 10, 20, 30, 40, 50, 60):
        if n <= nmax:
            o(f'<text x="{X(n):.1f}" y="{y0+h+16}" text-anchor="middle" fill="#555">{n}</text>')
    o(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#999"/>')
    o(f'<text x="{x0+w-4}" y="{Y(1.05)-4:.1f}" text-anchor="end" fill="#c0603a" font-size="10">within 5%</text>')
    o(f'<text x="{x0+w/2}" y="{y0+h+34}" text-anchor="middle">configs measured</text>')
    o(f'<text transform="translate({x0-48},{y0+h/2}) rotate(-90)" text-anchor="middle">best energy found ÷ true optimum</text>')
    for key, _, col in STRATS:
        c = curves.get(key)
        if not c:
            continue
        pts = " ".join(f"{X(i+1):.1f},{Y(v):.1f}" for i, v in enumerate(c[:nmax]))
        o(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2"/>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="results/m3b_search.json")
    ap.add_argument("--group", default="4096x4096x4096/c1500")
    ap.add_argument("--out", default="results/m3b_search.svg")
    a = ap.parse_args()
    data = json.load(open(a.json))
    groups = list(data)
    one = {k: v["mean"] for k, v in data[a.group].items()}
    avg = {}
    for key, *_ in STRATS:
        cs = [data[g][key]["mean"] for g in groups if key in data[g]]
        n = min(len(c) for c in cs)
        avg[key] = [sum(c[i] for c in cs) / len(cs) for i in range(n)]

    W, H = 1100, 500
    out = []
    o = out.append
    o(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
      'font-family="system-ui, sans-serif" font-size="12"><rect width="100%" height="100%" fill="white"/>')
    o('<text x="80" y="28" font-size="16" font-weight="600">Learned cost model (gradient-boosted trees): '
      'search efficiency on the 117-config GEMM space</text>')
    panel(o, 90, 70, 420, 320, one, f"{a.group.replace('x4096x4096', '³')} (mean over seeds)")
    panel(o, 630, 70, 420, 320, avg, f"mean over all {len(groups)} (size, mode) groups")
    for i, (_, label, col) in enumerate(STRATS):
        x = 90 + i * 330
        o(f'<line x1="{x}" y1="455" x2="{x+24}" y2="455" stroke="{col}" stroke-width="2.2"/>')
        o(f'<text x="{x+30}" y="459">{label}</text>')
    o("</svg>")
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
