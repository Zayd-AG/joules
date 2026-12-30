#!/usr/bin/env python3
"""M5 roofline: measured ceilings (results/m5_peak.jsonl) vs every measured kernel.

    python scripts/plot_roofline.py [--mode max]
      -> results/m5_roofline.svg, results/m5_roofline.md

Arithmetic intensity = FLOPs / compulsory DRAM bytes (each input read once, each output
written once). That is the algorithm's intensity; a kernel that re-reads data has a lower
effective one, which shows up as distance below the roof.
Two panels: FP32 (CUDA cores) and FP16 tensor cores, each against its own compute roof.
"""
import argparse
import json
import math
import os

R = "results"
# fixed categorical slots 1-3 (validated all-pairs for scatter in light mode)
SLOT = ["#257de0", "#f47230", "#00b894"]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def jl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip().startswith("{")]


def load(mode):
    peak = {r["kernel"]: r for r in jl(f"{R}/m5_peak.jsonl")}
    bw = peak["peak_read"]["gbps"]
    fp32 = peak["peak_fp32"]["gflops"]
    tc = peak["peak_fp16_tc"]["gflops"]
    pts = []  # (panel, family, kernel, ai, gflops)
    for r in jl(f"{R}/m5_reduce_{mode}.jsonl"):
        pts.append(("fp32", "reduction", r["kernel"], r["flops"] / r["bytes"], r["gflops"]))
    for r in jl(f"{R}/m5_softmax_{mode}.jsonl"):
        if r["shape"] == "8192x4096":  # 4096x1024 fits in the 48 MiB L2: not a DRAM roofline point
            pts.append(("fp32", "softmax", r["kernel"], r["flops"] / r["bytes"], r["gflops"]))
    for r in jl(f"{R}/m2_bench.jsonl"):
        if r.get("M") == 4096 and r["kernel"] != "gemm_v0":
            n = 4096
            pts.append(("fp32", "SGEMM", r["kernel"], 2 * n**3 / (3 * 4 * n * n), r["gflops"]))
    for r in jl(f"{R}/m5_hgemm_{mode}.jsonl"):
        pts.append(("tc", "HGEMM", r["kernel"], r["flops"] / r["bytes"], r["gflops"]))
    for r in jl(f"{R}/m5_attn_{mode}.jsonl"):
        pts.append(("tc", "attention", f'{r["kernel"]} {r["shape"].split("_")[1]}', r["flops"] / r["bytes"], r["gflops"]))
    return bw, fp32, tc, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="max")
    a = ap.parse_args()
    bw, fp32, tc, pts = load(a.mode)

    # ---- table
    rows = []
    for panel, fam, k, ai, g in pts:
        peak = fp32 if panel == "fp32" else tc
        ridge = peak / bw
        roof = min(bw * ai, peak)
        rows.append((fam, k, ai, g, roof, g / roof, "memory" if ai < ridge else "compute"))
    with open(f"{R}/m5_roofline.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Roofline ({a.mode} mode)\n\nMeasured ceilings: DRAM read {bw:.0f} GB/s, FP32 {fp32/1e3:.1f} TFLOP/s, "
                f"FP16 tensor (FP32 accumulate) {tc/1e3:.1f} TFLOP/s. Ridge points: FP32 {fp32/bw:.0f} FLOP/B, "
                f"tensor {tc/bw:.0f} FLOP/B.\n\n| family | kernel | intensity (FLOP/B) | GFLOP/s | roof | % of roof | bound by |\n"
                "|---|---|---|---|---|---|---|\n")
        for fam, k, ai, g, roof, frac, b in rows:
            f.write(f"| {fam} | {k} | {ai:.2f} | {g:,.0f} | {roof:,.0f} | {frac*100:.0f}% | {b} |\n")

    # ---- plot
    W, H = 1100, 520
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="system-ui, sans-serif" font-size="12" fill="{INK}"><rect width="100%" height="100%" fill="white"/>',
           f'<text x="70" y="30" font-size="16" font-weight="600">Roofline, RTX 5070 Ti ({a.mode} mode): '
           'measured ceilings vs measured kernels</text>']
    x_lo, x_hi, y_lo, y_hi = 0.1, 4000, 10, 200000

    def panel(x0, y0, w, h, key, peak, title, fams):
        X = lambda v: x0 + (math.log10(v) - math.log10(x_lo)) / (math.log10(x_hi) - math.log10(x_lo)) * w
        Y = lambda v: y0 + h - (math.log10(v) - math.log10(y_lo)) / (math.log10(y_hi) - math.log10(y_lo)) * h
        out.append(f'<text x="{x0}" y="{y0-12}" font-size="14" font-weight="600">{title}</text>')
        for e in range(-1, 4):
            for m in (1,):
                v = m * 10**e
                out.append(f'<line x1="{X(v):.1f}" y1="{y0}" x2="{X(v):.1f}" y2="{y0+h}" stroke="{GRID}"/>')
                out.append(f'<text x="{X(v):.1f}" y="{y0+h+16}" text-anchor="middle" fill="{MUTED}">{v:g}</text>')
        for e in range(1, 6):
            v = 10**e
            out.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x0+w}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
            lab = f"{v/1000:g}T" if v >= 1000 else f"{v:g}G"
            out.append(f'<text x="{x0-6}" y="{Y(v)+4:.1f}" text-anchor="end" fill="{MUTED}">{lab}</text>')
        ridge = peak / bw
        out.append(f'<polyline points="{X(x_lo):.1f},{Y(bw*x_lo):.1f} {X(ridge):.1f},{Y(peak):.1f} {X(x_hi):.1f},{Y(peak):.1f}" '
                   f'fill="none" stroke="{INK}" stroke-width="2"/>')
        out.append(f'<text x="{X(x_hi)-4:.1f}" y="{Y(peak)-6:.1f}" text-anchor="end" fill="{INK}">{peak/1e3:.1f} TFLOP/s measured</text>')
        out.append(f'<text transform="translate({X(0.25):.1f},{Y(bw*0.25)-8:.1f}) rotate(-{math.degrees(math.atan(h/w)):.0f})" '
                   f'fill="{INK}">DRAM {bw:.0f} GB/s</text>')
        out.append(f'<text x="{x0+w/2}" y="{y0+h+34}" text-anchor="middle">arithmetic intensity (FLOP per DRAM byte, log)</text>')
        out.append(f'<text transform="translate({x0-48},{y0+h/2}) rotate(-90)" text-anchor="middle">achieved FLOP/s (log)</text>')
        for i, fam in enumerate(fams):
            fp = [p for p in pts if p[0] == key and p[1] == fam]
            if not fp:
                continue
            for _, _, k, ai, g in sorted(fp, key=lambda p: p[4]):
                out.append(f'<circle cx="{X(ai):.1f}" cy="{Y(g):.1f}" r="4.5" fill="{SLOT[i]}" stroke="white" stroke-width="2">'
                           f'<title>{k}: {g:,.0f} GFLOP/s at {ai:.2f} FLOP/B</title></circle>')
            best = max(fp, key=lambda p: p[4])
            out.append(f'<text x="{X(best[3])+8:.1f}" y="{Y(best[4])+16:.1f}" fill="{INK}">best {fam}: {best[2].split(" ")[0]}</text>')
        # legend row
        for i, fam in enumerate(fams):
            lx = x0 + i * 150
            out.append(f'<circle cx="{lx+5}" cy="{y0+h+56}" r="5" fill="{SLOT[i]}"/><text x="{lx+14}" y="{y0+h+60}">{fam}</text>')

    panel(90, 70, 430, 340, "fp32", fp32, "FP32 (CUDA cores)", ["reduction", "softmax", "SGEMM"])
    panel(640, 70, 430, 340, "tc", tc, "FP16 in, FP32 accumulate (tensor cores)", ["HGEMM", "attention"])
    out.append("</svg>")
    with open(f"{R}/m5_roofline.svg", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))
    print(f"wrote {R}/m5_roofline.svg and {R}/m5_roofline.md ({len(pts)} points)")


if __name__ == "__main__":
    main()
