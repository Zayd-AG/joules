#!/usr/bin/env python3
"""M5 across power modes: energy per token for the transformer layer, and the best
energy for each workload, in every mode the sweep measured.

    python scripts/m5_modes.py  -> results/m5_modes.md, results/m5_energy_per_token.svg
"""
import json
import os

R = "results"
MODES = ["max", "pl250", "c2000", "c1500", "c1000", "c600"]
LABEL = {"max": "300 W", "pl250": "250 W", "c2000": "2000 MHz", "c1500": "1500 MHz", "c1000": "1000 MHz", "c600": "600 MHz"}
SERIES = [("layer_cublas_flash", "cuBLAS GEMMs + our flash attention", "#257de0"),
          ("layer_ours", "all our kernels", "#f47230"),
          ("layer_cublas_unfused", "cuBLAS GEMMs + unfused attention", "#00b894")]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def jl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip().startswith("{")]


def main():
    modes = [m for m in MODES if os.path.exists(f"{R}/m5_layer_{m}.jsonl")]
    layer = {m: {r["kernel"]: r for r in jl(f"{R}/m5_layer_{m}.jsonl")} for m in modes}
    out = ["# M5 across power modes\n",
           "One Llama-7B decoder layer, prefill of 2048 tokens. Energy is whole-board (NVML), per token, per layer; "
           "multiply by 32 for the full model.\n",
           "| mode | " + " | ".join(f"{lab} mJ/token" for _, lab, _ in SERIES) + " | flash vs unfused | ms per layer (cuBLAS+flash) |",
           "|---|" + "---|" * (len(SERIES) + 2)]
    for m in modes:
        L = layer[m]
        cells = [f'{L[k]["mJ_per_token"]:.3f}' if k in L else "-" for k, _, _ in SERIES]
        save = ""
        if "layer_cublas_flash" in L and "layer_cublas_unfused" in L:
            save = f'{(1 - L["layer_cublas_flash"]["energy_J"] / L["layer_cublas_unfused"]["energy_J"]) * 100:.0f}% less'
        t = f'{L["layer_cublas_flash"]["time_s"] * 1e3:.2f}' if "layer_cublas_flash" in L else "-"
        out.append(f"| {LABEL[m]} | " + " | ".join(cells) + f" | {save} | {t} |")
    best = min(((m, layer[m]["layer_cublas_flash"]["mJ_per_token"]) for m in modes if "layer_cublas_flash" in layer[m]),
               key=lambda x: x[1], default=None)
    if best and "max" in layer:
        base = layer["max"]["layer_cublas_flash"]
        bm = layer[best[0]]["layer_cublas_flash"]
        out.append(f"\nMost efficient mode for the layer: **{LABEL[best[0]]}**, {best[1]:.3f} mJ/token, "
                   f"{(1 - best[1] / base['mJ_per_token']) * 100:.0f}% less energy than 300 W, "
                   f"{(bm['time_s'] / base['time_s'] - 1) * 100:.0f}% slower.\n")

    # best energy per workload per mode
    out += ["\n## Lowest energy per workload, by mode\n",
            "| workload | " + " | ".join(LABEL[m] for m in modes) + " |", "|---|" + "---|" * len(modes)]
    def best_of(op, pred, field="energy_J"):
        row = []
        for m in modes:
            rs = [r for r in jl(f"{R}/m5_{op}_{m}.jsonl") if pred(r)]
            if not rs:
                row.append("-")
                continue
            b = min(rs, key=lambda r: r[field])
            row.append(f'{b[field]*1e3:.2f} mJ ({b["kernel"].replace(op + "_", "").replace("hgemm_", "")})')
        return row
    for name, op, pred in [("reduce 2^26 floats", "reduce", lambda r: True),
                           ("softmax 8192x4096", "softmax", lambda r: r["shape"] == "8192x4096"),
                           ("HGEMM 4096³", "hgemm", lambda r: True),
                           ("attention S=4096 causal", "attn", lambda r: "s4096" in r["shape"])]:
        out.append(f"| {name} | " + " | ".join(best_of(op, pred)) + " |")
    with open(f"{R}/m5_modes.md", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out) + "\n")

    # ---- plot: energy per token vs mode, one line per layer build (categorical x)
    W, H, x0, y0, w, h = 900, 470, 90, 60, 620, 320
    vals = [layer[m][k]["mJ_per_token"] for m in modes for k, _, _ in SERIES if k in layer[m]]
    lo, hi = 0.0, max(vals) * 1.1
    X = lambda i: x0 + (i + 0.5) / len(modes) * w
    Y = lambda v: y0 + h - (v - lo) / (hi - lo) * h
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         f'font-family="system-ui, sans-serif" font-size="12" fill="{INK}"><rect width="100%" height="100%" fill="white"/>',
         f'<text x="{x0}" y="30" font-size="16" font-weight="600">Energy per token, one Llama-7B layer (2048-token prefill), by power mode</text>']
    step = 0.25 if hi < 2 else 0.5
    v = 0.0
    while v <= hi:
        s.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x0+w}" y2="{Y(v):.1f}" stroke="{GRID}"/>'
                 f'<text x="{x0-6}" y="{Y(v)+4:.1f}" text-anchor="end" fill="{MUTED}">{v:.2f}</text>')
        v += step
    for i, m in enumerate(modes):
        s.append(f'<text x="{X(i):.1f}" y="{y0+h+18}" text-anchor="middle" fill="{MUTED}">{LABEL[m]}</text>')
    s.append(f'<text transform="translate({x0-50},{y0+h/2}) rotate(-90)" text-anchor="middle">mJ per token (lower is better)</text>')
    for k, lab, col in SERIES:
        pts = [(i, layer[m][k]["mJ_per_token"]) for i, m in enumerate(modes) if k in layer[m]]
        if not pts:
            continue
        s.append(f'<polyline points="{" ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in pts)}" fill="none" stroke="{col}" stroke-width="2"/>')
        for i, v in pts:
            s.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{col}" stroke="white" stroke-width="2">'
                     f'<title>{lab}, {LABEL[modes[i]]}: {v:.3f} mJ/token</title></circle>')
        i, v = pts[-1]
        s.append(f'<text x="{X(i)+10:.1f}" y="{Y(v)+4:.1f}">{lab}</text>')
    s.append("</svg>")
    with open(f"{R}/m5_energy_per_token.svg", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(s))
    print("\n".join(out))


if __name__ == "__main__":
    main()
