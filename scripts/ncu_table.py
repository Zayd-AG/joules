#!/usr/bin/env python3
"""Turn results/m2_ncu_<kernel>.csv (ncu --csv --page raw) into one comparison table.

  ncu_table.py [results-dir]
"""
import csv
import sys
from pathlib import Path

KERNELS = ["gemm_v0", "gemm_v1", "gemm_v2", "gemm_v3", "gemm_v4", "gemm_v5", "cublas"]

COLS = [  # (header, metric, scale, fmt)
    ("time ms", "gpu__time_duration.sum", None, "{:.2f}"),
    ("DRAM rd MB", "dram__bytes_op_read.sum", 1e-6, "{:.0f}"),
    ("L2 MB", "lts__t_bytes.sum", 1e-6, "{:.0f}"),
    ("smem ld M", "smsp__sass_inst_executed_op_shared_ld.sum", 1e-6, "{:.1f}"),
    ("bank cfl M", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", 1e-6, "{:.1f}"),
    ("inst M", "smsp__inst_executed.sum", 1e-6, "{:.0f}"),
    ("regs", "launch__registers_per_thread", None, "{:.0f}"),
    ("occup %", "sm__warps_active.avg.pct_of_peak_sustained_active", None, "{:.1f}"),
    ("FMA %", "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active", None, "{:.1f}"),
    ("DRAM %", "dram__throughput.avg.pct_of_peak_sustained_elapsed", None, "{:.1f}"),
]


def read(path):
    rows = list(csv.reader(path.open()))
    if len(rows) < 3:
        return None
    hdr, units, vals = rows[0], rows[1], rows[2]  # first profiled kernel
    out = {"_name": vals[hdr.index("Kernel Name")] if "Kernel Name" in hdr else "?"}
    for h, u, v in zip(hdr, units, vals):
        try:
            x = float(v.replace(",", ""))
        except ValueError:
            continue
        # Normalize time to ms whatever unit ncu chose.
        if h == "gpu__time_duration.sum":
            x *= {"ns": 1e-6, "us": 1e-3, "usecond": 1e-3, "ms": 1.0, "msecond": 1.0, "nsecond": 1e-6}.get(u, 1.0)
        if h.endswith("bytes_op_read.sum") or h == "lts__t_bytes.sum":
            x *= {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}.get(u, 1)
        out[h] = x
    return out


def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    print(f"{'kernel':<9}" + "".join(f"{h:>12}" for h, *_ in COLS))
    for k in KERNELS:
        p = d / f"m2_ncu_{k}.csv"
        r = read(p) if p.exists() else None
        if not r:
            print(f"{k:<9}  (no data)")
            continue
        cells = []
        for _, m, scale, fmt in COLS:
            v = r.get(m)
            cells.append("n/a" if v is None else fmt.format(v * scale if scale else v))
        print(f"{k:<9}" + "".join(f"{c:>12}" for c in cells))
    if (d / "m2_ncu_cublas.csv").exists():
        r = read(d / "m2_ncu_cublas.csv")
        if r:
            print(f"\ncuBLAS kernel: {r['_name'][:100]}")


if __name__ == "__main__":
    main()
