# Results measured with the accidental JIT build (M1–M4, M3b, early M5)

Until M5, `CMakeLists.txt` set the CUDA architecture *after* `project()`, which had already
filled in nvcc's default (sm_75). Every kernel therefore shipped as compute_75 PTX and was
JIT-compiled by the driver for the RTX 5070 Ti. For most kernels this changed little (v5b and
cuBLAS within 1%), but the register allocation differed: gemm_v5 used 141 registers instead of
111, which halved its occupancy and its speed (11.9 vs 24.5 TFLOP/s). See `results/M5_RESULTS.md`
and `results/m5_jit_vs_native.jsonl` / `m5_ncu_{jit,native}_*.csv`.

This folder is a frozen copy of every result file from before the fix. The files of the same
names in `results/` are re-measured with the native sm_120 build.
