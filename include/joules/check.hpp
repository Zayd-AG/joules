#pragma once
// Error-checking macros. Any failure is fatal: a benchmark that silently
// continues after an error produces numbers you can't trust.

#include <cstdio>
#include <cstdlib>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <nvml.h>

#define CUDA_CHECK(expr)                                                        \
  do {                                                                          \
    cudaError_t jl_err_ = (expr);                                                    \
    if (jl_err_ != cudaSuccess) {                                                    \
      std::fprintf(stderr, "CUDA error: %s\n  at %s:%d\n  in %s\n",             \
                   cudaGetErrorString(jl_err_), __FILE__, __LINE__, #expr);          \
      std::exit(EXIT_FAILURE);                                                  \
    }                                                                           \
  } while (0)

#define NVML_CHECK(expr)                                                        \
  do {                                                                          \
    nvmlReturn_t jl_nvml_ = (expr);                                                   \
    if (jl_nvml_ != NVML_SUCCESS) {                                                   \
      std::fprintf(stderr, "NVML error: %s\n  at %s:%d\n  in %s\n",             \
                   nvmlErrorString(jl_nvml_), __FILE__, __LINE__, #expr);             \
      std::exit(EXIT_FAILURE);                                                  \
    }                                                                           \
  } while (0)

#define CUBLAS_CHECK(expr)                                                      \
  do {                                                                          \
    cublasStatus_t jl_blas_ = (expr);                                                 \
    if (jl_blas_ != CUBLAS_STATUS_SUCCESS) {                                          \
      std::fprintf(stderr, "cuBLAS error: %s\n  at %s:%d\n  in %s\n",           \
                   cublasGetStatusString(jl_blas_), __FILE__, __LINE__, #expr);       \
      std::exit(EXIT_FAILURE);                                                  \
    }                                                                           \
  } while (0)
