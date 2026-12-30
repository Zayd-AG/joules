cmake_minimum_required(VERSION 3.24)

# RTX 5070 Ti = Blackwell consumer, compute capability 12.0. This must come BEFORE
# project(): project() fills in nvcc's default (sm_75) otherwise, and the old
# "if(NOT DEFINED ...)" check placed after it never fired -> every kernel shipped as
# compute_75 PTX that the driver JIT-compiled at load time (found in M5 when cp.async,
# an sm_80+ instruction, refused to assemble).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 120)
endif()
project(joules LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

option(JOULES_ALLOW_UNSUPPORTED_COMPILER
       "Pass -allow-unsupported-compiler to nvcc (host GCC newer than nvcc supports)" OFF)

find_package(CUDAToolkit REQUIRED)

add_library(joules_core
  src/power.cpp
  src/bench.cpp
  src/kernels/gemm.cu
  src/kernels/gemm_tune_v5.cu
  src/kernels/gemm_tune_v5b.cu
  src/kernels/burn.cu
  src/kernels/reduce.cu
  src/kernels/softmax.cu
  src/kernels/peak.cu
  src/kernels/hgemm.cu
  src/kernels/attention.cu
  src/kernels/layer.cu
  src/allocator.cpp
)
target_include_directories(joules_core PUBLIC include)
target_link_libraries(joules_core PUBLIC CUDA::cudart CUDA::cublas CUDA::nvml)
# Identifies the build in cached measurements (apps/joules_tune.cpp), e.g. "sm120".
list(JOIN CMAKE_CUDA_ARCHITECTURES "-" _joules_archs)
target_compile_definitions(joules_core PUBLIC JOULES_BUILD_TAG="sm${_joules_archs}")
target_compile_options(joules_core PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
  $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>)

if(JOULES_ALLOW_UNSUPPORTED_COMPILER)
  target_compile_options(joules_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler>)
endif()

foreach(app power_probe joules_bench gemm_profile joules_tune joules_ops alloc_bench)
  add_executable(${app} apps/${app}.cpp)
  target_link_libraries(${app} PRIVATE joules_core)
endforeach()

enable_testing()
add_executable(test_gemm tests/test_gemm.cpp)
target_link_libraries(test_gemm PRIVATE joules_core)
add_test(NAME gemm_correctness COMMAND test_gemm)
add_executable(test_ops tests/test_ops.cpp)
target_link_libraries(test_ops PRIVATE joules_core)
add_test(NAME ops_correctness COMMAND test_ops)
add_executable(test_alloc tests/test_alloc.cu)
target_link_libraries(test_alloc PRIVATE joules_core)
add_test(NAME allocator COMMAND test_alloc)
