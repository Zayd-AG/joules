#pragma once
// Inline-PTX helpers shared by the tensor-core kernels (hgemm.cu, attention.cu):
// cp.async (16-byte async global->shared copies), ldmatrix, and mma.sync.m16n8k16
// (FP16 x FP16 -> FP32). Fragment layouts (PTX ISA, m16n8k16, lane = 4*g + q):
//   A (16x16, row): a0=(g, 2q..2q+1)  a1=(g+8, 2q..)  a2=(g, 2q+8..)  a3=(g+8, 2q+8..)
//   B (16x8, col):  b0=(k=2q..2q+1, n=g)  b1=(k=2q+8.., n=g)
//   C (16x8):       c0,c1=(g, 2q..2q+1)   c2,c3=(g+8, 2q..2q+1)

#include <cuda_fp16.h>

namespace joules {
namespace ptx {

__device__ __forceinline__ unsigned smem_u32(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
// cp.async and mma.m16n8k16 need sm_80+. The guard only exists so a deliberately old
// target (build_sm75, used for the native-vs-JIT comparison) still compiles; there the
// v6 kernels trap instead of running.
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define JOULES_SM80 1
#endif
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#ifdef JOULES_SM80
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem));
#else
  __trap();
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#ifdef JOULES_SM80
  asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#ifdef JOULES_SM80
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}
__device__ __forceinline__ void ldmatrix_x4(unsigned (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldmatrix_x4_trans(unsigned (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
#ifndef JOULES_SM80
  __trap();
#else
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}



}  // namespace ptx
}  // namespace joules
