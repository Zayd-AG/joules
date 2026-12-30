// One Llama-style decoder layer for the energy-per-token measurement (M5).
// See include/joules/layer.hpp.

#include "joules/layer.hpp"

#include <cmath>
#include <stdexcept>

#include "joules/attention.hpp"
#include "joules/check.hpp"
#include "joules/hgemm.hpp"
#include "joules/util.hpp"

namespace joules {
namespace {

// RMSNorm over rows of H floats: out = x / rms(x) * gamma (FP16). If y != null, first x += y.
// One block (256 threads) per row.
__global__ void add_rmsnorm(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ gamma,
                            half* __restrict__ out, int H, float eps) {
  const size_t row = blockIdx.x;
  float* xr = x + row * H;
  float ss = 0.f;
  for (int c = threadIdx.x; c < H; c += blockDim.x) {
    float v = xr[c];
    if (y) {
      v += y[row * H + c];
      xr[c] = v;
    }
    ss += v * v;
  }
  __shared__ float part[8];
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((threadIdx.x & 31) == 0) part[threadIdx.x / 32] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    ss = threadIdx.x < blockDim.x / 32 ? part[threadIdx.x] : 0.f;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (threadIdx.x == 0) part[0] = rsqrtf(ss / H + eps);
  }
  __syncthreads();
  const float inv = part[0];
  for (int c = threadIdx.x; c < H; c += blockDim.x) out[row * H + c] = __float2half(xr[c] * inv * gamma[c]);
}

// qkv [T, 3H] FP32 -> Q, K, V [heads, T, hd] FP16
__global__ void split_heads(const float* __restrict__ qkv, half* __restrict__ q, half* __restrict__ k,
                            half* __restrict__ v, int T, int H, int hd) {
  const size_t n = size_t(T) * 3 * H;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const int t = i / (3 * H), c = i % (3 * H), which = c / H, h = (c % H) / hd, d = c % hd;
    half* dst = which == 0 ? q : which == 1 ? k : v;
    dst[(size_t(h) * T + t) * hd + d] = __float2half(qkv[i]);
  }
}

// O [heads, T, hd] -> attn [T, H]
__global__ void merge_heads(const half* __restrict__ o, half* __restrict__ out, int T, int H, int hd) {
  const size_t n = size_t(T) * H;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const int t = i / H, c = i % H, h = c / hd, d = c % hd;
    out[i] = o[(size_t(h) * T + t) * hd + d];
  }
}

// gu [T, 2F] (gate | up) FP32 -> h [T, F] = silu(gate) * up, FP16
__global__ void swiglu(const float* __restrict__ gu, half* __restrict__ h, int T, int F) {
  const size_t n = size_t(T) * F;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    const size_t t = i / F, f = i % F;
    const float g = gu[t * 2 * F + f], u = gu[t * 2 * F + F + f];
    h[i] = __float2half(g / (1.f + __expf(-g)) * u);
  }
}

__global__ void residual_add(float* __restrict__ x, const float* __restrict__ y, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    x[i] += y[i];
}

constexpr unsigned kGrid = 70 * 16;  // grid-stride kernels: enough blocks to fill 70 SMs

}  // namespace

struct TransformerLayer::Buffers {
  DeviceBuffer<half> w_qkv, w_o, w_gu, w_down;  // [K, N] row-major
  DeviceBuffer<float> gamma1, gamma2;
  DeviceBuffer<float> x, y, qkv, gu;  // residual stream and FP32 GEMM outputs
  DeviceBuffer<half> xn, q, k, v, o, attn, h;
  DeviceBuffer<char> attn_ws;
};

namespace {
void fill_half(DeviceBuffer<half>& dst, size_t n, unsigned seed, float a) {
  DeviceBuffer<float> tmp(n);
  tmp.upload(random_floats(n, seed, -a, a));
  to_half(tmp.get(), dst.get(), n, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());
}
}  // namespace

TransformerLayer::TransformerLayer(const LayerShape& s, cublasHandle_t h)
    : shape_(s), handle_(h), b_(std::make_unique<Buffers>()) {
  const size_t T = s.T, H = s.H, F = s.F;
  auto& b = *b_;
  // weights ~ U(-a, a) with a = sqrt(3/K): unit-variance outputs, so FP16 activations stay in range
  b.w_qkv = DeviceBuffer<half>(H * 3 * H);
  fill_half(b.w_qkv, H * 3 * H, 101, std::sqrt(3.f / H));
  b.w_o = DeviceBuffer<half>(H * H);
  fill_half(b.w_o, H * H, 102, std::sqrt(3.f / H));
  b.w_gu = DeviceBuffer<half>(H * 2 * F);
  fill_half(b.w_gu, H * 2 * F, 103, std::sqrt(3.f / H));
  b.w_down = DeviceBuffer<half>(F * H);
  fill_half(b.w_down, F * H, 104, std::sqrt(3.f / F));
  b.gamma1 = DeviceBuffer<float>(H);
  b.gamma1.upload(std::vector<float>(H, 1.f));
  b.gamma2 = DeviceBuffer<float>(H);
  b.gamma2.upload(std::vector<float>(H, 1.f));
  b.x = DeviceBuffer<float>(T * H);
  b.x.upload(random_floats(T * H, 105));
  b.y = DeviceBuffer<float>(T * H);
  b.qkv = DeviceBuffer<float>(T * 3 * H);
  b.gu = DeviceBuffer<float>(T * 2 * F);
  b.xn = DeviceBuffer<half>(T * H);
  for (auto* p : {&b.q, &b.k, &b.v, &b.o, &b.attn}) *p = DeviceBuffer<half>(T * H);
  b.h = DeviceBuffer<half>(T * F);
  AttnArgs probe{s.heads, s.T, s.hd, true};
  b.attn_ws = DeviceBuffer<char>(attn_workspace_bytes(probe));
}

TransformerLayer::~TransformerLayer() = default;

double TransformerLayer::flops() const {
  double f = 0;
  for (const auto& op : ops("ours")) f += op.flops;
  return f;
}

std::vector<LayerOp> TransformerLayer::ops(const std::string& backend) const {
  const LayerShape s = shape_;
  Buffers* b = b_.get();
  const bool ours = backend == "ours";
  const bool flash = backend != "cublas_unfused";

  // pick the GEMM and attention implementations once
  static std::vector<HgemmImpl> hreg;
  static std::vector<AttnImpl> areg;
  if (hreg.empty()) {
    hreg = hgemm_registry(handle_);
    areg = attn_registry(handle_);
  }
  const HgemmImpl* gemm = nullptr;
  for (const auto& g : hreg)
    if (g.name == (ours ? "hgemm_v6_128x256_w64x64_s3" : "cublas_hgemm")) gemm = &g;
  const AttnImpl* attn = nullptr;
  for (const auto& a : areg)
    if (a.name == (flash ? "attn_flash" : "attn_unfused")) attn = &a;
  if (!gemm || !attn) throw std::runtime_error("layer: unknown backend " + backend);

  auto G = [gemm](const char* name, int M, int N, int K, const half* A, const half* B, float* C) {
    const HgemmArgs a{M, N, K, A, B, C};
    if (!gemm->can_run(a)) throw std::runtime_error(std::string("layer: GEMM can't run shape for ") + name);
    return LayerOp{name, a.flops(), [gemm, a](cudaStream_t st) { gemm->launch(a, st); }};
  };
  const int T = s.T, H = s.H, F = s.F, hd = s.hd;
  AttnArgs aa{s.heads, T, hd, true, b->q.get(), b->k.get(), b->v.get(), b->o.get(), b->attn_ws.get()};

  std::vector<LayerOp> v;
  v.push_back({"rmsnorm_1", 0, [=](cudaStream_t st) {
                 add_rmsnorm<<<T, 256, 0, st>>>(b->x.get(), nullptr, b->gamma1.get(), b->xn.get(), H, 1e-5f);
               }});
  v.push_back(G("qkv_proj", T, 3 * H, H, b->xn.get(), b->w_qkv.get(), b->qkv.get()));
  v.push_back({"split_heads", 0, [=](cudaStream_t st) {
                 split_heads<<<kGrid, 256, 0, st>>>(b->qkv.get(), b->q.get(), b->k.get(), b->v.get(), T, H, hd);
               }});
  v.push_back({"attention", aa.flops(), [attn, aa](cudaStream_t st) { attn->launch(aa, st); }});
  v.push_back({"merge_heads", 0, [=](cudaStream_t st) {
                 merge_heads<<<kGrid, 256, 0, st>>>(b->o.get(), b->attn.get(), T, H, hd);
               }});
  v.push_back(G("o_proj", T, H, H, b->attn.get(), b->w_o.get(), b->y.get()));
  v.push_back({"add_rmsnorm_2", 0, [=](cudaStream_t st) {
                 add_rmsnorm<<<T, 256, 0, st>>>(b->x.get(), b->y.get(), b->gamma2.get(), b->xn.get(), H, 1e-5f);
               }});
  v.push_back(G("gate_up_proj", T, 2 * F, H, b->xn.get(), b->w_gu.get(), b->gu.get()));
  v.push_back({"swiglu", 0, [=](cudaStream_t st) { swiglu<<<kGrid, 256, 0, st>>>(b->gu.get(), b->h.get(), T, F); }});
  v.push_back(G("down_proj", T, H, F, b->h.get(), b->w_down.get(), b->y.get()));
  v.push_back({"residual_add", 0, [=](cudaStream_t st) {
                 residual_add<<<kGrid, 256, 0, st>>>(b->x.get(), b->y.get(), size_t(T) * H);
               }});
  return v;
}

}  // namespace joules
