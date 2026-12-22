"""Fused elementwise CUDA kernels of the target forward: residual add + two RMSNorms, RMSNorm, SiLU * up, the
tree-aware gated short convolution (width 7) and q/k RMSNorm + RoPE + sigmoid head gate. Indices are int64_t
(`long` is 32-bit on Windows)."""
from .cuda_build import build

CPP = """
void add_rms2(torch::Tensor x, torch::Tensor o, torch::Tensor w1, torch::Tensor w2, torch::Tensor h);
void rms1(torch::Tensor x, torch::Tensor w, torch::Tensor h);
torch::Tensor silu_mul(torch::Tensor ab);
void conv7(torch::Tensor y, torch::Tensor state, torch::Tensor cidx, torch::Tensor cw, torch::Tensor bx, torch::Tensor z);
void qk_prep(torch::Tensor y, torch::Tensor qn, torch::Tensor kn, torch::Tensor inv, torch::Tensor pos, torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g);
"""

CU = r'''
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>
typedef __nv_bfloat16 bf;
#define S c10::cuda::getCurrentCUDAStream()

__device__ __forceinline__ float bsum(float v, float* sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) sh[w] = v;
  __syncthreads();
  float t = 0.f; int nw = blockDim.x >> 5;
  for (int i = 0; i < nw; ++i) t += sh[i];
  __syncthreads();
  return t;
}

// x += bf(rms(o) ) * w1 ; h = bf(rms(x)) * w2   (one block per row, D = 2048, 256 threads x 8)
__global__ void k_add_rms2(bf* x, const bf* o, const bf* w1, const bf* w2, bf* h, int D) {
  __shared__ float sh[32];
  int r = blockIdx.x; bf* xr = x + (size_t)r * D; const bf* orow = o + (size_t)r * D; bf* hr = h + (size_t)r * D;
  float ov[8], xv[8]; float ss = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { int c = threadIdx.x + i * blockDim.x; ov[i] = __bfloat162float(orow[c]); ss += ov[i] * ov[i]; }
  float inv = rsqrtf(bsum(ss, sh) / D + 1e-5f);
  float s2 = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int c = threadIdx.x + i * blockDim.x;
    float rn = __bfloat162float(__float2bfloat16(ov[i] * inv));
    float add = __bfloat162float(__float2bfloat16(rn * __bfloat162float(w1[c])));
    xv[i] = __bfloat162float(__float2bfloat16(__bfloat162float(xr[c]) + add));
    xr[c] = __float2bfloat16(xv[i]); s2 += xv[i] * xv[i];
  }
  float inv2 = rsqrtf(bsum(s2, sh) / D + 1e-5f);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    int c = threadIdx.x + i * blockDim.x;
    float rn = __bfloat162float(__float2bfloat16(xv[i] * inv2));
    hr[c] = __float2bfloat16(rn * __bfloat162float(w2[c]));
  }
}

__global__ void k_rms1(const bf* x, const bf* w, bf* h, int D) {
  __shared__ float sh[32];
  int r = blockIdx.x; const bf* xr = x + (size_t)r * D; bf* hr = h + (size_t)r * D;
  float xv[8]; float ss = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { int c = threadIdx.x + i * blockDim.x; xv[i] = __bfloat162float(xr[c]); ss += xv[i] * xv[i]; }
  float inv = rsqrtf(bsum(ss, sh) / D + 1e-5f);
  #pragma unroll
  for (int i = 0; i < 8; ++i) { int c = threadIdx.x + i * blockDim.x; hr[c] = __float2bfloat16(__bfloat162float(__float2bfloat16(xv[i] * inv)) * __bfloat162float(w[c])); }
}

__global__ void k_silu_mul(const bf* ab, bf* out, int T, int F) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)T * F) return;
  int t = i / F, f = i % F;
  float a = __bfloat162float(ab[(size_t)t * 2 * F + f]), b = __bfloat162float(ab[(size_t)t * 2 * F + F + f]);
  float s = __bfloat162float(__float2bfloat16(a / (1.f + __expf(-a))));
  out[i] = __float2bfloat16(s * b);
}

// y [T, 3D] = (B, C, x); state [6, D]; cidx [T, 6] into cat(state, bx); cw [D, 7] float. bx = B*x, z = C * conv
__global__ void k_conv7(const bf* y, const bf* st, const int64_t* cidx, const float* cw, bf* bx, bf* z, int T, int D) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)T * D) return;
  int t = i / D, d = i % D;
  const bf* yr = y + (size_t)t * 3 * D;
  float b = __bfloat162float(__float2bfloat16(__bfloat162float(yr[d]) * __bfloat162float(yr[2 * D + d])));
  float acc = cw[d * 7 + 6] * b;
  #pragma unroll
  for (int k = 0; k < 6; ++k) {
    int64_t j = cidx[t * 6 + k]; float v;
    if (j < 6) v = __bfloat162float(st[j * D + d]);
    else { const bf* yj = y + (size_t)(j - 6) * 3 * D; v = __bfloat162float(__float2bfloat16(__bfloat162float(yj[d]) * __bfloat162float(yj[2 * D + d]))); }
    acc += cw[d * 7 + k] * v;
  }
  bx[i] = __float2bfloat16(b);
  float cv = __bfloat162float(__float2bfloat16(acc));
  z[i] = __float2bfloat16(__bfloat162float(yr[D + d]) * cv);
}

// y [T, 3088] = q(2048) k(512) v(512) gate(16). One block of 128 threads per (t, head 0..19): heads 0..15 q, 16..19 k.
__global__ void k_qk_prep(const bf* y, const bf* qn, const bf* kn, const float* inv, const int64_t* pos, bf* q, bf* k, bf* v, bf* g, int T) {
  __shared__ float sh[32]; __shared__ float row[128];
  int t = blockIdx.x / 20, hd = blockIdx.x % 20, c = threadIdx.x;
  const bf* yr = y + (size_t)t * 3088;
  bool isq = hd < 16;
  const bf* src = isq ? yr + hd * 128 : yr + 2048 + (hd - 16) * 128;
  float xv = __bfloat162float(src[c]);
  float iv = rsqrtf(bsum(xv * xv, sh) / 128 + 1e-5f);
  float nv = __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(xv * iv)) * __bfloat162float((isq ? qn : kn)[c])));
  row[c] = nv; __syncthreads();
  int j = c & 63; float fr = (float)pos[t] * inv[j];
  float cs = cosf(fr), sn = sinf(fr);
  float rot = c < 64 ? -row[c + 64] : row[c - 64];
  bf outv = __float2bfloat16(nv * cs + rot * sn);
  if (isq) q[((size_t)t * 16 + hd) * 128 + c] = outv;
  else {
    k[((size_t)t * 4 + hd - 16) * 128 + c] = outv;
    v[((size_t)t * 4 + hd - 16) * 128 + c] = yr[2560 + (hd - 16) * 128 + c];
  }
  if (hd == 0 && c < 16) g[t * 16 + c] = __float2bfloat16(1.f / (1.f + __expf(-__bfloat162float(yr[3072 + c]))));
}

void add_rms2(torch::Tensor x, torch::Tensor o, torch::Tensor w1, torch::Tensor w2, torch::Tensor h) {
  int T = x.size(0), D = x.size(1);
  k_add_rms2<<<T, 256, 0, S>>>((bf*)x.data_ptr(), (const bf*)o.data_ptr(), (const bf*)w1.data_ptr(), (const bf*)w2.data_ptr(), (bf*)h.data_ptr(), D);
}
void rms1(torch::Tensor x, torch::Tensor w, torch::Tensor h) {
  int T = x.size(0), D = x.size(1);
  k_rms1<<<T, 256, 0, S>>>((const bf*)x.data_ptr(), (const bf*)w.data_ptr(), (bf*)h.data_ptr(), D);
}
torch::Tensor silu_mul(torch::Tensor ab) {
  int T = ab.size(0), F = ab.size(1) / 2;
  auto out = torch::empty({T, F}, ab.options());
  size_t n = (size_t)T * F;
  k_silu_mul<<<(n + 255) / 256, 256, 0, S>>>((const bf*)ab.data_ptr(), (bf*)out.data_ptr(), T, F);
  return out;
}
void conv7(torch::Tensor y, torch::Tensor state, torch::Tensor cidx, torch::Tensor cw, torch::Tensor bx, torch::Tensor z) {
  int T = y.size(0), D = y.size(1) / 3; size_t n = (size_t)T * D;
  k_conv7<<<(n + 255) / 256, 256, 0, S>>>((const bf*)y.data_ptr(), (const bf*)state.data_ptr(), (const int64_t*)cidx.data_ptr(), cw.data_ptr<float>(), (bf*)bx.data_ptr(), (bf*)z.data_ptr(), T, D);
}
void qk_prep(torch::Tensor y, torch::Tensor qn, torch::Tensor kn, torch::Tensor inv, torch::Tensor pos, torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g) {
  int T = y.size(0);
  k_qk_prep<<<T * 20, 128, 0, S>>>((const bf*)y.data_ptr(), (const bf*)qn.data_ptr(), (const bf*)kn.data_ptr(), inv.data_ptr<float>(), (const int64_t*)pos.data_ptr(), (bf*)q.data_ptr(), (bf*)k.data_ptr(), (bf*)v.data_ptr(), (bf*)g.data_ptr(), T);
}
'''

_ext = None


def ext():
    global _ext
    if _ext is None:
        _ext = build("lfm3tree_fused", CPP, CU, ["add_rms2", "rms1", "silu_mul", "conv7", "qk_prep"])
    return _ext
