"""Exact Q4_0 linear layers on tensor cores (mma.sync m16n8k16, bf16 x bf16 -> f32) for 16-row inputs: the tree
verify (anchor + 15 nodes) and the 16-row draft block. Longer inputs (prefill) dequantize to BF16 and use cuBLAS.

Layout: the weights are repacked so that one warp reads 128 contiguous bytes per (8 output columns x 32-element
block); lane (g, t) holds bytes qs[2t], qs[2t+1], qs[2t+8], qs[2t+9] of column g, which is exactly its B fragment for
both k16 halves. A nibble n placed in the mantissa of bf16 0x4300 (=128) gives 128+n; subtracting 136 gives n-8.
"""
import torch

from .cuda_build import build

CPP = ("torch::Tensor q4mm16b(torch::Tensor x, torch::Tensor wq, torch::Tensor wd, int64_t N, int64_t K, int64_t warps); "
       "torch::Tensor q4mm16c(torch::Tensor x, torch::Tensor wq, torch::Tensor wd, int64_t N, int64_t K, int64_t warps); "
       "torch::Tensor q4deq(torch::Tensor wq, torch::Tensor wd, int64_t N, int64_t K);")
CU = r'''
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>

template <int G>
__global__ void k2_q4mm16(const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ wq, const half* __restrict__ wd,
                          __nv_bfloat16* __restrict__ out, int N, int K) {
  extern __shared__ float red[];
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, W = blockDim.x >> 5;
  int ngroups = N >> 3, grp0 = blockIdx.x * G;
  int g = lane >> 2, t = lane & 3, nb = K >> 5, ks = K >> 1;
  const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x);
  float acc[G][4];
  #pragma unroll
  for (int j = 0; j < G; ++j) { acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f; }
  for (int b = w; b < nb; b += W) {
    uint32_t a[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      int kc = ((b * 32 + h * 16) >> 1) + t;
      a[h][0] = __ldg(x32 + g * ks + kc); a[h][1] = __ldg(x32 + (g + 8) * ks + kc);
      a[h][2] = __ldg(x32 + g * ks + kc + 4); a[h][3] = __ldg(x32 + (g + 8) * ks + kc + 4);
    }
    uint32_t wv[G]; float2 dv[G];
    #pragma unroll
    for (int j = 0; j < G; ++j) {
      int grp = min(grp0 + j, ngroups - 1);
      wv[j] = __ldg(wq + ((size_t)grp * nb + b) * 32 + lane);
      dv[j] = __half22float2(__ldg(reinterpret_cast<const half2*>(wd) + ((size_t)grp * nb + b) * 4 + t));
    }
    #pragma unroll
    for (int j = 0; j < G; ++j) {
      float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        int sh = h * 4; uint32_t q = wv[j];
        __nv_bfloat162 bq0 = __floats2bfloat162_rn((float)((int)((q >> sh) & 15) - 8), (float)((int)((q >> (8 + sh)) & 15) - 8));
        __nv_bfloat162 bq1 = __floats2bfloat162_rn((float)((int)((q >> (16 + sh)) & 15) - 8), (float)((int)((q >> (24 + sh)) & 15) - 8));
        uint32_t r0 = *reinterpret_cast<uint32_t*>(&bq0), r1 = *reinterpret_cast<uint32_t*>(&bq1);
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a[h][0]), "r"(a[h][1]), "r"(a[h][2]), "r"(a[h][3]), "r"(r0), "r"(r1));
      }
      acc[j][0] += c0 * dv[j].x; acc[j][1] += c1 * dv[j].y; acc[j][2] += c2 * dv[j].x; acc[j][3] += c3 * dv[j].y;
    }
  }
  #pragma unroll
  for (int j = 0; j < G; ++j)
    #pragma unroll
    for (int i = 0; i < 4; ++i) red[((w * G + j) * 4 + i) * 32 + lane] = acc[j][i];
  __syncthreads();
  for (int idx = threadIdx.x; idx < G * 4 * 32; idx += blockDim.x) {
    int j = idx / 128, i = (idx / 32) & 3, l = idx & 31;
    float s = 0.f;
    for (int ww = 0; ww < W; ++ww) s += red[((ww * G + j) * 4 + i) * 32 + l];
    int grp = grp0 + j; if (grp >= ngroups) continue;
    int gg = l >> 2, tt = l & 3;
    int n = grp * 8 + 2 * tt + (i & 1), m = gg + (i >> 1) * 8;
    out[m * N + n] = __float2bfloat16(s);
  }
}

torch::Tensor q4mm16b(torch::Tensor x, torch::Tensor wq, torch::Tensor wd, int64_t N, int64_t K, int64_t warps) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto out = torch::empty({16, N}, x.options());
  const int G = 4; int ngroups = N / 8;
  dim3 grid((ngroups + G - 1) / G);
  size_t sm = (size_t)warps * G * 4 * 32 * sizeof(float);
  k2_q4mm16<G><<<grid, warps * 32, sm, stream>>>((const __nv_bfloat16*)x.data_ptr(), (const uint32_t*)wq.data_ptr(),
      (const half*)wd.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (int)N, (int)K);
  return out;
}

template <int G, int U>
__global__ void k3_q4mm16(const __nv_bfloat16* __restrict__ x, const uint32_t* __restrict__ wq, const half* __restrict__ wd,
                          __nv_bfloat16* __restrict__ out, int N, int K) {
  extern __shared__ float red[];
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5, W = blockDim.x >> 5;
  int ngroups = N >> 3, grp0 = blockIdx.x * G;
  int g = lane >> 2, t = lane & 3, nb = K >> 5, ks = K >> 1;
  const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x);
  const half2* d2 = reinterpret_cast<const half2*>(wd);
  float acc[G][4];
  #pragma unroll
  for (int j = 0; j < G; ++j) { acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f; }
  int grp[G];
  #pragma unroll
  for (int j = 0; j < G; ++j) grp[j] = min(grp0 + j, ngroups - 1);
  for (int bb = w * U; bb < nb; bb += W * U) {
    uint32_t a[U][2][4]; uint32_t wv[U][G]; half2 dv[U][G];
    #pragma unroll
    for (int u = 0; u < U; ++u) {
      int b = bb + u;
      #pragma unroll
      for (int j = 0; j < G; ++j) {
        wv[u][j] = __ldg(wq + ((size_t)grp[j] * nb + b) * 32 + lane);
        dv[u][j] = __ldg(d2 + ((size_t)grp[j] * nb + b) * 4 + t);
      }
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        int kc = ((b * 32 + h * 16) >> 1) + t;
        a[u][h][0] = __ldg(x32 + g * ks + kc); a[u][h][1] = __ldg(x32 + (g + 8) * ks + kc);
        a[u][h][2] = __ldg(x32 + g * ks + kc + 4); a[u][h][3] = __ldg(x32 + (g + 8) * ks + kc + 4);
      }
    }
    #pragma unroll
    for (int u = 0; u < U; ++u) {
      #pragma unroll
      for (int j = 0; j < G; ++j) {
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        uint32_t q = wv[u][j];
        // nibble n in the mantissa of bf16 0x4300 (=128) gives 128+n; subtracting 136 gives n-8 exactly
        uint32_t rr[2][2];
        rr[0][0] = (q & 0x0000000Fu) | ((q << 8) & 0x000F0000u) | 0x43004300u;
        rr[0][1] = ((q >> 16) & 0x0000000Fu) | ((q >> 8) & 0x000F0000u) | 0x43004300u;
        rr[1][0] = ((q >> 4) & 0x0000000Fu) | ((q << 4) & 0x000F0000u) | 0x43004300u;
        rr[1][1] = ((q >> 20) & 0x0000000Fu) | ((q >> 12) & 0x000F0000u) | 0x43004300u;
        const __nv_bfloat162 k136 = __floats2bfloat162_rn(136.f, 136.f);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          __nv_bfloat162 bq0 = __hsub2(*reinterpret_cast<__nv_bfloat162*>(&rr[h][0]), k136);
          __nv_bfloat162 bq1 = __hsub2(*reinterpret_cast<__nv_bfloat162*>(&rr[h][1]), k136);
          uint32_t r0 = *reinterpret_cast<uint32_t*>(&bq0), r1 = *reinterpret_cast<uint32_t*>(&bq1);
          asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
              : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a[u][h][0]), "r"(a[u][h][1]), "r"(a[u][h][2]), "r"(a[u][h][3]), "r"(r0), "r"(r1));
        }
        float2 d = __half22float2(dv[u][j]);
        acc[j][0] += c0 * d.x; acc[j][1] += c1 * d.y; acc[j][2] += c2 * d.x; acc[j][3] += c3 * d.y;
      }
    }
  }
  #pragma unroll
  for (int j = 0; j < G; ++j)
    #pragma unroll
    for (int i = 0; i < 4; ++i) red[((w * G + j) * 4 + i) * 32 + lane] = acc[j][i];
  __syncthreads();
  for (int idx = threadIdx.x; idx < G * 4 * 32; idx += blockDim.x) {
    int j = idx / 128, i = (idx / 32) & 3, l = idx & 31;
    float s = 0.f;
    for (int ww = 0; ww < W; ++ww) s += red[((ww * G + j) * 4 + i) * 32 + l];
    int gp = grp0 + j; if (gp >= ngroups) continue;
    int gg = l >> 2, tt = l & 3;
    out[(gg + (i >> 1) * 8) * N + gp * 8 + 2 * tt + (i & 1)] = __float2bfloat16(s);
  }
}

torch::Tensor q4mm16c(torch::Tensor x, torch::Tensor wq, torch::Tensor wd, int64_t N, int64_t K, int64_t warps) {
  auto stream = c10::cuda::getCurrentCUDAStream();
  auto out = torch::empty({16, N}, x.options());
  int ngroups = N / 8;
  size_t sm = (size_t)warps * 4 * 4 * 32 * sizeof(float);
  k3_q4mm16<4, 4><<<dim3((ngroups + 3) / 4), warps * 32, sm, stream>>>((const __nv_bfloat16*)x.data_ptr(), (const uint32_t*)wq.data_ptr(),
      (const half*)wd.data_ptr(), (__nv_bfloat16*)out.data_ptr(), (int)N, (int)K);
  return out;
}

__global__ void k_q4deq(const uint32_t* __restrict__ wq, const half* __restrict__ wd, __nv_bfloat16* __restrict__ W, int N, int K) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  int nb = K >> 5; size_t total = (size_t)(N >> 3) * nb * 32;
  if (i >= total) return;
  int lane = i & 31; size_t gb = i >> 5; int b = gb % nb; int grp = gb / nb;
  int g = lane >> 2, t = lane & 3;
  uint32_t w = wq[i]; float d = __half2float(wd[gb * 8 + g]);
  int n = grp * 8 + g; __nv_bfloat16* row = W + (size_t)n * K + b * 32;
  int bi[4] = {2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9};
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t by = (w >> (8 * j)) & 255u;
    row[bi[j]] = __float2bfloat16(((int)(by & 15u) - 8) * d);
    row[bi[j] + 16] = __float2bfloat16(((int)(by >> 4) - 8) * d);
  }
}

torch::Tensor q4deq(torch::Tensor wq, torch::Tensor wd, int64_t N, int64_t K) {
  auto W = torch::empty({N, K}, wd.options().dtype(torch::kBFloat16));
  size_t total = (size_t)(N / 8) * (K / 32) * 32;
  k_q4deq<<<(total + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream()>>>((const uint32_t*)wq.data_ptr(), (const half*)wd.data_ptr(), (__nv_bfloat16*)W.data_ptr(), (int)N, (int)K);
  return W;
}

'''

_ext = None


def ext():
    global _ext
    if _ext is None:
        _ext = build("lfm3tree_q4mm", CPP, CU, ["q4mm16b", "q4mm16c", "q4deq"], extra=["--use_fast_math"])
    return _ext


def repack(q, d):
    """q int [N, K] values 0..15, d float [N, K/32] -> (wq uint32 [N/8, nb, 32] as int32, wd half [N/8, nb, 8])."""
    N, K = q.shape; nb = K // 32
    if N > 8192:  # row chunks: the int64 temporaries of a 125k-row LM head would take ~2GB of VRAM
        parts = [repack(q[r:r + 8192], d[r:r + 8192]) for r in range(0, N, 8192)]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    qb = q.view(N, nb, 32).to(torch.int32)
    qs = qb[..., :16] | (qb[..., 16:] << 4)  # [N, nb, 16] bytes
    qs = qs.view(N // 8, 8, nb, 16).permute(0, 2, 1, 3)  # [G, nb, g, 16]
    t = torch.arange(4, device=q.device)
    sel = torch.stack([2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9], -1)  # [4 t, 4 bytes]
    by = qs[..., sel]  # [G, nb, g, t, 4]
    by = by.to(torch.int64)
    word = (by[..., 0] | (by[..., 1] << 8) | (by[..., 2] << 16) | (by[..., 3] << 24))
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)  # lane = g*4 + t
    wq = word.reshape(N // 8, nb, 32).contiguous()
    wd = d.view(N // 8, 8, nb).permute(0, 2, 1).contiguous().to(torch.float16)
    return wq, wd


class Q4Lin:
    """Exact Q4_0 linear y = x @ W.T with W = d * (q - 8)."""
    def __init__(self, q, d):
        self.N, self.K = q.shape
        self.wq, self.wd = repack(q, d)
        self.warps = 8 if self.N * self.K <= 8 * 2048 * 2048 else 4

    def __call__(self, x):
        T = x.shape[0]
        if T == 16:
            f = ext().q4mm16c if self.K % 128 == 0 else ext().q4mm16b
            return f(x.contiguous(), self.wq, self.wd, self.N, self.K, self.warps)
        if T > 64:  # prefill: dequantize to BF16 once and use cuBLAS
            return x @ ext().q4deq(self.wq, self.wd, self.N, self.K).T
        pad = (-T) % 16  # other short inputs: 16-row chunks
        xp = torch.cat([x, x.new_zeros(pad, self.K)], 0) if pad else x
        return torch.cat([self(c.contiguous()) for c in xp.split(16)], 0)[:T]
