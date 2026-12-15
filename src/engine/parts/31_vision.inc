// ==================== Vision tower (ViT) — vision stage 4 ====================
// 27-layer parity vs the PyTorch reference was validated in stage 3.
// Numeric path: fp16 GEMM I/O
// (weights bf16->fp16 host-side, exact at normal magnitudes) + split-fp16
// dual GEMM for patch_embed/fc1/fc2 inputs; residuals/LN/softmax fp32,
// eps=1e-6; MLP tanh-GELU, merger erf-GELU; non-causal WMMA flash attention.
// Loaded only via --vision-tower <sidecar.hgn>; without it the engine is
// bitwise identical to the text-only build (image requests are rejected).

// Split-TU layout: tu_vision.hip defines QWENOX_VISION_KERNELS_ONLY and gets
// just the kernels below (plus the launch_* wrappers); qwenox.cpp in a split
// build (QWENOX_SPLIT_TU, kernels live in tu_vision.hip) gets just the host
// code; a single-TU build (no QWENOX_SPLIT_TU) gets both, as before.
#if !defined(QWENOX_SPLIT_TU) || defined(QWENOX_VISION_KERNELS_ONLY)

__device__ inline uint16_t vit_f2h(float f) {  // fp32->fp16 RNE
  return __half_as_ushort(__float2half_rn(f));
}
__device__ inline float vit_h2f(uint16_t h) {
  return __half2float(__ushort_as_half(h));
}

__global__ void k_vit_f32_to_fp16(const float* x, uint16_t* y, uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = vit_f2h(x[i]);
}

// split-fp16: x = hi + lo (lo keeps the residual hi rounded away; two-GEMM
// accumulation ~= fp32 input precision). Required for patch/fc1/fc2 inputs
// (stage-3 attribution: input rounding amplified over 27 layers).
__global__ void k_vit_f32_split_fp16(const float* x, uint16_t* hi, uint16_t* lo,
                                     uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float h = vit_h2f(vit_f2h(x[i]));
  hi[i] = vit_f2h(x[i]);
  lo[i] = vit_f2h(x[i] - h);
}

__global__ void k_vit_bias_add(float* y, const float* b, int P, int N) {
  uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (uint64_t)P * N) y[i] += b[i % N];
}

__global__ void k_vit_bias_resadd(float* h, const float* y, const float* b,
                                  int P, int N) {
  uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (uint64_t)P * N) h[i] += y[i] + b[i % N];
}

__global__ void k_vit_layernorm(const float* x, float* y, const float* w,
                                const float* b, int N, float eps) {
  int row = blockIdx.x;
  const float* xr = x + (uint64_t)row * N;
  float* yr = y + (uint64_t)row * N;
  __shared__ float red[256];
  float s = 0;
  for (int i = threadIdx.x; i < N; i += blockDim.x) s += xr[i];
  red[threadIdx.x] = s;
  __syncthreads();
  for (int o = 128; o; o >>= 1) {
    if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
    __syncthreads();
  }
  float mean = red[0] / N;
  __syncthreads();
  float ss = 0;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    float d = xr[i] - mean;
    ss += d * d;
  }
  red[threadIdx.x] = ss;
  __syncthreads();
  for (int o = 128; o; o >>= 1) {
    if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o];
    __syncthreads();
  }
  float var = red[0] / N;
  float rstd = rsqrtf(var + eps);
  for (int i = threadIdx.x; i < N; i += blockDim.x)
    yr[i] = (xr[i] - mean) * rstd * w[i] + b[i];
}

// pos_embed gather + 4-tap bilinear weights, added into residual h (P x 1152)
__global__ void k_vit_pos_embed(float* h, const uint16_t* table,
                                const int* idx, const float* wts, int P) {
  int p = blockIdx.x;
  for (int d = threadIdx.x; d < 1152; d += blockDim.x) {
    float acc = 0;
    for (int t = 0; t < 4; t++)
      acc += wts[p * 4 + t] *
             vit_h2f(table[(uint64_t)idx[p * 4 + t] * 1152 + d]);
    h[(uint64_t)p * 1152 + d] += acc;
  }
}

// rope on q,k (fp32 qkv (P,3456)) -> fp16 q/k/v (P,1152). rotate_half with
// per-position (P,72) cos/sin broadcast across the 16 heads.
__global__ void k_vit_rope_qkv(const float* qkv, const float* cos_t,
                               const float* sin_t, uint16_t* qb, uint16_t* kb,
                               uint16_t* vb, int P) {
  int p = blockIdx.x;
  int h = blockIdx.y;
  int d = threadIdx.x;  // 36 threads
  if (d >= 36) return;
  const float* qr = qkv + (uint64_t)p * 3456 + h * 72;
  const float* kr = qr + 1152;
  const float* vr = qr + 2304;
  const float* cr = cos_t + (uint64_t)p * 72;
  const float* sr = sin_t + (uint64_t)p * 72;
  float c0 = cr[d], s0 = sr[d], c1 = cr[d + 36], s1 = sr[d + 36];
  float q0 = qr[d], q1 = qr[d + 36];
  float k0 = kr[d], k1 = kr[d + 36];
  uint64_t o = (uint64_t)p * 1152 + h * 72;
  qb[o + d] = vit_f2h(q0 * c0 - q1 * s0);
  qb[o + d + 36] = vit_f2h(q1 * c1 + q0 * s1);
  kb[o + d] = vit_f2h(k0 * c0 - k1 * s0);
  kb[o + d + 36] = vit_f2h(k1 * c1 + k0 * s1);
  vb[o + d] = vit_f2h(vr[d]);
  vb[o + d + 36] = vit_f2h(vr[d + 36]);
}

using vit_shortx16 = __attribute__((ext_vector_type(16))) short;
using vit_floatx8 = __attribute__((ext_vector_type(8))) float;
__device__ __forceinline__ vit_shortx16 vit_ld16(const uint16_t* p) {
  short tmp[16];
  *(uint4*)&tmp[0] = *(const uint4*)p;
  *(uint4*)&tmp[8] = *(const uint4*)(p + 8);
  vit_shortx16 v;
  memcpy(&v, tmp, 32);
  return v;
}

// WMMA fp16 flash attention (non-causal, single segment); gfx1151 fragment
// layout identical to k_qsa_wmma (see its comment). grid (ceil(P/128), 16
// heads), block 256 = 8 warps, warp w owns q rows [w*16,+16). Online softmax
// fp32; P quantized fp16 (stage-3: probs rounding negligible).
__global__ void __launch_bounds__(256)
k_vit_flash_wmma(const uint16_t* __restrict__ qg, const uint16_t* __restrict__ kg,
                 const uint16_t* __restrict__ vg, float* __restrict__ out,
                 int P, float scale) {
  __shared__ uint16_t Qs[128][88], Ks[64][88], Vs[64][88], Pbuf[128][72];
  const int r0 = blockIdx.x * 128;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31, w = tid >> 5;
  const int colbase = lane & 15;
  for (int i = tid; i < 128 * 44; i += 256) {
    int rr = i / 44, jj = i % 44;
    uint32_t val = 0;
    if (r0 + rr < P && jj < 36)
      val = ((const uint32_t*)(qg + (size_t)(r0 + rr) * 1152 + h * 72))[jj];
    ((uint32_t*)Qs[rr])[jj] = val;
  }
  __syncthreads();
  int qrowA = -1;
  if (lane < 16 && !(lane & 1)) qrowA = lane / 2;
  else if (lane >= 17 && (lane & 1)) qrowA = 8 + (lane - 17) / 2;
  float m_run[8], l_run[8];
  vit_floatx8 acc[5];
#pragma unroll
  for (int dc = 0; dc < 5; dc++) acc[dc] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int e = 0; e < 8; e++) {
    m_run[e] = -1e30f;
    l_run[e] = 0.f;
  }
  const int nkt = (P + 63) / 64;
  for (int kt = 0; kt < nkt; kt++) {
    const int c0 = kt * 64;
    __syncthreads();
    for (int i = tid; i < 64 * 44; i += 256) {
      int rr = i / 44, jj = i % 44;
      uint32_t kv = 0, vv = 0;
      if (c0 + rr < P && jj < 36) {
        kv = ((const uint32_t*)(kg + (size_t)(c0 + rr) * 1152 + h * 72))[jj];
        vv = ((const uint32_t*)(vg + (size_t)(c0 + rr) * 1152 + h * 72))[jj];
      }
      ((uint32_t*)Ks[rr])[jj] = kv;
      ((uint32_t*)Vs[rr])[jj] = vv;
    }
    __syncthreads();
    vit_floatx8 s[4];
#pragma unroll
    for (int f = 0; f < 4; f++) s[f] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int kk = 0; kk < 5; kk++) {
      vit_shortx16 a = {0};
      if (qrowA >= 0) a = vit_ld16(&Qs[w * 16 + qrowA][kk * 16]);
#pragma unroll
      for (int f = 0; f < 4; f++) {
        short bt[16];
        int krow = f * 16 + colbase;
#pragma unroll
        for (int k = 0; k < 16; k++)
          bt[k] = (short)Ks[krow][kk * 16 + k];
        vit_shortx16 b;
        memcpy(&b, bt, 32);
        s[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, s[f]);
      }
    }
    float mx[8];
#pragma unroll
    for (int e = 0; e < 8; e++) mx[e] = -1e30f;
#pragma unroll
    for (int f = 0; f < 4; f++) {
      int col = c0 + f * 16 + colbase;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        float v = s[f][e] * scale;
        if (col >= P) v = -1e30f;
        s[f][e] = v;
        mx[e] = fmaxf(mx[e], v);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; e++) {
#pragma unroll
      for (int o = 1; o <= 8; o <<= 1)
        mx[e] = fmaxf(mx[e], __shfl_xor(mx[e], o));
      float mnew = fmaxf(m_run[e], mx[e]);
      float corr = expf(m_run[e] - mnew);
      float es = 0.f;
#pragma unroll
      for (int f = 0; f < 4; f++) {
        float p = expf(s[f][e] - mnew);
        s[f][e] = p;
        es += p;
      }
#pragma unroll
      for (int o = 1; o <= 8; o <<= 1) es += __shfl_xor(es, o);
      l_run[e] = l_run[e] * corr + es;
      m_run[e] = mnew;
#pragma unroll
      for (int dc = 0; dc < 5; dc++) acc[dc][e] *= corr;
    }
#pragma unroll
    for (int f = 0; f < 4; f++)
#pragma unroll
      for (int e = 0; e < 8; e++)
        Pbuf[w * 16 + (lane < 16 ? e : 8 + e)][f * 16 + colbase] =
            vit_f2h(s[f][e]);
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      vit_shortx16 a = {0};
      if (qrowA >= 0) a = vit_ld16(&Pbuf[w * 16 + qrowA][kk * 16]);
#pragma unroll
      for (int dc = 0; dc < 5; dc++) {
        short bt[16];
#pragma unroll
        for (int k = 0; k < 16; k++)
          bt[k] = (short)Vs[kk * 16 + k][dc * 16 + colbase];
        vit_shortx16 b;
        memcpy(&b, bt, 32);
        acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[dc]);
      }
    }
  }
#pragma unroll
  for (int e = 0; e < 8; e++) {
    int row = w * 16 + (lane < 16 ? e : 8 + e);
    if (r0 + row >= P) continue;
    float inv = 1.f / l_run[e];
#pragma unroll
    for (int dc = 0; dc < 5; dc++) {
      int col = dc * 16 + colbase;
      if (col < 72)
        out[(size_t)(r0 + row) * 1152 + h * 72 + col] = acc[dc][e] * inv;
    }
  }
}

// k-tile double-buffered k_vit_flash_wmma (2026-09-13, mirrors the stage-3
// k_flash_wmma_db): next K/V tile staged in 24 uint4 registers issued at
// tile top (overlaps all compute); Ks written after S1, VsT after S2 (V
// stored transposed VsT[80][68] so the PV B-gather becomes wide
// ds_load_2addr_b64 instead of 320 scalar u16 loads). softmax expf ->
// __expf (v_exp_f32; probs quantize to fp16 downstream, three-image cmp
// verified). fp16 in / fp32 accumulate and online-softmax order unchanged.
__global__ void __launch_bounds__(256)
k_vit_flash_wmma_db(const uint16_t* __restrict__ qg,
                    const uint16_t* __restrict__ kg,
                    const uint16_t* __restrict__ vg, float* __restrict__ out,
                    int P, float scale) {
  __shared__ uint16_t Qs[128][88], Ks[64][88], VsT[80][68], Pbuf[128][72];
  const int r0 = blockIdx.x * 128;
  const int h = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31, w = tid >> 5;
  const int colbase = lane & 15;
  for (int i = tid; i < 128 * 44; i += 256) {
    int rr = i / 44, jj = i % 44;
    uint32_t val = 0;
    if (r0 + rr < P && jj < 36)
      val = ((const uint32_t*)(qg + (size_t)(r0 + rr) * 1152 + h * 72))[jj];
    ((uint32_t*)Qs[rr])[jj] = val;
  }
  for (int i = tid; i < 64 * 2; i += 256) {  // Ks padding cols [72,88)
    int rr = i >> 1, c9 = 9 + (i & 1);
    ((uint4*)Ks[rr])[c9] = uint4{0, 0, 0, 0};
  }
  for (int i = tid; i < 80 * 68; i += 256)  // VsT zero once (pad rows/cols)
    ((uint16_t*)VsT)[i] = 0;
  auto stage = [&](int c0, uint4* kr, uint4* vr) {
#pragma unroll
    for (int u = 0; u < 3; u++) {
      int i = tid + u * 256;
      uint4 k = {0, 0, 0, 0}, v = {0, 0, 0, 0};
      if (i < 576) {
        int rr = i / 9, c9 = i - rr * 9;
        if (c0 + rr < P) {
          k = *(const uint4*)(kg + (size_t)(c0 + rr) * 1152 + h * 72 + c9 * 8);
          v = *(const uint4*)(vg + (size_t)(c0 + rr) * 1152 + h * 72 + c9 * 8);
        }
      }
      kr[u] = k;
      vr[u] = v;
    }
  };
  auto storeK = [&](const uint4* r) {
#pragma unroll
    for (int u = 0; u < 3; u++) {
      int i = tid + u * 256;
      if (i < 576) {
        int rr = i / 9, c9 = i - rr * 9;
        ((uint4*)Ks[rr])[c9] = r[u];
      }
    }
  };
  auto storeV = [&](const uint4* r) {  // transposed: VsT[dim][key]
#pragma unroll
    for (int u = 0; u < 3; u++) {
      int i = tid + u * 256;
      if (i < 576) {
        int rr = i / 9, c9 = i - rr * 9;
        uint16_t tmp[8];
        *(uint4*)tmp = r[u];
#pragma unroll
        for (int j = 0; j < 8; j++) VsT[c9 * 8 + j][rr] = tmp[j];
      }
    }
  };
  const int nkt = (P + 63) / 64;
  uint4 kn[3], vn[3];
  stage(0, kn, vn);
  // Fence the VsT/Ks padding zero-init before storeK/storeV write tile 0
  // in transposed layout; otherwise fast warps race with slow warps zeroing VsT.
  __syncthreads();
  storeK(kn);
  storeV(vn);
  __syncthreads();
  int qrowA = -1;
  if (lane < 16 && !(lane & 1)) qrowA = lane / 2;
  else if (lane >= 17 && (lane & 1)) qrowA = 8 + (lane - 17) / 2;
  float m_run[8], l_run[8];
  vit_floatx8 acc[5];
#pragma unroll
  for (int dc = 0; dc < 5; dc++) acc[dc] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int e = 0; e < 8; e++) {
    m_run[e] = -1e30f;
    l_run[e] = 0.f;
  }
  for (int kt = 0; kt < nkt; kt++) {
    const int c0 = kt * 64;
    if (kt + 1 < nkt) stage(c0 + 64, kn, vn);  // prefetch next tile
    vit_floatx8 s[4];
#pragma unroll
    for (int f = 0; f < 4; f++) s[f] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int kk = 0; kk < 5; kk++) {
      vit_shortx16 a = {0};
      if (qrowA >= 0) a = vit_ld16(&Qs[w * 16 + qrowA][kk * 16]);
#pragma unroll
      for (int f = 0; f < 4; f++) {
        short bt[16];
        int krow = f * 16 + colbase;
#pragma unroll
        for (int k = 0; k < 16; k++)
          bt[k] = (short)Ks[krow][kk * 16 + k];
        vit_shortx16 b;
        memcpy(&b, bt, 32);
        s[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, s[f]);
      }
    }
    float mx[8];
#pragma unroll
    for (int e = 0; e < 8; e++) mx[e] = -1e30f;
#pragma unroll
    for (int f = 0; f < 4; f++) {
      int col = c0 + f * 16 + colbase;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        float v = s[f][e] * scale;
        if (col >= P) v = -1e30f;
        s[f][e] = v;
        mx[e] = fmaxf(mx[e], v);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; e++) {
#pragma unroll
      for (int o = 1; o <= 8; o <<= 1)
        mx[e] = fmaxf(mx[e], __shfl_xor(mx[e], o));
      float mnew = fmaxf(m_run[e], mx[e]);
      float corr = __expf(m_run[e] - mnew);
      float es = 0.f;
#pragma unroll
      for (int f = 0; f < 4; f++) {
        float p = __expf(s[f][e] - mnew);
        s[f][e] = p;
        es += p;
      }
#pragma unroll
      for (int o = 1; o <= 8; o <<= 1) es += __shfl_xor(es, o);
      l_run[e] = l_run[e] * corr + es;
      m_run[e] = mnew;
#pragma unroll
      for (int dc = 0; dc < 5; dc++) acc[dc][e] *= corr;
    }
#pragma unroll
    for (int f = 0; f < 4; f++)
#pragma unroll
      for (int e = 0; e < 8; e++)
        Pbuf[w * 16 + (lane < 16 ? e : 8 + e)][f * 16 + colbase] =
            vit_f2h(s[f][e]);
    __syncthreads();  // S1: scores done with Ks, Pbuf visible
    if (kt + 1 < nkt) storeK(kn);
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      vit_shortx16 a = {0};
      if (qrowA >= 0) a = vit_ld16(&Pbuf[w * 16 + qrowA][kk * 16]);
#pragma unroll
      for (int dc = 0; dc < 5; dc++) {
        short bt[16];
#pragma unroll
        for (int k = 0; k < 16; k++)
          bt[k] = (short)VsT[dc * 16 + colbase][kk * 16 + k];
        vit_shortx16 b;
        memcpy(&b, bt, 32);
        acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[dc]);
      }
    }
    __syncthreads();  // S2: PV done with VsT/Pbuf, Ks store visible
    if (kt + 1 < nkt) storeV(vn);  // next PV is past next S1: visible
  }
#pragma unroll
  for (int e = 0; e < 8; e++) {
    int row = w * 16 + (lane < 16 ? e : 8 + e);
    if (r0 + row >= P) continue;
    float inv = 1.f / l_run[e];
#pragma unroll
    for (int dc = 0; dc < 5; dc++) {
      int col = dc * 16 + colbase;
      if (col < 72)
        out[(size_t)(r0 + row) * 1152 + h * 72 + col] = acc[dc][e] * inv;
    }
  }
}

__global__ void k_vit_gelu_tanh_split(const float* x, uint16_t* hi,
                                      uint16_t* lo, uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = x[i];
  float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  float g = 0.5f * v * (1.f + tanhf(u));
  float h = vit_h2f(vit_f2h(g));
  hi[i] = vit_f2h(g);
  lo[i] = vit_f2h(g - h);
}

__global__ void k_vit_gelu_erf_fp16(const float* x, uint16_t* y, uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = x[i];
  y[i] = vit_f2h(0.5f * v * (1.f + erff(v * 0.7071067811865476f)));
}

// fp32 -> bf16 RNE (f2bf, same rounding as torch .to(bf16)); merger output
// is quantized before injection, matching HF masked_scatter of bf16
// image_embeds into bf16 inputs_embeds.
__global__ void k_vit_f32_to_bf16(const float* x, uint16_t* y, uint64_t n) {
  uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = f2bf(x[i]);
}

// masked_scatter injection: overwrite prefill stream rows (chunk-local,
// [P,4*D], 4 repeated D branches) at image placeholder positions with
// the ViT embeds. One block per token; map[i] = (src embed row, dst row).
__global__ void k_img_inject_f32(const uint16_t* __restrict__ emb,
                                 const int2* __restrict__ map,
                                 float* __restrict__ Rb, int D = 2560) {
  int src = map[blockIdx.x].x, dst = map[blockIdx.x].y;
  const uint16_t* s = emb + (size_t)src * D;
  float* r = Rb + (size_t)dst * 4 * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    float v = bf2f(s[d]);
    r[d] = v;
    r[D + d] = v;
    r[2 * D + d] = v;
    r[3 * D + d] = v;
  }
}
__global__ void k_img_inject_bf16(const uint16_t* __restrict__ emb,
                                  const int2* __restrict__ map,
                                  uint16_t* __restrict__ Rb, int D = 2560) {
  int src = map[blockIdx.x].x, dst = map[blockIdx.x].y;
  const uint16_t* s = emb + (size_t)src * D;
  uint16_t* r = Rb + (size_t)dst * 4 * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    uint16_t v = s[d];
    r[d] = v;
    r[D + d] = v;
    r[2 * D + d] = v;
    r[3 * D + d] = v;
  }
}

// ---- Thin cross-TU host launch wrappers ------------------------------------

QWENOX_TU_API void launch_vit_f32_to_fp16(const float* x, uint16_t* y, uint64_t n,
                                          hipStream_t st) {
  k_vit_f32_to_fp16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, y, n);
}
QWENOX_TU_API void launch_vit_f32_split_fp16(const float* x, uint16_t* hi, uint16_t* lo,
                                             uint64_t n, hipStream_t st) {
  k_vit_f32_split_fp16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, hi, lo, n);
}
QWENOX_TU_API void launch_vit_bias_add(float* y, const float* b, int P, int N, hipStream_t st) {
  k_vit_bias_add<<<(unsigned)(((size_t)P * N + 255) / 256), 256, 0, st>>>(y, b, P, N);
}
QWENOX_TU_API void launch_vit_bias_resadd(float* h, const float* y, const float* b, int P, int N,
                                          hipStream_t st) {
  k_vit_bias_resadd<<<(unsigned)(((size_t)P * N + 255) / 256), 256, 0, st>>>(h, y, b, P, N);
}
QWENOX_TU_API void launch_vit_layernorm(const float* x, float* y, const float* w, const float* b,
                                        int P, int N, float eps, hipStream_t st) {
  k_vit_layernorm<<<P, 256, 0, st>>>(x, y, w, b, N, eps);
}
QWENOX_TU_API void launch_vit_pos_embed(float* h, const uint16_t* table, const int* idx,
                                        const float* wts, int P, hipStream_t st) {
  k_vit_pos_embed<<<P, 256, 0, st>>>(h, table, idx, wts, P);
}
QWENOX_TU_API void launch_vit_rope_qkv(const float* qkv, const float* cos_t, const float* sin_t,
                                       uint16_t* qb, uint16_t* kb, uint16_t* vb, int P,
                                       hipStream_t st) {
  k_vit_rope_qkv<<<dim3(P, 16), 36, 0, st>>>(qkv, cos_t, sin_t, qb, kb, vb, P);
}
QWENOX_TU_API void launch_vit_flash_wmma_db(const uint16_t* qb, const uint16_t* kb,
                                            const uint16_t* vb, float* out, int P, float scale,
                                            hipStream_t st) {
  k_vit_flash_wmma_db<<<dim3((P + 127) / 128, 16), 256, 0, st>>>(qb, kb, vb, out, P, scale);
}
QWENOX_TU_API void launch_vit_gelu_tanh_split(const float* x, uint16_t* hi, uint16_t* lo,
                                              uint64_t n, hipStream_t st) {
  k_vit_gelu_tanh_split<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, hi, lo, n);
}
QWENOX_TU_API void launch_vit_gelu_erf_fp16(const float* x, uint16_t* y, uint64_t n,
                                            hipStream_t st) {
  k_vit_gelu_erf_fp16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, y, n);
}
QWENOX_TU_API void launch_vit_f32_to_bf16(const float* x, uint16_t* y, uint64_t n,
                                          hipStream_t st) {
  k_vit_f32_to_bf16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, y, n);
}
QWENOX_TU_API void launch_img_inject_f32(const uint16_t* emb, const int2* map, float* Rb,
                                         unsigned count, hipStream_t st, int D QWENOX_DEF_ARG(2560)) {
  k_img_inject_f32<<<count, 256, 0, st>>>(emb, map, Rb, D);
}
QWENOX_TU_API void launch_img_inject_bf16(const uint16_t* emb, const int2* map, uint16_t* Rb,
                                          unsigned count, hipStream_t st, int D QWENOX_DEF_ARG(2560)) {
  k_img_inject_bf16<<<count, 256, 0, st>>>(emb, map, Rb, D);
}

#endif  // !QWENOX_SPLIT_TU || QWENOX_VISION_KERNELS_ONLY

#if !defined(QWENOX_VISION_KERNELS_ONLY)

// ---- npy I/O (--vision-test offline dumps only) ----
// FNV-1a over the raw patch bytes of every image in a request. Guards the
// M-RoPE cont path: placeholder token runs are pixel-agnostic, so prefix
// matching alone would pair a re-sent history with a DIFFERENT same-shape
// image's cached KV. `count`: hash only the first `count` images (the ones a
// cached prefix holds); 0 images hash to 0.
static uint64_t fnv1a_patches(const std::vector<std::vector<float>>& vp,
                              size_t count = SIZE_MAX) {
  count = std::min(count, vp.size());
  if (count == 0) return 0;
  uint64_t h = 14695981039346656037ull;
  for (size_t k = 0; k < count; k++) {
    const auto& v = vp[k];
    const uint8_t* p = (const uint8_t*)v.data();
    size_t n = v.size() * sizeof(float);
    for (size_t i = 0; i < n; i++) {
      h ^= p[i];
      h *= 1099511628211ull;
    }
  }
  return h;
}
// Single-pass per-image and cumulative-prefix FNV-1a hashes of `vp`.
// `prefix_out[0] == 0` and `prefix_out[k] == fnv1a_patches(vp, k)` for k=1..vp.size().
static void fnv1a_patch_hashes(const std::vector<std::vector<float>>& vp,
                               std::vector<uint64_t>* single_out,
                               std::vector<uint64_t>* prefix_out) {
  if (single_out) single_out->assign(vp.size(), 0);
  if (prefix_out) prefix_out->assign(vp.size() + 1, 0);
  uint64_t hp = 14695981039346656037ull;
  for (size_t k = 0; k < vp.size(); k++) {
    const auto& v = vp[k];
    const uint8_t* p = (const uint8_t*)v.data();
    const size_t n = v.size() * sizeof(float);
    uint64_t hs = 14695981039346656037ull;
    for (size_t i = 0; i < n; i++) {
      const uint8_t b = p[i];
      hs ^= b;
      hs *= 1099511628211ull;
      hp ^= b;
      hp *= 1099511628211ull;
    }
    if (single_out) (*single_out)[k] = hs;
    if (prefix_out) (*prefix_out)[k + 1] = hp;
  }
}

// Secondary 64-bit word-folded hash over float32 patch data so VitEmbedCache
// keys combine a 128-bit content digest (FNV-1a + splitmix64) with exact
// (t, h, w) grid and element count.
static uint64_t vit_word_hash64(const float* data, size_t nfloats) {
  const uint8_t* p = (const uint8_t*)data;
  const size_t nbytes = nfloats * sizeof(float);
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)nbytes;
  size_t i = 0;
  for (; i + 8 <= nbytes; i += 8) {
    uint64_t w;
    memcpy(&w, p + i, 8);
    h ^= w;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 31;
  }
  if (i < nbytes) {
    uint64_t tail = 0;
    memcpy(&tail, p + i, nbytes - i);
    h ^= tail;
    h *= 0x94d049bb133111ebULL;
  }
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  return h ^ (h >> 31);
}

struct VitCacheKey {
  int t = 0, h = 0, w = 0;
  uint64_t h1 = 0, h2 = 0;
  size_t nfloats = 0;
  bool operator==(const VitCacheKey& o) const {
    return t == o.t && h == o.h && w == o.w &&
           h1 == o.h1 && h2 == o.h2 && nfloats == o.nfloats;
  }
};

// Host-RAM LRU cache of projected BF16 ViT embeddings, shared across all slots.
// Avoids re-running the vision tower when the same image appears behind a
// different text prefix (LLM KV prefix miss). Costs 0 bytes of GPU VRAM.
// Cap: QWENOX_VIT_CACHE_MB (default 256 MiB, 0 = disabled).
struct VitEmbedCache {
  struct Entry {
    VitCacheKey key;
    std::vector<uint16_t> bf16;
  };
  std::list<Entry> lru;
  size_t total_bytes = 0;
  size_t cap_bytes = [] {
    const char* v = getenv("QWENOX_VIT_CACHE_MB");
    const long mb = v ? std::max(0L, atol(v)) : 256L;
    return (size_t)mb << 20;
  }();
  uint64_t hits = 0, misses = 0;

  bool enabled() const { return cap_bytes > 0; }
  bool can_store(size_t bytes) const { return bytes > 0 && bytes <= cap_bytes; }

  void clear() {
    lru.clear();
    total_bytes = 0;
  }

  const std::vector<uint16_t>* get(const VitCacheKey& key) {
    if (!enabled()) return nullptr;
    for (auto it = lru.begin(); it != lru.end(); ++it) {
      if (it->key == key) {
        if (it != lru.begin()) lru.splice(lru.begin(), lru, it);
        hits++;
        return &it->bf16;
      }
    }
    misses++;
    return nullptr;
  }

  void put(const VitCacheKey& key, std::vector<uint16_t>&& bf16) {
    const size_t bytes = bf16.size() * sizeof(uint16_t);
    if (!can_store(bytes)) return;
    for (auto it = lru.begin(); it != lru.end(); ++it) {
      if (it->key == key) {
        total_bytes -= it->bf16.size() * sizeof(uint16_t);
        lru.erase(it);
        break;
      }
    }
    while (total_bytes + bytes > cap_bytes && !lru.empty()) {
      total_bytes -= lru.back().bf16.size() * sizeof(uint16_t);
      lru.pop_back();
    }
    total_bytes += bytes;
    lru.push_front(Entry{key, std::move(bf16)});
  }
};
struct VitNpy {
  std::vector<uint64_t> shape;
  char descr[8] = {0};
  std::vector<uint8_t> data;
  uint64_t numel() const {
    uint64_t n = 1;
    for (auto d : shape) n *= d;
    return n;
  }
};

static VitNpy vit_npy_read(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) throw std::runtime_error(std::string("open ") + path);
  uint8_t magic[6];
  if (fread(magic, 1, 6, f) != 6 || memcmp(magic, "\x93NUMPY", 6))
    throw std::runtime_error("bad npy magic");
  uint8_t ver[2];
  if (fread(ver, 1, 2, f) != 2) throw std::runtime_error("npy ver");
  uint32_t hlen = 0;
  if (ver[0] == 1) {
    uint16_t s;
    if (fread(&s, 2, 1, f) != 1) throw std::runtime_error("npy hlen");
    hlen = s;
  } else {
    if (fread(&hlen, 4, 1, f) != 1) throw std::runtime_error("npy hlen");
  }
  std::string hdr(hlen, '\0');
  if (fread(hdr.data(), 1, hlen, f) != hlen) throw std::runtime_error("npy hdr");
  VitNpy r;
  auto dp = hdr.find("'descr'");
  if (dp == std::string::npos) dp = hdr.find("\"descr\"");
  if (dp == std::string::npos) throw std::runtime_error("npy descr");
  auto q1 = hdr.find('\'', dp + 7);
  if (q1 == std::string::npos) q1 = hdr.find('"', dp + 7);
  sscanf(hdr.c_str() + q1 + 1, "%3[^'\"]", r.descr);
  if (hdr.find("False") == std::string::npos)
    throw std::runtime_error("fortran order unsupported");
  auto sp = hdr.find("'shape'");
  if (sp == std::string::npos) sp = hdr.find("\"shape\"");
  auto lp = hdr.find('(', sp), rp = hdr.find(')', sp);
  std::string dims = hdr.substr(lp + 1, rp - lp - 1);
  for (char& c : dims)
    if (c == ',') c = ' ';
  {
    std::istringstream iss(dims);
    uint64_t d;
    while (iss >> d) r.shape.push_back(d);
  }
  if (strcmp(r.descr, "<f4")) throw std::runtime_error("npy dtype must be <f4");
  r.data.resize(r.numel() * 4);
  if (fread(r.data.data(), 1, r.data.size(), f) != r.data.size())
    throw std::runtime_error("npy data short");
  fclose(f);
  return r;
}

static void vit_npy_write_f32(const char* path, const float* p, uint64_t rows,
                              uint64_t cols) {
  FILE* f = fopen(path, "wb");
  if (!f) throw std::runtime_error(std::string("write ") + path);
  char hdr[256];
  int n = snprintf(hdr, sizeof(hdr),
                   "{'descr': '<f4', 'fortran_order': False, 'shape': (%llu, %llu), }",
                   (unsigned long long)rows, (unsigned long long)cols);
  int total = 10 + n + 1;
  int pad = (64 - total % 64) % 64;
  fwrite("\x93NUMPY\x01\x00", 1, 8, f);
  uint16_t hl = n + pad + 1;
  fwrite(&hl, 2, 1, f);
  fwrite(hdr, 1, n, f);
  for (int i = 0; i < pad; i++) fputc(' ', f);
  fputc('\n', f);
  fwrite(p, 4, rows * cols, f);
  fclose(f);
}

static void vit_npy_write_u16(const char* path, const uint16_t* p,
                              uint64_t rows, uint64_t cols) {
  FILE* f = fopen(path, "wb");
  if (!f) throw std::runtime_error(std::string("write ") + path);
  char hdr[256];
  int n = snprintf(hdr, sizeof(hdr),
                   "{'descr': '<u2', 'fortran_order': False, 'shape': (%llu, %llu), }",
                   (unsigned long long)rows, (unsigned long long)cols);
  int total = 10 + n + 1;
  int pad = (64 - total % 64) % 64;
  fwrite("\x93NUMPY\x01\x00", 1, 8, f);
  uint16_t hl = n + pad + 1;
  fwrite(&hl, 2, 1, f);
  fwrite(hdr, 1, n, f);
  for (int i = 0; i < pad; i++) fputc(' ', f);
  fputc('\n', f);
  fwrite(p, 2, rows * cols, f);
  fclose(f);
}

[[noreturn]] static void vision_alloc_fail(const char* name, size_t bytes, int P,
                                           hipError_t error, const EngineMemStats& ms) {
  char message[512];
  snprintf(message, sizeof message,
           "vision allocation %s failed for P=%d: %.2f MiB, %s; "
           "HIP free %.2f/%.2f GiB",
           name, P, bytes / 1048576.0, hipGetErrorString(error),
           ms.hip_free / 1073741824.0, ms.hip_total / 1073741824.0);
  throw std::runtime_error(message);
}

// ---- VisionTower: weights + forward, handles borrowed from the engine ----
struct VisionTower {
  hipblasLtHandle_t lth = nullptr;
  rocblas_handle rbh = nullptr;
  void* d_ltws = nullptr;
  size_t lt_ws = 0;

  struct BlockW {
    uint16_t *qkv_w, *proj_w, *fc1_w, *fc2_w;
    float *qkv_b, *proj_b, *fc1_b, *fc2_b, *ln1_w, *ln1_b, *ln2_w, *ln2_b;
  };
  uint16_t* patch_w = nullptr;   // 1152x1536
  float* patch_b = nullptr;
  uint16_t* pos_table = nullptr; // 2304x1152
  BlockW blk[27];
  float *mg_ln_w = nullptr, *mg_ln_b = nullptr, *mg_fc1_b = nullptr,
        *mg_fc2_b = nullptr;
  int out_dim = 2560;
  float image_mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
  float image_std[3] = {0.26862954f, 0.26130258f, 0.27577711f};
  bool image_norm_from_mmproj = false;
  uint16_t *mg_fc1_w = nullptr, *mg_fc2_w = nullptr;  // 4608x4608, out_dim x 4608

  struct LtEntry {
    hipblasLtMatmulDesc_t opd;
    hipblasLtMatrixLayout_t Al, Bl, Cl, Dl;
    hipblasLtMatmulAlgo_t algo;
  };
  using LtKey = std::tuple<int, int, int, int, int, int, int, int, int>;
  std::map<LtKey, LtEntry> lt_cache;

  // grow-only activation buffers (sized by the largest image seen; on Windows
  // reserved one-shot at kVisionMaxPatches from the device arena, ws_arena)
  int capP = 0;
  bool ws_arena = false;  // buffers point into g_devarena: never hipFree
  float *d_h = nullptr, *d_n = nullptr, *d_qkv = nullptr, *d_attn = nullptr,
        *d_mlp = nullptr, *d_out = nullptr;
  uint16_t *d_xbf = nullptr, *d_xlo = nullptr, *d_qb = nullptr, *d_kb = nullptr,
           *d_vb = nullptr, *d_emb_bf16 = nullptr;
  float *d_cos = nullptr, *d_sin = nullptr;
  int* d_idx = nullptr;
  float* d_wts = nullptr;

  void lt_gemm(hipblasOperation_t opA, hipblasOperation_t opB, int M, int N,
               int K, const uint16_t* A, int lda, const uint16_t* B, int ldb,
               void* C, int ldc, float alpha, float beta, bool c16 = false) {
    LtKey key{(int)opA, (int)opB, M, N, K, lda, ldb, ldc, (int)c16};
    auto it = lt_cache.find(key);
    if (it == lt_cache.end()) {
      LtEntry e;
      hipblasLtMatmulDescCreate(&e.opd, HIPBLAS_COMPUTE_32F, HIP_R_32F);
      hipblasLtMatmulDescSetAttribute(e.opd, HIPBLASLT_MATMUL_DESC_TRANSA,
                                      &opA, sizeof(opA));
      hipblasLtMatmulDescSetAttribute(e.opd, HIPBLASLT_MATMUL_DESC_TRANSB,
                                      &opB, sizeof(opB));
      hipblasLtMatrixLayoutCreate(&e.Al, HIP_R_16F, opA == HIPBLAS_OP_N ? M : K,
                                  opA == HIPBLAS_OP_N ? K : M, lda);
      hipblasLtMatrixLayoutCreate(&e.Bl, HIP_R_16F, opB == HIPBLAS_OP_N ? K : N,
                                  opB == HIPBLAS_OP_N ? N : K, ldb);
      hipDataType cdt = c16 ? HIP_R_16F : HIP_R_32F;
      hipblasLtMatrixLayoutCreate(&e.Cl, cdt, M, N, ldc);
      hipblasLtMatrixLayoutCreate(&e.Dl, cdt, M, N, ldc);
      hipblasLtMatmulPreference_t pref;
      hipblasLtMatmulPreferenceCreate(&pref);
      hipblasLtMatmulPreferenceSetAttribute(
          pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws,
          sizeof(lt_ws));
      hipblasLtMatmulHeuristicResult_t hres[16];
      int nres = 0;
      hipblasLtMatmulAlgoGetHeuristic(lth, e.opd, e.Al, e.Bl, e.Cl, e.Dl, pref,
                                      16, hres, &nres);
      float one = 1.f, zero = 0.f;
      int best = -1;
      double best_ms = 1e30;
      for (int i = 0; i < nres; i++) {
        if (hres[i].state != HIPBLAS_STATUS_SUCCESS) continue;
        if (hres[i].workspaceSize > lt_ws) continue;
        hipblasStatus_t st =
            hipblasLtMatmul(lth, e.opd, &one, A, e.Al, B, e.Bl, &zero, C, e.Cl,
                            C, e.Dl, &hres[i].algo, d_ltws, lt_ws, g_str);
        hipError_t sync_err = hipStreamSynchronize(g_str);
        if (st != HIPBLAS_STATUS_SUCCESS || sync_err != hipSuccess) {
          (void)hipGetLastError();
          continue;
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 3; r++)
          hipblasLtMatmul(lth, e.opd, &one, A, e.Al, B, e.Bl, &zero, C, e.Cl,
                          C, e.Dl, &hres[i].algo, d_ltws, lt_ws, g_str);
        sync_err = hipStreamSynchronize(g_str);
        (void)sync_err;
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
        if (ms < best_ms) {
          best_ms = ms;
          best = i;
        }
      }
      if (best < 0) {
        if (c16) {
          fprintf(stderr, "vit gemm c16 no LT algo M=%d N=%d K=%d\n", M, N, K);
          exit(1);
        }
        rocblas_status st = rocblas_gemm_ex(
            rbh, (rocblas_operation)opA, (rocblas_operation)opB, M, N, K, &one,
            A, rocblas_datatype_f16_r, lda, B, rocblas_datatype_f16_r, ldb,
            &zero, C, rocblas_datatype_f32_r, ldc, C, rocblas_datatype_f32_r,
            ldc, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        if (st != rocblas_status_success) {
          fprintf(stderr, "vit gemm failed M=%d N=%d K=%d (rb %d)\n", M, N, K,
                  (int)st);
          exit(1);
        }
        hipblasLtMatmulDescDestroy(e.opd);
        hipblasLtMatrixLayoutDestroy(e.Al);
        hipblasLtMatrixLayoutDestroy(e.Bl);
        hipblasLtMatrixLayoutDestroy(e.Cl);
        hipblasLtMatrixLayoutDestroy(e.Dl);
        return;
      }
      e.algo = hres[best].algo;
      it = lt_cache.emplace(key, e).first;
    }
    hipblasLtMatmul(lth, it->second.opd, &alpha, A, it->second.Al, B,
                    it->second.Bl, &beta, C, it->second.Cl, C, it->second.Dl,
                    &it->second.algo, d_ltws, lt_ws, g_str);
  }

  // row-major projection: Y(PxN) f32 = X(PxK) fp16 @ W(NxK) fp16^T
  void proj_gemm(const uint16_t* X, const uint16_t* W, float* Y, int P, int N,
                 int K) {
    lt_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, N, P, K, W, K, X, K, Y, N, 1.f, 0.f);
  }
  void proj_gemm_split(const uint16_t* hi, const uint16_t* lo,
                       const uint16_t* W, float* Y, int P, int N, int K) {
    lt_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, N, P, K, W, K, hi, K, Y, N, 1.f, 0.f);
    lt_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, N, P, K, W, K, lo, K, Y, N, 1.f, 1.f);
  }

  static void* dup_dev(const void* p, size_t bytes) {
    void* d;
    DALLOC(&d, bytes);
    CK(hipMemcpy(d, p, bytes, hipMemcpyHostToDevice));
    return d;
  }
  static float* dup_dev_bf16_to_f32(const Tensor& t) {
    uint64_t n = t.numel();
    std::vector<float> h(n);
    const uint16_t* p = (const uint16_t*)t.data;
    for (uint64_t i = 0; i < n; i++) h[i] = hgn::bf16_to_f32(p[i]);
    return (float*)dup_dev(h.data(), n * 4);
  }

  void load(const char* path) {
    // *.gguf = llama.cpp mmproj (clip / qwen3vl_merger), mapped to the same
    // visual.* bf16 tensors in memory (gguf_map::build_vision, bit-exact vs hgn).
    const size_t pl = strlen(path);
    const bool is_gguf = pl > 5 && strcmp(path + pl - 5, ".gguf") == 0;
    std::unique_ptr<Checkpoint> ckp(is_gguf ? new Checkpoint() : new Checkpoint(path));
    Checkpoint& ck = *ckp;
    bool has_mmproj_norm = false;
    if (is_gguf) {
      gguf::File gf(path);
      gguf_map::build_vision(ck, gf);
      const gguf::Value* mv = gf.kv("clip.vision.image_mean");
      const gguf::Value* sv = gf.kv("clip.vision.image_std");
      if (mv || sv) {
        if (!mv || !sv)
          throw std::runtime_error(
              "mmproj: clip.vision.image_mean and clip.vision.image_std must both be present");
        auto read_rgb3 = [](const gguf::Value* v, const char* key, bool positive, float out[3]) {
          if (!v || !v->is_array || (v->type != 6 && v->type != 12) || v->af.size() != 3)
            throw std::runtime_error(std::string("mmproj: ") + key + " must be a 3-float array");
          for (int i = 0; i < 3; i++) {
            float x = (float)v->af[i];
            if (!std::isfinite(x) || (positive && x <= 0.0f))
              throw std::runtime_error(std::string("mmproj: invalid ") + key + " value");
            out[i] = x;
          }
        };
        read_rgb3(mv, "clip.vision.image_mean", false, image_mean);
        read_rgb3(sv, "clip.vision.image_std", true, image_std);
        has_mmproj_norm = true;
      }
    }
    // GEMM weights bf16 -> fp16 host-side (exact at normal magnitudes).
    auto bf = [&](const char* name) -> uint16_t* {
      const Tensor& t = ck.at(name);
      if (t.dtype != 0) throw std::runtime_error(std::string("vit dtype ") + name);
      uint64_t n = t.numel();
      std::vector<uint16_t> h(n);
      const uint16_t* p = (const uint16_t*)t.data;
      for (uint64_t i = 0; i < n; i++)
        h[i] = vit_f2h_host(hgn::bf16_to_f32(p[i]));
      return (uint16_t*)dup_dev(h.data(), n * 2);
    };
    auto f32 = [&](const char* name) { return dup_dev_bf16_to_f32(ck.at(name)); };
    patch_w = bf("visual.patch_embed.proj.weight");
    patch_b = f32("visual.patch_embed.proj.bias");
    pos_table = bf("visual.pos_embed.weight");
    char nm[128];
    for (int i = 0; i < 27; i++) {
      BlockW& b = blk[i];
      snprintf(nm, 128, "visual.blocks.%d.attn.qkv.weight", i);
      b.qkv_w = bf(nm);
      snprintf(nm, 128, "visual.blocks.%d.attn.qkv.bias", i);
      b.qkv_b = f32(nm);
      snprintf(nm, 128, "visual.blocks.%d.attn.proj.weight", i);
      b.proj_w = bf(nm);
      snprintf(nm, 128, "visual.blocks.%d.attn.proj.bias", i);
      b.proj_b = f32(nm);
      snprintf(nm, 128, "visual.blocks.%d.mlp.linear_fc1.weight", i);
      b.fc1_w = bf(nm);
      snprintf(nm, 128, "visual.blocks.%d.mlp.linear_fc1.bias", i);
      b.fc1_b = f32(nm);
      snprintf(nm, 128, "visual.blocks.%d.mlp.linear_fc2.weight", i);
      b.fc2_w = bf(nm);
      snprintf(nm, 128, "visual.blocks.%d.mlp.linear_fc2.bias", i);
      b.fc2_b = f32(nm);
      snprintf(nm, 128, "visual.blocks.%d.norm1.weight", i);
      b.ln1_w = f32(nm);
      snprintf(nm, 128, "visual.blocks.%d.norm1.bias", i);
      b.ln1_b = f32(nm);
      snprintf(nm, 128, "visual.blocks.%d.norm2.weight", i);
      b.ln2_w = f32(nm);
      snprintf(nm, 128, "visual.blocks.%d.norm2.bias", i);
      b.ln2_b = f32(nm);
    }
    mg_ln_w = f32("visual.merger.norm.weight");
    mg_ln_b = f32("visual.merger.norm.bias");
    mg_fc1_w = bf("visual.merger.linear_fc1.weight");
    mg_fc1_b = f32("visual.merger.linear_fc1.bias");
    mg_fc2_w = bf("visual.merger.linear_fc2.weight");
    mg_fc2_b = f32("visual.merger.linear_fc2.bias");
    out_dim = (int)ck.at("visual.merger.linear_fc2.bias").numel();
    if (!has_mmproj_norm) {
      if (out_dim == 2048) {
        image_mean[0] = image_mean[1] = image_mean[2] = 0.5f;
        image_std[0] = image_std[1] = image_std[2] = 0.5f;
      } else {
        image_mean[0] = 0.48145466f;
        image_mean[1] = 0.4578275f;
        image_mean[2] = 0.40821073f;
        image_std[0] = 0.26862954f;
        image_std[1] = 0.26130258f;
        image_std[2] = 0.27577711f;
      }
    }
    image_norm_from_mmproj = has_mmproj_norm;
    fprintf(stderr,
            "vision: tower loaded from %s (%zu tensors, out_dim=%d, "
            "norm mean=[%.6g,%.6g,%.6g] std=[%.6g,%.6g,%.6g] source=%s)\n",
            path, ck.tensor_count(), out_dim,
            image_mean[0], image_mean[1], image_mean[2],
            image_std[0], image_std[1], image_std[2],
            image_norm_from_mmproj ? "mmproj" : "model-default");
  }

  static uint16_t vit_f2h_host(float f) {
#ifdef __HIPCC__
    __half h = __float2half_rn(f);
    return __half_as_ushort(h);
#else
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
      if (exp < -10) return (uint16_t)sign;
      mant |= 0x800000u;
      int shift = 14 - exp;
      uint32_t r = (mant >> shift);
      uint32_t rem = mant & ((1u << shift) - 1u);
      uint32_t half = 1u << (shift - 1);
      if (rem > half || (rem == half && (r & 1u))) r++;
      return (uint16_t)(sign | r);
    } else if (exp >= 31) {
      if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)(sign | 0x7E00u | (mant >> 13));
      return (uint16_t)(sign | 0x7C00u);
    }
    uint32_t r = (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) {
      r++;
      if (r == 0x400u) { r = 0; exp++; }
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | r);
#endif
  }

  void clear_workspace() {
    // Arena bump allocations cannot be freed individually: with ws_arena just
    // drop the pointers (the chunk stays reserved). Only reachable via the
    // defensive P > kVisionMaxPatches regrow, which the API pixel cap makes
    // unreachable today.
#define QWENOX_VIT_FREE(p) \
    do {                   \
      if (p && !ws_arena) (void)hipFree(p); \
      p = nullptr;         \
    } while (0)
    QWENOX_VIT_FREE(d_h); QWENOX_VIT_FREE(d_n); QWENOX_VIT_FREE(d_qkv);
    QWENOX_VIT_FREE(d_attn); QWENOX_VIT_FREE(d_mlp); QWENOX_VIT_FREE(d_out);
    QWENOX_VIT_FREE(d_xbf); QWENOX_VIT_FREE(d_xlo);
    QWENOX_VIT_FREE(d_qb); QWENOX_VIT_FREE(d_kb); QWENOX_VIT_FREE(d_vb);
    QWENOX_VIT_FREE(d_emb_bf16); QWENOX_VIT_FREE(d_cos); QWENOX_VIT_FREE(d_sin);
    QWENOX_VIT_FREE(d_idx); QWENOX_VIT_FREE(d_wts);
#undef QWENOX_VIT_FREE
    capP = 0;
    ws_arena = false;
  }

  void ensure(int P) {
    if (P <= capP) return;
    static std::atomic<bool> test_fired{false};
    const char* test = getenv("QWENOX_VISION_OOM_AT");
    const int fail_at = test ? atoi(test) : 0;
    int allocation_index = 0;
    auto alloc = [&](auto* p, size_t bytes, const char* name, bool arena) {
      allocation_index++;
      hipError_t error = hipSuccess;
      if (fail_at == allocation_index && !test_fired.exchange(true)) {
        fprintf(stderr, "vision: injected allocation failure at %s (P=%d)\n", name, P);
        error = hipErrorMemoryAllocation;
      } else if (arena) {
#ifdef _WIN32
        error = dalloc_arena((void**)p, bytes, name);
#else
        error = hipMalloc(p, bytes);  // 不可达：arena 一次性预留仅 Windows
#endif
      } else {
        error = hipMalloc(p, bytes);
      }
      if (error != hipSuccess) {
        const EngineMemStats ms = memstats_snapshot();
        // arena 失败路径：bump 分配无法退回，清空指针（块留在 arena 里），
        // 下次 ensure 从头再来。ws_arena 已在循环前置位，clear 只清指针。
        clear_workspace();
        vision_alloc_fail(name, bytes, P, error, ms);
      }
    };
#ifdef _WIN32
    // Windows 设备 arena：一次性按 kVisionMaxPatches（API kMaxPixels 硬上限
    // 2560x1440 / patch 16）预留工作区。bump 分配器无法逐个释放旧 buffer，
    // 旧 grow-only 路径每次放大都会泄漏；一次性到位后 ensure 恒不再分配，
    // 视觉准入的工作区部分也改记到 arena 余量头上（vision_memory.h）。
    // arena 装不下（slack 调得太小/估算偏低）时回退旧的 grow-only hipMalloc。
    if (!ws_arena && !d_h && P <= kVisionMaxPatches && g_devarena != nullptr &&
        vision_workspace_bytes(kVisionMaxPatches) + kVisionWorkspaceArenaPad <=
            g_devarena_sz - g_devarena_off) {
      const int Pm = kVisionMaxPatches, Mm = Pm / 4;
      ws_arena = true;  // 失败时 clear_workspace 只弃指针，不 hipFree
      alloc(&d_h, (size_t)Pm * 1152 * 4, "d_h", true);
      alloc(&d_n, (size_t)Pm * 1152 * 4, "d_n", true);
      alloc(&d_qkv, (size_t)Pm * 3456 * 4, "d_qkv", true);
      alloc(&d_attn, (size_t)Pm * 1152 * 4, "d_attn", true);
      alloc(&d_mlp, (size_t)Pm * 4608 * 4, "d_mlp", true);
      alloc(&d_out, (size_t)Mm * out_dim * 4, "d_out", true);
      alloc(&d_xbf, (size_t)Pm * 4608 * 2, "d_xbf", true);
      alloc(&d_xlo, (size_t)Pm * 4608 * 2, "d_xlo", true);
      alloc(&d_qb, (size_t)Pm * 1152 * 2, "d_qb", true);
      alloc(&d_kb, (size_t)Pm * 1152 * 2, "d_kb", true);
      alloc(&d_vb, (size_t)Pm * 1152 * 2, "d_vb", true);
      alloc(&d_emb_bf16, (size_t)Mm * out_dim * 2, "d_emb_bf16", true);
      alloc(&d_cos, (size_t)Pm * 72 * 4, "d_cos", true);
      alloc(&d_sin, (size_t)Pm * 72 * 4, "d_sin", true);
      alloc(&d_idx, (size_t)Pm * 4 * 4, "d_idx", true);
      alloc(&d_wts, (size_t)Pm * 4 * 4, "d_wts", true);
      capP = Pm;
      fprintf(stderr,
              "vision: workspace %.2f GiB reserved in device arena (P<=%d)\n",
              vision_workspace_bytes(Pm) / 1073741824.0, Pm);
      return;
    }
#endif
    clear_workspace();
    int M = P / 4;
    alloc(&d_h, (size_t)P * 1152 * 4, "d_h", false);
    alloc(&d_n, (size_t)P * 1152 * 4, "d_n", false);
    alloc(&d_qkv, (size_t)P * 3456 * 4, "d_qkv", false);
    alloc(&d_attn, (size_t)P * 1152 * 4, "d_attn", false);
    alloc(&d_mlp, (size_t)P * 4608 * 4, "d_mlp", false);  // merger fc1 also needs 4608
    alloc(&d_out, (size_t)M * out_dim * 4, "d_out", false);
    alloc(&d_xbf, (size_t)P * 4608 * 2, "d_xbf", false);
    alloc(&d_xlo, (size_t)P * 4608 * 2, "d_xlo", false);
    alloc(&d_qb, (size_t)P * 1152 * 2, "d_qb", false);
    alloc(&d_kb, (size_t)P * 1152 * 2, "d_kb", false);
    alloc(&d_vb, (size_t)P * 1152 * 2, "d_vb", false);
    alloc(&d_emb_bf16, (size_t)M * out_dim * 2, "d_emb_bf16", false);
    alloc(&d_cos, (size_t)P * 72 * 4, "d_cos", false);
    alloc(&d_sin, (size_t)P * 72 * 4, "d_sin", false);
    alloc(&d_idx, (size_t)P * 4 * 4, "d_idx", false);
    alloc(&d_wts, (size_t)P * 4 * 4, "d_wts", false);
    capP = P;
  }

  // pos_embed 4-tap indices/weights + rope cos/sin (block-major (h,w) order,
  // replicating transformers vision_utils; host fp64 -> fp32).
  static void host_pos_interp(int gh, int gw, std::vector<int>& idx,
                              std::vector<float>& wts) {
    const int side = 48, merge = 2;
    int P = gh * gw;
    idx.resize(P * 4);
    wts.resize(P * 4);
    int blocks_w = gw / merge;
    for (int p = 0; p < P; p++) {
      int in_col = p % merge, in_row = (p / merge) % merge;
      int block_col = (p / (merge * merge)) % blocks_w;
      int block_row = p / (merge * merge * blocks_w);
      int row = block_row * merge + in_row;
      int col = block_col * merge + in_col;
      double src_r = (double)row * (side - 1) / std::max(gh - 1, 1);
      double src_c = (double)col * (side - 1) / std::max(gw - 1, 1);
      int fr = (int)floor(src_r), fc = (int)floor(src_c);
      double wr[2] = {1.0 - (src_r - fr), src_r - fr};
      double wc[2] = {1.0 - (src_c - fc), src_c - fc};
      int tr[2] = {std::min(std::max(fr, 0), side - 1),
                   std::min(std::max(fr + 1, 0), side - 1)};
      int tc[2] = {std::min(std::max(fc, 0), side - 1),
                   std::min(std::max(fc + 1, 0), side - 1)};
      int t = 0;
      for (int a = 0; a < 2; a++)
        for (int b = 0; b < 2; b++) {
          idx[p * 4 + t] = tr[a] * side + tc[b];
          wts[p * 4 + t] = (float)(wr[a] * wc[b]);
          t++;
        }
    }
  }

  static void host_rope(int gh, int gw, std::vector<float>& cos_t,
                        std::vector<float>& sin_t) {
    const int merge = 2;
    int P = gh * gw;
    cos_t.resize(P * 72);
    sin_t.resize(P * 72);
    double inv_freq[18];
    for (int i = 0; i < 18; i++)
      inv_freq[i] = 1.0 / pow(10000.0, (2.0 * i) / 36.0);
    int blocks_w = gw / merge;
    for (int p = 0; p < P; p++) {
      int in_col = p % merge, in_row = (p / merge) % merge;
      int block_col = (p / (merge * merge)) % blocks_w;
      int block_row = p / (merge * merge * blocks_w);
      int row = block_row * merge + in_row;
      int col = block_col * merge + in_col;
      float rot[36];
      for (int i = 0; i < 18; i++) rot[i] = (float)(row * inv_freq[i]);
      for (int i = 0; i < 18; i++) rot[18 + i] = (float)(col * inv_freq[i]);
      for (int d = 0; d < 36; d++) {
        cos_t[p * 72 + d] = cos_t[p * 72 + 36 + d] = cosf(rot[d]);
        sin_t[p * 72 + d] = sin_t[p * 72 + 36 + d] = sinf(rot[d]);
      }
    }
  }

  // Full forward: patches fp32 host (P*1536, block-major (C,T,ph,pw) order,
  // preprocessing is the client's job) -> d_emb_bf16 [P/4, 2560]. Returns
  // M = P/4. dump_prefix != nullptr writes layer dumps (offline
  // --vision-test only; syncs the stream).
  int forward(const float* patches, int P, int gh, int gw,
              const char* dump_prefix = nullptr) {
    if (gh * gw != P || gh % 2 || gw % 2) {
      fprintf(stderr, "vision: bad grid (%d,%d) for P=%d\n", gh, gw, P);
      return -1;
    }
    ensure(P);
    int M = P / 4;
    std::string ddir;
    if (dump_prefix) {
      ddir = std::string(dump_prefix) + ".layers";
      mkdir(ddir.c_str(), 0777);
    }
    auto dump_f32 = [&](const char* name, const float* dev, uint64_t rows,
                        uint64_t cols) {
      if (!dump_prefix) return;
      std::vector<float> h(rows * cols);
      CK(hipMemcpy(h.data(), dev, h.size() * 4, hipMemcpyDeviceToHost));
      vit_npy_write_f32((ddir + "/" + name).c_str(), h.data(), rows, cols);
    };

    // rope cos/sin
    std::vector<float> hcos, hsin;
    host_rope(gh, gw, hcos, hsin);
    CK(hipMemcpy(d_cos, hcos.data(), hcos.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(d_sin, hsin.data(), hsin.size() * 4, hipMemcpyHostToDevice));
    if (dump_prefix) {
      vit_npy_write_f32((ddir + "/rope_cos.npy").c_str(), hcos.data(), P, 72);
      vit_npy_write_f32((ddir + "/rope_sin.npy").c_str(), hsin.data(), P, 72);
    }

    const float scale = powf(72.f, -0.5f);
    auto run_block = [&](int bi) {
      BlockW& B = blk[bi];
      launch_vit_layernorm(d_h, d_n, B.ln1_w, B.ln1_b, P, 1152, 1e-6f, g_str);
      launch_vit_f32_to_fp16(d_n, d_xbf, (size_t)P * 1152, g_str);
      proj_gemm(d_xbf, B.qkv_w, d_qkv, P, 3456, 1152);
      launch_vit_bias_add(d_qkv, B.qkv_b, P, 3456, g_str);
      launch_vit_rope_qkv(d_qkv, d_cos, d_sin, d_qb, d_kb, d_vb, P, g_str);
      launch_vit_flash_wmma_db(d_qb, d_kb, d_vb, d_attn, P, scale, g_str);
      launch_vit_f32_to_fp16(d_attn, d_xbf, (size_t)P * 1152, g_str);
      proj_gemm(d_xbf, B.proj_w, d_qkv, P, 1152, 1152);
      launch_vit_bias_resadd(d_h, d_qkv, B.proj_b, P, 1152, g_str);
      launch_vit_layernorm(d_h, d_n, B.ln2_w, B.ln2_b, P, 1152, 1e-6f, g_str);
      launch_vit_f32_split_fp16(d_n, d_xbf, d_xlo, (size_t)P * 1152, g_str);
      proj_gemm_split(d_xbf, d_xlo, B.fc1_w, d_mlp, P, 4304, 1152);
      launch_vit_bias_add(d_mlp, B.fc1_b, P, 4304, g_str);
      launch_vit_gelu_tanh_split(d_mlp, d_xbf, d_xlo, (size_t)P * 4304, g_str);
      proj_gemm_split(d_xbf, d_xlo, B.fc2_w, d_qkv, P, 1152, 4304);
      launch_vit_bias_resadd(d_h, d_qkv, B.fc2_b, P, 1152, g_str);
      if (dump_prefix) {
        char nm[32];
        snprintf(nm, sizeof nm, "block%02d.npy", bi);
        dump_f32(nm, d_h, P, 1152);
      }
    };

    // patch_embed: fp32 -> split-fp16, dual GEMM + bias
    CK(hipMemcpy(d_mlp, patches, (size_t)P * 1536 * 4,
                 hipMemcpyHostToDevice));  // d_mlp doubles as staging
    launch_vit_f32_split_fp16(d_mlp, d_xbf, d_xlo, (size_t)P * 1536, g_str);
    proj_gemm_split(d_xbf, d_xlo, patch_w, d_h, P, 1152, 1536);
    launch_vit_bias_add(d_h, patch_b, P, 1152, g_str);
    dump_f32("patchembed.npy", d_h, P, 1152);

    // pos_embed gather
    {
      std::vector<int> hidx;
      std::vector<float> hwts;
      host_pos_interp(gh, gw, hidx, hwts);
      CK(hipMemcpy(d_idx, hidx.data(), hidx.size() * 4, hipMemcpyHostToDevice));
      CK(hipMemcpy(d_wts, hwts.data(), hwts.size() * 4, hipMemcpyHostToDevice));
      launch_vit_pos_embed(d_h, pos_table, d_idx, d_wts, P, g_str);
    }
    dump_f32("embed.npy", d_h, P, 1152);

    for (int bi = 0; bi < 27; bi++) run_block(bi);

    // merger: LN -> fc1 -> erf-GELU -> fc2 (+bias), then bf16 RNE quantize
    launch_vit_layernorm(d_h, d_n, mg_ln_w, mg_ln_b, P, 1152, 1e-6f, g_str);
    dump_f32("merger_ln.npy", d_n, M, 4608);
    launch_vit_f32_to_fp16(d_n, d_xbf, (size_t)M * 4608, g_str);
    proj_gemm(d_xbf, mg_fc1_w, d_mlp, M, 4608, 4608);
    launch_vit_bias_add(d_mlp, mg_fc1_b, M, 4608, g_str);
    dump_f32("merger_fc1.npy", d_mlp, M, 4608);
    launch_vit_gelu_erf_fp16(d_mlp, d_xbf, (size_t)M * 4608, g_str);
    proj_gemm(d_xbf, mg_fc2_w, d_out, M, out_dim, 4608);
    launch_vit_bias_add(d_out, mg_fc2_b, M, out_dim, g_str);
    launch_vit_f32_to_bf16(d_out, d_emb_bf16, (size_t)M * out_dim, g_str);
    dump_f32("merged.npy", d_out, M, out_dim);
    if (dump_prefix) {
      std::vector<uint16_t> h((size_t)M * out_dim);
      CK(hipMemcpy(h.data(), d_emb_bf16, h.size() * 2, hipMemcpyDeviceToHost));
      vit_npy_write_u16((ddir + "/embeds.bf16.npy").c_str(), h.data(), M, out_dim);
    }
    return M;
  }
};

// --- model -------------------------------------------------------------------
#endif  // !QWENOX_VISION_KERNELS_ONLY
