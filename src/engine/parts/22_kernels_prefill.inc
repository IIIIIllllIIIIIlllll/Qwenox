#include <type_traits>

// ================== prefill batch (Phase 3a) kernels =========================

#ifndef QWENOX_ENGINE_KERNELS_H
// fp32 -> bf16 (round to nearest even)
__device__ inline uint16_t f2bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
__device__ inline float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
#endif

// fp32 -> KV-cache 16-bit encoding (RNE): bf16 bits by default, fp16 bits
// when KVT is __half. Lets the bf16-oriented conversion kernels below serve
// the FP16 KV cache as raw-bits writers.
template <class KVT>
__device__ __forceinline__ uint16_t cvt_f2bits(float f) { return f2bf(f); }
template <>
__device__ __forceinline__ uint16_t cvt_f2bits<__half>(float f) {
  return __half_as_ushort(__float2half_rn(f));
}

__global__ void k_bf16_to_f32(const uint16_t* __restrict__ x,
                              float* __restrict__ out, uint64_t n) {
  uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (i < n) out[i] = bf2f(x[i]);
}

// Direct embedding gather into the four-branch BF16 hyper-connection state.
__global__ void k_q4cp_row_b_hc_bf16(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ scales,
    const float* __restrict__ cb, const int* __restrict__ d_tokens,
    uint64_t cols, uint64_t scale_stride, uint16_t* __restrict__ out) {
  uint64_t row = (uint64_t)d_tokens[blockIdx.x];
  out += (size_t)blockIdx.x * 4 * cols;
  uint64_t g = threadIdx.x;
  if (g * 32 >= cols) return;
  const uint8_t* rc = codes + row * (cols / 2) + g * 16;
  const uint8_t* rs = scales + row * scale_stride;
  float s = __half2float(*(const __half*)(rs + g * 2));
  uint4 pk = *(const uint4*)rc;
  uint32_t packed[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    uint32_t v = packed[i];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int c = (int)(g * 32 + i * 8 + j);
      uint16_t value = f2bf(__ldg(cb + (v & 0xf)) * s);
      out[c] = value;
      out[cols + c] = value;
      out[2 * cols + c] = value;
      out[3 * cols + c] = value;
      v >>= 4;
    }
  }
}

__global__ void k_rmsnorm_zc_grouped_bf16(
    const uint16_t* __restrict__ x, const float* __restrict__ w,
    uint16_t* __restrict__ out, int gsize, float eps, int ngroups,
    float* __restrict__ sc = nullptr) {
  const uint16_t* xg = x + (size_t)blockIdx.x * gsize;
  const float* wg = w + (size_t)(blockIdx.x % ngroups) * gsize;
  uint16_t* og = out ? out + (size_t)blockIdx.x * gsize : nullptr;
  __shared__ float sm[1024];
  int t = threadIdx.x;
  float ss = 0.f;
  for (int i = t; i < gsize; i += blockDim.x) {
    float value = bf2f(xg[i]);
    ss += value * value;
  }
  sm[t] = ss;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (t < off) sm[t] += sm[t + off];
    __syncthreads();
  }
  float inv = rsqrtf(sm[0] / gsize + eps);
  if (sc && t == 0) sc[blockIdx.x] = inv;  // B2-2: 归一化挪进 GEMM，Rhat 不落盘
  if (!og) return;
  for (int i = t; i < gsize; i += blockDim.x)
    og[i] = f2bf(bf2f(xg[i]) * inv * (1.f + wg[i]));
}

// --- Q4C-P full dequant to bf16: one thread per 32-col group
__global__ void k_dequant_q4cp_bf16(const uint8_t* __restrict__ codes,
                                    const uint8_t* __restrict__ scales,
                                    const float* __restrict__ cb,
                                    uint16_t* __restrict__ out, uint64_t rows,
                                    uint64_t cols, uint64_t scale_stride) {
  uint64_t gpr = cols / 32;
  uint64_t gid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (gid >= rows * gpr) return;
  uint64_t r = gid / gpr, g = gid % gpr;
  const uint8_t* rc = codes + r * (cols / 2) + g * 16;
  float s = __half2float(*(const __half*)(scales + r * scale_stride + g * 2));
  uint16_t* o = out + r * cols + g * 32;
#pragma unroll
  for (int b = 0; b < 16; b++) {
    uint32_t v = rc[b];
    o[2 * b] = f2bf(__ldg(cb + (v & 0xf)) * s);
    o[2 * b + 1] = f2bf(__ldg(cb + (v >> 4)) * s);
  }
}

// --- q8g64 full dequant to bf16: w'[r][c] = code*s + m (8 coalesced threads per 64-col group)
// Keeps the same launch geometry (1 block per 256 groups, 256 threads) as callers & ktest,
// while turning 32-way strided 1B/2B accesses into coalesced 4B loads + 16B uint4 stores.
__global__ void k_dequant_q8g64_bf16(const uint8_t* __restrict__ w,
                                     uint16_t* __restrict__ out, uint64_t rows,
                                     uint64_t cols) {
  const uint64_t gpr = cols >> 6;
  const uint64_t total_groups = rows * gpr;
  const uint64_t g_base = (uint64_t)blockIdx.x * 256;
  const int tid = threadIdx.x;
  const int sub = tid & 7;          // 0..7 -> 8 consecutive cols per thread
  const int grp_in_pass = tid >> 3;  // 32 groups per pass
  const uint64_t rstride = cols + gpr * 4;
#pragma unroll
  for (int pass = 0; pass < 8; pass++) {
    const uint64_t gid = g_base + (uint64_t)pass * 32 + (uint64_t)grp_in_pass;
    if (gid >= total_groups) return;
    const uint64_t r = gid / gpr, g = gid - r * gpr;
    const uint8_t* rp = w + r * rstride;
    // rstride = cols + (cols/64)*4 is always 4B-aligned (not always 8B-aligned, e.g. cols=320 -> 340B).
    const uint8_t* cp = rp + g * 64 + (uint64_t)sub * 8;
    const uint32_t c0 = *(const uint32_t*)(cp);
    const uint32_t c1 = *(const uint32_t*)(cp + 4);
    const uint32_t sm = *(const uint32_t*)(rp + cols + g * 4);
    const float s = __half2float(__ushort_as_half((unsigned short)(sm & 0xffffu)));
    const float mn = __half2float(__ushort_as_half((unsigned short)(sm >> 16)));
    const uint32_t p0 = (uint32_t)f2bf((float)(c0 & 0xffu) * s + mn) |
                        ((uint32_t)f2bf((float)((c0 >> 8) & 0xffu) * s + mn) << 16);
    const uint32_t p1 = (uint32_t)f2bf((float)((c0 >> 16) & 0xffu) * s + mn) |
                        ((uint32_t)f2bf((float)(c0 >> 24) * s + mn) << 16);
    const uint32_t p2 = (uint32_t)f2bf((float)(c1 & 0xffu) * s + mn) |
                        ((uint32_t)f2bf((float)((c1 >> 8) & 0xffu) * s + mn) << 16);
    const uint32_t p3 = (uint32_t)f2bf((float)((c1 >> 16) & 0xffu) * s + mn) |
                        ((uint32_t)f2bf((float)(c1 >> 24) * s + mn) << 16);
    *(uint4*)(out + r * cols + g * 64 + (uint64_t)sub * 8) = make_uint4(p0, p1, p2, p3);
  }
}

// --- q8g32 planar full dequant to bf16 (8 coalesced threads per 32-col group)
__global__ void k_dequant_q8g32_bf16(const int8_t* __restrict__ q,
                                     const __half* __restrict__ s,
                                     uint16_t* __restrict__ out, uint64_t rows,
                                     uint64_t cols) {
  const uint64_t total_groups = rows * (cols / 32);
  const uint64_t g_base = (uint64_t)blockIdx.x * 256;
  const int tid = threadIdx.x;
  const int sub = tid & 7;
  const int grp_in_pass = tid >> 3;
#pragma unroll
  for (int pass = 0; pass < 8; pass++) {
    const uint64_t gid = g_base + (uint64_t)pass * 32 + (uint64_t)grp_in_pass;
    if (gid >= total_groups) return;
    const float sc = __half2float(s[gid]);
    const uint32_t w = *(const uint32_t*)(q + gid * 32 + (uint64_t)sub * 4);
    const uint16_t b0 = f2bf((float)(int8_t)(uint8_t)(w) * sc);
    const uint16_t b1 = f2bf((float)(int8_t)(uint8_t)(w >> 8) * sc);
    const uint16_t b2 = f2bf((float)(int8_t)(uint8_t)(w >> 16) * sc);
    const uint16_t b3 = f2bf((float)(int8_t)(uint8_t)(w >> 24) * sc);
    const uint2 ov = {(uint32_t)b0 | ((uint32_t)b1 << 16),
                      (uint32_t)b2 | ((uint32_t)b3 << 16)};
    *(uint2*)(out + gid * 32 + (uint64_t)sub * 4) = ov;
  }
}

// --- q8g32_g4 (dtype 25) 4-row interleaved split-scale dequant to bf16 -------
__global__ void k_dequant_q8g32_g4_bf16(const uint8_t* __restrict__ w,
                                        uint16_t* __restrict__ out,
                                        uint64_t rows, uint64_t cols) {
  const uint64_t blocks = cols >> 5;
  const uint64_t total_groups = rows * blocks;
  const uint64_t g_base = (uint64_t)blockIdx.x * 256;
  const int tid = threadIdx.x;
  const int sub = tid & 7;
  const int grp_in_pass = tid >> 3;
#pragma unroll
  for (int pass = 0; pass < 8; pass++) {
    const uint64_t gid = g_base + (uint64_t)pass * 32 + (uint64_t)grp_in_pass;
    if (gid >= total_groups) return;
    const uint64_t row = gid / blocks;
    const uint64_t b = gid - row * blocks;
    const uint64_t g4 = row >> 2;
    const uint64_t r4 = row & 3;
    const uint8_t* gp = w + g4 * (blocks * 136);
    const float sc = __half2float(((const __half*)(gp + b * 8))[r4]);
    const uint32_t qv =
        *(const uint32_t*)(gp + blocks * 8 + b * 128 + r4 * 32 + (uint64_t)sub * 4);
    const uint16_t b0 = f2bf((float)(int8_t)(uint8_t)(qv) * sc);
    const uint16_t b1 = f2bf((float)(int8_t)(uint8_t)(qv >> 8) * sc);
    const uint16_t b2 = f2bf((float)(int8_t)(uint8_t)(qv >> 16) * sc);
    const uint16_t b3 = f2bf((float)(int8_t)(uint8_t)(qv >> 24) * sc);
    const uint2 ov = {(uint32_t)b0 | ((uint32_t)b1 << 16),
                      (uint32_t)b2 | ((uint32_t)b3 << 16)};
    *(uint2*)(out + gid * 32 + (uint64_t)sub * 4) = ov;
  }
}

// --- fp32 [P,n] (row stride xs) -> compact bf16 [P,n]
__global__ void k_f32_to_bf16(const float* __restrict__ x, uint16_t* __restrict__ out,
                              uint64_t xs, int P, int n) {
  uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (i >= (uint64_t)P * n) return;
  uint64_t t = i / n, c = i % n;
  out[i] = f2bf(x[t * xs + c]);
}

// 4 floats/thread variant; requires n % 4 == 0, xs % 4 == 0 and 16B-aligned
// base pointers (host-checked, scalar kernel is the fallback)
__global__ void k_f32_to_bf16_v4(const float* __restrict__ x,
                                 uint16_t* __restrict__ out, uint64_t xs, int P,
                                 int n, const int* __restrict__ dvb = nullptr) {
  if (dvb) out += (size_t)(*dvb) * n;  // P3-B: device-mirrored base offset
  uint64_t n4 = (uint64_t)n / 4;
  uint64_t i4 = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (i4 >= (uint64_t)P * n4) return;
  uint64_t t = i4 / n4;
  uint64_t c = (i4 - t * n4) * 4;
  float4 v = *(const float4*)(x + t * xs + c);
  uint16_t o[4] = {f2bf(v.x), f2bf(v.y), f2bf(v.z), f2bf(v.w)};
  uint2 pk;
  pk.x = (uint32_t)o[0] | ((uint32_t)o[1] << 16);
  pk.y = (uint32_t)o[2] | ((uint32_t)o[3] << 16);
  *(uint2*)(out + i4 * 4) = pk;
}

// k_sigmoid_gate (a / (1 + exp(-g)), same expression) + the o_proj input
// conversion k_f32_to_bf16_v4 in one pass, bf16 out. The gate is read straight
// from the q_proj output qg [P][24][2][256] (the half k_qsa_qsplit would copy
// into gs), so qsplit skips that copy. a/out: [P][6144] flat, n4 = P*6144/4.
template <bool Split2 = false, class TQ = float>
__global__ void k_sigmoid_gate_bf16_v4(const float* __restrict__ a,
                                       const TQ* __restrict__ qg,
                                       uint16_t* __restrict__ out, uint64_t n4,
                                       int P = 0, int qdim = 6144) {
  uint64_t i4 = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (i4 >= n4) return;
  const uint64_t i = i4 * 4, t = i / (uint64_t)qdim, r = i - t * (uint64_t)qdim;
  float4 v = *(const float4*)(a + i);
  const TQ* qp = qg + t * (uint64_t)(2 * qdim) + (r >> 8) * 512 + 256 + (r & 255);
  float4 w;
  if constexpr (sizeof(TQ) == 2) {
    uint2 u = *reinterpret_cast<const uint2*>(qp);
    w = make_float4(__uint_as_float((u.x & 0xFFFFu) << 16),
                    __uint_as_float(u.x & 0xFFFF0000u),
                    __uint_as_float((u.y & 0xFFFFu) << 16),
                    __uint_as_float(u.y & 0xFFFF0000u));
  } else {
    w = *reinterpret_cast<const float4*>(qp);
  }
  uint16_t o[4] = {f2bf(v.x / (1.f + expf(-w.x))), f2bf(v.y / (1.f + expf(-w.y))),
                   f2bf(v.z / (1.f + expf(-w.z))), f2bf(v.w / (1.f + expf(-w.w)))};
  uint2 pk;
  pk.x = (uint32_t)o[0] | ((uint32_t)o[1] << 16);
  pk.y = (uint32_t)o[2] | ((uint32_t)o[3] << 16);
  uint16_t* dst = Split2
      ? (out + (r >= 3072 ? (size_t)P * 3072 : 0) + (size_t)t * 3072 +
         (r >= 3072 ? r - 3072 : r))
      : (out + i);
  *(uint2*)dst = pk;
}

// Compact BF16 [P,512] V rows into block-transposed
// [block][kvh][dim][slot] storage. Each thread owns one dimension of one KV
// head and packs the four token slots, so the WMMA V gather can issue one
// contiguous 64-bit load per four-key group. The leading partial block keeps
// its slots < base (earlier rows). Slots >= base + P of the trailing partial
// block are written as ZERO: k_qsa_wmma<true> loads whole 4-slot groups and
// multiplies the masked slots by p = 0 inside the WMMA, and on gfx1151 the
// result is NOT independent of those V bits (stale finite values changed
// the output LSBs; A5 off-vs-paged divergence, 2026-09-24). Zero keeps the
// output a function of valid rows only, identical for paged / unpaged.
// D2-S1b: k_qsa_wmma<true> now also masks slots >= ntok in registers after
// the group load (a verify batch of P+1 writes a real V where a batch of P
// wrote 0); this store-side zero stays as belt-and-braces for the
// k_qsa_wmma6 / union readers.
// KVT = uint16_t: bf16 bits; KVT = __half: fp16 bits (same layout).
template <class KVT = uint16_t>
__global__ void k_f32_to_bf16_v4_bt(const float* __restrict__ x,
                                    uint16_t* __restrict__ out, uint64_t xs,
                                    int P, int n, int base,
                                    const int* __restrict__ dvb = nullptr) {
  if (dvb) base = *dvb;  // P3-B: device-mirrored base
  const int dims = n / 2;
  const int b0 = base / 4;
  const int b1 = (base + P + 3) / 4;
  uint64_t gid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  uint64_t work = (uint64_t)(b1 - b0) * n;
  if (gid >= work) return;
    int b = b0 + (int)(gid / n);
    int hd = (int)(gid % n);
  int kvh = hd / dims;
  int dim = hd - kvh * dims;
  uint16_t v[4] = {};
  int valid = 0;
#pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    int abs = b * 4 + slot;
    if (abs >= base) {
      if (abs < base + P) v[slot] = cvt_f2bits<KVT>(x[(size_t)(abs - base) * xs + kvh * (n / 2) + dim]);
      valid |= 1 << slot;
    }
  }
  uint16_t* dst = out + (((size_t)b * 2 + kvh) * (n / 2) + dim) * 4;
  if (valid == 0xf) {
    uint2 pk;
    pk.x = (uint32_t)v[0] | ((uint32_t)v[1] << 16);
    pk.y = (uint32_t)v[2] | ((uint32_t)v[3] << 16);
    *(uint2*)dst = pk;
  } else {
#pragma unroll
    for (int slot = 0; slot < 4; ++slot)
      if (valid & (1 << slot)) dst[slot] = v[slot];
  }
}

// Expand one Q8 layer into logical BF16 K and block-transposed BF16 V.
// A wave owns 32 dimensions x 4 token slots. The source may be paged, but
// both outputs are contiguous logical rows; attention must use ptab=null.
// Zero the incomplete final block so stale/future V cannot enter WMMA.
__global__ void k_q8_prefill_expand(const KvQ8Block* __restrict__ kc,
                                    const KvQ8Block* __restrict__ vc,
                                    uint16_t* __restrict__ kb,
                                    uint16_t* __restrict__ vt, int N,
                                    const int* __restrict__ ptab = nullptr) {
  const int wave = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31;
  const int block = wave / 16, group = wave % 16;
  if (block >= (N + 3) / 4) return;
  uint16_t v[4];
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const int row = block * 4 + s;
    uint16_t k = 0;
    v[s] = 0;
    if (row < N) {
      const size_t src = (size_t)kv_row(ptab, row) * 16 + group;
      k = f2bf(__half2float(kc[src].scale) * (float)kc[src].q[lane]);
      v[s] = f2bf(__half2float(vc[src].scale) * (float)vc[src].q[lane]);
    }
    kb[(size_t)row * 512 + group * 32 + lane] = k;
  }
  const uint2 packed = {(uint32_t)v[0] | ((uint32_t)v[1] << 16),
                        (uint32_t)v[2] | ((uint32_t)v[3] << 16)};
  *(uint2*)(vt + ((size_t)block * 512 + group * 32 + lane) * 4) = packed;
}

// Expand one NVFP4 layer into logical BF16 K and block-transposed BF16 V.
// Same wave geometry as k_q8_prefill_expand: 1 wave owns 32 dims (= 2 group-16s) x 4 slots.
__global__ void k_nvfp4_prefill_expand(const KvNvfp4Block* __restrict__ kc,
                                       const KvNvfp4Block* __restrict__ vc,
                                       uint16_t* __restrict__ kb,
                                       uint16_t* __restrict__ vt, int N,
                                       const int* __restrict__ ptab = nullptr) {
  const int wave = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 31, sub = lane >> 4, l16 = lane & 15;
  const int block = wave / 16, g32 = wave % 16, group = g32 * 2 + sub;
  if (block >= (N + 3) / 4) return;
  uint16_t v[4];
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const int row = block * 4 + s;
    uint16_t k = 0;
    v[s] = 0;
    if (row < N) {
      const size_t src = (size_t)kv_row(ptab, row) * 32 + group;
      const uint8_t kbyte = kc[src].q[l16 >> 1];
      const uint8_t vbyte = vc[src].q[l16 >> 1];
      const uint8_t knib = (l16 & 1) ? (kbyte >> 4) : (kbyte & 0xFu);
      const uint8_t vnib = (l16 & 1) ? (vbyte >> 4) : (vbyte & 0xFu);
      k = f2bf(e2m1_decode(knib, 0.5f * __half2float(kc[src].scale)));
      v[s] = f2bf(e2m1_decode(vnib, 0.5f * __half2float(vc[src].scale)));
    }
    kb[(size_t)row * 512 + g32 * 32 + lane] = k;
  }
  const uint2 packed = {(uint32_t)v[0] | ((uint32_t)v[1] << 16),
                        (uint32_t)v[2] | ((uint32_t)v[3] << 16)};
  *(uint2*)(vt + ((size_t)block * 512 + g32 * 32 + lane) * 4) = packed;
}

// P3-B: device-base + page-table variants for graph capture. Logical rows
// [*dvb, *dvb+P) are mapped through kv_row (identity when ptab == null), so a
// single launch replaces the host kv_runs loop; element math is the same
// f2bf / raw-copy as the kernels above -> bit-identical outputs.
__global__ void k_f32_to_bf16_v4_pd(const float* __restrict__ x,
                                    uint16_t* __restrict__ out,
                                    const int* __restrict__ ptab, int P, int n,
                                    const int* __restrict__ dvb) {
  const int base = *dvb;
  uint64_t n4 = (uint64_t)n / 4;
  uint64_t i4 = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (i4 >= (uint64_t)P * n4) return;
  uint64_t t = i4 / n4;
  uint64_t c = (i4 - t * n4) * 4;
  float4 v = *(const float4*)(x + t * n + c);
  uint16_t o[4] = {f2bf(v.x), f2bf(v.y), f2bf(v.z), f2bf(v.w)};
  uint2 pk;
  pk.x = (uint32_t)o[0] | ((uint32_t)o[1] << 16);
  pk.y = (uint32_t)o[2] | ((uint32_t)o[3] << 16);
  *(uint2*)(out + (size_t)kv_row(ptab, base + (int)t) * n + c) = pk;
}

// Block-transposed V store for logical rows [*dvb, *dvb+P), paged. A page
// holds whole 4-token blocks, so all four slots of a logical block land in
// one physical block; the partial-edge keep/zero rules match
// k_f32_to_bf16_v4_bt exactly (slots < base keep, slots >= base+P zero).
template <class KVT = uint16_t>
__global__ void k_f32_to_bf16_v4_bt_pd(const float* __restrict__ x,
                                       uint16_t* __restrict__ out,
                                       const int* __restrict__ ptab, int P,
                                       int n, const int* __restrict__ dvb) {
  const int base = *dvb;
  const int dims = n / 2;
  const int b0 = base / 4;
  const int b1 = (base + P + 3) / 4;
  uint64_t gid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  uint64_t work = (uint64_t)(b1 - b0) * n;
  if (gid >= work) return;
  int b = b0 + (int)(gid / n);
  int hd = (int)(gid % n);
  int kvh = hd / dims;
  int dim = hd - kvh * dims;
  uint16_t v[4] = {};
  int valid = 0;
#pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    int abs = b * 4 + slot;
    if (abs >= base) {
      if (abs < base + P) v[slot] = cvt_f2bits<KVT>(x[(size_t)(abs - base) * n + kvh * dims + dim]);
      valid |= 1 << slot;
    }
  }
  const int pb = kv_row(ptab, max(base, b * 4)) >> 2;
  uint16_t* dst = out + (((size_t)pb * 2 + kvh) * dims + dim) * 4;
  if (valid == 0xf) {
    uint2 pk;
    pk.x = (uint32_t)v[0] | ((uint32_t)v[1] << 16);
    pk.y = (uint32_t)v[2] | ((uint32_t)v[3] << 16);
    *(uint2*)dst = pk;
  } else {
#pragma unroll
    for (int slot = 0; slot < 4; ++slot)
      if (valid & (1 << slot)) dst[slot] = v[slot];
  }
}

// FP32 KV rows [base, base+P) through the page table (replaces the host
// kv_runs memcpy loop during capture; pure copy, bit-identical).
__global__ void k_kv_rows_store_pd(float* __restrict__ dst,
                                   const float* __restrict__ src,
                                   const int* __restrict__ ptab, int P,
                                   const int* __restrict__ dvb) {
  const int lr = blockIdx.x;
  if (lr >= P) return;
  const int phys = kv_row(ptab, *dvb + lr);
  const float4* s = (const float4*)(src + (size_t)lr * 512);
  float4* d = (float4*)(dst + (size_t)phys * 512);
  for (int i = threadIdx.x; i < 128; i += blockDim.x) d[i] = s[i];
}

// Rebuild block-transposed V for absolute rows [r0, r1) from the row-major
// BF16 cache (kvsnap restore: the snapshot stores only the row-major cache).
// Same packing as k_f32_to_bf16_v4_bt (n = 512); bits are copied, so the
// result equals what the live prefill/decode stores wrote. Slots < r0 are left
// untouched; slots >= r1 of the trailing partial block are zeroed (same rule
// as k_f32_to_bf16_v4_bt).
__global__ void k_bf16_rows_to_bt(const uint16_t* __restrict__ vc,
                                  uint16_t* __restrict__ vct, int r0, int r1) {
  const int b0 = r0 / 4, b1 = (r1 + 3) / 4;
  uint64_t gid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (gid >= (uint64_t)(b1 - b0) * 512) return;
  const int b = b0 + (int)(gid / 512), i = (int)(gid % 512);
  uint16_t* dst = vct + ((size_t)b * 512 + i) * 4;
#pragma unroll
  for (int slot = 0; slot < 4; ++slot) {
    const int t = b * 4 + slot;
    if (t >= r0) dst[slot] = t < r1 ? vc[(size_t)t * 512 + i] : (uint16_t)0;
  }
}

// --- batched GR combine: x[t*d+i] = mean_b G[t][b*d+i] * Rhat[t][b*d+i]
template <bool Fused = false>
__global__ void k_gr_combine_b(const float* __restrict__ G, const float* __restrict__ Rhat,
                               float* __restrict__ x, int d, int branches, int P,
                               uint16_t* __restrict__ bf16 = nullptr) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= P * d) return;
  int t = i / d, c = i - t * d;
  const float* Gt = G + (size_t)t * branches * d;
  const float* Rt = Rhat + (size_t)t * branches * d;
  float acc = 0.f;
  for (int b = 0; b < branches; b++) {
    float gate = Gt[b * d + c];
    if (Fused) gate = 1.f / (1.f + expf(-gate));
    acc += gate * Rt[b * d + c];
  }
  float value = acc / branches;
  x[i] = value;
  if (Fused) bf16[i] = f2bf(value);
}

// BF16 HC state; one block per token.
__global__ void k_gr_combine_b_hc_bf16(
    const float* __restrict__ G, const uint16_t* __restrict__ Rhat,
    float* __restrict__ x, int d, int branches, int P,
    uint16_t* __restrict__ xbf16, int cspan) {
  int t = blockIdx.x;
  if (t >= P) return;
  // blockIdx.y takes a cspan-wide column slice (cspan >= d: whole row). Each
  // column is computed by one thread with identical ops regardless of split.
  const int c0 = cspan >= d ? 0 : blockIdx.y * cspan;
  const int c1 = cspan >= d ? d : min(c0 + cspan, d);
  const float* Gt = G + (size_t)t * branches * d;
  const uint16_t* Rt = Rhat + (size_t)t * branches * d;
  float* xt = x + (size_t)t * d;
  uint16_t* x16t = xbf16 + (size_t)t * d;
  for (int c = c0 + threadIdx.x; c < c1; c += blockDim.x) {
    float acc = 0.f;
    for (int b = 0; b < branches; b++) {
      float gate = 1.f / (1.f + expf(-Gt[b * d + c]));
      acc += gate * bf2f(Rt[b * d + c]);
    }
    float value = acc / branches;
    xt[c] = value;
    x16t[c] = f2bf(value);
  }
}

// --- batched GR write: R[t][b*d+i] += 2*sigmoid(w4[t][b]/4) * y[t*d+i]
__global__ void k_gr_write_b(const float* __restrict__ w4, float* __restrict__ R,
                             const float* __restrict__ y, int d, int branches, int P) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= P * d) return;
  int t = i / d, c = i - t * d;
  float* Rt = R + (size_t)t * branches * d;
  const float* wt = w4 + t * branches;
  for (int b = 0; b < branches; b++) {
    float s = 2.f / (1.f + expf(-wt[b] * 0.25f));
    Rt[b * d + c] += s * y[i];
  }
}

template <class TY = float>
__global__ void k_gr_write_b_hc_bf16(const float* __restrict__ w4,
                                     uint16_t* __restrict__ R,
                                     const TY* __restrict__ y, int d,
                                     int branches, int P) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= P * d) return;
  int t = i / d, c = i - t * d;
  uint16_t* Rt = R + (size_t)t * branches * d;
  const float* wt = w4 + t * branches;
  const float yi = [&]() -> float {
    if constexpr (sizeof(TY) == 2) return bf2f(y[i]);
    else return y[i];
  }();
  for (int b = 0; b < branches; b++) {
    float s = 2.f / (1.f + expf(-wt[b] * 0.25f));
    Rt[b * d + c] = f2bf(bf2f(Rt[b * d + c]) + s * yi);
  }
}

// 块内点积归约。求和顺序与原先一致：warp xor，再由 32 路 xor 吃掉 nw 个 warp 和。
// s_dot 与 sm 分开，调用方把返回值留在寄存器后即可复用 sm。开头一道屏障保证上一轮
// 还在读 sm 的线程（f4 的分支循环）已经读完。sm 至少要放下 nw 个 warp 和。
__device__ inline float cvec_reduce(float partial, int lane, float* sm, float* s_dot) {
  __syncthreads();
#pragma unroll
  for (int o = 16; o; o >>= 1) partial += __shfl_xor(partial, o, 32);
  const int nw = (int)(blockDim.x >> 5);
  if ((lane & 31) == 0) sm[lane >> 5] = partial;
  __syncthreads();
  if (lane < 32) {
    float t = lane < nw ? sm[lane] : 0.f;
#pragma unroll
    for (int o = 16; o; o >>= 1) t += __shfl_xor(t, o, 32);
    if (lane == 0) *s_dot = t;
  }
  __syncthreads();
  return *s_dot;
}

// [gr-injfuse-begin]  (sed-extracted by tools/injfuse_proto.cu — needs f2bf/bf2f)
// BF16 residual state and BF16 normalized output. The rounded residual is
// accumulated into the norm (scatter/store-before-norm order), halving HC
// state traffic.
__global__ void k_gr_scatter_norm_b_hc_bf16(
    const float* __restrict__ w4, uint16_t* __restrict__ R,
    const float* __restrict__ y, const float* __restrict__ w,
    uint16_t* __restrict__ Rhat, int d, int branches, int P, float eps,
    const float* __restrict__ cdir = nullptr, float cs = 0.f) {
  int group = blockIdx.x;
  if (group >= P * branches) return;
  int t = group / branches;
  int b = group - t * branches;
  int lane = threadIdx.x;
  uint16_t* Rg = R + (size_t)group * d;
  const float* yg = y + (size_t)t * d;
  const float* wg = w + (size_t)b * d;
  uint16_t* og = Rhat + (size_t)group * d;
  __shared__ float sm[256];
  __shared__ float s_dot;
  __shared__ float inject;
  if (lane == 0)
    inject = 2.f / (1.f + expf(-w4[(size_t)t * branches + b] * 0.25f));
  __syncthreads();

  float values[10];
  float ss = 0.f;
  float partial = 0.f;
  const bool proj = cdir != nullptr;
#pragma unroll
  for (int j = 0; j < 10; j++) {
    int c = lane + j * 256;
    float rounded = 0.f;
    if (c < d) {
      uint16_t r16 = f2bf(bf2f(Rg[c]) + inject * yg[c]);
      // 投影时中间残差只留在寄存器里，最后写一次投影后的值。先写再整段重写
      // 会在多路 verify 上多一轮残差流量。
      if (!proj) Rg[c] = r16;
      rounded = bf2f(r16);
      if (proj) partial += rounded * cdir[c];
      else ss += rounded * rounded;
    }
    values[j] = rounded;
  }
  if (proj) {
    const float cd = cvec_reduce(partial, lane, sm, &s_dot) * cs;
    ss = 0.f;
#pragma unroll
    for (int j = 0; j < 10; j++) {
      const int c = lane + j * 256;
      if (c < d) {
        const uint16_t r16 = f2bf(values[j] - cd * cdir[c]);
        Rg[c] = r16;
        values[j] = bf2f(r16);
        ss += values[j] * values[j];
      }
    }
  }
  sm[lane] = ss;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (lane < off) sm[lane] += sm[lane + off];
    __syncthreads();
  }
  float inv = rsqrtf(sm[0] / d + eps);
#pragma unroll
  for (int j = 0; j < 10; j++) {
    int c = lane + j * 256;
    if (c < d) og[c] = f2bf(values[j] * inv * (1.f + wg[c]));
  }
}

// HC inject fusion (QWENOX_HC_INJ_FUSE). w4[t][k] = sum_c Winj[k][c] *
// Rhat[t][c] over K = 4 * d is the next site's inject projection (an N=4
// GEMM that re-reads the whole P x 10240 Rhat). Summed in a fixed order:
// per-branch partials p[t][b][k], then b = 0..3 by inj_psum.
#ifndef QWENOX_ENGINE_KERNELS_H
__device__ inline float inj_psum(const float* __restrict__ p) {
  float x = p[0];
  x += p[4];
  x += p[8];
  x += p[12];
  return x;
}
#endif  // QWENOX_ENGINE_KERNELS_H
// Partials -> w4 [P][4] for the plain consumers (k_gr_write_b_hc_bf16).
__global__ void k_inj_psum(const float* __restrict__ pin, float* __restrict__ w4, int P) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= P * 4) return;
  w4[i] = inj_psum(pin + (size_t)(i >> 2) * 16 + (i & 3));
}
// k_gr_scatter_norm_b_hc_bf16 (d <= 2560, 4 branches) + the next site's
// inject partials pout[t][b][k] = sum_{c<d} Winj[k][b*d+c] * Rhat[t][b][c]
// (Rhat as the stored bf16, fp32 accumulate, fixed wave-shuffle + LDS order).
// Block = (T tokens, branch b), 1-D grid 4 * ceil(P / T) with the branch
// fastest (the 4 blocks sharing a token's y run together -> y L2 hits; a
// branch-major grid re-reads y from DRAM 4x and is 2x slower). The block's
// 4 x d bf16 inject slice stays in registers across its T tokens. The scatter / norm arithmetic per (t, b) is
// copied verbatim, so R and Rhat are bit-identical to the unfused kernel for
// the same inject scalar; only w4 changes (summation order vs the GEMM).
// The scalar comes from the GEMM's w4 (pfull [P][4]) or from the previous
// call's partials (pin [P][4][4]); pin != pout (other blocks still read pin).
// Write == false (B2-1, QWENOX_HC_FUSE_WRITE, default off): the write was
// already applied to R by the moe reduce (k_*_hc, same expression), so only
// the norm / Rhat / pout work remains; y/pfull/pin are unused, pass null.
// Cvec：投影折进本 kernel，且不实例化进关闭路径（关闭时寄存器与原来一致）。
// 点积在寄存器里的已舍入残差上做，残差只写投影后的那一次。T>1 时方向先放进 LDS，
// 不要每个 token 再从全局读一遍。
template <int T, bool Write = true, bool Cvec = false, class TY = float>
__global__ void __launch_bounds__(256) k_gr_scatter_norm_inj_bf16(
    const float* __restrict__ pfull, const float* __restrict__ pin,
    uint16_t* __restrict__ R, const TY* __restrict__ y,
    const float* __restrict__ w, uint16_t* __restrict__ Rhat,
    const uint16_t* __restrict__ winj, float* __restrict__ pout, int d, int P,
    float eps, float* __restrict__ sc = nullptr,
    const float* __restrict__ cdir = nullptr, float cs = 0.f) {
  const int b = blockIdx.x & 3;
  const int t0 = (blockIdx.x >> 2) * T;
  const int lane = threadIdx.x;
  __shared__ float sm[256];
  __shared__ float s_dot;
  __shared__ float red[8][4];
  __shared__ float s_inj[T];
  __shared__ float s_dir[(Cvec && T > 1) ? 2560 : 1];
  if (Write && lane < T) {
    const int t = t0 + lane;
    float v = 0.f;
    if (t < P) {
      const float x = pin ? inj_psum(pin + (size_t)t * 16 + b) : pfull[(size_t)t * 4 + b];
      v = 2.f / (1.f + expf(-x * 0.25f));
    }
    s_inj[lane] = v;
  }
  const float* wg = w + (size_t)b * d;
  float wn[10], wr[4][10];
#pragma unroll
  for (int j = 0; j < 10; j++) {
    const int c = lane + j * 256;
    wn[j] = c < d ? 1.f + wg[c] : 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++)
      wr[k][j] = c < d ? bf2f(winj[(size_t)k * 4 * d + (size_t)b * d + c]) : 0.f;
  }
  if constexpr (Cvec && T > 1) {
#pragma unroll
    for (int j = 0; j < 10; j++) {
      const int c = lane + j * 256;
      if (c < d) s_dir[c] = cdir[c];
    }
  } else if constexpr (!Cvec) {
    (void)cdir;
    (void)cs;
    (void)s_dir[0];
    (void)s_dot;
  } else {
    (void)s_dir[0];
  }
  __syncthreads();
  for (int i = 0; i < T; i++) {
    const int t = t0 + i;
    if (t >= P) break;  // block-uniform
    uint16_t* Rg = R + ((size_t)t * 4 + b) * d;
    const TY* yg = Write ? y + (size_t)t * d : nullptr;
    uint16_t* og = Rhat ? Rhat + ((size_t)t * 4 + b) * d : nullptr;
    const float inject = Write ? s_inj[i] : 0.f;
    const float* dirp = nullptr;
    if constexpr (Cvec && T > 1) dirp = s_dir;
    else if constexpr (Cvec) dirp = cdir;
    float values[10];
    float ss = 0.f;
    float partial = 0.f;
    if constexpr (!Cvec) (void)partial;
#pragma unroll
    for (int j = 0; j < 10; j++) {
      int c = lane + j * 256;
      float rounded = 0.f;
      if (c < d) {
        uint16_t r16 = Rg[c];
        if constexpr (Write) {
          float yv;
          if constexpr (sizeof(TY) == 2) yv = bf2f(yg[c]);
          else yv = yg[c];
          r16 = f2bf(bf2f(r16) + inject * yv);
          if constexpr (!Cvec) Rg[c] = r16;
        }
        rounded = bf2f(r16);
        if constexpr (Cvec) partial += rounded * dirp[c];
        else ss += rounded * rounded;
      }
      values[j] = rounded;
    }
    if constexpr (Cvec) {
      const float cd = cvec_reduce(partial, lane, sm, &s_dot) * cs;
      ss = 0.f;
#pragma unroll
      for (int j = 0; j < 10; j++) {
        const int c = lane + j * 256;
        if (c < d) {
          const uint16_t r16 = f2bf(values[j] - cd * dirp[c]);
          Rg[c] = r16;
          values[j] = bf2f(r16);
          ss += values[j] * values[j];
        }
      }
    }
    sm[lane] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (lane < off) sm[lane] += sm[lane + off];
      __syncthreads();
    }
    float inv = rsqrtf(sm[0] / d + eps);
    if (sc && lane == 0) sc[(size_t)t * 4 + b] = inv;  // B2-2: Rhat 不落盘
    float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 10; j++) {
      int c = lane + j * 256;
      if (c < d) {
        const uint16_t o = f2bf(values[j] * inv * wn[j]);
        if (og) og[c] = o;
        const float of = bf2f(o);
#pragma unroll
        for (int k = 0; k < 4; k++) a[k] += of * wr[k][j];
      }
    }
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
      for (int o = 16; o; o >>= 1) a[k] += __shfl_xor(a[k], o, 32);
    if ((lane & 31) == 0)
#pragma unroll
      for (int k = 0; k < 4; k++) red[lane >> 5][k] = a[k];
    __syncthreads();
    if (lane < 4) {
      float s = red[0][lane];
#pragma unroll
      for (int wv = 1; wv < 8; wv++) s += red[wv][lane];
      pout[((size_t)t * 4 + b) * 4 + lane] = s;
    }
  }
}

// Vectorized 2xBF16 (dword-coalesced) variant of k_gr_scatter_norm_inj_bf16 for
// d == J*512 (J=5: 2560, J=4: 2048), !Cvec: Jx uint32_t (2 BF16) loads/stores
// per thread (full 128B cache-line coalescing per wave32), warp-shuffle RMS
// reduction and T-token weight reuse (T=2 for 2560-wide BF16 inputs). Opt-out: QWENOX_SCAT_VEC=0.
template <int T, bool Write = true, class TY = float, int J = 5>
__global__ void __launch_bounds__(256) k_gr_scatter_norm_inj_bf16_v2(
    const float* __restrict__ pfull, const float* __restrict__ pin,
    uint16_t* __restrict__ R, const TY* __restrict__ y,
    const float* __restrict__ w, uint16_t* __restrict__ Rhat,
    const uint16_t* __restrict__ winj, float* __restrict__ pout, int d, int P,
    float eps, float* __restrict__ sc = nullptr, int rh_pad = 0) {
  const int b = blockIdx.x & 3;
  const int t0 = (blockIdx.x >> 2) * T;
  const int lane = threadIdx.x;
  __shared__ float s_ss[8];
  __shared__ float red[8][4];
  __shared__ float s_inj[T];
  if (Write && lane < T) {
    const int t = t0 + lane;
    float v = 0.f;
    if (t < P) {
      const float x = pin ? inj_psum(pin + (size_t)t * 16 + b) : pfull[(size_t)t * 4 + b];
      v = 2.f / (1.f + expf(-x * 0.25f));
    }
    s_inj[lane] = v;
  }
  const float2* wg2 = reinterpret_cast<const float2*>(w + (size_t)b * d);
  float wn[2 * J], wr[4][2 * J];
#pragma unroll
  for (int j = 0; j < J; j++) {
    const int p = lane + j * 256;
    const float2 wf = wg2[p];
    wn[2 * j] = 1.f + wf.x;
    wn[2 * j + 1] = 1.f + wf.y;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const uint32_t w32 = reinterpret_cast<const uint32_t*>(
          winj + (size_t)k * 4 * d + (size_t)b * d)[p];
      wr[k][2 * j] = bf2f((uint16_t)(w32 & 0xffffu));
      wr[k][2 * j + 1] = bf2f((uint16_t)(w32 >> 16));
    }
  }
  __syncthreads();
  for (int i = 0; i < T; i++) {
    const int t = t0 + i;
    if (t >= P) break;
    uint32_t* Rg2 = reinterpret_cast<uint32_t*>(R + ((size_t)t * 4 + b) * d);
    const TY* yg = Write ? y + (size_t)t * d : nullptr;
    uint32_t* og2 = Rhat ? reinterpret_cast<uint32_t*>(Rhat + (size_t)t * (4 * d + rh_pad) + b * d) : nullptr;
    const float inject = Write ? s_inj[i] : 0.f;
    float values[2 * J];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < J; j++) {
      const int p = lane + j * 256;
      const uint32_t r32 = Rg2[p];
      uint16_t r0 = (uint16_t)(r32 & 0xffffu);
      uint16_t r1 = (uint16_t)(r32 >> 16);
      if constexpr (Write) {
        float y0, y1;
        if constexpr (sizeof(TY) == 2) {
          const uint32_t y32 = reinterpret_cast<const uint32_t*>(yg)[p];
          y0 = bf2f((uint16_t)(y32 & 0xffffu));
          y1 = bf2f((uint16_t)(y32 >> 16));
        } else {
          const float2 y2 = reinterpret_cast<const float2*>(yg)[p];
          y0 = y2.x;
          y1 = y2.y;
        }
        r0 = f2bf(bf2f(r0) + inject * y0);
        r1 = f2bf(bf2f(r1) + inject * y1);
        Rg2[p] = (uint32_t)r0 | ((uint32_t)r1 << 16);
      }
      const float v0 = bf2f(r0), v1 = bf2f(r1);
      values[2 * j] = v0;
      values[2 * j + 1] = v1;
      ss += v0 * v0 + v1 * v1;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
    if ((lane & 31) == 0) s_ss[lane >> 5] = ss;
    __syncthreads();
    float tot = s_ss[0] + s_ss[1] + s_ss[2] + s_ss[3] + s_ss[4] + s_ss[5] + s_ss[6] + s_ss[7];
    const float inv = rsqrtf(tot / d + eps);
    if (sc && lane == 0) sc[(size_t)t * 4 + b] = inv;
    float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < J; j++) {
      const int p = lane + j * 256;
      const uint16_t o0 = f2bf(values[2 * j] * inv * wn[2 * j]);
      const uint16_t o1 = f2bf(values[2 * j + 1] * inv * wn[2 * j + 1]);
      if (og2) og2[p] = (uint32_t)o0 | ((uint32_t)o1 << 16);
      const float of0 = bf2f(o0), of1 = bf2f(o1);
#pragma unroll
      for (int k = 0; k < 4; k++) a[k] += of0 * wr[k][2 * j] + of1 * wr[k][2 * j + 1];
    }
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
      for (int o = 16; o; o >>= 1) a[k] += __shfl_xor(a[k], o, 32);
    if ((lane & 31) == 0)
#pragma unroll
      for (int k = 0; k < 4; k++) red[lane >> 5][k] = a[k];
    __syncthreads();
    if (lane < 4) {
      float s = red[0][lane];
#pragma unroll
      for (int wv = 1; wv < 8; wv++) s += red[wv][lane];
      pout[((size_t)t * 4 + b) * 4 + lane] = s;
    }
  }
}
// [gr-injfuse-end]

// One-block-per-token variant: y is staged in LDS once instead of being
// re-read by each of the 4 branch blocks. Per-branch arithmetic (inject,
// bf16 round-trip, 256-lane reduction tree, norm) is kept identical to
// k_gr_scatter_norm_b_hc_bf16, so results are bit-exact.
__global__ void k_gr_scatter_norm_b_hc_bf16_f4(
    const float* __restrict__ w4, uint16_t* __restrict__ R,
    const float* __restrict__ y, const float* __restrict__ w,
    uint16_t* __restrict__ Rhat, int d, int branches, int P, float eps,
    const float* __restrict__ cdir = nullptr, float cs = 0.f) {
  int t = blockIdx.x;
  if (t >= P) return;
  int lane = threadIdx.x;
  const float* yg = y + (size_t)t * d;
  __shared__ float sm[256];
  __shared__ float s_dot;
  __shared__ float s_y[2560];
  __shared__ float inject;
  for (int c = lane; c < d; c += 256) s_y[c] = yg[c];
  __syncthreads();
  for (int b = 0; b < branches; b++) {
    uint16_t* Rg = R + ((size_t)t * branches + b) * d;
    const float* wg = w + (size_t)b * d;
    uint16_t* og = Rhat + ((size_t)t * branches + b) * d;
    if (lane == 0)
      inject = 2.f / (1.f + expf(-w4[(size_t)t * branches + b] * 0.25f));
    __syncthreads();
    float values[10];
    float ss = 0.f;
    float partial = 0.f;
    const bool proj = cdir != nullptr;
#pragma unroll
    for (int j = 0; j < 10; j++) {
      int c = lane + j * 256;
      float rounded = 0.f;
      if (c < d) {
        uint16_t r16 = f2bf(bf2f(Rg[c]) + inject * s_y[c]);
        if (!proj) Rg[c] = r16;
        rounded = bf2f(r16);
        if (proj) partial += rounded * cdir[c];
        else ss += rounded * rounded;
      }
      values[j] = rounded;
    }
    if (proj) {
      const float cd = cvec_reduce(partial, lane, sm, &s_dot) * cs;
      ss = 0.f;
#pragma unroll
      for (int j = 0; j < 10; j++) {
        const int c = lane + j * 256;
        if (c < d) {
          const uint16_t r16 = f2bf(values[j] - cd * cdir[c]);
          Rg[c] = r16;
          values[j] = bf2f(r16);
          ss += values[j] * values[j];
        }
      }
    }
    sm[lane] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (lane < off) sm[lane] += sm[lane + off];
      __syncthreads();
    }
    float inv = rsqrtf(sm[0] / d + eps);
#pragma unroll
    for (int j = 0; j < 10; j++) {
      int c = lane + j * 256;
      if (c < d) og[c] = f2bf(values[j] * inv * (1.f + wg[c]));
    }
    __syncthreads();
  }
}
// Fuse a hyper-connection residual update with the following grouped norm.
// The model uses d=2560 and 1024-thread blocks, so each lane retains at most
// three updated values across the reduction instead of reloading R.
template <bool Bf16 = false>
__global__ void k_gr_scatter_norm_b(const float* __restrict__ w4,
                                    float* __restrict__ R,
                                    const float* __restrict__ y,
                                    const float* __restrict__ w,
                                    float* __restrict__ Rhat, int d,
                                    int branches, int P, float eps,
                                    uint16_t* __restrict__ bf16 = nullptr,
                                    const float* __restrict__ cdir = nullptr,
                                    float cs = 0.f) {
  int group = blockIdx.x;
  if (group >= P * branches) return;
  int t = group / branches;
  int b = group - t * branches;
  int lane = threadIdx.x;
  float* Rg = R + (size_t)group * d;
  const float* yg = y + (size_t)t * d;
  const float* wg = w + (size_t)b * d;
  float* og = Rhat + (size_t)group * d;
  __shared__ float sm[1024];
  __shared__ float s_dot;
  __shared__ float inject;
  if (lane == 0)
    inject = 2.f / (1.f + expf(-w4[(size_t)t * branches + b] * 0.25f));
  __syncthreads();

  float values[3] = {0.f, 0.f, 0.f};
  float ss = 0.f;
  float partial = 0.f;
  const bool proj = cdir != nullptr;
  const int stride = (int)blockDim.x;
#pragma unroll
  for (int j = 0; j < 3; j++) {
    int c = lane + j * stride;
    if (c < d) {
      float value = Rg[c] + inject * yg[c];
      if (!proj) Rg[c] = value;
      values[j] = value;
      if (proj) partial += value * cdir[c];
      else ss += value * value;
    }
  }
  if (proj) {
    const float cd = cvec_reduce(partial, lane, sm, &s_dot) * cs;
    ss = 0.f;
#pragma unroll
    for (int j = 0; j < 3; j++) {
      const int c = lane + j * stride;
      if (c < d) {
        const float v = values[j] - cd * cdir[c];
        Rg[c] = v;
        values[j] = v;
        ss += v * v;
      }
    }
  }
  sm[lane] = ss;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (lane < off) sm[lane] += sm[lane + off];
    __syncthreads();
  }
  float inv = rsqrtf(sm[0] / d + eps);
#pragma unroll
  for (int j = 0; j < 3; j++) {
    int c = lane + j * blockDim.x;
    if (c < d) {
      float value = values[j] * inv * (1.f + wg[c]);
      og[c] = value;
      if (Bf16) bf16[(size_t)group * d + c] = f2bf(value);
    }
  }
}

// --- batched RoPE: grid.y = token row t (pos = t); rotation identical to k_rope
// --- RoPE inverse-frequency table. Native mode is still initialized on-device
// with the original pow expression; YaRN mode uploads the host-computed table.
__global__ void k_rope_tab_init(double theta, int rotary, float mscale) {
  int i = threadIdx.x;
  if (i < rotary / 2) g_rope_tab[i] = pow(theta, -2.0 * i / rotary);
  if (i == 0) g_rope_mscale = mscale;
}
#ifndef QWENOX_SPLIT_TU
static void ensure_rope_tab(double theta, int rotary) {
  static double cur_theta = -1;
  static int cur_rotary = -1;
  static double cur_factor = -1, cur_original = -1, cur_fast = -1, cur_slow = -1;
  static double cur_mscale = -1;
  const RopeConfig& rope = g_cfg.rope;
  const double mscale = rope_attention_factor(rope);
  if (cur_theta != theta || cur_rotary != rotary || cur_factor != rope.factor ||
      cur_original != rope.original_max_position_embeddings ||
      cur_fast != rope.beta_fast || cur_slow != rope.beta_slow ||
      cur_mscale != mscale) {
    if (rope.factor <= 1.0) {
      k_rope_tab_init<<<1, 64, 0, g_str>>>(theta, rotary, (float)mscale);
    } else {
      double tab[64] = {};
      for (int i = 0; i < rotary / 2; i++)
        tab[i] = rope_inv_freq(rope, theta, rotary, i);
      CK(hipMemcpyToSymbol(g_rope_tab, tab, (size_t)rotary / 2 * sizeof(double)));
      float fm = (float)mscale;
      CK(hipMemcpyToSymbol(g_rope_mscale, &fm, sizeof(fm)));
    }
    cur_theta = theta;
    cur_rotary = rotary;
    cur_factor = rope.factor;
    cur_original = rope.original_max_position_embeddings;
    cur_fast = rope.beta_fast;
    cur_slow = rope.beta_slow;
    cur_mscale = mscale;
  }
}
#endif

__global__ void k_rope_b(float* __restrict__ vec, int nheads, int dh, int rotary,
                         double theta, int base = 0) {
  int pos = blockIdx.y;      // batch-local row
  int apos = base + pos;     // absolute position (rope angle)
  int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over nheads * rotary/2
  int half = rotary / 2;
  if (idx >= nheads * half) return;
  int h = idx / half, i = idx % half;
  double ang = apos * g_rope_tab[i];
  float cs = (float)cos(ang), sn = (float)sin(ang);
  if (g_rope_mscale != 1.f) cs *= g_rope_mscale, sn *= g_rope_mscale;
  float* p = vec + ((size_t)pos * nheads + h) * dh;
  float x0 = p[i], x1 = p[i + half];
  p[i] = x0 * cs - x1 * sn;
  p[i + half] = x0 * sn + x1 * cs;
  (void)theta;
}

// Per-(token, i) rope cos/sin table: one fp64 transcendental pair per (pos, i)
// instead of one per (head, pos, i) — 24x less fp64 work on gfx1151, and the
// consumers keep full thread parallelism. Values are bit-identical to the
// inline expressions in k_rope_b / the fused QSA prep kernels (same libm,
// same argument expression).
__global__ void k_rope_cs(float2* __restrict__ tab, int base, int P,
                          const int* __restrict__ d_vb = nullptr) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= P * 32) return;
  if (d_vb) base = *d_vb;  // P3-A: device-mirrored base (graph-replayable)
  double ang = (base + (idx >> 5)) * g_rope_tab[idx & 31];
  tab[idx] = make_float2((float)cos(ang), (float)sin(ang));
}

// Batched-verify multi-segment RoPE cos/sin table (bit-exact with k_rope_cs).
__global__ void k_rope_cs_vseg(float2* __restrict__ tab, QsaVSegs sg, int R) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= R * 32) return;
  const int row = idx >> 5, f = idx & 31;
  const QsaVSeg& g = sg.s[(int)sg.rowseg[row]];
  const double ang = (g.kbase + (row - g.r0)) * g_rope_tab[f];
  tab[idx] = make_float2((float)cos(ang), (float)sin(ang));
}

// M-RoPE debug dump: the 32 cos/sin pairs k_rope would use this decode step
// (same inline fp64 expression), for rope position *d_pos + *d_rdelta.
__global__ void k_rope_dump(float2* __restrict__ out, int* __restrict__ rpos,
                            const int* __restrict__ d_pos,
                            const int* __restrict__ d_rdelta, double theta) {
  int i = threadIdx.x;
  int pos = *d_pos + (d_rdelta ? *d_rdelta : 0);
  if (i == 0) *rpos = pos;
  if (i < 32) {
    double ang = pos * g_rope_tab[i];
    float cs = (float)cos(ang), sn = (float)sin(ang);
    if (g_rope_mscale != 1.f) cs *= g_rope_mscale, sn *= g_rope_mscale;
    out[i] = make_float2(cs, sn);
  }
  (void)theta;
}

// M-RoPE slot interleave (mrope_section = [11, 11, 10], HF transformers
// get_rope_index semantics): freq index i
// takes its position from row H when i % 3 == 1 and i < 3*11 (1,4,...,31),
// from row W when i % 3 == 2 and i < 3*10 (2,5,...,29), else from row T.
#ifndef QWENOX_ENGINE_KERNELS_H
static int mrope_slot_row(int i) {
  if (i % 3 == 1 && i < 33) return 1;
  if (i % 3 == 2 && i < 30) return 2;
  return 0;
}
#endif

// --- QSA flash prefill: full causal attention over P positions, fp32.
// Tiled: block = 128 threads (4 warps) x 16 q rows x one head; positions
// stream in 8-wide chunks. q and K chunks live in LDS (pitch 260 floats:
// float4-aligned, bank-spread; an LDS b128 wavefront costs ~4 cycles
// regardless of broadcast, measured on gfx1151); V is read straight from
// the global cache (L2) with contiguous 4-row-broadcast wavefronts.
// 24.4 KiB LDS per block -> two blocks per WGP so one block's staging and
// syncthreads overlap the other's compute.
// Online softmax per 8-score chunk; a row's scores live in the 8 lanes
// (r%4)*8..+7 of its warp; e crosses to the O accumulation via shfl.
// fp32 throughout.
// SharedV specializes sparse prefill for 12 query heads per KV head: 12 Q
// rows plus 8 K/V rows use 29120 bytes LDS. The fourth warp stages data but
// skips head arithmetic. Score, softmax, and V accumulation order are unchanged.
#define QSA_TR 16   // q rows per block
#define QSA_KT 8    // positions per chunk
#define QSA_LP 260  // LDS row pitch (floats, float4-aligned, bank-spread)
#define QSA_DEC_NSPLIT 32  // decode flash-decoding splits (grid.x = splits, y = kvh)
#ifndef QWENOX_ENGINE_KERNELS_H
#define QSA_VFY_NSPLIT 16  // verify flash-decoding splits per row (grid.z = row)
#define QSA_VFY_MAXN 16    // max sparse rows for verify split-KV
#endif
template <bool Sparse = false, bool SharedV = false, typename KVT = float,
          bool Split = false, int NSplit = QSA_DEC_NSPLIT>
__global__ void k_qsa_flash(const float* __restrict__ q, const KVT* __restrict__ kc,
                            const KVT* __restrict__ vc, float* __restrict__ out, int P,
                            int dh, int hkv, int hq, const int* selected = nullptr,
                            int first = 0, const int* pos = nullptr,
                            float* pacc = nullptr, float* pml = nullptr,
                            int kbase = 0,
                            const int* __restrict__ ptab = nullptr,
                            const int* __restrict__ dvb = nullptr) {
  static_assert(!SharedV || Sparse, "shared V is a sparse-attention specialization");
  // P3-B: dvb carries the batch base on device (graph capture); sparse first
  // is recomputed as max(base, qsa_index_first()), matching the host launcher exactly.
  const int kb = dvb ? *dvb : kbase;
  const int h = blockIdx.y;
  const int kvh = Sparse ? h : h / (hq / hkv);
  const int zi = Split ? (int)blockIdx.z : 0;
  const int token = pos ? *pos
                        : (dvb && Sparse ? max(kb, qsa_index_first()) : first) +
                              (Split ? zi : (int)blockIdx.x);
  // Dense decode tokens (< qsa_index_first()) are handled here too: ntok = token+1 and
  // qsa_source_pos degrades to identity, so the split partials cover the
  // whole visible range (empty splits write m=-1e30, l=0 and merge as 0).
  const int* blocks = Sparse ? selected + (size_t)(pos ? 0
                                                       : (dvb ? token - kb
                                                              : (Split ? zi : (int)blockIdx.x))) *
                                      g_index_budget_d
                             : nullptr;
  const int ts = blockIdx.x * QSA_TR;   // first q row of this tile
  // Sparse: q/out rows are batch-local (token - kb); token stays absolute
  // for ntok/source bookkeeping. Dense: rows local, keys/mask absolute (kb).
  const int qrow = token - kb;
  // selected == nullptr (QWENOX_QSA_DENSE decode): every visible position.
  const int ntok = Sparse ? ((token < qsa_index_first() || !selected)
                                 ? token + 1
                                 : qsa_index_tokens() + (token + 1) % 4)
                          : min(kb + P, kb + ts + QSA_TR);
  constexpr int QR = SharedV ? 12 : QSA_TR;
  __shared__ float qs[QR][QSA_LP];
  __shared__ float kt[QSA_KT][QSA_LP];
  __shared__ float vt[SharedV ? QSA_KT : 1][SharedV ? QSA_LP : 1];
  const int tid = threadIdx.x;
  // stage q tile (rows >= P read as zero; those rows never write out)
  for (int i4 = tid; i4 < QR * (dh / 4); i4 += 128) {
    int rl = i4 / (dh / 4), d4 = i4 % (dh / 4);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (Sparse ? rl < hq / hkv : ts + rl < P)
      v = *(const float4*)(q + (Sparse ? (size_t)(pos ? 0 : qrow) * hq + kvh * (hq / hkv) + rl
                                      : (size_t)(ts + rl) * hq + h) * dh + d4 * 4);
    *(float4*)&qs[rl][d4 * 4] = v;
  }
  const int w = tid / warpSize, lane = tid % warpSize;
  const int rl = lane / QSA_KT;      // row within warp: rows 4w+rl
  const int pl = lane % QSA_KT;      // position within chunk (score phase)
  const int row = 4 * w + rl;
  const int rg = Sparse ? token : ts + row;
  float m_run = -1e30f, l_run = 0.f; // online softmax state for row rg
  float4 acc[8];                     // dims dg*4 + 32*f, dg = lane % 8
  for (int f = 0; f < 8; f++) acc[f] = make_float4(0.f, 0.f, 0.f, 0.f);
  const float scale = 1.f / sqrtf((float)dh);
  // K chunk staging slice: thread tid stages row tid/16, floats (tid%16)*16..
  const int spi = tid / 16, spf = (tid % 16) * 16;
  const auto kg = kv_view(kc) + (size_t)kvh * dh + spf;
  float4 st0, st1, st2, st3;
  if (!Sparse) {
    int source = min(spi, ntok - 1);
    if (Sparse) source = qsa_source_pos(source, token + 1, blocks);
    size_t off = (size_t)kv_row(ptab, source) * hkv * dh;
    st0 = kv_ld4(kg + off);
    st1 = kv_ld4(kg + off + 4);
    st2 = kv_ld4(kg + off + 8);
    st3 = kv_ld4(kg + off + 12);
    if (spi >= ntok) st0 = st1 = st2 = st3 = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  // Split (decode flash-decoding): this block covers a contiguous slice of
  // the logical position space; unnormalized partials go to pacc/pml and are
  // merged by k_qsa_flash_combine.
  int p_lo = 0, p_hi = ntok;
  if (Split) {
    int nchunks = (ntok + QSA_KT - 1) / QSA_KT;
    int cpb = (nchunks + NSplit - 1) / NSplit;
    p_lo = blockIdx.x * cpb * QSA_KT;
    p_hi = min(ntok, p_lo + cpb * QSA_KT);
  }
  for (int p0 = p_lo; p0 < p_hi; p0 += QSA_KT) {
    // make the prefetched chunk visible, then prefetch the next one
    if (Sparse) {
      // Sparse address bookkeeping plus the 16-float prefetch spills VGPRs.
      int source = kv_row(ptab, qsa_source_pos(min(p0 + spi, ntok - 1), token + 1, blocks));
      const auto src = kg + (size_t)source * hkv * dh;
      *(float4*)&kt[spi][spf] = kv_ld4(src);
      *(float4*)&kt[spi][spf + 4] = kv_ld4(src + 4);
      *(float4*)&kt[spi][spf + 8] = kv_ld4(src + 8);
      *(float4*)&kt[spi][spf + 12] = kv_ld4(src + 12);
      if (SharedV) {
        const auto vs = kv_view(vc) + ((size_t)source * hkv + kvh) * dh + spf;
        *(float4*)&vt[spi][spf] = kv_ld4(vs);
        *(float4*)&vt[spi][spf + 4] = kv_ld4(vs + 4);
        *(float4*)&vt[spi][spf + 8] = kv_ld4(vs + 8);
        *(float4*)&vt[spi][spf + 12] = kv_ld4(vs + 12);
      }
    } else {
      *(float4*)&kt[spi][spf] = st0;
      *(float4*)&kt[spi][spf + 4] = st1;
      *(float4*)&kt[spi][spf + 8] = st2;
      *(float4*)&kt[spi][spf + 12] = st3;
    }
    __syncthreads();
    if (!Sparse && p0 + QSA_KT < ntok) {
      int pos = p0 + QSA_KT + spi;
      int source = min(pos, ntok - 1);
      if (Sparse) source = qsa_source_pos(source, token + 1, blocks);
      size_t off = (size_t)kv_row(ptab, source) * hkv * dh;
      st0 = kv_ld4(kg + off);
      st1 = kv_ld4(kg + off + 4);
      st2 = kv_ld4(kg + off + 8);
      st3 = kv_ld4(kg + off + 12);
      if (pos >= ntok) st0 = st1 = st2 = st3 = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    // scores: lane (rl, pl) owns (row 4w+rl, pos p0+pl); float4 reads are
    // bank-conflict-free (4 rl / 8 pl groups tile all 32 banks). In Sparse mode,
    // warps with row >= hq/hkv never write output, so skip their dot/softmax/V loads.
    if (Sparse ? row < hq / hkv : row < QR) {
      const float4* q4 = (const float4*)&qs[4 * w + rl][0];
      const float4* k4 = (const float4*)&kt[pl][0];
      float4 s4 = make_float4(0.f, 0.f, 0.f, 0.f);  // 4 partials: break the
      for (int d4 = 0; d4 < dh / 4; d4++) {         // serial FMA chain (ILP)
        float4 qv = q4[d4];
        float4 kv = k4[d4];
        s4.x += qv.x * kv.x;
        s4.y += qv.y * kv.y;
        s4.z += qv.z * kv.z;
        s4.w += qv.w * kv.w;
      }
      float s = ((s4.x + s4.y) + (s4.z + s4.w)) * scale;
      bool masked = Sparse ? p0 + pl >= ntok : p0 + pl > kb + rg;
      if (masked) s = -1e30f;
      // chunk max/sum over the 8 lanes of this row (width-8 shfl groups)
      float cm = s;
      for (int off = QSA_KT / 2; off > 0; off >>= 1)
        cm = fmaxf(cm, __shfl_down_sync(~0ull, cm, off, QSA_KT));
      cm = __shfl_sync(~0ull, cm, 0, QSA_KT);
      float mn = fmaxf(m_run, cm);
      float c = expf(m_run - mn);    // 1.0 when both are -1e30 (masked chunk)
      float e = expf(s - mn);
      if (masked) e = 0.f;
      float cl = e;
      for (int off = QSA_KT / 2; off > 0; off >>= 1)
        cl += __shfl_down_sync(~0ull, cl, off, QSA_KT);
      cl = __shfl_sync(~0ull, cl, 0, QSA_KT);
      l_run = l_run * c + cl;
      m_run = mn;
      // O accumulation: lane (rl, dg) owns dims dg*4 + 32*f. Rescale by c once
      // per chunk, then accumulate e_p * V_p; e_p comes from lane rl*8+p.
      const int dg = lane % QSA_KT;
      for (int f = 0; f < 8; f++) {
        acc[f].x *= c;
        acc[f].y *= c;
        acc[f].z *= c;
        acc[f].w *= c;
      }
      auto accumulate_v = [&](int p) {
        float ev = __shfl_sync(~0ull, e, rl * QSA_KT + p);
        // clamp the row: masked positions multiply by ev == 0 (their cache
        // rows may be stale/NaN or, in unit tests, out of bounds)
        if (SharedV) {
          const float4* v4 = (const float4*)&vt[p][dg * 4];
          for (int f = 0; f < 8; f++) {
            float4 vv = v4[f * 8];
            acc[f].x += ev * vv.x;
            acc[f].y += ev * vv.y;
            acc[f].z += ev * vv.z;
            acc[f].w += ev * vv.w;
          }
        } else {
          int pr = min(p0 + p, ntok - 1);
          if (Sparse) pr = qsa_source_pos(pr, token + 1, blocks);
          const auto vg = kv_view(vc) + ((size_t)kv_row(ptab, pr) * hkv + kvh) * dh + dg * 4;
          for (int f = 0; f < 8; f++) {
            float4 vv = kv_ld4(vg + f * 32);
            acc[f].x += ev * vv.x;
            acc[f].y += ev * vv.y;
            acc[f].z += ev * vv.z;
            acc[f].w += ev * vv.w;
          }
        }
      };
      if (Sparse) {
#pragma unroll 1
        for (int p = 0; p < QSA_KT; p++) accumulate_v(p);
      } else {
#pragma unroll
        for (int p = 0; p < QSA_KT; p++) accumulate_v(p);
      }
    }
    __syncthreads();
  }
  if (Split) {
    // unnormalized partial: acc is relative to this slice's m_run/l_run
    if (row < hq / hkv) {
      size_t base =
          (((size_t)zi * hkv + h) * NSplit + blockIdx.x) * (hq / hkv) + row;
      float* pa = pacc + base * dh + (lane % QSA_KT) * 4;
      for (int f = 0; f < 8; f++) *(float4*)(pa + 32 * f) = acc[f];
      if (lane % QSA_KT == 0) {
        pml[base * 2] = m_run;
        pml[base * 2 + 1] = l_run;
      }
    }
    return;
  }
  if (Sparse ? row < hq / hkv : rg < P) {
    float inv = 1.f / l_run;
    float* o = out + (Sparse ? (size_t)(pos ? 0 : qrow) * hq + kvh * (hq / hkv) + row
                             : (size_t)rg * hq + h) * dh + (lane % QSA_KT) * 4;
    for (int f = 0; f < 8; f++) {
      float4 v = acc[f];
      v.x *= inv;
      v.y *= inv;
      v.z *= inv;
      v.w *= inv;
      *(float4*)(o + 32 * f) = v;
    }
  }
}

// --- k_qsa_flash_combine: merge NSplit split partials (decode / verify) -----
// Standard flash-decoding merge: out = sum_s exp(m_s - M) * acc_s / L with
// L = sum_s exp(m_s - M) * l_s. One block per (q row, kv head, batch row z).
template <int NSplit = QSA_DEC_NSPLIT>
__global__ void k_qsa_flash_combine(const float* __restrict__ pml,
                                    const float* __restrict__ pacc,
                                    float* __restrict__ out, int qpg, int dh,
                                    const int* __restrict__ d_pos,
                                    const float* __restrict__ gs = nullptr,
                                    int first = 0, int kbase = 0,
                                    const int* __restrict__ dvb = nullptr) {
  const int h = blockIdx.y, row = blockIdx.x, zi = blockIdx.z;
  const size_t pbase = ((size_t)zi * gridDim.y + h) * NSplit * qpg;
  const float* pm = pml + (pbase + row) * 2;
  float M = -1e30f, L = 0.f;
  for (int s = 0; s < NSplit; s++) {
    float m = pm[(size_t)s * qpg * 2], l = pm[(size_t)s * qpg * 2 + 1];
    float mn = fmaxf(M, m);
    L = L * expf(M - mn) + l * expf(m - mn);
    M = mn;
  }
  float inv = 1.f / L;
  const int kb = dvb ? *dvb : kbase;
  const int qrow = d_pos ? 0 : ((dvb ? max(kb, qsa_index_first()) : first) + zi - kb);
  for (int d4 = threadIdx.x; d4 < dh / 4; d4 += blockDim.x) {
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < NSplit; s++) {
      float w = expf(pm[(size_t)s * qpg * 2] - M);
      float4 a = *(const float4*)(pacc +
                                  (pbase + (size_t)s * qpg + row) * dh +
                                  d4 * 4);
      o.x += w * a.x;
      o.y += w * a.y;
      o.z += w * a.z;
      o.w += w * a.w;
    }
    o.x *= inv;
    o.y *= inv;
    o.z *= inv;
    o.w *= inv;
    const size_t off = (((size_t)qrow * gridDim.y + h) * qpg + row) * dh + d4 * 4;
    if (gs) {
      asm volatile("" : "+v"(o.x), "+v"(o.y), "+v"(o.z), "+v"(o.w));
      const float4 g4 = *(const float4*)(gs + off);
      o.x = o.x / (1.f + expf(-g4.x));
      o.y = o.y / (1.f + expf(-g4.y));
      o.z = o.z / (1.f + expf(-g4.z));
      o.w = o.w / (1.f + expf(-g4.w));
    }
    *(float4*)(out + off) = o;  // token 0
  }
}

// --- k_qsa_flash_bf16: BF16 LDS variant of k_qsa_flash<true, true> ----------
// Used only by the BF16 KV mode (!qsa_kv_fp32) sparse prefill SharedV launch;
// the FP32 sparse path above is untouched. qs/kt/vt tiles are stored bf16
// (fp32 global -> f2bf RNE on stage) for ~15KB LDS and 4 blocks/CU (vs 2 at
// 29120B); QK uses fdot2_f32_bf16 with fp32 accumulators; AV stays fp32 FMA
// on bf16->fp32 expanded V. Row pitch QSA_LPB bf16: 264 (=528B) keeps the
// fp32 pitch's 4-bank row rotation (528 mod 128 = 16), so the 8-row kt access
// pattern stays conflict-free. Measured (tools/qsa_bench.cu): 32K sparse
// kernel 1179->459ms, max abs diff 2.8e-3 vs the fp32 staged kernel.
// Override with -DQSA_LPB=... for pitch experiments.
#ifndef QSA_LPB
#define QSA_LPB 264
#endif

__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  return (uint32_t)f2bf(a) | ((uint32_t)f2bf(b) << 16);
}

// stage 16 K/V elements from global into a bf16 LDS row slice. FP32 global
// is converted with f2bf RNE; BF16 global (the production layout) is a
// straight copy with no conversion work.
template <typename KVT>
__device__ __forceinline__ void stage16_bf16(uint16_t* dst, const KVT* src) {
  if constexpr (sizeof(KVT) == 4) {
    float4 a = *(const float4*)src, b = *(const float4*)(src + 4);
    float4 c = *(const float4*)(src + 8), d = *(const float4*)(src + 12);
    *(uint4*)dst = {pack_bf2(a.x, a.y), pack_bf2(a.z, a.w),
                    pack_bf2(b.x, b.y), pack_bf2(b.z, b.w)};
    *(uint4*)(dst + 8) = {pack_bf2(c.x, c.y), pack_bf2(c.z, c.w),
                          pack_bf2(d.x, d.y), pack_bf2(d.z, d.w)};
  } else {
    const uint4* s = (const uint4*)src;  // 16 bf16 = 32B
    *(uint4*)dst = s[0];
    *(uint4*)(dst + 8) = s[1];
  }
}

template <typename KVT = float>
__global__ void k_qsa_flash_bf16(const float* __restrict__ q,
                                 const KVT* __restrict__ kc,
                                 const KVT* __restrict__ vc,
                                 float* __restrict__ out, int P, int dh, int hkv,
                                 int hq, const int* __restrict__ selected,
                                 int first, int kbase = 0,
                                 const int* __restrict__ dvb = nullptr) {
  // P3-B: dvb carries the batch base on device (graph capture).
  const int kb = dvb ? *dvb : kbase;
  const int kvh = blockIdx.y;
  const int token = (dvb ? max(kb, qsa_index_first()) : first) + (int)blockIdx.x;
  const int qrow = token - kb;  // batch-local q/out row; token stays absolute
  const int* blocks = selected + (size_t)(dvb ? token - kb : (int)blockIdx.x) * g_index_budget_d;
  const int ntok = token < qsa_index_first() ? token + 1 : qsa_index_tokens() + (token + 1) % 4;
  constexpr int QR = 12;
  __shared__ __align__(16) uint16_t qs[QR][QSA_LPB];
  __shared__ __align__(16) uint16_t kt[QSA_KT][QSA_LPB];
  __shared__ __align__(16) uint16_t vt[QSA_KT][QSA_LPB];
  const int tid = threadIdx.x;
  // stage q tile (12 rows; fp32 global -> bf16 LDS)
  for (int i4 = tid; i4 < QR * (dh / 4); i4 += 128) {
    int r = i4 / (dh / 4), d4 = i4 % (dh / 4);
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r < hq / hkv)
      v = *(const float4*)(q + ((size_t)qrow * hq + kvh * (hq / hkv) + r) * dh + d4 * 4);
    uint2 pk = {pack_bf2(v.x, v.y), pack_bf2(v.z, v.w)};
    *(uint2*)&qs[r][d4 * 4] = pk;
  }
  const int w = tid / warpSize, lane = tid % warpSize;
  const int rl = lane / QSA_KT;      // row within warp: rows 4w+rl
  const int pl = lane % QSA_KT;      // position within chunk (score phase)
  const int row = 4 * w + rl;
  float m_run = -1e30f, l_run = 0.f; // online softmax state
  float4 acc[8];                     // dims dg*4 + 32*f, dg = lane % 8
  for (int f = 0; f < 8; f++) acc[f] = make_float4(0.f, 0.f, 0.f, 0.f);
  const float scale = 1.f / sqrtf((float)dh);
  // K/V chunk staging slice: thread tid stages row tid/16, elems (tid%16)*16..
  const int spi = tid / 16, spf = (tid % 16) * 16;
  const auto kg = kv_view(kc) + (size_t)kvh * dh + spf;
  for (int p0 = 0; p0 < ntok; p0 += QSA_KT) {
    // stage K and V chunks into the bf16 LDS tiles
    int source = qsa_source_pos(min(p0 + spi, ntok - 1), token + 1, blocks);
    stage16_bf16(&kt[spi][spf], kg + (size_t)source * hkv * dh);
    stage16_bf16(&vt[spi][spf], vc + ((size_t)source * hkv + kvh) * dh + spf);
    __syncthreads();
    if (row < QR) {
      // scores: lane (rl, pl) owns (row 4w+rl, pos p0+pl); uint4 (8 bf16)
      // reads keep the fp32 float4 pattern's conflict-free bank layout
      const uint4* q8 = (const uint4*)&qs[row][0];
      const uint4* k8 = (const uint4*)&kt[pl][0];
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;  // 4 partials (ILP)
      for (int d8 = 0; d8 < dh / 8; d8++) {
        uint4 qv = q8[d8];
        uint4 kv = k8[d8];
        const __hip_bfloat162* qp = (const __hip_bfloat162*)&qv;
        const __hip_bfloat162* kp = (const __hip_bfloat162*)&kv;
        s0 = __builtin_amdgcn_fdot2_f32_bf16(qp[0], kp[0], s0, false);
        s1 = __builtin_amdgcn_fdot2_f32_bf16(qp[1], kp[1], s1, false);
        s2 = __builtin_amdgcn_fdot2_f32_bf16(qp[2], kp[2], s2, false);
        s3 = __builtin_amdgcn_fdot2_f32_bf16(qp[3], kp[3], s3, false);
      }
      float s = ((s0 + s1) + (s2 + s3)) * scale;
      bool masked = p0 + pl >= ntok;
      if (masked) s = -1e30f;
      // chunk max/sum over the 8 lanes of this row (width-8 shfl groups)
      float cm = s;
      for (int off = QSA_KT / 2; off > 0; off >>= 1)
        cm = fmaxf(cm, __shfl_down_sync(~0ull, cm, off, QSA_KT));
      cm = __shfl_sync(~0ull, cm, 0, QSA_KT);
      float mn = fmaxf(m_run, cm);
      float c2 = expf(m_run - mn);   // 1.0 when both are -1e30 (masked chunk)
      float e = expf(s - mn);
      if (masked) e = 0.f;
      float cl = e;
      for (int off = QSA_KT / 2; off > 0; off >>= 1)
        cl += __shfl_down_sync(~0ull, cl, off, QSA_KT);
      cl = __shfl_sync(~0ull, cl, 0, QSA_KT);
      l_run = l_run * c2 + cl;
      m_run = mn;
      // O accumulation: lane (rl, dg) owns dims dg*4 + 32*f, fp32 FMA on
      // bf16->fp32 expanded V (ev == 0 kills stale masked rows, as before)
      const int dg = lane % QSA_KT;
      for (int f = 0; f < 8; f++) {
        acc[f].x *= c2;
        acc[f].y *= c2;
        acc[f].z *= c2;
        acc[f].w *= c2;
      }
      auto accumulate_v = [&](int p) {
        float ev = __shfl_sync(~0ull, e, rl * QSA_KT + p);
        const uint16_t* vrow = &vt[p][dg * 4];
        for (int f = 0; f < 8; f++) {
          float4 vv = kv_ld4(vrow + f * 32);
          acc[f].x += ev * vv.x;
          acc[f].y += ev * vv.y;
          acc[f].z += ev * vv.z;
          acc[f].w += ev * vv.w;
        }
      };
#pragma unroll 1
      for (int p = 0; p < QSA_KT; p++) accumulate_v(p);
    }
    __syncthreads();
  }
  if (row < hq / hkv) {
    float inv = 1.f / l_run;
    float* o = out + ((size_t)qrow * hq + kvh * (hq / hkv) + row) * dh +
               (lane % QSA_KT) * 4;
    for (int f = 0; f < 8; f++) {
      float4 v = acc[f];
      v.x *= inv;
      v.y *= inv;
      v.z *= inv;
      v.w *= inv;
      *(float4*)(o + 32 * f) = v;
    }
  }
}

// --- k_qsa_wmma: WMMA bf16 sparse flash attention (256 thr = 8 warps) ---------
// Default path (16-bit KV modes): replaces k_qsa_flash_bf16 for the sparse
// tail. One block per (token, kvh); keys stream in 128-key block
// iterations and warp w scores its own 16-key stripe (S = Q·Kᵀ WMMA, dual
// accumulators for ILP). Softmax uses a BLOCK-wide online maximum (two-stage
// LDS reduction), so every warp owns a fixed 32-dim slice of O and the
// accumulators never need a cross-warp merge; l is reduced once at the end.
// P is quantized bf16 (RNE) into a double-buffered LDS tile and read back as
// the PV A fragment — the WMMA C layout cannot feed back as A, and an LDS
// round-trip is the standard fix. V B fragments come from either the
// transposed cache (TransposedV, vct) or a row-major gather + in-register
// 16x16 transpose (tr16x16_bf16, no LDS).
// gfx1151 WMMA fragment layout (measured with local probe kernels on this
// GPU — hardware behavior, not implementation choice):
//   A(r,k): r<8 -> lane 2r elem k; r>=8 -> lane 17+2(r-8) elem k (rest ignored)
//   B(k,c): lane c elem k AND lane 16+c elem k (duplicate)
//   C(r,c): lane c + 16*(r>=8), elem r%8
// Numerics: bf16 P + WMMA accumulation (not bitwise fp32); measured maxabs
// 1.6e-4 vs the bf16-P fp32 reference path.
using qw_shortx16 = __attribute__((ext_vector_type(16))) short;
using qw_floatx8 = __attribute__((ext_vector_type(8))) float;
using qw_halfx16 = __attribute__((ext_vector_type(16))) _Float16;
template <class KVT>
__device__ __forceinline__ uint16_t qw_f2bits(float x) { return f2bf(x); }
template <>
__device__ __forceinline__ uint16_t qw_f2bits<__half>(float x) {
  return __half_as_ushort(__float2half_rn(x));
}
template <class KVT>
__device__ __forceinline__ uint32_t qw_pack2(float a, float b) {
  return (uint32_t)qw_f2bits<KVT>(a) | ((uint32_t)qw_f2bits<KVT>(b) << 16);
}
template <class KVT>
__device__ __forceinline__ qw_floatx8 qw_mma(qw_shortx16 a, qw_shortx16 b,
                                            qw_floatx8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
template <>
__device__ __forceinline__ qw_floatx8 qw_mma<__half>(qw_shortx16 a, qw_shortx16 b,
                                                   qw_floatx8 c) {
  qw_halfx16 ah, bh;
  memcpy(&ah, &a, sizeof ah);
  memcpy(&bh, &b, sizeof bh);
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah, bh, c);
}
__device__ __forceinline__ qw_shortx16 qw_ld16(const uint16_t* p) {
  short tmp[16];
  *(uint4*)&tmp[0] = *(const uint4*)p;
  *(uint4*)&tmp[8] = *(const uint4*)(p + 8);
  qw_shortx16 v;
  memcpy(&v, tmp, 32);
  return v;
}
__device__ __forceinline__ qw_shortx16 qw_ld16(const __half* p) {
  return qw_ld16(reinterpret_cast<const uint16_t*>(p));
}
__device__ __forceinline__ qw_shortx16 qw_ld16(KvQ8View p) {
  qw_shortx16 v;
  const KvQ8Block& b = p.blocks[p.offset / 32];
  const int off = p.offset % 32;
  const float s = __half2float(b.scale);
#pragma unroll
  for (int j = 0; j < 16; j++) v[j] = (short)f2bf((float)b.q[off + j] * s);
  return v;
}
__device__ __forceinline__ qw_shortx16 qw_ld16(KvNvfp4View p) {
  qw_shortx16 v;
  // All callers pass 16-aligned offsets, so 16 elements == 1 complete KvNvfp4Block.
  const KvNvfp4Block& b = p.blocks[p.offset >> 4];
  const float sh = 0.5f * __half2float(b.scale);
  uint16_t w[4];
  memcpy(w, b.q, 8);
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const uint16_t pk = w[k];
    v[4 * k + 0] = (short)f2bf(e2m1_decode((uint8_t)(pk & 0xFu), sh));
    v[4 * k + 1] = (short)f2bf(e2m1_decode((uint8_t)((pk >> 4) & 0xFu), sh));
    v[4 * k + 2] = (short)f2bf(e2m1_decode((uint8_t)((pk >> 8) & 0xFu), sh));
    v[4 * k + 3] = (short)f2bf(e2m1_decode((uint8_t)((pk >> 12) & 0xFu), sh));
  }
  return v;
}
__device__ __forceinline__ qw_shortx16 qw_zero16() {
  short tmp[16] = {};
  qw_shortx16 v;
  memcpy(&v, tmp, 32);
  return v;
}
// In-register 16x16 bf16 transpose within each 16-lane half (gfx1151,
// wave32). Input: lane l (of the half) holds u32 a[8], a[i] =
// pack(M[l][2i], M[l][2i+1]) — one matrix row, 32B. Output: lane c holds
// u32 a[j] = pack(M[2j][c], M[2j+1][c]) — one matrix column, i.e. a WMMA
// B fragment tile. 20 shfls, no LDS.
// Derivation (CPU-sim verified in tools/qsa_wmma_rm.cu): lane l = 2q+g.
// Even lanes hold rows of the 8x8 u32 matrix E[s][i], odd lanes O[s][i].
// Stage A: 8x8 u32 transpose per sub-group (masks 2,4,8); butterfly swaps
// slot j on lane q with slot j^p on lane q^p, so the sent value is a[j^p]
// and each step snapshots into t[] (partner may overwrite a slot before
// our loop iteration reads it). Stage B (mask 1): adjacent lanes (2i,
// 2i+1) swap u32s and pick halves by g. Every lane executes every shfl
// (convergence), selecting afterwards.
__device__ __forceinline__ void tr16x16_bf16(unsigned a[8]) {
  const unsigned l = threadIdx.x & 15;
  const unsigned q = l >> 1;
#pragma unroll
  for (int m = 2; m <= 8; m <<= 1) {
    const unsigned p = m >> 1;
    unsigned t[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) t[j] = a[j];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const unsigned peer = __shfl_xor_sync(~0ull, t[j ^ p], m);
      if (((unsigned)j & p) != (q & p)) a[j] = peer;
    }
  }
  const unsigned g = l & 1;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const unsigned peer = __shfl_xor_sync(~0ull, a[j], 1);
    a[j] = g ? ((peer >> 16) | (a[j] & 0xFFFF0000u))
             : ((a[j] & 0xFFFFu) | (peer << 16));
  }
}
#define QW_DH 256
#define QW_QR 12
#define QW_KTILE 16
#define QW_KITER 128
#define QW_NITER ((INDEX_BUDGET * 4 + 3 + QW_KITER - 1) / QW_KITER)
#define QW_NKSTEP (QW_KITER / QW_KTILE)
// Paged (A1c): KV rows / vct blocks go through the page table ptab
// (kv_row / ik_blk). Compile-time switch so the unpaged production
// instantiations keep their exact codegen (this kernel is VGPR-sensitive).
// Dense (F1, §11.1): the dense prefix [0, qsa_index_first()) reuses this kernel instead of
// the fp32 scalar k_qsa_flash<false>. Keys are logically contiguous:
// ntok = token + 1, src = gkey / vs = vk (identity, no blocks[]/tail0), and the
// iteration count is the runtime ceil(ntok / QW_KITER) (<= QW_NITER here). Q/KV
// layouts, softmax and the output write are identical to the sparse tail; the
// launcher uses grid = (dense_P, 2), first = kbase = base, selected = nullptr.
// Body of k_qsa_wmma for grid cell (bx, kvh); k_qsa_wmma_vseg (batched
// multi-segment verify) runs the same body per segment row window.
template <bool TransposedV, bool Paged, bool Dense, class KVT>
__device__ __forceinline__ void qsa_wmma_body(
    const int bx, const int kvh_, const float* __restrict__ q,
    const KVT* __restrict__ kc, const KVT* __restrict__ vc,
    const uint16_t* __restrict__ vct, float* __restrict__ out, int P, int dh,
    int hkv, int hq, const int* __restrict__ selected, int first, int kbase,
    const int* __restrict__ ptab, const int* __restrict__ dvb, int dvb_edge,
    int split_idx = 0, int nsplit = 1, float* __restrict__ pacc = nullptr,
    float* __restrict__ pml = nullptr,
    const uint16_t* __restrict__ qg_bf16 = nullptr,
    uint16_t* __restrict__ out_bf16 = nullptr) {
  (void)ptab;
  // P3-B: dvb carries the batch base on device (graph capture). dvb_edge:
  // 0 = full sparse range [max(kb,qsa_index_first()), kb+P) (grid == P), 1 = union right
  // ragged edge [(kb+P)&~3, kb+P), 2 = union left ragged edge [max(kb,qsa_index_first()),
  // (max(kb,qsa_index_first())+3)&~3). Grids are baked worst-case; out-of-range blocks
  // exit. Dense: first = kbase = kb, exactly as the scalar launcher passes.
  const int kb = dvb ? *dvb : kbase;
  int first_ = first;
  if (dvb) {
    if (Dense) first_ = kb;
    else if (dvb_edge == 1) first_ = (kb + P) & ~3;
    else first_ = max(kb, qsa_index_first());
  }
  const int token = first_ + bx, kvh = kvh_;
  if (dvb && !Dense) {
    const int ga_ = (max(kb, qsa_index_first()) + 3) & ~3;
    if (dvb_edge == 1) {
      // right edge [ge, kb+P): only exists when ge >= ga (as the host check)
      if (token >= kb + P || ((kb + P) & ~3) < ga_) return;
    } else if (dvb_edge == 2) {
      if (token >= ga_ || token >= kb + P) return;  // left edge [fa, min(ga, kb+P))
    }
  }
  const int qrow = token - kb;  // batch-local q/out row; token stays absolute
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  __shared__ uint16_t Qs[16][QW_DH + 8];   // 8704B
  __shared__ uint16_t Pbuf[2][16][136];    // [phase][qrow][key], double-buffered
  __shared__ float Mx[8][16];
  __shared__ float Lf[8][16];
  // Neither V path uses an LDS tile: TransposedV gathers from the
  // transposed cache, the row-major path transposes in registers.
  // stage q tile (fp32 global -> bf16 RNE LDS; rows >= 12 stay zero)
  {
    const float* qb = q + ((size_t)qrow * hq + kvh * (hq / hkv)) * dh;
    for (int i = threadIdx.x; i < 16 * (QW_DH / 8); i += 256) {
      int r = i / (QW_DH / 8), c8 = i % (QW_DH / 8);
      uint4 v = {0, 0, 0, 0};
      if (r < hq / hkv) {
        const float4* q4 = (const float4*)(qb + r * dh + c8 * 8);
        float4 a = q4[0], b = q4[1];
        v.x = qw_pack2<KVT>(a.x, a.y); v.y = qw_pack2<KVT>(a.z, a.w);
        v.z = qw_pack2<KVT>(b.x, b.y); v.w = qw_pack2<KVT>(b.z, b.w);
      }
      *(uint4*)&Qs[r][c8 * 8] = v;
    }
  }
  __syncthreads();
  const int* blocks = Dense ? nullptr : selected + (size_t)(dvb ? token - kb : bx) * g_index_budget_d;
  const int ntok = Dense ? token + 1 : qsa_index_tokens() + (token + 1) % 4;
  const long tail0 = Dense ? 0 : ((token + 1) / 4) * 4L;  // dense tail (visible = token+1)
  const int qw_niter = Dense ? (ntok + QW_KITER - 1) / QW_KITER
                             : (qsa_index_first() + QW_KITER - 1) / QW_KITER;
  const int ipb = nsplit > 1 ? (qw_niter + nsplit - 1) / nsplit : qw_niter;
  const int it_lo = nsplit > 1 ? split_idx * ipb : 0;
  const int it_hi = nsplit > 1 ? min(qw_niter, it_lo + ipb) : qw_niter;
  float m_run[8], l_run[8];   // per-elem qrow state (row = lane<16 ? e : 8+e)
#pragma unroll
  for (int e = 0; e < 8; ++e) { m_run[e] = -1e30f; l_run[e] = 0.f; }
  float acc[2][8];            // 2 d-tiles; elem e -> qrow (lane<16 ? e : 8+e),
                              // lane c16 -> dim w*32 + dt*16 + c16
#pragma unroll
  for (int dt = 0; dt < 2; ++dt)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[dt][e] = 0.f;
  const float scale = 1.f / sqrtf((float)dh);
  int qrowA = -1;             // A=Q role lane -> qrow
  if (lane < 16 && !(lane & 1)) qrowA = lane / 2;
  else if (lane >= 17 && (lane & 1)) qrowA = 8 + (lane - 17) / 2;
  const int keylane = lane & 15;
#pragma unroll 1
  for (int it = it_lo; it < it_hi; ++it) {
    const int kbase = it * QW_KITER + w * QW_KTILE;
    // ---------------- QK: S = Q·Kᵀ ----------------
    qw_floatx8 s0 = {0, 0, 0, 0, 0, 0, 0, 0}, s1 = s0;
    int gkey = kbase + keylane;
    long src = 0;
    if (gkey < ntok) {
      if constexpr (Dense) src = gkey;
      else src = gkey < qsa_index_tokens() ? 4L * blocks[gkey / 4] + gkey % 4
                                     : tail0 + gkey - qsa_index_tokens();
    }
    if constexpr (Paged) src = kv_row(ptab, (int)src);
    const auto kp = kv_view(kc) + ((size_t)src * hkv + kvh) * dh;
#pragma unroll
    for (int k4 = 0; k4 < 4; ++k4) {
      qw_shortx16 a[4], b[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        a[j] = qrowA >= 0 ? qw_ld16(&Qs[qrowA][(k4 * 4 + j) * 16]) : qw_zero16();
        b[j] = qw_ld16(kp + (k4 * 4 + j) * 16);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        if ((k4 * 4 + j) & 1)
          s1 = qw_mma<KVT>(a[j], b[j], s1);
        else
          s0 = qw_mma<KVT>(a[j], b[j], s0);
      }
    }
    qw_floatx8 s;
#pragma unroll
    for (int e = 0; e < 8; ++e) s[e] = (s0[e] + s1[e]) * scale;
    if (gkey >= ntok)
#pragma unroll
      for (int e = 0; e < 8; ++e) s[e] = -1e30f;
    // warp-level row max via butterflies (halves stay separate: xor < 16)
    float pm[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float m = s[e];
      m = fmaxf(m, __shfl_xor_sync(~0ull, m, 1));
      m = fmaxf(m, __shfl_xor_sync(~0ull, m, 2));
      m = fmaxf(m, __shfl_xor_sync(~0ull, m, 4));
      m = fmaxf(m, __shfl_xor_sync(~0ull, m, 8));
      pm[e] = m;
    }
    // row j (j<8): lane j elem j; row 8+j: lane 16+j elem j
    if (lane < 8) Mx[w][lane] = pm[lane];
    else if (lane >= 16 && lane < 24) Mx[w][8 + lane - 16] = pm[lane - 16];
    __syncthreads();
    // single-barrier block max: lane l<16 reduces row l, broadcast via shfl
    float mrow = -1e30f;
    if (lane < 16) {
      float m = Mx[0][lane];
#pragma unroll
      for (int ww = 1; ww < 8; ++ww) m = fmaxf(m, Mx[ww][lane]);
      mrow = m;
    }
    // per-elem: p = exp(s - mn), l partial, cf rescale
    uint16_t pb[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      int r = (lane < 16) ? e : 8 + e;
      float mn = fmaxf(m_run[e], __shfl_sync(~0ull, mrow, r));
      float p = (s[e] <= -1e29f) ? 0.f : __expf(s[e] - mn);
      pb[e] = qw_f2bits<KVT>(p);
      float cf = __expf(m_run[e] - mn);
      float ls = p;
      ls += __shfl_xor_sync(~0ull, ls, 1);
      ls += __shfl_xor_sync(~0ull, ls, 2);
      ls += __shfl_xor_sync(~0ull, ls, 4);
      ls += __shfl_xor_sync(~0ull, ls, 8);
      l_run[e] = l_run[e] * cf + ls;
      m_run[e] = mn;
      acc[0][e] *= cf;
      acc[1][e] *= cf;
    }
    // ---------------- P to LDS transposed ----------------
    {
      int wkey = w * QW_KTILE + keylane;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        int r = (lane < 16) ? e : 8 + e;
        Pbuf[it & 1][r][wkey] = pb[e];
      }
    }
    __syncthreads();
    // ---------------- PV: warp w owns dims [w*32, +32) ----------------
    int pr = (lane < 16) ? lane / 2 : 8 + (lane - 17) / 2;
    bool pact = (lane < 16 && !(lane & 1)) || (lane >= 17 && (lane & 1));
#pragma unroll 1
    for (int ks = 0; ks < QW_NKSTEP; ++ks) {
      qw_shortx16 ap = pact ? qw_ld16(&Pbuf[it & 1][pr][ks * 16]) : qw_zero16();
      // B = V frag: lane c elem k = V[key k][dim dt*16 + c16]. The
      // transposed cache path loads four slots per block in one 64-bit read
      // (base pointers per 4-key block, all 8 loads issued before the 2
      // wmmas to hide gather latency); the row-major path gathers one
      // 16-key x 16-dim tile per half-warp (same wide global pattern as
      // the old LDS path) and transposes it in registers (tr16x16_bf16),
      // then swaps tiles between halves — no LDS, no vct.
      if constexpr (TransposedV) {
        const uint16_t* vb[4];
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
          int vk = it * QW_KITER + ks * QW_KTILE + blk * 4;
          long vs = 0;
          if (vk < ntok) {
            if constexpr (Dense) vs = vk;
            else vs = vk < qsa_index_tokens() ? 4L * blocks[vk / 4] + vk % 4
                                        : tail0 + vk - qsa_index_tokens();
          }
          // vs is 4-aligned here (blk*4 steps, 4-aligned tail0)
          if constexpr (Paged) vs = (long)ik_blk(ptab, (int)(vs / 4)) * 4;
          vb[blk] = vct + ((((size_t)vs / 4) * hkv + kvh) * dh + w * 32) * 4;
        }
        unsigned long long pk[2][4];
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
          int dim = dt * 16 + (lane & 15);
#pragma unroll
          for (int blk = 0; blk < 4; ++blk)
            pk[dt][blk] = *(const unsigned long long*)(vb[blk] + dim * 4);
        }
        // Zero slots past ntok in registers (D2-S1b). On gfx1151 the WMMA
        // result is NOT independent of B-operand bits multiplied by an
        // exact-zero A element (see k_f32_to_bf16_v4_bt), and those vct
        // bytes are not batch-composition invariant: a verify batch of P+1
        // writes a real V where a batch of P wrote 0 (trailing partial
        // block), which then leaked into the shared rows' output LSBs.
        // ntok is a function of the token only, so masking by it makes
        // every token's output independent of P. Whole groups past ntok
        // (vs == 0 -> block 0) are zeroed by the same rule.
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
          const int vk0 = it * QW_KITER + ks * QW_KTILE + blk * 4;
          if (vk0 + 4 > ntok)
#pragma unroll
            for (int slot = 0; slot < 4; ++slot)
              if (vk0 + slot >= ntok) {
                pk[0][blk] &= ~(0xFFFFull << (slot * 16));
                pk[1][blk] &= ~(0xFFFFull << (slot * 16));
              }
        }
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
          short btmp[16];
#pragma unroll
          for (int blk = 0; blk < 4; ++blk)
#pragma unroll
            for (int slot = 0; slot < 4; ++slot)
              btmp[blk * 4 + slot] = (short)(pk[dt][blk] >> (slot * 16));
          qw_shortx16 bv;
          memcpy(&bv, btmp, 32);
          qw_floatx8 o;
#pragma unroll
          for (int e = 0; e < 8; ++e) o[e] = acc[dt][e];
          o = qw_mma<KVT>(ap, bv, o);
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[dt][e] = o[e];
        }
      } else {
        // lane&15 = key, lane>>4 = d-tile: 2 x uint4 = 16 dims per lane.
        int vk = it * QW_KITER + ks * QW_KTILE + (lane & 15);
        long vs = 0;
        if (vk < ntok) {
          if constexpr (Dense) vs = vk;
          else vs = vk < qsa_index_tokens() ? 4L * blocks[vk / 4] + vk % 4
                                      : tail0 + vk - qsa_index_tokens();
        }
        if constexpr (Paged) vs = kv_row(ptab, (int)vs);
        const auto vp =
            kv_view(vc) + ((size_t)vs * hkv + kvh) * dh + w * 32 + (lane >> 4) * 16;
        unsigned va[8];
        auto frag = qw_ld16(vp);
        // Rejected/future rows must have no arithmetic effect on this row.
        if constexpr (sizeof(KVT) == sizeof(KvQ8Block) ||
                      sizeof(KVT) == sizeof(KvNvfp4Block) ||
                      std::is_same<KVT, __half>::value) {
          if (vk >= ntok) frag = qw_zero16();
        }
        memcpy(va, &frag, sizeof va);
        tr16x16_bf16(va);  // half (lane>>4) now holds B cols of d-tile (lane>>4)
        unsigned vo[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) vo[j] = __shfl_xor_sync(~0ull, va[j], 16);
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
          unsigned bs[8];
#pragma unroll
          for (int j = 0; j < 8; ++j)
            bs[j] = ((unsigned)(lane >> 4) == (unsigned)dt) ? va[j] : vo[j];
          qw_shortx16 bv;
          memcpy(&bv, bs, 32);
          qw_floatx8 o;
#pragma unroll
          for (int e = 0; e < 8; ++e) o[e] = acc[dt][e];
          o = qw_mma<KVT>(ap, bv, o);
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[dt][e] = o[e];
        }
      }
    }
    // no reuse barrier: double-buffered Pbuf + next iter's max sync is enough
  }
  // ---------------- final: block-wide l sum + write ----------------
  if (lane < 8) Lf[w][lane] = l_run[lane];
  else if (lane >= 16 && lane < 24) Lf[w][8 + lane - 16] = l_run[lane - 16];
  __syncthreads();
  float lsum[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    int r = (lane < 16) ? e : 8 + e;
    float t = 0;
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) t += Lf[ww][r];
    lsum[e] = t;
  }
  int c16 = lane & 15;
  if (nsplit > 1) {
    const size_t pbase = ((size_t)bx * hkv + kvh) * nsplit + split_idx;
#pragma unroll
    for (int dt = 0; dt < 2; ++dt)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        int r = (lane < 16) ? e : 8 + e;
        if (r < hq / hkv)
          pacc[(pbase * (hq / hkv) + r) * dh + w * 32 + dt * 16 + c16] = acc[dt][e];
      }
    if (w == 0 && c16 == 0) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        int r = (lane < 16) ? e : 8 + e;
        if (r < hq / hkv) {
          const size_t idx = pbase * (hq / hkv) + r;
          pml[idx * 2] = m_run[e];
          pml[idx * 2 + 1] = lsum[e];
        }
      }
    }
    return;
  }
  const int hqk = hq / hkv;
  if (out_bf16) {
    const uint16_t* qb_g =
        qg_bf16 + (size_t)qrow * (2 * hq * dh) + (size_t)kvh * hqk * 512 + 256;
    uint16_t* ob16 = out_bf16 + ((size_t)qrow * hq + kvh * hqk) * dh;
#pragma unroll
    for (int dt = 0; dt < 2; ++dt)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        int r = (lane < 16) ? e : 8 + e;
        if (r < hqk) {
          const int d = w * 32 + dt * 16 + c16;
          const float v = acc[dt][e] * (1.f / lsum[e]);
          const float g = __uint_as_float((uint32_t)qb_g[(size_t)r * 512 + d] << 16);
          ob16[(size_t)r * dh + d] = f2bf(v / (1.f + expf(-g)));
        }
      }
    return;
  }
  float* ob = out + ((size_t)qrow * hq + kvh * hqk) * dh;
#pragma unroll
  for (int dt = 0; dt < 2; ++dt)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      int r = (lane < 16) ? e : 8 + e;
      if (r < hqk) ob[(size_t)r * dh + w * 32 + dt * 16 + c16] = acc[dt][e] * (1.f / lsum[e]);
    }
}
template <bool TransposedV = false, bool Paged = false, bool Dense = false,
          class KVT = uint16_t>
__global__ void __launch_bounds__(256)
    k_qsa_wmma(const float* __restrict__ q, const KVT* __restrict__ kc,
               const KVT* __restrict__ vc, const uint16_t* __restrict__ vct,
               float* __restrict__ out, int P,
               int dh, int hkv, int hq, const int* __restrict__ selected,
               int first, int kbase = 0, const int* __restrict__ ptab = nullptr,
               const int* __restrict__ dvb = nullptr, int dvb_edge = 0,
               const uint16_t* __restrict__ qg_bf16 = nullptr,
               uint16_t* __restrict__ out_bf16 = nullptr) {
  qsa_wmma_body<TransposedV, Paged, Dense>(
      (int)blockIdx.x, (int)blockIdx.y, q, kc, vc, vct, out, P, dh, hkv, hq,
      selected, first, kbase, ptab, dvb, dvb_edge, 0, 1, nullptr, nullptr,
      qg_bf16, out_bf16);
}
#define QSA_WMMA_NSPLIT 8
template <bool TransposedV = false, bool Paged = false, bool Dense = false,
          class KVT = uint16_t>
__global__ void __launch_bounds__(256)
    k_qsa_wmma_split(const float* __restrict__ q, const KVT* __restrict__ kc,
                     const KVT* __restrict__ vc, const uint16_t* __restrict__ vct,
                     float* __restrict__ pacc, float* __restrict__ pml, int P,
                     int dh, int hkv, int hq, const int* __restrict__ selected,
                     int first, int kbase = 0, const int* __restrict__ ptab = nullptr,
                     const int* __restrict__ dvb = nullptr) {
  qsa_wmma_body<TransposedV, Paged, Dense>(
      (int)blockIdx.z, (int)blockIdx.y, q, kc, vc, vct, nullptr, P, dh, hkv, hq,
      selected, first, kbase, ptab, dvb, 0, (int)blockIdx.x, QSA_WMMA_NSPLIT,
      pacc, pml);
}
// Batched multi-segment verify: the dense (or sparse) attention rows of every
// segment in ONE launch. Launch row i belongs to segment rowseg[i] and is
// that segment's grid cell rowbx[i]; the segment's q/out/selected bases and
// (first, kbase, P, ptab) are exactly what its per-segment k_qsa_wmma launch
// receives, and the body is shared, so each output row is bit-identical.
#ifndef QWENOX_ENGINE_KERNELS_H
struct QsaVSeg {
  const int* ptab;
  const int* sel;   // selected rows for this launch's first row (sparse)
  int first, kbase, P, r0;
};
struct QsaVSegs {
  QsaVSeg s[8];
  signed char rowseg[64];
  signed char rowbx[64];
};
#endif  // QWENOX_ENGINE_KERNELS_H
template <bool TransposedV, bool Paged, bool Dense, class KVT = uint16_t>
__global__ void __launch_bounds__(256)
    k_qsa_wmma_vseg(const float* __restrict__ q, const KVT* __restrict__ kc,
                    const KVT* __restrict__ vc, const uint16_t* __restrict__ vct,
                    float* __restrict__ out, int dh, int hkv, int hq, QsaVSegs sg) {
  const QsaVSeg& g = sg.s[sg.rowseg[blockIdx.x]];
  const size_t ro = (size_t)g.r0 * hq * dh;
  qsa_wmma_body<TransposedV, Paged, Dense>(
      (int)sg.rowbx[blockIdx.x], (int)blockIdx.y, q + ro, kc, vc, vct, out + ro,
      g.P, dh, hkv, hq, g.sel, g.first, g.kbase, g.ptab, nullptr, 0);
}

// --- k_qsa_wmma6: dim-split WMMA sparse flash attention (128 thr = 4 warps) --
// Opt-in (QWENOX_QSA_WMMA6=1, on top of the transposed-V BF16 path). Same data
// layout and masking as k_qsa_wmma, but warp w owns dims [w*64, +64) for BOTH
// QK and PV (no key/dim role switch): Q lives in registers as four resident
// bf16 A fragments (fp32 global -> RNE on load, rows >= 12 zero). Per 16-key
// group the four warps' QK partial S fragments are summed through a
// double-buffered LDS area in fixed w0->w3 order; every warp then runs the
// full online softmax redundantly (warp-local butterflies only — the warp
// already sees all 16 keys — so no block-wide max/l reductions). P is
// quantized bf16 RNE into a warp-private LDS tile and read back as the PV A
// fragment; PV B fragments come straight from the transposed V cache (four
// 16-dim C tiles per warp, four 4-key slots per 64-bit load). Fragment
// layouts as documented on k_qsa_wmma.
__global__ void __launch_bounds__(128)
    k_qsa_wmma6(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                const uint16_t* __restrict__ vc, const uint16_t* __restrict__ vct,
                float* __restrict__ out, int P,
                int dh, int hkv, int hq, const int* __restrict__ selected,
                int first, int kbase = 0) {
  (void)P;
  (void)vc;
  const int token = first + (int)blockIdx.x, kvh = blockIdx.y;
  const int qrow = token - kbase;  // batch-local q/out row; token stays absolute
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  __shared__ int Sel[512];              // selected block table, 2KB
  __shared__ float Sbuf[2][4][16][17];  // [phase][warp][qrow][key], 8.7KB
  __shared__ uint16_t Pbuf[4][16][24];  // [warp][qrow][key], 3KB
  const int* blocks = selected + (size_t)blockIdx.x * 512;
  ((int4*)Sel)[threadIdx.x] = ((const int4*)blocks)[threadIdx.x];
  // Resident Q: A-fragment lanes (even 0-14 / odd 17-31) hold q row
  // lane/2 / 8+(lane-17)/2, dims [w*64, +64) as four 16-dim fragments.
  int qrowA = -1;
  if (lane < 16 && !(lane & 1)) qrowA = lane / 2;
  else if (lane >= 17 && (lane & 1)) qrowA = 8 + (lane - 17) / 2;
  qw_shortx16 qa[4];
  {
    const float* qb = q + ((size_t)qrow * hq + kvh * (hq / hkv)) * dh;
#pragma unroll
    for (int ss = 0; ss < 4; ++ss) {
      if (qrowA >= 0 && qrowA < hq / hkv) {
        const float4* q4 =
            (const float4*)(qb + (size_t)qrowA * dh + w * 64 + ss * 16);
        float4 a = q4[0], b = q4[1], c = q4[2], d = q4[3];
        uint32_t pk[8] = {pack_bf2(a.x, a.y), pack_bf2(a.z, a.w),
                          pack_bf2(b.x, b.y), pack_bf2(b.z, b.w),
                          pack_bf2(c.x, c.y), pack_bf2(c.z, c.w),
                          pack_bf2(d.x, d.y), pack_bf2(d.z, d.w)};
        memcpy(&qa[ss], pk, 32);
      } else {
        qa[ss] = qw_zero16();
      }
    }
  }
  __syncthreads();  // Sel visible block-wide
  const int ntok = qsa_index_tokens() + (token + 1) % 4;
  const long tail0 = ((token + 1) / 4) * 4L;  // dense tail (visible = token+1)
  const float scale = 1.f / sqrtf((float)dh);
  const int keylane = lane & 15;
  float m_run[8], l_run[8];  // per-elem qrow state (row = lane<16 ? e : 8+e)
#pragma unroll
  for (int e = 0; e < 8; ++e) { m_run[e] = -1e30f; l_run[e] = 0.f; }
  float acc[4][8];           // 4 d-tiles; lane c16 -> dim w*64 + dt*16 + c16
#pragma unroll
  for (int dt = 0; dt < 4; ++dt)
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[dt][e] = 0.f;
  const int ngroups = (ntok + 15) >> 4;
#pragma unroll 1
  for (int g = 0; g < ngroups; ++g) {
    // ---------------- QK: partial S over this warp's 64 dims ----------------
    const int gkey = g * 16 + keylane;
    long src = gkey < ntok ? (gkey < 2048 ? 4L * Sel[gkey >> 2] + (gkey & 3)
                                          : tail0 + gkey - 2048)
                           : 0;
    const uint16_t* kp = kc + ((size_t)src * hkv + kvh) * dh + w * 64;
    qw_floatx8 s = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int ss = 0; ss < 4; ++ss) {
      qw_shortx16 b = qw_ld16(kp + ss * 16);
      s = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(qa[ss], b, s);
    }
    // ---------------- cross-warp S reduction, fixed w0 -> w3 ----------------
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      int r = (lane < 16) ? e : 8 + e;
      Sbuf[g & 1][w][r][keylane] = s[e];
    }
    // Double-buffered: the single barrier per group also orders next group's
    // writes against this group's reads (they land in the other phase).
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      int r = (lane < 16) ? e : 8 + e;
      float t = Sbuf[g & 1][0][r][keylane] + Sbuf[g & 1][1][r][keylane];
      t += Sbuf[g & 1][2][r][keylane];
      t += Sbuf[g & 1][3][r][keylane];
      s[e] = t * scale;
    }
    if (gkey >= ntok)
#pragma unroll
      for (int e = 0; e < 8; ++e) s[e] = -1e30f;
    // ---------------- online softmax (warp-redundant, identical) -----------
    uint16_t pb[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float pm = s[e];
      pm = fmaxf(pm, __shfl_xor_sync(~0ull, pm, 1));
      pm = fmaxf(pm, __shfl_xor_sync(~0ull, pm, 2));
      pm = fmaxf(pm, __shfl_xor_sync(~0ull, pm, 4));
      pm = fmaxf(pm, __shfl_xor_sync(~0ull, pm, 8));
      float mn = fmaxf(m_run[e], pm);
      float p = (s[e] <= -1e29f) ? 0.f : __expf(s[e] - mn);
      pb[e] = f2bf(p);
      float cf = __expf(m_run[e] - mn);
      float ls = p;
      ls += __shfl_xor_sync(~0ull, ls, 1);
      ls += __shfl_xor_sync(~0ull, ls, 2);
      ls += __shfl_xor_sync(~0ull, ls, 4);
      ls += __shfl_xor_sync(~0ull, ls, 8);
      float lc = l_run[e] * cf;
      asm volatile("" : "+v"(lc));  // keep the rescale out of fma contraction
      l_run[e] = lc + ls;
      m_run[e] = mn;
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) acc[dt][e] *= cf;
    }
    // ---------------- P to warp-private LDS, back as PV A fragment ---------
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      int r = (lane < 16) ? e : 8 + e;
      Pbuf[w][r][keylane] = pb[e];
    }
    __syncwarp();
    int pr = (lane < 16) ? lane / 2 : 8 + (lane - 17) / 2;
    bool pact = (lane < 16 && !(lane & 1)) || (lane >= 17 && (lane & 1));
    qw_shortx16 ap = pact ? qw_ld16(&Pbuf[w][pr][0]) : qw_zero16();
    // ---------------- PV: B from the transposed V cache, 4 C tiles ---------
    const uint16_t* vb[4];
#pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
      int vk = g * 16 + blk * 4;  // 4-aligned: slots 0-3 of one vct block
      long vs = vk < ntok ? (vk < 2048 ? 4L * Sel[vk >> 2] + (vk & 3)
                                       : tail0 + vk - 2048)
                          : 0;
      vb[blk] = vct + ((((size_t)vs >> 2) * hkv + kvh) * dh + w * 64) * 4;
    }
    unsigned long long pk[4][4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      int dim = dt * 16 + keylane;
#pragma unroll
      for (int blk = 0; blk < 4; ++blk)
        pk[dt][blk] = *(const unsigned long long*)(vb[blk] + dim * 4);
    }
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      short btmp[16];
#pragma unroll
      for (int blk = 0; blk < 4; ++blk)
#pragma unroll
        for (int slot = 0; slot < 4; ++slot)
          btmp[blk * 4 + slot] = (short)(pk[dt][blk] >> (slot * 16));
      qw_shortx16 bv;
      memcpy(&bv, btmp, 32);
      qw_floatx8 o;
#pragma unroll
      for (int e = 0; e < 8; ++e) o[e] = acc[dt][e];
      o = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ap, bv, o);
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[dt][e] = o[e];
    }
  }
  // ---------------- final: warp-local l, each warp writes its 64 dims ------
  float lfin[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) lfin[e] = 1.f / l_run[e];
  float* ob = out + ((size_t)qrow * hq + kvh * (hq / hkv)) * dh;
#pragma unroll
  for (int dt = 0; dt < 4; ++dt)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      int r = (lane < 16) ? e : 8 + e;
      if (r < hq / hkv) ob[(size_t)r * dh + w * 64 + dt * 16 + keylane] = acc[dt][e] * lfin[e];
    }
}

// --- QWENOX_QSA_UNION: 4-query 块并集 WMMA 稀疏 prefill attention ---------------
// 移植自 llama.cpp-strix-halo qsa.cu 的 qsa3 rows/merge/attn（同模型、同 GPU
// 验证过），适配引擎数据布局。4 个连续（4 对齐）稀疏 token 的 Top-K 块列表
// 由 k_qsa_union_merge 合成并集（实测重叠 ~2/3，K/V gather 量约 ÷3），
// k_qsa_wmma_u 一个 block 处理 1 组 × 1 个 KV 头：48 个 Q 行（4 token x 12 头
// = 3 个 16 行 WMMA tile）共享同一条 K/V 流。
// 与参考的差异：
//  - bf16（参考是 f16），fragment 布局以 k_qsa_wmma 注释的本机实测为准
//    （参考的 key 交错/掩码映射与该布局自洽，照搬）；
//  - K 走行主序 bf16 cache 按键 gather（同 k_qsa_wmma），V 走 vct 转置
//    cache（[block][kvh][dim][slot]，与参考 packed pv 同构）；不上 packed K；
//  - 引擎选择列表是块粒度且升序、无无效项（稀疏 token n>K），merge 直接
//    4 路归并块号，整块快路径退化为常数；省掉参考的 rows 排序 kernel；
//  - 参考的尾部 key 由 mask 张量表达；引擎的 dense 尾部 = 组内自身块的
//    slot 0..qi（qi<3），attn 内对自身块做因果覆盖（slot cc 对 query qi<3
//    可见 iff cc <= qi；qi=3 无尾部，仅靠 mask），零额外 K/V 流量；自身块
//    若未被 token g+3 选中则由 merge 补登（mask=0，只剩因果覆盖生效，
//    语义与逐 token 路径一致）。
//  - scale 在跨 warp 归约后乘（1/16，与 k_qsa_wmma 一致），softmax 用 __expf。
#define QSA_UCAP 2052   // 每组并集容量（块）：4x512 + 自身块补登，pad 到 4 倍数
#define QSA_UCAP8 4104  // 8-query 组并集容量（块）：8x512 + 2 自身块补登，pad 到 4 倍数

// 4 条升序 Top-K 块号列表 -> 并集 + 每 query 有效性掩码（整块 0xF）。
// 128 lanes：lane 负责块号子区间（row0 分位数划分，真实负载均衡）；两遍归并
// （pass1 计数 + Hillis-Steele 前缀和，pass2 写出），补位掩码为 0。
template <int K = 512>
__global__ void __launch_bounds__(128)
    k_qsa_union_merge(const int* __restrict__ sel, int g0,
                      uint32_t* __restrict__ ublk, uint16_t* __restrict__ umask,
                      int* __restrict__ ucount, int cap, int sbase = 0,
                      int dvb_P = 0, const int* __restrict__ dvb = nullptr) {
  __shared__ int rows_s[4][K];
  __shared__ int scan_s[128];
  const int lane = threadIdx.x, g = blockIdx.x;
  // P3-B: dvb carries the batch base on device (graph capture); g0/sbase are
  // recomputed and the baked worst-case grid is masked by the ge guard.
  const int kb = dvb ? *dvb : sbase;
  const int g0_ = dvb ? ((max(kb, qsa_index_first()) + 3) & ~3) : g0;
  const int t0 = g0_ + 4 * g;  // 组首 token（绝对，4 对齐）
  if (dvb && t0 >= ((kb + dvb_P) & ~3)) return;
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    // sel 行号 = 绝对 token - kb（A1b：d_iselected 按 batch 局部行存放）
    const int* src = sel + (size_t)(t0 + qi - kb) * K;
    for (int j = lane; j < K; j += 128) rows_s[qi][j] = src[j];
  }
  __syncthreads();
  const int own = t0 >> 2;
  int kmax = rows_s[0][K - 1];
#pragma unroll
  for (int qi = 1; qi < 4; ++qi) kmax = max(kmax, rows_s[qi][K - 1]);
  // lane 的块号子区间 [lo, hi)：row0 的分位数
  const int lo = lane == 0 ? 0 : rows_s[0][(K / 128) * lane];
  const int hi = lane == 127 ? kmax + 1 : rows_s[0][(K / 128) * (lane + 1)];
  int p[4], pe[4];
#pragma unroll
  for (int qi = 0; qi < 4; ++qi) {
    int a = 0, b = K;
    while (a < b) {
      const int mid = (a + b) >> 1;
      if (rows_s[qi][mid] < lo) a = mid + 1; else b = mid;
    }
    p[qi] = a;
    b = K;
    while (a < b) {
      const int mid = (a + b) >> 1;
      if (rows_s[qi][mid] < hi) a = mid + 1; else b = mid;
    }
    pe[qi] = a;
  }
  // pass 1：计数（p[] 保留给 pass 2）
  int n = 0;
  {
    int pp[4], head[4];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
      pp[qi] = p[qi];
      head[qi] = pp[qi] < pe[qi] ? rows_s[qi][pp[qi]] : 0x7FFFFFFF;
    }
    while (true) {
      int bmin = 0x7FFFFFFF;
#pragma unroll
      for (int qi = 0; qi < 4; ++qi) bmin = min(bmin, head[qi]);
      if (bmin == 0x7FFFFFFF) break;
#pragma unroll
      for (int qi = 0; qi < 4; ++qi)
        if (head[qi] == bmin) {
          ++pp[qi];
          head[qi] = pp[qi] < pe[qi] ? rows_s[qi][pp[qi]] : 0x7FFFFFFF;
        }
      ++n;
    }
  }
  scan_s[lane] = n;
  __syncthreads();
#pragma unroll
  for (int off = 1; off < 128; off <<= 1) {
    const int v = lane >= off ? scan_s[lane - off] : 0;
    __syncthreads();
    scan_s[lane] += v;
    __syncthreads();
  }
  const int total = scan_s[127];
  int o = scan_s[lane] - n;
  uint32_t* ob = ublk + (size_t)g * cap;
  uint16_t* om = umask + (size_t)g * cap;
  // pass 2：写出（整块 -> 该 query 4 slot 全置）
  {
    int head[4];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi)
      head[qi] = p[qi] < pe[qi] ? rows_s[qi][p[qi]] : 0x7FFFFFFF;
    while (true) {
      int bmin = 0x7FFFFFFF;
#pragma unroll
      for (int qi = 0; qi < 4; ++qi) bmin = min(bmin, head[qi]);
      if (bmin == 0x7FFFFFFF) break;
      uint32_t mk = 0;
#pragma unroll
      for (int qi = 0; qi < 4; ++qi)
        if (head[qi] == bmin) {
          mk |= 0xFu << (4 * qi);
          ++p[qi];
          head[qi] = p[qi] < pe[qi] ? rows_s[qi][p[qi]] : 0x7FFFFFFF;
        }
      ob[o] = (uint32_t)bmin;
      om[o] = (uint16_t)mk;
      ++o;
    }
  }
  if (lane == 127) {
    int t = total;
    // 防御：自身块必须落在并集里（qi<3 的 dense 尾部挂在它的 slot 上）。
    // 正常总被 token g+3 选中（row3 末位即 own）；万一缺失则补登，
    // mask=0：qi=3 不可见它（与逐 token 路径一致），qi<3 靠因果覆盖。
    if (rows_s[3][K - 1] != own) {
      ob[t] = (uint32_t)own;
      om[t] = 0;
      ++t;
    }
    // pad with a real block id != own (mask 0 -> invisible, never matches
    // the causal override).
    while (t & 3) {
      ob[t] = (uint32_t)(own - 1);
      om[t] = 0;
      ++t;
    }
    ucount[g] = t;
  }
}

// 8-query 组并集归并（hq/hkv == 8，如 35B）：8 条升序 top-512 块号列表 ->
// 32-bit 块号并集 + 32-bit 掩码（bit 4*qi+cc）。组跨两个自身块 own0=t0>>2
// （qi=0..3）与 own1=own0+1（qi=4..7）；若未被后续 query 选中则以 mask=0 补登。
__global__ void __launch_bounds__(128)
    k_qsa_union_merge8(const int* __restrict__ sel, int g0,
                       uint32_t* __restrict__ ublk,
                       uint32_t* __restrict__ umask,
                       int* __restrict__ ucount, int cap, int sbase = 0,
                       int dvb_P = 0, const int* __restrict__ dvb = nullptr) {
  __shared__ int rows_s[8][512];
  __shared__ int scan_s[128];
  const int lane = threadIdx.x, g = blockIdx.x;
  const int kb = dvb ? *dvb : sbase;
  const int g0_ = dvb ? ((max(kb, qsa_index_first()) + 7) & ~7) : g0;
  const int t0 = g0_ + 8 * g;
  if (dvb && t0 >= ((kb + dvb_P) & ~7)) return;
#pragma unroll
  for (int qi = 0; qi < 8; ++qi) {
    const int* src = sel + (size_t)(t0 + qi - kb) * 512;
    for (int j = lane; j < 512; j += 128) rows_s[qi][j] = src[j];
  }
  __syncthreads();
  const int own0 = t0 >> 2, own1 = own0 + 1;
  int kmax = rows_s[0][511];
#pragma unroll
  for (int qi = 1; qi < 8; ++qi) kmax = max(kmax, rows_s[qi][511]);
  const int lo = lane == 0 ? 0 : rows_s[0][4 * lane];
  const int hi = lane == 127 ? kmax + 1 : rows_s[0][4 * (lane + 1)];
  int p[8], pe[8];
#pragma unroll
  for (int qi = 0; qi < 8; ++qi) {
    int a = 0, b = 512;
    while (a < b) {
      const int mid = (a + b) >> 1;
      if (rows_s[qi][mid] < lo) a = mid + 1;
      else b = mid;
    }
    p[qi] = a;
    b = 512;
    while (a < b) {
      const int mid = (a + b) >> 1;
      if (rows_s[qi][mid] < hi) a = mid + 1;
      else b = mid;
    }
    pe[qi] = a;
  }
  int n = 0;
  {
    int pp[8], head[8];
#pragma unroll
    for (int qi = 0; qi < 8; ++qi) {
      pp[qi] = p[qi];
      head[qi] = pp[qi] < pe[qi] ? rows_s[qi][pp[qi]] : 0x7FFFFFFF;
    }
    while (true) {
      int bmin = 0x7FFFFFFF;
#pragma unroll
      for (int qi = 0; qi < 8; ++qi) bmin = min(bmin, head[qi]);
      if (bmin == 0x7FFFFFFF) break;
#pragma unroll
      for (int qi = 0; qi < 8; ++qi)
        if (head[qi] == bmin) {
          ++pp[qi];
          head[qi] = pp[qi] < pe[qi] ? rows_s[qi][pp[qi]] : 0x7FFFFFFF;
        }
      ++n;
    }
  }
  scan_s[lane] = n;
  __syncthreads();
#pragma unroll
  for (int off = 1; off < 128; off <<= 1) {
    const int v = lane >= off ? scan_s[lane - off] : 0;
    __syncthreads();
    scan_s[lane] += v;
    __syncthreads();
  }
  const int total = scan_s[127];
  int o = scan_s[lane] - n;
  uint32_t* ob = ublk + (size_t)g * cap;
  uint32_t* om = umask + (size_t)g * cap;
  {
    int head[8];
#pragma unroll
    for (int qi = 0; qi < 8; ++qi)
      head[qi] = p[qi] < pe[qi] ? rows_s[qi][p[qi]] : 0x7FFFFFFF;
    while (true) {
      int bmin = 0x7FFFFFFF;
#pragma unroll
      for (int qi = 0; qi < 8; ++qi) bmin = min(bmin, head[qi]);
      if (bmin == 0x7FFFFFFF) break;
      uint32_t mk = 0u;
#pragma unroll
      for (int qi = 0; qi < 8; ++qi)
        if (head[qi] == bmin) {
          mk |= 0xFu << (4 * qi);
          ++p[qi];
          head[qi] = p[qi] < pe[qi] ? rows_s[qi][p[qi]] : 0x7FFFFFFF;
        }
      ob[o] = (uint32_t)bmin;
      om[o] = mk;
      ++o;
    }
  }
  if (lane == 127) {
    int t = total;
    const bool has_own0 =
        (rows_s[3][511] == own0) || (rows_s[4][511] == own0) ||
        (rows_s[5][511] == own0) || (rows_s[6][511] == own0) ||
        (rows_s[7][511] == own0) || (rows_s[7][510] == own0);
    if (!has_own0) {
      ob[t] = (uint32_t)own0;
      om[t] = 0u;
      ++t;
    }
    if (rows_s[7][511] != own1) {
      ob[t] = (uint32_t)own1;
      om[t] = 0u;
      ++t;
    }
    while (t & 3) {
      ob[t] = (uint32_t)(own0 - 1);
      om[t] = 0u;
      ++t;
    }
    ucount[g] = t;
  }
}

// 并集 attention：grid (ngroups, 2)，256 线程 = 8 warp。结构同参考
// qsa3_attn_kernel：warp w 持有全部 48 行的 [32w,+32) 维 Q 切片（寄存器常驻
// bf16 A... 实为 B 操作数：wmma(K, Q) 得 Sᵀ），QK 跨 warp 经 part[] LDS 归约；
// warp 0..2 是 owner（行 16w+r），负责 online softmax 并把 P 量化 bf16 经
// ptile LDS 回转成 PV 的 B 操作数；PV 的 A = V（vct 转置 cache，4 slot 一次
// 64-bit 读），C 的行是 perm 后的维度、列是 Q 行。每 chunk 恰 2 次
// __syncthreads()，K 描述符与 fragment 软件流水预取。
// Paged (aggr 10-05): K rows / vct blocks go through the page table (logical
// block ids in ublk; the own-block causal check stays logical).
// KVT = uint16_t（bf16 位流，默认）或 __half（fp16 位流）；vct 转置 cache
// 与 K 行主序 cache 同为 KVT 编码，WMMA 走对应的 bf16/f16 指令。
__device__ __forceinline__ void qsa_lds_sync() {
  __asm__ volatile(
      "s_waitcnt lgkmcnt(0)\n\t"
      "s_waitcnt_vscnt null, 0x0\n\t"
      "s_barrier" ::
          : "memory");
}
template <bool Paged = false, class KVT = uint16_t, int NQ = 3>
__global__ void __launch_bounds__(256, NQ == 2 ? 2 : 1)
    k_qsa_wmma_u(const float* __restrict__ q, const KVT* __restrict__ kc,
                 const uint16_t* __restrict__ vct, float* __restrict__ out,
                 int dh, int hkv, int hq,
                 const uint32_t* __restrict__ ublk,
                 const uint16_t* __restrict__ umask,
                 const int* __restrict__ ucount, int cap, int g0, int kbase,
                 const int* __restrict__ ptab = nullptr, int dvb_P = 0,
                 const int* __restrict__ dvb = nullptr,
                 const uint16_t* __restrict__ qg_bf16 = nullptr,
                 uint16_t* __restrict__ out_bf16 = nullptr) {
  (void)ptab;
  constexpr int HQK = NQ * 4;
  constexpr int NROWS = NQ * 16;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r = lane & 15,
            hi = lane >> 4;
  const int g = blockIdx.x, kvh = blockIdx.y;
  // P3-B: dvb carries the batch base on device (graph capture); g0/kbase are
  // recomputed and the baked worst-case grid is masked by the ge guard.
  const int kb = dvb ? *dvb : kbase;
  const int g0_ = dvb ? ((max(kb, qsa_index_first()) + 3) & ~3) : g0;
  if (dvb && g0_ + 4 * g >= ((kb + dvb_P) & ~3)) return;
  __shared__ float4 part[NQ][8][64];
  __shared__ uint4 ptile[NQ][32];
  __shared__ float alpha_s[NROWS];
  __shared__ float l_s[NROWS];
  const uint32_t* gblk = ublk + (size_t)g * cap;
  const uint16_t* gmsk = umask + (size_t)g * cap;
  const int nchunks = ucount[g] >> 2;
  const int own_blk = (g0_ >> 2) + g;
  const int tok0 = g0_ + 4 * g - kb;  // 组首 token 的 batch 行
  const int hqk = hq / hkv;             // 12 (NQ=3) or 8 (NQ=2)

  // Q stage：warp w 负责全部 NROWS 行的 [32w,+32) 维切片（fp32 -> KVT RNE）
  uint16_t* stage = reinterpret_cast<uint16_t*>(&part[0][0][0]) + w * (NROWS * 32);
#pragma unroll
  for (int c = 0; c < HQK; ++c) {
    const int row = 4 * c + (lane >> 3), dq = 4 * (lane & 7);
    const int qi = row / HQK, h = row - HQK * qi;
    const float4 v = *(const float4*)(q + ((size_t)(tok0 + qi) * hq +
                                           kvh * hqk + h) * dh + 32 * w + dq);
    uint2 pk;
    pk.x = qw_pack2<KVT>(v.x, v.y);
    pk.y = qw_pack2<KVT>(v.z, v.w);
    *(uint2*)(stage + row * 32 + dq) = pk;
  }
  qsa_lds_sync();
  qw_shortx16 qf[NQ][2];
#pragma unroll
  for (int i = 0; i < NQ; ++i)
#pragma unroll
    for (int t = 0; t < 2; ++t)
      qf[i][t] = qw_ld16(stage + (16 * i + r) * 32 + 16 * t);
  qsa_lds_sync();

  qw_floatx8 O[NQ][2];
#pragma unroll
  for (int i = 0; i < NQ; ++i)
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e) O[i][t][e] = 0.f;
  float m = -1e30f, l = 0.f;  // owner 状态（w<NQ）：行 16w+r
  const int own_qi = (16 * w + r) / HQK;

  auto load_desc = [&](const int c, uint4& bb, uint32_t& m01,
                       uint32_t& m23) {
    bb = *(const uint4*)(gblk + 4 * c);
    const uint2 mm = *(const uint2*)(gmsk + 4 * c);
    m01 = mm.x; m23 = mm.y;
  };
  auto blk_of = [&](const uint4& bb, const int j) -> int {
    return (int)(j == 0 ? bb.x : j == 1 ? bb.y : j == 2 ? bb.z : bb.w);
  };
  // K：行主序 bf16 cache 按键 gather；lane r 持有 chunk 内第 r 个 key 的
  // [32w,+32) 维（硬件 A 布局实际取 lane 2r/17+2(r-8) -> key 交错
  // 0,2,4,...,14,1,3,...,15，掩码侧按同一 perm 映射）。
  auto load_k = [&](const uint4& bb, qw_shortx16* kf) {
    int src = 4 * blk_of(bb, r >> 2) + (r & 3);
    if constexpr (Paged) src = kv_row(ptab, src);
    const KVT* krow = kc + ((size_t)src * hkv + kvh) * dh + w * 32;
#pragma unroll
    for (int t = 0; t < 2; ++t) kf[t] = qw_ld16(krow + 16 * t);
  };

  uint4 bb = make_uint4(0, 0, 0, 0);
  uint32_t m01 = 0, m23 = 0;

#pragma unroll 1
  for (int c = 0; c < nchunks; ++c) {
    load_desc(c, bb, m01, m23);
    qw_shortx16 kf[2];
    load_k(bb, kf);
    qw_floatx8 sc_own = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
      qw_floatx8 sci = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int t = 0; t < 2; ++t)
        sci = qw_mma<KVT>(kf[t], qf[i][t], sci);
      if (i == w) {
        sc_own = sci;
      } else {
        part[i][w][lane * 2 + 0] = make_float4(sci[0], sci[1], sci[2], sci[3]);
        part[i][w][lane * 2 + 1] = make_float4(sci[4], sci[5], sci[6], sci[7]);
      }
    }
    // V：vct 转置 cache，lane r 持有维 32w+16t+r 的 4 块 x 4 slot（16 key）。
    // 在 barrier 前发射 V 读，与 softmax/barrier 重叠且直接解包进 vf（零临时数组）。
    qw_shortx16 vf[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint2* dst = reinterpret_cast<uint2*>(&vf[t]);
      const size_t d4 = (size_t)(32 * w + 16 * t + r) * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int vbk = blk_of(bb, j);
        if constexpr (Paged) vbk = ik_blk(ptab, vbk);
        dst[j] = *reinterpret_cast<const uint2*>(
            vct + (((size_t)vbk * hkv + kvh) * (size_t)dh) * 4 + d4);
      }
    }
    qsa_lds_sync();
    if (w < NQ) {
      // owner：归约 8 个 warp 的 32 维 partial -> 全 256 维 Sᵀ，再 softmax
      float scf[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) scf[e] = sc_own[e];
#pragma unroll
      for (int w2 = 0; w2 < 8; ++w2) {
        if (w2 != w) {
          const float4 a = part[w][w2][lane * 2 + 0], b = part[w][w2][lane * 2 + 1];
          scf[0] += a.x; scf[1] += a.y; scf[2] += a.z; scf[3] += a.w;
          scf[4] += b.x; scf[5] += b.y; scf[6] += b.z; scf[7] += b.w;
        }
      }
      // 有效性 + 自身块因果覆盖（elem e -> 块 j=e>>1、slot cc=2*(e&1)+hi，
      // 与硬件 A 布局的 key 交错一致）
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        scf[e] *= 0.0625f;  // 1/sqrt(256)
        const int j = e >> 1, cc = 2 * (e & 1) + hi;
        const uint32_t mk = ((j < 2 ? m01 : m23) >> (16 * (j & 1))) & 0xFFFFu;
        bool kv = (mk >> (own_qi * 4 + cc)) & 1u;
        // 自身块因果覆盖：qi<3 的 dense 尾部 = 自身块 slot 0..qi（恒可见）；
        // qi=3 无尾部，自身块仅在真被选中（mask 0xF000）时可见
        if (own_qi < 3 && blk_of(bb, j) == own_blk && cc <= own_qi)
          kv = true;
        if (!kv) scf[e] = -1e30f;
      }
      float mloc = scf[0];
#pragma unroll
      for (int e = 1; e < 8; ++e) mloc = fmaxf(mloc, scf[e]);
      mloc = fmaxf(mloc, __shfl_xor_sync(~0ull, mloc, 16));
      const float mnew = fmaxf(m, mloc);
      const float alpha = __expf(m - mnew);  // 全掩码 chunk：m==mnew -> 1
      float p[8], ls = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        p[e] = scf[e] <= -1e29f ? 0.f : __expf(scf[e] - mnew);
        ls += p[e];
      }
      ls += __shfl_xor_sync(~0ull, ls, 16);
      l = l * alpha + ls;
      m = mnew;
      // P 量化（KVT 编码）并按自然 key 序摆进 ptile（直接打包 uint4，零 ph[16] 临时栈）
      uint32_t pp[4], po[4];
#pragma unroll
      for (int e2 = 0; e2 < 4; ++e2) {
        pp[e2] = (uint32_t)qw_f2bits<KVT>(p[2 * e2]) | ((uint32_t)qw_f2bits<KVT>(p[2 * e2 + 1]) << 16);
        po[e2] = (uint32_t)__shfl_xor_sync(~0ull, (int)pp[e2], 16);
      }
      if (hi == 0) {
        ptile[w][r * 2 + 0] = make_uint4(
            (pp[0] & 0xFFFFu) | ((po[0] & 0xFFFFu) << 16),
            (pp[0] >> 16) | (po[0] & 0xFFFF0000u),
            (pp[1] & 0xFFFFu) | ((po[1] & 0xFFFFu) << 16),
            (pp[1] >> 16) | (po[1] & 0xFFFF0000u));
        ptile[w][r * 2 + 1] = make_uint4(
            (pp[2] & 0xFFFFu) | ((po[2] & 0xFFFFu) << 16),
            (pp[2] >> 16) | (po[2] & 0xFFFF0000u),
            (pp[3] & 0xFFFFu) | ((po[3] & 0xFFFFu) << 16),
            (pp[3] >> 16) | (po[3] & 0xFFFF0000u));
        alpha_s[16 * w + r] = alpha;
      }
    }
    qsa_lds_sync();
    float al[NQ];
    bool any_scale = false;
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
      al[i] = alpha_s[16 * i + r];
      any_scale |= (al[i] != 1.f);
    }
    if (__ballot_sync(~0ull, any_scale)) {
#pragma unroll
      for (int i = 0; i < NQ; ++i)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
          for (int e = 0; e < 8; ++e) O[i][t][e] *= al[i];
    }
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
      const qw_shortx16 pf = qw_ld16((const uint16_t*)&ptile[i][0] + r * 16);
#pragma unroll
      for (int t = 0; t < 2; ++t)
        O[i][t] = qw_mma<KVT>(vf[t], pf, O[i][t]);
    }
  }

  if (w < NQ && hi == 0) l_s[16 * w + r] = l;
  __syncthreads();
  // 输出：每 tile 先经 LDS 摆成 [16 行 x 32 维] fp32，再 float4 合并写全局
  float* ostage = reinterpret_cast<float*>(&part[0][0][0]) + w * (16 * 32);
#pragma unroll
  for (int i = 0; i < NQ; ++i) {
    const float li = l_s[16 * i + r];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        ostage[r * 32 + 16 * t + 2 * e + hi] = li > 0.f ? O[i][t][e] / li : 0.f;
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int rr = 4 * c + (lane >> 3), dq = 4 * (lane & 7);
      const int row = 16 * i + rr, qi = row / HQK, h = row - HQK * qi;
      const float4 v = *(const float4*)(ostage + rr * 32 + dq);
      if (out_bf16) {
        const int h_abs = kvh * hqk + h;
        const uint2 u = *reinterpret_cast<const uint2*>(
            qg_bf16 + (size_t)(tok0 + qi) * (2 * hq * dh) +
            (size_t)h_abs * 512 + 256 + 32 * w + dq);
        const uint16_t o0 = f2bf(v.x / (1.f + expf(-__uint_as_float((u.x & 0xFFFFu) << 16))));
        const uint16_t o1 = f2bf(v.y / (1.f + expf(-__uint_as_float(u.x & 0xFFFF0000u))));
        const uint16_t o2 = f2bf(v.z / (1.f + expf(-__uint_as_float((u.y & 0xFFFFu) << 16))));
        const uint16_t o3 = f2bf(v.w / (1.f + expf(-__uint_as_float(u.y & 0xFFFF0000u))));
        *reinterpret_cast<uint2*>(out_bf16 +
                                  ((size_t)(tok0 + qi) * hq + h_abs) * dh +
                                  32 * w + dq) =
            make_uint2((uint32_t)o0 | ((uint32_t)o1 << 16),
                       (uint32_t)o2 | ((uint32_t)o3 << 16));
      } else {
        float* dst = out + ((size_t)(tok0 + qi) * hq + kvh * hqk + h) * dh +
                     32 * w + dq;
        *(float4*)dst = v;
      }
    }
    __syncthreads();
  }
}

// 8-query 并集 attention（hq/hkv == 8）：一个 CTA 处理 8 token x 8 头 = 64 Q 行
// （4 个 16 行 WMMA tile），共享同一条 K/V 流。LDS 复用 part[4][7][64]（省略
// owner 自身槽位 w==i）将总 LDS 控制在 30,976 B <= 32 KiB，保持 2 CTA/WGP 驻留。
template <bool Paged = false, class KVT = uint16_t>
__global__ void __launch_bounds__(256)
    k_qsa_wmma_u8(const float* __restrict__ q, const KVT* __restrict__ kc,
                  const uint16_t* __restrict__ vct, float* __restrict__ out,
                  int dh, int hkv, int hq,
                  const uint32_t* __restrict__ ublk,
                  const uint32_t* __restrict__ umask,
                  const int* __restrict__ ucount, int cap, int g0, int kbase,
                  const int* __restrict__ ptab = nullptr, int dvb_P = 0,
                  const int* __restrict__ dvb = nullptr,
                  const uint16_t* __restrict__ qg_bf16 = nullptr,
                  uint16_t* __restrict__ out_bf16 = nullptr) {
  (void)ptab;
  constexpr int NQ = 4;
  constexpr int NROWS = 64;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r = lane & 15,
            hi = lane >> 4;
  const int g = blockIdx.x, kvh = blockIdx.y;
  const int kb = dvb ? *dvb : kbase;
  const int g0_ = dvb ? ((max(kb, qsa_index_first()) + 7) & ~7) : g0;
  if (dvb && g0_ + 8 * g >= ((kb + dvb_P) & ~7)) return;

  __shared__ union {
    uint16_t qstage[8][32 * 32];
    float4 part[NQ][7][64];
    struct {
      float ostage[8][16 * 32];
      float l_s[NROWS];
    } ep;
  } smem;
  __shared__ uint4 ptile[NQ][32];
  __shared__ float alpha_s[NROWS];

  const uint32_t* gblk = ublk + (size_t)g * cap;
  const uint32_t* gmsk = umask + (size_t)g * cap;
  const int nchunks = ucount[g] >> 2;
  const int own_blk0 = (g0_ >> 2) + 2 * g;
  const int tok0 = g0_ + 8 * g - kb;

  qw_shortx16 qf[NQ][2];
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int rr = 4 * c + (lane >> 3), dq = 4 * (lane & 7);
      const int row = pass * 32 + rr, qi = row >> 3, h = row & 7;
      const float4 v = *(const float4*)(q + ((size_t)(tok0 + qi) * hq +
                                             kvh * 8 + h) * dh + 32 * w + dq);
      uint2 pk;
      pk.x = qw_pack2<KVT>(v.x, v.y);
      pk.y = qw_pack2<KVT>(v.z, v.w);
      *(uint2*)(&smem.qstage[w][rr * 32 + dq]) = pk;
    }
    qsa_lds_sync();
#pragma unroll
    for (int sub = 0; sub < 2; ++sub)
#pragma unroll
      for (int t = 0; t < 2; ++t)
        qf[2 * pass + sub][t] =
            qw_ld16(&smem.qstage[w][(16 * sub + r) * 32 + 16 * t]);
    qsa_lds_sync();
  }

  qw_floatx8 O[NQ][2];
#pragma unroll
  for (int i = 0; i < NQ; ++i)
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e) O[i][t][e] = 0.f;
  float m = -1e30f, l = 0.f;
  const int own_qi = (16 * w + r) >> 3;
  const int qi_sub = own_qi & 3;
  const int my_own = own_blk0 + (own_qi >> 2);

  auto load_desc = [&](const int c, uint4& bb, uint4& mm) {
    bb = *(const uint4*)(gblk + 4 * c);
    mm = *(const uint4*)(gmsk + 4 * c);
  };
  auto blk_of = [&](const uint4& bb, const int j) -> int {
    return (int)(j == 0 ? bb.x : j == 1 ? bb.y : j == 2 ? bb.z : bb.w);
  };
  auto msk_of = [&](const uint4& mm, const int j) -> uint32_t {
    return j == 0 ? mm.x : j == 1 ? mm.y : j == 2 ? mm.z : mm.w;
  };
  auto load_k = [&](const uint4& bb, qw_shortx16* kf) {
    int src = 4 * blk_of(bb, r >> 2) + (r & 3);
    if constexpr (Paged) src = kv_row(ptab, src);
    const KVT* krow = kc + ((size_t)src * hkv + kvh) * dh + w * 32;
#pragma unroll
    for (int t = 0; t < 2; ++t) kf[t] = qw_ld16(krow + 16 * t);
  };

  uint4 bb = make_uint4(0, 0, 0, 0), mm = make_uint4(0, 0, 0, 0);
  qw_shortx16 kf[2];
  if (nchunks > 0) {
    load_desc(0, bb, mm);
    load_k(bb, kf);
  }

#pragma unroll 1
  for (int c = 0; c < nchunks; ++c) {
    qw_floatx8 my_sc;
#pragma unroll
    for (int e = 0; e < 8; ++e) my_sc[e] = 0.f;
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
      qw_floatx8 sc_i;
#pragma unroll
      for (int e = 0; e < 8; ++e) sc_i[e] = 0.f;
#pragma unroll
      for (int t = 0; t < 2; ++t)
        sc_i = qw_mma<KVT>(kf[t], qf[i][t], sc_i);
      if (i == w) {
        my_sc = sc_i;
      } else {
        const int wi = w < i ? w : w - 1;
        smem.part[i][wi][lane * 2 + 0] =
            make_float4(sc_i[0], sc_i[1], sc_i[2], sc_i[3]);
        smem.part[i][wi][lane * 2 + 1] =
            make_float4(sc_i[4], sc_i[5], sc_i[6], sc_i[7]);
      }
    }
    const uint4 cur_bb = bb, cur_mm = mm;
    if (c + 1 < nchunks) {
      load_desc(c + 1, bb, mm);
      load_k(bb, kf);
    }
    qw_shortx16 vf[2];
    {
      int vbk[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int b = blk_of(cur_bb, j);
        if constexpr (Paged) b = ik_blk(ptab, b);
        vbk[j] = b;
      }
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        const int d = 32 * w + 16 * t + r;
        short tmp[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint2 pk = *(const uint2*)(vct + (((size_t)vbk[j] * hkv + kvh) * dh + d) * 4);
          tmp[4 * j + 0] = (short)(pk.x & 0xFFFFu);
          tmp[4 * j + 1] = (short)(pk.x >> 16);
          tmp[4 * j + 2] = (short)(pk.y & 0xFFFFu);
          tmp[4 * j + 3] = (short)(pk.y >> 16);
        }
        memcpy(&vf[t], tmp, 32);
      }
    }
    qsa_lds_sync();
    if (w < NQ) {
      float scf[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) scf[e] = my_sc[e];
#pragma unroll 1
      for (int wi = 0; wi < 7; ++wi) {
        const float4 a = smem.part[w][wi][lane * 2 + 0],
                     b = smem.part[w][wi][lane * 2 + 1];
        scf[0] += a.x; scf[1] += a.y; scf[2] += a.z; scf[3] += a.w;
        scf[4] += b.x; scf[5] += b.y; scf[6] += b.z; scf[7] += b.w;
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        scf[e] *= 0.0625f;
        const int j = e >> 1, cc = 2 * (e & 1) + hi;
        const uint32_t mk = msk_of(cur_mm, j);
        bool kv = (mk >> (own_qi * 4 + cc)) & 1u;
        if (qi_sub < 3 && blk_of(cur_bb, j) == my_own && cc <= qi_sub)
          kv = true;
        if (!kv) scf[e] = -1e30f;
      }
      float mloc = scf[0];
#pragma unroll
      for (int e = 1; e < 8; ++e) mloc = fmaxf(mloc, scf[e]);
      mloc = fmaxf(mloc, __shfl_xor_sync(~0ull, mloc, 16));
      const float mnew = fmaxf(m, mloc);
      const float alpha = __expf(m - mnew);
      float p[8], ls = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        p[e] = scf[e] <= -1e29f ? 0.f : __expf(scf[e] - mnew);
        ls += p[e];
      }
      ls += __shfl_xor_sync(~0ull, ls, 16);
      l = l * alpha + ls;
      m = mnew;
      uint32_t pp[4], po[4];
#pragma unroll
      for (int e2 = 0; e2 < 4; ++e2) {
        pp[e2] = (uint32_t)qw_f2bits<KVT>(p[2 * e2]) |
                 ((uint32_t)qw_f2bits<KVT>(p[2 * e2 + 1]) << 16);
        po[e2] = (uint32_t)__shfl_xor_sync(~0ull, (int)pp[e2], 16);
      }
      uint16_t ph[16];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const uint16_t mine = (e & 1) ? (uint16_t)(pp[e >> 1] >> 16)
                                      : (uint16_t)(pp[e >> 1] & 0xffffu);
        const uint16_t other = (e & 1) ? (uint16_t)(po[e >> 1] >> 16)
                                       : (uint16_t)(po[e >> 1] & 0xffffu);
        ph[2 * e] = hi ? other : mine;
        ph[2 * e + 1] = hi ? mine : other;
      }
      if (hi == 0) {
        ptile[w][r * 2 + 0] = make_uint4(
            (uint32_t)ph[0] | ((uint32_t)ph[1] << 16),
            (uint32_t)ph[2] | ((uint32_t)ph[3] << 16),
            (uint32_t)ph[4] | ((uint32_t)ph[5] << 16),
            (uint32_t)ph[6] | ((uint32_t)ph[7] << 16));
        ptile[w][r * 2 + 1] = make_uint4(
            (uint32_t)ph[8] | ((uint32_t)ph[9] << 16),
            (uint32_t)ph[10] | ((uint32_t)ph[11] << 16),
            (uint32_t)ph[12] | ((uint32_t)ph[13] << 16),
            (uint32_t)ph[14] | ((uint32_t)ph[15] << 16));
        alpha_s[16 * w + r] = alpha;
      }
    }
    qsa_lds_sync();
    float al[NQ];
    bool any_scale = false;
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
      al[i] = alpha_s[16 * i + r];
      any_scale |= (al[i] != 1.f);
    }
    if (__ballot_sync(~0ull, any_scale)) {
#pragma unroll
      for (int i = 0; i < NQ; ++i)
#pragma unroll
        for (int t = 0; t < 2; ++t)
#pragma unroll
          for (int e = 0; e < 8; ++e) O[i][t][e] *= al[i];
    }
#pragma unroll
    for (int i = 0; i < NQ; ++i) {
      const qw_shortx16 pf = qw_ld16((const uint16_t*)&ptile[i][0] + r * 16);
#pragma unroll
      for (int t = 0; t < 2; ++t)
        O[i][t] = qw_mma<KVT>(vf[t], pf, O[i][t]);
    }
  }

  if (w < NQ && hi == 0) smem.ep.l_s[16 * w + r] = l;
  __syncthreads();
  float* ostage = &smem.ep.ostage[w][0];
#pragma unroll
  for (int i = 0; i < NQ; ++i) {
    const float li = smem.ep.l_s[16 * i + r];
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        ostage[r * 32 + 16 * t + 2 * e + hi] = li > 0.f ? O[i][t][e] / li : 0.f;
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int rr = 4 * c + (lane >> 3), dq = 4 * (lane & 7);
      const int row = 16 * i + rr, qi = row >> 3, h = row & 7;
      const float4 v = *(const float4*)(ostage + rr * 32 + dq);
      if (out_bf16) {
        const int h_abs = kvh * 8 + h;
        const uint2 u = *reinterpret_cast<const uint2*>(
            qg_bf16 + (size_t)(tok0 + qi) * (2 * hq * dh) +
            (size_t)h_abs * 512 + 256 + 32 * w + dq);
        const uint16_t o0 = f2bf(v.x / (1.f + expf(-__uint_as_float((u.x & 0xFFFFu) << 16))));
        const uint16_t o1 = f2bf(v.y / (1.f + expf(-__uint_as_float(u.x & 0xFFFF0000u))));
        const uint16_t o2 = f2bf(v.z / (1.f + expf(-__uint_as_float((u.y & 0xFFFFu) << 16))));
        const uint16_t o3 = f2bf(v.w / (1.f + expf(-__uint_as_float(u.y & 0xFFFF0000u))));
        *reinterpret_cast<uint2*>(out_bf16 +
                                  ((size_t)(tok0 + qi) * hq + h_abs) * dh +
                                  32 * w + dq) =
            make_uint2((uint32_t)o0 | ((uint32_t)o1 << 16),
                       (uint32_t)o2 | ((uint32_t)o3 << 16));
      } else {
        float* dst = out + ((size_t)(tok0 + qi) * hq + kvh * 8 + h) * dh +
                     32 * w + dq;
        *(float4*)dst = v;
      }
    }
    __syncthreads();
  }
}

// --- MALL zone-split sparse QSA (G=1, 4-warp, zero extra arena memory) -------
// 长上下文 (>32K) 下单层 KV 超出 32 MiB Infinity Cache (MALL)，跨 query 组单遍扫描会反复冲刷
// LPDDR5X。按 (kvh, [blo, bhi)) 分区逐趟归并（默认 B_zone=4096 块 = 16 MiB/kvh，留出一半 MALL 给 Q/out）：每趟 KV 子区间
// 常驻 MALL；单 query 4-warp 直接读取升序 sel[q]（消除多 query 并集膨胀与归并开销），跨分区在
// FP32 d_attnb 上按 online softmax 精确原地合成。
template <class KVT = uint16_t>
__global__ void __launch_bounds__(256)
    k_qsa_zone_pack_q(const float* __restrict__ q_sparse,
                      uint16_t* __restrict__ q16, float2* __restrict__ ml_acc,
                      int nsparse, int hkv, int hq) {
  const int hqk = hq / hkv;
  const size_t tot4 = (size_t)nsparse * hq * 64;
  for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < tot4;
       idx += (size_t)gridDim.x * blockDim.x) {
    const float4 v = reinterpret_cast<const float4*>(q_sparse)[idx];
    const int d4 = (int)(idx & 63u);
    const size_t rh = idx >> 6;
    const int p = (int)(rh / (size_t)hq);
    const int hq_i = (int)(rh - (size_t)p * hq);
    const int kvh = hq_i / hqk, h = hq_i - kvh * hqk;
    const size_t dst_row = ((size_t)kvh * nsparse + p) * hqk + h;
    *reinterpret_cast<uint2*>(q16 + dst_row * 256 + d4 * 4) =
        make_uint2(qw_pack2<KVT>(v.x, v.y), qw_pack2<KVT>(v.z, v.w));
    if (d4 == 0) ml_acc[dst_row] = make_float2(-1e30f, 0.f);
  }
}

template <bool Paged = false, class KVT = uint16_t, int HQK = 8,
          bool LastZone = false>
__global__ void __launch_bounds__(128)
    k_qsa_wmma_zone(const uint16_t* __restrict__ q16,
                    const KVT* __restrict__ kc,
                    const uint16_t* __restrict__ vct,
                    float* __restrict__ out_sparse,
                    float2* __restrict__ ml_acc,
                    const int* __restrict__ sel_sparse, int first_abs,
                    int nsparse, int hkv, int hq, int kvh, int blo, int bhi,
                    int nb_max, const int* __restrict__ ptab = nullptr,
                    const uint16_t* __restrict__ qg_bf16 = nullptr,
                    uint16_t* __restrict__ out_bf16 = nullptr, int out_pad = 0) {
  (void)ptab;
  constexpr int dh = 256;
  const int qidx = (int)blockIdx.x;
  if (qidx >= nsparse) return;
  const int budget = g_index_budget_d;
  const int* qsel = sel_sparse + (size_t)qidx * budget;
  const int t_abs = first_abs + qidx, own = t_abs >> 2, rem = t_abs & 3;
  const int has_own_in_zone =
      (rem < 3 && own < nb_max && own >= blo && own < bhi) ? 1 : 0;

  __shared__ int s_bounds[2];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r = lane & 15,
            hi = lane >> 4;
  if (tid == 0) {
    int i0 = 0, i1 = 0;
    if (qsel[budget - 1] < blo) {
      i0 = budget;
      i1 = budget;
    } else if (qsel[0] < bhi) {
      int a = 0, b = budget;
      while (a < b) {
        const int mid = (a + b) >> 1;
        if (qsel[mid] < blo) a = mid + 1;
        else b = mid;
      }
      i0 = a;
      b = budget;
      while (a < b) {
        const int mid = (a + b) >> 1;
        if (qsel[mid] < bhi) a = mid + 1;
        else b = mid;
      }
      i1 = a;
    }
    s_bounds[0] = i0;
    s_bounds[1] = i1;
  }
  __syncthreads();
  const int i0 = s_bounds[0], i1 = s_bounds[1];
  const int count_b = (i1 - i0) + has_own_in_zone;
  if (count_b <= 0) {
    if constexpr (LastZone) {
      if (out_bf16) {
        __shared__ int s_has[HQK];
        if (tid < HQK) {
          const float2 old = ml_acc[((size_t)kvh * nsparse + qidx) * HQK + tid];
          s_has[tid] = old.y > 0.f ? 1 : 0;
        }
        __syncthreads();
#pragma unroll
        for (int idx = lane; idx < HQK * 16; idx += 32) {
          const int rr = idx >> 4, dq = (idx & 15) * 4;
          const int h_abs = kvh * HQK + rr;
          float4 v = s_has[rr]
                         ? *reinterpret_cast<const float4*>(
                               out_sparse + ((size_t)qidx * hq + h_abs) * dh +
                               64 * w + dq)
                         : make_float4(0.f, 0.f, 0.f, 0.f);
          const uint2 u = *reinterpret_cast<const uint2*>(
              qg_bf16 + (size_t)qidx * (2 * hq * dh) + (size_t)h_abs * 512 +
              256 + 64 * w + dq);
          const uint16_t o0 = f2bf(v.x / (1.f + expf(-__uint_as_float((u.x & 0xFFFFu) << 16))));
          const uint16_t o1 = f2bf(v.y / (1.f + expf(-__uint_as_float(u.x & 0xFFFF0000u))));
          const uint16_t o2 = f2bf(v.z / (1.f + expf(-__uint_as_float((u.y & 0xFFFFu) << 16))));
          const uint16_t o3 = f2bf(v.w / (1.f + expf(-__uint_as_float(u.y & 0xFFFF0000u))));
          *reinterpret_cast<uint2*>(out_bf16 + (size_t)qidx * (hq * dh + out_pad) +
                                    h_abs * dh + 64 * w + dq) =
              make_uint2((uint32_t)o0 | ((uint32_t)o1 << 16),
                         (uint32_t)o2 | ((uint32_t)o3 << 16));
        }
      }
    }
    return;
  }

  __shared__ union {
    uint16_t qstage[4][HQK * 64];
    float4 part[3][64];
    struct {
      float ostage[4][HQK * 64];
      float m_s[HQK], l_s[HQK], w_old_s[HQK], w_cur_s[HQK];
    } ep;
  } smem;
  __shared__ uint4 ptile[32];
  __shared__ float alpha_s[16];

  const uint16_t* qbase = q16 + ((size_t)kvh * nsparse + qidx) * (HQK * dh);
#pragma unroll
  for (int idx = lane; idx < HQK * 8; idx += 32) {
    const int rr = idx >> 3, dq = (idx & 7) * 8;
    *reinterpret_cast<uint4*>(&smem.qstage[w][rr * 64 + dq]) =
        *reinterpret_cast<const uint4*>(qbase + rr * dh + 64 * w + dq);
  }
  qsa_lds_sync();
  qw_shortx16 qf[4];
  const qw_shortx16 z16 = qw_zero16();
#pragma unroll
  for (int t = 0; t < 4; ++t)
    qf[t] = (r < HQK) ? qw_ld16(&smem.qstage[w][r * 64 + 16 * t]) : z16;
  qsa_lds_sync();

  qw_floatx8 O[4];
#pragma unroll
  for (int t = 0; t < 4; ++t)
#pragma unroll
    for (int e = 0; e < 8; ++e) O[t][e] = 0.f;
  float m = -1e30f, l = 0.f;

  const int nchunks = (count_b + 3) >> 2;
  auto fetch_chunk = [&](int c, uint4& bb, uint32_t& mm4) {
    const int off = 4 * c;
    uint32_t b4[4], m_pk = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int idx = i0 + off + j;
      if (idx < i1) {
        b4[j] = (uint32_t)qsel[idx];
        m_pk |= 0xFu << (4 * j);
      } else if (idx == i1 && has_own_in_zone) {
        b4[j] = (uint32_t)own;
        m_pk |= ((1u << (rem + 1)) - 1u) << (4 * j);
      } else {
        b4[j] = b4[0];
      }
    }
    bb = make_uint4(b4[0], b4[1], b4[2], b4[3]);
    mm4 = m_pk;
  };
  auto blk_of = [&](const uint4& bb, int j) -> int {
    return (int)(j == 0 ? bb.x : j == 1 ? bb.y : j == 2 ? bb.z : bb.w);
  };
  auto load_k = [&](const uint4& bb, qw_shortx16* kf) {
    int src = 4 * blk_of(bb, r >> 2) + (r & 3);
    if constexpr (Paged) src = kv_row(ptab, src);
    const KVT* krow = kc + ((size_t)src * hkv + kvh) * dh + w * 64;
#pragma unroll
    for (int t = 0; t < 4; ++t) kf[t] = qw_ld16(krow + 16 * t);
  };

  uint4 bb;
  uint32_t mm4;
  qw_shortx16 kf[4];
  fetch_chunk(0, bb, mm4);
  load_k(bb, kf);

#pragma unroll 1
  for (int c = 0; c < nchunks; ++c) {
    qw_floatx8 sc;
#pragma unroll
    for (int e = 0; e < 8; ++e) sc[e] = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) sc = qw_mma<KVT>(kf[t], qf[t], sc);
    if (w > 0) {
      smem.part[w - 1][lane * 2 + 0] =
          make_float4(sc[0], sc[1], sc[2], sc[3]);
      smem.part[w - 1][lane * 2 + 1] =
          make_float4(sc[4], sc[5], sc[6], sc[7]);
    }
    const uint32_t cur_mm4 = mm4;
    const uint4 cur_bb = bb;
    if (c + 1 < nchunks) {
      fetch_chunk(c + 1, bb, mm4);
      load_k(bb, kf);
    }
    qw_shortx16 vf[4];
    {
      int vbk[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int b = blk_of(cur_bb, j);
        if constexpr (Paged) b = ik_blk(ptab, b);
        vbk[j] = b;
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int d = 64 * w + 16 * t + r;
        short tmp[16];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint2 pk = *reinterpret_cast<const uint2*>(
              vct + (((size_t)vbk[j] * hkv + kvh) * dh + d) * 4);
          tmp[4 * j + 0] = (short)(pk.x & 0xFFFFu);
          tmp[4 * j + 1] = (short)(pk.x >> 16);
          tmp[4 * j + 2] = (short)(pk.y & 0xFFFFu);
          tmp[4 * j + 3] = (short)(pk.y >> 16);
        }
        memcpy(&vf[t], tmp, 32);
      }
    }
    qsa_lds_sync();
    if (w == 0) {
      float scf[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) scf[e] = sc[e];
#pragma unroll
      for (int wi = 0; wi < 3; ++wi) {
        const float4 a = smem.part[wi][lane * 2 + 0],
                     b = smem.part[wi][lane * 2 + 1];
        scf[0] += a.x; scf[1] += a.y; scf[2] += a.z; scf[3] += a.w;
        scf[4] += b.x; scf[5] += b.y; scf[6] += b.z; scf[7] += b.w;
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        scf[e] *= 0.0625f;
        const int j = e >> 1, cc = 2 * (e & 1) + hi;
        if (!((cur_mm4 >> (4 * j + cc)) & 1u)) scf[e] = -1e30f;
      }
      float mloc = scf[0];
#pragma unroll
      for (int e = 1; e < 8; ++e) mloc = fmaxf(mloc, scf[e]);
      mloc = fmaxf(mloc, __shfl_xor_sync(~0ull, mloc, 16));
      const float mnew = fmaxf(m, mloc), alpha = __expf(m - mnew);
      float p[8], ls = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        p[e] = scf[e] <= -1e29f ? 0.f : __expf(scf[e] - mnew);
        ls += p[e];
      }
      ls += __shfl_xor_sync(~0ull, ls, 16);
      l = l * alpha + ls;
      m = mnew;
      uint32_t pp[4], po[4];
#pragma unroll
      for (int e2 = 0; e2 < 4; ++e2) {
        pp[e2] = (uint32_t)qw_f2bits<KVT>(p[2 * e2]) |
                 ((uint32_t)qw_f2bits<KVT>(p[2 * e2 + 1]) << 16);
        po[e2] = (uint32_t)__shfl_xor_sync(~0ull, (int)pp[e2], 16);
      }
      uint16_t ph[16];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const uint16_t mine = (e & 1) ? (uint16_t)(pp[e >> 1] >> 16)
                                      : (uint16_t)(pp[e >> 1] & 0xffffu);
        const uint16_t other = (e & 1) ? (uint16_t)(po[e >> 1] >> 16)
                                       : (uint16_t)(po[e >> 1] & 0xffffu);
        ph[2 * e] = hi ? other : mine;
        ph[2 * e + 1] = hi ? mine : other;
      }
      if (hi == 0) {
        ptile[r * 2 + 0] = make_uint4(
            (uint32_t)ph[0] | ((uint32_t)ph[1] << 16),
            (uint32_t)ph[2] | ((uint32_t)ph[3] << 16),
            (uint32_t)ph[4] | ((uint32_t)ph[5] << 16),
            (uint32_t)ph[6] | ((uint32_t)ph[7] << 16));
        ptile[r * 2 + 1] = make_uint4(
            (uint32_t)ph[8] | ((uint32_t)ph[9] << 16),
            (uint32_t)ph[10] | ((uint32_t)ph[11] << 16),
            (uint32_t)ph[12] | ((uint32_t)ph[13] << 16),
            (uint32_t)ph[14] | ((uint32_t)ph[15] << 16));
        alpha_s[r] = alpha;
      }
    }
    qsa_lds_sync();
    const float al = alpha_s[r];
    if (__ballot_sync(~0ull, al != 1.f)) {
#pragma unroll
      for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) O[t][e] *= al;
    }
    const qw_shortx16 pf = qw_ld16((const uint16_t*)&ptile[0] + r * 16);
#pragma unroll
    for (int t = 0; t < 4; ++t) O[t] = qw_mma<KVT>(vf[t], pf, O[t]);
  }

  if (w == 0 && hi == 0 && r < HQK) {
    smem.ep.m_s[r] = m;
    smem.ep.l_s[r] = l;
  }
  __syncthreads();
  if (tid < HQK) {
    const float m_cur = smem.ep.m_s[tid], l_cur = smem.ep.l_s[tid];
    if (l_cur > 0.f) {
      float2* mlp = ml_acc + ((size_t)kvh * nsparse + qidx) * HQK + tid;
      const float2 old = *mlp;
      if (old.y <= 0.f) {
        smem.ep.w_old_s[tid] = 0.f;
        smem.ep.w_cur_s[tid] = 1.f / l_cur;
        *mlp = make_float2(m_cur, l_cur);
      } else {
        const float m_new = fmaxf(old.x, m_cur);
        const float a_old = __expf(old.x - m_new);
        const float a_cur = __expf(m_cur - m_new);
        const float l_new = old.y * a_old + l_cur * a_cur;
        const float inv_l = 1.f / l_new;
        smem.ep.w_old_s[tid] = (old.y * a_old) * inv_l;
        smem.ep.w_cur_s[tid] = a_cur * inv_l;
        *mlp = make_float2(m_new, l_new);
      }
    } else {
      const float2 old = ml_acc[((size_t)kvh * nsparse + qidx) * HQK + tid];
      smem.ep.w_old_s[tid] = old.y > 0.f ? -1.f : -2.f;
      smem.ep.w_cur_s[tid] = 0.f;
    }
  }
  __syncthreads();
  if (r < HQK) {
    const float wc = smem.ep.w_cur_s[r];
#pragma unroll
    for (int t = 0; t < 4; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        smem.ep.ostage[w][r * 64 + 16 * t + 2 * e + hi] = O[t][e] * wc;
  }
  __syncthreads();
#pragma unroll
  for (int idx = lane; idx < HQK * 16; idx += 32) {
    const int rr = idx >> 4, dq = (idx & 15) * 4;
    const float wo = smem.ep.w_old_s[rr];
    const int h_abs = kvh * HQK + rr;
    if constexpr (LastZone) {
      if (out_bf16) {
        float4 cur_v;
        if (wo >= 0.f) {
          cur_v = *reinterpret_cast<const float4*>(&smem.ep.ostage[w][rr * 64 + dq]);
          if (wo > 0.f) {
            const float4 old_v = *reinterpret_cast<const float4*>(
                out_sparse + ((size_t)qidx * hq + h_abs) * dh + 64 * w + dq);
            cur_v.x = fmaf(wo, old_v.x, cur_v.x);
            cur_v.y = fmaf(wo, old_v.y, cur_v.y);
            cur_v.z = fmaf(wo, old_v.z, cur_v.z);
            cur_v.w = fmaf(wo, old_v.w, cur_v.w);
          }
        } else if (wo > -1.5f) {
          cur_v = *reinterpret_cast<const float4*>(
              out_sparse + ((size_t)qidx * hq + h_abs) * dh + 64 * w + dq);
        } else {
          cur_v = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        const uint2 u = *reinterpret_cast<const uint2*>(
            qg_bf16 + (size_t)qidx * (2 * hq * dh) + (size_t)h_abs * 512 +
            256 + 64 * w + dq);
        const uint16_t o0 = f2bf(cur_v.x / (1.f + expf(-__uint_as_float((u.x & 0xFFFFu) << 16))));
        const uint16_t o1 = f2bf(cur_v.y / (1.f + expf(-__uint_as_float(u.x & 0xFFFF0000u))));
        const uint16_t o2 = f2bf(cur_v.z / (1.f + expf(-__uint_as_float((u.y & 0xFFFFu) << 16))));
        const uint16_t o3 = f2bf(cur_v.w / (1.f + expf(-__uint_as_float(u.y & 0xFFFF0000u))));
        *reinterpret_cast<uint2*>(out_bf16 + (size_t)qidx * (hq * dh + out_pad) +
                                  h_abs * dh + 64 * w + dq) =
            make_uint2((uint32_t)o0 | ((uint32_t)o1 << 16),
                       (uint32_t)o2 | ((uint32_t)o3 << 16));
        continue;
      }
    }
    if (wo >= 0.f) {
      float4* dst = reinterpret_cast<float4*>(
          out_sparse + ((size_t)qidx * hq + h_abs) * dh + 64 * w + dq);
      float4 cur_v =
          *reinterpret_cast<const float4*>(&smem.ep.ostage[w][rr * 64 + dq]);
      if (wo > 0.f) {
        const float4 old_v = *dst;
        cur_v.x = fmaf(wo, old_v.x, cur_v.x);
        cur_v.y = fmaf(wo, old_v.y, cur_v.y);
        cur_v.z = fmaf(wo, old_v.z, cur_v.z);
        cur_v.w = fmaf(wo, old_v.w, cur_v.w);
      }
      *dst = cur_v;
    }
  }
}

// 2-query-per-block zoned union WMMA attention for HQK == 8 (hq/hkv == 8):
// fills all 16 M-rows of WMMA (rows 0..7 = q0, rows 8..15 = q1), merges both
// tokens' sorted selected-block slices in [blo, bhi) inside LDS to share K/V
// loads, and optionally fuses sigmoid output gate -> bf16 on the final zone.
template <bool Paged = false, class KVT = uint16_t, bool LastZone = false>
__global__ void __launch_bounds__(128)
    k_qsa_wmma_zone_u2(const uint16_t* __restrict__ q16,
                       const KVT* __restrict__ kc,
                       const uint16_t* __restrict__ vct,
                       float* __restrict__ out_sparse,
                       float2* __restrict__ ml_acc,
                       const int* __restrict__ sel_sparse, int first_abs,
                       int nsparse, int hkv, int hq, int kvh, int blo, int bhi,
                       int nb_max, const int* __restrict__ ptab = nullptr,
                       const uint16_t* __restrict__ qg_bf16 = nullptr,
                       uint16_t* __restrict__ out_bf16 = nullptr) {
  (void)ptab;
  constexpr int dh = 256;
  constexpr int HQK = 8;
  const int g = (int)blockIdx.x;
  const int q0 = 2 * g;
  if (q0 >= nsparse) return;
  const int q1 = q0 + 1;
  const bool has_q1 = q1 < nsparse;

  const int* qsel0 = sel_sparse + (size_t)q0 * 512;
  const int* qsel1 = has_q1 ? (sel_sparse + (size_t)q1 * 512) : nullptr;
  const int t0_abs = first_abs + q0, own0 = t0_abs >> 2, rem0 = t0_abs & 3;
  const int has_own0 =
      (rem0 < 3 && own0 < nb_max && own0 >= blo && own0 < bhi) ? 1 : 0;
  const int t1_abs = first_abs + q1, own1 = t1_abs >> 2, rem1 = t1_abs & 3;
  const int has_own1 =
      (has_q1 && rem1 < 3 && own1 < nb_max && own1 >= blo && own1 < bhi) ? 1 : 0;

  __shared__ int s_bounds[5];  // i0_0, i1_0, i0_1, i1_1, nu
  // Total LDS ~9.0 KiB (same occupancy class as 1-tok k_qsa_wmma_zone: 6-7
  // CTAs/CU): qstage (8 KiB) runs first and is dead before work/merge; work
  // holds ublk+umsk+part (8.2 KiB); epilogue reuses 8 KiB ostage in 2 passes.
  __shared__ union {
    uint16_t qstage[4][16 * 64];  // 8,192 B
    struct {
      int ublk[1028];       // 4,112 B
      uint8_t umsk[1028];   // 1,028 B (low 4b: q0, high 4b: q1)
      float4 part[3][64];   // 3,072 B
    } work;                 // 8,212 B
    struct {
      float ostage[4][8 * 64];  // 8,192 B (one 8-head query pass at a time)
      float m_s[16], l_s[16], w_old_s[16], w_cur_s[16];
    } ep;                   // 8,448 B
  } smem;
  __shared__ uint4 ptile[32];
  __shared__ float alpha_s[16];

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, r = lane & 15,
            hi = lane >> 4;

  auto bsearch_zone = [&](const int* qs, int& oi0, int& oi1) {
    int i0 = 0, i1 = 0;
    if (qs[511] < blo) {
      i0 = 512;
      i1 = 512;
    } else if (qs[0] < bhi) {
      int a = 0, b = 512;
      while (a < b) {
        const int mid = (a + b) >> 1;
        if (qs[mid] < blo) a = mid + 1;
        else b = mid;
      }
      i0 = a;
      b = 512;
      while (a < b) {
        const int mid = (a + b) >> 1;
        if (qs[mid] < bhi) a = mid + 1;
        else b = mid;
      }
      i1 = a;
    }
    oi0 = i0;
    oi1 = i1;
  };
  if (tid == 0) {
    int i0, i1;
    bsearch_zone(qsel0, i0, i1);
    s_bounds[0] = i0;
    s_bounds[1] = i1;
  } else if (tid == 1) {
    int i0 = 0, i1 = 0;
    if (has_q1) bsearch_zone(qsel1, i0, i1);
    s_bounds[2] = i0;
    s_bounds[3] = i1;
  }
  __syncthreads();
  const int i0_0 = s_bounds[0], i1_0 = s_bounds[1];
  const int i0_1 = s_bounds[2], i1_1 = s_bounds[3];
  const int n0_raw = i1_0 - i0_0, n1_raw = i1_1 - i0_1;
  const int n0 = n0_raw + has_own0;
  const int n1 = n1_raw + has_own1;

  if (n0 == 0 && n1 == 0) {
    if constexpr (LastZone) {
      if (out_bf16) {
        __shared__ int s_has[16];
        if (tid < 16) {
          const int qi_loc = tid >> 3, h_loc = tid & 7;
          if (qi_loc == 0 || has_q1) {
            const float2 old =
                ml_acc[((size_t)kvh * nsparse + (q0 + qi_loc)) * HQK + h_loc];
            s_has[tid] = old.y > 0.f ? 1 : 0;
          } else {
            s_has[tid] = 0;
          }
        }
        __syncthreads();
#pragma unroll
        for (int idx = lane; idx < 16 * 16; idx += 32) {
          const int rr = idx >> 4, dq = (idx & 15) * 4;
          const int qi_loc = rr >> 3, h_loc = rr & 7;
          if (qi_loc == 1 && !has_q1) continue;
          const int qidx = q0 + qi_loc;
          const int h_abs = kvh * HQK + h_loc;
          float4 v = s_has[rr]
                         ? *reinterpret_cast<const float4*>(
                               out_sparse + ((size_t)qidx * hq + h_abs) * dh +
                               64 * w + dq)
                         : make_float4(0.f, 0.f, 0.f, 0.f);
          const uint2 u = *reinterpret_cast<const uint2*>(
              qg_bf16 + (size_t)qidx * (2 * hq * dh) + (size_t)h_abs * 512 +
              256 + 64 * w + dq);
          const uint16_t o0 = f2bf(v.x / (1.f + expf(-__uint_as_float((u.x & 0xFFFFu) << 16))));
          const uint16_t o1 = f2bf(v.y / (1.f + expf(-__uint_as_float(u.x & 0xFFFF0000u))));
          const uint16_t o2 = f2bf(v.z / (1.f + expf(-__uint_as_float((u.y & 0xFFFFu) << 16))));
          const uint16_t o3 = f2bf(v.w / (1.f + expf(-__uint_as_float(u.y & 0xFFFF0000u))));
          *reinterpret_cast<uint2*>(out_bf16 +
                                    ((size_t)qidx * hq + h_abs) * dh +
                                    64 * w + dq) =
              make_uint2((uint32_t)o0 | ((uint32_t)o1 << 16),
                         (uint32_t)o2 | ((uint32_t)o3 << 16));
        }
      }
    }
    return;
  }

  // Stage Q into qstage FIRST (8 KiB), load qf[4] into regs, then reuse LDS
  // for ublk + umsk + part (8.2 KiB).
  const uint16_t* qbase0 = q16 + ((size_t)kvh * nsparse + q0) * (HQK * dh);
  const uint16_t* qbase1 =
      has_q1 ? (q16 + ((size_t)kvh * nsparse + q1) * (HQK * dh)) : nullptr;
#pragma unroll
  for (int idx = lane; idx < 16 * 8; idx += 32) {
    const int rr = idx >> 3, dq = (idx & 7) * 8;
    uint4 vq = make_uint4(0u, 0u, 0u, 0u);
    if (rr < 8) {
      vq = *reinterpret_cast<const uint4*>(qbase0 + rr * dh + 64 * w + dq);
    } else if (has_q1) {
      vq = *reinterpret_cast<const uint4*>(qbase1 + (rr - 8) * dh + 64 * w + dq);
    }
    *reinterpret_cast<uint4*>(&smem.qstage[w][rr * 64 + dq]) = vq;
  }
  qsa_lds_sync();
  qw_shortx16 qf[4];
#pragma unroll
  for (int t = 0; t < 4; ++t)
    qf[t] = qw_ld16(&smem.qstage[w][r * 64 + 16 * t]);
  qsa_lds_sync();

  if (tid == 0) {
    int a = 0, b = 0, nu = 0;
    const uint8_t m0_own = (uint8_t)((1u << (rem0 + 1)) - 1u);
    const uint8_t m1_own = (uint8_t)((1u << (rem1 + 1)) - 1u);
    auto get0 = [&](int k, int& bk, uint8_t& mk) {
      if (k < n0_raw) { bk = qsel0[i0_0 + k]; mk = 0xFu; }
      else { bk = own0; mk = m0_own; }
    };
    auto get1 = [&](int k, int& bk, uint8_t& mk) {
      if (k < n1_raw) { bk = qsel1[i0_1 + k]; mk = 0xFu; }
      else { bk = own1; mk = m1_own; }
    };
    int ba = 0, bb_v = 0;
    uint8_t ma = 0, mb = 0;
    if (a < n0) get0(a, ba, ma);
    if (b < n1) get1(b, bb_v, mb);
    while (a < n0 && b < n1) {
      if (ba < bb_v) {
        smem.work.ublk[nu] = ba;
        smem.work.umsk[nu] = ma;
        ++a;
        if (a < n0) get0(a, ba, ma);
      } else if (bb_v < ba) {
        smem.work.ublk[nu] = bb_v;
        smem.work.umsk[nu] = (uint8_t)(mb << 4);
        ++b;
        if (b < n1) get1(b, bb_v, mb);
      } else {
        smem.work.ublk[nu] = ba;
        smem.work.umsk[nu] = (uint8_t)(ma | (mb << 4));
        ++a;
        ++b;
        if (a < n0) get0(a, ba, ma);
        if (b < n1) get1(b, bb_v, mb);
      }
      ++nu;
    }
    while (a < n0) {
      smem.work.ublk[nu] = ba;
      smem.work.umsk[nu] = ma;
      ++a;
      ++nu;
      if (a < n0) get0(a, ba, ma);
    }
    while (b < n1) {
      smem.work.ublk[nu] = bb_v;
      smem.work.umsk[nu] = (uint8_t)(mb << 4);
      ++b;
      ++nu;
      if (b < n1) get1(b, bb_v, mb);
    }
    const int nu_pad = (nu + 3) & ~3;
    const int pad_b = nu > 0 ? smem.work.ublk[0] : 0;
    for (int k = nu; k < nu_pad; ++k) {
      smem.work.ublk[k] = pad_b;
      smem.work.umsk[k] = 0u;
    }
    s_bounds[4] = nu;
  }
  qsa_lds_sync();
  const int nu = s_bounds[4];

  qw_floatx8 O[4];
#pragma unroll
  for (int t = 0; t < 4; ++t)
#pragma unroll
    for (int e = 0; e < 8; ++e) O[t][e] = 0.f;
  float m = -1e30f, l = 0.f;

  const int nchunks = (nu + 3) >> 2;
  auto fetch_chunk = [&](int c, uint4& bb, uint32_t& umsk4) {
    bb = *reinterpret_cast<const uint4*>(&smem.work.ublk[4 * c]);
    umsk4 = *reinterpret_cast<const uint32_t*>(&smem.work.umsk[4 * c]);
  };
  auto blk_of = [&](const uint4& bb, int j) -> int {
    return (int)(j == 0 ? bb.x : j == 1 ? bb.y : j == 2 ? bb.z : bb.w);
  };
  auto load_k = [&](const uint4& bb, qw_shortx16* kf) {
    int src = 4 * blk_of(bb, r >> 2) + (r & 3);
    if constexpr (Paged) src = kv_row(ptab, src);
    const KVT* krow = kc + ((size_t)src * hkv + kvh) * dh + w * 64;
#pragma unroll
    for (int t = 0; t < 4; ++t) kf[t] = qw_ld16(krow + 16 * t);
  };

  uint4 bb;
  uint32_t umsk4;
  qw_shortx16 kf[4];
  fetch_chunk(0, bb, umsk4);
  load_k(bb, kf);

#pragma unroll 1
  for (int c = 0; c < nchunks; ++c) {
    qw_floatx8 sc;
#pragma unroll
    for (int e = 0; e < 8; ++e) sc[e] = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t) sc = qw_mma<KVT>(kf[t], qf[t], sc);
    if (w > 0) {
      smem.work.part[w - 1][lane * 2 + 0] =
          make_float4(sc[0], sc[1], sc[2], sc[3]);
      smem.work.part[w - 1][lane * 2 + 1] =
          make_float4(sc[4], sc[5], sc[6], sc[7]);
    }
    const uint32_t cur_umsk = umsk4;
    const uint4 cur_bb = bb;
    if (c + 1 < nchunks) {
      fetch_chunk(c + 1, bb, umsk4);
      load_k(bb, kf);
    }
    qw_shortx16 vf[4];
    {
      int vbk[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int b = blk_of(cur_bb, j);
        if constexpr (Paged) b = ik_blk(ptab, b);
        vbk[j] = b;
      }
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int d = 64 * w + 16 * t + r;
        uint2* dst = reinterpret_cast<uint2*>(&vf[t]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          dst[j] = *reinterpret_cast<const uint2*>(
              vct + (((size_t)vbk[j] * hkv + kvh) * dh + d) * 4);
        }
      }
    }
    qsa_lds_sync();
    if (w == 0) {
      float scf[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) scf[e] = sc[e];
#pragma unroll
      for (int wi = 0; wi < 3; ++wi) {
        const float4 a = smem.work.part[wi][lane * 2 + 0],
                     b = smem.work.part[wi][lane * 2 + 1];
        scf[0] += a.x; scf[1] += a.y; scf[2] += a.z; scf[3] += a.w;
        scf[4] += b.x; scf[5] += b.y; scf[6] += b.z; scf[7] += b.w;
      }
      const int nib = (r >= 8) ? 4 : 0;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        scf[e] *= 0.0625f;
        const int j = e >> 1, cc = 2 * (e & 1) + hi;
        const uint32_t m_blk = (cur_umsk >> (8 * j + nib)) & 0xFu;
        if (!((m_blk >> cc) & 1u)) scf[e] = -1e30f;
      }
      float mloc = scf[0];
#pragma unroll
      for (int e = 1; e < 8; ++e) mloc = fmaxf(mloc, scf[e]);
      mloc = fmaxf(mloc, __shfl_xor_sync(~0ull, mloc, 16));
      const float mnew = fmaxf(m, mloc), alpha = __expf(m - mnew);
      float p[8], ls = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        p[e] = scf[e] <= -1e29f ? 0.f : __expf(scf[e] - mnew);
        ls += p[e];
      }
      ls += __shfl_xor_sync(~0ull, ls, 16);
      l = l * alpha + ls;
      m = mnew;
      uint32_t pp[4], po[4];
#pragma unroll
      for (int e2 = 0; e2 < 4; ++e2) {
        pp[e2] = (uint32_t)qw_f2bits<KVT>(p[2 * e2]) |
                 ((uint32_t)qw_f2bits<KVT>(p[2 * e2 + 1]) << 16);
        po[e2] = (uint32_t)__shfl_xor_sync(~0ull, (int)pp[e2], 16);
      }
      if (hi == 0) {
        ptile[r * 2 + 0] = make_uint4(
            (pp[0] & 0xFFFFu) | ((po[0] & 0xFFFFu) << 16),
            (pp[0] >> 16) | (po[0] & 0xFFFF0000u),
            (pp[1] & 0xFFFFu) | ((po[1] & 0xFFFFu) << 16),
            (pp[1] >> 16) | (po[1] & 0xFFFF0000u));
        ptile[r * 2 + 1] = make_uint4(
            (pp[2] & 0xFFFFu) | ((po[2] & 0xFFFFu) << 16),
            (pp[2] >> 16) | (po[2] & 0xFFFF0000u),
            (pp[3] & 0xFFFFu) | ((po[3] & 0xFFFFu) << 16),
            (pp[3] >> 16) | (po[3] & 0xFFFF0000u));
        alpha_s[r] = alpha;
      }
    }
    qsa_lds_sync();
    const float al = alpha_s[r];
    if (__ballot_sync(~0ull, al != 1.f)) {
#pragma unroll
      for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) O[t][e] *= al;
    }
    const qw_shortx16 pf = qw_ld16((const uint16_t*)&ptile[0] + r * 16);
#pragma unroll
    for (int t = 0; t < 4; ++t) O[t] = qw_mma<KVT>(vf[t], pf, O[t]);
  }

  qsa_lds_sync();
  if (w == 0 && hi == 0) {
    smem.ep.m_s[r] = m;
    smem.ep.l_s[r] = l;
  }
  __syncthreads();
  if (tid < 16) {
    const int qi_loc = tid >> 3, h_loc = tid & 7;
    if (qi_loc == 0 || has_q1) {
      const float m_cur = smem.ep.m_s[tid], l_cur = smem.ep.l_s[tid];
      float2* mlp =
          ml_acc + ((size_t)kvh * nsparse + (q0 + qi_loc)) * HQK + h_loc;
      const float2 old = *mlp;
      if (l_cur > 0.f) {
        if (old.y <= 0.f) {
          smem.ep.w_old_s[tid] = 0.f;
          smem.ep.w_cur_s[tid] = 1.f / l_cur;
          *mlp = make_float2(m_cur, l_cur);
        } else {
          const float m_new = fmaxf(old.x, m_cur);
          const float a_old = __expf(old.x - m_new);
          const float a_cur = __expf(m_cur - m_new);
          const float l_new = old.y * a_old + l_cur * a_cur;
          const float inv_l = 1.f / l_new;
          smem.ep.w_old_s[tid] = (old.y * a_old) * inv_l;
          smem.ep.w_cur_s[tid] = a_cur * inv_l;
          *mlp = make_float2(m_new, l_new);
        }
      } else {
        smem.ep.w_old_s[tid] = old.y > 0.f ? -1.f : -2.f;
        smem.ep.w_cur_s[tid] = 0.f;
      }
    } else {
      smem.ep.w_old_s[tid] = -2.f;
      smem.ep.w_cur_s[tid] = 0.f;
    }
  }
  __syncthreads();
  // 2-pass epilogue using 8 KiB ostage[4][8*64] (qi_pass=0: q0, qi_pass=1: q1)
#pragma unroll
  for (int qi_pass = 0; qi_pass < 2; ++qi_pass) {
    if (qi_pass == 1 && !has_q1) break;
    if ((r >> 3) == qi_pass) {
      const float wc = smem.ep.w_cur_s[r];
      const int h_loc = r & 7;
#pragma unroll
      for (int t = 0; t < 4; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          smem.ep.ostage[w][h_loc * 64 + 16 * t + 2 * e + hi] = O[t][e] * wc;
    }
    qsa_lds_sync();
    const int qidx = q0 + qi_pass;
#pragma unroll
    for (int idx = lane; idx < 8 * 16; idx += 32) {
      const int h_loc = idx >> 4, dq = (idx & 15) * 4;
      const float wo = smem.ep.w_old_s[qi_pass * 8 + h_loc];
      const int h_abs = kvh * HQK + h_loc;
      if constexpr (LastZone) {
        if (out_bf16) {
          float4 cur_v;
          if (wo >= 0.f) {
            cur_v = *reinterpret_cast<const float4*>(&smem.ep.ostage[w][h_loc * 64 + dq]);
            if (wo > 0.f) {
              const float4 old_v = *reinterpret_cast<const float4*>(
                  out_sparse + ((size_t)qidx * hq + h_abs) * dh + 64 * w + dq);
              cur_v.x = fmaf(wo, old_v.x, cur_v.x);
              cur_v.y = fmaf(wo, old_v.y, cur_v.y);
              cur_v.z = fmaf(wo, old_v.z, cur_v.z);
              cur_v.w = fmaf(wo, old_v.w, cur_v.w);
            }
          } else if (wo > -1.5f) {
            cur_v = *reinterpret_cast<const float4*>(
                out_sparse + ((size_t)qidx * hq + h_abs) * dh + 64 * w + dq);
          } else {
            cur_v = make_float4(0.f, 0.f, 0.f, 0.f);
          }
          const uint2 u = *reinterpret_cast<const uint2*>(
              qg_bf16 + (size_t)qidx * (2 * hq * dh) + (size_t)h_abs * 512 +
              256 + 64 * w + dq);
          const uint16_t o0 = f2bf(cur_v.x / (1.f + expf(-__uint_as_float((u.x & 0xFFFFu) << 16))));
          const uint16_t o1 = f2bf(cur_v.y / (1.f + expf(-__uint_as_float(u.x & 0xFFFF0000u))));
          const uint16_t o2 = f2bf(cur_v.z / (1.f + expf(-__uint_as_float((u.y & 0xFFFFu) << 16))));
          const uint16_t o3 = f2bf(cur_v.w / (1.f + expf(-__uint_as_float(u.y & 0xFFFF0000u))));
          *reinterpret_cast<uint2*>(out_bf16 +
                                    ((size_t)qidx * hq + h_abs) * dh +
                                    64 * w + dq) =
              make_uint2((uint32_t)o0 | ((uint32_t)o1 << 16),
                         (uint32_t)o2 | ((uint32_t)o3 << 16));
          continue;
        }
      }
      if (wo >= 0.f) {
        float4* dst = reinterpret_cast<float4*>(
            out_sparse + ((size_t)qidx * hq + h_abs) * dh + 64 * w + dq);
        float4 cur_v =
            *reinterpret_cast<const float4*>(&smem.ep.ostage[w][h_loc * 64 + dq]);
        if (wo > 0.f) {
          const float4 old_v = *dst;
          cur_v.x = fmaf(wo, old_v.x, cur_v.x);
          cur_v.y = fmaf(wo, old_v.y, cur_v.y);
          cur_v.z = fmaf(wo, old_v.z, cur_v.z);
          cur_v.w = fmaf(wo, old_v.w, cur_v.w);
        }
        *dst = cur_v;
      }
    }
    if (qi_pass == 0 && has_q1) qsa_lds_sync();
  }
}

// forward decls (defined below main model code)
template <bool Rope = false, class TQ = float>
__global__ void k_qsa_qsplit(const TQ* __restrict__ qg, const float* __restrict__ qnw,
                             float* __restrict__ qs, float* __restrict__ gs, int dh,
                             float eps, int rope_base = 0,
                             const float2* __restrict__ ropecs = nullptr);
template <bool Bf16 = false>
__global__ void k_qsa_kprep(const float* __restrict__ kb, const float* __restrict__ knw,
                            float* __restrict__ kout, uint16_t* __restrict__ kc,
                            float eps, int rope_base,
                            const float2* __restrict__ ropecs,
                            const int* __restrict__ dvb = nullptr);
__global__ void k_axpy_sg(float* __restrict__ acc, const float* __restrict__ y,
                          const float* __restrict__ sg, int n, int total);
// out[i] = acc[i] + sigmoid(sg[i/n]) * y[i] (same expression as k_axpy_sg).
__global__ void k_axpy_sg_out(const float* __restrict__ acc, const float* __restrict__ y,
                              const float* __restrict__ sg, float* __restrict__ out,
                              int n, int total);

// [gemm-wmma-begin]
// --- k_gemm_wmma: self-written bf16 WMMA dense GEMM (Phase 3g) --------------
// Y[P,N] f32 = X[P,K]bf16 * W[N,K]bf16^T, all row-major (ld K, K, N), fp32
// accum. WMMA "A" operand = X rows (K-contig), "B" operand = W rows (K-contig)
// — a B fragment for output column n is exactly W[n][k0..k0+15], so no
// transpose exists anywhere; the epilogue walks lane-contiguous n (coalesced).
// Fragment layouts are the hardware ones documented above k_qsa_wmma.
// Block tile BM(tokens) x BP(weights), NT threads = (NT/32) warps as MW x PW,
// warp owns WM x WP 16x16 frags, K stepped by KST, LDS double buffer:
//   - X tile row-major, row stride KST+8; A-fragment lanes use a dummy-row
//     assignment so every 8-lane LDS phase touches 8 distinct banks
//     (probe-calibrated conflict-free; naive clamp-to-row-0 costs 1 extra
//     phase per ds_load_b128).
//   - W tile grouped in 8-row regions, region stride 8*(KST+8)+8: B-fragment
//     loads are one ds_load_b128 each, broadcast-friendly, conflict-free.
//   - Unconditional global->reg->LDS staging (tail K-step index clamped to
//     ksteps-1, recomputed into a dead buffer): conditional staging makes the
//     allocator spill the staging registers to scratch, exposing full DRAM
//     latency in the main loop (the single biggest perf bug found in the
//     prototype, tools/wmma_gemm_proto.cu).
//   - gwmma_sync(): __syncthreads() also emits buffer_gl0_inv on gfx11,
//     draining the memory pipeline every K-step; inputs are read-only, so
//     only the lgkmcnt/vscnt drains are needed.
//   - Grouped-M CTA swizzle (gm) for L2 reuse.
// P tail: staging rows clamp to row P-1 (duplicate compute, discarded) and
// the epilogue is predicated, so any P works. N tail: W staging rows clamp to
// row N-1 the same way and the epilogue is already n < N predicated, so any N
// works (the last BP tile just wastes some compute). Hard requirement (host-
// checked, like the MoE kernels below): K % KST == 0 — no runtime guards in
// the unrolled loops (they defeat unrolling and spill the accumulators to
// scratch).
// Measured on gfx1151 (proto, median of 20, vs hipBLASLt ~23-32 TFLOPS):
// N=2560 K=6144 ~24.5 TFLOPS (d3 cfg 512t w2x8 f4x2, gm=16);
// N=6144/10240/12288 K=2560 ~37.4-37.9 TFLOPS (d9 cfg 256t w2x4 f4x4, gm=4).
#ifndef QWENOX_ENGINE_KERNELS_H
__device__ __forceinline__ void gwmma_sync() {
  __asm__ volatile(
      "s_waitcnt lgkmcnt(0)\n\t"
      "s_waitcnt_vscnt null, 0x0\n\t"
      "s_barrier" ::
          : "memory");
}
#endif
// Same as f2bf/bf2f at the top of this file; repeated inside the markers so
// the sed-extracted tools/gemm_wmma_kernel.inc stays self-contained.
__device__ __forceinline__ uint16_t gw_f2bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float gw_bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// Epi == 2 (B2-2 免 Rhat 落盘): A 是未归一化的 R bf16 [P][4d]，staging 时用
// 与 k_rmsnorm_zc_grouped_bf16 / k_gr_scatter_norm_inj_bf16 逐字相同的表达式
// ((R*inv)*wn 再舍 bf16) 现场归一化，inv 取 Sc[p*4+b]、wn = 1+Hw[k] —— A tile
// 与被取代的 Rhat 逐 bit 一致。
__device__ __forceinline__ uint4 gw_stage_normA(const uint16_t* p, int arow,
                                                int k0, int d,
                                                const float* __restrict__ Sc,
                                                const float* __restrict__ Hw) {
  uint4 raw = *(const uint4*)p;
  const float s = __ldg(Sc + (size_t)arow * 4 + k0 / d);
  const uint16_t* r16 = (const uint16_t*)&raw;
  uint16_t o[8];
#pragma unroll
  for (int i = 0; i < 8; i++)
    o[i] = gw_f2bf((gw_bf2f(r16[i]) * s) * (1.f + __ldg(Hw + k0 + i)));
  uint4 r;
  memcpy(&r, o, 16);
  return r;
}

// Epi == 1: HC mix-up + combine fusion (replaces the (10240,320) G GEMM plus
// k_gr_combine_b_hc_bf16). W is the [4*d, K] input_mix_weight_up, logically
// permuted at staging time so logical column r maps to W row
//   ((r >> 4) & 3) * d + (r >> 6) * 16 + (r & 15),  d = N / 4,
// i.e. the WP=4 fragments of a warp are the 4 branches of the same 16
// channels, and one lane holds all 4 gates of its channel for 8 tokens. The
// epilogue then does exactly what the combine kernel did (same ops, same
// branch order): x = sum_b sigmoid(G_b) * Rhat_b / 4, fp32 to Y[P,d] and bf16
// to Yb. Only the column->block assignment changes, not the K accumulation,
// so G and x are bit-identical to the unfused pair. Requires WP == 4,
// PW * 64 == BP and N % BP == 0 (host-checked); G never touches DRAM.
// PF (aggr 10-05): global->register prefetch depth. PF=2 keeps two register
// stage sets so the loads for step ks+2 are in flight during compute(ks) and
// compute(ks+1): ~2 compute stages of latency cover for the L2-miss-heavy
// shapes (o_proj L2 hit 13.6%, served from MALL/DRAM). Same LDS double
// buffer, same K order -> bit-identical to PF=1.
template <int BM, int BP, int MW, int PW, int WM, int WP, int KST, int NT,
          int Epi = 0, int PF = 1, bool FullHcUp = false>
__global__ void __launch_bounds__(NT)
    k_gemm_wmma(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                float* __restrict__ Y, int P, int K, int N, int gm,
                const uint16_t* __restrict__ Rh = nullptr,
                uint16_t* __restrict__ Yb = nullptr,
                const float* __restrict__ Sc = nullptr,
                const float* __restrict__ Hw = nullptr,
                // B3 split-K: A/B 的行距（元素），0 = K（原布局）。非 0 时
                // X/W 可指向大 K 张量的列切片（X + s*ks, ldA=全 K），免重排。
                unsigned ldA = 0, unsigned ldB = 0,
                // aggr 10-05: blockIdx.y slices (one launch for several
                // independent K-slice GEMMs): X += y*zX, W += y*zW, Y += y*zY.
                unsigned zX = 0, unsigned zW = 0, size_t zY = 0, int rh_pad = 0) {
  // Full HC up tiles consume materialized Rhat and only emit BF16.
  // The wrapper checks the shape and excludes K slices and partial tiles.
  if constexpr (FullHcUp) {
    static_assert(Epi == 1 && BM == 128 && BP == 128, "HC up tile");
    Y = nullptr;
    Sc = nullptr;
    Hw = nullptr;
    K = 320;
    N = 10240;
    ldA = ldB = zX = zW = 0;
    zY = 0;
  }
  static_assert(Epi != 1 || (WP == 4 && PW * WP * 16 == BP), "hc epi layout");
  if (zX | zW | zY) {
    X += (size_t)blockIdx.y * zX;
    W += (size_t)blockIdx.y * zW;
    Y += (size_t)blockIdx.y * zY;
  }
  constexpr int LSA = KST + 8;        // LDS row stride (elems)
  constexpr int BREG = 8 * LSA + 8;   // W 8-row region stride (elems)
  constexpr int NW = NT / 32;         // warps per block
  constexpr int AN = BM * (KST / 8) / NT;  // uint4 X loads per thread
  constexpr int BN = BP * (KST / 8) / NT;  // uint4 W loads per thread
  static_assert(MW * PW == NW, "warp grid mismatch");
  static_assert(BM == MW * WM * 16 && BP == PW * WP * 16, "tile mismatch");
  static_assert(BM * (KST / 8) % NT == 0 && BP * (KST / 8) % NT == 0,
                "staging mismatch");
  // PF == 3 (aggr): single LDS buffer (half the LDS -> 2x CTAs per WGP for the
  // LDS-limited long-K tiles), two barriers per K step. Same K order.
  constexpr int NBUF = PF == 3 ? 1 : 2;
  __shared__ uint16_t As[NBUF][BM * LSA];
  __shared__ uint16_t Bs[NBUF][(BP / 8) * BREG];

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  // grouped swizzle for L2/MALL reuse (group along token blocks)
  const int num_m = (P + BM - 1) / BM, num_n = (N + BP - 1) / BP;
  const int bid = blockIdx.x;
  const int per_group = gm * num_n;
  const int gid = bid / per_group, rem = bid % per_group;
  const int first_m = gid * gm;
  const int gs = min(gm, num_m - first_m);
  const int bm = first_m + rem % gs;
  const int bn = rem / gs;
  const int m0 = bm * BM, n0 = bn * BP;

  const int wm0 = (w / PW) * (WM * 16);
  const int wp0 = (w % PW) * (WP * 16);
  // WMMA A layout: lane 2r -> row r, lane 17+2(r-8) -> row 8+r; other lanes
  // are ignored by the hardware. The ignored lanes are assigned complementary
  // dummy rows so every 8-lane LDS phase touches 8 distinct banks.
  const int base_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? base_ : ((base_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((base_ + 4) & 7) : base_);
  const int ksteps = K / KST;

  qw_floatx8 acc[WM][WP];
#pragma unroll
  for (int i = 0; i < WM; ++i)
#pragma unroll
    for (int j = 0; j < WP; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

  // loop-invariant LDS byte offsets for this lane's fragment reads
  uint32_t aoff[WM], boff[WP];
#pragma unroll
  for (int i = 0; i < WM; ++i)
    aoff[i] = ((wm0 + i * 16 + qrowA) * LSA) * 2;
#pragma unroll
  for (int j = 0; j < WP; ++j) {
    const int pl = wp0 + j * 16 + (lane & 15);
    boff[j] = ((pl >> 3) * BREG + (pl & 7) * LSA) * 2;
  }
  // staging: bank-phase-paired row mapping. A warp stages RPW=32/(KST/8)
  // rows x (KST/8) 16B units; a ds_store_b128 retires in 8-lane phases, and
  // with the LSA=80B row stride any two CONSECUTIVE rows in a phase always
  // collide on one 4-bank group (the second row's 4 blocks always wrap onto
  // byte offset 128 == bank 0). Pairing rows (b, b+RPW/2) per phase makes
  // each phase cover all 32 banks exactly once (SQC_LDS_BANK_CONFLICT:
  // 39.8M -> 0 per dispatch). Same warp-global address set, so global
  // coalescing is unchanged; LDS layout and all load paths untouched.
  constexpr int Q8 = KST / 8;
  constexpr int RPW = 32 / Q8;
  static_assert(RPW % 2 == 0 && KST % 8 == 0, "store mapping mismatch");
  const uint16_t* ga[AN];
  const uint16_t* gb[BN];
  uint32_t saoff[AN], sboff[BN];
  int arow[AN], aq[AN];  // Epi==2 staging 的行/列基（其余模式 DCE）
#pragma unroll
  for (int j = 0; j < AN; ++j) {
    const int idx = tid + j * NT;
    const int q = idx % Q8, b = (idx / Q8) % RPW;
    const int row = (idx / (Q8 * RPW)) * RPW + (b & 1) * (RPW / 2) + (b / 2);
    arow[j] = min(m0 + row, P - 1);
    aq[j] = q;
    ga[j] = X + (size_t)arow[j] * (ldA ? ldA : (unsigned)K) + q * 8;
    saoff[j] = (row * LSA + q * 8) * 2;
  }
#pragma unroll
  for (int j = 0; j < BN; ++j) {
    const int idx = tid + j * NT;
    const int q = idx % Q8, b = (idx / Q8) % RPW;
    const int row = (idx / (Q8 * RPW)) * RPW + (b & 1) * (RPW / 2) + (b / 2);
    int wrow = min(n0 + row, N - 1);
    if constexpr (Epi == 1)
      wrow = ((wrow >> 4) & 3) * (N >> 2) + (wrow >> 6) * 16 + (wrow & 15);
    gb[j] = W + (size_t)wrow * (ldB ? ldB : (unsigned)K) + q * 8;
    sboff[j] = ((row >> 3) * BREG + (row & 7) * LSA + q * 8) * 2;
  }

#define GWMMA_STAGE_LOAD(RA, RB, KS)                                       \
  do {                                                                     \
    _Pragma("unroll") for (int j = 0; j < AN; ++j) {                      \
      if constexpr (Epi == 2)                                              \
        RA[j] = gw_stage_normA(ga[j] + (KS)*KST, arow[j],                 \
                               aq[j] * 8 + (KS)*KST, K / 4, Sc, Hw);      \
      else                                                                 \
        RA[j] = *(const uint4*)(ga[j] + (KS)*KST);                        \
    }                                                                      \
    _Pragma("unroll") for (int j = 0; j < BN; ++j)                        \
        RB[j] = *(const uint4*)(gb[j] + (KS)*KST);                        \
  } while (0)
#define GWMMA_STAGE_STORE(BUF, RA, RB)                          \
  do {                                                          \
    _Pragma("unroll") for (int j = 0; j < AN; ++j)              \
        *(uint4*)((char*)&As[BUF][0] + saoff[j]) = RA[j];       \
    _Pragma("unroll") for (int j = 0; j < BN; ++j)              \
        *(uint4*)((char*)&Bs[BUF][0] + sboff[j]) = RB[j];       \
  } while (0)
#define GWMMA_COMPUTE(CUR)                                              \
  do {                                                                  \
    const char* Ab = (const char*)&As[CUR][0];                          \
    const char* Bb = (const char*)&Bs[CUR][0];                          \
    _Pragma("unroll") for (int kh = 0; kh < KST / 16; ++kh) {          \
      qw_shortx16 af[WM];                                               \
      _Pragma("unroll") for (int i = 0; i < WM; ++i)                    \
          af[i] = qw_ld16((const uint16_t*)(Ab + aoff[i] + kh * 32));   \
      _Pragma("unroll") for (int j = 0; j < WP; ++j) {                  \
        const qw_shortx16 bfj =                                         \
            qw_ld16((const uint16_t*)(Bb + boff[j] + kh * 32));         \
        _Pragma("unroll") for (int i = 0; i < WM; ++i)                  \
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(    \
                af[i], bfj, acc[i][j]);                                 \
      }                                                                 \
    }                                                                   \
  } while (0)

  uint4 ra0[AN], rb0[BN];
  GWMMA_STAGE_LOAD(ra0, rb0, 0);
  GWMMA_STAGE_STORE(0, ra0, rb0);
  if constexpr (PF == 3) {
    gwmma_sync();
#pragma unroll 1
    for (int ks = 0; ks < ksteps; ++ks) {
      GWMMA_STAGE_LOAD(ra0, rb0, min(ks + 1, ksteps - 1));
      GWMMA_COMPUTE(0);
      gwmma_sync();
      GWMMA_STAGE_STORE(0, ra0, rb0);
      gwmma_sync();
    }
  } else if constexpr (PF == 2) {
    // (aggr) the PF=2 register-pipelined form spilled (private 336 B) and ran
    // 5x slower on gfx1151; kept compiling as an alias of PF=1 for A/B tools.
    gwmma_sync();
#pragma unroll 1
    for (int ks = 0; ks < ksteps; ++ks) {
      GWMMA_STAGE_LOAD(ra0, rb0, min(ks + 1, ksteps - 1));
      GWMMA_COMPUTE(ks & 1);
      GWMMA_STAGE_STORE((ks & 1) ^ 1, ra0, rb0);
      gwmma_sync();
    }
  } else {
    gwmma_sync();
#pragma unroll 1
    for (int ks = 0; ks < ksteps; ++ks) {
      GWMMA_STAGE_LOAD(ra0, rb0, min(ks + 1, ksteps - 1));
      GWMMA_COMPUTE(ks & 1);
      GWMMA_STAGE_STORE((ks & 1) ^ 1, ra0, rb0);
      gwmma_sync();
    }
  }
#undef GWMMA_STAGE_LOAD
#undef GWMMA_STAGE_STORE
#undef GWMMA_COMPUTE

  const int rh = (lane >> 4) * 8, cl = lane & 15;
  if constexpr (Epi == 1) {
    const int d = N >> 2;
    const int c = (n0 >> 2) + (wp0 >> 2) + cl;
    // B2-2: Sc 非空时 Rh 指向未归一化的 R，现场乘 (R*sc)*wn（wn=1+Hw[b*d+c]），
    // 比旧路径少一次 Rhat bf16 中间舍入（非逐 bit，KLD 门槛）。
    float wn[4] = {1.f, 1.f, 1.f, 1.f};  // aggr: hoisted out of the (i, e) loops
    if (Sc)
#pragma unroll
      for (int b = 0; b < 4; ++b) wn[b] = 1.f + __ldg(Hw + (size_t)b * d + c);
#pragma unroll
    for (int i = 0; i < WM; ++i) {
      const int p0 = m0 + wm0 + i * 16 + rh;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int p = p0 + e;
        if (FullHcUp || p < P) {
          const uint16_t* Rt = Rh + (size_t)p * (4 * d + rh_pad) + c;
          float4 s4 = make_float4(1.f, 1.f, 1.f, 1.f);
          if (Sc) s4 = __ldg((const float4*)(Sc + (size_t)p * 4));
          const float sv[4] = {s4.x, s4.y, s4.z, s4.w};
          float a = 0.f;
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            float gate = 1.f / (1.f + expf(-acc[i][b][e]));
            const float rv = gw_bf2f(Rt[b * d]);
            a += gate * (Sc ? (rv * sv[b]) * wn[b] : rv);
          }
          const float value = a / 4;
          if (Y) Y[(size_t)p * d + c] = value;
          Yb[(size_t)p * d + c] = gw_f2bf(value);
        }
      }
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < WM; ++i)
#pragma unroll
    for (int j = 0; j < WP; ++j) {
      const int p0 = m0 + wm0 + i * 16 + rh;
      const int n = n0 + wp0 + j * 16 + cl;
      if (n < N)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          if (p0 + e < P) {
            // Epi==3（B3 split-K 第二片）：原子加进第一片已写好的 Y。每个
            // 输出元素两次 launch 各属唯一 CTA → 恰好一次 RMW，跨 run 逐
            // bit 确定；与全 K 顺序不同（非逐 bit，KLD 门槛）。
            if constexpr (Epi == 4) {
              // Match k_silu_scale followed by k_f32_to_bf16_v4. Round once.
              const float x = acc[i][j][e] * 0.25f;
              Yb[(size_t)(p0 + e) * N + n] = gw_f2bf(x / (1.f + expf(-x)));
            } else if constexpr (Epi == 3)
              Y[(size_t)(p0 + e) * N + n] += acc[i][j][e];
            else
              Y[(size_t)(p0 + e) * N + n] = acc[i][j][e];
          }
    }
}
// [gemm-wmma-end]

// aggr 10-05 HC mix-down split (QWENOX_HC_MIXSPLIT, with QWENOX_HC_NORHAT):
// W'[n][k] = bf16(W[n][k] * (1 + hw[k])) in place (the hc_norm weight folded
// into the dequanted mix-down weight), so the mix-down reads the raw R' and the
// per-(token, branch) rms scale is applied once per branch partial in
// k_hc_mixcomb instead of per element at GEMM staging (B2-2's Epi=2 cost).
__global__ void k_scale_cols_bf16(uint16_t* __restrict__ W, const float* __restrict__ hw,
                                  int N, int K) {
  const size_t n8 = (size_t)N * K / 8;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8;
       i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = ((uint4*)W)[i];
    uint16_t* h = (uint16_t*)&v;
    const int k0 = (int)((i * 8) % (size_t)K);
#pragma unroll
    for (int j = 0; j < 8; j++) h[j] = gw_f2bf(gw_bf2f(h[j]) * (1.f + hw[k0 + j]));
    ((uint4*)W)[i] = v;
  }
}
// t[p][n] = silu(0.25 * sum_b sc[p][b] * part[b][p][n]) -> bf16 (the up GEMM's
// X operand; replaces k_silu_scale + k_f32_to_bf16_v4). Fixed b order.
__global__ void k_hc_mixcomb(const float* __restrict__ part, const float* __restrict__ sc,
                             uint16_t* __restrict__ out, int P, int N) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= P * N) return;
  const int p = i / N;
  const size_t ps = (size_t)P * N;
  const float4 s = *(const float4*)(sc + (size_t)p * 4);
  float x = s.x * part[i];
  x += s.y * part[ps + i];
  x += s.z * part[2 * ps + i];
  x += s.w * part[3 * ps + i];
  x *= 0.25f;
  out[i] = gw_f2bf(x / (1.f + expf(-x)));
}

// B3 split-K：X[P,K] bf16 重排成 2 个连续列切片 Xs = [P,K/2][P,K/2]
//（k1 (2560,6144) 专用；proto 证明加速来自 X 连续化，W 维持 strided 原布局）。
__global__ void k_splitk_repack2(const uint16_t* __restrict__ X,
                                 uint16_t* __restrict__ Xs, int P, int K) {
  const int rpw = K / 8, hpw = K / 16;  // uint4 数：每行 / 每半行
  const size_t tot = (size_t)P * rpw;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot;
       i += (size_t)gridDim.x * blockDim.x) {
    const size_t p = i / rpw;
    const int r = (int)(i % rpw);
    const int s = r >= hpw;
    ((uint4*)Xs)[s * ((size_t)P * hpw) + p * hpw + (r - s * hpw)] =
        ((const uint4*)X)[i];
  }
}



#ifdef QWENOX_SPLIT_TU
__global__ void k_axpy_sg(float* __restrict__ acc, const float* __restrict__ y,
                          const float* __restrict__ sg, int n, int total) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    float s = 1.f / (1.f + expf(-sg[i / n]));
    acc[i] += s * y[i];
  }
}
__global__ void k_axpy_sg_out(const float* __restrict__ acc, const float* __restrict__ y,
                              const float* __restrict__ sg, float* __restrict__ out,
                              int n, int total) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    float s = 1.f / (1.f + expf(-sg[i / n]));
    float v = acc[i];
    v += s * y[i];
    out[i] = v;
  }
}
#endif
QWENOX_TU_API void launch_k_axpy_sg(int gx, int gy, int gz, int nb, int lds, float* acc, const float* y, const float* sg, int n, int total,
                               hipStream_t st_) {
  k_axpy_sg<<<dim3(gx, gy, gz), nb, lds, st_>>>(acc, y, sg, n, total);
}
QWENOX_TU_API void launch_k_axpy_sg_out(int gx, int gy, int gz, int nb, int lds, const float* acc, const float* y, const float* sg, float* out, int n, int total,
                               hipStream_t st_) {
  k_axpy_sg_out<<<dim3(gx, gy, gz), nb, lds, st_>>>(acc, y, sg, out, n, total);
}
QWENOX_TU_API void launch_k_bf16_rows_to_bt(int gx, int gy, int gz, int nb, int lds, const uint16_t* vc, uint16_t* vct, int r0, int r1,
                               hipStream_t st_) {
  k_bf16_rows_to_bt<<<dim3(gx, gy, gz), nb, lds, st_>>>(vc, vct, r0, r1);
}
QWENOX_TU_API void launch_k_bf16_to_f32(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, float* out, uint64_t n,
                               hipStream_t st_) {
  k_bf16_to_f32<<<dim3(gx, gy, gz), nb, lds, st_>>>(x, out, n);
}
QWENOX_TU_API void launch_k_dequant_q4cp_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, uint16_t* out, uint64_t rows, uint64_t cols, uint64_t scale_stride,
                               hipStream_t st_) {
  k_dequant_q4cp_bf16<<<dim3(gx, gy, gz), nb, lds, st_>>>(codes, scales, cb, out, rows, cols, scale_stride);
}
QWENOX_TU_API void launch_k_dequant_q8g32_bf16(int gx, int gy, int gz, int nb, int lds, const int8_t* q, const __half* s, uint16_t* out, uint64_t rows, uint64_t cols,
                               hipStream_t st_) {
  k_dequant_q8g32_bf16<<<dim3(gx, gy, gz), nb, lds, st_>>>(q, s, out, rows, cols);
}
QWENOX_TU_API void launch_k_dequant_q8g32_g4_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* w, uint16_t* out, uint64_t rows, uint64_t cols,
                                  hipStream_t st_) {
  k_dequant_q8g32_g4_bf16<<<dim3(gx, gy, gz), nb, lds, st_>>>(w, out, rows, cols);
}
QWENOX_TU_API void launch_k_dequant_q8g64_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* w, uint16_t* out, uint64_t rows, uint64_t cols,
                               hipStream_t st_) {
  k_dequant_q8g64_bf16<<<dim3(gx, gy, gz), nb, lds, st_>>>(w, out, rows, cols);
}
QWENOX_TU_API void launch_k_f32_to_bf16(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, uint64_t xs, int P, int n,
                               hipStream_t st_) {
  k_f32_to_bf16<<<dim3(gx, gy, gz), nb, lds, st_>>>(x, out, xs, P, n);
}
QWENOX_TU_API void launch_k_f32_to_bf16_v4(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, uint64_t xs, int P, int n, const int* dvb,
                               hipStream_t st_) {
  k_f32_to_bf16_v4<<<dim3(gx, gy, gz), nb, lds, st_>>>(x, out, xs, P, n, dvb);
}
QWENOX_TU_API void launch_k_f32_to_bf16_v4_bt_v1(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, uint64_t xs, int P, int n, int base, const int* dvb,
                               hipStream_t st_) {
  k_f32_to_bf16_v4_bt<__half><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, out, xs, P, n, base, dvb);
}
QWENOX_TU_API void launch_k_f32_to_bf16_v4_bt_v2(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, uint64_t xs, int P, int n, int base, const int* dvb,
                               hipStream_t st_) {
  k_f32_to_bf16_v4_bt<uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, out, xs, P, n, base, dvb);
}
QWENOX_TU_API void launch_k_f32_to_bf16_v4_bt_pd_v1(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, const int* ptab, int P, int n, const int* dvb,
                               hipStream_t st_) {
  k_f32_to_bf16_v4_bt_pd<__half><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, out, ptab, P, n, dvb);
}
QWENOX_TU_API void launch_k_f32_to_bf16_v4_bt_pd_v2(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, const int* ptab, int P, int n, const int* dvb,
                               hipStream_t st_) {
  k_f32_to_bf16_v4_bt_pd<uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, out, ptab, P, n, dvb);
}
QWENOX_TU_API void launch_k_f32_to_bf16_v4_pd(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, const int* ptab, int P, int n, const int* dvb,
                               hipStream_t st_) {
  k_f32_to_bf16_v4_pd<<<dim3(gx, gy, gz), nb, lds, st_>>>(x, out, ptab, P, n, dvb);
}
QWENOX_TU_API void launch_k_gemm_wmma_v4(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY,
                               hipStream_t st_) {
  k_gemm_wmma<128, 128, 2, 2, 4, 4, 32, 128, 0, 1><<<dim3(gx, gy, gz), nb, lds, st_>>>(X, W, Y, P, K, N, gm, Rh, Yb, Sc, Hw, ldA, ldB, zX, zW, zY);
}
QWENOX_TU_API void launch_k_gemm_wmma_v7(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY,
                               hipStream_t st_, int rh_pad QWENOX_DEF_ARG(0)) {
  if (!Y && !Sc && K == 320 && N == 10240 && P >= 8192 && P % 128 == 0 &&
      !ldA && !ldB && !zX && !zW && !zY) {
    k_gemm_wmma<128, 128, 4, 2, 2, 4, 32, 256, 1, 3, true>
        <<<dim3(gx, gy, gz), nb, lds, st_>>>(X, W, Y, P, K, N, gm, Rh, Yb, nullptr, nullptr, 0, 0, 0, 0, 0, rh_pad);
    return;
  }
  k_gemm_wmma<128, 128, 4, 2, 2, 4, 32, 256, 1, 3><<<dim3(gx, gy, gz), nb, lds, st_>>>(X, W, Y, P, K, N, gm, Rh, Yb, Sc, Hw, ldA, ldB, zX, zW, zY, rh_pad);
}
QWENOX_TU_API void launch_k_gemm_wmma_v6(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY,
                               hipStream_t st_) {
  k_gemm_wmma<128, 256, 2, 4, 4, 4, 32, 256, 0, 1><<<dim3(gx, gy, gz), nb, lds, st_>>>(X, W, Y, P, K, N, gm, Rh, Yb, Sc, Hw, ldA, ldB, zX, zW, zY);
}
QWENOX_TU_API void launch_k_gemm_wmma_v5(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY,
                               hipStream_t st_) {
  k_gemm_wmma<128, 256, 2, 8, 4, 2, 32, 512, 0, 1><<<dim3(gx, gy, gz), nb, lds, st_>>>(X, W, Y, P, K, N, gm, Rh, Yb, Sc, Hw, ldA, ldB, zX, zW, zY);
}
QWENOX_TU_API void launch_k_gemm_wmma_v2(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY,
                               hipStream_t st_) {
  k_gemm_wmma<64, 128, 2, 2, 2, 4, 64, 128, 0, 1><<<dim3(gx, gy, gz), nb, lds, st_>>>(X, W, Y, P, K, N, gm, Rh, Yb, Sc, Hw, ldA, ldB, zX, zW, zY);
}
QWENOX_TU_API void launch_k_gemm_wmma_v3(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY,
                               hipStream_t st_) {
  k_gemm_wmma<64, 128, 2, 2, 2, 4, 64, 128, 3, 1><<<dim3(gx, gy, gz), nb, lds, st_>>>(X, W, Y, P, K, N, gm, Rh, Yb, Sc, Hw, ldA, ldB, zX, zW, zY);
}
QWENOX_TU_API void launch_k_gemm_wmma_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY,
                               hipStream_t st_) {
  if (Yb && !Y) {
    k_gemm_wmma<64, 160, 2, 2, 2, 5, 64, 128, 4, 1>
        <<<dim3(gx, gy, gz), nb, lds, st_>>>(X, W, Y, P, K, N, gm, Rh, Yb, Sc, Hw, ldA, ldB);
    return;
  }
  k_gemm_wmma<64, 160, 2, 2, 2, 5, 64, 128, 0, 1><<<dim3(gx, gy, gz), nb, lds, st_>>>(X, W, Y, P, K, N, gm, Rh, Yb, Sc, Hw, ldA, ldB, zX, zW, zY);
}
QWENOX_TU_API void launch_k_gemm_wmma_v8(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY,
                               hipStream_t st_) {
  k_gemm_wmma<64, 160, 2, 2, 2, 5, 64, 128, 2, 1><<<dim3(gx, gy, gz), nb, lds, st_>>>(X, W, Y, P, K, N, gm, Rh, Yb, Sc, Hw, ldA, ldB, zX, zW, zY);
}
QWENOX_TU_API void launch_k_gr_combine_b_v2(int gx, int gy, int gz, int nb, int lds, const float* G, const float* Rhat, float* x, int d, int branches, int P, uint16_t* bf16,
                               hipStream_t st_) {
  k_gr_combine_b<false><<<dim3(gx, gy, gz), nb, lds, st_>>>(G, Rhat, x, d, branches, P, bf16);
}
QWENOX_TU_API void launch_k_gr_combine_b_v1(int gx, int gy, int gz, int nb, int lds, const float* G, const float* Rhat, float* x, int d, int branches, int P, uint16_t* bf16,
                               hipStream_t st_) {
  k_gr_combine_b<true><<<dim3(gx, gy, gz), nb, lds, st_>>>(G, Rhat, x, d, branches, P, bf16);
}
QWENOX_TU_API void launch_k_gr_combine_b_hc_bf16(int gx, int gy, int gz, int nb, int lds, const float* G, const uint16_t* Rhat, float* x, int d, int branches, int P, uint16_t* xbf16, int cspan,
                               hipStream_t st_) {
  k_gr_combine_b_hc_bf16<<<dim3(gx, gy, gz), nb, lds, st_>>>(G, Rhat, x, d, branches, P, xbf16, cspan);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_b_v2(int gx, int gy, int gz, int nb, int lds, const float* w4, float* R, const float* y, const float* w, float* Rhat, int d, int branches, int P, float eps, uint16_t* bf16, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_b<false><<<dim3(gx, gy, gz), nb, lds, st_>>>(w4, R, y, w, Rhat, d, branches, P, eps, bf16, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_b_v1(int gx, int gy, int gz, int nb, int lds, const float* w4, float* R, const float* y, const float* w, float* Rhat, int d, int branches, int P, float eps, uint16_t* bf16, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_b<true><<<dim3(gx, gy, gz), nb, lds, st_>>>(w4, R, y, w, Rhat, d, branches, P, eps, bf16, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_b_hc_bf16(int gx, int gy, int gz, int nb, int lds, const float* w4, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, int d, int branches, int P, float eps, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_b_hc_bf16<<<dim3(gx, gy, gz), nb, lds, st_>>>(w4, R, y, w, Rhat, d, branches, P, eps, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_b_hc_bf16_f4(int gx, int gy, int gz, int nb, int lds, const float* w4, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, int d, int branches, int P, float eps, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_b_hc_bf16_f4<<<dim3(gx, gy, gz), nb, lds, st_>>>(w4, R, y, w, Rhat, d, branches, P, eps, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v2(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_inj_bf16<1, true, false, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v1(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_inj_bf16<1, true, true, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v4(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_inj_bf16<4, false, false, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v3(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_inj_bf16<4, false, true, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v8(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_inj_bf16<4, true, false, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v7(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const uint16_t* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_inj_bf16<4, true, false, uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v6(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_inj_bf16<4, true, true, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v5(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const uint16_t* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs,
                               hipStream_t st_) {
  k_gr_scatter_norm_inj_bf16<4, true, true, uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc, cdir, cs);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v2_v2(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc,
                               hipStream_t st_) {
  k_gr_scatter_norm_inj_bf16_v2<8, true, float, 5><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v2_v1(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const uint16_t* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc,
                               hipStream_t st_, int rh_pad QWENOX_DEF_ARG(0)) {
  k_gr_scatter_norm_inj_bf16_v2<2, true, uint16_t, 5><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc, rh_pad);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v2_d2048_v2(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc,
                               hipStream_t st_) {
  k_gr_scatter_norm_inj_bf16_v2<8, true, float, 4><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc);
}
QWENOX_TU_API void launch_k_gr_scatter_norm_inj_bf16_v2_d2048_v1(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const uint16_t* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc,
                               hipStream_t st_) {
  k_gr_scatter_norm_inj_bf16_v2<8, true, uint16_t, 4><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R, y, w, Rhat, winj, pout, d, P, eps, sc);
}
QWENOX_TU_API void launch_k_gr_write_b(int gx, int gy, int gz, int nb, int lds, const float* w4, float* R, const float* y, int d, int branches, int P,
                               hipStream_t st_) {
  k_gr_write_b<<<dim3(gx, gy, gz), nb, lds, st_>>>(w4, R, y, d, branches, P);
}
QWENOX_TU_API void launch_k_gr_write_b_hc_bf16_v2(int gx, int gy, int gz, int nb, int lds, const float* w4, uint16_t* R, const float* y, int d, int branches, int P,
                               hipStream_t st_) {
  k_gr_write_b_hc_bf16<float><<<dim3(gx, gy, gz), nb, lds, st_>>>(w4, R, y, d, branches, P);
}
QWENOX_TU_API void launch_k_gr_write_b_hc_bf16_v1(int gx, int gy, int gz, int nb, int lds, const float* w4, uint16_t* R, const uint16_t* y, int d, int branches, int P,
                               hipStream_t st_) {
  k_gr_write_b_hc_bf16<uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(w4, R, y, d, branches, P);
}
QWENOX_TU_API void launch_k_hc_mixcomb(int gx, int gy, int gz, int nb, int lds, const float* part, const float* sc, uint16_t* out, int P, int N,
                               hipStream_t st_) {
  k_hc_mixcomb<<<dim3(gx, gy, gz), nb, lds, st_>>>(part, sc, out, P, N);
}
QWENOX_TU_API void launch_k_inj_psum(int gx, int gy, int gz, int nb, int lds, const float* pin, float* w4, int P,
                               hipStream_t st_) {
  k_inj_psum<<<dim3(gx, gy, gz), nb, lds, st_>>>(pin, w4, P);
}
QWENOX_TU_API void launch_k_kv_rows_store_pd(int gx, int gy, int gz, int nb, int lds, float* dst, const float* src, const int* ptab, int P, const int* dvb,
                               hipStream_t st_) {
  k_kv_rows_store_pd<<<dim3(gx, gy, gz), nb, lds, st_>>>(dst, src, ptab, P, dvb);
}
QWENOX_TU_API void launch_k_q4cp_row_b_hc_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const int* d_tokens, uint64_t cols, uint64_t scale_stride, uint16_t* out,
                               hipStream_t st_) {
  k_q4cp_row_b_hc_bf16<<<dim3(gx, gy, gz), nb, lds, st_>>>(codes, scales, cb, d_tokens, cols, scale_stride, out);
}
QWENOX_TU_API void launch_k_q8_prefill_expand(int gx, int gy, int gz, int nb, int lds, const KvQ8Block* kc, const KvQ8Block* vc, uint16_t* kb, uint16_t* vt, int N, const int* ptab,
                               hipStream_t st_) {
  k_q8_prefill_expand<<<dim3(gx, gy, gz), nb, lds, st_>>>(kc, vc, kb, vt, N, ptab);
}
QWENOX_TU_API void launch_k_nvfp4_prefill_expand(int gx, int gy, int gz, int nb, int lds, const KvNvfp4Block* kc, const KvNvfp4Block* vc, uint16_t* kb, uint16_t* vt, int N, const int* ptab,
                               hipStream_t st_) {
  k_nvfp4_prefill_expand<<<dim3(gx, gy, gz), nb, lds, st_>>>(kc, vc, kb, vt, N, ptab);
}
QWENOX_TU_API void launch_k_qsa_flash_combine_v1(int gx, int gy, int gz, int nb, int lds, const float* pml, const float* pacc, float* out, int qpg, int dh, const int* d_pos, const float* gs, int first, int kbase, const int* dvb,
                               hipStream_t st_) {
  k_qsa_flash_combine<QSA_DEC_NSPLIT><<<dim3(gx, gy, gz), nb, lds, st_>>>(pml, pacc, out, qpg, dh, d_pos, gs, first, kbase, dvb);
}
QWENOX_TU_API void launch_k_qsa_flash_combine_v2(int gx, int gy, int gz, int nb, int lds, const float* pml, const float* pacc, float* out, int qpg, int dh, const int* d_pos, const float* gs, int first, int kbase, const int* dvb,
                               hipStream_t st_) {
  k_qsa_flash_combine<QSA_WMMA_NSPLIT><<<dim3(gx, gy, gz), nb, lds, st_>>>(pml, pacc, out, qpg, dh, d_pos, gs, first, kbase, dvb);
}
QWENOX_TU_API void launch_k_qsa_union_merge(int gx, int gy, int gz, int nb, int lds, const int* sel, int g0, uint32_t* ublk, uint16_t* umask, int* ucount, int cap, int sbase, int dvb_P, const int* dvb,
                               hipStream_t st_) {
  if (cap == 4 * 1024 + 4)
    k_qsa_union_merge<1024><<<dim3(gx, gy, gz), nb, lds, st_>>>(sel, g0, ublk, umask, ucount, cap, sbase, dvb_P, dvb);
  else
    k_qsa_union_merge<<<dim3(gx, gy, gz), nb, lds, st_>>>(sel, g0, ublk, umask, ucount, cap, sbase, dvb_P, dvb);
}
QWENOX_TU_API void launch_k_qsa_union_merge8(int gx, int gy, int gz, int nb, int lds, const int* sel, int g0, uint32_t* ublk, uint32_t* umask, int* ucount, int cap, int sbase, int dvb_P, const int* dvb,
                                hipStream_t st_) {
  k_qsa_union_merge8<<<dim3(gx, gy, gz), nb, lds, st_>>>(sel, g0, ublk, umask, ucount, cap, sbase, dvb_P, dvb);
}
QWENOX_TU_API void launch_k_qsa_wmma6(int gx, int gy, int gz, int nb, int lds, const float* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* vct, float* out, int P, int dh, int hkv, int hq, const int* selected, int first, int kbase,
                               hipStream_t st_) {
  k_qsa_wmma6<<<dim3(gx, gy, gz), nb, lds, st_>>>(q, kc, vc, vct, out, P, dh, hkv, hq, selected, first, kbase);
}
QWENOX_TU_API void launch_k_qsa_wmma_vseg_v2(int gx, int gy, int gz, int nb, int lds, const float* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* vct, float* out, int dh, int hkv, int hq, QsaVSegs sg,
                               hipStream_t st_) {
  k_qsa_wmma_vseg<true, true, false><<<dim3(gx, gy, gz), nb, lds, st_>>>(q, kc, vc, vct, out, dh, hkv, hq, sg);
}
QWENOX_TU_API void launch_k_qsa_wmma_vseg_v1(int gx, int gy, int gz, int nb, int lds, const float* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* vct, float* out, int dh, int hkv, int hq, QsaVSegs sg,
                               hipStream_t st_) {
  k_qsa_wmma_vseg<true, true, true><<<dim3(gx, gy, gz), nb, lds, st_>>>(q, kc, vc, vct, out, dh, hkv, hq, sg);
}
QWENOX_TU_API void launch_k_qsa_wmma_vseg_nvfp4_v1(int gx, int gy, int gz, int nb, int lds, const float* q, const KvNvfp4Block* kc, const KvNvfp4Block* vc, float* out, int dh, int hkv, int hq, QsaVSegs sg,
                               hipStream_t st_) {
  k_qsa_wmma_vseg<false, true, true, KvNvfp4Block><<<dim3(gx, gy, gz), nb, lds, st_>>>(q, kc, vc, nullptr, out, dh, hkv, hq, sg);
}
QWENOX_TU_API void launch_k_qsa_wmma_vseg_nvfp4_v2(int gx, int gy, int gz, int nb, int lds, const float* q, const KvNvfp4Block* kc, const KvNvfp4Block* vc, float* out, int dh, int hkv, int hq, QsaVSegs sg,
                               hipStream_t st_) {
  k_qsa_wmma_vseg<false, true, false, KvNvfp4Block><<<dim3(gx, gy, gz), nb, lds, st_>>>(q, kc, vc, nullptr, out, dh, hkv, hq, sg);
}
QWENOX_TU_API void launch_k_qsa_wmma_vseg_q8_v1(int gx, int gy, int gz, int nb, int lds, const float* q, const KvQ8Block* kc, const KvQ8Block* vc, float* out, int dh, int hkv, int hq, QsaVSegs sg,
                               hipStream_t st_) {
  k_qsa_wmma_vseg<false, true, true, KvQ8Block><<<dim3(gx, gy, gz), nb, lds, st_>>>(q, kc, vc, nullptr, out, dh, hkv, hq, sg);
}
QWENOX_TU_API void launch_k_qsa_wmma_vseg_q8_v2(int gx, int gy, int gz, int nb, int lds, const float* q, const KvQ8Block* kc, const KvQ8Block* vc, float* out, int dh, int hkv, int hq, QsaVSegs sg,
                               hipStream_t st_) {
  k_qsa_wmma_vseg<false, true, false, KvQ8Block><<<dim3(gx, gy, gz), nb, lds, st_>>>(q, kc, vc, nullptr, out, dh, hkv, hq, sg);
}
QWENOX_TU_API void launch_k_rmsnorm_zc_grouped_bf16(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, const float* w, uint16_t* out, int gsize, float eps, int ngroups, float* sc,
                               hipStream_t st_) {
  k_rmsnorm_zc_grouped_bf16<<<dim3(gx, gy, gz), nb, lds, st_>>>(x, w, out, gsize, eps, ngroups, sc);
}
QWENOX_TU_API void launch_k_rope_cs(int gx, int gy, int gz, int nb, int lds, float2* tab, int base, int P, const int* d_vb,
                               hipStream_t st_) {
  k_rope_cs<<<dim3(gx, gy, gz), nb, lds, st_>>>(tab, base, P, d_vb);
}
QWENOX_TU_API void launch_k_rope_cs_vseg(int gx, int gy, int gz, int nb, int lds, float2* tab, QsaVSegs sg, int R,
                               hipStream_t st_) {
  k_rope_cs_vseg<<<dim3(gx, gy, gz), nb, lds, st_>>>(tab, sg, R);
}
QWENOX_TU_API void launch_k_rope_dump(int gx, int gy, int gz, int nb, int lds, float2* out, int* rpos, const int* d_pos, const int* d_rdelta, double theta,
                               hipStream_t st_) {
  k_rope_dump<<<dim3(gx, gy, gz), nb, lds, st_>>>(out, rpos, d_pos, d_rdelta, theta);
}
QWENOX_TU_API void launch_k_scale_cols_bf16(int gx, int gy, int gz, int nb, int lds, uint16_t* W, const float* hw, int N, int K,
                               hipStream_t st_) {
  k_scale_cols_bf16<<<dim3(gx, gy, gz), nb, lds, st_>>>(W, hw, N, K);
}
QWENOX_TU_API void launch_k_sigmoid_gate_bf16_v4_v4(int gx, int gy, int gz, int nb, int lds, const float* a, const float* qg, uint16_t* out, uint64_t n4, int P,
                               hipStream_t st_, int qdim QWENOX_DEF_ARG(6144)) {
  k_sigmoid_gate_bf16_v4<false, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(a, qg, out, n4, P, qdim);
}
QWENOX_TU_API void launch_k_sigmoid_gate_bf16_v4_v3(int gx, int gy, int gz, int nb, int lds, const float* a, const uint16_t* qg, uint16_t* out, uint64_t n4, int P,
                               hipStream_t st_, int qdim QWENOX_DEF_ARG(6144)) {
  k_sigmoid_gate_bf16_v4<false, uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(a, qg, out, n4, P, qdim);
}
QWENOX_TU_API void launch_k_sigmoid_gate_bf16_v4_v2(int gx, int gy, int gz, int nb, int lds, const float* a, const float* qg, uint16_t* out, uint64_t n4, int P,
                               hipStream_t st_, int qdim QWENOX_DEF_ARG(6144)) {
  k_sigmoid_gate_bf16_v4<true, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(a, qg, out, n4, P, qdim);
}
QWENOX_TU_API void launch_k_sigmoid_gate_bf16_v4_v1(int gx, int gy, int gz, int nb, int lds, const float* a, const uint16_t* qg, uint16_t* out, uint64_t n4, int P,
                               hipStream_t st_, int qdim QWENOX_DEF_ARG(6144)) {
  k_sigmoid_gate_bf16_v4<true, uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(a, qg, out, n4, P, qdim);
}
QWENOX_TU_API void launch_k_splitk_repack2(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, uint16_t* Xs, int P, int K,
                               hipStream_t st_) {
  k_splitk_repack2<<<dim3(gx, gy, gz), nb, lds, st_>>>(X, Xs, P, K);
}
