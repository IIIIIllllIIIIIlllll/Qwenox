// --- hgn v2 (halogen 0.15 "qwen38-flash-next-v2") native kernels ------------
//
// dtype 16 "ht"   dense 4-bit, hashed-trellis codes in the H128 rotated domain
// dtype 23 "i4r"  routed experts, (nib - 8) * f16 scale per 128 cols, rotated
// dtype 24 "q6g64" HC, 6-bit code * scale + bias per 64 cols, not rotated
// dtype 2  f16 sidecars (.suh / .svh / experts .su), uploaded as f32 at load
//
// Rotated weights: W = diag(svh) . H . G . H . diag(suh) / 128 with H the
// 128-block Sylvester Hadamard (natural order). Instead of rebuilding W the
// rotation moves onto the activations:
//   rot_in   x^ = H(suh . x) / sqrt(128)        (per 128 block of K)
//   GEMV     z  = G . x^
//   rot_out  y  = svh . H(z) / sqrt(128)       (per 128 block of O)
// One wave32 owns one 128-vector: element i = j * 32 + lane (j = 0..3).
// Format notes: HGN-V2.md (reverse-engineered, numpy-verified).

namespace hv2 {

// ht code -> value: 16-bit trellis window, hash alphabet (no stored codebook).
__device__ __forceinline__ float ht_val(uint32_t w16) {
  const uint32_t t = w16 * 0x83dcd12du;
  const uint32_t s = __builtin_amdgcn_sad_u8(t, 0u, 0u);  // byte sum
  const float h = (float)(1024u + s);                      // f16(s + 0x6400) exactly
  return __half2float(__float2half(fmaf(h, 1.732421875f / 256.f, -10.3828125f)));
}
// Two codes at once, bit-identical to ht_val: sad's accumulator adds the
// 0x6400 exponent, h * c + d is exact in f32 (22 significant bits), so one
// packed f16 fma rounds the same way as the f32 fma + f16 cast.
__device__ __forceinline__ void ht_val2(uint32_t a0, uint32_t a1, float& v0, float& v1) {
  const uint32_t s0 = __builtin_amdgcn_sad_u8(a0 * 0x83dcd12du, 0u, 0x6400u);
  const uint32_t s1 = __builtin_amdgcn_sad_u8(a1 * 0x83dcd12du, 0u, 0x6400u);
  const uint32_t hp = s0 | (s1 << 16);
  const __half2 r = __hfma2(*(const __half2*)&hp,
                            __half2half2(__float2half(1.732421875f / 256.f)),
                            __half2half2(__float2half(-10.3828125f)));
  v0 = __low2float(r);
  v1 = __high2float(r);
}

// Qwenox native Trellis-4 (ht4r, dtype 26) decode helpers (L=14, M0=0x6ef9, M1=0x690d).
__device__ __forceinline__ uint32_t ht4r_h2(uint32_t a0, uint32_t a1) {
  const uint32_t w0 = a0 & 0x3fffu;
  const uint32_t w1 = a1 & 0x3fffu;
  const uint32_t p0 = __builtin_amdgcn_perm(w0 * 0x690du, w0 * 0x6ef9u, 0x05040100u);
  const uint32_t p1 = __builtin_amdgcn_perm(w1 * 0x690du, w1 * 0x6ef9u, 0x05040100u);
  const uint32_t s0 = __builtin_amdgcn_sad_u8(p0, 0u, 0x6400u);
  const uint32_t s1 = __builtin_amdgcn_sad_u8(p1, 0u, 0x6400u);
  const uint32_t hp = s0 | (s1 << 16);
  const __half2 r = __hfma2(*(const __half2*)&hp,
                            __half2half2(__ushort_as_half(0x1eeeu)),
                            __half2half2(__ushort_as_half(0xc931u)));
  uint32_t out;
  memcpy(&out, &r, 4);
  return out;
}
__device__ __forceinline__ void ht4r_val2(uint32_t a0, uint32_t a1, float& v0, float& v1) {
  const uint32_t bits = ht4r_h2(a0, a1);
  const __half2 r = *(const __half2*)&bits;
  v0 = __low2float(r);
  v1 = __high2float(r);
}
__device__ __forceinline__ float ht4r_val(uint32_t a0) {
  float v0, v1;
  ht4r_val2(a0, 0u, v0, v1);
  return v0;
}

// Halogen 0.22+ native Trellis-4 (ht4, dtype 27) decode helpers (L=16, M0=0x8d27, M1=0xb27b).
__device__ __forceinline__ uint32_t ht4n_h2(uint32_t a0, uint32_t a1) {
  const uint32_t w0 = a0 & 0xffffu;
  const uint32_t w1 = a1 & 0xffffu;
  const uint32_t p0 = __builtin_amdgcn_perm(w0 * 0xb27bu, w0 * 0x8d27u, 0x05040100u);
  const uint32_t p1 = __builtin_amdgcn_perm(w1 * 0xb27bu, w1 * 0x8d27u, 0x05040100u);
  const uint32_t s0 = __builtin_amdgcn_sad_u8(p0, 0u, 0x6400u);
  const uint32_t s1 = __builtin_amdgcn_sad_u8(p1, 0u, 0x6400u);
  const uint32_t hp = s0 | (s1 << 16);
  const __half2 r = __hfma2(*(const __half2*)&hp,
                            __half2half2(__ushort_as_half(0x1eeeu)),
                            __half2half2(__ushort_as_half(0xc931u)));
  uint32_t out;
  memcpy(&out, &r, 4);
  return out;
}
__device__ __forceinline__ void ht4n_val2(uint32_t a0, uint32_t a1, float& v0, float& v1) {
  const uint32_t bits = ht4n_h2(a0, a1);
  const __half2 r = *(const __half2*)&bits;
  v0 = __low2float(r);
  v1 = __high2float(r);
}
__device__ __forceinline__ float ht4n_val(uint32_t a0) {
  float v0, v1;
  ht4n_val2(a0, 0u, v0, v1);
  return v0;
}

template <int HMode>
__device__ __forceinline__ void ht_mode_val2(uint32_t a0, uint32_t a1, float& v0, float& v1) {
  if constexpr (HMode == 1)
    ht4r_val2(a0, a1, v0, v1);
  else if constexpr (HMode == 2)
    ht4n_val2(a0, a1, v0, v1);
  else
    ht_val2(a0 & 0xffffu, a1 & 0xffffu, v0, v1);
}
template <int HMode>
__device__ __forceinline__ float ht_mode_val(uint32_t a0) {
  if constexpr (HMode == 1)
    return ht4r_val(a0);
  else if constexpr (HMode == 2)
    return ht4n_val(a0);
  else
    return ht_val(a0 & 0xffffu);
}

// packed f16 pair of ht_val2 (same bits, no f32 round trip)
__device__ __forceinline__ uint32_t ht_h2(uint32_t a0, uint32_t a1) {
  const uint32_t s0 = __builtin_amdgcn_sad_u8(a0 * 0x83dcd12du, 0u, 0x6400u);
  const uint32_t s1 = __builtin_amdgcn_sad_u8(a1 * 0x83dcd12du, 0u, 0x6400u);
  const uint32_t hp = s0 | (s1 << 16);
  const __half2 r = __hfma2(*(const __half2*)&hp,
                            __half2half2(__float2half(1.732421875f / 256.f)),
                            __half2half2(__float2half(-10.3828125f)));
  return *(const uint32_t*)&r;
}
template <int HMode>
__device__ __forceinline__ uint32_t ht_mode_h2(uint32_t a0, uint32_t a1) {
  if constexpr (HMode == 1)
    return ht4r_h2(a0, a1);
  else if constexpr (HMode == 2)
    return ht4n_h2(a0, a1);
  else
    return ht_h2(a0 & 0xffffu, a1 & 0xffffu);
}
using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float ldx(const float* x, size_t i) { return x[i]; }
__device__ __forceinline__ float ldx(const uint16_t* x, size_t i) {
  return __uint_as_float((uint32_t)x[i] << 16);
}
// pairs element loads: f32 (q4cp path) or f16 (v2 f16-pairs path)
__device__ __forceinline__ float ldp(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ float ldp(const __half* p, size_t i) { return __half2float(p[i]); }
// 8 consecutive activations (16 B aligned for f32 pairs / bf16 octets).
__device__ __forceinline__ void ldx8(const float* x, float* o) {
  const float4 a = *(const float4*)x, b = *(const float4*)(x + 4);
  o[0] = a.x; o[1] = a.y; o[2] = a.z; o[3] = a.w;
  o[4] = b.x; o[5] = b.y; o[6] = b.z; o[7] = b.w;
}
__device__ __forceinline__ void ldx8(const uint16_t* x, float* o) {
  const uint4 v = *(const uint4*)x;
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    o[2 * i] = __uint_as_float(w[i] << 16);
    o[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
typedef uint32_t nt_v4u __attribute__((ext_vector_type(4)));
typedef float nt_v4f __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void ldx8_nt(const float* x, float* o) {
  const nt_v4f a = __builtin_nontemporal_load((const nt_v4f*)x);
  const nt_v4f b = __builtin_nontemporal_load((const nt_v4f*)(x + 4));
  o[0] = a[0]; o[1] = a[1]; o[2] = a[2]; o[3] = a[3];
  o[4] = b[0]; o[5] = b[1]; o[6] = b[2]; o[7] = b[3];
}
__device__ __forceinline__ void ldx8_nt(const uint16_t* x, float* o) {
  const nt_v4u v = __builtin_nontemporal_load((const nt_v4u*)x);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    o[2 * i] = __uint_as_float(v[i] << 16);
    o[2 * i + 1] = __uint_as_float(v[i] & 0xffff0000u);
  }
}

}  // namespace hv2

typedef _Float16 htw_v16h __attribute__((ext_vector_type(16)));
typedef float htw_v8f __attribute__((ext_vector_type(8)));
typedef uint32_t htw_v8u __attribute__((ext_vector_type(8)));  // A operand bits

#if !defined(QWENOX_HGN_V2_Q6_ONLY) && !defined(QWENOX_HGN_V2_Q8_ONLY)
// y[p*ys + i] = post[i] * H(pre . x[p*xs + ...]) / sqrt128 per 128 block;
// pre / post optional (nullptr = 1). P rows x n (n % 128 == 0). One wave per
// (row, block); in place is fine (x == y with equal strides).
template <typename TX, bool OUTH>
__global__ __launch_bounds__(256) void k_v2_rot(const TX* __restrict__ x, uint64_t xs,
                                                void* y, uint64_t ys,
                                                const float* __restrict__ pre,
                                                const float* __restrict__ post, int n,
                                                int P) {
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int nb = n >> 7;
  if (gw >= P * nb) return;
  const int p = gw / nb, b = gw - p * nb;
  const TX* xr = x + (size_t)p * xs + b * 128;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = j * 32 + lane;
    v[j] = hv2::ldx(xr, i) * (pre ? pre[b * 128 + i] : 1.f);
  }
  hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = b * 128 + j * 32 + lane;
    const float o = v[j] * hv2::kRs128 * (post ? post[i] : 1.f);
    if constexpr (OUTH)
      ((__half*)y)[(size_t)p * ys + i] = __float2half(o);
    else
      ((float*)y)[(size_t)p * ys + i] = o;
  }
}

// Fused v2_rot + k_quant_a4 (for MOE_A4 up input): avoids writing x16 to DRAM
// and reading it back in k_quant_a4. Bit-identical to k_v2_rot<float,true> + k_quant_a4.
template <typename TX = float>
__global__ __launch_bounds__(256) void k_v2_rot_a4(const TX* __restrict__ x, uint64_t xs,
                                                   uint8_t* __restrict__ q,
                                                   float* __restrict__ s,
                                                   const float* __restrict__ pre, int n, int P) {
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int nb = n >> 7;
  if (gw >= P * nb) return;
  const int p = gw / nb, b = gw - p * nb;
  const TX* xr = x + (size_t)p * xs + b * 128;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = j * 32 + lane;
    v[j] = hv2::ldx(xr, i) * (pre ? pre[b * 128 + i] : 1.f);
  }
  hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] *= hv2::kRs128;
  moeiu4::quant_a4_wave_strided(v, lane, q + (size_t)p * (n / 2) + b * 64,
                                s + (size_t)p * nb + b);
}

// i4r expert middle, one block per slot, 2*mid/128 waves:
//   g|u = svh_gu . H(z) / sqrt128   (z = rotated gate_up output, 2*mid wide,
//                                    f32 from the GEMVs or f16 from the LUT)
//   h   = silu(g) * u
//   out = H(suh_dn . h) / sqrt128   (rotated input of down_proj)
// mid % 128 == 0, 2*mid <= 2048.
template <typename TG, bool OUTH>
__global__ __launch_bounds__(512) void k_i4r_mid(const TG* __restrict__ guv, uint64_t gs,
                                                 void* out, uint64_t os,
                                                 const float* __restrict__ svh_gu,
                                                 const float* __restrict__ suh_dn, int mid,
                                                 int n_routed = 0,
                                                 const float* __restrict__ se_guv = nullptr,
                                                 float* __restrict__ se_hid = nullptr,
                                                 int se_mid = 0) {
  __shared__ float s[2048];
  const int slot = blockIdx.x;
  if (n_routed > 0 && slot >= n_routed) {
    if (se_guv && se_hid && threadIdx.x < 256) {
      const int i = (slot - n_routed) * 256 + threadIdx.x;
      if (i < se_mid) {
        const float a = se_guv[i];
        se_hid[i] = a / (1.f + expf(-a)) * se_guv[se_mid + i];
      }
    }
    return;
  }
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  {
    const TG* z = guv + (size_t)slot * gs + w * 128;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = (float)z[j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = w * 128 + j * 32 + lane;
      s[i] = v[j] * hv2::kRs128 * svh_gu[i];
    }
  }
  __syncthreads();
  if (w >= (mid >> 7)) return;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = w * 128 + j * 32 + lane;
    const float g = s[i], u = s[mid + i];
    v[j] = g / (1.f + expf(-g)) * u * suh_dn[i];
  }
  hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = w * 128 + j * 32 + lane;
    const float o = v[j] * hv2::kRs128;
    if constexpr (OUTH)
      ((__half*)out)[(size_t)slot * os + i] = __float2half(o);
    else
      ((float*)out)[(size_t)slot * os + i] = o;
  }
}

// i4r LUT prefill tail: k_moe_reduce_pw + rot_out (post = svh_dn) + optional
// shared-expert add (k_axpy_sg) in one pass, one wave per (row t, 128 block).
// Same slot order and expressions as the three separate kernels, so the result
// is bit-identical to reduce -> k_v2_rot -> k_axpy_sg. TP = float or __half
// (f16 pairs from moe_lut_down(f16=true) halve the read traffic).
// out[t][i] = svh[i] * H(sum_s pw[id_s] * pairs[id_s])[i] / sqrt128
//             (+ sigmoid(sg[t]) * ey[t][i])
template <int K, typename TP = float, typename TEY = float, typename TOUT = float>
__global__ __launch_bounds__(256) void k_v2_reduce_rot(const TP* __restrict__ pairs,
                                                       const int* __restrict__ pairids,
                                                       const float* __restrict__ pw,
                                                       const float* __restrict__ svh,
                                                       const TEY* __restrict__ ey,
                                                       const float* __restrict__ sg,
                                                       TOUT* __restrict__ out, int P, int d) {
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int nb = d >> 7;
  if (gw >= P * nb) return;
  const int t = gw / nb, b = gw - t * nb;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < K; s++) {
    const int id = pairids[t * K + s];
    const float w = pw[id];
    const TP* pr = pairs + (size_t)id * d + b * 128;
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] += w * hv2::ldp(pr, j * 32 + lane);
  }
  hv2::fwht128(v[0], v[1], v[2], v[3], lane);
  const float sgt = ey ? 1.f / (1.f + expf(-sg[t])) : 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = b * 128 + j * 32 + lane;
    float o = v[j] * hv2::kRs128 * svh[i];
    if (ey) o += sgt * hv2::ldx(ey, (size_t)t * d + i);
    if constexpr (sizeof(TOUT) == 2) {
      uint32_t u = __float_as_uint(o);
      out[(size_t)t * d + i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    } else {
      out[(size_t)t * d + i] = o;
    }
  }
}

// Verify small-P grouped-down tail: fuses k_topk_wsum<K> + v2_rot(svh) +
// k_axpy_sg + D2D copy into one pass directly into d_yb (1 launch instead of 4).
// Exact same router summation order, fwht128 butterfly, and axpy_sg FMA -> bit-exact.
template <int K>
__global__ __launch_bounds__(256) void k_v2_wsum_rot_sg(
    const float* __restrict__ pairs, const float* __restrict__ ws,
    const float* __restrict__ svh, const float* __restrict__ ey,
    const float* __restrict__ sg, float* __restrict__ out,
    int P, int d, int id_stride) {
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int nb = d >> 7;
  if (gw >= P * nb) return;
  const int t = gw / nb, b = gw - t * nb;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < K; s++) {
    const float w = ws[t * id_stride + s];
    const float* pr = pairs + ((size_t)t * K + s) * d + b * 128;
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] += w * pr[j * 32 + lane];
  }
  hv2::fwht128(v[0], v[1], v[2], v[3], lane);
  const float sgt = ey ? 1.f / (1.f + expf(-sg[t])) : 0.f;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = b * 128 + j * 32 + lane;
    float o = v[j] * hv2::kRs128 * svh[i];
    if (ey) o += sgt * ey[(size_t)t * d + i];
    out[(size_t)t * d + i] = o;
  }
}

// k_v2_reduce_rot + the HC write-back (see k_moe_reduce_pw_sg_hc): the
// rotated result is added straight into the bf16 HC state R with the same
// expression as k_gr_write_b_hc_bf16, skipping the f32 out round-trip.
template <int K, typename TP = float>
__global__ __launch_bounds__(256) void k_v2_reduce_rot_hc(
    const TP* __restrict__ pairs, const int* __restrict__ pairids,
    const float* __restrict__ pw, const float* __restrict__ svh,
    const float* __restrict__ ey, const float* __restrict__ sg,
    const float* __restrict__ w4, uint16_t* __restrict__ R, int P, int d) {
  const int lane = threadIdx.x & 31;
  const int gw = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int nb = d >> 7;
  if (gw >= P * nb) return;
  const int t = gw / nb, b = gw - t * nb;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int s = 0; s < K; s++) {
    const int id = pairids[t * K + s];
    const float w = pw[id];
    const TP* pr = pairs + (size_t)id * d + b * 128;
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] += w * hv2::ldp(pr, j * 32 + lane);
  }
  hv2::fwht128(v[0], v[1], v[2], v[3], lane);
  const float sgt = ey ? 1.f / (1.f + expf(-sg[t])) : 0.f;
  const float* wt = w4 + (size_t)t * 4;
  float inj[4];
#pragma unroll
  for (int b2 = 0; b2 < 4; b2++) inj[b2] = 2.f / (1.f + expf(-wt[b2] * 0.25f));
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = b * 128 + j * 32 + lane;
    float o = v[j] * hv2::kRs128 * svh[i];
    if (ey) o += sgt * ey[(size_t)t * d + i];
    uint16_t* Rt = R + (size_t)t * 4 * d + i;
#pragma unroll
    for (int b2 = 0; b2 < 4; b2++)
      Rt[(size_t)b2 * d] = f2bf(bf2f(Rt[(size_t)b2 * d]) + inj[b2] * o);
  }
}

// --- ht (dtype 16) multi-row GEMV with fused rot_in / rot_out ---------------
// Code layout: 128x128 tiles, tile (ty, tx) = 8 granules of 1 KiB at
// (ty*(K/128)*8 + tx*8 + g) * 1024; granule g = tile cols 16g..16g+15, its
// 128 B block q = tile rows 16q..16q+15; in a block, u32 word L belongs to
// row L%16 / column half L/16 and carries 8 values (window over words L, L-1).
//
// grid = (ceil(nrows/128), KS), block 256 = 8 waves; wave w decodes granule
// w (tile cols 16w..16w+15, all 128 rows) of tile row ty over the block's
// tile columns [kz*tpb, ...). A lane's 8 x values per P row are read from LDS
// once per tile and reused by its 8 row blocks (rows-per-wave layout read x
// from LDS once per 8 weights and ran 3-5x slower at P=4). The rotated x goes
// through LDS tpc tiles at a time; codes of tile t+1 are loaded while tile t
// is decoded. Wave partials are summed in a fixed order (deterministic).
// KS > 1: partial z atomically summed in zs[p*O + row] (all zero on entry and
// left zero), the last block of tile row ty (counter cnt[ty]) does rot_out.
// LDS: max(P * tpc, 8 * P) * 128 f32. y[p*ys + row] for row < nrows.
template <int P, typename TX, int HMode = 0>
__global__ __launch_bounds__(256) void k_ht_gemv(const uint8_t* __restrict__ codes,
                                                 const float* __restrict__ suh,
                                                 const float* __restrict__ svh,
                                                 const TX* __restrict__ x, uint64_t xs,
                                                 float* __restrict__ y, uint64_t ys, int O,
                                                 int K, int nrows, int tpb, int tpc,
                                                 float* __restrict__ zs, int* __restrict__ cnt) {
  extern __shared__ float hv2_lds[];
  constexpr bool kFdot = (P >= 2 && (HMode == 1 || HMode == 2));
  float* xh = hv2_lds;  // rotated x chunk; after the loop wave partials, then z
  __half* xh_h = reinterpret_cast<__half*>(hv2_lds);
  float* zl = hv2_lds;
  __shared__ int s_last;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int ty = blockIdx.x, kz = blockIdx.y;
  const int ntx = K >> 7;
  const int tx0 = kz * tpb;
  const int nt = min(ntx, tx0 + tpb) - tx0;

  float acc[8][P];
#pragma unroll
  for (int q = 0; q < 8; q++)
#pragma unroll
    for (int p = 0; p < P; p++) acc[q][p] = 0.f;
  const int h = lane >> 4;
  const uint8_t* base = codes + ((size_t)ty * ntx + tx0) * 8192 + w * 1024 + lane * 4;
  uint32_t nxt[8];
#pragma unroll
  for (int q = 0; q < 8; q++) nxt[q] = *(const uint32_t*)(base + q * 128);
  for (int t = 0; t < nt; t++) {
    const int tc = t % tpc;
    if (tc == 0) {  // rotate the next chunk of x into LDS (t is block-uniform)
      const int nc = min(tpc, nt - t);
      if (t) __syncthreads();
      for (int c = w; c < P * nc; c += 8) {
        const int p = c / nc, u = c - p * nc;
        const int col0 = (tx0 + t + u) * 128;
        const TX* xr = x + (size_t)p * xs;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int i = col0 + j * 32 + lane;
          v[j] = hv2::ldx(xr, i) * suh[i];
        }
        hv2::fwht128(v[0], v[1], v[2], v[3], lane);
        if constexpr (kFdot) {
#pragma unroll
          for (int j = 0; j < 4; j++)
            xh_h[(p * tpc + u) * 128 + j * 32 + lane] = __float2half_rn(v[j] * hv2::kRs128);
        } else {
#pragma unroll
          for (int j = 0; j < 4; j++) xh[(p * tpc + u) * 128 + j * 32 + lane] = v[j] * hv2::kRs128;
        }
      }
      __syncthreads();
    }
    uint32_t cw[8];
#pragma unroll
    for (int q = 0; q < 8; q++) cw[q] = nxt[q];
    if (t + 1 < nt) {
      const uint8_t* tb = base + (size_t)(t + 1) * 8192;
#pragma unroll
      for (int q = 0; q < 8; q++) nxt[q] = *(const uint32_t*)(tb + q * 128);
    }
    if constexpr (kFdot) {
      hv2::f16x2_t xv_h[P][4];
      const uint4* xt = reinterpret_cast<const uint4*>(xh_h + tc * 128 + w * 16 + h * 8);
#pragma unroll
      for (int p = 0; p < P; p++) {
        const uint4 a = xt[p * tpc * 16];
        memcpy(&xv_h[p][0], &a.x, 4);
        memcpy(&xv_h[p][1], &a.y, 4);
        memcpy(&xv_h[p][2], &a.z, 4);
        memcpy(&xv_h[p][3], &a.w, 4);
      }
#pragma unroll
      for (int q = 0; q < 8; q++) {
        const uint32_t cur = cw[q];
        const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
        const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                                   (int)0xfedcba98, false, false);
        const uint32_t prev = (lane & 15) ? rr : xx;
        hv2::f16x2_t wv[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const uint32_t h2 = hv2::ht_mode_h2<HMode>(
              __builtin_amdgcn_alignbit(prev, cur, 28 - 8 * e),
              __builtin_amdgcn_alignbit(prev, cur, 24 - 8 * e));
          memcpy(&wv[e], &h2, 4);
        }
#pragma unroll
        for (int p = 0; p < P; p++) {
          float s = acc[q][p];
          s = __builtin_amdgcn_fdot2(wv[0], xv_h[p][0], s, false);
          s = __builtin_amdgcn_fdot2(wv[1], xv_h[p][1], s, false);
          s = __builtin_amdgcn_fdot2(wv[2], xv_h[p][2], s, false);
          s = __builtin_amdgcn_fdot2(wv[3], xv_h[p][3], s, false);
          acc[q][p] = s;
        }
      }
    } else {
      float xv[P][8];
      const float* xt = xh + tc * 128 + w * 16 + h * 8;
#pragma unroll
      for (int p = 0; p < P; p++) {
        const float4 a = *(const float4*)(xt + p * tpc * 128);
        const float4 b = *(const float4*)(xt + p * tpc * 128 + 4);
        xv[p][0] = a.x; xv[p][1] = a.y; xv[p][2] = a.z; xv[p][3] = a.w;
        xv[p][4] = b.x; xv[p][5] = b.y; xv[p][6] = b.z; xv[p][7] = b.w;
      }
#pragma unroll
      for (int q = 0; q < 8; q++) {
        const uint32_t cur = cw[q];
        // word of lane - 1 (lane 0 <- 31): rotate within 16-lane rows (DPP
        // row_ror:1), each row's first lane takes the other row's value
        const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
        const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                                   (int)0xfedcba98, false, false);
        const uint32_t prev = (lane & 15) ? rr : xx;
        float wv[8];
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          hv2::ht_mode_val2<HMode>(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e),
                                   __builtin_amdgcn_alignbit(prev, cur, 24 - 4 * e),
                                   wv[e], wv[e + 1]);
        }
#pragma unroll
        for (int p = 0; p < P; p++) {
          float s = acc[q][p];
#pragma unroll
          for (int e = 0; e < 8; e++) s = fmaf(wv[e], xv[p][e], s);
          acc[q][p] = s;
        }
      }
    }
  }
#pragma unroll
  for (int q = 0; q < 8; q++)
#pragma unroll
    for (int p = 0; p < P; p++) acc[q][p] += __shfl_xor(acc[q][p], 16, 32);
  __syncthreads();  // x chunk dead, LDS becomes zw[w][p][128]
  if (lane < 16)
#pragma unroll
    for (int q = 0; q < 8; q++)
#pragma unroll
      for (int p = 0; p < P; p++) hv2_lds[(w * P + p) * 128 + q * 16 + lane] = acc[q][p];
  __syncthreads();
  for (int i = tid; i < P * 128; i += 256) {
    float s = hv2_lds[i];
#pragma unroll
    for (int v = 1; v < 8; v++) s += hv2_lds[v * P * 128 + i];
    zl[i] = s;  // only thread i touches index i of wave 0's slice
  }
  __syncthreads();
  if (gridDim.y > 1) {
    // aggr 10-05: deterministic split-K. Each K slice stores its partial in
    // its own slot zs[(kz*P + p)*O + row]; the last-arriving block sums the
    // slots in kz order. (The float atomicAdd form made v2 decode / verify
    // depend on block arrival order: spec-decode and 4-slot serving outputs
    // were not reproducible.)
    for (int i = tid; i < P * 128; i += 256)
      zs[((size_t)kz * P + (i >> 7)) * O + ty * 128 + (i & 127)] = zl[i];
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(cnt + ty, 1) == (int)gridDim.y - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int i = tid; i < P * 128; i += 256) {
      const size_t o = (size_t)(i >> 7) * O + ty * 128 + (i & 127);
      float s = __builtin_nontemporal_load(zs + o);
      for (int k2 = 1; k2 < (int)gridDim.y; k2++)
        s += __builtin_nontemporal_load(zs + (size_t)k2 * P * O + o);
      zl[i] = s;
    }
    if (tid == 0) atomicExch(cnt + ty, 0);
    __syncthreads();
  }
  if (w < P) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = zl[w * 128 + j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = ty * 128 + j * 32 + lane;
      if (r < nrows) y[(size_t)w * ys + r] = v[j] * hv2::kRs128 * svh[r];
    }
  }
}

struct HtGemvDesc {
  const uint8_t* codes;
  const float* suh;
  const float* svh;
  float* y;
  float* zs;
  int* cnt;
  int nty, ks, O, nrows, tpb, tpc, b0;
};
struct HtGemvBatch {
  HtGemvDesc m[4];
  int nm;
  int K;
};

// Multi-matrix P=1 k_ht_gemv<1, float>: runs 2..4 independent projections sharing
// input x in a single launch while preserving each matrix's exact (nty, ks, tpb, tpc)
// tile mapping and deterministic kz reduction order (bit-identical to separate gemvs).
template <int HMode = 0>
__global__ __launch_bounds__(256) void k_ht_gemv_multi(const float* __restrict__ x,
                                                       HtGemvBatch B) {
  extern __shared__ float hv2_lds[];
  float* xh = hv2_lds;
  float* zl = hv2_lds;
  __shared__ int s_last;
  const int bid = (int)blockIdx.x;
  int mi = 0;
#pragma unroll
  for (int i = 1; i < 4; i++) {
    if (i < B.nm && bid >= B.m[i].b0) mi = i;
  }
  const HtGemvDesc d = B.m[mi];
  const int sb = bid - d.b0;
  const int ty = sb % d.nty, kz = sb / d.nty;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int ntx = B.K >> 7;
  const int tx0 = kz * d.tpb;
  const int nt = min(ntx, tx0 + d.tpb) - tx0;

  float acc[8];
#pragma unroll
  for (int q = 0; q < 8; q++) acc[q] = 0.f;
  const int h = lane >> 4;
  const uint8_t* base = d.codes + ((size_t)ty * ntx + tx0) * 8192 + w * 1024 + lane * 4;
  uint32_t nxt[8];
#pragma unroll
  for (int q = 0; q < 8; q++) nxt[q] = *(const uint32_t*)(base + q * 128);
  for (int t = 0; t < nt; t++) {
    const int tc = t % d.tpc;
    if (tc == 0) {
      const int nc = min(d.tpc, nt - t);
      if (t) __syncthreads();
      for (int u = w; u < nc; u += 8) {
        const int col0 = (tx0 + t + u) * 128;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int i = col0 + j * 32 + lane;
          v[j] = x[i] * d.suh[i];
        }
        hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
        for (int j = 0; j < 4; j++) xh[u * 128 + j * 32 + lane] = v[j] * hv2::kRs128;
      }
      __syncthreads();
    }
    uint32_t cw[8];
#pragma unroll
    for (int q = 0; q < 8; q++) cw[q] = nxt[q];
    if (t + 1 < nt) {
      const uint8_t* tb = base + (size_t)(t + 1) * 8192;
#pragma unroll
      for (int q = 0; q < 8; q++) nxt[q] = *(const uint32_t*)(tb + q * 128);
    }
    float xv[8];
    const float* xt = xh + tc * 128 + w * 16 + h * 8;
    const float4 a = *(const float4*)xt;
    const float4 b = *(const float4*)(xt + 4);
    xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
    xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
#pragma unroll
    for (int q = 0; q < 8; q++) {
      const uint32_t cur = cw[q];
      const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
      const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                                 (int)0xfedcba98, false, false);
      const uint32_t prev = (lane & 15) ? rr : xx;
      float wv[8];
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        hv2::ht_mode_val2<HMode>(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e),
                                 __builtin_amdgcn_alignbit(prev, cur, 24 - 4 * e),
                                 wv[e], wv[e + 1]);
      }
      float s = acc[q];
#pragma unroll
      for (int e = 0; e < 8; e++) s = fmaf(wv[e], xv[e], s);
      acc[q] = s;
    }
  }
#pragma unroll
  for (int q = 0; q < 8; q++) acc[q] += __shfl_xor(acc[q], 16, 32);
  __syncthreads();
  if (lane < 16)
#pragma unroll
    for (int q = 0; q < 8; q++) hv2_lds[w * 128 + q * 16 + lane] = acc[q];
  __syncthreads();
  if (tid < 128) {
    float s = hv2_lds[tid];
#pragma unroll
    for (int v = 1; v < 8; v++) s += hv2_lds[v * 128 + tid];
    zl[tid] = s;
  }
  __syncthreads();
  if (d.ks > 1) {
    if (tid < 128) d.zs[(size_t)kz * d.O + ty * 128 + tid] = zl[tid];
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(d.cnt + ty, 1) == d.ks - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (tid < 128) {
      const size_t o = (size_t)ty * 128 + tid;
      float s = __builtin_nontemporal_load(d.zs + o);
      for (int k2 = 1; k2 < d.ks; k2++)
        s += __builtin_nontemporal_load(d.zs + (size_t)k2 * d.O + o);
      zl[tid] = s;
    }
    if (tid == 0) atomicExch(d.cnt + ty, 0);
    __syncthreads();
  }
  if (w == 0) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = zl[j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = ty * 128 + j * 32 + lane;
      if (r < d.nrows) d.y[r] = v[j] * hv2::kRs128 * d.svh[r];
    }
  }
}

// Multi-matrix P=2..4 k_ht_gemv<P, float>: runs 2..4 independent projections
// sharing input x (row stride B.K) in one launch, using FP16 fdot2 for HMode 1/2
// and eliminating split-K atomics / under-occupied blocks on smaller matrices.
template <int P, int HMode = 0>
__global__ __launch_bounds__(256) void k_ht_gemv_multi_p(const float* __restrict__ x,
                                                         HtGemvBatch B) {
  extern __shared__ float hv2_lds[];
  constexpr bool kFdot = (HMode == 1 || HMode == 2);
  float* xh = hv2_lds;
  __half* xh_h = reinterpret_cast<__half*>(hv2_lds);
  float* zl = hv2_lds;
  __shared__ int s_last;
  const int bid = (int)blockIdx.x;
  int mi = 0;
#pragma unroll
  for (int i = 1; i < 4; i++) {
    if (i < B.nm && bid >= B.m[i].b0) mi = i;
  }
  const HtGemvDesc d = B.m[mi];
  const int sb = bid - d.b0;
  const int ty = sb % d.nty, kz = sb / d.nty;
  const int tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int ntx = B.K >> 7;
  const int tx0 = kz * d.tpb;
  const int nt = min(ntx, tx0 + d.tpb) - tx0;

  float acc[8][P];
#pragma unroll
  for (int q = 0; q < 8; q++)
#pragma unroll
    for (int p = 0; p < P; p++) acc[q][p] = 0.f;
  const int h = lane >> 4;
  const uint8_t* base = d.codes + ((size_t)ty * ntx + tx0) * 8192 + w * 1024 + lane * 4;
  uint32_t nxt[8];
#pragma unroll
  for (int q = 0; q < 8; q++) nxt[q] = *(const uint32_t*)(base + q * 128);
  for (int t = 0; t < nt; t++) {
    const int tc = t % d.tpc;
    if (tc == 0) {
      const int nc = min(d.tpc, nt - t);
      if (t) __syncthreads();
      for (int c = w; c < P * nc; c += 8) {
        const int p = c / nc, u = c - p * nc;
        const int col0 = (tx0 + t + u) * 128;
        const float* xr = x + (size_t)p * B.K;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int i = col0 + j * 32 + lane;
          v[j] = xr[i] * d.suh[i];
        }
        hv2::fwht128(v[0], v[1], v[2], v[3], lane);
        if constexpr (kFdot) {
#pragma unroll
          for (int j = 0; j < 4; j++)
            xh_h[(p * d.tpc + u) * 128 + j * 32 + lane] = __float2half_rn(v[j] * hv2::kRs128);
        } else {
#pragma unroll
          for (int j = 0; j < 4; j++)
            xh[(p * d.tpc + u) * 128 + j * 32 + lane] = v[j] * hv2::kRs128;
        }
      }
      __syncthreads();
    }
    uint32_t cw[8];
#pragma unroll
    for (int q = 0; q < 8; q++) cw[q] = nxt[q];
    if (t + 1 < nt) {
      const uint8_t* tb = base + (size_t)(t + 1) * 8192;
#pragma unroll
      for (int q = 0; q < 8; q++) nxt[q] = *(const uint32_t*)(tb + q * 128);
    }
    if constexpr (kFdot) {
      hv2::f16x2_t xv_h[P][4];
      const uint4* xt = reinterpret_cast<const uint4*>(xh_h + tc * 128 + w * 16 + h * 8);
#pragma unroll
      for (int p = 0; p < P; p++) {
        const uint4 a = xt[p * d.tpc * 16];
        memcpy(&xv_h[p][0], &a.x, 4);
        memcpy(&xv_h[p][1], &a.y, 4);
        memcpy(&xv_h[p][2], &a.z, 4);
        memcpy(&xv_h[p][3], &a.w, 4);
      }
#pragma unroll
      for (int q = 0; q < 8; q++) {
        const uint32_t cur = cw[q];
        const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
        const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                                   (int)0xfedcba98, false, false);
        const uint32_t prev = (lane & 15) ? rr : xx;
        hv2::f16x2_t wv[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
          const uint32_t h2 = hv2::ht_mode_h2<HMode>(
              __builtin_amdgcn_alignbit(prev, cur, 28 - 8 * e),
              __builtin_amdgcn_alignbit(prev, cur, 24 - 8 * e));
          memcpy(&wv[e], &h2, 4);
        }
#pragma unroll
        for (int p = 0; p < P; p++) {
          float s = acc[q][p];
          s = __builtin_amdgcn_fdot2(wv[0], xv_h[p][0], s, false);
          s = __builtin_amdgcn_fdot2(wv[1], xv_h[p][1], s, false);
          s = __builtin_amdgcn_fdot2(wv[2], xv_h[p][2], s, false);
          s = __builtin_amdgcn_fdot2(wv[3], xv_h[p][3], s, false);
          acc[q][p] = s;
        }
      }
    } else {
      float xv[P][8];
      const float* xt = xh + tc * 128 + w * 16 + h * 8;
#pragma unroll
      for (int p = 0; p < P; p++) {
        const float4 a = *(const float4*)(xt + p * d.tpc * 128);
        const float4 b = *(const float4*)(xt + p * d.tpc * 128 + 4);
        xv[p][0] = a.x; xv[p][1] = a.y; xv[p][2] = a.z; xv[p][3] = a.w;
        xv[p][4] = b.x; xv[p][5] = b.y; xv[p][6] = b.z; xv[p][7] = b.w;
      }
#pragma unroll
      for (int q = 0; q < 8; q++) {
        const uint32_t cur = cw[q];
        const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
        const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                                   (int)0xfedcba98, false, false);
        const uint32_t prev = (lane & 15) ? rr : xx;
        float wv[8];
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          hv2::ht_mode_val2<HMode>(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e),
                                   __builtin_amdgcn_alignbit(prev, cur, 24 - 4 * e),
                                   wv[e], wv[e + 1]);
        }
#pragma unroll
        for (int p = 0; p < P; p++) {
          float s = acc[q][p];
#pragma unroll
          for (int e = 0; e < 8; e++) s = fmaf(wv[e], xv[p][e], s);
          acc[q][p] = s;
        }
      }
    }
  }
#pragma unroll
  for (int q = 0; q < 8; q++)
#pragma unroll
    for (int p = 0; p < P; p++) acc[q][p] += __shfl_xor(acc[q][p], 16, 32);
  __syncthreads();
  if (lane < 16)
#pragma unroll
    for (int q = 0; q < 8; q++)
#pragma unroll
      for (int p = 0; p < P; p++) hv2_lds[(w * P + p) * 128 + q * 16 + lane] = acc[q][p];
  __syncthreads();
  for (int i = tid; i < P * 128; i += 256) {
    float s = hv2_lds[i];
#pragma unroll
    for (int v = 1; v < 8; v++) s += hv2_lds[v * P * 128 + i];
    zl[i] = s;
  }
  __syncthreads();
  if (d.ks > 1) {
    for (int i = tid; i < P * 128; i += 256)
      d.zs[((size_t)kz * P + (i >> 7)) * d.O + ty * 128 + (i & 127)] = zl[i];
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(d.cnt + ty, 1) == d.ks - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int i = tid; i < P * 128; i += 256) {
      const size_t o = (size_t)(i >> 7) * d.O + ty * 128 + (i & 127);
      float s = __builtin_nontemporal_load(d.zs + o);
      for (int k2 = 1; k2 < d.ks; k2++)
        s += __builtin_nontemporal_load(d.zs + (size_t)k2 * P * d.O + o);
      zl[i] = s;
    }
    if (tid == 0) atomicExch(d.cnt + ty, 0);
    __syncthreads();
  }
  if (w < P) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = zl[w * 128 + j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = ty * 128 + j * 32 + lane;
      if (r < d.nrows) d.y[(size_t)w * d.nrows + r] = v[j] * hv2::kRs128 * d.svh[r];
    }
  }
}

// --- k_ht_wmma: row-invariant WMMA ht GEMV (dense WMMA, 10-12) --------------
// Same contract as k_ht_gemv (rot_in -> z = G.x^ -> split-K -> rot_out) for
// P = 1..16*NPT rows, but z runs on v_wmma_f32_16x16x16_f16: x^ is rounded to
// f16 (the only new rounding: ht_val is exactly f16 already), f32 accumulate.
// Row invariance (concurrent == single-run bit for bit): every output element
// (p, o) is the WMMA chain over (tile t, 16-col group g) in fixed order, its
// A row is row p's own x^ (rows >= P are never stored), the split-K count ks is a
// function of the shape only (host ht_wmma_ks), and the K-slice partials are
// summed in kz order. Nothing depends on P or on the row's position in the
// batch (tests/ht_wmma_test.cu checks shifted / reversed batches bitwise).
// Layout: wave w owns rows [w*16, +16) of the 128-row tile and walks all 8
// column groups g of each tile; a 16x16 code block (128 B at g*1024 + w*128)
// decodes to lane l: row l&15, cols (l>>4)*8..+7 = half the WMMA B column
// (gfx1151 B(k,c): lane c and lane 16+c both hold col c) -> one permlanex16
// swap completes it. A(r,k) (r<8: lane 2r, r>=8: lane 17+2(r-8)) is read
// from the f16 x^ chunk in LDS. C(r,c) = lane c + 16*(r>=8), elem r%8.
// NPT == 1 (P <= 16): clamp dummy A rows to P-1 to keep loads in
// bounds without branching. HT4R and HT4 mask the unused lanes to zero.
// LDS: max(P*(tpc*128+8) f16 x^ chunk, P*128 f32 z).

template <int NPT, typename TX, int HMode = 0>
__global__ __launch_bounds__(256) void k_ht_wmma(const uint8_t* __restrict__ codes,
                                                 const float* __restrict__ suh,
                                                 const float* __restrict__ svh,
                                                 const TX* __restrict__ x, uint64_t xs,
                                                 float* __restrict__ y, uint64_t ys, int O,
                                                 int K, int nrows, int tpb, int tpc, int P,
                                                 float* __restrict__ zs, int* __restrict__ cnt,
                                                 int nty0 = 1 << 30,
                                                 const uint8_t* __restrict__ codes2 = nullptr,
                                                 const float* __restrict__ suh2 = nullptr,
                                                 const float* __restrict__ svh2 = nullptr,
                                                 float* __restrict__ y2 = nullptr,
                                                 int nrows2 = 0, uint64_t ys2 = 0) {
  extern __shared__ __align__(16) unsigned char hw_lds[];
  __half* xh = (__half*)hw_lds;  // [P][RS] rotated x chunk (f16), rows >= P not stored
  float* zl = (float*)hw_lds;    // after the loop: z [P][128]
  __shared__ int s_last;
  const int RS = tpc * 128 + 8;  // row stride (halves), +16 B against bank aliasing
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int ty = blockIdx.x, kz = blockIdx.y;  // ty: global tile row (split-K slots)
  // Pair launch (shared-expert gate + up, same K and x): tile rows >= nty0
  // belong to the second weight, with its own suh / svh / y. tyl = tile row
  // within its weight.
  const bool sec = ty >= nty0;
  const int tyl = sec ? ty - nty0 : ty;
  if (sec) {
    codes = codes2;
    suh = suh2;
    svh = svh2;
    y = y2;
    nrows = nrows2;
    if (ys2) ys = ys2;
  }
  const int ntx = K >> 7;
  const int tx0 = kz * tpb;
  const int nt = min(ntx, tx0 + tpb) - tx0;
  // A-fragment row of this lane (k_gemm_wmma mapping; ignored lanes get
  // complementary dummy rows so LDS phases spread over banks)
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  int arow[NPT];  // A row loaded by this lane: its own row, clamped to P-1
#pragma unroll
  for (int pt = 0; pt < NPT; pt++) arow[pt] = min(pt * 16 + qrowA, P - 1);
  htw_v8f acc[NPT];
#pragma unroll
  for (int i = 0; i < NPT; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) acc[i][e] = 0.f;
  const uint8_t* base = codes + ((size_t)tyl * ntx + tx0) * 8192 + w * 128 + lane * 4;
  uint32_t nxt[8];
#pragma unroll
  for (int g = 0; g < 8; g++) nxt[g] = *(const uint32_t*)(base + g * 1024);
  for (int t = 0; t < nt; t++) {
    const int tc = t % tpc;
    if (tc == 0) {  // rotate the next chunk of x into LDS (t is block-uniform)
      const int nc = min(tpc, nt - t);
      if (t) __syncthreads();
      for (int c = w; c < P * nc; c += 8) {
        const int p = c / nc, u = c - p * nc;
        __half* dst = xh + (size_t)p * RS + u * 128;
        const int col0 = (tx0 + t + u) * 128;
        const TX* xr = x + (size_t)p * xs;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int i = col0 + j * 32 + lane;
          v[j] = hv2::ldx(xr, i) * suh[i];
        }
        hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
        for (int j = 0; j < 4; j++) dst[j * 32 + lane] = __float2half(v[j] * hv2::kRs128);
      }
      __syncthreads();
    }
    uint32_t cw[8];
#pragma unroll
    for (int g = 0; g < 8; g++) cw[g] = nxt[g];
    if (t + 1 < nt) {
      const uint8_t* tb = base + (size_t)(t + 1) * 8192;
#pragma unroll
      for (int g = 0; g < 8; g++) nxt[g] = *(const uint32_t*)(tb + g * 1024);
    }
#pragma unroll
    for (int g = 0; g < 8; g++) {
      const uint32_t cur = cw[g];
      // word of lane - 1 (lane 0 <- 31), exactly as k_ht_gemv
      const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
      const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                                 (int)0xfedcba98, false, false);
      const uint32_t prev = (lane & 15) ? rr : xx;
      uint32_t own[4], oth[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        own[j] = hv2::ht_mode_h2<HMode>(__builtin_amdgcn_alignbit(prev, cur, 28 - 8 * j),
                                        __builtin_amdgcn_alignbit(prev, cur, 24 - 8 * j));
      }
#pragma unroll
      for (int j = 0; j < 4; j++)
        oth[j] = (uint32_t)__builtin_amdgcn_permlanex16((int)own[j], (int)own[j], 0x76543210,
                                                        (int)0xfedcba98, false, false);
      const bool hi = lane >= 16;
      uint32_t bw[8];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        bw[j] = hi ? oth[j] : own[j];
        bw[4 + j] = hi ? own[j] : oth[j];
      }
      htw_v16h bf;
      memcpy(&bf, bw, 32);
#pragma unroll
      for (int pt = 0; pt < NPT; pt++) {
        htw_v8u av;
        if constexpr (NPT == 1) {  // P <= 16: branch-free (see header)
          const __half* ap = xh + (size_t)arow[pt] * RS + tc * 128 + g * 16;
          const uint4 lo = *(const uint4*)ap, hi = *(const uint4*)(ap + 8);
          av = (htw_v8u){lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
          // Each accumulator row only depends on its own A row. The
          // clamped dummy rows never reach zl, including in split-K.
          if constexpr (HMode != 0)
            if (qrowA >= P) av = (htw_v8u)(0u);
        } else {  // larger batches: the guarded load is faster (3 selects per group)
          av = (htw_v8u)(0u);
          if (pt * 16 + qrowA < P) {
            const __half* ap = xh + (size_t)arow[pt] * RS + tc * 128 + g * 16;
            const uint4 lo = *(const uint4*)ap, hi = *(const uint4*)(ap + 8);
            av = (htw_v8u){lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
          }
        }
        acc[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((htw_v16h)av, bf, acc[pt]);
      }
    }
  }
  __syncthreads();  // x^ chunk dead, LDS becomes z [P][128]
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int p = pt * 16 + (lane >> 4) * 8 + e;
      if (p < P) zl[p * 128 + w * 16 + (lane & 15)] = acc[pt][e];
    }
  __syncthreads();
  if (gridDim.y > 1) {  // deterministic split-K, as k_ht_gemv
    for (int i = tid; i < P * 128; i += 256)
      zs[((size_t)kz * P + (i >> 7)) * O + ty * 128 + (i & 127)] = zl[i];
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(cnt + ty, 1) == (int)gridDim.y - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int i = tid; i < P * 128; i += 256) {
      const size_t o = (size_t)(i >> 7) * O + ty * 128 + (i & 127);
      float s = __builtin_nontemporal_load(zs + o);
      for (int k2 = 1; k2 < (int)gridDim.y; k2++)
        s += __builtin_nontemporal_load(zs + (size_t)k2 * P * O + o);
      zl[i] = s;
    }
    if (tid == 0) atomicExch(cnt + ty, 0);
    __syncthreads();
  }
  for (int p = w; p < P; p += 8) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = zl[p * 128 + j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = tyl * 128 + j * 32 + lane;
      if (r < nrows) y[(size_t)p * ys + r] = v[j] * hv2::kRs128 * svh[r];
    }
  }
}

// ht tile -> original-domain bf16 W[O][K] (prefill dequant into d_wbf16).
// One block per tile; 64 KiB LDS tile, swizzled [r][c ^ (r & 31)].
template <int HMode = 0>
__global__ __launch_bounds__(256) void k_ht_deq_bf16(const uint8_t* __restrict__ codes,
                                                     const float* __restrict__ suh,
                                                     const float* __restrict__ svh,
                                                     uint16_t* __restrict__ out, int K) {
  __shared__ float t[128 * 128];
  const int ntx = K >> 7;
  const int tile = blockIdx.x, ty = tile / ntx, tx = tile - ty * ntx;
  const uint8_t* tb = codes + (size_t)tile * 8192;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int prev_lane = (lane + 31) & 31;
  for (int it = 0; it < 8; it++) {
    const int blk = it * 8 + w, g = blk >> 3, q = blk & 7;
    const uint32_t cur = *(const uint32_t*)(tb + g * 1024 + q * 128 + lane * 4);
    const uint32_t prev = __shfl(cur, prev_lane, 32);
    const int r = q * 16 + (lane & 15);
    const int c0 = g * 16 + (lane >> 4) * 8;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const uint32_t a = __builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e);
      t[r * 128 + ((c0 + e) ^ (r & 31))] = hv2::ht_mode_val<HMode>(a);
    }
  }
  __syncthreads();
  for (int cc = 0; cc < 16; cc++) {  // H along rows (left multiply)
    const int c = w * 16 + cc;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = j * 32 + lane;
      v[j] = t[r * 128 + (c ^ (r & 31))];
    }
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = j * 32 + lane;
      t[r * 128 + (c ^ (r & 31))] = v[j];
    }
  }
  __syncthreads();
  for (int rr = 0; rr < 16; rr++) {  // H along columns, scale, emit
    const int r = w * 16 + rr;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int c = j * 32 + lane;
      v[j] = t[r * 128 + (c ^ (r & 31))];
    }
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
    const int R = ty * 128 + r;
    const float sv = svh[R] * (1.f / 128.f);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int C = tx * 128 + j * 32 + lane;
      out[(size_t)R * K + C] = f2bf(v[j] * sv * suh[C]);
    }
  }
}

// Same arithmetic as k_ht_deq_bf16 (bit-identical), half the LDS (32 KiB ->
// 2x resident blocks): decoded codes are exactly f16, so they are staged as
// f16; the column FWHT results stay in registers (16 columns x 128 rows per
// wave) and reach the row pass through a 64-row fp32 half tile, twice.
template <int HMode = 0>
__global__ __launch_bounds__(256) void k_ht_deq_bf16_h(const uint8_t* __restrict__ codes,
                                                       const float* __restrict__ suh,
                                                       const float* __restrict__ svh,
                                                       uint16_t* __restrict__ out, int K) {
  __shared__ __attribute__((aligned(16))) float tt[64 * 128];  // 32 KiB, also the f16 stage
  __half* t16 = reinterpret_cast<__half*>(tt);                 // [128][128] f16
  const int ntx = K >> 7;
  const int tile = blockIdx.x, ty = tile / ntx, tx = tile - ty * ntx;
  const uint8_t* tb = codes + (size_t)tile * 8192;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int prev_lane = (lane + 31) & 31;
  // f16 stage swizzle: element (r, c) at r*128 + (c ^ 2(r&31)); a column read
  // across 32 lanes (rows) hits 32 distinct 4 B words.
  for (int it = 0; it < 8; it++) {
    const int blk = it * 8 + w, g = blk >> 3, q = blk & 7;
    const uint32_t cur = *(const uint32_t*)(tb + g * 1024 + q * 128 + lane * 4);
    const uint32_t prev = __shfl(cur, prev_lane, 32);
    const int r = q * 16 + (lane & 15);
    const int c0 = g * 16 + (lane >> 4) * 8;
    const int sw = 2 * (r & 31);
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      uint32_t pk;
      if constexpr (HMode == 1) {
        pk = hv2::ht4r_h2(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e),
                          __builtin_amdgcn_alignbit(prev, cur, 28 - 4 * (e + 1)));
      } else if constexpr (HMode == 2) {
        pk = hv2::ht4n_h2(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e),
                          __builtin_amdgcn_alignbit(prev, cur, 28 - 4 * (e + 1)));
      } else {
        const __half h0 = __float2half(
            hv2::ht_val(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e) & 0xffffu));
        const __half h1 = __float2half(
            hv2::ht_val(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * (e + 1)) & 0xffffu));
        pk = (uint32_t)__half_as_ushort(h0) | ((uint32_t)__half_as_ushort(h1) << 16);
      }
      *(uint32_t*)(t16 + r * 128 + ((c0 + e) ^ sw)) = pk;
    }
  }
  __syncthreads();
  float cv[16][4];  // column pass results: cv[cc][j] = (row j*32+lane, col w*16+cc)
#pragma unroll
  for (int cc = 0; cc < 16; cc++) {
    const int c = w * 16 + cc;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = j * 32 + lane;
      cv[cc][j] = __half2float(t16[r * 128 + (c ^ (2 * (r & 31)))]);
    }
    hv2::fwht128(cv[cc][0], cv[cc][1], cv[cc][2], cv[cc][3], lane);
  }
  float su[4];
#pragma unroll
  for (int j = 0; j < 4; j++) su[j] = suh[tx * 128 + j * 32 + lane];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    __syncthreads();  // previous readers of tt (f16 stage / last half) are done
#pragma unroll
    for (int cc = 0; cc < 16; cc++) {
      const int c = w * 16 + cc;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const int rl = jj * 32 + lane;  // local row in this half; global row h*64+rl
        tt[rl * 128 + (c ^ (rl & 31))] = cv[cc][2 * h + jj];
      }
    }
    __syncthreads();
    for (int rr = 0; rr < 8; rr++) {
      const int rl = w * 8 + rr, r = h * 64 + rl;
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int c = j * 32 + lane;
        v[j] = tt[rl * 128 + (c ^ (rl & 31))];
      }
      hv2::fwht128(v[0], v[1], v[2], v[3], lane);
      const int R = ty * 128 + r;
      const float sv = svh[R] * (1.f / 128.f);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int C = tx * 128 + j * 32 + lane;
        out[(size_t)R * K + C] = f2bf(v[j] * sv * su[j]);
      }
    }
  }
}

// ---- Draft Q2 coarse + Top-16 128-row block HT or Q8 rescore ----------------
// Dequantize ht/ht4r/ht4 tiles into input-rotated domain W_eff = svh * H128 * G / sqrt(128)
// as FP16 [nty*128, K]. Dot with x_rot = H128(x * suh) / sqrt(128) equals W * x identically,
// while keeping weights Hadamard-smoothed for high-accuracy 2-bit quantization.
template <int HMode = 2>
__global__ __launch_bounds__(256) void k_ht_deq_inrot_f16(const uint8_t* __restrict__ codes,
                                                          const float* __restrict__ svh,
                                                          __half* __restrict__ out, int K) {
  __shared__ __attribute__((aligned(16))) float tt[64 * 128];
  __half* t16 = reinterpret_cast<__half*>(tt);
  const int ntx = K >> 7;
  const int tile = blockIdx.x, ty = tile / ntx, tx = tile - ty * ntx;
  const uint8_t* tb = codes + (size_t)tile * 8192;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int prev_lane = (lane + 31) & 31;
  for (int it = 0; it < 8; it++) {
    const int blk = it * 8 + w, g = blk >> 3, q = blk & 7;
    const uint32_t cur = *(const uint32_t*)(tb + g * 1024 + q * 128 + lane * 4);
    const uint32_t prev = __shfl(cur, prev_lane, 32);
    const int r = q * 16 + (lane & 15);
    const int c0 = g * 16 + (lane >> 4) * 8;
    const int sw = 2 * (r & 31);
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      uint32_t pk;
      if constexpr (HMode == 1) {
        pk = hv2::ht4r_h2(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e),
                          __builtin_amdgcn_alignbit(prev, cur, 28 - 4 * (e + 1)));
      } else if constexpr (HMode == 2) {
        pk = hv2::ht4n_h2(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e),
                          __builtin_amdgcn_alignbit(prev, cur, 28 - 4 * (e + 1)));
      } else {
        const __half h0 = __float2half(
            hv2::ht_val(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e) & 0xffffu));
        const __half h1 = __float2half(
            hv2::ht_val(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * (e + 1)) & 0xffffu));
        pk = (uint32_t)__half_as_ushort(h0) | ((uint32_t)__half_as_ushort(h1) << 16);
      }
      *(uint32_t*)(t16 + r * 128 + ((c0 + e) ^ sw)) = pk;
    }
  }
  __syncthreads();
  float cv[16][4];
#pragma unroll
  for (int cc = 0; cc < 16; cc++) {
    const int c = w * 16 + cc;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = j * 32 + lane;
      cv[cc][j] = __half2float(t16[r * 128 + (c ^ (2 * (r & 31)))]);
    }
    hv2::fwht128(cv[cc][0], cv[cc][1], cv[cc][2], cv[cc][3], lane);
  }
#pragma unroll
  for (int h = 0; h < 2; h++) {
    __syncthreads();
#pragma unroll
    for (int cc = 0; cc < 16; cc++) {
      const int c = w * 16 + cc;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const int rl = jj * 32 + lane;
        tt[rl * 128 + (c ^ (rl & 31))] = cv[cc][2 * h + jj];
      }
    }
    __syncthreads();
    for (int rr = 0; rr < 8; rr++) {
      const int rl = w * 8 + rr, r = h * 64 + rl;
      const int R = ty * 128 + r;
      const float sv = svh[R] * hv2::kRs128;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int c = j * 32 + lane;
        const float val = tt[rl * 128 + (c ^ (rl & 31))];
        out[(size_t)R * K + tx * 128 + c] = __float2half(val * sv);
      }
    }
  }
}

__global__ __launch_bounds__(256) void k_q8_draft_deq_f16(
    const int8_t* q, const __half* scales, __half* out) {
  const int i = blockIdx.x * 256 + threadIdx.x;
  out[i] = __float2half((float)q[i] * __half2float(scales[i / 32]));
}

QWENOX_TU_API void launch_k_q8_draft_deq_f16(const int8_t* q, const __half* scales,
                                            __half* out, int rows, hipStream_t st_) {
  k_q8_draft_deq_f16<<<rows * 10, 256, 0, st_>>>(q, scales, out);
}

// One wave per row. Each lane quantizes 64 (K=2048) or 80 (K=2560)
// strided weights with one scale. Store the optional fifth dword in a
// separate plane within the row to keep the uint4 loads contiguous.
template <int K>
__global__ __launch_bounds__(256) void k_f16_chunk_gather_q2(
    const __half* __restrict__ src_f16, uint64_t r0, uint64_t cr,
    const int* __restrict__ dv_ids, uint4* __restrict__ dst_words,
    __half* __restrict__ dst_scales, int n_out) {
  const int lane = threadIdx.x & 31;
  const int w = threadIdx.x >> 5;
  const int out_r = (int)blockIdx.x * 8 + w;
  if (out_r >= n_out) return;
  const uint64_t gid = dv_ids ? (uint64_t)dv_ids[out_r] : (uint64_t)out_r;
  if (gid < r0 || gid >= r0 + cr) return;
  const __half2* row_h2 = reinterpret_cast<const __half2*>(src_f16 + (size_t)(gid - r0) * K);
  constexpr int L = 32, G = K / L;
  const int k = lane;
  float wv[G];
  float sum_sq = 0.f;
#pragma unroll
  for (int m = 0; m < G / 2; m++) {
    const __half2 h2 = row_h2[m * L + k];
    const float a = __low2float(h2);
    const float b = __high2float(h2);
    wv[2 * m] = a;
    wv[2 * m + 1] = b;
    sum_sq = fmaf(a, a, fmaf(b, b, sum_sq));
  }
  float s = sqrtf(sum_sq * (1.f / G));
  if (s > 1e-12f) {
    for (int it = 0; it < 2; it++) {
      float num = 0.f, den = 0.f;
      const float inv = 1.f / s;
#pragma unroll
      for (int i = 0; i < G; i++) {
        int q = (int)floorf(wv[i] * inv + 2.0f);
        q = q < 0 ? 0 : (q > 3 ? 3 : q);
        const float c = (float)q - 1.5f;
        num = fmaf(wv[i], c, num);
        den = fmaf(c, c, den);
      }
      if (den > 0.f && num > 0.f) s = num / den;
    }
  } else {
    s = 0.f;
  }
  const __half sh = __float2half(s);
  const float sq = __half2float(sh);
  const float inv_s = (sq > 0.f) ? (1.f / sq) : 0.f;
  uint32_t w4[G / 16];
#pragma unroll
  for (int wi = 0; wi < G / 16; wi++) {
    uint32_t word = 0;
#pragma unroll
    for (int jj = 0; jj < 8; jj++) {
      const int m = wi * 8 + jj;
      int q0 = (int)floorf(wv[2 * m] * inv_s + 2.0f);
      int q1 = (int)floorf(wv[2 * m + 1] * inv_s + 2.0f);
      q0 = q0 < 0 ? 0 : (q0 > 3 ? 3 : q0);
      q1 = q1 < 0 ? 0 : (q1 > 3 ? 3 : q1);
      word |= ((uint32_t)q0 << (2 * jj)) | ((uint32_t)q1 << (16 + 2 * jj));
    }
    w4[wi] = word;
  }
  uint4* dst = dst_words + (size_t)out_r * (K / 64);
  if constexpr (K == 2560) reinterpret_cast<uint32_t*>(dst + L)[k] = w4[4];
  dst[k] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
  dst_scales[(size_t)out_r * L + k] = sh;
}

using dq2_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

// Coarse 2-bit draft GEMV (576 or 704 B/row), zero-padded to 128-row blocks.
// 1 block = 128 output rows (8 waves x 16 rows/wave, 4 rows/step).
// Precomputes lane-wise 1.5*sum(x) once per workgroup so inner loop uses a single __hsub2(hh, bias).
// Skips global logit writes (rescore outputs exact top-2048 logits) and emits 2 per-64-row max
// candidates (val, orig_128_blk) per block.
template <int NR, int K>
__global__ __launch_bounds__(256) void k_draft_q2_gemv(
    const uint4* __restrict__ words, const __half* __restrict__ scales,
    const __half* __restrict__ xh, const int* __restrict__ dv_ids, int n, int n_rows,
    float* __restrict__ cand_val, int* __restrict__ cand_blk) {
  static_assert(NR >= 1 && NR <= 8, "NR in 1..8");
  constexpr int H = K / 2;  // K / 2 half2 elements
  extern __shared__ uint32_t dq2_xs_raw[];
  const __half2* xs = reinterpret_cast<const __half2*>(dq2_xs_raw);
  __shared__ float wmax_v[8][NR];
  __shared__ int wmax_row[8][NR];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const uint32_t* xh_u32 = reinterpret_cast<const uint32_t*>(xh);
  for (int i = tid; i < NR * H; i += 256) dq2_xs_raw[i] = (i < n * H) ? xh_u32[i] : 0u;
  __syncthreads();

  // Precompute 1.5 * sum_{m=0..K/64-1}(x_lo + x_hi) per lane once per workgroup.
  float xsum[NR];
#pragma unroll
  for (int r = 0; r < NR; r++) {
    float s = 0.f;
    if (r < n) {
#pragma unroll
      for (int m = 0; m < K / 64; m++) {
        const __half2 h2 = xs[r * H + m * 32 + lane];
        s += __low2float(h2) + __high2float(h2);
      }
    }
    xsum[r] = 1.5f * s;
  }

  const __half2 bias = __float2half2_rn(1024.f);
  float best_v[NR];
  int best_r[NR];
#pragma unroll
  for (int r = 0; r < NR; r++) {
    best_v[r] = -INFINITY;
    best_r[r] = -1;
  }

  const int base = (int)blockIdx.x * 128 + wave * 16;
  auto load4 = [&](int row0, hv2::nt_v4u (&w)[4], float (&sc)[4]) {
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const size_t idx = (size_t)(row0 + q) * 32 + lane;
      const uint4* row = words + (size_t)(row0 + q) * (K / 64);
      w[q] = __builtin_nontemporal_load(reinterpret_cast<const hv2::nt_v4u*>(row + lane));
      const uint16_t sh =
          __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(scales + idx));
      sc[q] = __half2float(__ushort_as_half(sh));
    }
  };

  hv2::nt_v4u raw[4];
  float sc[4];
  load4(base, raw, sc);
  constexpr bool kAhead = (NR == 1);
#pragma unroll 1
  for (int step = 0; step < 4; step++) {
    const int row0 = base + step * 4;
    hv2::nt_v4u nxt[4];
    float nsc[4];
    if constexpr (kAhead) {
      if (step + 1 < 4) load4(base + (step + 1) * 4, nxt, nsc);
    }
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const int row = row0 + q;
      uint32_t w4[5] = {raw[q][0], raw[q][1], raw[q][2], raw[q][3], 0};
      if constexpr (K == 2560) {
        const uint4* tail = words + (size_t)row * 40 + 32;
        w4[4] = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(tail) + lane);
      }
      float part[NR];
#pragma unroll
      for (int r = 0; r < NR; r++) part[r] = 0.f;
#pragma unroll
      for (int wi = 0; wi < K / 512; wi++) {
#pragma unroll
        for (int jj = 0; jj < 8; jj++) {
          const uint32_t h = ((w4[wi] >> (jj * 2)) & 0x00030003u) | 0x64006400u;
          __half2 hh;
          memcpy(&hh, &h, 4);
          const __half2 v = __hsub2(hh, bias);
          dq2_f16x2_t vf;
          memcpy(&vf, &v, 4);
          const int xoff = (wi * 8 + jj) * 32 + lane;
#pragma unroll
          for (int r = 0; r < NR; r++) {
            dq2_f16x2_t xf;
            const __half2 xh2 = xs[r * H + xoff];
            memcpy(&xf, &xh2, 4);
            part[r] = __builtin_amdgcn_fdot2(vf, xf, part[r], false);
          }
        }
        if constexpr (NR >= 2) {
#pragma unroll
          for (int r = 0; r < NR; r++) asm volatile("" : "+v"(part[r]));
        }
        __builtin_amdgcn_sched_barrier(0);
      }
      if (row < n_rows) {
#pragma unroll
        for (int r = 0; r < NR; r++) {
          if (r >= n) break;
          float val = (part[r] - xsum[r]) * sc[q];
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) val += __shfl_xor(val, off, 32);
          if (lane == 0 && val > best_v[r]) {
            best_v[r] = val;
            best_r[r] = row;
          }
        }
      }
    }
    if (step + 1 < 4) {
      if constexpr (kAhead) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
          raw[q] = nxt[q];
          sc[q] = nsc[q];
        }
      } else {
        load4(base + (step + 1) * 4, raw, sc);
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int r = 0; r < NR; r++) {
      wmax_v[wave][r] = best_v[r];
      wmax_row[wave][r] = best_r[r];
    }
  }
  __syncthreads();

  if (tid < 2 * n) {
    const int r = tid >> 1;
    const int half = tid & 1;
    const int w0 = half * 4;
    float bv = wmax_v[w0][r];
    int br = wmax_row[w0][r];
#pragma unroll
    for (int i = 1; i < 4; i++) {
      const float cv = wmax_v[w0 + i][r];
      const int cr = wmax_row[w0 + i][r];
      if (cv > bv || (cv == bv && cr >= 0 && (br < 0 || cr < br))) {
        bv = cv;
        br = cr;
      }
    }
    const int n_cand = (int)gridDim.x * 2;
    const size_t cidx = (size_t)r * n_cand + (size_t)blockIdx.x * 2 + half;
    cand_val[cidx] = bv;
    cand_blk[cidx] = (br >= 0) ? ((dv_ids ? dv_ids[br] : br) >> 7) : -1;
  }
}

// Fast cooperative Top-16 distinct original 128-row block selector.
// Grid: n, Block: 256 (supports n_cand <= 4096 entirely in registers).
__global__ __launch_bounds__(256) void k_draft_q2_select_top16(
    const float* __restrict__ cand_val, const int* __restrict__ cand_blk,
    int n_cand, int* __restrict__ chosen) {
  __shared__ float s_wv[8];
  __shared__ int s_wb[8];
  __shared__ int s_win;
  const int r = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const float* cv = cand_val + (size_t)r * n_cand;
  const int* cb = cand_blk + (size_t)r * n_cand;

  float lv[16];
  int lb[16];
  int cnt = 0;
  for (int j = tid; j < n_cand && cnt < 16; j += 256) {
    lv[cnt] = cv[j];
    lb[cnt] = cb[j];
    cnt++;
  }

  for (int rd = 0; rd < 16; rd++) {
    float bv = -INFINITY;
    int bi = -1;
    for (int i = 0; i < cnt; i++) {
      const int b = lb[i];
      if (b < 0) continue;
      const float v = lv[i];
      if (bi < 0 || v > bv || (v == bv && b < bi)) {
        bv = v;
        bi = b;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int oi = __shfl_xor(bi, off, 32);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      s_wv[w] = bv;
      s_wb[w] = bi;
    }
    __syncthreads();
    if (tid == 0) {
      float tbv = s_wv[0];
      int tbi = s_wb[0];
#pragma unroll
      for (int i = 1; i < 8; i++) {
        const int oi = s_wb[i];
        const float ov = s_wv[i];
        if (oi >= 0 && (tbi < 0 || ov > tbv || (ov == tbv && oi < tbi))) {
          tbv = ov;
          tbi = oi;
        }
      }
      s_win = tbi;
      chosen[r * 16 + rd] = tbi;
    }
    __syncthreads();
    const int win = s_win;
    if (win < 0) {
      if (tid == 0) {
        for (int k = rd + 1; k < 16; k++) chosen[r * 16 + k] = -1;
      }
      return;
    }
    for (int i = 0; i < cnt; i++) {
      if (lb[i] == win) lb[i] = -1;
    }
  }
}

// Compute split-K=4 exact ht/ht4r/ht4 partials for the 16 chosen blocks per row using
// already input-rotated xh [n][K]. Grid: (4, 16, n), Block: 256.
template <int HMode = 2>
__global__ __launch_bounds__(256) void k_draft_q2_rescore_ht(
    const uint8_t* __restrict__ codes, const __half* __restrict__ xh,
    const int* __restrict__ chosen, int K, float* __restrict__ partial) {
  __shared__ float s_xh[640];   // up to 5 tiles x 128 floats (K=2560, KS=4)
  __shared__ float s_zw[1024];  // 8 waves x 128 floats
  const int s = (int)blockIdx.x;
  const int slot = (int)blockIdx.y;
  const int r = (int)blockIdx.z;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;

  const int blk = chosen[r * 16 + slot];
  if (blk < 0) return;

  const int ntx = K >> 7;
  const int tpb = ntx / 4;  // 4 tiles for 2048, 5 for 2560
  const int tx0 = s * tpb;
  const __half* xr = xh + (size_t)r * K + tx0 * 128;
  for (int i = tid; i < tpb * 128; i += 256) s_xh[i] = __half2float(xr[i]);
  __syncthreads();

  float acc[8];
#pragma unroll
  for (int q = 0; q < 8; q++) acc[q] = 0.f;
  const int h = lane >> 4;
  const uint8_t* base = codes + ((size_t)blk * ntx + tx0) * 8192 + w * 1024 + lane * 4;
  uint32_t nxt[8];
#pragma unroll
  for (int q = 0; q < 8; q++) nxt[q] = *(const uint32_t*)(base + q * 128);

  for (int t = 0; t < tpb; t++) {
    uint32_t cw[8];
#pragma unroll
    for (int q = 0; q < 8; q++) cw[q] = nxt[q];
    if (t + 1 < tpb) {
      const uint8_t* tb = base + (size_t)(t + 1) * 8192;
#pragma unroll
      for (int q = 0; q < 8; q++) nxt[q] = *(const uint32_t*)(tb + q * 128);
    }
    const float* xt = s_xh + t * 128 + w * 16 + h * 8;
    const float4 xa = *(const float4*)xt;
    const float4 xb = *(const float4*)(xt + 4);
    const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
    for (int q = 0; q < 8; q++) {
      const uint32_t cur = cw[q];
      const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
      const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                                 (int)0xfedcba98, false, false);
      const uint32_t prev = (lane & 15) ? rr : xx;
      float wv[8];
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        hv2::ht_mode_val2<HMode>(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e),
                                 __builtin_amdgcn_alignbit(prev, cur, 24 - 4 * e),
                                 wv[e], wv[e + 1]);
      }
      float sm = acc[q];
#pragma unroll
      for (int e = 0; e < 8; e++) sm = fmaf(wv[e], xv[e], sm);
      acc[q] = sm;
    }
  }
#pragma unroll
  for (int q = 0; q < 8; q++) acc[q] += __shfl_xor(acc[q], 16, 32);
  if (lane < 16) {
#pragma unroll
    for (int q = 0; q < 8; q++) s_zw[w * 128 + q * 16 + lane] = acc[q];
  }
  __syncthreads();
  if (tid < 128) {
    float sm = s_zw[tid];
#pragma unroll
    for (int v = 1; v < 8; v++) sm += s_zw[v * 128 + tid];
    partial[(((size_t)r * 16 + slot) * 4 + s) * 128 + tid] = sm;
  }
}

// Planar Q8_0 output head. One wave per row, four independent partials
// so the compact output reduction can share the HT layout.
__global__ __launch_bounds__(256) void k_draft_q2_rescore_q8(
    const int8_t* __restrict__ codes, const __half* __restrict__ scales,
    const float* __restrict__ x, const int* __restrict__ chosen,
    float* __restrict__ partial) {
  const int r = blockIdx.z, slot = blockIdx.y, row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int blk = chosen[r * 16 + slot];
  if (blk < 0) return;
  const int lane = threadIdx.x & 31;
  const int gid = blk * 128 + row;
  const int8_t* q = codes + (size_t)gid * 2560;
  float acc[4] = {};
#pragma unroll
  for (int i = 0; i < 10; i++) {
    const int c = i * 256 + lane * 8;
    const int8_t* v = q + c;
    const float sc = __half2float(scales[(size_t)gid * 80 + c / 32]);
#pragma unroll
    for (int j = 0; j < 8; j++)
      acc[j & 3] = fmaf((float)v[j] * sc, x[r * 2560 + c + j], acc[j & 3]);
  }
#pragma unroll
  for (int j = 0; j < 4; j++) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc[j] += __shfl_xor(acc[j], off, 32);
    if (!lane) partial[((r * 16 + slot) * 4 + j) * 128 + row] = acc[j];
  }
}

QWENOX_TU_API void launch_k_draft_q2_rescore_q8(const int8_t* codes, const __half* scales,
                                               const float* x, const int* chosen, int n,
                                               float* partial, hipStream_t st_) {
  k_draft_q2_rescore_q8<<<dim3(16, 16, n), 256, 0, st_>>>(codes, scales, x, chosen, partial);
}

// Combine split-K=4 partials for all 16 rescored blocks (2048 tokens per row),
// run FWHT-128 + svh for HT, write compact logits [n][2048] + global token ids [n][2048],
// and compute exact argmax global token id + top-1 softmax probability over the 2048 exact tokens.
// Grid: n, Block: 512 (16 waves = 16 blocks).
__global__ __launch_bounds__(512) void k_draft_q2_rescore_out(
    const float* __restrict__ partial, const int* __restrict__ chosen,
    const float* __restrict__ svh, float* __restrict__ out_logits,
    int* __restrict__ out_ids, int* __restrict__ out_amx, float* __restrict__ out_conf) {
  __shared__ float s_wmax[16];
  __shared__ int s_wid[16];
  __shared__ float s_wse[16];
  __shared__ float s_gmax;
  const int r = (int)blockIdx.x;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;  // 0..15
  const int blk = chosen[r * 16 + w];

  float v[4];
  int g[4];
  float lmax = -INFINITY;
  int lgid = 0;
  if (blk >= 0) {
    const float* p = partial + ((size_t)r * 16 + w) * 4 * 128;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int c = j * 32 + lane;
      v[j] = p[c] + p[128 + c] + p[256 + c] + p[384 + c];
    }
    if (svh) hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int c = j * 32 + lane;
      const int gid = blk * 128 + c;
      const float lv = svh ? v[j] * hv2::kRs128 * svh[gid] : v[j];
      v[j] = lv;
      g[j] = gid;
      const size_t oidx = (size_t)r * 2048 + (size_t)w * 128 + c;
      if (out_logits) out_logits[oidx] = lv;
      if (out_ids) out_ids[oidx] = gid;
      if (lv > lmax || (lv == lmax && gid < lgid)) {
        lmax = lv;
        lgid = gid;
      }
    }
  } else {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      v[j] = -INFINITY;
      g[j] = 0;
      const size_t oidx = (size_t)r * 2048 + (size_t)w * 128 + j * 32 + lane;
      if (out_logits) out_logits[oidx] = -INFINITY;
      if (out_ids) out_ids[oidx] = 0;
    }
  }

  // Wave argmax reduction
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(lmax, off, 32);
    const int oi = __shfl_xor(lgid, off, 32);
    if (ov > lmax || (ov == lmax && oi < lgid)) {
      lmax = ov;
      lgid = oi;
    }
  }
  if (lane == 0) {
    s_wmax[w] = lmax;
    s_wid[w] = lgid;
  }
  __syncthreads();
  if (tid == 0) {
    float gm = s_wmax[0];
    int gi = s_wid[0];
#pragma unroll
    for (int i = 1; i < 16; i++) {
      if (s_wmax[i] > gm || (s_wmax[i] == gm && s_wid[i] < gi)) {
        gm = s_wmax[i];
        gi = s_wid[i];
      }
    }
    s_gmax = gm;
    if (out_amx) out_amx[r] = gi;
  }
  __syncthreads();

  if (out_conf) {
    const float gm = s_gmax;
    float se = 0.f;
    if (blk >= 0) {
#pragma unroll
      for (int j = 0; j < 4; j++) se += __expf(v[j] - gm);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) se += __shfl_xor(se, off, 32);
    if (lane == 0) s_wse[w] = se;
    __syncthreads();
    if (tid == 0) {
      float tot = s_wse[0];
#pragma unroll
      for (int i = 1; i < 16; i++) tot += s_wse[i];
      out_conf[r] = (tot > 0.f) ? (1.f / tot) : 1.f;
    }
  }
}

QWENOX_TU_API void launch_k_ht_deq_inrot_f16(int ntiles, const uint8_t* codes, const float* svh,
                                             __half* out, int K, int hmode, hipStream_t st_) {
  if (hmode == 1)
    k_ht_deq_inrot_f16<1><<<ntiles, 256, 0, st_>>>(codes, svh, out, K);
  else if (hmode == 2)
    k_ht_deq_inrot_f16<2><<<ntiles, 256, 0, st_>>>(codes, svh, out, K);
  else
    k_ht_deq_inrot_f16<0><<<ntiles, 256, 0, st_>>>(codes, svh, out, K);
}
QWENOX_TU_API void launch_k_f16_chunk_gather_q2(const __half* src_f16, uint64_t r0, uint64_t cr,
                                                int K, const int* dv_ids, uint4* dst_words,
                                                __half* dst_scales, int n_out, hipStream_t st_) {
  const unsigned grid = (unsigned)((n_out + 7) / 8);
  if (K == 2560)
    k_f16_chunk_gather_q2<2560><<<grid, 256, 0, st_>>>(
        src_f16, r0, cr, dv_ids, dst_words, dst_scales, n_out);
  else
    k_f16_chunk_gather_q2<2048><<<grid, 256, 0, st_>>>(
        src_f16, r0, cr, dv_ids, dst_words, dst_scales, n_out);
}
template <int K>
static void draft_q2_gemv_impl(const uint4* words, const __half* scales,
                                                const __half* xh, const int* dv_ids, int n,
                                                int n_rows, float* cand_val, int* cand_blk,
                                                hipStream_t st_) {
  const unsigned gx = (unsigned)((n_rows + 127) / 128);
  if (n == 1)
    k_draft_q2_gemv<1, K><<<gx, 256, 1 * K * 2, st_>>>(
        words, scales, xh, dv_ids, n, n_rows, cand_val, cand_blk);
  else if (n <= 2)
    k_draft_q2_gemv<2, K><<<gx, 256, 2 * K * 2, st_>>>(
        words, scales, xh, dv_ids, n, n_rows, cand_val, cand_blk);
  else if (n <= 4)
    k_draft_q2_gemv<4, K><<<gx, 256, 4 * K * 2, st_>>>(
        words, scales, xh, dv_ids, n, n_rows, cand_val, cand_blk);
  else
    k_draft_q2_gemv<8, K><<<gx, 256, 8 * K * 2, st_>>>(
        words, scales, xh, dv_ids, n, n_rows, cand_val, cand_blk);
}
QWENOX_TU_API void launch_k_draft_q2_gemv(const uint4* words, const __half* scales,
                                          const __half* xh, const int* dv_ids, int n, int K,
                                          int n_rows, float* cand_val, int* cand_blk,
                                          hipStream_t st_) {
  const auto fn = K == 2560 ? draft_q2_gemv_impl<2560> : draft_q2_gemv_impl<2048>;
  fn(words, scales, xh, dv_ids, n, n_rows, cand_val, cand_blk, st_);
}
QWENOX_TU_API void launch_k_draft_q2_select_top16(const float* cand_val, const int* cand_blk,
                                                  int n_cand, int n, int* chosen,
                                                  hipStream_t st_) {
  k_draft_q2_select_top16<<<(unsigned)n, 256, 0, st_>>>(cand_val, cand_blk, n_cand, chosen);
}
QWENOX_TU_API void launch_k_draft_q2_rescore_ht(const uint8_t* codes, const __half* xh,
                                                const int* chosen, int K, int n, float* partial,
                                                int hmode, hipStream_t st_) {
  const dim3 grid(4u, 16u, (unsigned)n);
  if (hmode == 1)
    k_draft_q2_rescore_ht<1><<<grid, 256, 0, st_>>>(codes, xh, chosen, K, partial);
  else if (hmode == 2)
    k_draft_q2_rescore_ht<2><<<grid, 256, 0, st_>>>(codes, xh, chosen, K, partial);
  else
    k_draft_q2_rescore_ht<0><<<grid, 256, 0, st_>>>(codes, xh, chosen, K, partial);
}
QWENOX_TU_API void launch_k_draft_q2_rescore_out(const float* partial, const int* chosen,
                                                 const float* svh, int n, float* out_logits,
                                                 int* out_ids, int* out_amx, float* out_conf,
                                                 hipStream_t st_) {
  k_draft_q2_rescore_out<<<(unsigned)n, 512, 0, st_>>>(
      partial, chosen, svh, out_logits, out_ids, out_amx, out_conf);
}
#endif  // !QWENOX_HGN_V2_Q6_ONLY && !QWENOX_HGN_V2_Q8_ONLY

#if !defined(QWENOX_HGN_V2_Q8_ONLY)
// --- q6g64 (dtype 24) --------------------------------------------------------
// Row r at r * st (st = align16(13 C / 16)): C/2 B low nibbles (even col =
// low), C/4 B high-2-bit plane (byte k/4, bits 2(k%4)), C/64 x (f16 scale,
// f16 bias). W = code * scale + bias.
#ifndef QWENOX_ENGINE_KERNELS_H
__host__ __device__ constexpr uint64_t q6g64_stride(uint64_t C) {
  return ((13 * C / 16) + 15) & ~15ull;
}
#endif  // QWENOX_ENGINE_KERNELS_H

// LPR lanes per row, groups strided by LPR; y[p*ys + r].
template <int P, typename TX, int LPR>
__global__ __launch_bounds__(256) void k_q6g64_gemv(const uint8_t* __restrict__ wq,
                                                    const TX* __restrict__ x, uint64_t xs,
                                                    float* __restrict__ y, uint64_t ys, int R,
                                                    int C, int st) {
  const int tid = threadIdx.x;
  const int r = blockIdx.x * (256 / LPR) + tid / LPR;
  const int li = tid % LPR;
  if (r >= R) return;  // whole LPR groups exit together
  const uint8_t* row = wq + (size_t)r * st;
  const int ng = C >> 6;
  float acc[P];
#pragma unroll
  for (int p = 0; p < P; p++) acc[p] = 0.f;
  for (int g = li; g < ng; g += LPR) {
    const uint4 l0 = *(const uint4*)(row + g * 32), l1 = *(const uint4*)(row + g * 32 + 16);
    const uint4 hp = *(const uint4*)(row + C / 2 + g * 16);
    const uint32_t sb = *(const uint32_t*)(row + 3 * C / 4 + g * 4);
    const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
    const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
    const uint32_t lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    const uint32_t hw[4] = {hp.x, hp.y, hp.z, hp.w};
    float dx[P], sx[P];
#pragma unroll
    for (int p = 0; p < P; p++) dx[p] = sx[p] = 0.f;
#pragma unroll
    for (int i8 = 0; i8 < 8; i8++) {
      float cf[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t lo = (lw[i8] >> (4 * e)) & 15u;
        const uint32_t hi = (hw[i8 >> 1] >> (2 * ((i8 & 1) * 8 + e))) & 3u;
        cf[e] = (float)(lo | (hi << 4));
      }
#pragma unroll
      for (int p = 0; p < P; p++) {
        float xv[8];
        hv2::ldx8(x + (size_t)p * xs + g * 64 + i8 * 8, xv);
#pragma unroll
        for (int e = 0; e < 8; e++) {
          dx[p] = fmaf(cf[e], xv[e], dx[p]);
          sx[p] += xv[e];
        }
      }
    }
#pragma unroll
    for (int p = 0; p < P; p++) acc[p] += sc * dx[p] + bi * sx[p];
  }
  if constexpr (LPR <= 32) {
#pragma unroll
    for (int p = 0; p < P; p++)
#pragma unroll
      for (int off = LPR / 2; off > 0; off >>= 1) acc[p] += __shfl_xor(acc[p], off, LPR);
    if (li == 0)
#pragma unroll
      for (int p = 0; p < P; p++) y[(size_t)p * ys + r] = acc[p];
  } else {
    // aggr 10-05: LPR = 256 (one row per block) for the K=10240 HC mix-down /
    // inject: the LPR=32 form ran 40 blocks for R=320 (192 us, 13 GB/s at
    // P=7). Wave shfl tree, then a fixed-order sum of the 8 wave partials.
    static_assert(LPR == 256, "LPR > 32 means one 256-lane row per block");
    __shared__ float red[P][8];
#pragma unroll
    for (int p = 0; p < P; p++)
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc[p] += __shfl_xor(acc[p], off, 32);
    if ((tid & 31) == 0)
#pragma unroll
      for (int p = 0; p < P; p++) red[p][tid >> 5] = acc[p];
    __syncthreads();
    if (tid < P) {
      float s = red[tid][0];
#pragma unroll
      for (int w = 1; w < 8; w++) s += red[tid][w];
      y[(size_t)tid * ys + r] = s;
    }
  }
}

// 11-27 tune (GGUF q6 dense, tools/q6g64_tune_bench.cu): 2 rows per warp
// with next-group prefetch for the mid-size LPR=32 shapes (C in [1024,4096),
// R >= 640). Each row keeps the per-lane group order (g = li; g += LPR) and
// the shfl reduction tree of k_q6g64_gemv, so every row is bit-identical to
// it; the odd-row duplicate read is never stored (as k_q8g32_gemv_mr).
// Measured gfx1151 P=1: qkv 10240x2560 +6.2%, in_z 6144x2560 +4.3%,
// q_proj 12288x2560 +5.2%, shexp gu 640x2560 +10.1%, lm_head +4.7%;
// R < 640 and C >= 4096 stay on k_q6g64_gemv (dispatch in q6g64_gemv_p).
template <int P, typename TX>
__global__ __launch_bounds__(256) void k_q6g64_gemv_r2(const uint8_t* __restrict__ wq,
                                                       const TX* __restrict__ x, uint64_t xs,
                                                       float* __restrict__ y, uint64_t ys, int R,
                                                       int C, int st) {
  constexpr int LPR = 32;
  const int tid = threadIdx.x;
  const int r0 = (blockIdx.x * (256 / LPR) + tid / LPR) * 2;
  const int li = tid % LPR;
  if (r0 >= R) return;
  const bool has1 = r0 + 1 < R;
  const uint8_t* row0 = wq + (size_t)r0 * st;
  const uint8_t* row1 = wq + (has1 ? r0 + 1 : r0) * st;
  const int ng = C >> 6;
  float acc0[P], acc1[P];
#pragma unroll
  for (int p = 0; p < P; p++) { acc0[p] = 0.f; acc1[p] = 0.f; }
  uint4 a_l0, a_l1, a_hp, b_l0, b_l1, b_hp;
  uint32_t a_sb = 0, b_sb = 0;
  const bool has0 = li < ng;
  if (has0) {
    a_l0 = *(const uint4*)(row0 + li * 32);
    a_l1 = *(const uint4*)(row0 + li * 32 + 16);
    a_hp = *(const uint4*)(row0 + C / 2 + li * 16);
    a_sb = *(const uint32_t*)(row0 + 3 * C / 4 + li * 4);
    b_l0 = *(const uint4*)(row1 + li * 32);
    b_l1 = *(const uint4*)(row1 + li * 32 + 16);
    b_hp = *(const uint4*)(row1 + C / 2 + li * 16);
    b_sb = *(const uint32_t*)(row1 + 3 * C / 4 + li * 4);
  }
  for (int g = li; g < ng; g += LPR) {
    const uint4 al0 = a_l0, al1 = a_l1, ahp = a_hp, bl0 = b_l0, bl1 = b_l1, bhp = b_hp;
    const uint32_t asb = a_sb, bsb = b_sb;
    const int gn = g + LPR;
    if (gn < ng) {
      a_l0 = *(const uint4*)(row0 + gn * 32);
      a_l1 = *(const uint4*)(row0 + gn * 32 + 16);
      a_hp = *(const uint4*)(row0 + C / 2 + gn * 16);
      a_sb = *(const uint32_t*)(row0 + 3 * C / 4 + gn * 4);
      b_l0 = *(const uint4*)(row1 + gn * 32);
      b_l1 = *(const uint4*)(row1 + gn * 32 + 16);
      b_hp = *(const uint4*)(row1 + C / 2 + gn * 16);
      b_sb = *(const uint32_t*)(row1 + 3 * C / 4 + gn * 4);
    }
    const float sca = __half2float(__ushort_as_half((unsigned short)(asb & 0xffffu)));
    const float bia = __half2float(__ushort_as_half((unsigned short)(asb >> 16)));
    const float scb = __half2float(__ushort_as_half((unsigned short)(bsb & 0xffffu)));
    const float bib = __half2float(__ushort_as_half((unsigned short)(bsb >> 16)));
    const uint32_t lw_a[8] = {al0.x, al0.y, al0.z, al0.w, al1.x, al1.y, al1.z, al1.w};
    const uint32_t hw_a[4] = {ahp.x, ahp.y, ahp.z, ahp.w};
    const uint32_t lw_b[8] = {bl0.x, bl0.y, bl0.z, bl0.w, bl1.x, bl1.y, bl1.z, bl1.w};
    const uint32_t hw_b[4] = {bhp.x, bhp.y, bhp.z, bhp.w};
    float dx0[P], sx0[P], dx1[P], sx1[P];
#pragma unroll
    for (int p = 0; p < P; p++) { dx0[p] = sx0[p] = 0.f; dx1[p] = sx1[p] = 0.f; }
#pragma unroll
    for (int i8 = 0; i8 < 8; i8++) {
      float cf_a[8], cf_b[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t lo = (lw_a[i8] >> (4 * e)) & 15u;
        const uint32_t hi = (hw_a[i8 >> 1] >> (2 * ((i8 & 1) * 8 + e))) & 3u;
        cf_a[e] = (float)(lo | (hi << 4));
        const uint32_t lob = (lw_b[i8] >> (4 * e)) & 15u;
        const uint32_t hib = (hw_b[i8 >> 1] >> (2 * ((i8 & 1) * 8 + e))) & 3u;
        cf_b[e] = (float)(lob | (hib << 4));
      }
#pragma unroll
      for (int p = 0; p < P; p++) {
        float xv[8];
        hv2::ldx8(x + (size_t)p * xs + g * 64 + i8 * 8, xv);
#pragma unroll
        for (int e = 0; e < 8; e++) {
          dx0[p] = fmaf(cf_a[e], xv[e], dx0[p]);
          sx0[p] += xv[e];
          dx1[p] = fmaf(cf_b[e], xv[e], dx1[p]);
          sx1[p] += xv[e];
        }
      }
    }
#pragma unroll
    for (int p = 0; p < P; p++) {
      acc0[p] += sca * dx0[p] + bia * sx0[p];
      acc1[p] += scb * dx1[p] + bib * sx1[p];
    }
  }
#pragma unroll
  for (int p = 0; p < P; p++) {
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) {
      acc0[p] += __shfl_xor(acc0[p], off, LPR);
      acc1[p] += __shfl_xor(acc1[p], off, LPR);
    }
  }
  if (li == 0)
#pragma unroll
    for (int p = 0; p < P; p++) {
      y[(size_t)p * ys + r0] = acc0[p];
      if (has1) y[(size_t)p * ys + r0 + 1] = acc1[p];
    }
}

// aggr 10-05: split-K q6g64 GEMV for the K=10240 HC mix-down at P<=8. The
// LPR=32 kernel ran 40 blocks (R=320 / 8 rows) with 5 serial groups per lane
// (~192 us, latency-bound). Here blockIdx.y = K slice of gps groups; partial
// part[s][p][r] (same per-lane group order inside a slice, then the slices are
// summed in order by k_q6g64_skred) -> deterministic, not bit-identical to
// the LPR=32 kernel (different summation tree).
template <int P, typename TX>
__global__ __launch_bounds__(256) void k_q6g64_gemv_sk(const uint8_t* __restrict__ wq,
                                                       const TX* __restrict__ x, uint64_t xs,
                                                       float* __restrict__ part, int R, int C,
                                                       int st, int gps) {
  // One wave per row; 8 lanes share a 64-col group (lane sub = 8-elem slice
  // i8), 4 groups per wave step -> a wave's x loads are 512 contiguous bytes
  // (the LPR=32 kernel's lanes were 128 B apart: 32 lines per load).
  constexpr int LPR = 32;
  const int tid = threadIdx.x;
  const int r = blockIdx.x * (256 / LPR) + tid / LPR;
  const int li = tid % LPR;
  const int sub = li & 7, gq = li >> 3;
  const int s = blockIdx.y;
  if (r >= R) return;
  const uint8_t* row = wq + (size_t)r * st;
  const int g0 = s * gps, g1 = min(C >> 6, g0 + gps);
  float acc[P];
#pragma unroll
  for (int p = 0; p < P; p++) acc[p] = 0.f;
  for (int g = g0 + gq; g < g1; g += 4) {
    const uint32_t lw = *(const uint32_t*)(row + g * 32 + sub * 4);
    const uint32_t hw = *(const uint32_t*)(row + C / 2 + g * 16 + (sub >> 1) * 4);
    const uint32_t sb = *(const uint32_t*)(row + 3 * C / 4 + g * 4);
    const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
    const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
    float cf[8];
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const uint32_t lo = (lw >> (4 * e)) & 15u;
      const uint32_t hi = (hw >> (2 * ((sub & 1) * 8 + e))) & 3u;
      cf[e] = (float)(lo | (hi << 4));
    }
#pragma unroll
    for (int p = 0; p < P; p++) {
      float xv[8];
      hv2::ldx8(x + (size_t)p * xs + g * 64 + sub * 8, xv);
      float dx = 0.f, sx = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        dx = fmaf(cf[e], xv[e], dx);
        sx += xv[e];
      }
      acc[p] += sc * dx + bi * sx;
    }
  }
#pragma unroll
  for (int p = 0; p < P; p++)
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1) acc[p] += __shfl_xor(acc[p], off, LPR);
  if (li == 0)
#pragma unroll
    for (int p = 0; p < P; p++) part[((size_t)s * P + p) * R + r] = acc[p];
}
template <int P>
__global__ void k_q6g64_skred(const float* __restrict__ part, float* __restrict__ y,
                              uint64_t ys, int R, int ns) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= P * R) return;
  const int p = i / R, r = i % R;
  float v = part[(size_t)p * R + r];
  for (int s = 1; s < ns; s++) v += part[((size_t)s * P + p) * R + r];
  y[(size_t)p * ys + r] = v;
}

// --- k_q6g64_wmma: row-invariant WMMA q6g64 GEMV (dense WMMA, 10-12) -------
// y[p][r] = sum_g sc_g[r] * (sum_k c_k x_pk) + bi_g[r] * (sum_k x_pk), 64-col
// groups g. The 6-bit codes c (0..63) are exact in f16, so W is never rounded:
// the per-group dot runs on v_wmma_f32_16x16x16_f16 (x -> f16 is the only new
// rounding), scale / bias are applied per group in f32, and the bias term uses
// the f32 group sum of the ORIGINAL x (fixed 8-lane tree). Block = 8 waves as
// RW (16-row tiles) x KW (groups interleaved g = g0+kw, g0+kw+KW, ...), one K
// slice of gps groups per blockIdx.y; KW partials summed in kw order in LDS,
// slices summed in s order by k_q6g64_wred. RW/KW/gps/ns are functions of the
// shape only and every output (p, r) only reads x row p -> row-invariant for
// P = 1..16*NPT (any P, any position in the batch).
// WMMA operands as k_ht_wmma: A = x rows (A(r,k): r<8 lane 2r, r>=8 lane
// 17+2(r-8)), B = weight rows (lane c / 16+c: row c, each decodes 8 of the 16
// cols, one permlanex16 swap), C(r,c) = lane c + 16*(r>=8), elem r%8.
template <int NPT, int RW, int KW, typename TX>
__global__ __launch_bounds__(256) void k_q6g64_wmma(const uint8_t* __restrict__ wq,
                                                    const TX* __restrict__ x, uint64_t xs,
                                                    float* __restrict__ out, uint64_t ys, int R,
                                                    int C, int st, int gps, int P) {
  static_assert(RW * KW == 8, "8 waves");
  __shared__ float sxs[48 * 64];              // [p][gl] f32 group sums, gps <= 64
  __shared__ float red[8][16 * NPT][16];      // per-wave partial tiles
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int rw = w / KW, kw = w % KW;
  const int s = blockIdx.y;
  const int ng = C >> 6;
  const int g0 = s * gps, g1 = min(ng, g0 + gps), nsl = g1 - g0;
  const int n = lane & 15, h = lane >> 4;
  const int r0 = (blockIdx.x * RW + rw) * 16;
  const uint8_t* row = wq + (size_t)(r0 + n) * st;  // R % (16*RW) == 0 (host)
  // weight group data, double-buffered: group g+KW is loaded while g computes;
  // the first group is issued before the x group-sum prologue
  uint4 cl0, cl1, chp, nl0, nl1, nhp;
  uint32_t csb = 0, nsb = 0;
  int g = g0 + kw;
  if (g < g1) {
    cl0 = *(const uint4*)(row + g * 32);
    cl1 = *(const uint4*)(row + g * 32 + 16);
    chp = *(const uint4*)(row + C / 2 + g * 16);
    csb = *(const uint32_t*)(row + 3 * C / 4 + g * 4);
  }
  for (int i = tid; i < P * nsl * 8; i += 256) {  // 8-lane groups stay whole
    const int sub = i & 7, pg = i >> 3, p = pg / nsl, gl = pg - p * nsl;
    float xv[8];
    hv2::ldx8(x + (size_t)p * xs + (size_t)(g0 + gl) * 64 + sub * 8, xv);
    float t = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
    t += __shfl_xor(t, 1, 8);
    t += __shfl_xor(t, 2, 8);
    t += __shfl_xor(t, 4, 8);
    if (sub == 0) sxs[p * nsl + gl] = t;
  }
  __syncthreads();
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  htw_v8f acc[NPT];
#pragma unroll
  for (int i = 0; i < NPT; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) acc[i][e] = 0.f;
  const __half2 k1024 = __half2half2(__float2half(1024.f));
  for (; g < g1; g += KW) {
    if (g + KW < g1) {
      const int gn = g + KW;
      nl0 = *(const uint4*)(row + gn * 32);
      nl1 = *(const uint4*)(row + gn * 32 + 16);
      nhp = *(const uint4*)(row + C / 2 + gn * 16);
      nsb = *(const uint32_t*)(row + 3 * C / 4 + gn * 4);
    }
    const uint4 l0 = cl0, l1 = cl1, hp = chp;
    const uint32_t sb = csb;
    cl0 = nl0;
    cl1 = nl1;
    chp = nhp;
    csb = nsb;
    const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
    const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
    const uint32_t lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    const uint32_t hw[4] = {hp.x, hp.y, hp.z, hp.w};
    htw_v8f d[NPT];
#pragma unroll
    for (int i = 0; i < NPT; i++)
#pragma unroll
      for (int e = 0; e < 8; e++) d[i][e] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 4; ks++) {
      // this lane: weight row n, cols 16ks + 8h .. +7 of the group
      const uint32_t lo = h ? lw[2 * ks + 1] : lw[2 * ks];
      const uint32_t hi = hw[ks] >> (16 * h);
      uint32_t own[4], oth[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const uint32_t c0 = ((lo >> (8 * j)) & 15u) | (((hi >> (4 * j)) & 3u) << 4);
        const uint32_t c1 = ((lo >> (8 * j + 4)) & 15u) | (((hi >> (4 * j + 2)) & 3u) << 4);
        const uint32_t u = (0x6400u | c0) | ((0x6400u | c1) << 16);  // f16 1024 + c, exact
        const __half2 v = __hsub2(*(const __half2*)&u, k1024);       // c, exact
        own[j] = *(const uint32_t*)&v;
      }
#pragma unroll
      for (int j = 0; j < 4; j++)
        oth[j] = (uint32_t)__builtin_amdgcn_permlanex16((int)own[j], (int)own[j], 0x76543210,
                                                        (int)0xfedcba98, false, false);
      uint32_t bw[8];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        bw[j] = h ? oth[j] : own[j];
        bw[4 + j] = h ? own[j] : oth[j];
      }
      htw_v16h bf;
      memcpy(&bf, bw, 32);
#pragma unroll
      for (int pt = 0; pt < NPT; pt++) {
        const int p = pt * 16 + qrowA;
        uint32_t aw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (p < P) {
          const TX* xp = x + (size_t)p * xs + (size_t)g * 64 + ks * 16;
          float xv[16];
          hv2::ldx8(xp, xv);
          hv2::ldx8(xp + 8, xv + 8);
#pragma unroll
          for (int j = 0; j < 8; j++) {
            const __half2 hv = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
            aw[j] = *(const uint32_t*)&hv;
          }
        }
        htw_v16h af;
        memcpy(&af, aw, 32);
        d[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, d[pt]);
      }
    }
#pragma unroll
    for (int pt = 0; pt < NPT; pt++)
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int p = pt * 16 + h * 8 + e;
        const float sxv = p < P ? sxs[p * nsl + (g - g0)] : 0.f;
        acc[pt][e] = fmaf(bi, sxv, fmaf(sc, d[pt][e], acc[pt][e]));
      }
  }
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) red[w][pt * 16 + h * 8 + e][n] = acc[pt][e];
  __syncthreads();
  for (int i = tid; i < RW * P * 16; i += 256) {
    const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
    float v = red[rwi * KW][p][nn];
#pragma unroll
    for (int k = 1; k < KW; k++) v += red[rwi * KW + k][p][nn];
    const int r = (blockIdx.x * RW + rwi) * 16 + nn;
    if (gridDim.y > 1)
      out[((size_t)s * P + p) * R + r] = v;
    else
      out[(size_t)p * ys + r] = v;
  }
}
#endif  // !QWENOX_HGN_V2_Q8_ONLY

#if !defined(QWENOX_HGN_V2_Q6_ONLY) && !defined(QWENOX_HGN_V2_Q8_ONLY)
// split-K slices of k_q6g64_wmma summed in s order (runtime P)
__global__ void k_q6g64_wred(const float* __restrict__ part, float* __restrict__ y, uint64_t ys,
                             int R, int ns, int P) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= P * R) return;
  const int p = i / R, r = i % R;
  float v = part[(size_t)p * R + r];
  for (int s = 1; s < ns; s++) v += part[((size_t)s * P + p) * R + r];
  y[(size_t)p * ys + r] = v;
}

// One thread per 64-col group -> bf16 W[R][C].
__global__ void k_q6g64_deq_bf16(const uint8_t* __restrict__ wq, uint16_t* __restrict__ out,
                                 int R, int C, int st) {
  const int ng = C >> 6;
  const size_t gi = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= (size_t)R * ng) return;
  const int r = (int)(gi / ng), g = (int)(gi % ng);
  const uint8_t* row = wq + (size_t)r * st;
  const uint4 l0 = *(const uint4*)(row + g * 32), l1 = *(const uint4*)(row + g * 32 + 16);
  const uint4 hp = *(const uint4*)(row + C / 2 + g * 16);
  const uint32_t sb = *(const uint32_t*)(row + 3 * C / 4 + g * 4);
  const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
  const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
  const uint32_t lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
  const uint32_t hw[4] = {hp.x, hp.y, hp.z, hp.w};
  uint16_t* o = out + (size_t)r * C + g * 64;
#pragma unroll
  for (int i8 = 0; i8 < 8; i8++) {
    uint32_t pk[4];
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      uint32_t c0 = ((lw[i8] >> (4 * e)) & 15u) |
                    (((hw[i8 >> 1] >> (2 * ((i8 & 1) * 8 + e))) & 3u) << 4);
      uint32_t c1 = ((lw[i8] >> (4 * (e + 1))) & 15u) |
                    (((hw[i8 >> 1] >> (2 * ((i8 & 1) * 8 + e + 1))) & 3u) << 4);
      pk[e / 2] = (uint32_t)f2bf(fmaf((float)c0, sc, bi)) |
                  ((uint32_t)f2bf(fmaf((float)c1, sc, bi)) << 16);
    }
    *(uint4*)(o + i8 * 8) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
  }
}

// One thread per 8 columns (same arithmetic, bit-identical): adjacent lanes
// read adjacent code bytes and write adjacent 16 B, instead of each lane
// walking its own 128 B group.
__global__ void k_q6g64_deq_bf16_c8(const uint8_t* __restrict__ wq, uint16_t* __restrict__ out,
                                    int R, int C, int st) {
  const int n8 = C >> 3;
  const size_t gi = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (gi >= (size_t)R * n8) return;
  const int r = (int)(gi / n8), k8 = (int)(gi % n8), g = k8 >> 3, i8 = k8 & 7;
  const uint8_t* row = wq + (size_t)r * st;
  const uint32_t lw = *(const uint32_t*)(row + g * 32 + i8 * 4);
  const uint32_t hw = (uint32_t)*(const uint16_t*)(row + C / 2 + g * 16 + i8 * 2);
  const uint32_t sb = *(const uint32_t*)(row + 3 * C / 4 + g * 4);
  const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
  const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
  uint32_t pk[4];
#pragma unroll
  for (int e = 0; e < 8; e += 2) {
    const uint32_t c0 = ((lw >> (4 * e)) & 15u) | (((hw >> (2 * e)) & 3u) << 4);
    const uint32_t c1 = ((lw >> (4 * (e + 1))) & 15u) | (((hw >> (2 * (e + 1))) & 3u) << 4);
    pk[e / 2] = (uint32_t)f2bf(fmaf((float)c0, sc, bi)) |
                ((uint32_t)f2bf(fmaf((float)c1, sc, bi)) << 16);
  }
  *(uint4*)(out + (size_t)r * C + (size_t)k8 * 8) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
}
#endif  // !QWENOX_HGN_V2_Q6_ONLY && !QWENOX_HGN_V2_Q8_ONLY

#if !defined(QWENOX_HGN_V2_Q6_ONLY)
// --- k_q8g32_wmma: row-invariant WMMA q8g32 GEMV (GGUF Q8_0 dense, 10-13) ----
// q8g32 planar (dtype 8): int8 codes [R][C] row-major, then f16 scales [R][C/32]
// (the scale plane is indexed with the FULL tensor row count). y[p][r] =
// sum_g sc_g[r] * (sum_k c_k x_pk) over 32-col groups g. The int8 codes are
// exact in f16 (0x6400 | (c ^ 0x80) = 1024 + c + 128, minus 1152), so W is never
// rounded; the per-group dot runs on v_wmma_f32_16x16x16_f16 (x -> f16 is the
// only new rounding, as k_q6g64_wmma) and the scale is applied per group in f32.
// Block = 8 waves as RW 16-row tiles x KW group lanes (groups g0+kw, +KW, ...);
// one K slice of gps groups per blockIdx.y; KW partials summed in kw order,
// slices summed in s order (k_q6g64_wred). KW / gps are functions of the FULL
// tensor shape only (host q8g32_wmma), never of P, of the row slice or of the
// row's position in the batch -> every output (p, r) is bit-identical for any
// P = 1..16*NPT and any batch composition (concurrent == single-run).
// Lane layout: lane n = lane & 15 owns weight row r0+n; half h = lane >> 4 loads
// the 16 contiguous codes of K step h (cols 16h..16h+15 of the group) and the
// two halves swap with permlanex16 so both hold each step's 16 K values (gfx11
// wave32 B fragment: lanes c and 16+c both carry column c). A fragment and C
// mapping as k_q6g64_wmma. Rows >= R are clamped for loads and not stored.
namespace q8w {
__device__ __forceinline__ void dec4(uint32_t w, uint32_t& lo, uint32_t& hi) {
  const uint32_t x = w ^ 0x80808080u;
  const __half2 k = __half2half2(__float2half(1152.f));
  const uint32_t p0 = __builtin_amdgcn_perm(x, 0x64646464u, 0x01050004u);  // 1024+u0 | 1024+u1
  const uint32_t p1 = __builtin_amdgcn_perm(x, 0x64646464u, 0x03070206u);  // 1024+u2 | 1024+u3
  const __half2 h0 = __hsub2(*(const __half2*)&p0, k), h1 = __hsub2(*(const __half2*)&p1, k);
  lo = *(const uint32_t*)&h0;
  hi = *(const uint32_t*)&h1;
}
}  // namespace q8w

template <int NPT, int KW, typename TX, int U = 4>
__global__ __launch_bounds__(256) void k_q8g32_wmma(const int8_t* __restrict__ q,
                                                    const __half* __restrict__ sc, int scs,
                                                    const TX* __restrict__ x, uint64_t xs,
                                                    float* __restrict__ out, uint64_t ys, int R,
                                                    int C, int gps, int P) {
  constexpr int RW = 8 / KW;
  static_assert(RW * KW == 8, "8 waves");
  __shared__ float red[8][16 * NPT][16];  // per-wave partial tiles
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int rw = w / KW, kw = w % KW;
  const int s = blockIdx.y;
  const int ng = C >> 5;
  const int g0 = s * gps, g1 = min(ng, g0 + gps);
  const int n = lane & 15, h = lane >> 4;
  const int r0 = (blockIdx.x * RW + rw) * 16;
  const int rr = min(r0 + n, R - 1);
  const int8_t* row = q + (size_t)rr * C + 16 * h;
  const __half* srow = sc + (size_t)rr * scs;
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  htw_v8f acc[NPT];
#pragma unroll
  for (int i = 0; i < NPT; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) acc[i][e] = 0.f;
  // groups of this wave: g0 + kw + KW*i, i < ni, processed in ascending order
  // (the accumulation order is part of the numerics). Loads run U groups
  // ahead (U uint4 + U scales per lane in flight): at P = 1 the kernel is
  // memory-latency bound and one 16 B load in flight per lane reached only
  // ~70-130 GB/s (U is a host choice: QWENOX_Q8W_U, no effect on numerics).
  const int gs = g0 + kw;
  const int ni = gs < g1 ? (g1 - gs + KW - 1) / KW : 0;
  uint4 cw[U], nw[U];
  __half cs[U], nsc[U];
  const auto load = [&](int i0, uint4* wv, __half* sv) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = i0 + u;
      if (i < ni) {
        const int g = gs + KW * i;
        wv[u] = *(const uint4*)(row + (size_t)g * 32);
        sv[u] = srow[g];
      }
    }
  };
  load(0, cw, cs);
  for (int i0 = 0; i0 < ni; i0 += U) {
    if (i0 + U < ni) load(i0 + U, nw, nsc);
#pragma unroll
    for (int u = 0; u < U; u++) {
      if (i0 + u >= ni) break;  // wave-uniform
      const int g = gs + KW * (i0 + u);
      const uint32_t ww[4] = {cw[u].x, cw[u].y, cw[u].z, cw[u].w};
      const float scale = __half2float(cs[u]);
      uint32_t own[8], oth[8];
#pragma unroll
      for (int i = 0; i < 4; i++) q8w::dec4(ww[i], own[2 * i], own[2 * i + 1]);
#pragma unroll
      for (int j = 0; j < 8; j++)
        oth[j] = (uint32_t)__builtin_amdgcn_permlanex16((int)own[j], (int)own[j], 0x76543210,
                                                        (int)0xfedcba98, false, false);
      htw_v8f d[NPT];
#pragma unroll
      for (int i = 0; i < NPT; i++)
#pragma unroll
        for (int e = 0; e < 8; e++) d[i][e] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        // K step ks = cols 16ks..16ks+15 of the group: lanes of half ks hold
        // them in own[], the other half received them in oth[]
        uint32_t bw[8];
#pragma unroll
        for (int j = 0; j < 8; j++) bw[j] = (h == ks) ? own[j] : oth[j];
        htw_v16h bf;
        memcpy(&bf, bw, 32);
#pragma unroll
        for (int pt = 0; pt < NPT; pt++) {
          const int p = pt * 16 + qrowA;
          uint32_t aw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          if (p < P) {
            const TX* xp = x + (size_t)p * xs + (size_t)g * 32 + ks * 16;
            float xv[16];
            hv2::ldx8(xp, xv);
            hv2::ldx8(xp + 8, xv + 8);
#pragma unroll
            for (int j = 0; j < 8; j++) {
              const __half2 hv = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
              aw[j] = *(const uint32_t*)&hv;
            }
          }
          htw_v16h af;
          memcpy(&af, aw, 32);
          d[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, d[pt]);
        }
      }
#pragma unroll
      for (int pt = 0; pt < NPT; pt++)
#pragma unroll
        for (int e = 0; e < 8; e++) acc[pt][e] = fmaf(scale, d[pt][e], acc[pt][e]);
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      cw[u] = nw[u];
      cs[u] = nsc[u];
    }
  }
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) red[w][pt * 16 + h * 8 + e][n] = acc[pt][e];
  __syncthreads();
  for (int i = tid; i < RW * P * 16; i += 256) {
    const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
    float v = red[rwi * KW][p][nn];
#pragma unroll
    for (int k = 1; k < KW; k++) v += red[rwi * KW + k][p][nn];
    const int r = (blockIdx.x * RW + rwi) * 16 + nn;
    if (r >= R) continue;
    if (gridDim.y > 1)
      out[((size_t)s * P + p) * R + r] = v;
    else
      out[(size_t)p * ys + r] = v;
  }
}
#endif  // !QWENOX_HGN_V2_Q6_ONLY

#if !defined(QWENOX_HGN_V2_Q6_ONLY) && !defined(QWENOX_HGN_V2_Q8_ONLY)
// ---- decode prefetch (QWENOX_DECODE_PF) -----------------------------------
// Read-only sweep over up to 12 weight ranges on a side stream so the bytes
// sit in MALL/L2 when the main chain reaches them. Results are XOR-folded and
// only "stored" on an impossible value, so the loads cannot be dropped.
#ifndef QWENOX_ENGINE_KERNELS_H
struct DpfRange { const uint4* p; unsigned long long n; };
struct DpfSet { DpfRange r[12]; int nr; };
#endif  // QWENOX_ENGINE_KERNELS_H
__global__ void __launch_bounds__(256) k_decode_pf(DpfSet s, unsigned* sink) {
  unsigned acc = 0;
  const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
  for (int r = 0; r < s.nr; r++) {
    const uint4* p = s.r[r].p;
    const unsigned long long n = s.r[r].n;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
      const uint4 v = p[i];
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (acc == 0x7f4a7c15u) atomicXor(sink, acc);
}

// ---- HC chain fusion for the P=1 decode step (QWENOX_HC_FUSE) --------------
// Bit-identical to the unfused chain: every value is produced by the same
// lane math and summed in the same order as k_q6g64_gemv_sk + k_q6g64_skred,
// k_gr_write, k_rmsnorm_zc_grouped<<<4,1024>>>, k_silu_scale,
// k_q6g64_gemv<1,float,8> and k_gr_combine<true>.
namespace hcf {
// k_q6g64_gemv_sk<1,float> lane body: row `row`, groups [g0, g1), lane li.
__device__ __forceinline__ float sk_lane(const uint8_t* __restrict__ row, const float* __restrict__ x,
                                         int C, int g0, int g1, int li) {
  const int sub = li & 7, gq = li >> 3;
  float acc = 0.f;
  int g = g0 + gq;
  if (g < g1) {
    uint32_t clw = *(const uint32_t*)(row + g * 32 + sub * 4);
    uint32_t chw = *(const uint32_t*)(row + C / 2 + g * 16 + (sub >> 1) * 4);
    uint32_t csb = *(const uint32_t*)(row + 3 * C / 4 + g * 4);
    for (; g < g1; g += 4) {
      uint32_t nlw = 0, nhw = 0, nsb = 0;
      const int gn = g + 4;
      if (gn < g1) {
        nlw = *(const uint32_t*)(row + gn * 32 + sub * 4);
        nhw = *(const uint32_t*)(row + C / 2 + gn * 16 + (sub >> 1) * 4);
        nsb = *(const uint32_t*)(row + 3 * C / 4 + gn * 4);
      }
      const uint32_t lw = clw, hw = chw, sb = csb;
      clw = nlw; chw = nhw; csb = nsb;
      const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
      const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
      float cf[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t lo = (lw >> (4 * e)) & 15u;
        const uint32_t hi = (hw >> (2 * ((sub & 1) * 8 + e))) & 3u;
        cf[e] = (float)(lo | (hi << 4));
      }
      float xv[8];
      hv2::ldx8(x + g * 64 + sub * 8, xv);
      float dx = 0.f, sx = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        dx = fmaf(cf[e], xv[e], dx);
        sx += xv[e];
      }
      // explicit form = what the backend emits for the unfused kernels
      acc += fmaf(sc, dx, bi * sx);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
  return acc;
}
}  // namespace hcf

// inject GEMV (4 x C) + gr_write + (kNorm) grouped zc rmsnorm. grid = branches
// blocks of 1024 threads (block b owns branch b: w4[b] needs row b only, the
// norm of group b needs R[b] only). rh_old is read whole by every block, so
// rh_new must be a different buffer.
template <bool kNorm>
__global__ __launch_bounds__(1024) void k_hcf_wn(const uint8_t* __restrict__ wq, int C, int st,
                                                 int gps, int ns, const float* __restrict__ rh_old,
                                                 float* __restrict__ R, const float* __restrict__ y,
                                                 const float* __restrict__ nw,
                                                 float* __restrict__ rh_new, float* __restrict__ w4,
                                                 int d, float eps) {
  const int b = blockIdx.x, tid = threadIdx.x, wv = tid >> 5, li = tid & 31;
  __shared__ float sp[32];
  __shared__ float sm[1024];
  __shared__ float s_it[5][8][32];
  if (C == 10240 && gps == 32 && ns == 5) {
    if (wv < 20) {
      const int s = wv >> 2, u = wv & 3;
      const int sub = li & 7, gq = li >> 3;
      const uint8_t* row = wq + (size_t)b * st;
#pragma unroll
      for (int p = 0; p < 2; p++) {
        const int it = u * 2 + p;
        const int g = s * 32 + it * 4 + gq;
        const uint32_t lw = *(const uint32_t*)(row + g * 32 + sub * 4);
        const uint32_t hw = *(const uint32_t*)(row + 5120 + g * 16 + (sub >> 1) * 4);
        const uint32_t sb = *(const uint32_t*)(row + 7680 + g * 4);
        const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
        const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
        float cf[8];
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const uint32_t lo = (lw >> (4 * e)) & 15u;
          const uint32_t hi = (hw >> (2 * ((sub & 1) * 8 + e))) & 3u;
          cf[e] = (float)(lo | (hi << 4));
        }
        float xv[8];
        hv2::ldx8(rh_old + g * 64 + sub * 8, xv);
        float dx = 0.f, sx = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          dx = fmaf(cf[e], xv[e], dx);
          sx += xv[e];
        }
        s_it[s][it][li] = fmaf(sc, dx, bi * sx);
      }
    }
    __syncthreads();
    if (wv < 5) {
      float a = 0.f;
#pragma unroll
      for (int it = 0; it < 8; it++) a += s_it[wv][it][li];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
      if (li == 0) sp[wv] = a;
    }
  } else if (wv < ns) {
    const int g0 = wv * gps, g1 = min(C >> 6, g0 + gps);
    const float a = hcf::sk_lane(wq + (size_t)b * st, rh_old, C, g0, g1, li);
    if (li == 0) sp[wv] = a;
  }
  __syncthreads();
  float w = sp[0];
  for (int s = 1; s < ns; s++) w += sp[s];
  if (tid == 0) w4[b] = w;
  const float s2 = 2.f / (1.f + expf(-w * 0.25f));
  float* Rb = R + (size_t)b * d;
  float rv[4];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int i = tid + k * 1024;
    if (i < d) {
      float v = Rb[i];
      v += s2 * y[i];
      Rb[i] = v;
      rv[k] = v;
      ss += v * v;
    }
  }
  if (!kNorm) return;
  sm[tid] = ss;
  __syncthreads();
#pragma unroll
  for (int off = 512; off >= 32; off >>= 1) {
    if (tid < off) sm[tid] += sm[tid + off];
    __syncthreads();
  }
  if (tid < 32) {
    float v = sm[tid];
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    if (tid == 0) sm[0] = v;
  }
  __syncthreads();
  const float inv = rsqrtf(sm[0] / d + eps);
  const float* wg = nw + (size_t)b * d;
  float* og = rh_new + (size_t)b * d;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int i = tid + k * 1024;
    if (i < d) og[i] = rv[k] * inv * (1.f + wg[i]);
  }
}

// k_hcf_wn + fused k_moe_post on waves 10..29 while waves 0..9 compute 2x-parallel sk_lane.
template <bool kNorm>
__global__ __launch_bounds__(1024) void k_hcf_wn_moe(
    const uint8_t* __restrict__ wq, int C, int st, int gps, int ns,
    const float* __restrict__ rh_old, float* __restrict__ R,
    const float* __restrict__ moe_acc, const float* __restrict__ dn_svh,
    const float* __restrict__ se_ey, const float* __restrict__ se_sg,
    const float* __restrict__ nw, float* __restrict__ rh_new,
    float* __restrict__ w4, int d, float eps) {
  const int b = blockIdx.x, tid = threadIdx.x, wv = tid >> 5, li = tid & 31;
  __shared__ float sp[32];
  __shared__ float sm[1024];
  __shared__ float sy[2560];
  __shared__ float s_it[5][8][32];
  const bool fast_sk = (C == 10240 && gps == 32 && ns == 5);
  if (fast_sk && wv < 10) {
    const int s = wv >> 1, u = wv & 1;
    const int sub = li & 7, gq = li >> 3;
    const uint8_t* row = wq + (size_t)b * st;
#pragma unroll
    for (int p = 0; p < 4; p++) {
      const int it = u * 4 + p;
      const int g = s * 32 + it * 4 + gq;
      const uint32_t lw = *(const uint32_t*)(row + g * 32 + sub * 4);
      const uint32_t hw = *(const uint32_t*)(row + 5120 + g * 16 + (sub >> 1) * 4);
      const uint32_t sb = *(const uint32_t*)(row + 7680 + g * 4);
      const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
      const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
      float cf[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t lo = (lw >> (4 * e)) & 15u;
        const uint32_t hi = (hw >> (2 * ((sub & 1) * 8 + e))) & 3u;
        cf[e] = (float)(lo | (hi << 4));
      }
      float xv[8];
      hv2::ldx8(rh_old + g * 64 + sub * 8, xv);
      float dx = 0.f, sx = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        dx = fmaf(cf[e], xv[e], dx);
        sx += xv[e];
      }
      s_it[s][it][li] = fmaf(sc, dx, bi * sx);
    }
  } else if (!fast_sk && wv < ns) {
    const int g0 = wv * gps, g1 = min(C >> 6, g0 + gps);
    const float a = hcf::sk_lane(wq + (size_t)b * st, rh_old, C, g0, g1, li);
    if (li == 0) sp[wv] = a;
  } else if (wv >= 10 && wv < 30) {
    const int eb = wv - 10;
    if (eb < (d >> 7)) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = moe_acc[eb * 128 + j * 32 + li] * 1.f;
      hv2::fwht128(v[0], v[1], v[2], v[3], li);
      const float s = 1.f / (1.f + expf(-se_sg[0]));
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int i = eb * 128 + j * 32 + li;
        float o = __fmul_rn(__fmul_rn(v[j], hv2::kRs128), dn_svh[i]);
        o = fmaf(s, se_ey[i], o);
        sy[i] = o;
      }
    }
  }
  __syncthreads();
  if (fast_sk) {
    if (wv < 5) {
      float a = 0.f;
#pragma unroll
      for (int it = 0; it < 8; it++) a += s_it[wv][it][li];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
      if (li == 0) sp[wv] = a;
    }
    __syncthreads();
  }
  float w = sp[0];
  for (int s = 1; s < ns; s++) w += sp[s];
  if (tid == 0) w4[b] = w;
  const float s2 = 2.f / (1.f + expf(-w * 0.25f));
  float* Rb = R + (size_t)b * d;
  float rv[4];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int i = tid + k * 1024;
    if (i < d) {
      float v = Rb[i];
      v += s2 * sy[i];
      Rb[i] = v;
      rv[k] = v;
      ss += v * v;
    }
  }
  if (!kNorm) return;
  sm[tid] = ss;
  __syncthreads();
#pragma unroll
  for (int off = 512; off >= 32; off >>= 1) {
    if (tid < off) sm[tid] += sm[tid + off];
    __syncthreads();
  }
  if (tid < 32) {
    float v = sm[tid];
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    if (tid == 0) sm[0] = v;
  }
  __syncthreads();
  const float inv = rsqrtf(sm[0] / d + eps);
  const float* wg = nw + (size_t)b * d;
  float* og = rh_new + (size_t)b * d;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int i = tid + k * 1024;
    if (i < d) og[i] = rv[k] * inv * (1.f + wg[i]);
  }
}

// Fast specialized k_hcf_down for R=320, C=10240, gps=32 (ns=5): stages the 2048-float
// x slice and its 256 8-element sums once in LDS and unrolls all 8 group iterations.
__global__ __launch_bounds__(256) void k_hcf_down_c10k(const uint8_t* __restrict__ wq,
                                                       const float* __restrict__ x,
                                                       float* __restrict__ part,
                                                       float* __restrict__ t,
                                                       int st, int* __restrict__ cnt) {
  __shared__ float sxv[2048];
  __shared__ float ssx[256];
  __shared__ int s_last;
  const int tid = threadIdx.x, li = tid & 31;
  const int s = blockIdx.y;
  {
    float xv[8];
    hv2::ldx8(x + s * 2048 + tid * 8, xv);
    *(float4*)(sxv + tid * 8) = make_float4(xv[0], xv[1], xv[2], xv[3]);
    *(float4*)(sxv + tid * 8 + 4) = make_float4(xv[4], xv[5], xv[6], xv[7]);
    float sx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) sx += xv[e];
    ssx[tid] = sx;
  }
  __syncthreads();
  const int r = blockIdx.x * 8 + (tid >> 5);
  if (r < 320) {
    const int sub = li & 7, gq = li >> 3;
    const uint8_t* row = wq + (size_t)r * st;
    const int g0 = s * 32;
    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < 8; it++) {
      const int gl = it * 4 + gq;
      const int g = g0 + gl;
      const uint32_t lw = *(const uint32_t*)(row + g * 32 + sub * 4);
      const uint32_t hw = *(const uint32_t*)(row + 5120 + g * 16 + (sub >> 1) * 4);
      const uint32_t sb = *(const uint32_t*)(row + 7680 + g * 4);
      const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
      const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
      float cf[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t lo = (lw >> (4 * e)) & 15u;
        const uint32_t hi = (hw >> (2 * ((sub & 1) * 8 + e))) & 3u;
        cf[e] = (float)(lo | (hi << 4));
      }
      const float4 a = *(const float4*)(sxv + gl * 64 + sub * 8);
      const float4 b = *(const float4*)(sxv + gl * 64 + sub * 8 + 4);
      const float xv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
      float dx = 0.f;
#pragma unroll
      for (int e = 0; e < 8; e++) dx = fmaf(cf[e], xv[e], dx);
      acc += fmaf(sc, dx, bi * ssx[gl * 8 + sub]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (li == 0) part[(size_t)s * 320 + r] = acc;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == 4;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid < 8) {
    const int rr = blockIdx.x * 8 + tid;
    float v = __builtin_nontemporal_load(part + rr);
#pragma unroll
    for (int k = 1; k < 5; k++) v += __builtin_nontemporal_load(part + (size_t)k * 320 + rr);
    const float xx = v * 0.25f;
    t[rr] = xx / (1.f + expf(-xx));
  }
  if (tid == 0) atomicExch(cnt + blockIdx.x, 0);
}

// Native lossless q8g64 (dtype=7) P=1 HC fusion kernels (d=2560, C=10240/320).
// Row layout: [C uint8 codes][(C/64) x (fp16 scale, fp16 bias)], stride = C + (C/64)*4.
template <bool kNorm>
__global__ __launch_bounds__(1024) void k_hcf_wn_q8g64(const uint8_t* __restrict__ wq,
                                                       const float* __restrict__ rh_old,
                                                       float* __restrict__ R,
                                                       const float* __restrict__ y,
                                                       const float* __restrict__ nw,
                                                       float* __restrict__ rh_new,
                                                       float* __restrict__ w4, float eps,
                                                       const float* __restrict__ se_ey = nullptr,
                                                       const float* __restrict__ se_sg = nullptr) {
  constexpr int d = 2560, st = 10880;
  const int b = blockIdx.x, tid = threadIdx.x, wv = tid >> 5, li = tid & 31;
  __shared__ float sp[5];
  __shared__ float sm[1024];
  __shared__ float s_it[5][8][32];
  if (wv < 20) {
    const int s = wv >> 2, u = wv & 3;
    const int sub = li & 7, gq = li >> 3;
    const uint8_t* row = wq + (size_t)b * st;
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int it = u * 2 + p;
      const int g = s * 32 + it * 4 + gq;
      const uint2 cw = *(const uint2*)(row + g * 64 + sub * 8);
      const uint32_t sb = *(const uint32_t*)(row + 10240 + g * 4);
      const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
      const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
      float xv[8];
      hv2::ldx8(rh_old + g * 64 + sub * 8, xv);
      float dx = 0.f, sx = 0.f;
      dx = fmaf((float)(cw.x & 255u), xv[0], dx);
      dx = fmaf((float)((cw.x >> 8) & 255u), xv[1], dx);
      dx = fmaf((float)((cw.x >> 16) & 255u), xv[2], dx);
      dx = fmaf((float)(cw.x >> 24), xv[3], dx);
      dx = fmaf((float)(cw.y & 255u), xv[4], dx);
      dx = fmaf((float)((cw.y >> 8) & 255u), xv[5], dx);
      dx = fmaf((float)((cw.y >> 16) & 255u), xv[6], dx);
      dx = fmaf((float)(cw.y >> 24), xv[7], dx);
#pragma unroll
      for (int e = 0; e < 8; e++) sx += xv[e];
      s_it[s][it][li] = fmaf(sc, dx, bi * sx);
    }
  }
  __syncthreads();
  if (wv < 5) {
    float a = 0.f;
#pragma unroll
    for (int it = 0; it < 8; it++) a += s_it[wv][it][li];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
    if (li == 0) sp[wv] = a;
  }
  __syncthreads();
  float w = sp[0] + sp[1] + sp[2] + sp[3] + sp[4];
  if (tid == 0) w4[b] = w;
  const float s2 = 2.f / (1.f + expf(-w * 0.25f));
  const float sg = se_ey ? (1.f / (1.f + expf(-se_sg[0]))) : 0.f;
  float* Rb = R + (size_t)b * d;
  float rv[4];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int i = tid + k * 1024;
    if (i < d) {
      float yi = y[i];
      if (se_ey) {
        yi = fmaf(sg, se_ey[i], yi);
        asm volatile("" : "+v"(yi));
      }
      float v = Rb[i] + s2 * yi;
      Rb[i] = v;
      rv[k] = v;
      ss += v * v;
    }
  }
  if (!kNorm) return;
  sm[tid] = ss;
  __syncthreads();
#pragma unroll
  for (int off = 512; off >= 32; off >>= 1) {
    if (tid < off) sm[tid] += sm[tid + off];
    __syncthreads();
  }
  if (tid < 32) {
    float v = sm[tid];
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    if (tid == 0) sm[0] = v;
  }
  __syncthreads();
  const float inv = rsqrtf(sm[0] / d + eps);
  const float* wg = nw + (size_t)b * d;
  float* og = rh_new + (size_t)b * d;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const int i = tid + k * 1024;
    if (i < d) og[i] = rv[k] * inv * (1.f + wg[i]);
  }
}

__global__ __launch_bounds__(256) void k_hcf_down_c10k_q8g64(const uint8_t* __restrict__ wq,
                                                             const float* __restrict__ x,
                                                             float* __restrict__ part,
                                                             float* __restrict__ t,
                                                             int* __restrict__ cnt) {
  constexpr int st = 10880;
  __shared__ float sxv[2048];
  __shared__ float ssx[256];
  __shared__ int s_last;
  const int tid = threadIdx.x, li = tid & 31;
  const int s = blockIdx.y;
  {
    float xv[8];
    hv2::ldx8(x + s * 2048 + tid * 8, xv);
    *(float4*)(sxv + tid * 8) = make_float4(xv[0], xv[1], xv[2], xv[3]);
    *(float4*)(sxv + tid * 8 + 4) = make_float4(xv[4], xv[5], xv[6], xv[7]);
    float sx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) sx += xv[e];
    ssx[tid] = sx;
  }
  __syncthreads();
  const int r = blockIdx.x * 8 + (tid >> 5);
  if (r < 320) {
    const int sub = li & 7, gq = li >> 3;
    const uint8_t* row = wq + (size_t)r * st;
    const int g0 = s * 32;
    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < 8; it++) {
      const int gl = it * 4 + gq;
      const int g = g0 + gl;
      const uint2 cw = *(const uint2*)(row + g * 64 + sub * 8);
      const uint32_t sb = *(const uint32_t*)(row + 10240 + g * 4);
      const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
      const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
      const float4 a = *(const float4*)(sxv + gl * 64 + sub * 8);
      const float4 b = *(const float4*)(sxv + gl * 64 + sub * 8 + 4);
      float dx = 0.f;
      dx = fmaf((float)(cw.x & 255u), a.x, dx);
      dx = fmaf((float)((cw.x >> 8) & 255u), a.y, dx);
      dx = fmaf((float)((cw.x >> 16) & 255u), a.z, dx);
      dx = fmaf((float)(cw.x >> 24), a.w, dx);
      dx = fmaf((float)(cw.y & 255u), b.x, dx);
      dx = fmaf((float)((cw.y >> 8) & 255u), b.y, dx);
      dx = fmaf((float)((cw.y >> 16) & 255u), b.z, dx);
      dx = fmaf((float)(cw.y >> 24), b.w, dx);
      acc += fmaf(sc, dx, bi * ssx[gl * 8 + sub]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (li == 0) part[(size_t)s * 320 + r] = acc;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == 4;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid < 8) {
    const int rr = blockIdx.x * 8 + tid;
    float v = __builtin_nontemporal_load(part + rr);
#pragma unroll
    for (int k = 1; k < 5; k++) v += __builtin_nontemporal_load(part + (size_t)k * 320 + rr);
    const float xx = v * 0.25f;
    t[rr] = xx / (1.f + expf(-xx));
  }
  if (tid == 0) atomicExch(cnt + blockIdx.x, 0);
}

__global__ __launch_bounds__(160, 6) void k_hcf_upc_160_q8g64(const uint8_t* __restrict__ wq,
                                                              const float* __restrict__ t,
                                                              const float* __restrict__ rh,
                                                              float* __restrict__ xo) {
  constexpr int st = 340;  // 320 + 5*4 (4-byte aligned, NOT 8-byte aligned for odd rows)
  const int tid = threadIdx.x;
  __shared__ float st_sh[320];
  __shared__ float ssx[5];
  __shared__ float sterm[32][5];
  st_sh[tid] = t[tid];
  st_sh[tid + 160] = t[tid + 160];
  __syncthreads();
  if (tid < 5) {
    float sx = 0.f;
#pragma unroll
    for (int k = 0; k < 64; k++) sx += st_sh[tid * 64 + k];
    ssx[tid] = sx;
  }
  __syncthreads();
  {
    const int rr = tid / 5, g = tid - rr * 5;
    const int b = rr >> 3, j = rr & 7;
    const int r = b * 2560 + blockIdx.x * 8 + j;
    const uint8_t* row = wq + (size_t)r * st;
    const uint32_t sb = *(const uint32_t*)(row + 320 + g * 4);
    const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
    const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
    float dx = 0.f;
#pragma unroll 2
    for (int i8 = 0; i8 < 8; i8++) {
      const uint8_t* cp = row + g * 64 + i8 * 8;
      const uint32_t c0 = *(const uint32_t*)cp;
      const uint32_t c1 = *(const uint32_t*)(cp + 4);
      const float4 a = *(const float4*)(st_sh + g * 64 + i8 * 8);
      const float4 bv = *(const float4*)(st_sh + g * 64 + i8 * 8 + 4);
      dx = fmaf((float)(c0 & 255u), a.x, dx);
      dx = fmaf((float)((c0 >> 8) & 255u), a.y, dx);
      dx = fmaf((float)((c0 >> 16) & 255u), a.z, dx);
      dx = fmaf((float)(c0 >> 24), a.w, dx);
      dx = fmaf((float)(c1 & 255u), bv.x, dx);
      dx = fmaf((float)((c1 >> 8) & 255u), bv.y, dx);
      dx = fmaf((float)((c1 >> 16) & 255u), bv.z, dx);
      dx = fmaf((float)(c1 >> 24), bv.w, dx);
    }
    sterm[rr][g] = fmaf(sc, dx, bi * ssx[g]);
  }
  __syncthreads();
  if (tid < 32) {
    float s0 = sterm[tid][0] + sterm[tid][4];
    float s2 = sterm[tid][2];
    float s1 = sterm[tid][1];
    float s3 = sterm[tid][3];
    float G = (s0 + s2) + (s1 + s3);
    float gv = 1.f / (1.f + expf(-G));
    const int b = tid >> 3, j = tid & 7;
    sterm[tid][0] = gv;
    sterm[tid][1] = rh[(size_t)b * 2560 + blockIdx.x * 8 + j];
  }
  __syncthreads();
  if (tid < 8) {
    float a = 0.f;
#pragma unroll
    for (int bb = 0; bb < 4; bb++) a += sterm[bb * 8 + tid][0] * sterm[bb * 8 + tid][1];
    xo[blockIdx.x * 8 + tid] = a / 4;
  }
}

// Native lossless q8g64 (dtype=7) P=1 HC fusion kernels (d=2048, C=8192/256).
// Row layout: [C uint8 codes][(C/64) x (fp16 scale, fp16 bias)]; both row
// strides (8704 B and 272 B) are 16-byte aligned.
template <bool kNorm>
__global__ __launch_bounds__(1024) void k_hcf_wn_q8g64_d2048(
    const uint8_t* __restrict__ wq, const float* __restrict__ rh_old, float* __restrict__ R,
    const float* __restrict__ y, const float* __restrict__ nw, float* __restrict__ rh_new,
    float* __restrict__ w4, float eps, const float* __restrict__ se_ey = nullptr,
    const float* __restrict__ se_sg = nullptr) {
  constexpr int d = 2048, st = 8704;
  const int b = blockIdx.x, tid = threadIdx.x, wv = tid >> 5, li = tid & 31;
  __shared__ float sp[4];
  __shared__ float sm[1024];
  __shared__ float s_it[4][8][32];
  if (wv < 16) {
    const int s = wv >> 2, u = wv & 3;
    const int sub = li & 7, gq = li >> 3;
    const uint8_t* row = wq + (size_t)b * st;
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const int it = u * 2 + p;
      const int g = s * 32 + it * 4 + gq;
      const uint2 cw = *(const uint2*)(row + g * 64 + sub * 8);
      const uint32_t sb = *(const uint32_t*)(row + 8192 + g * 4);
      const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
      const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
      float xv[8];
      hv2::ldx8(rh_old + g * 64 + sub * 8, xv);
      float dx = 0.f, sx = 0.f;
      dx = fmaf((float)(cw.x & 255u), xv[0], dx);
      dx = fmaf((float)((cw.x >> 8) & 255u), xv[1], dx);
      dx = fmaf((float)((cw.x >> 16) & 255u), xv[2], dx);
      dx = fmaf((float)(cw.x >> 24), xv[3], dx);
      dx = fmaf((float)(cw.y & 255u), xv[4], dx);
      dx = fmaf((float)((cw.y >> 8) & 255u), xv[5], dx);
      dx = fmaf((float)((cw.y >> 16) & 255u), xv[6], dx);
      dx = fmaf((float)(cw.y >> 24), xv[7], dx);
#pragma unroll
      for (int e = 0; e < 8; e++) sx += xv[e];
      s_it[s][it][li] = fmaf(sc, dx, bi * sx);
    }
  }
  __syncthreads();
  if (wv < 4) {
    float a = 0.f;
#pragma unroll
    for (int it = 0; it < 8; it++) a += s_it[wv][it][li];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor(a, off, 32);
    if (li == 0) sp[wv] = a;
  }
  __syncthreads();
  float w = sp[0] + sp[1] + sp[2] + sp[3];
  if (tid == 0) w4[b] = w;
  const float s2 = 2.f / (1.f + expf(-w * 0.25f));
  const float sg = se_ey ? (1.f / (1.f + expf(-se_sg[0]))) : 0.f;
  float* Rb = R + (size_t)b * d;
  float rv[2];
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const int i = tid + k * 1024;
    float yi = y[i];
    if (se_ey) {
      yi = fmaf(sg, se_ey[i], yi);
      asm volatile("" : "+v"(yi));
    }
    float v = Rb[i] + s2 * yi;
    Rb[i] = v;
    rv[k] = v;
    ss += v * v;
  }
  if (!kNorm) return;
  sm[tid] = ss;
  __syncthreads();
#pragma unroll
  for (int off = 512; off >= 32; off >>= 1) {
    if (tid < off) sm[tid] += sm[tid + off];
    __syncthreads();
  }
  if (tid < 32) {
    float v = sm[tid];
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    if (tid == 0) sm[0] = v;
  }
  __syncthreads();
  const float inv = rsqrtf(sm[0] / d + eps);
  const float* wg = nw + (size_t)b * d;
  float* og = rh_new + (size_t)b * d;
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const int i = tid + k * 1024;
    og[i] = rv[k] * inv * (1.f + wg[i]);
  }
}

__global__ __launch_bounds__(256) void k_hcf_down_c8k_q8g64(const uint8_t* __restrict__ wq,
                                                            const float* __restrict__ x,
                                                            float* __restrict__ part,
                                                            float* __restrict__ t,
                                                            int* __restrict__ cnt) {
  constexpr int st = 8704;
  __shared__ float sxv[2048];
  __shared__ float ssx[256];
  __shared__ int s_last;
  const int tid = threadIdx.x, li = tid & 31;
  const int s = blockIdx.y;
  {
    float xv[8];
    hv2::ldx8(x + s * 2048 + tid * 8, xv);
    *(float4*)(sxv + tid * 8) = make_float4(xv[0], xv[1], xv[2], xv[3]);
    *(float4*)(sxv + tid * 8 + 4) = make_float4(xv[4], xv[5], xv[6], xv[7]);
    float sx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) sx += xv[e];
    ssx[tid] = sx;
  }
  __syncthreads();
  const int r = blockIdx.x * 8 + (tid >> 5);
  {
    const int sub = li & 7, gq = li >> 3;
    const uint8_t* row = wq + (size_t)r * st;
    const int g0 = s * 32;
    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < 8; it++) {
      const int gl = it * 4 + gq;
      const int g = g0 + gl;
      const uint2 cw = *(const uint2*)(row + g * 64 + sub * 8);
      const uint32_t sb = *(const uint32_t*)(row + 8192 + g * 4);
      const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
      const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
      const float4 a = *(const float4*)(sxv + gl * 64 + sub * 8);
      const float4 b = *(const float4*)(sxv + gl * 64 + sub * 8 + 4);
      float dx = 0.f;
      dx = fmaf((float)(cw.x & 255u), a.x, dx);
      dx = fmaf((float)((cw.x >> 8) & 255u), a.y, dx);
      dx = fmaf((float)((cw.x >> 16) & 255u), a.z, dx);
      dx = fmaf((float)(cw.x >> 24), a.w, dx);
      dx = fmaf((float)(cw.y & 255u), b.x, dx);
      dx = fmaf((float)((cw.y >> 8) & 255u), b.y, dx);
      dx = fmaf((float)((cw.y >> 16) & 255u), b.z, dx);
      dx = fmaf((float)(cw.y >> 24), b.w, dx);
      acc += fmaf(sc, dx, bi * ssx[gl * 8 + sub]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (li == 0) part[(size_t)s * 256 + r] = acc;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == 3;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid < 8) {
    const int rr = blockIdx.x * 8 + tid;
    float v = __builtin_nontemporal_load(part + rr);
#pragma unroll
    for (int k = 1; k < 4; k++) v += __builtin_nontemporal_load(part + (size_t)k * 256 + rr);
    const float xx = v * 0.25f;
    t[rr] = xx / (1.f + expf(-xx));
  }
  if (tid == 0) atomicExch(cnt + blockIdx.x, 0);
}

__global__ __launch_bounds__(128, 8) void k_hcf_upc_128_q8g64(const uint8_t* __restrict__ wq,
                                                              const float* __restrict__ t,
                                                              const float* __restrict__ rh,
                                                              float* __restrict__ xo) {
  constexpr int st = 272;  // 256 + 4*4 (16-byte aligned for every row)
  const int tid = threadIdx.x;
  __shared__ float st_sh[256];
  __shared__ float ssx[4];
  __shared__ float sterm[32][4];
  st_sh[tid] = t[tid];
  st_sh[tid + 128] = t[tid + 128];
  __syncthreads();
  if (tid < 4) {
    float sx = 0.f;
#pragma unroll
    for (int k = 0; k < 64; k++) sx += st_sh[tid * 64 + k];
    ssx[tid] = sx;
  }
  __syncthreads();
  {
    const int rr = tid >> 2, g = tid & 3;
    const int b = rr >> 3, j = rr & 7;
    const int r = b * 2048 + blockIdx.x * 8 + j;
    const uint8_t* row = wq + (size_t)r * st;
    const uint32_t sb = *(const uint32_t*)(row + 256 + g * 4);
    const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
    const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
    float dx = 0.f;
#pragma unroll
    for (int i16 = 0; i16 < 4; i16++) {
      const uint4 cv = *(const uint4*)(row + g * 64 + i16 * 16);
      const uint32_t cw[4] = {cv.x, cv.y, cv.z, cv.w};
      const float* tp = st_sh + g * 64 + i16 * 16;
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float4 a = *(const float4*)(tp + k * 4);
        const uint32_t c = cw[k];
        dx = fmaf((float)(c & 255u), a.x, dx);
        dx = fmaf((float)((c >> 8) & 255u), a.y, dx);
        dx = fmaf((float)((c >> 16) & 255u), a.z, dx);
        dx = fmaf((float)(c >> 24), a.w, dx);
      }
    }
    sterm[rr][g] = fmaf(sc, dx, bi * ssx[g]);
  }
  __syncthreads();
  if (tid < 32) {
    const float G = (sterm[tid][0] + sterm[tid][2]) + (sterm[tid][1] + sterm[tid][3]);
    const float gv = 1.f / (1.f + expf(-G));
    const int b = tid >> 3, j = tid & 7;
    sterm[tid][0] = gv;
    sterm[tid][1] = rh[(size_t)b * 2048 + blockIdx.x * 8 + j];
  }
  __syncthreads();
  if (tid < 8) {
    float a = 0.f;
#pragma unroll
    for (int bb = 0; bb < 4; bb++) a += sterm[bb * 8 + tid][0] * sterm[bb * 8 + tid][1];
    xo[blockIdx.x * 8 + tid] = a * 0.25f;
  }
}

// No-split-K variant for R=320, C=10240, gps=32 (ns=5): 80 blocks x 128 threads
// (4 waves/block, 1 wave = 1 row; 4 blocks/WGP, zero tail wave). Each wave walks
// the 5 K slices in order and accumulates v = slice0 + ... + slice4 with the same
// FP32 add order as k_hcf_down's part write + skred sum -> bit-identical, with no
// part buffer, threadfence or atomic at all.
__global__ __launch_bounds__(128) void k_hcf_down_c10k_nsk(const uint8_t* __restrict__ wq,
                                                           const float* __restrict__ x,
                                                           float* __restrict__ t, int st) {
  const int tid = threadIdx.x, li = tid & 31;
  const int r = blockIdx.x * 4 + (tid >> 5);
  const uint8_t* row = wq + (size_t)r * st;
  float v = hcf::sk_lane(row, x, 10240, 0, 32, li);
#pragma unroll
  for (int s = 1; s < 5; s++) v += hcf::sk_lane(row, x, 10240, s * 32, s * 32 + 32, li);
  if (li == 0) {
    const float xx = v * 0.25f;
    t[r] = xx / (1.f + expf(-xx));
  }
}

// mix-down GEMV (R x C split-K, as k_q6g64_gemv_sk<1,float>) + the skred sum
// (last-arriving K slice of each 8-row tile, slices in order) + silu(v/4).
__global__ __launch_bounds__(256) void k_hcf_down(const uint8_t* __restrict__ wq,
                                                  const float* __restrict__ x,
                                                  float* __restrict__ part, float* __restrict__ t,
                                                  int R, int C, int st, int gps,
                                                  int* __restrict__ cnt) {
  const int tid = threadIdx.x, li = tid & 31;
  const int r = blockIdx.x * 8 + (tid >> 5);
  const int s = blockIdx.y;
  if (r < R) {
    const int g0 = s * gps, g1 = min(C >> 6, g0 + gps);
    const float a = hcf::sk_lane(wq + (size_t)r * st, x, C, g0, g1, li);
    if (li == 0) part[(size_t)s * R + r] = a;
  }
  __shared__ int s_last;
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == (int)gridDim.y - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid < 8) {
    const int rr = blockIdx.x * 8 + tid;
    if (rr < R) {
      float v = __builtin_nontemporal_load(part + rr);
      for (int k = 1; k < (int)gridDim.y; k++) v += __builtin_nontemporal_load(part + (size_t)k * R + rr);
      const float xx = v * 0.25f;
      t[rr] = xx / (1.f + expf(-xx));
    }
  }
  if (tid == 0) atomicExch(cnt + blockIdx.x, 0);
}

// ---- verify HC fusion (QWENOX_VHC) -----------------------------------------
// gr_mix_b at verify sizes (P <= gemvmr_maxp, dense WMMA HC on) runs
//   k_q6g64_wmma(down 320x10240, split-K ns=3) + k_q6g64_wred + k_silu_scale
//   + k_q6g64_wmma(up 10240x320) + k_gr_combine_b_hc_bf16  (5 launches).
// k_vhc_wmma replays k_q6g64_wmma's per-wave math verbatim (same 16-row WMMA
// tiles, same KW group interleave and partial order) with fused epilogues:
//  MODE 1 (down, RW=1 KW=8): every block stores its slice partial; the
//    last-arriving block of a 16-row tile sums the slices in s order (as
//    k_q6g64_wred) and applies silu(v * 0.25) (as k_silu_scale) -> t [P][R].
//  MODE 2 (up, RW=4 KW=2, C = 320): wave row-tile rw takes rows
//    rw * dd + blockIdx.x * 16, i.e. the 4 branch gates of the same 16
//    columns, so the block finishes k_gr_combine_b_hc_bf16 for them -> x
//    (f32 + bf16). G never leaves LDS.
// XP > 0 (P <= XP): the block's x slice is staged once in LDS as the f16 A
// operand (the same __floats2half2_rn values), and MODE 2 prefetches its
// Rhat values at kernel start. Every output takes the old ops in the old
// order -> bit-identical to the 5-launch chain (tools: _claude_hgn/vhc).
template <int NPT, typename TX, bool XL, bool NT = false>
__device__ __forceinline__ void vhc_grp(const uint4 l0, const uint4 l1, const uint4 hp,
                                        const uint32_t sb, const int g, const TX* __restrict__ x,
                                        uint64_t xs, int P, int qrowA, int h,
                                        const float* sxs, int nsl, int g0, htw_v8f* acc,
                                        const uint4* xl, int xlst) {
  const __half2 k1024 = __half2half2(__float2half(1024.f));
  const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
  const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
  const uint32_t lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
  const uint32_t hw[4] = {hp.x, hp.y, hp.z, hp.w};
  htw_v8f d[NPT];
#pragma unroll
  for (int i = 0; i < NPT; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) d[i][e] = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ks++) {
    const uint32_t lo = h ? lw[2 * ks + 1] : lw[2 * ks];
    const uint32_t hi = hw[ks] >> (16 * h);
    uint32_t own[4], oth[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t c0 = ((lo >> (8 * j)) & 15u) | (((hi >> (4 * j)) & 3u) << 4);
      const uint32_t c1 = ((lo >> (8 * j + 4)) & 15u) | (((hi >> (4 * j + 2)) & 3u) << 4);
      const uint32_t u = (0x6400u | c0) | ((0x6400u | c1) << 16);
      const __half2 v = __hsub2(*(const __half2*)&u, k1024);
      own[j] = *(const uint32_t*)&v;
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
      oth[j] = (uint32_t)__builtin_amdgcn_permlanex16((int)own[j], (int)own[j], 0x76543210,
                                                      (int)0xfedcba98, false, false);
    uint32_t bw[8];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      bw[j] = h ? oth[j] : own[j];
      bw[4 + j] = h ? own[j] : oth[j];
    }
    htw_v16h bf;
    memcpy(&bf, bw, 32);
#pragma unroll
    for (int pt = 0; pt < NPT; pt++) {
      const int p = pt * 16 + qrowA;
      uint32_t aw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      if (XL) {
        if (p < P) {
          const uint4* q = xl + (size_t)p * xlst + (g - g0) * 8 + ks * 2;
          const uint4 a0 = q[0], a1 = q[1];
          aw[0] = a0.x; aw[1] = a0.y; aw[2] = a0.z; aw[3] = a0.w;
          aw[4] = a1.x; aw[5] = a1.y; aw[6] = a1.z; aw[7] = a1.w;
        }
      } else if (p < P) {
        const TX* xp = x + (size_t)p * xs + (size_t)g * 64 + ks * 16;
        float xv[16];
        if constexpr (NT) {
          hv2::ldx8_nt(xp, xv);
          hv2::ldx8_nt(xp + 8, xv + 8);
        } else {
          hv2::ldx8(xp, xv);
          hv2::ldx8(xp + 8, xv + 8);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const __half2 hv = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
          aw[j] = *(const uint32_t*)&hv;
        }
      }
      htw_v16h af;
      memcpy(&af, aw, 32);
      d[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, d[pt]);
    }
  }
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int p = pt * 16 + h * 8 + e;
      const float sxv = p < P ? sxs[p * nsl + (g - g0)] : 0.f;
      acc[pt][e] = fmaf(bi, sxv, fmaf(sc, d[pt][e], acc[pt][e]));
    }
}

template <int NPT, int RW, int KW, typename TX, int MODE, int XP>
__global__ __launch_bounds__(256) void k_vhc_wmma(const uint8_t* __restrict__ wq,
                                                  const TX* __restrict__ x, uint64_t xs,
                                                  float* __restrict__ out, int R, int C, int st,
                                                  int gps, int P, float* __restrict__ tout,
                                                  int* __restrict__ cnt,
                                                  const uint16_t* __restrict__ rhat, int dd,
                                                  float* __restrict__ xo,
                                                  uint16_t* __restrict__ xo16) {
  static_assert(RW * KW == 8, "8 waves");
  constexpr int XLMAXG = MODE == 2 ? 5 : 54;  // groups per slice (C = 320 / gps = 54)
  constexpr int XLST = XLMAXG * 8 + 1;        // uint4 per staged x row (+16 B pad)
  constexpr int XLN = XP > 0 ? XP * XLST : 1;
  constexpr int REDN = 8 * 16 * NPT * 16;
  constexpr int UN = XP > 0 ? (XLN * 4 > REDN ? XLN * 4 : REDN) : REDN;
  __shared__ float sxs[XP > 0 ? XP * XLMAXG : (MODE == 2 ? 16 * NPT * 8 : 48 * 64)];
  __shared__ __attribute__((aligned(16))) float lds_u[UN];  // staged x, then red
  float(*red)[16 * NPT][16] = (float(*)[16 * NPT][16])lds_u;
  uint4* xl = (uint4*)lds_u;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int rw = w / KW, kw = w % KW;
  const int s = blockIdx.y;
  const int ng = C >> 6;
  const int g0 = s * gps, g1 = min(ng, g0 + gps), nsl = g1 - g0;
  const int n = lane & 15, h = lane >> 4;
  const int r0 = MODE == 2 ? rw * dd + blockIdx.x * 16 : (blockIdx.x * RW + rw) * 16;
  const uint8_t* row = wq + (size_t)(r0 + n) * st;
  uint4 cl0, cl1, chp, nl0, nl1, nhp;
  uint32_t csb = 0, nsb = 0;
  int g = g0 + kw;
  if (g < g1) {
    cl0 = *(const uint4*)(row + g * 32);
    cl1 = *(const uint4*)(row + g * 32 + 16);
    chp = *(const uint4*)(row + C / 2 + g * 16);
    csb = *(const uint32_t*)(row + 3 * C / 4 + g * 4);
  }
  uint16_t rh4[4] = {0, 0, 0, 0};
  if constexpr (MODE == 2 && XP > 0) {
    if (tid < P * 16) {
      const uint16_t* Rt = rhat + (size_t)(tid >> 4) * 4 * dd + blockIdx.x * 16 + (tid & 15);
#pragma unroll
      for (int b = 0; b < 4; b++) rh4[b] = Rt[b * dd];
    }
  }
  for (int i = tid; i < P * nsl * 8; i += 256) {
    const int sub = i & 7, pg = i >> 3, p = pg / nsl, gl = pg - p * nsl;
    float xv[8];
    hv2::ldx8(x + (size_t)p * xs + (size_t)(g0 + gl) * 64 + sub * 8, xv);
    if constexpr (XP > 0) {
      uint32_t hv[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
        hv[j] = *(const uint32_t*)&v2;
      }
      xl[(size_t)p * XLST + gl * 8 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
    }
    float t = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
    t += __shfl_xor(t, 1, 8);
    t += __shfl_xor(t, 2, 8);
    t += __shfl_xor(t, 4, 8);
    if (sub == 0) sxs[p * nsl + gl] = t;
  }
  __syncthreads();
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  htw_v8f acc[NPT];
#pragma unroll
  for (int i = 0; i < NPT; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) acc[i][e] = 0.f;
  for (; g < g1; g += KW) {
    if (g + KW < g1) {
      const int gn = g + KW;
      nl0 = *(const uint4*)(row + gn * 32);
      nl1 = *(const uint4*)(row + gn * 32 + 16);
      nhp = *(const uint4*)(row + C / 2 + gn * 16);
      nsb = *(const uint32_t*)(row + 3 * C / 4 + gn * 4);
    }
    const uint4 l0 = cl0, l1 = cl1, hp = chp;
    const uint32_t sb = csb;
    cl0 = nl0;
    cl1 = nl1;
    chp = nhp;
    csb = nsb;
    vhc_grp<NPT, TX, (XP > 0)>(l0, l1, hp, sb, g, x, xs, P, qrowA, h, sxs, nsl, g0, acc, xl,
                               XLST);
  }
  if constexpr (XP > 0) __syncthreads();  // red aliases the staged x
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) red[w][pt * 16 + h * 8 + e][n] = acc[pt][e];
  __syncthreads();
  if constexpr (MODE == 1) {
    for (int i = tid; i < RW * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      float v = red[rwi * KW][p][nn];
#pragma unroll
      for (int k = 1; k < KW; k++) v += red[rwi * KW + k][p][nn];
      const int r = (blockIdx.x * RW + rwi) * 16 + nn;
      out[((size_t)s * P + p) * R + r] = v;
    }
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == (int)gridDim.y - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const int ns = (int)gridDim.y;
    for (int i = tid; i < RW * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      const int r = (blockIdx.x * RW + rwi) * 16 + nn;
      float v = __builtin_nontemporal_load(out + (size_t)p * R + r);
      for (int k = 1; k < ns; k++)
        v += __builtin_nontemporal_load(out + ((size_t)k * P + p) * R + r);
      const float xx = v * 0.25f;
      tout[(size_t)p * R + r] = xx / (1.f + expf(-xx));
    }
    if (tid == 0) atomicExch(cnt + blockIdx.x, 0);
  } else {
    for (int i = tid; i < RW * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      float v = red[rwi * KW][p][nn];
#pragma unroll
      for (int k = 1; k < KW; k++) v += red[rwi * KW + k][p][nn];
      red[rwi * KW][p][nn] = v;  // G in place (one owner per element)
    }
    __syncthreads();
    for (int i = tid; i < P * 16; i += 256) {
      const int nn = i & 15, p = i >> 4;
      const int c = blockIdx.x * 16 + nn;
      const uint16_t* Rt = rhat + (size_t)p * 4 * dd;
      float a = 0.f;
#pragma unroll
      for (int b = 0; b < 4; b++) {
        float gate = 1.f / (1.f + expf(-red[b * KW][p][nn]));
        a += gate * bf2f(XP > 0 ? rh4[b] : Rt[b * dd + c]);
      }
      const float value = a / 4;
      xo[(size_t)p * dd + c] = value;
      xo16[(size_t)p * dd + c] = f2bf(value);
    }
  }
}

// Native q8g32 (dtype 8) 2-launch verify HC fusion: replays k_q8g32_wmma's
// per-wave math with the same fused epilogues as k_vhc_wmma (MODE 1: down
// 320x10240 split-K ns=3 + silu(0.25*v); MODE 2: up 10240x320 + sigmoid
// combine, keeping G in LDS). Zero requantization, zero KLD vs unfused q8g32.
template <int NPT, int RW, int KW, typename TX, int MODE, int XP, int U = 4>
__global__ __launch_bounds__(256) void k_vhc_q8_wmma(const uint8_t* __restrict__ wq,
                                                     const TX* __restrict__ x, uint64_t xs,
                                                     float* __restrict__ out, int R, int C,
                                                     int gps, int P, float* __restrict__ tout,
                                                     int* __restrict__ cnt,
                                                     const uint16_t* __restrict__ rhat, int dd,
                                                     float* __restrict__ xo,
                                                     uint16_t* __restrict__ xo16) {
  static_assert(RW * KW == 8, "8 waves");
  constexpr int XLMAXG = MODE == 2 ? 10 : 107;  // 32-col groups per slice (C=320 / gps=107)
  constexpr int XLST = XLMAXG * 4 + 1;          // uint4 per staged x row (+16 B pad)
  constexpr int XLN = XP > 0 ? XP * XLST : 1;
  constexpr int REDN = 8 * 16 * NPT * 16;
  constexpr int UN = XP > 0 ? (XLN * 4 > REDN ? XLN * 4 : REDN) : REDN;
  __shared__ __attribute__((aligned(16))) float lds_u[UN];  // staged x, then red
  float(*red)[16 * NPT][16] = (float(*)[16 * NPT][16])lds_u;
  uint4* xl = (uint4*)lds_u;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int rw = w / KW, kw = w % KW;
  const int s = blockIdx.y;
  const int ng = C >> 5;
  const int g0 = s * gps, g1 = min(ng, g0 + gps), nsl = g1 - g0;
  const int n = lane & 15, h = lane >> 4;
  const int r0 = MODE == 2 ? rw * dd + blockIdx.x * 16 : (blockIdx.x * RW + rw) * 16;
  const int8_t* row = (const int8_t*)wq + (size_t)(r0 + n) * C + 16 * h;
  const __half* srow = (const __half*)(wq + (size_t)R * C) + (size_t)(r0 + n) * ng;
  uint16_t rh4[4] = {0, 0, 0, 0};
  if constexpr (MODE == 2 && XP > 0) {
    if (tid < P * 16) {
      const uint16_t* Rt = rhat + (size_t)(tid >> 4) * 4 * dd + blockIdx.x * 16 + (tid & 15);
#pragma unroll
      for (int b = 0; b < 4; b++) rh4[b] = Rt[b * dd];
    }
  }
  if constexpr (XP > 0) {
    for (int i = tid; i < P * nsl * 4; i += 256) {
      const int sub = i & 3, pg = i >> 2, p = pg / nsl, gl = pg - p * nsl;
      float xv[8];
      hv2::ldx8(x + (size_t)p * xs + (size_t)(g0 + gl) * 32 + sub * 8, xv);
      uint32_t hv[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
        hv[j] = *(const uint32_t*)&v2;
      }
      xl[(size_t)p * XLST + gl * 4 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
    }
    __syncthreads();
  }
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  htw_v8f acc[NPT];
#pragma unroll
  for (int i = 0; i < NPT; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) acc[i][e] = 0.f;
  const int gs = g0 + kw;
  const int ni = gs < g1 ? (g1 - gs + KW - 1) / KW : 0;
  uint4 cw[U], nw[U];
  __half cs[U], nsc[U];
  const auto load = [&](int i0, uint4* wv, __half* sv) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = i0 + u;
      if (i < ni) {
        const int g = gs + KW * i;
        wv[u] = *(const uint4*)(row + (size_t)g * 32);
        sv[u] = srow[g];
      }
    }
  };
  load(0, cw, cs);
  for (int i0 = 0; i0 < ni; i0 += U) {
    if (i0 + U < ni) load(i0 + U, nw, nsc);
#pragma unroll
    for (int u = 0; u < U; u++) {
      if (i0 + u >= ni) break;
      const int g = gs + KW * (i0 + u);
      const uint32_t ww[4] = {cw[u].x, cw[u].y, cw[u].z, cw[u].w};
      const float scale = __half2float(cs[u]);
      uint32_t own[8], oth[8];
#pragma unroll
      for (int i = 0; i < 4; i++) q8w::dec4(ww[i], own[2 * i], own[2 * i + 1]);
#pragma unroll
      for (int j = 0; j < 8; j++)
        oth[j] = (uint32_t)__builtin_amdgcn_permlanex16((int)own[j], (int)own[j], 0x76543210,
                                                        (int)0xfedcba98, false, false);
      htw_v8f d[NPT];
#pragma unroll
      for (int i = 0; i < NPT; i++)
#pragma unroll
        for (int e = 0; e < 8; e++) d[i][e] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        uint32_t bw[8];
#pragma unroll
        for (int j = 0; j < 8; j++) bw[j] = (h == ks) ? own[j] : oth[j];
        htw_v16h bf;
        memcpy(&bf, bw, 32);
#pragma unroll
        for (int pt = 0; pt < NPT; pt++) {
          const int p = pt * 16 + qrowA;
          uint32_t aw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          if constexpr (XP > 0) {
            if (p < P) {
              const uint4* qx = xl + (size_t)p * XLST + (g - g0) * 4 + ks * 2;
              const uint4 a0 = qx[0], a1 = qx[1];
              aw[0] = a0.x; aw[1] = a0.y; aw[2] = a0.z; aw[3] = a0.w;
              aw[4] = a1.x; aw[5] = a1.y; aw[6] = a1.z; aw[7] = a1.w;
            }
          } else if (p < P) {
            const TX* xp = x + (size_t)p * xs + (size_t)g * 32 + ks * 16;
            float xv[16];
            hv2::ldx8(xp, xv);
            hv2::ldx8(xp + 8, xv + 8);
#pragma unroll
            for (int j = 0; j < 8; j++) {
              const __half2 hv = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
              aw[j] = *(const uint32_t*)&hv;
            }
          }
          htw_v16h af;
          memcpy(&af, aw, 32);
          d[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, d[pt]);
        }
      }
#pragma unroll
      for (int pt = 0; pt < NPT; pt++)
#pragma unroll
        for (int e = 0; e < 8; e++) acc[pt][e] = fmaf(scale, d[pt][e], acc[pt][e]);
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      cw[u] = nw[u];
      cs[u] = nsc[u];
    }
  }
  if constexpr (XP > 0) __syncthreads();  // red aliases the staged x
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) red[w][pt * 16 + h * 8 + e][n] = acc[pt][e];
  __syncthreads();
  if constexpr (MODE == 1) {
    for (int i = tid; i < RW * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      float v = red[rwi * KW][p][nn];
#pragma unroll
      for (int k = 1; k < KW; k++) v += red[rwi * KW + k][p][nn];
      const int r = (blockIdx.x * RW + rwi) * 16 + nn;
      out[((size_t)s * P + p) * R + r] = v;
    }
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == (int)gridDim.y - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const int ns = (int)gridDim.y;
    for (int i = tid; i < RW * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      const int r = (blockIdx.x * RW + rwi) * 16 + nn;
      float v = __builtin_nontemporal_load(out + (size_t)p * R + r);
      for (int k = 1; k < ns; k++)
        v += __builtin_nontemporal_load(out + ((size_t)k * P + p) * R + r);
      const float xx = v * 0.25f;
      tout[(size_t)p * R + r] = xx / (1.f + expf(-xx));
    }
    if (tid == 0) atomicExch(cnt + blockIdx.x, 0);
  } else {
    for (int i = tid; i < RW * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      float v = red[rwi * KW][p][nn];
#pragma unroll
      for (int k = 1; k < KW; k++) v += red[rwi * KW + k][p][nn];
      red[rwi * KW][p][nn] = v;  // G in place (one owner per element)
    }
    __syncthreads();
    for (int i = tid; i < P * 16; i += 256) {
      const int nn = i & 15, p = i >> 4;
      const int c = blockIdx.x * 16 + nn;
      const uint16_t* Rt = rhat + (size_t)p * 4 * dd;
      float a = 0.f;
#pragma unroll
      for (int b = 0; b < 4; b++) {
        float gate = 1.f / (1.f + expf(-red[b * KW][p][nn]));
        a += gate * bf2f(XP > 0 ? rh4[b] : Rt[b * dd + c]);
      }
      const float value = a / 4;
      xo[(size_t)p * dd + c] = value;
      xo16[(size_t)p * dd + c] = f2bf(value);
    }
  }
}

// Monotonic grid-wide barrier (graph-safe, zero reset race). Caller must ensure
// gridDim.x <= maxActiveBlocksPerMultiprocessor * numCU.
__device__ __forceinline__ void vhc_grid_barrier(uint64_t* bar, int nblocks) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint64_t old =
        __hip_atomic_fetch_add(bar, 1ULL, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    const uint64_t target = (old / (uint64_t)nblocks + 1ULL) * (uint64_t)nblocks;
    while (__hip_atomic_load(bar, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  __threadfence();
}

// Single-kernel 40-block grid-barrier fused verify HC for d == 2048, gr == 256,
// 4 branches, q8g32 weights (Qwen4-35B-A3B, P = 1..8):
//   grid = 40 blocks (1 block/CU on gfx1151), block = 256 threads (8 waves).
//   Phase 0 (DO_SCAT): scatter + rmsnorm + next inject partials -> grid barrier
//   Phase 1: hc_down (256 x 8192 q8g32, 256 threads = 256 groups, 0 K-loop,
//            rhat loaded once per block for all 6-7 rows) + silu(0.25*v) -> grid barrier
//   Phase 2: tout[P][256] staged once in LDS (4-8 KB) + hc_up (8192 x 256 q8g32,
//            4 branches with b+1 weight prefetch) + sigmoid combine -> xo / xo16
__device__ __forceinline__ float vhc_q8_b(uint32_t v, int k) {
  return (float)(int8_t)((v >> (k * 8)) & 0xFFu);
}

template <int P, bool DO_SCAT>
__global__ __launch_bounds__(256, 1) void k_vhc_q8_d2048_fused(
    const float* __restrict__ pfull, const float* __restrict__ pin,
    uint16_t* __restrict__ R_res, const float* __restrict__ y_in,
    const float* __restrict__ hw, const uint16_t* __restrict__ winj,
    float* __restrict__ pout, float eps,
    const uint8_t* __restrict__ w_dn, const uint8_t* __restrict__ w_up,
    uint16_t* __restrict__ rhat, float* __restrict__ tout, uint64_t* __restrict__ bar,
    float* __restrict__ xo, uint16_t* __restrict__ xo16) {
  constexpr int NBLOCKS = 40;
  constexpr int DD = 2048, GR = 256, C_DN = 8192;
  __shared__ float ts[P][GR];  // 4 KB (P=4) .. 8 KB (P=8); reused for Phase 0/1 reductions

  const int bid = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;

  // ---- Phase 0: scatter + rmsnorm + next inject partials ----
  if constexpr (DO_SCAT) {
    for (int idx = bid; idx < 4 * P; idx += NBLOCKS) {
      const int b = idx & 3;
      const int t = idx >> 2;
      const float x = pin ? inj_psum(pin + (size_t)t * 16 + b) : pfull[(size_t)t * 4 + b];
      const float inject = 2.f / (1.f + expf(-x * 0.25f));
      uint16_t* Rg = R_res + ((size_t)t * 4 + b) * DD;
      const float* yg = y_in + (size_t)t * DD;
      uint16_t* og = rhat + ((size_t)t * 4 + b) * DD;
      const float* wg = hw + (size_t)b * DD;
      float values[8];
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int c = tid + j * 256;
        const uint16_t r16 = f2bf(bf2f(Rg[c]) + inject * yg[c]);
        Rg[c] = r16;
        const float rounded = bf2f(r16);
        ss += rounded * rounded;
        values[j] = rounded;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
      if (lane == 0) ts[0][w] = ss;
      __syncthreads();
      if (tid == 0) {
        float tot = ts[0][0];
#pragma unroll
        for (int wv = 1; wv < 8; wv++) tot += ts[0][wv];
        ts[0][0] = rsqrtf(tot / DD + eps);
      }
      __syncthreads();
      const float inv = ts[0][0];
      float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int c = tid + j * 256;
        const uint16_t o = f2bf(values[j] * inv * (1.f + wg[c]));
        og[c] = o;
        const float of = bf2f(o);
#pragma unroll
        for (int k = 0; k < 4; k++)
          a[k] += of * bf2f(winj[(size_t)k * 4 * DD + (size_t)b * DD + c]);
      }
#pragma unroll
      for (int k = 0; k < 4; k++)
#pragma unroll
        for (int o = 16; o; o >>= 1) a[k] += __shfl_xor(a[k], o, 32);
      if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 4; k++) ts[0][w * 4 + k] = a[k];
      }
      __syncthreads();
      if (tid < 4) {
        float s = ts[0][tid];
#pragma unroll
        for (int wv = 1; wv < 8; wv++) s += ts[0][wv * 4 + tid];
        pout[((size_t)t * 4 + b) * 4 + tid] = s;
      }
      if (idx + NBLOCKS < 4 * P) __syncthreads();
    }
    vhc_grid_barrier(bar, NBLOCKS);
  }

  // ---- Phase 1: hc_down (256 x 8192 q8g32) + silu(0.25*v) ----
  // 256 threads == 256 groups (g = tid): zero K-loop, 8192B contiguous per row.
  {
    const int8_t* q_dn = (const int8_t*)w_dn;
    const __half* s_dn = (const __half*)(w_dn + (size_t)GR * C_DN);
    typedef uint32_t vhc_u4 __attribute__((ext_vector_type(4)));
    vhc_u4 xv[P <= 4 ? P : 1][4];
    if constexpr (P <= 4) {
#pragma unroll
      for (int p = 0; p < P; p++) {
        const uint16_t* xg = rhat + (size_t)p * C_DN + tid * 32;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          if constexpr (DO_SCAT)
            xv[p][i] = __builtin_nontemporal_load((const vhc_u4*)(xg + i * 8));
          else
            xv[p][i] = *(const vhc_u4*)(xg + i * 8);
        }
      }
    }
    if (bid < GR) {
      const uint4* c0 = (const uint4*)(q_dn + (size_t)bid * C_DN + tid * 32);
      uint4 a0 = c0[0], a1 = c0[1];
      __half sc_h = s_dn[(size_t)bid * GR + tid];
      for (int row = bid; row < GR; row += NBLOCKS) {
        uint4 n0, n1;
        __half nsc_h;
        const int nrow = row + NBLOCKS;
        if (nrow < GR) {
          const uint4* cn = (const uint4*)(q_dn + (size_t)nrow * C_DN + tid * 32);
          n0 = cn[0];
          n1 = cn[1];
          nsc_h = s_dn[(size_t)nrow * GR + tid];
        }
        const uint32_t ww[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float sc = __half2float(sc_h);
        float wf[32];
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
          for (int k = 0; k < 4; k++) wf[i * 4 + k] = vhc_q8_b(ww[i], k);
        float acc[P];
#pragma unroll
        for (int p = 0; p < P; p++) {
          float d = 0.f;
          vhc_u4 lx[4];
          if constexpr (P <= 4) {
#pragma unroll
            for (int i = 0; i < 4; i++) lx[i] = xv[p][i];
          } else {
            const uint16_t* xg = rhat + (size_t)p * C_DN + tid * 32;
#pragma unroll
            for (int i = 0; i < 4; i++) {
              if constexpr (DO_SCAT)
                lx[i] = __builtin_nontemporal_load((const vhc_u4*)(xg + i * 8));
              else
                lx[i] = *(const vhc_u4*)(xg + i * 8);
            }
          }
          const uint32_t* tv = (const uint32_t*)lx;
#pragma unroll
          for (int i = 0; i < 4; i++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
              d += wf[i * 8 + 2 * j] * __uint_as_float(tv[i * 4 + j] << 16);
              d += wf[i * 8 + 2 * j + 1] * __uint_as_float(tv[i * 4 + j] & 0xFFFF0000u);
            }
          }
          acc[p] = sc * d;
        }
#pragma unroll
        for (int p = 0; p < P; p++) {
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) acc[p] += __shfl_down_sync(~0ull, acc[p], off);
          if (lane == 0) ts[p][w] = acc[p];
        }
        __syncthreads();
        if (tid < P) {
          float v = ts[tid][0];
#pragma unroll
          for (int wv = 1; wv < 8; wv++) v += ts[tid][wv];
          const float z = v * 0.25f;
          tout[(size_t)tid * GR + row] = z / (1.f + expf(-z));
        }
        if (nrow < GR) {
          a0 = n0;
          a1 = n1;
          sc_h = nsc_h;
          __syncthreads();
        }
      }
    }
    vhc_grid_barrier(bar, NBLOCKS);
  }

  // ---- Phase 2: hc_up (8192 x 256 q8g32) + sigmoid combine ----
  {
    const int8_t* q_up = (const int8_t*)w_up;
    const __half* s_up = (const __half*)(w_up + (size_t)C_DN * GR);
    for (int i = tid; i < P * GR; i += 256) {
      const int p = i >> 8, c = i & 255;
      ts[p][c] = __builtin_nontemporal_load(tout + (size_t)p * GR + c);
    }
    __syncthreads();

    const int ll = lane & 7;
    const int cw = lane >> 3;
    // Warp-interleaved distribution across all 40 CUs: 512 4-col warp-tiles
    // (DD/4) spread as w*40+bid -> 100% of 40 CUs active in both rounds.
    for (int wt = w * NBLOCKS + bid; wt < DD / 4; wt += 8 * NBLOCKS) {
      const int j = wt * 4 + cw;
      float acc[4][P];
      const uint4* c0 = (const uint4*)(q_up + (size_t)j * GR + ll * 32);
      uint4 a0 = c0[0], a1 = c0[1];
      __half sc_h = s_up[(size_t)j * 8 + ll];
#pragma unroll
      for (int b = 0; b < 4; b++) {
        uint4 n0, n1;
        __half nsc_h;
        if (b < 3) {
          const uint64_t nrow = (uint64_t)(b + 1) * DD + j;
          const uint4* cn = (const uint4*)(q_up + nrow * GR + ll * 32);
          n0 = cn[0];
          n1 = cn[1];
          nsc_h = s_up[nrow * 8 + ll];
        }
        const uint32_t ww[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float sc = __half2float(sc_h);
        float wf[32];
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
          for (int k = 0; k < 4; k++) wf[i * 4 + k] = vhc_q8_b(ww[i], k);
#pragma unroll
        for (int p = 0; p < P; p++) {
          const float* tg = ts[p] + ll * 32;
          float dp = 0.f;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const float4 tv = *(const float4*)(tg + i * 4);
            dp += wf[i * 4] * tv.x + wf[i * 4 + 1] * tv.y + wf[i * 4 + 2] * tv.z +
                  wf[i * 4 + 3] * tv.w;
          }
          acc[b][p] = sc * dp;
        }
        if (b < 3) {
          a0 = n0;
          a1 = n1;
          sc_h = nsc_h;
        }
      }
#pragma unroll
      for (int b = 0; b < 4; b++)
#pragma unroll
        for (int p = 0; p < P; p++)
#pragma unroll
          for (int off = 4; off > 0; off >>= 1)
            acc[b][p] += __shfl_down_sync(~0ull, acc[b][p], off, 8);

      if (ll == 0) {
#pragma unroll
        for (int p = 0; p < P; p++) {
          const uint16_t* Rt = rhat + (size_t)p * 4 * DD;
          float sum = 0.f;
#pragma unroll
          for (int b = 0; b < 4; b++) {
            const float gate = 1.f / (1.f + expf(-acc[b][p]));
            uint16_t rh16;
            if constexpr (DO_SCAT)
              rh16 = __builtin_nontemporal_load(Rt + (size_t)b * DD + j);
            else
              rh16 = Rt[(size_t)b * DD + j];
            sum += gate * bf2f(rh16);
          }
          const float val = sum * 0.25f;
          xo[(size_t)p * DD + j] = val;
          if (xo16) xo16[(size_t)p * DD + j] = f2bf(val);
        }
      }
    }
  }
}

// 1-launch P=1 fused Q8G32 HC down+silu + up+sigmoid+combine for d=2048, gr=256 (float rhat).
// Grid: 40 blocks x 256 threads (1 block/CU, grid barrier safe on 40-CU gfx1151).
__global__ __launch_bounds__(256, 1) void k_hcf_q8_d2048_fused(
    const uint8_t* __restrict__ w_dn, const uint8_t* __restrict__ w_up,
    const float* __restrict__ rhat, float* __restrict__ tout,
    uint64_t* __restrict__ bar, float* __restrict__ xo) {
  constexpr int NBLOCKS = 40;
  constexpr int DD = 2048, GR = 256, C_DN = 8192;
  __shared__ float ts[GR];

  const int bid = (int)blockIdx.x;
  const int tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5;

  // ---- Phase 1: hc_down (256 x 8192 q8g32) + silu(0.25*v) ----
  {
    const int8_t* q_dn = (const int8_t*)w_dn;
    const __half* s_dn = (const __half*)(w_dn + (size_t)GR * C_DN);
    float xv[32];
    const float* xg = rhat + tid * 32;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 fv = *(const float4*)(xg + i * 4);
      xv[i * 4] = fv.x; xv[i * 4 + 1] = fv.y; xv[i * 4 + 2] = fv.z; xv[i * 4 + 3] = fv.w;
    }
    const uint4* c0 = (const uint4*)(q_dn + (size_t)bid * C_DN + tid * 32);
    uint4 a0 = c0[0], a1 = c0[1];
    __half sc_h = s_dn[(size_t)bid * GR + tid];
    for (int row = bid; row < GR; row += NBLOCKS) {
      uint4 n0, n1;
      __half nsc_h;
      const int nrow = row + NBLOCKS;
      if (nrow < GR) {
        const uint4* cn = (const uint4*)(q_dn + (size_t)nrow * C_DN + tid * 32);
        n0 = cn[0]; n1 = cn[1];
        nsc_h = s_dn[(size_t)nrow * GR + tid];
      }
      const uint32_t ww[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float sc = __half2float(sc_h);
      float d = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const uint32_t v = ww[i];
        d = fmaf(vhc_q8_b(v, 0), xv[i * 4], d);
        d = fmaf(vhc_q8_b(v, 1), xv[i * 4 + 1], d);
        d = fmaf(vhc_q8_b(v, 2), xv[i * 4 + 2], d);
        d = fmaf(vhc_q8_b(v, 3), xv[i * 4 + 3], d);
      }
      float acc = sc * d;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(~0ull, acc, off);
      if (lane == 0) ts[w] = acc;
      __syncthreads();
      if (tid == 0) {
        float v = ts[0];
#pragma unroll
        for (int wv = 1; wv < 8; wv++) v += ts[wv];
        const float z = v * 0.25f;
        tout[row] = z / (1.f + expf(-z));
      }
      if (nrow < GR) {
        a0 = n0; a1 = n1; sc_h = nsc_h;
        __syncthreads();
      }
    }
    vhc_grid_barrier(bar, NBLOCKS);
  }

  // ---- Phase 2: hc_up (8192 x 256 q8g32) + sigmoid combine ----
  {
    const int8_t* q_up = (const int8_t*)w_up;
    const __half* s_up = (const __half*)(w_up + (size_t)C_DN * GR);
    ts[tid] = __builtin_nontemporal_load(tout + tid);
    __syncthreads();

    const int ll = lane & 7;
    const int cw = lane >> 3;
    const float* tg = ts + ll * 32;
    float tv[32];
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 fv = *(const float4*)(tg + i * 4);
      tv[i * 4] = fv.x; tv[i * 4 + 1] = fv.y; tv[i * 4 + 2] = fv.z; tv[i * 4 + 3] = fv.w;
    }
    for (int wt = w * NBLOCKS + bid; wt < DD / 4; wt += 8 * NBLOCKS) {
      const int j = wt * 4 + cw;
      float acc[4];
      const uint4* c0 = (const uint4*)(q_up + (size_t)j * GR + ll * 32);
      uint4 a0 = c0[0], a1 = c0[1];
      __half sc_h = s_up[(size_t)j * 8 + ll];
#pragma unroll
      for (int b = 0; b < 4; b++) {
        uint4 n0, n1;
        __half nsc_h;
        if (b < 3) {
          const uint64_t nrow = (uint64_t)(b + 1) * DD + j;
          const uint4* cn = (const uint4*)(q_up + nrow * GR + ll * 32);
          n0 = cn[0]; n1 = cn[1];
          nsc_h = s_up[nrow * 8 + ll];
        }
        const uint32_t ww[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float sc = __half2float(sc_h);
        float dp = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const uint32_t v = ww[i];
          dp = fmaf(vhc_q8_b(v, 0), tv[i * 4], dp);
          dp = fmaf(vhc_q8_b(v, 1), tv[i * 4 + 1], dp);
          dp = fmaf(vhc_q8_b(v, 2), tv[i * 4 + 2], dp);
          dp = fmaf(vhc_q8_b(v, 3), tv[i * 4 + 3], dp);
        }
        acc[b] = sc * dp;
        if (b < 3) { a0 = n0; a1 = n1; sc_h = nsc_h; }
      }
#pragma unroll
      for (int b = 0; b < 4; b++)
#pragma unroll
        for (int off = 4; off > 0; off >>= 1)
          acc[b] += __shfl_down_sync(~0ull, acc[b], off, 8);
      if (ll == 0) {
        float sum = 0.f;
#pragma unroll
        for (int b = 0; b < 4; b++) {
          const float g = 1.f / (1.f + expf(-acc[b]));
          sum += g * rhat[(size_t)b * DD + j];
        }
        xo[j] = sum * 0.25f;
      }
    }
  }
}

// Single-kernel grid-barrier fused verify HC (P <= 16, d == 2560, 4 branches):
// grid = 80 blocks (40 CU x 2 blocks/CU), block = 256 threads.
//   Phase 0 (DO_SCAT): scatter_norm_inj_bf16 on first 4*P blocks -> grid barrier
//   Phase 1: down q6g64 WMMA (20 row-tiles x ns=4 split-K, gps=40) + last-arriving
//            slice reduce + silu(0.25*v) -> grid barrier
//   Phase 2: up q6g64 WMMA + sigmoid combine (2 x 16-col tiles per block, shared xl_up)
template <int XP_DN, bool DO_SCAT>
__global__ __launch_bounds__(256, 2) void k_vhc_fused(
    // Phase 0 (scatter_norm_inj; unused when !DO_SCAT)
    const float* __restrict__ pfull, const float* __restrict__ pin,
    uint16_t* __restrict__ R_res, const float* __restrict__ y_in,
    const float* __restrict__ hw, const uint16_t* __restrict__ winj,
    float* __restrict__ pout, float eps,
    // Phase 1 & 2 (down + up + combine)
    const uint8_t* __restrict__ w_dn, int st_dn,
    const uint8_t* __restrict__ w_up, int st_up,
    uint16_t* __restrict__ rhat, float* __restrict__ part,
    float* __restrict__ tout, int* __restrict__ cnt, uint64_t* __restrict__ bar,
    int P, float* __restrict__ xo, uint16_t* __restrict__ xo16) {
  constexpr int NBLOCKS = 80;
  constexpr int R_DN = 320, C_DN = 10240, DD = 2560, GPS_DN = 40, NS_DN = 4;
  constexpr int XLST_DN = GPS_DN * 8 + 1;  // 321 uint4 per token
  constexpr int XLST_UP = 5 * 8 + 1;       // 41 uint4 per token
  constexpr int REDN = 8 * 16 * 16;        // 2048 floats
  constexpr int UP_NEED = 16 * XLST_UP * 4 + REDN;  // 2624 + 2048 = 4672 floats
  constexpr int DN_NEED = XP_DN > 0 ? (XP_DN * XLST_DN * 4) : REDN;
  constexpr int UN = DN_NEED > UP_NEED ? DN_NEED : UP_NEED;
  __shared__ float sxs[16 * GPS_DN];  // 640 floats (also scratch for Phase 0)
  __shared__ __attribute__((aligned(16))) float lds_u[UN];
  __shared__ int s_last;

  const int bid = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int n = lane & 15, h = lane >> 4;
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);

  // ---- Phase 0: scatter + rmsnorm + next inject partials ----
  if constexpr (DO_SCAT) {
    if (bid < 4 * P) {
      const int b = bid & 3;
      const int t = bid >> 2;
      float inject = 0.f;
      {
        const float x = pin ? inj_psum(pin + (size_t)t * 16 + b) : pfull[(size_t)t * 4 + b];
        inject = 2.f / (1.f + expf(-x * 0.25f));
      }
      uint16_t* Rg = R_res + ((size_t)t * 4 + b) * DD;
      const float* yg = y_in + (size_t)t * DD;
      uint16_t* og = rhat + ((size_t)t * 4 + b) * DD;
      const float* wg = hw + (size_t)b * DD;
      float values[10];
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 10; j++) {
        const int c = tid + j * 256;
        const uint16_t r16 = f2bf(bf2f(Rg[c]) + inject * yg[c]);
        Rg[c] = r16;
        const float rounded = bf2f(r16);
        ss += rounded * rounded;
        values[j] = rounded;
      }
      // Wave-shuffle + 8-float LDS reduction
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
      if (lane == 0) sxs[w] = ss;
      __syncthreads();
      if (tid == 0) {
        float tot = sxs[0];
#pragma unroll
        for (int wv = 1; wv < 8; wv++) tot += sxs[wv];
        sxs[0] = rsqrtf(tot / DD + eps);
      }
      __syncthreads();
      const float inv = sxs[0];
      float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int j = 0; j < 10; j++) {
        const int c = tid + j * 256;
        const uint16_t o = f2bf(values[j] * inv * (1.f + wg[c]));
        og[c] = o;
        const float of = bf2f(o);
#pragma unroll
        for (int k = 0; k < 4; k++)
          a[k] += of * bf2f(winj[(size_t)k * 4 * DD + (size_t)b * DD + c]);
      }
#pragma unroll
      for (int k = 0; k < 4; k++)
#pragma unroll
        for (int o = 16; o; o >>= 1) a[k] += __shfl_xor(a[k], o, 32);
      if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 4; k++) sxs[w * 4 + k] = a[k];
      }
      __syncthreads();
      if (tid < 4) {
        float s = sxs[tid];
#pragma unroll
        for (int wv = 1; wv < 8; wv++) s += sxs[wv * 4 + tid];
        pout[((size_t)t * 4 + b) * 4 + tid] = s;
      }
    }
    vhc_grid_barrier(bar, NBLOCKS);
  }

  // ---- Phase 1: down (320 x 10240 q6g64, 20 row-tiles x 4 split-K, gps=40) ----
  {
    const int rt = bid >> 2;
    const int s = bid & 3;
    const int g0 = s * GPS_DN, g1 = g0 + GPS_DN;
    const int r0 = rt * 16;
    const uint8_t* row = w_dn + (size_t)(r0 + n) * st_dn;
    uint4* xl_dn = (uint4*)lds_u;
    float(*red_dn)[16][16] = (float(*)[16][16])lds_u;

    int g = g0 + w;  // RW=1, KW=8 -> kw = w
    uint4 cl0 = *(const uint4*)(row + g * 32);
    uint4 cl1 = *(const uint4*)(row + g * 32 + 16);
    uint4 chp = *(const uint4*)(row + C_DN / 2 + g * 16);
    uint32_t csb = *(const uint32_t*)(row + 3 * C_DN / 4 + g * 4);
    uint4 nl0, nl1, nhp;
    uint32_t nsb = 0;

    for (int i = tid; i < P * GPS_DN * 8; i += 256) {
      const int sub = i & 7, pg = i >> 3, p = pg / GPS_DN, gl = pg - p * GPS_DN;
      float xv[8];
      if constexpr (DO_SCAT) {
        hv2::ldx8_nt(rhat + (size_t)p * C_DN + (size_t)(g0 + gl) * 64 + sub * 8, xv);
      } else {
        hv2::ldx8(rhat + (size_t)p * C_DN + (size_t)(g0 + gl) * 64 + sub * 8, xv);
      }
      if constexpr (XP_DN > 0) {
        uint32_t hv[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
          hv[j] = *(const uint32_t*)&v2;
        }
        xl_dn[(size_t)p * XLST_DN + gl * 8 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
      }
      float t = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
      t += __shfl_xor(t, 1, 8);
      t += __shfl_xor(t, 2, 8);
      t += __shfl_xor(t, 4, 8);
      if (sub == 0) sxs[p * GPS_DN + gl] = t;
    }
    __syncthreads();

    htw_v8f acc[1];
#pragma unroll
    for (int e = 0; e < 8; e++) acc[0][e] = 0.f;
    for (; g < g1; g += 8) {
      if (g + 8 < g1) {
        const int gn = g + 8;
        nl0 = *(const uint4*)(row + gn * 32);
        nl1 = *(const uint4*)(row + gn * 32 + 16);
        nhp = *(const uint4*)(row + C_DN / 2 + gn * 16);
        nsb = *(const uint32_t*)(row + 3 * C_DN / 4 + gn * 4);
      }
      const uint4 l0 = cl0, l1 = cl1, hp = chp;
      const uint32_t sb = csb;
      cl0 = nl0; cl1 = nl1; chp = nhp; csb = nsb;
      vhc_grp<1, uint16_t, (XP_DN > 0), DO_SCAT>(
          l0, l1, hp, sb, g, rhat, (uint64_t)C_DN, P, qrowA, h, sxs, GPS_DN, g0,
          acc, xl_dn, XLST_DN);
    }
    if constexpr (XP_DN > 0) __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; e++) red_dn[w][h * 8 + e][n] = acc[0][e];
    __syncthreads();
    for (int i = tid; i < P * 16; i += 256) {
      const int nn = i & 15, p = i >> 4;
      float v = red_dn[0][p][nn];
#pragma unroll
      for (int k = 1; k < 8; k++) v += red_dn[k][p][nn];
      part[((size_t)s * P + p) * R_DN + r0 + nn] = v;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(cnt + rt, 1) == NS_DN - 1);
    __syncthreads();
    if (s_last) {
      __threadfence();
      for (int i = tid; i < P * 16; i += 256) {
        const int nn = i & 15, p = i >> 4;
        const int r = r0 + nn;
        float v = __builtin_nontemporal_load(part + (size_t)p * R_DN + r);
#pragma unroll
        for (int k = 1; k < NS_DN; k++)
          v += __builtin_nontemporal_load(part + ((size_t)k * P + p) * R_DN + r);
        const float xx = v * 0.25f;
        tout[(size_t)p * R_DN + r] = xx / (1.f + expf(-xx));
      }
      if (tid == 0) atomicExch(cnt + rt, 0);
    }
    vhc_grid_barrier(bar, NBLOCKS);
  }

  // ---- Phase 2: up (10240 x 320 q6g64) + sigmoid combine (2 tiles / block) ----
  {
    const int rw = w >> 1, kw = w & 1;  // RW=4, KW=2
    uint4* xl_up = (uint4*)lds_u;
    float(*red_up)[16][16] = (float(*)[16][16])(lds_u + 16 * XLST_UP * 4);

    for (int i = tid; i < P * 5 * 8; i += 256) {
      const int sub = i & 7, pg = i >> 3, p = pg / 5, gl = pg - p * 5;
      float xv[8];
      hv2::ldx8_nt(tout + (size_t)p * 320 + gl * 64 + sub * 8, xv);
      uint32_t hv[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
        hv[j] = *(const uint32_t*)&v2;
      }
      xl_up[(size_t)p * XLST_UP + gl * 8 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
      float t = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
      t += __shfl_xor(t, 1, 8);
      t += __shfl_xor(t, 2, 8);
      t += __shfl_xor(t, 4, 8);
      if (sub == 0) sxs[p * 5 + gl] = t;
    }
    __syncthreads();

    for (int st_i = 0; st_i < 2; st_i++) {
      const int tile_x = bid * 2 + st_i;
      const int r0 = rw * DD + tile_x * 16;
      const uint8_t* row = w_up + (size_t)(r0 + n) * st_up;
      uint16_t rh4[4] = {0, 0, 0, 0};
      if (tid < P * 16) {
        const uint16_t* Rt = rhat + (size_t)(tid >> 4) * 4 * DD + tile_x * 16 + (tid & 15);
#pragma unroll
        for (int b = 0; b < 4; b++) {
          if constexpr (DO_SCAT)
            rh4[b] = __builtin_nontemporal_load(Rt + b * DD);
          else
            rh4[b] = Rt[b * DD];
        }
      }
      int g = kw;
      uint4 cl0 = *(const uint4*)(row + g * 32);
      uint4 cl1 = *(const uint4*)(row + g * 32 + 16);
      uint4 chp = *(const uint4*)(row + 320 / 2 + g * 16);
      uint32_t csb = *(const uint32_t*)(row + 3 * 320 / 4 + g * 4);
      uint4 nl0, nl1, nhp;
      uint32_t nsb = 0;
      htw_v8f acc[1];
#pragma unroll
      for (int e = 0; e < 8; e++) acc[0][e] = 0.f;
      for (; g < 5; g += 2) {
        if (g + 2 < 5) {
          const int gn = g + 2;
          nl0 = *(const uint4*)(row + gn * 32);
          nl1 = *(const uint4*)(row + gn * 32 + 16);
          nhp = *(const uint4*)(row + 320 / 2 + gn * 16);
          nsb = *(const uint32_t*)(row + 3 * 320 / 4 + gn * 4);
        }
        const uint4 l0 = cl0, l1 = cl1, hp = chp;
        const uint32_t sb = csb;
        cl0 = nl0; cl1 = nl1; chp = nhp; csb = nsb;
        vhc_grp<1, float, true>(l0, l1, hp, sb, g, tout, 320ULL, P, qrowA, h,
                                sxs, 5, 0, acc, xl_up, XLST_UP);
      }
#pragma unroll
      for (int e = 0; e < 8; e++) red_up[w][h * 8 + e][n] = acc[0][e];
      __syncthreads();
      for (int i = tid; i < 4 * P * 16; i += 256) {
        const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
        red_up[rwi * 2][p][nn] = red_up[rwi * 2][p][nn] + red_up[rwi * 2 + 1][p][nn];
      }
      __syncthreads();
      if (tid < P * 16) {
        const int nn = tid & 15, p = tid >> 4;
        const int c = tile_x * 16 + nn;
        float a = 0.f;
#pragma unroll
        for (int b = 0; b < 4; b++) {
          const float gate = 1.f / (1.f + expf(-red_up[b * 2][p][nn]));
          a += gate * bf2f(rh4[b]);
        }
        const float value = a * 0.25f;
        xo[(size_t)p * DD + c] = value;
        xo16[(size_t)p * DD + c] = f2bf(value);
      }
      if (st_i == 0) __syncthreads();
    }
  }
}

// ---- Deadlock-free 2-Kernel WMMA q6g64 verify HC fusion (d=2560, P<=8) ----
// Eliminates the 80-block spin-barrier deadlock risk of k_vhc_fused while keeping
// full WMMA throughput and bit-exact math:
//   Kernel A (k_vhc_q6_2k_dn): grid(20, 4) = 80 blocks (40 CU x 2).
//     Each split-K slice s=0..3 corresponds 1-to-1 with branch b=s (2560 cols = 40 groups).
//     When DO_SCAT, each block computes Rhat[0..P-1][s] directly into LDS xl_dn (fp16)
//     from L2-resident R_res/y/hw (R_res read-only -> zero race); only owner block rt==t
//     writes global d_Rhatbf16 and computes next inject partials d_injp[nxt].
//   Kernel B (k_vhc_q6_2k_up): grid(80) x 256 (2 x 16-col tiles = 32 cols/block).
//     WMMA up + sigmoid combine -> xo/xo16, and when DO_SCAT updates R_res in place
//     for its disjoint 32 channels.
template <int PB, bool DO_SCAT>
__global__ __launch_bounds__(256, 2) void k_vhc_q6_2k_dn(
    const float* __restrict__ pfull, const float* __restrict__ pin,
    const uint16_t* __restrict__ R_res, const float* __restrict__ y_in,
    const float* __restrict__ hw, const uint16_t* __restrict__ winj,
    float* __restrict__ pout, float eps,
    const uint8_t* __restrict__ w_dn, int st_dn,
    uint16_t* __restrict__ rhat, float* __restrict__ part,
    float* __restrict__ tout, int* __restrict__ cnt, int P) {
  constexpr int R_DN = 320, C_DN = 10240, DD = 2560, GPS_DN = 40, NS_DN = 4;
  constexpr int XLST_DN = GPS_DN * 8 + 1;  // 321 uint4 = 2568 halfs per token
  constexpr int REDN = 8 * 16 * 16;        // 2048 floats
  constexpr int DN_NEED = PB * XLST_DN * 4;
  constexpr int UN = DN_NEED > REDN ? DN_NEED : REDN;
  __shared__ float sxs[PB * GPS_DN];
  __shared__ __attribute__((aligned(16))) float lds_u[UN];
  __shared__ float s_red[32];
  __shared__ float s_inj[PB];
  __shared__ int s_last;

  const int rt = blockIdx.x;  // 0..19
  const int s = blockIdx.y;   // 0..3 == branch b!
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int n = lane & 15, h = lane >> 4;
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);

  const int g0 = s * GPS_DN, g1 = g0 + GPS_DN;
  const int r0 = rt * 16;
  const uint8_t* row = w_dn + (size_t)(r0 + n) * st_dn;
  uint4* xl_dn = (uint4*)lds_u;
  float(*red_dn)[16][16] = (float(*)[16][16])lds_u;

  // Prefetch first weight group while computing/staging branch s into xl_dn
  int g = g0 + w;
  uint4 cl0 = *(const uint4*)(row + g * 32);
  uint4 cl1 = *(const uint4*)(row + g * 32 + 16);
  uint4 chp = *(const uint4*)(row + C_DN / 2 + g * 16);
  uint32_t csb = *(const uint32_t*)(row + 3 * C_DN / 4 + g * 4);
  uint4 nl0, nl1, nhp;
  uint32_t nsb = 0;

  if constexpr (DO_SCAT) {
    if (tid < P) {
      const float x = pin ? inj_psum(pin + (size_t)tid * 16 + s) : pfull[(size_t)tid * 4 + s];
      s_inj[tid] = 2.f / (1.f + expf(-x * 0.25f));
    }
    __syncthreads();
    const float* wg = hw + (size_t)s * DD;
    __half* xl_h = (__half*)xl_dn;
    for (int t = 0; t < P; t++) {
      const float inject = s_inj[t];
      const uint16_t* Rg = R_res + ((size_t)t * 4 + s) * DD;
      const float* yg = y_in + (size_t)t * DD;
      float vals[10];
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 10; j++) {
        const int c = tid + j * 256;
        const uint16_t r16 = f2bf(bf2f(Rg[c]) + inject * yg[c]);
        const float rf = bf2f(r16);
        vals[j] = rf;
        ss += rf * rf;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
      if (lane == 0) s_red[w] = ss;
      __syncthreads();
      if (tid == 0) {
        float tot = s_red[0];
#pragma unroll
        for (int wv = 1; wv < 8; wv++) tot += s_red[wv];
        s_red[0] = rsqrtf(tot / DD + eps);
      }
      __syncthreads();
      const float inv = s_red[0];
      __half* xlt = xl_h + (size_t)t * XLST_DN * 8;
      if (rt == t) {
        uint16_t* og = rhat + ((size_t)t * 4 + s) * DD;
        float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 10; j++) {
          const int c = tid + j * 256;
          const uint16_t o16 = f2bf(vals[j] * inv * (1.f + wg[c]));
          og[c] = o16;
          const float of = bf2f(o16);
          xlt[c] = __float2half_rn(of);
#pragma unroll
          for (int k = 0; k < 4; k++)
            a[k] += of * bf2f(winj[(size_t)k * C_DN + (size_t)s * DD + c]);
        }
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
          for (int o = 16; o; o >>= 1) a[k] += __shfl_xor(a[k], o, 32);
        if (lane == 0) {
#pragma unroll
          for (int k = 0; k < 4; k++) s_red[w * 4 + k] = a[k];
        }
        __syncthreads();
        if (tid < 4) {
          float sum = s_red[tid];
#pragma unroll
          for (int wv = 1; wv < 8; wv++) sum += s_red[wv * 4 + tid];
          pout[((size_t)t * 4 + s) * 4 + tid] = sum;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 10; j++) {
          const int c = tid + j * 256;
          const uint16_t o16 = f2bf(vals[j] * inv * (1.f + wg[c]));
          xlt[c] = __float2half_rn(bf2f(o16));
        }
      }
      __syncthreads();
    }
    // Compute per-group sum sxs[p * GPS_DN + gl] from xl_dn
    for (int i = tid; i < P * GPS_DN * 8; i += 256) {
      const int sub = i & 7, pg = i >> 3, p = pg / GPS_DN, gl = pg - p * GPS_DN;
      const uint4 v = xl_dn[(size_t)p * XLST_DN + gl * 8 + sub];
      const float2 f0 = __half22float2(*(const __half2*)&v.x);
      const float2 f1 = __half22float2(*(const __half2*)&v.y);
      const float2 f2 = __half22float2(*(const __half2*)&v.z);
      const float2 f3 = __half22float2(*(const __half2*)&v.w);
      float tsum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
      tsum += __shfl_xor(tsum, 1, 8);
      tsum += __shfl_xor(tsum, 2, 8);
      tsum += __shfl_xor(tsum, 4, 8);
      if (sub == 0) sxs[p * GPS_DN + gl] = tsum;
    }
    __syncthreads();
  } else {
    for (int i = tid; i < P * GPS_DN * 8; i += 256) {
      const int sub = i & 7, pg = i >> 3, p = pg / GPS_DN, gl = pg - p * GPS_DN;
      float xv[8];
      hv2::ldx8(rhat + (size_t)p * C_DN + (size_t)(g0 + gl) * 64 + sub * 8, xv);
      uint32_t hv[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
        hv[j] = *(const uint32_t*)&v2;
      }
      xl_dn[(size_t)p * XLST_DN + gl * 8 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
      float tsum = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
      tsum += __shfl_xor(tsum, 1, 8);
      tsum += __shfl_xor(tsum, 2, 8);
      tsum += __shfl_xor(tsum, 4, 8);
      if (sub == 0) sxs[p * GPS_DN + gl] = tsum;
    }
    __syncthreads();
  }

  htw_v8f acc[1];
#pragma unroll
  for (int e = 0; e < 8; e++) acc[0][e] = 0.f;
  for (; g < g1; g += 8) {
    if (g + 8 < g1) {
      const int gn = g + 8;
      nl0 = *(const uint4*)(row + gn * 32);
      nl1 = *(const uint4*)(row + gn * 32 + 16);
      nhp = *(const uint4*)(row + C_DN / 2 + gn * 16);
      nsb = *(const uint32_t*)(row + 3 * C_DN / 4 + gn * 4);
    }
    const uint4 l0 = cl0, l1 = cl1, hp = chp;
    const uint32_t sb = csb;
    cl0 = nl0; cl1 = nl1; chp = nhp; csb = nsb;
    vhc_grp<1, uint16_t, true, false>(l0, l1, hp, sb, g, rhat, (uint64_t)C_DN, P, qrowA, h,
                                      sxs, GPS_DN, g0, acc, xl_dn, XLST_DN);
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; e++) red_dn[w][h * 8 + e][n] = acc[0][e];
  __syncthreads();
  for (int i = tid; i < P * 16; i += 256) {
    const int nn = i & 15, p = i >> 4;
    float v = red_dn[0][p][nn];
#pragma unroll
    for (int k = 1; k < 8; k++) v += red_dn[k][p][nn];
    part[((size_t)s * P + p) * R_DN + r0 + nn] = v;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = (atomicAdd(cnt + rt, 1) == NS_DN - 1);
  __syncthreads();
  if (s_last) {
    __threadfence();
    for (int i = tid; i < P * 16; i += 256) {
      const int nn = i & 15, p = i >> 4;
      const int r = r0 + nn;
      float v = __builtin_nontemporal_load(part + (size_t)p * R_DN + r);
#pragma unroll
      for (int k = 1; k < NS_DN; k++)
        v += __builtin_nontemporal_load(part + ((size_t)k * P + p) * R_DN + r);
      const float xx = v * 0.25f;
      tout[(size_t)p * R_DN + r] = xx / (1.f + expf(-xx));
    }
    if (tid == 0) atomicExch(cnt + rt, 0);
  }
}

template <int PB, bool DO_SCAT>
__global__ __launch_bounds__(256, 2) void k_vhc_q6_2k_up(
    const float* __restrict__ pfull, const float* __restrict__ pin,
    uint16_t* __restrict__ R_res, const float* __restrict__ y_in,
    const uint8_t* __restrict__ w_up, int st_up,
    const float* __restrict__ tout, const uint16_t* __restrict__ rhat,
    float* __restrict__ xo, uint16_t* __restrict__ xo16, int P) {
  constexpr int DD = 2560;
  constexpr int XLST_UP = 5 * 8 + 1;        // 41 uint4 per token
  constexpr int REDN = 8 * 16 * 16;         // 2048 floats
  constexpr int UN = PB * XLST_UP * 4 + REDN;
  __shared__ float sxs[PB * 5];
  __shared__ float s_inj[PB][4];
  __shared__ __attribute__((aligned(16))) float lds_u[UN];

  const int bid = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int n = lane & 15, h = lane >> 4;
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  const int rw = w >> 1, kw = w & 1;  // RW=4, KW=2
  uint4* xl_up = (uint4*)lds_u;
  float(*red_up)[16][16] = (float(*)[16][16])(lds_u + PB * XLST_UP * 4);

  for (int i = tid; i < P * 5 * 8; i += 256) {
    const int sub = i & 7, pg = i >> 3, p = pg / 5, gl = pg - p * 5;
    float xv[8];
    hv2::ldx8(tout + (size_t)p * 320 + gl * 64 + sub * 8, xv);
    uint32_t hv[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
      hv[j] = *(const uint32_t*)&v2;
    }
    xl_up[(size_t)p * XLST_UP + gl * 8 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
    float tsum = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
    tsum += __shfl_xor(tsum, 1, 8);
    tsum += __shfl_xor(tsum, 2, 8);
    tsum += __shfl_xor(tsum, 4, 8);
    if (sub == 0) sxs[p * 5 + gl] = tsum;
  }
  if constexpr (DO_SCAT) {
    if (tid < P * 4) {
      const int p = tid >> 2, b = tid & 3;
      const float x = pin ? inj_psum(pin + (size_t)p * 16 + b) : pfull[(size_t)p * 4 + b];
      s_inj[p][b] = 2.f / (1.f + expf(-x * 0.25f));
    }
  }
  __syncthreads();

  for (int st_i = 0; st_i < 2; st_i++) {
    const int tile_x = bid * 2 + st_i;
    const int r0 = rw * DD + tile_x * 16;
    const uint8_t* row = w_up + (size_t)(r0 + n) * st_up;
    uint16_t rh4[4] = {0, 0, 0, 0};
    if (tid < P * 16) {
      const uint16_t* Rt = rhat + (size_t)(tid >> 4) * 4 * DD + tile_x * 16 + (tid & 15);
#pragma unroll
      for (int b = 0; b < 4; b++) rh4[b] = Rt[b * DD];
    }
    int g = kw;
    uint4 cl0 = *(const uint4*)(row + g * 32);
    uint4 cl1 = *(const uint4*)(row + g * 32 + 16);
    uint4 chp = *(const uint4*)(row + 320 / 2 + g * 16);
    uint32_t csb = *(const uint32_t*)(row + 3 * 320 / 4 + g * 4);
    uint4 nl0, nl1, nhp;
    uint32_t nsb = 0;
    htw_v8f acc[1];
#pragma unroll
    for (int e = 0; e < 8; e++) acc[0][e] = 0.f;
    for (; g < 5; g += 2) {
      if (g + 2 < 5) {
        const int gn = g + 2;
        nl0 = *(const uint4*)(row + gn * 32);
        nl1 = *(const uint4*)(row + gn * 32 + 16);
        nhp = *(const uint4*)(row + 320 / 2 + gn * 16);
        nsb = *(const uint32_t*)(row + 3 * 320 / 4 + gn * 4);
      }
      const uint4 l0 = cl0, l1 = cl1, hp = chp;
      const uint32_t sb = csb;
      cl0 = nl0; cl1 = nl1; chp = nhp; csb = nsb;
      vhc_grp<1, float, true>(l0, l1, hp, sb, g, tout, 320ULL, P, qrowA, h,
                              sxs, 5, 0, acc, xl_up, XLST_UP);
    }
#pragma unroll
    for (int e = 0; e < 8; e++) red_up[w][h * 8 + e][n] = acc[0][e];
    __syncthreads();
    for (int i = tid; i < 4 * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      red_up[rwi * 2][p][nn] = red_up[rwi * 2][p][nn] + red_up[rwi * 2 + 1][p][nn];
    }
    __syncthreads();
    if (tid < P * 16) {
      const int nn = tid & 15, p = tid >> 4;
      const int c = tile_x * 16 + nn;
      float a = 0.f;
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const float gate = 1.f / (1.f + expf(-red_up[b * 2][p][nn]));
        a += gate * bf2f(rh4[b]);
      }
      const float value = a * 0.25f;
      xo[(size_t)p * DD + c] = value;
      xo16[(size_t)p * DD + c] = f2bf(value);
      if constexpr (DO_SCAT) {
        const float yv = y_in[(size_t)p * DD + c];
#pragma unroll
        for (int b = 0; b < 4; b++) {
          uint16_t* Rp = R_res + ((size_t)p * 4 + b) * DD + c;
          *Rp = f2bf(bf2f(*Rp) + s_inj[p][b] * yv);
        }
      }
    }
    if (st_i == 0) __syncthreads();
  }
}

// ---- Deadlock-free 2-Kernel WMMA q8g64 verify HC fusion (d=2560, P<=8) ----
// Lossless native dtype=7 (q8g64) counterpart of k_vhc_q6_2k_{dn,up}.
template <int NPT>
__device__ __forceinline__ void vhc_grp_q8g64(const uint32_t w8[8], const uint32_t sb,
                                              const int g, int P, int qrowA, int h,
                                              const float* sxs, int nsl, int g0, htw_v8f* acc,
                                              const uint4* xl, int xlst) {
  const __half2 k1024 = __half2half2(__float2half(1024.f));
  const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
  const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
  htw_v8f d[NPT];
#pragma unroll
  for (int i = 0; i < NPT; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) d[i][e] = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ks++) {
    const uint32_t c0 = w8[2 * ks];
    const uint32_t c1 = w8[2 * ks + 1];
    uint32_t own[4], oth[4];
    {
      const uint32_t u0 = (0x6400u | (c0 & 255u)) | ((0x6400u | ((c0 >> 8) & 255u)) << 16);
      const uint32_t u1 = (0x6400u | ((c0 >> 16) & 255u)) | ((0x6400u | (c0 >> 24)) << 16);
      const uint32_t u2 = (0x6400u | (c1 & 255u)) | ((0x6400u | ((c1 >> 8) & 255u)) << 16);
      const uint32_t u3 = (0x6400u | ((c1 >> 16) & 255u)) | ((0x6400u | (c1 >> 24)) << 16);
      const __half2 v0 = __hsub2(*(const __half2*)&u0, k1024);
      const __half2 v1 = __hsub2(*(const __half2*)&u1, k1024);
      const __half2 v2 = __hsub2(*(const __half2*)&u2, k1024);
      const __half2 v3 = __hsub2(*(const __half2*)&u3, k1024);
      own[0] = *(const uint32_t*)&v0;
      own[1] = *(const uint32_t*)&v1;
      own[2] = *(const uint32_t*)&v2;
      own[3] = *(const uint32_t*)&v3;
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
      oth[j] = (uint32_t)__builtin_amdgcn_permlanex16((int)own[j], (int)own[j], 0x76543210,
                                                      (int)0xfedcba98, false, false);
    uint32_t bw[8];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      bw[j] = h ? oth[j] : own[j];
      bw[4 + j] = h ? own[j] : oth[j];
    }
    htw_v16h bf;
    memcpy(&bf, bw, 32);
#pragma unroll
    for (int pt = 0; pt < NPT; pt++) {
      const int p = pt * 16 + qrowA;
      uint32_t aw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      if (p < P) {
        const uint4* q = xl + (size_t)p * xlst + (g - g0) * 8 + ks * 2;
        const uint4 a0 = q[0], a1 = q[1];
        aw[0] = a0.x; aw[1] = a0.y; aw[2] = a0.z; aw[3] = a0.w;
        aw[4] = a1.x; aw[5] = a1.y; aw[6] = a1.z; aw[7] = a1.w;
      }
      htw_v16h af;
      memcpy(&af, aw, 32);
      d[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, d[pt]);
    }
  }
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int p = pt * 16 + h * 8 + e;
      const float sxv = p < P ? sxs[p * nsl + (g - g0)] : 0.f;
      acc[pt][e] = fmaf(bi, sxv, fmaf(sc, d[pt][e], acc[pt][e]));
    }
}

__device__ __forceinline__ void load_q8g64_half(const uint8_t* row, int C, int g, int h,
                                                uint32_t w8[8], uint32_t& sb) {
  const uint8_t* gp = row + g * 64 + h * 8;
#pragma unroll
  for (int ks = 0; ks < 4; ks++) {
    w8[2 * ks] = *(const uint32_t*)(gp + ks * 16);
    w8[2 * ks + 1] = *(const uint32_t*)(gp + ks * 16 + 4);
  }
  sb = *(const uint32_t*)(row + C + g * 4);
}

template <int PB, bool DO_SCAT, int DD = 2560>
__global__ __launch_bounds__(256, PB <= 8 ? 2 : 1) void k_vhc_q8g64_2k_dn(
    const float* __restrict__ pfull, const float* __restrict__ pin,
    const uint16_t* __restrict__ R_res, const float* __restrict__ y_in,
    const float* __restrict__ hw, const uint16_t* __restrict__ winj,
    float* __restrict__ pout, float eps,
    const uint8_t* __restrict__ w_dn,
    uint16_t* __restrict__ rhat, float* __restrict__ part,
    float* __restrict__ tout, int* __restrict__ cnt, int P) {
  constexpr int R_DN = DD / 8, C_DN = DD * 4, ST_DN = C_DN + (C_DN / 64) * 4;
  constexpr int GPS_DN = DD / 64, NS_DN = 4, J_LIM = DD / 256;
  constexpr int XLST_DN = GPS_DN * 8 + 1;
  constexpr int REDN = 8 * 16 * 16;
  constexpr int DN_NEED = PB * XLST_DN * 4;
  constexpr int UN = DN_NEED > REDN ? DN_NEED : REDN;
  __shared__ float sxs[PB * GPS_DN];
  __shared__ __attribute__((aligned(16))) float lds_u[UN];
  __shared__ float s_red[32];
  __shared__ float s_inj[PB];
  __shared__ int s_last;

  const int rt = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int n = lane & 15, h = lane >> 4;
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);

  const int g0 = s * GPS_DN, g1 = g0 + GPS_DN;
  const int r0 = rt * 16;
  const uint8_t* row = w_dn + (size_t)(r0 + n) * ST_DN;
  uint4* xl_dn = (uint4*)lds_u;
  float(*red_dn)[16][16] = (float(*)[16][16])lds_u;

  int g = g0 + w;
  uint32_t cw[8], nw[8];
  uint32_t csb = 0, nsb = 0;
  load_q8g64_half(row, C_DN, g, h, cw, csb);

  if constexpr (DO_SCAT) {
    if (tid < P) {
      const float x = pin ? inj_psum(pin + (size_t)tid * 16 + s) : pfull[(size_t)tid * 4 + s];
      s_inj[tid] = 2.f / (1.f + expf(-x * 0.25f));
    }
    __syncthreads();
    const float* wg = hw + (size_t)s * DD;
    __half* xl_h = (__half*)xl_dn;
    for (int t = 0; t < P; t++) {
      const float inject = s_inj[t];
      const uint16_t* Rg = R_res + ((size_t)t * 4 + s) * DD;
      const float* yg = y_in + (size_t)t * DD;
      float vals[J_LIM];
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < J_LIM; j++) {
        const int c = tid + j * 256;
        const uint16_t r16 = f2bf(bf2f(Rg[c]) + inject * yg[c]);
        const float rf = bf2f(r16);
        vals[j] = rf;
        ss += rf * rf;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
      if (lane == 0) s_red[w] = ss;
      __syncthreads();
      if (tid == 0) {
        float tot = s_red[0];
#pragma unroll
        for (int wv = 1; wv < 8; wv++) tot += s_red[wv];
        s_red[0] = rsqrtf(tot / DD + eps);
      }
      __syncthreads();
      const float inv = s_red[0];
      __half* xlt = xl_h + (size_t)t * XLST_DN * 8;
      if (rt == t) {
        uint16_t* og = rhat + ((size_t)t * 4 + s) * DD;
        float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < J_LIM; j++) {
          const int c = tid + j * 256;
          const uint16_t o16 = f2bf(vals[j] * inv * (1.f + wg[c]));
          og[c] = o16;
          const float of = bf2f(o16);
          xlt[c] = __float2half_rn(of);
#pragma unroll
          for (int k = 0; k < 4; k++)
            a[k] += of * bf2f(winj[(size_t)k * C_DN + (size_t)s * DD + c]);
        }
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
          for (int o = 16; o; o >>= 1) a[k] += __shfl_xor(a[k], o, 32);
        if (lane == 0) {
#pragma unroll
          for (int k = 0; k < 4; k++) s_red[w * 4 + k] = a[k];
        }
        __syncthreads();
        if (tid < 4) {
          float sum = s_red[tid];
#pragma unroll
          for (int wv = 1; wv < 8; wv++) sum += s_red[wv * 4 + tid];
          pout[((size_t)t * 4 + s) * 4 + tid] = sum;
        }
      } else {
#pragma unroll
        for (int j = 0; j < J_LIM; j++) {
          const int c = tid + j * 256;
          const uint16_t o16 = f2bf(vals[j] * inv * (1.f + wg[c]));
          xlt[c] = __float2half_rn(bf2f(o16));
        }
      }
      __syncthreads();
    }
    for (int i = tid; i < P * GPS_DN * 8; i += 256) {
      const int sub = i & 7, pg = i >> 3, p = pg / GPS_DN, gl = pg - p * GPS_DN;
      const uint4 v = xl_dn[(size_t)p * XLST_DN + gl * 8 + sub];
      const float2 f0 = __half22float2(*(const __half2*)&v.x);
      const float2 f1 = __half22float2(*(const __half2*)&v.y);
      const float2 f2 = __half22float2(*(const __half2*)&v.z);
      const float2 f3 = __half22float2(*(const __half2*)&v.w);
      float tsum = ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
      tsum += __shfl_xor(tsum, 1, 8);
      tsum += __shfl_xor(tsum, 2, 8);
      tsum += __shfl_xor(tsum, 4, 8);
      if (sub == 0) sxs[p * GPS_DN + gl] = tsum;
    }
    __syncthreads();
  } else {
    for (int i = tid; i < P * GPS_DN * 8; i += 256) {
      const int sub = i & 7, pg = i >> 3, p = pg / GPS_DN, gl = pg - p * GPS_DN;
      float xv[8];
      hv2::ldx8(rhat + (size_t)p * C_DN + (size_t)(g0 + gl) * 64 + sub * 8, xv);
      uint32_t hv[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
        hv[j] = *(const uint32_t*)&v2;
      }
      xl_dn[(size_t)p * XLST_DN + gl * 8 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
      float tsum = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
      tsum += __shfl_xor(tsum, 1, 8);
      tsum += __shfl_xor(tsum, 2, 8);
      tsum += __shfl_xor(tsum, 4, 8);
      if (sub == 0) sxs[p * GPS_DN + gl] = tsum;
    }
    __syncthreads();
  }

  htw_v8f acc[1];
#pragma unroll
  for (int e = 0; e < 8; e++) acc[0][e] = 0.f;
  for (; g < g1; g += 8) {
    if (g + 8 < g1) load_q8g64_half(row, C_DN, g + 8, h, nw, nsb);
    uint32_t wcur[8];
#pragma unroll
    for (int i = 0; i < 8; i++) wcur[i] = cw[i];
    const uint32_t sb = csb;
#pragma unroll
    for (int i = 0; i < 8; i++) cw[i] = nw[i];
    csb = nsb;
    vhc_grp_q8g64<1>(wcur, sb, g, P, qrowA, h, sxs, GPS_DN, g0, acc, xl_dn, XLST_DN);
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; e++) red_dn[w][h * 8 + e][n] = acc[0][e];
  __syncthreads();
  for (int i = tid; i < P * 16; i += 256) {
    const int nn = i & 15, p = i >> 4;
    float v = red_dn[0][p][nn];
#pragma unroll
    for (int k = 1; k < 8; k++) v += red_dn[k][p][nn];
    part[((size_t)s * P + p) * R_DN + r0 + nn] = v;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = (atomicAdd(cnt + rt, 1) == NS_DN - 1);
  __syncthreads();
  if (s_last) {
    __threadfence();
    for (int i = tid; i < P * 16; i += 256) {
      const int nn = i & 15, p = i >> 4;
      const int r = r0 + nn;
      float v = __builtin_nontemporal_load(part + (size_t)p * R_DN + r);
#pragma unroll
      for (int k = 1; k < NS_DN; k++)
        v += __builtin_nontemporal_load(part + ((size_t)k * P + p) * R_DN + r);
      const float xx = v * 0.25f;
      tout[(size_t)p * R_DN + r] = xx / (1.f + expf(-xx));
    }
    if (tid == 0) atomicExch(cnt + rt, 0);
  }
}

template <int PB, bool DO_SCAT, int DD = 2560>
__global__ __launch_bounds__(256, 2) void k_vhc_q8g64_2k_up(
    const float* __restrict__ pfull, const float* __restrict__ pin,
    uint16_t* __restrict__ R_res, const float* __restrict__ y_in,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ tout, const uint16_t* __restrict__ rhat,
    float* __restrict__ xo, uint16_t* __restrict__ xo16, int P) {
  constexpr int R_DN = DD / 8, G_UP = R_DN / 64, ST_UP = R_DN + G_UP * 4;
  constexpr int XLST_UP = G_UP * 8 + 1;
  constexpr int REDN = 8 * 16 * 16;
  constexpr int UN = PB * XLST_UP * 4 + REDN;
  __shared__ float sxs[PB * G_UP];
  __shared__ float s_inj[PB][4];
  __shared__ __attribute__((aligned(16))) float lds_u[UN];

  const int bid = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int n = lane & 15, h = lane >> 4;
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  const int rw = w >> 1, kw = w & 1;
  uint4* xl_up = (uint4*)lds_u;
  float(*red_up)[16][16] = (float(*)[16][16])(lds_u + PB * XLST_UP * 4);

  for (int i = tid; i < P * G_UP * 8; i += 256) {
    const int sub = i & 7, pg = i >> 3, p = pg / G_UP, gl = pg - p * G_UP;
    float xv[8];
    hv2::ldx8(tout + (size_t)p * R_DN + gl * 64 + sub * 8, xv);
    uint32_t hv[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
      hv[j] = *(const uint32_t*)&v2;
    }
    xl_up[(size_t)p * XLST_UP + gl * 8 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
    float tsum = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
    tsum += __shfl_xor(tsum, 1, 8);
    tsum += __shfl_xor(tsum, 2, 8);
    tsum += __shfl_xor(tsum, 4, 8);
    if (sub == 0) sxs[p * G_UP + gl] = tsum;
  }
  if constexpr (DO_SCAT) {
    if (tid < P * 4) {
      const int p = tid >> 2, b = tid & 3;
      const float x = pin ? inj_psum(pin + (size_t)p * 16 + b) : pfull[(size_t)p * 4 + b];
      s_inj[p][b] = 2.f / (1.f + expf(-x * 0.25f));
    }
  }
  __syncthreads();

  for (int st_i = 0; st_i < 2; st_i++) {
    const int tile_x = bid * 2 + st_i;
    const int r0 = rw * DD + tile_x * 16;
    const uint8_t* row = w_up + (size_t)(r0 + n) * ST_UP;
    uint16_t rh4[4] = {0, 0, 0, 0};
    if (tid < P * 16) {
      const uint16_t* Rt = rhat + (size_t)(tid >> 4) * 4 * DD + tile_x * 16 + (tid & 15);
#pragma unroll
      for (int b = 0; b < 4; b++) rh4[b] = Rt[b * DD];
    }
    int g = kw;
    uint32_t cw[8], nw[8];
    uint32_t csb = 0, nsb = 0;
    load_q8g64_half(row, R_DN, g, h, cw, csb);
    htw_v8f acc[1];
#pragma unroll
    for (int e = 0; e < 8; e++) acc[0][e] = 0.f;
    for (; g < G_UP; g += 2) {
      if (g + 2 < G_UP) load_q8g64_half(row, R_DN, g + 2, h, nw, nsb);
      uint32_t wcur[8];
#pragma unroll
      for (int i = 0; i < 8; i++) wcur[i] = cw[i];
      const uint32_t sb = csb;
#pragma unroll
      for (int i = 0; i < 8; i++) cw[i] = nw[i];
      csb = nsb;
      vhc_grp_q8g64<1>(wcur, sb, g, P, qrowA, h, sxs, G_UP, 0, acc, xl_up, XLST_UP);
    }
#pragma unroll
    for (int e = 0; e < 8; e++) red_up[w][h * 8 + e][n] = acc[0][e];
    __syncthreads();
    for (int i = tid; i < 4 * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      red_up[rwi * 2][p][nn] = red_up[rwi * 2][p][nn] + red_up[rwi * 2 + 1][p][nn];
    }
    __syncthreads();
    if (tid < P * 16) {
      const int nn = tid & 15, p = tid >> 4;
      const int c = tile_x * 16 + nn;
      float a = 0.f;
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const float gate = 1.f / (1.f + expf(-red_up[b * 2][p][nn]));
        a += gate * bf2f(rh4[b]);
      }
      const float value = a * 0.25f;
      xo[(size_t)p * DD + c] = value;
      xo16[(size_t)p * DD + c] = f2bf(value);
      if constexpr (DO_SCAT) {
        const float yv = y_in[(size_t)p * DD + c];
#pragma unroll
        for (int b = 0; b < 4; b++) {
          uint16_t* Rp = R_res + ((size_t)p * 4 + b) * DD + c;
          *Rp = f2bf(bf2f(*Rp) + s_inj[p][b] * yv);
        }
      }
    }
    if (st_i == 0) __syncthreads();
  }
}

// Single-pass multi-row (P = 15..48, NPT = 2 or 3) q8g64 verify HC kernels (d=2048):
// reads w_dn and w_up once per site instead of looping ceil(P/14) times.
// k_vhc_q8g64_2k_dn_mp stages 8 groups (512 cols) of rhat per K-chunk in LDS so
// PB=32/48 fits comfortably in 64 KiB LDS (34.3 / 51.5 KiB); k_vhc_q8g64_2k_up_mp
// uses 128 blocks (1 tile/block) so red_up aliases xl_up (17.4 / 26.1 KiB LDS).
// Bit-identical to k_vhc_q8g64_2k_{dn,up}<PB, false, 2048>.
template <int NPT, int DD = 2048>
__global__ __launch_bounds__(256, 1) void k_vhc_q8g64_2k_dn_mp(
    const uint8_t* __restrict__ w_dn, const uint16_t* __restrict__ rhat,
    float* __restrict__ part, float* __restrict__ tout, int* __restrict__ cnt, int P) {
  constexpr int PB = NPT * 16;
  constexpr int R_DN = DD / 8, C_DN = DD * 4, ST_DN = C_DN + (C_DN / 64) * 4;
  constexpr int GPS_DN = DD / 64, NS_DN = 4, CG = 8;
  constexpr int XLST_DN = CG * 8 + 1;
  constexpr int DN_NEED = PB * XLST_DN * 4;
  constexpr int REDN = 8 * PB * 16;
  constexpr int UN = DN_NEED > REDN ? DN_NEED : REDN;
  __shared__ float sxs[PB * CG];
  __shared__ __attribute__((aligned(16))) float lds_u[UN];
  __shared__ int s_last;

  const int rt = blockIdx.x, s = blockIdx.y;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int n = lane & 15, h = lane >> 4;
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  const int g0 = s * GPS_DN, r0 = rt * 16;
  const uint8_t* row = w_dn + (size_t)(r0 + n) * ST_DN;
  uint4* xl_dn = (uint4*)lds_u;
  float(*red_dn)[PB][16] = (float(*)[PB][16])lds_u;

  uint32_t cw[8], nw[8];
  uint32_t csb = 0, nsb = 0;
  load_q8g64_half(row, C_DN, g0 + w, h, cw, csb);

  htw_v8f acc[NPT];
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) acc[pt][e] = 0.f;

  for (int gb = 0; gb < GPS_DN; gb += CG) {
    if (gb > 0) __syncthreads();
    for (int i = tid; i < P * CG * 8; i += 256) {
      const int sub = i & 7, pg = i >> 3, p = pg / CG, gl = pg - p * CG;
      float xv[8];
      hv2::ldx8(rhat + (size_t)p * C_DN + (size_t)(g0 + gb + gl) * 64 + sub * 8, xv);
      uint32_t hv[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
        hv[j] = *(const uint32_t*)&v2;
      }
      xl_dn[(size_t)p * XLST_DN + gl * 8 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
      float tsum = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
      tsum += __shfl_xor(tsum, 1, 8);
      tsum += __shfl_xor(tsum, 2, 8);
      tsum += __shfl_xor(tsum, 4, 8);
      if (sub == 0) sxs[p * CG + gl] = tsum;
    }
    __syncthreads();
    if (gb + CG < GPS_DN) load_q8g64_half(row, C_DN, g0 + gb + CG + w, h, nw, nsb);
    uint32_t wcur[8];
#pragma unroll
    for (int i = 0; i < 8; i++) wcur[i] = cw[i];
    const uint32_t sb = csb;
#pragma unroll
    for (int i = 0; i < 8; i++) cw[i] = nw[i];
    csb = nsb;
    vhc_grp_q8g64<NPT>(wcur, sb, g0 + gb + w, P, qrowA, h, sxs, CG, g0 + gb, acc, xl_dn, XLST_DN);
  }
  __syncthreads();
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) red_dn[w][pt * 16 + h * 8 + e][n] = acc[pt][e];
  __syncthreads();
  for (int i = tid; i < P * 16; i += 256) {
    const int nn = i & 15, p = i >> 4;
    float v = red_dn[0][p][nn];
#pragma unroll
    for (int k = 1; k < 8; k++) v += red_dn[k][p][nn];
    part[((size_t)s * P + p) * R_DN + r0 + nn] = v;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = (atomicAdd(cnt + rt, 1) == NS_DN - 1);
  __syncthreads();
  if (s_last) {
    __threadfence();
    for (int i = tid; i < P * 16; i += 256) {
      const int nn = i & 15, p = i >> 4;
      const int r = r0 + nn;
      float v = __builtin_nontemporal_load(part + (size_t)p * R_DN + r);
#pragma unroll
      for (int k = 1; k < NS_DN; k++)
        v += __builtin_nontemporal_load(part + ((size_t)k * P + p) * R_DN + r);
      const float xx = v * 0.25f;
      tout[(size_t)p * R_DN + r] = xx / (1.f + expf(-xx));
    }
    if (tid == 0) atomicExch(cnt + rt, 0);
  }
}

template <int NPT, int DD = 2048>
__global__ __launch_bounds__(256, 2) void k_vhc_q8g64_2k_up_mp(
    const uint8_t* __restrict__ w_up, const float* __restrict__ tout,
    const uint16_t* __restrict__ rhat, float* __restrict__ xo,
    uint16_t* __restrict__ xo16, int P) {
  constexpr int PB = NPT * 16;
  constexpr int R_DN = DD / 8, G_UP = R_DN / 64, ST_UP = R_DN + G_UP * 4;
  constexpr int XLST_UP = G_UP * 8 + 1;
  constexpr int UP_NEED = PB * XLST_UP * 4;
  constexpr int REDN = 8 * PB * 16;
  constexpr int UN = UP_NEED > REDN ? UP_NEED : REDN;
  __shared__ float sxs[PB * G_UP];
  __shared__ __attribute__((aligned(16))) float lds_u[UN];

  const int tile_x = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int n = lane & 15, h = lane >> 4;
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  const int rw = w >> 1, kw = w & 1;
  const int r0 = rw * DD + tile_x * 16;
  const uint8_t* row = w_up + (size_t)(r0 + n) * ST_UP;
  uint4* xl_up = (uint4*)lds_u;
  float(*red_up)[PB][16] = (float(*)[PB][16])lds_u;

  uint32_t cw[8], nw[8];
  uint32_t csb = 0, nsb = 0;
  load_q8g64_half(row, R_DN, kw, h, cw, csb);

  for (int i = tid; i < P * G_UP * 8; i += 256) {
    const int sub = i & 7, pg = i >> 3, p = pg / G_UP, gl = pg - p * G_UP;
    float xv[8];
    hv2::ldx8(tout + (size_t)p * R_DN + gl * 64 + sub * 8, xv);
    uint32_t hv[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
      hv[j] = *(const uint32_t*)&v2;
    }
    xl_up[(size_t)p * XLST_UP + gl * 8 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
    float tsum = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
    tsum += __shfl_xor(tsum, 1, 8);
    tsum += __shfl_xor(tsum, 2, 8);
    tsum += __shfl_xor(tsum, 4, 8);
    if (sub == 0) sxs[p * G_UP + gl] = tsum;
  }
  __syncthreads();

  htw_v8f acc[NPT];
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) acc[pt][e] = 0.f;

  for (int g = kw; g < G_UP; g += 2) {
    if (g + 2 < G_UP) load_q8g64_half(row, R_DN, g + 2, h, nw, nsb);
    uint32_t wcur[8];
#pragma unroll
    for (int i = 0; i < 8; i++) wcur[i] = cw[i];
    const uint32_t sb = csb;
#pragma unroll
    for (int i = 0; i < 8; i++) cw[i] = nw[i];
    csb = nsb;
    vhc_grp_q8g64<NPT>(wcur, sb, g, P, qrowA, h, sxs, G_UP, 0, acc, xl_up, XLST_UP);
  }
  __syncthreads();
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) red_up[w][pt * 16 + h * 8 + e][n] = acc[pt][e];
  __syncthreads();
  for (int i = tid; i < P * 16; i += 256) {
    const int nn = i & 15, p = i >> 4;
    const int c = tile_x * 16 + nn;
    const uint16_t* Rt = rhat + (size_t)p * 4 * DD + c;
    float a = 0.f;
#pragma unroll
    for (int b = 0; b < 4; b++) {
      const float gsum = red_up[b * 2][p][nn] + red_up[b * 2 + 1][p][nn];
      const float gate = 1.f / (1.f + expf(-gsum));
      a += gate * bf2f(Rt[b * DD]);
    }
    const float value = a * 0.25f;
    xo[(size_t)p * DD + c] = value;
    xo16[(size_t)p * DD + c] = f2bf(value);
  }
}


// ---- Deadlock-free 2-Kernel WMMA q8g32 verify HC fusion (d=2560, P<=8) ----
// Native GGUF Q8_0 (q8g32) counterpart of k_vhc_q6_2k_{dn,up}:
//   Kernel A (k_vhc_q8_2k_dn): grid(20, 4) = 80 blocks (40 CU x 2).
//     Each split-K slice s=0..3 maps 1-to-1 to branch b=s (80 groups of 32 = 2560 cols).
//     Zero bias -> no sxs reduction needed; 4-way software prefetch (U=4).
//   Kernel B (k_vhc_q8_2k_up): grid(80) x 256 (2 x 16-col tiles = 32 cols/block).
//     Balanced 5 groups/wave (KW=2, C=320 -> 10 groups) + in-place R_res update.
template <int PB, bool DO_SCAT, int U = 4>
__global__ __launch_bounds__(256, 2) void k_vhc_q8_2k_dn(
    const float* __restrict__ pfull, const float* __restrict__ pin,
    const uint16_t* __restrict__ R_res, const float* __restrict__ y_in,
    const float* __restrict__ hw, const uint16_t* __restrict__ winj,
    float* __restrict__ pout, float eps,
    const uint8_t* __restrict__ w_dn,
    uint16_t* __restrict__ rhat, float* __restrict__ part,
    float* __restrict__ tout, int* __restrict__ cnt, int P) {
  constexpr int R_DN = 320, C_DN = 10240, DD = 2560, GPS_DN = 80, NS_DN = 4;
  constexpr int NG_DN = C_DN >> 5;          // 320 groups of 32
  constexpr int XLST_DN = GPS_DN * 4 + 1;   // 321 uint4 = 2568 halfs per token
  constexpr int REDN = 8 * 16 * 16;         // 2048 floats
  constexpr int DN_NEED = PB * XLST_DN * 4;
  constexpr int UN = DN_NEED > REDN ? DN_NEED : REDN;
  __shared__ __attribute__((aligned(16))) float lds_u[UN];
  __shared__ float s_red[32];
  __shared__ float s_inj[PB];
  __shared__ int s_last;

  const int rt = blockIdx.x;  // 0..19
  const int s = blockIdx.y;   // 0..3 == branch b
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int n = lane & 15, h = lane >> 4;
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);

  const int g0 = s * GPS_DN;
  const int r0 = rt * 16;
  const int8_t* row = (const int8_t*)w_dn + (size_t)(r0 + n) * C_DN + 16 * h;
  const __half* srow = (const __half*)(w_dn + (size_t)R_DN * C_DN) + (size_t)(r0 + n) * NG_DN;
  uint4* xl_dn = (uint4*)lds_u;
  float(*red_dn)[16][16] = (float(*)[16][16])lds_u;

  if constexpr (DO_SCAT) {
    if (tid < P) {
      const float x = pin ? inj_psum(pin + (size_t)tid * 16 + s) : pfull[(size_t)tid * 4 + s];
      s_inj[tid] = 2.f / (1.f + expf(-x * 0.25f));
    }
    __syncthreads();
    const float* wg = hw + (size_t)s * DD;
    __half* xl_h = (__half*)xl_dn;
    for (int t = 0; t < P; t++) {
      const float inject = s_inj[t];
      const uint16_t* Rg = R_res + ((size_t)t * 4 + s) * DD;
      const float* yg = y_in + (size_t)t * DD;
      float vals[10];
      float ss = 0.f;
#pragma unroll
      for (int j = 0; j < 10; j++) {
        const int c = tid + j * 256;
        const uint16_t r16 = f2bf(bf2f(Rg[c]) + inject * yg[c]);
        const float rf = bf2f(r16);
        vals[j] = rf;
        ss += rf * rf;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) ss += __shfl_xor(ss, o, 32);
      if (lane == 0) s_red[w] = ss;
      __syncthreads();
      if (tid == 0) {
        float tot = s_red[0];
#pragma unroll
        for (int wv = 1; wv < 8; wv++) tot += s_red[wv];
        s_red[0] = rsqrtf(tot / DD + eps);
      }
      __syncthreads();
      const float inv = s_red[0];
      __half* xlt = xl_h + (size_t)t * XLST_DN * 8;
      if (rt == t) {
        uint16_t* og = rhat + ((size_t)t * 4 + s) * DD;
        float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int j = 0; j < 10; j++) {
          const int c = tid + j * 256;
          const uint16_t o16 = f2bf(vals[j] * inv * (1.f + wg[c]));
          og[c] = o16;
          const float of = bf2f(o16);
          xlt[c] = __float2half_rn(of);
#pragma unroll
          for (int k = 0; k < 4; k++)
            a[k] += of * bf2f(winj[(size_t)k * C_DN + (size_t)s * DD + c]);
        }
#pragma unroll
        for (int k = 0; k < 4; k++)
#pragma unroll
          for (int o = 16; o; o >>= 1) a[k] += __shfl_xor(a[k], o, 32);
        if (lane == 0) {
#pragma unroll
          for (int k = 0; k < 4; k++) s_red[w * 4 + k] = a[k];
        }
        __syncthreads();
        if (tid < 4) {
          float sum = s_red[tid];
#pragma unroll
          for (int wv = 1; wv < 8; wv++) sum += s_red[wv * 4 + tid];
          pout[((size_t)t * 4 + s) * 4 + tid] = sum;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 10; j++) {
          const int c = tid + j * 256;
          const uint16_t o16 = f2bf(vals[j] * inv * (1.f + wg[c]));
          xlt[c] = __float2half_rn(bf2f(o16));
        }
      }
      __syncthreads();
    }
  } else {
    for (int i = tid; i < P * GPS_DN * 4; i += 256) {
      const int sub = i & 3, pg = i >> 2, p = pg / GPS_DN, gl = pg - p * GPS_DN;
      float xv[8];
      hv2::ldx8(rhat + (size_t)p * C_DN + (size_t)(g0 + gl) * 32 + sub * 8, xv);
      uint32_t hv[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
        hv[j] = *(const uint32_t*)&v2;
      }
      xl_dn[(size_t)p * XLST_DN + gl * 4 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
    }
    __syncthreads();
  }

  htw_v8f acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int gs = g0 + w;  // KW = 8
  constexpr int ni = GPS_DN / 8;  // 10 groups/wave
  uint4 cw[U], nw[U];
  __half cs[U], nsc[U];
  const auto load = [&](int i0, uint4* wv, __half* sv) {
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int i = i0 + u;
      if (i < ni) {
        const int g = gs + 8 * i;
        wv[u] = *(const uint4*)(row + (size_t)g * 32);
        sv[u] = srow[g];
      }
    }
  };
  load(0, cw, cs);
  for (int i0 = 0; i0 < ni; i0 += U) {
    if (i0 + U < ni) load(i0 + U, nw, nsc);
#pragma unroll
    for (int u = 0; u < U; u++) {
      if (i0 + u >= ni) break;
      const int g = gs + 8 * (i0 + u);
      const uint32_t ww[4] = {cw[u].x, cw[u].y, cw[u].z, cw[u].w};
      const float scale = __half2float(cs[u]);
      uint32_t own[8], oth[8];
#pragma unroll
      for (int i = 0; i < 4; i++) q8w::dec4(ww[i], own[2 * i], own[2 * i + 1]);
#pragma unroll
      for (int j = 0; j < 8; j++)
        oth[j] = (uint32_t)__builtin_amdgcn_permlanex16((int)own[j], (int)own[j], 0x76543210,
                                                        (int)0xfedcba98, false, false);
      htw_v8f d = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        uint32_t bw[8];
#pragma unroll
        for (int j = 0; j < 8; j++) bw[j] = (h == ks) ? own[j] : oth[j];
        htw_v16h bf;
        memcpy(&bf, bw, 32);
        uint32_t aw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (qrowA < P) {
          const uint4* qx = xl_dn + (size_t)qrowA * XLST_DN + (g - g0) * 4 + ks * 2;
          const uint4 a0 = qx[0], a1 = qx[1];
          aw[0] = a0.x; aw[1] = a0.y; aw[2] = a0.z; aw[3] = a0.w;
          aw[4] = a1.x; aw[5] = a1.y; aw[6] = a1.z; aw[7] = a1.w;
        }
        htw_v16h af;
        memcpy(&af, aw, 32);
        d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, d);
      }
#pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = fmaf(scale, d[e], acc[e]);
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      cw[u] = nw[u];
      cs[u] = nsc[u];
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; e++) red_dn[w][h * 8 + e][n] = acc[e];
  __syncthreads();
  for (int i = tid; i < P * 16; i += 256) {
    const int nn = i & 15, p = i >> 4;
    float v = red_dn[0][p][nn];
#pragma unroll
    for (int k = 1; k < 8; k++) v += red_dn[k][p][nn];
    part[((size_t)s * P + p) * R_DN + r0 + nn] = v;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = (atomicAdd(cnt + rt, 1) == NS_DN - 1);
  __syncthreads();
  if (s_last) {
    __threadfence();
    for (int i = tid; i < P * 16; i += 256) {
      const int nn = i & 15, p = i >> 4;
      const int r = r0 + nn;
      float v = __builtin_nontemporal_load(part + (size_t)p * R_DN + r);
#pragma unroll
      for (int k = 1; k < NS_DN; k++)
        v += __builtin_nontemporal_load(part + ((size_t)k * P + p) * R_DN + r);
      const float xx = v * 0.25f;
      tout[(size_t)p * R_DN + r] = xx / (1.f + expf(-xx));
    }
    if (tid == 0) atomicExch(cnt + rt, 0);
  }
}

template <int PB, bool DO_SCAT>
__global__ __launch_bounds__(256, 2) void k_vhc_q8_2k_up(
    const float* __restrict__ pfull, const float* __restrict__ pin,
    uint16_t* __restrict__ R_res, const float* __restrict__ y_in,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ tout, const uint16_t* __restrict__ rhat,
    float* __restrict__ xo, uint16_t* __restrict__ xo16, int P) {
  constexpr int R_UP = 10240, C_UP = 320, DD = 2560, NG_UP = 10;
  constexpr int XLST_UP = NG_UP * 4 + 1;    // 41 uint4 per token
  constexpr int REDN = 8 * 16 * 16;         // 2048 floats
  constexpr int UN = PB * XLST_UP * 4 + REDN;
  __shared__ float s_inj[PB][4];
  __shared__ __attribute__((aligned(16))) float lds_u[UN];

  const int bid = blockIdx.x;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int n = lane & 15, h = lane >> 4;
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  const int rw = w >> 1, kw = w & 1;  // RW=4, KW=2
  uint4* xl_up = (uint4*)lds_u;
  float(*red_up)[16][16] = (float(*)[16][16])(lds_u + PB * XLST_UP * 4);

  for (int i = tid; i < P * NG_UP * 4; i += 256) {
    const int sub = i & 3, pg = i >> 2, p = pg / NG_UP, gl = pg - p * NG_UP;
    float xv[8];
    hv2::ldx8(tout + (size_t)p * C_UP + gl * 32 + sub * 8, xv);
    uint32_t hv[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
      hv[j] = *(const uint32_t*)&v2;
    }
    xl_up[(size_t)p * XLST_UP + gl * 4 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
  }
  if constexpr (DO_SCAT) {
    if (tid < P * 4) {
      const int p = tid >> 2, b = tid & 3;
      const float x = pin ? inj_psum(pin + (size_t)p * 16 + b) : pfull[(size_t)p * 4 + b];
      s_inj[p][b] = 2.f / (1.f + expf(-x * 0.25f));
    }
  }
  __syncthreads();

  for (int st_i = 0; st_i < 2; st_i++) {
    const int tile_x = bid * 2 + st_i;
    const int r0 = rw * DD + tile_x * 16;
    const int8_t* row = (const int8_t*)w_up + (size_t)(r0 + n) * C_UP + 16 * h;
    const __half* srow = (const __half*)(w_up + (size_t)R_UP * C_UP) + (size_t)(r0 + n) * NG_UP;
    uint16_t rh4[4] = {0, 0, 0, 0};
    if (tid < P * 16) {
      const uint16_t* Rt = rhat + (size_t)(tid >> 4) * 4 * DD + tile_x * 16 + (tid & 15);
#pragma unroll
      for (int b = 0; b < 4; b++) rh4[b] = Rt[b * DD];
    }
    htw_v8f acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint4 cw[5];
    __half cs[5];
#pragma unroll
    for (int i = 0; i < 5; i++) {
      const int g = kw + 2 * i;
      cw[i] = *(const uint4*)(row + (size_t)g * 32);
      cs[i] = srow[g];
    }
#pragma unroll
    for (int i = 0; i < 5; i++) {
      const int g = kw + 2 * i;
      const uint32_t ww[4] = {cw[i].x, cw[i].y, cw[i].z, cw[i].w};
      const float scale = __half2float(cs[i]);
      uint32_t own[8], oth[8];
#pragma unroll
      for (int j = 0; j < 4; j++) q8w::dec4(ww[j], own[2 * j], own[2 * j + 1]);
#pragma unroll
      for (int j = 0; j < 8; j++)
        oth[j] = (uint32_t)__builtin_amdgcn_permlanex16((int)own[j], (int)own[j], 0x76543210,
                                                        (int)0xfedcba98, false, false);
      htw_v8f d = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        uint32_t bw[8];
#pragma unroll
        for (int j = 0; j < 8; j++) bw[j] = (h == ks) ? own[j] : oth[j];
        htw_v16h bf;
        memcpy(&bf, bw, 32);
        uint32_t aw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (qrowA < P) {
          const uint4* qx = xl_up + (size_t)qrowA * XLST_UP + g * 4 + ks * 2;
          const uint4 a0 = qx[0], a1 = qx[1];
          aw[0] = a0.x; aw[1] = a0.y; aw[2] = a0.z; aw[3] = a0.w;
          aw[4] = a1.x; aw[5] = a1.y; aw[6] = a1.z; aw[7] = a1.w;
        }
        htw_v16h af;
        memcpy(&af, aw, 32);
        d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, d);
      }
#pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = fmaf(scale, d[e], acc[e]);
    }
#pragma unroll
    for (int e = 0; e < 8; e++) red_up[w][h * 8 + e][n] = acc[e];
    __syncthreads();
    for (int i = tid; i < 4 * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      red_up[rwi * 2][p][nn] = red_up[rwi * 2][p][nn] + red_up[rwi * 2 + 1][p][nn];
    }
    __syncthreads();
    if (tid < P * 16) {
      const int nn = tid & 15, p = tid >> 4;
      const int c = tile_x * 16 + nn;
      float a = 0.f;
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const float gate = 1.f / (1.f + expf(-red_up[b * 2][p][nn]));
        a += gate * bf2f(rh4[b]);
      }
      const float value = a * 0.25f;
      xo[(size_t)p * DD + c] = value;
      xo16[(size_t)p * DD + c] = f2bf(value);
      if constexpr (DO_SCAT) {
        const float yv = y_in[(size_t)p * DD + c];
#pragma unroll
        for (int b = 0; b < 4; b++) {
          uint16_t* Rp = R_res + ((size_t)p * 4 + b) * DD + c;
          *Rp = f2bf(bf2f(*Rp) + s_inj[p][b] * yv);
        }
      }
    }
    if (st_i == 0) __syncthreads();
  }
}

// Q4G64 variant of k_vhc_wmma (QWENOX_HC_Q4=1 on P>=2 verify): drops the
// high 2-bit stream (hp) and bit-unpack ALU completely (-33% weight bytes,
// ~50% less dequant ALU per group). Layout: [0..C/2) nibbles, [C/2..) fp16 (sc,bi).
template <int NPT, typename TX, bool XL>
__device__ __forceinline__ void vhc_q4_grp(const uint4 l0, const uint4 l1, const uint32_t sb,
                                           const int g, const TX* __restrict__ x, uint64_t xs,
                                           int P, int qrowA, int h, const float* sxs, int nsl,
                                           int g0, htw_v8f* acc, const uint4* xl, int xlst) {
  const __half2 k1024 = __half2half2(__float2half(1024.f));
  const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
  const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
  const uint32_t lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
  htw_v8f d[NPT];
#pragma unroll
  for (int i = 0; i < NPT; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) d[i][e] = 0.f;
#pragma unroll
  for (int ks = 0; ks < 4; ks++) {
    const uint32_t lo = h ? lw[2 * ks + 1] : lw[2 * ks];
    uint32_t own[4], oth[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const uint32_t c0 = (lo >> (8 * j)) & 15u;
      const uint32_t c1 = (lo >> (8 * j + 4)) & 15u;
      const uint32_t u = (0x6400u | c0) | ((0x6400u | c1) << 16);
      const __half2 v = __hsub2(*(const __half2*)&u, k1024);
      own[j] = *(const uint32_t*)&v;
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
      oth[j] = (uint32_t)__builtin_amdgcn_permlanex16((int)own[j], (int)own[j], 0x76543210,
                                                      (int)0xfedcba98, false, false);
    uint32_t bw[8];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      bw[j] = h ? oth[j] : own[j];
      bw[4 + j] = h ? own[j] : oth[j];
    }
    htw_v16h bf;
    memcpy(&bf, bw, 32);
#pragma unroll
    for (int pt = 0; pt < NPT; pt++) {
      const int p = pt * 16 + qrowA;
      uint32_t aw[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      if (XL) {
        if (p < P) {
          const uint4* q = xl + (size_t)p * xlst + (g - g0) * 8 + ks * 2;
          const uint4 a0 = q[0], a1 = q[1];
          aw[0] = a0.x; aw[1] = a0.y; aw[2] = a0.z; aw[3] = a0.w;
          aw[4] = a1.x; aw[5] = a1.y; aw[6] = a1.z; aw[7] = a1.w;
        }
      } else if (p < P) {
        const TX* xp = x + (size_t)p * xs + (size_t)g * 64 + ks * 16;
        float xv[16];
        hv2::ldx8(xp, xv);
        hv2::ldx8(xp + 8, xv + 8);
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const __half2 hv = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
          aw[j] = *(const uint32_t*)&hv;
        }
      }
      htw_v16h af;
      memcpy(&af, aw, 32);
      d[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, d[pt]);
    }
  }
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int p = pt * 16 + h * 8 + e;
      const float sxv = p < P ? sxs[p * nsl + (g - g0)] : 0.f;
      acc[pt][e] = fmaf(bi, sxv, fmaf(sc, d[pt][e], acc[pt][e]));
    }
}

template <int NPT, int RW, int KW, typename TX, int MODE, int XP>
__global__ __launch_bounds__(256) void k_vhc_q4_wmma(const uint8_t* __restrict__ wq,
                                                     const TX* __restrict__ x, uint64_t xs,
                                                     float* __restrict__ out, int R, int C, int st,
                                                     int gps, int P, float* __restrict__ tout,
                                                     int* __restrict__ cnt,
                                                     const uint16_t* __restrict__ rhat, int dd,
                                                     float* __restrict__ xo,
                                                     uint16_t* __restrict__ xo16) {
  static_assert(RW * KW == 8, "8 waves");
  constexpr int XLMAXG = MODE == 2 ? 5 : 54;
  constexpr int XLST = XLMAXG * 8 + 1;
  constexpr int XLN = XP > 0 ? XP * XLST : 1;
  constexpr int REDN = 8 * 16 * NPT * 16;
  constexpr int UN = XP > 0 ? (XLN * 4 > REDN ? XLN * 4 : REDN) : REDN;
  __shared__ float sxs[XP > 0 ? XP * XLMAXG : (MODE == 2 ? 16 * NPT * 8 : 48 * 64)];
  __shared__ __attribute__((aligned(16))) float lds_u[UN];
  float(*red)[16 * NPT][16] = (float(*)[16 * NPT][16])lds_u;
  uint4* xl = (uint4*)lds_u;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int rw = w / KW, kw = w % KW;
  const int s = blockIdx.y;
  const int ng = C >> 6;
  const int g0 = s * gps, g1 = min(ng, g0 + gps), nsl = g1 - g0;
  const int n = lane & 15, h = lane >> 4;
  const int r0 = MODE == 2 ? rw * dd + blockIdx.x * 16 : (blockIdx.x * RW + rw) * 16;
  const uint8_t* row = wq + (size_t)(r0 + n) * st;
  uint4 cl0, cl1, nl0, nl1;
  uint32_t csb = 0, nsb = 0;
  int g = g0 + kw;
  if (g < g1) {
    cl0 = *(const uint4*)(row + g * 32);
    cl1 = *(const uint4*)(row + g * 32 + 16);
    csb = *(const uint32_t*)(row + C / 2 + g * 4);
  }
  uint16_t rh4[4] = {0, 0, 0, 0};
  if constexpr (MODE == 2 && XP > 0) {
    if (tid < P * 16) {
      const uint16_t* Rt = rhat + (size_t)(tid >> 4) * 4 * dd + blockIdx.x * 16 + (tid & 15);
#pragma unroll
      for (int b = 0; b < 4; b++) rh4[b] = Rt[b * dd];
    }
  }
  for (int i = tid; i < P * nsl * 8; i += 256) {
    const int sub = i & 7, pg = i >> 3, p = pg / nsl, gl = pg - p * nsl;
    float xv[8];
    hv2::ldx8(x + (size_t)p * xs + (size_t)(g0 + gl) * 64 + sub * 8, xv);
    if constexpr (XP > 0) {
      uint32_t hv[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const __half2 v2 = __floats2half2_rn(xv[2 * j], xv[2 * j + 1]);
        hv[j] = *(const uint32_t*)&v2;
      }
      xl[(size_t)p * XLST + gl * 8 + sub] = make_uint4(hv[0], hv[1], hv[2], hv[3]);
    }
    float t = ((xv[0] + xv[1]) + (xv[2] + xv[3])) + ((xv[4] + xv[5]) + (xv[6] + xv[7]));
    t += __shfl_xor(t, 1, 8);
    t += __shfl_xor(t, 2, 8);
    t += __shfl_xor(t, 4, 8);
    if (sub == 0) sxs[p * nsl + gl] = t;
  }
  __syncthreads();
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  htw_v8f acc[NPT];
#pragma unroll
  for (int i = 0; i < NPT; i++)
#pragma unroll
    for (int e = 0; e < 8; e++) acc[i][e] = 0.f;
  for (; g < g1; g += KW) {
    if (g + KW < g1) {
      const int gn = g + KW;
      nl0 = *(const uint4*)(row + gn * 32);
      nl1 = *(const uint4*)(row + gn * 32 + 16);
      nsb = *(const uint32_t*)(row + C / 2 + gn * 4);
    }
    const uint4 l0 = cl0, l1 = cl1;
    const uint32_t sb = csb;
    cl0 = nl0;
    cl1 = nl1;
    csb = nsb;
    vhc_q4_grp<NPT, TX, (XP > 0)>(l0, l1, sb, g, x, xs, P, qrowA, h, sxs, nsl, g0, acc, xl, XLST);
  }
  if constexpr (XP > 0) __syncthreads();
#pragma unroll
  for (int pt = 0; pt < NPT; pt++)
#pragma unroll
    for (int e = 0; e < 8; e++) red[w][pt * 16 + h * 8 + e][n] = acc[pt][e];
  __syncthreads();
  if constexpr (MODE == 1) {
    for (int i = tid; i < RW * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      float v = red[rwi * KW][p][nn];
#pragma unroll
      for (int k = 1; k < KW; k++) v += red[rwi * KW + k][p][nn];
      const int r = (blockIdx.x * RW + rwi) * 16 + nn;
      out[((size_t)s * P + p) * R + r] = v;
    }
    __shared__ int s_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == (int)gridDim.y - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    const int ns = (int)gridDim.y;
    for (int i = tid; i < RW * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      const int r = (blockIdx.x * RW + rwi) * 16 + nn;
      float v = __builtin_nontemporal_load(out + (size_t)p * R + r);
      for (int k = 1; k < ns; k++)
        v += __builtin_nontemporal_load(out + ((size_t)k * P + p) * R + r);
      const float xx = v * 0.25f;
      tout[(size_t)p * R + r] = xx / (1.f + expf(-xx));
    }
    if (tid == 0) atomicExch(cnt + blockIdx.x, 0);
  } else {
    for (int i = tid; i < RW * P * 16; i += 256) {
      const int nn = i & 15, rest = i >> 4, p = rest % P, rwi = rest / P;
      float v = red[rwi * KW][p][nn];
#pragma unroll
      for (int k = 1; k < KW; k++) v += red[rwi * KW + k][p][nn];
      red[rwi * KW][p][nn] = v;
    }
    __syncthreads();
    for (int i = tid; i < P * 16; i += 256) {
      const int nn = i & 15, p = i >> 4;
      const int c = blockIdx.x * 16 + nn;
      const uint16_t* Rt = rhat + (size_t)p * 4 * dd;
      float a = 0.f;
#pragma unroll
      for (int b = 0; b < 4; b++) {
        float gate = 1.f / (1.f + expf(-red[b * KW][p][nn]));
        a += gate * bf2f(XP > 0 ? rh4[b] : Rt[b * dd + c]);
      }
      const float value = a / 4;
      xo[(size_t)p * dd + c] = value;
      xo16[(size_t)p * dd + c] = f2bf(value);
    }
  }
}

// Per-row INT8 router GEMM for verify P <= MP (QWENOX_ROUTER_Q8=1):
// rows / 4 blocks x 128 threads (one warp/row), reads Q8 weights once
// coalesced across K and reuses across all P tokens (xb in L2).
template <int MP>
__global__ __launch_bounds__(128) void k_router_q8_gemm_b(
    const int8_t* __restrict__ wq, const float* __restrict__ wsc,
    const float* __restrict__ xb, float* __restrict__ out, int cols, int P) {
  const int r = blockIdx.x * 4 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  const int8_t* row = wq + (size_t)r * cols;
  float acc[MP];
#pragma unroll
  for (int p = 0; p < MP; p++) acc[p] = 0.f;
  for (int k = lane * 16; k < cols; k += 512) {
    const int4 qv = *(const int4*)(row + k);
    const int32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
    float w[16];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      w[4 * i + 0] = (float)(int8_t)(qw[i] & 0xff);
      w[4 * i + 1] = (float)(int8_t)((qw[i] >> 8) & 0xff);
      w[4 * i + 2] = (float)(int8_t)((qw[i] >> 16) & 0xff);
      w[4 * i + 3] = (float)(int8_t)((qw[i] >> 24) & 0xff);
    }
#pragma unroll
    for (int p = 0; p < MP; p++) {
      if (p < P) {
        const float* xp = xb + (size_t)p * cols + k;
        const float4 x0 = *(const float4*)(xp + 0);
        const float4 x1 = *(const float4*)(xp + 4);
        const float4 x2 = *(const float4*)(xp + 8);
        const float4 x3 = *(const float4*)(xp + 12);
        acc[p] += (w[0] * x0.x + w[1] * x0.y + w[2] * x0.z + w[3] * x0.w) +
                  (w[4] * x1.x + w[5] * x1.y + w[6] * x1.z + w[7] * x1.w) +
                  (w[8] * x2.x + w[9] * x2.y + w[10] * x2.z + w[11] * x2.w) +
                  (w[12] * x3.x + w[13] * x3.y + w[14] * x3.z + w[15] * x3.w);
      }
    }
  }
  const float sc = wsc[r];
#pragma unroll
  for (int p = 0; p < MP; p++) {
    if (p < P) {
      float v = acc[p];
      v += __shfl_xor(v, 16, 32);
      v += __shfl_xor(v, 8, 32);
      v += __shfl_xor(v, 4, 32);
      v += __shfl_xor(v, 2, 32);
      v += __shfl_xor(v, 1, 32);
      if (lane == 0) out[(size_t)p * (gridDim.x * 4) + r] = v * sc;
    }
  }
}

// Fast specialized k_hcf_upc_160 for d=2560, C=320 (ng=5): 320 blocks x 160 threads
// (5 waves/block, 6 blocks = 30 waves/WGP = 93.75% occupancy, 0% dead lanes vs 37.5%
// dead lanes in LPR=8), stages t[320] + ssx[5] in 2 KiB LDS, keeps low VGPR count
// via scalar 32b loads, and preserves the exact shuffle-tree & FMA order of k_hcf_upc.
__global__ __launch_bounds__(160, 6) void k_hcf_upc_160(const uint8_t* __restrict__ wq,
                                                        const float* __restrict__ t,
                                                        const float* __restrict__ rh,
                                                        float* __restrict__ xo, int st) {
  const int tid = threadIdx.x;
  __shared__ float st_sh[320];
  __shared__ float ssx[5];
  __shared__ float sterm[32][5];
  st_sh[tid] = t[tid];
  st_sh[tid + 160] = t[tid + 160];
  __syncthreads();
  if (tid < 5) {
    float sx = 0.f;
#pragma unroll
    for (int k = 0; k < 64; k++) sx += st_sh[tid * 64 + k];
    ssx[tid] = sx;
  }
  __syncthreads();
  {
    const int rr = tid / 5, g = tid - rr * 5;
    const int b = rr >> 3, j = rr & 7;
    const int r = b * 2560 + blockIdx.x * 8 + j;
    const uint8_t* row = wq + (size_t)r * st;
    const uint32_t sb = *(const uint32_t*)(row + 240 + g * 4);
    const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
    const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
    float dx = 0.f;
#pragma unroll 2
    for (int i8 = 0; i8 < 8; i8++) {
      const uint32_t lw = *(const uint32_t*)(row + g * 32 + i8 * 4);
      const uint32_t hw = (uint32_t)*(const uint16_t*)(row + 160 + g * 16 + i8 * 2);
      const float4 a = *(const float4*)(st_sh + g * 64 + i8 * 8);
      const float4 bv = *(const float4*)(st_sh + g * 64 + i8 * 8 + 4);
      const float xv[8] = {a.x, a.y, a.z, a.w, bv.x, bv.y, bv.z, bv.w};
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t lo = (lw >> (4 * e)) & 15u;
        const uint32_t hi = (hw >> (2 * e)) & 3u;
        dx = fmaf((float)(lo | (hi << 4)), xv[e], dx);
      }
    }
    sterm[rr][g] = fmaf(sc, dx, bi * ssx[g]);
  }
  __syncthreads();
  if (tid < 32) {
    float s0 = sterm[tid][0] + sterm[tid][4];
    float s2 = sterm[tid][2];
    float s1 = sterm[tid][1];
    float s3 = sterm[tid][3];
    float G = (s0 + s2) + (s1 + s3);
    float gv = 1.f / (1.f + expf(-G));
    const int b = tid >> 3, j = tid & 7;
    sterm[tid][0] = gv;
    sterm[tid][1] = rh[(size_t)b * 2560 + blockIdx.x * 8 + j];
  }
  __syncthreads();
  if (tid < 8) {
    float a = 0.f;
#pragma unroll
    for (int bb = 0; bb < 4; bb++) {
      a += sterm[bb * 8 + tid][0] * sterm[bb * 8 + tid][1];
    }
    xo[blockIdx.x * 8 + tid] = a / 4;
  }
}

// Coalesced high-wave HC mix-up + combine (QWENOX_HCF_UPC_COAL=1):
// 320 blocks x 256 threads (2560 waves, 32 rows/block, 8 lanes/row, 0% dead lanes).
// For each group g=0..4, 8 consecutive lanes load 32 contiguous bytes of lw
// and 16 contiguous bytes of hw (100% coalesced 32B/16B cacheline sectors!).
__global__ __launch_bounds__(256, 4) void k_hcf_upc_coal(const uint8_t* __restrict__ wq,
                                                         const float* __restrict__ t,
                                                         const float* __restrict__ rh,
                                                         float* __restrict__ xo, int st) {
  const int tid = threadIdx.x;
  __shared__ float st_sh[320];
  __shared__ float ssx[5];
  __shared__ float sG[32];
  st_sh[tid] = t[tid];
  if (tid < 64) st_sh[256 + tid] = t[256 + tid];
  __syncthreads();
  if (tid < 5) {
    float sx = 0.f;
#pragma unroll
    for (int k = 0; k < 64; k++) sx += st_sh[tid * 64 + k];
    ssx[tid] = sx;
  }
  __syncthreads();
  const int rr = tid >> 3, li = tid & 7;
  const int b = rr >> 3, j = rr & 7;
  const int r = b * 2560 + blockIdx.x * 8 + j;
  const uint8_t* row = wq + (size_t)r * st;
  float term[5];
#pragma unroll
  for (int g = 0; g < 5; g++) {
    const uint32_t lw = *(const uint32_t*)(row + g * 32 + li * 4);
    const uint32_t hw = (uint32_t)*(const uint16_t*)(row + 160 + g * 16 + li * 2);
    const float4 a = *(const float4*)(st_sh + g * 64 + li * 8);
    const float4 bv = *(const float4*)(st_sh + g * 64 + li * 8 + 4);
    const float xv[8] = {a.x, a.y, a.z, a.w, bv.x, bv.y, bv.z, bv.w};
    float dx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const uint32_t lo = (lw >> (4 * e)) & 15u;
      const uint32_t hi = (hw >> (2 * e)) & 3u;
      dx = fmaf((float)(lo | (hi << 4)), xv[e], dx);
    }
    dx += __shfl_xor(dx, 4, 32);
    dx += __shfl_xor(dx, 2, 32);
    dx += __shfl_xor(dx, 1, 32);
    if (li == 0) {
      const uint32_t sb = *(const uint32_t*)(row + 240 + g * 4);
      const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
      const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
      term[g] = fmaf(sc, dx, bi * ssx[g]);
    }
  }
  if (li == 0) {
    float s0 = term[0] + term[4];
    float G = (s0 + term[2]) + (term[1] + term[3]);
    sG[rr] = 1.f / (1.f + expf(-G));
  }
  __syncthreads();
  if (tid < 8) {
    const int i = blockIdx.x * 8 + tid;
    float a = 0.f;
#pragma unroll
    for (int bb = 0; bb < 4; bb++) a += sG[bb * 8 + tid] * rh[(size_t)bb * 2560 + i];
    xo[i] = a / 4;
  }
}

// ---- Direction 2B: HC Q4G64 requantization & decode kernels (QWENOX_HC_Q4=1) ----
// Compact Q4G64 row layout for C elements (ng = C/64):
//   [0 .. C/2): 4-bit nibbles (32 B/group, low nibble first)
//   [C/2 .. C/2 + ng*4): fp16 (sc, bi) per group (4 B/group)
// Saves ~30% DRAM traffic (~159 MB/tok across 97 down + 97 upc) and eliminates
// the high-2-bit pointer stream & bit-unpack ALU completely.
__global__ void k_q6g64_to_q4g64(const uint8_t* __restrict__ src, int st6,
                                 uint8_t* __restrict__ dst, int st4, int R, int C) {
  const int ng = C >> 6;
  const int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
  const int r = idx / ng, g = idx - r * ng;
  if (r >= R) return;
  const uint8_t* sr = src + (size_t)r * st6;
  uint8_t* dr = dst + (size_t)r * st4;
  const uint32_t sb = *(const uint32_t*)(sr + 3 * C / 4 + g * 4);
  const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
  const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
  int c6[64];
  int cmin = 63, cmax = 0;
  for (int i8 = 0; i8 < 8; i8++) {
    const uint32_t lw = *(const uint32_t*)(sr + g * 32 + i8 * 4);
    const uint32_t hw = (uint32_t)*(const uint16_t*)(sr + C / 2 + g * 16 + i8 * 2);
    for (int e = 0; e < 8; e++) {
      int v = (int)(((lw >> (4 * e)) & 15u) | (((hw >> (2 * e)) & 3u) << 4));
      c6[i8 * 8 + e] = v;
      if (v < cmin) cmin = v;
      if (v > cmax) cmax = v;
    }
  }
  const int span = cmax - cmin;
  const float sc4 = span > 0 ? sc * (float)span / 15.0f : 0.0f;
  const float bi4 = bi + sc * (float)cmin;
  const float inv = span > 0 ? 15.0f / (float)span : 0.0f;
  for (int i8 = 0; i8 < 8; i8++) {
    uint32_t outw = 0u;
    for (int e = 0; e < 8; e++) {
      int q = span > 0 ? (int)rintf((float)(c6[i8 * 8 + e] - cmin) * inv) : 0;
      q = max(0, min(15, q));
      outw |= ((uint32_t)q << (4 * e));
    }
    *(uint32_t*)(dr + g * 32 + i8 * 4) = outw;
  }
  const uint16_t hsc = __half_as_ushort(__float2half(sc4));
  const uint16_t hbi = __half_as_ushort(__float2half(bi4));
  *(uint32_t*)(dr + C / 2 + g * 4) = (uint32_t)hsc | ((uint32_t)hbi << 16);
}

__global__ void k_q8g32_to_q4g64(const int8_t* __restrict__ src_q,
                                 const __half* __restrict__ src_s,
                                 uint8_t* __restrict__ dst, int st4, int R, int C) {
  const int ng = C >> 6;
  const int idx = (int)blockIdx.x * blockDim.x + threadIdx.x;
  const int r = idx / ng, g = idx - r * ng;
  if (r >= R) return;
  const int8_t* qr = src_q + (size_t)r * (size_t)C + (size_t)g * 64u;
  const __half* sr = src_s + (size_t)r * (size_t)(C >> 5) + (size_t)g * 2u;
  uint8_t* dr = dst + (size_t)r * (size_t)st4;
  const float s0 = __half2float(sr[0]);
  const float s1 = __half2float(sr[1]);
  float vf[64];
  float vmin = 1e30f, vmax = -1e30f;
#pragma unroll
  for (int i = 0; i < 32; i++) {
    const float v = (float)qr[i] * s0;
    vf[i] = v;
    if (v < vmin) vmin = v;
    if (v > vmax) vmax = v;
  }
#pragma unroll
  for (int i = 0; i < 32; i++) {
    const float v = (float)qr[32 + i] * s1;
    vf[32 + i] = v;
    if (v < vmin) vmin = v;
    if (v > vmax) vmax = v;
  }
  const float span = vmax - vmin;
  const float sc4 = span > 0.f ? span / 15.0f : 0.0f;
  const float bi4 = vmin;
  const float inv = span > 0.f ? 15.0f / span : 0.0f;
  for (int i8 = 0; i8 < 8; i8++) {
    uint32_t outw = 0u;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      int q = span > 0.f ? (int)rintf((vf[i8 * 8 + e] - vmin) * inv) : 0;
      q = max(0, min(15, q));
      outw |= ((uint32_t)q << (4 * e));
    }
    *(uint32_t*)(dr + g * 32 + i8 * 4) = outw;
  }
  const uint16_t hsc = __half_as_ushort(__float2half(sc4));
  const uint16_t hbi = __half_as_ushort(__float2half(bi4));
  *(uint32_t*)(dr + C / 2 + g * 4) = (uint32_t)hsc | ((uint32_t)hbi << 16);
}

__global__ __launch_bounds__(256) void k_hcf_down_q4(const uint8_t* __restrict__ wq,
                                                     const float* __restrict__ x,
                                                     float* __restrict__ part,
                                                     float* __restrict__ t,
                                                     int R, int C, int st4, int gps,
                                                     int* __restrict__ cnt) {
  const int tid = threadIdx.x, li = tid & 31;
  const int r = blockIdx.x * 8 + (tid >> 5);
  const int s = blockIdx.y;
  if (r < R) {
    const int g0 = s * gps, g1 = min(C >> 6, g0 + gps);
    const uint8_t* row = wq + (size_t)r * st4;
    const int sub = li & 7, gq = li >> 3;
    float acc = 0.f;
    int g = g0 + gq;
    if (g < g1) {
      uint32_t clw = *(const uint32_t*)(row + g * 32 + sub * 4);
      uint32_t csb = *(const uint32_t*)(row + C / 2 + g * 4);
      for (; g < g1; g += 4) {
        uint32_t nlw = 0, nsb = 0;
        const int gn = g + 4;
        if (gn < g1) {
          nlw = *(const uint32_t*)(row + gn * 32 + sub * 4);
          nsb = *(const uint32_t*)(row + C / 2 + gn * 4);
        }
        const uint32_t lw = clw, sb = csb;
        clw = nlw; csb = nsb;
        const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
        const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
        float xv[8];
        hv2::ldx8(x + g * 64 + sub * 8, xv);
        float dx = 0.f, sx = 0.f;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          dx = fmaf((float)((lw >> (4 * e)) & 15u), xv[e], dx);
          sx += xv[e];
        }
        acc += fmaf(sc, dx, bi * sx);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (li == 0) part[(size_t)s * R + r] = acc;
  }
  __shared__ int s_last;
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = atomicAdd(cnt + blockIdx.x, 1) == (int)gridDim.y - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (tid < 8) {
    const int rr = blockIdx.x * 8 + tid;
    if (rr < R) {
      float v = __builtin_nontemporal_load(part + rr);
      for (int k = 1; k < (int)gridDim.y; k++) v += __builtin_nontemporal_load(part + (size_t)k * R + rr);
      const float xx = v * 0.25f;
      t[rr] = xx / (1.f + expf(-xx));
    }
  }
  if (tid == 0) atomicExch(cnt + blockIdx.x, 0);
}

__global__ __launch_bounds__(256, 4) void k_hcf_upc_q4(const uint8_t* __restrict__ wq,
                                                       const float* __restrict__ t,
                                                       const float* __restrict__ rh,
                                                       float* __restrict__ xo, int st4) {
  const int tid = threadIdx.x;
  __shared__ float st_sh[320];
  __shared__ float ssx[5];
  __shared__ float sG[32];
  st_sh[tid] = t[tid];
  if (tid < 64) st_sh[256 + tid] = t[256 + tid];
  __syncthreads();
  if (tid < 5) {
    float sx = 0.f;
#pragma unroll
    for (int k = 0; k < 64; k++) sx += st_sh[tid * 64 + k];
    ssx[tid] = sx;
  }
  __syncthreads();
  const int rr = tid >> 3, li = tid & 7;
  const int b = rr >> 3, j = rr & 7;
  const int r = b * 2560 + blockIdx.x * 8 + j;
  const uint8_t* row = wq + (size_t)r * st4;
  float term[5];
#pragma unroll
  for (int g = 0; g < 5; g++) {
    const uint32_t lw = *(const uint32_t*)(row + g * 32 + li * 4);
    const float4 a = *(const float4*)(st_sh + g * 64 + li * 8);
    const float4 bv = *(const float4*)(st_sh + g * 64 + li * 8 + 4);
    const float xv[8] = {a.x, a.y, a.z, a.w, bv.x, bv.y, bv.z, bv.w};
    float dx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      dx = fmaf((float)((lw >> (4 * e)) & 15u), xv[e], dx);
    }
    dx += __shfl_xor(dx, 4, 32);
    dx += __shfl_xor(dx, 2, 32);
    dx += __shfl_xor(dx, 1, 32);
    if (li == 0) {
      const uint32_t sb = *(const uint32_t*)(row + 160 + g * 4);
      const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
      const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
      term[g] = fmaf(sc, dx, bi * ssx[g]);
    }
  }
  if (li == 0) {
    float s0 = term[0] + term[4];
    float G = (s0 + term[2]) + (term[1] + term[3]);
    sG[rr] = 1.f / (1.f + expf(-G));
  }
  __syncthreads();
  if (tid < 8) {
    const int i = blockIdx.x * 8 + tid;
    float a = 0.f;
#pragma unroll
    for (int bb = 0; bb < 4; bb++) a += sG[bb * 8 + tid] * rh[(size_t)bb * 2560 + i];
    xo[i] = a / 4;
  }
}

__global__ __launch_bounds__(256, 4) void k_hcf_upc_q4_d2048(const uint8_t* __restrict__ wq,
                                                             const float* __restrict__ t,
                                                             const float* __restrict__ rh,
                                                             float* __restrict__ xo, int st4) {
  const int tid = threadIdx.x;
  __shared__ float st_sh[256];
  __shared__ float ssx[4];
  __shared__ float sG[32];
  st_sh[tid] = t[tid];
  __syncthreads();
  if (tid < 4) {
    float sx = 0.f;
#pragma unroll
    for (int k = 0; k < 64; k++) sx += st_sh[tid * 64 + k];
    ssx[tid] = sx;
  }
  __syncthreads();
  const int rr = tid >> 3, li = tid & 7;
  const int b = rr >> 3, j = rr & 7;
  const int r = b * 2048 + (int)blockIdx.x * 8 + j;
  const uint8_t* row = wq + (size_t)r * (size_t)st4;
  float term[4];
#pragma unroll
  for (int g = 0; g < 4; g++) {
    const uint32_t lw = *(const uint32_t*)(row + g * 32 + li * 4);
    const float4 a = *(const float4*)(st_sh + g * 64 + li * 8);
    const float4 bv = *(const float4*)(st_sh + g * 64 + li * 8 + 4);
    const float xv[8] = {a.x, a.y, a.z, a.w, bv.x, bv.y, bv.z, bv.w};
    float dx = 0.f;
#pragma unroll
    for (int e = 0; e < 8; e++) {
      dx = fmaf((float)((lw >> (4 * e)) & 15u), xv[e], dx);
    }
    dx += __shfl_xor(dx, 4, 32);
    dx += __shfl_xor(dx, 2, 32);
    dx += __shfl_xor(dx, 1, 32);
    if (li == 0) {
      const uint32_t sb = *(const uint32_t*)(row + 128 + g * 4);
      const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
      const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
      term[g] = fmaf(sc, dx, bi * ssx[g]);
    }
  }
  if (li == 0) {
    const float G = (term[0] + term[1]) + (term[2] + term[3]);
    sG[rr] = 1.f / (1.f + expf(-G));
  }
  __syncthreads();
  if (tid < 8) {
    const int i = (int)blockIdx.x * 8 + tid;
    float a = 0.f;
#pragma unroll
    for (int bb = 0; bb < 4; bb++) a += sG[bb * 8 + tid] * rh[(size_t)bb * 2048 + i];
    xo[i] = a * 0.25f;
  }
}

// 1-launch fused P=1 Q8 router GEMV + softmax + Top-K (E = 256/K = 8 or E = 512/K = 10, cols % 512 == 0)
// + optional fused input rotation (x * gu_suh -> FWHT128 / sqrt(128) -> xr [f32 or f16]) and
// d_moeacc zeroing for ht4r/ht43 MoE.
// Grid: E/8, Block: 256 (E/8 blocks x 8 waves/block x 1 row/wave = E rows).
template <int E, int K, bool OutF16>
__global__ __launch_bounds__(256) void k_router_q8_topk_p1(
    const int8_t* __restrict__ rq, const float* __restrict__ rsc, const float* __restrict__ x,
    int cols, float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ ws,
    int* __restrict__ cnt, VizTap vt,
    const float* __restrict__ gu_suh = nullptr, void* __restrict__ xr = nullptr,
    float* __restrict__ moeacc_zero = nullptr) {
  static_assert(E == 256 || E == 512, "k_router_q8_topk_p1 supports E = 256 or 512");
  static_assert(K == 8 || K == 10, "k_router_q8_topk_p1 supports K = 8 or 10");
  constexpr int kGrid = E / 8;
  constexpr int J = E / 32;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31, wv = tid >> 5;
  const int bid = (int)blockIdx.x;
  const int nblk128 = cols >> 7;
  if (bid < nblk128) {
    if (gu_suh && xr && wv == 0) {
      for (int blk = bid; blk < nblk128; blk += kGrid) {
        const int base = blk * 128;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int i = base + j * 32 + lane;
          v[j] = x[i] * gu_suh[i];
        }
        hv2::fwht128(v[0], v[1], v[2], v[3], lane);
        if constexpr (OutF16) {
          __half* xr16 = (__half*)xr;
#pragma unroll
          for (int j = 0; j < 4; j++) xr16[base + j * 32 + lane] = __float2half(v[j] * hv2::kRs128);
        } else {
          float* xr32 = (float*)xr;
#pragma unroll
          for (int j = 0; j < 4; j++) xr32[base + j * 32 + lane] = v[j] * hv2::kRs128;
        }
      }
    }
    if (moeacc_zero && wv == 1) {
      for (int blk = bid; blk < nblk128; blk += kGrid) {
        const int base = blk * 128;
#pragma unroll
        for (int j = 0; j < 4; j++) moeacc_zero[base + j * 32 + lane] = 0.f;
      }
    }
  }
  const int row = bid * 8 + wv;
  const int8_t* wr = rq + (size_t)row * (size_t)cols;
  float acc = 0.f;
  for (int c = lane * 16; c < cols; c += 512) {
    const uint4 qv = *(const uint4*)(wr + c);
    const float4 xa = *(const float4*)(x + c);
    const float4 xb = *(const float4*)(x + c + 4);
    const float4 xc = *(const float4*)(x + c + 8);
    const float4 xd = *(const float4*)(x + c + 12);
    const uint32_t a[4] = {qv.x, qv.y, qv.z, qv.w};
    const float xv[16] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w,
                          xc.x, xc.y, xc.z, xc.w, xd.x, xd.y, xd.z, xd.w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t u = a[i];
      acc = fmaf((float)(int8_t)(u & 0xffu), xv[i * 4], acc);
      acc = fmaf((float)(int8_t)((u >> 8) & 0xffu), xv[i * 4 + 1], acc);
      acc = fmaf((float)(int8_t)((u >> 16) & 0xffu), xv[i * 4 + 2], acc);
      acc = fmaf((float)(int8_t)((u >> 24) & 0xffu), xv[i * 4 + 3], acc);
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor(acc, o, 32);
  if (lane == 0) logits[row] = acc * rsc[row];

  __shared__ int s_last;
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = (atomicAdd(cnt, 1) == (kGrid - 1));
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (wv == 0) {
    float v[J], p[J];
#pragma unroll
    for (int j = 0; j < J; j++) v[j] = __builtin_nontemporal_load(logits + lane + 32 * j);
    float mx = v[0];
#pragma unroll
    for (int j = 1; j < J; j++) mx = fmaxf(mx, v[j]);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
#pragma unroll
    for (int j = 0; j < J; j++) p[j] = expf(v[j] - mx);
    float a[J];
#pragma unroll
    for (int j = 0; j < J; j++) a[j] = p[j];
#pragma unroll
    for (int o = J / 2; o; o >>= 1)
#pragma unroll
      for (int j = 0; j < o; j++) a[j] += a[j + o];
    float s = a[0];
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_down(s, o, 32);
    s = __shfl(s, 0, 32);
    const float inv_se = 1.f / s;
#pragma unroll
    for (int j = 0; j < J; j++) p[j] *= inv_se;
    float vz_ent = 0.f;
    if (vt.ring) {
      float e = 0.f;
#pragma unroll
      for (int j = 0; j < J; j++)
        if (p[j] > 0.f) e -= p[j] * __logf(p[j]);
#pragma unroll
      for (int o = 16; o; o >>= 1) e += __shfl_xor(e, o, 32);
      vz_ent = e;
    }
    float raw[K];
#pragma unroll
    for (int r = 0; r < K; r++) {
      float bv = p[0];
      int bi = lane;
#pragma unroll
      for (int j = 1; j < J; j++)
        if (p[j] > bv) { bv = p[j]; bi = lane + 32 * j; }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int oi = __shfl_xor(bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      raw[r] = bv;
      if (lane == 0) ids[r] = bi;
      if ((bi & 31) == lane) {
#pragma unroll
        for (int j = 0; j < J; j++)
          if (j == (bi >> 5)) p[j] = -1e30f;
      }
    }
    if (lane == 0) {
      float sw = 0.f;
#pragma unroll
      for (int j = 0; j < K; j++) sw += raw[j];
#pragma unroll
      for (int j = 0; j < K; j++) ws[j] = raw[j] / sw;
      if (vt.ring) viz::store_route(vt, 0, ids, ws, K, sw, vz_ent);
      atomicExch(cnt, 0);
    }
  }
}

// Fused verify P=2..8 router (BF16 exact or Q8) GEMM + parallel wave-per-token softmax/top-K +
// optional x_rot (FWHT-128 -> f16/f32) + optional stable expert grouping in LDS.
// Replaces 4 launches/layer (router_gemm + router_topk_w32 + k_moe_group + v2_rot)
// with 1 launch/layer; bit-exact for both Q8 and BF16 modes.
template <int E, int K, int MP, bool OutF16, bool IsBF16>
__global__ __launch_bounds__(256) void k_router_topk_group_b(
    const void* __restrict__ rw, const float* __restrict__ rsc, const float* __restrict__ xb,
    int cols, int P, float* __restrict__ logits, int* __restrict__ ids, float* __restrict__ ws,
    int* __restrict__ cnt, VizTap vt, const float* __restrict__ gu_suh, void* __restrict__ xr,
    int* __restrict__ gexp, int* __restrict__ gn, int* __restrict__ gsl, int* __restrict__ ngrp) {
  static_assert(E == 256 || E == 512, "k_router_topk_group_b supports E = 256 or 512");
  static_assert(K == 8 || K == 10, "k_router_topk_group_b supports K = 8 or 10");
  static_assert(MP == 4 || MP == 8, "k_router_topk_group_b supports MP = 4 or 8");
  constexpr int kGrid = IsBF16 ? (E / 2) : (E / 8);
  constexpr int J = E / 32;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31, wv = tid >> 5;
  const int bid = (int)blockIdx.x;

  if (gu_suh && xr) {
    const int nblk128 = cols >> 7;
    const int total_w = P * nblk128;
    for (int idx = bid * 8 + wv; idx < total_w; idx += kGrid * 8) {
      const int p = idx / nblk128;
      const int blk = idx - p * nblk128;
      const int base = blk * 128;
      const float* xp = xb + (size_t)p * cols + base;
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int i = j * 32 + lane;
        v[j] = xp[i] * gu_suh[base + i];
      }
      hv2::fwht128(v[0], v[1], v[2], v[3], lane);
      if constexpr (OutF16) {
        __half* dst = reinterpret_cast<__half*>(xr) + (size_t)p * cols + base;
#pragma unroll
        for (int j = 0; j < 4; j++)
          dst[j * 32 + lane] = __float2half(__fmul_rn(v[j], hv2::kRs128));
      } else {
        float* dst = reinterpret_cast<float*>(xr) + (size_t)p * cols + base;
#pragma unroll
        for (int j = 0; j < 4; j++) dst[j * 32 + lane] = __fmul_rn(v[j], hv2::kRs128);
      }
    }
  }

  float acc[MP];
#pragma unroll
  for (int p = 0; p < MP; p++) acc[p] = 0.f;
  __shared__ float s_bf_red[2][MP][4];
  if constexpr (IsBF16) {
    // 2 rows/block, 4 waves (128 threads) per row — bit-exact with k_bf16_gemv_brow<P,false,128>.
    const int r_loc = tid >> 7;
    const int t128 = tid & 127;
    const int w128 = t128 >> 5;
    const int row = bid * 2 + r_loc;
    const uint16_t* wr = reinterpret_cast<const uint16_t*>(rw) + (size_t)row * (size_t)cols;
    for (int c = t128 * 8; c < cols; c += 1024) {
      const uint4 bv = *(const uint4*)(wr + c);
      const float w0 = __uint_as_float(bv.x << 16);
      const float w1 = __uint_as_float(bv.x & 0xffff0000u);
      const float w2 = __uint_as_float(bv.y << 16);
      const float w3 = __uint_as_float(bv.y & 0xffff0000u);
      const float w4 = __uint_as_float(bv.z << 16);
      const float w5 = __uint_as_float(bv.z & 0xffff0000u);
      const float w6 = __uint_as_float(bv.w << 16);
      const float w7 = __uint_as_float(bv.w & 0xffff0000u);
#pragma unroll
      for (int p = 0; p < MP; p++) {
        if (p < P) {
          float a = acc[p];
          const float* xp = xb + (size_t)p * cols + c;
          const float4 x0 = *(const float4*)(xp + 0);
          const float4 x1 = *(const float4*)(xp + 4);
          a = fmaf(w0, x0.x, a);
          a = fmaf(w1, x0.y, a);
          a = fmaf(w2, x0.z, a);
          a = fmaf(w3, x0.w, a);
          a = fmaf(w4, x1.x, a);
          a = fmaf(w5, x1.y, a);
          a = fmaf(w6, x1.z, a);
          a = fmaf(w7, x1.w, a);
          acc[p] = a;
        }
      }
    }
#pragma unroll
    for (int p = 0; p < MP; p++) {
      if (p < P) {
        float v = acc[p];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(~0ull, v, o);
        if (lane == 0) s_bf_red[r_loc][p][w128] = v;
      }
    }
    __syncthreads();
    if (t128 < P) {
      float t = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) t += s_bf_red[r_loc][t128][i];
      logits[(size_t)t128 * E + row] = t;
    }
  } else {
    const int row = bid * 8 + wv;
    const int8_t* wr = reinterpret_cast<const int8_t*>(rw) + (size_t)row * (size_t)cols;
    for (int c = lane * 16; c < cols; c += 512) {
      const int4 qv = *(const int4*)(wr + c);
      const int32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
      float w[16];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        w[4 * i + 0] = (float)(int8_t)(qw[i] & 0xff);
        w[4 * i + 1] = (float)(int8_t)((qw[i] >> 8) & 0xff);
        w[4 * i + 2] = (float)(int8_t)((qw[i] >> 16) & 0xff);
        w[4 * i + 3] = (float)(int8_t)((qw[i] >> 24) & 0xff);
      }
#pragma unroll
      for (int p = 0; p < MP; p++) {
        if (p < P) {
          const float* xp = xb + (size_t)p * cols + c;
          const float4 x0 = *(const float4*)(xp + 0);
          const float4 x1 = *(const float4*)(xp + 4);
          const float4 x2 = *(const float4*)(xp + 8);
          const float4 x3 = *(const float4*)(xp + 12);
          acc[p] += (w[0] * x0.x + w[1] * x0.y + w[2] * x0.z + w[3] * x0.w) +
                    (w[4] * x1.x + w[5] * x1.y + w[6] * x1.z + w[7] * x1.w) +
                    (w[8] * x2.x + w[9] * x2.y + w[10] * x2.z + w[11] * x2.w) +
                    (w[12] * x3.x + w[13] * x3.y + w[14] * x3.z + w[15] * x3.w);
        }
      }
    }
    const float sc = rsc[row];
#pragma unroll
    for (int p = 0; p < MP; p++) {
      if (p < P) {
        float v = acc[p];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
        if (lane == 0) logits[(size_t)p * E + row] = v * sc;
      }
    }
  }

  __shared__ int s_last;
  __shared__ unsigned s_expert[MP * K];
  __shared__ unsigned s_present[J];
  __threadfence();
  __syncthreads();
  if (tid == 0) s_last = (atomicAdd(cnt, 1) == (kGrid - 1));
  __syncthreads();
  if (!s_last) return;
  __threadfence();

  if (gexp && tid < J) s_present[tid] = 0;
  __syncthreads();

  if (wv < P) {
    const float* lrow = logits + (size_t)wv * E;
    int* idrow = ids + (size_t)wv * 16;
    float* wrow = ws + (size_t)wv * 16;
    float v[J], p[J];
#pragma unroll
    for (int j = 0; j < J; j++) v[j] = __builtin_nontemporal_load(lrow + lane + 32 * j);
    float mx = v[0];
#pragma unroll
    for (int j = 1; j < J; j++) mx = fmaxf(mx, v[j]);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
#pragma unroll
    for (int j = 0; j < J; j++) p[j] = expf(v[j] - mx);
    float a[J];
#pragma unroll
    for (int j = 0; j < J; j++) a[j] = p[j];
#pragma unroll
    for (int o = J / 2; o; o >>= 1)
#pragma unroll
      for (int j = 0; j < o; j++) a[j] += a[j + o];
    float s = a[0];
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_down(s, o, 32);
    s = __shfl(s, 0, 32);
    const float inv_se = 1.f / s;
#pragma unroll
    for (int j = 0; j < J; j++) p[j] *= inv_se;
    float vz_ent = 0.f;
    if (vt.ring) {
      float e = 0.f;
#pragma unroll
      for (int j = 0; j < J; j++)
        if (p[j] > 0.f) e -= p[j] * __logf(p[j]);
#pragma unroll
      for (int o = 16; o; o >>= 1) e += __shfl_xor(e, o, 32);
      vz_ent = e;
    }
    float raw[K];
#pragma unroll
    for (int r = 0; r < K; r++) {
      float bv = p[0];
      int bi = lane;
#pragma unroll
      for (int j = 1; j < J; j++)
        if (p[j] > bv) { bv = p[j]; bi = lane + 32 * j; }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int oi = __shfl_xor(bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      raw[r] = bv;
      if (lane == 0) {
        idrow[r] = bi;
        if (gexp) {
          const unsigned sl = (unsigned)(wv * K + r);
          s_expert[sl] = (unsigned)bi;
        }
      }
      if ((bi & 31) == lane) {
#pragma unroll
        for (int j = 0; j < J; j++)
          if (j == (bi >> 5)) p[j] = -1e30f;
      }
    }
    if (lane == 0) {
      float sw = 0.f;
#pragma unroll
      for (int j = 0; j < K; j++) sw += raw[j];
#pragma unroll
      for (int j = 0; j < K; j++) wrow[j] = raw[j] / sw;
      if (vt.ring) viz::store_route(vt, wv, idrow, wrow, K, sw, vz_ent);
    }
  }

  if (gexp) {
    __syncthreads();
    const int n = P * K;
    // Each of the <= 80 (row, rank) slots contributes one expert bit.
    // Rank the set bits in id order. Only the slots of the same expert
    // count towards its member index, in the original row-major order.
    const unsigned expert = tid < n ? s_expert[tid] : 0;
    if (tid < n) atomicOr(s_present + (expert >> 5), 1u << (expert & 31));
    __syncthreads();
    if (tid < n) {
      int group = 0, total = 0;
#pragma unroll
      for (int j = 0; j < J; j++) {
        const unsigned bits = s_present[j];
        const int pc = __popc(bits);
        total += pc;
        if ((unsigned)j < (expert >> 5)) group += pc;
      }
      group += __popc(s_present[expert >> 5] & ((1u << (expert & 31)) - 1u));
      int rank = 0, count = 0;
#pragma unroll 8
      for (int j = 0; j < n; j++) {
        const int match = s_expert[j] == expert;
        rank += (j < tid) ? match : 0;
        count += match;
      }
      if (!rank) {
        gexp[group] = (int)expert;
        gn[group] = count;
      }
      gsl[group * 48 + rank] = tid;
      if (!tid) *ngrp = total;
    }
  }
  __syncthreads();
  if (!tid) atomicExch(cnt, 0);
}

// ---- Direction 2A: Router BF16 -> per-row symmetric Q8 (QWENOX_ROUTER_Q8=1) ----
__global__ void k_quant_bf16_to_q8row(const uint16_t* __restrict__ src,
                                      int8_t* __restrict__ dst,
                                      float* __restrict__ rscale, int rows, int cols) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  __shared__ float smx[256];
  const uint16_t* sr = src + (size_t)r * cols;
  int8_t* dr = dst + (size_t)r * cols;
  float mx = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    uint32_t u = (uint32_t)sr[c] << 16;
    float v = __uint_as_float(u);
    mx = fmaxf(mx, fabsf(v));
  }
  smx[threadIdx.x] = mx;
  __syncthreads();
  for (int off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) smx[threadIdx.x] = fmaxf(smx[threadIdx.x], smx[threadIdx.x + off]);
    __syncthreads();
  }
  const float sc = smx[0] > 0.f ? smx[0] / 127.0f : 0.f;
  const float inv = sc > 0.f ? 127.0f / smx[0] : 0.f;
  if (threadIdx.x == 0) rscale[r] = sc;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    uint32_t u = (uint32_t)sr[c] << 16;
    float v = __uint_as_float(u);
    int q = (int)rintf(v * inv);
    dr[c] = (int8_t)max(-127, min(127, q));
  }
}

// mix-up GEMV (branches*d rows x C, C < 1024, k_q6g64_gemv<1,float,8> lane
// math) + sigmoid combine. Block = 8 output columns i for all 4 branches.
__global__ __launch_bounds__(256) void k_hcf_upc(const uint8_t* __restrict__ wq,
                                                 const float* __restrict__ t,
                                                 const float* __restrict__ rh,
                                                 float* __restrict__ xo, int d, int C, int st) {
  constexpr int LPR = 8;
  const int tid = threadIdx.x, rr = tid / LPR, li = tid % LPR;
  const int b = rr >> 3, j = rr & 7;
  const int r = b * d + blockIdx.x * 8 + j;
  __shared__ float sG[32];
  const uint8_t* row = wq + (size_t)r * st;
  const int ng = C >> 6;
  float acc = 0.f;
  for (int g = li; g < ng; g += LPR) {
    const uint4 l0 = *(const uint4*)(row + g * 32), l1 = *(const uint4*)(row + g * 32 + 16);
    const uint4 hp = *(const uint4*)(row + C / 2 + g * 16);
    const uint32_t sb = *(const uint32_t*)(row + 3 * C / 4 + g * 4);
    const float sc = __half2float(__ushort_as_half((unsigned short)(sb & 0xffffu)));
    const float bi = __half2float(__ushort_as_half((unsigned short)(sb >> 16)));
    const uint32_t lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
    const uint32_t hw[4] = {hp.x, hp.y, hp.z, hp.w};
    float dx = 0.f, sx = 0.f;
#pragma unroll
    for (int i8 = 0; i8 < 8; i8++) {
      float cf[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const uint32_t lo = (lw[i8] >> (4 * e)) & 15u;
        const uint32_t hi = (hw[i8 >> 1] >> (2 * ((i8 & 1) * 8 + e))) & 3u;
        cf[e] = (float)(lo | (hi << 4));
      }
      float xv[8];
      hv2::ldx8(t + g * 64 + i8 * 8, xv);
#pragma unroll
      for (int e = 0; e < 8; e++) {
        dx = fmaf(cf[e], xv[e], dx);
        sx += xv[e];
      }
    }
    // explicit form = what the backend emits for the unfused kernels
    acc += fmaf(sc, dx, bi * sx);
  }
#pragma unroll
  for (int off = LPR / 2; off > 0; off >>= 1) acc += __shfl_xor(acc, off, LPR);
  if (li == 0) sG[rr] = acc;
  __syncthreads();
  if (tid < 8) {
    const int i = blockIdx.x * 8 + tid;
    float a = 0.f;
    for (int bb = 0; bb < 4; bb++) {
      float g = sG[bb * 8 + tid];
      g = 1.f / (1.f + expf(-g));
      a += g * rh[(size_t)bb * d + i];
    }
    xo[i] = a / 4;
  }
}

// ---- MoE pre/post fusion for the P=1 decode step (QWENOX_MOE_PP) -----------
// k_moe_pre: grid 64 x 512 (16 waves). Wave w of block b: router row b*8+w/2
// ... same row->wave map as k_bf16_gemv<<<64, 512>>> (one wave per row, 16
// rows per block); blocks 0..4 additionally rotate 4 of the 20 x blocks
// (k_v2_rot<float,false>, pre=suh). The last-arriving block runs the
// k_router_topk_w32<10> body on wave 0.
__global__ __launch_bounds__(512) void k_moe_pre(const uint16_t* __restrict__ rw,
                                                 const float* __restrict__ x, int cols,
                                                 float* __restrict__ logits,
                                                 const float* __restrict__ suh,
                                                 float* __restrict__ xr, int n,
                                                 int* __restrict__ ids, float* __restrict__ ws,
                                                 int* __restrict__ cnt, VizTap vt,
                                                 const uint16_t* __restrict__ seg_w = nullptr,
                                                 float* __restrict__ seg_out = nullptr,
                                                 bool seg_rowfast = false,
                                                 const uint8_t* __restrict__ seg_q4c = nullptr,
                                                 const uint8_t* __restrict__ seg_q4s = nullptr,
                                                 const float* __restrict__ seg_q4cb = nullptr) {
  const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
  const int nw = blockDim.x >> 5;
  const int n_rt_blk = 512 / nw;
  if ((seg_w || seg_q4c) && (int)blockIdx.x == n_rt_blk) {
    if (seg_q4c) {
      __shared__ float cbf[16];
      if (threadIdx.x < 16) cbf[threadIdx.x] = seg_q4cb[threadIdx.x];
      __syncthreads();
      if (wv == 0) {
        const uint64_t groups_per_row = (uint64_t)cols / 32;
        float acc0 = 0.f;
        for (uint64_t g = lane; g < groups_per_row; g += 32) {
          uint4 pk0 = *(const uint4*)(seg_q4c + g * 16);
          float s0 = __half2float(*(const __half*)(seg_q4s + g * 2));
          const float* xg = x + g * 32;
          float xv[32];
#pragma unroll
          for (int i = 0; i < 8; i++) {
            float4 t = *(const float4*)(xg + i * 4);
            xv[i * 4] = t.x; xv[i * 4 + 1] = t.y; xv[i * 4 + 2] = t.z; xv[i * 4 + 3] = t.w;
          }
          uint32_t w0[4] = {pk0.x, pk0.y, pk0.z, pk0.w};
          float a0 = 0.f;
#pragma unroll
          for (int i = 0; i < 4; i++) {
            uint32_t v0 = w0[i];
#pragma unroll
            for (int j = 0; j < 8; j++) {
              a0 += cbf[v0 & 0xf] * xv[i * 8 + j];
              v0 >>= 4;
            }
          }
          acc0 += a0 * s0;
        }
        for (int off = 16; off > 0; off >>= 1)
          acc0 += __shfl_down_sync(~0ull, acc0, off);
        if (lane == 0) seg_out[0] = acc0;
      }
      return;
    }
    if (seg_rowfast) {
      __shared__ float red[8];
      float acc = 0.f;
      if (threadIdx.x < 256) {
        for (uint64_t c = (uint64_t)threadIdx.x * 8; c < (uint64_t)cols; c += 256 * 8) {
          uint4 pk = *(const uint4*)(seg_w + c);
          float4 xa = *(const float4*)(x + c);
          float4 xb = *(const float4*)(x + c + 4);
          const uint32_t pw[4] = {pk.x, pk.y, pk.z, pk.w};
          const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
          for (int j = 0; j < 4; j++) {
            acc += __uint_as_float(pw[j] << 16) * xv[2 * j];
            acc += __uint_as_float(pw[j] & 0xFFFF0000u) * xv[2 * j + 1];
          }
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(~0ull, acc, off);
        if (lane == 0) red[wv] = acc;
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        float t = 0.f;
        for (int i = 0; i < 8; i++) t += red[i];
        seg_out[0] = t;
      }
    } else if (wv == 0) {
      float acc = 0.f;
      for (uint64_t c = lane * 8; c < (uint64_t)cols; c += 32 * 8) {
        uint4 pk = *(const uint4*)(seg_w + c);
        float4 xa = *(const float4*)(x + c);
        float4 xb = *(const float4*)(x + c + 4);
        const uint16_t* h = (const uint16_t*)&pk;
        float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int j = 0; j < 8; j++) {
          uint32_t u = (uint32_t)h[j] << 16;
          float wf;
          memcpy(&wf, &u, 4);
          acc += wf * xv[j];
        }
      }
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
      if (lane == 0) seg_out[0] = acc;
    }
    return;
  }
  __shared__ float sx[2560];
  const float* xsrc = x;
  if (cols == 2560) {
    for (int i = (int)threadIdx.x * 4; i < 2560; i += (int)blockDim.x * 4)
      *(float4*)(sx + i) = *(const float4*)(x + i);
    __syncthreads();
    xsrc = sx;
  }
  {
    const uint64_t row = (uint64_t)blockIdx.x * nw + wv;
    if (row < 512) {
      const uint16_t* r = rw + row * cols;
      float acc = 0.f;
      if (cols == 2560) {
        uint4 cpk = *(const uint4*)(r + lane * 8);
#pragma unroll
        for (int it = 0; it < 10; it++) {
          uint4 npk = {0, 0, 0, 0};
          if (it + 1 < 10) npk = *(const uint4*)(r + (it + 1) * 256 + lane * 8);
          const uint4 pk = cpk;
          cpk = npk;
          const uint64_t c = (uint64_t)it * 256 + lane * 8;
          const float4 xa = *(const float4*)(xsrc + c);
          const float4 xb = *(const float4*)(xsrc + c + 4);
          const uint16_t* h = (const uint16_t*)&pk;
          const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
          for (int j = 0; j < 8; j++) {
            uint32_t u = (uint32_t)h[j] << 16;
            float wf;
            memcpy(&wf, &u, 4);
            acc += wf * xv[j];
          }
        }
      } else {
        for (uint64_t c = lane * 8; c < (uint64_t)cols; c += 32 * 8) {
          uint4 pk = *(const uint4*)(r + c);
          float4 xa = *(const float4*)(xsrc + c);
          float4 xb = *(const float4*)(xsrc + c + 4);
          const uint16_t* h = (const uint16_t*)&pk;
          float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
          for (int j = 0; j < 8; j++) {
            uint32_t u = (uint32_t)h[j] << 16;
            float wf;
            memcpy(&wf, &u, 4);
            acc += wf * xv[j];
          }
        }
      }
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
      if (lane == 0) logits[row] = acc;
    }
  }
  {
    const int nb = n >> 7;
    const int gw = (int)blockIdx.x * nw + wv;
    if (gw < nb) {
      const int b = gw;
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int i = j * 32 + lane;
        v[j] = xsrc[b * 128 + i] * suh[b * 128 + i];
      }
      hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int i = b * 128 + j * 32 + lane;
        xr[i] = v[j] * hv2::kRs128 * 1.f;
      }
    }
  }
  __shared__ int s_last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) s_last = atomicAdd(cnt, 1) == n_rt_blk - 1;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (wv != 0) return;
  if (lane == 0) atomicExch(cnt, 0);
  constexpr int k = 10;
  float v[16], p[16];
#pragma unroll
  for (int j = 0; j < 16; j++) v[j] = __builtin_nontemporal_load(logits + lane + 32 * j);
  float mx = v[0];
#pragma unroll
  for (int j = 1; j < 16; j++) mx = fmaxf(mx, v[j]);
#pragma unroll
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
#pragma unroll
  for (int j = 0; j < 16; j++) p[j] = expf(v[j] - mx);
  float a[16];
#pragma unroll
  for (int j = 0; j < 16; j++) a[j] = p[j];
#pragma unroll
  for (int j = 0; j < 8; j++) a[j] += a[j + 8];
#pragma unroll
  for (int j = 0; j < 4; j++) a[j] += a[j + 4];
#pragma unroll
  for (int j = 0; j < 2; j++) a[j] += a[j + 2];
  a[0] += a[1];
  float s = a[0];
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_down(s, o, 32);
  s = __shfl(s, 0, 32);
  const float inv_se = 1.f / s;
#pragma unroll
  for (int j = 0; j < 16; j++) p[j] *= inv_se;
  float vz_ent = 0.f;
  if (vt.ring) {
    float e = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++)
      if (p[j] > 0.f) e -= p[j] * __logf(p[j]);
#pragma unroll
    for (int o = 16; o; o >>= 1) e += __shfl_xor(e, o, 32);
    vz_ent = e;
  }
  float raw[k];
#pragma unroll
  for (int r = 0; r < k; r++) {
    float bv = p[0];
    int bi = lane;
#pragma unroll
    for (int j = 1; j < 16; j++)
      if (p[j] > bv) { bv = p[j]; bi = lane + 32 * j; }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int oi = __shfl_xor(bi, o, 32);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    raw[r] = bv;
    if (lane == 0) ids[r] = bi;
    if ((bi & 31) == lane) {
#pragma unroll
      for (int j = 0; j < 16; j++)
        if (j == (bi >> 5)) p[j] = -1e30f;
    }
  }
  if (lane == 0) {
    float sw = 0.f;
#pragma unroll
    for (int j = 0; j < k; j++) sw += raw[j];
#pragma unroll
    for (int j = 0; j < k; j++) ws[j] = raw[j] / sw;
    if (vt.ring) viz::store_route(vt, 0, ids, ws, k, sw, vz_ent);
  }
}

// ============================================================================
template <bool RouterQ8 = false>
__global__ __launch_bounds__(256) void k_moe_pre_segu(
    const uint16_t* __restrict__ rw, const float* __restrict__ x, int cols,
    float* __restrict__ logits, const float* __restrict__ gu_suh,
    float* __restrict__ xr, int n, int* __restrict__ ids, float* __restrict__ ws,
    int* __restrict__ rt_cnt, VizTap vt,
    const uint8_t* __restrict__ seg_data, float* __restrict__ seg_out,
    int se_nty, int se_nty0, int se_tpb, int se_tpc,
    const uint8_t* __restrict__ sg_codes, const float* __restrict__ sg_suh,
    const float* __restrict__ sg_svh, float* __restrict__ sg_y, int sg_nrows,
    const uint8_t* __restrict__ su_codes, const float* __restrict__ su_suh,
    const float* __restrict__ su_svh, float* __restrict__ su_y, int su_nrows,
    float* __restrict__ ht_zs, int* __restrict__ ht_cnt,
    const int8_t* __restrict__ rw_q8 = nullptr,
    const float* __restrict__ rw_sc = nullptr) {
  extern __shared__ __align__(16) unsigned char sh_raw[];
  __shared__ int s_last;
  const int tid = threadIdx.x, lane = tid & 31, wv = tid >> 5;
  const int bid = blockIdx.x;

  if (bid < 64) {
    const uint64_t row = (uint64_t)bid * 8 + wv;
    if (row < 512) {
      float acc = 0.f;
      if constexpr (RouterQ8) {
        const int8_t* rq = rw_q8 + row * cols;
        for (uint64_t c = lane * 8; c < (uint64_t)cols; c += 32 * 8) {
          uint2 pk = *(const uint2*)(rq + c);
          float4 xa = *(const float4*)(x + c);
          float4 xb = *(const float4*)(x + c + 4);
          const int8_t* q = (const int8_t*)&pk;
          acc = fmaf((float)q[0], xa.x, acc);
          acc = fmaf((float)q[1], xa.y, acc);
          acc = fmaf((float)q[2], xa.z, acc);
          acc = fmaf((float)q[3], xa.w, acc);
          acc = fmaf((float)q[4], xb.x, acc);
          acc = fmaf((float)q[5], xb.y, acc);
          acc = fmaf((float)q[6], xb.z, acc);
          acc = fmaf((float)q[7], xb.w, acc);
        }
        acc *= rw_sc[row];
      } else {
        const uint16_t* r = rw + row * cols;
        for (uint64_t c = lane * 8; c < (uint64_t)cols; c += 32 * 8) {
          uint4 pk = *(const uint4*)(r + c);
          float4 xa = *(const float4*)(x + c);
          float4 xb = *(const float4*)(x + c + 4);
          const uint16_t* h = (const uint16_t*)&pk;
          float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
          for (int j = 0; j < 8; j++) {
            uint32_t u = (uint32_t)h[j] << 16;
            float wf;
            memcpy(&wf, &u, 4);
            acc += wf * xv[j];
          }
        }
      }
      for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off, 32);
      if (lane == 0) logits[row] = acc;
    }
    const int nb = n >> 7;
    const int gw = bid * 8 + wv;
    if (gw < nb) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int i = j * 32 + lane;
        v[j] = x[gw * 128 + i] * gu_suh[gw * 128 + i];
      }
      hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int i = gw * 128 + j * 32 + lane;
        xr[i] = v[j] * hv2::kRs128 * 1.f;
      }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(rt_cnt, 1) == 63);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (wv != 0) return;
    if (lane == 0) atomicExch(rt_cnt, 0);
    constexpr int k = 10;
    float v[16], p[16];
#pragma unroll
    for (int j = 0; j < 16; j++) v[j] = __builtin_nontemporal_load(logits + lane + 32 * j);
    float mx = v[0];
#pragma unroll
    for (int j = 1; j < 16; j++) mx = fmaxf(mx, v[j]);
#pragma unroll
    for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
#pragma unroll
    for (int j = 0; j < 16; j++) p[j] = expf(v[j] - mx);
    float a[16];
#pragma unroll
    for (int j = 0; j < 16; j++) a[j] = p[j];
#pragma unroll
    for (int j = 0; j < 8; j++) a[j] += a[j + 8];
#pragma unroll
    for (int j = 0; j < 4; j++) a[j] += a[j + 4];
#pragma unroll
    for (int j = 0; j < 2; j++) a[j] += a[j + 2];
    a[0] += a[1];
    float s = a[0];
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_down(s, o, 32);
    s = __shfl(s, 0, 32);
    const float inv_se = 1.f / s;
#pragma unroll
    for (int j = 0; j < 16; j++) p[j] *= inv_se;
    float vz_ent = 0.f;
    if (vt.ring) {
      float e = 0.f;
#pragma unroll
      for (int j = 0; j < 16; j++)
        if (p[j] > 0.f) e -= p[j] * __logf(p[j]);
#pragma unroll
      for (int o = 16; o; o >>= 1) e += __shfl_xor(e, o, 32);
      vz_ent = e;
    }
    float raw[k];
#pragma unroll
    for (int r = 0; r < k; r++) {
      float bv = p[0];
      int bi = lane;
#pragma unroll
      for (int j = 1; j < 16; j++)
        if (p[j] > bv) { bv = p[j]; bi = lane + 32 * j; }
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int oi = __shfl_xor(bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      raw[r] = bv;
      if (lane == 0) ids[r] = bi;
      if ((bi & 31) == lane) {
#pragma unroll
        for (int j = 0; j < 16; j++)
          if (j == (bi >> 5)) p[j] = -1e30f;
      }
    }
    if (lane == 0) {
      float sw = 0.f;
#pragma unroll
      for (int j = 0; j < k; j++) sw += raw[j];
#pragma unroll
      for (int j = 0; j < k; j++) ws[j] = raw[j] / sw;
      if (vt.ring) viz::store_route(vt, 0, ids, ws, k, sw, vz_ent);
    }
    return;
  }

  if (bid == 64) {
    float* cbf = (float*)sh_raw;
    const float* cb = (const float*)seg_data;
    if (tid < 16) cbf[tid] = cb[tid];
    __syncthreads();
    if (wv != 0) return;
    const uint8_t* rc0 = seg_data + 64;
    const uint8_t* rs0 = seg_data + 64 + (cols / 2);
    const uint64_t groups_per_row = (uint64_t)cols / 32;
    float acc0 = 0.f;
    for (uint64_t g = lane; g < groups_per_row; g += 32) {
      uint4 pk0 = *(const uint4*)(rc0 + g * 16);
      float s0 = __half2float(*(const __half*)(rs0 + g * 2));
      const float* xg = x + g * 32;
      float xv[32];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float4 t = *(const float4*)(xg + i * 4);
        xv[i * 4] = t.x; xv[i * 4 + 1] = t.y; xv[i * 4 + 2] = t.z; xv[i * 4 + 3] = t.w;
      }
      uint32_t w0[4] = {pk0.x, pk0.y, pk0.z, pk0.w};
      float a0 = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t v0 = w0[i];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          a0 += cbf[v0 & 0xf] * xv[i * 8 + j];
          v0 >>= 4;
        }
      }
      acc0 += a0 * s0;
    }
    for (int off = 16; off > 0; off >>= 1) acc0 += __shfl_down_sync(~0ull, acc0, off);
    if (lane == 0) seg_out[0] = acc0;
    return;
  }

  const int sb = bid - 65;
  const int ty = sb % se_nty;
  const int kz = sb / se_nty;
  const int ks_total = ((int)gridDim.x - 65) / se_nty;
  __half* xh = (__half*)sh_raw;
  float* zl = (float*)sh_raw;
  const bool sec = ty >= se_nty0;
  const int tyl = sec ? ty - se_nty0 : ty;
  const uint8_t* codes = sec ? su_codes : sg_codes;
  const float* suh = sec ? su_suh : sg_suh;
  const float* svh = sec ? su_svh : sg_svh;
  float* y = sec ? su_y : sg_y;
  const int nrows = sec ? su_nrows : sg_nrows;
  const int O = se_nty * 128;

  const int ntx = cols >> 7;
  const int tx0 = kz * se_tpb;
  const int nt = min(ntx, tx0 + se_tpb) - tx0;
  const int b_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? b_ : ((b_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((b_ + 4) & 7) : b_);
  htw_v8f acc;
#pragma unroll
  for (int e = 0; e < 8; e++) acc[e] = 0.f;
  const uint8_t* base = codes + ((size_t)tyl * ntx + tx0) * 8192 + wv * 128 + lane * 4;
  uint32_t nxt[8];
#pragma unroll
  for (int g = 0; g < 8; g++) nxt[g] = *(const uint32_t*)(base + g * 1024);
  for (int t = 0; t < nt; t++) {
    const int tc = t % se_tpc;
    if (tc == 0) {
      const int nc = min(se_tpc, nt - t);
      if (t) __syncthreads();
      for (int c = wv; c < nc; c += 8) {
        __half* dst = xh + c * 128;
        const int col0 = (tx0 + t + c) * 128;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int i = col0 + j * 32 + lane;
          v[j] = x[i] * suh[i];
        }
        hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
        for (int j = 0; j < 4; j++) dst[j * 32 + lane] = __float2half(v[j] * hv2::kRs128);
      }
      __syncthreads();
    }
    uint32_t cw[8];
#pragma unroll
    for (int g = 0; g < 8; g++) cw[g] = nxt[g];
    if (t + 1 < nt) {
      const uint8_t* tb = base + (size_t)(t + 1) * 8192;
#pragma unroll
      for (int g = 0; g < 8; g++) nxt[g] = *(const uint32_t*)(tb + g * 1024);
    }
#pragma unroll
    for (int g = 0; g < 8; g++) {
      const uint32_t cur = cw[g];
      const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
      const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                                 (int)0xfedcba98, false, false);
      const uint32_t prev = (lane & 15) ? rr : xx;
      uint32_t own[4], oth[4];
#pragma unroll
      for (int j = 0; j < 4; j++)
        own[j] = hv2::ht_h2(__builtin_amdgcn_alignbit(prev, cur, 28 - 8 * j) & 0xffffu,
                            __builtin_amdgcn_alignbit(prev, cur, 24 - 8 * j) & 0xffffu);
#pragma unroll
      for (int j = 0; j < 4; j++)
        oth[j] = (uint32_t)__builtin_amdgcn_permlanex16((int)own[j], (int)own[j], 0x76543210,
                                                        (int)0xfedcba98, false, false);
      const bool hi = lane >= 16;
      uint32_t bw[8];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        bw[j] = hi ? oth[j] : own[j];
        bw[4 + j] = hi ? own[j] : oth[j];
      }
      htw_v16h bf;
      memcpy(&bf, bw, 32);
      const __half* ap = xh + tc * 128 + g * 16;
      const uint4 lo = *(const uint4*)ap, hi4 = *(const uint4*)(ap + 8);
      htw_v8u av = (htw_v8u){lo.x, lo.y, lo.z, lo.w, hi4.x, hi4.y, hi4.z, hi4.w};
      if (qrowA >= 1) av = (htw_v8u)(0u);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((htw_v16h)av, bf, acc);
    }
  }
  __syncthreads();
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const int p = (lane >> 4) * 8 + e;
    if (p < 1) zl[wv * 16 + (lane & 15)] = acc[e];
  }
  __syncthreads();
  if (ks_total > 1) {
    for (int i = tid; i < 128; i += 256)
      ht_zs[(size_t)kz * O + ty * 128 + i] = zl[i];
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = (atomicAdd(ht_cnt + ty, 1) == ks_total - 1);
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    for (int i = tid; i < 128; i += 256) {
      const size_t o = (size_t)ty * 128 + i;
      float s = __builtin_nontemporal_load(ht_zs + o);
      for (int k2 = 1; k2 < ks_total; k2++)
        s += __builtin_nontemporal_load(ht_zs + (size_t)k2 * O + o);
      zl[i] = s;
    }
    if (tid == 0) atomicExch(ht_cnt + ty, 0);
    __syncthreads();
  }
  if (wv == 0) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = zl[j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = tyl * 128 + j * 32 + lane;
      if (r < nrows) y[r] = v[j] * hv2::kRs128 * svh[r];
    }
  }
}

// k_moe_post: out[i] = rot_out(acc, svh)[i] + sigmoid(sg) * ey[i]. One wave per
// 128 block (k_v2_rot<float,false> post=svh, pre=null), then the
// k_axpy_sg_out expression on the rotated value.
__global__ __launch_bounds__(256) void k_moe_post(const float* __restrict__ acc,
                                                  const float* __restrict__ svh,
                                                  const float* __restrict__ ey,
                                                  const float* __restrict__ sg,
                                                  float* __restrict__ out, int n) {
  const int lane = threadIdx.x & 31;
  const int b = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (b >= (n >> 7)) return;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = acc[b * 128 + j * 32 + lane] * 1.f;
  hv2::fwht128(v[0], v[1], v[2], v[3], lane);
  const float s = 1.f / (1.f + expf(-sg[0]));
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = b * 128 + j * 32 + lane;
    // no contraction across the two original kernels' store boundary
    float o = __fmul_rn(__fmul_rn(v[j], hv2::kRs128), svh[i]);
    o = fmaf(s, ey[i], o);
    out[i] = o;
  }
}

// Fused P=1 routed down_proj (k_q4cp_gemv_gd_topk_h16<10, 2>, blocks 0..dn_blocks-1)
// + shared_expert down_proj (k_ht_gemv<1, float>, blocks dn_blocks..end).
// Both branches run at 256 threads/block and <=4 KiB LDS (zero occupancy loss).
__global__ __launch_bounds__(256) void k_moe_dn_se(
    int dn_blocks, const uint8_t* __restrict__ dn_codes,
    const uint8_t* __restrict__ dn_scales, const float* __restrict__ dn_cb,
    const float* __restrict__ dn_xs, float* __restrict__ dn_out,
    const int* __restrict__ ids, const float* __restrict__ ws,
    uint64_t rows_per, uint64_t dn_cols, uint64_t dn_scale_stride,
    uint64_t x_stride,
    const uint8_t* __restrict__ se_codes, const float* __restrict__ se_suh,
    const float* __restrict__ se_svh, const float* __restrict__ se_x,
    float* __restrict__ se_y, int se_nty, int se_ks, int se_O, int se_K,
    int se_nrows, int se_tpb, int se_tpc, float* __restrict__ zs,
    int* __restrict__ cnt) {
  extern __shared__ float hv2_lds[];
  if ((int)blockIdx.x < dn_blocks) {
    if (threadIdx.x < 16) hv2_lds[threadIdx.x] = dn_cb[threadIdx.x];
    __syncthreads();
    const uint64_t row_pairs = (rows_per + 1) / 2;
    const uint64_t gw = (uint64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (gw >= row_pairs) return;
    const int half = (threadIdx.x & 31) >> 4;
    const int lane = threadIdx.x & 15;
    const uint64_t r = gw * 2 + half;
    if (r >= rows_per) return;
    float acc[10] = {};
#pragma unroll
    for (int s = 0; s < 10; s++) {
      const uint64_t row = (uint64_t)ids[s] * rows_per + r;
      const uint8_t* rc = dn_codes + row * (dn_cols / 2);
      const uint8_t* rs = dn_scales + row * dn_scale_stride;
      const float* x = dn_xs + (size_t)s * x_stride;
      for (uint64_t g = lane; g < dn_cols / 32; g += 16) {
        const uint4 pk = *(const uint4*)(rc + g * 16);
        const float sc = __half2float(*(const __half*)(rs + (g >> 2) * 2));
        const float* xg = x + g * 32;
        float xv[32];
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const float4 t = *(const float4*)(xg + i * 4);
          xv[i * 4] = t.x;
          xv[i * 4 + 1] = t.y;
          xv[i * 4 + 2] = t.z;
          xv[i * 4 + 3] = t.w;
        }
        const uint32_t w[4] = {pk.x, pk.y, pk.z, pk.w};
        float a = 0.f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          uint32_t v = w[i];
#pragma unroll
          for (int j = 0; j < 8; j++) {
            a += hv2_lds[v & 0xf] * xv[i * 8 + j];
            v >>= 4;
          }
        }
        acc[s] += a * sc;
      }
    }
#pragma unroll
    for (int s = 0; s < 10; s++)
      for (int off = 8; off > 0; off >>= 1)
        acc[s] += __shfl_down_sync(~0ull, acc[s], off, 16);
    if (lane == 0) {
      float y = 0.f;
#pragma unroll
      for (int s = 0; s < 10; s++) y += ws[s] * acc[s];
      dn_out[r] = y;
    }
    return;
  }

  float* xh = hv2_lds;
  float* zl = hv2_lds;
  __shared__ int s_last;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int sb = (int)blockIdx.x - dn_blocks;
  const int ty = sb % se_nty, kz = sb / se_nty;
  const int ntx = se_K >> 7;
  const int tx0 = kz * se_tpb;
  const int nt = min(ntx, tx0 + se_tpb) - tx0;

  float acc[8];
#pragma unroll
  for (int q = 0; q < 8; q++) acc[q] = 0.f;
  const int h = lane >> 4;
  const uint8_t* base = se_codes + ((size_t)ty * ntx + tx0) * 8192 + w * 1024 + lane * 4;
  uint32_t nxt[8];
#pragma unroll
  for (int q = 0; q < 8; q++) nxt[q] = *(const uint32_t*)(base + q * 128);
  for (int t = 0; t < nt; t++) {
    const int tc = t % se_tpc;
    if (tc == 0) {
      const int nc = min(se_tpc, nt - t);
      if (t) __syncthreads();
      for (int u = w; u < nc; u += 8) {
        const int col0 = (tx0 + t + u) * 128;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int i = col0 + j * 32 + lane;
          v[j] = se_x[i] * se_suh[i];
        }
        hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
        for (int j = 0; j < 4; j++) xh[u * 128 + j * 32 + lane] = v[j] * hv2::kRs128;
      }
      __syncthreads();
    }
    uint32_t cw[8];
#pragma unroll
    for (int q = 0; q < 8; q++) cw[q] = nxt[q];
    if (t + 1 < nt) {
      const uint8_t* tb = base + (size_t)(t + 1) * 8192;
#pragma unroll
      for (int q = 0; q < 8; q++) nxt[q] = *(const uint32_t*)(tb + q * 128);
    }
    float xv[8];
    const float* xt = xh + tc * 128 + w * 16 + h * 8;
    const float4 a = *(const float4*)xt;
    const float4 b = *(const float4*)(xt + 4);
    xv[0] = a.x; xv[1] = a.y; xv[2] = a.z; xv[3] = a.w;
    xv[4] = b.x; xv[5] = b.y; xv[6] = b.z; xv[7] = b.w;
#pragma unroll
    for (int q = 0; q < 8; q++) {
      const uint32_t cur = cw[q];
      const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
      const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                                 (int)0xfedcba98, false, false);
      const uint32_t prev = (lane & 15) ? rr : xx;
      float wv[8];
#pragma unroll
      for (int e = 0; e < 8; e += 2)
        hv2::ht_val2(__builtin_amdgcn_alignbit(prev, cur, 28 - 4 * e) & 0xffffu,
                     __builtin_amdgcn_alignbit(prev, cur, 24 - 4 * e) & 0xffffu, wv[e], wv[e + 1]);
      float s = acc[q];
#pragma unroll
      for (int e = 0; e < 8; e++) s = fmaf(wv[e], xv[e], s);
      acc[q] = s;
    }
  }
#pragma unroll
  for (int q = 0; q < 8; q++) acc[q] += __shfl_xor(acc[q], 16, 32);
  __syncthreads();
  if (lane < 16)
#pragma unroll
    for (int q = 0; q < 8; q++) hv2_lds[w * 128 + q * 16 + lane] = acc[q];
  __syncthreads();
  if (tid < 128) {
    float s = hv2_lds[tid];
#pragma unroll
    for (int v = 1; v < 8; v++) s += hv2_lds[v * 128 + tid];
    zl[tid] = s;
  }
  __syncthreads();
  if (se_ks > 1) {
    if (tid < 128) zs[(size_t)kz * se_O + ty * 128 + tid] = zl[tid];
    __threadfence();
    __syncthreads();
    if (tid == 0) s_last = atomicAdd(cnt + ty, 1) == se_ks - 1;
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (tid < 128) {
      const size_t o = (size_t)ty * 128 + tid;
      float s = __builtin_nontemporal_load(zs + o);
      for (int k2 = 1; k2 < se_ks; k2++)
        s += __builtin_nontemporal_load(zs + (size_t)k2 * se_O + o);
      zl[tid] = s;
    }
    if (tid == 0) atomicExch(cnt + ty, 0);
    __syncthreads();
  }
  if (w == 0) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = zl[j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = ty * 128 + j * 32 + lane;
      if (r < se_nrows) se_y[r] = v[j] * hv2::kRs128 * se_svh[r];
    }
  }
}
QWENOX_TU_API void launch_k_decode_pf(int gx, int gy, int gz, int nb, int lds, DpfSet s, unsigned* sink,
                               hipStream_t st_) {
  k_decode_pf<<<dim3(gx, gy, gz), nb, lds, st_>>>(s, sink);
}
QWENOX_TU_API void launch_k_hcf_down(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* x, float* part, float* t, int R, int C, int st, int gps, int* cnt,
                               hipStream_t st_) {
  k_hcf_down<<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, x, part, t, R, C, st, gps, cnt);
}
QWENOX_TU_API void launch_k_hcf_down_c10k(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* x, float* part, float* t, int st, int* cnt,
                               hipStream_t st_) {
  k_hcf_down_c10k<<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, x, part, t, st, cnt);
}
QWENOX_TU_API void launch_k_hcf_down_c10k_nsk(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* x, float* t, int st,
                               hipStream_t st_) {
  k_hcf_down_c10k_nsk<<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, x, t, st);
}
QWENOX_TU_API void launch_k_hcf_down_q4(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* x, float* part, float* t, int R, int C, int st4, int gps, int* cnt,
                               hipStream_t st_) {
  k_hcf_down_q4<<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, x, part, t, R, C, st4, gps, cnt);
}
QWENOX_TU_API void launch_k_hcf_upc(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* t, const float* rh, float* xo, int d, int C, int st,
                               hipStream_t st_) {
  k_hcf_upc<<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, t, rh, xo, d, C, st);
}
QWENOX_TU_API void launch_k_hcf_upc_160(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* t, const float* rh, float* xo, int st,
                               hipStream_t st_) {
  k_hcf_upc_160<<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, t, rh, xo, st);
}
QWENOX_TU_API void launch_k_hcf_upc_coal(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* t, const float* rh, float* xo, int st,
                               hipStream_t st_) {
  k_hcf_upc_coal<<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, t, rh, xo, st);
}
QWENOX_TU_API void launch_k_hcf_upc_q4(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* t, const float* rh, float* xo, int st4,
                               hipStream_t st_) {
  k_hcf_upc_q4<<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, t, rh, xo, st4);
}
QWENOX_TU_API void launch_k_hcf_upc_q4_d2048(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* t, const float* rh, float* xo, int st4,
                                     hipStream_t st_) {
  k_hcf_upc_q4_d2048<<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, t, rh, xo, st4);
}
QWENOX_TU_API void launch_k_q8g32_to_q4g64(int gx, int gy, int gz, int nb, int lds, const int8_t* src_q, const __half* src_s, uint8_t* dst, int st4, int R, int C,
                                   hipStream_t st_) {
  k_q8g32_to_q4g64<<<dim3(gx, gy, gz), nb, lds, st_>>>(src_q, src_s, dst, st4, R, C);
}
QWENOX_TU_API void launch_k_router_q8_topk_p1(const int8_t* rq, const float* rsc, const float* x, int cols, float* logits, int* ids, float* ws, int* cnt, VizTap vt,
                                      const float* gu_suh, void* xr, hipStream_t st_,
                                      float* moeacc_zero QWENOX_DEF_ARG(nullptr),
                                      int experts QWENOX_DEF_ARG(256), int topk QWENOX_DEF_ARG(8),
                                      bool xr_f16 QWENOX_DEF_ARG(false)) {
  if (experts == 512 && topk == 10) {
    if (xr_f16)
      k_router_q8_topk_p1<512, 10, true><<<64, 256, 0, st_>>>(
          rq, rsc, x, cols, logits, ids, ws, cnt, vt, gu_suh, xr, moeacc_zero);
    else
      k_router_q8_topk_p1<512, 10, false><<<64, 256, 0, st_>>>(
          rq, rsc, x, cols, logits, ids, ws, cnt, vt, gu_suh, xr, moeacc_zero);
  } else {
    if (xr_f16)
      k_router_q8_topk_p1<256, 8, true><<<32, 256, 0, st_>>>(
          rq, rsc, x, cols, logits, ids, ws, cnt, vt, gu_suh, xr, moeacc_zero);
    else
      k_router_q8_topk_p1<256, 8, false><<<32, 256, 0, st_>>>(
          rq, rsc, x, cols, logits, ids, ws, cnt, vt, gu_suh, xr, moeacc_zero);
  }
}
QWENOX_TU_API void launch_k_router_topk_group_b(const void* rw, const float* rsc,
                                                const float* xb, int cols, int P, float* logits,
                                                int* ids, float* ws, int* cnt, VizTap vt,
                                                const float* gu_suh, void* xr, int* gexp,
                                                int* gn, int* gsl, int* ngrp, hipStream_t st_,
                                                int experts QWENOX_DEF_ARG(256),
                                                int topk QWENOX_DEF_ARG(8),
                                                bool xr_f16 QWENOX_DEF_ARG(true),
                                                bool is_bf16 QWENOX_DEF_ARG(true)) {
#define QWENOX_RTG_DISPATCH(EE, KK, MM, F16, BF)                                             \
  k_router_topk_group_b<EE, KK, MM, F16, BF><<<(BF) ? ((EE) / 2) : ((EE) / 8), 256, 0, st_>>>( \
      rw, rsc, xb, cols, P, logits, ids, ws, cnt, vt, gu_suh, xr, gexp, gn, gsl, ngrp)
  if (experts == 512 && topk == 10) {
    if (is_bf16) {
      if (P <= 4) {
        if (xr_f16) QWENOX_RTG_DISPATCH(512, 10, 4, true, true);
        else QWENOX_RTG_DISPATCH(512, 10, 4, false, true);
      } else {
        if (xr_f16) QWENOX_RTG_DISPATCH(512, 10, 8, true, true);
        else QWENOX_RTG_DISPATCH(512, 10, 8, false, true);
      }
    } else {
      if (P <= 4) {
        if (xr_f16) QWENOX_RTG_DISPATCH(512, 10, 4, true, false);
        else QWENOX_RTG_DISPATCH(512, 10, 4, false, false);
      } else {
        if (xr_f16) QWENOX_RTG_DISPATCH(512, 10, 8, true, false);
        else QWENOX_RTG_DISPATCH(512, 10, 8, false, false);
      }
    }
  } else {
    if (is_bf16) {
      if (P <= 4) {
        if (xr_f16) QWENOX_RTG_DISPATCH(256, 8, 4, true, true);
        else QWENOX_RTG_DISPATCH(256, 8, 4, false, true);
      } else {
        if (xr_f16) QWENOX_RTG_DISPATCH(256, 8, 8, true, true);
        else QWENOX_RTG_DISPATCH(256, 8, 8, false, true);
      }
    } else {
      if (P <= 4) {
        if (xr_f16) QWENOX_RTG_DISPATCH(256, 8, 4, true, false);
        else QWENOX_RTG_DISPATCH(256, 8, 4, false, false);
      } else {
        if (xr_f16) QWENOX_RTG_DISPATCH(256, 8, 8, true, false);
        else QWENOX_RTG_DISPATCH(256, 8, 8, false, false);
      }
    }
  }
#undef QWENOX_RTG_DISPATCH
}
QWENOX_TU_API void launch_k_hcf_q8_d2048_fused(const uint8_t* w_dn, const uint8_t* w_up,
                                       const float* rhat, float* tout, uint64_t* bar,
                                       float* xo, hipStream_t st_) {
  k_hcf_q8_d2048_fused<<<40, 256, 0, st_>>>(w_dn, w_up, rhat, tout, bar, xo);
}
QWENOX_TU_API void launch_k_hcf_wn_q8g64(bool norm, const uint8_t* wq, const float* rh_old,
                                         float* R, const float* y, const float* nw, float* rh_new,
                                         float* w4, float eps, hipStream_t st_,
                                         const float* se_ey QWENOX_DEF_ARG(nullptr),
                                         const float* se_sg QWENOX_DEF_ARG(nullptr)) {
  if (norm)
    k_hcf_wn_q8g64<true><<<4, 1024, 0, st_>>>(wq, rh_old, R, y, nw, rh_new, w4, eps, se_ey, se_sg);
  else
    k_hcf_wn_q8g64<false><<<4, 1024, 0, st_>>>(wq, rh_old, R, y, nw, rh_new, w4, eps, se_ey, se_sg);
}
QWENOX_TU_API void launch_k_hcf_wn_q8g64_d2048(bool norm, const uint8_t* wq, const float* rh_old,
                                               float* R, const float* y, const float* nw,
                                               float* rh_new, float* w4, float eps, hipStream_t st_,
                                               const float* se_ey QWENOX_DEF_ARG(nullptr),
                                               const float* se_sg QWENOX_DEF_ARG(nullptr)) {
  if (norm)
    k_hcf_wn_q8g64_d2048<true><<<4, 1024, 0, st_>>>(wq, rh_old, R, y, nw, rh_new, w4, eps, se_ey,
                                                    se_sg);
  else
    k_hcf_wn_q8g64_d2048<false><<<4, 1024, 0, st_>>>(wq, rh_old, R, y, nw, rh_new, w4, eps, se_ey,
                                                     se_sg);
}
QWENOX_TU_API void launch_k_hcf_down_c10k_q8g64(const uint8_t* wq, const float* x, float* part,
                                                float* t, int* cnt, hipStream_t st_) {
  k_hcf_down_c10k_q8g64<<<dim3(40, 5, 1), 256, 0, st_>>>(wq, x, part, t, cnt);
}
QWENOX_TU_API void launch_k_hcf_down_c8k_q8g64(const uint8_t* wq, const float* x, float* part,
                                               float* t, int* cnt, hipStream_t st_) {
  k_hcf_down_c8k_q8g64<<<dim3(32, 4, 1), 256, 0, st_>>>(wq, x, part, t, cnt);
}
QWENOX_TU_API void launch_k_hcf_upc_160_q8g64(const uint8_t* wq, const float* t, const float* rh,
                                              float* xo, hipStream_t st_) {
  k_hcf_upc_160_q8g64<<<320, 160, 0, st_>>>(wq, t, rh, xo);
}
QWENOX_TU_API void launch_k_hcf_upc_128_q8g64(const uint8_t* wq, const float* t, const float* rh,
                                              float* xo, hipStream_t st_) {
  k_hcf_upc_128_q8g64<<<256, 128, 0, st_>>>(wq, t, rh, xo);
}
QWENOX_TU_API void launch_k_hcf_wn_v2(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, int C, int st, int gps, int ns, const float* rh_old, float* R, const float* y, const float* nw, float* rh_new, float* w4, int d, float eps,
                               hipStream_t st_) {
  k_hcf_wn<false><<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, C, st, gps, ns, rh_old, R, y, nw, rh_new, w4, d, eps);
}
QWENOX_TU_API void launch_k_hcf_wn_v1(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, int C, int st, int gps, int ns, const float* rh_old, float* R, const float* y, const float* nw, float* rh_new, float* w4, int d, float eps,
                               hipStream_t st_) {
  k_hcf_wn<true><<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, C, st, gps, ns, rh_old, R, y, nw, rh_new, w4, d, eps);
}
QWENOX_TU_API void launch_k_hcf_wn_moe_v2(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, int C, int st, int gps, int ns, const float* rh_old, float* R, const float* moe_acc, const float* dn_svh, const float* se_ey, const float* se_sg, const float* nw, float* rh_new, float* w4, int d, float eps,
                               hipStream_t st_) {
  k_hcf_wn_moe<false><<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, C, st, gps, ns, rh_old, R, moe_acc, dn_svh, se_ey, se_sg, nw, rh_new, w4, d, eps);
}
QWENOX_TU_API void launch_k_hcf_wn_moe_v1(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, int C, int st, int gps, int ns, const float* rh_old, float* R, const float* moe_acc, const float* dn_svh, const float* se_ey, const float* se_sg, const float* nw, float* rh_new, float* w4, int d, float eps,
                               hipStream_t st_) {
  k_hcf_wn_moe<true><<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, C, st, gps, ns, rh_old, R, moe_acc, dn_svh, se_ey, se_sg, nw, rh_new, w4, d, eps);
}
QWENOX_TU_API void launch_k_ht_deq_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K,
                               hipStream_t st_) {
  k_ht_deq_bf16<0><<<dim3(gx, gy, gz), nb, lds, st_>>>(codes, suh, svh, out, K);
}
QWENOX_TU_API void launch_k_ht_deq_bf16_h(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K,
                               hipStream_t st_) {
  k_ht_deq_bf16_h<0><<<dim3(gx, gy, gz), nb, lds, st_>>>(codes, suh, svh, out, K);
}
QWENOX_TU_API void launch_k_ht4r_deq_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K,
                               hipStream_t st_) {
  k_ht_deq_bf16<1><<<dim3(gx, gy, gz), nb, lds, st_>>>(codes, suh, svh, out, K);
}
QWENOX_TU_API void launch_k_ht4r_deq_bf16_h(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K,
                               hipStream_t st_) {
  k_ht_deq_bf16_h<1><<<dim3(gx, gy, gz), nb, lds, st_>>>(codes, suh, svh, out, K);
}
QWENOX_TU_API void launch_k_ht4n_deq_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K,
                               hipStream_t st_) {
  k_ht_deq_bf16<2><<<dim3(gx, gy, gz), nb, lds, st_>>>(codes, suh, svh, out, K);
}
QWENOX_TU_API void launch_k_ht4n_deq_bf16_h(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K,
                               hipStream_t st_) {
  k_ht_deq_bf16_h<2><<<dim3(gx, gy, gz), nb, lds, st_>>>(codes, suh, svh, out, K);
}
QWENOX_TU_API void launch_k_i4r_mid(int gx, int gy, int gz, int nb, int lds, const float* guv, uint64_t gs, void* out, uint64_t os, const float* svh_gu, const float* suh_dn, int mid, int n_routed, const float* se_guv, float* se_hid, int se_mid,
                               hipStream_t st_) {
  k_i4r_mid<float, false><<<dim3(gx, gy, gz), nb, lds, st_>>>(guv, gs, out, os, svh_gu, suh_dn, mid, n_routed, se_guv, se_hid, se_mid);
}
QWENOX_TU_API void launch_k_moe_dn_se(int gx, int gy, int gz, int nb, int lds, int dn_blocks, const uint8_t* dn_codes, const uint8_t* dn_scales, const float* dn_cb, const float* dn_xs, float* dn_out, const int* ids, const float* ws, uint64_t rows_per, uint64_t dn_cols, uint64_t dn_scale_stride, uint64_t x_stride, const uint8_t* se_codes, const float* se_suh, const float* se_svh, const float* se_x, float* se_y, int se_nty, int se_ks, int se_O, int se_K, int se_nrows, int se_tpb, int se_tpc, float* zs, int* cnt,
                               hipStream_t st_) {
  k_moe_dn_se<<<dim3(gx, gy, gz), nb, lds, st_>>>(dn_blocks, dn_codes, dn_scales, dn_cb, dn_xs, dn_out, ids, ws, rows_per, dn_cols, dn_scale_stride, x_stride, se_codes, se_suh, se_svh, se_x, se_y, se_nty, se_ks, se_O, se_K, se_nrows, se_tpb, se_tpc, zs, cnt);
}
QWENOX_TU_API void launch_k_moe_post(int gx, int gy, int gz, int nb, int lds, const float* acc, const float* svh, const float* ey, const float* sg, float* out, int n,
                               hipStream_t st_) {
  k_moe_post<<<dim3(gx, gy, gz), nb, lds, st_>>>(acc, svh, ey, sg, out, n);
}
QWENOX_TU_API void launch_k_moe_pre(int gx, int gy, int gz, int nb, int lds, const uint16_t* rw, const float* x, int cols, float* logits, const float* suh, float* xr, int n, int* ids, float* ws, int* cnt, VizTap vt, const uint16_t* seg_w, float* seg_out, bool seg_rowfast, const uint8_t* seg_q4c, const uint8_t* seg_q4s, const float* seg_q4cb,
                               hipStream_t st_) {
  k_moe_pre<<<dim3(gx, gy, gz), nb, lds, st_>>>(rw, x, cols, logits, suh, xr, n, ids, ws, cnt, vt, seg_w, seg_out, seg_rowfast, seg_q4c, seg_q4s, seg_q4cb);
}
QWENOX_TU_API void launch_k_moe_pre_segu_v2(int gx, int gy, int gz, int nb, int lds, const uint16_t* rw, const float* x, int cols, float* logits, const float* gu_suh, float* xr, int n, int* ids, float* ws, int* rt_cnt, VizTap vt, const uint8_t* seg_data, float* seg_out, int se_nty, int se_nty0, int se_tpb, int se_tpc, const uint8_t* sg_codes, const float* sg_suh, const float* sg_svh, float* sg_y, int sg_nrows, const uint8_t* su_codes, const float* su_suh, const float* su_svh, float* su_y, int su_nrows, float* ht_zs, int* ht_cnt, const int8_t* rw_q8, const float* rw_sc,
                               hipStream_t st_) {
  k_moe_pre_segu<false><<<dim3(gx, gy, gz), nb, lds, st_>>>(rw, x, cols, logits, gu_suh, xr, n, ids, ws, rt_cnt, vt, seg_data, seg_out, se_nty, se_nty0, se_tpb, se_tpc, sg_codes, sg_suh, sg_svh, sg_y, sg_nrows, su_codes, su_suh, su_svh, su_y, su_nrows, ht_zs, ht_cnt, rw_q8, rw_sc);
}
QWENOX_TU_API void launch_k_moe_pre_segu_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* rw, const float* x, int cols, float* logits, const float* gu_suh, float* xr, int n, int* ids, float* ws, int* rt_cnt, VizTap vt, const uint8_t* seg_data, float* seg_out, int se_nty, int se_nty0, int se_tpb, int se_tpc, const uint8_t* sg_codes, const float* sg_suh, const float* sg_svh, float* sg_y, int sg_nrows, const uint8_t* su_codes, const float* su_suh, const float* su_svh, float* su_y, int su_nrows, float* ht_zs, int* ht_cnt, const int8_t* rw_q8, const float* rw_sc,
                               hipStream_t st_) {
  k_moe_pre_segu<true><<<dim3(gx, gy, gz), nb, lds, st_>>>(rw, x, cols, logits, gu_suh, xr, n, ids, ws, rt_cnt, vt, seg_data, seg_out, se_nty, se_nty0, se_tpb, se_tpc, sg_codes, sg_suh, sg_svh, sg_y, sg_nrows, su_codes, su_suh, su_svh, su_y, su_nrows, ht_zs, ht_cnt, rw_q8, rw_sc);
}
QWENOX_TU_API void launch_k_q6g64_deq_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, uint16_t* out, int R, int C, int st,
                               hipStream_t st_) {
  k_q6g64_deq_bf16<<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, out, R, C, st);
}
QWENOX_TU_API void launch_k_q6g64_deq_bf16_c8(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, uint16_t* out, int R, int C, int st,
                               hipStream_t st_) {
  k_q6g64_deq_bf16_c8<<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, out, R, C, st);
}
QWENOX_TU_API void launch_k_q6g64_to_q4g64(int gx, int gy, int gz, int nb, int lds, const uint8_t* src, int st6, uint8_t* dst, int st4, int R, int C,
                               hipStream_t st_) {
  k_q6g64_to_q4g64<<<dim3(gx, gy, gz), nb, lds, st_>>>(src, st6, dst, st4, R, C);
}
QWENOX_TU_API void launch_k_q6g64_wred(int gx, int gy, int gz, int nb, int lds, const float* part, float* y, uint64_t ys, int R, int ns, int P,
                               hipStream_t st_) {
  k_q6g64_wred<<<dim3(gx, gy, gz), nb, lds, st_>>>(part, y, ys, R, ns, P);
}
QWENOX_TU_API void launch_k_quant_bf16_to_q8row(int gx, int gy, int gz, int nb, int lds, const uint16_t* src, int8_t* dst, float* rscale, int rows, int cols,
                               hipStream_t st_) {
  k_quant_bf16_to_q8row<<<dim3(gx, gy, gz), nb, lds, st_>>>(src, dst, rscale, rows, cols);
}
QWENOX_TU_API void launch_k_router_q8_gemm_b_v2(int gx, int gy, int gz, int nb, int lds, const int8_t* wq, const float* wsc, const float* xb, float* out, int cols, int P,
                               hipStream_t st_) {
  k_router_q8_gemm_b<16><<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, wsc, xb, out, cols, P);
}
QWENOX_TU_API void launch_k_router_q8_gemm_b_v1(int gx, int gy, int gz, int nb, int lds, const int8_t* wq, const float* wsc, const float* xb, float* out, int cols, int P,
                               hipStream_t st_) {
  k_router_q8_gemm_b<8><<<dim3(gx, gy, gz), nb, lds, st_>>>(wq, wsc, xb, out, cols, P);
}
QWENOX_TU_API void launch_k_v2_reduce_rot_v4(int gx, int gy, int gz, int nb, int lds, const __half* pairs, const int* pairids, const float* pw, const float* svh, const float* ey, const float* sg, float* out, int P, int d,
                               hipStream_t st_, int kpt QWENOX_DEF_ARG(10)) {
  if (kpt == 8)
    k_v2_reduce_rot<8, __half, float, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, out, P, d);
  else
    k_v2_reduce_rot<10, __half, float, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, out, P, d);
}
QWENOX_TU_API void launch_k_v2_reduce_rot_v3(int gx, int gy, int gz, int nb, int lds, const __half* pairs, const int* pairids, const float* pw, const float* svh, const float* ey, const float* sg, uint16_t* out, int P, int d,
                               hipStream_t st_, int kpt QWENOX_DEF_ARG(10)) {
  if (kpt == 8)
    k_v2_reduce_rot<8, __half, float, uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, out, P, d);
  else
    k_v2_reduce_rot<10, __half, float, uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, out, P, d);
}
QWENOX_TU_API void launch_k_v2_reduce_rot_v2(int gx, int gy, int gz, int nb, int lds, const __half* pairs, const int* pairids, const float* pw, const float* svh, const uint16_t* ey, const float* sg, float* out, int P, int d,
                               hipStream_t st_, int kpt QWENOX_DEF_ARG(10)) {
  if (kpt == 8)
    k_v2_reduce_rot<8, __half, uint16_t, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, out, P, d);
  else
    k_v2_reduce_rot<10, __half, uint16_t, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, out, P, d);
}
QWENOX_TU_API void launch_k_v2_reduce_rot_v1(int gx, int gy, int gz, int nb, int lds, const __half* pairs, const int* pairids, const float* pw, const float* svh, const uint16_t* ey, const float* sg, uint16_t* out, int P, int d,
                               hipStream_t st_, int kpt QWENOX_DEF_ARG(10)) {
  if (kpt == 8)
    k_v2_reduce_rot<8, __half, uint16_t, uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, out, P, d);
  else
    k_v2_reduce_rot<10, __half, uint16_t, uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, out, P, d);
}
QWENOX_TU_API void launch_k_v2_reduce_rot_v5(int gx, int gy, int gz, int nb, int lds, const float* pairs, const int* pairids, const float* pw, const float* svh, const float* ey, const float* sg, float* out, int P, int d,
                               hipStream_t st_, int kpt QWENOX_DEF_ARG(10)) {
  if (kpt == 8)
    k_v2_reduce_rot<8, float, float, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, out, P, d);
  else
    k_v2_reduce_rot<10, float, float, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, out, P, d);
}
QWENOX_TU_API void launch_k_v2_reduce_rot_hc_v1(int gx, int gy, int gz, int nb, int lds, const __half* pairs, const int* pairids, const float* pw, const float* svh, const float* ey, const float* sg, const float* w4, uint16_t* R, int P, int d,
                               hipStream_t st_, int kpt QWENOX_DEF_ARG(10)) {
  if (kpt == 8)
    k_v2_reduce_rot_hc<8, __half><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, w4, R, P, d);
  else
    k_v2_reduce_rot_hc<10, __half><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, w4, R, P, d);
}
QWENOX_TU_API void launch_k_v2_reduce_rot_hc_v2(int gx, int gy, int gz, int nb, int lds, const float* pairs, const int* pairids, const float* pw, const float* svh, const float* ey, const float* sg, const float* w4, uint16_t* R, int P, int d,
                               hipStream_t st_, int kpt QWENOX_DEF_ARG(10)) {
  if (kpt == 8)
    k_v2_reduce_rot_hc<8, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, w4, R, P, d);
  else
    k_v2_reduce_rot_hc<10, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, pairids, pw, svh, ey, sg, w4, R, P, d);
}
QWENOX_TU_API void launch_k_v2_rot_v2(int gx, int gy, int gz, int nb, int lds, const float* x, uint64_t xs, void* y, uint64_t ys, const float* pre, const float* post, int n, int P,
                               hipStream_t st_) {
  k_v2_rot<float, false><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, xs, y, ys, pre, post, n, P);
}
QWENOX_TU_API void launch_k_v2_rot_v1(int gx, int gy, int gz, int nb, int lds, const float* x, uint64_t xs, void* y, uint64_t ys, const float* pre, const float* post, int n, int P,
                               hipStream_t st_) {
  k_v2_rot<float, true><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, xs, y, ys, pre, post, n, P);
}
QWENOX_TU_API void launch_k_v2_rot_v3(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, uint64_t xs, void* y, uint64_t ys, const float* pre, const float* post, int n, int P,
                               hipStream_t st_) {
  k_v2_rot<uint16_t, true><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, xs, y, ys, pre, post, n, P);
}
QWENOX_TU_API void launch_k_v2_rot_a4_v2(int gx, int gy, int gz, int nb, int lds, const float* x, uint64_t xs, uint8_t* q, float* s, const float* pre, int n, int P,
                               hipStream_t st_) {
  k_v2_rot_a4<float><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, xs, q, s, pre, n, P);
}
QWENOX_TU_API void launch_k_v2_rot_a4_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, uint64_t xs, uint8_t* q, float* s, const float* pre, int n, int P,
                               hipStream_t st_) {
  k_v2_rot_a4<uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, xs, q, s, pre, n, P);
}
QWENOX_TU_API void launch_k_v2_wsum_rot_sg(int gx, int gy, int gz, int nb, int lds, const float* pairs, const float* ws, const float* svh, const float* ey, const float* sg, float* out, int P, int d, int id_stride,
                               hipStream_t st_, int kpt QWENOX_DEF_ARG(10)) {
  if (kpt == 8)
    k_v2_wsum_rot_sg<8><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, ws, svh, ey, sg, out, P, d, id_stride);
  else
    k_v2_wsum_rot_sg<10><<<dim3(gx, gy, gz), nb, lds, st_>>>(pairs, ws, svh, ey, sg, out, P, d, id_stride);
}
QWENOX_TU_API void launch_k_vhc_fused_v2(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R_res, const float* y_in, const float* hw, const uint16_t* winj, float* pout, float eps, const uint8_t* w_dn, int st_dn, const uint8_t* w_up, int st_up, uint16_t* rhat, float* part, float* tout, int* cnt, uint64_t* bar, int P, float* xo, uint16_t* xo16,
                               hipStream_t st_) {
  k_vhc_fused<0, false><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R_res, y_in, hw, winj, pout, eps, w_dn, st_dn, w_up, st_up, rhat, part, tout, cnt, bar, P, xo, xo16);
}
QWENOX_TU_API void launch_k_vhc_fused_v4(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R_res, const float* y_in, const float* hw, const uint16_t* winj, float* pout, float eps, const uint8_t* w_dn, int st_dn, const uint8_t* w_up, int st_up, uint16_t* rhat, float* part, float* tout, int* cnt, uint64_t* bar, int P, float* xo, uint16_t* xo16,
                               hipStream_t st_) {
  k_vhc_fused<0, true><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R_res, y_in, hw, winj, pout, eps, w_dn, st_dn, w_up, st_up, rhat, part, tout, cnt, bar, P, xo, xo16);
}
QWENOX_TU_API void launch_k_vhc_fused_v1(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R_res, const float* y_in, const float* hw, const uint16_t* winj, float* pout, float eps, const uint8_t* w_dn, int st_dn, const uint8_t* w_up, int st_up, uint16_t* rhat, float* part, float* tout, int* cnt, uint64_t* bar, int P, float* xo, uint16_t* xo16,
                               hipStream_t st_) {
  k_vhc_fused<4, false><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R_res, y_in, hw, winj, pout, eps, w_dn, st_dn, w_up, st_up, rhat, part, tout, cnt, bar, P, xo, xo16);
}
QWENOX_TU_API void launch_k_vhc_fused_v3(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R_res, const float* y_in, const float* hw, const uint16_t* winj, float* pout, float eps, const uint8_t* w_dn, int st_dn, const uint8_t* w_up, int st_up, uint16_t* rhat, float* part, float* tout, int* cnt, uint64_t* bar, int P, float* xo, uint16_t* xo16,
                               hipStream_t st_) {
  k_vhc_fused<4, true><<<dim3(gx, gy, gz), nb, lds, st_>>>(pfull, pin, R_res, y_in, hw, winj, pout, eps, w_dn, st_dn, w_up, st_up, rhat, part, tout, cnt, bar, P, xo, xo16);
}
QWENOX_TU_API void launch_k_vhc_q8g64_d2560_2k(bool do_scat, int P,
                                               const float* pfull, const float* pin,
                                               uint16_t* R_res, const float* y_in,
                                               const float* hw, const uint16_t* winj,
                                               float* pout, float eps,
                                               const uint8_t* w_dn, const uint8_t* w_up,
                                               uint16_t* rhat, float* part, float* tout, int* cnt,
                                               float* xo, uint16_t* xo16, hipStream_t st_) {
  const dim3 gdn(20, 4);
  for (int off = 0; off < P; off += 8) {
    const int pn = (P - off < 8) ? (P - off) : 8;
    const float* pf = pfull ? pfull + (size_t)off * 4 : nullptr;
    const float* pi = pin ? pin + (size_t)off * 16 : nullptr;
    uint16_t* Rr = R_res ? R_res + (size_t)off * 4 * 2560 : nullptr;
    const float* yi = y_in ? y_in + (size_t)off * 2560 : nullptr;
    float* po = pout ? pout + (size_t)off * 16 : nullptr;
    uint16_t* rh = rhat + (size_t)off * 4 * 2560;
    float* to = tout + (size_t)off * 320;
    float* xout = xo + (size_t)off * 2560;
    uint16_t* xout16 = xo16 + (size_t)off * 2560;
    if (do_scat) {
      if (pn <= 4) {
        k_vhc_q8g64_2k_dn<4, true, 2560><<<gdn, 256, 0, st_>>>(pf, pi, Rr, yi, hw, winj, po, eps,
                                                               w_dn, rh, part, to, cnt, pn);
        k_vhc_q8g64_2k_up<4, true, 2560><<<80, 256, 0, st_>>>(pf, pi, Rr, yi, w_up, to,
                                                              rh, xout, xout16, pn);
      } else {
        k_vhc_q8g64_2k_dn<8, true, 2560><<<gdn, 256, 0, st_>>>(pf, pi, Rr, yi, hw, winj, po, eps,
                                                               w_dn, rh, part, to, cnt, pn);
        k_vhc_q8g64_2k_up<8, true, 2560><<<80, 256, 0, st_>>>(pf, pi, Rr, yi, w_up, to,
                                                              rh, xout, xout16, pn);
      }
    } else {
      if (pn <= 4) {
        k_vhc_q8g64_2k_dn<4, false, 2560><<<gdn, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                nullptr, nullptr, 0.f, w_dn, rh,
                                                                part, to, cnt, pn);
        k_vhc_q8g64_2k_up<4, false, 2560><<<80, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, w_up,
                                                               to, rh, xout, xout16, pn);
      } else {
        k_vhc_q8g64_2k_dn<8, false, 2560><<<gdn, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                nullptr, nullptr, 0.f, w_dn, rh,
                                                                part, to, cnt, pn);
        k_vhc_q8g64_2k_up<8, false, 2560><<<80, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, w_up,
                                                               to, rh, xout, xout16, pn);
      }
    }
  }
}
QWENOX_TU_API void launch_k_vhc_q8g64_d2048_2k(bool do_scat, int P,
                                               const float* pfull, const float* pin,
                                               uint16_t* R_res, const float* y_in,
                                               const float* hw, const uint16_t* winj,
                                               float* pout, float eps,
                                               const uint8_t* w_dn, const uint8_t* w_up,
                                               uint16_t* rhat, float* part, float* tout, int* cnt,
                                               float* xo, uint16_t* xo16, hipStream_t st_,
                                               bool mp_on QWENOX_DEF_ARG(true)) {
  const dim3 gdn(16, 4);
  if (!do_scat && mp_on && P > 14 && P <= 48) {
    if (P <= 32) {
      k_vhc_q8g64_2k_dn_mp<2, 2048><<<gdn, 256, 0, st_>>>(w_dn, rhat, part, tout, cnt, P);
      k_vhc_q8g64_2k_up_mp<2, 2048><<<128, 256, 0, st_>>>(w_up, tout, rhat, xo, xo16, P);
    } else {
      k_vhc_q8g64_2k_dn_mp<3, 2048><<<gdn, 256, 0, st_>>>(w_dn, rhat, part, tout, cnt, P);
      k_vhc_q8g64_2k_up_mp<3, 2048><<<128, 256, 0, st_>>>(w_up, tout, rhat, xo, xo16, P);
    }
    return;
  }
  for (int off = 0; off < P; off += 14) {
    const int pn = (P - off < 14) ? (P - off) : 14;
    const float* pf = pfull ? pfull + (size_t)off * 4 : nullptr;
    const float* pi = pin ? pin + (size_t)off * 16 : nullptr;
    uint16_t* Rr = R_res ? R_res + (size_t)off * 4 * 2048 : nullptr;
    const float* yi = y_in ? y_in + (size_t)off * 2048 : nullptr;
    float* po = pout ? pout + (size_t)off * 16 : nullptr;
    uint16_t* rh = rhat + (size_t)off * 4 * 2048;
    float* to = tout + (size_t)off * 256;
    float* xout = xo + (size_t)off * 2048;
    uint16_t* xout16 = xo16 + (size_t)off * 2048;
    if (do_scat) {
      if (pn <= 4) {
        k_vhc_q8g64_2k_dn<4, true, 2048><<<gdn, 256, 0, st_>>>(pf, pi, Rr, yi, hw, winj, po, eps,
                                                               w_dn, rh, part, to, cnt, pn);
        k_vhc_q8g64_2k_up<4, true, 2048><<<64, 256, 0, st_>>>(pf, pi, Rr, yi, w_up, to,
                                                              rh, xout, xout16, pn);
      } else if (pn <= 8) {
        k_vhc_q8g64_2k_dn<8, true, 2048><<<gdn, 256, 0, st_>>>(pf, pi, Rr, yi, hw, winj, po, eps,
                                                               w_dn, rh, part, to, cnt, pn);
        k_vhc_q8g64_2k_up<8, true, 2048><<<64, 256, 0, st_>>>(pf, pi, Rr, yi, w_up, to,
                                                              rh, xout, xout16, pn);
      } else {
        k_vhc_q8g64_2k_dn<14, true, 2048><<<gdn, 256, 0, st_>>>(pf, pi, Rr, yi, hw, winj, po, eps,
                                                                w_dn, rh, part, to, cnt, pn);
        k_vhc_q8g64_2k_up<14, true, 2048><<<64, 256, 0, st_>>>(pf, pi, Rr, yi, w_up, to,
                                                               rh, xout, xout16, pn);
      }
    } else {
      if (pn <= 4) {
        k_vhc_q8g64_2k_dn<4, false, 2048><<<gdn, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                nullptr, nullptr, 0.f, w_dn, rh,
                                                                part, to, cnt, pn);
        k_vhc_q8g64_2k_up<4, false, 2048><<<64, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, w_up,
                                                               to, rh, xout, xout16, pn);
      } else if (pn <= 8) {
        k_vhc_q8g64_2k_dn<8, false, 2048><<<gdn, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                nullptr, nullptr, 0.f, w_dn, rh,
                                                                part, to, cnt, pn);
        k_vhc_q8g64_2k_up<8, false, 2048><<<64, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, w_up,
                                                               to, rh, xout, xout16, pn);
      } else {
        k_vhc_q8g64_2k_dn<14, false, 2048><<<gdn, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                                 nullptr, nullptr, 0.f, w_dn, rh,
                                                                 part, to, cnt, pn);
        k_vhc_q8g64_2k_up<14, false, 2048><<<64, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, w_up,
                                                                to, rh, xout, xout16, pn);
      }
    }
  }
}
QWENOX_TU_API void launch_k_vhc_q6_d2560_2k(bool do_scat, int P,
                                            const float* pfull, const float* pin,
                                            uint16_t* R_res, const float* y_in,
                                            const float* hw, const uint16_t* winj,
                                            float* pout, float eps,
                                            const uint8_t* w_dn, int st_dn,
                                            const uint8_t* w_up, int st_up,
                                            uint16_t* rhat, float* part, float* tout, int* cnt,
                                            float* xo, uint16_t* xo16, hipStream_t st_) {
  const dim3 gdn(20, 4);
  if (do_scat) {
    if (P <= 4) {
      k_vhc_q6_2k_dn<4, true><<<gdn, 256, 0, st_>>>(pfull, pin, R_res, y_in, hw, winj, pout, eps,
                                                    w_dn, st_dn, rhat, part, tout, cnt, P);
      k_vhc_q6_2k_up<4, true><<<80, 256, 0, st_>>>(pfull, pin, R_res, y_in, w_up, st_up, tout,
                                                   rhat, xo, xo16, P);
    } else {
      k_vhc_q6_2k_dn<8, true><<<gdn, 256, 0, st_>>>(pfull, pin, R_res, y_in, hw, winj, pout, eps,
                                                    w_dn, st_dn, rhat, part, tout, cnt, P);
      k_vhc_q6_2k_up<8, true><<<80, 256, 0, st_>>>(pfull, pin, R_res, y_in, w_up, st_up, tout,
                                                   rhat, xo, xo16, P);
    }
  } else {
    if (P <= 4) {
      k_vhc_q6_2k_dn<4, false><<<gdn, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                     nullptr, nullptr, 0.f, w_dn, st_dn, rhat,
                                                     part, tout, cnt, P);
      k_vhc_q6_2k_up<4, false><<<80, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, w_up,
                                                    st_up, tout, rhat, xo, xo16, P);
    } else {
      k_vhc_q6_2k_dn<8, false><<<gdn, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                     nullptr, nullptr, 0.f, w_dn, st_dn, rhat,
                                                     part, tout, cnt, P);
      k_vhc_q6_2k_up<8, false><<<80, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, w_up,
                                                    st_up, tout, rhat, xo, xo16, P);
    }
  }
}
QWENOX_TU_API void launch_k_vhc_q8_d2560_2k(bool do_scat, int P,
                                            const float* pfull, const float* pin,
                                            uint16_t* R_res, const float* y_in,
                                            const float* hw, const uint16_t* winj,
                                            float* pout, float eps,
                                            const uint8_t* w_dn, const uint8_t* w_up,
                                            uint16_t* rhat, float* part, float* tout, int* cnt,
                                            float* xo, uint16_t* xo16, hipStream_t st_) {
  const dim3 gdn(20, 4);
  if (do_scat) {
    if (P <= 4) {
      k_vhc_q8_2k_dn<4, true><<<gdn, 256, 0, st_>>>(pfull, pin, R_res, y_in, hw, winj, pout, eps,
                                                    w_dn, rhat, part, tout, cnt, P);
      k_vhc_q8_2k_up<4, true><<<80, 256, 0, st_>>>(pfull, pin, R_res, y_in, w_up, tout, rhat, xo,
                                                   xo16, P);
    } else {
      k_vhc_q8_2k_dn<8, true><<<gdn, 256, 0, st_>>>(pfull, pin, R_res, y_in, hw, winj, pout, eps,
                                                    w_dn, rhat, part, tout, cnt, P);
      k_vhc_q8_2k_up<8, true><<<80, 256, 0, st_>>>(pfull, pin, R_res, y_in, w_up, tout, rhat, xo,
                                                   xo16, P);
    }
  } else {
    if (P <= 4) {
      k_vhc_q8_2k_dn<4, false><<<gdn, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                     nullptr, nullptr, 0.f, w_dn, rhat, part,
                                                     tout, cnt, P);
      k_vhc_q8_2k_up<4, false><<<80, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, w_up,
                                                    tout, rhat, xo, xo16, P);
    } else {
      k_vhc_q8_2k_dn<8, false><<<gdn, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, nullptr,
                                                     nullptr, nullptr, 0.f, w_dn, rhat, part,
                                                     tout, cnt, P);
      k_vhc_q8_2k_up<8, false><<<80, 256, 0, st_>>>(nullptr, nullptr, nullptr, nullptr, w_up,
                                                    tout, rhat, xo, xo16, P);
    }
  }
}
QWENOX_TU_API void vhc_dn_wmma_st(bool q4, const uint8_t* w, const uint16_t* x, uint64_t xs,
                                  float* part, int R, int C, int st, int gps, int P, float* tout,
                                  int* cnt, hipStream_t st_) {
  const dim3 grid((unsigned)(R / 16), 3);
#define QWENOX_VDN(KERN, NPT, XP)                                                            \
  KERN<NPT, 1, 8, uint16_t, 1, XP><<<grid, 256, 0, st_>>>(w, x, xs, part, R, C, st, gps, P,  \
                                                          tout, cnt, nullptr, 0, nullptr, nullptr)
  if (q4) {
    if (P <= 4) QWENOX_VDN(k_vhc_q4_wmma, 1, 4);
    else if (P <= 16) QWENOX_VDN(k_vhc_q4_wmma, 1, 0);
    else if (P <= 32) QWENOX_VDN(k_vhc_q4_wmma, 2, 0);
    else QWENOX_VDN(k_vhc_q4_wmma, 3, 0);
  } else {
    if (P <= 4) QWENOX_VDN(k_vhc_wmma, 1, 4);
    else if (P <= 16) QWENOX_VDN(k_vhc_wmma, 1, 0);
    else if (P <= 32) QWENOX_VDN(k_vhc_wmma, 2, 0);
    else QWENOX_VDN(k_vhc_wmma, 3, 0);
  }
#undef QWENOX_VDN
}
QWENOX_TU_API void vhc_up_wmma_st(bool q4, const uint8_t* w, const float* x, uint64_t xs, int R,
                                  int C, int st, int gps, int P, const uint16_t* rhat, int dd,
                                  float* xo, uint16_t* xo16, hipStream_t st_) {
  const dim3 grid((unsigned)(dd / 16), 1);
#define QWENOX_VUP(KERN, NPT, XP)                                                            \
  KERN<NPT, 4, 2, float, 2, XP><<<grid, 256, 0, st_>>>(w, x, xs, nullptr, R, C, st, gps, P,  \
                                                       nullptr, nullptr, rhat, dd, xo, xo16)
  if (q4) {
    if (P <= 16) QWENOX_VUP(k_vhc_q4_wmma, 1, 16);
    else if (P <= 32) QWENOX_VUP(k_vhc_q4_wmma, 2, 0);
    else QWENOX_VUP(k_vhc_q4_wmma, 3, 0);
  } else {
    if (P <= 16) QWENOX_VUP(k_vhc_wmma, 1, 16);
    else if (P <= 32) QWENOX_VUP(k_vhc_wmma, 2, 0);
    else QWENOX_VUP(k_vhc_wmma, 3, 0);
  }
#undef QWENOX_VUP
}
QWENOX_TU_API void vhc_dn_q8_wmma_st(const uint8_t* w, const uint16_t* x, uint64_t xs,
                                     float* part, int R, int C, int gps, int P, float* tout,
                                     int* cnt, hipStream_t st_) {
  const dim3 grid((unsigned)(R / 16), 3);
#define QWENOX_VDN_Q8(NPT, XP)                                                                  \
  k_vhc_q8_wmma<NPT, 1, 8, uint16_t, 1, XP><<<grid, 256, 0, st_>>>(                             \
      w, x, xs, part, R, C, gps, P, tout, cnt, nullptr, 0, nullptr, nullptr)
  if (P <= 4) QWENOX_VDN_Q8(1, 4);
  else if (P <= 16) QWENOX_VDN_Q8(1, 0);
  else if (P <= 32) QWENOX_VDN_Q8(2, 0);
  else QWENOX_VDN_Q8(3, 0);
#undef QWENOX_VDN_Q8
}
QWENOX_TU_API void vhc_up_q8_wmma_st(const uint8_t* w, const float* x, uint64_t xs, int R,
                                     int C, int gps, int P, const uint16_t* rhat, int dd,
                                     float* xo, uint16_t* xo16, hipStream_t st_) {
  const dim3 grid((unsigned)(dd / 16), 1);
#define QWENOX_VUP_Q8(NPT, XP)                                                                  \
  k_vhc_q8_wmma<NPT, 4, 2, float, 2, XP><<<grid, 256, 0, st_>>>(                                \
      w, x, xs, nullptr, R, C, gps, P, nullptr, nullptr, rhat, dd, xo, xo16)
  if (P <= 16) QWENOX_VUP_Q8(1, 16);
  else if (P <= 32) QWENOX_VUP_Q8(2, 0);
  else QWENOX_VUP_Q8(3, 0);
#undef QWENOX_VUP_Q8
}
QWENOX_TU_API int vhc_fused_occupancy(int xp_dn, bool do_scat) {
  int n = 0;
  hipError_t e;
  if (xp_dn == 4)
    e = do_scat ? hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_vhc_fused<4, true>, 256, 0)
                : hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_vhc_fused<4, false>, 256, 0);
  else
    e = do_scat ? hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_vhc_fused<0, true>, 256, 0)
                : hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_vhc_fused<0, false>, 256, 0);
  return e == hipSuccess ? n : 0;
}

QWENOX_TU_API int vhc_q8_d2048_occupancy(int P, bool do_scat) {
  int n = 0;
  hipError_t e = hipErrorInvalidValue;
#define QWENOX_VHCQ8_OCC(PP)                                                                   \
  case PP:                                                                                     \
    e = do_scat                                                                                \
            ? hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_vhc_q8_d2048_fused<PP, true>, \
                                                           256, 0)                             \
            : hipOccupancyMaxActiveBlocksPerMultiprocessor(&n, k_vhc_q8_d2048_fused<PP, false>,\
                                                           256, 0);                            \
    break;
  switch (P) {
    QWENOX_VHCQ8_OCC(1)
    QWENOX_VHCQ8_OCC(2)
    QWENOX_VHCQ8_OCC(3)
    QWENOX_VHCQ8_OCC(4)
    QWENOX_VHCQ8_OCC(5)
    QWENOX_VHCQ8_OCC(6)
    QWENOX_VHCQ8_OCC(7)
    QWENOX_VHCQ8_OCC(8)
    default:
      return 0;
  }
#undef QWENOX_VHCQ8_OCC
  return e == hipSuccess ? n : 0;
}

QWENOX_TU_API void launch_k_vhc_q8_d2048_fused(bool do_scat, int P,
                                               const float* pfull, const float* pin,
                                               uint16_t* R_res, const float* y_in,
                                               const float* hw, const uint16_t* winj,
                                               float* pout, float eps,
                                               const uint8_t* w_dn, const uint8_t* w_up,
                                               uint16_t* rhat, float* tout, uint64_t* bar,
                                               float* xo, uint16_t* xo16, hipStream_t st_) {
#define QWENOX_VHCQ8_RUN(PP, DS)                                                               \
  case PP:                                                                                     \
    k_vhc_q8_d2048_fused<PP, DS><<<40, 256, 0, st_>>>(pfull, pin, R_res, y_in, hw, winj, pout, \
                                                      eps, w_dn, w_up, rhat, tout, bar, xo,    \
                                                      xo16);                                   \
    break;
  if (do_scat) {
    switch (P) {
      QWENOX_VHCQ8_RUN(1, true)
      QWENOX_VHCQ8_RUN(2, true)
      QWENOX_VHCQ8_RUN(3, true)
      QWENOX_VHCQ8_RUN(4, true)
      QWENOX_VHCQ8_RUN(5, true)
      QWENOX_VHCQ8_RUN(6, true)
      QWENOX_VHCQ8_RUN(7, true)
      QWENOX_VHCQ8_RUN(8, true)
      default:
        break;
    }
  } else {
    switch (P) {
      QWENOX_VHCQ8_RUN(1, false)
      QWENOX_VHCQ8_RUN(2, false)
      QWENOX_VHCQ8_RUN(3, false)
      QWENOX_VHCQ8_RUN(4, false)
      QWENOX_VHCQ8_RUN(5, false)
      QWENOX_VHCQ8_RUN(6, false)
      QWENOX_VHCQ8_RUN(7, false)
      QWENOX_VHCQ8_RUN(8, false)
      default:
        break;
    }
  }
#undef QWENOX_VHCQ8_RUN
}
#include "28b_kernels_ht4r.inc"
#endif  // !QWENOX_HGN_V2_Q6_ONLY && !QWENOX_HGN_V2_Q8_ONLY
