// 28b_kernels_ht4r.inc — Trellis 3D MoE kernels:
//   Mode 0: Qwenox native Trellis-4 (ht4r, dtype=26; L=14, M0=0x6ef9, M1=0x690d, contiguous [gate, up])
//   Mode 1: Halogen v2 Trellis-4    (ht4,  dtype=16 L4; L=16, 0x83dcd12d, interleaved [gate_g, up_g])
//   Mode 2: Halogen v2 Trellis-3    (ht3,  dtype=16 L3; L=16, 0x83dcd12d, 6144 B/tile, interleaved [gate_g, up_g])
//   Mode 3: Halogen 0.22+ Trellis-4 (HT4,  dtype=27 L4; L=16, {0x8d27, 0xb27b}, interleaved [gate_g, up_g])
//   Mode 4: Halogen 0.22+ Trellis-3 (ht43, dtype=27 L3; L=16, {0x8d27, 0xb27b}, 6144 B/tile, interleaved [gate_g, up_g])
//
// 2D per-expert sidecars (all modes):
//   * gate_up_proj: shared input su [D], per-expert svh [E, 2*mid]
//   * down_proj:    per-expert suh [E, mid], per-expert svh [E, D]

namespace ht4r {

static constexpr uint32_t kM0 = 0x6ef9u;
static constexpr uint32_t kM1 = 0x690du;
static constexpr uint32_t kMask14 = 0x3fffu;

__device__ __forceinline__ uint32_t h2(uint32_t a0, uint32_t a1) {
  const uint32_t w0 = a0 & kMask14;
  const uint32_t w1 = a1 & kMask14;
  const uint32_t p0 = __builtin_amdgcn_perm(w0 * kM1, w0 * kM0, 0x05040100u);
  const uint32_t p1 = __builtin_amdgcn_perm(w1 * kM1, w1 * kM0, 0x05040100u);
  const uint32_t s0 = __builtin_amdgcn_sad_u8(p0, 0u, 0x6400u);
  const uint32_t s1 = __builtin_amdgcn_sad_u8(p1, 0u, 0x6400u);
  const uint32_t hp = __builtin_amdgcn_perm(s1, s0, 0x05040100u);
  const __half2 r = __hfma2(*(const __half2*)&hp,
                            __half2half2(__ushort_as_half(0x1eeeu)),
                            __half2half2(__ushort_as_half(0xc931u)));
  uint32_t out;
  memcpy(&out, &r, 4);
  return out;
}

__device__ __forceinline__ uint32_t ht_h2(uint32_t a0, uint32_t a1) {
  const uint32_t s0 = __builtin_amdgcn_sad_u8((a0 & 0xffffu) * 0x83dcd12du, 0u, 0x6400u);
  const uint32_t s1 = __builtin_amdgcn_sad_u8((a1 & 0xffffu) * 0x83dcd12du, 0u, 0x6400u);
  const uint32_t hp = __builtin_amdgcn_perm(s1, s0, 0x05040100u);
  const __half2 r = __hfma2(*(const __half2*)&hp,
                            __half2half2(__ushort_as_half(0x1eeeu)),
                            __half2half2(__ushort_as_half(0xc931u)));
  uint32_t out;
  memcpy(&out, &r, 4);
  return out;
}

__device__ __forceinline__ uint32_t ht4n_h2(uint32_t a0, uint32_t a1) {
  const uint32_t w0 = a0 & 0xffffu;
  const uint32_t w1 = a1 & 0xffffu;
  const uint32_t p0 = __builtin_amdgcn_perm(w0 * 0xb27bu, w0 * 0x8d27u, 0x05040100u);
  const uint32_t p1 = __builtin_amdgcn_perm(w1 * 0xb27bu, w1 * 0x8d27u, 0x05040100u);
  const uint32_t s0 = __builtin_amdgcn_sad_u8(p0, 0u, 0x6400u);
  const uint32_t s1 = __builtin_amdgcn_sad_u8(p1, 0u, 0x6400u);
  const uint32_t hp = __builtin_amdgcn_perm(s1, s0, 0x05040100u);
  const __half2 r = __hfma2(*(const __half2*)&hp,
                            __half2half2(__ushort_as_half(0x1eeeu)),
                            __half2half2(__ushort_as_half(0xc931u)));
  uint32_t out;
  memcpy(&out, &r, 4);
  return out;
}

template <int Mode>
static constexpr bool is_l3_mode() {
  return Mode == 2 || Mode == 4;
}

template <int Mode>
__device__ __forceinline__ uint32_t decode_h2(uint32_t a0, uint32_t a1) {
  if constexpr (Mode == 0) return h2(a0, a1);
  else if constexpr (Mode == 3 || Mode == 4) return ht4n_h2(a0, a1);
  else return ht_h2(a0, a1);
}

template <int Mode>
__device__ __forceinline__ void decode_val2(uint32_t a0, uint32_t a1, float& v0, float& v1) {
  const uint32_t bits = decode_h2<Mode>(a0, a1);
  const __half2 r = *(const __half2*)&bits;
  v0 = __low2float(r);
  v1 = __high2float(r);
}

template <int Mode>
__device__ __forceinline__ void decode_word_val8(uint32_t cur, int lane, float wv[8]) {
  if constexpr (!is_l3_mode<Mode>()) {
    const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
    const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                               (int)0xfedcba98, false, false);
    const uint32_t prev = (lane & 15) ? rr : xx;
    decode_val2<Mode>(__builtin_amdgcn_alignbit(prev, cur, 28),
                      __builtin_amdgcn_alignbit(prev, cur, 24), wv[0], wv[1]);
    decode_val2<Mode>(__builtin_amdgcn_alignbit(prev, cur, 20),
                      __builtin_amdgcn_alignbit(prev, cur, 16), wv[2], wv[3]);
    decode_val2<Mode>(__builtin_amdgcn_alignbit(prev, cur, 12),
                      __builtin_amdgcn_alignbit(prev, cur, 8), wv[4], wv[5]);
    decode_val2<Mode>(__builtin_amdgcn_alignbit(prev, cur, 4), cur, wv[6], wv[7]);
  } else {
    const int end_bit = 24 * lane + 24;
    const int iw_end = (end_bit - 1) >> 5;
    const int rsh = 32 - (end_bit - (iw_end << 5));
    const uint32_t w2 = __shfl(cur, iw_end, 32);
    const uint32_t w1 = __shfl(cur, iw_end ? (iw_end - 1) : 23, 32);
    const uint32_t lo32 = __builtin_amdgcn_alignbit(w1, w2, rsh);
    const uint32_t hi32 = w1 >> rsh;
    decode_val2<Mode>(__builtin_amdgcn_alignbit(hi32, lo32, 21),
                      __builtin_amdgcn_alignbit(hi32, lo32, 18), wv[0], wv[1]);
    decode_val2<Mode>(lo32 >> 15, lo32 >> 12, wv[2], wv[3]);
    decode_val2<Mode>(lo32 >> 9, lo32 >> 6, wv[4], wv[5]);
    decode_val2<Mode>(lo32 >> 3, lo32, wv[6], wv[7]);
  }
}

template <int Mode>
__device__ __forceinline__ uint32_t load_g_word(const uint8_t* g_ptr, int w, int lane) {
  if constexpr (!is_l3_mode<Mode>()) {
    return *(const uint32_t*)(g_ptr + w * 128 + lane * 4);
  } else {
    const int safe_lane = (lane < 24) ? lane : 0;
    return *(const uint32_t*)(g_ptr + w * 96 + safe_lane * 4);
  }
}

template <int Mode>
__device__ __forceinline__ void decode_g_val8(const uint8_t* g_ptr, int w, int lane, int prev_lane,
                                              float wv[8]) {
  (void)prev_lane;
  decode_word_val8<Mode>(load_g_word<Mode>(g_ptr, w, lane), lane, wv);
}

template <int Mode>
__device__ __forceinline__ void decode_cw_h4(uint32_t cur, int lane, uint32_t own[4]) {
  if constexpr (!is_l3_mode<Mode>()) {
    const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
    const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                               (int)0xfedcba98, false, false);
    const uint32_t prev = (lane & 15) ? rr : xx;
#pragma unroll
    for (int j = 0; j < 4; j++)
      own[j] = decode_h2<Mode>(__builtin_amdgcn_alignbit(prev, cur, 28 - 8 * j),
                               __builtin_amdgcn_alignbit(prev, cur, 24 - 8 * j));
  } else {
    const int end_bit = 24 * lane + 24;
    const int iw_end = (end_bit - 1) >> 5;
    const int rsh = 32 - (end_bit - (iw_end << 5));
    const uint32_t w2 = __shfl(cur, iw_end, 32);
    const uint32_t w1 = __shfl(cur, iw_end ? (iw_end - 1) : 23, 32);
    const uint32_t lo32 = __builtin_amdgcn_alignbit(w1, w2, rsh);
    const uint32_t hi32 = w1 >> rsh;
    own[0] = decode_h2<Mode>(__builtin_amdgcn_alignbit(hi32, lo32, 21),
                             __builtin_amdgcn_alignbit(hi32, lo32, 18));
    own[1] = decode_h2<Mode>(lo32 >> 15, lo32 >> 12);
    own[2] = decode_h2<Mode>(lo32 >> 9, lo32 >> 6);
    own[3] = decode_h2<Mode>(lo32 >> 3, lo32);
  }
}

__device__ __forceinline__ float dot8_h4_f4(const uint32_t wh[4], const float* xp, float a) {
  const float4 x0 = *(const float4*)xp;
  const float4 x1 = *(const float4*)(xp + 4);
  const __half2 h0 = *(const __half2*)&wh[0];
  const __half2 h1 = *(const __half2*)&wh[1];
  const __half2 h2 = *(const __half2*)&wh[2];
  const __half2 h3 = *(const __half2*)&wh[3];
  a = fmaf(__low2float(h0), x0.x, fmaf(__high2float(h0), x0.y, a));
  a = fmaf(__low2float(h1), x0.z, fmaf(__high2float(h1), x0.w, a));
  a = fmaf(__low2float(h2), x1.x, fmaf(__high2float(h2), x1.y, a));
  a = fmaf(__low2float(h3), x1.z, fmaf(__high2float(h3), x1.w, a));
  return a;
}

using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ void lds_sync() {
  __asm__ volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

template <int Mode>
__device__ __forceinline__ void decode_l3_lds_h4(const uint32_t* qp, int iw_end, int iw_prev,
                                                 int rsh, uint32_t own[4]) {
  static_assert(is_l3_mode<Mode>(), "decode_l3_lds_h4 is for L3 modes 2/4");
  const uint32_t w2 = qp[iw_end];
  const uint32_t w1 = qp[iw_prev];
  const uint32_t lo32 = __builtin_amdgcn_alignbit(w1, w2, rsh);
  const uint32_t hi32 = w1 >> rsh;
  own[0] = decode_h2<Mode>(__builtin_amdgcn_alignbit(hi32, lo32, 21),
                           __builtin_amdgcn_alignbit(hi32, lo32, 18));
  own[1] = decode_h2<Mode>(lo32 >> 15, lo32 >> 12);
  own[2] = decode_h2<Mode>(lo32 >> 9, lo32 >> 6);
  own[3] = decode_h2<Mode>(lo32 >> 3, lo32);
}

__device__ __forceinline__ float dot8_h4_xv(const uint32_t wh[4], const uint4& xv, float a) {
  f16x2_t w0, w1, w2, w3, x0, x1, x2, x3;
  memcpy(&w0, &wh[0], 4);
  memcpy(&x0, &xv.x, 4);
  memcpy(&w1, &wh[1], 4);
  memcpy(&x1, &xv.y, 4);
  memcpy(&w2, &wh[2], 4);
  memcpy(&x2, &xv.z, 4);
  memcpy(&w3, &wh[3], 4);
  memcpy(&x3, &xv.w, 4);
  a = __builtin_amdgcn_fdot2(w0, x0, a, false);
  a = __builtin_amdgcn_fdot2(w1, x1, a, false);
  a = __builtin_amdgcn_fdot2(w2, x2, a, false);
  a = __builtin_amdgcn_fdot2(w3, x3, a, false);
  return a;
}

__device__ __forceinline__ float dot8_h4_h4(const uint32_t wh[4], const __half* xp, float a) {
  const uint4 xv = *(const uint4*)xp;
  return dot8_h4_xv(wh, xv, a);
}

}  // namespace ht4r

// 3D routed-expert gate_up_proj GEMV in rotated domain + fused FWHT-128 & per-expert svh.
// Grid: (P * k, 2 * mid / 128), Block: 256 (8 waves = 8 q-blocks of 16 rows).
// x_rot: f32 [P][d] (already rotated by experts.su + H128 / sqrt(128)).
// out:   f32 [P * k][2 * mid] (original domain).
template <int Mode>
__global__ __launch_bounds__(256) void k_ht4r_moe_gu(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const float* __restrict__ x_rot, const int* __restrict__ topids, float* __restrict__ out,
    int P, int k, int d, int mid, int id_stride) {
  __shared__ float sx[2][128];
  __shared__ float sz[128];

  const int slot = (int)blockIdx.x;
  const int p = slot / k;
  const int s = slot - p * k;
  if (p >= P) return;
  const int e = topids[(size_t)p * id_stride + s];
  const int ty = (int)blockIdx.y;
  const int nty = (2 * mid) >> 7;
  const int ntx = d >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;  // q = 0..7
  const int prev_lane = (lane + 31) & 31;

  constexpr size_t kGBytes = ht4r::is_l3_mode<Mode>() ? 768u : 1024u;
  constexpr size_t kTileBytes = (Mode == 0) ? 8192u : (16u * kGBytes);
  const int nty_half = nty >> 1;
  const int ty_pair = (ty < nty_half) ? ty : (ty - nty_half);
  const int which = (ty < nty_half) ? 0 : 1;
  const uint8_t* row_tiles =
      (Mode == 0) ? (codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * 8192u)
                  : (codes + ((size_t)e * (size_t)nty_half + (size_t)ty_pair) * (size_t)ntx *
                                 kTileBytes);
  const float* xp_base = x_rot + (size_t)p * (size_t)d;

  float acc = 0.0f;
  for (int tx = 0; tx < ntx; tx++) {
    const int buf = tx & 1;
    if (tid < 128) sx[buf][tid] = xp_base[tx * 128 + tid];
    __syncthreads();

    const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
#pragma unroll
    for (int g = 0; g < 8; g++) {
      const uint8_t* g_ptr =
          (Mode == 0) ? (tb + (size_t)g * 1024u) : (tb + (size_t)(2 * g + which) * kGBytes);
      float wv[8];
      ht4r::decode_g_val8<Mode>(g_ptr, w, lane, prev_lane, wv);
      const float* xs = sx[buf] + g * 16 + (lane >> 4) * 8;
      acc = fmaf(wv[0], xs[0], fmaf(wv[1], xs[1], acc));
      acc = fmaf(wv[2], xs[2], fmaf(wv[3], xs[3], acc));
      acc = fmaf(wv[4], xs[4], fmaf(wv[5], xs[5], acc));
      acc = fmaf(wv[6], xs[6], fmaf(wv[7], xs[7], acc));
    }
  }

  acc += __shfl_xor(acc, 16, 32);
  if (lane < 16) sz[w * 16 + lane] = acc;
  __syncthreads();

  if (w == 0) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = sz[j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
    const float* sv = svh + (size_t)e * (size_t)(2 * mid) + (size_t)ty * 128u;
    float* dst = out + (size_t)slot * (size_t)(2 * mid) + (size_t)ty * 128u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = j * 32 + lane;
      dst[r] = v[j] * hv2::kRs128 * sv[r];
    }
  }
}

// Fused SiLU(gate) * up + per-expert down_proj.suh + FWHT-128 / sqrt(128).
// Grid: P * k, Block: (mid / 128) * 32.
__global__ __launch_bounds__(256) void k_ht4r_mid_rot(
    const float* __restrict__ guv, const float* __restrict__ dn_suh,
    const int* __restrict__ topids, float* __restrict__ hid, int P, int k, int mid,
    int id_stride) {
  const int slot = (int)blockIdx.x;
  const int p = slot / k;
  const int s = slot - p * k;
  if (p >= P) return;
  const int e = topids[(size_t)p * id_stride + s];
  const int lane = (int)threadIdx.x & 31;
  const int b = (int)threadIdx.x >> 5;  // 128-element block in [0..mid/128-1]
  if (b >= (mid >> 7)) return;

  const float* g_ptr = guv + (size_t)slot * (size_t)(2 * mid) + (size_t)b * 128u;
  const float* u_ptr = g_ptr + mid;
  const float* su = dn_suh + (size_t)e * (size_t)mid + (size_t)b * 128u;
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = j * 32 + lane;
    const float g = g_ptr[i];
    const float silu = g / (1.0f + __expf(-g));
    v[j] = silu * u_ptr[i] * su[i];
  }
  hv2::fwht128(v[0], v[1], v[2], v[3], lane);
  float* dst = hid + (size_t)slot * (size_t)mid + (size_t)b * 128u;
#pragma unroll
  for (int j = 0; j < 4; j++) dst[j * 32 + lane] = v[j] * hv2::kRs128;
}

// 3D routed-expert down_proj GEMV in rotated domain + fused FWHT-128, per-expert svh,
// routing weight topw, and atomicAdd into acc[P][d].
// Grid: (P * k, d / 128), Block: 256.
template <int Mode>
__global__ __launch_bounds__(256) void k_ht4r_moe_dn(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const float* __restrict__ hid, const int* __restrict__ topids,
    const float* __restrict__ topw, float* __restrict__ acc_out, int P, int k, int d, int mid,
    int id_stride) {
  __shared__ float sz[128];

  const int slot = (int)blockIdx.x;
  const int p = slot / k;
  const int s = slot - p * k;
  if (p >= P) return;
  const int e = topids[(size_t)p * id_stride + s];
  const float rw = topw[(size_t)p * id_stride + s];
  const int ty = (int)blockIdx.y;
  const int nty = d >> 7;
  const int ntx = mid >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int lane_hi8 = (lane >> 4) * 8;

  constexpr size_t kGBytes = ht4r::is_l3_mode<Mode>() ? 768u : 1024u;
  constexpr size_t kTileBytes = 8u * kGBytes;
  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * kTileBytes;
  const float* hp_base = hid + (size_t)slot * (size_t)mid;

  float acc = 0.0f;
  for (int tx = 0; tx < ntx; tx++) {
    const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
    const float* xtx = hp_base + tx * 128 + lane_hi8;
#pragma unroll
    for (int gh = 0; gh < 2; gh++) {
      uint32_t cw[4];
#pragma unroll
      for (int gi = 0; gi < 4; gi++) {
        const int g = gh * 4 + gi;
        cw[gi] = ht4r::load_g_word<Mode>(tb + (size_t)g * kGBytes, w, lane);
      }
#pragma unroll
      for (int gi = 0; gi < 4; gi++) {
        const int g = gh * 4 + gi;
        const float4 x0 = *(const float4*)(xtx + g * 16);
        const float4 x1 = *(const float4*)(xtx + g * 16 + 4);
        float wv[8];
        ht4r::decode_word_val8<Mode>(cw[gi], lane, wv);
        acc = fmaf(wv[0], x0.x, fmaf(wv[1], x0.y, acc));
        acc = fmaf(wv[2], x0.z, fmaf(wv[3], x0.w, acc));
        acc = fmaf(wv[4], x1.x, fmaf(wv[5], x1.y, acc));
        acc = fmaf(wv[6], x1.z, fmaf(wv[7], x1.w, acc));
      }
    }
  }

  acc += __shfl_xor(acc, 16, 32);
  if (lane < 16) sz[w * 16 + lane] = acc;
  __syncthreads();

  if (w == 0) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = sz[j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
    const float* sv = svh + (size_t)e * (size_t)d + (size_t)ty * 128u;
    float* dst = acc_out + (size_t)p * (size_t)d + (size_t)ty * 128u;
    const float scale = hv2::kRs128 * rw;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = j * 32 + lane;
      atomicAdd(&dst[r], v[j] * scale * sv[r]);
    }
  }
}

// Fused P=1 gate_up + SiLU*up + dn.suh + FWHT-128 -> hid for Qwenox ht4r (Mode 0)
// and Halogen ht4/ht3 (Mode 1/2). Halves routed grid to (P*k, mid/128), broadcasts x_rot
// directly from L1 (zero __syncthreads in tx loop), and eliminates guv traffic + k_ht4r_mid_rot.
template <int Mode>
__global__ __launch_bounds__(256) void k_ht43_moe_gu_mid(
    const uint8_t* __restrict__ codes, const float* __restrict__ gu_svh,
    const float* __restrict__ dn_suh, const float* __restrict__ x_rot,
    const int* __restrict__ topids, float* __restrict__ hid,
    int P, int k, int d, int mid, int id_stride) {
  static_assert(Mode >= 0 && Mode <= 4, "k_ht43_moe_gu_mid Mode 0..4");
  __shared__ float sz_g[128];
  __shared__ float sz_u[128];

  const int slot = (int)blockIdx.x;
  const int p = slot / k;
  const int s = slot - p * k;
  if (p >= P) return;
  const int e = topids[(size_t)p * id_stride + s];
  const int ty_pair = (int)blockIdx.y;
  const int nty_half = mid >> 7;
  const int ntx = d >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int lane_hi8 = (lane >> 4) * 8;
  const float* xp_base = x_rot + (size_t)p * (size_t)d;

  float acc_g = 0.0f, acc_u = 0.0f;
  if constexpr (Mode == 0) {
    const int nty = nty_half << 1;
    const uint8_t* g_tiles =
        codes + ((size_t)e * (size_t)nty + (size_t)ty_pair) * (size_t)ntx * 8192u;
    const uint8_t* u_tiles = g_tiles + (size_t)nty_half * (size_t)ntx * 8192u;
    for (int tx = 0; tx < ntx; tx++) {
      const uint8_t* tb_g = g_tiles + (size_t)tx * 8192u;
      const uint8_t* tb_u = u_tiles + (size_t)tx * 8192u;
      const float* xtx = xp_base + tx * 128 + lane_hi8;
#pragma unroll
      for (int gh = 0; gh < 2; gh++) {
        uint32_t cwg[4], cwu[4];
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          cwg[gi] = ht4r::load_g_word<0>(tb_g + (size_t)g * 1024u, w, lane);
          cwu[gi] = ht4r::load_g_word<0>(tb_u + (size_t)g * 1024u, w, lane);
        }
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          const float4 x0 = *(const float4*)(xtx + g * 16);
          const float4 x1 = *(const float4*)(xtx + g * 16 + 4);
          float wv[8];
          ht4r::decode_word_val8<0>(cwg[gi], lane, wv);
          acc_g = fmaf(wv[0], x0.x, fmaf(wv[1], x0.y, acc_g));
          acc_g = fmaf(wv[2], x0.z, fmaf(wv[3], x0.w, acc_g));
          acc_g = fmaf(wv[4], x1.x, fmaf(wv[5], x1.y, acc_g));
          acc_g = fmaf(wv[6], x1.z, fmaf(wv[7], x1.w, acc_g));
          ht4r::decode_word_val8<0>(cwu[gi], lane, wv);
          acc_u = fmaf(wv[0], x0.x, fmaf(wv[1], x0.y, acc_u));
          acc_u = fmaf(wv[2], x0.z, fmaf(wv[3], x0.w, acc_u));
          acc_u = fmaf(wv[4], x1.x, fmaf(wv[5], x1.y, acc_u));
          acc_u = fmaf(wv[6], x1.z, fmaf(wv[7], x1.w, acc_u));
        }
      }
    }
  } else {
    constexpr size_t kGBytes = ht4r::is_l3_mode<Mode>() ? 768u : 1024u;
    constexpr size_t kPairBytes = 16u * kGBytes;
    const uint8_t* row_tiles =
        codes + ((size_t)e * (size_t)nty_half + (size_t)ty_pair) * (size_t)ntx * kPairBytes;
    for (int tx = 0; tx < ntx; tx++) {
      const uint8_t* tb = row_tiles + (size_t)tx * kPairBytes;
      const float* xtx = xp_base + tx * 128 + lane_hi8;
#pragma unroll
      for (int gh = 0; gh < 2; gh++) {
        uint32_t cwg[4], cwu[4];
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          cwg[gi] = ht4r::load_g_word<Mode>(tb + (size_t)(2 * g) * kGBytes, w, lane);
          cwu[gi] = ht4r::load_g_word<Mode>(tb + (size_t)(2 * g + 1) * kGBytes, w, lane);
        }
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          const float4 x0 = *(const float4*)(xtx + g * 16);
          const float4 x1 = *(const float4*)(xtx + g * 16 + 4);
          float wv[8];
          ht4r::decode_word_val8<Mode>(cwg[gi], lane, wv);
          acc_g = fmaf(wv[0], x0.x, fmaf(wv[1], x0.y, acc_g));
          acc_g = fmaf(wv[2], x0.z, fmaf(wv[3], x0.w, acc_g));
          acc_g = fmaf(wv[4], x1.x, fmaf(wv[5], x1.y, acc_g));
          acc_g = fmaf(wv[6], x1.z, fmaf(wv[7], x1.w, acc_g));
          ht4r::decode_word_val8<Mode>(cwu[gi], lane, wv);
          acc_u = fmaf(wv[0], x0.x, fmaf(wv[1], x0.y, acc_u));
          acc_u = fmaf(wv[2], x0.z, fmaf(wv[3], x0.w, acc_u));
          acc_u = fmaf(wv[4], x1.x, fmaf(wv[5], x1.y, acc_u));
          acc_u = fmaf(wv[6], x1.z, fmaf(wv[7], x1.w, acc_u));
        }
      }
    }
  }

  acc_g += __shfl_xor(acc_g, 16, 32);
  acc_u += __shfl_xor(acc_u, 16, 32);
  if (lane < 16) {
    sz_g[w * 16 + lane] = acc_g;
    sz_u[w * 16 + lane] = acc_u;
  }
  __syncthreads();

  if (w == 0) {
    float vg[4], vu[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      vg[j] = sz_g[j * 32 + lane];
      vu[j] = sz_u[j * 32 + lane];
    }
    hv2::fwht128(vg[0], vg[1], vg[2], vg[3], lane);
    hv2::fwht128(vu[0], vu[1], vu[2], vu[3], lane);
    const float* sv_g = gu_svh + (size_t)e * (size_t)(2 * mid) + (size_t)ty_pair * 128u;
    const float* sv_u = sv_g + mid;
    const float* su = dn_suh + (size_t)e * (size_t)mid + (size_t)ty_pair * 128u;
    float vh[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = j * 32 + lane;
      const float gv = __fmul_rn(__fmul_rn(vg[j], hv2::kRs128), sv_g[r]);
      const float uv = __fmul_rn(__fmul_rn(vu[j], hv2::kRs128), sv_u[r]);
      vh[j] = __fmul_rn(__fmul_rn(gv / (1.0f + __expf(-gv)), uv), su[r]);
    }
    hv2::fwht128(vh[0], vh[1], vh[2], vh[3], lane);
    float* dst = hid + (size_t)slot * (size_t)mid + (size_t)ty_pair * 128u;
#pragma unroll
    for (int j = 0; j < 4; j++) dst[j * 32 + lane] = vh[j] * hv2::kRs128;
  }
}

// FP16-activation / v_dot2acc_f32_f16 P=1 gate_up + SiLU*up + dn.suh + FWHT-128 -> hid16.
// Unified 256t uint4 coalesced -> LDS + tx+1 register prefetch for Mode 1..4 (L3: 12 KB, L4: 16 KB).
template <int Mode>
__global__ __launch_bounds__(256) void k_ht43_moe_gu_mid_h(
    const uint8_t* __restrict__ codes, const float* __restrict__ gu_svh,
    const float* __restrict__ dn_suh, const __half* __restrict__ x_rot,
    const int* __restrict__ topids, __half* __restrict__ hid,
    int P, int k, int d, int mid, int id_stride) {
  static_assert(Mode >= 1 && Mode <= 4, "k_ht43_moe_gu_mid_h is for Mode 1..4");
  constexpr bool kL3 = ht4r::is_l3_mode<Mode>();
  constexpr size_t kPairBytes = kL3 ? (16u * 768u) : (16u * 1024u);
  __shared__ uint32_t s_tile[kL3 ? 3072 : 4096];
  __shared__ float sz_g[128];
  __shared__ float sz_u[128];

  const int slot = (int)blockIdx.x;
  const int p = slot / k;
  const int s = slot - p * k;
  if (p >= P) return;
  const int e = topids[(size_t)p * id_stride + s];
  const int ty_pair = (int)blockIdx.y;
  const int nty_half = mid >> 7;
  const int ntx = d >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int lane_hi8 = (lane >> 4) * 8;
  const int end_bit = 24 * lane + 24;
  const int iw_end = (end_bit - 1) >> 5;
  const int iw_prev = iw_end ? (iw_end - 1) : 23;
  const int rsh = 32 - (end_bit - (iw_end << 5));
  const __half* xp_base = x_rot + (size_t)p * (size_t)d;

  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty_half + (size_t)ty_pair) * (size_t)ntx * kPairBytes;

  float acc_g = 0.0f, acc_u = 0.0f;
  if (ntx > 0) {
    const uint4* s0 = (const uint4*)row_tiles;
    uint4 p0 = s0[tid], p1 = s0[tid + 256], p2 = s0[tid + 512];
    uint4 p3 = kL3 ? make_uint4(0, 0, 0, 0) : s0[tid + 768];
    for (int tx = 0; tx < ntx; tx++) {
      if (tx > 0) ht4r::lds_sync();
      uint4* dst4 = (uint4*)s_tile;
      dst4[tid] = p0;
      dst4[tid + 256] = p1;
      dst4[tid + 512] = p2;
      if constexpr (!kL3) dst4[tid + 768] = p3;
      ht4r::lds_sync();
      if (tx + 1 < ntx) {
        const uint4* sn = (const uint4*)(row_tiles + (size_t)(tx + 1) * kPairBytes);
        p0 = sn[tid];
        p1 = sn[tid + 256];
        p2 = sn[tid + 512];
        if constexpr (!kL3) p3 = sn[tid + 768];
      }
      const __half* xtx = xp_base + tx * 128 + lane_hi8;
#pragma unroll
      for (int g = 0; g < 8; g++) {
        const uint4 xv = *(const uint4*)(xtx + g * 16);
        uint32_t wh[4];
        if constexpr (kL3) {
          ht4r::decode_l3_lds_h4<Mode>(s_tile + (2 * g) * 192 + w * 24, iw_end, iw_prev, rsh, wh);
          acc_g = ht4r::dot8_h4_xv(wh, xv, acc_g);
          ht4r::decode_l3_lds_h4<Mode>(s_tile + (2 * g + 1) * 192 + w * 24, iw_end, iw_prev, rsh,
                                       wh);
          acc_u = ht4r::dot8_h4_xv(wh, xv, acc_u);
        } else {
          ht4r::decode_cw_h4<Mode>(s_tile[(2 * g) * 256 + w * 32 + lane], lane, wh);
          acc_g = ht4r::dot8_h4_xv(wh, xv, acc_g);
          ht4r::decode_cw_h4<Mode>(s_tile[(2 * g + 1) * 256 + w * 32 + lane], lane, wh);
          acc_u = ht4r::dot8_h4_xv(wh, xv, acc_u);
        }
      }
    }
  }

  acc_g += __shfl_xor(acc_g, 16, 32);
  acc_u += __shfl_xor(acc_u, 16, 32);
  if (lane < 16) {
    sz_g[w * 16 + lane] = acc_g;
    sz_u[w * 16 + lane] = acc_u;
  }
  __syncthreads();

  if (w == 0) {
    float vg[4], vu[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      vg[j] = sz_g[j * 32 + lane];
      vu[j] = sz_u[j * 32 + lane];
    }
    hv2::fwht128(vg[0], vg[1], vg[2], vg[3], lane);
    hv2::fwht128(vu[0], vu[1], vu[2], vu[3], lane);
    const float* sv_g = gu_svh + (size_t)e * (size_t)(2 * mid) + (size_t)ty_pair * 128u;
    const float* sv_u = sv_g + mid;
    const float* su = dn_suh + (size_t)e * (size_t)mid + (size_t)ty_pair * 128u;
    float vh[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = j * 32 + lane;
      const float gv = vg[j] * hv2::kRs128 * sv_g[r];
      const float uv = vu[j] * hv2::kRs128 * sv_u[r];
      vh[j] = (gv / (1.0f + __expf(-gv))) * uv * su[r];
    }
    hv2::fwht128(vh[0], vh[1], vh[2], vh[3], lane);
    __half* dst = hid + (size_t)slot * (size_t)mid + (size_t)ty_pair * 128u;
#pragma unroll
    for (int j = 0; j < 4; j++) dst[j * 32 + lane] = __float2half(vh[j] * hv2::kRs128);
  }
}

// FP16-activation / v_dot2acc_f32_f16 P=1 down_proj -> atomicAdd into acc_out.
// Double-buffered uint4 -> LDS + tx+1 register prefetch (1 lds_sync/tx) for Mode 1..4.
template <int Mode>
__global__ __launch_bounds__(256, 3) void k_ht4r_moe_dn_h(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const __half* __restrict__ hid, const int* __restrict__ topids,
    const float* __restrict__ topw, float* __restrict__ acc_out,
    int P, int k, int d, int mid, int id_stride) {
  static_assert(Mode >= 1 && Mode <= 4, "k_ht4r_moe_dn_h is for Mode 1..4");
  constexpr bool kL3 = ht4r::is_l3_mode<Mode>();
  constexpr size_t kTileBytes = kL3 ? (8u * 768u) : (8u * 1024u);
  __shared__ uint32_t s_tile[2][kL3 ? 1536 : 2048];
  __shared__ float sz[128];

  const int slot = (int)blockIdx.x;
  const int p = slot / k;
  const int s = slot - p * k;
  if (p >= P) return;
  const int e = topids[(size_t)p * id_stride + s];
  const float rw = topw[(size_t)p * id_stride + s];
  const int ty = (int)blockIdx.y;
  const int nty = d >> 7;
  const int ntx = mid >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int lane_hi8 = (lane >> 4) * 8;
  const int end_bit = 24 * lane + 24;
  const int iw_end = (end_bit - 1) >> 5;
  const int iw_prev = iw_end ? (iw_end - 1) : 23;
  const int rsh = 32 - (end_bit - (iw_end << 5));

  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * kTileBytes;
  const __half* hp_base = hid + (size_t)slot * (size_t)mid;

  float acc = 0.0f;
  if (ntx > 0) {
    const uint4* s0 = (const uint4*)row_tiles;
    uint4 p0 = s0[tid];
    uint4 p1 = (!kL3 || tid < 128) ? s0[tid + 256] : make_uint4(0, 0, 0, 0);
    for (int tx = 0; tx < ntx; tx++) {
      const int cur = tx & 1;
      uint4* dst4 = (uint4*)s_tile[cur];
      dst4[tid] = p0;
      if (!kL3 || tid < 128) dst4[tid + 256] = p1;
      ht4r::lds_sync();
      if (tx + 1 < ntx) {
        const uint4* sn = (const uint4*)(row_tiles + (size_t)(tx + 1) * kTileBytes);
        p0 = sn[tid];
        if (!kL3 || tid < 128) p1 = sn[tid + 256];
      }
      const __half* xtx = hp_base + tx * 128 + lane_hi8;
#pragma unroll
      for (int g = 0; g < 8; g++) {
        uint32_t wh[4];
        if constexpr (kL3)
          ht4r::decode_l3_lds_h4<Mode>(s_tile[cur] + g * 192 + w * 24, iw_end, iw_prev, rsh, wh);
        else
          ht4r::decode_cw_h4<Mode>(s_tile[cur][g * 256 + w * 32 + lane], lane, wh);
        acc = ht4r::dot8_h4_h4(wh, xtx + g * 16, acc);
      }
    }
  }

  acc += __shfl_xor(acc, 16, 32);
  if (lane < 16) sz[w * 16 + lane] = acc;
  __syncthreads();

  if (w == 0) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = sz[j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
    const float* sv = svh + (size_t)e * (size_t)d + (size_t)ty * 128u;
    float* dst = acc_out + (size_t)p * (size_t)d + (size_t)ty * 128u;
    const float scale = hv2::kRs128 * rw;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = j * 32 + lane;
      atomicAdd(&dst[r], v[j] * scale * sv[r]);
    }
  }
}

QWENOX_TU_API void launch_k_ht43_moe_gu_mid_h(const uint8_t* codes, const float* gu_svh,
                                              const float* dn_suh, const __half* x_rot,
                                              const int* topids, __half* hid, int P, int k, int d,
                                              int mid, int id_stride, hipStream_t st_, int mode) {
  const dim3 grid((unsigned)(P * k), (unsigned)(mid / 128), 1);
  if (mode == 4)
    k_ht43_moe_gu_mid_h<4><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, topids, hid, P, k, d, mid, id_stride);
  else if (mode == 3)
    k_ht43_moe_gu_mid_h<3><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, topids, hid, P, k, d, mid, id_stride);
  else if (mode == 2)
    k_ht43_moe_gu_mid_h<2><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, topids, hid, P, k, d, mid, id_stride);
  else
    k_ht43_moe_gu_mid_h<1><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, topids, hid, P, k, d, mid, id_stride);
}

QWENOX_TU_API void launch_k_ht4r_moe_dn_h(const uint8_t* codes, const float* svh, const __half* hid,
                                          const int* topids, const float* topw, float* acc_out,
                                          int P, int k, int d, int mid, int id_stride,
                                          hipStream_t st_, int mode) {
  const dim3 grid((unsigned)(P * k), (unsigned)(d / 128), 1);
  if (mode == 4)
    k_ht4r_moe_dn_h<4><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topids, topw, acc_out, P, k, d, mid, id_stride);
  else if (mode == 3)
    k_ht4r_moe_dn_h<3><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topids, topw, acc_out, P, k, d, mid, id_stride);
  else if (mode == 2)
    k_ht4r_moe_dn_h<2><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topids, topw, acc_out, P, k, d, mid, id_stride);
  else
    k_ht4r_moe_dn_h<1><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topids, topw, acc_out, P, k, d, mid, id_stride);
}

QWENOX_TU_API void launch_k_ht43_moe_gu_mid(const uint8_t* codes, const float* gu_svh,
                                            const float* dn_suh, const float* x_rot,
                                            const int* topids, float* hid, int P, int k, int d,
                                            int mid, int id_stride, hipStream_t st_, int mode) {
  const dim3 grid((unsigned)(P * k), (unsigned)(mid / 128), 1);
  if (mode == 4)
    k_ht43_moe_gu_mid<4><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, topids, hid, P, k, d, mid, id_stride);
  else if (mode == 3)
    k_ht43_moe_gu_mid<3><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, topids, hid, P, k, d, mid, id_stride);
  else if (mode == 2)
    k_ht43_moe_gu_mid<2><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, topids, hid, P, k, d, mid, id_stride);
  else if (mode == 1)
    k_ht43_moe_gu_mid<1><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, topids, hid, P, k, d, mid, id_stride);
  else
    k_ht43_moe_gu_mid<0><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, topids, hid, P, k, d, mid, id_stride);
}

QWENOX_TU_API void launch_k_ht4r_moe_gu(const uint8_t* codes, const float* svh, const float* x_rot,
                                        const int* topids, float* out, int P, int k, int d,
                                        int mid, int id_stride, hipStream_t st_, int mode) {
  const dim3 grid((unsigned)(P * k), (unsigned)((2 * mid) / 128), 1);
  if (mode == 4)
    k_ht4r_moe_gu<4><<<grid, 256, 0, st_>>>(codes, svh, x_rot, topids, out, P, k, d, mid, id_stride);
  else if (mode == 3)
    k_ht4r_moe_gu<3><<<grid, 256, 0, st_>>>(codes, svh, x_rot, topids, out, P, k, d, mid, id_stride);
  else if (mode == 2)
    k_ht4r_moe_gu<2><<<grid, 256, 0, st_>>>(codes, svh, x_rot, topids, out, P, k, d, mid, id_stride);
  else if (mode == 1)
    k_ht4r_moe_gu<1><<<grid, 256, 0, st_>>>(codes, svh, x_rot, topids, out, P, k, d, mid, id_stride);
  else
    k_ht4r_moe_gu<0><<<grid, 256, 0, st_>>>(codes, svh, x_rot, topids, out, P, k, d, mid, id_stride);
}

QWENOX_TU_API void launch_k_ht4r_mid_rot(const float* guv, const float* dn_suh, const int* topids,
                                         float* hid, int P, int k, int mid, int id_stride,
                                         hipStream_t st_) {
  k_ht4r_mid_rot<<<dim3((unsigned)(P * k), 1, 1), (unsigned)((mid / 128) * 32), 0, st_>>>(
      guv, dn_suh, topids, hid, P, k, mid, id_stride);
}

QWENOX_TU_API void launch_k_ht4r_moe_dn(const uint8_t* codes, const float* svh, const float* hid,
                                        const int* topids, const float* topw, float* acc_out,
                                        int P, int k, int d, int mid, int id_stride,
                                        hipStream_t st_, int mode QWENOX_DEF_ARG(0)) {
  const dim3 grid((unsigned)(P * k), (unsigned)(d / 128), 1);
  if (mode == 4)
    k_ht4r_moe_dn<4><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topids, topw, acc_out, P, k, d, mid, id_stride);
  else if (mode == 3)
    k_ht4r_moe_dn<3><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topids, topw, acc_out, P, k, d, mid, id_stride);
  else if (mode == 2)
    k_ht4r_moe_dn<2><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topids, topw, acc_out, P, k, d, mid, id_stride);
  else if (mode == 1)
    k_ht4r_moe_dn<1><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topids, topw, acc_out, P, k, d, mid, id_stride);
  else
    k_ht4r_moe_dn<0><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topids, topw, acc_out, P, k, d, mid, id_stride);
}

// ---- Expert-Grouped Verify Kernels for ht4r (P = 2..48, up to 8 slots/tile) -
// Deduplicates expert weight loads & trellis decoding across concurrent/verify
// tokens routed to the same expert, with deterministic reduction (no atomicAdd).

template <int Mode, int MaxCnt = 8>
__global__ __launch_bounds__(256) void k_ht4r_moe_gu_grp(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const float* __restrict__ x_rot, const int* __restrict__ tokidx,
    const MoeTile* __restrict__ tiles, const int* __restrict__ ntiles,
    float* __restrict__ out, int d, int mid) {
  const int ti = (int)blockIdx.y;
  if (ti >= *ntiles) return;
  const MoeTile mt = tiles[ti];
  const int e = mt.expert;
  const int start = mt.first;
  const int cnt = mt.count;  // 1..MaxCnt
  const int ty = (int)blockIdx.x;
  const int nty = (2 * mid) >> 7;
  const int ntx = d >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int lane_hi8 = (lane >> 4) * 8;

  __shared__ float sz[MaxCnt][128];

  constexpr size_t kGBytes = ht4r::is_l3_mode<Mode>() ? 768u : 1024u;
  constexpr size_t kTileBytes = (Mode == 0) ? 8192u : (16u * kGBytes);
  const int nty_half = nty >> 1;
  const int ty_pair = (ty < nty_half) ? ty : (ty - nty_half);
  const int which = (ty < nty_half) ? 0 : 1;
  const uint8_t* row_tiles =
      (Mode == 0) ? (codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * 8192u)
                  : (codes + ((size_t)e * (size_t)nty_half + (size_t)ty_pair) * (size_t)ntx *
                                 kTileBytes);

  if (cnt == 1) {
    const float* xp_base = x_rot + (size_t)tokidx[start] * (size_t)d;
    float a0 = 0.0f;
    for (int tx = 0; tx < ntx; tx++) {
      const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
      const float* xtx = xp_base + tx * 128 + lane_hi8;
#pragma unroll
      for (int gh = 0; gh < 2; gh++) {
        uint32_t cw[4];
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          const uint8_t* g_ptr =
              (Mode == 0) ? (tb + (size_t)g * 1024u) : (tb + (size_t)(2 * g + which) * kGBytes);
          cw[gi] = ht4r::load_g_word<Mode>(g_ptr, w, lane);
        }
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          uint32_t wh[4];
          ht4r::decode_cw_h4<Mode>(cw[gi], lane, wh);
          a0 = ht4r::dot8_h4_f4(wh, xtx + g * 16, a0);
        }
      }
    }
    a0 += __shfl_xor(a0, 16, 32);
    if (lane < 16) sz[0][w * 16 + lane] = a0;
  } else {
    int toks[MaxCnt];
#pragma unroll
    for (int m = 0; m < MaxCnt; m++) toks[m] = (m < cnt) ? tokidx[start + m] : 0;
    float acc[MaxCnt];
#pragma unroll
    for (int m = 0; m < MaxCnt; m++) acc[m] = 0.0f;

    for (int tx = 0; tx < ntx; tx++) {
      const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
#pragma unroll
      for (int gh = 0; gh < 2; gh++) {
        uint32_t cw[4];
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          const uint8_t* g_ptr =
              (Mode == 0) ? (tb + (size_t)g * 1024u) : (tb + (size_t)(2 * g + which) * kGBytes);
          cw[gi] = ht4r::load_g_word<Mode>(g_ptr, w, lane);
        }
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          float wv[8];
          ht4r::decode_word_val8<Mode>(cw[gi], lane, wv);
          const int col = tx * 128 + g * 16 + lane_hi8;
          for (int m = 0; m < cnt; m++) {
            const float* xp = x_rot + (size_t)toks[m] * (size_t)d + col;
            const float4 x0 = *(const float4*)xp;
            const float4 x1 = *(const float4*)(xp + 4);
            float a = acc[m];
            a = fmaf(wv[0], x0.x, fmaf(wv[1], x0.y, a));
            a = fmaf(wv[2], x0.z, fmaf(wv[3], x0.w, a));
            a = fmaf(wv[4], x1.x, fmaf(wv[5], x1.y, a));
            a = fmaf(wv[6], x1.z, fmaf(wv[7], x1.w, a));
            acc[m] = a;
          }
        }
      }
    }
    for (int m = 0; m < cnt; m++) {
      acc[m] += __shfl_xor(acc[m], 16, 32);
      if (lane < 16) sz[m][w * 16 + lane] = acc[m];
    }
  }
  __syncthreads();

  if (w < cnt) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = sz[w][j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
    const float* sv = svh + (size_t)e * (size_t)(2 * mid) + (size_t)ty * 128u;
    float* dst = out + (size_t)(start + w) * (size_t)(2 * mid) + (size_t)ty * 128u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = j * 32 + lane;
      dst[r] = v[j] * hv2::kRs128 * sv[r];
    }
  }
}

__global__ __launch_bounds__(256) void k_ht4r_mid_rot_grp(
    const float* __restrict__ guv, const float* __restrict__ dn_suh,
    const MoeTile* __restrict__ tiles, const int* __restrict__ ntiles,
    float* __restrict__ hid, int mid) {
  const int ti = (int)blockIdx.x;
  if (ti >= *ntiles) return;
  const MoeTile mt = tiles[ti];
  const int e = mt.expert;
  const int start = mt.first;
  const int cnt = mt.count;
  const int lane = (int)threadIdx.x & 31;
  const int b = (int)threadIdx.x >> 5;
  if (b >= (mid >> 7)) return;

  const float* su = dn_suh + (size_t)e * (size_t)mid + (size_t)b * 128u;
  float suv[4];
#pragma unroll
  for (int j = 0; j < 4; j++) suv[j] = su[j * 32 + lane];

  for (int m = 0; m < cnt; m++) {
    const int slot = start + m;
    const float* g_ptr = guv + (size_t)slot * (size_t)(2 * mid) + (size_t)b * 128u;
    const float* u_ptr = g_ptr + mid;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = j * 32 + lane;
      const float g = g_ptr[i];
      v[j] = (g / (1.0f + __expf(-g))) * u_ptr[i] * suv[j];
    }
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
    float* dst = hid + (size_t)slot * (size_t)mid + (size_t)b * 128u;
#pragma unroll
    for (int j = 0; j < 4; j++) dst[j * 32 + lane] = v[j] * hv2::kRs128;
  }
}

// Fused 16-wave (512-thread) expert-grouped verify gate_up + SiLU*up + dn.suh + FWHT-128 -> hid for ht4/ht3.
// Consumes k_moe_group2 / k_moe_group output (gexp, gn, gsl[stride=48], ngrp).
// Block: 512 threads (16 waves): waves 0..7 compute gate (which=0), waves 8..15 compute up
// (which=1), with 4-wide weight prefetch (cw[4]) and TM=2 scalar accumulators.
template <int Mode>
__global__ __launch_bounds__(512, 2) void k_ht43_moe_gu_mid_g2(
    const uint8_t* __restrict__ codes, const float* __restrict__ gu_svh,
    const float* __restrict__ dn_suh, const float* __restrict__ x_rot,
    const int* __restrict__ gexp, const int* __restrict__ gn,
    const int* __restrict__ gsl, const int* __restrict__ ngrp,
    float* __restrict__ hid, int d, int mid, int k) {
  static_assert(Mode >= 1 && Mode <= 4, "k_ht43_moe_gu_mid_g2 is for Mode 1..4");
  const int grp = (int)blockIdx.y;
  if (grp >= *ngrp) return;
  const int e = gexp[grp];
  const int ns = gn[grp];
  const int* sl = gsl + grp * 48;
  const int ty_pair = (int)blockIdx.x;
  const int nty_half = mid >> 7;
  const int ntx = d >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;      // 0..15
  const int which = w >> 3;    // 0 = gate, 1 = up
  const int q = w & 7;         // 0..7
  const int lane_hi8 = (lane >> 4) * 8;

  __shared__ float sz[2][2][128];
  __shared__ int s_slots[2];
  __shared__ int s_toks[2];

  constexpr size_t kGBytes = ht4r::is_l3_mode<Mode>() ? 768u : 1024u;
  constexpr size_t kPairBytes = 16u * kGBytes;
  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty_half + (size_t)ty_pair) * (size_t)ntx * kPairBytes;

  if (ns == 1) {
    const int s0 = sl[0];
    const float* xp_base = x_rot + (size_t)(s0 / k) * (size_t)d;
    float a0 = 0.0f;
    for (int tx = 0; tx < ntx; tx++) {
      const uint8_t* tb = row_tiles + (size_t)tx * kPairBytes;
      const float* xtx = xp_base + tx * 128 + lane_hi8;
#pragma nounroll
      for (int gh = 0; gh < 2; gh++) {
        uint32_t cw[4];
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          cw[gi] = ht4r::load_g_word<Mode>(tb + (size_t)(2 * g + which) * kGBytes, q, lane);
        }
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          uint32_t wh[4];
          ht4r::decode_cw_h4<Mode>(cw[gi], lane, wh);
          a0 = ht4r::dot8_h4_f4(wh, xtx + g * 16, a0);
        }
      }
    }
    a0 += __shfl_xor(a0, 16, 32);
    if (lane < 16) sz[which][0][q * 16 + lane] = a0;
    __syncthreads();
    if (w == 0) {
      float vg[4], vu[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        vg[j] = sz[0][0][j * 32 + lane];
        vu[j] = sz[1][0][j * 32 + lane];
      }
      hv2::fwht128(vg[0], vg[1], vg[2], vg[3], lane);
      hv2::fwht128(vu[0], vu[1], vu[2], vu[3], lane);
      const float* sv_g = gu_svh + (size_t)e * (size_t)(2 * mid) + (size_t)ty_pair * 128u;
      const float* sv_u = sv_g + mid;
      const float* su = dn_suh + (size_t)e * (size_t)mid + (size_t)ty_pair * 128u;
      float vh[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int r = j * 32 + lane;
        const float gv = vg[j] * hv2::kRs128 * sv_g[r];
        const float uv = vu[j] * hv2::kRs128 * sv_u[r];
        vh[j] = (gv / (1.0f + __expf(-gv))) * uv * su[r];
      }
      hv2::fwht128(vh[0], vh[1], vh[2], vh[3], lane);
      float* dst = hid + (size_t)s0 * (size_t)mid + (size_t)ty_pair * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) dst[j * 32 + lane] = vh[j] * hv2::kRs128;
    }
    return;
  }

  for (int b0 = 0; b0 < ns; b0 += 2) {
    const int nb = min(2, ns - b0);
    if (tid < 2) {
      const int s = sl[b0 + (tid < nb ? tid : 0)];
      s_slots[tid] = s;
      s_toks[tid] = s / k;
    }
    __syncthreads();
    const float* xp0 = x_rot + (size_t)s_toks[0] * (size_t)d;
    const float* xp1 = x_rot + (size_t)s_toks[1] * (size_t)d;
    float a0 = 0.0f, a1 = 0.0f;
    for (int tx = 0; tx < ntx; tx++) {
      const uint8_t* tb = row_tiles + (size_t)tx * kPairBytes;
      const int base_col = tx * 128 + lane_hi8;
#pragma nounroll
      for (int gh = 0; gh < 2; gh++) {
        uint32_t cw[4];
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          cw[gi] = ht4r::load_g_word<Mode>(tb + (size_t)(2 * g + which) * kGBytes, q, lane);
        }
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          uint32_t wh[4];
          ht4r::decode_cw_h4<Mode>(cw[gi], lane, wh);
          const int col = base_col + g * 16;
          a0 = ht4r::dot8_h4_f4(wh, xp0 + col, a0);
          if (nb > 1) a1 = ht4r::dot8_h4_f4(wh, xp1 + col, a1);
        }
      }
    }
    a0 += __shfl_xor(a0, 16, 32);
    if (lane < 16) sz[which][0][q * 16 + lane] = a0;
    if (nb > 1) {
      a1 += __shfl_xor(a1, 16, 32);
      if (lane < 16) sz[which][1][q * 16 + lane] = a1;
    }
    __syncthreads();
    if (w < nb) {
      float vg[4], vu[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        vg[j] = sz[0][w][j * 32 + lane];
        vu[j] = sz[1][w][j * 32 + lane];
      }
      hv2::fwht128(vg[0], vg[1], vg[2], vg[3], lane);
      hv2::fwht128(vu[0], vu[1], vu[2], vu[3], lane);
      const float* sv_g = gu_svh + (size_t)e * (size_t)(2 * mid) + (size_t)ty_pair * 128u;
      const float* sv_u = sv_g + mid;
      const float* su = dn_suh + (size_t)e * (size_t)mid + (size_t)ty_pair * 128u;
      float vh[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int r = j * 32 + lane;
        const float gv = vg[j] * hv2::kRs128 * sv_g[r];
        const float uv = vu[j] * hv2::kRs128 * sv_u[r];
        vh[j] = (gv / (1.0f + __expf(-gv))) * uv * su[r];
      }
      hv2::fwht128(vh[0], vh[1], vh[2], vh[3], lane);
      float* dst = hid + (size_t)s_slots[w] * (size_t)mid + (size_t)ty_pair * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) dst[j * 32 + lane] = vh[j] * hv2::kRs128;
    }
    if (b0 + 2 < ns) __syncthreads();
  }
}

// Expert-grouped verify down_proj consuming k_moe_group2 / k_moe_group output.
// Targets <=96 VGPRs (4 WG/CU = 32 waves/CU) via 2-wide prefetch in ns>1 and non-unrolled m loop.
template <int Mode>
__global__ __launch_bounds__(256, 4) void k_ht4r_moe_dn_g2(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const float* __restrict__ hid, const float* __restrict__ topw,
    const int* __restrict__ gexp, const int* __restrict__ gn,
    const int* __restrict__ gsl, const int* __restrict__ ngrp,
    float* __restrict__ pairs, int d, int mid, int k, int id_stride) {
  const int grp = (int)blockIdx.y;
  if (grp >= *ngrp) return;
  const int e = gexp[grp];
  const int ns = gn[grp];
  const int* sl = gsl + grp * 48;
  const int ty = (int)blockIdx.x;
  const int nty = d >> 7;
  const int ntx = mid >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int lane_hi8 = (lane >> 4) * 8;

  __shared__ float sz[2][128];
  __shared__ int s_slots[2];

  constexpr size_t kGBytes = ht4r::is_l3_mode<Mode>() ? 768u : 1024u;
  constexpr size_t kTileBytes = 8u * kGBytes;
  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * kTileBytes;

  if (ns == 1) {
    const int s0 = sl[0];
    const float* hp_base = hid + (size_t)s0 * (size_t)mid;
    float a0 = 0.0f;
    for (int tx = 0; tx < ntx; tx++) {
      const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
      const float* htx = hp_base + tx * 128 + lane_hi8;
#pragma nounroll
      for (int gh = 0; gh < 2; gh++) {
        uint32_t cw[4];
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          cw[gi] = ht4r::load_g_word<Mode>(tb + (size_t)g * kGBytes, w, lane);
        }
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          uint32_t wh[4];
          ht4r::decode_cw_h4<Mode>(cw[gi], lane, wh);
          a0 = ht4r::dot8_h4_f4(wh, htx + g * 16, a0);
        }
      }
    }
    a0 += __shfl_xor(a0, 16, 32);
    if (lane < 16) sz[0][w * 16 + lane] = a0;
    __syncthreads();
    if (w == 0) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = sz[0][j * 32 + lane];
      hv2::fwht128(v[0], v[1], v[2], v[3], lane);
      const float* sv = svh + (size_t)e * (size_t)d + (size_t)ty * 128u;
      const int p0 = s0 / k;
      const float scale = hv2::kRs128 * topw[(size_t)p0 * id_stride + (s0 - p0 * k)];
      float* dst = pairs + (size_t)s0 * (size_t)d + (size_t)ty * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int r = j * 32 + lane;
        dst[r] = v[j] * scale * sv[r];
      }
    }
    return;
  }

  for (int b0 = 0; b0 < ns; b0 += 2) {
    const int nb = min(2, ns - b0);
    if (tid < 2) s_slots[tid] = sl[b0 + (tid < nb ? tid : 0)];
    __syncthreads();
    const float* hp0 = hid + (size_t)s_slots[0] * (size_t)mid;
    const float* hp1 = hid + (size_t)s_slots[1] * (size_t)mid;
    float a0 = 0.0f, a1 = 0.0f;
    for (int tx = 0; tx < ntx; tx++) {
      const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
      const int base_col = tx * 128 + lane_hi8;
#pragma nounroll
      for (int gh = 0; gh < 2; gh++) {
        uint32_t cw[4];
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          cw[gi] = ht4r::load_g_word<Mode>(tb + (size_t)g * kGBytes, w, lane);
        }
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          uint32_t wh[4];
          ht4r::decode_cw_h4<Mode>(cw[gi], lane, wh);
          const int col = base_col + g * 16;
          a0 = ht4r::dot8_h4_f4(wh, hp0 + col, a0);
          if (nb > 1) a1 = ht4r::dot8_h4_f4(wh, hp1 + col, a1);
        }
      }
    }
    a0 += __shfl_xor(a0, 16, 32);
    if (lane < 16) sz[0][w * 16 + lane] = a0;
    if (nb > 1) {
      a1 += __shfl_xor(a1, 16, 32);
      if (lane < 16) sz[1][w * 16 + lane] = a1;
    }
    __syncthreads();
    if (w < nb) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = sz[w][j * 32 + lane];
      hv2::fwht128(v[0], v[1], v[2], v[3], lane);
      const float* sv = svh + (size_t)e * (size_t)d + (size_t)ty * 128u;
      const int sw = s_slots[w];
      const int pw = sw / k;
      const float scale = hv2::kRs128 * topw[(size_t)pw * id_stride + (sw - pw * k)];
      float* dst = pairs + (size_t)sw * (size_t)d + (size_t)ty * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int r = j * 32 + lane;
        dst[r] = v[j] * scale * sv[r];
      }
    }
    if (b0 + 2 < ns) __syncthreads();
  }
}

__global__ __launch_bounds__(256) void k_ht4r_reduce_slot_f32(
    const float* __restrict__ pairs, const float* __restrict__ ey,
    const float* __restrict__ sg, float* __restrict__ acc_out, int P, int d, int k) {
  const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
  if (idx >= (size_t)P * (size_t)d) return;
  const int p = (int)(idx / (size_t)d);
  const int col = (int)(idx - (size_t)p * (size_t)d);
  const float* base = pairs + (size_t)p * (size_t)k * (size_t)d + (size_t)col;
  float s = 0.0f;
  for (int i = 0; i < k; i++) s += base[(size_t)i * (size_t)d];
  if (ey && sg) {
    const float g = sg[p];
    s += ey[idx] / (1.0f + __expf(-g));
  }
  acc_out[idx] = s;
}

template <int Mode, int MaxCnt = 8>
__global__ __launch_bounds__(256) void k_ht4r_moe_dn_grp(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const float* __restrict__ hid, const float* __restrict__ pweight,
    const MoeTile* __restrict__ tiles, const int* __restrict__ ntiles,
    float* __restrict__ pairs, int d, int mid) {
  const int ti = (int)blockIdx.y;
  if (ti >= *ntiles) return;
  const MoeTile mt = tiles[ti];
  const int e = mt.expert;
  const int start = mt.first;
  const int cnt = mt.count;  // 1..MaxCnt
  const int ty = (int)blockIdx.x;
  const int nty = d >> 7;
  const int ntx = mid >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int lane_hi8 = (lane >> 4) * 8;

  __shared__ float sz[MaxCnt][128];

  constexpr size_t kGBytes = ht4r::is_l3_mode<Mode>() ? 768u : 1024u;
  constexpr size_t kTileBytes = 8u * kGBytes;
  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * kTileBytes;

  if (cnt == 1) {
    const float* hp_base = hid + (size_t)start * (size_t)mid;
    float a0 = 0.0f;
    for (int tx = 0; tx < ntx; tx++) {
      const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
      const float* htx = hp_base + tx * 128 + lane_hi8;
#pragma unroll
      for (int gh = 0; gh < 2; gh++) {
        uint32_t cw[4];
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          cw[gi] = ht4r::load_g_word<Mode>(tb + (size_t)g * kGBytes, w, lane);
        }
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          uint32_t wh[4];
          ht4r::decode_cw_h4<Mode>(cw[gi], lane, wh);
          a0 = ht4r::dot8_h4_f4(wh, htx + g * 16, a0);
        }
      }
    }
    a0 += __shfl_xor(a0, 16, 32);
    if (lane < 16) sz[0][w * 16 + lane] = a0;
  } else {
    float acc[MaxCnt];
#pragma unroll
    for (int m = 0; m < MaxCnt; m++) acc[m] = 0.0f;

    for (int tx = 0; tx < ntx; tx++) {
      const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
#pragma unroll
      for (int gh = 0; gh < 2; gh++) {
        uint32_t cw[4];
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          cw[gi] = ht4r::load_g_word<Mode>(tb + (size_t)g * kGBytes, w, lane);
        }
#pragma unroll
        for (int gi = 0; gi < 4; gi++) {
          const int g = gh * 4 + gi;
          float wv[8];
          ht4r::decode_word_val8<Mode>(cw[gi], lane, wv);
          const int col = tx * 128 + g * 16 + lane_hi8;
          for (int m = 0; m < cnt; m++) {
            const float* xp = hid + (size_t)(start + m) * (size_t)mid + col;
            const float4 x0 = *(const float4*)xp;
            const float4 x1 = *(const float4*)(xp + 4);
            float a = acc[m];
            a = fmaf(wv[0], x0.x, fmaf(wv[1], x0.y, a));
            a = fmaf(wv[2], x0.z, fmaf(wv[3], x0.w, a));
            a = fmaf(wv[4], x1.x, fmaf(wv[5], x1.y, a));
            a = fmaf(wv[6], x1.z, fmaf(wv[7], x1.w, a));
            acc[m] = a;
          }
        }
      }
    }
    for (int m = 0; m < cnt; m++) {
      acc[m] += __shfl_xor(acc[m], 16, 32);
      if (lane < 16) sz[m][w * 16 + lane] = acc[m];
    }
  }
  __syncthreads();

  if (w < cnt) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = sz[w][j * 32 + lane];
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
    const float* sv = svh + (size_t)e * (size_t)d + (size_t)ty * 128u;
    const float scale = hv2::kRs128 * pweight[start + w];
    float* dst = pairs + (size_t)(start + w) * (size_t)d + (size_t)ty * 128u;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = j * 32 + lane;
      dst[r] = v[j] * scale * sv[r];
    }
  }
}

__global__ __launch_bounds__(256) void k_ht4r_reduce_f32(
    const float* __restrict__ pairs, const int* __restrict__ pairids,
    const float* __restrict__ ey, const float* __restrict__ sg,
    float* __restrict__ acc_out, int P, int d, int k) {
  const size_t idx = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
  if (idx >= (size_t)P * (size_t)d) return;
  const int p = (int)(idx / (size_t)d);
  const int col = (int)(idx - (size_t)p * (size_t)d);
  const int* pids = pairids + (size_t)p * (size_t)k;
  float s = 0.0f;
  for (int i = 0; i < k; i++) s += pairs[(size_t)pids[i] * (size_t)d + (size_t)col];
  if (ey && sg) {
    const float g = sg[p];
    s += ey[idx] / (1.0f + __expf(-g));
  }
  acc_out[idx] = s;
}

QWENOX_TU_API void launch_k_ht43_moe_gu_mid_g2(int max_groups, const uint8_t* codes,
                                               const float* gu_svh, const float* dn_suh,
                                               const float* x_rot, const int* gexp, const int* gn,
                                               const int* gsl, const int* ngrp, float* hid,
                                               int d, int mid, int k, hipStream_t st_, int mode) {
  const dim3 grid((unsigned)(mid / 128), (unsigned)max_groups, 1);
  if (mode == 4)
    k_ht43_moe_gu_mid_g2<4><<<grid, 512, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, gexp, gn, gsl, ngrp, hid, d, mid, k);
  else if (mode == 3)
    k_ht43_moe_gu_mid_g2<3><<<grid, 512, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, gexp, gn, gsl, ngrp, hid, d, mid, k);
  else if (mode == 2)
    k_ht43_moe_gu_mid_g2<2><<<grid, 512, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, gexp, gn, gsl, ngrp, hid, d, mid, k);
  else
    k_ht43_moe_gu_mid_g2<1><<<grid, 512, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, gexp, gn, gsl, ngrp, hid, d, mid, k);
}

QWENOX_TU_API void launch_k_ht4r_moe_dn_g2(int max_groups, const uint8_t* codes, const float* svh,
                                           const float* hid, const float* topw, const int* gexp,
                                           const int* gn, const int* gsl, const int* ngrp,
                                           float* pairs, int d, int mid, int k, int id_stride,
                                           hipStream_t st_, int mode) {
  const dim3 grid((unsigned)(d / 128), (unsigned)max_groups, 1);
  if (mode == 4)
    k_ht4r_moe_dn_g2<4><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topw, gexp, gn, gsl, ngrp, pairs, d, mid, k, id_stride);
  else if (mode == 3)
    k_ht4r_moe_dn_g2<3><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topw, gexp, gn, gsl, ngrp, pairs, d, mid, k, id_stride);
  else if (mode == 2)
    k_ht4r_moe_dn_g2<2><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topw, gexp, gn, gsl, ngrp, pairs, d, mid, k, id_stride);
  else if (mode == 1)
    k_ht4r_moe_dn_g2<1><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topw, gexp, gn, gsl, ngrp, pairs, d, mid, k, id_stride);
  else
    k_ht4r_moe_dn_g2<0><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topw, gexp, gn, gsl, ngrp, pairs, d, mid, k, id_stride);
}

// FP16-activation / v_dot2acc_f32_f16 expert-grouped verify gate_up + SiLU*up + dn.suh + FWHT-128 -> hid16.
// 256t coalesced uint4 -> LDS (L3: 12 KB, L4: 16 KB) + tx+1 register prefetch + shared x loads across gate/up;
// single-pass up to TM=5 tokens per expert (eliminates DRAM weight re-reads for P<=5 MTP verify).
template <int Mode>
__global__ __launch_bounds__(256) void k_ht43_moe_gu_mid_g2_h(
    const uint8_t* __restrict__ codes, const float* __restrict__ gu_svh,
    const float* __restrict__ dn_suh, const __half* __restrict__ x_rot,
    const int* __restrict__ gexp, const int* __restrict__ gn,
    const int* __restrict__ gsl, const int* __restrict__ ngrp,
    __half* __restrict__ hid, int d, int mid, int k) {
  static_assert(Mode >= 1 && Mode <= 4, "k_ht43_moe_gu_mid_g2_h is for Mode 1..4");
  const int grp = (int)blockIdx.y;
  if (grp >= *ngrp) return;
  const int e = gexp[grp];
  const int ns = gn[grp];
  const int* sl = gsl + grp * 48;
  const int ty_pair = (int)blockIdx.x;
  const int nty_half = mid >> 7;
  const int ntx = d >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;  // 0..7
  const int lane_hi8 = (lane >> 4) * 8;

  constexpr bool kL3 = ht4r::is_l3_mode<Mode>();
  constexpr size_t kPairBytes = kL3 ? (16u * 768u) : (16u * 1024u);
  // After the last weight read, reuse the tile for the gate/up FWHT
  // exchange. The end-of-pass barrier protects the next tile load.
  __shared__ __attribute__((aligned(16))) uint32_t s_tile[kL3 ? 3072 : 4096];
  auto sz = reinterpret_cast<float (*)[5][128]>(s_tile);

  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty_half + (size_t)ty_pair) * (size_t)ntx * kPairBytes;

  const int end_bit = 24 * lane + 24;
  const int iw_end = (end_bit - 1) >> 5;
  const int iw_prev = iw_end ? (iw_end - 1) : 23;
  const int rsh = 32 - (end_bit - (iw_end << 5));

  if (ns == 1) {
    const int s0 = sl[0];
    const __half* xp0 = x_rot + (size_t)(s0 / k) * (size_t)d;
    float ag = 0.0f, au = 0.0f;
    if (ntx > 0) {
      const uint4* sp = (const uint4*)row_tiles;
      uint4 p0 = sp[tid], p1 = sp[tid + 256], p2 = sp[tid + 512];
      uint4 p3 = kL3 ? make_uint4(0, 0, 0, 0) : sp[tid + 768];
      for (int tx = 0; tx < ntx; tx++) {
        if (tx > 0) ht4r::lds_sync();
        uint4* dst4 = (uint4*)s_tile;
        dst4[tid] = p0;
        dst4[tid + 256] = p1;
        dst4[tid + 512] = p2;
        if constexpr (!kL3) dst4[tid + 768] = p3;
        ht4r::lds_sync();
        if (tx + 1 < ntx) {
          const uint4* sn = (const uint4*)(row_tiles + (size_t)(tx + 1) * kPairBytes);
          p0 = sn[tid];
          p1 = sn[tid + 256];
          p2 = sn[tid + 512];
          if constexpr (!kL3) p3 = sn[tid + 768];
        }
        const __half* xtx = xp0 + tx * 128 + lane_hi8;
#pragma unroll
        for (int g = 0; g < 8; g++) {
          const uint4 xv = *(const uint4*)(xtx + g * 16);
          uint32_t wh[4];
          if constexpr (kL3) {
            ht4r::decode_l3_lds_h4<Mode>(s_tile + (2 * g) * 192 + w * 24, iw_end, iw_prev, rsh, wh);
            ag = ht4r::dot8_h4_xv(wh, xv, ag);
            ht4r::decode_l3_lds_h4<Mode>(s_tile + (2 * g + 1) * 192 + w * 24, iw_end, iw_prev, rsh,
                                         wh);
            au = ht4r::dot8_h4_xv(wh, xv, au);
          } else {
            ht4r::decode_cw_h4<Mode>(s_tile[(2 * g) * 256 + w * 32 + lane], lane, wh);
            ag = ht4r::dot8_h4_xv(wh, xv, ag);
            ht4r::decode_cw_h4<Mode>(s_tile[(2 * g + 1) * 256 + w * 32 + lane], lane, wh);
            au = ht4r::dot8_h4_xv(wh, xv, au);
          }
        }
      }
    }
    __syncthreads();  // s_tile -> sz
    ag += __shfl_xor(ag, 16, 32);
    au += __shfl_xor(au, 16, 32);
    if (lane < 16) {
      sz[0][0][w * 16 + lane] = ag;
      sz[1][0][w * 16 + lane] = au;
    }
    __syncthreads();
    if (w == 0) {
      float vg[4], vu[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        vg[j] = sz[0][0][j * 32 + lane];
        vu[j] = sz[1][0][j * 32 + lane];
      }
      hv2::fwht128(vg[0], vg[1], vg[2], vg[3], lane);
      hv2::fwht128(vu[0], vu[1], vu[2], vu[3], lane);
      const float* sv_g = gu_svh + (size_t)e * (size_t)(2 * mid) + (size_t)ty_pair * 128u;
      const float* sv_u = sv_g + mid;
      const float* su = dn_suh + (size_t)e * (size_t)mid + (size_t)ty_pair * 128u;
      float vh[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int r = j * 32 + lane;
        const float gv = vg[j] * hv2::kRs128 * sv_g[r];
        const float uv = vu[j] * hv2::kRs128 * sv_u[r];
        vh[j] = (gv / (1.0f + __expf(-gv))) * uv * su[r];
      }
      hv2::fwht128(vh[0], vh[1], vh[2], vh[3], lane);
      __half* dst = hid + (size_t)s0 * (size_t)mid + (size_t)ty_pair * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) dst[j * 32 + lane] = __float2half(vh[j] * hv2::kRs128);
    }
    return;
  }

  for (int b0 = 0; b0 < ns; b0 += 5) {
    const int nb = min(5, ns - b0);
    const int s0 = sl[b0];
    const int s1 = (nb > 1) ? sl[b0 + 1] : s0;
    const int s2 = (nb > 2) ? sl[b0 + 2] : s0;
    const int s3 = (nb > 3) ? sl[b0 + 3] : s0;
    const int s4 = (nb > 4) ? sl[b0 + 4] : s0;
    const __half* xp0 = x_rot + (size_t)(s0 / k) * (size_t)d;
    const __half* xp1 = x_rot + (size_t)(s1 / k) * (size_t)d;
    const __half* xp2 = x_rot + (size_t)(s2 / k) * (size_t)d;
    const __half* xp3 = x_rot + (size_t)(s3 / k) * (size_t)d;
    const __half* xp4 = x_rot + (size_t)(s4 / k) * (size_t)d;
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f;
    if (ntx > 0) {
      const uint4* sp = (const uint4*)row_tiles;
      uint4 p0 = sp[tid], p1 = sp[tid + 256], p2 = sp[tid + 512];
      uint4 p3 = kL3 ? make_uint4(0, 0, 0, 0) : sp[tid + 768];
      for (int tx = 0; tx < ntx; tx++) {
        if (tx > 0) ht4r::lds_sync();
        uint4* dst4 = (uint4*)s_tile;
        dst4[tid] = p0;
        dst4[tid + 256] = p1;
        dst4[tid + 512] = p2;
        if constexpr (!kL3) dst4[tid + 768] = p3;
        ht4r::lds_sync();
        if (tx + 1 < ntx) {
          const uint4* sn = (const uint4*)(row_tiles + (size_t)(tx + 1) * kPairBytes);
          p0 = sn[tid];
          p1 = sn[tid + 256];
          p2 = sn[tid + 512];
          if constexpr (!kL3) p3 = sn[tid + 768];
        }
        const int base_col = tx * 128 + lane_hi8;
#pragma unroll
        for (int g = 0; g < 8; g++) {
          uint32_t wg[4], wu[4];
          if constexpr (kL3) {
            ht4r::decode_l3_lds_h4<Mode>(s_tile + (2 * g) * 192 + w * 24, iw_end, iw_prev, rsh, wg);
            ht4r::decode_l3_lds_h4<Mode>(s_tile + (2 * g + 1) * 192 + w * 24, iw_end, iw_prev, rsh,
                                         wu);
          } else {
            ht4r::decode_cw_h4<Mode>(s_tile[(2 * g) * 256 + w * 32 + lane], lane, wg);
            ht4r::decode_cw_h4<Mode>(s_tile[(2 * g + 1) * 256 + w * 32 + lane], lane, wu);
          }
          const int col = base_col + g * 16;
          uint4 xv = *(const uint4*)(xp0 + col);
          ag0 = ht4r::dot8_h4_xv(wg, xv, ag0);
          au0 = ht4r::dot8_h4_xv(wu, xv, au0);
          if (nb > 1) {
            xv = *(const uint4*)(xp1 + col);
            ag1 = ht4r::dot8_h4_xv(wg, xv, ag1);
            au1 = ht4r::dot8_h4_xv(wu, xv, au1);
          }
          if (nb > 2) {
            xv = *(const uint4*)(xp2 + col);
            ag2 = ht4r::dot8_h4_xv(wg, xv, ag2);
            au2 = ht4r::dot8_h4_xv(wu, xv, au2);
          }
          if (nb > 3) {
            xv = *(const uint4*)(xp3 + col);
            ag3 = ht4r::dot8_h4_xv(wg, xv, ag3);
            au3 = ht4r::dot8_h4_xv(wu, xv, au3);
          }
          if (nb > 4) {
            xv = *(const uint4*)(xp4 + col);
            ag4 = ht4r::dot8_h4_xv(wg, xv, ag4);
            au4 = ht4r::dot8_h4_xv(wu, xv, au4);
          }
        }
      }
    }
    __syncthreads();  // s_tile -> sz
    ag0 += __shfl_xor(ag0, 16, 32);
    au0 += __shfl_xor(au0, 16, 32);
    if (lane < 16) {
      sz[0][0][w * 16 + lane] = ag0;
      sz[1][0][w * 16 + lane] = au0;
    }
    if (nb > 1) {
      ag1 += __shfl_xor(ag1, 16, 32);
      au1 += __shfl_xor(au1, 16, 32);
      if (lane < 16) {
        sz[0][1][w * 16 + lane] = ag1;
        sz[1][1][w * 16 + lane] = au1;
      }
    }
    if (nb > 2) {
      ag2 += __shfl_xor(ag2, 16, 32);
      au2 += __shfl_xor(au2, 16, 32);
      if (lane < 16) {
        sz[0][2][w * 16 + lane] = ag2;
        sz[1][2][w * 16 + lane] = au2;
      }
    }
    if (nb > 3) {
      ag3 += __shfl_xor(ag3, 16, 32);
      au3 += __shfl_xor(au3, 16, 32);
      if (lane < 16) {
        sz[0][3][w * 16 + lane] = ag3;
        sz[1][3][w * 16 + lane] = au3;
      }
    }
    if (nb > 4) {
      ag4 += __shfl_xor(ag4, 16, 32);
      au4 += __shfl_xor(au4, 16, 32);
      if (lane < 16) {
        sz[0][4][w * 16 + lane] = ag4;
        sz[1][4][w * 16 + lane] = au4;
      }
    }
    __syncthreads();
    if (w < nb) {
      float vg[4], vu[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        vg[j] = sz[0][w][j * 32 + lane];
        vu[j] = sz[1][w][j * 32 + lane];
      }
      hv2::fwht128(vg[0], vg[1], vg[2], vg[3], lane);
      hv2::fwht128(vu[0], vu[1], vu[2], vu[3], lane);
      const float* sv_g = gu_svh + (size_t)e * (size_t)(2 * mid) + (size_t)ty_pair * 128u;
      const float* sv_u = sv_g + mid;
      const float* su = dn_suh + (size_t)e * (size_t)mid + (size_t)ty_pair * 128u;
      float vh[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int r = j * 32 + lane;
        const float gv = vg[j] * hv2::kRs128 * sv_g[r];
        const float uv = vu[j] * hv2::kRs128 * sv_u[r];
        vh[j] = (gv / (1.0f + __expf(-gv))) * uv * su[r];
      }
      hv2::fwht128(vh[0], vh[1], vh[2], vh[3], lane);
      __half* dst = hid + (size_t)sl[b0 + w] * (size_t)mid + (size_t)ty_pair * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) dst[j * 32 + lane] = __float2half(vh[j] * hv2::kRs128);
    }
    if (b0 + 5 < ns) __syncthreads();
  }
}

// FP16-activation / v_dot2acc_f32_f16 expert-grouped verify down_proj -> FP32 pairs.
// Single-pass up to TM=5 tokens per expert; HT and HT3 use double-buffered LDS.
template <int Mode>
__global__ __launch_bounds__(256, 3) void k_ht4r_moe_dn_g2_h(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const __half* __restrict__ hid, const float* __restrict__ topw,
    const int* __restrict__ gexp, const int* __restrict__ gn,
    const int* __restrict__ gsl, const int* __restrict__ ngrp,
    float* __restrict__ pairs, int d, int mid, int k, int id_stride) {
  const int grp = (int)blockIdx.y;
  if (grp >= *ngrp) return;
  const int e = gexp[grp];
  const int ns = gn[grp];
  const int* sl = gsl + grp * 48;
  const int ty = (int)blockIdx.x;
  const int nty = d >> 7;
  const int ntx = mid >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int lane_hi8 = (lane >> 4) * 8;

  constexpr bool kL3 = ht4r::is_l3_mode<Mode>();
  // HT4 (mode 1) uses the same contiguous uint4 reads as HT3, with
  // all threads loading the second half. HT4R and mode 3 stay direct.
  constexpr bool kUseLds = kL3 || Mode == 1;
  constexpr int kSecond = kL3 ? 128 : 256;
  constexpr size_t kGBytes = kL3 ? 768u : 1024u;
  constexpr size_t kTileBytes = 8u * kGBytes;
  __shared__ __attribute__((aligned(16))) uint32_t s_tile[2][kUseLds ? kTileBytes / 4 : 1];
  __shared__ float sz[5][128];

  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * kTileBytes;

  if (ns == 1) {
    const int s0 = sl[0];
    const __half* hp_base = hid + (size_t)s0 * (size_t)mid;
    float a0 = 0.0f;
    if constexpr (kUseLds) {
      const int end_bit = 24 * lane + 24;
      const int iw_end = (end_bit - 1) >> 5;
      const int iw_prev = iw_end ? (iw_end - 1) : 23;
      const int rsh = 32 - (end_bit - (iw_end << 5));
      if (ntx > 0) {
        const uint4* sp = (const uint4*)row_tiles;
        uint4 p0 = sp[tid];
        uint4 p1 = (tid < kSecond) ? sp[tid + 256] : make_uint4(0, 0, 0, 0);
        for (int tx = 0; tx < ntx; tx++) {
          const int cur = tx & 1;
          uint4* dst4 = (uint4*)s_tile[cur];
          dst4[tid] = p0;
          if (tid < kSecond) dst4[tid + 256] = p1;
          ht4r::lds_sync();
          if (tx + 1 < ntx) {
            const uint4* sn = (const uint4*)(row_tiles + (size_t)(tx + 1) * kTileBytes);
            p0 = sn[tid];
            if (tid < kSecond) p1 = sn[tid + 256];
          }
          const __half* htx = hp_base + tx * 128 + lane_hi8;
#pragma unroll
          for (int g = 0; g < 8; g++) {
            uint32_t wh[4];
            if constexpr (kL3)
              ht4r::decode_l3_lds_h4<Mode>(s_tile[cur] + g * 192 + w * 24, iw_end, iw_prev, rsh, wh);
            else
              ht4r::decode_cw_h4<Mode>(s_tile[cur][g * 256 + tid], lane, wh);
            a0 = ht4r::dot8_h4_h4(wh, htx + g * 16, a0);
          }
        }
      }
    } else {
      for (int tx = 0; tx < ntx; tx++) {
        const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
        const __half* htx = hp_base + tx * 128 + lane_hi8;
#pragma nounroll
        for (int gh = 0; gh < 2; gh++) {
          uint32_t cw[4];
#pragma unroll
          for (int gi = 0; gi < 4; gi++) {
            const int g = gh * 4 + gi;
            cw[gi] = ht4r::load_g_word<Mode>(tb + (size_t)g * 1024u, w, lane);
          }
#pragma unroll
          for (int gi = 0; gi < 4; gi++) {
            const int g = gh * 4 + gi;
            uint32_t wh[4];
            ht4r::decode_cw_h4<Mode>(cw[gi], lane, wh);
            a0 = ht4r::dot8_h4_h4(wh, htx + g * 16, a0);
          }
        }
      }
    }
    a0 += __shfl_xor(a0, 16, 32);
    if (lane < 16) sz[0][w * 16 + lane] = a0;
    __syncthreads();
    if (w == 0) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = sz[0][j * 32 + lane];
      hv2::fwht128(v[0], v[1], v[2], v[3], lane);
      const float* sv = svh + (size_t)e * (size_t)d + (size_t)ty * 128u;
      const int p0 = s0 / k;
      const float scale = hv2::kRs128 * topw[(size_t)p0 * id_stride + (s0 - p0 * k)];
      float* dst = pairs + (size_t)s0 * (size_t)d + (size_t)ty * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int r = j * 32 + lane;
        dst[r] = v[j] * scale * sv[r];
      }
    }
    return;
  }

  for (int b0 = 0; b0 < ns; b0 += 5) {
    const int nb = min(5, ns - b0);
    const int s0 = sl[b0];
    const int s1 = (nb > 1) ? sl[b0 + 1] : s0;
    const int s2 = (nb > 2) ? sl[b0 + 2] : s0;
    const int s3 = (nb > 3) ? sl[b0 + 3] : s0;
    const int s4 = (nb > 4) ? sl[b0 + 4] : s0;
    const __half* hp0 = hid + (size_t)s0 * (size_t)mid;
    const __half* hp1 = hid + (size_t)s1 * (size_t)mid;
    const __half* hp2 = hid + (size_t)s2 * (size_t)mid;
    const __half* hp3 = hid + (size_t)s3 * (size_t)mid;
    const __half* hp4 = hid + (size_t)s4 * (size_t)mid;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    if constexpr (kUseLds) {
      const int end_bit = 24 * lane + 24;
      const int iw_end = (end_bit - 1) >> 5;
      const int iw_prev = iw_end ? (iw_end - 1) : 23;
      const int rsh = 32 - (end_bit - (iw_end << 5));
      if (ntx > 0) {
        const uint4* sp = (const uint4*)row_tiles;
        uint4 p0 = sp[tid];
        uint4 p1 = (tid < kSecond) ? sp[tid + 256] : make_uint4(0, 0, 0, 0);
        for (int tx = 0; tx < ntx; tx++) {
          const int cur = tx & 1;
          uint4* dst4 = (uint4*)s_tile[cur];
          dst4[tid] = p0;
          if (tid < kSecond) dst4[tid + 256] = p1;
          ht4r::lds_sync();
          if (tx + 1 < ntx) {
            const uint4* sn = (const uint4*)(row_tiles + (size_t)(tx + 1) * kTileBytes);
            p0 = sn[tid];
            if (tid < kSecond) p1 = sn[tid + 256];
          }
          const int base_col = tx * 128 + lane_hi8;
#pragma unroll
          for (int g = 0; g < 8; g++) {
            uint32_t wh[4];
            if constexpr (kL3)
              ht4r::decode_l3_lds_h4<Mode>(s_tile[cur] + g * 192 + w * 24, iw_end, iw_prev, rsh, wh);
            else
              ht4r::decode_cw_h4<Mode>(s_tile[cur][g * 256 + tid], lane, wh);
            const int col = base_col + g * 16;
            a0 = ht4r::dot8_h4_h4(wh, hp0 + col, a0);
            if (nb > 1) a1 = ht4r::dot8_h4_h4(wh, hp1 + col, a1);
            if (nb > 2) a2 = ht4r::dot8_h4_h4(wh, hp2 + col, a2);
            if (nb > 3) a3 = ht4r::dot8_h4_h4(wh, hp3 + col, a3);
            if (nb > 4) a4 = ht4r::dot8_h4_h4(wh, hp4 + col, a4);
          }
        }
      }
    } else {
      for (int tx = 0; tx < ntx; tx++) {
        const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
        const int base_col = tx * 128 + lane_hi8;
#pragma nounroll
        for (int gh = 0; gh < 2; gh++) {
          uint32_t cw[4];
#pragma unroll
          for (int gi = 0; gi < 4; gi++) {
            const int g = gh * 4 + gi;
            cw[gi] = ht4r::load_g_word<Mode>(tb + (size_t)g * 1024u, w, lane);
          }
#pragma unroll
          for (int gi = 0; gi < 4; gi++) {
            const int g = gh * 4 + gi;
            uint32_t wh[4];
            ht4r::decode_cw_h4<Mode>(cw[gi], lane, wh);
            const int col = base_col + g * 16;
            a0 = ht4r::dot8_h4_h4(wh, hp0 + col, a0);
            if (nb > 1) a1 = ht4r::dot8_h4_h4(wh, hp1 + col, a1);
            if (nb > 2) a2 = ht4r::dot8_h4_h4(wh, hp2 + col, a2);
            if (nb > 3) a3 = ht4r::dot8_h4_h4(wh, hp3 + col, a3);
            if (nb > 4) a4 = ht4r::dot8_h4_h4(wh, hp4 + col, a4);
          }
        }
      }
    }
    a0 += __shfl_xor(a0, 16, 32);
    if (lane < 16) sz[0][w * 16 + lane] = a0;
    if (nb > 1) {
      a1 += __shfl_xor(a1, 16, 32);
      if (lane < 16) sz[1][w * 16 + lane] = a1;
    }
    if (nb > 2) {
      a2 += __shfl_xor(a2, 16, 32);
      if (lane < 16) sz[2][w * 16 + lane] = a2;
    }
    if (nb > 3) {
      a3 += __shfl_xor(a3, 16, 32);
      if (lane < 16) sz[3][w * 16 + lane] = a3;
    }
    if (nb > 4) {
      a4 += __shfl_xor(a4, 16, 32);
      if (lane < 16) sz[4][w * 16 + lane] = a4;
    }
    __syncthreads();
    if (w < nb) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = sz[w][j * 32 + lane];
      hv2::fwht128(v[0], v[1], v[2], v[3], lane);
      const float* sv = svh + (size_t)e * (size_t)d + (size_t)ty * 128u;
      const int sw = sl[b0 + w];
      const int pw = sw / k;
      const float scale = hv2::kRs128 * topw[(size_t)pw * id_stride + (sw - pw * k)];
      float* dst = pairs + (size_t)sw * (size_t)d + (size_t)ty * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int r = j * 32 + lane;
        dst[r] = v[j] * scale * sv[r];
      }
    }
    if (b0 + 5 < ns) __syncthreads();
  }
}

QWENOX_TU_API void launch_k_ht43_moe_gu_mid_g2_h(int max_groups, const uint8_t* codes,
                                                 const float* gu_svh, const float* dn_suh,
                                                 const __half* x_rot, const int* gexp,
                                                 const int* gn, const int* gsl, const int* ngrp,
                                                 __half* hid, int d, int mid, int k,
                                                 hipStream_t st_, int mode) {
  const dim3 grid((unsigned)(mid / 128), (unsigned)max_groups, 1);
  if (mode == 4)
    k_ht43_moe_gu_mid_g2_h<4><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, gexp, gn, gsl, ngrp, hid, d, mid, k);
  else if (mode == 3)
    k_ht43_moe_gu_mid_g2_h<3><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, gexp, gn, gsl, ngrp, hid, d, mid, k);
  else if (mode == 2)
    k_ht43_moe_gu_mid_g2_h<2><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, gexp, gn, gsl, ngrp, hid, d, mid, k);
  else
    k_ht43_moe_gu_mid_g2_h<1><<<grid, 256, 0, st_>>>(
        codes, gu_svh, dn_suh, x_rot, gexp, gn, gsl, ngrp, hid, d, mid, k);
}

QWENOX_TU_API void launch_k_ht4r_moe_dn_g2_h(int max_groups, const uint8_t* codes, const float* svh,
                                             const __half* hid, const float* topw, const int* gexp,
                                             const int* gn, const int* gsl, const int* ngrp,
                                             float* pairs, int d, int mid, int k, int id_stride,
                                             hipStream_t st_, int mode) {
  const dim3 grid((unsigned)(d / 128), (unsigned)max_groups, 1);
  if (mode == 4)
    k_ht4r_moe_dn_g2_h<4><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topw, gexp, gn, gsl, ngrp, pairs, d, mid, k, id_stride);
  else if (mode == 3)
    k_ht4r_moe_dn_g2_h<3><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topw, gexp, gn, gsl, ngrp, pairs, d, mid, k, id_stride);
  else if (mode == 2)
    k_ht4r_moe_dn_g2_h<2><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topw, gexp, gn, gsl, ngrp, pairs, d, mid, k, id_stride);
  else if (mode == 1)
    k_ht4r_moe_dn_g2_h<1><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topw, gexp, gn, gsl, ngrp, pairs, d, mid, k, id_stride);
  else
    k_ht4r_moe_dn_g2_h<0><<<grid, 256, 0, st_>>>(
        codes, svh, hid, topw, gexp, gn, gsl, ngrp, pairs, d, mid, k, id_stride);
}

QWENOX_TU_API void launch_k_ht4r_reduce_slot_f32(const float* pairs, const float* ey,
                                                 const float* sg, float* acc_out,
                                                 int P, int d, int k, hipStream_t st_) {
  const size_t n = (size_t)P * (size_t)d;
  k_ht4r_reduce_slot_f32<<<(unsigned)((n + 255u) / 256u), 256, 0, st_>>>(
      pairs, ey, sg, acc_out, P, d, k);
}

QWENOX_TU_API void launch_k_ht4r_moe_gu_grp(int max_tiles, const uint8_t* codes, const float* svh,
                                            const float* x_rot, const int* tokidx,
                                            const MoeTile* tiles, const int* ntiles, float* out,
                                            int d, int mid, hipStream_t st_, int mode,
                                            int max_cnt) {
  const dim3 grid((unsigned)((2 * mid) / 128), (unsigned)max_tiles, 1);
  if (max_cnt <= 4) {
    if (mode == 4)
      k_ht4r_moe_gu_grp<4, 4><<<grid, 256, 0, st_>>>(
          codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
    else if (mode == 3)
      k_ht4r_moe_gu_grp<3, 4><<<grid, 256, 0, st_>>>(
          codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
    else if (mode == 2)
      k_ht4r_moe_gu_grp<2, 4><<<grid, 256, 0, st_>>>(
          codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
    else if (mode == 1)
      k_ht4r_moe_gu_grp<1, 4><<<grid, 256, 0, st_>>>(
          codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
    else
      k_ht4r_moe_gu_grp<0, 4><<<grid, 256, 0, st_>>>(
          codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
  } else {
    if (mode == 4)
      k_ht4r_moe_gu_grp<4, 8><<<grid, 256, 0, st_>>>(
          codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
    else if (mode == 3)
      k_ht4r_moe_gu_grp<3, 8><<<grid, 256, 0, st_>>>(
          codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
    else if (mode == 2)
      k_ht4r_moe_gu_grp<2, 8><<<grid, 256, 0, st_>>>(
          codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
    else if (mode == 1)
      k_ht4r_moe_gu_grp<1, 8><<<grid, 256, 0, st_>>>(
          codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
    else
      k_ht4r_moe_gu_grp<0, 8><<<grid, 256, 0, st_>>>(
          codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
  }
}

QWENOX_TU_API void launch_k_ht4r_mid_rot_grp(int max_tiles, const float* guv, const float* dn_suh,
                                             const MoeTile* tiles, const int* ntiles, float* hid,
                                             int mid, hipStream_t st_) {
  k_ht4r_mid_rot_grp<<<dim3((unsigned)max_tiles, 1, 1), (unsigned)((mid / 128) * 32), 0, st_>>>(
      guv, dn_suh, tiles, ntiles, hid, mid);
}

QWENOX_TU_API void launch_k_ht4r_moe_dn_grp(int max_tiles, const uint8_t* codes, const float* svh,
                                            const float* hid, const float* pweight,
                                            const MoeTile* tiles, const int* ntiles, float* pairs,
                                            int d, int mid, hipStream_t st_, int mode,
                                            int max_cnt) {
  const dim3 grid((unsigned)(d / 128), (unsigned)max_tiles, 1);
  if (max_cnt <= 4) {
    if (mode == 4)
      k_ht4r_moe_dn_grp<4, 4><<<grid, 256, 0, st_>>>(
          codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
    else if (mode == 3)
      k_ht4r_moe_dn_grp<3, 4><<<grid, 256, 0, st_>>>(
          codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
    else if (mode == 2)
      k_ht4r_moe_dn_grp<2, 4><<<grid, 256, 0, st_>>>(
          codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
    else if (mode == 1)
      k_ht4r_moe_dn_grp<1, 4><<<grid, 256, 0, st_>>>(
          codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
    else
      k_ht4r_moe_dn_grp<0, 4><<<grid, 256, 0, st_>>>(
          codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
  } else {
    if (mode == 4)
      k_ht4r_moe_dn_grp<4, 8><<<grid, 256, 0, st_>>>(
          codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
    else if (mode == 3)
      k_ht4r_moe_dn_grp<3, 8><<<grid, 256, 0, st_>>>(
          codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
    else if (mode == 2)
      k_ht4r_moe_dn_grp<2, 8><<<grid, 256, 0, st_>>>(
          codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
    else if (mode == 1)
      k_ht4r_moe_dn_grp<1, 8><<<grid, 256, 0, st_>>>(
          codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
    else
      k_ht4r_moe_dn_grp<0, 8><<<grid, 256, 0, st_>>>(
          codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
  }
}

QWENOX_TU_API void launch_k_ht4r_reduce_f32(const float* pairs, const int* pairids,
                                            const float* ey, const float* sg, float* acc_out,
                                            int P, int d, int k, hipStream_t st_) {
  const size_t n = (size_t)P * (size_t)d;
  k_ht4r_reduce_f32<<<(unsigned)((n + 255u) / 256u), 256, 0, st_>>>(
      pairs, pairids, ey, sg, acc_out, P, d, k);
}

// ---- Bucketed FP16 WMMA Prefill Kernels for ht4r (P > 16) ------------------

// Bucketed BN-slot (64 or 128) FP16 WMMA gate_up_proj -> __half guv16[slot][2*mid].
// Grid: (2 * mid / 128, max_tiles) — blockIdx.x = ty so all ty blocks of tile ti
// execute together and hit L2 on x16. Stages 64 K-cols/half-tile with stride 72
// halves (144 B) for zero LDS bank conflicts.
template <int BN, int Mode>
__global__ __launch_bounds__(256) void k_ht4r_wmma_gu(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const __half* __restrict__ x16, const int* __restrict__ tokidx,
    const MoeTile* __restrict__ tiles, const int* __restrict__ ntiles,
    __half* __restrict__ guv16, int d, int mid) {
  static_assert(BN == 16 || BN == 64 || BN == 128, "BN must be 16, 64, or 128");
  constexpr int NPT = BN / 16;
  constexpr int kZRows = (BN < 32) ? BN : 32;
  constexpr int kXStride = 72;   // 64 + 8 halves (144 B, zero bank conflicts)
  constexpr int kZStride = 132;  // 128 + 4 floats (528 B, zero bank conflicts)

  const int ti = (int)blockIdx.y;
  if (ti >= *ntiles) return;
  const MoeTile mt = tiles[ti];
  const int e = mt.expert, first = mt.first, count = mt.count;
  const int ty = (int)blockIdx.x;
  const int nty = (2 * mid) >> 7;
  const int ntx = d >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int qrowA = lane & 15;

  __shared__ int s_tok[BN];
  __shared__ union {
    __half x[BN * kXStride];
    float z[kZRows * kZStride];
    __half h[kZRows * kZStride * 2];
  } smem;

  if (tid < count) s_tok[tid] = tokidx[first + tid];
  __syncthreads();

  constexpr size_t kGBytes = ht4r::is_l3_mode<Mode>() ? 768u : 1024u;
  constexpr size_t kQBytes = ht4r::is_l3_mode<Mode>() ? 96u : 128u;
  constexpr size_t kTileBytes = (Mode == 0) ? 8192u : (16u * kGBytes);
  constexpr size_t kGStep = (Mode == 0) ? kGBytes : (2u * kGBytes);
  const int nty_half = nty >> 1;
  const int ty_pair = (ty < nty_half) ? ty : (ty - nty_half);
  const int which = (ty < nty_half) ? 0 : 1;
  const uint8_t* row_tiles =
      (Mode == 0) ? (codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * 8192u)
                  : (codes + ((size_t)e * (size_t)nty_half + (size_t)ty_pair) * (size_t)ntx *
                                 kTileBytes);
  const int grp = tid >> 3;  // 0..31 (32 rows/iter)
  const int sub = tid & 7;   // 0..7  (8 uint4 = 64 halves/row)

  htw_v8f acc[NPT];
#pragma unroll
  for (int pt = 0; pt < NPT; pt++) acc[pt] = (htw_v8f)(0.0f);

  // Double-buffered weight codewords: preload first half-tile (tx=0, gh=0)
  uint32_t nxt[4];
  {
    const uint8_t* tb0 =
        row_tiles + ((Mode == 0) ? 0u : ((size_t)which * kGBytes)) + (size_t)w * kQBytes + lane * 4;
#pragma unroll
    for (int gi = 0; gi < 4; gi++)
      nxt[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24) ? 0u : *(const uint32_t*)(tb0 + (size_t)gi * kGStep);
  }

  for (int tx = 0; tx < ntx; tx++) {
#pragma unroll
    for (int gh = 0; gh < 2; gh++) {
      const int k_off = tx * 128 + gh * 64;
      for (int r = grp; r < BN; r += 32) {
        uint4* dst = (uint4*)(smem.x + r * kXStride);
        if (r < count) {
          const uint4* src = (const uint4*)(x16 + (size_t)s_tok[r] * (size_t)d + k_off);
          dst[sub] = src[sub];
        } else {
          dst[sub] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      uint32_t cw[4];
#pragma unroll
      for (int gi = 0; gi < 4; gi++) cw[gi] = nxt[gi];
      const int next_half = tx * 2 + gh + 1;
      if (next_half < ntx * 2) {
        const uint8_t* tbn;
        if constexpr (Mode == 0) {
          tbn = row_tiles + (size_t)next_half * 4096u + (size_t)w * 128u + lane * 4;
        } else {
          const int next_tx = next_half >> 1;
          const int next_gh = next_half & 1;
          tbn = row_tiles + (size_t)next_tx * kTileBytes +
                (size_t)(next_gh * 8 + which) * kGBytes + (size_t)w * kQBytes + lane * 4;
        }
#pragma unroll
        for (int gi = 0; gi < 4; gi++)
          nxt[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24) ? 0u : *(const uint32_t*)(tbn + (size_t)gi * kGStep);
      }
      __syncthreads();

      const bool hi = lane >= 16;
#pragma unroll
      for (int gi = 0; gi < 4; gi++) {
        uint32_t own[4], bw[8];
        ht4r::decode_cw_h4<Mode>(cw[gi], lane, own);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t oth = (uint32_t)__builtin_amdgcn_permlanex16(
              (int)own[j], (int)own[j], 0x76543210, (int)0xfedcba98, false, false);
          bw[j] = hi ? oth : own[j];
          bw[4 + j] = hi ? own[j] : oth;
        }
        htw_v16h bf;
        memcpy(&bf, bw, 32);
#pragma unroll
        for (int pt = 0; pt < NPT; pt++) {
          if (pt * 16 >= count) break;
          const __half* ap = smem.x + (pt * 16 + qrowA) * kXStride + gi * 16;
          const uint4 lo = *(const uint4*)ap, hi4 = *(const uint4*)(ap + 8);
          const htw_v8u av = (htw_v8u){lo.x, lo.y, lo.z, lo.w, hi4.x, hi4.y, hi4.z, hi4.w};
          acc[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((htw_v16h)av, bf, acc[pt]);
        }
      }
      __syncthreads();
    }
  }

  const float* sv = svh + (size_t)e * (size_t)(2 * mid) + (size_t)ty * 128u;
  float svr[4];
#pragma unroll
  for (int j = 0; j < 4; j++) svr[j] = hv2::kRs128 * sv[j * 32 + lane];
  constexpr int kEpiPt = (NPT == 1) ? 1 : 2;
  constexpr int kEpiRows = kEpiPt * 16;
  constexpr int kChunks = NPT / kEpiPt;
#pragma unroll
  for (int chunk = 0; chunk < kChunks; chunk++) {
    const int s0 = chunk * kEpiRows;
    if (s0 < count) {
      const int ns = min(kEpiRows, count - s0);
#pragma unroll
      for (int pt = 0; pt < kEpiPt; pt++) {
#pragma unroll
        for (int ee = 0; ee < 8; ee++) {
          const int loc = pt * 16 + ee * 2 + (lane >> 4);
          if (loc < ns) smem.z[loc * kZStride + w * 16 + (lane & 15)] = acc[chunk * kEpiPt + pt][ee];
        }
      }
      __syncthreads();
      for (int loc = w; loc < ns; loc += 8) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] = smem.z[loc * kZStride + j * 32 + lane];
        hv2::fwht128(v[0], v[1], v[2], v[3], lane);
        __builtin_amdgcn_wave_barrier();
        __half* sh = smem.h + loc * (kZStride * 2);
#pragma unroll
        for (int j = 0; j < 4; j++) sh[j * 32 + lane] = __float2half(v[j] * svr[j]);
        __builtin_amdgcn_wave_barrier();
        __half* dst = guv16 + (size_t)(first + s0 + loc) * (size_t)(2 * mid) + (size_t)ty * 128u;
        *(uint2*)(dst + lane * 4) = *(const uint2*)(sh + lane * 4);
      }
      if (chunk + 1 < kChunks) __syncthreads();
    }
  }
}

// Fused bucketed FP16 WMMA gate+up + SiLU + dn_suh + FWHT128 -> contiguous __half hid16[slot][mid].
// Grid: (mid / 128, max_tiles) — eliminates guv16 DRAM round-trip and k_ht4r_mid_rot_h across all
// BN (16, 64, 128) using 2xNPT register tiling (1 ds_load_b128/WMMA) and double-buffered
// XOR-swizzled smem.x (4 / 16 / 32 KiB LDS, zero bank conflicts, 1 barrier per K-half, 0 spill).
// Bit-identical to k_ht4r_wmma_gu + k_ht4r_mid_rot_h (same f16 gate/up rounding and K accumulation order).
// LDS-only barrier for read-only global + LDS-staged WMMA K-loops on gfx11:
// avoids buffer_gl0_inv emitted by __syncthreads(), keeping L0 hot across
// K-stages and letting prefetched weight loads overlap the barrier.
static __device__ __forceinline__ void ht4r_lds_sync() {
#if defined(__HIP_DEVICE_COMPILE__)
  asm volatile(
      "s_waitcnt lgkmcnt(0)\n\t"
      "s_barrier" ::
          : "memory");
#else
  __syncthreads();
#endif
}

template <int BN, int Mode>
__global__ __launch_bounds__(256) void k_ht4r_wmma_gu_mid(
    const uint8_t* __restrict__ codes, const float* __restrict__ gu_svh,
    const float* __restrict__ dn_suh, const __half* __restrict__ x16,
    const int* __restrict__ tokidx, const MoeTile* __restrict__ tiles,
    const int* __restrict__ ntiles, __half* __restrict__ hid16, int d, int mid) {
  static_assert(BN == 16 || BN == 64 || BN == 128, "BN must be 16, 64, or 128");
  constexpr int NPT = BN / 16;
  constexpr int kXIter = (BN + 31) / 32;
  constexpr int kZRows = 32;
  constexpr int kZStride = 132;  // 128 + 4 floats (528 B)

  const int ti = (int)blockIdx.y;
  if (ti >= *ntiles) return;
  const MoeTile mt = tiles[ti];
  const int e = mt.expert, first = mt.first, count = mt.count;
  const int ty_pair = (int)blockIdx.x;
  const int nty_half = mid >> 7;
  const int nty = nty_half << 1;
  const int ntx = d >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int qrowA = lane & 15;
  const int half = lane >> 4;

  __shared__ union {
    __half x[2 * BN * 64];         // 4 / 16 / 32 KiB (XOR-swizzled, bank-conflict-free)
    float z[kZRows * kZStride];    // 16,896 B
    __half h[kZRows * kZStride * 2];
  } smem;

  constexpr size_t kGBytes = ht4r::is_l3_mode<Mode>() ? 768u : 1024u;
  constexpr size_t kQBytes = ht4r::is_l3_mode<Mode>() ? 96u : 128u;
  constexpr size_t kTileBytes = (Mode == 0) ? 8192u : (16u * kGBytes);
  constexpr size_t kGStep = (Mode == 0) ? kGBytes : (2u * kGBytes);

  const uint8_t* row_tiles_g =
      (Mode == 0) ? (codes + ((size_t)e * (size_t)nty + (size_t)ty_pair) * (size_t)ntx * 8192u)
                  : (codes + ((size_t)e * (size_t)nty_half + (size_t)ty_pair) * (size_t)ntx *
                                 kTileBytes);
  const uint8_t* row_tiles_u =
      (Mode == 0)
          ? (codes + ((size_t)e * (size_t)nty + (size_t)(ty_pair + nty_half)) * (size_t)ntx * 8192u)
          : (row_tiles_g + kGBytes);

  const int grp = tid >> 3;  // 0..31 (32 rows/iter)
  const int sub = tid & 7;   // 0..7  (8 uint4 = 64 halves/row)
  const int sw_sub = sub ^ (grp & 7);

  int tok_r[kXIter];
#pragma unroll
  for (int i = 0; i < kXIter; i++) {
    const int r = grp + i * 32;
    tok_r[i] = (r < count) ? tokidx[first + r] : -1;
  }

  uint4 x_nxt[kXIter];
#pragma unroll
  for (int i = 0; i < kXIter; i++) {
    x_nxt[i] = (tok_r[i] >= 0) ? *(const uint4*)(x16 + (size_t)(unsigned)tok_r[i] * (size_t)(unsigned)d + sub * 8)
                               : make_uint4(0u, 0u, 0u, 0u);
  }

  htw_v8f acc_g[NPT], acc_u[NPT];
#pragma unroll
  for (int pt = 0; pt < NPT; pt++) {
    acc_g[pt] = (htw_v8f)(0.0f);
    acc_u[pt] = (htw_v8f)(0.0f);
  }

  uint32_t nxt_g[4], nxt_u[4];
  {
    const uint8_t* tbg0 = row_tiles_g + (size_t)w * kQBytes + lane * 4;
    const uint8_t* tbu0 = row_tiles_u + (size_t)w * kQBytes + lane * 4;
#pragma unroll
    for (int gi = 0; gi < 4; gi++) {
      nxt_g[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24)
                      ? 0u
                      : *(const uint32_t*)(tbg0 + (size_t)gi * kGStep);
      nxt_u[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24)
                      ? 0u
                      : *(const uint32_t*)(tbu0 + (size_t)gi * kGStep);
    }
  }

  const int nstages = ntx * 2;
#pragma unroll
  for (int i = 0; i < kXIter; i++) {
    const int r = grp + i * 32;
    if (r < BN) ((uint4*)(smem.x + r * 64))[sw_sub] = x_nxt[i];
  }
  ht4r_lds_sync();

  const bool hi = lane >= 16;
  const int sw_row = qrowA & 7;

  for (int stage = 0; stage < nstages; stage++) {
    uint32_t cw_g[4], cw_u[4];
#pragma unroll
    for (int gi = 0; gi < 4; gi++) {
      cw_g[gi] = nxt_g[gi];
      cw_u[gi] = nxt_u[gi];
    }

    const int next_half = stage + 1;
    if (next_half < nstages) {
      const unsigned next_k = (unsigned)(next_half * 64 + sub * 8);
#pragma unroll
      for (int i = 0; i < kXIter; i++) {
        x_nxt[i] = (tok_r[i] >= 0) ? *(const uint4*)(x16 + (size_t)(unsigned)tok_r[i] * (size_t)(unsigned)d + next_k)
                                   : make_uint4(0u, 0u, 0u, 0u);
      }
      const uint8_t *tbg, *tbu;
      if constexpr (Mode == 0) {
        tbg = row_tiles_g + (size_t)next_half * 4096u + (size_t)w * 128u + lane * 4;
        tbu = row_tiles_u + (size_t)next_half * 4096u + (size_t)w * 128u + lane * 4;
      } else {
        const int next_tx = next_half >> 1;
        const int next_gh = next_half & 1;
        const size_t off = (size_t)next_tx * kTileBytes + (size_t)(next_gh * 8) * kGBytes +
                           (size_t)w * kQBytes + lane * 4;
        tbg = row_tiles_g + off;
        tbu = row_tiles_u + off;
      }
#pragma unroll
      for (int gi = 0; gi < 4; gi++) {
        nxt_g[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24)
                        ? 0u
                        : *(const uint32_t*)(tbg + (size_t)gi * kGStep);
        nxt_u[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24)
                        ? 0u
                        : *(const uint32_t*)(tbu + (size_t)gi * kGStep);
      }
    }

    const __half* sx_buf = smem.x + (stage & 1) * (BN * 64);
#pragma unroll
    for (int gi = 0; gi < 4; gi++) {
      htw_v16h bfg, bfu;
      {
        uint32_t own[4], bw[8];
        ht4r::decode_cw_h4<Mode>(cw_g[gi], lane, own);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t oth = __shfl_xor(own[j], 16, 32);
          bw[j] = hi ? oth : own[j];
          bw[4 + j] = hi ? own[j] : oth;
        }
        memcpy(&bfg, bw, 32);
      }
      {
        uint32_t own[4], bw[8];
        ht4r::decode_cw_h4<Mode>(cw_u[gi], lane, own);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t oth = __shfl_xor(own[j], 16, 32);
          bw[j] = hi ? oth : own[j];
          bw[4 + j] = hi ? own[j] : oth;
        }
        memcpy(&bfu, bw, 32);
      }
      const int c0 = (gi * 2) ^ sw_row;
      const int c1 = (gi * 2 + 1) ^ sw_row;
#pragma unroll
      for (int pt = 0; pt < NPT; pt++) {
        if (pt * 16 >= count) break;
        const uint4* ap = (const uint4*)(sx_buf + (pt * 16 + qrowA) * 64);
        const uint4 lo = ap[c0], hi4 = ap[c1];
        const htw_v8u av = (htw_v8u){lo.x, lo.y, lo.z, lo.w, hi4.x, hi4.y, hi4.z, hi4.w};
        acc_g[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((htw_v16h)av, bfg, acc_g[pt]);
        acc_u[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((htw_v16h)av, bfu, acc_u[pt]);
      }
    }

    if (next_half < nstages) {
      __half* sx_next = smem.x + (next_half & 1) * (BN * 64);
#pragma unroll
      for (int i = 0; i < kXIter; i++) {
        const int r = grp + i * 32;
        if (r < BN) ((uint4*)(sx_next + r * 64))[sw_sub] = x_nxt[i];
      }
    }
    ht4r_lds_sync();
  }

  const float* svg = gu_svh + (size_t)e * (size_t)(2 * mid) + (size_t)ty_pair * 128u;
  const float* svu = svg + (size_t)mid;
  const float* su_ptr = dn_suh + (size_t)e * (size_t)mid + (size_t)ty_pair * 128u;
  float svrg[4], svru[4], su[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = j * 32 + lane;
    svrg[j] = hv2::kRs128 * svg[i];
    svru[j] = hv2::kRs128 * svu[i];
    su[j] = su_ptr[i];
  }
#pragma unroll
  for (int pt = 0; pt < NPT; pt++) {
    const int s0 = pt * 16;
    if (s0 < count) {
      const int ns = min(16, count - s0);
#pragma unroll
      for (int ee = 0; ee < 8; ee++) {
        const int loc = ee * 2 + half;
        // Both 16-row LDS halves are allocated. Only live rows reach global memory.
        if (BN == 128 || loc < ns) {
          smem.z[loc * kZStride + w * 16 + qrowA] = acc_g[pt][ee];
          smem.z[(16 + loc) * kZStride + w * 16 + qrowA] = acc_u[pt][ee];
        }
      }
      ht4r_lds_sync();
      for (int loc = w; loc < ns; loc += 8) {
        float vg[4], vu[4], v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          vg[j] = smem.z[loc * kZStride + j * 32 + lane];
          vu[j] = smem.z[(16 + loc) * kZStride + j * 32 + lane];
        }
        hv2::fwht128(vg[0], vg[1], vg[2], vg[3], lane);
        hv2::fwht128(vu[0], vu[1], vu[2], vu[3], lane);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const float g = __half2float(__float2half(vg[j] * svrg[j]));
          const float u = __half2float(__float2half(vu[j] * svru[j]));
          v[j] = (g / (1.0f + __expf(-g))) * u * su[j];
        }
        hv2::fwht128(v[0], v[1], v[2], v[3], lane);
        __builtin_amdgcn_wave_barrier();
        __half* sh = smem.h + loc * (kZStride * 2);
#pragma unroll
        for (int j = 0; j < 4; j++) sh[j * 32 + lane] = __float2half(v[j] * hv2::kRs128);
        __builtin_amdgcn_wave_barrier();
        __half* dst = hid16 + (size_t)(first + s0 + loc) * (size_t)mid + (size_t)ty_pair * 128u;
        *(uint2*)(dst + lane * 4) = *(const uint2*)(sh + lane * 4);
      }
      if (pt + 1 < NPT && (pt + 1) * 16 < count) ht4r_lds_sync();
    }
  }
}

// Bucketed mid activation: reads __half guv16[slot][2*mid], writes __half hid16[slot][mid].
// Uses all 8 waves per block across flattened (row, b) work items (zero idle waves for nb=5).
__global__ __launch_bounds__(256) void k_ht4r_mid_rot_h(
    const __half* __restrict__ guv16, const float* __restrict__ dn_suh,
    const MoeTile* __restrict__ tiles, const int* __restrict__ ntiles,
    __half* __restrict__ hid16, int mid) {
  const int ti = (int)blockIdx.x;
  if (ti >= *ntiles) return;
  const MoeTile mt = tiles[ti];
  const int e = mt.expert, first = mt.first, count = mt.count;
  const int nb = mid >> 7;
  const int lane = (int)threadIdx.x & 31;
  const int wid = (int)threadIdx.x >> 5;
  const int total_items = count * nb;

  __shared__ __half s_out[8 * 128];
  __half* sh = s_out + wid * 128;

  for (int item = wid; item < total_items; item += 8) {
    const int r = item / nb;
    const int b = item - r * nb;
    const int slot = first + r;
    const float* su = dn_suh + (size_t)e * (size_t)mid + (size_t)b * 128u;
    const __half* g_ptr = guv16 + (size_t)slot * (size_t)(2 * mid) + (size_t)b * 128u;
    const __half* u_ptr = g_ptr + mid;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = j * 32 + lane;
      const float g = __half2float(g_ptr[i]);
      const float silu = g / (1.0f + __expf(-g));
      v[j] = silu * __half2float(u_ptr[i]) * su[i];
    }
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
#pragma unroll
    for (int j = 0; j < 4; j++) sh[j * 32 + lane] = __float2half(v[j] * hv2::kRs128);
    __builtin_amdgcn_wave_barrier();
    __half* dst = hid16 + (size_t)slot * (size_t)mid + (size_t)b * 128u;
    *(uint2*)(dst + lane * 4) = *(const uint2*)(sh + lane * 4);
  }
}

// Bucketed BN-slot (64 or 128) FP16 WMMA down_proj -> contiguous __half pairs16[slot][d] (no atomics).
// Grid: (d / 128, max_tiles) — blockIdx.x = ty so all ty blocks of tile ti hit L2 on hid16.
template <int BN, int Mode>
__global__ __launch_bounds__(256) void k_ht4r_wmma_dn(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const __half* __restrict__ hid16, const float* __restrict__ pweight,
    const MoeTile* __restrict__ tiles, const int* __restrict__ ntiles,
    __half* __restrict__ pairs16, int d, int mid) {
  static_assert(BN == 16 || BN == 64 || BN == 128, "BN must be 16, 64, or 128");
  constexpr int NPT = BN / 16;
  constexpr int kZRows = (BN < 32) ? BN : 32;
  constexpr int kXStride = 72;
  constexpr int kZStride = 132;

  const int ti = (int)blockIdx.y;
  if (ti >= *ntiles) return;
  const MoeTile mt = tiles[ti];
  const int e = mt.expert, first = mt.first, count = mt.count;
  const int ty = (int)blockIdx.x;
  const int nty = d >> 7;
  const int ntx = mid >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int qrowA = lane & 15;

  __shared__ union {
    __half x[BN * kXStride];
    float z[kZRows * kZStride];
    __half h[kZRows * kZStride * 2];
  } smem;

  constexpr size_t kGBytes = ht4r::is_l3_mode<Mode>() ? 768u : 1024u;
  constexpr size_t kQBytes = ht4r::is_l3_mode<Mode>() ? 96u : 128u;
  constexpr size_t kTileBytes = 8u * kGBytes;
  constexpr size_t kHalfBytes = 4u * kGBytes;
  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * kTileBytes;
  const int grp = tid >> 3;
  const int sub = tid & 7;

  htw_v8f acc[NPT];
#pragma unroll
  for (int pt = 0; pt < NPT; pt++) acc[pt] = (htw_v8f)(0.0f);

  uint32_t nxt[4];
  {
    const uint8_t* tb0 = row_tiles + (size_t)w * kQBytes + lane * 4;
#pragma unroll
    for (int gi = 0; gi < 4; gi++)
      nxt[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24) ? 0u : *(const uint32_t*)(tb0 + (size_t)gi * kGBytes);
  }

  for (int tx = 0; tx < ntx; tx++) {
#pragma unroll
    for (int gh = 0; gh < 2; gh++) {
      const int k_off = tx * 128 + gh * 64;
      for (int r = grp; r < BN; r += 32) {
        uint4* dst = (uint4*)(smem.x + r * kXStride);
        if (r < count) {
          const uint4* src = (const uint4*)(hid16 + (size_t)(first + r) * (size_t)mid + k_off);
          dst[sub] = src[sub];
        } else {
          dst[sub] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      uint32_t cw[4];
#pragma unroll
      for (int gi = 0; gi < 4; gi++) cw[gi] = nxt[gi];
      const int next_half = tx * 2 + gh + 1;
      if (next_half < ntx * 2) {
        const uint8_t* tbn = row_tiles + (size_t)next_half * kHalfBytes + (size_t)w * kQBytes + lane * 4;
#pragma unroll
        for (int gi = 0; gi < 4; gi++)
          nxt[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24) ? 0u : *(const uint32_t*)(tbn + (size_t)gi * kGBytes);
      }
      __syncthreads();

      const bool hi = lane >= 16;
#pragma unroll
      for (int gi = 0; gi < 4; gi++) {
        uint32_t own[4], bw[8];
        ht4r::decode_cw_h4<Mode>(cw[gi], lane, own);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t oth = (uint32_t)__builtin_amdgcn_permlanex16(
              (int)own[j], (int)own[j], 0x76543210, (int)0xfedcba98, false, false);
          bw[j] = hi ? oth : own[j];
          bw[4 + j] = hi ? own[j] : oth;
        }
        htw_v16h bf;
        memcpy(&bf, bw, 32);
#pragma unroll
        for (int pt = 0; pt < NPT; pt++) {
          if (pt * 16 >= count) break;
          const __half* ap = smem.x + (pt * 16 + qrowA) * kXStride + gi * 16;
          const uint4 lo = *(const uint4*)ap, hi4 = *(const uint4*)(ap + 8);
          const htw_v8u av = (htw_v8u){lo.x, lo.y, lo.z, lo.w, hi4.x, hi4.y, hi4.z, hi4.w};
          acc[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((htw_v16h)av, bf, acc[pt]);
        }
      }
      __syncthreads();
    }
  }

  const float* sv = svh + (size_t)e * (size_t)d + (size_t)ty * 128u;
  float svr[4];
#pragma unroll
  for (int j = 0; j < 4; j++) svr[j] = hv2::kRs128 * sv[j * 32 + lane];
  constexpr int kEpiPt = (NPT == 1) ? 1 : 2;
  constexpr int kEpiRows = kEpiPt * 16;
  constexpr int kChunks = NPT / kEpiPt;
#pragma unroll
  for (int chunk = 0; chunk < kChunks; chunk++) {
    const int s0 = chunk * kEpiRows;
    if (s0 < count) {
      const int ns = min(kEpiRows, count - s0);
#pragma unroll
      for (int pt = 0; pt < kEpiPt; pt++) {
#pragma unroll
        for (int ee = 0; ee < 8; ee++) {
          const int loc = pt * 16 + ee * 2 + (lane >> 4);
          if (loc < ns) smem.z[loc * kZStride + w * 16 + (lane & 15)] = acc[chunk * kEpiPt + pt][ee];
        }
      }
      __syncthreads();
      for (int loc = w; loc < ns; loc += 8) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] = smem.z[loc * kZStride + j * 32 + lane];
        hv2::fwht128(v[0], v[1], v[2], v[3], lane);
        const int sl = first + s0 + loc;
        const float pw = pweight[sl];
        __builtin_amdgcn_wave_barrier();
        __half* sh = smem.h + loc * (kZStride * 2);
#pragma unroll
        for (int j = 0; j < 4; j++) sh[j * 32 + lane] = __float2half(v[j] * pw * svr[j]);
        __builtin_amdgcn_wave_barrier();
        __half* dst = pairs16 + (size_t)sl * (size_t)d + (size_t)ty * 128u;
        *(uint2*)(dst + lane * 4) = *(const uint2*)(sh + lane * 4);
      }
      if (chunk + 1 < kChunks) __syncthreads();
    }
  }
}

// Bucketed 2xNPT BM=256 FP16 WMMA down_proj -> contiguous __half pairs16[slot][d].
// Computes two adjacent 128-col output blocks per CTA (d % 256 == 0) using double-buffered
// XOR-swizzled smem.x (halves hid16 loads, halves ds_load_b128/WMMA, halves barriers, 0 spill).
// Bit-identical to k_ht4r_wmma_dn.
template <int BN, int Mode>
__global__ __launch_bounds__(256) void k_ht4r_wmma_dn256m(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const __half* __restrict__ hid16, const float* __restrict__ pweight,
    const MoeTile* __restrict__ tiles, const int* __restrict__ ntiles,
    __half* __restrict__ pairs16, int d, int mid) {
  static_assert(BN == 16 || BN == 64 || BN == 128, "BN must be 16, 64, or 128");
  constexpr int NPT = BN / 16;
  constexpr int kXIter = (BN + 31) / 32;
  constexpr int kZStride = 132;

  const int ti = (int)blockIdx.y;
  if (ti >= *ntiles) return;
  const MoeTile mt = tiles[ti];
  const int e = mt.expert, first = mt.first, count = mt.count;
  const int ty0 = (int)blockIdx.x * 2;
  const int nty = d >> 7;
  const int ntx = mid >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int qrowA = lane & 15;
  const int half = lane >> 4;

  __shared__ union {
    __half x[2 * BN * 64];  // 4 / 16 / 32 KiB (XOR-swizzled)
    float z[32 * kZStride];
    __half h[32 * kZStride * 2];
  } smem;

  constexpr size_t kGBytes = ht4r::is_l3_mode<Mode>() ? 768u : 1024u;
  constexpr size_t kQBytes = ht4r::is_l3_mode<Mode>() ? 96u : 128u;
  constexpr size_t kTileBytes = 8u * kGBytes;
  constexpr size_t kHalfBytes = 4u * kGBytes;
  const uint8_t* rt0 = codes + ((size_t)e * (size_t)nty + (size_t)ty0) * (size_t)ntx * kTileBytes;
  const uint8_t* rt1 = rt0 + (size_t)ntx * kTileBytes;

  const int grp = tid >> 3;  // 0..31
  const int sub = tid & 7;   // 0..7
  const int sw_sub = sub ^ (grp & 7);
  const __half* xp[kXIter];
#pragma unroll
  for (int i = 0; i < kXIter; i++) {
    const int r = grp + i * 32;
    xp[i] = (r < count) ? (hid16 + (size_t)(unsigned)(first + r) * (size_t)(unsigned)mid + sub * 8)
                        : nullptr;
  }

  htw_v8f acc0[NPT], acc1[NPT];
#pragma unroll
  for (int pt = 0; pt < NPT; pt++) {
    acc0[pt] = (htw_v8f)(0.0f);
    acc1[pt] = (htw_v8f)(0.0f);
  }

  uint32_t n0[4], n1[4];
  {
    const uint8_t* t0 = rt0 + (size_t)w * kQBytes + lane * 4;
    const uint8_t* t1 = rt1 + (size_t)w * kQBytes + lane * 4;
#pragma unroll
    for (int gi = 0; gi < 4; gi++) {
      n0[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24)
                   ? 0u
                   : *(const uint32_t*)(t0 + (size_t)gi * kGBytes);
      n1[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24)
                   ? 0u
                   : *(const uint32_t*)(t1 + (size_t)gi * kGBytes);
    }
  }
  uint4 x_nxt[kXIter];
#pragma unroll
  for (int i = 0; i < kXIter; i++) x_nxt[i] = xp[i] ? *(const uint4*)xp[i] : make_uint4(0u, 0u, 0u, 0u);

  const int nstages = ntx * 2;
#pragma unroll
  for (int i = 0; i < kXIter; i++) {
    const int r = grp + i * 32;
    if (r < BN) ((uint4*)(smem.x + r * 64))[sw_sub] = x_nxt[i];
  }
  ht4r_lds_sync();

  const bool hi = lane >= 16;
  const int sw_row = qrowA & 7;

  for (int stage = 0; stage < nstages; stage++) {
    uint32_t c0w[4], c1w[4];
#pragma unroll
    for (int gi = 0; gi < 4; gi++) {
      c0w[gi] = n0[gi];
      c1w[gi] = n1[gi];
    }

    const int next_half = stage + 1;
    if (next_half < nstages) {
      const unsigned nk = (unsigned)(next_half * 64);
#pragma unroll
      for (int i = 0; i < kXIter; i++)
        x_nxt[i] = xp[i] ? *(const uint4*)(xp[i] + nk) : make_uint4(0u, 0u, 0u, 0u);
      const size_t off = (size_t)next_half * kHalfBytes + (size_t)w * kQBytes + lane * 4;
      const uint8_t* t0 = rt0 + off;
      const uint8_t* t1 = rt1 + off;
#pragma unroll
      for (int gi = 0; gi < 4; gi++) {
        n0[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24)
                     ? 0u
                     : *(const uint32_t*)(t0 + (size_t)gi * kGBytes);
        n1[gi] = (ht4r::is_l3_mode<Mode>() && lane >= 24)
                     ? 0u
                     : *(const uint32_t*)(t1 + (size_t)gi * kGBytes);
      }
    }

    const __half* sx_buf = smem.x + (stage & 1) * (BN * 64);
#pragma unroll
    for (int gi = 0; gi < 4; gi++) {
      htw_v16h bf0, bf1;
      {
        uint32_t own[4], bw[8];
        ht4r::decode_cw_h4<Mode>(c0w[gi], lane, own);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t oth = (uint32_t)__builtin_amdgcn_permlanex16(
              (int)own[j], (int)own[j], 0x76543210, (int)0xfedcba98, false, false);
          bw[j] = hi ? oth : own[j];
          bw[4 + j] = hi ? own[j] : oth;
        }
        memcpy(&bf0, bw, 32);
      }
      {
        uint32_t own[4], bw[8];
        ht4r::decode_cw_h4<Mode>(c1w[gi], lane, own);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const uint32_t oth = (uint32_t)__builtin_amdgcn_permlanex16(
              (int)own[j], (int)own[j], 0x76543210, (int)0xfedcba98, false, false);
          bw[j] = hi ? oth : own[j];
          bw[4 + j] = hi ? own[j] : oth;
        }
        memcpy(&bf1, bw, 32);
      }
      const int c0 = (gi * 2) ^ sw_row;
      const int c1 = (gi * 2 + 1) ^ sw_row;
#pragma unroll
      for (int pt = 0; pt < NPT; pt++) {
        if (pt * 16 >= count) break;
        const uint4* ap = (const uint4*)(sx_buf + (pt * 16 + qrowA) * 64);
        const uint4 lo = ap[c0], hi4 = ap[c1];
        const htw_v8u av = (htw_v8u){lo.x, lo.y, lo.z, lo.w, hi4.x, hi4.y, hi4.z, hi4.w};
        acc0[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((htw_v16h)av, bf0, acc0[pt]);
        acc1[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((htw_v16h)av, bf1, acc1[pt]);
      }
    }

    if (next_half < nstages) {
      __half* sx_next = smem.x + (next_half & 1) * (BN * 64);
#pragma unroll
      for (int i = 0; i < kXIter; i++) {
        const int r = grp + i * 32;
        if (r < BN) ((uint4*)(sx_next + r * 64))[sw_sub] = x_nxt[i];
      }
    }
    ht4r_lds_sync();
  }

  const float* sv0 = svh + (size_t)e * (size_t)d + (size_t)ty0 * 128u;
  const float* sv1 = sv0 + 128u;
  float svr0[4], svr1[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int i = j * 32 + lane;
    svr0[j] = hv2::kRs128 * sv0[i];
    svr1[j] = hv2::kRs128 * sv1[i];
  }
#pragma unroll
  for (int pt = 0; pt < NPT; pt++) {
    const int s0 = pt * 16;
    if (s0 < count) {
      const int ns = min(16, count - s0);
#pragma unroll
      for (int ee = 0; ee < 8; ee++) {
        const int loc = ee * 2 + half;
        // Both 16-row LDS halves are allocated. Only live rows reach global memory.
        if (BN == 128 || loc < ns) {
          smem.z[loc * kZStride + w * 16 + qrowA] = acc0[pt][ee];
          smem.z[(16 + loc) * kZStride + w * 16 + qrowA] = acc1[pt][ee];
        }
      }
      ht4r_lds_sync();
      for (int loc = w; loc < ns; loc += 8) {
        const int sl = first + s0 + loc;
        const float pw = pweight[sl];
        float v0[4], v1[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          v0[j] = smem.z[loc * kZStride + j * 32 + lane];
          v1[j] = smem.z[(16 + loc) * kZStride + j * 32 + lane];
        }
        hv2::fwht128(v0[0], v0[1], v0[2], v0[3], lane);
        hv2::fwht128(v1[0], v1[1], v1[2], v1[3], lane);
        __builtin_amdgcn_wave_barrier();
        __half* sh0 = smem.h + loc * (kZStride * 2);
        __half* sh1 = smem.h + (16 + loc) * (kZStride * 2);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          sh0[j * 32 + lane] = __float2half(v0[j] * pw * svr0[j]);
          sh1[j * 32 + lane] = __float2half(v1[j] * pw * svr1[j]);
        }
        __builtin_amdgcn_wave_barrier();
        __half* dst = pairs16 + (size_t)sl * (size_t)d + (size_t)ty0 * 128u;
        *(uint2*)(dst + lane * 4) = *(const uint2*)(sh0 + lane * 4);
        *(uint2*)(dst + 128 + lane * 4) = *(const uint2*)(sh1 + lane * 4);
      }
      if (pt + 1 < NPT && (pt + 1) * 16 < count) ht4r_lds_sync();
    }
  }
}

// Contiguous reduce: sums k weighted __half pairs16[pairids[p*k + s]][d],
// optionally fused with shared expert (ey * sigmoid(sg[p])) and Hyper-Connection
// write-back (R[p][b2][col] += 2*sigmoid(w4[p][b2]*0.25) * o), -> float/bf16 acc_out or Rhc.
template <bool EyBf16, bool OutBf16, bool HcFuse>
__global__ __launch_bounds__(256) void k_ht4r_reduce_f16(
    const __half* __restrict__ pairs16, const int* __restrict__ pairids,
    const void* __restrict__ ey, const float* __restrict__ sg,
    void* __restrict__ acc_out, const float* __restrict__ w4hc,
    uint16_t* __restrict__ Rhc, int P, int d, int k) {
  const int p = (int)blockIdx.y;
  if (p >= P) return;
  const int col = ((int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x) * 8;
  if (col >= d) return;

  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
  const int* pids = pairids + (size_t)p * (size_t)k;
  auto acc_raw = [&](const uint4& raw) {
    const __half2 h0 = *(const __half2*)&raw.x;
    const __half2 h1 = *(const __half2*)&raw.y;
    const __half2 h2 = *(const __half2*)&raw.z;
    const __half2 h3 = *(const __half2*)&raw.w;
    s0 += __low2float(h0); s1 += __high2float(h0);
    s2 += __low2float(h1); s3 += __high2float(h1);
    s4 += __low2float(h2); s5 += __high2float(h2);
    s6 += __low2float(h3); s7 += __high2float(h3);
  };
  if (k == 8) {
    const int4 p0 = *reinterpret_cast<const int4*>(pids);
    const int4 p1 = *reinterpret_cast<const int4*>(pids + 4);
    const uint4 r0 = *(const uint4*)(pairs16 + (size_t)p0.x * (size_t)d + col);
    const uint4 r1 = *(const uint4*)(pairs16 + (size_t)p0.y * (size_t)d + col);
    const uint4 r2 = *(const uint4*)(pairs16 + (size_t)p0.z * (size_t)d + col);
    const uint4 r3 = *(const uint4*)(pairs16 + (size_t)p0.w * (size_t)d + col);
    acc_raw(r0); acc_raw(r1); acc_raw(r2); acc_raw(r3);
    const uint4 r4 = *(const uint4*)(pairs16 + (size_t)p1.x * (size_t)d + col);
    const uint4 r5 = *(const uint4*)(pairs16 + (size_t)p1.y * (size_t)d + col);
    const uint4 r6 = *(const uint4*)(pairs16 + (size_t)p1.z * (size_t)d + col);
    const uint4 r7 = *(const uint4*)(pairs16 + (size_t)p1.w * (size_t)d + col);
    acc_raw(r4); acc_raw(r5); acc_raw(r6); acc_raw(r7);
  } else {
    for (int s = 0; s < k; s++) {
      const int sl = pids[s];
      acc_raw(*(const uint4*)(pairs16 + (size_t)sl * (size_t)d + col));
    }
  }
  if (ey && sg) {
    const float g = 1.0f / (1.0f + __expf(-sg[p]));
    if constexpr (EyBf16) {
      const uint4 raw = *(const uint4*)((const uint16_t*)ey + (size_t)p * (size_t)d + col);
      s0 = fmaf(bf2f((uint16_t)(raw.x & 0xffffu)), g, s0);
      s1 = fmaf(bf2f((uint16_t)(raw.x >> 16)), g, s1);
      s2 = fmaf(bf2f((uint16_t)(raw.y & 0xffffu)), g, s2);
      s3 = fmaf(bf2f((uint16_t)(raw.y >> 16)), g, s3);
      s4 = fmaf(bf2f((uint16_t)(raw.z & 0xffffu)), g, s4);
      s5 = fmaf(bf2f((uint16_t)(raw.z >> 16)), g, s5);
      s6 = fmaf(bf2f((uint16_t)(raw.w & 0xffffu)), g, s6);
      s7 = fmaf(bf2f((uint16_t)(raw.w >> 16)), g, s7);
    } else {
      const float* ep = (const float*)ey + (size_t)p * (size_t)d + col;
      const float4 e0 = *(const float4*)(ep);
      const float4 e1 = *(const float4*)(ep + 4);
      s0 = fmaf(e0.x, g, s0); s1 = fmaf(e0.y, g, s1);
      s2 = fmaf(e0.z, g, s2); s3 = fmaf(e0.w, g, s3);
      s4 = fmaf(e1.x, g, s4); s5 = fmaf(e1.y, g, s5);
      s6 = fmaf(e1.z, g, s6); s7 = fmaf(e1.w, g, s7);
    }
  }
  if constexpr (HcFuse) {
    const float4 w4 = *reinterpret_cast<const float4*>(w4hc + (size_t)p * 4u);
    uint16_t* Rt = Rhc + (size_t)p * 4u * (size_t)d + col;
    uint4* rp0 = (uint4*)(Rt);
    uint4* rp1 = (uint4*)(Rt + (size_t)d);
    uint4* rp2 = (uint4*)(Rt + (size_t)2u * (size_t)d);
    uint4* rp3 = (uint4*)(Rt + (size_t)3u * (size_t)d);
    const uint4 c0 = *rp0, c1 = *rp1, c2 = *rp2, c3 = *rp3;
    const float inj0 = 2.0f / (1.0f + __expf(-w4.x * 0.25f));
    const float inj1 = 2.0f / (1.0f + __expf(-w4.y * 0.25f));
    const float inj2 = 2.0f / (1.0f + __expf(-w4.z * 0.25f));
    const float inj3 = 2.0f / (1.0f + __expf(-w4.w * 0.25f));
    auto pack_hc = [&](const uint4& cur, float inj) -> uint4 {
      uint4 out;
      out.x = (uint32_t)f2bf(fmaf(inj, s0, bf2f((uint16_t)(cur.x & 0xffffu)))) |
              ((uint32_t)f2bf(fmaf(inj, s1, bf2f((uint16_t)(cur.x >> 16)))) << 16);
      out.y = (uint32_t)f2bf(fmaf(inj, s2, bf2f((uint16_t)(cur.y & 0xffffu)))) |
              ((uint32_t)f2bf(fmaf(inj, s3, bf2f((uint16_t)(cur.y >> 16)))) << 16);
      out.z = (uint32_t)f2bf(fmaf(inj, s4, bf2f((uint16_t)(cur.z & 0xffffu)))) |
              ((uint32_t)f2bf(fmaf(inj, s5, bf2f((uint16_t)(cur.z >> 16)))) << 16);
      out.w = (uint32_t)f2bf(fmaf(inj, s6, bf2f((uint16_t)(cur.w & 0xffffu)))) |
              ((uint32_t)f2bf(fmaf(inj, s7, bf2f((uint16_t)(cur.w >> 16)))) << 16);
      return out;
    };
    *rp0 = pack_hc(c0, inj0);
    *rp1 = pack_hc(c1, inj1);
    *rp2 = pack_hc(c2, inj2);
    *rp3 = pack_hc(c3, inj3);
  } else if constexpr (OutBf16) {
    uint4 out;
    out.x = (uint32_t)f2bf(s0) | ((uint32_t)f2bf(s1) << 16);
    out.y = (uint32_t)f2bf(s2) | ((uint32_t)f2bf(s3) << 16);
    out.z = (uint32_t)f2bf(s4) | ((uint32_t)f2bf(s5) << 16);
    out.w = (uint32_t)f2bf(s6) | ((uint32_t)f2bf(s7) << 16);
    *(uint4*)((uint16_t*)acc_out + (size_t)p * (size_t)d + col) = out;
  } else {
    float* dst = (float*)acc_out + (size_t)p * (size_t)d + col;
    *(float4*)(dst) = make_float4(s0, s1, s2, s3);
    *(float4*)(dst + 4) = make_float4(s4, s5, s6, s7);
  }
}

QWENOX_TU_API void launch_k_ht4r_wmma_gu(int bn, int max_tiles, const uint8_t* codes,
                                         const float* svh, const __half* x16, const int* tokidx,
                                         const MoeTile* tiles, const int* ntiles, __half* guv16,
                                         int d, int mid, hipStream_t st_, int mode) {
  const dim3 grid((unsigned)((2 * mid) / 128), (unsigned)max_tiles, 1);
  if (bn == 128) {
    if (mode == 4)
      k_ht4r_wmma_gu<128, 4><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else if (mode == 3)
      k_ht4r_wmma_gu<128, 3><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else if (mode == 2)
      k_ht4r_wmma_gu<128, 2><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else if (mode == 1)
      k_ht4r_wmma_gu<128, 1><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else
      k_ht4r_wmma_gu<128, 0><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
  } else if (bn == 16) {
    if (mode == 4)
      k_ht4r_wmma_gu<16, 4><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else if (mode == 3)
      k_ht4r_wmma_gu<16, 3><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else if (mode == 2)
      k_ht4r_wmma_gu<16, 2><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else if (mode == 1)
      k_ht4r_wmma_gu<16, 1><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else
      k_ht4r_wmma_gu<16, 0><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
  } else {
    if (mode == 4)
      k_ht4r_wmma_gu<64, 4><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else if (mode == 3)
      k_ht4r_wmma_gu<64, 3><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else if (mode == 2)
      k_ht4r_wmma_gu<64, 2><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else if (mode == 1)
      k_ht4r_wmma_gu<64, 1><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else
      k_ht4r_wmma_gu<64, 0><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
  }
}

QWENOX_TU_API void launch_k_ht4r_wmma_gu_mid(int bn, int max_tiles, const uint8_t* codes,
                                             const float* gu_svh, const float* dn_suh,
                                             const __half* x16, const int* tokidx,
                                             const MoeTile* tiles, const int* ntiles,
                                             __half* hid16, int d, int mid, hipStream_t st_,
                                             int mode) {
  const dim3 grid((unsigned)(mid / 128), (unsigned)max_tiles, 1);
  if (bn == 128) {
    if (mode == 4)
      k_ht4r_wmma_gu_mid<128, 4><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else if (mode == 3)
      k_ht4r_wmma_gu_mid<128, 3><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else if (mode == 2)
      k_ht4r_wmma_gu_mid<128, 2><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else if (mode == 1)
      k_ht4r_wmma_gu_mid<128, 1><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else
      k_ht4r_wmma_gu_mid<128, 0><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
  } else if (bn == 16) {
    if (mode == 4)
      k_ht4r_wmma_gu_mid<16, 4><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else if (mode == 3)
      k_ht4r_wmma_gu_mid<16, 3><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else if (mode == 2)
      k_ht4r_wmma_gu_mid<16, 2><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else if (mode == 1)
      k_ht4r_wmma_gu_mid<16, 1><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else
      k_ht4r_wmma_gu_mid<16, 0><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
  } else {
    if (mode == 4)
      k_ht4r_wmma_gu_mid<64, 4><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else if (mode == 3)
      k_ht4r_wmma_gu_mid<64, 3><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else if (mode == 2)
      k_ht4r_wmma_gu_mid<64, 2><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else if (mode == 1)
      k_ht4r_wmma_gu_mid<64, 1><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
    else
      k_ht4r_wmma_gu_mid<64, 0><<<grid, 256, 0, st_>>>(
          codes, gu_svh, dn_suh, x16, tokidx, tiles, ntiles, hid16, d, mid);
  }
}

QWENOX_TU_API void launch_k_ht4r_mid_rot_h(int max_tiles, const __half* guv16, const float* dn_suh,
                                           const MoeTile* tiles, const int* ntiles, __half* hid16,
                                           int mid, hipStream_t st_) {
  k_ht4r_mid_rot_h<<<dim3((unsigned)max_tiles, 1, 1), 256, 0, st_>>>(
      guv16, dn_suh, tiles, ntiles, hid16, mid);
}

QWENOX_TU_API void launch_k_ht4r_wmma_dn(int bn, int max_tiles, const uint8_t* codes,
                                         const float* svh, const __half* hid16,
                                         const float* pweight, const MoeTile* tiles,
                                         const int* ntiles, __half* pairs16, int d, int mid,
                                         hipStream_t st_, int mode) {
  if ((d & 255) == 0) {
    const dim3 grid((unsigned)(d / 256), (unsigned)max_tiles, 1);
    if (bn == 128) {
      if (mode == 4)
        k_ht4r_wmma_dn256m<128, 4><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else if (mode == 3)
        k_ht4r_wmma_dn256m<128, 3><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else if (mode == 2)
        k_ht4r_wmma_dn256m<128, 2><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else if (mode == 1)
        k_ht4r_wmma_dn256m<128, 1><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else
        k_ht4r_wmma_dn256m<128, 0><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    } else if (bn == 16) {
      if (mode == 4)
        k_ht4r_wmma_dn256m<16, 4><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else if (mode == 3)
        k_ht4r_wmma_dn256m<16, 3><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else if (mode == 2)
        k_ht4r_wmma_dn256m<16, 2><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else if (mode == 1)
        k_ht4r_wmma_dn256m<16, 1><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else
        k_ht4r_wmma_dn256m<16, 0><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    } else {
      if (mode == 4)
        k_ht4r_wmma_dn256m<64, 4><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else if (mode == 3)
        k_ht4r_wmma_dn256m<64, 3><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else if (mode == 2)
        k_ht4r_wmma_dn256m<64, 2><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else if (mode == 1)
        k_ht4r_wmma_dn256m<64, 1><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
      else
        k_ht4r_wmma_dn256m<64, 0><<<grid, 256, 0, st_>>>(
            codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    }
    return;
  }
  const dim3 grid((unsigned)(d / 128), (unsigned)max_tiles, 1);
  if (bn == 128) {
    if (mode == 4)
      k_ht4r_wmma_dn<128, 4><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else if (mode == 3)
      k_ht4r_wmma_dn<128, 3><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else if (mode == 2)
      k_ht4r_wmma_dn<128, 2><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else if (mode == 1)
      k_ht4r_wmma_dn<128, 1><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else
      k_ht4r_wmma_dn<128, 0><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
  } else if (bn == 16) {
    if (mode == 4)
      k_ht4r_wmma_dn<16, 4><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else if (mode == 3)
      k_ht4r_wmma_dn<16, 3><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else if (mode == 2)
      k_ht4r_wmma_dn<16, 2><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else if (mode == 1)
      k_ht4r_wmma_dn<16, 1><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else
      k_ht4r_wmma_dn<16, 0><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
  } else {
    if (mode == 4)
      k_ht4r_wmma_dn<64, 4><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else if (mode == 3)
      k_ht4r_wmma_dn<64, 3><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else if (mode == 2)
      k_ht4r_wmma_dn<64, 2><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else if (mode == 1)
      k_ht4r_wmma_dn<64, 1><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else
      k_ht4r_wmma_dn<64, 0><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
  }
}

QWENOX_TU_API void launch_k_ht4r_reduce_f16(const __half* pairs16, const int* pairids,
                                            const void* ey, bool ey_bf16, const float* sg,
                                            void* acc_out, bool out_bf16, const float* w4hc,
                                            uint16_t* Rhc, int P, int d, int k, hipStream_t st_) {
  const unsigned nw = (unsigned)(d / 8);
  const unsigned bx = (nw % 256u == 0u) ? 256u : ((nw % 128u == 0u) ? 128u : 64u);
  const unsigned gx = (nw + bx - 1u) / bx;
  const dim3 grid(gx, (unsigned)P, 1);
  if (Rhc && w4hc) {
    if (ey_bf16)
      k_ht4r_reduce_f16<true, false, true><<<grid, bx, 0, st_>>>(
          pairs16, pairids, ey, sg, acc_out, w4hc, Rhc, P, d, k);
    else
      k_ht4r_reduce_f16<false, false, true><<<grid, bx, 0, st_>>>(
          pairs16, pairids, ey, sg, acc_out, w4hc, Rhc, P, d, k);
  } else if (ey_bf16 && out_bf16) {
    k_ht4r_reduce_f16<true, true, false><<<grid, bx, 0, st_>>>(
        pairs16, pairids, ey, sg, acc_out, nullptr, nullptr, P, d, k);
  } else if (ey_bf16) {
    k_ht4r_reduce_f16<true, false, false><<<grid, bx, 0, st_>>>(
        pairs16, pairids, ey, sg, acc_out, nullptr, nullptr, P, d, k);
  } else if (out_bf16) {
    k_ht4r_reduce_f16<false, true, false><<<grid, bx, 0, st_>>>(
        pairs16, pairids, ey, sg, acc_out, nullptr, nullptr, P, d, k);
  } else {
    k_ht4r_reduce_f16<false, false, false><<<grid, bx, 0, st_>>>(
        pairs16, pairids, ey, sg, acc_out, nullptr, nullptr, P, d, k);
  }
}
