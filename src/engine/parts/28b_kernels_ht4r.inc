// 28b_kernels_ht4r.inc — Trellis 3D MoE kernels:
//   Mode 0: Qwenox native Trellis-4 (ht4r, dtype=26; L=14, M0=0x6ef9, M1=0x690d, contiguous [gate, up])
//   Mode 1: Halogen v2 Trellis-4    (ht4,  dtype=16 L4; L=16, 0x83dcd12d, interleaved [gate_g, up_g])
//   Mode 2: Halogen v2 Trellis-3    (ht3,  dtype=16 L3; L=16, 0x83dcd12d, 6144 B/tile, interleaved [gate_g, up_g])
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

template <int Mode>
__device__ __forceinline__ uint32_t decode_h2(uint32_t a0, uint32_t a1) {
  if constexpr (Mode == 0) return h2(a0, a1);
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
__device__ __forceinline__ void decode_g_val8(const uint8_t* g_ptr, int w, int lane, int prev_lane,
                                              float wv[8]) {
  (void)prev_lane;
  if constexpr (Mode == 0 || Mode == 1) {
    const uint32_t cur = *(const uint32_t*)(g_ptr + w * 128 + lane * 4);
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
    const uint32_t w_raw = (lane < 24) ? *(const uint32_t*)(g_ptr + w * 96 + lane * 4) : 0u;
    const int base_w = (24 * lane + 2) >> 5;
    const uint32_t w0 = __shfl(w_raw, base_w ? (base_w - 1) : 23, 32);
    const uint32_t w1 = __shfl(w_raw, base_w, 32);
    const uint32_t w2 = __shfl(w_raw, (base_w == 23) ? 0 : (base_w + 1), 32);
    uint32_t c8[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int bit_end = 24 * lane + 3 * (k + 1);
      const int w_lo = (bit_end - 1) >> 5;
      const int sh = 32 - (bit_end - (w_lo << 5));
      const uint32_t hi = (w_lo == base_w) ? w0 : w1;
      const uint32_t lo = (w_lo == base_w) ? w1 : w2;
      c8[k] = __builtin_amdgcn_alignbit(hi, lo, sh);
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
      decode_val2<2>(c8[2 * j], c8[2 * j + 1], wv[2 * j], wv[2 * j + 1]);
  }
}

template <int Mode>
__device__ __forceinline__ void decode_cw_h4(uint32_t cur, int lane, uint32_t own[4]) {
  if constexpr (Mode == 0 || Mode == 1) {
    const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
    const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                               (int)0xfedcba98, false, false);
    const uint32_t prev = (lane & 15) ? rr : xx;
#pragma unroll
    for (int j = 0; j < 4; j++)
      own[j] = decode_h2<Mode>(__builtin_amdgcn_alignbit(prev, cur, 28 - 8 * j),
                               __builtin_amdgcn_alignbit(prev, cur, 24 - 8 * j));
  } else {
    const int base_w = (24 * lane + 2) >> 5;
    const uint32_t w0 = __shfl(cur, base_w ? (base_w - 1) : 23, 32);
    const uint32_t w1 = __shfl(cur, base_w, 32);
    const uint32_t w2 = __shfl(cur, (base_w == 23) ? 0 : (base_w + 1), 32);
    uint32_t c8[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int bit_end = 24 * lane + 3 * (k + 1);
      const int w_lo = (bit_end - 1) >> 5;
      const int sh = 32 - (bit_end - (w_lo << 5));
      const uint32_t hi = (w_lo == base_w) ? w0 : w1;
      const uint32_t lo = (w_lo == base_w) ? w1 : w2;
      c8[k] = __builtin_amdgcn_alignbit(hi, lo, sh);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) own[j] = ht_h2(c8[2 * j], c8[2 * j + 1]);
  }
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

  constexpr size_t kGBytes = (Mode == 2) ? 768u : 1024u;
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
  __shared__ float sx[2][128];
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
  const int prev_lane = (lane + 31) & 31;

  constexpr size_t kGBytes = (Mode == 2) ? 768u : 1024u;
  constexpr size_t kTileBytes = 8u * kGBytes;
  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * kTileBytes;
  const float* hp_base = hid + (size_t)slot * (size_t)mid;

  float acc = 0.0f;
  for (int tx = 0; tx < ntx; tx++) {
    const int buf = tx & 1;
    if (tid < 128) sx[buf][tid] = hp_base[tx * 128 + tid];
    __syncthreads();

    const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
#pragma unroll
    for (int g = 0; g < 8; g++) {
      float wv[8];
      ht4r::decode_g_val8<Mode>(tb + (size_t)g * kGBytes, w, lane, prev_lane, wv);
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

QWENOX_TU_API void launch_k_ht4r_moe_gu(const uint8_t* codes, const float* svh, const float* x_rot,
                                        const int* topids, float* out, int P, int k, int d,
                                        int mid, int id_stride, hipStream_t st_, int mode) {
  const dim3 grid((unsigned)(P * k), (unsigned)((2 * mid) / 128), 1);
  if (mode == 2)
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
                                        hipStream_t st_, int mode) {
  const dim3 grid((unsigned)(P * k), (unsigned)(d / 128), 1);
  if (mode == 2)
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

template <int Mode>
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
  const int cnt = mt.count;  // 1..8
  const int ty = (int)blockIdx.x;
  const int nty = (2 * mid) >> 7;
  const int ntx = d >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int prev_lane = (lane + 31) & 31;

  __shared__ float sx[8][128];
  __shared__ int s_tok[8];
  if (tid < cnt) s_tok[tid] = tokidx[start + tid];
  __syncthreads();

  constexpr size_t kGBytes = (Mode == 2) ? 768u : 1024u;
  constexpr size_t kTileBytes = (Mode == 0) ? 8192u : (16u * kGBytes);
  const int nty_half = nty >> 1;
  const int ty_pair = (ty < nty_half) ? ty : (ty - nty_half);
  const int which = (ty < nty_half) ? 0 : 1;
  const uint8_t* row_tiles =
      (Mode == 0) ? (codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * 8192u)
                  : (codes + ((size_t)e * (size_t)nty_half + (size_t)ty_pair) * (size_t)ntx *
                                 kTileBytes);

  float acc[8];
#pragma unroll
  for (int m = 0; m < 8; m++) acc[m] = 0.0f;

  for (int tx = 0; tx < ntx; tx++) {
    for (int idx = tid; idx < cnt * 128; idx += 256) {
      const int m = idx >> 7;
      const int c = idx & 127;
      sx[m][c] = x_rot[(size_t)s_tok[m] * (size_t)d + tx * 128 + c];
    }
    __syncthreads();

    const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
#pragma unroll
    for (int g = 0; g < 8; g++) {
      const uint8_t* g_ptr =
          (Mode == 0) ? (tb + (size_t)g * 1024u) : (tb + (size_t)(2 * g + which) * kGBytes);
      float wv[8];
      ht4r::decode_g_val8<Mode>(g_ptr, w, lane, prev_lane, wv);
      const int xoff = g * 16 + (lane >> 4) * 8;
      if (cnt == 1) {
        const float* xs = &sx[0][xoff];
        acc[0] = fmaf(wv[0], xs[0], fmaf(wv[1], xs[1], acc[0]));
        acc[0] = fmaf(wv[2], xs[2], fmaf(wv[3], xs[3], acc[0]));
        acc[0] = fmaf(wv[4], xs[4], fmaf(wv[5], xs[5], acc[0]));
        acc[0] = fmaf(wv[6], xs[6], fmaf(wv[7], xs[7], acc[0]));
      } else {
        for (int m = 0; m < cnt; m++) {
          const float* xs = &sx[m][xoff];
          float a = acc[m];
          a = fmaf(wv[0], xs[0], fmaf(wv[1], xs[1], a));
          a = fmaf(wv[2], xs[2], fmaf(wv[3], xs[3], a));
          a = fmaf(wv[4], xs[4], fmaf(wv[5], xs[5], a));
          a = fmaf(wv[6], xs[6], fmaf(wv[7], xs[7], a));
          acc[m] = a;
        }
      }
    }
    __syncthreads();
  }

  // Reuse sx[m][128] as sz[m][128] for wave reduction + parallel FWHT-128 across waves.
  for (int m = 0; m < cnt; m++) {
    acc[m] += __shfl_xor(acc[m], 16, 32);
    if (lane < 16) sx[m][w * 16 + lane] = acc[m];
  }
  __syncthreads();

  if (w < cnt) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = sx[w][j * 32 + lane];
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

template <int Mode>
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
  const int cnt = mt.count;  // 1..8
  const int ty = (int)blockIdx.x;
  const int nty = d >> 7;
  const int ntx = mid >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int prev_lane = (lane + 31) & 31;

  __shared__ float sx[8][128];

  constexpr size_t kGBytes = (Mode == 2) ? 768u : 1024u;
  constexpr size_t kTileBytes = 8u * kGBytes;
  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * kTileBytes;

  float acc[8];
#pragma unroll
  for (int m = 0; m < 8; m++) acc[m] = 0.0f;

  for (int tx = 0; tx < ntx; tx++) {
    for (int idx = tid; idx < cnt * 128; idx += 256) {
      const int m = idx >> 7;
      const int c = idx & 127;
      sx[m][c] = hid[(size_t)(start + m) * (size_t)mid + tx * 128 + c];
    }
    __syncthreads();

    const uint8_t* tb = row_tiles + (size_t)tx * kTileBytes;
#pragma unroll
    for (int g = 0; g < 8; g++) {
      float wv[8];
      ht4r::decode_g_val8<Mode>(tb + (size_t)g * kGBytes, w, lane, prev_lane, wv);
      const int xoff = g * 16 + (lane >> 4) * 8;
      if (cnt == 1) {
        const float* xs = &sx[0][xoff];
        acc[0] = fmaf(wv[0], xs[0], fmaf(wv[1], xs[1], acc[0]));
        acc[0] = fmaf(wv[2], xs[2], fmaf(wv[3], xs[3], acc[0]));
        acc[0] = fmaf(wv[4], xs[4], fmaf(wv[5], xs[5], acc[0]));
        acc[0] = fmaf(wv[6], xs[6], fmaf(wv[7], xs[7], acc[0]));
      } else {
        for (int m = 0; m < cnt; m++) {
          const float* xs = &sx[m][xoff];
          float a = acc[m];
          a = fmaf(wv[0], xs[0], fmaf(wv[1], xs[1], a));
          a = fmaf(wv[2], xs[2], fmaf(wv[3], xs[3], a));
          a = fmaf(wv[4], xs[4], fmaf(wv[5], xs[5], a));
          a = fmaf(wv[6], xs[6], fmaf(wv[7], xs[7], a));
          acc[m] = a;
        }
      }
    }
    __syncthreads();
  }

  for (int m = 0; m < cnt; m++) {
    acc[m] += __shfl_xor(acc[m], 16, 32);
    if (lane < 16) sx[m][w * 16 + lane] = acc[m];
  }
  __syncthreads();

  if (w < cnt) {
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = sx[w][j * 32 + lane];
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

QWENOX_TU_API void launch_k_ht4r_moe_gu_grp(int max_tiles, const uint8_t* codes, const float* svh,
                                            const float* x_rot, const int* tokidx,
                                            const MoeTile* tiles, const int* ntiles, float* out,
                                            int d, int mid, hipStream_t st_, int mode) {
  const dim3 grid((unsigned)((2 * mid) / 128), (unsigned)max_tiles, 1);
  if (mode == 2)
    k_ht4r_moe_gu_grp<2><<<grid, 256, 0, st_>>>(
        codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
  else if (mode == 1)
    k_ht4r_moe_gu_grp<1><<<grid, 256, 0, st_>>>(
        codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
  else
    k_ht4r_moe_gu_grp<0><<<grid, 256, 0, st_>>>(
        codes, svh, x_rot, tokidx, tiles, ntiles, out, d, mid);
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
                                            int d, int mid, hipStream_t st_, int mode) {
  const dim3 grid((unsigned)(d / 128), (unsigned)max_tiles, 1);
  if (mode == 2)
    k_ht4r_moe_dn_grp<2><<<grid, 256, 0, st_>>>(
        codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
  else if (mode == 1)
    k_ht4r_moe_dn_grp<1><<<grid, 256, 0, st_>>>(
        codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
  else
    k_ht4r_moe_dn_grp<0><<<grid, 256, 0, st_>>>(
        codes, svh, hid, pweight, tiles, ntiles, pairs, d, mid);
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
  static_assert(BN == 64 || BN == 128, "BN must be 64 or 128");
  constexpr int NPT = BN / 16;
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
    float z[32 * kZStride];
  } smem;

  if (tid < count) s_tok[tid] = tokidx[first + tid];
  __syncthreads();

  constexpr size_t kGBytes = (Mode == 2) ? 768u : 1024u;
  constexpr size_t kQBytes = (Mode == 2) ? 96u : 128u;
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
      nxt[gi] = (Mode == 2 && lane >= 24) ? 0u : *(const uint32_t*)(tb0 + (size_t)gi * kGStep);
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
          nxt[gi] = (Mode == 2 && lane >= 24) ? 0u : *(const uint32_t*)(tbn + (size_t)gi * kGStep);
      }
      __syncthreads();

#pragma unroll
      for (int gi = 0; gi < 4; gi++) {
        uint32_t own[4], oth[4];
        ht4r::decode_cw_h4<Mode>(cw[gi], lane, own);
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
  for (int chunk = 0; chunk < NPT / 2; chunk++) {
    const int s0 = chunk * 32;
    if (s0 >= count) break;
    const int ns = min(32, count - s0);
#pragma unroll
    for (int pt = 0; pt < 2; pt++) {
#pragma unroll
      for (int ee = 0; ee < 8; ee++) {
        const int loc = pt * 16 + ee * 2 + (lane >> 4);
        if (loc < ns) smem.z[loc * kZStride + w * 16 + (lane & 15)] = acc[chunk * 2 + pt][ee];
      }
    }
    __syncthreads();
    for (int loc = w; loc < ns; loc += 8) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = smem.z[loc * kZStride + j * 32 + lane];
      hv2::fwht128(v[0], v[1], v[2], v[3], lane);
      __half* dst = guv16 + (size_t)(first + s0 + loc) * (size_t)(2 * mid) + (size_t)ty * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) dst[j * 32 + lane] = __float2half(v[j] * svr[j]);
    }
    __syncthreads();
  }
}

// Bucketed mid activation: reads __half guv16[slot][2*mid], writes __half hid16[slot][mid].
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
  const int rows_per_blk = 8 / nb;
  const int r_off = wid / nb;
  const int b = wid - r_off * nb;
  if (r_off >= rows_per_blk) return;

  const float* su = dn_suh + (size_t)e * (size_t)mid + (size_t)b * 128u;
  for (int r = r_off; r < count; r += rows_per_blk) {
    const int slot = first + r;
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
    __half* dst = hid16 + (size_t)slot * (size_t)mid + (size_t)b * 128u;
#pragma unroll
    for (int j = 0; j < 4; j++) dst[j * 32 + lane] = __float2half(v[j] * hv2::kRs128);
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
  static_assert(BN == 64 || BN == 128, "BN must be 64 or 128");
  constexpr int NPT = BN / 16;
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
    float z[32 * kZStride];
  } smem;

  constexpr size_t kGBytes = (Mode == 2) ? 768u : 1024u;
  constexpr size_t kQBytes = (Mode == 2) ? 96u : 128u;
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
      nxt[gi] = (Mode == 2 && lane >= 24) ? 0u : *(const uint32_t*)(tb0 + (size_t)gi * kGBytes);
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
          nxt[gi] = (Mode == 2 && lane >= 24) ? 0u : *(const uint32_t*)(tbn + (size_t)gi * kGBytes);
      }
      __syncthreads();

#pragma unroll
      for (int gi = 0; gi < 4; gi++) {
        uint32_t own[4], oth[4];
        ht4r::decode_cw_h4<Mode>(cw[gi], lane, own);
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
  for (int chunk = 0; chunk < NPT / 2; chunk++) {
    const int s0 = chunk * 32;
    if (s0 >= count) break;
    const int ns = min(32, count - s0);
#pragma unroll
    for (int pt = 0; pt < 2; pt++) {
#pragma unroll
      for (int ee = 0; ee < 8; ee++) {
        const int loc = pt * 16 + ee * 2 + (lane >> 4);
        if (loc < ns) smem.z[loc * kZStride + w * 16 + (lane & 15)] = acc[chunk * 2 + pt][ee];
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
      __half* dst = pairs16 + (size_t)sl * (size_t)d + (size_t)ty * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) dst[j * 32 + lane] = __float2half(v[j] * pw * svr[j]);
    }
    __syncthreads();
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
  const int col = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 8;
  if (col >= d) return;

  float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
  const int* pids = pairids + (size_t)p * (size_t)k;
  for (int s = 0; s < k; s++) {
    const int sl = pids[s];
    const uint4 raw = *(const uint4*)(pairs16 + (size_t)sl * (size_t)d + col);
    const __half2 h0 = *(const __half2*)&raw.x;
    const __half2 h1 = *(const __half2*)&raw.y;
    const __half2 h2 = *(const __half2*)&raw.z;
    const __half2 h3 = *(const __half2*)&raw.w;
    s0 += __low2float(h0); s1 += __high2float(h0);
    s2 += __low2float(h1); s3 += __high2float(h1);
    s4 += __low2float(h2); s5 += __high2float(h2);
    s6 += __low2float(h3); s7 += __high2float(h3);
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
    const float* wt = w4hc + (size_t)p * 4u;
    uint16_t* Rt = Rhc + (size_t)p * 4u * (size_t)d + col;
#pragma unroll
    for (int b2 = 0; b2 < 4; b2++) {
      const float inj = 2.0f / (1.0f + __expf(-wt[b2] * 0.25f));
      uint4* rp = (uint4*)(Rt + (size_t)b2 * (size_t)d);
      const uint4 cur = *rp;
      uint4 out;
      out.x = (uint32_t)f2bf(fmaf(inj, s0, bf2f((uint16_t)(cur.x & 0xffffu)))) |
              ((uint32_t)f2bf(fmaf(inj, s1, bf2f((uint16_t)(cur.x >> 16)))) << 16);
      out.y = (uint32_t)f2bf(fmaf(inj, s2, bf2f((uint16_t)(cur.y & 0xffffu)))) |
              ((uint32_t)f2bf(fmaf(inj, s3, bf2f((uint16_t)(cur.y >> 16)))) << 16);
      out.z = (uint32_t)f2bf(fmaf(inj, s4, bf2f((uint16_t)(cur.z & 0xffffu)))) |
              ((uint32_t)f2bf(fmaf(inj, s5, bf2f((uint16_t)(cur.z >> 16)))) << 16);
      out.w = (uint32_t)f2bf(fmaf(inj, s6, bf2f((uint16_t)(cur.w & 0xffffu)))) |
              ((uint32_t)f2bf(fmaf(inj, s7, bf2f((uint16_t)(cur.w >> 16)))) << 16);
      *rp = out;
    }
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
    if (mode == 2)
      k_ht4r_wmma_gu<128, 2><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else if (mode == 1)
      k_ht4r_wmma_gu<128, 1><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
    else
      k_ht4r_wmma_gu<128, 0><<<grid, 256, 0, st_>>>(
          codes, svh, x16, tokidx, tiles, ntiles, guv16, d, mid);
  } else {
    if (mode == 2)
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
  const dim3 grid((unsigned)(d / 128), (unsigned)max_tiles, 1);
  if (bn == 128) {
    if (mode == 2)
      k_ht4r_wmma_dn<128, 2><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else if (mode == 1)
      k_ht4r_wmma_dn<128, 1><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
    else
      k_ht4r_wmma_dn<128, 0><<<grid, 256, 0, st_>>>(
          codes, svh, hid16, pweight, tiles, ntiles, pairs16, d, mid);
  } else {
    if (mode == 2)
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
  const unsigned gx = (unsigned)((d / 8 + 255) / 256);
  const dim3 grid(gx, (unsigned)P, 1);
  if (Rhc && w4hc) {
    if (ey_bf16)
      k_ht4r_reduce_f16<true, false, true><<<grid, 256, 0, st_>>>(
          pairs16, pairids, ey, sg, acc_out, w4hc, Rhc, P, d, k);
    else
      k_ht4r_reduce_f16<false, false, true><<<grid, 256, 0, st_>>>(
          pairs16, pairids, ey, sg, acc_out, w4hc, Rhc, P, d, k);
  } else if (ey_bf16 && out_bf16) {
    k_ht4r_reduce_f16<true, true, false><<<grid, 256, 0, st_>>>(
        pairs16, pairids, ey, sg, acc_out, nullptr, nullptr, P, d, k);
  } else if (ey_bf16) {
    k_ht4r_reduce_f16<true, false, false><<<grid, 256, 0, st_>>>(
        pairs16, pairids, ey, sg, acc_out, nullptr, nullptr, P, d, k);
  } else if (out_bf16) {
    k_ht4r_reduce_f16<false, true, false><<<grid, 256, 0, st_>>>(
        pairs16, pairids, ey, sg, acc_out, nullptr, nullptr, P, d, k);
  } else {
    k_ht4r_reduce_f16<false, false, false><<<grid, 256, 0, st_>>>(
        pairs16, pairids, ey, sg, acc_out, nullptr, nullptr, P, d, k);
  }
}
