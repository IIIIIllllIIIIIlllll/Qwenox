// 28b_kernels_ht4r.inc — Qwenox native Trellis-4 (ht4r, dtype=26) 3D MoE kernels.
//
// Clean-room implementation based on QTIP (Apache 2.0):
//   - L=14 trellis window (mask 0x3fff), Qwenox prime hash multipliers:
//     M0 = 0x6ef9, M1 = 0x690d; affine c = 1.732421875/256 (0x1eee), d = -10.3828125 (0xc931).
//   - 2D per-expert sidecars:
//     * gate_up_proj: shared input suh [D], per-expert svh [E, 2*mid]
//     * down_proj:    per-expert suh [E, mid], per-expert svh [E, D]
//   - Standard 8 KiB 128x128 tiles per expert, contiguous [gate, up] for gate_up_proj.

namespace ht4r {

static constexpr uint32_t kM0 = 0x6ef9u;
static constexpr uint32_t kM1 = 0x690du;
static constexpr uint32_t kMask14 = 0x3fffu;

__device__ __forceinline__ uint32_t h2(uint32_t a0, uint32_t a1) {
  const uint32_t w0 = a0 & kMask14;
  const uint32_t w1 = a1 & kMask14;
  const uint32_t p0 = ((w0 * kM0) & 0xffffu) | (((w0 * kM1) & 0xffffu) << 16);
  const uint32_t p1 = ((w1 * kM0) & 0xffffu) | (((w1 * kM1) & 0xffffu) << 16);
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

__device__ __forceinline__ void val2(uint32_t a0, uint32_t a1, float& v0, float& v1) {
  const uint32_t bits = h2(a0, a1);
  const __half2 r = *(const __half2*)&bits;
  v0 = __low2float(r);
  v1 = __high2float(r);
}

}  // namespace ht4r

// 3D routed-expert gate_up_proj GEMV in rotated domain + fused FWHT-128 & per-expert svh.
// Grid: (P * k, 2 * mid / 128), Block: 256 (8 waves = 8 q-blocks of 16 rows).
// x_rot: f32 [P][d] (already rotated by experts.su + H128 / sqrt(128)).
// out:   f32 [P * k][2 * mid] (original domain).
__global__ __launch_bounds__(256) void k_ht4r_moe_gu(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const float* __restrict__ x_rot, const int* __restrict__ topids, float* __restrict__ out,
    int P, int k, int d, int mid, int id_stride) {
  __shared__ float sx[128];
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

  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * 8192u;
  const float* xp_base = x_rot + (size_t)p * (size_t)d;

  float acc = 0.0f;
  for (int tx = 0; tx < ntx; tx++) {
    if (tid < 128) sx[tid] = xp_base[tx * 128 + tid];
    __syncthreads();

    const uint8_t* tb = row_tiles + (size_t)tx * 8192u;
#pragma unroll
    for (int g = 0; g < 8; g++) {
      const uint32_t cur = *(const uint32_t*)(tb + g * 1024 + w * 128 + lane * 4);
      const uint32_t prev = __shfl(cur, prev_lane, 32);
      const float* xs = sx + g * 16 + (lane >> 4) * 8;
      float v0, v1;
      ht4r::val2(__builtin_amdgcn_alignbit(prev, cur, 28),
                 __builtin_amdgcn_alignbit(prev, cur, 24), v0, v1);
      acc = fmaf(v0, xs[0], fmaf(v1, xs[1], acc));
      ht4r::val2(__builtin_amdgcn_alignbit(prev, cur, 20),
                 __builtin_amdgcn_alignbit(prev, cur, 16), v0, v1);
      acc = fmaf(v0, xs[2], fmaf(v1, xs[3], acc));
      ht4r::val2(__builtin_amdgcn_alignbit(prev, cur, 12),
                 __builtin_amdgcn_alignbit(prev, cur, 8), v0, v1);
      acc = fmaf(v0, xs[4], fmaf(v1, xs[5], acc));
      ht4r::val2(__builtin_amdgcn_alignbit(prev, cur, 4), cur, v0, v1);
      acc = fmaf(v0, xs[6], fmaf(v1, xs[7], acc));
    }
    __syncthreads();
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
__global__ __launch_bounds__(256) void k_ht4r_moe_dn(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const float* __restrict__ hid, const int* __restrict__ topids,
    const float* __restrict__ topw, float* __restrict__ acc_out, int P, int k, int d, int mid,
    int id_stride) {
  __shared__ float sx[128];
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

  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * 8192u;
  const float* hp_base = hid + (size_t)slot * (size_t)mid;

  float acc = 0.0f;
  for (int tx = 0; tx < ntx; tx++) {
    if (tid < 128) sx[tid] = hp_base[tx * 128 + tid];
    __syncthreads();

    const uint8_t* tb = row_tiles + (size_t)tx * 8192u;
#pragma unroll
    for (int g = 0; g < 8; g++) {
      const uint32_t cur = *(const uint32_t*)(tb + g * 1024 + w * 128 + lane * 4);
      const uint32_t prev = __shfl(cur, prev_lane, 32);
      const float* xs = sx + g * 16 + (lane >> 4) * 8;
      float v0, v1;
      ht4r::val2(__builtin_amdgcn_alignbit(prev, cur, 28),
                 __builtin_amdgcn_alignbit(prev, cur, 24), v0, v1);
      acc = fmaf(v0, xs[0], fmaf(v1, xs[1], acc));
      ht4r::val2(__builtin_amdgcn_alignbit(prev, cur, 20),
                 __builtin_amdgcn_alignbit(prev, cur, 16), v0, v1);
      acc = fmaf(v0, xs[2], fmaf(v1, xs[3], acc));
      ht4r::val2(__builtin_amdgcn_alignbit(prev, cur, 12),
                 __builtin_amdgcn_alignbit(prev, cur, 8), v0, v1);
      acc = fmaf(v0, xs[4], fmaf(v1, xs[5], acc));
      ht4r::val2(__builtin_amdgcn_alignbit(prev, cur, 4), cur, v0, v1);
      acc = fmaf(v0, xs[6], fmaf(v1, xs[7], acc));
    }
    __syncthreads();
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
                                        int mid, int id_stride, hipStream_t st_) {
  k_ht4r_moe_gu<<<dim3((unsigned)(P * k), (unsigned)((2 * mid) / 128), 1), 256, 0, st_>>>(
      codes, svh, x_rot, topids, out, P, k, d, mid, id_stride);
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
                                        hipStream_t st_) {
  k_ht4r_moe_dn<<<dim3((unsigned)(P * k), (unsigned)(d / 128), 1), 256, 0, st_>>>(
      codes, svh, hid, topids, topw, acc_out, P, k, d, mid, id_stride);
}

// ---- Bucketed FP16 WMMA Prefill Kernels for ht4r (P > 16) ------------------

// Bucketed 64-slot FP16 WMMA gate_up_proj (reads each active expert's weights once per 64 slots).
// Grid: (max_tiles, 2 * mid / 128), Block: 256 (8 waves = 128 output rows).
__global__ __launch_bounds__(256) void k_ht4r_wmma_gu(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const __half* __restrict__ x16, const int* __restrict__ tokidx,
    const MoeTile* __restrict__ tiles, const int* __restrict__ ntiles,
    float* __restrict__ guv, int d, int mid) {
  const int ti = (int)blockIdx.x;
  if (ti >= *ntiles) return;
  const MoeTile mt = tiles[ti];
  const int e = mt.expert, first = mt.first, count = mt.count;
  const int ty = (int)blockIdx.y;
  const int nty = (2 * mid) >> 7;
  const int ntx = d >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int qrowA = lane & 15;

  __shared__ union {
    __half x[64 * 128];
    float z[32 * 128];
  } smem;

  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * 8192u;

  htw_v8f acc[4];
#pragma unroll
  for (int pt = 0; pt < 4; pt++) acc[pt] = (htw_v8f)(0.0f);

  for (int tx = 0; tx < ntx; tx++) {
    // Cooperative load of up to 64 slots x 128 fp16s (32 halfs/thread = 4 uint4/thread)
    for (int r = w; r < count; r += 8) {
      const int tok = tokidx[first + r];
      const uint32_t* src = (const uint32_t*)(x16 + (size_t)tok * (size_t)d + tx * 128);
      uint32_t* dst = (uint32_t*)(smem.x + r * 128);
      dst[lane] = src[lane];
      dst[32 + lane] = src[32 + lane];
    }
    __syncthreads();

    const uint8_t* tb = row_tiles + (size_t)tx * 8192u + w * 128 + lane * 4;
#pragma unroll
    for (int g = 0; g < 8; g++) {
      const uint32_t cur = *(const uint32_t*)(tb + g * 1024);
      const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
      const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                                 (int)0xfedcba98, false, false);
      const uint32_t prev = (lane & 15) ? rr : xx;
      uint32_t own[4], oth[4];
#pragma unroll
      for (int j = 0; j < 4; j++)
        own[j] = ht4r::h2(__builtin_amdgcn_alignbit(prev, cur, 28 - 8 * j),
                          __builtin_amdgcn_alignbit(prev, cur, 24 - 8 * j));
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
      for (int pt = 0; pt < 4; pt++) {
        if (pt * 16 >= count) break;
        htw_v8u av = (htw_v8u)(0u);
        const int sr = pt * 16 + qrowA;
        if (sr < count) {
          const __half* ap = smem.x + sr * 128 + g * 16;
          const uint4 lo = *(const uint4*)ap, hi4 = *(const uint4*)(ap + 8);
          av = (htw_v8u){lo.x, lo.y, lo.z, lo.w, hi4.x, hi4.y, hi4.z, hi4.w};
        }
        acc[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((htw_v16h)av, bf, acc[pt]);
      }
    }
    __syncthreads();
  }

  const float* sv = svh + (size_t)e * (size_t)(2 * mid) + (size_t)ty * 128u;
  // Flush 2 halves of 32 slots each (reusing 16 KiB LDS as float[32][128])
  for (int half = 0; half < 2; half++) {
    const int s0 = half * 32;
    if (s0 >= count) break;
    const int ns = min(32, count - s0);
#pragma unroll
    for (int pt = 0; pt < 2; pt++) {
#pragma unroll
      for (int ee = 0; ee < 8; ee++) {
        const int loc = pt * 16 + ee * 2 + (lane >> 4);
        if (loc < ns) smem.z[loc * 128 + w * 16 + (lane & 15)] = acc[half * 2 + pt][ee];
      }
    }
    __syncthreads();
    for (int loc = w; loc < ns; loc += 8) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = smem.z[loc * 128 + j * 32 + lane];
      hv2::fwht128(v[0], v[1], v[2], v[3], lane);
      float* dst = guv + (size_t)(first + s0 + loc) * (size_t)(2 * mid) + (size_t)ty * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int r = j * 32 + lane;
        dst[r] = v[j] * hv2::kRs128 * sv[r];
      }
    }
    __syncthreads();
  }
}

// Bucketed mid activation: iterates over MoeTile (exact expert id from tile),
// reads contiguous guv[slot][2*mid], applies SiLU(gate)*up * dn_suh[e] -> FWHT-128 / sqrt(128) -> __half hid16[slot][mid].
__global__ __launch_bounds__(256) void k_ht4r_mid_rot_h(
    const float* __restrict__ guv, const float* __restrict__ dn_suh,
    const MoeTile* __restrict__ tiles, const int* __restrict__ ntiles,
    __half* __restrict__ hid16, int mid) {
  const int ti = (int)blockIdx.x;
  if (ti >= *ntiles) return;
  const MoeTile mt = tiles[ti];
  const int e = mt.expert, first = mt.first, count = mt.count;
  const int lane = (int)threadIdx.x & 31;
  const int b = (int)threadIdx.x >> 5;
  if (b >= (mid >> 7)) return;

  const float* su = dn_suh + (size_t)e * (size_t)mid + (size_t)b * 128u;
  for (int r = 0; r < count; r++) {
    const int slot = first + r;
    const float* g_ptr = guv + (size_t)slot * (size_t)(2 * mid) + (size_t)b * 128u;
    const float* u_ptr = g_ptr + mid;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int i = j * 32 + lane;
      const float g = g_ptr[i];
      const float silu = g / (1.0f + __expf(-g));
      v[j] = silu * u_ptr[i] * su[i];
    }
    hv2::fwht128(v[0], v[1], v[2], v[3], lane);
    __half* dst = hid16 + (size_t)slot * (size_t)mid + (size_t)b * 128u;
#pragma unroll
    for (int j = 0; j < 4; j++) dst[j * 32 + lane] = __float2half(v[j] * hv2::kRs128);
  }
}

// Bucketed 64-slot FP16 WMMA down_proj (reads contiguous hid16[slot][mid], writes weighted atomicAdd to acc[tok][d]).
// Grid: (max_tiles, d / 128), Block: 256.
__global__ __launch_bounds__(256) void k_ht4r_wmma_dn(
    const uint8_t* __restrict__ codes, const float* __restrict__ svh,
    const __half* __restrict__ hid16, const int* __restrict__ tokidx,
    const float* __restrict__ pweight, const MoeTile* __restrict__ tiles,
    const int* __restrict__ ntiles, float* __restrict__ acc_out, int d, int mid) {
  const int ti = (int)blockIdx.x;
  if (ti >= *ntiles) return;
  const MoeTile mt = tiles[ti];
  const int e = mt.expert, first = mt.first, count = mt.count;
  const int ty = (int)blockIdx.y;
  const int nty = d >> 7;
  const int ntx = mid >> 7;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  const int qrowA = lane & 15;

  __shared__ union {
    __half x[64 * 128];
    float z[32 * 128];
  } smem;

  const uint8_t* row_tiles =
      codes + ((size_t)e * (size_t)nty + (size_t)ty) * (size_t)ntx * 8192u;

  htw_v8f acc[4];
#pragma unroll
  for (int pt = 0; pt < 4; pt++) acc[pt] = (htw_v8f)(0.0f);

  for (int tx = 0; tx < ntx; tx++) {
    for (int r = w; r < count; r += 8) {
      const uint32_t* src = (const uint32_t*)(hid16 + (size_t)(first + r) * (size_t)mid + tx * 128);
      uint32_t* dst = (uint32_t*)(smem.x + r * 128);
      dst[lane] = src[lane];
      dst[32 + lane] = src[32 + lane];
    }
    __syncthreads();

    const uint8_t* tb = row_tiles + (size_t)tx * 8192u + w * 128 + lane * 4;
#pragma unroll
    for (int g = 0; g < 8; g++) {
      const uint32_t cur = *(const uint32_t*)(tb + g * 1024);
      const uint32_t rr = (uint32_t)__builtin_amdgcn_mov_dpp((int)cur, 0x121, 0xf, 0xf, false);
      const uint32_t xx = (uint32_t)__builtin_amdgcn_permlanex16((int)rr, (int)rr, 0x76543210,
                                                                 (int)0xfedcba98, false, false);
      const uint32_t prev = (lane & 15) ? rr : xx;
      uint32_t own[4], oth[4];
#pragma unroll
      for (int j = 0; j < 4; j++)
        own[j] = ht4r::h2(__builtin_amdgcn_alignbit(prev, cur, 28 - 8 * j),
                          __builtin_amdgcn_alignbit(prev, cur, 24 - 8 * j));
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
      for (int pt = 0; pt < 4; pt++) {
        if (pt * 16 >= count) break;
        htw_v8u av = (htw_v8u)(0u);
        const int sr = pt * 16 + qrowA;
        if (sr < count) {
          const __half* ap = smem.x + sr * 128 + g * 16;
          const uint4 lo = *(const uint4*)ap, hi4 = *(const uint4*)(ap + 8);
          av = (htw_v8u){lo.x, lo.y, lo.z, lo.w, hi4.x, hi4.y, hi4.z, hi4.w};
        }
        acc[pt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32((htw_v16h)av, bf, acc[pt]);
      }
    }
    __syncthreads();
  }

  const float* sv = svh + (size_t)e * (size_t)d + (size_t)ty * 128u;
  for (int half = 0; half < 2; half++) {
    const int s0 = half * 32;
    if (s0 >= count) break;
    const int ns = min(32, count - s0);
#pragma unroll
    for (int pt = 0; pt < 2; pt++) {
#pragma unroll
      for (int ee = 0; ee < 8; ee++) {
        const int loc = pt * 16 + ee * 2 + (lane >> 4);
        if (loc < ns) smem.z[loc * 128 + w * 16 + (lane & 15)] = acc[half * 2 + pt][ee];
      }
    }
    __syncthreads();
    for (int loc = w; loc < ns; loc += 8) {
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; j++) v[j] = smem.z[loc * 128 + j * 32 + lane];
      hv2::fwht128(v[0], v[1], v[2], v[3], lane);
      const int sl = first + s0 + loc;
      const int tok = tokidx[sl];
      const float scale = hv2::kRs128 * pweight[sl];
      float* dst = acc_out + (size_t)tok * (size_t)d + (size_t)ty * 128u;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int r = j * 32 + lane;
        atomicAdd(&dst[r], v[j] * scale * sv[r]);
      }
    }
    __syncthreads();
  }
}

QWENOX_TU_API void launch_k_ht4r_wmma_gu(int max_tiles, const uint8_t* codes, const float* svh,
                                         const __half* x16, const int* tokidx,
                                         const MoeTile* tiles, const int* ntiles, float* guv,
                                         int d, int mid, hipStream_t st_) {
  k_ht4r_wmma_gu<<<dim3((unsigned)max_tiles, (unsigned)((2 * mid) / 128), 1), 256, 0, st_>>>(
      codes, svh, x16, tokidx, tiles, ntiles, guv, d, mid);
}

QWENOX_TU_API void launch_k_ht4r_mid_rot_h(int max_tiles, const float* guv, const float* dn_suh,
                                           const MoeTile* tiles, const int* ntiles, __half* hid16,
                                           int mid, hipStream_t st_) {
  k_ht4r_mid_rot_h<<<dim3((unsigned)max_tiles, 1, 1), (unsigned)((mid / 128) * 32), 0, st_>>>(
      guv, dn_suh, tiles, ntiles, hid16, mid);
}

QWENOX_TU_API void launch_k_ht4r_wmma_dn(int max_tiles, const uint8_t* codes, const float* svh,
                                         const __half* hid16, const int* tokidx,
                                         const float* pweight, const MoeTile* tiles,
                                         const int* ntiles, float* acc_out, int d, int mid,
                                         hipStream_t st_) {
  k_ht4r_wmma_dn<<<dim3((unsigned)max_tiles, (unsigned)(d / 128), 1), 256, 0, st_>>>(
      codes, svh, hid16, tokidx, pweight, tiles, ntiles, acc_out, d, mid);
}
