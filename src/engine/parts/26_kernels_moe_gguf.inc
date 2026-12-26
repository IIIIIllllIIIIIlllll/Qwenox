// --- GGUF routed-expert F16 WMMA GEMM ---------------------------------------
//
// Ported from gufo (MIT, src/models/qwen38_flash_next/kernels/rocm/
// kernels.hip.cpp, RoutedF16GEMMKernel) and adapted to this engine's routing
// data: expert-sorted slots (d_eoff / d_tokidx), 64-slot MoeTile list from
// k_moe_tiles, outputs indexed by slot.
//
// Weights stay in their raw llama.cpp block formats (Q4_K / Q5_K for
// gate+up, Q5_0 / Q5_1 / Q8_0 for down; the MTP sidecar has Q8_0 gate+up too).
// Each stage (two 32-element K blocks) stages
// the packed codes plus one (scale, bias) half2 per (row, K block) in LDS;
// each wave then decodes only its own 16 rows to F16 right after the LDS read:
//
//   code -> half via v_perm into the mantissa of 1024.0 (0x6400 | q == 1024+q
//   exactly for q < 32), a packed subtract of 1024 (1040 for Q5_0 to produce
//   q-16, or 1152 for Q8_0 whose signed bytes are q+128 after flipping the
//   sign bit), then one packed FMA w = q * scale + bias,
//   (scale, bias) = (d*sc, -dmin*mn) for Q4_K/Q5_K, (d, m) for Q5_1,
//   (d, 0) for Q5_0/Q8_0.
//
// The matrix core then accumulates the whole K extent in F32
// (wmma_f32_16x16x16_f16). Activations are F16 rows.
//
// Block = 256 threads = 8 waves, BM = 128 weight rows (16 per wave), BN = 64
// slots (one MoeTile), BK = 2 K blocks per stage.
//   kPair (gate/up): waves 0-3 compute 64 gate rows, waves 4-7 the matching
//     64 up rows; the epilogue writes F16 hid[slot][m] = up * silu(gate).
//     grid = (m / 64, tiles).
//   !kPair (down): F32 out[slot][m], grid = (m / 128, tiles).
// Rows of a tile past its count read zero activations and are not written.

#include <type_traits>

#include "../gguf_iq3s_grid.h"
#include "../gguf_iq3xxs_iq2s_grid.h"
#include "../gguf_iq2xxs_iq2xs_grid.h"

namespace moegg {

#ifndef QWENOX_ENGINE_KERNELS_H
constexpr int kQ4K = 12, kQ5K = 13, kQ6K = 14, kQ50 = 6, kQ51 = 7, kQ80 = 8;  // gguf::Type values
// IQ formats (UD-IQ4_XS GGUF): small-P GEMV only here; their WMMA path is the
// LUT kernel family (27_kernels_moe_lut.inc, moe_ggx_up / moe_ggx_down).
// Names differ from moelut::kIQ4NL/... (k_moe_lut uses both namespaces).
constexpr int kIq4nl = 20, kIq3s = 21, kIq4xs = 23;
// These IQ2/IQ3 gate/up formats need 256-aligned k (down k = 640 is not aligned).
constexpr int kIq2xxs = 16, kIq2xs = 17;
constexpr int kIq3xxs = 18, kIq2s = 22;
constexpr int kQ20 = 42;  // GGML_TYPE_Q2_0: 18 B / 64, 2.25 bpw
constexpr int kBf16 = 30;  // GGML_TYPE_BF16: 2 B / elem
constexpr uint32_t kHalfMagic = 0x64646464U;              // 1024.0 high bytes

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v8f wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

template <int T>
__host__ __device__ constexpr size_t row_bytes(size_t k) {
  return T == kQ4K   ? (k / 256) * 144
       : T == kQ5K   ? (k / 256) * 176
       : T == kQ6K   ? (k / 256) * 210
       : T == kQ50   ? (k / 32) * 22
       : T == kQ51   ? (k / 32) * 24
       : T == kIq4nl ? (k / 32) * 18
       : T == kIq4xs ? (k / 256) * 136
       : T == kIq3s  ? (k / 256) * 110
       : T == kIq2xxs ? (k / 256) * 66
       : T == kIq2xs ? (k / 256) * 74
       : T == kIq3xxs ? (k / 256) * 98
       : T == kIq2s  ? (k / 256) * 82
       : T == kQ20  ? (k / 64) * 18
       : T == kBf16 ? k * 2
                     : (k / 32) * 34;
}
#endif

__device__ __forceinline__ uint32_t header_byte(const uint4& h, uint32_t i) {
  const uint32_t word = i < 4 ? h.x : i < 8 ? h.y : i < 12 ? h.z : h.w;
  return (word >> (8U * (i & 3U))) & 0xFFU;
}

// Bit `s` of each of the four bytes of `w`, packed into bits 0-3.
__device__ __forceinline__ uint32_t gather_bit(uint32_t w, int s) {
  return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

// Bits 0-3 of `bits` spread to bit 4 of each byte.
__device__ __forceinline__ uint32_t spread_high(uint32_t bits) {
  return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}

__device__ __forceinline__ void codes_to_halves(uint32_t codes, __half2 magic,
                                                __half2 scale2, __half2 bias2,
                                                __half2& lo, __half2& hi) {
  const uint32_t p0 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
  const uint32_t p1 = __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
  lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
  hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

#ifndef QWENOX_ENGINE_KERNELS_H
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }
#endif

}  // namespace moegg

// w: expert-stacked weights [E][m][row_bytes(k)] (gate for kPair), w_up: the
// up tensor (kPair only). x: F16 [*, k] rows; tokidx maps slot -> x row
// (nullptr: x row = slot, used by down which reads hid[slot]).
template <int kType, bool kPair, int BN = 64, bool kF16Out = false>
__launch_bounds__(256) __global__
    void k_moe_gg(const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_up,
                  const __half* __restrict__ x, const int* __restrict__ tokidx,
                  const MoeTile* __restrict__ tiles, const int* __restrict__ ntiles,
                  float* __restrict__ out, __half* __restrict__ out_half, int m, int k) {
  using namespace moegg;
  constexpr bool kBf16t = kType == kBf16;
  constexpr int BM = 128, BK = kBf16t ? 1 : 2;
  static_assert(BN % 16 == 0 && BN <= 128, "BN must match the MoeTile size (<= 128)");
  constexpr int kTokTiles = BN / 16;
  constexpr bool kQ50t = kType == kQ50;
  constexpr bool kQ5 = kQ50t || kType == kQ51;
  constexpr bool kQ5Kt = kType == kQ5K;
  constexpr bool kQ6Kt = kType == kQ6K;
  constexpr bool kQ8 = kType == kQ80;
  constexpr bool kByteStage = kQ8 || kQ6Kt;
  static_assert(!kPair || kType == kQ4K || kType == kQ5K || kType == kQ80 || kType == kBf16,
                "pair = K-quant, Q8_0 or BF16 gate/up");
  constexpr int kChunks = kBf16t ? 4 : (kByteStage ? 2 * BK : BK);
  constexpr int kCodeBytes = BM * kChunks * 16;
  constexpr int kHighBytes = (kQ5 || kQ5Kt) ? BK * BM * 4 : 0;
  constexpr int kScaleBytes = BK * BM * 4;
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  constexpr int kStageBytes = kCodeBytes + kHighBytes + kScaleBytes + kActBytes;
  constexpr int kLdsBytes = kStageBytes > 8 * 1024 ? kStageBytes : 8 * 1024;
  __shared__ __attribute__((aligned(16))) uint8_t lds[kLdsBytes];
  auto* s_codes = reinterpret_cast<uint4*>(lds);
  auto* s_high = reinterpret_cast<uint32_t*>(lds + kCodeBytes);
  auto* s_scale = reinterpret_cast<uint32_t*>(lds + kCodeBytes + kHighBytes);
  auto* s_act = reinterpret_cast<uint4*>(lds + kCodeBytes + kHighBytes + kScaleBytes);

  if ((int)blockIdx.y >= *ntiles) return;
  const MoeTile tile = tiles[blockIdx.y];
  const int expert = tile.expert;
  const int slot0 = tile.first;
  const int nrows = tile.count;  // <= BN
  const int live_tok_tiles = (nrows + 15) / 16;
  const int num_kb = k / 32;
  const size_t rb = row_bytes<kType>((size_t)k);

  const int tid = threadIdx.x;
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  constexpr int kRows = kPair ? BM / 2 : BM;
  const int r_block = (int)blockIdx.x * kRows;

  // Weight fetch: thread = (row tid/2, 16-byte chunk tid%2).
  const int f_c = tid & 1;
  const uint8_t* f_ptr;
  bool f_live;
  {
    const int r = r_block + (kPair ? (tid >> 1) % kRows : (tid >> 1));
    f_live = r < m;
    const uint8_t* base = w;
    if (kPair && (tid >> 1) >= kRows) base = w_up;
    f_ptr = base + (size_t)expert * m * rb + (size_t)(f_live ? r : (m - 1)) * rb;
  }
  uint4 f_header = make_uint4(0u, 0u, 0u, 0u);
  uint4 f_codes;
  uint4 code_cache[4];
  uint4 f_codes_hi;
  uint4 f_qh[2];
  uint32_t f_high = 0, f_dm = 0;
  int f_sb32 = 0;
  constexpr int kActFetch = (BN * BK * 4 + 255) / 256;
  constexpr int kActChunks = BN * BK * 4;
  static_assert(kActChunks <= kActFetch * 256, "activation fetch");
  uint4 a_data[kActFetch];
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + i * 256;
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    int src = -1;
    if (chunk < kActChunks && t < nrows) src = tokidx ? tokidx[slot0 + t] : slot0 + t;
    a_src[i] = src >= 0 ? x + (size_t)src * k + sub * 8 : nullptr;
    a_slot[i] = chunk < kActChunks ? sub * kActStride + t : -1;
  }

  const auto swizzle = [](int row, int c) {
    return row * kChunks + (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
  };

  const auto fetch_stage = [&](int kb0) {
    if constexpr (kQ50t) {
      const uint8_t* blk = f_ptr + (kb0 + f_c) * 22;
      f_dm = 0;
      __builtin_memcpy(&f_dm, blk, 2);
      __builtin_memcpy(&f_high, blk + 2, 4);
      __builtin_memcpy(&f_codes, blk + 6, 16);
    } else if constexpr (kQ5) {
      const int kb = kb0 + f_c;
      const auto* words = reinterpret_cast<const uint2*>(f_ptr) + kb * 3;
      const uint2 w0 = words[0], w1 = words[1], w2 = words[2];
      f_codes = make_uint4(w1.x, w1.y, w2.x, w2.y);
      f_high = w0.y;
      f_dm = w0.x;
    } else if constexpr (kQ6Kt) {
      const int block = kb0 / 8;
      const uint8_t* blk = f_ptr + (size_t)block * 210;
      const int sb32 = (kb0 % 8) + f_c;
      const int h = sb32 >> 2, qq = sb32 & 3;
      const uint8_t* ql = blk + 64 * h + 32 * (qq & 1);
      const uint8_t* qh = blk + 128 + 32 * h;
      uint16_t dh = 0;
      __builtin_memcpy(&dh, blk + 208, 2);
      const float d = f_live ? __half2float(__ushort_as_half(dh)) : 0.0f;
      const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h) + 2 * qq;
      f_dm = __builtin_bit_cast(uint32_t, __floats2half2_rn(d * (float)sc[0], d * (float)sc[1]));
      uint8_t qbuf[32];
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        const uint8_t nib = (qq >> 1) ? (ql[l] >> 4) : (ql[l] & 0x0Fu);
        qbuf[l] = (uint8_t)(nib | (((qh[l] >> (2 * qq)) & 3u) << 4));
      }
      __builtin_memcpy(&f_codes, qbuf, 16);
      __builtin_memcpy(&f_codes_hi, qbuf + 16, 16);
    } else if constexpr (kBf16t) {
      const uint4* blk = reinterpret_cast<const uint4*>(f_ptr + (size_t)kb0 * 64) + 2 * f_c;
      f_codes = f_live ? blk[0] : make_uint4(0u, 0u, 0u, 0u);
      f_codes_hi = f_live ? blk[1] : make_uint4(0u, 0u, 0u, 0u);
    } else if constexpr (kQ8) {
      const uint8_t* blk = f_ptr + (kb0 + f_c) * 34;
      f_dm = *reinterpret_cast<const uint16_t*>(blk);
      __builtin_memcpy(&f_codes, blk + 2, 16);
      __builtin_memcpy(&f_codes_hi, blk + 18, 16);
    } else {
      constexpr int kBlockChunks = kQ5Kt ? 11 : 9;
      constexpr int kCodeChunk = kQ5Kt ? 3 : 1;
      const int block = kb0 / 8;
      const auto* blk = reinterpret_cast<const uint4*>(f_ptr) + block * kBlockChunks;
      if (kb0 % 8 == 0) {
        f_header = blk[0];
        if constexpr (kPair) {
#pragma unroll
          for (int g = 0; g < 4; ++g) code_cache[g] = blk[kCodeChunk + g * 2 + f_c];
        }
        if constexpr (kQ5Kt) {
          f_qh[0] = blk[1];
          f_qh[1] = blk[2];
        }
      }
      const int sb32 = (kb0 % 8) + f_c;
      if constexpr (kPair) {
        const int g = sb32 / 2;
        f_codes = g == 0 ? code_cache[0] : g == 1 ? code_cache[1] : g == 2 ? code_cache[2] : code_cache[3];
      } else {
        f_codes = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
      }
      f_sb32 = sb32;
      if constexpr (kQ5Kt) {
        const uint32_t qh[8] = {f_qh[0].x, f_qh[0].y, f_qh[0].z, f_qh[0].w,
                                f_qh[1].x, f_qh[1].y, f_qh[1].z, f_qh[1].w};
        uint32_t high = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) high |= gather_bit(qh[i], sb32) << (4 * i);
        f_high = high;
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      a_data[i] = a_src[i] ? *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32)
                           : make_uint4(0u, 0u, 0u, 0u);
  };

  const auto commit_stage = [&]() {
    const int row = tid >> 1;
    uint32_t scale_bias = 0;
    if constexpr (kByteStage || kBf16t) {
      s_codes[swizzle(row, 2 * f_c)] = f_codes;
      s_codes[swizzle(row, 2 * f_c + 1)] = f_codes_hi;
      scale_bias = (kByteStage && f_live) ? f_dm : 0U;  // Q8_0: (d, 0); Q6_K: (d*sc0, d*sc1)
    } else {
      s_codes[swizzle(row, f_c)] = f_codes;
    }
    if constexpr (kQ5Kt || kQ5) s_high[f_c * BM + row] = f_high;
    if constexpr (kByteStage || kBf16t) {
    } else if constexpr (kQ5) {
      const __half2 dm = __builtin_bit_cast(__half2, f_dm);
      const float d = f_live ? __low2float(dm) : 0.0f;
      const float mn = f_live ? __high2float(dm) : 0.0f;
      scale_bias = __builtin_bit_cast(uint32_t, __floats2half2_rn(d, mn));
    } else {
      const int sb32 = f_sb32;
      uint32_t sc, mn;
      if (sb32 < 4) {
        sc = header_byte(f_header, 4 + sb32) & 0x3FU;
        mn = header_byte(f_header, 8 + sb32) & 0x3FU;
      } else {
        sc = (header_byte(f_header, 8 + sb32) & 0x0FU) | ((header_byte(f_header, sb32) >> 6U) << 4U);
        mn = (header_byte(f_header, 8 + sb32) >> 4U) | ((header_byte(f_header, 4 + sb32) >> 6U) << 4U);
      }
      const __half2 dm = __builtin_bit_cast(__half2, f_header.x);
      const float scale = f_live ? __low2float(dm) * (float)sc : 0.0f;
      const float offset = f_live ? __high2float(dm) * (float)mn : 0.0f;
      scale_bias = __builtin_bit_cast(uint32_t, __floats2half2_rn(scale, -offset));
    }
    if constexpr (!kBf16t) s_scale[f_c * BM + row] = scale_bias;
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      if (a_slot[i] >= 0) s_act[a_slot[i]] = a_data[i];
  };

  v8f acc[kTokTiles];
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) acc[j] = v8f{0, 0, 0, 0, 0, 0, 0, 0};

  const float magic_f = kQ8 ? -1152.0f : kQ6Kt ? -1056.0f : kQ50t ? -1040.0f : -1024.0f;
  const __half2 magic = __floats2half2_rn(magic_f, magic_f);
  const __half2 zero2 = __floats2half2_rn(0.0f, 0.0f);
  const auto compute_stage = [&]() {
    const int row = wave_id * 16 + sub_lane;
    uint4 raw[BK];
    if constexpr (!kByteStage && !kBf16t) {
#pragma unroll
      for (int c = 0; c < BK; ++c) raw[c] = s_codes[swizzle(row, c)];
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      __half2 h[16];
      if constexpr (kBf16t) {
        const uint4 c0 = s_codes[swizzle(row, 0)];
        const uint4 c1 = s_codes[swizzle(row, 1)];
        const uint4 c2 = s_codes[swizzle(row, 2)];
        const uint4 c3 = s_codes[swizzle(row, 3)];
        const uint32_t words[16] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w,
                                    c2.x, c2.y, c2.z, c2.w, c3.x, c3.y, c3.z, c3.w};
#pragma unroll
        for (int i = 0; i < 16; ++i)
          h[i] = __floats2half2_rn(__uint_as_float(words[i] << 16),
                                   __uint_as_float(words[i] & 0xFFFF0000u));
      } else {
        const __half2 sb = __builtin_bit_cast(__half2, s_scale[kb * BM + row]);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        uint32_t nib[8];
        if constexpr (kByteStage) {
          const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, 2 * kb + 1)];
          const uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) nib[i] = kQ8 ? (words[i] ^ 0x80808080U) : words[i];
        } else if constexpr (kQ5) {
          const uint4 r = raw[kb];
          const uint32_t high = s_high[kb * BM + row];
          const uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            nib[i] = (words[i] & 0x0F0F0F0FU) | spread_high((high >> (4 * i)) & 0xFU);
            nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) | spread_high((high >> (16 + 4 * i)) & 0xFU);
          }
        } else {
          const unsigned shift = 4U * (unsigned)kb;
          const uint32_t words[8] = {raw[0].x, raw[0].y, raw[0].z, raw[0].w,
                                     raw[1].x, raw[1].y, raw[1].z, raw[1].w};
          const uint32_t high = kQ5Kt ? s_high[kb * BM + row] : 0U;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
            if constexpr (kQ5Kt) nib[i] |= spread_high((high >> (4 * i)) & 0xFU);
          }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if constexpr (kQ6Kt)
            codes_to_halves(nib[i], magic, i < 4 ? scale2 : bias2, zero2, h[2 * i], h[2 * i + 1]);
          else
            codes_to_halves(nib[i], magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
        }
      }
      v16h a_lo, a_hi;
      __builtin_memcpy(&a_lo, &h[0], 32);
      __builtin_memcpy(&a_hi, &h[8], 32);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        asm volatile("" ::: "memory");  // keep one token tile's fragments live
        if (j >= live_tok_tiles) continue;
        const uint4* frag = s_act + (kb * 4) * kActStride + j * 16 + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) b[q] = frag[q * kActStride];
        v16h b_lo, b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
        acc[j] = wmma(a_lo, b_lo, acc[j]);
        acc[j] = wmma(a_hi, b_hi, acc[j]);
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) fetch_stage(kb0 + BK);
    compute_stage();
    __syncthreads();
  }

  if constexpr (kPair) {
    // Waves 0-3 hold gate rows, 4-7 the matching up rows: pair them in LDS.
    constexpr unsigned stride = 18;
    constexpr unsigned plane = 16 * stride;
    static_assert(8 * plane * sizeof(float) <= kLdsBytes, "pair epilogue LDS");
    float* base = reinterpret_cast<float*>(lds);
    float* scratch = base + wave_id * plane;
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      if (j >= live_tok_tiles) break;  // uniform across the block
#pragma unroll
      for (int l = 0; l < 8; ++l) scratch[sub_lane * stride + 2 * l + half_id] = acc[j][l];
      __syncthreads();
#pragma unroll
      for (int unit = 0; unit < 2; ++unit) {
        const int flat = (unit * 256 + tid) * 2;
        const int t = j * 16 + flat / kRows;
        const int r = flat % kRows;
        if (t < nrows && r_block + r < m) {
          const int idx = (r / 16) * plane + (flat / kRows) * stride + r % 16;
          __half vals[2];
#pragma unroll
          for (int v = 0; v < 2; ++v) {
            const float g = base[idx + v];
            const float u = base[idx + v + 4 * plane];
            vals[v] = __float2half(u * g * sigmoidf_(g));
          }
          const size_t o = (size_t)(slot0 + t) * m + r_block + r;
          *reinterpret_cast<__half2*>(out_half + o) = __halves2half2(vals[0], vals[1]);
        }
      }
      __syncthreads();
    }
    return;
  }

  // Down: transpose each 16x16 tile through LDS; one 64 B row segment per slot.
  float* tile_scratch = reinterpret_cast<float*>(lds) + wave_id * 256;
  const int r0 = r_block + wave_id * 16;
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j) {
    if (j >= live_tok_tiles) break;
#pragma unroll
    for (int l = 0; l < 8; ++l) tile_scratch[sub_lane * 16 + 2 * l + half_id] = acc[j][l];
    __builtin_amdgcn_wave_barrier();
    if constexpr (kF16Out) {
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int flat2 = (s * 32 + lane_id) * 2;
        const int t = j * 16 + (flat2 >> 4);
        const int r = r0 + (flat2 & 15);
        if (t < nrows && r < m)
          *reinterpret_cast<__half2*>(out_half + (size_t)(slot0 + t) * m + r) =
              __floats2half2_rn(tile_scratch[flat2], tile_scratch[flat2 + 1]);
      }
    } else {
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int flat = s * 32 + lane_id;
        const int t = j * 16 + (flat >> 4);
        const int r = r0 + (flat & 15);
        if (t < nrows && r < m) out[(size_t)(slot0 + t) * m + r] = tile_scratch[flat];
      }
    }
    __builtin_amdgcn_wave_barrier();
  }
}

// F32 [P][d] -> F16 [P][d] (d % 4 == 0).
__global__ void k_f32_to_f16_v4(const float* __restrict__ x, __half* __restrict__ y, size_t n4) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n4) return;
  const float4 v = reinterpret_cast<const float4*>(x)[i];
  __half2* o = reinterpret_cast<__half2*>(y) + 2 * i;
  o[0] = __floats2half2_rn(v.x, v.y);
  o[1] = __floats2half2_rn(v.z, v.w);
}

// Strided-row variant for the dense-LUT dispatch (A3/§11.3): F32 [P][n] with
// row stride xs -> packed F16 [P][n] (n % 4 == 0). Same per-element
// __floats2half2_rn rounding as k_f32_to_f16_v4.
__global__ void k_f32_to_f16_v4s(const float* __restrict__ x,
                                 __half* __restrict__ out, uint64_t xs, int P,
                                 int n) {
  uint64_t n4 = (uint64_t)n / 4;
  uint64_t i4 = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (i4 >= (uint64_t)P * n4) return;
  uint64_t t = i4 / n4;
  uint64_t c = (i4 - t * n4) * 4;
  float4 v = *(const float4*)(x + t * xs + c);
  __half2* o = reinterpret_cast<__half2*>(out + t * n + c);
  o[0] = __floats2half2_rn(v.x, v.y);
  o[1] = __floats2half2_rn(v.z, v.w);
}

// bf16 [n] -> f16 [n] (8 elems/thread; requires n % 8 == 0 and 16B-aligned
// pointers). bf16 values are exactly representable in f16 within f16's range
// (m7 -> m10, no rounding). The dense-LUT dispatch converts xbf inputs with
// this when the f32 pre-image is stale (pre-gate/norm); safe in place
// (src == dst): each thread reads its own 16B before writing it.
__global__ void k_bf16_to_f16_v8(const uint16_t* __restrict__ src,
                                 __half* __restrict__ dst, size_t n8) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n8) return;
  const uint4 v = reinterpret_cast<const uint4*>(src)[i];
  __half2* o = reinterpret_cast<__half2*>(dst) + 4 * i;
  o[0] = __floats2half2_rn(__uint_as_float(v.x << 16),
                           __uint_as_float(v.x & 0xffff0000u));
  o[1] = __floats2half2_rn(__uint_as_float(v.y << 16),
                           __uint_as_float(v.y & 0xffff0000u));
  o[2] = __floats2half2_rn(__uint_as_float(v.z << 16),
                           __uint_as_float(v.z & 0xffff0000u));
  o[3] = __floats2half2_rn(__uint_as_float(v.w << 16),
                           __uint_as_float(v.w & 0xffff0000u));
}

// Sort-free routing for tiny P (decode, graph-capturable): one single-slot
// tile per (token, top-k slot) pair in token-major order, so pairids is the
// identity and the weighted reduce sums in expert-rank order. Only sensible
// when tokens share no experts (P == 1): shared experts would be re-read.
__global__ void k_moe_gg_route1(const int* __restrict__ topids, const float* __restrict__ topw,
                                int P, int k, int id_stride, int* __restrict__ tokidx,
                                float* __restrict__ pw, int* __restrict__ pairids,
                                MoeTile* __restrict__ tiles, int* __restrict__ ntiles) {
  const int p = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (p == 0) *ntiles = P * k;
  if (p >= P * k) return;
  const int t = p / k, s = p % k;
  tokidx[p] = t;
  pw[p] = topw[t * id_stride + s];
  pairids[p] = p;
  tiles[p] = MoeTile{topids[t * id_stride + s], p, 1};
}

// Host launchers: return false for an unsupported type combination.
// gate/up: hid[slot][m] F16 = up * silu(gate), x = F16 [P][k] via tokidx.
template <int kT>
static void moe_gg_up_launch(dim3 grid, bool mt, const uint8_t* gate, const uint8_t* up,
                             const __half* x, const int* tokidx, const MoeTile* tiles,
                             const int* ntiles, __half* hid, int m, int k, hipStream_t st) {
  if (mt)
    k_moe_gg<kT, true, 128><<<grid, 256, 0, st>>>(gate, up, x, tokidx, tiles, ntiles, nullptr, hid, m, k);
  else
    k_moe_gg<kT, true, 64><<<grid, 256, 0, st>>>(gate, up, x, tokidx, tiles, ntiles, nullptr, hid, m, k);
}

QWENOX_TU_API bool moe_gg_up(int type, const uint8_t* gate, const uint8_t* up, const __half* x,
                      const int* tokidx, const MoeTile* tiles, const int* ntiles, int max_tiles,
                      __half* hid, int m, int k, hipStream_t st,
                      bool mt QWENOX_DEF_ARG(false)) {
  if (m % 64 || k % (type == moegg::kQ80 ? 64 : 256)) return false;
  dim3 grid(m / 64, max_tiles);
  if (type == moegg::kQ4K)       moe_gg_up_launch<moegg::kQ4K>(grid, mt, gate, up, x, tokidx, tiles, ntiles, hid, m, k, st);
  else if (type == moegg::kQ5K)  moe_gg_up_launch<moegg::kQ5K>(grid, mt, gate, up, x, tokidx, tiles, ntiles, hid, m, k, st);
  else if (type == moegg::kQ80)  moe_gg_up_launch<moegg::kQ80>(grid, mt, gate, up, x, tokidx, tiles, ntiles, hid, m, k, st);
  else if (type == moegg::kBf16) moe_gg_up_launch<moegg::kBf16>(grid, mt, gate, up, x, tokidx, tiles, ntiles, hid, m, k, st);
  else return false;
  return true;
}

template <int kT>
static void moe_gg_down_launch(dim3 grid, bool mt, bool f16, const uint8_t* dn, const __half* hid,
                               const MoeTile* tiles, const int* ntiles, float* pairs, __half* hp,
                               int m, int k, hipStream_t st) {
  if (mt) {
    if (f16) k_moe_gg<kT, false, 128, true><<<grid, 256, 0, st>>>(dn, nullptr, hid, nullptr, tiles, ntiles, nullptr, hp, m, k);
    else     k_moe_gg<kT, false, 128, false><<<grid, 256, 0, st>>>(dn, nullptr, hid, nullptr, tiles, ntiles, pairs, nullptr, m, k);
  } else {
    if (f16) k_moe_gg<kT, false, 64, true><<<grid, 256, 0, st>>>(dn, nullptr, hid, nullptr, tiles, ntiles, nullptr, hp, m, k);
    else     k_moe_gg<kT, false, 64, false><<<grid, 256, 0, st>>>(dn, nullptr, hid, nullptr, tiles, ntiles, pairs, nullptr, m, k);
  }
}

// down: pairs[slot][m] F32 or F16 (unweighted), hid = F16 [slot][k].
QWENOX_TU_API bool moe_gg_down(int type, const uint8_t* dn, const __half* hid, const MoeTile* tiles,
                        const int* ntiles, int max_tiles, float* pairs, int m, int k,
                        hipStream_t st, bool f16 QWENOX_DEF_ARG(false),
                        bool mt QWENOX_DEF_ARG(false)) {
  if (m % 128 || k % 64) return false;
  dim3 grid(m / 128, max_tiles);
  __half* hp = reinterpret_cast<__half*>(pairs);
  if (type == moegg::kQ50)       moe_gg_down_launch<moegg::kQ50>(grid, mt, f16, dn, hid, tiles, ntiles, pairs, hp, m, k, st);
  else if (type == moegg::kQ51)  moe_gg_down_launch<moegg::kQ51>(grid, mt, f16, dn, hid, tiles, ntiles, pairs, hp, m, k, st);
  else if (type == moegg::kQ80)  moe_gg_down_launch<moegg::kQ80>(grid, mt, f16, dn, hid, tiles, ntiles, pairs, hp, m, k, st);
  else if (type == moegg::kQ4K)  { if (k % 256) return false; moe_gg_down_launch<moegg::kQ4K>(grid, mt, f16, dn, hid, tiles, ntiles, pairs, hp, m, k, st); }
  else if (type == moegg::kQ5K)  { if (k % 256) return false; moe_gg_down_launch<moegg::kQ5K>(grid, mt, f16, dn, hid, tiles, ntiles, pairs, hp, m, k, st); }
  else if (type == moegg::kQ6K)  { if (k % 256) return false; moe_gg_down_launch<moegg::kQ6K>(grid, mt, f16, dn, hid, tiles, ntiles, pairs, hp, m, k, st); }
  else if (type == moegg::kBf16) moe_gg_down_launch<moegg::kBf16>(grid, mt, f16, dn, hid, tiles, ntiles, pairs, hp, m, k, st);
  else return false;
  return true;
}

// --- GGUF routed experts, small-P GEMV path (decode / spec verify) ----------
//
// The WMMA kernels above compute 16 rows per slot tile; at P = 1 they waste
// 15/16 of the matrix work and run ~40% below the hgn q4cp decode GEMVs.
// These kernels read the raw llama.cpp blocks with scalar FP32 math (FP32
// activations, no F16 rounding), one "unit" per lane step:
//   Q4_K / Q5_K: 64 elements = sub-block pair j of a 256 super-block
//                (low nibbles -> sub-block 2j, high nibbles -> 2j+1),
//   Q5_0 / Q5_1 / Q8_0: one 32-element block.
// gate/up: one wave per (token, slot, row m); lanes 0-15 walk the gate row,
//   lanes 16-31 the up row; hid[tok*kpt+s][m] = up * silu(gate) (FP32).
// down: LPR lanes per output row, all KPT expert partials kept in registers
//   and summed in expert-rank order with the routing weights -> out[tok][r]
//   overwritten (deterministic, no atomics, no memset), like
//   k_q4cp_gemv_gd_topk_h16.

namespace moegg {

__device__ __forceinline__ uint32_t byte_of(const uint32_t* w, int i) {
  return (w[i >> 2] >> (8 * (i & 3))) & 0xFFu;
}
// ggml get_scale_min_k4 on the 12 packed scale bytes (as 3 words)
__device__ __forceinline__ void scale_min_k4(int j, const uint32_t* q, float& s, float& m) {
  if (j < 4) {
    s = (float)(byte_of(q, j) & 63);
    m = (float)(byte_of(q, j + 4) & 63);
  } else {
    s = (float)((byte_of(q, j + 4) & 0xF) | ((byte_of(q, j - 4) >> 6) << 4));
    m = (float)((byte_of(q, j + 4) >> 4) | ((byte_of(q, j) >> 6) << 4));
  }
}

template <int T>
__host__ __device__ constexpr int unit_elems() {
  return (T == kQ4K || T == kQ5K || T == kQ20) ? 64 : 32;
}

// One weight "unit" of a raw GGUF row, loaded once (load) and dotted with
// any number of activation vectors (dot) — the expert-dedup kernels reuse one
// load for every token routed to the same expert. unit_dot = load + dot.
template <int T> struct UnitW;
template <> struct UnitW<kQ4K> {
  float d, dmin, s0, m0, s1, m1;
  uint32_t qw[8];
  int off;  // element offset of the unit in the row
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const int sb = u >> 2, j = u & 3;
    const uint8_t* blk = row + (size_t)sb * 144;
    const uint32_t dd = *(const uint32_t*)blk;
    d = __half2float(__ushort_as_half((unsigned short)(dd & 0xFFFF)));
    dmin = __half2float(__ushort_as_half((unsigned short)(dd >> 16)));
    uint32_t sc[3];
    sc[0] = *(const uint32_t*)(blk + 4);
    sc[1] = *(const uint32_t*)(blk + 8);
    sc[2] = *(const uint32_t*)(blk + 12);
    scale_min_k4(2 * j, sc, s0, m0);
    scale_min_k4(2 * j + 1, sc, s1, m1);
    const uint4* qp = (const uint4*)(blk + 16 + 32 * j);
    const uint4 qa = qp[0], qb = qp[1];
    qw[0] = qa.x; qw[1] = qa.y; qw[2] = qa.z; qw[3] = qa.w;
    qw[4] = qb.x; qw[5] = qb.y; qw[6] = qb.z; qw[7] = qb.w;
    off = sb * 256 + 64 * j;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    const float* x0 = x + off;
    float dl = 0.f, dh = 0.f, sl = 0.f, sh = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 xl = *(const float4*)(x0 + 4 * i);
      const float4 xh = *(const float4*)(x0 + 32 + 4 * i);
      const float xlv[4] = {xl.x, xl.y, xl.z, xl.w}, xhv[4] = {xh.x, xh.y, xh.z, xh.w};
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const uint32_t q = (qw[i] >> (8 * b)) & 0xFFu;
        dl += (float)(q & 0xF) * xlv[b];
        dh += (float)(q >> 4) * xhv[b];
        sl += xlv[b];
        sh += xhv[b];
      }
    }
    return d * (s0 * dl + s1 * dh) - dmin * (m0 * sl + m1 * sh);
  }
};
template <> struct UnitW<kQ5K> {
  float d, dmin, s0, m0, s1, m1;
  uint32_t qw[8], hw[8];
  int off, j;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const int sb = u >> 2;
    j = u & 3;
    const uint8_t* blk = row + (size_t)sb * 176;
    const uint32_t dd = *(const uint32_t*)blk;
    d = __half2float(__ushort_as_half((unsigned short)(dd & 0xFFFF)));
    dmin = __half2float(__ushort_as_half((unsigned short)(dd >> 16)));
    uint32_t sc[3];
    sc[0] = *(const uint32_t*)(blk + 4);
    sc[1] = *(const uint32_t*)(blk + 8);
    sc[2] = *(const uint32_t*)(blk + 12);
    scale_min_k4(2 * j, sc, s0, m0);
    scale_min_k4(2 * j + 1, sc, s1, m1);
    const uint4* qp = (const uint4*)(blk + 48 + 32 * j);
    const uint4 qa = qp[0], qb = qp[1];
    qw[0] = qa.x; qw[1] = qa.y; qw[2] = qa.z; qw[3] = qa.w;
    qw[4] = qb.x; qw[5] = qb.y; qw[6] = qb.z; qw[7] = qb.w;
    const uint4* hp = (const uint4*)(blk + 16);
    const uint4 ha = hp[0], hb = hp[1];
    hw[0] = ha.x; hw[1] = ha.y; hw[2] = ha.z; hw[3] = ha.w;
    hw[4] = hb.x; hw[5] = hb.y; hw[6] = hb.z; hw[7] = hb.w;
    off = sb * 256 + 64 * j;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    const float* x0 = x + off;
    float dl = 0.f, dh = 0.f, sl = 0.f, sh = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 xl = *(const float4*)(x0 + 4 * i);
      const float4 xh = *(const float4*)(x0 + 32 + 4 * i);
      const float xlv[4] = {xl.x, xl.y, xl.z, xl.w}, xhv[4] = {xh.x, xh.y, xh.z, xh.w};
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const uint32_t q = (qw[i] >> (8 * b)) & 0xFFu;
        const uint32_t h = (hw[i] >> (8 * b)) & 0xFFu;
        const uint32_t lo = (q & 0xF) | (((h >> (2 * j)) & 1u) << 4);
        const uint32_t hi = (q >> 4) | (((h >> (2 * j + 1)) & 1u) << 4);
        dl += (float)lo * xlv[b];
        dh += (float)hi * xhv[b];
        sl += xlv[b];
        sh += xhv[b];
      }
    }
    return d * (s0 * dl + s1 * dh) - dmin * (m0 * sl + m1 * sh);
  }
};
template <> struct UnitW<kQ6K> {
  float ds0, ds1;
  uint8_t ql[32], qh[32];
  int off, qq;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const int sb = u >> 3, ib = u & 7;
    const int h = ib >> 2;
    qq = ib & 3;
    const uint8_t* blk = row + (size_t)sb * 210;
    uint16_t dh = 0;
    __builtin_memcpy(&dh, blk + 208, 2);
    const float d = __half2float(__ushort_as_half(dh));
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + 8 * h) + 2 * qq;
    ds0 = d * (float)sc[0];
    ds1 = d * (float)sc[1];
    __builtin_memcpy(ql, blk + 64 * h + 32 * (qq & 1), 32);
    __builtin_memcpy(qh, blk + 128 + 32 * h, 32);
    off = sb * 256 + ib * 32;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    const float* x0 = x + off;
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float4 xl = *(const float4*)(x0 + 4 * i);
      const float4 xh = *(const float4*)(x0 + 16 + 4 * i);
      const float xlv[4] = {xl.x, xl.y, xl.z, xl.w}, xhv[4] = {xh.x, xh.y, xh.z, xh.w};
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const int l0 = 4 * i + b, l1 = 16 + l0;
        const int n0 = (qq >> 1) ? (ql[l0] >> 4) : (ql[l0] & 0xF);
        const int n1 = (qq >> 1) ? (ql[l1] >> 4) : (ql[l1] & 0xF);
        const int q0 = (n0 | (((qh[l0] >> (2 * qq)) & 3) << 4)) - 32;
        const int q1 = (n1 | (((qh[l1] >> (2 * qq)) & 3) << 4)) - 32;
        a0 += (float)q0 * xlv[b];
        a1 += (float)q1 * xhv[b];
      }
    }
    return ds0 * a0 + ds1 * a1;
  }
};
template <> struct UnitW<kQ51> {
  float d, mn;
  uint32_t qh, qw[4];
  int off;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const uint8_t* blk = row + (size_t)u * 24;
    const uint32_t dm = *(const uint32_t*)blk;
    d = __half2float(__ushort_as_half((unsigned short)(dm & 0xFFFF)));
    mn = __half2float(__ushort_as_half((unsigned short)(dm >> 16)));
    qh = *(const uint32_t*)(blk + 4);
    const uint2 qa = *(const uint2*)(blk + 8), qb = *(const uint2*)(blk + 16);
    qw[0] = qa.x; qw[1] = qa.y; qw[2] = qb.x; qw[3] = qb.y;
    off = u * 32;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    const float* x0 = x + off;
    float dq = 0.f, sx = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float4 xl = *(const float4*)(x0 + 4 * i);
      const float4 xh = *(const float4*)(x0 + 16 + 4 * i);
      const float xlv[4] = {xl.x, xl.y, xl.z, xl.w}, xhv[4] = {xh.x, xh.y, xh.z, xh.w};
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const int e = 4 * i + b;
        const uint32_t q = (qw[i] >> (8 * b)) & 0xFFu;
        const uint32_t lo = (q & 0xF) | (((qh >> e) & 1u) << 4);
        const uint32_t hi = (q >> 4) | (((qh >> (e + 16)) & 1u) << 4);
        dq += (float)lo * xlv[b] + (float)hi * xhv[b];
        sx += xlv[b] + xhv[b];
      }
    }
    return d * dq + mn * sx;
  }
};
template <> struct UnitW<kQ50> : UnitW<kQ51> {
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const uint8_t* blk = row + (size_t)u * 22;
    uint16_t dh;
    __builtin_memcpy(&dh, blk, 2);
    this->d = __half2float(__ushort_as_half(dh));
    this->mn = -16.0f * this->d;
    __builtin_memcpy(&this->qh, blk + 2, 4);
    __builtin_memcpy(this->qw, blk + 6, 16);
    this->off = u * 32;
  }
};
template <> struct UnitW<kQ80> {  // 34-byte blocks are only 2-byte aligned
  float d;
  uint32_t w[8];
  int off;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const uint16_t* blk = (const uint16_t*)(row + (size_t)u * 34);
    d = __half2float(__ushort_as_half(blk[0]));
#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = (uint32_t)blk[1 + 2 * i] | ((uint32_t)blk[2 + 2 * i] << 16);
    off = u * 32;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    const float* x0 = x + off;
    float dq = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 xv = *(const float4*)(x0 + 4 * i);
      dq += (float)(int8_t)(w[i] & 0xFF) * xv.x + (float)(int8_t)((w[i] >> 8) & 0xFF) * xv.y +
            (float)(int8_t)((w[i] >> 16) & 0xFF) * xv.z + (float)(int8_t)(w[i] >> 24) * xv.w;
    }
    return d * dq;
  }
};
template <> struct UnitW<kBf16> {  // 32 BF16 elements = 64 B, 16-byte aligned
  uint4 w[4];
  int off;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const uint4* p = (const uint4*)(row + (size_t)u * 64);
    w[0] = p[0]; w[1] = p[1]; w[2] = p[2]; w[3] = p[3];
    off = u * 32;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    const float* x0 = x + off;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t words[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float w0 = __uint_as_float(words[j] << 16);
        const float w1 = __uint_as_float(words[j] & 0xFFFF0000u);
        const float2 xv = *(const float2*)(x0 + 8 * i + 2 * j);
        acc = fmaf(w0, xv.x, acc);
        acc = fmaf(w1, xv.y, acc);
      }
    }
    return acc;
  }
};

// --- IQ formats: one unit = one 32-element (sub-)block --------------------
// kvalues_iq4nl as int8 bytes, looked up in registers: 4 nibble indices per
// word -> v_perm from the low (0-7) / high (8-15) table halves, bit 3 picks.
__device__ __forceinline__ uint32_t iq4_lookup4(uint32_t idx) {  // idx bytes 0..15
  constexpr uint32_t T0 = 0xBFAD9881U, T1 = 0xF6EADDCFU;  // -127 -104 -83 -65 | -49 -35 -22 -10
  constexpr uint32_t T2 = 0x26190D01U, T3 = 0x71594535U;  //   1   13  25  38 |  53  69  89 113
  const uint32_t sel = idx & 0x07070707U;
  const uint32_t lo = __builtin_amdgcn_perm(T1, T0, sel), hi = __builtin_amdgcn_perm(T3, T2, sel);
  const uint32_t m = ((idx >> 3) & 0x01010101U) * 0xFFU;
  return (hi & m) | (lo & ~m);
}
// 16 code bytes (element j = low nibble of byte j, j+16 = high nibble) . x
// Explicit fmaf chain + __fmul_rn scale in the callers: the plain and the
// expert-dedup GEMVs must round identically (bit-exact contract), which
// implicit fp-contraction does not guarantee across kernels.
__device__ __forceinline__ float iq4_dot32(const uint32_t* q, const float* __restrict__ x0) {
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t vl = iq4_lookup4(q[i] & 0x0F0F0F0FU), vh = iq4_lookup4((q[i] >> 4) & 0x0F0F0F0FU);
    const float4 xl = *(const float4*)(x0 + 4 * i);
    const float4 xh = *(const float4*)(x0 + 16 + 4 * i);
    acc = fmaf((float)(int8_t)(vl & 0xFF), xl.x, acc);
    acc = fmaf((float)(int8_t)((vl >> 8) & 0xFF), xl.y, acc);
    acc = fmaf((float)(int8_t)((vl >> 16) & 0xFF), xl.z, acc);
    acc = fmaf((float)(int8_t)(vl >> 24), xl.w, acc);
    acc = fmaf((float)(int8_t)(vh & 0xFF), xh.x, acc);
    acc = fmaf((float)(int8_t)((vh >> 8) & 0xFF), xh.y, acc);
    acc = fmaf((float)(int8_t)((vh >> 16) & 0xFF), xh.z, acc);
    acc = fmaf((float)(int8_t)(vh >> 24), xh.w, acc);
  }
  return acc;
}
// Q2_0: four 2-bit codes per byte, values {-1,0,1,2}. v_perm selects the
// sign-extended byte from the 4-entry pool {0xFF, 0x00, 0x01, 0x02}.
__device__ __forceinline__ uint32_t q2_0_levels4(uint32_t q8) {
  const uint32_t sel = (q8 & 0x03U) | ((q8 & 0x0CU) << 6) | ((q8 & 0x30U) << 12) |
                       ((q8 & 0xC0U) << 18);
  return __builtin_amdgcn_perm(0x020100FFU, 0x020100FFU, sel);
}
// 16 code bytes (64 elements, element j = 2-bit field j%4 of byte j/4) . x.
__device__ __forceinline__ float q2_0_dot64(const uint32_t* q, const float* __restrict__ x0) {
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t l0 = q2_0_levels4(q[i]);
    const uint32_t l1 = q2_0_levels4(q[i] >> 8);
    const uint32_t l2 = q2_0_levels4(q[i] >> 16);
    const uint32_t l3 = q2_0_levels4(q[i] >> 24);
    const float4 xa = *(const float4*)(x0 + 16 * i + 0);
    const float4 xb = *(const float4*)(x0 + 16 * i + 4);
    const float4 xc = *(const float4*)(x0 + 16 * i + 8);
    const float4 xd = *(const float4*)(x0 + 16 * i + 12);
    acc = fmaf((float)(int8_t)(l0 & 0xFF), xa.x, acc);
    acc = fmaf((float)(int8_t)((l0 >> 8) & 0xFF), xa.y, acc);
    acc = fmaf((float)(int8_t)((l0 >> 16) & 0xFF), xa.z, acc);
    acc = fmaf((float)(int8_t)(l0 >> 24), xa.w, acc);
    acc = fmaf((float)(int8_t)(l1 & 0xFF), xb.x, acc);
    acc = fmaf((float)(int8_t)((l1 >> 8) & 0xFF), xb.y, acc);
    acc = fmaf((float)(int8_t)((l1 >> 16) & 0xFF), xb.z, acc);
    acc = fmaf((float)(int8_t)(l1 >> 24), xb.w, acc);
    acc = fmaf((float)(int8_t)(l2 & 0xFF), xc.x, acc);
    acc = fmaf((float)(int8_t)((l2 >> 8) & 0xFF), xc.y, acc);
    acc = fmaf((float)(int8_t)((l2 >> 16) & 0xFF), xc.z, acc);
    acc = fmaf((float)(int8_t)(l2 >> 24), xc.w, acc);
    acc = fmaf((float)(int8_t)(l3 & 0xFF), xd.x, acc);
    acc = fmaf((float)(int8_t)((l3 >> 8) & 0xFF), xd.y, acc);
    acc = fmaf((float)(int8_t)((l3 >> 16) & 0xFF), xd.z, acc);
    acc = fmaf((float)(int8_t)(l3 >> 24), xd.w, acc);
  }
  return acc;
}
template <> struct UnitW<kQ20> {  // 18 B / 64, 2-byte aligned
  float d;
  uint32_t q[4];
  int off;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const uint16_t* blk = (const uint16_t*)(row + (size_t)u * 18);
    d = __half2float(__ushort_as_half(blk[0]));
    q[0] = (uint32_t)blk[1] | ((uint32_t)blk[2] << 16);
    q[1] = (uint32_t)blk[3] | ((uint32_t)blk[4] << 16);
    q[2] = (uint32_t)blk[5] | ((uint32_t)blk[6] << 16);
    q[3] = (uint32_t)blk[7] | ((uint32_t)blk[8] << 16);
    off = u * 64;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    return __fmul_rn(d, q2_0_dot64(q, x + off));
  }
};
template <> struct UnitW<kIq4nl> {  // 18 B blocks: 2-byte aligned
  float d;
  uint32_t q[4];
  int off;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const uint16_t* blk = (const uint16_t*)(row + (size_t)u * 18);
    d = __half2float(__ushort_as_half(blk[0]));
#pragma unroll
    for (int i = 0; i < 4; i++) q[i] = (uint32_t)blk[1 + 2 * i] | ((uint32_t)blk[2 + 2 * i] << 16);
    off = u * 32;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    return __fmul_rn(d, iq4_dot32(q, x + off));
  }
};
template <> struct UnitW<kIq4xs> {  // 136 B / 256: d, scales_h, scales_l[4], qs[128]
  float dl;
  uint32_t q[4];
  int off;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const int sb = u >> 3, ib = u & 7;
    const uint8_t* blk = row + (size_t)sb * 136;
    const uint2 hdr = *(const uint2*)blk;
    const int ls = (int)((hdr.y >> (8 * (ib >> 1) + 4 * (ib & 1))) & 0xFU) |
                   (int)(((hdr.x >> (16 + 2 * ib)) & 3U) << 4);
    dl = __half2float(__ushort_as_half((unsigned short)(hdr.x & 0xFFFF))) * (float)(ls - 32);
    const uint2* qp = (const uint2*)(blk + 8 + 16 * ib);
    const uint2 a = qp[0], b = qp[1];
    q[0] = a.x; q[1] = a.y; q[2] = b.x; q[3] = b.y;
    off = u * 32;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    return __fmul_rn(dl, iq4_dot32(q, x + off));
  }
};
// IQ3_S codebook (llama.cpp iq3s_grid, MIT): divergent indices are plain
// vector loads on AMD (L1-resident 2 KiB), not serialized like a CUDA
// constant cache.
__constant__ uint32_t c_iq3s_grid[512] = GGUF_IQ3S_GRID_INIT;
__constant__ uint32_t c_iq3xxs_grid[256] = GGUF_IQ3XXS_GRID_INIT;
__constant__ uint64_t c_iq2xxs_grid[256] = GGUF_IQ2XXS_GRID_INIT;
__constant__ uint64_t c_iq2xs_grid[512] = GGUF_IQ2XS_GRID_INIT;
__constant__ uint64_t c_iq2s_grid[1024] = GGUF_IQ2S_GRID_INIT;
__constant__ uint8_t c_iq2xs_signs[128] = GGUF_KSIGNS_IQ2XS_INIT;
template <> struct UnitW<kIq3s> {  // 110 B / 256: d, qs[64], qh[8], signs[32], scales[4]
  float db;
  uint32_t g[8];  // grid words, element order (g[2l] = 8l..8l+3, g[2l+1] = 8l+4..8l+7)
  uint32_t sg;    // sign bits, element order (bit j = element j of the 32)
  int off;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const int sb = u >> 3, ib = u & 7;
    const uint8_t* blk = row + (size_t)sb * 110;  // 2-byte aligned
    const uint16_t* b16 = (const uint16_t*)blk;
    const float d = __half2float(__ushort_as_half(b16[0]));
    const uint32_t sc = blk[106 + (ib >> 1)];
    db = d * (float)(1 + 2 * ((sc >> (4 * (ib & 1))) & 0xF));
    const uint32_t h = blk[66 + ib];
    const uint16_t* qs = b16 + 1 + 4 * ib;
    sg = (uint32_t)b16[37 + 2 * ib] | ((uint32_t)b16[38 + 2 * ib] << 16);
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint32_t q2 = qs[l];
      g[2 * l] = c_iq3s_grid[(q2 & 0xFF) | ((h << (8 - 2 * l)) & 256)];
      g[2 * l + 1] = c_iq3s_grid[(q2 >> 8) | ((h << (7 - 2 * l)) & 256)];
    }
    off = u * 32;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    const float* x0 = x + off;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 xv = *(const float4*)(x0 + 4 * i);
      const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const uint32_t xb = __float_as_uint(xs[b]) ^ (((sg >> (4 * i + b)) & 1U) << 31);
        acc = fmaf((float)((g[i] >> (8 * b)) & 0xFFU), __uint_as_float(xb), acc);
      }
    }
    return __fmul_rn(db, acc);
  }
};

template <> struct UnitW<kIq3xxs> {  // 98 B / 256: d, qs[64], scales_and_signs[32]
  float db;
  uint32_t g[8];  // grid words, element order (g[2l] = 8l..8l+3, g[2l+1] = 8l+4..8l+7)
  uint32_t sg;    // sign bits, element order (bit j = element j of the 32)
  int off;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const int sb = u >> 3, ib = u & 7;
    const uint8_t* blk = row + (size_t)sb * 98;  // 2-byte aligned
    const uint16_t* b16 = (const uint16_t*)blk;
    const float d = __half2float(__ushort_as_half(b16[0]));
    const uint32_t q0 = (uint32_t)b16[1 + 4 * ib] | ((uint32_t)b16[2 + 4 * ib] << 16);
    const uint32_t q1 = (uint32_t)b16[3 + 4 * ib] | ((uint32_t)b16[4 + 4 * ib] << 16);
    const uint32_t aux = (uint32_t)b16[33 + 2 * ib] | ((uint32_t)b16[34 + 2 * ib] << 16);
    db = d * (0.5f + (float)(aux >> 28)) * 0.5f;
    g[0] = c_iq3xxs_grid[q0 & 0xFF];
    g[1] = c_iq3xxs_grid[(q0 >> 8) & 0xFF];
    g[2] = c_iq3xxs_grid[(q0 >> 16) & 0xFF];
    g[3] = c_iq3xxs_grid[q0 >> 24];
    g[4] = c_iq3xxs_grid[q1 & 0xFF];
    g[5] = c_iq3xxs_grid[(q1 >> 8) & 0xFF];
    g[6] = c_iq3xxs_grid[(q1 >> 16) & 0xFF];
    g[7] = c_iq3xxs_grid[q1 >> 24];
    sg = 0;
#pragma unroll
    for (int l = 0; l < 4; l++)
      sg |= (uint32_t)c_iq2xs_signs[(aux >> (7 * l)) & 127] << (8 * l);
    off = u * 32;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    const float* x0 = x + off;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 xv = *(const float4*)(x0 + 4 * i);
      const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const uint32_t xb = __float_as_uint(xs[b]) ^ (((sg >> (4 * i + b)) & 1U) << 31);
        acc = fmaf((float)((g[i] >> (8 * b)) & 0xFFU), __uint_as_float(xb), acc);
      }
    }
    return __fmul_rn(db, acc);
  }
};
template <> struct UnitW<kIq2s> {  // 82 B / 256: d, qs[64], qh[8], scales[8]
  float db0, db1;  // first / second 16 elements of the 32
  uint32_t g[8];
  uint32_t sg;
  int off;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const int sb = u >> 3, ib = u & 7;
    const uint8_t* blk = row + (size_t)sb * 82;  // 2-byte aligned
    const uint16_t* b16 = (const uint16_t*)blk;
    const float d = __half2float(__ushort_as_half(b16[0]));
    const uint8_t qh = blk[66 + ib], sc = blk[74 + ib];
    const uint32_t qs = (uint32_t)b16[1 + 2 * ib] | ((uint32_t)b16[2 + 2 * ib] << 16);
    sg = (uint32_t)b16[17 + 2 * ib] | ((uint32_t)b16[18 + 2 * ib] << 16);
    db0 = d * (0.5f + (float)(sc & 0xF)) * 0.25f;
    db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint64_t gg = c_iq2s_grid[((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300)];
      g[2 * l] = (uint32_t)gg;
      g[2 * l + 1] = (uint32_t)(gg >> 32);
    }
    off = u * 32;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    const float* x0 = x + off;
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 xv = *(const float4*)(x0 + 4 * i);
      const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const uint32_t xb = __float_as_uint(xs[b]) ^ (((sg >> (4 * i + b)) & 1U) << 31);
        const float v = (float)((g[i] >> (8 * b)) & 0xFFU);
        if (i < 4) acc0 = fmaf(v, __uint_as_float(xb), acc0);
        else acc1 = fmaf(v, __uint_as_float(xb), acc1);
      }
    }
    return __fmul_rn(db0, acc0) + __fmul_rn(db1, acc1);
  }
};
template <> struct UnitW<kIq2xxs> {  // 66 B / 256: d, qs[32] (grid indices + scales/signs)
  float db;
  uint32_t g[8];
  uint32_t sg;
  int off;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const int sb = u >> 3, ib = u & 7;
    const uint8_t* blk = row + (size_t)sb * 66;  // 2-byte aligned
    const uint16_t* b16 = (const uint16_t*)blk;
    const float d = __half2float(__ushort_as_half(b16[0]));
    const uint32_t q = (uint32_t)b16[1 + 4 * ib] | ((uint32_t)b16[2 + 4 * ib] << 16);
    const uint32_t aux = (uint32_t)b16[3 + 4 * ib] | ((uint32_t)b16[4 + 4 * ib] << 16);
    db = d * (0.5f + (float)(aux >> 28)) * 0.25f;
    sg = 0;
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint64_t gg = c_iq2xxs_grid[(q >> (8 * l)) & 0xFFU];
      g[2 * l] = (uint32_t)gg;
      g[2 * l + 1] = (uint32_t)(gg >> 32);
      sg |= (uint32_t)c_iq2xs_signs[(aux >> (7 * l)) & 127] << (8 * l);
    }
    off = u * 32;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    const float* x0 = x + off;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 xv = *(const float4*)(x0 + 4 * i);
      const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const uint32_t xb = __float_as_uint(xs[b]) ^ (((sg >> (4 * i + b)) & 1U) << 31);
        acc = fmaf((float)((g[i] >> (8 * b)) & 0xFFU), __uint_as_float(xb), acc);
      }
    }
    return __fmul_rn(db, acc);
  }
};
template <> struct UnitW<kIq2xs> {  // 74 B / 256: d, qs[32] (9-bit grid + 7-bit signs), scales[8]
  float db0, db1;
  uint32_t g[8];
  uint32_t sg;
  int off;
  __device__ __forceinline__ void load(const uint8_t* __restrict__ row, int u) {
    const int sb = u >> 3, ib = u & 7;
    const uint8_t* blk = row + (size_t)sb * 74;  // 2-byte aligned
    const uint16_t* b16 = (const uint16_t*)blk;
    const float d = __half2float(__ushort_as_half(b16[0]));
    const uint8_t sc = blk[66 + ib];
    db0 = d * (0.5f + (float)(sc & 0xF)) * 0.25f;
    db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
    sg = 0;
#pragma unroll
    for (int l = 0; l < 4; l++) {
      const uint16_t q = b16[1 + 4 * ib + l];
      const uint64_t gg = c_iq2xs_grid[q & 511];
      g[2 * l] = (uint32_t)gg;
      g[2 * l + 1] = (uint32_t)(gg >> 32);
      sg |= (uint32_t)c_iq2xs_signs[q >> 9] << (8 * l);
    }
    off = u * 32;
  }
  __device__ __forceinline__ float dot(const float* __restrict__ x) const {
    const float* x0 = x + off;
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float4 xv = *(const float4*)(x0 + 4 * i);
      const float xs[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
      for (int b = 0; b < 4; b++) {
        const uint32_t xb = __float_as_uint(xs[b]) ^ (((sg >> (4 * i + b)) & 1U) << 31);
        const float v = (float)((g[i] >> (8 * b)) & 0xFFU);
        if (i < 4) acc0 = fmaf(v, __uint_as_float(xb), acc0);
        else acc1 = fmaf(v, __uint_as_float(xb), acc1);
      }
    }
    return __fmul_rn(db0, acc0) + __fmul_rn(db1, acc1);
  }
};

// dot(row unit u, x[unit u elements]) for one weight row in raw GGUF layout
template <int T>
__device__ __forceinline__ float unit_dot(const uint8_t* __restrict__ row, int u,
                                          const float* __restrict__ x) {
  UnitW<T> w;
  w.load(row, u);
  return w.dot(x);
}

}  // namespace moegg

// x F32 [P][k]; ids/topw rows id_stride wide; hid F32 [P*kpt][m].
template <int T>
__launch_bounds__(256) __global__
void k_moe_gg_gemv_gu(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                      const float* __restrict__ x, const int* __restrict__ ids,
                      float* __restrict__ hid, int m, int k, int kpt, int id_stride, int P) {
  const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) / warpSize);
  if (gw >= P * kpt * m) return;
  const int lane = threadIdx.x % warpSize, half = lane >> 4, l16 = lane & 15;
  const int r = gw % m, slot = gw / m, tok = slot / kpt, s = slot - tok * kpt;
  const int e = ids[tok * id_stride + s];
  if (e < 0) return;
  const size_t rb = moegg::row_bytes<T>((size_t)k);
  const uint8_t* w = (half ? wu : wg) + ((size_t)e * m + r) * rb;
  const float* xt = x + (size_t)tok * k;
  const int nu = k / moegg::unit_elems<T>();
  float acc = 0.f;
  for (int u = l16; u < nu; u += 16) acc += moegg::unit_dot<T>(w, u, xt);
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) acc += __shfl_down_sync(~0ull, acc, off, 16);
  const float up = __shfl_sync(~0ull, acc, 16);
  if (lane == 0) hid[(size_t)slot * m + r] = up * acc * moegg::sigmoidf_(acc);
}

template <int T, int LPR, int KPT>
__launch_bounds__(256) __global__
void k_moe_gg_gemv_dn(const uint8_t* __restrict__ wd, const float* __restrict__ hid,
                      const int* __restrict__ ids, const float* __restrict__ ws,
                      float* __restrict__ out, int m, int k, int id_stride, int P) {
  constexpr int RPW = 32 / LPR;  // rows per wave (wave32)
  const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) / warpSize);
  const int rpt = (m + RPW - 1) / RPW;  // row groups per token
  if (gw >= P * rpt) return;
  const int lane = threadIdx.x % warpSize, sub = lane / LPR, ll = lane % LPR;
  const int tok = gw / rpt, r = (gw % rpt) * RPW + sub;
  const bool live = r < m;
  const size_t rb = moegg::row_bytes<T>((size_t)k);
  const int nu = k / moegg::unit_elems<T>();
  float acc[KPT];
#pragma unroll
  for (int s = 0; s < KPT; s++) {
    acc[s] = 0.f;
    const int e = ids[tok * id_stride + s];
    if (e < 0) continue;
    const uint8_t* w = wd + ((size_t)e * m + (live ? r : 0)) * rb;
    const float* xs = hid + ((size_t)tok * KPT + s) * k;
    for (int u = ll; u < nu; u += LPR) acc[s] += moegg::unit_dot<T>(w, u, xs);
  }
#pragma unroll
  for (int s = 0; s < KPT; s++)
#pragma unroll
    for (int off = LPR / 2; off > 0; off >>= 1)
      acc[s] += __shfl_down_sync(~0ull, acc[s], off, LPR);
  if (ll == 0 && live) {
    float y = 0.f;
#pragma unroll
    for (int s = 0; s < KPT; s++) y += ws[tok * id_stride + s] * acc[s];
    out[(size_t)tok * m + r] = y;
  }
}

// --- Expert dedup for 2 <= P <= 48 (spec verify, batched verify / drafts):
// tokens of one step share many experts; read each unique expert once for all
// its (token, slot) pairs. meta (ints): [0] unique count U; [1+u] expert;
// [1+NM+u] member count; [1+2NM+MP*u+j] member j = tok*kpt+s (ascending).
// NM = MP*kpt max (MP = kUqMaxP: an expert has at most one slot per token).
// The kernels walk an expert's members in chunks of kUqChunk (registers);
// each member's arithmetic is the plain GEMV's (same unit order and dot), so
// results are bit-identical to k_moe_gg_gemv_gu / _dn for any P and batch
// composition (row-invariant, like the P = 1 decode GEMV).
namespace moegg {
#ifndef QWENOX_ENGINE_KERNELS_H
constexpr int kUqMaxP = 48, kUqNM = kUqMaxP * 10, kUqChunk = 8;
constexpr int kUqInts = 1 + 2 * kUqNM + kUqMaxP * kUqNM;
#endif
}  // namespace moegg
__launch_bounds__(512) __global__
void k_moe_gg_prune(int* __restrict__ ids, float* __restrict__ ws, int P, int kpt,
                    int id_stride, int min_k, int max_k, float drop_ratio,
                    float drop_mass, float sing_ratio, int max_uniq) {
  constexpr int NM = moegg::kUqNM;
  __shared__ int se[NM];
  __shared__ float sw[NM];
  const int n = P * kpt;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int tok = i / kpt, s = i % kpt;
    se[i] = ids[tok * id_stride + s];
    sw[i] = ws[tok * id_stride + s];
  }
  __syncthreads();
  // Step 1: per-token dynamic top-k / weight-ratio / cumulative-mass pruning.
  if (threadIdx.x < (unsigned)P) {
    const int tok = (int)threadIdx.x;
    const int base = tok * kpt;
    const float w0 = sw[base];
    const int lim = (max_k > 0 && max_k < kpt) ? max_k : kpt;
    float cum = 0.f;
    bool stop = false;
    for (int s = 0; s < kpt; s++) {
      const float w = sw[base + s];
      bool keep = true;
      if (s >= lim) keep = false;
      if (keep && s >= min_k) {
        if (drop_ratio > 0.f && w < drop_ratio * w0) keep = false;
        if (drop_mass > 0.f && stop) keep = false;
      }
      if (keep) {
        cum += w;
        if (drop_mass > 0.f && cum >= drop_mass) stop = true;
      } else {
        se[base + s] = -1;
        sw[base + s] = 0.f;
      }
    }
  }
  __syncthreads();
  // Step 2: verify-batch singleton cold-expert pruning (P >= 2).
  if (P >= 2 && sing_ratio > 0.f) {
    __shared__ uint8_t drop[NM];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const int e = se[i];
      const int tok = i / kpt, s = i % kpt;
      uint8_t d = 0;
      if (e >= 0 && s >= min_k) {
        const float w0 = sw[tok * kpt];
        if (sw[i] < sing_ratio * w0) {
          int hits = 0;
          for (int j = 0; j < n; j++)
            if (se[j] == e) hits++;
          if (hits == 1) d = 1;
        }
      }
      drop[i] = d;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      if (drop[i]) {
        se[i] = -1;
        sw[i] = 0.f;
      }
    }
    __syncthreads();
  }
  // Step 2b: Strata batch-level unique expert budget (P >= 2, max_uniq > 0).
  // Ranks unique experts by total router weight across the batch (shared hot
  // experts naturally score higher); keeps top max_uniq experts plus each
  // token's guaranteed min_k slots.
  if (P >= 2 && max_uniq > 0) {
    __shared__ float escore[NM];
    __shared__ uint8_t keep_u[NM];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const int e = se[i];
      float sc = -1.f;
      if (e >= 0) {
        bool first = true;
        for (int j = 0; j < i; j++)
          if (se[j] == e) { first = false; break; }
        if (first) {
          sc = 0.f;
          for (int j = i; j < n; j++)
            if (se[j] == e) sc += sw[j];
        }
      }
      escore[i] = sc;
      keep_u[i] = 0;
    }
    __syncthreads();
    // Each unique leader checks its rank among all leaders (n <= 480, fast).
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const float sc = escore[i];
      if (sc < 0.f) continue;
      int better = 0;
      for (int j = 0; j < n; j++) {
        const float sj = escore[j];
        if (sj > sc || (sj == sc && j < i)) better++;
      }
      if (better < max_uniq) keep_u[i] = 1;
    }
    __syncthreads();
    // Drop non-min_k slots whose expert is outside the top max_uniq set.
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
      const int e = se[i], s = i % kpt;
      if (e >= 0 && s >= min_k) {
        bool kept = false;
        for (int j = 0; j < n; j++)
          if (se[j] == e && keep_u[j]) { kept = true; break; }
        if (!kept) {
          se[i] = -1;
          sw[i] = 0.f;
        }
      }
    }
    __syncthreads();
  }
  // Step 3: renormalize surviving weights per token and write back.
  if (threadIdx.x < (unsigned)P) {
    const int tok = (int)threadIdx.x;
    const int base = tok * kpt;
    float sum = 0.f;
    for (int s = 0; s < kpt; s++) sum += sw[base + s];
    const float inv = sum > 0.f ? (1.f / sum) : 0.f;
    for (int s = 0; s < kpt; s++) {
      ids[tok * id_stride + s] = se[base + s];
      ws[tok * id_stride + s] = sw[base + s] * inv;
    }
  }
}

__launch_bounds__(512) __global__
void k_moe_gg_uniq(const int* __restrict__ ids, int* __restrict__ meta, int P, int kpt,
                   int id_stride) {
  constexpr int NM = moegg::kUqNM;
  __shared__ int e[NM], lead[NM];
  const int n = P * kpt;
  for (int i = threadIdx.x; i < n; i += blockDim.x) e[i] = ids[(i / kpt) * id_stride + i % kpt];
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    if (e[i] < 0) { lead[i] = 0; continue; }
    int l = 1;
    for (int j = 0; j < i; j++)
      if (e[j] == e[i]) { l = 0; break; }
    lead[i] = l;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    if (!lead[i]) continue;
    int u = 0;
    for (int j = 0; j < i; j++) u += lead[j];
    meta[1 + u] = e[i];
    int c = 0;
    for (int j = i; j < n; j++)
      if (e[j] == e[i]) meta[1 + 2 * NM + moegg::kUqMaxP * u + c++] = j;
    meta[1 + NM + u] = c;
  }
  if (threadIdx.x == 0) {
    int U = 0;
    for (int i = 0; i < n; i++) U += lead[i];
    meta[0] = U;
  }
}

// gate/up: one wave per (unique expert u, row r); hid[member][r] as in
// k_moe_gg_gemv_gu (same per-lane unit order -> same values).
template <int T, int CH = moegg::kUqChunk>
__launch_bounds__(256) __global__
void k_moe_gg_gemv_gu_uq(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                         const float* __restrict__ x, const int* __restrict__ meta,
                         float* __restrict__ hid, int m, int k, int kpt) {
  constexpr int NM = moegg::kUqNM, MP = moegg::kUqMaxP;
  const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) / warpSize);
  const int u = gw / m, r = gw - u * m;
  if (u >= meta[0]) return;
  const int e = meta[1 + u], cnt = meta[1 + NM + u];
  const int* mem = meta + 1 + 2 * NM + MP * u;
  const int lane = threadIdx.x % warpSize, half = lane >> 4, l16 = lane & 15;
  const size_t rb = moegg::row_bytes<T>((size_t)k);
  const uint8_t* w = (half ? wu : wg) + ((size_t)e * m + r) * rb;
  const int nu = k / moegg::unit_elems<T>();
  // A singleton does not need the member array, duplicate x pointers or
  // the chunk loop. Keep the same unit order and half-wave reduction.
  if constexpr (T == moegg::kQ4K && CH == 4) {
    if (cnt == 1) {
      const int slot = mem[0];
      const float* xt = x + (size_t)(slot / kpt) * k;
      float a = 0.f;
      for (int uu = l16; uu < nu; uu += 16) a += moegg::unit_dot<T>(w, uu, xt);
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) a += __shfl_down_sync(~0ull, a, off, 16);
      const float up = __shfl_sync(~0ull, a, 16);
      if (lane == 0) hid[(size_t)slot * m + r] = up * a * moegg::sigmoidf_(a);
      return;
    }
  }
  for (int c0 = 0; c0 < cnt; c0 += CH) {  // member chunks (cnt is wave-uniform)
    const int cn = min(CH, cnt - c0);
    int sl[CH];
    const float* xp[CH];
    float acc[CH];
#pragma unroll
    for (int j = 0; j < CH; j++) {
      sl[j] = mem[c0 + (j < cn ? j : 0)];
      xp[j] = x + (size_t)(sl[j] / kpt) * k;
      acc[j] = 0.f;
    }
    for (int uu = l16; uu < nu; uu += 16) {
      moegg::UnitW<T> wv;
      wv.load(w, uu);
#pragma unroll
      for (int j = 0; j < CH; j++)
        if (j < cn) acc[j] += wv.dot(xp[j]);
    }
#pragma unroll
    for (int j = 0; j < CH; j++) {
      if (j >= cn) break;
      float a = acc[j];
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) a += __shfl_down_sync(~0ull, a, off, 16);
      const float up = __shfl_sync(~0ull, a, 16);
      if (lane == 0) hid[(size_t)sl[j] * m + r] = up * a * moegg::sigmoidf_(a);
    }
  }
}

// down: one wave per (unique expert, RPW rows); unweighted pairs[member][r].
template <int T, int LPR, int CH = moegg::kUqChunk>
__launch_bounds__(256) __global__
void k_moe_gg_gemv_dn_uq(const uint8_t* __restrict__ wd, const float* __restrict__ hid,
                         const int* __restrict__ meta, float* __restrict__ pairs, int m,
                         int k) {
  constexpr int NM = moegg::kUqNM, MP = moegg::kUqMaxP, RPW = 32 / LPR;
  const int gw = (int)((blockIdx.x * blockDim.x + threadIdx.x) / warpSize);
  const int rpt = (m + RPW - 1) / RPW;
  const int u = gw / rpt;
  if (u >= meta[0]) return;
  const int lane = threadIdx.x % warpSize, sub = lane / LPR, ll = lane % LPR;
  const int r = (gw - u * rpt) * RPW + sub;
  const bool live = r < m;
  const int e = meta[1 + u], cnt = meta[1 + NM + u];
  const int* mem = meta + 1 + 2 * NM + MP * u;
  const size_t rb = moegg::row_bytes<T>((size_t)k);
  const uint8_t* w = wd + ((size_t)e * m + (live ? r : 0)) * rb;
  const int nu = k / moegg::unit_elems<T>();
  if constexpr (T == moegg::kQ51 && CH == 4) {
    if (cnt == 1) {
      const int slot = mem[0];
      const float* xt = hid + (size_t)slot * k;
      float a = 0.f;
      for (int uu = ll; uu < nu; uu += LPR) a += moegg::unit_dot<T>(w, uu, xt);
#pragma unroll
      for (int off = LPR / 2; off > 0; off >>= 1) a += __shfl_down_sync(~0ull, a, off, LPR);
      if (ll == 0 && live) pairs[(size_t)slot * m + r] = a;
      return;
    }
  }
  for (int c0 = 0; c0 < cnt; c0 += CH) {  // member chunks (cnt is wave-uniform)
    const int cn = min(CH, cnt - c0);
    int sl[CH];
    float acc[CH];
#pragma unroll
    for (int j = 0; j < CH; j++) {
      sl[j] = mem[c0 + (j < cn ? j : 0)];
      acc[j] = 0.f;
    }
    for (int uu = ll; uu < nu; uu += LPR) {
      moegg::UnitW<T> wv;
      wv.load(w, uu);
#pragma unroll
      for (int j = 0; j < CH; j++)
        if (j < cn) acc[j] += wv.dot(hid + (size_t)sl[j] * k);
    }
#pragma unroll
    for (int j = 0; j < CH; j++) {
      if (j >= cn) break;
      float a = acc[j];
#pragma unroll
      for (int off = LPR / 2; off > 0; off >>= 1) a += __shfl_down_sync(~0ull, a, off, LPR);
      if (ll == 0 && live) pairs[(size_t)sl[j] * m + r] = a;
    }
  }
}
// out[tok][r] = sum_s ws[tok][s] * pairs[tok*KPT+s][r] (+ sigmoid(sg[tok]) * ey[tok][r])
// in expert-rank order (same order as k_moe_gg_gemv_dn -> bit-identical).
template <int KPT>
__global__ void k_moe_gg_pairs_sum(const float* __restrict__ pairs, const float* __restrict__ ws,
                                   float* __restrict__ out, int m, int id_stride,
                                   const float* __restrict__ ey, const float* __restrict__ sg) {
  const int tok = blockIdx.y, r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= m) return;
  float y = 0.f;
#pragma unroll
  for (int s = 0; s < KPT; s++) {
    const float w = ws[tok * id_stride + s];
    if (w != 0.f) y += w * pairs[((size_t)tok * KPT + s) * m + r];
  }
  if (ey && sg) y += (1.f / (1.f + expf(-sg[tok]))) * ey[(size_t)tok * m + r];
  out[(size_t)tok * m + r] = y;
}

#ifndef MOE_GG_DN_LPR
#define MOE_GG_DN_LPR 8
#endif
// Small-P GEMV path: x F32 [P][d] -> out F32 [P][d] (overwritten), hid =
// F32 scratch [P*10][mid]. topk must be 10. false = unsupported types.
namespace moegg {
// gate/up and down types with GEMV instances (type checks by the caller)
#ifndef QWENOX_ENGINE_KERNELS_H
inline bool gemv_gu_ok(int t) {
  return t == kQ4K || t == kQ5K || t == kQ80 || t == kIq4xs || t == kIq3s || t == kQ20 ||
         t == kIq2xxs || t == kIq2xs || t == kIq3xxs || t == kIq2s || t == kBf16;
}
inline bool gemv_dn_ok(int t) {
  return t == kQ4K || t == kQ5K || t == kQ6K || t == kQ50 || t == kQ51 || t == kQ80 ||
         t == kIq4nl || t == kQ20 || t == kBf16;
}
#endif
// f(std::integral_constant<int, T>) for the runtime type t (one of the gemv_*_ok sets)
template <class F>
inline void with_gu_type(int t, F&& f) {
  switch (t) {
    case kQ4K: f(std::integral_constant<int, kQ4K>{}); break;
    case kQ5K: f(std::integral_constant<int, kQ5K>{}); break;
    case kQ80: f(std::integral_constant<int, kQ80>{}); break;
    case kIq4xs: f(std::integral_constant<int, kIq4xs>{}); break;
    case kIq2xxs: f(std::integral_constant<int, kIq2xxs>{}); break;
    case kIq2xs: f(std::integral_constant<int, kIq2xs>{}); break;
    case kIq3xxs: f(std::integral_constant<int, kIq3xxs>{}); break;
    case kIq2s: f(std::integral_constant<int, kIq2s>{}); break;
    case kQ20: f(std::integral_constant<int, kQ20>{}); break;
    case kBf16: f(std::integral_constant<int, kBf16>{}); break;
    default: f(std::integral_constant<int, kIq3s>{}); break;
  }
}
template <class F>
inline void with_dn_type(int t, F&& f) {
  switch (t) {
    case kQ4K: f(std::integral_constant<int, kQ4K>{}); break;
    case kQ5K: f(std::integral_constant<int, kQ5K>{}); break;
    case kQ6K: f(std::integral_constant<int, kQ6K>{}); break;
    case kQ50: f(std::integral_constant<int, kQ50>{}); break;
    case kQ51: f(std::integral_constant<int, kQ51>{}); break;
    case kQ80: f(std::integral_constant<int, kQ80>{}); break;
    case kQ20: f(std::integral_constant<int, kQ20>{}); break;
    case kBf16: f(std::integral_constant<int, kBf16>{}); break;
    default: f(std::integral_constant<int, kIq4nl>{}); break;
  }
}
}  // namespace moegg

// --- Dedicated full-warp BF16 MoE gate+up GEMV (P=1 and P=2..48 dedup) ------
// Splitting one wave32 across gate (lanes 0..15) and up (lanes 16..31) caps
// mmap bandwidth at ~144 GB/s. Giving gate and up 4 dedicated full warps each
// (1 block of 256 threads per (expert, row): 128t gate + 128t up, 1024 B/step
// contiguous coalesced loads) reaches ~183 GB/s on gfx1151 host-registered
// mmap. Down keeps UnitW<kBf16> (4 x uint4/lane, already ~190 GB/s).
// Same explicit fmaf + warp/block reduce order in P=1 and P=2..48 -> bit-exact.
namespace moegg {
__device__ __forceinline__ void bf16_unpack8(uint4 pk, float w[8]) {
  w[0] = __uint_as_float(pk.x << 16);
  w[1] = __uint_as_float(pk.x & 0xFFFF0000u);
  w[2] = __uint_as_float(pk.y << 16);
  w[3] = __uint_as_float(pk.y & 0xFFFF0000u);
  w[4] = __uint_as_float(pk.z << 16);
  w[5] = __uint_as_float(pk.z & 0xFFFF0000u);
  w[6] = __uint_as_float(pk.w << 16);
  w[7] = __uint_as_float(pk.w & 0xFFFF0000u);
}
__device__ __forceinline__ float bf16_fma8(const float w[8], const float* __restrict__ xp,
                                           float acc) {
  const float4 xa = *(const float4*)(xp);
  const float4 xb = *(const float4*)(xp + 4);
  acc = fmaf(w[0], xa.x, acc);
  acc = fmaf(w[1], xa.y, acc);
  acc = fmaf(w[2], xa.z, acc);
  acc = fmaf(w[3], xa.w, acc);
  acc = fmaf(w[4], xb.x, acc);
  acc = fmaf(w[5], xb.y, acc);
  acc = fmaf(w[6], xb.z, acc);
  acc = fmaf(w[7], xb.w, acc);
  return acc;
}
}  // namespace moegg

__launch_bounds__(256) __global__
void k_moe_bf16_gemv_gu_brow(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                             const float* __restrict__ x, const int* __restrict__ ids,
                             float* __restrict__ hid, int m, int k, int kpt, int id_stride,
                             int P) {
  const int bid = (int)blockIdx.x;
  const int r = bid % m, slot = bid / m, tok = slot / kpt, s = slot - tok * kpt;
  if (tok >= P) return;
  const int e = ids[tok * id_stride + s];
  if (e < 0) return;
  const int is_up = threadIdx.x >> 7;
  const int tid128 = threadIdx.x & 127;
  const uint16_t* w = (const uint16_t*)(is_up ? wu : wg) + ((size_t)e * m + r) * (size_t)k;
  const float* xt = x + (size_t)tok * k;
  float acc = 0.f;
  for (int c = tid128 * 8; c < k; c += 1024) {
    float wv[8];
    moegg::bf16_unpack8(*(const uint4*)(w + c), wv);
    acc = moegg::bf16_fma8(wv, xt + c, acc);
  }
  __shared__ float red[8];
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(~0ull, acc, off);
  if (lane == 0) red[wid] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    const float g = red[0] + red[1] + red[2] + red[3];
    const float up = red[4] + red[5] + red[6] + red[7];
    hid[(size_t)slot * m + r] = up * g * moegg::sigmoidf_(g);
  }
}

__launch_bounds__(256) __global__
void k_moe_bf16_gemv_gu_brow_uq(const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
                                const float* __restrict__ x, const int* __restrict__ meta,
                                float* __restrict__ hid, int m, int k, int kpt) {
  constexpr int NM = moegg::kUqNM, MP = moegg::kUqMaxP, CH = moegg::kUqChunk;
  const int bid = (int)blockIdx.x;
  const int u = bid / m, r = bid - u * m;
  if (u >= meta[0]) return;
  const int e = meta[1 + u], cnt = meta[1 + NM + u];
  const int* mem = meta + 1 + 2 * NM + MP * u;
  const int is_up = threadIdx.x >> 7;
  const int tid128 = threadIdx.x & 127;
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  const uint16_t* w = (const uint16_t*)(is_up ? wu : wg) + ((size_t)e * m + r) * (size_t)k;
  __shared__ float red[CH][8];
  if (cnt == 1) {
    const int sl0 = mem[0];
    const float* x0 = x + (size_t)(sl0 / kpt) * k;
    float a0 = 0.f;
    for (int c = tid128 * 8; c < k; c += 1024) {
      float wv[8];
      moegg::bf16_unpack8(*(const uint4*)(w + c), wv);
      a0 = moegg::bf16_fma8(wv, x0 + c, a0);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a0 += __shfl_down_sync(~0ull, a0, off);
    if (lane == 0) red[0][wid] = a0;
    __syncthreads();
    if (threadIdx.x == 0) {
      const float g = red[0][0] + red[0][1] + red[0][2] + red[0][3];
      const float up = red[0][4] + red[0][5] + red[0][6] + red[0][7];
      hid[(size_t)sl0 * m + r] = up * g * moegg::sigmoidf_(g);
    }
    return;
  }
  if (cnt == 2) {
    const int sl0 = mem[0], sl1 = mem[1];
    const float* x0 = x + (size_t)(sl0 / kpt) * k;
    const float* x1 = x + (size_t)(sl1 / kpt) * k;
    float a0 = 0.f, a1 = 0.f;
    for (int c = tid128 * 8; c < k; c += 1024) {
      float wv[8];
      moegg::bf16_unpack8(*(const uint4*)(w + c), wv);
      a0 = moegg::bf16_fma8(wv, x0 + c, a0);
      a1 = moegg::bf16_fma8(wv, x1 + c, a1);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      a0 += __shfl_down_sync(~0ull, a0, off);
      a1 += __shfl_down_sync(~0ull, a1, off);
    }
    if (lane == 0) {
      red[0][wid] = a0;
      red[1][wid] = a1;
    }
    __syncthreads();
    if (threadIdx.x < 2) {
      const int j = (int)threadIdx.x;
      const float g = red[j][0] + red[j][1] + red[j][2] + red[j][3];
      const float up = red[j][4] + red[j][5] + red[j][6] + red[j][7];
      hid[(size_t)(j == 0 ? sl0 : sl1) * m + r] = up * g * moegg::sigmoidf_(g);
    }
    return;
  }
  if (cnt <= 4) {
    int sl[4];
    uint32_t xoff[4];
    float acc[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      sl[j] = mem[j < cnt ? j : 0];
      xoff[j] = (uint32_t)(sl[j] / kpt) * (uint32_t)k;
      acc[j] = 0.f;
    }
    for (int c = tid128 * 8; c < k; c += 1024) {
      float wv[8];
      moegg::bf16_unpack8(*(const uint4*)(w + c), wv);
#pragma unroll
      for (int j = 0; j < 4; j++)
        if (j < cnt) acc[j] = moegg::bf16_fma8(wv, x + xoff[j] + c, acc[j]);
    }
    for (int j = 0; j < cnt; j++) {
      float a = acc[j];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(~0ull, a, off);
      if (lane == 0) red[j][wid] = a;
    }
    __syncthreads();
    if ((int)threadIdx.x < cnt) {
      const int j = (int)threadIdx.x;
      const float g = red[j][0] + red[j][1] + red[j][2] + red[j][3];
      const float up = red[j][4] + red[j][5] + red[j][6] + red[j][7];
      hid[(size_t)sl[j] * m + r] = up * g * moegg::sigmoidf_(g);
    }
    return;
  }
  for (int c0 = 0; c0 < cnt; c0 += CH) {
    const int cn = min(CH, cnt - c0);
    int sl[CH];
    uint32_t xoff[CH];
    float acc[CH];
#pragma unroll
    for (int j = 0; j < CH; j++) {
      sl[j] = mem[c0 + (j < cn ? j : 0)];
      xoff[j] = (uint32_t)(sl[j] / kpt) * (uint32_t)k;
      acc[j] = 0.f;
    }
    for (int c = tid128 * 8; c < k; c += 1024) {
      float wv[8];
      moegg::bf16_unpack8(*(const uint4*)(w + c), wv);
#pragma unroll
      for (int j = 0; j < CH; j++)
        if (j < cn) acc[j] = moegg::bf16_fma8(wv, x + xoff[j] + c, acc[j]);
    }
    for (int j = 0; j < cn; j++) {
      float a = acc[j];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(~0ull, a, off);
      if (lane == 0) red[j][wid] = a;
    }
    __syncthreads();
    if ((int)threadIdx.x < cn) {
      const int j = (int)threadIdx.x;
      const float g = red[j][0] + red[j][1] + red[j][2] + red[j][3];
      const float up = red[j][4] + red[j][5] + red[j][6] + red[j][7];
      hid[(size_t)sl[j] * m + r] = up * g * moegg::sigmoidf_(g);
    }
    if (c0 + CH < cnt) __syncthreads();
  }
}

QWENOX_TU_API bool moe_gg_gemv(int tgu, int tdn, const uint8_t* gate, const uint8_t* up,
                        const uint8_t* down, const float* x, const int* ids, const float* ws,
                        float* hid, float* out, int P, int d, int mid, int id_stride,
                        hipStream_t st, int* uq_meta QWENOX_DEF_ARG(nullptr),
                        float* uq_pairs QWENOX_DEF_ARG(nullptr),
                        int topk QWENOX_DEF_ARG(10),
                        const float* ey QWENOX_DEF_ARG(nullptr),
                        const float* sg QWENOX_DEF_ARG(nullptr),
                        hipEvent_t se_wait QWENOX_DEF_ARG(nullptr),
                        bool grouped QWENOX_DEF_ARG(false)) {
  if (d % 256 || mid % 32) return false;
  if (!moegg::gemv_gu_ok(tgu) || !moegg::gemv_dn_ok(tdn)) return false;
  constexpr int LPR = MOE_GG_DN_LPR, RPW = 32 / LPR;
  auto run_kpt = [&](auto kpt_c) {
    constexpr int KPT = decltype(kpt_c)::value;
    if (uq_meta && uq_pairs && P >= 2 && P <= moegg::kUqMaxP) {
      // Q4_K gate/up and Q5_1 down share one weight pass per four
      // members. At P <= 8 even an expert selected by every row needs
      // at most two passes. Unit and reduction order stay per member.
      // expert dedup (meta/pairs scratch: kUqInts ints, P*KPT*d floats)
      if (!grouped)
        k_moe_gg_uniq<<<1, 512, 0, st>>>(ids, uq_meta, P, KPT, id_stride);  // P*KPT <= 480
      if (tgu == moegg::kBf16) {
        const unsigned gb_bf = (unsigned)((size_t)P * KPT * mid);
        k_moe_bf16_gemv_gu_brow_uq<<<gb_bf, 256, 0, st>>>(gate, up, x, uq_meta, hid, mid, d, KPT);
      } else {
        const unsigned gb = (unsigned)(((size_t)P * KPT * mid + 7) / 8);
        moegg::with_gu_type(tgu, [&](auto tc_) {
          constexpr int T = decltype(tc_)::value;
          if constexpr (T == moegg::kQ4K) {
            if (P <= 8) {
              const unsigned small_grid = (unsigned)(((size_t)P * KPT * mid + 1) / 2);
              k_moe_gg_gemv_gu_uq<T, 4><<<small_grid, 64, 0, st>>>(
                  gate, up, x, uq_meta, hid, mid, d, KPT);
              return;
            }
          }
          k_moe_gg_gemv_gu_uq<T><<<gb, 256, 0, st>>>(gate, up, x, uq_meta, hid, mid, d, KPT);
        });
      }
      const unsigned db = (unsigned)(((size_t)P * KPT * ((d + RPW - 1) / RPW) + 7) / 8);
      moegg::with_dn_type(tdn, [&](auto tc_) {
        constexpr int T = decltype(tc_)::value;
        if constexpr (T == moegg::kQ51) {
          if (P <= 8) {
            k_moe_gg_gemv_dn_uq<T, LPR, 4><<<db, 256, 0, st>>>(
                down, hid, uq_meta, uq_pairs, d, mid);
            return;
          }
        }
        k_moe_gg_gemv_dn_uq<T, LPR><<<db, 256, 0, st>>>(down, hid, uq_meta, uq_pairs, d, mid);
      });
      if (se_wait) (void)hipStreamWaitEvent(st, se_wait, 0);
      k_moe_gg_pairs_sum<KPT><<<dim3((d + 255) / 256, P), 256, 0, st>>>(
          uq_pairs, ws, out, d, id_stride, ey, sg);
      return true;
    }
    if (tgu == moegg::kBf16) {
      const unsigned gu_bf = (unsigned)((size_t)P * KPT * mid);
      k_moe_bf16_gemv_gu_brow<<<gu_bf, 256, 0, st>>>(gate, up, x, ids, hid, mid, d, KPT, id_stride, P);
    } else {
      const unsigned gu_blocks = (unsigned)(((size_t)P * KPT * mid + 7) / 8);
      moegg::with_gu_type(tgu, [&](auto tc_) {
        constexpr int T = decltype(tc_)::value;
        k_moe_gg_gemv_gu<T><<<gu_blocks, 256, 0, st>>>(gate, up, x, ids, hid, mid, d, KPT, id_stride, P);
      });
    }
    const unsigned dn_blocks = (unsigned)(((size_t)P * ((d + RPW - 1) / RPW) + 7) / 8);
    moegg::with_dn_type(tdn, [&](auto tc_) {
      constexpr int T = decltype(tc_)::value;
      k_moe_gg_gemv_dn<T, LPR, KPT><<<dn_blocks, 256, 0, st>>>(down, hid, ids, ws, out, d, mid, id_stride, P);
    });
    return true;
  };
  if (topk == 10) return run_kpt(std::integral_constant<int, 10>{});
  if (topk == 8) return run_kpt(std::integral_constant<int, 8>{});
  return false;
}

QWENOX_TU_API void launch_moe_gg_prune(int* ids, float* ws, int P, int kpt, int id_stride,
                                       int min_k, int max_k, float drop_ratio,
                                       float drop_mass, float sing_ratio, int max_uniq,
                                       hipStream_t st) {
  k_moe_gg_prune<<<1, 512, 0, st>>>(ids, ws, P, kpt, id_stride, min_k, max_k, drop_ratio,
                                    drop_mass, sing_ratio, max_uniq);
}

QWENOX_TU_API void launch_moe_gg_route1(const int* topids, const float* topw, int P, int k,
                                        int id_stride, int* tokidx, float* pw, int* pairids,
                                        MoeTile* tiles, int* ntiles, hipStream_t st) {
  k_moe_gg_route1<<<1, 64, 0, st>>>(topids, topw, P, k, id_stride, tokidx, pw, pairids, tiles,
                                    ntiles);
}

QWENOX_TU_API void launch_f32_to_f16_v4(const float* x, __half* y, size_t n4, hipStream_t st) {
  k_f32_to_f16_v4<<<(unsigned)((n4 + 255) / 256), 256, 0, st>>>(x, y, n4);
}

QWENOX_TU_API void launch_f32_to_f16_v4s(const float* x, __half* out, uint64_t xs, int P, int n,
                                         hipStream_t st) {
  const size_t n4 = (size_t)P * ((size_t)n / 4);
  k_f32_to_f16_v4s<<<(unsigned)((n4 + 255) / 256), 256, 0, st>>>(x, out, xs, P, n);
}

QWENOX_TU_API void launch_bf16_to_f16_v8(const uint16_t* src, __half* dst, size_t n8,
                                          hipStream_t st) {
  k_bf16_to_f16_v8<<<(unsigned)((n8 + 255) / 256), 256, 0, st>>>(src, dst, n8);
}
