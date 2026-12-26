#pragma once
#define QWENOX_ENGINE_KERNELS_H 1
// engine_kernels.h — Shared engine types, inline device helpers, and cross-TU kernel launch declarations.
// and host launch declarations for split GPU kernel translation units.
//
// When compiled without -DQWENOX_SPLIT_TU=1 (e.g. standalone tools that
// #include "qwenox.cpp"), QWENOX_TU_API expands to `static` and qwenox.cpp
// keeps its original single-TU behavior.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#ifdef QWENOX_SPLIT_TU
#define QWENOX_TU_API
#define QWENOX_DEF_ARG(x)
#else
#define QWENOX_TU_API static
#define QWENOX_DEF_ARG(x) = x
#endif

// ---- Shared POD structs ----------------------------------------------------

struct MoeTile {
  int expert, first, count;
};

struct WView {
  int dtype;
  const uint8_t* data;  // device pointer
  uint64_t rows, cols, scale_stride;
  // hgn v2 rotated dtypes (16 ht, 23 i4r): input / output sign-scale planes
  // (f32 device copies of the f16 .suh / .svh sidecars), else nullptr.
  const float* suh = nullptr;
  const float* svh = nullptr;
};

struct Iu4W {
  const uint8_t* codes;
  const uint8_t* sc;
  int e_rows, up_off;
};

// GDN 分段验证的段表（40_model.inc host 侧组装，25_kernels_gdn.inc kernel 按值接收）
struct GdnVSeg {
  float* convst;   // slot conv state (layer gi)
  float* S;        // slot recurrent state (layer gi)
  float* csnap;    // conv snapshot base for row 0 of the segment (layer gi)
  int r0, P;       // batch rows [r0, r0+P)
};
struct GdnVSegs {
  GdnVSeg s[8];
  int n;
  signed char rowseg[64];  // batch row -> segment
};
// Device int scalars set from kernel arguments, in stream order: replaces
// per-segment hipMemcpyAsync from pageable host ints (on Windows each such
// copy round-trips through the host and leaves the GPU idle).
struct I32Set {
  int* p[16];
  int v[16];
  int n;
};

// ---- Shared inline device helpers ------------------------------------------
#ifdef __HIPCC__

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

__device__ __forceinline__ void gwmma_sync() {
  __asm__ volatile(
      "s_waitcnt lgkmcnt(0)\n\t"
      "s_waitcnt_vscnt null, 0x0\n\t"
      "s_barrier" ::
          : "memory");
}

// rope 表：每个 TU 各自持有一份（非 RDC 下 __device__ 全局互不可见），
// 由 host 侧 rope_tab_ensure_all 经各 TU 的 rope_tab_sync_st 同步写入。
// g_index_budget_d：每个 TU 各自一份（52_main.inc 经 sync_all 同步写入），
// 09_kernels_index.inc 的 kernel 用 qwenox.o 副本，tu_prefill/tu_gemv 用自己的。
__device__ int g_index_budget_d = 512;
__device__ __forceinline__ int qsa_index_tokens() { return g_index_budget_d * 4; }
__device__ __forceinline__ int qsa_index_first() { return qsa_index_tokens() + 3; }
__device__ double g_rope_tab[64];
__device__ float g_rope_mscale;
#endif  // __HIPCC__

// Native KV formats:
//   Q8:    symmetric int8, 32 consecutive dimensions per group, FP16 scale (544 B/row).
//   NVFP4: E2M1 codebook, 16 consecutive dimensions per group, FP16 scale (320 B/row).
struct KvQ8Block {
  __half scale;
  int8_t q[32];
};
static_assert(sizeof(KvQ8Block) == 34, "Q8 KV block layout");
constexpr size_t KV_Q8_ROW_BYTES = 16 * sizeof(KvQ8Block);
struct KvNvfp4Block {
  __half scale;
  uint8_t q[8];  // lo nibble = elem 2j, hi nibble = elem 2j+1
};
static_assert(sizeof(KvNvfp4Block) == 10, "NVFP4 KV block layout");
constexpr size_t KV_NVFP4_ROW_BYTES = 32 * sizeof(KvNvfp4Block);
// KV 分页寻址宏与 helper（原 10_ple_io.inc；22/20 的 kernel 也用）
constexpr int KV_PAGE_SHIFT = 8;
constexpr int KV_PAGE = 1 << KV_PAGE_SHIFT;          // 256 tokens
constexpr int KV_PAGE_BLOCKS = KV_PAGE / 4;          // 64 indexer blocks
constexpr int KV_PAGE_BLOCK_SHIFT = KV_PAGE_SHIFT - 2;

#ifdef __HIPCC__
__device__ __forceinline__ int qsa_source_pos(int slot, int visible,
                                                const int* blocks) {
  const int tokens = qsa_index_tokens();
  if (!blocks || visible < tokens + 4) return slot;
  return slot < tokens ? 4 * blocks[slot / 4] + slot % 4
                       : (visible / 4) * 4 + slot - tokens;
}
__device__ __forceinline__ int kv_row(const int* __restrict__ ptab, int t) {
  return ptab ? (ptab[t >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) | (t & (KV_PAGE - 1))
              : t;
}
__device__ __forceinline__ int ik_blk(const int* __restrict__ ptab, int b) {
  return ptab ? (ptab[b >> KV_PAGE_BLOCK_SHIFT] << KV_PAGE_BLOCK_SHIFT) |
                    (b & (KV_PAGE_BLOCKS - 1))
              : b;
}

// Logical element view of packed Q8 blocks. Pointer arithmetic in the
// attention kernels stays in elements; scale bytes are never treated as KV.
__device__ __forceinline__ float kv_ld1(const float* __restrict__ p) { return *p; }
__device__ __forceinline__ float kv_ld1(const __half* __restrict__ p) {
  return __half2float(*p);
}
__device__ __forceinline__ float kv_ld1(const uint16_t* __restrict__ p) {
  uint32_t u = (uint32_t)*p << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
__device__ __forceinline__ float4 kv_ld4(const float* __restrict__ p) {
  return *(const float4*)p;
}
__device__ __forceinline__ float4 kv_ld4(const __half* __restrict__ p) {
  const uint2 bits = *(const uint2*)p;
  return make_float4(__half2float(__ushort_as_half((uint16_t)bits.x)),
                     __half2float(__ushort_as_half((uint16_t)(bits.x >> 16))),
                     __half2float(__ushort_as_half((uint16_t)bits.y)),
                     __half2float(__ushort_as_half((uint16_t)(bits.y >> 16))));
}
__device__ __forceinline__ float4 kv_ld4(const uint16_t* __restrict__ p) {
  uint2 pk = *(const uint2*)p;  // 4 bf16, little-endian pairs
  uint32_t x0 = pk.x << 16, x1 = pk.x & 0xffff0000u;
  uint32_t x2 = pk.y << 16, x3 = pk.y & 0xffff0000u;
  float4 v;
  memcpy(&v.x, &x0, 4);
  memcpy(&v.y, &x1, 4);
  memcpy(&v.z, &x2, 4);
  memcpy(&v.w, &x3, 4);
  return v;
}
struct KvQ8View {
  const KvQ8Block* blocks;
  size_t offset;
  __device__ __forceinline__ KvQ8View operator+(size_t n) const {
    return {blocks, offset + n};
  }
};
// E2M1 ties-to-even quantization and zero-LUT decode shared by GPU kernels and CPU refs.
// Positive codepoints: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}; even codes {0,2,4,6}.
__device__ __host__ __forceinline__ uint8_t f32_to_e2m1_rn(float x, float scale) {
  if (scale == 0.f) return 0u;
  uint32_t ux;
  memcpy(&ux, &x, 4);
  const float u = fabsf(x) / scale;
  const int c = (u > 0.25f) + (u >= 0.75f) + (u > 1.25f) + (u >= 1.75f) +
                (u > 2.50f) + (u >= 3.50f) + (u > 5.00f);
  return (uint8_t)(c | ((c != 0 && (ux >> 31)) ? 8 : 0));
}
// 2 * |val| = {0,1,2,3,4,6,8,12} packed in 0xC8643210u; caller folds 0.5f into s_half.
__device__ __host__ __forceinline__ float e2m1_decode(uint8_t nib, float s_half) {
  const uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
  float v = (float)mag;
  uint32_t u;
  memcpy(&u, &v, 4);
  u |= (uint32_t)(nib & 8u) << 28;
  memcpy(&v, &u, 4);
  return v * s_half;
}
struct KvNvfp4View {
  const KvNvfp4Block* blocks;
  size_t offset;
  __device__ __forceinline__ KvNvfp4View operator+(size_t n) const {
    return {blocks, offset + n};
  }
};
template <class T>
__device__ __forceinline__ const T* kv_view(const T* p) { return p; }
__device__ __forceinline__ KvQ8View kv_view(const KvQ8Block* p) { return {p, 0}; }
__device__ __forceinline__ KvNvfp4View kv_view(const KvNvfp4Block* p) { return {p, 0}; }
__device__ __forceinline__ float kv_ld1(KvQ8View p) {
  const KvQ8Block& b = p.blocks[p.offset / 32];
  return (float)b.q[p.offset % 32] * __half2float(b.scale);
}
__device__ __forceinline__ float4 kv_ld4(KvQ8View p) {
  const KvQ8Block& b = p.blocks[p.offset / 32];
  const int i = p.offset % 32;
  const float s = __half2float(b.scale);
  return make_float4((float)b.q[i] * s, (float)b.q[i+1] * s,
                     (float)b.q[i+2] * s, (float)b.q[i+3] * s);
}
__device__ __forceinline__ float kv_ld1(KvNvfp4View p) {
  const KvNvfp4Block& b = p.blocks[p.offset >> 4];
  const int i = (int)(p.offset & 15u);
  const uint8_t byte = b.q[i >> 1];
  const uint8_t nib = (i & 1) ? (byte >> 4) : (byte & 0xFu);
  return e2m1_decode(nib, 0.5f * __half2float(b.scale));
}
__device__ __forceinline__ float4 kv_ld4(KvNvfp4View p) {
  const KvNvfp4Block& b = p.blocks[p.offset >> 4];
  const int i = (int)(p.offset & 15u);  // 4-aligned: byte offset i>>1 is 2B-aligned
  const uint16_t pk = *reinterpret_cast<const uint16_t*>(&b.q[i >> 1]);
  const float sh = 0.5f * __half2float(b.scale);
  return make_float4(e2m1_decode((uint8_t)(pk & 0xFu), sh),
                     e2m1_decode((uint8_t)((pk >> 4) & 0xFu), sh),
                     e2m1_decode((uint8_t)((pk >> 8) & 0xFu), sh),
                     e2m1_decode((uint8_t)((pk >> 12) & 0xFu), sh));
}
#endif  // __HIPCC__
namespace hv2 {

constexpr float kRs128 = 0.0883883476483184405f;  // 1 / sqrt(128)

#ifdef __HIPCC__
// Unnormalized in-wave FWHT of 128 values (lo' = lo + hi, hi' = lo - hi).
// On gfx1151 (wave32), all 5 intra-wave XOR stages use VALU DPP / permlane
// (zero ds_bpermute / LDS pipe contention) and are bit-identical to __shfl_xor.
__device__ __forceinline__ float fwht_xor_peer(float v, int s) {
#if defined(__gfx1151__)
  const int u = (int)__float_as_uint(v);
  int p;
  if (s == 1)
    p = __builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true);
  else if (s == 2)
    p = __builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true);
  else if (s == 4)
    p = __builtin_amdgcn_permlane16(u, u, 0x32107654, (int)0xba98fedc, false, false);
  else if (s == 8)
    p = __builtin_amdgcn_permlane16(u, u, (int)0xfedcba98, 0x76543210, false, false);
  else
    p = __builtin_amdgcn_permlanex16(u, u, 0x76543210, (int)0xfedcba98, false, false);
  return __uint_as_float((uint32_t)p);
#else
  return __shfl_xor(v, s, 32);
#endif
}

__device__ __forceinline__ void fwht128(float& v0, float& v1, float& v2, float& v3,
                                        int lane) {
#pragma unroll
  for (int s = 1; s < 32; s <<= 1) {
    const float p0 = fwht_xor_peer(v0, s), p1 = fwht_xor_peer(v1, s);
    const float p2 = fwht_xor_peer(v2, s), p3 = fwht_xor_peer(v3, s);
    const bool hi = (lane & s) != 0;
    v0 = hi ? p0 - v0 : v0 + p0;
    v1 = hi ? p1 - v1 : v1 + p1;
    v2 = hi ? p2 - v2 : v2 + p2;
    v3 = hi ? p3 - v3 : v3 + p3;
  }
  const float a = v0 + v1, b = v0 - v1, c = v2 + v3, d = v2 - v3;  // stride 32
  v0 = a + c;  // stride 64
  v2 = a - c;
  v1 = b + d;
  v3 = b - d;
}
#endif  // __HIPCC__

}  // namespace hv2

// ---- Shared compile-time metadata for split namespaces ---------------------

namespace moegg {

constexpr int kQ4K = 12, kQ5K = 13, kQ6K = 14, kQ50 = 6, kQ51 = 7, kQ80 = 8;
constexpr int kIq4nl = 20, kIq3s = 21, kIq4xs = 23;
constexpr int kIq2xxs = 16, kIq2xs = 17;
constexpr int kIq3xxs = 18, kIq2s = 22;
constexpr int kQ20 = 42;
constexpr int kBf16 = 30;
constexpr uint32_t kHalfMagic = 0x64646464U;

constexpr int kUqMaxP = 48, kUqNM = kUqMaxP * 10, kUqChunk = 8;
constexpr int kUqInts = 1 + 2 * kUqNM + kUqMaxP * kUqNM;

#ifdef __HIPCC__
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

__device__ __forceinline__ v8f wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#endif  // __HIPCC__

template <int T>
__host__ __device__ constexpr size_t row_bytes(size_t k) {
  return T == kQ4K    ? (k / 256) * 144
       : T == kQ5K    ? (k / 256) * 176
       : T == kQ6K    ? (k / 256) * 210
       : T == kQ50    ? (k / 32) * 22
       : T == kQ51    ? (k / 32) * 24
       : T == kIq4nl  ? (k / 32) * 18
       : T == kIq4xs  ? (k / 256) * 136
       : T == kIq3s   ? (k / 256) * 110
       : T == kIq2xxs ? (k / 256) * 66
       : T == kIq2xs  ? (k / 256) * 74
       : T == kIq3xxs ? (k / 256) * 98
       : T == kIq2s   ? (k / 256) * 82
       : T == kQ20    ? (k / 64) * 18
       : T == kBf16   ? k * 2
                      : (k / 32) * 34;
}

inline bool gemv_gu_ok(int t) {
  return t == kQ4K || t == kQ5K || t == kQ80 || t == kIq4xs || t == kIq3s || t == kQ20 ||
         t == kIq2xxs || t == kIq2xs || t == kIq3xxs || t == kIq2s || t == kBf16;
}
inline bool gemv_dn_ok(int t) {
  return t == kQ4K || t == kQ5K || t == kQ6K || t == kQ50 || t == kQ51 || t == kQ80 ||
         t == kIq4nl || t == kQ20 || t == kBf16;
}

}  // namespace moegg

namespace moelut {

constexpr int kQ4CP = 100, kIQ4NL = 20, kIQ4XS = 23;
constexpr int kI4R = 101;
constexpr int kIQ3S = 21;
constexpr int kIQ3XXS = 18, kIQ2S = 22;
constexpr int kIQ2XXS = 16, kIQ2XS = 17;
constexpr int kQ2_0 = 42;

struct LutW {
  const uint8_t* w;
  const uint8_t* w_up;
  const uint8_t* sc;
  const uint8_t* sc_up;
  const float* cb;
  int sstride;
  int e_rows, up_off;
};

template <int T>
__host__ __device__ constexpr size_t lut_row_bytes(size_t k) {
  return (T == kQ4CP || T == kI4R) ? k / 2
         : T == kIQ4NL             ? (k / 32) * 18
         : T == kIQ3S              ? (k / 256) * 110
         : T == kIQ2XXS            ? (k / 256) * 66
         : T == kIQ2XS             ? (k / 256) * 74
         : T == kIQ3XXS            ? (k / 256) * 98
         : T == kIQ2S              ? (k / 256) * 82
         : T == kQ2_0              ? (k / 64) * 18
                                   : (k / 256) * 136;
}

static inline bool aligned(const void* ptr, uintptr_t a) { return ((uintptr_t)ptr & (a - 1)) == 0; }
static inline bool lut_ok(int type, const LutW& p, bool pair, int k) {
  if (type == kI4R)
    return k % 128 == 0 && p.cb && aligned(p.w, 16) && (!pair || aligned(p.w_up, 16)) &&
           aligned(p.sc, 2) && (!pair || aligned(p.sc_up, 2)) && p.sstride == k / 128 * 2;
  if (k % ((type == kIQ4XS || type == kIQ3S || type == kIQ3XXS || type == kIQ2S ||
            type == kIQ2XXS || type == kIQ2XS) ? 256 : 64))
    return false;
  const uintptr_t a = type == kQ4CP ? 16 : type == kIQ4NL ? 4
                      : (type == kIQ3S || type == kQ2_0 || type == kIQ3XXS || type == kIQ2S ||
                         type == kIQ2XXS || type == kIQ2XS) ? 2
                      : 8;
  if (!aligned(p.w, a) || (pair && !aligned(p.w_up, a))) return false;
  if (type == kQ4CP && (!p.cb || !aligned(p.sc, 16) || (pair && !aligned(p.sc_up, 16)) || p.sstride % 16 ||
                        p.sstride < (k / 256 + (k % 256 != 0)) * 16))
    return false;
  return type == kQ4CP || type == kIQ4NL || type == kIQ4XS || type == kIQ3S || type == kQ2_0 ||
         type == kIQ2XXS || type == kIQ2XS || type == kIQ3XXS || type == kIQ2S;
}

}  // namespace moelut

static inline moelut::LutW lut_q4cp_view(const uint8_t* data, uint64_t rows, uint64_t cols,
                                         uint64_t scale_stride, int e_rows, int up_off) {
  moelut::LutW p{};
  p.cb = reinterpret_cast<const float*>(data);
  p.w = p.w_up = data + 64;
  p.sc = p.sc_up = data + 64 + rows * cols / 2;
  p.sstride = (int)scale_stride;
  p.e_rows = e_rows;
  p.up_off = up_off;
  return p;
}

static inline moelut::LutW lut_i4r_view(const uint8_t* data, uint64_t rows, uint64_t cols,
                                        const float* cb, int e_rows, int up_off) {
  moelut::LutW p{};
  p.cb = cb;
  p.w = p.w_up = data;
  p.sc = p.sc_up = data + rows * cols / 2;
  p.sstride = (int)(cols / 128 * 2);
  p.e_rows = e_rows;
  p.up_off = up_off;
  return p;
}

static inline bool ggx_is_lut(int type) {
  return type == moelut::kIQ4NL || type == moelut::kIQ4XS || type == moelut::kIQ3S ||
         type == moelut::kQ2_0 || type == moelut::kIQ2XXS || type == moelut::kIQ2XS ||
         type == moelut::kIQ3XXS || type == moelut::kIQ2S;
}

namespace ggd {

constexpr int kQ4K = 12, kQ5K = 13, kQ6K = 14, kIQ4NL = 20, kIQ4XS = 23;
constexpr int kDtypeBase = 100;

__host__ __device__ constexpr bool type_ok(int t) {
  return t == kQ4K || t == kQ5K || t == kQ6K || t == kIQ4NL || t == kIQ4XS;
}
template <int T>
__host__ __device__ constexpr int blk_bytes() {
  return T == kQ4K ? 144 : T == kQ5K ? 176 : T == kQ6K ? 210 : T == kIQ4XS ? 136 : 18;
}
template <int T>
__host__ __device__ constexpr int blk_units() {
  return T == kIQ4NL ? 1 : 8;
}
__host__ __device__ inline uint64_t row_bytes(int t, uint64_t cols) {
  return t == kIQ4NL ? cols / 32 * 18
       : (cols / 256) * (t == kQ4K ? 144 : t == kQ5K ? 176 : t == kQ6K ? 210 : 136);
}

}  // namespace ggd

static inline bool ggd_dtype(int dt) { return dt >= 100 && ggd::type_ok(dt - ggd::kDtypeBase); }

// DFlash2 split constants: shared between the kernel section (41_dflash2.inc
// -> tu_dflash2.hip) and the host GpuModel methods; host uses them for split
// counts and buffer sizing. Values mirror 40a_dflash2_state.inc
// (kDf2Window=2048, kDf2Block=8, 4-q-head tiles, kDf2TopK=16).
constexpr int kDf2AttnS = 128;         // keys per split
constexpr int kDf2AttnG = 4;           // query heads per attention tile
constexpr int kDf2AttnQ = 8 * kDf2AttnG;  // kDf2Block * kDf2AttnG = 32
constexpr int kDf2AttnMaxSplit = (2048 + 8 + kDf2AttnS - 1) / kDf2AttnS;
constexpr int kDf2TopkChunks = 32;
constexpr int kDf2TopkPart = 2 * 16 + 2;  // 2 * kDf2TopK + 2


// ---- GDN shared macros & device helpers --------------------------------

#ifndef GDN_NT
#define GDN_NT 1024
#endif
#ifndef GDN_WS_ATTN2
#define GDN_WS_ATTN2 64
#endif
#ifndef GDN_WS_VP
#define GDN_WS_VP (GDN_WS_ATTN2 + 64 * 64)
#endif
#ifndef GDN_WS_KCD
#define GDN_WS_KCD (GDN_WS_VP + 64 * 128)
#endif
#ifndef GDN_SPLIT_WS_FLOATS
#define GDN_SPLIT_WS_FLOATS (GDN_WS_KCD + 64 * 128)
#endif

#ifndef GDN_NT_INTRA
#define GDN_NT_INTRA GDN_NT
#endif
#ifndef GDN_NT_INTER
#define GDN_NT_INTER GDN_NT
#endif
#ifndef GDN_NT_STRIP
#define GDN_NT_STRIP 256
#endif
#ifndef GDN_PIPE2_NCPB
#define GDN_PIPE2_NCPB 64
#endif

#ifdef __HIPCC__
template <bool kOut, bool kWs, typename ST = float>
__device__ __forceinline__ void gdn_rec_body(const int h, const float* qb, const float* kb,
                                             const float* vb, size_t rs, const float* gb,
                                             const float* bb, int gs, ST* S, float* ob,
                                             int P) {
  const int lane = threadIdx.x % warpSize;
  const int i = (threadIdx.x / warpSize) * (warpSize / 4) + (lane >> 2);
  const int jc = lane & 3, j0 = jc * 32, jb = lane & ~3;
  ST* Sh = S + (size_t)h * 128 * 128;
  float state[32];
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    if constexpr (sizeof(ST) == 2) state[j] = bf2f(Sh[(j0 + j) * 128 + i]);
    else state[j] = Sh[(j0 + j) * 128 + i];
  }
  const int gdn_r = gridDim.x >> 4;
  for (int row = 0; row < P; ++row) {
    const float* k = kb + (size_t)row * rs + (h / gdn_r) * 128;
    const float value = vb[(size_t)row * rs + h * 128 + i];
    const float alpha = expf(gb[(size_t)row * gs + h]);
    const float beta = bb[(size_t)row * gs + h];
    float kv = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      state[j] *= alpha;
      kv += state[j] * k[j0 + j];
    }
    const float kv0 = __shfl_sync(~0ull, kv, jb + 0);
    const float kv1 = __shfl_sync(~0ull, kv, jb + 1);
    const float kv2 = __shfl_sync(~0ull, kv, jb + 2);
    const float kv3 = __shfl_sync(~0ull, kv, jb + 3);
    const float delta = (value - (kv0 + kv1 + kv2 + kv3)) * beta;
    if constexpr (kOut) {
      const float* q = qb + (size_t)row * rs + (h / gdn_r) * 128;
      float result = 0.f;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        state[j] += k[j0 + j] * delta;
        result += state[j] * q[j0 + j];
      }
      const float r0 = __shfl_sync(~0ull, result, jb + 0);
      const float r1 = __shfl_sync(~0ull, result, jb + 1);
      const float r2 = __shfl_sync(~0ull, result, jb + 2);
      const float r3 = __shfl_sync(~0ull, result, jb + 3);
      if (jc == 0) ob[(size_t)row * rs + h * 128 + i] = r0 + r1 + r2 + r3;
    } else {
#pragma unroll
      for (int j = 0; j < 32; ++j) state[j] += k[j0 + j] * delta;
    }
  }
  if constexpr (kWs) {
#pragma unroll
    for (int j = 0; j < 32; ++j) {
      if constexpr (sizeof(ST) == 2) Sh[(j0 + j) * 128 + i] = f2bf(state[j]);
      else if constexpr (!kOut) __builtin_nontemporal_store(state[j], Sh + (j0 + j) * 128 + i);
      else Sh[(j0 + j) * 128 + i] = state[j];
    }
  }
}
// qkv-row form of the body (rows of [q 2048 | k 2048 | v 6144], stride).

template <bool kOut, bool kWs, typename ST = float>
__device__ __forceinline__ void gdn_verify_body(const int h, const float* qkv,
                                                const float* g48, const float* b48, ST* S,
                                                float* out, int P, int stride) {
  gdn_rec_body<kOut, kWs, ST>(h, qkv, qkv + 2048, qkv + 4096, (size_t)stride, g48, b48, gridDim.x, S,
                              out + 4096, P);
}

__device__ __forceinline__ void convst_snap_body(
    const int t, const float* __restrict__ qkvb, const float* __restrict__ convst,
    float* __restrict__ snap, int qkv, size_t snaptstride) {
  float* out = snap + (size_t)t * snaptstride;
  for (int c = threadIdx.x; c < qkv; c += blockDim.x) {
    out[c] = t >= 2   ? qkvb[(size_t)(t - 2) * qkv + c]
             : t == 1 ? convst[2 * qkv + c]
                      : convst[qkv + c];
    out[qkv + c] = t >= 1 ? qkvb[(size_t)(t - 1) * qkv + c] : convst[2 * qkv + c];
    out[2 * qkv + c] = qkvb[(size_t)t * qkv + c];
  }
}
#endif  // __HIPCC__
namespace viz {

constexpr int kRing = 2048;  // positions per slot (power of 2)
constexpr int kRecW = 16;    // uint32 words per record

struct VizTap {
  uint32_t* ring = nullptr;    // all slot rings: device mirror, or pinned host (sys)
  bool sys = false;            // ring is host memory: fenced tag protocol
  const int* dpos = nullptr;   // device position of row 0, or null
  const int* rowtab = nullptr; // per row (slot << 24 | position), -1 = skip
  int base = 0;                // added to *dpos (or the position itself)
  int slot = 0;                // ring of rows without a rowtab
  int layer = 0;               // record index inside a position
  int recs = 0;                // records per position
  int skip_rows = 0;           // rows below this are not recorded: a batch
                               // longer than the ring keeps its last kRing rows
                               // (rows r and r + kRing would share a record)
};

#ifdef __HIPCC__
__device__ inline uint32_t* rec_at(const VizTap& t, int row, int* pos) {
  int p, s;
  if (row < t.skip_rows) return nullptr;
  if (t.rowtab) {
    const int v = t.rowtab[row];
    if (v < 0) return nullptr;
    s = v >> 24;
    p = v & 0xffffff;
  } else {
    s = t.slot;
    p = (t.dpos ? *t.dpos : 0) + t.base + row;
  }
  *pos = p;
  if (p < 0) return nullptr;
  return t.ring + (((size_t)s * kRing + (p & (kRing - 1))) * t.recs + t.layer) * kRecW;
}

__device__ inline void store_route(const VizTap& t, int row, const int* ids,
                                   const float* ws, int k, float mass, float ent) {
  int p;
  uint32_t* r = rec_at(t, row, &p);
  if (!r) return;
  volatile uint32_t* v = r;
  if (t.sys) {
    v[0] = 0u;
    __threadfence_system();
  }
  for (int j = 0; j < 5; j++) {
    const int a = 2 * j, b = 2 * j + 1;
    const uint32_t ia = a < k ? (uint32_t)ids[a] & 0xffffu : 0xffffu;
    const uint32_t ib = b < k ? (uint32_t)ids[b] & 0xffffu : 0xffffu;
    v[1 + j] = ia | (ib << 16);
    const float wa = a < k ? fminf(fmaxf(ws[a], 0.f), 1.f) : 0.f;
    const float wb = b < k ? fminf(fmaxf(ws[b], 0.f), 1.f) : 0.f;
    v[6 + j] = (uint32_t)__float2uint_rn(wa * 65535.f) |
               ((uint32_t)__float2uint_rn(wb * 65535.f) << 16);
  }
  v[11] = __float_as_uint(mass);
  v[12] = __float_as_uint(ent);
  if (t.sys) __threadfence_system();
    v[0] = (uint32_t)(p + 1);
}
#endif  // __HIPCC__

}  // namespace viz

using viz::VizTap;

#ifdef __HIPCC__
namespace moeiu4 {

// Wave-level A4 quantization from strided FWHT registers: lane holds elements
// {lane, lane+32, lane+64, lane+96} of a 128-element block. Rounds through f16
// first for bit-exact parity with the unfused f16 -> k_quant_a4 path, then
// transposes nibbles to contiguous {4*lane..4*lane+3} via 4 wave shuffles.
__device__ __forceinline__ void quant_a4_wave_strided(float v[4], int lane,
                                                     uint8_t* __restrict__ q_blk,
                                                     float* __restrict__ s_blk) {
#pragma unroll
  for (int j = 0; j < 4; ++j) v[j] = __half2float(__float2half(v[j]));
  float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  float best_s = 0.f, best_e = INFINITY;
  if (amax > 0.f) {
    const float cand[5] = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f};
#pragma unroll
    for (int c = 0; c < 5; ++c) {
      const float sc = cand[c] * amax / 7.f, inv = 1.f / sc;
      float e = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float qi = fminf(fmaxf(rintf(v[i] * inv), -8.f), 7.f);
        const float d = v[i] - qi * sc;
        e += d * d;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) e += __shfl_xor(e, o, 32);
      if (e < best_e) {
        best_e = e;
        best_s = sc;
      }
    }
  }
  uint32_t pq = 0;
  if (best_s > 0.f) {
    const float inv = 1.f / best_s;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int qi = (int)fminf(fmaxf(rintf(v[i] * inv), -8.f), 7.f);
      pq |= (uint32_t)(qi & 15) << (8 * i);
    }
  }
  const int shift = (lane >> 3) * 8;
  const int b0 = (lane * 4) & 31;
  uint32_t packed = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t w = __shfl(pq, b0 + k, 32);
    packed |= ((w >> shift) & 15u) << (4 * k);
  }
  reinterpret_cast<uint16_t*>(q_blk)[lane] = (uint16_t)packed;
  if (lane == 0) *s_blk = best_s;
}

}  // namespace moeiu4
#endif  // __HIPCC__

// q6g64 interleaved row stride (28_kernels_hgn_v2.inc 的布局，30_host_util.inc 也用它
// 计算 scale_stride）
#ifdef __HIPCC__
__device__ inline float inj_psum(const float* __restrict__ p) {
  float x = p[0];
  x += p[4];
  x += p[8];
  x += p[12];
  return x;
}
#endif  // __HIPCC__
// Partials -> w4 [P][4] for the plain consumers (k_gr_write_b_hc_bf16).
__host__ __device__ constexpr uint64_t q6g64_stride(uint64_t C) {
  return ((13 * C / 16) + 15) & ~15ull;
}
#ifndef QSA_VFY_MAXN
#define QSA_VFY_MAXN 16
#endif
#ifndef QSA_DEC_NSPLIT
#define QSA_DEC_NSPLIT 32
#endif
#ifndef QSA_WMMA_NSPLIT
#define QSA_WMMA_NSPLIT 8
#endif
#ifndef QSA_UCAP
#define QSA_UCAP 2052
#endif
#ifndef QSA_UCAP8
#define QSA_UCAP8 4104
#endif
// QSA 分段验证的段表（40_model.inc host 侧组装，22_kernels_prefill.inc kernel 按值接收）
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
struct IdxVSeg {
  const int* ptab;
  float* ring;
  int base, P, r0, b0, nb;
};
struct IdxVSegs {
  IdxVSeg s[8];
  int n;
};
// QSA KVT 存储类型的运行时选择器（dispatch wrapper 内部分支实例化）
#define QSA_VFY_NSPLIT 16
static inline int mrope_slot_row(int i) {
  if (i % 3 == 1 && i < 33) return 1;
  if (i % 3 == 2 && i < 30) return 2;
  return 0;
}
template <class KVT> constexpr int qsa_kvt_id() {
  return std::is_same<KVT, KvNvfp4Block>::value ? 4
       : std::is_same<KVT, KvQ8Block>::value    ? 3
       : std::is_same<KVT, __half>::value       ? 2
       : std::is_same<KVT, uint16_t>::value     ? 1
                                                : 0;
}
// decode prefetch (QWENOX_DECODE_PF) sweep ranges
struct DpfRange { const uint4* p; unsigned long long n; };
struct DpfSet { DpfRange r[12]; int nr; };

// 多矩阵共享输入单 launch q8g32 GEMV 描述符（如 GDN qkv+z+a+b / QSA q+k+v）
struct Q8Mat4 {
  const int8_t* q[4];
  const __half* s[4];
  float* y[4];
  uint64_t rows[4];
  int n;
};

// q8g32_g4 (dtype 25) 4-row interleaved split-scale multi-matrix descriptor
struct Q8G4Mat4 {
  const uint8_t* w[4];
  float* y[4];
  uint64_t rows[4];
  int n;
};

// ---- Cross-TU host launch declarations (split-TU builds only) --------------
#ifdef QWENOX_SPLIT_TU

constexpr size_t kHtZs = 16ull << 20;  // split-K slots: ks * P * O floats
// ht WMMA dispatch helpers：40_model.inc 直接用于 SE- 上采分片的 split 计算；
// 与 tu_hgn_v2.hip 内 dispatch 同规则。
constexpr int kHtWmmaMaxP = 48;
static inline int ht_wmma_blocks() {
  static const int v = [] {
    const char* e = getenv("QWENOX_HT_WMMA_BLOCKS");
    return e && *e ? std::max(1, atoi(e)) : 80;
  }();
  return v;
}
static inline void ht_wmma_split(int ntx, int nty, int& ks, int& tpb) {
  ks = std::max(1, std::min((ht_wmma_blocks() + nty - 1) / nty, ntx));
  while (ks > 1 && (size_t)ks * kHtWmmaMaxP * nty * 128 > kHtZs) ks = (ks + 1) / 2;
  tpb = (ntx + ks - 1) / ks;
  ks = (ntx + tpb - 1) / tpb;
}
// ht/q6g64/q8g32 split-K scratch buffers: allocated host-side in
// 30_host_util.inc, referenced by the dispatch code moved to tu_hgn_v2.hip.
extern float* g_ht_zs;
extern int* g_ht_cnt;
extern float* g_q6g_part;
extern float* g_q8w_part;


// tu_hgn_v2.hip: host dispatch moved from 30_host_util.inc (verbatim logic,
// stream as parameter instead of the g_str global).
bool ht_gemv_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st_);
bool ht_gemv_multi_st(const WView* ws, float* const* ys, int nm, const float* x, hipStream_t st_);
bool ht_gemv_multi_p_st(const WView* ws, float* const* ys, int nm, const float* x, int P,
                        hipStream_t st_);
bool ht_wmma_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st_);
bool ht_wmma_pair_st(const WView& a, const WView& b, const void* x, bool xbf16,
                     uint64_t xs, float* ya, float* yb, uint64_t ys, int P, hipStream_t st_,
                     uint64_t ys2 = 0);
bool q6g64_gemv_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                   uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st_);
bool q6g64_wmma_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                   uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st_);
bool q8g32_wmma_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                   uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st_);
// GpuModel::vhc_try 的 HC mix 投影（dn: NPT<=3/XP<=4, grid(R/16, 3);
// up: NPT<=3/XP<=16, grid(dd/16, 1)）。q4 = hc_q4 量化权重变体。
void vhc_dn_wmma_st(bool q4, const uint8_t* w, const uint16_t* x, uint64_t xs, float* part,
                    int R, int C, int st, int gps, int P, float* tout, int* cnt,
                    hipStream_t st_);
void vhc_up_wmma_st(bool q4, const uint8_t* w, const float* x, uint64_t xs, int R, int C,
                    int st, int gps, int P, const uint16_t* rhat, int dd, float* xo,
                    uint16_t* xo16, hipStream_t st_);
// 原生 q8g32 (dtype 8) 2-launch verify HC fusion（GGUF Q8_0 HC 权重默认走此路径）。
void vhc_dn_q8_wmma_st(const uint8_t* w, const uint16_t* x, uint64_t xs, float* part,
                       int R, int C, int gps, int P, float* tout, int* cnt,
                       hipStream_t st_);
void vhc_up_q8_wmma_st(const uint8_t* w, const float* x, uint64_t xs, int R, int C,
                       int gps, int P, const uint16_t* rhat, int dd, float* xo,
                       uint16_t* xo16, hipStream_t st_);
// hipOccupancyMaxActiveBlocksPerMultiprocessor for k_vhc_fused<XP_DN, DO_SCAT>.
int vhc_fused_occupancy(int xp_dn, bool do_scat);
int vhc_q8_d2048_occupancy(int P, bool do_scat);
void launch_k_vhc_q8_d2048_fused(bool do_scat, int P,
                                 const float* pfull, const float* pin,
                                 uint16_t* R_res, const float* y_in,
                                 const float* hw, const uint16_t* winj,
                                 float* pout, float eps,
                                 const uint8_t* w_dn, const uint8_t* w_up,
                                 uint16_t* rhat, float* tout, uint64_t* bar,
                                 float* xo, uint16_t* xo16, hipStream_t st_);
// Deadlock-free 2-kernel WMMA q8g64 verify HC fusion (d=2560/2048, P<=8).
void launch_k_vhc_q8g64_d2560_2k(bool do_scat, int P,
                                 const float* pfull, const float* pin,
                                 uint16_t* R_res, const float* y_in,
                                 const float* hw, const uint16_t* winj,
                                 float* pout, float eps,
                                 const uint8_t* w_dn, const uint8_t* w_up,
                                 uint16_t* rhat, float* part, float* tout, int* cnt,
                                 float* xo, uint16_t* xo16, hipStream_t st_);
void launch_k_vhc_q8g64_d2048_2k(bool do_scat, int P,
                                 const float* pfull, const float* pin,
                                 uint16_t* R_res, const float* y_in,
                                 const float* hw, const uint16_t* winj,
                                 float* pout, float eps,
                                 const uint8_t* w_dn, const uint8_t* w_up,
                                 uint16_t* rhat, float* part, float* tout, int* cnt,
                                 float* xo, uint16_t* xo16, hipStream_t st_,
                                 bool mp_on = true);
void launch_k_hcf_wn_q8g64(bool norm, const uint8_t* wq, const float* rh_old,
                           float* R, const float* y, const float* nw, float* rh_new,
                           float* w4, float eps, hipStream_t st_,
                           const float* se_ey = nullptr, const float* se_sg = nullptr);
void launch_k_hcf_wn_q8g64_d2048(bool norm, const uint8_t* wq, const float* rh_old,
                                 float* R, const float* y, const float* nw, float* rh_new,
                                 float* w4, float eps, hipStream_t st_,
                                 const float* se_ey = nullptr, const float* se_sg = nullptr);
void launch_k_hcf_down_c10k_q8g64(const uint8_t* wq, const float* x, float* part,
                                  float* t, int* cnt, hipStream_t st_);
void launch_k_hcf_down_c8k_q8g64(const uint8_t* wq, const float* x, float* part,
                                 float* t, int* cnt, hipStream_t st_);
void launch_k_hcf_upc_160_q8g64(const uint8_t* wq, const float* t, const float* rh,
                                float* xo, hipStream_t st_);
void launch_k_hcf_upc_128_q8g64(const uint8_t* wq, const float* t, const float* rh,
                                float* xo, hipStream_t st_);
// Deadlock-free 2-kernel WMMA q6g64 verify HC fusion (d=2560, C=10240, LR=320, P<=8).
void launch_k_vhc_q6_d2560_2k(bool do_scat, int P,
                              const float* pfull, const float* pin,
                              uint16_t* R_res, const float* y_in,
                              const float* hw, const uint16_t* winj,
                              float* pout, float eps,
                              const uint8_t* w_dn, int st_dn,
                              const uint8_t* w_up, int st_up,
                              uint16_t* rhat, float* part, float* tout, int* cnt,
                              float* xo, uint16_t* xo16, hipStream_t st_);
// Deadlock-free 2-kernel WMMA q8g32 verify HC fusion (d=2560, C=10240, LR=320, P<=8).
void launch_k_vhc_q8_d2560_2k(bool do_scat, int P,
                              const float* pfull, const float* pin,
                              uint16_t* R_res, const float* y_in,
                              const float* hw, const uint16_t* winj,
                              float* pout, float eps,
                              const uint8_t* w_dn, const uint8_t* w_up,
                              uint16_t* rhat, float* part, float* tout, int* cnt,
                              float* xo, uint16_t* xo16, hipStream_t st_);
// tu_moe_gguf.hip
bool moe_gg_up(int type, const uint8_t* gate, const uint8_t* up, const __half* x,
               const int* tokidx, const MoeTile* tiles, const int* ntiles, int max_tiles,
               __half* hid, int m, int k, hipStream_t st_, bool mt = false);
bool moe_gg_down(int type, const uint8_t* dn, const __half* hid, const MoeTile* tiles,
                 const int* ntiles, int max_tiles, float* pairs, int m, int k,
                 hipStream_t st, bool f16 = false, bool mt = false);
bool moe_gg_gemv(int tgu, int tdn, const uint8_t* gate, const uint8_t* up,
                 const uint8_t* down, const float* x, const int* ids, const float* ws,
                 float* hid, float* out, int P, int d, int mid, int id_stride,
                 hipStream_t st, int* uq_meta = nullptr, float* uq_pairs = nullptr,
                 int topk = 10, const float* ey = nullptr, const float* sg = nullptr,
                 hipEvent_t se_wait = nullptr, bool grouped = false);
void launch_moe_gg_prune(int* ids, float* ws, int P, int kpt, int id_stride,
                         int min_k, int max_k, float drop_ratio, float drop_mass,
                         float sing_ratio, int max_uniq, hipStream_t st_);
void launch_moe_gg_route1(const int* topids, const float* topw, int P, int k, int id_stride,
                          int* tokidx, float* pw, int* pairids, MoeTile* tiles, int* ntiles,
                          hipStream_t st_);
void launch_f32_to_f16_v4(const float* x, __half* y, size_t n4, hipStream_t st_);
void launch_f32_to_f16_v4s(const float* x, __half* out, uint64_t xs, int P, int n,
                           hipStream_t st_);
void launch_bf16_to_f16_v8(const uint16_t* src, __half* dst, size_t n8, hipStream_t st_);

// tu_moe_lut.hip
bool moe_lut_up(int type, const moelut::LutW& p, const __half* x, const int* tokidx,
                const MoeTile* tiles, const int* ntiles, int max_tiles, __half* hid, int m,
                int k, hipStream_t st_);
bool moe_lut_up_mt_lut(int type, const moelut::LutW& p, const __half* x,
                       const int* tokidx, const MoeTile* tiles, const int* ntiles,
                       int max_tiles, __half* hid, int m, int k, hipStream_t st_);
bool moe_lut_up_raw(const moelut::LutW& p, const __half* x, const int* tokidx,
                    const MoeTile* tiles, const int* ntiles, int max_tiles, __half* guv,
                    int m, int k, hipStream_t st_);
bool moe_lut_up_mid(const moelut::LutW& p, const __half* x, const int* tokidx,
                    const MoeTile* tiles, const int* ntiles, int max_tiles, __half* hid,
                    const float* svh_gu, const float* suh_dn, int m, int k, hipStream_t st_);
bool moe_lut_up_mid_mt(const moelut::LutW& p, const __half* x, const int* tokidx,
                       const MoeTile* tiles, const int* ntiles, int max_tiles, __half* hid,
                       const float* svh_gu, const float* suh_dn, int m, int k, hipStream_t st_);
bool moe_lut_down_mt(const moelut::LutW& p, const __half* hid, const MoeTile* tiles,
                     const int* ntiles, int max_tiles, float* pairs, int m, int k,
                     hipStream_t st, bool f16);
bool moe_lut_up_mt_q4cp(const moelut::LutW& p, const __half* x, const int* tokidx,
                        const MoeTile* tiles, const int* ntiles, int max_tiles, __half* hid,
                        int m, int k, hipStream_t st_);
bool moe_lut_down_mt_q4cp(const moelut::LutW& p, const __half* hid, const MoeTile* tiles,
                          const int* ntiles, int max_tiles, float* pairs, int m, int k,
                          hipStream_t st, bool f16);
bool moe_lut_down(int type, const moelut::LutW& p, const __half* hid, const MoeTile* tiles,
                  const int* ntiles, int max_tiles, float* pairs, int m, int k, hipStream_t st,
                  bool f16 = false);
bool moe_lut_down_mt_lut(int type, const moelut::LutW& p, const __half* hid,
                         const MoeTile* tiles, const int* ntiles, int max_tiles,
                         float* pairs, int m, int k, hipStream_t st, bool f16 = false);
bool moe_ggx_up(int type, const uint8_t* gate, const uint8_t* up, const __half* x,
                const int* tokidx, const MoeTile* tiles, const int* ntiles, int max_tiles,
                __half* hid, int m, int k, hipStream_t st, bool mt = false);
bool moe_ggx_down(int type, const uint8_t* dn, const __half* hid, const MoeTile* tiles,
                  const int* ntiles, int max_tiles, float* pairs, int m, int k,
                  hipStream_t st, bool mt = false, bool f16 = false);
bool moe_gg_iu4_up(int type, const uint8_t* gate, const uint8_t* up,
                   const uint8_t* x4, const float* xs, const int* tokidx,
                   const MoeTile* tiles, const int* ntiles, int max_tiles,
                   __half* hid, int m, int k, const uint8_t* qtab, float div,
                   hipStream_t st_);
bool moe_gg_iu4_down(int type, const uint8_t* dn, const uint8_t* x4, const float* xs,
                     const MoeTile* tiles, const int* ntiles, int max_tiles,
                     __half* pairs, int m, int k, const uint8_t* qtab, float div,
                     hipStream_t st_);
bool gg_init_qtab(int type, uint8_t* d_tab, float div, hipStream_t st_);
void launch_dense_tiles(MoeTile* tiles, int* ntiles, int P, hipStream_t st_);
void launch_quant_a4(const __half* x, int N, int K, uint8_t* q, float* s, hipStream_t st_);
void launch_moe_iu4(bool is_up, bool fuse_q4, int bn, int grid_x, int grid_y, Iu4W p,
                    const uint8_t* x4, const float* xs, const int* tokidx,
                    const MoeTile* tiles, const int* ntiles, __half* out, int m, int k,
                    const float* svh_gu, const float* suh_dn, uint8_t* out_q4,
                    float* out_s4, hipStream_t st_);

// tu_dense_gguf.hip
bool ggd_gemv_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                 uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st_);
bool ggd_gemv2_st(const WView& a, const WView& b, const float* x, float* ya, float* yb,
                  hipStream_t st_);
bool dense_wmma_gg_on();
bool ggw_config(int dtype, uint64_t rows, uint64_t cols, int& rw, int& gps, int& ns);
bool ggd_wmma_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                 uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st_);
void ggd_deq_bf16(const WView& w, uint16_t* out, hipStream_t st_);
void launch_rows_gather32(const uint8_t* src, uint64_t rb, const int* ids, uint8_t* out,
                          uint64_t n, uint64_t rb4, hipStream_t st_);
void launch_q8g32_gather_iq4nl(const int8_t* src_q, const __half* src_s, uint64_t src_rows,
                               uint64_t cols, const int* ids, uint8_t* out, uint64_t n,
                               hipStream_t st_);
void launch_bf16_chunk_gather_iq4nl(const uint16_t* chunk_bf16, uint64_t row0, uint64_t chunk_rows,
                                    uint64_t cols, const int* ids, uint8_t* out, uint64_t n,
                                    hipStream_t st_);

// tu_vision.hip
void launch_vit_f32_to_fp16(const float* x, uint16_t* y, uint64_t n, hipStream_t st_);
void launch_vit_f32_split_fp16(const float* x, uint16_t* hi, uint16_t* lo, uint64_t n,
                               hipStream_t st_);
void launch_vit_bias_add(float* y, const float* b, int P, int N, hipStream_t st_);
void launch_vit_bias_resadd(float* h, const float* y, const float* b, int P, int N,
                            hipStream_t st_);
void launch_vit_layernorm(const float* x, float* y, const float* w, const float* b, int P,
                          int N, float eps, hipStream_t st_);
void launch_vit_pos_embed(float* h, const uint16_t* table, const int* idx, const float* wts,
                          int P, hipStream_t st_);
void launch_vit_rope_qkv(const float* qkv, const float* cos_t, const float* sin_t,
                         uint16_t* qb, uint16_t* kb, uint16_t* vb, int P, hipStream_t st_);
void launch_vit_flash_wmma_db(const uint16_t* qb, const uint16_t* kb, const uint16_t* vb,
                              float* out, int P, float scale, hipStream_t st_);
void launch_vit_gelu_tanh_split(const float* x, uint16_t* hi, uint16_t* lo, uint64_t n,
                                hipStream_t st_);
void launch_vit_gelu_erf_fp16(const float* x, uint16_t* y, uint64_t n, hipStream_t st_);
void launch_vit_f32_to_bf16(const float* x, uint16_t* y, uint64_t n, hipStream_t st_);
void launch_img_inject_f32(const uint16_t* emb, const int2* map, float* Rb, unsigned count,
                           hipStream_t st_, int D QWENOX_DEF_ARG(2560));
void launch_img_inject_bf16(const uint16_t* emb, const int2* map, uint16_t* Rb,
                            unsigned count, hipStream_t st_, int D QWENOX_DEF_ARG(2560));

// tu_dflash2.hip
void launch_df2_rope_tab_init(double theta, int rotary, float mscale, hipStream_t st_);
void launch_df2_tap_capture(bool bf16, const void* Rb, float* out, int P, int r0, int base,
                            int t, int ring_cap, int H, hipStream_t st_);
void launch_df2_tap_capture_mixed(const float* xb, float* out, int P, int r0, int base,
                                  int t, int ring_cap, int H, hipStream_t st_);
void launch_df2_gather_tap(const float* tap, float* feat, int base, int P, int is_vtap,
                           int H, hipStream_t st_);
void launch_df2_rmsnorm(const float* x, const float* w, float* y, int H, float eps, int P,
                        hipStream_t st_);
void launch_df2_conv(const float* in, const float* dyn, const float* base, float* out, int P,
                     int side, int H, hipStream_t st_);
void launch_df2_conv_add(const float* in, const float* dyn, const float* base, float* x, int P,
                         int H, hipStream_t st_);
void launch_df2_qk_norm_rope(float* q, float* k, const float* qw, const float* kw, int P,
                             int base, float eps, int rs, int NH, int NKV, hipStream_t st_);
void launch_df2_attn(const float* q, const float* kb, const float* vb, int rs,
                     const uint16_t* kctx, const uint16_t* vctx, float* out, int P, int base,
                     int tap_hi, int window, int NH, int NKV, bool causal, hipStream_t st_);
void launch_df2_attn_part(const float* q, const float* kb, const float* vb, int rs,
                          const uint16_t* kctx, const uint16_t* vctx, float* part, int P,
                          int base, int tap_hi, int window, int ns, int NH, int NKV,
                          bool causal, hipStream_t st_);
void launch_df2_attn_combine(const float* part, float* out, int nsplit, int P, int NH,
                             hipStream_t st_);
void launch_df2_silu_mul(const float* gu, float* out, int P, int FF, hipStream_t st_);
void launch_df2_inject_kv(const float* kn, const float* vn, const float* kw, uint16_t* kctx,
                          uint16_t* vctx, int P, int base, float eps, int rs, int NKV,
                          hipStream_t st_);
void launch_df2_embed_bf16(const uint16_t* et, const int* tok, float* out, int P, int H,
                           hipStream_t st_);
void launch_df2_topk_part(const float* lg, int V, float* part, int npos, hipStream_t st_);
void launch_df2_topk_merge(const float* part, float* out, int npos, hipStream_t st_);

















// tu_prefill.hip / tu_gemv.hip 的 rope 表同步（qwenox.o 侧同步是 05_config.inc 里的
// rope_tab_sync_host_st；kernel_fill=true 用本 TU 的 k_rope_tab_init 设备填充）
void rope_tab_sync_st(const double* tab, double theta, int rotary, float mscale,
                      bool kernel_fill, hipStream_t st);
void g_index_budget_sync_st(int budget);
void g_index_budget_sync_gemv_st(int budget);

// tu_gemv.hip 的 rope 表同步（与 tu_prefill.hip 的 rope_tab_sync_st 同语义）
void rope_tab_sync_gemv_st(const double* tab, double theta, int rotary,
                           float mscale, bool kernel_fill, hipStream_t st);

// tu_gemv.hip: P/bool dispatch wrappers（30_host_util.inc 的 gemv 分派转发）
bool q4cp_gemv_mr_st(int P, bool xbf16, const uint8_t* codes,
                               const uint8_t* scales, const float* cb,
                               const void* x, float* y, uint64_t rows,
                               uint64_t cols, uint64_t scale_stride,
                               uint64_t xstride, int blocks, int threads,
                               hipStream_t st);

void q8g32_gemv_brow_r_st(int P, const int8_t* q, const __half* s,
                          const void* x, float* y, uint64_t rows,
                          uint64_t cols, uint64_t xstride, hipStream_t st);
bool q8g32_gemv_brow_st(int P, const int8_t* q, const __half* s,
                        const void* x, float* y, uint64_t rows,
                        uint64_t cols, uint64_t xstride, hipStream_t st);
bool q8g32_gemv_brow_f32_st(int P, const int8_t* q, const __half* s,
                            const void* x, float* y, uint64_t rows,
                            uint64_t cols, uint64_t xstride, hipStream_t st);
bool q8g32_gemv_brow_silu_st(int P, bool use_brow_r, const int8_t* q,
                             const __half* s, const void* x, float* y,
                             uint64_t rows, uint64_t cols, uint64_t xstride,
                             hipStream_t st);
void q8g32_gemv_fused4_st(int P, bool xbf16, int lpr, Q8Mat4 m, const void* x,
                          uint64_t cols, uint64_t xstride, hipStream_t st);
void q8g32_repack_g4_st(const int8_t* q, const __half* s, uint8_t* dst,
                        uint64_t rows, uint64_t cols, hipStream_t st);
bool q8g32_g4_wmma_st(int P, bool xbf16, const uint8_t* w, const void* x,
                      float* y, uint64_t rows, uint64_t cols,
                      uint64_t xstride, hipStream_t st);
bool q8g32_g4_wmma_fused4_st(int P, bool xbf16, Q8G4Mat4 m, const void* x,
                             uint64_t cols, uint64_t xstride, hipStream_t st);
void q8g32_hc_up_combine_st(int P, const int8_t* q, const __half* s,
                            const float* t, const uint16_t* Rhat, float* x,
                            uint16_t* xbf16, uint64_t d, uint64_t gr,
                            hipStream_t st);
void q8g32_hc_up_combine_f32_st(const int8_t* q, const __half* s, const float* t,
                                const float* Rhat, float* x, uint64_t d, uint64_t gr,
                                hipStream_t st);
void launch_k_hcf_wn_bf16(bool norm, const uint16_t* winj, int cols, const float* rh_old,
                          float* R, const float* y, const float* nw, float* rh_new, float* w4,
                          int d, float eps, hipStream_t st_, const float* se_ey = nullptr,
                          const float* se_sg = nullptr);
void q8g32_gemv_multi_st(int P, bool xbf16, int lpr, const int8_t* q,
                         const __half* s, const void* x, float* y,
                         uint64_t rows, uint64_t cols, uint64_t xstride,
                         hipStream_t st);
void q8g32_gemv_small_st(int lpr, bool silu, const int8_t* q, const __half* s,
                         const float* x, float* y, uint64_t rows,
                         uint64_t cols, hipStream_t st);
void bf16_gemv_mr_st(int P, bool xbf16, const uint16_t* w, const void* x, float* y,
                     uint64_t rows, uint64_t cols, uint64_t xstride, int blocks,
                     int threads, hipStream_t st);
bool bf16_gemv_mr_mp_st(int P, bool xbf16, const uint16_t* w, const void* x, float* y,
                        uint64_t rows, uint64_t cols, uint64_t xstride, hipStream_t st);
bool bf16_gemv_brow_mp_st(int P, bool xbf16, const uint16_t* w, const void* x, float* y,
                          uint64_t rows, uint64_t cols, uint64_t xstride, hipStream_t st);
bool bf16_gemv_row_mp_wide_st(int P, bool xbf16, const uint16_t* w, const void* x, float* y,
                              uint64_t rows, uint64_t cols, uint64_t xstride, hipStream_t st);
void q8g64_gemv_mr_st(int P, bool xbf16, const uint8_t* w, const void* x, float* y,
                      uint64_t rows, uint64_t cols, uint64_t xstride, int blocks,
                      int threads, hipStream_t st);
bool bf16_gemv_row_mp_st(int P, bool xbf16, const uint16_t* w, const void* x,
                         float* y, uint64_t rows, uint64_t cols, uint64_t xstride,
                         hipStream_t st);
bool bf16_gemv_brow_st(int P, bool xbf16, const uint16_t* w, const void* x,
                       float* y, uint64_t rows, uint64_t cols, uint64_t xstride,
                       hipStream_t st);
bool bf16_gemv_brow_silu_st(int P, bool xbf16, const uint16_t* w, const void* x,
                            float* y, uint64_t rows, uint64_t cols, uint64_t xstride,
                            hipStream_t st);
void bf16_hc_up_combine_st(int P, const uint16_t* w, const float* t,
                           const uint16_t* Rhat, float* x, uint16_t* xbf16,
                           uint64_t d, uint64_t gr, hipStream_t st);
void bf16_hc_up_combine_f32_st(const uint16_t* w, const float* t, const float* Rhat,
                               float* x, uint64_t d, uint64_t gr, hipStream_t st);
void q8g32_row_b_st(bool hc4, const int8_t* q, const __half* s,
                    const int* d_tokens, uint64_t cols, void* out,
                    uint64_t outstride, int P, hipStream_t st);
void bf16_row_b_st(bool hc4, const uint16_t* w, const int* d_tokens,
                   uint64_t cols, void* out, uint64_t outstride, int P,
                   hipStream_t st);

#ifdef QWENOX_PHASE_PROF
void gdn_ph_write(const unsigned long long* z);
void gdn_ph_read(unsigned long long* h);
#endif






// tu_prefill.hip: QSA KVT 家族 dispatch wrapper
void qsa_flash_st(bool sparse, bool sharedv, bool split, int kvt, const float* q,
                  const void* kc, const void* vc, float* out, int P, int dh, int hkv,
                  int hq, const int* selected, int first, const int* pos, float* pacc,
                  float* pml, int base, const int* ptab, const int* dvb, int grid_x,
                  int grid_y, hipStream_t st);
void qsa_flash_bf16_st(int kvt, const float* q, const void* kc, const void* vc, float* out,
                       int P, int dh, int hkv, int hq, const int* selected, int first,
                       int kbase, const int* dvb, int grid_x, int grid_y,
                       hipStream_t st);
void qsa_wmma_st(bool tv, bool paged, bool dense, int kvt, const float* q,
                 const void* kc, const void* vc, const uint16_t* vct, float* out, int P,
                 int dh, int hkv, int hq, const int* selected, int first, int kbase,
                 const int* ptab, const int* dvb, int dvb_edge, int grid_x,
                 int grid_y, hipStream_t st,
                 const uint16_t* qg_bf16 = nullptr,
                 uint16_t* out_bf16 = nullptr);
void g_index_budget_sync_st(int budget);
void g_index_budget_sync_gemv_st(int budget);
void qsa_wmma_split_st(bool paged, int kvt, const float* q, const void* kc,
                              const void* vc, const uint16_t* vct, float* pacc,
                              float* pml, int P, int dh, int hkv, int hq,
                              const int* selected, int first, int kbase,
                              const int* ptab, const int* dvb, int grid_x,
                              int grid_y, int grid_z, hipStream_t st);
void qsa_wmma_u_st(bool paged, int kvt, const float* q, const void* kc,
                   const uint16_t* vct, float* out, int dh, int hkv, int hq,
                   const uint32_t* ublk, const uint16_t* umask, const int* ucount,
                   int cap, int g0, int kbase, const int* ptab, int dvb_P,
                   const int* dvb, int grid_x, int grid_y, hipStream_t st,
                   const uint16_t* qg_bf16 = nullptr,
                   uint16_t* out_bf16 = nullptr);
void qsa_wmma_u8_st(bool paged, int kvt, const float* q, const void* kc,
                    const uint16_t* vct, float* out, int dh, int hkv, int hq,
                    const uint32_t* ublk, const uint32_t* umask, const int* ucount,
                    int cap, int g0, int kbase, const int* ptab, int dvb_P,
                    const int* dvb, int grid_x, int grid_y, hipStream_t st,
                    const uint16_t* qg_bf16 = nullptr,
                    uint16_t* out_bf16 = nullptr);
void qsa_wmma_zone_st(bool paged, int kvt, const float* q_sparse, const void* kc,
                      const uint16_t* vct, float* out_sparse, uint16_t* q16_ws,
                      float2* ml_ws, int hkv, int hq, const int* sel_sparse,
                      int first_abs, int nsparse, int nb_max, int b_zone,
                      const int* ptab, hipStream_t st,
                      const uint16_t* qg_bf16 = nullptr,
                      uint16_t* out_bf16 = nullptr, bool use_u2 = true,
                      int out_pad = 0);
void launch_k_convst_snap_vseg(int gx, int gy, int gz, int nb, int lds, const float* qkvb, GdnVSegs sg, int qkv, size_t snaptstride, hipStream_t st_);
void launch_k_convst_update_v2(int gx, int gy, int gz, int nb, int lds, float* convst, const float* x, int P, int qkv, hipStream_t st_);
void launch_k_convst_update_v1(int gx, int gy, int gz, int nb, int lds, float* convst, const uint16_t* x, int P, int qkv, hipStream_t st_);
void launch_k_convst_update_vseg(int gx, int gy, int gz, int nb, int lds, const float* x, GdnVSegs sg, int qkv, hipStream_t st_);
void launch_k_gdn_chunk(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* S, float* out, float* ws, int P, int qkvstride, hipStream_t st_);
void launch_k_gdn_conv_b(int gx, int gy, int gz, int nb, int lds, const float* x, const float* cw, const float* convst, float* out, int P, int qkv, hipStream_t st_);
void launch_k_gdn_conv_l2n_b_v3(int gx, int gy, int gz, int nb, int lds, const float* x, const float* cw, const float* convst, float* out, int P, int qkv, int nqk, float qscale, hipStream_t st_);
void launch_k_gdn_conv_l2n_b_v2(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, const float* cw, const float* convst, float* out, int P, int qkv, int nqk, float qscale, hipStream_t st_);
void launch_k_gdn_conv_l2n_b_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, const float* cw, const float* convst, uint16_t* out, int P, int qkv, int nqk, float qscale, hipStream_t st_);
void launch_k_gdn_conv_l2n_vseg(int gx, int gy, int gz, int nb, int lds, const float* x, const float* cw, float* out, GdnVSegs sg, int qkv, int nqk, float qscale, hipStream_t st_);
void launch_k_gdn_fused_v2(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* Sg, float* out, int P, int qkvstride, hipStream_t st_);
void launch_k_gdn_fused_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* qkv, const float* gb, const float* bb, float* Sg, uint16_t* out, int P, int qkvstride, hipStream_t st_);
void launch_k_gdn_fused_gn_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* qkv, const float* gb, const float* bb, float* Sg, const uint16_t* zb, const float* gnw, float eps, int zstride, uint16_t* out_bf16, int P, int qkvstride, int out_stride, hipStream_t st_);
void launch_k_gdn_inter(int gx, int gy, int gz, int nb, int lds, const float* qkv, float* S, float* out, const float* ws, int P, int qkvstride, hipStream_t st_);
void launch_k_gdn_inter_strip(int gx, int gy, int gz, int nb, int lds, const float* qkv, float* S, float* out, const float* ws, int P, int qkvstride, hipStream_t st_);
void launch_k_gdn_intra_v2(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* ws, int P, int qkvstride, hipStream_t st_);
void launch_k_gdn_intra_v1(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* ws, int P, int qkvstride, hipStream_t st_);
void launch_k_gdn_intra_v3(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* ws, int P, int qkvstride, hipStream_t st_);
void launch_k_gdn_intra_p2(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* ws, int P, int qkvstride, hipStream_t st_);
void launch_k_gdn_verify_vseg(int gx, int gy, int gz, int nb, int lds, float* qkv, const float* g48, const float* b48, GdnVSegs sg, int stride, hipStream_t st_);
void launch_k_gdnf_pre(int gx, int gy, int gz, int nb, int lds, float* qkv, const float* cw, float* convst, float qscale, const uint8_t* ac, const uint8_t* as_, const float* acb, uint64_t a_ss, const uint8_t* bc, const uint8_t* bs, const float* bcb, uint64_t b_ss, const float* x, int cols, float* ga, float* gb, const float* A_log, const float* dt_bias, int* cnt, hipStream_t st_);
void launch_k_gdnf_verify_pre_b(int gx, int gy, int gz, int nb, int lds, const float* qkvb, const float* cw, float* convst, float* convb, float* csnap, size_t csnap_rs, float* grow, size_t grow_rs, float qscale, const uint8_t* ac, const uint8_t* as_, const float* acb, uint64_t a_ss, const uint8_t* bc, const uint8_t* bs, const float* bcb, uint64_t b_ss, const float* xb, int cols, float* g48b, float* beta48b, const float* A_log, const float* dt_bias, int P, hipStream_t st_);
void launch_k_gdnf_bf16_pre(int nqkv, int hv, float* qkv, const float* cw, float* convst, float qscale, const uint16_t* aw, const uint16_t* bw, const float* x, int cols, float* ga, float* gb, const float* A_log, const float* dt_bias, hipStream_t st_);
void launch_k_gdnf_q4cp_pre(int nqkv, int hv, float* qkv, const float* cw, float* convst, float qscale, const uint8_t* ac, const uint8_t* as_, const float* acb, uint64_t a_ss, const uint8_t* bc, const uint8_t* bs, const float* bcb, uint64_t b_ss, const float* x, int cols, float* ga, float* gb, const float* A_log, const float* dt_bias, hipStream_t st_);
void launch_k_gdnf_bf16_verify_pre_b(int P, int nqkv, int hv, const float* qkvb, const float* cw, float* convst, float* convb, float* csnap, size_t csnap_rs, float* grow, size_t grow_rs, float qscale, const uint16_t* aw, const uint16_t* bw, const float* xb, int cols, float* g48b, float* beta48b, const float* A_log, const float* dt_bias, hipStream_t st_);
void launch_k_gdnf_q4cp_verify_pre_b(int P, int nqkv, int hv, const float* qkvb, const float* cw, float* convst, float* convb, float* csnap, size_t csnap_rs, float* grow, size_t grow_rs, float qscale, const uint8_t* ac, const uint8_t* as_, const float* acb, uint64_t a_ss, const uint8_t* bc, const uint8_t* bs, const float* bcb, uint64_t b_ss, const float* xb, int cols, float* g48b, float* beta48b, const float* A_log, const float* dt_bias, hipStream_t st_);
void launch_k_gdnf_vseg_pre(int gx, int gy, int gz, int nb, int lds, const float* qkvb, const float* cw, float* convb, GdnVSegs sg, size_t csnap_rs, float* grow, size_t grow_rs, float qscale, const uint8_t* ac, const uint8_t* as_, const float* acb, uint64_t a_ss, const uint8_t* bc, const uint8_t* bs, const float* bcb, uint64_t b_ss, const float* xb, int cols, float* g48b, float* beta48b, const float* A_log, const float* dt_bias, int R, hipStream_t st_);
void launch_k_gdnf_bf16_vseg_pre(int nqkv, int hv, const float* qkvb, const float* cw, float* convb, GdnVSegs sg, size_t csnap_rs, float* grow, size_t grow_rs, float qscale, const uint16_t* aw, const uint16_t* bw, const float* xb, int cols, float* g48b, float* beta48b, const float* A_log, const float* dt_bias, int R, hipStream_t st_);
void launch_k_l2norm_qk_b(int gx, int gy, int gz, int nb, int lds, float* qkv, int dk, float qscale, int qkvstride, int hk, hipStream_t st_);
void launch_k_set_i32(int gx, int gy, int gz, int nb, int lds, I32Set s, hipStream_t st_);
void launch_k_decode_pf(int gx, int gy, int gz, int nb, int lds, DpfSet s, unsigned* sink, hipStream_t st_);
void launch_k_hcf_down(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* x, float* part, float* t, int R, int C, int st, int gps, int* cnt, hipStream_t st_);
void launch_k_hcf_down_c10k(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* x, float* part, float* t, int st, int* cnt, hipStream_t st_);
void launch_k_hcf_down_c10k_nsk(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* x, float* t, int st, hipStream_t st_);
void launch_k_hcf_down_q4(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* x, float* part, float* t, int R, int C, int st4, int gps, int* cnt, hipStream_t st_);
void launch_k_hcf_upc(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* t, const float* rh, float* xo, int d, int C, int st, hipStream_t st_);
void launch_k_hcf_upc_160(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* t, const float* rh, float* xo, int st, hipStream_t st_);
void launch_k_hcf_upc_coal(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* t, const float* rh, float* xo, int st, hipStream_t st_);
void launch_k_hcf_upc_q4(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* t, const float* rh, float* xo, int st4, hipStream_t st_);
void launch_k_hcf_upc_q4_d2048(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, const float* t, const float* rh, float* xo, int st4, hipStream_t st_);
void launch_k_q8g32_to_q4g64(int gx, int gy, int gz, int nb, int lds, const int8_t* src_q, const __half* src_s, uint8_t* dst, int st4, int R, int C, hipStream_t st_);
void launch_k_router_q8_topk_p1(const int8_t* rq, const float* rsc, const float* x, int cols, float* logits, int* ids, float* ws, int* cnt, VizTap vt, const float* gu_suh, void* xr, hipStream_t st_, float* moeacc_zero = nullptr, int experts = 256, int topk = 8, bool xr_f16 = false);
void launch_k_router_topk_group_b(const void* rw, const float* rsc, const float* xb, int cols, int P, float* logits, int* ids, float* ws, int* cnt, VizTap vt, const float* gu_suh, void* xr, int* gexp, int* gn, int* gsl, int* ngrp, hipStream_t st_, int experts = 256, int topk = 8, bool xr_f16 = true, bool is_bf16 = true);
void launch_k_hcf_q8_d2048_fused(const uint8_t* w_dn, const uint8_t* w_up, const float* rhat, float* tout, uint64_t* bar, float* xo, hipStream_t st_);
void launch_k_hcf_wn_v2(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, int C, int st, int gps, int ns, const float* rh_old, float* R, const float* y, const float* nw, float* rh_new, float* w4, int d, float eps, hipStream_t st_);
void launch_k_hcf_wn_v1(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, int C, int st, int gps, int ns, const float* rh_old, float* R, const float* y, const float* nw, float* rh_new, float* w4, int d, float eps, hipStream_t st_);
void launch_k_hcf_wn_moe_v2(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, int C, int st, int gps, int ns, const float* rh_old, float* R, const float* moe_acc, const float* dn_svh, const float* se_ey, const float* se_sg, const float* nw, float* rh_new, float* w4, int d, float eps, hipStream_t st_);
void launch_k_hcf_wn_moe_v1(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, int C, int st, int gps, int ns, const float* rh_old, float* R, const float* moe_acc, const float* dn_svh, const float* se_ey, const float* se_sg, const float* nw, float* rh_new, float* w4, int d, float eps, hipStream_t st_);
void launch_k_ht_deq_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K, hipStream_t st_);
void launch_k_ht_deq_bf16_h(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K, hipStream_t st_);
void launch_k_ht4r_deq_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K, hipStream_t st_);
void launch_k_ht4r_deq_bf16_h(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K, hipStream_t st_);
void launch_k_ht4n_deq_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K, hipStream_t st_);
void launch_k_ht4n_deq_bf16_h(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const float* suh, const float* svh, uint16_t* out, int K, hipStream_t st_);
void launch_k_ht_deq_inrot_f16(int ntiles, const uint8_t* codes, const float* svh, __half* out, int K, int hmode, hipStream_t st_);
void launch_k_f16_chunk_gather_q2(const __half* src_f16, uint64_t r0, uint64_t cr, int K, const int* dv_ids, uint4* dst_words, __half* dst_scales, int n_out, hipStream_t st_);
void launch_k_q8_draft_deq_f16(const int8_t* q, const __half* scales, __half* out, int rows, hipStream_t st_);
void launch_k_draft_q2_rescore_q8(const int8_t* codes, const __half* scales, const float* x, const int* chosen, int n, float* partial, hipStream_t st_);
void launch_k_draft_q2_gemv(const uint4* words, const __half* scales, const __half* xh, const int* dv_ids, int n, int K, int n_rows, float* cand_val, int* cand_blk, hipStream_t st_);
void launch_k_draft_q2_select_top16(const float* cand_val, const int* cand_blk, int n_cand, int n, int* chosen, hipStream_t st_);
void launch_k_draft_q2_rescore_ht(const uint8_t* codes, const __half* xh, const int* chosen, int K, int n, float* partial, int hmode, hipStream_t st_);
void launch_k_draft_q2_rescore_out(const float* partial, const int* chosen, const float* svh, int n, float* out_logits, int* out_ids, int* out_amx, float* out_conf, hipStream_t st_);
void launch_k_ht43_moe_gu_mid_h(const uint8_t* codes, const float* gu_svh, const float* dn_suh, const __half* x_rot, const int* topids, __half* hid, int P, int k, int d, int mid, int id_stride, hipStream_t st_, int mode);
void launch_k_ht4r_moe_dn_h(const uint8_t* codes, const float* svh, const __half* hid, const int* topids, const float* topw, float* acc_out, int P, int k, int d, int mid, int id_stride, hipStream_t st_, int mode);
void launch_k_ht43_moe_gu_mid(const uint8_t* codes, const float* gu_svh, const float* dn_suh, const float* x_rot, const int* topids, float* hid, int P, int k, int d, int mid, int id_stride, hipStream_t st_, int mode);
void launch_k_ht43_moe_gu_mid_g2(int max_groups, const uint8_t* codes, const float* gu_svh, const float* dn_suh, const float* x_rot, const int* gexp, const int* gn, const int* gsl, const int* ngrp, float* hid, int d, int mid, int k, hipStream_t st_, int mode);
void launch_k_ht4r_moe_dn_g2(int max_groups, const uint8_t* codes, const float* svh, const float* hid, const float* topw, const int* gexp, const int* gn, const int* gsl, const int* ngrp, float* pairs, int d, int mid, int k, int id_stride, hipStream_t st_, int mode);
void launch_k_ht43_moe_gu_mid_g2_h(int max_groups, const uint8_t* codes, const float* gu_svh, const float* dn_suh, const __half* x_rot, const int* gexp, const int* gn, const int* gsl, const int* ngrp, __half* hid, int d, int mid, int k, hipStream_t st_, int mode);
void launch_k_ht4r_moe_dn_g2_h(int max_groups, const uint8_t* codes, const float* svh, const __half* hid, const float* topw, const int* gexp, const int* gn, const int* gsl, const int* ngrp, float* pairs, int d, int mid, int k, int id_stride, hipStream_t st_, int mode);
void launch_k_ht4r_reduce_slot_f32(const float* pairs, const float* ey, const float* sg, float* acc_out, int P, int d, int k, hipStream_t st_);
void launch_k_ht4r_moe_gu(const uint8_t* codes, const float* svh, const float* x_rot, const int* topids, float* out, int P, int k, int d, int mid, int id_stride, hipStream_t st_, int mode = 0);
void launch_k_ht4r_mid_rot(const float* guv, const float* dn_suh, const int* topids, float* hid, int P, int k, int mid, int id_stride, hipStream_t st_);
void launch_k_ht4r_moe_dn(const uint8_t* codes, const float* svh, const float* hid, const int* topids, const float* topw, float* acc_out, int P, int k, int d, int mid, int id_stride, hipStream_t st_, int mode = 0);
void launch_k_ht4r_moe_gu_grp(int max_tiles, const uint8_t* codes, const float* svh, const float* x_rot, const int* tokidx, const MoeTile* tiles, const int* ntiles, float* out, int d, int mid, hipStream_t st_, int mode = 0, int max_cnt = 8);
void launch_k_ht4r_mid_rot_grp(int max_tiles, const float* guv, const float* dn_suh, const MoeTile* tiles, const int* ntiles, float* hid, int mid, hipStream_t st_);
void launch_k_ht4r_moe_dn_grp(int max_tiles, const uint8_t* codes, const float* svh, const float* hid, const float* pweight, const MoeTile* tiles, const int* ntiles, float* pairs, int d, int mid, hipStream_t st_, int mode = 0, int max_cnt = 8);
void launch_k_ht4r_reduce_f32(const float* pairs, const int* pairids, const float* ey, const float* sg, float* acc_out, int P, int d, int k, hipStream_t st_);
void launch_k_ht4r_wmma_gu(int bn, int max_tiles, const uint8_t* codes, const float* svh, const __half* x16, const int* tokidx, const MoeTile* tiles, const int* ntiles, __half* guv16, int d, int mid, hipStream_t st_, int mode = 0);
void launch_k_ht4r_wmma_gu_mid(int bn, int max_tiles, const uint8_t* codes, const float* gu_svh, const float* dn_suh, const __half* x16, const int* tokidx, const MoeTile* tiles, const int* ntiles, __half* hid16, int d, int mid, hipStream_t st_, int mode = 0);
void launch_k_ht4r_mid_rot_h(int max_tiles, const __half* guv16, const float* dn_suh, const MoeTile* tiles, const int* ntiles, __half* hid16, int mid, hipStream_t st_);
void launch_k_ht4r_wmma_dn(int bn, int max_tiles, const uint8_t* codes, const float* svh, const __half* hid16, const float* pweight, const MoeTile* tiles, const int* ntiles, __half* pairs16, int d, int mid, hipStream_t st_, int mode = 0);
void launch_k_ht4r_reduce_f16(const __half* pairs16, const int* pairids, const void* ey, bool ey_bf16, const float* sg, void* acc_out, bool out_bf16, const float* w4hc, uint16_t* Rhc, int P, int d, int k, hipStream_t st_);
void launch_k_i4r_mid(int gx, int gy, int gz, int nb, int lds, const float* guv, uint64_t gs, void* out, uint64_t os, const float* svh_gu, const float* suh_dn, int mid, int n_routed, const float* se_guv, float* se_hid, int se_mid, hipStream_t st_);
void launch_k_moe_dn_se(int gx, int gy, int gz, int nb, int lds, int dn_blocks, const uint8_t* dn_codes, const uint8_t* dn_scales, const float* dn_cb, const float* dn_xs, float* dn_out, const int* ids, const float* ws, uint64_t rows_per, uint64_t dn_cols, uint64_t dn_scale_stride, uint64_t x_stride, const uint8_t* se_codes, const float* se_suh, const float* se_svh, const float* se_x, float* se_y, int se_nty, int se_ks, int se_O, int se_K, int se_nrows, int se_tpb, int se_tpc, float* zs, int* cnt, hipStream_t st_);
void launch_k_moe_post(int gx, int gy, int gz, int nb, int lds, const float* acc, const float* svh, const float* ey, const float* sg, float* out, int n, hipStream_t st_);
void launch_k_moe_pre(int gx, int gy, int gz, int nb, int lds, const uint16_t* rw, const float* x, int cols, float* logits, const float* suh, float* xr, int n, int* ids, float* ws, int* cnt, VizTap vt, const uint16_t* seg_w, float* seg_out, bool seg_rowfast, const uint8_t* seg_q4c, const uint8_t* seg_q4s, const float* seg_q4cb, hipStream_t st_);
void launch_k_moe_pre_segu_v2(int gx, int gy, int gz, int nb, int lds, const uint16_t* rw, const float* x, int cols, float* logits, const float* gu_suh, float* xr, int n, int* ids, float* ws, int* rt_cnt, VizTap vt, const uint8_t* seg_data, float* seg_out, int se_nty, int se_nty0, int se_tpb, int se_tpc, const uint8_t* sg_codes, const float* sg_suh, const float* sg_svh, float* sg_y, int sg_nrows, const uint8_t* su_codes, const float* su_suh, const float* su_svh, float* su_y, int su_nrows, float* ht_zs, int* ht_cnt, const int8_t* rw_q8, const float* rw_sc, hipStream_t st_);
void launch_k_moe_pre_segu_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* rw, const float* x, int cols, float* logits, const float* gu_suh, float* xr, int n, int* ids, float* ws, int* rt_cnt, VizTap vt, const uint8_t* seg_data, float* seg_out, int se_nty, int se_nty0, int se_tpb, int se_tpc, const uint8_t* sg_codes, const float* sg_suh, const float* sg_svh, float* sg_y, int sg_nrows, const uint8_t* su_codes, const float* su_suh, const float* su_svh, float* su_y, int su_nrows, float* ht_zs, int* ht_cnt, const int8_t* rw_q8, const float* rw_sc, hipStream_t st_);
void launch_k_q6g64_deq_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, uint16_t* out, int R, int C, int st, hipStream_t st_);
void launch_k_q6g64_deq_bf16_c8(int gx, int gy, int gz, int nb, int lds, const uint8_t* wq, uint16_t* out, int R, int C, int st, hipStream_t st_);
void launch_k_q6g64_to_q4g64(int gx, int gy, int gz, int nb, int lds, const uint8_t* src, int st6, uint8_t* dst, int st4, int R, int C, hipStream_t st_);
void launch_k_q6g64_wred(int gx, int gy, int gz, int nb, int lds, const float* part, float* y, uint64_t ys, int R, int ns, int P, hipStream_t st_);
void launch_k_quant_bf16_to_q8row(int gx, int gy, int gz, int nb, int lds, const uint16_t* src, int8_t* dst, float* rscale, int rows, int cols, hipStream_t st_);
void launch_k_router_q8_gemm_b_v2(int gx, int gy, int gz, int nb, int lds, const int8_t* wq, const float* wsc, const float* xb, float* out, int cols, int P, hipStream_t st_);
void launch_k_router_q8_gemm_b_v1(int gx, int gy, int gz, int nb, int lds, const int8_t* wq, const float* wsc, const float* xb, float* out, int cols, int P, hipStream_t st_);
void launch_k_v2_reduce_rot_v4(int gx, int gy, int gz, int nb, int lds, const __half* pairs, const int* pairids, const float* pw, const float* svh, const float* ey, const float* sg, float* out, int P, int d, hipStream_t st_, int kpt = 10);
void launch_k_v2_reduce_rot_v3(int gx, int gy, int gz, int nb, int lds, const __half* pairs, const int* pairids, const float* pw, const float* svh, const float* ey, const float* sg, uint16_t* out, int P, int d, hipStream_t st_, int kpt = 10);
void launch_k_v2_reduce_rot_v2(int gx, int gy, int gz, int nb, int lds, const __half* pairs, const int* pairids, const float* pw, const float* svh, const uint16_t* ey, const float* sg, float* out, int P, int d, hipStream_t st_, int kpt = 10);
void launch_k_v2_reduce_rot_v1(int gx, int gy, int gz, int nb, int lds, const __half* pairs, const int* pairids, const float* pw, const float* svh, const uint16_t* ey, const float* sg, uint16_t* out, int P, int d, hipStream_t st_, int kpt = 10);
void launch_k_v2_reduce_rot_v5(int gx, int gy, int gz, int nb, int lds, const float* pairs, const int* pairids, const float* pw, const float* svh, const float* ey, const float* sg, float* out, int P, int d, hipStream_t st_, int kpt = 10);
void launch_k_v2_reduce_rot_hc_v1(int gx, int gy, int gz, int nb, int lds, const __half* pairs, const int* pairids, const float* pw, const float* svh, const float* ey, const float* sg, const float* w4, uint16_t* R, int P, int d, hipStream_t st_, int kpt = 10);
void launch_k_v2_reduce_rot_hc_v2(int gx, int gy, int gz, int nb, int lds, const float* pairs, const int* pairids, const float* pw, const float* svh, const float* ey, const float* sg, const float* w4, uint16_t* R, int P, int d, hipStream_t st_, int kpt = 10);
void launch_k_v2_rot_v2(int gx, int gy, int gz, int nb, int lds, const float* x, uint64_t xs, void* y, uint64_t ys, const float* pre, const float* post, int n, int P, hipStream_t st_);
void launch_k_v2_rot_v1(int gx, int gy, int gz, int nb, int lds, const float* x, uint64_t xs, void* y, uint64_t ys, const float* pre, const float* post, int n, int P, hipStream_t st_);
void launch_k_v2_rot_v3(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, uint64_t xs, void* y, uint64_t ys, const float* pre, const float* post, int n, int P, hipStream_t st_);
void launch_k_v2_rot_a4_v2(int gx, int gy, int gz, int nb, int lds, const float* x, uint64_t xs, uint8_t* q, float* s, const float* pre, int n, int P, hipStream_t st_);
void launch_k_v2_rot_a4_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, uint64_t xs, uint8_t* q, float* s, const float* pre, int n, int P, hipStream_t st_);
void launch_k_v2_wsum_rot_sg(int gx, int gy, int gz, int nb, int lds, const float* pairs, const float* ws, const float* svh, const float* ey, const float* sg, float* out, int P, int d, int id_stride, hipStream_t st_, int kpt = 10);
void launch_k_vhc_fused_v2(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R_res, const float* y_in, const float* hw, const uint16_t* winj, float* pout, float eps, const uint8_t* w_dn, int st_dn, const uint8_t* w_up, int st_up, uint16_t* rhat, float* part, float* tout, int* cnt, uint64_t* bar, int P, float* xo, uint16_t* xo16, hipStream_t st_);
void launch_k_vhc_fused_v4(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R_res, const float* y_in, const float* hw, const uint16_t* winj, float* pout, float eps, const uint8_t* w_dn, int st_dn, const uint8_t* w_up, int st_up, uint16_t* rhat, float* part, float* tout, int* cnt, uint64_t* bar, int P, float* xo, uint16_t* xo16, hipStream_t st_);
void launch_k_vhc_fused_v1(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R_res, const float* y_in, const float* hw, const uint16_t* winj, float* pout, float eps, const uint8_t* w_dn, int st_dn, const uint8_t* w_up, int st_up, uint16_t* rhat, float* part, float* tout, int* cnt, uint64_t* bar, int P, float* xo, uint16_t* xo16, hipStream_t st_);
void launch_k_vhc_fused_v3(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R_res, const float* y_in, const float* hw, const uint16_t* winj, float* pout, float eps, const uint8_t* w_dn, int st_dn, const uint8_t* w_up, int st_up, uint16_t* rhat, float* part, float* tout, int* cnt, uint64_t* bar, int P, float* xo, uint16_t* xo16, hipStream_t st_);
void launch_k_axpy_sg(int gx, int gy, int gz, int nb, int lds, float* acc, const float* y, const float* sg, int n, int total, hipStream_t st_);
void launch_k_axpy_sg_out(int gx, int gy, int gz, int nb, int lds, const float* acc, const float* y, const float* sg, float* out, int n, int total, hipStream_t st_);
void launch_k_bf16_rows_to_bt(int gx, int gy, int gz, int nb, int lds, const uint16_t* vc, uint16_t* vct, int r0, int r1, hipStream_t st_);
void launch_k_bf16_to_f32(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, float* out, uint64_t n, hipStream_t st_);
void launch_k_dequant_q4cp_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, uint16_t* out, uint64_t rows, uint64_t cols, uint64_t scale_stride, hipStream_t st_);
void launch_k_dequant_q8g32_bf16(int gx, int gy, int gz, int nb, int lds, const int8_t* q, const __half* s, uint16_t* out, uint64_t rows, uint64_t cols, hipStream_t st_);
void launch_k_dequant_q8g32_g4_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* w, uint16_t* out, uint64_t rows, uint64_t cols, hipStream_t st_);
void launch_k_dequant_q8g64_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* w, uint16_t* out, uint64_t rows, uint64_t cols, hipStream_t st_);
void launch_k_f32_to_bf16(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, uint64_t xs, int P, int n, hipStream_t st_);
void launch_k_f32_to_bf16_v4(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, uint64_t xs, int P, int n, const int* dvb, hipStream_t st_);
void launch_k_f32_to_bf16_v4_bt_v1(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, uint64_t xs, int P, int n, int base, const int* dvb, hipStream_t st_);
void launch_k_f32_to_bf16_v4_bt_v2(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, uint64_t xs, int P, int n, int base, const int* dvb, hipStream_t st_);
void launch_k_f32_to_bf16_v4_bt_pd_v1(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, const int* ptab, int P, int n, const int* dvb, hipStream_t st_);
void launch_k_f32_to_bf16_v4_bt_pd_v2(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, const int* ptab, int P, int n, const int* dvb, hipStream_t st_);
void launch_k_f32_to_bf16_v4_pd(int gx, int gy, int gz, int nb, int lds, const float* x, uint16_t* out, const int* ptab, int P, int n, const int* dvb, hipStream_t st_);
void launch_k_gemm_wmma_v4(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY, hipStream_t st_);
void launch_k_gemm_wmma_v7(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY, hipStream_t st_, int rh_pad = 0);
void launch_k_gemm_wmma_v6(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY, hipStream_t st_);
void launch_k_gemm_wmma_v5(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY, hipStream_t st_);
void launch_k_gemm_wmma_v2(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY, hipStream_t st_);
void launch_k_gemm_wmma_v3(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY, hipStream_t st_);
void launch_k_gemm_wmma_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY, hipStream_t st_);
void launch_k_gemm_wmma_v8(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, const uint16_t* W, float* Y, int P, int K, int N, int gm, const uint16_t* Rh, uint16_t* Yb, const float* Sc, const float* Hw, unsigned ldA, unsigned ldB, unsigned zX, unsigned zW, size_t zY, hipStream_t st_);
void launch_k_gr_combine_b_v2(int gx, int gy, int gz, int nb, int lds, const float* G, const float* Rhat, float* x, int d, int branches, int P, uint16_t* bf16, hipStream_t st_);
void launch_k_gr_combine_b_v1(int gx, int gy, int gz, int nb, int lds, const float* G, const float* Rhat, float* x, int d, int branches, int P, uint16_t* bf16, hipStream_t st_);
void launch_k_gr_combine_b_hc_bf16(int gx, int gy, int gz, int nb, int lds, const float* G, const uint16_t* Rhat, float* x, int d, int branches, int P, uint16_t* xbf16, int cspan, hipStream_t st_);
void launch_k_gr_scatter_norm_b_v2(int gx, int gy, int gz, int nb, int lds, const float* w4, float* R, const float* y, const float* w, float* Rhat, int d, int branches, int P, float eps, uint16_t* bf16, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_b_v1(int gx, int gy, int gz, int nb, int lds, const float* w4, float* R, const float* y, const float* w, float* Rhat, int d, int branches, int P, float eps, uint16_t* bf16, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_b_hc_bf16(int gx, int gy, int gz, int nb, int lds, const float* w4, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, int d, int branches, int P, float eps, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_b_hc_bf16_f4(int gx, int gy, int gz, int nb, int lds, const float* w4, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, int d, int branches, int P, float eps, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_inj_bf16_v2(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_inj_bf16_v1(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_inj_bf16_v4(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_inj_bf16_v3(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_inj_bf16_v8(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_inj_bf16_v7(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const uint16_t* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_inj_bf16_v6(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_inj_bf16_v5(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const uint16_t* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, const float* cdir, float cs, hipStream_t st_);
void launch_k_gr_scatter_norm_inj_bf16_v2_v2(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, hipStream_t st_);
void launch_k_gr_scatter_norm_inj_bf16_v2_v1(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const uint16_t* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, hipStream_t st_, int rh_pad = 0);
void launch_k_gr_scatter_norm_inj_bf16_v2_d2048_v2(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const float* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, hipStream_t st_);
void launch_k_gr_scatter_norm_inj_bf16_v2_d2048_v1(int gx, int gy, int gz, int nb, int lds, const float* pfull, const float* pin, uint16_t* R, const uint16_t* y, const float* w, uint16_t* Rhat, const uint16_t* winj, float* pout, int d, int P, float eps, float* sc, hipStream_t st_);
void launch_k_gr_write_b(int gx, int gy, int gz, int nb, int lds, const float* w4, float* R, const float* y, int d, int branches, int P, hipStream_t st_);
void launch_k_gr_write_b_hc_bf16_v2(int gx, int gy, int gz, int nb, int lds, const float* w4, uint16_t* R, const float* y, int d, int branches, int P, hipStream_t st_);
void launch_k_gr_write_b_hc_bf16_v1(int gx, int gy, int gz, int nb, int lds, const float* w4, uint16_t* R, const uint16_t* y, int d, int branches, int P, hipStream_t st_);
void launch_k_hc_mixcomb(int gx, int gy, int gz, int nb, int lds, const float* part, const float* sc, uint16_t* out, int P, int N, hipStream_t st_);
void launch_k_inj_psum(int gx, int gy, int gz, int nb, int lds, const float* pin, float* w4, int P, hipStream_t st_);
void launch_k_kv_rows_store_pd(int gx, int gy, int gz, int nb, int lds, float* dst, const float* src, const int* ptab, int P, const int* dvb, hipStream_t st_);
void launch_k_q4cp_row_b_hc_bf16(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const int* d_tokens, uint64_t cols, uint64_t scale_stride, uint16_t* out, hipStream_t st_);
void launch_k_q8_prefill_expand(int gx, int gy, int gz, int nb, int lds, const KvQ8Block* kc, const KvQ8Block* vc, uint16_t* kb, uint16_t* vt, int N, const int* ptab, hipStream_t st_);
void launch_k_nvfp4_prefill_expand(int gx, int gy, int gz, int nb, int lds, const KvNvfp4Block* kc, const KvNvfp4Block* vc, uint16_t* kb, uint16_t* vt, int N, const int* ptab, hipStream_t st_);
void launch_k_qsa_flash_combine_v1(int gx, int gy, int gz, int nb, int lds, const float* pml, const float* pacc, float* out, int qpg, int dh, const int* d_pos, const float* gs, int first, int kbase, const int* dvb, hipStream_t st_);
void launch_k_qsa_flash_combine_v2(int gx, int gy, int gz, int nb, int lds, const float* pml, const float* pacc, float* out, int qpg, int dh, const int* d_pos, const float* gs, int first, int kbase, const int* dvb, hipStream_t st_);
void launch_k_qsa_kprep_v1(int gx, int gy, int gz, int nb, int lds, const float* kb, const float* knw, float* kout, uint16_t* kc, float eps, int rope_base, const float2* ropecs, const int* dvb, hipStream_t st_);
void launch_k_qsa_kprep_v2(int gx, int gy, int gz, int nb, int lds, const float* kb, const float* knw, float* kout, uint16_t* kc, float eps, int rope_base, const float2* ropecs, const int* dvb, hipStream_t st_);
void launch_k_qsa_qsplit_v1(int gx, int gy, int gz, int nb, int lds, const float* qg, const float* qnw, float* qs, float* gs, int dh, float eps, int rope_base, const float2* ropecs, hipStream_t st_);
void launch_k_qsa_qsplit_v3(int gx, int gy, int gz, int nb, int lds, const float* qg, const float* qnw, float* qs, float* gs, int dh, float eps, int rope_base, const float2* ropecs, hipStream_t st_);
void launch_k_qsa_qsplit_v2(int gx, int gy, int gz, int nb, int lds, const uint16_t* qg, const float* qnw, float* qs, float* gs, int dh, float eps, int rope_base, const float2* ropecs, hipStream_t st_);
void launch_k_qsa_union_merge(int gx, int gy, int gz, int nb, int lds, const int* sel, int g0, uint32_t* ublk, uint16_t* umask, int* ucount, int cap, int sbase, int dvb_P, const int* dvb, hipStream_t st_);
void launch_k_qsa_union_merge8(int gx, int gy, int gz, int nb, int lds, const int* sel, int g0, uint32_t* ublk, uint32_t* umask, int* ucount, int cap, int sbase, int dvb_P, const int* dvb, hipStream_t st_);
void launch_k_qsa_wmma6(int gx, int gy, int gz, int nb, int lds, const float* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* vct, float* out, int P, int dh, int hkv, int hq, const int* selected, int first, int kbase, hipStream_t st_);
void launch_k_qsa_wmma_vseg_v2(int gx, int gy, int gz, int nb, int lds, const float* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* vct, float* out, int dh, int hkv, int hq, QsaVSegs sg, hipStream_t st_);
void launch_k_qsa_wmma_vseg_v1(int gx, int gy, int gz, int nb, int lds, const float* q, const uint16_t* kc, const uint16_t* vc, const uint16_t* vct, float* out, int dh, int hkv, int hq, QsaVSegs sg, hipStream_t st_);
void launch_k_qsa_wmma_vseg_nvfp4_v1(int gx, int gy, int gz, int nb, int lds, const float* q, const KvNvfp4Block* kc, const KvNvfp4Block* vc, float* out, int dh, int hkv, int hq, QsaVSegs sg, hipStream_t st_);
void launch_k_qsa_wmma_vseg_nvfp4_v2(int gx, int gy, int gz, int nb, int lds, const float* q, const KvNvfp4Block* kc, const KvNvfp4Block* vc, float* out, int dh, int hkv, int hq, QsaVSegs sg, hipStream_t st_);
void launch_k_qsa_wmma_vseg_q8_v1(int gx, int gy, int gz, int nb, int lds, const float* q, const KvQ8Block* kc, const KvQ8Block* vc, float* out, int dh, int hkv, int hq, QsaVSegs sg, hipStream_t st_);
void launch_k_qsa_wmma_vseg_q8_v2(int gx, int gy, int gz, int nb, int lds, const float* q, const KvQ8Block* kc, const KvQ8Block* vc, float* out, int dh, int hkv, int hq, QsaVSegs sg, hipStream_t st_);
void launch_k_rmsnorm_zc_grouped_bf16(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, const float* w, uint16_t* out, int gsize, float eps, int ngroups, float* sc, hipStream_t st_);
void launch_k_rope_cs(int gx, int gy, int gz, int nb, int lds, float2* tab, int base, int P, const int* d_vb, hipStream_t st_);
void launch_k_rope_cs_vseg(int gx, int gy, int gz, int nb, int lds, float2* tab, QsaVSegs sg, int R, hipStream_t st_);
void launch_k_rope_dump(int gx, int gy, int gz, int nb, int lds, float2* out, int* rpos, const int* d_pos, const int* d_rdelta, double theta, hipStream_t st_);
void launch_k_scale_cols_bf16(int gx, int gy, int gz, int nb, int lds, uint16_t* W, const float* hw, int N, int K, hipStream_t st_);
void launch_k_sigmoid_gate_bf16_v4_v4(int gx, int gy, int gz, int nb, int lds, const float* a, const float* qg, uint16_t* out, uint64_t n4, int P, hipStream_t st_, int qdim = 6144);
void launch_k_sigmoid_gate_bf16_v4_v3(int gx, int gy, int gz, int nb, int lds, const float* a, const uint16_t* qg, uint16_t* out, uint64_t n4, int P, hipStream_t st_, int qdim = 6144);
void launch_k_sigmoid_gate_bf16_v4_v2(int gx, int gy, int gz, int nb, int lds, const float* a, const float* qg, uint16_t* out, uint64_t n4, int P, hipStream_t st_, int qdim = 6144);
void launch_k_sigmoid_gate_bf16_v4_v1(int gx, int gy, int gz, int nb, int lds, const float* a, const uint16_t* qg, uint16_t* out, uint64_t n4, int P, hipStream_t st_, int qdim = 6144);
void launch_k_splitk_repack2(int gx, int gy, int gz, int nb, int lds, const uint16_t* X, uint16_t* Xs, int P, int K, hipStream_t st_);
void launch_k_acc_broadcast4(int gx, int gy, int gz, int nb, int lds, const float* x, float* R, int d, hipStream_t st_);
void launch_k_add2(int gx, int gy, int gz, int nb, int lds, float* R, const float* a, const float* b, int n, hipStream_t st_);
void launch_k_bf16_gemv(int gx, int gy, int gz, int nb, int lds, const uint16_t* w, const float* x, float* y, uint64_t rows, uint64_t cols, hipStream_t st_);
void launch_k_bf16_gemv_2m(int gx, int gy, int gz, int nb, int lds, const uint16_t* w0, float* y0, uint64_t rows0, unsigned b0, const uint16_t* w1, float* y1, uint64_t rows1, const float* x, uint64_t cols, hipStream_t st_);
void launch_k_bf16_gemv_row(int gx, int gy, int gz, int nb, int lds, const uint16_t* w, const float* x, float* y, uint64_t cols, hipStream_t st_);
void launch_k_bf16_to_f32_v8(int gx, int gy, int gz, int nb, int lds, const uint16_t* src, float* dst, size_t n8, hipStream_t st_);
void launch_k_bf16_to_f32_vec(int gx, int gy, int gz, int nb, int lds, const uint16_t* src, float* dst, size_t n, hipStream_t st_);
void launch_k_convst_snap(int gx, int gy, int gz, int nb, int lds, const float* qkvb, const float* convst, float* snap, int P, int qkv, size_t snaptstride, hipStream_t st_);
void launch_k_f32_copy_vec4(int gx, int gy, int gz, int nb, int lds, float* dst, const float* src, size_t n, hipStream_t st_);
void f32_gemv_mr_st(int P, unsigned blocks, const float* w, const float* x, float* y, uint64_t rows, uint64_t cols, hipStream_t st_);
void launch_k_f32_to_bf16_vec(int gx, int gy, int gz, int nb, int lds, const float* src, uint16_t* dst, size_t n, hipStream_t st_);
void launch_k_gdn_commit(int gx, int gy, int gz, int nb, int lds, const float* rows, size_t rs, float* S, int n, hipStream_t st_);
void launch_k_gdn_commit_bf16(int gx, int gy, int gz, int nb, int lds, const float* rows, size_t rs, uint16_t* S, int n, hipStream_t st_);
void launch_k_gdn_conv(int gx, int gy, int gz, int nb, int lds, const float* cur, const float* cw, float* convstate, float* out, int qkv, hipStream_t st_);
void launch_k_gdn_gatednorm(int gx, int gy, int gz, int nb, int lds, const float* y, const float* z, const float* w, float* out, int dv, float eps, int ys, int zs, uint16_t* bf16, hipStream_t st_);
void launch_k_gdn_gatednorm_b_v1(int gx, int gy, int gz, int nb, int lds, const float* y, const float* z, const float* w, float* out, float eps, int ys, int zs, uint16_t* bf16, int P, hipStream_t st_);
void launch_k_gdn_gatednorm_b_v3(int gx, int gy, int gz, int nb, int lds, const float* y, const uint16_t* z, const float* w, float* out, float eps, int ys, int zs, uint16_t* bf16, int P, hipStream_t st_);
void launch_k_gdn_gatednorm_b_v2(int gx, int gy, int gz, int nb, int lds, const uint16_t* y, const uint16_t* z, const float* w, float* out, float eps, int ys, int zs, uint16_t* bf16, int P, hipStream_t st_);
void launch_k_gdn_gatednorm_b_v4(int gx, int gy, int gz, int nb, int lds, const float* y, const float* z, const float* w, float* out, float eps, int ys, int zs, uint16_t* bf16, int P, hipStream_t st_);
void launch_k_gdn_gates(int gx, int gy, int gz, int nb, int lds, const float* a, const float* b, const float* A_log, const float* dt_bias, float* g_out, float* beta_out, int hv, int stride, hipStream_t st_, int in_stride = 0);
void launch_k_gdn_norm_128(int gx, int gy, int gz, int nb, int lds, const float* ytmp, const float* z, const float* w_gn, float* out, float eps, hipStream_t st_);
void launch_k_gdn_rowsave(int gx, int gy, int gz, int nb, int lds, const float* convb, const float* g48, const float* b48, float* dst, size_t rs, int P, hipStream_t st_, int hv QWENOX_DEF_ARG(48));
void launch_k_gdn_step(int gx, int gy, int gz, int nb, int lds, const float* q, const float* k, const float* v, const float* g, const float* beta, float* S, float* out, int dk, int dv, int hv, int hk, hipStream_t st_);
void launch_k_gdn_step_gn(int gx, int gy, int gz, int nb, int lds, const float* q, const float* k, const float* v, const float* g, const float* beta, float* S, const float* z, const float* w_gn, float* out, float eps, hipStream_t st_);
void launch_k_gdn_step_gn_128(int gx, int gy, int gz, int nb, int lds, const float* q, const float* k, const float* v, const float* g, const float* beta, float* S, const float* z, const float* w_gn, float* ytmp, float* out, int* cnt, float eps, hipStream_t st_);
void launch_k_gdn_step_gn_128_bf16(int gx, int gy, int gz, int nb, int lds, const float* q, const float* k, const float* v, const float* g, const float* beta, uint16_t* S, const float* z, const float* w_gn, float* ytmp, float* out, int* cnt, float eps, hipStream_t st_);
void launch_k_gdn_step_gn_f2(int gx, int gy, int gz, int nb, int lds, const float* q, const float* k, const float* v, const float* g, const float* beta, float* S, const float* z, const float* w_gn, float* out, float eps, hipStream_t st_);
void launch_k_gdn_step_gn_yt(int gx, int gy, int gz, int nb, int lds, const float* q, const float* k, const float* v, const float* g, const float* beta, float* S, const float* z, float* ytmp, hipStream_t st_);
void launch_k_gdn_verify(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* g48, const float* b48, float* S, float* out, int P, int stride, hipStream_t st_);
void launch_k_gdn_verify_ro(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* g48, const float* b48, float* S, float* out, int P, int stride, hipStream_t st_);
void launch_k_gdn_verify_ro_bf16(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* g48, const float* b48, uint16_t* S, float* out, int P, int stride, hipStream_t st_);
void launch_k_gr_combine_v2(int gx, int gy, int gz, int nb, int lds, const float* G, const float* Rhat, float* x, int d, int branches, hipStream_t st_);
void launch_k_gr_combine_v1(int gx, int gy, int gz, int nb, int lds, const float* G, const float* Rhat, float* x, int d, int branches, hipStream_t st_);
void launch_k_gr_write(int gx, int gy, int gz, int nb, int lds, const float* w4, float* R, const float* y, int d, int branches, hipStream_t st_);
void launch_k_iproj_snap(int gx, int gy, int gz, int nb, int lds, const float* proj, float* snap, int P, hipStream_t st_);
void launch_k_iraw_restore(int gx, int gy, int gz, int nb, int lds, const float* iproj_snap, const float* ckpt_iraw, float* iraw, int qbase, int qpos, int snapstride, hipStream_t st_);
void launch_k_l2norm_qk(int gx, int gy, int gz, int nb, int lds, float* q, float* k, int dk, float qscale, hipStream_t st_);
void launch_k_moe_group(int gx, int gy, int gz, int nb, int lds, const int* ids, int P, int k, int id_stride, int* gexp, int* gn, int* gsl, int* ngrp, hipStream_t st_);
void launch_k_moe_group2(int gx, int gy, int gz, int nb, int lds, const int* ids, int P, int k, int id_stride, int* gexp, int* gn, int* gsl, int* ngrp, hipStream_t st_);
void launch_k_moe_pair_slots(int gx, int gy, int gz, int nb, int lds, const int* ids, int P, int k, int id_stride, int* pa, int* pb, int* ngrp, hipStream_t st_);
void launch_k_moe_sort_slots(int gx, int gy, int gz, int nb, int lds, const int* ids, int P, int k, int id_stride, int* order, hipStream_t st_);
void launch_k_pipe_emit(int gx, int gy, int gz, int nb, int lds, const int* tok, const float* lp, const int* flag, int* ring_tok, float* ring_lp, uint32_t* ring_w, hipStream_t st_);
void launch_k_ple_conv(int gx, int gy, int gz, int nb, int lds, const float* ring, const int* d_ringpos, const float* cw, float* out, int n, hipStream_t st_);
void launch_k_ple_gate(int gx, int gy, int gz, int nb, int lds, const float* kn, const float* qn, const float* v, float* U, int d, int branches, hipStream_t st_);
void launch_k_ple_tail(int gx, int gy, int gz, int nb, int lds, const float* keys, const float* v, float* R, const float* nk, float* ring, const int* d_ringpos, const float* cw, float eps, hipStream_t st_);
void launch_k_q4cp_gemv(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, float* y, uint64_t rows, uint64_t cols, uint64_t scale_stride, hipStream_t st_);
void launch_k_q4cp_gemv_gd_v2(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* xs, float* acc, const int* ids, const float* ws, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, int nslots, int id_stride, uint64_t acc_stride, int kpt, hipStream_t st_);
void launch_k_q4cp_gemv_gd_v3(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* xs, float* acc, const int* ids, const float* ws, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, int nslots, int id_stride, uint64_t acc_stride, int kpt, hipStream_t st_);
void launch_k_q4cp_gemv_gd_topk_5w_gsh(int gsh, int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* xs, float* out, const int* ids, const float* ws, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, hipStream_t st_);
void launch_k_q4cp_gemv_gd_topk_h16_v2(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* xs, float* out, const int* ids, const float* ws, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, int P, int id_stride, uint64_t out_stride, hipStream_t st_, int kpt = 10);
void launch_k_q4cp_gemv_gd_topk_h16_v3(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* xs, float* out, const int* ids, const float* ws, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, int P, int id_stride, uint64_t out_stride, hipStream_t st_, int kpt = 10);
void launch_k_q4cp_gemv_gdx_4l(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* xs, float* pairs, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, const int* gexp, const int* gnum, const int* gsl, const int* ngrp, hipStream_t st_, int kpt = 10);
void launch_k_q4cp_gemv_gdx_h16_v2(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* xs, float* pairs, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, const int* gexp, const int* gnum, const int* gsl, const int* ngrp, hipStream_t st_, int kpt = 10);
void launch_k_q4cp_gemv_gdx_h16_v1(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* xs, float* pairs, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, const int* gexp, const int* gnum, const int* gsl, const int* ngrp, hipStream_t st_, int kpt = 10);
void launch_k_q4cp_gemv_gg_v2(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, float* y, const int* ids, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, int nslots, uint64_t x_stride, int id_stride, int kpt, const int* slot_order, hipStream_t st_);
void launch_k_q4cp_gemv_gg_v1(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, float* y, const int* ids, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, int nslots, uint64_t x_stride, int id_stride, int kpt, const int* slot_order, hipStream_t st_);
void launch_k_q4cp_gemv_gg2_v1(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, float* y, const int* ids, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, int id_stride, int kpt, const int* pa, const int* pb, const int* ngrp, hipStream_t st_);
void launch_k_q4cp_gemv_gg2_v2(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, float* y, const int* ids, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, int id_stride, int kpt, const int* pa, const int* pb, const int* ngrp, hipStream_t st_);
void launch_k_q4cp_gemv_ggx_v2(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, float* y, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, int kpt, const int* gexp, const int* gnum, const int* gsl, const int* ngrp, hipStream_t st_);
void launch_k_q4cp_gemv_ggx_v1(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, float* y, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, int kpt, const int* gexp, const int* gnum, const int* gsl, const int* ngrp, hipStream_t st_);
void launch_k_q4cp_gemv_ggx_16l(int gx, int gy, int gz, int nb, int lds, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, float* y, uint64_t rows_per, uint64_t cols, uint64_t scale_stride, uint64_t x_stride, int kpt, const int* gexp, const int* gnum, const int* gsl, const int* ngrp, hipStream_t st_);
void launch_k_q8g64_gemv(int gx, int gy, int gz, int nb, int lds, const uint8_t* w, const float* x, float* y, uint64_t rows, uint64_t cols, hipStream_t st_);
void launch_k_qsa_prep_p1_v4(int gx, int gy, int gz, int nb, int lds, const float* qg, const float* qnw, float* qs, float* gs, float* kb, const float* vb, const float* knw, void* kc, void* vc, uint16_t* vct, const int* ptab, const int* d_pos, const int* d_rdelta, float eps, hipStream_t st_);
void launch_k_qsa_prep_p1_v2(int gx, int gy, int gz, int nb, int lds, const float* qg, const float* qnw, float* qs, float* gs, float* kb, const float* vb, const float* knw, void* kc, void* vc, uint16_t* vct, const int* ptab, const int* d_pos, const int* d_rdelta, float eps, hipStream_t st_);
void launch_k_qsa_prep_p1_v3(int gx, int gy, int gz, int nb, int lds, const float* qg, const float* qnw, float* qs, float* gs, float* kb, const float* vb, const float* knw, void* kc, void* vc, uint16_t* vct, const int* ptab, const int* d_pos, const int* d_rdelta, float eps, hipStream_t st_);
void launch_k_qsa_prep_p1_v1(int gx, int gy, int gz, int nb, int lds, const float* qg, const float* qnw, float* qs, float* gs, float* kb, const float* vb, const float* knw, void* kc, void* vc, uint16_t* vct, const int* ptab, const int* d_pos, const int* d_rdelta, float eps, hipStream_t st_);
void launch_k_qsa_prep_p1_v5(int gx, int gy, int gz, int nb, int lds, const float* qg, const float* qnw, float* qs, float* gs, float* kb, const float* vb, const float* knw, void* kc, void* vc, uint16_t* vct, const int* ptab, const int* d_pos, const int* d_rdelta, float eps, hipStream_t st_);
void launch_k_qsa_step_v1(int gx, int gy, int gz, int nb, int lds, const float* q, const KvQ8Block* kc, const KvQ8Block* vc, float* out, const int* d_pos, int dh, int hkv, int hq, const int* selected, bool skip_sparse, const int* ptab, hipStream_t st_);
void launch_k_qsa_step_v2(int gx, int gy, int gz, int nb, int lds, const float* q, const __half* kc, const __half* vc, float* out, const int* d_pos, int dh, int hkv, int hq, const int* selected, bool skip_sparse, const int* ptab, hipStream_t st_);
void launch_k_qsa_step_v3(int gx, int gy, int gz, int nb, int lds, const float* q, const float* kc, const float* vc, float* out, const int* d_pos, int dh, int hkv, int hq, const int* selected, bool skip_sparse, const int* ptab, hipStream_t st_);
void launch_k_qsa_step_v4(int gx, int gy, int gz, int nb, int lds, const float* q, const uint16_t* kc, const uint16_t* vc, float* out, const int* d_pos, int dh, int hkv, int hq, const int* selected, bool skip_sparse, const int* ptab, hipStream_t st_);
void launch_k_qsa_step_v5(int gx, int gy, int gz, int nb, int lds, const float* q, const KvNvfp4Block* kc, const KvNvfp4Block* vc, float* out, const int* d_pos, int dh, int hkv, int hq, const int* selected, bool skip_sparse, const int* ptab, hipStream_t st_);
void launch_k_rmsnorm_zc_grouped_v1(int gx, int gy, int gz, int nb, int lds, const float* x, const float* w, float* out, int gsize, float eps, int ngroups, uint16_t* bf16, hipStream_t st_);
void launch_k_rmsnorm_zc_grouped_v2(int gx, int gy, int gz, int nb, int lds, const float* x, const float* w, float* out, int gsize, float eps, int ngroups, uint16_t* bf16, hipStream_t st_);
void launch_k_rmsnorm_zc_ring(int gx, int gy, int gz, int nb, int lds, const float* x, const float* w, float* ring, const int* d_ringpos, int gsize, float eps, hipStream_t st_);
void launch_k_rope(int gx, int gy, int gz, int nb, int lds, float* vec, int nheads, int dh, int rotary, const int* d_pos, double theta, const int* d_rdelta, hipStream_t st_);
void launch_k_router_topk(int gx, int gy, int gz, int nb, int lds, const float* logits, int* ids, float* ws, int n, int k, VizTap vt, hipStream_t st_);
void launch_k_router_topk_w32(int gx, int gy, int gz, int nb, int lds, const float* logits, int* ids, float* ws, int P, int n, VizTap vt, hipStream_t st_, int k = 10);
void launch_k_sigmoid_gate(int gx, int gy, int gz, int nb, int lds, const float* a, const float* g, float* out, int n, hipStream_t st_);
void launch_k_sigmoid_inplace(int gx, int gy, int gz, int nb, int lds, float* v, int n, hipStream_t st_);
void launch_k_silu_mul(int gx, int gy, int gz, int nb, int lds, const float* g, const float* u, float* out, int n, hipStream_t st_);
void launch_k_silu_mul_g_v1(int gx, int gy, int gz, int nb, int lds, const float* guv, float* hid, int mid, int nslots, hipStream_t st_);
void launch_k_silu_mul_g_v2(int gx, int gy, int gz, int nb, int lds, const uint16_t* guv, uint16_t* hid, int mid, int nslots, hipStream_t st_);
void launch_k_silu_scale(int gx, int gy, int gz, int nb, int lds, float* v, float inv_div, int n, hipStream_t st_);
void launch_k_silu_scale_bf16(int gx, int gy, int gz, int nb, int lds, uint16_t* v, float inv_div, int n2, hipStream_t st_);
void launch_k_step_incr(int gx, int gy, int gz, int nb, int lds, int* d_pos, int* d_ringpos, hipStream_t st_);
void launch_k_step_incr_amx(int gx, int gy, int gz, int nb, int lds, int* d_pos, int* d_ringpos, const int* d_amx, int* p_amx, hipStream_t st_);
void launch_k_step_incr_amx_seq(int gx, int gy, int gz, int nb, int lds, int* d_pos, int* d_ringpos, const int* d_amx, int* p_amx, uint32_t* p_seq, hipStream_t st_);
void launch_k_store_kv(int gx, int gy, int gz, int nb, int lds, const float* kb, const float* vb, float* kc, float* vc, const int* d_pos, const int* ptab, hipStream_t st_);
void launch_k_store_kv_bf16(int gx, int gy, int gz, int nb, int lds, const float* kb, const float* vb, uint16_t* kc, uint16_t* vc, const int* d_pos, uint16_t* vct, const int* ptab, hipStream_t st_);
void launch_k_store_kv_fp16(int gx, int gy, int gz, int nb, int lds, const float* k, const float* v, __half* kc, __half* vc, int P, int base, const int* ptab, const int* dbase, uint16_t* vct, hipStream_t st_);
void launch_k_store_kv_q8(int gx, int gy, int gz, int nb, int lds, const float* k, const float* v, KvQ8Block* kc, KvQ8Block* vc, int P, int base, const int* ptab, const int* dbase, hipStream_t st_);
void launch_k_store_kv_nvfp4(int gx, int gy, int gz, int nb, int lds, const float* k, const float* v, KvNvfp4Block* kc, KvNvfp4Block* vc, int P, int base, const int* ptab, const int* dbase, hipStream_t st_);
void launch_k_store_kv_q8_vseg(int gx, int gy, int gz, int nb, int lds, const float* k, const float* v, KvQ8Block* kc, KvQ8Block* vc, int R, QsaVSegs sg, hipStream_t st_);
void launch_k_store_kv_nvfp4_vseg(int gx, int gy, int gz, int nb, int lds, const float* k, const float* v, KvNvfp4Block* kc, KvNvfp4Block* vc, int R, QsaVSegs sg, hipStream_t st_);
void launch_k_topk_wsum(int gx, int gy, int gz, int nb, int lds, const float* pairs, const float* ws, float* out, uint64_t rows_per, int id_stride, uint64_t out_stride, int P, hipStream_t st_, int kpt = 10);

#endif  // QWENOX_SPLIT_TU

// ---- Index / PLE / MoE / utility kernel declarations & shared constants ----

#ifndef __HIPCC__
using std::max;
using std::min;
#endif

#ifndef INDEX_BUDGET
#define INDEX_BUDGET 1024
#endif
constexpr int ISEL_CAP = 4096;
#ifndef MOE_RT
#define MOE_RT 64
#endif
#ifndef MOE_CT
#ifdef QWENOX_MOE_CT64
#define MOE_CT 64
#else
#define MOE_CT 128
#endif
#endif

static inline dim3 index_t64_grid(int nb, int count) {
  return dim3(2 * ((nb + 255) / 256), (count + 63) / 64);
}
static inline dim3 index_wmma16_grid(int nb, int count) {
  return dim3((nb + 127) / 128, (count + 15) / 16);
}

struct WscVals {
  int v[16];
  int n;
};

#define ARGMAX_B1 40

#ifdef QWENOX_SPLIT_TU
struct GpuMoeRouting {
  int *keys_in = nullptr, *keys_out = nullptr, *values_in = nullptr, *values_out = nullptr;
  void* scratch = nullptr;
  size_t scratch_bytes = 0;
  unsigned bits = 0;
  void init(int capacity, int experts);
  void run_st(const int* ids, const float* weights, int* tokidx, float* pw,
              int* eoff, int* pairids, int P, int k, int experts, hipStream_t st);
  void run(const int* ids, const float* weights, int* tokidx, float* pw,
           int* eoff, int* pairids, int P, int k, int experts);
  ~GpuMoeRouting();
};

// Sync helpers for per-TU device symbols
void rope_tab_sync_index_st(const double* tab, double theta, int rotary, float mscale,
                            bool kernel_fill, hipStream_t st);
void rope_tab_sync_misc_st(const double* tab, double theta, int rotary, float mscale,
                           bool kernel_fill, hipStream_t st);
void g_index_budget_sync_index_st(int budget);
void g_ph_reset_st();
void g_ph_read_st(unsigned long long out[16]);

// Host helpers moved to tu_index_ple.hip / tu_moe_misc.hip
void argmax_fast_rows(const float* x, int n, int rows, unsigned long long* d_cand,
                      int* out, hipStream_t st);
void argmax_rows(const float* x, int n, int rows, unsigned long long* d_cand,
                 int* out, hipStream_t st);
void top1_prob_enq(const float* x, int n, float* out_dev, hipStream_t st);
void index_select_rocprim_st(bool combined, int budget, const float* scores, int stride,
                             int* selected, int first, int count, const int* pos,
                             hipStream_t st);
void index_select_st(int budget, const float* scores, int stride, int* selected,
                     int first, int count, const int* pos, hipStream_t st);
void launch_wsc_copy(unsigned grid, uint32_t* dst, const uint32_t* src, unsigned n4,
                     hipStream_t st);
void launch_wsc_set(int* dst, WscVals v, hipStream_t st);
void launch_cvec_apply(bool bf16, bool project, dim3 grid, void* buf, const float* dir,
                       float s, int row_stride, int n, hipStream_t st);
void launch_k_q4cp_row_b(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_,
                            const uint8_t* codes, const uint8_t* scales, const float* cb,
                            const int* d_tokens, uint64_t cols, uint64_t scale_stride,
                            float* out, uint64_t out_stride);

void launch_k_viz_publish(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, VizTap d, VizTap h, int rows, int layers);
void launch_k_index_qa_p1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, const float* inorm, float* queries, float* ring, float* keys, const int* pos, float eps, double theta, const int* d_rdelta = nullptr, const int* ptab = nullptr, uint16_t* keys16 = nullptr, int8_t* queries8 = nullptr, float* queries_s = nullptr, int8_t* keys8 = nullptr, float* keys_s = nullptr);
void launch_k_index_scores_p1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* queries, const float* keys, float* scores, const int* pos, const int* ptab = nullptr);
void launch_k_index_scores_p1_q8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* q8, const float* qs, const int8_t* k8, const float* ks, float* scores, const int* pos, const int* ptab = nullptr, float* tmax16 = nullptr);
void launch_k_index_select_p1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* row, int* selected, const int* pos, const float* tmax16 = nullptr);
void launch_k_index_q(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, const float* norm, float* queries, int P, float eps, double theta, const int* pos = nullptr, int base = 0, const float2* cs_tab = nullptr, const int* d_rdelta = nullptr, const int* d_vb = nullptr, uint16_t* queries16 = nullptr, int8_t* queries8 = nullptr, float* queries_s = nullptr);
void launch_k_index_append(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, const float* norm, float* ring, float* keys, const int* pos, float eps, double theta, const int* d_rdelta = nullptr, const int* ptab = nullptr, uint16_t* keys16 = nullptr, int8_t* keys8 = nullptr, float* keys_s = nullptr);
void launch_k_index_scores(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* queries, const float* keys, float* scores, int stride, const int* pos, const int* ptab = nullptr);
void launch_k_moe_tiles(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int* eoff, MoeTile* tiles, int* total, int experts, int cap);
void launch_k_moe_reduce_pw_sg_10___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, float* out, int P, int Dd);
void launch_k_moe_reduce_pw_10___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, float* out, int P, int Dd);
void launch_k_moe_reduce_pw_sg_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, float* out, int P, int Dd);
void launch_k_moe_reduce_pw_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, const float* pw, float* out, int P, int Dd);
void launch_k_moe_reduce_pw_sg_8___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, float* out, int P, int Dd);
void launch_k_moe_reduce_pw_sg_v2_8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, const void* ey, const float* sg, void* out, int P, int Dd, bool ey_bf16, bool out_bf16);
void launch_k_moe_reduce_pw_sg_v2_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, const void* ey, const float* sg, void* out, int P, int Dd, bool ey_bf16, bool out_bf16);
void launch_k_moe_reduce_pw_8___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, float* out, int P, int Dd);
void launch_k_moe_reduce_pw_sg_8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, float* out, int P, int Dd);
void launch_k_moe_reduce_pw_8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, const float* pw, float* out, int P, int Dd);
void launch_k_moe_reduce_pw_sg_hc_10___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, const float* w4, uint16_t* R, int P, int Dd);
void launch_k_moe_reduce_pw_sg_hc_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, const float* w4, uint16_t* R, int P, int Dd);
void launch_k_ple_iq4nl_dequant(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src, float* dst, size_t nblk, const uint32_t* ple_ready = nullptr);
void launch_k_ple_q50_dequant(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src, float* dst, size_t nblk, const uint32_t* ple_ready = nullptr);
void launch_k_ple_q80_dequant(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src, float* dst, size_t nblk, const uint32_t* ple_ready = nullptr);
void launch_k_ple_bf16_dequant(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src, float* dst, size_t n16, const uint32_t* ple_ready = nullptr);
void launch_k_ple_fp8_dequant(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src, float* dst, float scale, size_t n16, const uint32_t* ple_ready = nullptr);
void launch_k_ple_fp8_dequant_pipe(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* src2, float* dst, float scale, size_t n16, size_t rows_bytes, const uint32_t* cnt, const int* d_pos, const int* req_base);
void launch_k_repeat4(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, float* R, int d);
void launch_k_viz_top5(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* logits, int vocab, VizTap t);
void launch_k_cut_copy_f32x4(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, float4* dst, const float4* src, size_t n4);
void launch_k_index_pool(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, const float* norm, float* keys, float eps, double theta, int base = 0, const float* ring = nullptr, const float2* cs_tab = nullptr, const int* ptab = nullptr, const int* d_vb = nullptr, uint16_t* keys16 = nullptr, int P_lim = 0, int8_t* keys8 = nullptr, float* keys_s = nullptr);
void launch_k_index_ring(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, float* ring, int P, int base = 0, const int* d_vb = nullptr);
void launch_k_index_pool_vseg(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, const float* norm, float* keys, float eps, double theta, const float2* cs_tab, IdxVSegs sg, uint16_t* keys16 = nullptr, int8_t* keys8 = nullptr, float* keys_s = nullptr);
void launch_k_index_ring_vseg(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* proj, IdxVSegs sg);
void launch_k_index_scores_vg_8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* queries, const float* keys, float* scores, int score_stride, int P, int base, const int* d_vb = nullptr, const int* ptab = nullptr);
void launch_k_index_scores_vg_16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* queries, const float* keys, float* scores, int score_stride, int P, int base, const int* d_vb = nullptr, const int* ptab = nullptr);
void launch_k_index_scores_vg_q8_8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* q8, const float* qs, const int8_t* k8, const float* ks, float* scores, int score_stride, int P, int base, const int* d_vb = nullptr, const int* ptab = nullptr);
void launch_k_index_scores_vg_q8_16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* q8, const float* qs, const int8_t* k8, const float* ks, float* scores, int score_stride, int P, int base, const int* d_vb = nullptr, const int* ptab = nullptr);
void launch_k_index_select_2p(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* scores, int stride, int* selected, int first, int cap = ISEL_CAP, const int* pos = nullptr);
void launch_k_ik_gather(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* src, const int* ptab, float* dst, int nb);
void launch_k_ik_gather16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint16_t* src, const int* ptab, uint16_t* dst, int nb);
void launch_k_ik_gather8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* src8, const float* srcs, const int* ptab, int8_t* dst8, float* dsts, int nb);
void launch_k_index_scores_wmma16_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint16_t* q, const uint16_t* keys, uint16_t* out, int nb, int count, int first);
void launch_k_index_scores_wmma32_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint16_t* q, const uint16_t* keys, uint16_t* out_tiled, uint16_t* tmax_row, int nb, int count, int first, int count_pad, int tmax_stride);
void launch_k_index_scores_wmma32_q8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* q8, const float* qs, const int8_t* keys8, const float* ks, uint16_t* out_tiled, uint16_t* tmax_row, int nb, int count, int first, int count_pad, int tmax_stride);
void launch_k_index_scores_wmma32_q8_f32(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int8_t* q8, const float* qs, const int8_t* keys8, const float* ks, float* scores, int nb, int count, int first);
void launch_k_index_select_tmax(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint16_t* out_tiled, const uint16_t* tmax_row, int nb, int count_pad, int tmax_stride, int* selected, int first);
void launch_k_index_select_rs_true___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* scores, int stride, int* selected, int first, const int* pos = nullptr);
void launch_k_index_select_2p_half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* scores, int stride, int* selected, int first, int cap = ISEL_CAP, const int* pos = nullptr);
void launch_k_index_scores_t64(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* q, const float* keys, float* out, int nb, int count, int first);
void launch_k_index_scores_tiled(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* q, const float* keys, float* out, int nb, int count, int first);
void launch_k_index_select_rs_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* scores, int stride, int* selected, int first, const int* pos = nullptr);
void launch_k_index_select_stream_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* scores, int stride, int* selected, int first, const int* pos = nullptr);
void launch_k_moe_gather_bf16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, __hip_bfloat16* xg, const __hip_bfloat16* x, const int* tokidx, int K);
void launch_k_moe_deq_bf16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, __hip_bfloat16* out, int rows, int cols, uint64_t scale_stride);
void launch_k_moe_silu_bf16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __hip_bfloat16* guv, __hip_bfloat16* hid, int mid, int64_t nslots);
void launch_k_moe_silu_f32_bf16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* guv, __hip_bfloat16* hid, int mid, int64_t nslots);
void launch_k_moe_w4_up_true_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_x = nullptr, uint16_t* packed_hid = nullptr);
void launch_k_cmp_absmax_bf16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __hip_bfloat16* a, const __hip_bfloat16* b, int64_t n, int* out);
void launch_k_moe_w4_down_false_true_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_cmp_absmax_pw(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* ref, const __hip_bfloat16* lt, const float* pw, int npairs, int dd, int* out);
void launch_k_moe_reduce_pw_bf16_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __hip_bfloat16* pairs, const int* pairids, const float* pw, float* out, int P, int Dd);
void launch_k_moe_w4_up_true_true_false_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_x = nullptr, uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_up_true_true_true_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_x = nullptr, uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_up_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_x = nullptr, uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_up_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_x = nullptr, uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_up(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_x = nullptr, uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_down(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_down_false_true_true_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_down_false_true_true_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_down_false_true_true_true_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_down_false_false_true_true_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_down_false_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_down_false_true_false_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_down_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_down_false_false_false_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_moe_w4_down_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_moe_reduce_fast_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, float* out, int P, int D);
void launch_k_moe_reduce(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, float* out, int P, int k, int D);
void launch_k_moe_w4_down_true_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles = nullptr, const int* ntiles = nullptr, const uint16_t* packed_hid = nullptr);
void launch_k_moe_tiles_hyb(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int* eoff, MoeTile* tb, int* nb, MoeTile* ta, int* na, int experts);
#ifdef QWENOX_NPU
void launch_k_npu_enc_w(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint16_t* w, uint8_t* out, unsigned n_valid);
#endif
#ifdef QWENOX_NPU
void launch_k_npu_enc_a(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, uint8_t* out, unsigned m_valid, size_t ldx);
#endif
#ifdef QWENOX_NPU
void launch_k_npu_dec_c(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* in, float* out, unsigned m_valid, unsigned n_valid, size_t out_pitch);
#endif
void launch_k_ple_gate_b(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* kn, const float* qn, const float* v, float* U, int d, int branches);
void launch_k_ple_conv_b(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* Un, const float* cw, float* out, int P, int n, int base = 0, const float* ring = nullptr, const int* d_vb = nullptr);
void launch_k_ple_ring_wr(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* Un, float* ring, int P, int n, int base = 0, const int* d_vb = nullptr);
void launch_k_repeat4_b(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, float* R, int d);
void launch_k_dv_map(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int* ids, int* io);
void launch_k_f32_copy_vec4_hdr(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, float* dst, const float* src, size_t n, const int* hdr);
void launch_k_corr_apply_hdr(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, float* x, int stride, const int* ci, const float* cv, const int* hdr, const int* q2_blocks);
void launch_k_tk_init_hdr(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, int* ctrl, const int* hdr);
void launch_k_zero_u32(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, unsigned* dst, int n);
void launch_k_tk_hist_hdr_0(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* logits, const float* scratch, int n, int stride, const int* ctrl, unsigned* hist, const int* hdr);
void launch_k_tk_scan_0(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const unsigned* hist, int* ctrl, int* cand_n);
void launch_k_tk_hist_hdr_1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* logits, const float* scratch, int n, int stride, const int* ctrl, unsigned* hist, const int* hdr);
void launch_k_tk_scan_1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const unsigned* hist, int* ctrl, int* cand_n);
void launch_k_tk_collect_hdr(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* logits, const float* scratch, int n, int stride, const int* ctrl, int* ids, float* vals, int* cand_n, int tcap, const int* hdr);
void launch_k_batch_nll(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* logits, int vocab, const int* targets, float* losses);
void launch_k_corr_apply(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, float* x, int stride, const int* b_ids, const float* b_vals, int nb, const int* h_ids, const float* h_vals, int nh, const int* p_ids, const float* p_vals, const int* p_n, int pcap, float repeat);
void launch_k_tk_init(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, int* ctrl, int k);
void launch_k_tk_hist_0(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, int n, int stride, const int* ctrl, unsigned* hist);
void launch_k_tk_hist_1(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, int n, int stride, const int* ctrl, unsigned* hist);
void launch_k_tk_collect(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, int n, int stride, const int* ctrl, int* ids, float* vals, int* cand_n, int tcap);
void launch_k_corr_apply_hist(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, float* x, int stride, const int* ci, const float* cv, const int* hdr, const uint16_t* counts);
void launch_k_samp_prepare_draw(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const int* cand_ids, const float* cand_vals, const int* cand_n, const int* hdr, uint64_t* rng_state, uint16_t* hist_counts, int* out_tok, float* out_lp, int* out_flag, int* dbg_ids, float* dbg_pr, int* dbg_n);
void launch_k_ik_twin_build(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* src, const int* ptab, uint16_t* dst, int nb);
#endif  // QWENOX_SPLIT_TU
