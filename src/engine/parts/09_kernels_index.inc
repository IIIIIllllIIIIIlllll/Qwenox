// ---------------- Lightning indexer: fused score + top-K select kernels ----
// Self-contained (HIP only, no engine globals) so tools/index_fast_test.cu can
// include it next to the production kernels it is checked against.
#include <hip/hip_fp16.h>
#ifndef INDEX_BUDGET
#ifndef INDEX_BUDGET
#define INDEX_BUDGET 1024
#endif
#endif
#ifndef QWENOX_ENGINE_KERNELS_H
__device__ int g_index_budget_d = 512;
#endif  // QWENOX_ENGINE_KERNELS_H
//
// Old (reference) kernels, moved verbatim from 10_ple_io.inc:
//   k_index_select_rs      n <= 8192, LDS row cache, 4 MSD radix passes
//   k_index_select_stream  n  > 8192, 5 global passes over the score row
//   k_index_scores_tiled   16q x 32k tile, fp32 FMA, rocBLAS K-loop start
// Fast bit-exact replacements (2026-09-28, 128K prefill work):
//   k_index_scores_t64     64q x 128k tile, 4q x 4h x 8k per thread
//   k_index_select_2p      2 global passes (8192-bin histogram + LDS candidates)
// C1 (2026-10-03): k_index_scores_bf16 (bf16 WMMA) + ST-templated selectors
// reading bf16 score rows (NOT bit-identical to fp32; overlap/KLD gated).

// score-load helpers: fp32 identity / bf16 -> fp32 (exact, bits << 16) /
// f16 -> fp32 (exact __half2float; f16 subset of f32). Non-negative f16 bit
// patterns are already monotone as raw uint16 (scores are ReLU-clamped), but
// converting to exact f32 keeps the histogram/radix code identical to fp32.
__device__ __forceinline__ float isel_ldf(float f) { return f; }
__device__ __forceinline__ float isel_ldf(uint16_t u) {
  return __uint_as_float((unsigned)u << 16);
}
__device__ __forceinline__ float isel_ldf(__half h) { return __half2float(h); }
__device__ __forceinline__ unsigned isel_bits(float f) {
  return __float_as_uint(f);
}
__device__ __forceinline__ unsigned isel_bits(uint16_t u) {
  return (unsigned)u << 16;
}
__device__ __forceinline__ unsigned isel_bits(__half h) {
  return __float_as_uint(__half2float(h));
}

// select f16 向量化（§10-5 小项）：uint4 一次 8 个 f16 + 对齐 peel，替代
// ST=__half 行的 2B 散读。仅对 __half 启用（uint16_t 是 bf16，位义不同）。
// 纯读法改动：每元素仍走 __half2float 精确转换，只用于顺序无关的消费点
// （直方图计数 / atomic 位置发射），输出逐 bit 不变。
template <class T> struct isel_is_h16 { enum { value = false }; };
template <> struct isel_is_h16<__half> { enum { value = true }; };
struct IselH16Row {
  const __half* rp;
  int lead, nv, n;
  __device__ __forceinline__ void init(const __half* r, int n_) {
    rp = r;
    n = n_;
    lead = min((int)(((16 - ((uintptr_t)rp & 15)) & 15) >> 1), n);
    nv = (n - lead) >> 3;
  }
  __device__ __forceinline__ const uint4* vec() const {
    return reinterpret_cast<const uint4*>(rp + lead);
  }
  __device__ __forceinline__ int tail0() const { return lead + (nv << 3); }
};
__device__ __forceinline__ void isel_h16x8_bits(uint4 u, unsigned bits[8]) {
  const unsigned w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    bits[2 * k] = __float_as_uint(
        __half2float(__ushort_as_half((unsigned short)(w[k] & 0xffffu))));
    bits[2 * k + 1] = __float_as_uint(
        __half2float(__ushort_as_half((unsigned short)(w[k] >> 16))));
  }
}

// Exact top-K selection, bit-identical output to k_index_select (same
// combined-score formula and the same total order: score desc, then smaller
// block id), but sort-free. Four MSD radix passes over the fp32 bit pattern
// (scores are nonnegative, so bits are monotone) resolve the exact Kth
// score threshold s*; the selected set is {s > s*} plus the smallest-id
// elements of {s == s*}, which is exactly the old kernel's uint64-key order.
// Emission scans b ascending, so ids come out in the same ascending order the
// old kernel's final IdSort produced. Requires n <= 8192 (LDS combined-score
// cache); larger n keeps the old kernel. n <= g_index_budget_d fills directly (same as old).
template <bool Combined = false, class ST = float>
__global__ void k_index_select_rs(const ST* __restrict__ scores, int stride,
                                  int* __restrict__ selected, int first,
                                  const int* __restrict__ pos = nullptr) {
  __shared__ float sbuf[8192];
  __shared__ unsigned hist[256];
  __shared__ unsigned shr_cnt[8];
  __shared__ unsigned shr_eq[8];
  __shared__ int s_passcnt, s_passbyte, s_cntgt;
  const int q = blockIdx.x, t = pos ? *pos + q : first + q, n = (t + 1) / 4;
  const int tid = threadIdx.x;
  if (n <= g_index_budget_d) {
    for (int i = tid; i < g_index_budget_d; i += 256)
      selected[(size_t)q * g_index_budget_d + i] = i < n ? i : -1;
    return;
  }
  // combine (ReLU per head, ordered sum, scale) into LDS + top-byte histogram
  hist[tid] = 0;
  __syncthreads();
  const ST* qb = scores + (size_t)q * 4 * stride;
  if constexpr (Combined && isel_is_h16<ST>::value) {
    // f16 向量化读（顺序无关：sbuf 按位写 + 直方图计数）
    IselH16Row R;
    R.init(reinterpret_cast<const __half*>(scores + (size_t)q * stride), n);
    for (int b = tid; b < R.lead; b += 256) {
      float s = isel_ldf(R.rp[b]);
      sbuf[b] = s;
      atomicAdd(&hist[__float_as_uint(s) >> 24], 1u);
    }
    const uint4* rv = R.vec();
    for (int c = tid; c < R.nv; c += 256) {
      unsigned bits[8];
      isel_h16x8_bits(rv[c], bits);
      const int b0 = R.lead + (c << 3);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        sbuf[b0 + j] = __uint_as_float(bits[j]);
        atomicAdd(&hist[bits[j] >> 24], 1u);
      }
    }
    for (int b = R.tail0() + tid; b < n; b += 256) {
      float s = isel_ldf(R.rp[b]);
      sbuf[b] = s;
      atomicAdd(&hist[__float_as_uint(s) >> 24], 1u);
    }
  } else
  for (int b = tid; b < n; b += 256) {
    float s = 0.f;
    if constexpr (Combined) {
      s = isel_ldf(scores[(size_t)q * stride + b]);
    } else {
#pragma unroll
      for (int h = 0; h < 4; h++) s += fmaxf(0.f, qb[(size_t)h * stride + b]);
      s *= 0.08838834764831845f;
    }
    sbuf[b] = s;
    atomicAdd(&hist[__float_as_uint(s) >> 24], 1u);
  }
  __syncthreads();
  // 4 MSD radix passes -> exact Kth-largest score bits in prefix
  unsigned prefix = 0;
  int K = g_index_budget_d;
  if (tid == 0) s_cntgt = 0;
  for (int p = 0; p < 4; p++) {
    const int shift = (3 - p) * 8;
    if (p) {
      __syncthreads();  // hist reuse
      hist[tid] = 0;
      __syncthreads();
      for (int b = tid; b < n; b += 256) {
        unsigned bits = __float_as_uint(sbuf[b]);
        if ((bits >> (shift + 8)) == prefix)
          atomicAdd(&hist[(bits >> shift) & 0xffu], 1u);
      }
      __syncthreads();
    }
    if (tid == 0) {
      int acc = 0, chosen = 255;
      for (int i = 255; i >= 0; i--) {
        int c = (int)hist[i];
        if (acc + c >= K) {
          chosen = i;
          break;
        }
        acc += c;
      }
      s_passcnt = acc;
      s_passbyte = chosen;
    }
    __syncthreads();
    K -= s_passcnt;
    if (tid == 0) s_cntgt += s_passcnt;
    prefix = (prefix << 8) | (unsigned)s_passbyte;
    __syncthreads();
  }
  const unsigned sstar = prefix;
  const int cnt_gt = s_cntgt;  // < g_index_budget_d by construction
  const int need = g_index_budget_d - cnt_gt;  // tie slots taken by smallest ids
  // Single ascending-b emit: sel = (s > s*) || (s == s* && tie-rank < need).
  // The old kernel's final IdSort yields ascending ids, so ties and strict
  // greaters must interleave in one id-ordered scan (not two phases).
  int outbase = 0, eqbase = 0;
  const int lane = tid % warpSize, w = tid / warpSize, nw = 256 / warpSize;
#pragma unroll 1
  for (int c0 = 0; c0 < n; c0 += 256) {
    const int b = c0 + tid;
    unsigned bits = b < n ? __float_as_uint(sbuf[b]) : 0u;
    bool gt = b < n && bits > sstar;
    bool eq = b < n && bits == sstar;
    unsigned long long bal_eq = __ballot_sync(~0ull, eq);
    int eq_pre = __popcll(bal_eq & (lane ? (~0ull) >> (64 - lane) : 0ull));
    if (lane == 0) shr_eq[w] = __popcll(bal_eq);
    __syncthreads();
    int eq_woff = 0;
    for (int i = 0; i < nw; i++) eq_woff += i < w ? (int)shr_eq[i] : 0;
    bool sel = gt || (eq && eqbase + eq_woff + eq_pre < need);
    unsigned long long bal_sel = __ballot_sync(~0ull, sel);
    if (lane == 0) shr_cnt[w] = __popcll(bal_sel);
    __syncthreads();
    int woff = 0, wtot = 0, eqtot = 0;
    for (int i = 0; i < nw; i++) {
      int c = (int)shr_cnt[i];
      woff += i < w ? c : 0;
      wtot += c;
      eqtot += (int)shr_eq[i];
    }
    if (sel)
      selected[(size_t)q * g_index_budget_d + outbase + woff +
               __popcll(bal_sel & (lane ? (~0ull) >> (64 - lane) : 0ull))] = b;
    outbase += wtot;
    eqbase = min(eqbase + eqtot, need);
    __syncthreads();  // shr reuse
  }
}


// Stream the existing combined scores instead of storing an unbounded row in LDS.
// Four exact radix passes find the threshold, then an ascending scan emits IDs.
// The total ordering and tie handling are identical to the existing selectors.
template <bool Combined>
__device__ __forceinline__ float index_stream_score(const float* scores, int stride, int q, int b) {
  if constexpr (Combined) return scores[(size_t)q * stride + b];
  float s = 0.f;
  #pragma unroll
  for (int h = 0; h < 4; h++) s += fmaxf(0.f, scores[((size_t)q * 4 + h) * stride + b]);
  return s * 0.08838834764831845f;
}
template <bool Combined = false>
__global__ void k_index_select_stream(const float* __restrict__ scores, int stride,
                                  int* __restrict__ selected, int first,
                                  const int* __restrict__ pos = nullptr) {
  __shared__ unsigned s_bits[8192];
  __shared__ unsigned wh[8][256];
  __shared__ unsigned hist[256];
  __shared__ unsigned shr_cnt[8];
  __shared__ unsigned shr_eq[8];
  __shared__ int s_passcnt, s_passbyte, s_cntgt;
  const int q = blockIdx.x, t = pos ? *pos + q : first + q, n = (t + 1) / 4;
  const int tid = threadIdx.x;
  const int lane = tid % warpSize, w = tid / warpSize, nw = 256 / warpSize;
  if (n <= g_index_budget_d) {
    for (int i = tid; i < g_index_budget_d; i += 256)
      selected[(size_t)q * g_index_budget_d + i] = i < n ? i : -1;
    return;
  }
  const bool use_lds = (n <= 8192);
  for (int rw = 0; rw < 8; rw++) wh[rw][tid] = 0;
  __syncthreads();
  const float* qb = scores + (size_t)q * 4 * stride;
  for (int c0 = 0; c0 < n; c0 += 256) {
    const int b = c0 + tid;
    unsigned bits = 0u;
    if (b < n) {
      float s = 0.f;
      if constexpr (Combined) {
        s = scores[(size_t)q * stride + b];
      } else {
#pragma unroll
        for (int h = 0; h < 4; h++) s += fmaxf(0.f, qb[(size_t)h * stride + b]);
        s *= 0.08838834764831845f;
      }
      bits = __float_as_uint(s);
      if (use_lds) s_bits[b] = bits;
    }
    const unsigned topb = bits >> 24;
    const unsigned long long zmask = __ballot_sync(~0ull, b < n && topb == 0u);
    if (zmask && lane == (__ffsll(zmask) - 1)) wh[w][0] += (unsigned)__popcll(zmask);
    if (b < n && topb != 0u) atomicAdd(&wh[w][topb], 1u);
  }
  __syncthreads();
  {
    unsigned hs = 0;
#pragma unroll
    for (int rw = 0; rw < 8; rw++) hs += wh[rw][tid];
    hist[tid] = hs;
  }
  __syncthreads();
  // 4 MSD radix passes -> exact Kth-largest score bits in prefix
  unsigned prefix = 0;
  int K = g_index_budget_d;
  if (tid == 0) s_cntgt = 0;
  for (int p = 0; p < 4; p++) {
    const int shift = (3 - p) * 8;
    if (p) {
      for (int rw = 0; rw < 8; rw++) wh[rw][tid] = 0;
      __syncthreads();
      for (int c0 = 0; c0 < n; c0 += 256) {
        const int b = c0 + tid;
        unsigned bits = 0u;
        bool match = false;
        if (b < n) {
          bits = use_lds ? s_bits[b]
                         : __float_as_uint(index_stream_score<Combined>(scores, stride, q, b));
          match = ((bits >> (shift + 8)) == prefix);
        }
        const unsigned bin = (bits >> shift) & 0xffu;
        const unsigned long long zmask = __ballot_sync(~0ull, match && bin == 0u);
        if (zmask && lane == (__ffsll(zmask) - 1)) wh[w][0] += (unsigned)__popcll(zmask);
        if (match && bin != 0u) atomicAdd(&wh[w][bin], 1u);
      }
      __syncthreads();
      unsigned hs = 0;
#pragma unroll
      for (int rw = 0; rw < 8; rw++) hs += wh[rw][tid];
      hist[tid] = hs;
      __syncthreads();
    }
    if (tid == 0) {
      int acc = 0, chosen = 255;
      for (int i = 255; i >= 0; i--) {
        int c = (int)hist[i];
        if (acc + c >= K) {
          chosen = i;
          break;
        }
        acc += c;
      }
      s_passcnt = acc;
      s_passbyte = chosen;
    }
    __syncthreads();
    K -= s_passcnt;
    if (tid == 0) s_cntgt += s_passcnt;
    prefix = (prefix << 8) | (unsigned)s_passbyte;
    __syncthreads();
  }
  const unsigned sstar = prefix;
  const int cnt_gt = s_cntgt;  // < g_index_budget_d by construction
  const int need = g_index_budget_d - cnt_gt;  // tie slots taken by smallest ids
  // Single ascending-b emit: sel = (s > s*) || (s == s* && tie-rank < need).
  // The old kernel's final IdSort yields ascending ids, so ties and strict
  // greaters must interleave in one id-ordered scan (not two phases).
  int outbase = 0, eqbase = 0;
#pragma unroll 1
  for (int c0 = 0; c0 < n; c0 += 256) {
    const int b = c0 + tid;
    unsigned bits = b < n ? (use_lds ? s_bits[b]
                                     : __float_as_uint(index_stream_score<Combined>(scores, stride, q, b)))
                          : 0u;
    bool gt = b < n && bits > sstar;
    bool eq = b < n && bits == sstar;
    unsigned long long bal_eq = __ballot_sync(~0ull, eq);
    int eq_pre = __popcll(bal_eq & (lane ? (~0ull) >> (64 - lane) : 0ull));
    if (lane == 0) shr_eq[w] = __popcll(bal_eq);
    __syncthreads();
    int eq_woff = 0;
    for (int i = 0; i < nw; i++) eq_woff += i < w ? (int)shr_eq[i] : 0;
    bool sel = gt || (eq && eqbase + eq_woff + eq_pre < need);
    unsigned long long bal_sel = __ballot_sync(~0ull, sel);
    if (lane == 0) shr_cnt[w] = __popcll(bal_sel);
    __syncthreads();
    int woff = 0, wtot = 0, eqtot = 0;
    for (int i = 0; i < nw; i++) {
      int c = (int)shr_cnt[i];
      woff += i < w ? c : 0;
      wtot += c;
      eqtot += (int)shr_eq[i];
    }
    if (sel)
      selected[(size_t)q * g_index_budget_d + outbase + woff +
               __popcll(bal_sel & (lane ? (~0ull) >> (64 - lane) : 0ull))] = b;
    outbase += wtot;
    eqbase = min(eqbase + eqtot, need);
    __syncthreads();  // shr reuse
  }
}



// 16 queries x 32 keys: fuse FP32 heads, ReLU and combine, skipping
// causally unreachable tiles. rocBLAS gfx1151 MT32x32x8 SU32 SUS256
// starts the K loop at ((key / 32) & 1) * 64 and wraps at 128.
// Keep one FMA chain per head and the same ordered head reduction.
__global__ void __launch_bounds__(256)
k_index_scores_tiled(const float* __restrict__ q,
                     const float* __restrict__ keys,
                     float* __restrict__ out, int nb, int count, int first) {
  const int q0 = (int)blockIdx.y * 16, k0 = (int)blockIdx.x * 32;
  if (q0 >= count || k0 >= min(nb, (first + min(q0 + 16, count)) / 4)) return;
  __shared__ float qs[32][65];
  __shared__ float ks[32][33];
  const int tid = threadIdx.x, qr = tid / 16, kr = (tid % 16) * 2;
  float a[4][2] = {};
  for (int stage = 0; stage < 4; stage++) {
    const int d0 = (stage * 32 + ((int)blockIdx.x & 1) * 64) & 127;
    for (int j = tid; j < 512; j += 256) {
      int row = j / 8, d = (j % 8) * 4;
      float4 qv = make_float4(0, 0, 0, 0), kv = qv;
      if (q0 + row / 4 < count)
        qv = *reinterpret_cast<const float4*>(q + (size_t)(q0 * 4 + row) * 128 + d0 + d);
      if (row < 32 && k0 + row < nb)
        kv = *reinterpret_cast<const float4*>(keys + (size_t)(k0 + row) * 128 + d0 + d);
      qs[d][row] = qv.x; qs[d + 1][row] = qv.y;
      qs[d + 2][row] = qv.z; qs[d + 3][row] = qv.w;
      if (row < 32) {
        ks[d][row] = kv.x; ks[d + 1][row] = kv.y;
        ks[d + 2][row] = kv.z; ks[d + 3][row] = kv.w;
      }
    }
    __syncthreads();
#pragma unroll
    for (int d = 0; d < 32; d++) {
      float qv[4], kv[2];
#pragma unroll
      for (int h = 0; h < 4; h++) qv[h] = qs[d][qr * 4 + h];
#pragma unroll
      for (int c = 0; c < 2; c++) kv[c] = ks[d][kr + c];
#pragma unroll
      for (int h = 0; h < 4; h++)
#pragma unroll
        for (int c = 0; c < 2; c++) a[h][c] = fmaf(qv[h], kv[c], a[h][c]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int c = 0; c < 2; c++) {
    const int t = q0 + qr, b = k0 + kr + c;
    if (t < count && b < nb && b < (first + t + 1) / 4) {
      float s = 0.f;
#pragma unroll
      for (int h = 0; h < 4; h++) s += fmaxf(0.f, a[h][c]);
      out[(size_t)t * nb + b] = s * 0.08838834764831845f;
    }
  }
}

// ---------------------------------------------------------------------------
// k_index_scores_t64: bit-exact replacement for k_index_scores_tiled.
//
// The old kernel is LDS-bandwidth bound: 6 scalar LDS reads per 8 FMA = 3 B
// per FMA, which is exactly the ~128 B/clk/WGP LDS limit at its measured
// 4.5 TFLOPS. Here a block covers 64 queries x 128 keys and a thread
// 4 queries x 4 heads x 8 keys (128 accumulators): per d it issues 4 + 2
// float4 LDS reads for 128 FMA (0.75 B/FMA).
// All 128 keys of a block share one K-loop parity: they are the four 32-key
// groups of parity p inside a 256-key super tile,
//   blockIdx.x = 2*m + p  ->  keys 256m + 32p + 64g + [0, 32),  g = 0..3
// so every key has the same rocBLAS K-loop start ((b / 32) & 1) * 64, and
// every (query, head, key) keeps exactly the old single FMA chain
//   a = fmaf(q[d], k[d], a),  d = start, start+1, ... (mod 128),  a0 = 0
// (16-d stages here vs 32-d there: same d sequence). The epilogue is the
// same expression: s = 0; s += fmaxf(0, a_h) for h = 0..3; s * 1/sqrt(128).
// The next stage's global loads are prefetched into registers while the
// current stage computes. Output / skip rules are unchanged:
// out[t * nb + b] written only for t < count, b < nb, b < (first + t + 1) / 4.
// Tile key j (0..127) -> key S + 64 * (j >> 5) + (j & 31), S = 256m + 32p.
// grid = (2 * ceil(nb / 256), ceil(count / 64)), block = 256.
__global__ void __launch_bounds__(256)
k_index_scores_t64(const float* __restrict__ q, const float* __restrict__ keys,
                   float* __restrict__ out, int nb, int count, int first) {
  const int par = (int)blockIdx.x & 1;
  const int S = ((int)blockIdx.x >> 1) * 256 + par * 32;
  const int q0 = (int)blockIdx.y * 64;
  if (q0 >= count || S >= min(nb, (first + min(q0 + 64, count)) / 4)) return;
  __shared__ __align__(16) float qs[16][260];  // [d][query*4 + head]
  __shared__ __align__(16) float ks[16][132];  // [d][tile key]
  const int tid = threadIdx.x;
  const int qg = tid >> 4, kg = tid & 15;  // thread keys: kg*4 + c + 64*e
  // global -> LDS: q = 256 rows x 4 float4 (4 per thread),
  //                k = 128 rows x 4 float4 (2 per thread)
  const float* kp[2];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int j = (tid + 256 * i) >> 2, key = S + 64 * (j >> 5) + (j & 31);
    kp[i] = key < nb ? keys + (size_t)key * 128 + (tid & 3) * 4 : nullptr;
  }
  float4 pq[4], pk[2];
  auto load = [&](int d0) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int j = tid + 256 * i, row = j >> 2, dd = (j & 3) * 4;
      pq[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (q0 + (row >> 2) < count)
        pq[i] = *reinterpret_cast<const float4*>(q + (size_t)(q0 * 4 + row) * 128 + d0 + dd);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      pk[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (kp[i]) pk[i] = *reinterpret_cast<const float4*>(kp[i] + d0);
    }
  };
  float acc[4][4][8];  // [query][head][key]
#pragma unroll
  for (int a = 0; a < 4; a++)
#pragma unroll
    for (int h = 0; h < 4; h++)
#pragma unroll
      for (int c = 0; c < 8; c++) acc[a][h][c] = 0.f;
  load((par * 64) & 127);
#pragma unroll 1
  for (int s = 0; s < 8; s++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int j = tid + 256 * i, row = j >> 2, dd = (j & 3) * 4;
      qs[dd][row] = pq[i].x; qs[dd + 1][row] = pq[i].y;
      qs[dd + 2][row] = pq[i].z; qs[dd + 3][row] = pq[i].w;
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const int j = (tid + 256 * i) >> 2, dd = (tid & 3) * 4;
      ks[dd][j] = pk[i].x; ks[dd + 1][j] = pk[i].y;
      ks[dd + 2][j] = pk[i].z; ks[dd + 3][j] = pk[i].w;
    }
    __syncthreads();
    if (s < 7) load(((s + 1) * 16 + par * 64) & 127);
#pragma unroll
    for (int d = 0; d < 16; d++) {
      const float4 a0 = *reinterpret_cast<const float4*>(&qs[d][qg * 16]);
      const float4 a1 = *reinterpret_cast<const float4*>(&qs[d][qg * 16 + 4]);
      const float4 a2 = *reinterpret_cast<const float4*>(&qs[d][qg * 16 + 8]);
      const float4 a3 = *reinterpret_cast<const float4*>(&qs[d][qg * 16 + 12]);
      const float4 k0 = *reinterpret_cast<const float4*>(&ks[d][kg * 4]);
      const float4 k1 = *reinterpret_cast<const float4*>(&ks[d][64 + kg * 4]);
      const float qv[16] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,
                            a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w};
      const float kk[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
#pragma unroll
      for (int a = 0; a < 4; a++)
#pragma unroll
        for (int h = 0; h < 4; h++)
#pragma unroll
          for (int c = 0; c < 8; c++)
            acc[a][h][c] = fmaf(qv[a * 4 + h], kk[c], acc[a][h][c]);
    }
    __syncthreads();
  }
#pragma unroll
  for (int a = 0; a < 4; a++) {
    const int t = q0 + qg * 4 + a;
    if (t >= count) continue;
    const int lim = min(nb, (first + t + 1) / 4);
#pragma unroll
    for (int c = 0; c < 8; c++) {
      const int j = kg * 4 + (c & 3) + 64 * (c >> 2);
      const int b = S + 64 * (j >> 5) + (j & 31);
      if (b < lim) {
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < 4; h++) s += fmaxf(0.f, acc[a][h][c]);
        out[(size_t)t * nb + b] = s * 0.08838834764831845f;
      }
    }
  }
}

#ifndef QWENOX_ENGINE_KERNELS_H
static inline dim3 index_t64_grid(int nb, int count) {
  return dim3(2 * ((nb + 255) / 256), (count + 63) / 64);
}
#endif

// ---------------------------------------------------------------------------
// C1: bf16 WMMA score kernel + bf16 score storage. NOT bit-identical to the
// fp32 path (bf16 q/k rounding, wmma f32 accumulation order, bf16 score out);
// gated by selection overlap vs fp32 (tools/index_fast_test.cu, target
// >= 99.5%) + long-context KLD + needle retrieval.
using isel_shortx16 = __attribute__((ext_vector_type(16))) short;
using isel_floatx8 = __attribute__((ext_vector_type(8))) float;
__device__ __forceinline__ isel_shortx16 isel_ld16(const uint16_t* p) {
  short tmp[16];
  *(uint4*)&tmp[0] = *(const uint4*)p;
  *(uint4*)&tmp[8] = *(const uint4*)(p + 8);
  isel_shortx16 v;
  memcpy(&v, tmp, 32);
  return v;
}
__device__ __forceinline__ float isel_bf2f(uint16_t u) {
  return __uint_as_float((unsigned)u << 16);
}
__device__ __forceinline__ uint16_t isel_f2bf(float f) {  // round-to-nearest-even
  const unsigned u = __float_as_uint(f);
  return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1)) >> 16);
}
__device__ __forceinline__ uint16_t isel_f2h(float f) {  // RNE f16 bit pattern
  return __half_as_ushort(__float2half_rn(f));
}

// k_index_scores_wmma16<BF16>: score[t][b] (bf16/f16) = (sum_h max(0,
// q[t*4+h] . k[b])) * 1/sqrt(128), same output/skip rules as
// k_index_scores_t64: written only for t < count, b < nb,
// b < (first + t + 1) / 4; grid = (ceil(nb/128), ceil(count/16)),
// block = 256.
// CTA: 16 tokens (64 head-rows) x 128 keys, K=128 staged whole (no double
// buffer). Warp grid 2x4, each warp 32x32 (2x2 frags of wmma 16x16x16).
// The 8 frag rows a lane holds are exactly 2 tokens x 4 heads (row =
// token*4+head, rh a multiple of 8), so the ReLU+head-sum is intra-lane.
// wmma accumulates in f32; only the q/k inputs and the final score are
// rounded (bf16: RNE via isel_f2bf; f16: __float2half_rn). Inputs are
// RMS-normed indexer vectors (~unit scale), scores <= ~hundreds << 65504,
// so f16 range is ample; f16's 11-bit mantissa is 8x finer than bf16's.
template <bool BF16>
__global__ void __launch_bounds__(256)
k_index_scores_wmma16(const uint16_t* __restrict__ q,
                      const uint16_t* __restrict__ keys,
                      uint16_t* __restrict__ out, int nb, int count, int first) {
  constexpr int LSA = 128 + 8;        // LDS row stride (elems)
  constexpr int BREG = 8 * LSA + 8;   // keys 8-row region stride
  const int q0 = (int)blockIdx.y * 16, n0 = (int)blockIdx.x * 128;
  if (q0 >= count || n0 >= min(nb, (first + min(q0 + 16, count)) / 4)) return;
  __shared__ __align__(16) uint16_t As[64 * LSA];
  __shared__ __align__(16) uint16_t Bs[(128 / 8) * BREG];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  // stage q: 64 rows x 16 uint4 (4 per thread); keys: 128 x 16 (8 per thread)
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int idx = tid + j * 256, row = idx >> 4, c8 = (idx & 15) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (q0 + (row >> 2) < count)
      v = *(const uint4*)(q + (size_t)(q0 * 4 + row) * 128 + c8);
    *(uint4*)&As[row * LSA + c8] = v;
  }
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int idx = tid + j * 256, row = idx >> 4, c8 = (idx & 15) * 8;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (n0 + row < nb)
      v = *(const uint4*)(keys + (size_t)(n0 + row) * 128 + c8);
    *(uint4*)&Bs[(row >> 3) * BREG + (row & 7) * LSA + c8] = v;
  }
  __syncthreads();
  // warp tile: 2x2 frags (32 rows x 32 keys)
  const int wm0 = (w >> 2) * 32, wp0 = (w & 3) * 32;
  // wmma A lane mapping identical to k_gemm_wmma (lane 2r -> row r, lanes
  // 17+2(r-8) -> row 8+r, complementary dummy rows on ignored lanes)
  const int base_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? base_ : ((base_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((base_ + 4) & 7) : base_);
  uint32_t aoff[2], boff[2];
#pragma unroll
  for (int i = 0; i < 2; i++) aoff[i] = ((wm0 + i * 16 + qrowA) * LSA) * 2;
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const int pl = wp0 + j * 16 + (lane & 15);
    boff[j] = ((pl >> 3) * BREG + (pl & 7) * LSA) * 2;
  }
  isel_floatx8 acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) acc[i][j][e] = 0.f;
#pragma unroll
  for (int kh = 0; kh < 8; kh++) {
#pragma unroll
    for (int i = 0; i < 2; i++) {
      const isel_shortx16 af =
          isel_ld16((const uint16_t*)((const char*)&As[0] + aoff[i] + kh * 32));
#pragma unroll
      for (int j = 0; j < 2; j++) {
        const isel_shortx16 bfj =
            isel_ld16((const uint16_t*)((const char*)&Bs[0] + boff[j] + kh * 32));
        if constexpr (BF16)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bfj, acc[i][j]);
        else
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bfj, acc[i][j]);
      }
    }
  }
  // epilogue: lane covers rows rh..rh+7 (= 2 tokens x 4 heads), col cl
  const int rh = (lane >> 4) * 8, cl = lane & 15;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int r0 = wm0 + i * 16 + rh;  // CTA-local head-row base (mult of 8)
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const int b = n0 + wp0 + j * 16 + cl;
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        s0 += fmaxf(0.f, acc[i][j][e]);
        s1 += fmaxf(0.f, acc[i][j][4 + e]);
      }
      const int t0 = q0 + (r0 >> 2), t1 = t0 + 1;
      const float sc0 = s0 * 0.08838834764831845f;
      const float sc1 = s1 * 0.08838834764831845f;
      if (t0 < count && b < min(nb, (first + t0 + 1) / 4))
        out[(size_t)t0 * nb + b] = BF16 ? isel_f2bf(sc0) : isel_f2h(sc0);
      if (t1 < count && b < min(nb, (first + t1 + 1) / 4))
        out[(size_t)t1 * nb + b] = BF16 ? isel_f2bf(sc1) : isel_f2h(sc1);
    }
  }
}
#ifndef QWENOX_ENGINE_KERNELS_H
static inline dim3 index_wmma16_grid(int nb, int count) {
  return dim3((nb + 127) / 128, (count + 15) / 16);
}
#endif

// ---------------------------------------------------------------------------
// k_index_select_2p: exact top-K over combined score rows, bit-identical to
// k_index_select_stream<true> / k_index_select_rs<true> / k_index_select
// (score desc, ties -> smaller block id; output = the K ids ascending;
// n <= g_index_budget_d -> 0..n-1 then -1). Two global passes instead of five:
//   1. 8192-bin histogram of bits >> 18 (scores are >= 0, so fp32 bits are
//      monotone and bit 31 is 0) -> threshold bin T, cnt_gt = #(bin > T)
//   2. bin > T -> selected directly; bin == T -> (bits, id) candidates in LDS
//   then, all in LDS: exact s* = (g_index_budget_d - cnt_gt)-th largest candidate (4 radix
//   passes), ties at s* resolved by the smallest ids (radix on ~id), and a
//   runtime-budget bitonic sort for the ascending output.
// If the threshold bin holds more than `cap` (<= ISEL_CAP) candidates the
// block falls back to exact streaming radix passes over the remaining 18
// bits + one ascending emit scan (same algorithm as k_index_select_stream).
// grid = count, block = 256. Row q: scores[q * stride + b], b < n.
constexpr int ISEL_BINS = 8192;
#ifndef QWENOX_ENGINE_KERNELS_H
constexpr int ISEL_CAP = 4096;
#endif
// Histogram bin of a combined score: bits >> 18 (< 8192 for any score >= 0,
// which the engine always produces: 0 + ReLU terms). Clamped so a NaN /
// negative input can never index outside the LDS histogram.
__device__ __forceinline__ unsigned isel_bin(unsigned bits) { return min(bits >> 18, 8191u); }

// Block-wide: with hist[0 .. 256*PER) counting items per bin (ascending
// values), find the bin T holding the K-th largest item:
//   cum(bins > T) < K <= cum(bins >= T).
// Result: sh[0] = cum(bins > T), sh[1] = T. All 256 threads must call; the
// function ends with a barrier.
template <int PER>
__device__ __forceinline__ void isel_find_desc(const unsigned* hist, int K, int* sh,
                                               unsigned* wsum) {
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int hi = 256 * PER - 1 - tid * PER;  // this thread: bins hi, hi-1, ... (desc)
  unsigned part = 0;
#pragma unroll
  for (int i = 0; i < PER; i++) part += hist[hi - i];
  unsigned x = part;  // inclusive scan in tid order (= descending bins)
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned y = __shfl_up(x, o, 32);
    if (lane >= o) x += y;
  }
  if (lane == 31) wsum[w] = x;
  __syncthreads();
  unsigned off = 0;
  for (int i = 0; i < w; i++) off += wsum[i];
  const unsigned incl = x + off, excl = incl - part;
  if (excl < (unsigned)K && (unsigned)K <= incl) {  // exactly one thread
    unsigned acc = excl;
    for (int i = 0; i < PER; i++) {
      const unsigned c = hist[hi - i];
      if (acc + c >= (unsigned)K) {
        sh[0] = (int)acc;
        sh[1] = hi - i;
        break;
      }
      acc += c;
    }
  }
  __syncthreads();
}

// K-th largest (1-based, with multiplicity) 32-bit key among LDS items
// i < cnt for which get(i, key) is true (K must be <= that count). Returns the
// key; gt = number of those items with a strictly greater key.
template <class Get>
__device__ __forceinline__ unsigned isel_kth(int cnt, int K, Get get, unsigned* h256,
                                             int* sh, unsigned* wsum, int& gt) {
  unsigned prefix = 0;
  gt = 0;
#pragma unroll 1
  for (int p = 0; p < 4; p++) {
    const int shift = 24 - 8 * p;
    h256[threadIdx.x] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < cnt; i += 256) {
      unsigned key;
      if (get(i, key) && (p == 0 || (key >> (shift + 8)) == prefix))
        atomicAdd(&h256[(key >> shift) & 0xffu], 1u);
    }
    __syncthreads();
    isel_find_desc<1>(h256, K, sh, wsum);
    K -= sh[0];
    gt += sh[0];
    prefix = (prefix << 8) | (unsigned)sh[1];
    __syncthreads();  // sh / h256 reuse
  }
  return prefix;
}

template <class ST = float>
__global__ void __launch_bounds__(256)
k_index_select_2p(const ST* __restrict__ scores, int stride,
                  int* __restrict__ selected, int first, int cap = ISEL_CAP,
                  const int* __restrict__ pos = nullptr) {
  __shared__ unsigned big[ISEL_BINS];  // pass 1 histogram; then cand bits | cand ids
  __shared__ int sel[INDEX_BUDGET];
  __shared__ unsigned h256[256];
  __shared__ unsigned wsum[8];
  __shared__ unsigned shr_cnt[8], shr_eq[8];
  __shared__ int sh[2];
  __shared__ int s_nsel, s_ncand, s_eq;
  const int q = blockIdx.x, t = pos ? *pos + q : first + q, n = (t + 1) / 4;
  const int tid = threadIdx.x;
  if (n <= g_index_budget_d) {
    for (int i = tid; i < g_index_budget_d; i += 256)
      selected[(size_t)q * g_index_budget_d + i] = i < n ? i : -1;
    return;
  }
  cap = min(cap, ISEL_CAP);
  const ST* row = scores + (size_t)q * stride;
  for (int i = tid; i < ISEL_BINS; i += 256) big[i] = 0;
  if (tid == 0) s_nsel = s_ncand = s_eq = 0;
  __syncthreads();
  // ---- pass 1: top-13-bit histogram (bit 31 is 0 -> 8192 bins)
  if constexpr (isel_is_h16<ST>::value) {
    // f16 向量化读（顺序无关的直方图计数）
    IselH16Row R;
    R.init(reinterpret_cast<const __half*>(row), n);
    for (int b = tid; b < R.lead; b += 256)
      atomicAdd(&big[isel_bin(isel_bits(R.rp[b]))], 1u);
    const uint4* rv = R.vec();
    for (int c0 = tid; c0 < R.nv; c0 += 256 * 2) {
      unsigned bits[16];
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (c0 + 256 * k < R.nv) isel_h16x8_bits(rv[c0 + 256 * k], bits + 8 * k);
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (c0 + 256 * k < R.nv)
#pragma unroll
          for (int j = 0; j < 8; ++j)
            atomicAdd(&big[isel_bin(bits[8 * k + j])], 1u);
    }
    for (int b = R.tail0() + tid; b < n; b += 256)
      atomicAdd(&big[isel_bin(isel_bits(R.rp[b]))], 1u);
  } else {
  // 8 loads in flight per thread before the LDS atomics (latency bound)
  for (int b0 = tid; b0 < n; b0 += 256 * 8) {
    unsigned v[8];
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = b0 + 256 * k < n ? isel_bits(row[b0 + 256 * k]) : 0u;
#pragma unroll
    for (int k = 0; k < 8; k++)
      if (b0 + 256 * k < n) atomicAdd(&big[isel_bin(v[k])], 1u);
  }
  }
  __syncthreads();
  isel_find_desc<ISEL_BINS / 256>(big, g_index_budget_d, sh, wsum);
  const int cnt_gt = sh[0];
  const unsigned T = (unsigned)sh[1];
  const int ncand = (int)big[T];
  __syncthreads();  // everyone has big[T] before the candidates overwrite big
  if (ncand > cap) {
    // ---- fallback: exact streaming radix over the remaining 18 bits
    // (bits 17..10, 9..2, 1..0), then one ascending emit scan (as
    // k_index_select_stream).
    unsigned prefix = T;
    int K = g_index_budget_d - cnt_gt, cgt = cnt_gt;
    const int shifts[3] = {10, 2, 0}, widths[3] = {8, 8, 2};
#pragma unroll 1
    for (int p = 0; p < 3; p++) {
      const int shift = shifts[p], wdt = widths[p];
      h256[tid] = 0;
      __syncthreads();
      for (int b = tid; b < n; b += 256) {
        const unsigned bits = isel_bits(row[b]);
        if ((p == 0 ? isel_bin(bits) : bits >> (shift + wdt)) == prefix)
          atomicAdd(&h256[(bits >> shift) & ((1u << wdt) - 1u)], 1u);
      }
      __syncthreads();
      isel_find_desc<1>(h256, K, sh, wsum);
      K -= sh[0];
      cgt += sh[0];
      prefix = (prefix << wdt) | (unsigned)sh[1];
      __syncthreads();
    }
    const unsigned sstar = prefix;
    const int need = g_index_budget_d - cgt;
    int outbase = 0, eqbase = 0;
    const int lane = tid % warpSize, w = tid / warpSize, nw = 256 / warpSize;
#pragma unroll 1
    for (int c0 = 0; c0 < n; c0 += 256) {
      const int b = c0 + tid;
      unsigned bits = b < n ? isel_bits(row[b]) : 0u;
      bool gt = b < n && bits > sstar;
      bool eq = b < n && bits == sstar;
      unsigned long long bal_eq = __ballot_sync(~0ull, eq);
      int eq_pre = __popcll(bal_eq & (lane ? (~0ull) >> (64 - lane) : 0ull));
      if (lane == 0) shr_eq[w] = __popcll(bal_eq);
      __syncthreads();
      int eq_woff = 0;
      for (int i = 0; i < nw; i++) eq_woff += i < w ? (int)shr_eq[i] : 0;
      bool pick = gt || (eq && eqbase + eq_woff + eq_pre < need);
      unsigned long long bal_sel = __ballot_sync(~0ull, pick);
      if (lane == 0) shr_cnt[w] = __popcll(bal_sel);
      __syncthreads();
      int woff = 0, wtot = 0, eqtot = 0;
      for (int i = 0; i < nw; i++) {
        int c = (int)shr_cnt[i];
        woff += i < w ? c : 0;
        wtot += c;
        eqtot += (int)shr_eq[i];
      }
      if (pick)
        selected[(size_t)q * g_index_budget_d + outbase + woff +
                 __popcll(bal_sel & (lane ? (~0ull) >> (64 - lane) : 0ull))] = b;
      outbase += wtot;
      eqbase = min(eqbase + eqtot, need);
      __syncthreads();
    }
    return;
  }
  // ---- pass 2: definite ids (bin > T) + candidates (bin == T)
  unsigned* cbits = big;
  int* cid = reinterpret_cast<int*>(big + ISEL_CAP);
  if constexpr (isel_is_h16<ST>::value) {
    // f16 向量化读（atomic 位置发射，顺序无关；最终 bitonic sort 定序）
    IselH16Row R;
    R.init(reinterpret_cast<const __half*>(row), n);
    auto emit = [&](int b, unsigned v) {
      const unsigned bin = isel_bin(v);
      if (bin > T) {
        sel[atomicAdd(&s_nsel, 1)] = b;
      } else if (bin == T) {
        const int i = atomicAdd(&s_ncand, 1);
        cbits[i] = v;
        cid[i] = b;
      }
    };
    for (int b = tid; b < R.lead; b += 256) emit(b, isel_bits(R.rp[b]));
    const uint4* rv = R.vec();
    for (int c = tid; c < R.nv; c += 256) {
      unsigned bits[8];
      isel_h16x8_bits(rv[c], bits);
      const int b0 = R.lead + (c << 3);
#pragma unroll
      for (int j = 0; j < 8; ++j) emit(b0 + j, bits[j]);
    }
    for (int b = R.tail0() + tid; b < n; b += 256) emit(b, isel_bits(R.rp[b]));
  } else
  for (int b0 = tid; b0 < n; b0 += 256 * 8) {
    unsigned v[8];
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = b0 + 256 * k < n ? isel_bits(row[b0 + 256 * k]) : 0u;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int b = b0 + 256 * k;
      const unsigned bin = isel_bin(v[k]);
      if (b >= n) continue;
      if (bin > T) {
        sel[atomicAdd(&s_nsel, 1)] = b;
      } else if (bin == T) {
        const int i = atomicAdd(&s_ncand, 1);
        cbits[i] = v[k];
        cid[i] = b;
      }
    }
  }
  __syncthreads();
  // ---- exact s* among the candidates
  int gt2;
  const unsigned sstar = isel_kth(
      ncand, g_index_budget_d - cnt_gt, [&](int i, unsigned& k) { k = cbits[i]; return true; },
      h256, sh, wsum, gt2);
  const int need = g_index_budget_d - cnt_gt - gt2;  // >= 1 slots for ties at s*
  for (int i = tid; i < ncand; i += 256)
    if (cbits[i] == sstar) atomicAdd(&s_eq, 1);
  __syncthreads();
  const int E = s_eq;
  unsigned idk = 0u;  // eq ids with ~id >= idk are taken (all when E == need)
  if (E > need) {
    int g;
    idk = isel_kth(
        ncand, need,
        [&](int i, unsigned& k) { k = ~(unsigned)cid[i]; return cbits[i] == sstar; },
        h256, sh, wsum, g);
  }
  for (int i = tid; i < ncand; i += 256) {
    const unsigned bits = cbits[i];
    if (bits > sstar || (bits == sstar && ~(unsigned)cid[i] >= idk))
      sel[atomicAdd(&s_nsel, 1)] = cid[i];
  }
  __syncthreads();
  // ---- ascending ids: bitonic sort of the selected (distinct) ids
#pragma unroll 1
  for (int k = 2; k <= g_index_budget_d; k <<= 1) {
#pragma unroll 1
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int c = tid; c < g_index_budget_d / 2; c += 256) {
        const int i = (c / j) * 2 * j + (c % j), p = i + j;
        const int a = sel[i], b = sel[p];
        if ((a > b) == ((i & k) == 0)) {
          sel[i] = b;
          sel[p] = a;
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < g_index_budget_d; i += 256)
    selected[(size_t)q * g_index_budget_d + i] = sel[i];
}

// k_index_select_p1: P=1 专用的单内核精确 top-K（ceil_probe 版）——
// n<=budget 直接恒等；n<=8192 走 LDS 直方图三遍收束；更大走 ISEL 直方图 +
// 候选 + 位排序兜底。输出与 k_index_select_2p 逐位一致（探针 10K/43.5K
// ABBA diff=0）。与 2p 的区别：单 launch、一次全局读，省一遍往返。
__global__ __launch_bounds__(256) void k_index_select_p1(
    const float* __restrict__ row, int* __restrict__ selected,
    const int* __restrict__ pos, const float* __restrict__ tmax16 = nullptr) {
  __shared__ unsigned big[ISEL_BINS];
  __shared__ int sel[INDEX_BUDGET];
  __shared__ unsigned h256[256];
  __shared__ unsigned wsum[8];
  __shared__ unsigned shr_cnt[8], shr_eq[8];
  __shared__ int sh[2];
  __shared__ int s_nsel, s_ncand, s_eq;

  const int t = *pos, n = (t + 1) / 4;
  const int tid = threadIdx.x;
  if (n <= g_index_budget_d) {
    for (int i = tid; i < g_index_budget_d; i += 256)
      selected[i] = i < n ? i : -1;
    return;
  }
  if (tmax16 && n > 8192 && ((n + 15) >> 4) > g_index_budget_d) {
    // Exact pigeonhole pruning via 16-block group maxima (BF16 upper-16b bound):
    // scans ng = ceil(n/16) floats (16x smaller) to find m_cut <= s*, then only
    // visits surviving 16-block groups in `row`. Bitwise-identical to full scan;
    // falls through to full scan if pathological ties overflow LDS caps.
    constexpr int TCAP = 2048;
    constexpr int CCAP = 3072;  // 2048 + 3072 + 3072 == 8192 == ISEL_BINS
    const int ng = (n + 15) >> 4;
    int* tg_list = reinterpret_cast<int*>(big);
    unsigned* cbits = big + TCAP;
    int* cid = reinterpret_cast<int*>(big + TCAP + CCAP);

    h256[tid] = 0;
    if (tid == 0) s_nsel = s_ncand = s_eq = 0;
    __syncthreads();
    for (int g = tid; g < ng; g += 256)
      atomicAdd(&h256[isel_bits(tmax16[g]) >> 24], 1u);
    __syncthreads();
    isel_find_desc<1>(h256, g_index_budget_d, sh, wsum);
    const int gt_hi = sh[0];
    const unsigned m_hi = (unsigned)sh[1];
    h256[tid] = 0;
    __syncthreads();
    for (int g = tid; g < ng; g += 256) {
      const unsigned bits = isel_bits(tmax16[g]);
      if ((bits >> 24) == m_hi) atomicAdd(&h256[(bits >> 16) & 0xFFu], 1u);
    }
    __syncthreads();
    isel_find_desc<1>(h256, g_index_budget_d - gt_hi, sh, wsum);
    const unsigned m_cut16 = (m_hi << 8) | (unsigned)sh[1];
    const unsigned m_cut = m_cut16 << 16;
    __syncthreads();

    for (int g = tid; g < ng; g += 256) {
      if ((isel_bits(tmax16[g]) >> 16) >= m_cut16) {
        const int idx = atomicAdd(&s_nsel, 1);
        if (idx < TCAP) tg_list[idx] = g;
      }
    }
    __syncthreads();
    const int ntg = s_nsel;
    if (ntg <= TCAP) {
      const int lane = tid & 31, w = tid >> 5, sub = lane >> 4, cl = lane & 15;
      for (int base_g = 0; base_g < ntg; base_g += 16) {
        const int idx = base_g + w * 2 + sub;
        bool keep = false;
        int b = 0;
        unsigned bits = 0u;
        if (idx < ntg) {
          const int g = tg_list[idx];
          b = (g << 4) + cl;
          if (b < n) {
            bits = isel_bits(row[b]);
            keep = (bits >= m_cut);
          }
        }
        const unsigned mask = (unsigned)__ballot_sync(~0ull, keep);
        if (mask) {
          int base_c = 0;
          if (lane == 0) base_c = atomicAdd(&s_ncand, __popc(mask));
          base_c = __shfl_sync(~0ull, base_c, 0);
          if (keep) {
            const int pos_c = base_c + __popc(mask & ((1u << lane) - 1u));
            if (pos_c < CCAP) {
              cbits[pos_c] = bits;
              cid[pos_c] = b;
            }
          }
        }
      }
      __syncthreads();
      const int nc = s_ncand;
      if (nc <= CCAP && nc >= g_index_budget_d) {
        if (tid == 0) s_nsel = 0;
        __syncthreads();
        int gt2;
        const unsigned sstar = isel_kth(
            nc, g_index_budget_d,
            [&](int i, unsigned& k) { k = cbits[i]; return true; },
            h256, sh, wsum, gt2);
        const int need = g_index_budget_d - gt2;
        for (int i = tid; i < nc; i += 256)
          if (cbits[i] == sstar) atomicAdd(&s_eq, 1);
        __syncthreads();
        const int E = s_eq;
        unsigned idk = 0u;
        if (E > need) {
          int g;
          idk = isel_kth(
              nc, need,
              [&](int i, unsigned& k) { k = ~(unsigned)cid[i]; return cbits[i] == sstar; },
              h256, sh, wsum, g);
        }
        for (int i = tid; i < nc; i += 256) {
          const unsigned bits = cbits[i];
          if (bits > sstar || (bits == sstar && (E <= need || ~(unsigned)cid[i] >= idk)))
            sel[atomicAdd(&s_nsel, 1)] = cid[i];
        }
        __syncthreads();
#pragma unroll 1
        for (int k = 2; k <= g_index_budget_d; k <<= 1) {
#pragma unroll 1
          for (int j = k >> 1; j > 0; j >>= 1) {
            for (int c = tid; c < g_index_budget_d / 2; c += 256) {
              const int i = (c / j) * 2 * j + (c % j), p = i + j;
              const int a = sel[i], b = sel[p];
              if ((a > b) == ((i & k) == 0)) { sel[i] = b; sel[p] = a; }
            }
            __syncthreads();
          }
        }
        for (int i = tid; i < g_index_budget_d; i += 256) selected[i] = sel[i];
        return;
      }
    }
    __syncthreads();
  }
  if (n <= 8192) {
    __shared__ unsigned wh[8][256];
    unsigned* sbuf = big;
    const int w = tid >> 5;
#pragma unroll
    for (int u = 0; u < 8; u++) wh[u][tid] = 0u;
    __syncthreads();
    for (int b = tid; b < n; b += 256) {
      const unsigned bits = __float_as_uint(row[b]);
      sbuf[b] = bits;
      atomicAdd(&wh[w][bits >> 24], 1u);
    }
    __syncthreads();
    h256[tid] = wh[0][tid] + wh[1][tid] + wh[2][tid] + wh[3][tid] +
                wh[4][tid] + wh[5][tid] + wh[6][tid] + wh[7][tid];
    __syncthreads();
    unsigned prefix = 0;
    int K = g_index_budget_d;
    int cntgt = 0;
    for (int p = 0; p < 4; p++) {
      const int shift = (3 - p) * 8;
      if (p) {
#pragma unroll
        for (int u = 0; u < 8; u++) wh[u][tid] = 0u;
        __syncthreads();
        for (int b = tid; b < n; b += 256) {
          const unsigned bits = sbuf[b];
          if ((bits >> (shift + 8)) == prefix)
            atomicAdd(&wh[w][(bits >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        h256[tid] = wh[0][tid] + wh[1][tid] + wh[2][tid] + wh[3][tid] +
                    wh[4][tid] + wh[5][tid] + wh[6][tid] + wh[7][tid];
        __syncthreads();
      }
      isel_find_desc<1>(h256, K, sh, wsum);
      K -= sh[0];
      cntgt += sh[0];
      prefix = (prefix << 8) | (unsigned)sh[1];
      __syncthreads();
    }
    const unsigned sstar = prefix;
    const int need = g_index_budget_d - cntgt;
    int outbase = 0, eqbase = 0;
    const int lane = tid % warpSize, nw = 256 / warpSize;
#pragma unroll 1
    for (int c0 = 0; c0 < n; c0 += 256) {
      const int b = c0 + tid;
      unsigned bits = b < n ? sbuf[b] : 0u;
      bool gt = b < n && bits > sstar;
      bool eq = b < n && bits == sstar;
      unsigned long long bal_eq = __ballot_sync(~0ull, eq);
      int eq_pre = __popcll(bal_eq & (lane ? (~0ull) >> (64 - lane) : 0ull));
      if (lane == 0) shr_eq[w] = __popcll(bal_eq);
      __syncthreads();
      int eq_woff = 0;
      for (int i = 0; i < nw; i++) eq_woff += i < w ? (int)shr_eq[i] : 0;
      bool pick = gt || (eq && eqbase + eq_woff + eq_pre < need);
      unsigned long long bal_sel = __ballot_sync(~0ull, pick);
      if (lane == 0) shr_cnt[w] = __popcll(bal_sel);
      __syncthreads();
      int woff = 0, wtot = 0, eqtot = 0;
      for (int i = 0; i < nw; i++) {
        int c = (int)shr_cnt[i];
        woff += i < w ? c : 0;
        wtot += c;
        eqtot += (int)shr_eq[i];
      }
      if (pick)
        selected[outbase + woff + __popcll(bal_sel & (lane ? (~0ull) >> (64 - lane) : 0ull))] = b;
      outbase += wtot;
      eqbase = min(eqbase + eqtot, need);
      __syncthreads();
    }
    return;
  }

  const int cap = ISEL_CAP;
  for (int i = tid; i < ISEL_BINS; i += 256) big[i] = 0;
  if (tid == 0) s_nsel = s_ncand = s_eq = 0;
  __syncthreads();
  for (int b0 = tid; b0 < n; b0 += 256 * 8) {
    unsigned v[8];
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = b0 + 256 * k < n ? isel_bits(row[b0 + 256 * k]) : 0u;
#pragma unroll
    for (int k = 0; k < 8; k++)
      if (b0 + 256 * k < n) atomicAdd(&big[isel_bin(v[k])], 1u);
  }
  __syncthreads();
  isel_find_desc<ISEL_BINS / 256>(big, g_index_budget_d, sh, wsum);
  const int cnt_gt = sh[0];
  const unsigned T = (unsigned)sh[1];
  const int ncand = (int)big[T];
  __syncthreads();
  if (ncand > cap) {
    unsigned prefix = T;
    int K = g_index_budget_d - cnt_gt, cgt = cnt_gt;
    const int shifts[3] = {10, 2, 0}, widths[3] = {8, 8, 2};
#pragma unroll 1
    for (int p = 0; p < 3; p++) {
      const int shift = shifts[p], wdt = widths[p];
      h256[tid] = 0;
      __syncthreads();
      for (int b = tid; b < n; b += 256) {
        const unsigned bits = isel_bits(row[b]);
        if ((p == 0 ? isel_bin(bits) : bits >> (shift + wdt)) == prefix)
          atomicAdd(&h256[(bits >> shift) & ((1u << wdt) - 1u)], 1u);
      }
      __syncthreads();
      isel_find_desc<1>(h256, K, sh, wsum);
      K -= sh[0];
      cgt += sh[0];
      prefix = (prefix << wdt) | (unsigned)sh[1];
      __syncthreads();
    }
    const unsigned sstar = prefix;
    const int need = g_index_budget_d - cgt;
    int outbase = 0, eqbase = 0;
    const int lane = tid % warpSize, w = tid / warpSize, nw = 256 / warpSize;
#pragma unroll 1
    for (int c0 = 0; c0 < n; c0 += 256) {
      const int b = c0 + tid;
      unsigned bits = b < n ? isel_bits(row[b]) : 0u;
      bool gt = b < n && bits > sstar;
      bool eq = b < n && bits == sstar;
      unsigned long long bal_eq = __ballot_sync(~0ull, eq);
      int eq_pre = __popcll(bal_eq & (lane ? (~0ull) >> (64 - lane) : 0ull));
      if (lane == 0) shr_eq[w] = __popcll(bal_eq);
      __syncthreads();
      int eq_woff = 0;
      for (int i = 0; i < nw; i++) eq_woff += i < w ? (int)shr_eq[i] : 0;
      bool pick = gt || (eq && eqbase + eq_woff + eq_pre < need);
      unsigned long long bal_sel = __ballot_sync(~0ull, pick);
      if (lane == 0) shr_cnt[w] = __popcll(bal_sel);
      __syncthreads();
      int woff = 0, wtot = 0, eqtot = 0;
      for (int i = 0; i < nw; i++) {
        int c = (int)shr_cnt[i];
        woff += i < w ? c : 0;
        wtot += c;
        eqtot += (int)shr_eq[i];
      }
      if (pick)
        selected[outbase + woff + __popcll(bal_sel & (lane ? (~0ull) >> (64 - lane) : 0ull))] = b;
      outbase += wtot;
      eqbase = min(eqbase + eqtot, need);
      __syncthreads();
    }
    return;
  }
  unsigned* cbits = big;
  int* cid = reinterpret_cast<int*>(big + ISEL_CAP);
  for (int b0 = tid; b0 < n; b0 += 256 * 8) {
    unsigned v[8];
#pragma unroll
    for (int k = 0; k < 8; k++) v[k] = b0 + 256 * k < n ? isel_bits(row[b0 + 256 * k]) : 0u;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int b = b0 + 256 * k;
      const unsigned bin = isel_bin(v[k]);
      if (b >= n) continue;
      if (bin > T) sel[atomicAdd(&s_nsel, 1)] = b;
      else if (bin == T) {
        const int i = atomicAdd(&s_ncand, 1);
        cbits[i] = v[k];
        cid[i] = b;
      }
    }
  }
  __syncthreads();
  int gt2;
  const unsigned sstar = isel_kth(
      ncand, g_index_budget_d - cnt_gt, [&](int i, unsigned& k) { k = cbits[i]; return true; },
      h256, sh, wsum, gt2);
  const int need = g_index_budget_d - cnt_gt - gt2;
  for (int i = tid; i < ncand; i += 256)
    if (cbits[i] == sstar) atomicAdd(&s_eq, 1);
  __syncthreads();
  const int E = s_eq;
  unsigned idk = 0u;
  if (E > need) {
    int g;
    idk = isel_kth(
        ncand, need,
        [&](int i, unsigned& k) { k = ~(unsigned)cid[i]; return cbits[i] == sstar; },
        h256, sh, wsum, g);
  }
  for (int i = tid; i < ncand; i += 256) {
    const unsigned bits = cbits[i];
    if (bits > sstar || (bits == sstar && ~(unsigned)cid[i] >= idk))
      sel[atomicAdd(&s_nsel, 1)] = cid[i];
  }
  __syncthreads();
#pragma unroll 1
  for (int k = 2; k <= g_index_budget_d; k <<= 1) {
#pragma unroll 1
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int c = tid; c < g_index_budget_d / 2; c += 256) {
        const int i = (c / j) * 2 * j + (c % j), p = i + j;
        const int a = sel[i], b = sel[p];
        if ((a > b) == ((i & k) == 0)) { sel[i] = b; sel[p] = a; }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < g_index_budget_d; i += 256) selected[i] = sel[i];
}

// ---------------------------------------------------------------------------
// k_index_scores_wmma32<BF16> + k_index_select_tmax:
//   - k_index_scores_wmma32 tiles [32 query tokens (128 head-rows) x 128 keys]
//     with K=32 software-pipelined bank-conflict-free LDS (~20.5 KiB, 2 CTAs/WGP),
//     writing tile-contiguous [nb_blocks][count_pad][128] scores plus coalesced
//     16-key group maxima [count_pad][nb_blocks * 8] inside d_iscores.
//   - Chunking query rows at IB (~96-512) keeps the tiled score buffer (~8-12 MiB)
//     and 16 MiB key table resident in the 32 MiB Infinity Cache (MALL).
//   - k_index_select_tmax finds the 512th-largest 16-key group max m_cut (exact
//     pigeonhole lower bound on s*), prunes ~87% of key groups before touching
//     individual scores, caches surviving candidates in LDS, and resolves exact
//     ties in ascending block-id order (bitwise-identical to k_index_scores_wmma16
//     + k_index_select_rs / k_index_select_2p_half).
__device__ __forceinline__ void idx_lds_sync() {
  __asm__ volatile(
      "s_waitcnt lgkmcnt(0)\n\t"
      "s_barrier" ::
          : "memory");
}

template <bool BF16>
__global__ void __launch_bounds__(256, 2)
k_index_scores_wmma32(const uint16_t* __restrict__ q,
                      const uint16_t* __restrict__ keys,
                      uint16_t* __restrict__ out_tiled,
                      uint16_t* __restrict__ tmax_row,
                      int nb, int count, int first, int count_pad,
                      int tmax_stride) {
  const int bx = (int)blockIdx.x, by = (int)blockIdx.y;
  const int q0 = by * 32, n0 = bx * 128;
  const int q_end = min(q0 + 32, count);
  if (q0 >= count || n0 >= min(nb, (first + q_end) / 4)) return;

  constexpr int LSA = 32 + 8;        // 40 uint16
  constexpr int BREG = 8 * LSA + 8;  // 328 uint16
  __shared__ union {
    struct {
      __align__(16) uint16_t As[128 * LSA];
      __align__(16) uint16_t Bs[16 * BREG];
    } K;
    struct {
      __align__(16) uint16_t OutS[32][128];
      __align__(16) uint16_t TmaxS[32][8];
    } O;
  } smem;

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int wm0 = (w >> 1) * 32, wp0 = (w & 1) * 64;
  const int base_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? base_ : ((base_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((base_ + 4) & 7) : base_);
  uint32_t aoff[2], boff[4];
#pragma unroll
  for (int i = 0; i < 2; i++) aoff[i] = ((wm0 + i * 16 + qrowA) * LSA) * 2;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int pl = wp0 + j * 16 + (lane & 15);
    boff[j] = ((pl >> 3) * BREG + (pl & 7) * LSA) * 2;
  }

  isel_floatx8 acc[2][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) acc[i][j][e] = 0.f;

  auto stage_k32 = [&](uint4 pq0, uint4 pq1, uint4 pk0, uint4 pk1) {
    const int row = tid >> 2, c8 = (tid & 3) * 8;
    *(uint4*)&smem.K.As[row * LSA + c8] = pq0;
    *(uint4*)&smem.K.As[(row + 64) * LSA + c8] = pq1;
    *(uint4*)&smem.K.Bs[(row >> 3) * BREG + (row & 7) * LSA + c8] = pk0;
    *(uint4*)&smem.K.Bs[((row + 64) >> 3) * BREG + ((row + 64) & 7) * LSA + c8] = pk1;
  };
  auto fetch_k32 = [&](int ks, uint4& pq0, uint4& pq1, uint4& pk0, uint4& pk1) {
    const int row = tid >> 2, c8 = ks + (tid & 3) * 8;
    pq0 = (q0 + (row >> 2) < count)
              ? *(const uint4*)(q + (size_t)(q0 * 4 + row) * 128 + c8)
              : make_uint4(0, 0, 0, 0);
    pq1 = (q0 + ((row + 64) >> 2) < count)
              ? *(const uint4*)(q + (size_t)(q0 * 4 + row + 64) * 128 + c8)
              : make_uint4(0, 0, 0, 0);
    pk0 = (n0 + row < nb)
              ? *(const uint4*)(keys + (size_t)(n0 + row) * 128 + c8)
              : make_uint4(0, 0, 0, 0);
    pk1 = (n0 + row + 64 < nb)
              ? *(const uint4*)(keys + (size_t)(n0 + row + 64) * 128 + c8)
              : make_uint4(0, 0, 0, 0);
  };

  uint4 pq0, pq1, pk0, pk1;
  fetch_k32(0, pq0, pq1, pk0, pk1);
#pragma unroll
  for (int s = 0; s < 4; s++) {
    stage_k32(pq0, pq1, pk0, pk1);
    idx_lds_sync();
    if (s < 3) fetch_k32((s + 1) * 32, pq0, pq1, pk0, pk1);
#pragma unroll
    for (int kh = 0; kh < 2; kh++) {
      isel_shortx16 af[2], bf[4];
#pragma unroll
      for (int i = 0; i < 2; i++)
        af[i] = isel_ld16(
            (const uint16_t*)((const char*)&smem.K.As[0] + aoff[i] + kh * 32));
#pragma unroll
      for (int j = 0; j < 4; j++)
        bf[j] = isel_ld16(
            (const uint16_t*)((const char*)&smem.K.Bs[0] + boff[j] + kh * 32));
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) {
          if constexpr (BF16)
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                af[i], bf[j], acc[i][j]);
          else
            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                af[i], bf[j], acc[i][j]);
        }
    }
    if (s < 3) idx_lds_sync();
  }

  idx_lds_sync();
  const int cl = lane & 15, hhalf = lane >> 4;
#pragma unroll
  for (int i = 0; i < 2; i++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        s0 += fmaxf(0.f, acc[i][j][e]);
        s1 += fmaxf(0.f, acc[i][j][4 + e]);
      }
      const uint16_t h0 = BF16 ? isel_f2bf(s0 * 0.08838834764831845f)
                               : isel_f2h(s0 * 0.08838834764831845f);
      const uint16_t h1 = BF16 ? isel_f2bf(s1 * 0.08838834764831845f)
                               : isel_f2h(s1 * 0.08838834764831845f);
      const int tok0 = (wm0 >> 2) + i * 4 + hhalf * 2;
      const int col = wp0 + j * 16 + cl;
      smem.O.OutS[tok0][col] = h0;
      smem.O.OutS[tok0 + 1][col] = h1;
      const int g0_abs = q0 + tok0, g1_abs = g0_abs + 1;
      const int lim0 = min(nb, (first + g0_abs + 1) / 4);
      const int lim1 = min(nb, (first + g1_abs + 1) / 4);
      unsigned m0 = (g0_abs < count && n0 + col < lim0) ? (unsigned)h0 : 0u;
      unsigned m1 = (g1_abs < count && n0 + col < lim1) ? (unsigned)h1 : 0u;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        m0 = max(m0, __shfl_xor_sync(~0ull, m0, o));
        m1 = max(m1, __shfl_xor_sync(~0ull, m1, o));
      }
      if (cl == 0) {
        const int g_loc = (wp0 >> 4) + j;
        smem.O.TmaxS[tok0][g_loc] = (uint16_t)m0;
        smem.O.TmaxS[tok0 + 1][g_loc] = (uint16_t)m1;
      }
    }
  }
  idx_lds_sync();
  uint16_t* dst_base = out_tiled + ((size_t)bx * count_pad + q0) * 128;
  const uint4* src4 = reinterpret_cast<const uint4*>(&smem.O.OutS[0][0]);
  uint4* dst4 = reinterpret_cast<uint4*>(dst_base);
  dst4[tid] = src4[tid];
  dst4[tid + 256] = src4[tid + 256];
  if (tid < 32 && q0 + tid < count) {
    *(uint4*)(tmax_row + (size_t)(q0 + tid) * tmax_stride + (bx << 3)) =
        *(const uint4*)(&smem.O.TmaxS[tid][0]);
  }
}

__global__ void __launch_bounds__(256, 2)
k_index_select_tmax(const uint16_t* __restrict__ out_tiled,
                    const uint16_t* __restrict__ tmax_row,
                    int nb, int count_pad, int tmax_stride,
                    int* __restrict__ selected, int first) {
  constexpr int TCAP = 1536;
  constexpr int CCAP = 2560;
  __shared__ int tg_list[TCAP];
  __shared__ int cand_id[CCAP];
  __shared__ uint16_t cand_sc[CCAP];
  __shared__ int sel[512];
  __shared__ unsigned h256[256];
  __shared__ unsigned wsum[8];
  __shared__ int sh[2];
  __shared__ int s_ntg, s_ncand, s_nsel;

  const int q = (int)blockIdx.x;
  const int n = min(nb, (first + q + 1) / 4);
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (n <= 512) {
    for (int i = tid; i < 512; i += 256)
      selected[(size_t)q * 512 + i] = i < n ? i : -1;
    return;
  }

  const int ng_q = (n + 15) >> 4;
  const uint16_t* trow = tmax_row + (size_t)q * tmax_stride;
  unsigned m_cut = 0u;
  int ntg = ng_q;
  bool use_list = false;

  if (ng_q <= 512) {
    for (int tg = tid; tg < ng_q; tg += 256) tg_list[tg] = tg;
    use_list = true;
    __syncthreads();
  } else {
    h256[tid] = 0;
    if (tid == 0) s_ntg = 0;
    __syncthreads();
    const int nv = ng_q >> 3;
    const uint4* tv = reinterpret_cast<const uint4*>(trow);
    for (int v = tid; v < nv; v += 256) {
      const uint4 u = tv[v];
      const uint16_t m[8] = {
          (uint16_t)(u.x & 0xFFFFu), (uint16_t)(u.x >> 16),
          (uint16_t)(u.y & 0xFFFFu), (uint16_t)(u.y >> 16),
          (uint16_t)(u.z & 0xFFFFu), (uint16_t)(u.z >> 16),
          (uint16_t)(u.w & 0xFFFFu), (uint16_t)(u.w >> 16)};
#pragma unroll
      for (int k = 0; k < 8; k++) atomicAdd(&h256[m[k] >> 8], 1u);
    }
    for (int tg = (nv << 3) + tid; tg < ng_q; tg += 256)
      atomicAdd(&h256[trow[tg] >> 8], 1u);
    __syncthreads();
    isel_find_desc<1>(h256, 512, sh, wsum);
    const int gt_mhi = sh[0];
    const unsigned m_hi = (unsigned)sh[1];
    h256[tid] = 0;
    __syncthreads();
    for (int v = tid; v < nv; v += 256) {
      const uint4 u = tv[v];
      const uint16_t m[8] = {
          (uint16_t)(u.x & 0xFFFFu), (uint16_t)(u.x >> 16),
          (uint16_t)(u.y & 0xFFFFu), (uint16_t)(u.y >> 16),
          (uint16_t)(u.z & 0xFFFFu), (uint16_t)(u.z >> 16),
          (uint16_t)(u.w & 0xFFFFu), (uint16_t)(u.w >> 16)};
#pragma unroll
      for (int k = 0; k < 8; k++)
        if ((m[k] >> 8) == m_hi) atomicAdd(&h256[m[k] & 0xFFu], 1u);
    }
    for (int tg = (nv << 3) + tid; tg < ng_q; tg += 256) {
      const unsigned mx = trow[tg];
      if ((mx >> 8) == m_hi) atomicAdd(&h256[mx & 0xFFu], 1u);
    }
    __syncthreads();
    isel_find_desc<1>(h256, 512 - gt_mhi, sh, wsum);
    m_cut = (m_hi << 8) | (unsigned)sh[1];
    __syncthreads();

    for (int v = tid; v < nv; v += 256) {
      const uint4 u = tv[v];
      const uint16_t m[8] = {
          (uint16_t)(u.x & 0xFFFFu), (uint16_t)(u.x >> 16),
          (uint16_t)(u.y & 0xFFFFu), (uint16_t)(u.y >> 16),
          (uint16_t)(u.z & 0xFFFFu), (uint16_t)(u.z >> 16),
          (uint16_t)(u.w & 0xFFFFu), (uint16_t)(u.w >> 16)};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        if (m[k] >= m_cut) {
          const int idx = atomicAdd(&s_ntg, 1);
          if (idx < TCAP) tg_list[idx] = (v << 3) + k;
        }
      }
    }
    for (int tg = (nv << 3) + tid; tg < ng_q; tg += 256) {
      if (trow[tg] >= m_cut) {
        const int idx = atomicAdd(&s_ntg, 1);
        if (idx < TCAP) tg_list[idx] = tg;
      }
    }
    __syncthreads();
    ntg = s_ntg;
    use_list = (ntg <= TCAP);
  }

  const int sub = lane >> 4, cl = lane & 15;
  h256[tid] = 0;
  if (tid == 0) {
    s_ncand = 0;
    s_nsel = 0;
  }
  __syncthreads();

  if (use_list) {
    for (int base_g = 0; base_g < ntg; base_g += 16) {
      const int idx = base_g + w * 2 + sub;
      bool keep = false;
      int b = 0;
      unsigned hb = 0;
      if (idx < ntg) {
        const int tg = tg_list[idx];
        b = (tg << 4) + cl;
        if (b < n) {
          hb = out_tiled[((size_t)(tg >> 3) * count_pad + q) * 128 +
                         (tg & 7) * 16 + cl];
          keep = (hb >= m_cut);
        }
      }
      const unsigned mask = (unsigned)__ballot_sync(~0ull, keep);
      if (mask) {
        int base_c = 0;
        if (lane == 0) base_c = atomicAdd(&s_ncand, __popc(mask));
        base_c = __shfl_sync(~0ull, base_c, 0);
        if (keep) {
          atomicAdd(&h256[hb >> 8], 1u);
          const int pos = base_c + __popc(mask & ((1u << lane) - 1u));
          if (pos < CCAP) {
            cand_sc[pos] = (uint16_t)hb;
            cand_id[pos] = b;
          }
        }
      }
    }
    __syncthreads();
  }

  const int nc = s_ncand;
  if (use_list && nc <= CCAP) {
    isel_find_desc<1>(h256, 512, sh, wsum);
    const int gt_hi = sh[0];
    const unsigned hi_s = (unsigned)sh[1];
    h256[tid] = 0;
    __syncthreads();
    for (int i = tid; i < nc; i += 256) {
      const unsigned hb = cand_sc[i];
      if ((hb >> 8) == hi_s) atomicAdd(&h256[hb & 0xFFu], 1u);
    }
    __syncthreads();
    isel_find_desc<1>(h256, 512 - gt_hi, sh, wsum);
    const int cnt_gt = gt_hi + sh[0];
    const unsigned lo_s = (unsigned)sh[1];
    const unsigned sstar = (hi_s << 8) | lo_s;
    const int need = 512 - cnt_gt;
    const int eq_cnt = (int)h256[lo_s];
    __syncthreads();

    unsigned idk = 0u;
    if (eq_cnt > need) {
      int g;
      idk = isel_kth(
          nc, need,
          [&](int i, unsigned& k) {
            k = ~(unsigned)cand_id[i];
            return cand_sc[i] == sstar;
          },
          h256, sh, wsum, g);
    }
    for (int i = tid; i < nc; i += 256) {
      const unsigned hb = cand_sc[i];
      if (hb > sstar ||
          (hb == sstar && (eq_cnt <= need || ~(unsigned)cand_id[i] >= idk)))
        sel[atomicAdd(&s_nsel, 1)] = cand_id[i];
    }
    __syncthreads();
  } else {
    const int total_g = use_list ? ntg : ng_q;
    auto visit = [&](auto fn) {
      for (int base_g = 0; base_g < total_g; base_g += 16) {
        const int idx = base_g + w * 2 + sub;
        if (idx < total_g) {
          const int tg = use_list ? tg_list[idx] : idx;
          const int b = (tg << 4) + cl;
          if (b < n) {
            const unsigned hb =
                out_tiled[((size_t)(tg >> 3) * count_pad + q) * 128 +
                          (tg & 7) * 16 + cl];
            fn(b, hb);
          }
        }
      }
    };
    if (!use_list) {
      visit([&](int, unsigned hb) {
        if (hb >= m_cut) atomicAdd(&h256[hb >> 8], 1u);
      });
      __syncthreads();
    }
    isel_find_desc<1>(h256, 512, sh, wsum);
    const int gt_hi = sh[0];
    const unsigned hi_s = (unsigned)sh[1];
    h256[tid] = 0;
    __syncthreads();
    visit([&](int, unsigned hb) {
      if (hb >= m_cut && (hb >> 8) == hi_s) atomicAdd(&h256[hb & 0xFFu], 1u);
    });
    __syncthreads();
    isel_find_desc<1>(h256, 512 - gt_hi, sh, wsum);
    const int cnt_gt = gt_hi + sh[0];
    const unsigned lo_s = (unsigned)sh[1];
    const unsigned sstar = (hi_s << 8) | lo_s;
    const int need = 512 - cnt_gt;
    const int eq_cnt = (int)h256[lo_s];
    __syncthreads();

    unsigned idk = 0u;
    if (eq_cnt > need) {
      int K_id = need;
      unsigned prefix = 0u;
#pragma unroll 1
      for (int p = 0; p < 4; p++) {
        const int shift = 24 - 8 * p;
        h256[tid] = 0;
        __syncthreads();
        visit([&](int b, unsigned hb) {
          if (hb == sstar) {
            const unsigned key = ~(unsigned)b;
            if (p == 0 || (key >> (shift + 8)) == prefix)
              atomicAdd(&h256[(key >> shift) & 0xFFu], 1u);
          }
        });
        __syncthreads();
        isel_find_desc<1>(h256, K_id, sh, wsum);
        K_id -= sh[0];
        prefix = (prefix << 8) | (unsigned)sh[1];
        __syncthreads();
      }
      idk = prefix;
    }
    visit([&](int b, unsigned hb) {
      if (hb > sstar || (hb == sstar && (eq_cnt <= need || ~(unsigned)b >= idk)))
        sel[atomicAdd(&s_nsel, 1)] = b;
    });
    __syncthreads();
  }

#pragma unroll 1
  for (int k = 2; k <= 512; k <<= 1) {
#pragma unroll 1
    for (int j = k >> 1; j > 0; j >>= 1) {
      for (int c = tid; c < 256; c += 256) {
        const int i = (c / j) * 2 * j + (c % j), p = i + j;
        const int a = sel[i], b = sel[p];
        if ((a > b) == ((i & k) == 0)) {
          sel[i] = b;
          sel[p] = a;
        }
      }
      __syncthreads();
    }
  }
  for (int i = tid; i < 512; i += 256) selected[(size_t)q * 512 + i] = sel[i];
}

// ---------------------------------------------------------------------------
// k_index_scores_wmma32_q8: 8-bit (q8_128) iu8-WMMA replacement for
// k_index_scores_wmma32<false>.
//   - Same [32 query tokens (128 head-rows) x 128 keys] CTA tile and exact
//     same output layout ([nb_blocks][count_pad][128] f16 scores + [count][nb_blocks*8]
//     16-key group maxima) for seamless reuse of k_index_select_tmax.
//   - Uses v_wmma_i32_16x16x16_iu8_w32 (53.7 TOPS on gfx1151 == f16 WMMA),
//     halving key/query bandwidth and staging K=64 per stage (2 stages instead
//     of 4) in the same bank-conflict-free 80B-stride LDS geometry.
//   - Integer dot products are exact and order-independent, matching
//     k_index_scores_p1_q8 / k_index_scores_vg_q8 before f16 score rounding.
typedef int isel_i32x4 __attribute__((ext_vector_type(4)));
typedef int isel_i32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ isel_i32x4 isel_ld16_i8(const int8_t* p) {
  isel_i32x4 v;
  const uint4 u = *reinterpret_cast<const uint4*>(p);
  memcpy(&v, &u, 16);
  return v;
}

// Top-1024 preserves the VG path's FP32 ranking. Write row-major scores
// directly for the exact radix selectors, without an intermediate half conversion.
template <class Score>
__global__ void __launch_bounds__(256, 2)
k_index_scores_wmma32_q8(const int8_t* __restrict__ q8,
                         const float* __restrict__ qs,
                         const int8_t* __restrict__ keys8,
                         const float* __restrict__ ks,
                         Score* __restrict__ out_tiled,
                         uint16_t* __restrict__ tmax_row,
                         int nb, int count, int first, int count_pad,
                         int tmax_stride) {
  const int bx = (int)blockIdx.x, by = (int)blockIdx.y;
  const int q0 = by * 32, n0 = bx * 128;
  const int q_end = min(q0 + 32, count);
  if (q0 >= count || n0 >= min(nb, (first + q_end) / 4)) return;

  constexpr int LSA = 64 + 16;        // 80 bytes (64 int8 + 16B bank pad)
  constexpr int BREG = 8 * LSA + 16;  // 656 bytes (matches FP16 wmma32 bank geometry)
  __shared__ struct {
    union {
      struct {
        __align__(16) int8_t As[128 * LSA];
        __align__(16) int8_t Bs[16 * BREG];
      } K;
      struct {
        __align__(16) uint16_t OutS[32][128];
        __align__(16) uint16_t TmaxS[32][8];
      } O;
    } u;
    float Qs_sc[128];
    float Ks_sc[128];
  } smem;

  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  if (tid < 128) {
    smem.Qs_sc[tid] = (q0 + (tid >> 2) < count) ? qs[(size_t)q0 * 4 + tid] : 0.f;
    smem.Ks_sc[tid] = (n0 + tid < nb) ? ks[n0 + tid] : 0.f;
  }

  const int wm0 = (w >> 1) * 32, wp0 = (w & 1) * 64;
  const int base_ = lane >> 1;
  const int qrowA = (lane & 1) ? ((lane & 16) ? base_ : ((base_ + 4) & 7))
                               : ((lane & 16) ? 8 + ((base_ + 4) & 7) : base_);
  uint32_t aoff[2], boff[4];
#pragma unroll
  for (int i = 0; i < 2; i++) aoff[i] = (uint32_t)((wm0 + i * 16 + qrowA) * LSA);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int pl = wp0 + j * 16 + (lane & 15);
    boff[j] = (uint32_t)((pl >> 3) * BREG + (pl & 7) * LSA);
  }

  isel_i32x8 acc[2][4];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int e = 0; e < 8; e++) acc[i][j][e] = 0;

  auto stage_k64 = [&](uint4 pq0, uint4 pq1, uint4 pk0, uint4 pk1) {
    const int row = tid >> 2, c16 = (tid & 3) * 16;
    *reinterpret_cast<uint4*>(&smem.u.K.As[row * LSA + c16]) = pq0;
    *reinterpret_cast<uint4*>(&smem.u.K.As[(row + 64) * LSA + c16]) = pq1;
    *reinterpret_cast<uint4*>(&smem.u.K.Bs[(row >> 3) * BREG + (row & 7) * LSA + c16]) = pk0;
    *reinterpret_cast<uint4*>(&smem.u.K.Bs[((row + 64) >> 3) * BREG + ((row + 64) & 7) * LSA + c16]) = pk1;
  };
  auto fetch_k64 = [&](int ks_off, uint4& pq0, uint4& pq1, uint4& pk0, uint4& pk1) {
    const int row = tid >> 2, c16 = ks_off + (tid & 3) * 16;
    pq0 = (q0 + (row >> 2) < count)
              ? *reinterpret_cast<const uint4*>(q8 + (size_t)(q0 * 4 + row) * 128 + c16)
              : make_uint4(0, 0, 0, 0);
    pq1 = (q0 + ((row + 64) >> 2) < count)
              ? *reinterpret_cast<const uint4*>(q8 + (size_t)(q0 * 4 + row + 64) * 128 + c16)
              : make_uint4(0, 0, 0, 0);
    pk0 = (n0 + row < nb)
              ? *reinterpret_cast<const uint4*>(keys8 + (size_t)(n0 + row) * 128 + c16)
              : make_uint4(0, 0, 0, 0);
    pk1 = (n0 + row + 64 < nb)
              ? *reinterpret_cast<const uint4*>(keys8 + (size_t)(n0 + row + 64) * 128 + c16)
              : make_uint4(0, 0, 0, 0);
  };

  uint4 pq0, pq1, pk0, pk1;
  fetch_k64(0, pq0, pq1, pk0, pk1);
#pragma unroll
  for (int s = 0; s < 2; s++) {
    stage_k64(pq0, pq1, pk0, pk1);
    idx_lds_sync();
    if (s == 0) fetch_k64(64, pq0, pq1, pk0, pk1);
#pragma unroll
    for (int kh = 0; kh < 4; kh++) {
      isel_i32x4 af[2], bf[4];
#pragma unroll
      for (int i = 0; i < 2; i++)
        af[i] = isel_ld16_i8(&smem.u.K.As[0] + aoff[i] + kh * 16);
#pragma unroll
      for (int j = 0; j < 4; j++)
        bf[j] = isel_ld16_i8(&smem.u.K.Bs[0] + boff[j] + kh * 16);
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
          acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
              true, af[i], true, bf[j], acc[i][j], false);
    }
    if (s == 0) idx_lds_sync();
  }

  idx_lds_sync();
  const int cl = lane & 15, hhalf = lane >> 4;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    const int r0 = wm0 + i * 16 + hhalf * 8;
    const float qs0 = smem.Qs_sc[r0 + 0], qs1 = smem.Qs_sc[r0 + 1],
                qs2 = smem.Qs_sc[r0 + 2], qs3 = smem.Qs_sc[r0 + 3];
    const float qs4 = smem.Qs_sc[r0 + 4], qs5 = smem.Qs_sc[r0 + 5],
                qs6 = smem.Qs_sc[r0 + 6], qs7 = smem.Qs_sc[r0 + 7];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int col = wp0 + j * 16 + cl;
      const float ksc = smem.Ks_sc[col];
      float s0 = fmaxf(0.f, (float)acc[i][j][0] * (qs0 * ksc)) +
                 fmaxf(0.f, (float)acc[i][j][1] * (qs1 * ksc)) +
                 fmaxf(0.f, (float)acc[i][j][2] * (qs2 * ksc)) +
                 fmaxf(0.f, (float)acc[i][j][3] * (qs3 * ksc));
      float s1 = fmaxf(0.f, (float)acc[i][j][4] * (qs4 * ksc)) +
                 fmaxf(0.f, (float)acc[i][j][5] * (qs5 * ksc)) +
                 fmaxf(0.f, (float)acc[i][j][6] * (qs6 * ksc)) +
                 fmaxf(0.f, (float)acc[i][j][7] * (qs7 * ksc));
      const int tok0 = (wm0 >> 2) + i * 4 + hhalf * 2;
      if constexpr (sizeof(Score) == sizeof(float)) {
        const int row = q0 + tok0;
        if (row < count && n0 + col < nb)
          out_tiled[(size_t)row * nb + n0 + col] = s0 * 0.08838834764831845f;
        if (row + 1 < count && n0 + col < nb)
          out_tiled[(size_t)(row + 1) * nb + n0 + col] = s1 * 0.08838834764831845f;
        continue;
      }
      const uint16_t h0 = isel_f2h(s0 * 0.08838834764831845f);
      const uint16_t h1 = isel_f2h(s1 * 0.08838834764831845f);
      smem.u.O.OutS[tok0][col] = h0;
      smem.u.O.OutS[tok0 + 1][col] = h1;
      const int g0_abs = q0 + tok0, g1_abs = g0_abs + 1;
      const int lim0 = min(nb, (first + g0_abs + 1) / 4);
      const int lim1 = min(nb, (first + g1_abs + 1) / 4);
      unsigned m0 = (g0_abs < count && n0 + col < lim0) ? (unsigned)h0 : 0u;
      unsigned m1 = (g1_abs < count && n0 + col < lim1) ? (unsigned)h1 : 0u;
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) {
        m0 = max(m0, __shfl_xor_sync(~0ull, m0, o));
        m1 = max(m1, __shfl_xor_sync(~0ull, m1, o));
      }
      if (cl == 0) {
        const int g_loc = (wp0 >> 4) + j;
        smem.u.O.TmaxS[tok0][g_loc] = (uint16_t)m0;
        smem.u.O.TmaxS[tok0 + 1][g_loc] = (uint16_t)m1;
      }
    }
  }
  if constexpr (sizeof(Score) == sizeof(uint16_t)) {
    idx_lds_sync();
    uint16_t* dst_base = out_tiled + ((size_t)bx * count_pad + q0) * 128;
    const uint4* src4 = reinterpret_cast<const uint4*>(&smem.u.O.OutS[0][0]);
    uint4* dst4 = reinterpret_cast<uint4*>(dst_base);
    dst4[tid] = src4[tid];
    dst4[tid + 256] = src4[tid + 256];
    if (tid < 32 && q0 + tid < count) {
      *(uint4*)(tmax_row + (size_t)(q0 + tid) * tmax_stride + (bx << 3)) =
          *(const uint4*)(&smem.u.O.TmaxS[tid][0]);
    }
  }
}
