// tu_hgn_v2_ht.hip — Standalone GPU TU for hgn v2 ht GEMV/WMMA, vhc/hcf kernels, and wrappers.
#define QWENOX_SPLIT_TU 1
#include "engine_kernels.h"

#include <stdexcept>

#include "parts/28_kernels_hgn_v2.inc"

// ---- ht GEMV dispatch -------------------------------------------------------

template <int P>
static void ht_gemv_p(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                      uint64_t ys, uint64_t row_off, uint64_t nrows, hipStream_t st) {
  if (row_off % 128) throw std::runtime_error("ht gemv: row_off off the 128 grid");
  const int K = (int)w.cols, ntx = K / 128;
  const int nty = (int)((nrows + 127) / 128);
  const uint8_t* codes = w.data + (row_off / 128) * (uint64_t)ntx * 8192;
  const float* svh = w.svh + row_off;
  int ks = std::max(1, std::min((80 + nty - 1) / nty, ntx));
  static const int ks_cap =
      getenv("QWENOX_HT_KS_CAP") ? atoi(getenv("QWENOX_HT_KS_CAP")) : 0;
  if (ks_cap > 0 && ks > ks_cap) ks = ks_cap;
  while (ks > 1 && (size_t)ks * P * nty * 128 > kHtZs) ks = (ks + 1) / 2;
  const int tpb = (ntx + ks - 1) / ks;
  ks = (ntx + tpb - 1) / tpb;
  const int tpc = std::min(tpb, std::max(1, 24 / P));
  if (ks > 1 && ((size_t)ks * P * nty * 128 > kHtZs || nty > 4096))
    throw std::runtime_error("ht gemv: split-K scratch too small");
  const size_t lds = (size_t)std::max(P * tpc, 8 * P) * 128 * 4;
  const dim3 grid((unsigned)nty, (unsigned)ks);
  if (w.dtype == 26) {
    if (xbf16)
      k_ht_gemv<P, uint16_t, true><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const uint16_t*)x, xs,
                                                           y, ys, nty * 128, K, (int)nrows, tpb,
                                                           tpc, g_ht_zs, g_ht_cnt);
    else
      k_ht_gemv<P, float, true><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const float*)x, xs, y,
                                                        ys, nty * 128, K, (int)nrows, tpb, tpc,
                                                        g_ht_zs, g_ht_cnt);
  } else {
    if (xbf16)
      k_ht_gemv<P, uint16_t, false><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const uint16_t*)x, xs,
                                                            y, ys, nty * 128, K, (int)nrows, tpb,
                                                            tpc, g_ht_zs, g_ht_cnt);
    else
      k_ht_gemv<P, float, false><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const float*)x, xs, y,
                                                         ys, nty * 128, K, (int)nrows, tpb, tpc,
                                                         g_ht_zs, g_ht_cnt);
  }
}
bool ht_gemv_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st) {
  switch (P) {
#define QWENOX_HTG(PP) \
  case PP: ht_gemv_p<PP>(w, x, xbf16, xs, y, ys, row_off, nrows, st); return true;
    QWENOX_HTG(1) QWENOX_HTG(2) QWENOX_HTG(3) QWENOX_HTG(4)
    QWENOX_HTG(5) QWENOX_HTG(6) QWENOX_HTG(7) QWENOX_HTG(8)
#undef QWENOX_HTG
    default:
      return false;
  }
}

// --- dense WMMA ht GEMV (k_ht_wmma), row-invariant for P = 1..48 ------------
template <int NPT>
static void ht_wmma_p(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                      uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st) {
  if (row_off % 128) throw std::runtime_error("ht wmma: row_off off the 128 grid");
  const int K = (int)w.cols, ntx = K / 128;
  const int nty = (int)((nrows + 127) / 128);
  const uint8_t* codes = w.data + (row_off / 128) * (uint64_t)ntx * 8192;
  const float* svh = w.svh + row_off;
  int ks, tpb;
  ht_wmma_split(ntx, nty, ks, tpb);
  if (ks > 1 && ((size_t)ks * P * nty * 128 > kHtZs || nty > 4096))
    throw std::runtime_error("ht wmma: split-K scratch too small");
  static const int ldskb = [] {
    const char* e = getenv("QWENOX_HT_WMMA_LDS_KB");
    return e && *e ? std::max(4, atoi(e)) : 24;
  }();
  const int tpc = std::max(1, std::min(tpb, ldskb * 1024 / (P * 128 * 2)));
  const size_t lds = std::max((size_t)P * (tpc * 128 + 8) * 2, (size_t)P * 128 * 4);
  const dim3 grid((unsigned)nty, (unsigned)ks);
  if (w.dtype == 26) {
    if (xbf16)
      k_ht_wmma<NPT, uint16_t, true><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const uint16_t*)x,
                                                             xs, y, ys, nty * 128, K, (int)nrows,
                                                             tpb, tpc, P, g_ht_zs, g_ht_cnt);
    else
      k_ht_wmma<NPT, float, true><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const float*)x, xs, y,
                                                          ys, nty * 128, K, (int)nrows, tpb, tpc, P,
                                                          g_ht_zs, g_ht_cnt);
  } else {
    if (xbf16)
      k_ht_wmma<NPT, uint16_t, false><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const uint16_t*)x,
                                                              xs, y, ys, nty * 128, K, (int)nrows,
                                                              tpb, tpc, P, g_ht_zs, g_ht_cnt);
    else
      k_ht_wmma<NPT, float, false><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const float*)x, xs, y,
                                                           ys, nty * 128, K, (int)nrows, tpb, tpc, P,
                                                           g_ht_zs, g_ht_cnt);
  }
}
bool ht_wmma_pair_st(const WView& a, const WView& b, const void* x, bool xbf16, uint64_t xs,
                     float* ya, float* yb, uint64_t ys, int P, hipStream_t st) {
  const bool ok_dt = (a.dtype == 16 && b.dtype == 16) || (a.dtype == 26 && b.dtype == 26);
  if (P < 1 || P > kHtWmmaMaxP || !ok_dt || a.cols != b.cols)
    return false;
  if (a.rows % 128 || b.rows % 128) return false;
  if (((uintptr_t)x | (uintptr_t)ya | (uintptr_t)yb) & 15) return false;
  const int K = (int)a.cols, ntx = K / 128;
  const int na = (int)(a.rows / 128), nb = (int)(b.rows / 128), nty = na + nb;
  int ks, tpb;
  ht_wmma_split(ntx, nty, ks, tpb);
  if (ks > 1 && ((size_t)ks * P * nty * 128 > kHtZs || nty > 4096)) return false;
  static const int ldskb = [] {
    const char* e = getenv("QWENOX_HT_WMMA_LDS_KB");
    return e && *e ? std::max(4, atoi(e)) : 24;
  }();
  const int tpc = std::max(1, std::min(tpb, ldskb * 1024 / (P * 128 * 2)));
  const size_t lds = std::max((size_t)P * (tpc * 128 + 8) * 2, (size_t)P * 128 * 4);
  const dim3 grid((unsigned)nty, (unsigned)ks);
#define QWENOX_HTP(NPT)                                                                       \
  do {                                                                                        \
    if (a.dtype == 26) {                                                                      \
      if (xbf16)                                                                              \
        k_ht_wmma<NPT, uint16_t, true><<<grid, 256, lds, st>>>(                               \
            a.data, a.suh, a.svh, (const uint16_t*)x, xs, ya, ys, nty * 128, K, (int)a.rows,  \
            tpb, tpc, P, g_ht_zs, g_ht_cnt, na, b.data, b.suh, b.svh, yb, (int)b.rows);       \
      else                                                                                    \
        k_ht_wmma<NPT, float, true><<<grid, 256, lds, st>>>(                                  \
            a.data, a.suh, a.svh, (const float*)x, xs, ya, ys, nty * 128, K, (int)a.rows,     \
            tpb, tpc, P, g_ht_zs, g_ht_cnt, na, b.data, b.suh, b.svh, yb, (int)b.rows);       \
    } else {                                                                                  \
      if (xbf16)                                                                              \
        k_ht_wmma<NPT, uint16_t, false><<<grid, 256, lds, st>>>(                              \
            a.data, a.suh, a.svh, (const uint16_t*)x, xs, ya, ys, nty * 128, K, (int)a.rows,  \
            tpb, tpc, P, g_ht_zs, g_ht_cnt, na, b.data, b.suh, b.svh, yb, (int)b.rows);       \
      else                                                                                    \
        k_ht_wmma<NPT, float, false><<<grid, 256, lds, st>>>(                                 \
            a.data, a.suh, a.svh, (const float*)x, xs, ya, ys, nty * 128, K, (int)a.rows,     \
            tpb, tpc, P, g_ht_zs, g_ht_cnt, na, b.data, b.suh, b.svh, yb, (int)b.rows);       \
    }                                                                                         \
  } while (0)
  if (P <= 16) QWENOX_HTP(1);
  else if (P <= 32) QWENOX_HTP(2);
  else QWENOX_HTP(3);
#undef QWENOX_HTP
  return true;
}
bool ht_wmma_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st) {
  if (P < 1 || P > kHtWmmaMaxP) return false;
  if (P <= 16) ht_wmma_p<1>(w, x, xbf16, xs, y, ys, P, row_off, nrows, st);
  else if (P <= 32) ht_wmma_p<2>(w, x, xbf16, xs, y, ys, P, row_off, nrows, st);
  else ht_wmma_p<3>(w, x, xbf16, xs, y, ys, P, row_off, nrows, st);
  return true;
}

// ---- vhc HC-mix dispatch lives in parts/28_kernels_hgn_v2.inc --------------
