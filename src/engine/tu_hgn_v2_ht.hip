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
  const int max_ks = std::max(1, ntx / 4);
  int ks = std::max(1, std::min(80 / nty, max_ks));
  static const int ks_cap =
      getenv("QWENOX_HT_KS_CAP") ? atoi(getenv("QWENOX_HT_KS_CAP")) : 0;
  if (ks_cap > 0 && ks > ks_cap) ks = ks_cap;
  while (ks > 1 && (size_t)ks * P * nty * 128 > kHtZs) ks = (ks + 1) / 2;
  const int tpb = (ntx + ks - 1) / ks;
  ks = (ntx + tpb - 1) / tpb;
  const bool fdot = (P >= 2 && (w.dtype == 26 || w.dtype == 27));
  const int tpc = std::min(tpb, std::max(1, (fdot ? 48 : 24) / P));
  if (ks > 1 && ((size_t)ks * P * nty * 128 > kHtZs || nty > 4096))
    throw std::runtime_error("ht gemv: split-K scratch too small");
  const size_t lds =
      std::max((size_t)P * tpc * 128 * (fdot ? 2 : 4), (size_t)8 * P * 128 * 4);
  const dim3 grid((unsigned)nty, (unsigned)ks);
#define QWENOX_RUN_HTG(HM)                                                                        \
  do {                                                                                            \
    if (xbf16)                                                                                    \
      k_ht_gemv<P, uint16_t, HM><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const uint16_t*)x,   \
                                                         xs, y, ys, nty * 128, K, (int)nrows,     \
                                                         tpb, tpc, g_ht_zs, g_ht_cnt);            \
    else                                                                                          \
      k_ht_gemv<P, float, HM><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const float*)x, xs, y,  \
                                                      ys, nty * 128, K, (int)nrows, tpb, tpc,     \
                                                      g_ht_zs, g_ht_cnt);                         \
  } while (0)
  if (w.dtype == 26) QWENOX_RUN_HTG(1);
  else if (w.dtype == 27) QWENOX_RUN_HTG(2);
  else QWENOX_RUN_HTG(0);
#undef QWENOX_RUN_HTG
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
bool ht_gemv_multi_st(const WView* ws, float* const* ys, int nm, const float* x, hipStream_t st) {
  if (nm < 2 || nm > 4 || (((uintptr_t)x) & 15)) return false;
  const int dt = ws[0].dtype;
  if (dt != 16 && dt != 26 && dt != 27) return false;
  const uint64_t K64 = ws[0].cols;
  if (K64 == 0 || (K64 & 127)) return false;
  const int K = (int)K64, ntx = K / 128;
  static const int ks_cap =
      getenv("QWENOX_HT_KS_CAP") ? atoi(getenv("QWENOX_HT_KS_CAP")) : 0;
  int sum_nty = 0;
  for (int i = 0; i < nm; i++) {
    const WView& w = ws[i];
    if (w.dtype != dt || w.cols != K64 || w.rows == 0) return false;
    sum_nty += (int)((w.rows + 127) / 128);
  }
  const int max_ks = std::max(1, ntx / 4);
  int batch_ks = std::max(1, std::min(80 / sum_nty, max_ks));
  if (ks_cap > 0 && batch_ks > ks_cap) batch_ks = ks_cap;
  HtGemvBatch B{};
  B.nm = nm;
  B.K = K;
  size_t zs_off = 0, cnt_off = 0;
  int total_blocks = 0, max_tpc = 1;
  for (int i = 0; i < nm; i++) {
    const WView& w = ws[i];
    const int nty = (int)((w.rows + 127) / 128);
    int ks = batch_ks;
    while (ks > 1 && (zs_off + (size_t)ks * nty * 128 > kHtZs || cnt_off + nty > 4096))
      ks = (ks + 1) / 2;
    const int tpb = (ntx + ks - 1) / ks;
    ks = (ntx + tpb - 1) / tpb;
    if (ks > 1 && (zs_off + (size_t)ks * nty * 128 > kHtZs || cnt_off + nty > 4096)) return false;
    const int tpc = std::min(tpb, 24);
    HtGemvDesc& d = B.m[i];
    d.codes = w.data;
    d.suh = w.suh;
    d.svh = w.svh;
    d.y = ys[i];
    d.zs = (ks > 1) ? (g_ht_zs + zs_off) : nullptr;
    d.cnt = (ks > 1) ? (g_ht_cnt + cnt_off) : nullptr;
    d.nty = nty;
    d.ks = ks;
    d.O = nty * 128;
    d.nrows = (int)w.rows;
    d.tpb = tpb;
    d.tpc = tpc;
    d.b0 = total_blocks;
    if (ks > 1) {
      zs_off += (size_t)ks * nty * 128;
      cnt_off += nty;
    }
    total_blocks += nty * ks;
    if (tpc > max_tpc) max_tpc = tpc;
  }
  const size_t lds = (size_t)std::max(max_tpc, 8) * 128 * 4;
  if (dt == 26)
    k_ht_gemv_multi<1><<<(unsigned)total_blocks, 256, lds, st>>>(x, B);
  else if (dt == 27)
    k_ht_gemv_multi<2><<<(unsigned)total_blocks, 256, lds, st>>>(x, B);
  else
    k_ht_gemv_multi<0><<<(unsigned)total_blocks, 256, lds, st>>>(x, B);
  return true;
}
bool ht_gemv_multi_p_st(const WView* ws, float* const* ys, int nm, const float* x, int P,
                        hipStream_t st) {
  if (P == 1) return ht_gemv_multi_st(ws, ys, nm, x, st);
  if (P < 2 || P > 4 || nm < 2 || nm > 4 || (((uintptr_t)x) & 15)) return false;
  const int dt = ws[0].dtype;
  if (dt != 16 && dt != 26 && dt != 27) return false;
  const uint64_t K64 = ws[0].cols;
  if (K64 == 0 || (K64 & 127)) return false;
  const int K = (int)K64, ntx = K / 128;
  static const int ks_cap =
      getenv("QWENOX_HT_KS_CAP") ? atoi(getenv("QWENOX_HT_KS_CAP")) : 0;
  int sum_nty = 0;
  for (int i = 0; i < nm; i++) {
    const WView& w = ws[i];
    if (w.dtype != dt || w.cols != K64 || w.rows == 0 || (((uintptr_t)ys[i]) & 15)) return false;
    sum_nty += (int)((w.rows + 127) / 128);
  }
  const bool fdot = (dt == 26 || dt == 27);
  const int max_ks = std::max(1, ntx / 4);
  int batch_ks = std::max(1, std::min(80 / sum_nty, max_ks));
  if (ks_cap > 0 && batch_ks > ks_cap) batch_ks = ks_cap;
  HtGemvBatch B{};
  B.nm = nm;
  B.K = K;
  size_t zs_off = 0, cnt_off = 0;
  int total_blocks = 0, max_tpc = 1;
  for (int i = 0; i < nm; i++) {
    const WView& w = ws[i];
    const int nty = (int)((w.rows + 127) / 128);
    int ks = batch_ks;
    while (ks > 1 &&
           (zs_off + (size_t)ks * P * nty * 128 > kHtZs || cnt_off + nty > 4096))
      ks = (ks + 1) / 2;
    const int tpb = (ntx + ks - 1) / ks;
    ks = (ntx + tpb - 1) / tpb;
    if (ks > 1 &&
        (zs_off + (size_t)ks * P * nty * 128 > kHtZs || cnt_off + nty > 4096))
      return false;
    const int tpc = std::min(tpb, std::max(1, (fdot ? 48 : 24) / P));
    HtGemvDesc& d = B.m[i];
    d.codes = w.data;
    d.suh = w.suh;
    d.svh = w.svh;
    d.y = ys[i];
    d.zs = (ks > 1) ? (g_ht_zs + zs_off) : nullptr;
    d.cnt = (ks > 1) ? (g_ht_cnt + cnt_off) : nullptr;
    d.nty = nty;
    d.ks = ks;
    d.O = nty * 128;
    d.nrows = (int)w.rows;
    d.tpb = tpb;
    d.tpc = tpc;
    d.b0 = total_blocks;
    if (ks > 1) {
      zs_off += (size_t)ks * P * nty * 128;
      cnt_off += nty;
    }
    total_blocks += nty * ks;
    if (tpc > max_tpc) max_tpc = tpc;
  }
  const size_t lds =
      std::max((size_t)P * max_tpc * 128 * (fdot ? 2 : 4), (size_t)8 * P * 128 * 4);
#define QWENOX_RUN_HTMP(PP)                                                      \
  do {                                                                           \
    if (dt == 26)                                                                \
      k_ht_gemv_multi_p<PP, 1><<<(unsigned)total_blocks, 256, lds, st>>>(x, B); \
    else if (dt == 27)                                                           \
      k_ht_gemv_multi_p<PP, 2><<<(unsigned)total_blocks, 256, lds, st>>>(x, B); \
    else                                                                         \
      k_ht_gemv_multi_p<PP, 0><<<(unsigned)total_blocks, 256, lds, st>>>(x, B); \
  } while (0)
  if (P == 2) QWENOX_RUN_HTMP(2);
  else if (P == 3) QWENOX_RUN_HTMP(3);
  else QWENOX_RUN_HTMP(4);
#undef QWENOX_RUN_HTMP
  return true;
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
#define QWENOX_RUN_HTW(HM)                                                                        \
  do {                                                                                            \
    if (xbf16)                                                                                    \
      k_ht_wmma<NPT, uint16_t, HM><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const uint16_t*)x, \
                                                           xs, y, ys, nty * 128, K, (int)nrows,   \
                                                           tpb, tpc, P, g_ht_zs, g_ht_cnt);       \
    else                                                                                          \
      k_ht_wmma<NPT, float, HM><<<grid, 256, lds, st>>>(codes, w.suh, svh, (const float*)x, xs,   \
                                                        y, ys, nty * 128, K, (int)nrows, tpb,     \
                                                        tpc, P, g_ht_zs, g_ht_cnt);               \
  } while (0)
  if (w.dtype == 26) QWENOX_RUN_HTW(1);
  else if (w.dtype == 27) QWENOX_RUN_HTW(2);
  else QWENOX_RUN_HTW(0);
#undef QWENOX_RUN_HTW
}
bool ht_wmma_pair_st(const WView& a, const WView& b, const void* x, bool xbf16, uint64_t xs,
                     float* ya, float* yb, uint64_t ys, int P, hipStream_t st, uint64_t ys2) {
  const bool ok_dt = a.dtype == b.dtype && (a.dtype == 16 || a.dtype == 26 || a.dtype == 27);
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
#define QWENOX_HTP_M(NPT, HM)                                                                 \
  do {                                                                                        \
    if (xbf16)                                                                                \
      k_ht_wmma<NPT, uint16_t, HM><<<grid, 256, lds, st>>>(                                   \
          a.data, a.suh, a.svh, (const uint16_t*)x, xs, ya, ys, nty * 128, K, (int)a.rows,    \
          tpb, tpc, P, g_ht_zs, g_ht_cnt, na, b.data, b.suh, b.svh, yb, (int)b.rows, ys2);    \
    else                                                                                      \
      k_ht_wmma<NPT, float, HM><<<grid, 256, lds, st>>>(                                      \
          a.data, a.suh, a.svh, (const float*)x, xs, ya, ys, nty * 128, K, (int)a.rows,       \
          tpb, tpc, P, g_ht_zs, g_ht_cnt, na, b.data, b.suh, b.svh, yb, (int)b.rows, ys2);    \
  } while (0)
#define QWENOX_HTP(NPT)                         \
  do {                                          \
    if (a.dtype == 26) QWENOX_HTP_M(NPT, 1);    \
    else if (a.dtype == 27) QWENOX_HTP_M(NPT, 2); \
    else QWENOX_HTP_M(NPT, 0);                  \
  } while (0)
  if (P <= 16) QWENOX_HTP(1);
  else if (P <= 32) QWENOX_HTP(2);
  else QWENOX_HTP(3);
#undef QWENOX_HTP
#undef QWENOX_HTP_M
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
