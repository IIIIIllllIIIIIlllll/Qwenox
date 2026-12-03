// tu_hgn_v2_q6.hip — Standalone GPU TU for q6g64 GEMV & WMMA kernels.
#define QWENOX_SPLIT_TU 1
#define QWENOX_HGN_V2_Q6_ONLY 1
#include "engine_kernels.h"

#include "parts/28_kernels_hgn_v2.inc"

template <int P>
static void q6g64_gemv_p(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                         uint64_t ys, uint64_t row_off, uint64_t nrows, hipStream_t st) {
  const uint8_t* wq = w.data + row_off * w.scale_stride;
  const int R = (int)nrows, C = (int)w.cols, ss = (int)w.scale_stride;
  if (C < 1024) {
    const unsigned blocks = (unsigned)((R + 31) / 32);
    if (xbf16)
      k_q6g64_gemv<P, uint16_t, 8><<<blocks, 256, 0, st>>>(wq, (const uint16_t*)x, xs, y, ys,
                                                            R, C, ss);
    else
      k_q6g64_gemv<P, float, 8><<<blocks, 256, 0, st>>>(wq, (const float*)x, xs, y, ys, R,
                                                         C, ss);
  } else if (C >= 4096 && R <= 2048 && [] {
               const char* e = getenv("QWENOX_Q6G_SPLITK");
               return !(e && e[0] == '0' && e[1] == 0);
             }()) {
    const int ng = C >> 6, gps = 32;
    const int ns = (ng + gps - 1) / gps;
    if (!g_q6g_part || ns > 16) {
      fprintf(stderr, "q6g64 split-K scratch missing (ns=%d)\n", ns);
      abort();
    }
    float* const part = g_q6g_part;
    const dim3 grid((unsigned)((R + 7) / 8), (unsigned)ns);
    if (xbf16)
      k_q6g64_gemv_sk<P, uint16_t><<<grid, 256, 0, st>>>(wq, (const uint16_t*)x, xs, part, R,
                                                          C, ss, gps);
    else
      k_q6g64_gemv_sk<P, float><<<grid, 256, 0, st>>>(wq, (const float*)x, xs, part, R, C,
                                                       ss, gps);
    k_q6g64_skred<P><<<(unsigned)((P * R + 255) / 256), 256, 0, st>>>(part, y, ys, R, ns);
  } else if (C < 4096 && R >= 640 && [] {
               const char* e = getenv("QWENOX_Q6G_R2");
               return e && !(e[0] == '0' && e[1] == 0);
             }()) {
    const unsigned blocks = (unsigned)((R + 15) / 16);
    if (xbf16)
      k_q6g64_gemv_r2<P, uint16_t><<<blocks, 256, 0, st>>>(wq, (const uint16_t*)x, xs, y,
                                                            ys, R, C, ss);
    else
      k_q6g64_gemv_r2<P, float><<<blocks, 256, 0, st>>>(wq, (const float*)x, xs, y, ys, R,
                                                         C, ss);
  } else if (C >= 8192 && [] {
               const char* e = getenv("QWENOX_Q6G_ROW256");
               return e && !(e[0] == '0' && e[1] == 0);
             }()) {
    const unsigned blocks = (unsigned)R;
    if (xbf16)
      k_q6g64_gemv<P, uint16_t, 256><<<blocks, 256, 0, st>>>(wq, (const uint16_t*)x, xs, y,
                                                              ys, R, C, ss);
    else
      k_q6g64_gemv<P, float, 256><<<blocks, 256, 0, st>>>(wq, (const float*)x, xs, y, ys, R,
                                                           C, ss);
  } else {
    const unsigned blocks = (unsigned)((R + 7) / 8);
    if (xbf16)
      k_q6g64_gemv<P, uint16_t, 32><<<blocks, 256, 0, st>>>(wq, (const uint16_t*)x, xs, y,
                                                             ys, R, C, ss);
    else
      k_q6g64_gemv<P, float, 32><<<blocks, 256, 0, st>>>(wq, (const float*)x, xs, y, ys, R,
                                                          C, ss);
  }
}

bool q6g64_gemv_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                   uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st) {
  if (w.cols % 64) return false;
  switch (P) {
#define QWENOX_Q6G(PP) \
  case PP: q6g64_gemv_p<PP>(w, x, xbf16, xs, y, ys, row_off, nrows, st); return true;
    QWENOX_Q6G(1) QWENOX_Q6G(2) QWENOX_Q6G(3) QWENOX_Q6G(4)
    QWENOX_Q6G(5) QWENOX_Q6G(6) QWENOX_Q6G(7) QWENOX_Q6G(8)
#undef QWENOX_Q6G
    default:
      return false;
  }
}

bool q6g64_wmma_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                   uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st) {
  if (P < 1 || P > 48) return false;
  const int R = (int)nrows, C = (int)w.cols, ss = (int)w.scale_stride;
  if (C % 64 || R % 16) return false;
  const int ng = C / 64;
  const bool shortk = C <= 1024;
  static const int skrw = [] {
    const char* e = getenv("QWENOX_Q6W_SK");
    const int v = e && *e ? atoi(e) : 4;
    return (v == 8 || v == 4 || v == 2) ? v : 4;
  }();
  const int rw = shortk ? skrw : 1;
  if (R % (16 * rw)) return false;
  static const int nblk = [] {
    const char* e = getenv("QWENOX_Q6W_BLOCKS");
    return e && *e ? std::max(1, atoi(e)) : 40;
  }();
  int ns = 1;
  if (!shortk) {
    ns = std::max(1, std::min((nblk + R / 16 - 1) / (R / 16), ng));
    ns = std::max(ns, (ng + 63) / 64);
  }
  int gps = (ng + ns - 1) / ns;
  ns = (ng + gps - 1) / gps;
  if (gps > 64) return false;
  if (ns > 1 && (size_t)ns * 48 * R > (size_t)16 * 8 * 2048) return false;
  if (ns > 1 && !g_q6g_part) return false;
  const uint8_t* wq = w.data + row_off * ss;
  float* out = ns > 1 ? g_q6g_part : y;
  const dim3 grid((unsigned)(R / (16 * rw)), (unsigned)ns);
#define QWENOX_Q6W(NPT, RW, KW)                                                                \
  do {                                                                                         \
    if (xbf16)                                                                                 \
      k_q6g64_wmma<NPT, RW, KW, uint16_t><<<grid, 256, 0, st>>>(                                 \
          wq, (const uint16_t*)x, xs, out, ys, R, C, ss, gps, P);                                \
    else                                                                                         \
      k_q6g64_wmma<NPT, RW, KW, float><<<grid, 256, 0, st>>>(wq, (const float*)x, xs, out,       \
                                                             ys, R, C, ss, gps, P);              \
  } while (0)
  if (shortk && rw == 8) {
    if (P <= 16) QWENOX_Q6W(1, 8, 1);
    else if (P <= 32) QWENOX_Q6W(2, 8, 1);
    else QWENOX_Q6W(3, 8, 1);
  } else if (shortk && rw == 4) {
    if (P <= 16) QWENOX_Q6W(1, 4, 2);
    else if (P <= 32) QWENOX_Q6W(2, 4, 2);
    else QWENOX_Q6W(3, 4, 2);
  } else if (shortk) {
    if (P <= 16) QWENOX_Q6W(1, 2, 4);
    else if (P <= 32) QWENOX_Q6W(2, 2, 4);
    else QWENOX_Q6W(3, 2, 4);
  } else {
    if (P <= 16) QWENOX_Q6W(1, 1, 8);
    else if (P <= 32) QWENOX_Q6W(2, 1, 8);
    else QWENOX_Q6W(3, 1, 8);
  }
#undef QWENOX_Q6W
  if (ns > 1)
    launch_k_q6g64_wred((int)((P * R + 255) / 256), 1, 1, 256, 0, out, y, ys, R, ns, P, st);
  return true;
}
