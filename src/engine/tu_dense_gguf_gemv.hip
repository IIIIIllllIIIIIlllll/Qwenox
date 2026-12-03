// tu_dense_gguf_gemv.hip — Native-GGUF dense GEMV, merged GEMV2, bf16 dequant, and row gather.
#define QWENOX_SPLIT_TU 1
#define QWENOX_GGD_NO_WRED 1
#include "engine_kernels.h"

#include "parts/26_kernels_dense_gguf.inc"

template <class F>
static inline void ggd_with_type(int t, F&& f) {
  switch (t) {
    case ggd::kQ4K: f(std::integral_constant<int, ggd::kQ4K>{}); break;
    case ggd::kQ5K: f(std::integral_constant<int, ggd::kQ5K>{}); break;
    case ggd::kQ6K: f(std::integral_constant<int, ggd::kQ6K>{}); break;
    case ggd::kIQ4NL: f(std::integral_constant<int, ggd::kIQ4NL>{}); break;
    default: f(std::integral_constant<int, ggd::kIQ4XS>{}); break;
  }
}

bool ggd_gemv_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                 uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st) {
  if (!ggd_dtype(w.dtype) || P < 1 || !nrows || w.cols % 32) return false;
  const int t = w.dtype - ggd::kDtypeBase;
  if (t != ggd::kIQ4NL && w.cols % 256) return false;
  if (xs % (xbf16 ? 8 : 4) || ((uintptr_t)x & 15)) return false;
  const uint64_t rb = ggd::row_bytes(t, w.cols);
  const uint8_t* wd = w.data + row_off * rb;
  if (rb % 4 || ((uintptr_t)wd & 3)) return false;
  const unsigned blocks = (unsigned)((nrows + 3) / 4);
  for (int off = 0; off < P; off += 8) {
    const int pn = std::min(8, P - off);
    const void* xp = xbf16 ? (const void*)((const uint16_t*)x + (size_t)off * xs)
                           : (const void*)((const float*)x + (size_t)off * xs);
    float* yp = y + (size_t)off * ys;
    ggd_with_type(t, [&](auto tc_) {
      constexpr int T = decltype(tc_)::value;
#define QWENOX_GGD(NP)                                                                  \
  case NP:                                                                              \
    if (xbf16)                                                                          \
      k_ggd_gemv<T, NP, true><<<blocks, 128, 0, st>>>(wd, rb, xp, xs, yp, ys,           \
                                                      (int)nrows, (int)w.cols);         \
    else                                                                                \
      k_ggd_gemv<T, NP, false><<<blocks, 128, 0, st>>>(wd, rb, xp, xs, yp, ys,          \
                                                       (int)nrows, (int)w.cols);        \
    break;
      switch (pn) {
        QWENOX_GGD(1)
        QWENOX_GGD(2)
        QWENOX_GGD(3)
        QWENOX_GGD(4)
        QWENOX_GGD(5)
        QWENOX_GGD(6)
        QWENOX_GGD(7)
        QWENOX_GGD(8)
      }
#undef QWENOX_GGD
    });
  }
  return true;
}

bool ggd_gemv2_st(const WView& a, const WView& b, const float* x, float* ya, float* yb,
                  hipStream_t st) {
  if (a.dtype != b.dtype || a.cols != b.cols || !ggd_dtype(a.dtype)) return false;
  if (!a.rows || !b.rows || a.cols % 32 || ((uintptr_t)x & 15)) return false;
  const int t = a.dtype - ggd::kDtypeBase;
  if (t != ggd::kIQ4NL && a.cols % 256) return false;
  const uint64_t rb = ggd::row_bytes(t, a.cols);
  if (rb % 4 || ((uintptr_t)a.data & 3) || ((uintptr_t)b.data & 3)) return false;
  const int RA = (int)a.rows, RB = (int)b.rows;
  const unsigned blocks = (unsigned)((RA + RB + 3) / 4);
  ggd_with_type(t, [&](auto tc_) {
    constexpr int T = decltype(tc_)::value;
    k_ggd_gemv2<T, false><<<blocks, 128, 0, st>>>(a.data, b.data, RA, RB, rb, x, ya, yb,
                                                  (int)a.cols);
  });
  return true;
}

void ggd_deq_bf16(const WView& w, uint16_t* out, hipStream_t st) {
  const int t = w.dtype - ggd::kDtypeBase;
  const uint64_t rb = ggd::row_bytes(t, w.cols), n = w.rows * (w.cols / 32);
  ggd_with_type(t, [&](auto tc_) {
    constexpr int T = decltype(tc_)::value;
    k_ggd_deq_bf16<T><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(w.data, rb, out, w.rows,
                                                                   (int)w.cols);
  });
}
