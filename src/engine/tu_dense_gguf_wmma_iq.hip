// tu_dense_gguf_wmma_iq.hip — Native-GGUF dense WMMA kernels for IQ4_NL / IQ4_XS + top-level dispatch.
#define QWENOX_SPLIT_TU 1
#define QWENOX_GGD_NO_GATHER 1
#include "engine_kernels.h"

#include "parts/26_kernels_dense_gguf.inc"

extern void ggd_wmma_k_st(int t, int rw, const uint8_t* wd, uint64_t rb, const void* x,
                          bool xbf16, uint64_t xs, float* out, uint64_t ys, int R, int C,
                          int gps, int P, size_t lds, dim3 grid, hipStream_t st);

static float* g_ggw_part = nullptr;
static constexpr size_t kGgwPartFloats = (size_t)4 << 20;  // 16 MiB

bool dense_wmma_gg_on() {
  static const bool v = [] {
    const char* e = getenv("QWENOX_GG_WMMA");
    const int mode = e && *e ? atoi(e) : 1;
    const bool on = mode != 0;
    if (on)
      fprintf(stderr, "dense wmma: GGUF native GEMV P<=48 on k_ggd_wmma (QWENOX_GG_WMMA)\n");
    return on;
  }();
  return v;
}

bool ggw_config(int dtype, uint64_t rows, uint64_t cols, int& rw, int& gps, int& ns) {
  const int t = dtype - ggd::kDtypeBase;
  const int bpk = t == ggd::kIQ4NL ? 1 : 8;
  if (t == ggd::kIQ4NL) {
    if (cols % 32) return false;
  } else if (cols % 256)
    return false;
  if (rows % 16) return false;
  const int nblk = (int)(cols / (32 * bpk));
  rw = 1;
  for (int cand : {8, 4, 2})
    if (rows % (16 * cand) == 0 && rows / (16 * cand) >= 32) {
      rw = cand;
      break;
    }
  const int tiles = (int)(rows / (16 * rw));
  static const int target = [] {
    const char* e = getenv("QWENOX_GGW_BLOCKS");
    return e && *e ? std::max(1, atoi(e)) : 80;
  }();
  ns = 1;
  if (tiles < target) ns = std::min((target + tiles - 1) / tiles, nblk);
  gps = (nblk + ns - 1) / ns;
  const int gcap = 192 / bpk;
  if (gps > gcap) {
    gps = gcap;
    ns = (nblk + gps - 1) / gps;
  }
  if (ns > 1 && (size_t)ns * 48 * rows > kGgwPartFloats) return false;
  return true;
}

bool ggd_wmma_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                 uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st) {
  if (P < 1 || P > 48 || !nrows || !ggd_dtype(w.dtype)) return false;
  int rw = 1, gps = 1, ns = 1;
  if (!ggw_config(w.dtype, w.rows, w.cols, rw, gps, ns)) return false;
  if (row_off % (uint64_t)(16 * rw) || nrows % (uint64_t)(16 * rw)) return false;
  const int t = w.dtype - ggd::kDtypeBase;
  const uint64_t rb = ggd::row_bytes(t, w.cols);
  if (rb % 4 || !w.data) return false;
  const uint8_t* wd = w.data + row_off * rb;
  if (xs % (xbf16 ? 8 : 4) || (((uintptr_t)x | (uintptr_t)y) & 15)) return false;
  const int bpk = t == ggd::kIQ4NL ? 1 : 8;
  const bool bias = t == ggd::kQ4K || t == ggd::kQ5K;
  const size_t lds = bias ? (size_t)P * (gps * bpk) * 4 : 0;
  if (lds > 48 * 192 * 4) return false;
  if (ns > 1 && !g_ggw_part) {
    hipError_t e_ = hipMalloc(&g_ggw_part, kGgwPartFloats * 4);
    if (e_ != hipSuccess) {
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__);
      exit(1);
    }
  }
  float* out = ns > 1 ? g_ggw_part : y;
  const dim3 grid((unsigned)(nrows / (16 * rw)), (unsigned)ns);
  const int R = (int)nrows, C = (int)w.cols;
  if (t == ggd::kQ4K || t == ggd::kQ5K || t == ggd::kQ6K) {
    ggd_wmma_k_st(t, rw, wd, rb, x, xbf16, xs, out, ys, R, C, gps, P, lds, grid, st);
  } else {
    auto launch = [&](auto tc_) {
      constexpr int T = decltype(tc_)::value;
#define QWENOX_GGW(NPT, RW, KW)                                                             \
  do {                                                                                      \
    if (xbf16)                                                                              \
      k_ggd_wmma<T, NPT, RW, KW, uint16_t><<<grid, 256, lds, st>>>(                         \
          wd, rb, (const uint16_t*)x, xs, out, ys, R, C, gps, P);                           \
    else                                                                                    \
      k_ggd_wmma<T, NPT, RW, KW, float><<<grid, 256, lds, st>>>(                            \
          wd, rb, (const float*)x, xs, out, ys, R, C, gps, P);                              \
  } while (0)
#define QWENOX_GGW_P(RW, KW)                                                                \
  do {                                                                                      \
    if (P <= 16)                                                                            \
      QWENOX_GGW(1, RW, KW);                                                                \
    else if (P <= 32)                                                                       \
      QWENOX_GGW(2, RW, KW);                                                                \
    else                                                                                    \
      QWENOX_GGW(3, RW, KW);                                                                \
  } while (0)
      switch (rw) {
        case 8: QWENOX_GGW_P(8, 1); break;
        case 4: QWENOX_GGW_P(4, 2); break;
        case 2: QWENOX_GGW_P(2, 4); break;
        default: QWENOX_GGW_P(1, 8); break;
      }
#undef QWENOX_GGW
#undef QWENOX_GGW_P
    };
    if (t == ggd::kIQ4NL) launch(std::integral_constant<int, ggd::kIQ4NL>{});
    else launch(std::integral_constant<int, ggd::kIQ4XS>{});
  }
  if (ns > 1)
    k_ggd_wred<<<(unsigned)(((size_t)P * R + 255) / 256), 256, 0, st>>>(out, y, ys, R, ns, P);
  return true;
}
