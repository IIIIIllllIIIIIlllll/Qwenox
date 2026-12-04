// tu_hgn_v2_q8.hip — Standalone GPU TU for q8g32 WMMA kernels.
#define QWENOX_SPLIT_TU 1
#define QWENOX_HGN_V2_Q8_ONLY 1
#include "engine_kernels.h"

#include <array>
#include <utility>
#include <vector>

#include "parts/28_kernels_hgn_v2.inc"

static constexpr size_t kQ8wPartFloats = (size_t)4 << 20;  // 16 MiB
static int q8w_env(const char* n, int d) {
  const char* e = getenv(n);
  return e && *e ? atoi(e) : d;
}
static void q8w_config(uint64_t rows, uint64_t cols, int& kw, int& gps, int& ns) {
  static const std::array<int, 3> kwv = [] {
    int v[3] = {2, 4, 8};
    if (const char* e = getenv("QWENOX_Q8W_KW"); e && *e) sscanf(e, "%d,%d,%d", &v[0], &v[1], &v[2]);
    for (int& x : v) x = (x == 1 || x == 2 || x == 4 || x == 8) ? x : 4;
    return std::array<int, 3>{v[0], v[1], v[2]};
  }();
  static const int nblk = std::max(1, q8w_env("QWENOX_Q8W_BLOCKS", 80));
  const int ng = (int)(cols / 32);
  kw = cols <= 1024 ? kwv[0] : cols >= 4096 ? kwv[2] : kwv[1];
  const int rw = 8 / kw;
  const int nrt = (int)((rows + 16 * rw - 1) / (16 * rw));
  ns = std::max(1, std::min((nblk + nrt - 1) / nrt, std::max(1, ng / (2 * kw))));
  gps = (ng + ns - 1) / ns;
  ns = (ng + gps - 1) / gps;
}
static bool q8w_skip(uint64_t rows, uint64_t cols) {
  static const bool force_pow2 = [] {
    const char* e = getenv("QWENOX_DENSE_WMMA_Q8");
    return e && atoi(e) == 2;
  }();
  if (!force_pow2 && cols >= 256 && (cols & (cols - 1)) == 0) return true;
  static const std::vector<std::pair<uint64_t, uint64_t>> sk = [] {
    std::vector<std::pair<uint64_t, uint64_t>> v;
    if (const char* e = getenv("QWENOX_Q8W_SKIP"))
      for (const char* p = e; *p;) {
        unsigned long long r = 0, c = 0;
        if (sscanf(p, "%llux%llu", &r, &c) == 2) v.push_back({r, c});
        while (*p && *p != ',') p++;
        if (*p) p++;
      }
    return v;
  }();
  for (auto& [r, c] : sk)
    if (r == rows && c == cols) return true;
  return false;
}
bool q8g32_wmma_st(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                   uint64_t ys, int P, uint64_t row_off, uint64_t nrows, hipStream_t st) {
  if (P < 1 || P > 48 || w.dtype != 8 || w.cols % 32 || !nrows) return false;
  if (q8w_skip(w.rows, w.cols)) return false;
  int kw, gps, ns;
  q8w_config(w.rows, w.cols, kw, gps, ns);
  const int R = (int)nrows, C = (int)w.cols;
  if (ns > 1 && (!g_q8w_part || (size_t)ns * 48 * w.rows > kQ8wPartFloats)) return false;
  const int8_t* q = (const int8_t*)w.data + row_off * w.cols;
  const __half* sc = (const __half*)(w.data + w.rows * w.cols) + row_off * (w.cols / 32);
  float* out = ns > 1 ? g_q8w_part : y;
  const int rw = 8 / kw;
  const dim3 grid((unsigned)((R + 16 * rw - 1) / (16 * rw)), (unsigned)ns);
  static const int uq = q8w_env("QWENOX_Q8W_U", 4) == 8 ? 8 : 4;
#define QWENOX_Q8W_(NPT, KW, UU)                                                               \
  do {                                                                                         \
    if (xbf16)                                                                                 \
      k_q8g32_wmma<NPT, KW, uint16_t, UU><<<grid, 256, 0, st>>>(                                 \
          q, sc, C / 32, (const uint16_t*)x, xs, out, ys, R, C, gps, P);                         \
    else                                                                                         \
      k_q8g32_wmma<NPT, KW, float, UU><<<grid, 256, 0, st>>>(                                    \
          q, sc, C / 32, (const float*)x, xs, out, ys, R, C, gps, P);                            \
  } while (0)
#define QWENOX_Q8W(NPT, KW)            \
  do {                                 \
    if (uq == 8) QWENOX_Q8W_(NPT, KW, 8); \
    else QWENOX_Q8W_(NPT, KW, 4);       \
  } while (0)
#define QWENOX_Q8W_KW(KW)                  \
  do {                                     \
    if (P <= 16) QWENOX_Q8W(1, KW);        \
    else if (P <= 32) QWENOX_Q8W(2, KW);   \
    else QWENOX_Q8W(3, KW);                \
  } while (0)
  if (kw == 1) QWENOX_Q8W_KW(1);
  else if (kw == 2) QWENOX_Q8W_KW(2);
  else if (kw == 4) QWENOX_Q8W_KW(4);
  else QWENOX_Q8W_KW(8);
#undef QWENOX_Q8W_KW
#undef QWENOX_Q8W
#undef QWENOX_Q8W_
  if (ns > 1)
    launch_k_q6g64_wred((int)((P * R + 255) / 256), 1, 1, 256, 0, out, y, ys, R, ns, P, st);
  return true;
}
