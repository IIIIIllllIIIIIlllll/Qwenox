// tu_dense_gguf_wmma_k.hip — Native-GGUF dense WMMA kernels for K-quants (Q4_K / Q5_K / Q6_K).
#define QWENOX_SPLIT_TU 1
#define QWENOX_GGD_NO_WRED 1
#define QWENOX_GGD_NO_GATHER 1
#include "engine_kernels.h"

#include "parts/26_kernels_dense_gguf.inc"

void ggd_wmma_k_st(int t, int rw, const uint8_t* wd, uint64_t rb, const void* x, bool xbf16,
                   uint64_t xs, float* out, uint64_t ys, int R, int C, int gps, int P,
                   size_t lds, dim3 grid, hipStream_t st) {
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
  if (t == ggd::kQ4K) launch(std::integral_constant<int, ggd::kQ4K>{});
  else if (t == ggd::kQ5K) launch(std::integral_constant<int, ggd::kQ5K>{});
  else launch(std::integral_constant<int, ggd::kQ6K>{});
}
