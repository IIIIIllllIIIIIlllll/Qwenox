// P-dispatch wrappers for 20_kernels_gemv.inc (shared by tu_gemv.hip and single-TU qwenox.cpp).

QWENOX_TU_API void bf16_gemv_mr_st(int P, bool xbf16, const uint16_t* w, const void* x, float* y,
                                   uint64_t rows, uint64_t cols, uint64_t xstride, int blocks,
                                   int threads, hipStream_t st) {
  if (xbf16) {
#define QWENOX_GMR(PP)                                                                   \
  case PP:                                                                               \
    k_bf16_gemv_mr<PP, true><<<(unsigned)blocks, threads, 0, st>>>(w, x, y, rows, cols,  \
                                                                   xstride);             \
    break;
    switch (P) {
      QWENOX_GMR(1)
      QWENOX_GMR(2)
      QWENOX_GMR(3)
      QWENOX_GMR(4)
      QWENOX_GMR(5)
      QWENOX_GMR(6)
      QWENOX_GMR(7)
      QWENOX_GMR(8)
      default:
        break;
    }
#undef QWENOX_GMR
  } else {
#define QWENOX_GMR(PP)                                                                    \
  case PP:                                                                                \
    k_bf16_gemv_mr<PP, false><<<(unsigned)blocks, threads, 0, st>>>(w, x, y, rows, cols,  \
                                                                    xstride);             \
    break;
    switch (P) {
      QWENOX_GMR(1)
      QWENOX_GMR(2)
      QWENOX_GMR(3)
      QWENOX_GMR(4)
      QWENOX_GMR(5)
      QWENOX_GMR(6)
      QWENOX_GMR(7)
      QWENOX_GMR(8)
      default:
        break;
    }
#undef QWENOX_GMR
  }
}

QWENOX_TU_API bool bf16_gemv_mr_mp_st(int P, bool xbf16, const uint16_t* w, const void* x, float* y,
                                      uint64_t rows, uint64_t cols, uint64_t xstride,
                                      hipStream_t st) {
  if (P < 9 || P > 48) return false;
  const unsigned blocks = (unsigned)((rows + 7) / 8);
  if (xbf16) {
    if (P <= 16)
      k_bf16_gemv_mr_mp<16, true><<<blocks, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else if (P <= 32)
      k_bf16_gemv_mr_mp<32, true><<<blocks, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else
      k_bf16_gemv_mr_mp<48, true><<<blocks, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
  } else {
    if (P <= 16)
      k_bf16_gemv_mr_mp<16, false><<<blocks, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else if (P <= 32)
      k_bf16_gemv_mr_mp<32, false><<<blocks, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else
      k_bf16_gemv_mr_mp<48, false><<<blocks, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
  }
  return true;
}

QWENOX_TU_API bool bf16_gemv_brow_mp_st(int P, bool xbf16, const uint16_t* w, const void* x,
                                        float* y, uint64_t rows, uint64_t cols, uint64_t xstride,
                                        hipStream_t st) {
  if (P < 9 || P > 48) return false;
  if (xbf16) {
    if (P <= 16)
      k_bf16_gemv_brow_mp<16, true, 128><<<(unsigned)rows, 128, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else if (P <= 32)
      k_bf16_gemv_brow_mp<32, true, 128><<<(unsigned)rows, 128, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else
      k_bf16_gemv_brow_mp<48, true, 128><<<(unsigned)rows, 128, 0, st>>>(w, x, y, rows, cols, xstride, P);
  } else {
    if (P <= 16)
      k_bf16_gemv_brow_mp<16, false, 128><<<(unsigned)rows, 128, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else if (P <= 32)
      k_bf16_gemv_brow_mp<32, false, 128><<<(unsigned)rows, 128, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else
      k_bf16_gemv_brow_mp<48, false, 128><<<(unsigned)rows, 128, 0, st>>>(w, x, y, rows, cols, xstride, P);
  }
  return true;
}

QWENOX_TU_API bool bf16_gemv_row_mp_wide_st(int P, bool xbf16, const uint16_t* w, const void* x,
                                            float* y, uint64_t rows, uint64_t cols,
                                            uint64_t xstride, hipStream_t st) {
  if (P < 9 || P > 48) return false;
  if (xbf16) {
    if (P <= 16)
      k_bf16_gemv_row_mp_wide<16, true><<<(unsigned)rows, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else if (P <= 32)
      k_bf16_gemv_row_mp_wide<32, true><<<(unsigned)rows, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else
      k_bf16_gemv_row_mp_wide<48, true><<<(unsigned)rows, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
  } else {
    if (P <= 16)
      k_bf16_gemv_row_mp_wide<16, false><<<(unsigned)rows, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else if (P <= 32)
      k_bf16_gemv_row_mp_wide<32, false><<<(unsigned)rows, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
    else
      k_bf16_gemv_row_mp_wide<48, false><<<(unsigned)rows, 256, 0, st>>>(w, x, y, rows, cols, xstride, P);
  }
  return true;
}

QWENOX_TU_API bool bf16_gemv_brow_st(int P, bool xbf16, const uint16_t* w, const void* x,
                                     float* y, uint64_t rows, uint64_t cols, uint64_t xstride,
                                     hipStream_t st) {
  if (xbf16) {
#define QWENOX_BFBR(PP)                                                                   \
  case PP:                                                                                \
    k_bf16_gemv_brow<PP, true, 128, false><<<(unsigned)rows, 128, 0, st>>>(               \
        w, x, y, rows, cols, xstride);                                                    \
    return true;
    switch (P) {
      QWENOX_BFBR(1)
      QWENOX_BFBR(2)
      QWENOX_BFBR(3)
      QWENOX_BFBR(4)
      QWENOX_BFBR(5)
      QWENOX_BFBR(6)
      QWENOX_BFBR(7)
      QWENOX_BFBR(8)
      default:
        return false;
    }
#undef QWENOX_BFBR
  } else {
#define QWENOX_BFBR(PP)                                                                   \
  case PP:                                                                                \
    k_bf16_gemv_brow<PP, false, 128, false><<<(unsigned)rows, 128, 0, st>>>(              \
        w, x, y, rows, cols, xstride);                                                    \
    return true;
    switch (P) {
      QWENOX_BFBR(1)
      QWENOX_BFBR(2)
      QWENOX_BFBR(3)
      QWENOX_BFBR(4)
      QWENOX_BFBR(5)
      QWENOX_BFBR(6)
      QWENOX_BFBR(7)
      QWENOX_BFBR(8)
      default:
        return false;
    }
#undef QWENOX_BFBR
  }
}

QWENOX_TU_API bool bf16_gemv_brow_silu_st(int P, bool xbf16, const uint16_t* w, const void* x,
                                          float* y, uint64_t rows, uint64_t cols, uint64_t xstride,
                                          hipStream_t st) {
  if (xbf16) {
#define QWENOX_BFBS(PP)                                                                   \
  case PP:                                                                                \
    k_bf16_gemv_brow<PP, true, 128, true><<<(unsigned)rows, 128, 0, st>>>(                \
        w, x, y, rows, cols, xstride);                                                    \
    return true;
    switch (P) {
      QWENOX_BFBS(1)
      QWENOX_BFBS(2)
      QWENOX_BFBS(3)
      QWENOX_BFBS(4)
      QWENOX_BFBS(5)
      QWENOX_BFBS(6)
      QWENOX_BFBS(7)
      QWENOX_BFBS(8)
      default:
        return false;
    }
#undef QWENOX_BFBS
  } else {
#define QWENOX_BFBS(PP)                                                                   \
  case PP:                                                                                \
    k_bf16_gemv_brow<PP, false, 128, true><<<(unsigned)rows, 128, 0, st>>>(               \
        w, x, y, rows, cols, xstride);                                                    \
    return true;
    switch (P) {
      QWENOX_BFBS(1)
      QWENOX_BFBS(2)
      QWENOX_BFBS(3)
      QWENOX_BFBS(4)
      QWENOX_BFBS(5)
      QWENOX_BFBS(6)
      QWENOX_BFBS(7)
      QWENOX_BFBS(8)
      default:
        return false;
    }
#undef QWENOX_BFBS
  }
}

QWENOX_TU_API void bf16_hc_up_combine_st(int P, const uint16_t* w, const float* t,
                                         const uint16_t* Rhat, float* x, uint16_t* xbf16,
                                         uint64_t d, uint64_t gr, hipStream_t st) {
  constexpr int TPB = 128;
  constexpr uint64_t rpb = TPB / 32;  // 1 warp/col -> 4 cols/block
  const unsigned grid = (unsigned)((d + rpb - 1) / rpb);
#define QWENOX_BFHCU(PP)                                                                  \
  case PP:                                                                                \
    k_bf16_hc_up_combine<PP><<<grid, TPB, 0, st>>>(w, t, Rhat, x, xbf16, d, gr);          \
    break;
  switch (P) {
    QWENOX_BFHCU(1)
    QWENOX_BFHCU(2)
    QWENOX_BFHCU(3)
    QWENOX_BFHCU(4)
    QWENOX_BFHCU(5)
    QWENOX_BFHCU(6)
    QWENOX_BFHCU(7)
    QWENOX_BFHCU(8)
    default:
      break;
  }
#undef QWENOX_BFHCU
}

QWENOX_TU_API void bf16_hc_up_combine_f32_st(const uint16_t* w, const float* t, const float* Rhat,
                                             float* x, uint64_t d, uint64_t gr, hipStream_t st) {
  constexpr int TPB = 128;
  constexpr uint64_t rpb = TPB / 32;
  const unsigned grid = (unsigned)((d + rpb - 1) / rpb);
  k_bf16_hc_up_combine<1, float><<<grid, TPB, 0, st>>>(w, t, Rhat, x, nullptr, d, gr);
}

QWENOX_TU_API void q8g64_gemv_mr_st(int P, bool xbf16, const uint8_t* w, const void* x,
                                    float* y, uint64_t rows, uint64_t cols, uint64_t xstride,
                                    int blocks, int threads, hipStream_t st) {
  if (xbf16) {
#define QWENOX_GMR(PP)                                                                \
  case PP:                                                                            \
    k_q8g64_gemv_mr<PP, true><<<(unsigned)blocks, threads, 0, st>>>(                  \
        w, (const uint16_t*)x, y, rows, cols, xstride);                               \
    break;
    switch (P) {
      QWENOX_GMR(1)
      QWENOX_GMR(2)
      QWENOX_GMR(3)
      QWENOX_GMR(4)
      QWENOX_GMR(5)
      QWENOX_GMR(6)
      QWENOX_GMR(7)
      QWENOX_GMR(8)
      default:
        break;
    }
#undef QWENOX_GMR
  } else {
#define QWENOX_GMR(PP)                                                                \
  case PP:                                                                            \
    k_q8g64_gemv_mr<PP, false><<<(unsigned)blocks, threads, 0, st>>>(                 \
        w, (const float*)x, y, rows, cols, xstride);                                  \
    break;
    switch (P) {
      QWENOX_GMR(1)
      QWENOX_GMR(2)
      QWENOX_GMR(3)
      QWENOX_GMR(4)
      QWENOX_GMR(5)
      QWENOX_GMR(6)
      QWENOX_GMR(7)
      QWENOX_GMR(8)
      default:
        break;
    }
#undef QWENOX_GMR
  }
}

QWENOX_TU_API bool bf16_gemv_row_mp_st(int P, bool xbf16, const uint16_t* w, const void* x,
                                       float* y, uint64_t rows, uint64_t cols,
                                       uint64_t xstride, hipStream_t st) {
  if (xbf16) {
#define QWENOX_BROW(PP)                                                               \
  case PP:                                                                            \
    k_bf16_gemv_row_mp<PP, true><<<(unsigned)rows, 256, 0, st>>>(w, (const uint16_t*)x, \
                                                                 y, rows, cols, xstride); \
    return true;
    switch (P) {
      QWENOX_BROW(1)
      QWENOX_BROW(2)
      QWENOX_BROW(3)
      QWENOX_BROW(4)
      QWENOX_BROW(5)
      QWENOX_BROW(6)
      QWENOX_BROW(7)
      QWENOX_BROW(8)
      default:
        return false;
    }
#undef QWENOX_BROW
  } else {
#define QWENOX_BROW(PP)                                                               \
  case PP:                                                                            \
    k_bf16_gemv_row_mp<PP, false><<<(unsigned)rows, 256, 0, st>>>(w, (const float*)x, \
                                                                  y, rows, cols, xstride); \
    return true;
    switch (P) {
      QWENOX_BROW(1)
      QWENOX_BROW(2)
      QWENOX_BROW(3)
      QWENOX_BROW(4)
      QWENOX_BROW(5)
      QWENOX_BROW(6)
      QWENOX_BROW(7)
      QWENOX_BROW(8)
      default:
        return false;
    }
#undef QWENOX_BROW
  }
}

QWENOX_TU_API void q8g32_row_b_st(bool hc4, const int8_t* q, const __half* s,
                                  const int* d_tokens, uint64_t cols, void* out,
                                  uint64_t outstride, int P, hipStream_t st) {
  if (hc4)
    k_q8g32_row_b<true><<<P, 128, 0, st>>>(q, s, d_tokens, cols, out, outstride);
  else
    k_q8g32_row_b<false><<<P, 128, 0, st>>>(q, s, d_tokens, cols, out, outstride);
}

QWENOX_TU_API void bf16_row_b_st(bool hc4, const uint16_t* w, const int* d_tokens,
                                 uint64_t cols, void* out, uint64_t outstride, int P,
                                 hipStream_t st) {
  if (hc4)
    k_bf16_row_b<true><<<P, 256, 0, st>>>(w, d_tokens, cols, out, outstride);
  else
    k_bf16_row_b<false><<<P, 256, 0, st>>>(w, d_tokens, cols, out, outstride);
}

QWENOX_TU_API bool q4cp_gemv_mr_st(int P, bool xbf16, const uint8_t* codes,
                                   const uint8_t* scales, const float* cb, const void* x,
                                   float* y, uint64_t rows, uint64_t cols,
                                   uint64_t scale_stride, uint64_t xstride, int blocks,
                                   int threads, hipStream_t st) {
  if (xbf16) {
#define QWENOX_GMR(PP)                                                               \
  case PP:                                                                           \
    k_q4cp_gemv_mr<PP, true><<<(unsigned)blocks, threads, 0, st>>>(                  \
        codes, scales, cb, (const uint16_t*)x, y, rows, cols, scale_stride, xstride); \
    return true;
    switch (P) {
      QWENOX_GMR(1)
      QWENOX_GMR(2)
      QWENOX_GMR(3)
      QWENOX_GMR(4)
      QWENOX_GMR(5)
      QWENOX_GMR(6)
      QWENOX_GMR(7)
      QWENOX_GMR(8)
      default:
        return false;
    }
#undef QWENOX_GMR
  } else {
#define QWENOX_GMR(PP)                                                               \
  case PP:                                                                           \
    k_q4cp_gemv_mr<PP, false><<<(unsigned)blocks, threads, 0, st>>>(                 \
        codes, scales, cb, (const float*)x, y, rows, cols, scale_stride, xstride);   \
    return true;
    switch (P) {
      QWENOX_GMR(1)
      QWENOX_GMR(2)
      QWENOX_GMR(3)
      QWENOX_GMR(4)
      QWENOX_GMR(5)
      QWENOX_GMR(6)
      QWENOX_GMR(7)
      QWENOX_GMR(8)
      default:
        return false;
    }
#undef QWENOX_GMR
  }
}

QWENOX_TU_API void q8g32_gemv_brow_r_st(int P, const int8_t* q, const __half* s,
                                        const void* x, float* y, uint64_t rows,
                                        uint64_t cols, uint64_t xstride, hipStream_t st) {
#define QWENOX_Q8BR(PP)                                                               \
  case PP:                                                                            \
    k_q8g32_gemv_brow_r<PP, 128, 4><<<(unsigned)((rows + 3) / 4), 128, 0, st>>>(      \
        q, s, x, y, rows, cols, xstride);                                             \
    break;
  switch (P) {
    QWENOX_Q8BR(1)
    QWENOX_Q8BR(2)
    QWENOX_Q8BR(3)
    QWENOX_Q8BR(4)
    QWENOX_Q8BR(5)
    QWENOX_Q8BR(6)
    QWENOX_Q8BR(7)
    QWENOX_Q8BR(8)
    default:
      break;
  }
#undef QWENOX_Q8BR
}

QWENOX_TU_API bool q8g32_gemv_brow_st(int P, const int8_t* q, const __half* s,
                                      const void* x, float* y, uint64_t rows,
                                      uint64_t cols, uint64_t xstride, hipStream_t st) {
#define QWENOX_Q8B(PP)                                                                \
  case PP:                                                                            \
    k_q8g32_gemv_brow<PP, true, 128><<<(unsigned)rows, 128, 0, st>>>(                 \
        q, s, x, y, rows, cols, xstride);                                             \
    return true;
  switch (P) {
    QWENOX_Q8B(1)
    QWENOX_Q8B(2)
    QWENOX_Q8B(3)
    QWENOX_Q8B(4)
    QWENOX_Q8B(5)
    QWENOX_Q8B(6)
    QWENOX_Q8B(7)
    QWENOX_Q8B(8)
    default:
      return false;
  }
#undef QWENOX_Q8B
}

QWENOX_TU_API bool q8g32_gemv_brow_f32_st(int P, const int8_t* q, const __half* s,
                                          const void* x, float* y, uint64_t rows,
                                          uint64_t cols, uint64_t xstride, hipStream_t st) {
#define QWENOX_Q8BF(PP)                                                               \
  case PP:                                                                            \
    k_q8g32_gemv_brow<PP, false, 128><<<(unsigned)rows, 128, 0, st>>>(                \
        q, s, x, y, rows, cols, xstride);                                             \
    return true;
  switch (P) {
    QWENOX_Q8BF(1)
    QWENOX_Q8BF(2)
    QWENOX_Q8BF(3)
    QWENOX_Q8BF(4)
    QWENOX_Q8BF(5)
    QWENOX_Q8BF(6)
    QWENOX_Q8BF(7)
    QWENOX_Q8BF(8)
    default:
      return false;
  }
#undef QWENOX_Q8BF
}

QWENOX_TU_API bool q8g32_gemv_brow_silu_st(int P, bool use_brow_r, const int8_t* q,
                                           const __half* s, const void* x, float* y,
                                           uint64_t rows, uint64_t cols, uint64_t xstride,
                                           hipStream_t st) {
  if (use_brow_r) {
    constexpr int RPB = 4;
    const unsigned grid = (unsigned)((rows + RPB - 1) / RPB);
#define QWENOX_Q8BSR(PP)                                                                   \
  case PP:                                                                                 \
    k_q8g32_gemv_brow_r<PP, 128, RPB, true><<<grid, 128, 0, st>>>(                         \
        q, s, x, y, rows, cols, xstride);                                                  \
    return true;
    switch (P) {
      QWENOX_Q8BSR(3)
      QWENOX_Q8BSR(4)
      QWENOX_Q8BSR(5)
      default:
        break;
    }
#undef QWENOX_Q8BSR
  }
#define QWENOX_Q8BS(PP)                                                                    \
  case PP:                                                                                 \
    k_q8g32_gemv_brow<PP, true, 128, true><<<(unsigned)rows, 128, 0, st>>>(                \
        q, s, x, y, rows, cols, xstride);                                                  \
    return true;
  switch (P) {
    QWENOX_Q8BS(1)
    QWENOX_Q8BS(2)
    QWENOX_Q8BS(3)
    QWENOX_Q8BS(4)
    QWENOX_Q8BS(5)
    QWENOX_Q8BS(6)
    QWENOX_Q8BS(7)
    QWENOX_Q8BS(8)
    default:
      return false;
  }
#undef QWENOX_Q8BS
}

QWENOX_TU_API void q8g32_gemv_fused4_st(int P, bool xbf16, int lpr, Q8Mat4 m, const void* x,
                                        uint64_t cols, uint64_t xstride, hipStream_t st) {
  constexpr int TPB = 256;
  uint64_t tot = 0;
  for (int i = 0; i < m.n; i++) tot += m.rows[i];
#define QWENOX_Q8F4(PP, XB, L)                                                             \
  case PP: {                                                                               \
    constexpr uint64_t rpb = (TPB / 32) * (32 / L);                                        \
    k_q8g32_gemv_fused4<PP, XB, L><<<(unsigned)((tot + rpb - 1) / rpb), TPB, 0, st>>>(     \
        m, x, cols, xstride);                                                              \
    break;                                                                                 \
  }
#define QWENOX_Q8F4_S(XB, L) \
  do {                       \
    switch (P) {             \
      QWENOX_Q8F4(1, XB, L)  \
      QWENOX_Q8F4(2, XB, L)  \
      QWENOX_Q8F4(3, XB, L)  \
      QWENOX_Q8F4(4, XB, L)  \
      QWENOX_Q8F4(5, XB, L)  \
      QWENOX_Q8F4(6, XB, L)  \
      QWENOX_Q8F4(7, XB, L)  \
      QWENOX_Q8F4(8, XB, L)  \
      default:               \
        break;               \
    }                        \
  } while (0)
  if (xbf16) {
    if (lpr == 8) QWENOX_Q8F4_S(true, 8);
    else if (lpr == 16) QWENOX_Q8F4_S(true, 16);
    else QWENOX_Q8F4_S(true, 32);
  } else {
    if (lpr == 8) QWENOX_Q8F4_S(false, 8);
    else if (lpr == 16) QWENOX_Q8F4_S(false, 16);
    else QWENOX_Q8F4_S(false, 32);
  }
#undef QWENOX_Q8F4_S
#undef QWENOX_Q8F4
}

QWENOX_TU_API void q8g32_repack_g4_st(const int8_t* q, const __half* s, uint8_t* dst,
                                      uint64_t rows, uint64_t cols, hipStream_t st) {
  const uint64_t tot = (rows >> 2) * (cols >> 5);
  k_repack_q8g32_to_g4<<<(unsigned)((tot + 255) / 256), 256, 0, st>>>(q, s, dst, rows, cols);
}

QWENOX_TU_API bool q8g32_g4_wmma_st(int P, bool xbf16, const uint8_t* w, const void* x,
                                    float* y, uint64_t rows, uint64_t cols,
                                    uint64_t xstride, hipStream_t st) {
  if (P < 1 || P > 8 || (rows & 3) || (cols & 127)) return false;
  const uint64_t ng = rows >> 2;
  const bool use_sk4 = (ng <= 512 && cols >= 2048 && (cols & 511) == 0);
  const bool w4 = (ng <= 512);
#define QWENOX_Q8G4(PP, XB)                                                                  \
  case PP:                                                                                   \
    if (use_sk4)                                                                             \
      k_q8g32_g4_wmma_sk4<PP, XB><<<(unsigned)ng, 128, 0, st>>>(                             \
          w, x, y, rows, cols, xstride);                                                     \
    else if (w4)                                                                             \
      k_q8g32_g4_wmma<PP, XB, 4><<<(unsigned)((ng + 3) / 4), 128, 0, st>>>(                  \
          w, x, y, rows, cols, xstride);                                                     \
    else                                                                                     \
      k_q8g32_g4_wmma<PP, XB, 8><<<(unsigned)((ng + 7) / 8), 256, 0, st>>>(                  \
          w, x, y, rows, cols, xstride);                                                     \
    return true;
#define QWENOX_Q8G4_S(XB) \
  do {                    \
    switch (P) {          \
      QWENOX_Q8G4(1, XB)  \
      QWENOX_Q8G4(2, XB)  \
      QWENOX_Q8G4(3, XB)  \
      QWENOX_Q8G4(4, XB)  \
      QWENOX_Q8G4(5, XB)  \
      QWENOX_Q8G4(6, XB)  \
      QWENOX_Q8G4(7, XB)  \
      QWENOX_Q8G4(8, XB)  \
      default:            \
        return false;     \
    }                     \
  } while (0)
  if (xbf16) QWENOX_Q8G4_S(true);
  else QWENOX_Q8G4_S(false);
#undef QWENOX_Q8G4_S
#undef QWENOX_Q8G4
}

QWENOX_TU_API bool q8g32_g4_wmma_fused4_st(int P, bool xbf16, Q8G4Mat4 m, const void* x,
                                           uint64_t cols, uint64_t xstride, hipStream_t st) {
  if (P < 1 || P > 8 || m.n < 1 || m.n > 4 || (cols & 127)) return false;
  uint64_t tot_grp = 0;
  for (int i = 0; i < m.n; ++i) {
    if (m.rows[i] & 3) return false;
    tot_grp += m.rows[i] >> 2;
  }
  const bool use_sk4 = (tot_grp <= 512 && cols >= 2048 && (cols & 511) == 0);
  const bool w4 = (tot_grp <= 512);
#define QWENOX_Q8G4F(PP, XB)                                                                 \
  case PP:                                                                                   \
    if (use_sk4)                                                                             \
      k_q8g32_g4_wmma_fused4_sk4<PP, XB><<<(unsigned)tot_grp, 128, 0, st>>>(                 \
          m, x, cols, xstride);                                                              \
    else if (w4)                                                                             \
      k_q8g32_g4_wmma_fused4<PP, XB, 4><<<(unsigned)((tot_grp + 3) / 4), 128, 0, st>>>(      \
          m, x, cols, xstride);                                                              \
    else                                                                                     \
      k_q8g32_g4_wmma_fused4<PP, XB, 8><<<(unsigned)((tot_grp + 7) / 8), 256, 0, st>>>(      \
          m, x, cols, xstride);                                                              \
    return true;
#define QWENOX_Q8G4F_S(XB) \
  do {                     \
    switch (P) {           \
      QWENOX_Q8G4F(1, XB)  \
      QWENOX_Q8G4F(2, XB)  \
      QWENOX_Q8G4F(3, XB)  \
      QWENOX_Q8G4F(4, XB)  \
      QWENOX_Q8G4F(5, XB)  \
      QWENOX_Q8G4F(6, XB)  \
      QWENOX_Q8G4F(7, XB)  \
      QWENOX_Q8G4F(8, XB)  \
      default:             \
        return false;      \
    }                      \
  } while (0)
  if (xbf16) QWENOX_Q8G4F_S(true);
  else QWENOX_Q8G4F_S(false);
#undef QWENOX_Q8G4F_S
#undef QWENOX_Q8G4F
}

QWENOX_TU_API void q8g32_hc_up_combine_st(int P, const int8_t* q, const __half* s,
                                          const float* t, const uint16_t* Rhat, float* x,
                                          uint16_t* xbf16, uint64_t d, uint64_t gr,
                                          hipStream_t st) {
  constexpr int TPB = 256;
  constexpr uint64_t rpb = (TPB / 32) * 4;  // LPR=8 -> 4 cols/warp -> 32 cols/block
  const unsigned grid = (unsigned)((d + rpb - 1) / rpb);
#define QWENOX_Q8HCU(PP)                                                                   \
  case PP:                                                                                 \
    k_q8g32_hc_up_combine<PP><<<grid, TPB, 0, st>>>(q, s, t, Rhat, x, xbf16, d, gr);       \
    break;
  switch (P) {
    QWENOX_Q8HCU(1)
    QWENOX_Q8HCU(2)
    QWENOX_Q8HCU(3)
    QWENOX_Q8HCU(4)
    QWENOX_Q8HCU(5)
    QWENOX_Q8HCU(6)
    QWENOX_Q8HCU(7)
    QWENOX_Q8HCU(8)
    default:
      break;
  }
#undef QWENOX_Q8HCU
}

QWENOX_TU_API void q8g32_hc_up_combine_f32_st(const int8_t* q, const __half* s, const float* t,
                                              const float* Rhat, float* x, uint64_t d,
                                              uint64_t gr, hipStream_t st) {
  constexpr int TPB = 256;
  constexpr uint64_t rpb = (TPB / 32) * 4;
  const unsigned grid = (unsigned)((d + rpb - 1) / rpb);
  k_q8g32_hc_up_combine<1, float><<<grid, TPB, 0, st>>>(q, s, t, Rhat, x, nullptr, d, gr);
}

QWENOX_TU_API void launch_k_hcf_wn_bf16(bool norm, const uint16_t* winj, int cols,
                                        const float* rh_old, float* R, const float* y,
                                        const float* nw, float* rh_new, float* w4, int d,
                                        float eps, hipStream_t st_,
                                        const float* se_ey QWENOX_DEF_ARG(nullptr),
                                        const float* se_sg QWENOX_DEF_ARG(nullptr)) {
  if (norm)
    k_hcf_wn_bf16<true><<<4, 256, 0, st_>>>(winj, cols, rh_old, R, y, nw, rh_new, w4, d, eps,
                                            se_ey, se_sg);
  else
    k_hcf_wn_bf16<false><<<4, 256, 0, st_>>>(winj, cols, rh_old, R, y, nullptr, nullptr, w4, d,
                                             eps, se_ey, se_sg);
}

QWENOX_TU_API void q8g32_gemv_multi_st(int P, bool xbf16, int lpr, const int8_t* q,
                                       const __half* s, const void* x, float* y,
                                       uint64_t rows, uint64_t cols, uint64_t xstride,
                                       hipStream_t st) {
  constexpr int TPB = 256;
#define QWENOX_Q8M(PP, XB, L)                                                         \
  case PP: {                                                                          \
    constexpr uint64_t rpb = (TPB / 32) * (32 / L);                                   \
    k_q8g32_gemv_mlpr<PP, XB, L><<<(unsigned)((rows + rpb - 1) / rpb), TPB, 0, st>>>( \
        q, s, x, y, rows, cols, xstride);                                             \
    break;                                                                            \
  }
#define QWENOX_Q8M_S(XB, L) \
  do {                      \
    switch (P) {            \
      QWENOX_Q8M(1, XB, L)  \
      QWENOX_Q8M(2, XB, L)  \
      QWENOX_Q8M(3, XB, L)  \
      QWENOX_Q8M(4, XB, L)  \
      QWENOX_Q8M(5, XB, L)  \
      QWENOX_Q8M(6, XB, L)  \
      QWENOX_Q8M(7, XB, L)  \
      QWENOX_Q8M(8, XB, L)  \
      default:              \
        break;              \
    }                       \
  } while (0)
  if (xbf16) {
    if (lpr == 8)
      QWENOX_Q8M_S(true, 8);
    else if (lpr == 16)
      QWENOX_Q8M_S(true, 16);
    else
      QWENOX_Q8M_S(true, 32);
  } else {
    if (lpr == 8)
      QWENOX_Q8M_S(false, 8);
    else if (lpr == 16)
      QWENOX_Q8M_S(false, 16);
    else
      QWENOX_Q8M_S(false, 32);
  }
#undef QWENOX_Q8M_S
#undef QWENOX_Q8M
}

QWENOX_TU_API void q8g32_gemv_small_st(int lpr, bool silu, const int8_t* q,
                                       const __half* s, const float* x, float* y,
                                       uint64_t rows, uint64_t cols, hipStream_t st) {
  constexpr int TPB = 256;
#define QWENOX_Q8S(L, SL)                                                             \
  do {                                                                                \
    constexpr uint64_t rpb = (TPB / 32) * (32 / L);                                   \
    k_q8g32_gemv_lpr<L, SL><<<(unsigned)((rows + rpb - 1) / rpb), TPB, 0, st>>>(      \
        q, s, x, y, rows, cols);                                                      \
  } while (0)
  if (silu) {
    if (lpr == 8)
      QWENOX_Q8S(8, true);
    else
      QWENOX_Q8S(32, true);
  } else {
    if (lpr == 8)
      QWENOX_Q8S(8, false);
    else
      QWENOX_Q8S(32, false);
  }
#undef QWENOX_Q8S
}

QWENOX_TU_API void f32_gemv_mr_st(int P, unsigned blocks, const float* w, const float* x,
                                  float* y, uint64_t rows, uint64_t cols, hipStream_t st_) {
#define QWENOX_F32MR(PP)                                             \
  case PP:                                                           \
    k_f32_gemv_mr<PP><<<blocks, 512, 0, st_>>>(w, x, y, rows, cols); \
    break;
  switch (P) {
    QWENOX_F32MR(1)
    QWENOX_F32MR(2)
    QWENOX_F32MR(3)
    QWENOX_F32MR(4)
    QWENOX_F32MR(5)
    QWENOX_F32MR(6)
    QWENOX_F32MR(7)
    QWENOX_F32MR(8)
    default:
      break;
  }
#undef QWENOX_F32MR
}

QWENOX_TU_API void launch_k_q4cp_gemv_gd_topk_5w_gsh(
    int gsh, int gx, int gy, int gz, int nb, int lds, const uint8_t* codes,
    const uint8_t* scales, const float* cb, const float* xs, float* out,
    const int* ids, const float* ws, uint64_t rows_per, uint64_t cols,
    uint64_t scale_stride, uint64_t x_stride, hipStream_t st_) {
  if (gsh == 2)
    k_q4cp_gemv_gd_topk_5w<2><<<dim3(gx, gy, gz), nb, lds, st_>>>(
        codes, scales, cb, xs, out, ids, ws, rows_per, cols, scale_stride, x_stride);
  else
    k_q4cp_gemv_gd_topk_5w<0><<<dim3(gx, gy, gz), nb, lds, st_>>>(
        codes, scales, cb, xs, out, ids, ws, rows_per, cols, scale_stride, x_stride);
}
