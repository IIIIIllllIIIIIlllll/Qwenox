// QSA KVT-family dispatch wrappers for 22_kernels_prefill.inc
// (shared by tu_prefill.hip and single-TU qwenox.cpp).

// bool combos at call sites: (sparse, sharedv, split) in
// {(T,T,T), (T,F,T), (T,F,F), (T,T,F), (F,F,F)}.
QWENOX_TU_API void qsa_flash_st(bool sparse, bool sharedv, bool split, int kvt,
                                const float* q, const void* kc, const void* vc, float* out,
                                int P, int dh, int hkv, int hq, const int* selected, int first,
                                const int* pos, float* pacc, float* pml, int base,
                                const int* ptab, const int* dvb, int grid_x, int grid_y,
                                hipStream_t st) {
  const dim3 grid((unsigned)grid_x, (unsigned)grid_y);
#define QSAF(S, SV, SP, KV)                                                               \
  k_qsa_flash<S, SV, KV, SP><<<grid, 128, 0, st>>>(                                       \
      q, (const KV*)kc, (const KV*)vc, out, P, dh, hkv, hq, selected, first, pos, pacc,   \
      pml, base, ptab, dvb)
#define QSAF_K(S, SV, SP)             \
  do {                                \
    if (kvt == 4)                     \
      QSAF(S, SV, SP, KvNvfp4Block);  \
    else if (kvt == 3)                \
      QSAF(S, SV, SP, KvQ8Block);     \
    else if (kvt == 2)                \
      QSAF(S, SV, SP, __half);        \
    else if (kvt == 1)                \
      QSAF(S, SV, SP, uint16_t);      \
    else                              \
      QSAF(S, SV, SP, float);         \
  } while (0)
  if (!sparse) {
    QSAF_K(false, false, false);
  } else if (split) {
    if (sharedv)
      QSAF_K(true, true, true);
    else
      QSAF_K(true, false, true);
  } else {
    if (sharedv)
      QSAF_K(true, true, false);
    else
      QSAF_K(true, false, false);
  }
#undef QSAF_K
#undef QSAF
}

QWENOX_TU_API void qsa_flash_bf16_st(int kvt, const float* q, const void* kc, const void* vc,
                                     float* out, int P, int dh, int hkv, int hq,
                                     const int* selected, int first, int kbase,
                                     const int* dvb, int grid_x, int grid_y,
                                     hipStream_t st) {
  const dim3 grid((unsigned)grid_x, (unsigned)grid_y);
#define QSAFB(KV)                                                                        \
  k_qsa_flash_bf16<KV><<<grid, 128, 0, st>>>(q, (const KV*)kc, (const KV*)vc, out, P,    \
                                             dh, hkv, hq, selected, first, kbase, dvb)
  if (kvt == 2)
    QSAFB(__half);
  else if (kvt == 1)
    QSAFB(uint16_t);
  else
    QSAFB(float);
#undef QSAFB
}

// bool combos at call sites: (tv, paged, dense) in
// {(F,F,F), (F,F,T), (F,T,F), (F,T,T), (T,F,F), (T,F,T), (T,T,F), (T,T,T)}.
#ifdef QWENOX_SPLIT_TU
#define QSA_DEF_NULL
#else
#define QSA_DEF_NULL = nullptr
#endif
QWENOX_TU_API void qsa_wmma_st(bool tv, bool paged, bool dense, int kvt, const float* q,
                               const void* kc, const void* vc, const uint16_t* vct,
                               float* out, int P, int dh, int hkv, int hq,
                               const int* selected, int first, int kbase, const int* ptab,
                               const int* dvb, int dvb_edge, int grid_x, int grid_y,
                               hipStream_t st, const uint16_t* qg_bf16 QSA_DEF_NULL,
                               uint16_t* out_bf16 QSA_DEF_NULL) {
  const dim3 grid((unsigned)grid_x, (unsigned)grid_y);
#define QSAW(TV, PG, DN, KV)                                                              \
  k_qsa_wmma<TV, PG, DN, KV><<<grid, 256, 0, st>>>(                                       \
      q, (const KV*)kc, (const KV*)vc, vct, out, P, dh, hkv, hq, selected, first, kbase,  \
      ptab, dvb, dvb_edge, qg_bf16, out_bf16)
#define QSAW_K(TV, PG, DN)             \
  do {                                 \
    if (kvt == 4)                      \
      QSAW(TV, PG, DN, KvNvfp4Block);  \
    else if (kvt == 3)                 \
      QSAW(TV, PG, DN, KvQ8Block);     \
    else if (kvt == 2)                 \
      QSAW(TV, PG, DN, __half);        \
    else                               \
      QSAW(TV, PG, DN, uint16_t);      \
  } while (0)
#define QSAW_D(TV, PG)   \
  do {                   \
    if (dense)           \
      QSAW_K(TV, PG, true); \
    else                 \
      QSAW_K(TV, PG, false); \
  } while (0)
  if (tv) {
    if (paged)
      QSAW_D(true, true);
    else
      QSAW_D(true, false);
  } else {
    if (paged)
      QSAW_D(false, true);
    else
      QSAW_D(false, false);
  }
#undef QSAW_D
#undef QSAW_K
#undef QSAW
}

// bool combos at call sites: paged in {true, false}.
QWENOX_TU_API void qsa_wmma_u_st(bool paged, int kvt, const float* q, const void* kc,
                                 const uint16_t* vct, float* out, int dh, int hkv, int hq,
                                 const uint32_t* ublk, const uint16_t* umask,
                                 const int* ucount, int cap, int g0, int kbase,
                                 const int* ptab, int dvb_P, const int* dvb,
                                 int grid_x, int grid_y, hipStream_t st,
                                 const uint16_t* qg_bf16 QSA_DEF_NULL,
                                 uint16_t* out_bf16 QSA_DEF_NULL) {
  const dim3 grid((unsigned)grid_x, (unsigned)grid_y);
#define QSAWU(PG, KV)                                                                       \
  do {                                                                                      \
    if (hq / hkv == 8)                                                                      \
      k_qsa_wmma_u<PG, KV, 2><<<grid, 256, 0, st>>>(                                        \
          q, (const KV*)kc, vct, out, dh, hkv, hq, ublk, umask, ucount, cap, g0, kbase,     \
          ptab, dvb_P, dvb, qg_bf16, out_bf16);                                             \
    else                                                                                    \
      k_qsa_wmma_u<PG, KV, 3><<<grid, 256, 0, st>>>(                                        \
          q, (const KV*)kc, vct, out, dh, hkv, hq, ublk, umask, ucount, cap, g0, kbase,     \
          ptab, dvb_P, dvb, qg_bf16, out_bf16);                                             \
  } while (0)
#define QSAWU_K(PG)             \
  do {                          \
    if (kvt == 2)               \
      QSAWU(PG, __half);        \
    else                        \
      QSAWU(PG, uint16_t);      \
  } while (0)
  if (paged)
    QSAWU_K(true);
  else
    QSAWU_K(false);
#undef QSAWU_K
#undef QSAWU
}

QWENOX_TU_API void qsa_wmma_u8_st(bool paged, int kvt, const float* q, const void* kc,
                                  const uint16_t* vct, float* out, int dh, int hkv, int hq,
                                  const uint32_t* ublk, const uint32_t* umask,
                                  const int* ucount, int cap, int g0, int kbase,
                                  const int* ptab, int dvb_P, const int* dvb,
                                  int grid_x, int grid_y, hipStream_t st,
                                  const uint16_t* qg_bf16 QSA_DEF_NULL,
                                  uint16_t* out_bf16 QSA_DEF_NULL) {
  const dim3 grid((unsigned)grid_x, (unsigned)grid_y);
#define QSAWU8(PG, KV)                                                                 \
  k_qsa_wmma_u8<PG, KV><<<grid, 256, 0, st>>>(                                         \
      q, (const KV*)kc, vct, out, dh, hkv, hq, ublk, umask, ucount, cap, g0, kbase,    \
      ptab, dvb_P, dvb, qg_bf16, out_bf16)
#define QSAWU8_K(PG)             \
  do {                           \
    if (kvt == 2)                \
      QSAWU8(PG, __half);        \
    else                         \
      QSAWU8(PG, uint16_t);      \
  } while (0)
  if (paged)
    QSAWU8_K(true);
  else
    QSAWU8_K(false);
#undef QSAWU8_K
#undef QSAWU8
}

QWENOX_TU_API void qsa_wmma_zone_st(bool paged, int kvt, const float* q_sparse,
                                    const void* kc, const uint16_t* vct,
                                    float* out_sparse, uint16_t* q16_ws,
                                    float2* ml_ws, int hkv, int hq,
                                    const int* sel_sparse, int first_abs,
                                    int nsparse, int nb_max, int b_zone,
                                    const int* ptab, hipStream_t st,
                                    const uint16_t* qg_bf16,
                                    uint16_t* out_bf16, bool use_u2,
                                    int out_pad QWENOX_DEF_ARG(0)) {
  const size_t tot4 = (size_t)nsparse * hq * 64;
  const unsigned pgrid = (unsigned)std::min<size_t>(1024, (tot4 + 255) / 256);
  if (kvt == 2)
    k_qsa_zone_pack_q<__half><<<pgrid, 256, 0, st>>>(q_sparse, q16_ws, ml_ws,
                                                     nsparse, hkv, hq);
  else
    k_qsa_zone_pack_q<uint16_t><<<pgrid, 256, 0, st>>>(q_sparse, q16_ws, ml_ws,
                                                       nsparse, hkv, hq);
  const int nzones = (nb_max + b_zone - 1) / b_zone;
  const bool fuse_last = qg_bf16 != nullptr && out_bf16 != nullptr;
#define QSAWZ_LAUNCH_1(PG, KV, HQK)                                            \
  do {                                                                         \
    for (int kvh = 0; kvh < hkv; ++kvh)                                        \
      for (int z = 0; z < nzones; ++z) {                                       \
        if (fuse_last && z == nzones - 1)                                      \
          k_qsa_wmma_zone<PG, KV, HQK, true><<<(unsigned)nsparse, 128, 0, st>>>( \
              q16_ws, (const KV*)kc, vct, out_sparse, ml_ws, sel_sparse,       \
              first_abs, nsparse, hkv, hq, kvh, z * b_zone, (z + 1) * b_zone,  \
              nb_max, ptab, qg_bf16, out_bf16, out_pad);                       \
        else                                                                   \
          k_qsa_wmma_zone<PG, KV, HQK, false><<<(unsigned)nsparse, 128, 0, st>>>( \
              q16_ws, (const KV*)kc, vct, out_sparse, ml_ws, sel_sparse,       \
              first_abs, nsparse, hkv, hq, kvh, z * b_zone, (z + 1) * b_zone,  \
              nb_max, ptab, nullptr, nullptr);                                 \
      }                                                                        \
  } while (0)
#define QSAWZ_LAUNCH_U2(PG, KV)                                                \
  do {                                                                         \
    const unsigned g2 = (unsigned)((nsparse + 1) >> 1);                        \
    for (int kvh = 0; kvh < hkv; ++kvh)                                        \
      for (int z = 0; z < nzones; ++z) {                                       \
        if (fuse_last && z == nzones - 1)                                      \
          k_qsa_wmma_zone_u2<PG, KV, true><<<g2, 128, 0, st>>>(                \
              q16_ws, (const KV*)kc, vct, out_sparse, ml_ws, sel_sparse,       \
              first_abs, nsparse, hkv, hq, kvh, z * b_zone, (z + 1) * b_zone,  \
              nb_max, ptab, qg_bf16, out_bf16);                                \
        else                                                                   \
          k_qsa_wmma_zone_u2<PG, KV, false><<<g2, 128, 0, st>>>(               \
              q16_ws, (const KV*)kc, vct, out_sparse, ml_ws, sel_sparse,       \
              first_abs, nsparse, hkv, hq, kvh, z * b_zone, (z + 1) * b_zone,  \
              nb_max, ptab, nullptr, nullptr);                                 \
      }                                                                        \
  } while (0)
#define QSAWZ_HQ(PG, KV)              \
  do {                                \
    if (hq / hkv == 8) {              \
      if (use_u2)                     \
        QSAWZ_LAUNCH_U2(PG, KV);      \
      else                            \
        QSAWZ_LAUNCH_1(PG, KV, 8);    \
    } else {                          \
      QSAWZ_LAUNCH_1(PG, KV, 12);     \
    }                                 \
  } while (0)
#define QSAWZ_K(PG)                   \
  do {                                \
    if (kvt == 2)                     \
      QSAWZ_HQ(PG, __half);           \
    else                              \
      QSAWZ_HQ(PG, uint16_t);         \
  } while (0)
  if (paged)
    QSAWZ_K(true);
  else
    QSAWZ_K(false);
#undef QSAWZ_K
#undef QSAWZ_HQ
#undef QSAWZ_LAUNCH_U2
#undef QSAWZ_LAUNCH_1
}

// bool combos at call sites: paged in {true, false}（TV/Dense 恒 false）
QWENOX_TU_API void qsa_wmma_split_st(bool paged, int kvt, const float* q,
                                     const void* kc, const void* vc,
                                     const uint16_t* vct, float* pacc,
                                     float* pml, int P, int dh, int hkv, int hq,
                                     const int* selected, int first, int kbase,
                                     const int* ptab, const int* dvb, int grid_x,
                                     int grid_y, int grid_z, hipStream_t st) {
  const dim3 grid((unsigned)grid_x, (unsigned)grid_y, (unsigned)grid_z);
#define QSAS(PG, KV)                                                          \
  k_qsa_wmma_split<false, PG, false, KV><<<grid, 256, 0, st>>>(                 \
      q, (const KV*)kc, (const KV*)vc, vct, pacc, pml, P, dh, hkv, hq, selected, \
      first, kbase, ptab, dvb)
#define QSAS_K(PG)            \
  do {                        \
    if (kvt == 4)             \
      QSAS(PG, KvNvfp4Block); \
    else if (kvt == 3)        \
      QSAS(PG, KvQ8Block);    \
    else if (kvt == 2)        \
      QSAS(PG, __half);       \
    else                      \
      QSAS(PG, uint16_t);     \
  } while (0)
  if (paged)
    QSAS_K(true);
  else
    QSAS_K(false);
#undef QSAS_K
#undef QSAS
}
