// Kernel launch wrappers for MoE/misc kernels
__global__ void k_cut_copy_f32x4(float4* __restrict__ dst,
                                 const float4* __restrict__ src, size_t n4) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n4) dst[i] = src[i];
}

template <bool Rope, class TQ>
__global__ void k_qsa_qsplit(const TQ* __restrict__ qg, const float* __restrict__ qnw,
                             float* __restrict__ qs, float* __restrict__ gs, int dh,
                             float eps, int rope_base, const float2* __restrict__ ropecs) {
  int h = blockIdx.x;
  int t = threadIdx.x;
  qg += (size_t)blockIdx.y * 2 * gridDim.x * dh;
  qs += (size_t)blockIdx.y * gridDim.x * dh;
  gs += (size_t)blockIdx.y * gridDim.x * dh;
  auto rdq = [](TQ x) -> float {
    if constexpr (sizeof(TQ) == 2) return __uint_as_float((uint32_t)x << 16);
    else return x;
  };
  __shared__ float sm[256];
  float v = (t < dh) ? rdq(qg[h * 2 * dh + t]) : 0.f;
  sm[t] = v * v;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (t < off) sm[t] += sm[t + off];
    __syncthreads();
  }
  float inv = rsqrtf(sm[0] / dh + eps);
  if (gs && t < dh) gs[h * dh + t] = rdq(qg[h * 2 * dh + dh + t]);
  if (!Rope) {
    if (t < dh) qs[h * dh + t] = v * inv * (1.f + qnw[t]);
    return;
  }
  float* q = qs + h * dh;
  if (t < 32) {
    float2 cs = ropecs[(size_t)blockIdx.y * 32 + t];
    if (g_rope_mscale != 1.f) cs.x *= g_rope_mscale, cs.y *= g_rope_mscale;
    float v1 = rdq(qg[h * 2 * dh + t + 32]);
    float x0 = v * inv * (1.f + qnw[t]);
    float x1 = v1 * inv * (1.f + qnw[t + 32]);
    q[t] = fmaf(x0, cs.x, -(x1 * cs.y));
    q[t + 32] = fmaf(x1, cs.x, x0 * cs.y);
  } else if (t >= 64 && t < dh) {
    q[t] = v * inv * (1.f + qnw[t]);
  }
  (void)rope_base;
}

template <bool Bf16>
__global__ void k_qsa_kprep(const float* __restrict__ kb, const float* __restrict__ knw,
                            float* __restrict__ kout, uint16_t* __restrict__ kc,
                            float eps, int rope_base,
                            const float2* __restrict__ ropecs,
                            const int* __restrict__ dvb) {
  if (Bf16 && dvb) kc += (size_t)(*dvb) * 512;
  int h = blockIdx.x;
  int t = threadIdx.x;
  const float* xg = kb + ((size_t)blockIdx.y * 2 + h) * 256;
  const float* wg = knw;
  float* og = kout + ((size_t)blockIdx.y * 2 + h) * 256;
  __shared__ float sm[256];
  float v = xg[t];
  sm[t] = v * v;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (t < off) sm[t] += sm[t + off];
    __syncthreads();
  }
  float inv = rsqrtf(sm[0] / 256 + eps);
  if (t < 32) {
    float2 cs = ropecs[(size_t)blockIdx.y * 32 + t];
    if (g_rope_mscale != 1.f) cs.x *= g_rope_mscale, cs.y *= g_rope_mscale;
    float v1 = xg[t + 32];
    float x0 = v * inv * (1.f + wg[t]);
    float x1 = v1 * inv * (1.f + wg[t + 32]);
    float r0 = fmaf(x0, cs.x, -(x1 * cs.y)), r1 = fmaf(x1, cs.x, x0 * cs.y);
    og[t] = r0;
    og[t + 32] = r1;
    if (Bf16) {
      uint16_t* dst = kc + (size_t)blockIdx.y * 512 + h * 256;
      dst[t] = f2bf(r0);
      dst[t + 32] = f2bf(r1);
    }
  } else if (t >= 64) {
    float o = v * inv * (1.f + wg[t]);
    og[t] = o;
    if (Bf16) kc[(size_t)blockIdx.y * 512 + h * 256 + t] = f2bf(o);
  }
  (void)rope_base;
}

QWENOX_TU_API void launch_k_qsa_kprep_v1(int gx, int gy, int gz, int nb, int lds, const float* kb, const float* knw, float* kout, uint16_t* kc, float eps, int rope_base, const float2* ropecs, const int* dvb, hipStream_t st_) {
  k_qsa_kprep<false><<<dim3(gx, gy, gz), nb, lds, st_>>>(kb, knw, kout, kc, eps, rope_base, ropecs, dvb);
}
QWENOX_TU_API void launch_k_qsa_kprep_v2(int gx, int gy, int gz, int nb, int lds, const float* kb, const float* knw, float* kout, uint16_t* kc, float eps, int rope_base, const float2* ropecs, const int* dvb, hipStream_t st_) {
  k_qsa_kprep<true><<<dim3(gx, gy, gz), nb, lds, st_>>>(kb, knw, kout, kc, eps, rope_base, ropecs, dvb);
}
QWENOX_TU_API void launch_k_qsa_qsplit_v1(int gx, int gy, int gz, int nb, int lds, const float* qg, const float* qnw, float* qs, float* gs, int dh, float eps, int rope_base, const float2* ropecs, hipStream_t st_) {
  k_qsa_qsplit<false, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(qg, qnw, qs, gs, dh, eps, rope_base, ropecs);
}
QWENOX_TU_API void launch_k_qsa_qsplit_v3(int gx, int gy, int gz, int nb, int lds, const float* qg, const float* qnw, float* qs, float* gs, int dh, float eps, int rope_base, const float2* ropecs, hipStream_t st_) {
  k_qsa_qsplit<true, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(qg, qnw, qs, gs, dh, eps, rope_base, ropecs);
}
QWENOX_TU_API void launch_k_qsa_qsplit_v2(int gx, int gy, int gz, int nb, int lds, const uint16_t* qg, const float* qnw, float* qs, float* gs, int dh, float eps, int rope_base, const float2* ropecs, hipStream_t st_) {
  k_qsa_qsplit<true, uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(qg, qnw, qs, gs, dh, eps, rope_base, ropecs);
}

QWENOX_TU_API void launch_k_viz_publish(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, VizTap d, VizTap h, int rows, int layers) {
  k_viz_publish<<<g_, b_, lds_, st_>>>(d, h, rows, layers);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_sg_10___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, float* out, int P, int Dd) {
  k_moe_reduce_pw_sg<10, __half><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_10___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, float* out, int P, int Dd) {
  k_moe_reduce_pw<10, __half><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, out, P, Dd);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_sg_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, float* out, int P, int Dd) {
  k_moe_reduce_pw_sg<10><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, const float* pw, float* out, int P, int Dd) {
  k_moe_reduce_pw<10><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, out, P, Dd);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_sg_8___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, float* out, int P, int Dd) {
  k_moe_reduce_pw_sg<8, __half><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_sg_v2_8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, const void* ey, const float* sg, void* out, int P, int Dd, bool ey_bf16, bool out_bf16) {
  if (ey_bf16 && out_bf16)      k_moe_reduce_pw_sg_v2<8, true, true><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
  else if (ey_bf16)             k_moe_reduce_pw_sg_v2<8, true, false><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
  else if (out_bf16)            k_moe_reduce_pw_sg_v2<8, false, true><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
  else                          k_moe_reduce_pw_sg_v2<8, false, false><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_sg_v2_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, const void* ey, const float* sg, void* out, int P, int Dd, bool ey_bf16, bool out_bf16) {
  if (ey_bf16 && out_bf16)      k_moe_reduce_pw_sg_v2<10, true, true><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
  else if (ey_bf16)             k_moe_reduce_pw_sg_v2<10, true, false><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
  else if (out_bf16)            k_moe_reduce_pw_sg_v2<10, false, true><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
  else                          k_moe_reduce_pw_sg_v2<10, false, false><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_8___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, float* out, int P, int Dd) {
  k_moe_reduce_pw<8, __half><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, out, P, Dd);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_sg_8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, float* out, int P, int Dd) {
  k_moe_reduce_pw_sg<8><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, out, P, Dd);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_8(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, const float* pw, float* out, int P, int Dd) {
  k_moe_reduce_pw<8><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, out, P, Dd);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_sg_hc_10___half(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __half* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, const float* w4, uint16_t* R, int P, int Dd) {
  k_moe_reduce_pw_sg_hc<10, __half><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, w4, R, P, Dd);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_sg_hc_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, const float* pw, const float* ey, const float* sg, const float* w4, uint16_t* R, int P, int Dd) {
  k_moe_reduce_pw_sg_hc<10><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, ey, sg, w4, R, P, Dd);
}

QWENOX_TU_API void launch_k_viz_top5(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* logits, int vocab, VizTap t) {
  k_viz_top5<<<g_, b_, lds_, st_>>>(logits, vocab, t);
}

QWENOX_TU_API void launch_k_cut_copy_f32x4(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, float4* dst, const float4* src, size_t n4) {
  k_cut_copy_f32x4<<<g_, b_, lds_, st_>>>(dst, src, n4);
}

QWENOX_TU_API void launch_k_moe_gather_bf16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, __hip_bfloat16* xg, const __hip_bfloat16* x, const int* tokidx, int K) {
  k_moe_gather_bf16<<<g_, b_, lds_, st_>>>(xg, x, tokidx, K);
}

QWENOX_TU_API void launch_k_moe_deq_bf16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, __hip_bfloat16* out, int rows, int cols, uint64_t scale_stride) {
  k_moe_deq_bf16<<<g_, b_, lds_, st_>>>(codes, scales, cb, out, rows, cols, scale_stride);
}

QWENOX_TU_API void launch_k_moe_silu_bf16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __hip_bfloat16* guv, __hip_bfloat16* hid, int mid, int64_t nslots) {
  k_moe_silu_bf16<<<g_, b_, lds_, st_>>>(guv, hid, mid, nslots);
}

QWENOX_TU_API void launch_k_moe_silu_f32_bf16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* guv, __hip_bfloat16* hid, int mid, int64_t nslots) {
  k_moe_silu_f32_bf16<<<g_, b_, lds_, st_>>>(guv, hid, mid, nslots);
}

QWENOX_TU_API void launch_k_moe_w4_up_true_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_x QWENOX_DEF_ARG(nullptr), uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_up<true, true><<<g_, b_, lds_, st_>>>(codes, scales, cb, x, tokidx, eoff, hid, rows_per, cols, mid, scale_stride, tiles, ntiles, packed_x, packed_hid);
}

QWENOX_TU_API void launch_k_cmp_absmax_bf16(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __hip_bfloat16* a, const __hip_bfloat16* b, int64_t n, int* out) {
  k_cmp_absmax_bf16<<<g_, b_, lds_, st_>>>(a, b, n, out);
}

QWENOX_TU_API void launch_k_moe_w4_down_false_true_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<false, true, true><<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

QWENOX_TU_API void launch_k_cmp_absmax_pw(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* ref, const __hip_bfloat16* lt, const float* pw, int npairs, int dd, int* out) {
  k_cmp_absmax_pw<<<g_, b_, lds_, st_>>>(ref, lt, pw, npairs, dd, out);
}

QWENOX_TU_API void launch_k_moe_reduce_pw_bf16_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const __hip_bfloat16* pairs, const int* pairids, const float* pw, float* out, int P, int Dd) {
  k_moe_reduce_pw_bf16<10><<<g_, b_, lds_, st_>>>(pairs, pairids, pw, out, P, Dd);
}

QWENOX_TU_API void launch_k_moe_w4_up_true_true_false_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_x QWENOX_DEF_ARG(nullptr), uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_up<true, true, false, false><<<g_, b_, lds_, st_>>>(codes, scales, cb, x, tokidx, eoff, hid, rows_per, cols, mid, scale_stride, tiles, ntiles, packed_x, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_up_true_true_true_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_x QWENOX_DEF_ARG(nullptr), uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_up<true, true, true, false><<<g_, b_, lds_, st_>>>(codes, scales, cb, x, tokidx, eoff, hid, rows_per, cols, mid, scale_stride, tiles, ntiles, packed_x, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_up_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_x QWENOX_DEF_ARG(nullptr), uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_up<true><<<g_, b_, lds_, st_>>>(codes, scales, cb, x, tokidx, eoff, hid, rows_per, cols, mid, scale_stride, tiles, ntiles, packed_x, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_up_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_x QWENOX_DEF_ARG(nullptr), uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_up<false, true><<<g_, b_, lds_, st_>>>(codes, scales, cb, x, tokidx, eoff, hid, rows_per, cols, mid, scale_stride, tiles, ntiles, packed_x, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_up(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* x, const int* tokidx, const int* eoff, float* hid, int rows_per, int cols, int mid, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_x QWENOX_DEF_ARG(nullptr), uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_up<<<g_, b_, lds_, st_>>>(codes, scales, cb, x, tokidx, eoff, hid, rows_per, cols, mid, scale_stride, tiles, ntiles, packed_x, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_down(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_down_false_true_true_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<false, true, true, false, true><<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_down_false_true_true_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<false, true, true, false><<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_down_false_true_true_true_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<false, true, true, true, true><<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_down_false_false_true_true_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<false, false, true, true, true><<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_down_false_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<false, false, true><<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_down_false_true_false_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<false, true, false, false, true><<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_down_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<false, true><<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_down_false_false_false_false_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<false, false, false, false, true><<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

QWENOX_TU_API void launch_k_moe_w4_down_false(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<false><<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

QWENOX_TU_API void launch_k_moe_reduce_fast_10(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, float* out, int P, int D) {
  k_moe_reduce_fast<10><<<g_, b_, lds_, st_>>>(pairs, pairids, out, P, D);
}

QWENOX_TU_API void launch_k_moe_reduce(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* pairs, const int* pairids, float* out, int P, int k, int D) {
  k_moe_reduce<<<g_, b_, lds_, st_>>>(pairs, pairids, out, P, k, D);
}

QWENOX_TU_API void launch_k_moe_w4_down_true_true(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* codes, const uint8_t* scales, const float* cb, const float* hid, const int* tokidx, const float* pw, const int* eoff, float* acc, int rows_per, int cols, uint64_t scale_stride, const MoeTile* tiles QWENOX_DEF_ARG(nullptr), const int* ntiles QWENOX_DEF_ARG(nullptr), const uint16_t* packed_hid QWENOX_DEF_ARG(nullptr)) {
  k_moe_w4_down<true, true><<<g_, b_, lds_, st_>>>(codes, scales, cb, hid, tokidx, pw, eoff, acc, rows_per, cols, scale_stride, tiles, ntiles, packed_hid);
}

#ifdef QWENOX_NPU
QWENOX_TU_API void launch_k_npu_enc_w(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint16_t* w, uint8_t* out, unsigned n_valid) {
  k_npu_enc_w<<<g_, b_, lds_, st_>>>(w, out, n_valid);
}
#endif

#ifdef QWENOX_NPU
QWENOX_TU_API void launch_k_npu_enc_a(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const float* x, uint8_t* out, unsigned m_valid, size_t ldx) {
  k_npu_enc_a<<<g_, b_, lds_, st_>>>(x, out, m_valid, ldx);
}
#endif

#ifdef QWENOX_NPU
QWENOX_TU_API void launch_k_npu_dec_c(dim3 g_, dim3 b_, size_t lds_, hipStream_t st_, const uint8_t* in, float* out, unsigned m_valid, unsigned n_valid, size_t out_pitch) {
  k_npu_dec_c<<<g_, b_, lds_, st_>>>(in, out, m_valid, n_valid, out_pitch);
}
#endif
