// ================== GDN chunked prefill (Phase 3b) kernels ===================

// [gdn-convl2-begin]  (sed-extracted by tools/convl2_proto.cu — keep self-contained)
// --- batched conv+silu: out[t][ch] = silu(sum_j cw[ch][j]*hist_j + cw[ch][3]*x[t])
// hist_j = x[t-3+j], t-3+j < 0 reads convst (recent 3 pre-prefill inputs, oldest
// first — matches k_gdn_conv). Not in-place: out must differ from x.
// float4 over channels (qkv % 4 == 0): per-lane op order identical to the
// scalar version -> bit-exact, 4x fewer threads.
__global__ void k_gdn_conv_b(const float* __restrict__ x, const float* __restrict__ cw,
                             const float* __restrict__ convst, float* __restrict__ out,
                             int P, int qkv) {
  int64_t i = (blockIdx.x * (int64_t)blockDim.x + threadIdx.x) * 4;
  if (i >= (int64_t)P * qkv) return;
  int t = (int)(i / qkv), ch = (int)(i - (int64_t)t * qkv);
  float4 xv = *(const float4*)(x + i);
  float4 a;
  a.x = cw[(ch + 0) * 4 + 3] * xv.x;
  a.y = cw[(ch + 1) * 4 + 3] * xv.y;
  a.z = cw[(ch + 2) * 4 + 3] * xv.z;
  a.w = cw[(ch + 3) * 4 + 3] * xv.w;
#pragma unroll
  for (int j = 0; j < 3; j++) {
    int tt = t - 3 + j;
    const float* src =
        tt >= 0 ? x + (size_t)tt * qkv + ch : convst + (tt + 3) * qkv + ch;
    float4 v = *(const float4*)src;
    a.x += cw[(ch + 0) * 4 + j] * v.x;
    a.y += cw[(ch + 1) * 4 + j] * v.y;
    a.z += cw[(ch + 2) * 4 + j] * v.z;
    a.w += cw[(ch + 3) * 4 + j] * v.w;
  }
  float4 o;
  o.x = a.x / (1.f + expf(-a.x));
  o.y = a.y / (1.f + expf(-a.y));
  o.z = a.z / (1.f + expf(-a.z));
  o.w = a.w / (1.f + expf(-a.w));
  *(float4*)(out + i) = o;
}

// --- write back conv state: convst[j] = last-3 inputs after P tokens.
// Per-channel independent; old values are read into registers before writing.
template <class TX = float>
__device__ __forceinline__ void convst_update_body(const int ch,
                                                   float* __restrict__ convst,
                                                   const TX* __restrict__ x,
                                                   int P, int qkv) {
  if (ch >= qkv) return;
  auto rd = [](TX v) -> float {
    if constexpr (sizeof(TX) == 2) return __uint_as_float((uint32_t)v << 16);
    else return v;
  };
  float o1 = convst[qkv + ch], o2 = convst[2 * qkv + ch];
  float n2 = rd(x[(size_t)(P - 1) * qkv + ch]);
  float n1 = P >= 2 ? rd(x[(size_t)(P - 2) * qkv + ch]) : o2;
  // P=1 keeps old rows 1,2; P=2 keeps only old row 2.
  float n0 = P >= 3 ? rd(x[(size_t)(P - 3) * qkv + ch]) : (P == 2 ? o2 : o1);
  convst[ch] = n0;
  convst[qkv + ch] = n1;
  convst[2 * qkv + ch] = n2;
}
template <class TX = float>
__global__ void k_convst_update(float* __restrict__ convst, const TX* __restrict__ x,
                                int P, int qkv) {
  convst_update_body(blockIdx.x * blockDim.x + threadIdx.x, convst, x, P, qkv);
}

// --- batched GDN q/k L2 norm + q scale: grid (hk, P) over [P, qkvstride] rows.
// q heads at t*qkvstride + h*dk, k heads at t*qkvstride + hk*dk + h*dk.
__global__ void k_l2norm_qk_b(float* __restrict__ qkv, int dk, float qscale,
                              int qkvstride, int hk) {
  __shared__ float sm[128];
  int h = blockIdx.x;
  int t = threadIdx.x;
  float* qh = qkv + (size_t)blockIdx.y * qkvstride + h * dk;
  float* kh = qkv + (size_t)blockIdx.y * qkvstride + (size_t)hk * dk + h * dk;
  float v = (t < dk) ? qh[t] : 0.f;
  sm[t] = v * v;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (t < off) sm[t] += sm[t + off];
    __syncthreads();
  }
  float iq = rsqrtf(sm[0] + 1e-6f);
  __syncthreads();
  float kv = (t < dk) ? kh[t] : 0.f;
  sm[t] = kv * kv;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (t < off) sm[t] += sm[t + off];
    __syncthreads();
  }
  float ik = rsqrtf(sm[0] + 1e-6f);
  if (t < dk) {
    qh[t] = v * iq * qscale;
    kh[t] = kv * ik;
  }
}

// --- fused k_gdn_conv_b + k_l2norm_qk_b (dk == 128 only). One wave32 per
// 128-channel slice of one token, float4 per lane; slices [0, nqk) are q heads
// (l2norm + qscale), [nqk, 2*nqk) k heads (l2norm), the rest v (conv only).
// Bit-identical to the pair: the conv expressions are copied verbatim (same
// fp-contraction), and the l2norm LDS tree (off = 64,32,16,8,4,2,1 over
// elements) is replayed exactly — element 4*lane+c, so off 64..4 are lane
// offsets 16..1 per component c and off 2,1 end in lane 0 as
// (s0+s2)+(s1+s3). fp contract is off in the reduction scope so v*v is not
// fused into the first add (the unfused kernel squares into LDS first).
// Saves the l2norm read+write of the q/k columns (~268 MB/layer at P=8192).
// grid (ceil(qkv/1024), P), 256 threads.
// t = row within the window x/out/convst describe (x row 0 = first row).
template <class TX = float, class TO = float>
__device__ __forceinline__ void gdn_conv_l2n_body(
    const int t, const TX* __restrict__ x, const float* __restrict__ cw,
    const float* __restrict__ convst, TO* __restrict__ out, int qkv, int nqk,
    float qscale) {
  const int lane = threadIdx.x & 31;
  const int slice = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (slice * 128 >= qkv) return;  // wave-uniform
  const int ch = slice * 128 + lane * 4;
  const int64_t i = (int64_t)t * qkv + ch;
  auto ld4 = [](const TX* p) -> float4 {
    if constexpr (sizeof(TX) == 2) {
      uint2 u = *reinterpret_cast<const uint2*>(p);
      return make_float4(__uint_as_float((u.x & 0xFFFFu) << 16),
                         __uint_as_float(u.x & 0xFFFF0000u),
                         __uint_as_float((u.y & 0xFFFFu) << 16),
                         __uint_as_float(u.y & 0xFFFF0000u));
    } else {
      return *reinterpret_cast<const float4*>(p);
    }
  };
  float4 xv = ld4(x + i);
  float4 a;
  a.x = cw[(ch + 0) * 4 + 3] * xv.x;
  a.y = cw[(ch + 1) * 4 + 3] * xv.y;
  a.z = cw[(ch + 2) * 4 + 3] * xv.z;
  a.w = cw[(ch + 3) * 4 + 3] * xv.w;
#pragma unroll
  for (int j = 0; j < 3; j++) {
    int tt = t - 3 + j;
    float4 v = tt >= 0 ? ld4(x + (size_t)tt * qkv + ch)
                       : *reinterpret_cast<const float4*>(convst + (tt + 3) * qkv + ch);
    a.x += cw[(ch + 0) * 4 + j] * v.x;
    a.y += cw[(ch + 1) * 4 + j] * v.y;
    a.z += cw[(ch + 2) * 4 + j] * v.z;
    a.w += cw[(ch + 3) * 4 + j] * v.w;
  }
  float4 o;
  o.x = a.x / (1.f + expf(-a.x));
  o.y = a.y / (1.f + expf(-a.y));
  o.z = a.z / (1.f + expf(-a.z));
  o.w = a.w / (1.f + expf(-a.w));
  if (slice < 2 * nqk) {  // wave-uniform
    // contract(off): HIP's __fmul_rn/__fadd_rn are plain * / + on amdgcn and
    // would still fuse the first square into fma(x, x, shfl) (measured).
#pragma clang fp contract(off)
    float s0 = o.x * o.x, s1 = o.y * o.y;
    float s2 = o.z * o.z, s3 = o.w * o.w;
#pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
      s0 = s0 + __shfl_down(s0, d, 32);
      s1 = s1 + __shfl_down(s1, d, 32);
      s2 = s2 + __shfl_down(s2, d, 32);
      s3 = s3 + __shfl_down(s3, d, 32);
    }
    float tot = (s0 + s2) + (s1 + s3);
    tot = __shfl(tot, 0, 32);
    const float inv = rsqrtf(tot + 1e-6f);
    if (slice < nqk) {
      o.x = o.x * inv * qscale;
      o.y = o.y * inv * qscale;
      o.z = o.z * inv * qscale;
      o.w = o.w * inv * qscale;
    } else {
      o.x = o.x * inv;
      o.y = o.y * inv;
      o.z = o.z * inv;
      o.w = o.w * inv;
    }
  }
  if constexpr (sizeof(TO) == 2) {
    uint16_t h4[4] = {
        __half_as_ushort(__float2half_rn(o.x)),
        __half_as_ushort(__float2half_rn(o.y)),
        __half_as_ushort(__float2half_rn(o.z)),
        __half_as_ushort(__float2half_rn(o.w)),
    };
    *reinterpret_cast<uint2*>(out + i) = *reinterpret_cast<const uint2*>(h4);
  } else {
    *(float4*)(out + i) = o;
  }
}
template <class TX = float, class TO = float>
__global__ void __launch_bounds__(256)
    k_gdn_conv_l2n_b(const TX* __restrict__ x, const float* __restrict__ cw,
                     const float* __restrict__ convst, TO* __restrict__ out,
                     int P, int qkv, int nqk, float qscale) {
  gdn_conv_l2n_body(blockIdx.y, x, cw, convst, out, qkv, nqk, qscale);
}

// Register sliding-window strip variant of k_gdn_conv_l2n_b: loads cw once per
// strip via float4 and shifts the 4-tap window (v0,v1,v2,xv) in registers so
// each token does 1 global x load instead of 4. Bit-identical arithmetic order.
template <class TX = float, class TO = float, int STRIP = 32>
__global__ void __launch_bounds__(256)
    k_gdn_conv_l2n_b_strip(const TX* __restrict__ x, const float* __restrict__ cw,
                           const float* __restrict__ convst, TO* __restrict__ out,
                           int P, int qkv, int nqk, float qscale) {
  const int lane = threadIdx.x & 31;
  const int slice = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (slice * 128 >= qkv) return;  // wave-uniform
  const int ch = slice * 128 + lane * 4;
  const int t0 = (int)blockIdx.y * STRIP;
  if (t0 >= P) return;
  const int t1 = t0 + STRIP < P ? t0 + STRIP : P;

  auto ld4 = [](const TX* p) -> float4 {
    if constexpr (sizeof(TX) == 2) {
      uint2 u = *reinterpret_cast<const uint2*>(p);
      return make_float4(__uint_as_float((u.x & 0xFFFFu) << 16),
                         __uint_as_float(u.x & 0xFFFF0000u),
                         __uint_as_float((u.y & 0xFFFFu) << 16),
                         __uint_as_float(u.y & 0xFFFF0000u));
    } else {
      return *reinterpret_cast<const float4*>(p);
    }
  };
  auto ld_row = [&](int tt) -> float4 {
    return tt >= 0 ? ld4(x + (size_t)tt * qkv + ch)
                   : *reinterpret_cast<const float4*>(convst + (size_t)(tt + 3) * qkv + ch);
  };

  const float4 w0 = *reinterpret_cast<const float4*>(cw + (ch + 0) * 4);
  const float4 w1 = *reinterpret_cast<const float4*>(cw + (ch + 1) * 4);
  const float4 w2 = *reinterpret_cast<const float4*>(cw + (ch + 2) * 4);
  const float4 w3 = *reinterpret_cast<const float4*>(cw + (ch + 3) * 4);

  float4 v0 = ld_row(t0 - 3);
  float4 v1 = ld_row(t0 - 2);
  float4 v2 = ld_row(t0 - 1);

  for (int t = t0; t < t1; t++) {
    const int64_t i = (int64_t)t * qkv + ch;
    const float4 xv = ld4(x + i);
    float4 a;
    {
#pragma clang fp contract(off)
      a.x = w0.w * xv.x;
      a.y = w1.w * xv.y;
      a.z = w2.w * xv.z;
      a.w = w3.w * xv.w;
    }
    a.x = fmaf(w0.x, v0.x, a.x);
    a.y = fmaf(w1.x, v0.y, a.y);
    a.z = fmaf(w2.x, v0.z, a.z);
    a.w = fmaf(w3.x, v0.w, a.w);
    a.x = fmaf(w0.y, v1.x, a.x);
    a.y = fmaf(w1.y, v1.y, a.y);
    a.z = fmaf(w2.y, v1.z, a.z);
    a.w = fmaf(w3.y, v1.w, a.w);
    a.x = fmaf(w0.z, v2.x, a.x);
    a.y = fmaf(w1.z, v2.y, a.y);
    a.z = fmaf(w2.z, v2.z, a.z);
    a.w = fmaf(w3.z, v2.w, a.w);
    v0 = v1;
    v1 = v2;
    v2 = xv;

    float4 o;
    o.x = a.x / (1.f + expf(-a.x));
    o.y = a.y / (1.f + expf(-a.y));
    o.z = a.z / (1.f + expf(-a.z));
    o.w = a.w / (1.f + expf(-a.w));
    if (slice < 2 * nqk) {  // wave-uniform
#pragma clang fp contract(off)
      float s0 = o.x * o.x, s1 = o.y * o.y;
      float s2 = o.z * o.z, s3 = o.w * o.w;
#pragma unroll
      for (int d = 16; d >= 1; d >>= 1) {
        s0 = s0 + __shfl_down(s0, d, 32);
        s1 = s1 + __shfl_down(s1, d, 32);
        s2 = s2 + __shfl_down(s2, d, 32);
        s3 = s3 + __shfl_down(s3, d, 32);
      }
      float tot = (s0 + s2) + (s1 + s3);
      tot = __shfl(tot, 0, 32);
      const float inv = rsqrtf(tot + 1e-6f);
      if (slice < nqk) {
        o.x = o.x * inv * qscale;
        o.y = o.y * inv * qscale;
        o.z = o.z * inv * qscale;
        o.w = o.w * inv * qscale;
      } else {
        o.x = o.x * inv;
        o.y = o.y * inv;
        o.z = o.z * inv;
        o.w = o.w * inv;
      }
    }
    if constexpr (sizeof(TO) == 2) {
      uint16_t h4[4] = {
          __half_as_ushort(__float2half_rn(o.x)),
          __half_as_ushort(__float2half_rn(o.y)),
          __half_as_ushort(__float2half_rn(o.z)),
          __half_as_ushort(__float2half_rn(o.w)),
      };
      *reinterpret_cast<uint2*>(out + i) = *reinterpret_cast<const uint2*>(h4);
    } else {
      *(float4*)(out + i) = o;
    }
  }
}
// [gdn-convl2-end]

// ---- Batched multi-segment verify (prefill_chunk_vseg): the GDN state ops
// of every segment in ONE launch per kernel (blockIdx.y / grid row picks the
// segment) instead of one 48-block launch per segment. Each block runs the
// same __forceinline__ body as the per-segment kernel on that segment's row
// window and slot state, so every output bit equals the per-segment launch.
// Pointers are this layer's (the host adds the gi offsets).
#ifndef QWENOX_ENGINE_KERNELS_H
struct GdnVSeg {
  float* convst;   // slot conv state (layer gi)
  float* S;        // slot recurrent state (layer gi)
  float* csnap;    // conv snapshot base for row 0 of the segment (layer gi)
  int r0, P;       // batch rows [r0, r0+P)
};
struct GdnVSegs {
  GdnVSeg s[8];
  int n;
  signed char rowseg[64];  // batch row -> segment
};
// Device int scalars set from kernel arguments, in stream order: replaces
// per-segment hipMemcpyAsync from pageable host ints (on Windows each such
// copy round-trips through the host and leaves the GPU idle).
struct I32Set {
  int* p[16];
  int v[16];
  int n;
};
#endif  // QWENOX_ENGINE_KERNELS_H
__global__ void k_set_i32(I32Set s) {
  if ((int)threadIdx.x < s.n) *s.p[threadIdx.x] = s.v[threadIdx.x];
}
// grid (10, R), 256 threads: conv+silu+l2norm; history from the row's own
// segment rows, else that segment's slot conv state.
__global__ void __launch_bounds__(256)
    k_gdn_conv_l2n_vseg(const float* __restrict__ x, const float* __restrict__ cw,
                        float* __restrict__ out, GdnVSegs sg, int qkv, int nqk,
                        float qscale) {
  const GdnVSeg& g = sg.s[sg.rowseg[blockIdx.y]];
  gdn_conv_l2n_body((int)blockIdx.y - g.r0, x + (size_t)g.r0 * qkv, cw, g.convst,
                    out + (size_t)g.r0 * qkv, qkv, nqk, qscale);
}
// grid R, 512 threads: per-row conv-state snapshot rows.
__global__ void k_convst_snap_vseg(const float* __restrict__ qkvb, GdnVSegs sg,
                                   int qkv, size_t snaptstride) {
  const GdnVSeg& g = sg.s[sg.rowseg[blockIdx.x]];
  convst_snap_body((int)blockIdx.x - g.r0, qkvb + (size_t)g.r0 * qkv, g.convst,
                   g.csnap, qkv, snaptstride);
}
// grid (ceil(qkv/256), nseg), 256 threads.
__global__ void k_convst_update_vseg(const float* __restrict__ x, GdnVSegs sg,
                                     int qkv) {
  const GdnVSeg& g = sg.s[blockIdx.y];
  convst_update_body(blockIdx.x * blockDim.x + threadIdx.x, g.convst,
                     x + (size_t)g.r0 * qkv, g.P, qkv);
}
// grid (48, nseg), 512 threads; output in place over each segment's v rows,
// slot S read-only (spec verify: k_gdn_commit installs it after acceptance).
__global__ void k_gdn_verify_vseg(float* qkv, const float* g48, const float* b48,
                                  GdnVSegs sg, int stride) {
  const GdnVSeg& g = sg.s[blockIdx.y];
  float* q = qkv + (size_t)g.r0 * stride;
  const int hv = gridDim.x;
  gdn_verify_body<true, false>(blockIdx.x, q, g48 + (size_t)g.r0 * hv,
                               b48 + (size_t)g.r0 * hv, g.S, q, g.P, stride);
}

// --- GDN chunked prefill (torch_chunk_gated_delta_rule equivalent), fp32.
// One block (256 threads) per v-head; chunks of 64 tokens serially.
// qkv: conv-ed rows [P, qkvstride]; v-head h reads q,k at kh=h/3 (GVA mapping
// of k_gdn_step: 48 v-heads share 16 k-heads), v at 4096+h*128. Output is
// written in place over v. q arrives already l2normed and scaled by
// 1/sqrt(128) (k_l2norm_qk), so no extra scale here. g/beta rows [P, 48];
// g is the per-token log-decay (chunk-local cumsum, padded zeros contribute
// nothing). S [128,128] per head is read, updated per chunk, written back.
// ws: per-head scratch [2][64][128] fp32 (value'/v_new, k_cumdecay).
// Optimized (Phase 3d-2): the naive version streamed S from global three
// times per chunk (~8MB/chunk/head) and re-read q/v rows per output element.
// Here S is processed once per chunk in 16-column LDS d-tiles that fuse
// v_new = value' - kcd@S, out = qeg@S + attn2@v_new and the S update into a
// single read+write; the v'/kcd pass maps each thread to one d-column (32
// rows) so v rows are read once with no staging; the 63-step forward
// substitution runs warp-synchronously (one warp, lanes over columns, no
// block barriers); expf(gcum) / expf(glast-gcum) are hoisted to per-chunk
// vectors (bit-identical values). Per-element accumulation orders (j/d/r
// ascending) are unchanged, so results match the naive version bit for bit.
#ifndef GDN_NT
#define GDN_NT 1024  // k_gdn_chunk block size (occupancy tuning knob)
#endif
__global__ void k_gdn_chunk(const float* __restrict__ qkv, const float* __restrict__ gb,
                            const float* __restrict__ bb, float* __restrict__ S,
                            float* __restrict__ out, float* __restrict__ ws, int P,
                            int qkvstride) {
  const int CH = 64, DK = 128;
  const int NT = GDN_NT;  // launch bound: blockDim.x must match
  int h = blockIdx.x;
  int hv = gridDim.x;
  int kh = h / (hv >> 4);
  int tid = threadIdx.x;
  __shared__ float s_k[CH][DK + 4];  // row pad: 32-way bank conflicts -> 4-way
  __shared__ float s_attn[CH][CH];
  __shared__ float s_extra[3072];  // q quarter tile [16][128] | S tile [128][16] + vnew [64][16]
  __shared__ float s_gcum[CH], s_beta[CH], s_eg[CH], s_glast;
  // s_beta is reused for expf(glast-gcum) after the v'/kcd pass
  S += (size_t)h * DK * DK;
  float* wvp = ws + (size_t)h * 2 * CH * DK;  // value' then v_new
  float* wkcd = wvp + CH * DK;                // k_cumdecay
  int nchunks = (P + CH - 1) / CH;
  for (int c = 0; c < nchunks; c++) {
    int t0 = c * CH;
    // load k tile, g, beta; per-chunk cumsum of g (pad rows: k=0, g=0, beta=0)
    for (int i = tid; i < CH * DK; i += NT) {
      int t = i / DK, d = i % DK;
      s_k[t][d] =
          (t0 + t < P) ? qkv[(size_t)(t0 + t) * qkvstride + 2048 + kh * DK + d] : 0.f;
    }
    if (tid < CH) {
      s_gcum[tid] = (t0 + tid < P) ? gb[(size_t)(t0 + tid) * hv + h] : 0.f;
      s_beta[tid] = (t0 + tid < P) ? bb[(size_t)(t0 + tid) * hv + h] : 0.f;
    }
    __syncthreads();
    if (tid == 0) {
      float acc = 0.f;
      for (int i = 0; i < CH; i++) {
        acc += s_gcum[i];
        s_gcum[i] = acc;
      }
      s_glast = s_gcum[CH - 1];
    }
    __syncthreads();
    if (tid < CH) s_eg[tid] = expf(s_gcum[tid]);
    // attn[r][j] = -beta[r] * (k[r].k[j]) * exp(gcum[r]-gcum[j]) for j < r, else 0
    for (int i = tid; i < CH * CH; i += NT) {
      int r = i / CH, j = i % CH;
      float a = 0.f;
      if (j < r) {
        float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
        for (int d = 0; d < DK; d += 4) {
          e0 += s_k[r][d] * s_k[j][d];
          e1 += s_k[r][d + 1] * s_k[j][d + 1];
          e2 += s_k[r][d + 2] * s_k[j][d + 2];
          e3 += s_k[r][d + 3] * s_k[j][d + 3];
        }
        float dot = (e0 + e1) + (e2 + e3);
        a = -s_beta[r] * dot * expf(s_gcum[r] - s_gcum[j]);
      }
      s_attn[r][j] = a;
    }
    __syncthreads();
    // forward substitution: attn[i,:i] += sum_m attn[i,m](old) * attn[m,:i](updated).
    // Rows are serially dependent; one warp processes them with lanes over
    // columns (m ascending per element — same order as the naive loop).
    {
      // NT threads = NT/64 m-groups (tid>>6) x 64 columns (tid&63); per row each
      // group sums its strided m range into s_extra, then group 0 merges.
      const int j = tid & (CH - 1), mg = tid >> 6;
      for (int i = 1; i < CH; i++) {
        float p = 0.f;
        for (int m = mg; m < i; m += NT / CH) p += s_attn[i][m] * s_attn[m][j];
        s_extra[mg * CH + j] = p;
        __syncthreads();
        if (mg == 0 && j < i) {
          float s = s_attn[i][j];
#pragma unroll
          for (int g = 0; g < NT / CH; g += 2)
            s += s_extra[g * CH + j] + s_extra[(g + 1) * CH + j];
          s_attn[i][j] = s;
        }
        __syncthreads();
      }
    }
    __syncthreads();
    if (tid < CH) s_attn[tid][tid] += 1.f;
    __syncthreads();
    // value' = attn @ (v*beta); k_cumdecay = attn @ (k*beta*exp(gcum)).
    // Thread owns one d-column (rows r = tid/128 + 2n): each v row is loaded
    // once per thread and s_attn[r][j] reads broadcast within thread pairs.
    {
      const int d = tid & (DK - 1);
      float av[CH * DK / NT], ak[CH * DK / NT];
#pragma unroll
      for (int n = 0; n < CH * DK / NT; n++) av[n] = 0.f, ak[n] = 0.f;
      // software-pipeline the global v row reads one step ahead
      float vj_nxt = (t0 < P) ? qkv[(size_t)t0 * qkvstride + 4096 + h * DK + d] : 0.f;
      for (int j = 0; j < CH; j++) {
        float vj = vj_nxt;
        if (j + 1 < CH) {
          int tn = t0 + j + 1;
          vj_nxt = (tn < P) ? qkv[(size_t)tn * qkvstride + 4096 + h * DK + d] : 0.f;
        }
        float vjb = vj * s_beta[j];
        float kjb = s_k[j][d] * s_beta[j] * s_eg[j];
        int r = tid >> 7;
#pragma unroll
        for (int n = 0; n < CH * DK / NT; n++, r += NT / DK) {
          float a = s_attn[r][j];
          av[n] += a * vjb;
          ak[n] += a * kjb;
        }
      }
      int r = tid >> 7;
#pragma unroll
      for (int n = 0; n < CH * DK / NT; n++, r += NT / DK) {
        wvp[r * DK + d] = av[n];
        wkcd[r * DK + d] = ak[n];
      }
    }
    __syncthreads();
    // attn2[r][j] = (q[r].k[j]) * exp(gcum[r]-gcum[j]) for j <= r (overwrite
    // s_attn); q staged in 16-row quarter tiles
    for (int q0 = 0; q0 < CH; q0 += 16) {
      for (int i = tid; i < 16 * DK; i += NT) {
        int t = i / DK, dd = i % DK;
        s_extra[i] = (t0 + q0 + t < P)
                         ? qkv[(size_t)(t0 + q0 + t) * qkvstride + kh * DK + dd]
                         : 0.f;
      }
      __syncthreads();
      for (int i = tid; i < 16 * CH; i += NT) {
        int r = q0 + i / CH, j = i % CH;
        float a = 0.f;
        if (j <= r && t0 + r < P) {
          const float* qr = &s_extra[(i / CH) * DK];
          float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
          for (int dd = 0; dd < DK; dd += 4) {
            e0 += qr[dd] * s_k[j][dd];
            e1 += qr[dd + 1] * s_k[j][dd + 1];
            e2 += qr[dd + 2] * s_k[j][dd + 2];
            e3 += qr[dd + 3] * s_k[j][dd + 3];
          }
          float dot = (e0 + e1) + (e2 + e3);
          a = dot * expf(s_gcum[r] - s_gcum[j]);
        }
        s_attn[r][j] = a;
      }
      __syncthreads();
    }
    // fused d-tile pass over S (16 columns per tile): v_new, out, S update.
    // expf(glast - gcum) reuses s_beta (dead after the v'/kcd pass)
    if (tid < CH) s_beta[tid] = expf(s_glast - s_gcum[tid]);
    float egl = expf(s_glast);
    __syncthreads();
    float* s_St = s_extra;          // [DK][16]
    float* s_vn = s_extra + 2048;   // [CH][16]
    const int dc = tid & 15;
    const int RPT = CH * 16 / NT;   // S-phase rows per thread
    const int JPT = DK * 16 / NT;   // S-phase j-rows per thread
    const int RG = NT / 16;         // row-group stride
    for (int d0 = 0; d0 < DK; d0 += 16) {
      for (int i = tid; i < DK * 16; i += NT) s_St[i] = S[(i / 16) * DK + d0 + (i % 16)];
      __syncthreads();
      // v_new[r][dc] = value'[r][d] - kcd[r] . S[:, d]  (j ascending)
      {
        // j-outer: s_St tile loads shared across the rows per thread
        int r = tid >> 4;
        const float* w0 = wkcd + r * DK;
        float e[RPT][4];
#pragma unroll
        for (int n = 0; n < RPT; n++)
#pragma unroll
          for (int u = 0; u < 4; u++) e[n][u] = 0.f;
        for (int j = 0; j < DK; j += 4) {
          float s0 = s_St[j * 16 + dc], s1 = s_St[(j + 1) * 16 + dc];
          float s2 = s_St[(j + 2) * 16 + dc], s3 = s_St[(j + 3) * 16 + dc];
#pragma unroll
          for (int n = 0; n < RPT; n++) {
            float4 w = *(const float4*)(w0 + n * RG * DK + j);
            e[n][0] += w.x * s0;
            e[n][1] += w.y * s1;
            e[n][2] += w.z * s2;
            e[n][3] += w.w * s3;
          }
        }
#pragma unroll
        for (int n = 0; n < RPT; n++, r += RG)
          s_vn[r * 16 + dc] =
              wvp[r * DK + d0 + dc] - ((e[n][0] + e[n][1]) + (e[n][2] + e[n][3]));
      }
      __syncthreads();
      // out[r][d] = (q[r]*exp(gcum[r])) . S[:, d] + attn2[r] . v_new[:, d]
      {
        // j-outer with row accumulators: s_St / s_vn loads shared across rows
        int r = tid >> 4;
        const float* q0 = qkv + kh * DK;
        bool v[RPT];
        float eg[RPT], o[RPT];
#pragma unroll
        for (int n = 0; n < RPT; n++) {
          v[n] = (t0 + r + n * RG) < P;
          eg[n] = s_eg[r + n * RG];
          o[n] = 0.f;
        }
        for (int j = 0; j < DK; j += 4) {
          float s0 = s_St[j * 16 + dc], s1 = s_St[(j + 1) * 16 + dc];
          float s2 = s_St[(j + 2) * 16 + dc], s3 = s_St[(j + 3) * 16 + dc];
#pragma unroll
          for (int n = 0; n < RPT; n++) {
            const float* qr = q0 + (size_t)(v[n] ? t0 + r + n * RG : t0) * qkvstride;
            float4 q4 = *(const float4*)(qr + j);
            o[n] += q4.x * s0 + q4.y * s1 + q4.z * s2 + q4.w * s3;
          }
        }
#pragma unroll
        for (int n = 0; n < RPT; n++) o[n] *= eg[n];
        for (int j = 0; j < CH; j++) {
          float vn = s_vn[j * 16 + dc];
#pragma unroll
          for (int n = 0; n < RPT; n++)
            o[n] += ((const float*)s_attn)[(r + n * RG) * CH + j] * vn;
        }
#pragma unroll
        for (int n = 0; n < RPT; n++)
          if (v[n])
            out[(size_t)(t0 + r + n * RG) * qkvstride + 4096 + h * DK + d0 + dc] = o[n];
      }
      // S[j][d] = S[j][d]*exp(glast) + sum_r k[r][j]*exp(glast-gcum[r])*vnew[r][d]
      {
        // r-outer with j accumulators: s_vn / s_beta loads shared across j
        int j0 = tid >> 4;
        float a[JPT];
#pragma unroll
        for (int n = 0; n < JPT; n++) a[n] = 0.f;
        for (int r = 0; r < CH; r++) {
          float vn = s_vn[r * 16 + dc];
          float bt = s_beta[r];
          const float* kr = &s_k[r][0];
#pragma unroll
          for (int n = 0; n < JPT; n++) a[n] += kr[j0 + n * RG] * bt * vn;
        }
#pragma unroll
        for (int n = 0; n < JPT; n++) {
          int j = j0 + n * RG;
          S[j * DK + d0 + dc] = s_St[j * 16 + dc] * egl + a[n];
        }
      }
      __syncthreads();
    }
  }
}

// --- Phase 3b split: k_gdn_chunk as an intra/inter kernel pair --------------
// k_gdn_intra is state-independent: one block per (chunk, head), grid
// (nchunks, 48); it runs the load/cumsum/attn/forward-substitution/value'/kcd/
// attn2 phases verbatim from k_gdn_chunk and stages the chunk-local results
// fp32 in ws. k_gdn_inter keeps the per-head serial chunk scan but only runs
// the fused d-tile pass (v_new / out / S update), re-reading k and q from qkv
// (out still overwrites the v segment in place; v was fully consumed by
// k_gdn_intra). All per-element accumulation orders (j/d/r ascending) and the
// hoisted expf() values match k_gdn_chunk, so out and S are bit-identical to
// the single-kernel path. QWENOX_GDN_NOSPLIT=1 selects the old kernel instead.
// Workspace layout per (chunk c, head h), base = ws + (c*48+h)*GDN_SPLIT_WS_FLOATS:
//   [0,64) gcum (inclusive; [63] = glast) | [64,4160) attn2 [64][64] |
//   [4160,12352) value' [64][128] | [12352,20544) kcd [64][128]
//   (20544 floats = 80.25 KiB per chunk-head; 16B-aligned sections)
#define GDN_WS_ATTN2 64
#define GDN_WS_VP (GDN_WS_ATTN2 + 64 * 64)
#define GDN_WS_KCD (GDN_WS_VP + 64 * 128)
#define GDN_SPLIT_WS_FLOATS (GDN_WS_KCD + 64 * 128)
// dev-only per-phase clock64 accounting (build with -DQWENOX_PHASE_PROF;
// zeroed per prefill_chunk call, dumped on QWENOX_PHASE_PROF env). Slots:
// 0 staging+cumsum, 1 attn dots, 2 solve, 3 vp/kcd, 4 attn2+writeout,
// 5 strip S staging, 6 strip v_new, 7 strip out, 8 strip S update,
// 9 intra total, 10 strip total (per-block cycles, tid0 atomicAdd).
#ifdef QWENOX_PHASE_PROF
__device__ unsigned long long g_ph[16];
// gfx1151 has no s_memrealtime; clock64 is per-CU. Compiler barriers pin the
// reads in place, and the guard drops wrapped/preempted samples (2^64 junk
// seen with the unguarded version).
__device__ __forceinline__ long long ph_clk() {
  __asm__ volatile("" ::: "memory");
  long long v = clock64();
  __asm__ volatile("" ::: "memory");
  return v;
}
#define PH_DECL(t) long long t = ph_clk()
#define PH_ACC(slot, t)                          \
  do {                                           \
    __syncthreads();                             \
    long long e = ph_clk();                      \
    long long d = e - (t);                       \
    if (threadIdx.x == 0 && d >= 0 && d < (1LL << 40)) \
      atomicAdd(&g_ph[slot], (unsigned long long)d); \
  } while (0)
#else
#define PH_DECL(t)
#define PH_ACC(slot, t)
#endif
#ifndef GDN_NT_INTRA
// NOTE: values other than GDN_NT change the forward-substitution m-grouping
// and break bit-identity with k_gdn_chunk (still well within ktest tolerance).
#define GDN_NT_INTRA GDN_NT
#endif

// k_gdn_intra is templated on the block size; NT=GDN_NT keeps the
// forward-substitution m-grouping (and thus the results) bit-identical to
// k_gdn_chunk. (gfx1151 has only 64 KiB LDS per WGP, so the ~63 KiB block
// can never co-reside with a second one — smaller NT does not raise
// occupancy; measured 512 threads merely trades barrier cost for compute.)
template <int NT, bool WaveSolve = false, bool Ut5 = false>
__global__ void k_gdn_intra(const float* __restrict__ qkv, const float* __restrict__ gb,
                            const float* __restrict__ bb, float* __restrict__ ws, int P,
                            int qkvstride) {
  const int CH = 64, DK = 128;
  int c = blockIdx.x, h = blockIdx.y;
  int hv = gridDim.y;
  int kh = h / (hv >> 4);
  int tid = threadIdx.x;
  __shared__ float s_k[CH][DK + 4];  // row pad: 32-way bank conflicts -> 4-way
  __shared__ float s_attn[CH][CH];
  __shared__ float s_extra[3072];  // q quarter tile [16][128]
  __shared__ float s_gcum[CH], s_beta[CH], s_eg[CH], s_glast;
  float* wsb = ws + ((size_t)c * hv + h) * GDN_SPLIT_WS_FLOATS;
  float* wvp = wsb + GDN_WS_VP;    // value'
  float* wkcd = wsb + GDN_WS_KCD;  // k_cumdecay
  int t0 = c * CH;
  PH_DECL(tk);
  // load k tile, g, beta; per-chunk cumsum of g (pad rows: k=0, g=0, beta=0)
  for (int i = tid; i < CH * DK; i += NT) {
    int t = i / DK, d = i % DK;
    s_k[t][d] =
        (t0 + t < P) ? qkv[(size_t)(t0 + t) * qkvstride + 2048 + kh * DK + d] : 0.f;
  }
  if (tid < CH) {
    s_gcum[tid] = (t0 + tid < P) ? gb[(size_t)(t0 + tid) * hv + h] : 0.f;
    s_beta[tid] = (t0 + tid < P) ? bb[(size_t)(t0 + tid) * hv + h] : 0.f;
  }
  __syncthreads();
  if (tid == 0) {
    float acc = 0.f;
    for (int i = 0; i < CH; i++) {
      acc += s_gcum[i];
      s_gcum[i] = acc;
    }
    s_glast = s_gcum[CH - 1];
  }
  __syncthreads();
  if (tid < CH) {
    s_eg[tid] = expf(s_gcum[tid]);
    wsb[tid] = s_gcum[tid];  // stage gcum for k_gdn_inter
  }
  PH_ACC(0, tk);
  PH_DECL(t1);
  // attn[r][j] = -beta[r] * (k[r].k[j]) * exp(gcum[r]-gcum[j]) for j < r, else 0
  for (int i = tid; i < CH * CH; i += NT) {
    int r = i / CH, j = i % CH;
    float a = 0.f;
    if (j < r) {
      float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
      for (int d = 0; d < DK; d += 4) {
        e0 += s_k[r][d] * s_k[j][d];
        e1 += s_k[r][d + 1] * s_k[j][d + 1];
        e2 += s_k[r][d + 2] * s_k[j][d + 2];
        e3 += s_k[r][d + 3] * s_k[j][d + 3];
      }
      float dot = (e0 + e1) + (e2 + e3);
      a = -s_beta[r] * dot * expf(s_gcum[r] - s_gcum[j]);
    }
    s_attn[r][j] = a;
  }
  __syncthreads();
  PH_ACC(1, t1);
  PH_DECL(t2);
  if constexpr (Ut5) {
  // ut5-style blocked inverse of (I - A), A strictly lower in s_attn.
  // Diagonal 16x16 blocks: the same serial row recurrence as WaveSolve on
  // four independent 256-thread groups; off-block T entries are exact zeros
  // in the full recurrence, so diag blocks stay bit-identical. Off-diagonal
  // blocks: T_jb = D_j^-1 . (A_jb + sum_{k=b}^{j-1} A_jk T_kb) in three
  // dependency stages of 16x16x16 fp32 tile GEMMs (reassociation only).
  // s_extra layout: U tiles [0,768), T tiles [1024,2560); slot of (j,b) is
  // tl = j*(j-1)/2 + b.
  static_assert(NT == 1024, "ut5 solve uses 4x256 threads");
  {
    const int g = tid >> 8, el = tid & 255;
    const int er = el >> 4, ec = el & 15;
    {
      const int col = er, mg = ec, base = g * 16;
      float solved = 0.f;
      for (int i = 1; i < 16; ++i) {
        float p = 0.f;
        if (mg < i) p = s_attn[base + i][base + mg] * solved;
        float pair = p + __shfl_xor_sync(~0ull, p, 1, 16);
        float value = s_attn[base + i][base + col];
#pragma unroll
        for (int gg = 0; gg < 16; gg += 2)
          value += __shfl_sync(~0ull, pair, gg, 16);
        if (i == mg && col < i) solved = value;
      }
      __syncthreads();  // all warps done reading A before it is overwritten
      if (col < mg) s_attn[base + mg][base + col] = solved;
    }
    __syncthreads();
    // stage A: T_10, T_21, T_32 (U = A_jb + A_jb . S_bb)
    if (g < 3) {
      const int j = g + 1, b = g;
      float a[16];
#pragma unroll
      for (int n = 0; n < 16; n++) a[n] = s_attn[j * 16 + er][b * 16 + n];
      float u = a[ec];
#pragma unroll
      for (int n = 0; n < 16; n++)
        u += a[n] * s_attn[b * 16 + n][b * 16 + ec];
      s_extra[g * 256 + el] = u;
    }
    __syncthreads();
    if (g < 3) {
      const int j = g + 1, b = g;
      float sj[16];
#pragma unroll
      for (int m = 0; m < 16; m++) sj[m] = s_attn[j * 16 + er][j * 16 + m];
      float t = s_extra[g * 256 + el];
#pragma unroll
      for (int m = 0; m < 16; m++)
        t += sj[m] * s_extra[g * 256 + m * 16 + ec];
      s_extra[1024 + (j * (j - 1) / 2 + b) * 256 + el] = t;
    }
    __syncthreads();
    // stage B: T_20, T_31 (U = A_jb + A_jb . S_bb + A_j,b+1 . T_b+1,b)
    if (g < 2) {
      const int j = g + 2, b = g;
      float a0[16], a1[16];
#pragma unroll
      for (int n = 0; n < 16; n++) {
        a0[n] = s_attn[j * 16 + er][b * 16 + n];
        a1[n] = s_attn[j * 16 + er][(b + 1) * 16 + n];
      }
      float u = a0[ec];
#pragma unroll
      for (int n = 0; n < 16; n++) {
        u += a0[n] * s_attn[b * 16 + n][b * 16 + ec];
        u += a1[n] * s_extra[1024 + ((b + 1) * b / 2 + b) * 256 + n * 16 + ec];
      }
      s_extra[g * 256 + el] = u;
    }
    __syncthreads();
    if (g < 2) {
      const int j = g + 2, b = g;
      float sj[16];
#pragma unroll
      for (int m = 0; m < 16; m++) sj[m] = s_attn[j * 16 + er][j * 16 + m];
      float t = s_extra[g * 256 + el];
#pragma unroll
      for (int m = 0; m < 16; m++)
        t += sj[m] * s_extra[g * 256 + m * 16 + ec];
      s_extra[1024 + (j * (j - 1) / 2 + b) * 256 + el] = t;
    }
    __syncthreads();
    // stage C: T_30 (U = A_30 + A_30.S_00 + A_31.T_10 + A_32.T_20)
    if (g == 0) {
      float a0[16], a1[16], a2[16];
#pragma unroll
      for (int n = 0; n < 16; n++) {
        a0[n] = s_attn[48 + er][n];
        a1[n] = s_attn[48 + er][16 + n];
        a2[n] = s_attn[48 + er][32 + n];
      }
      float u = a0[ec];
#pragma unroll
      for (int n = 0; n < 16; n++) {
        u += a0[n] * s_attn[n][ec];
        u += a1[n] * s_extra[1024 + n * 16 + ec];        // T_10
        u += a2[n] * s_extra[1024 + 256 + n * 16 + ec];  // T_20
      }
      s_extra[el] = u;
    }
    __syncthreads();
    if (g == 0) {
      float sj[16];
#pragma unroll
      for (int m = 0; m < 16; m++) sj[m] = s_attn[48 + er][48 + m];
      float t = s_extra[el];
#pragma unroll
      for (int m = 0; m < 16; m++)
        t += sj[m] * s_extra[m * 16 + ec];
      s_extra[1024 + 3 * 256 + el] = t;
    }
    __syncthreads();
    // publish the off-diagonal blocks into s_attn
    for (int j = 1; j < 4; j++)
      for (int b = 0; b < j; b++) {
        const int tl = j * (j - 1) / 2 + b;
        for (int e = tid; e < 256; e += NT)
          s_attn[j * 16 + (e >> 4)][b * 16 + (e & 15)] =
              s_extra[1024 + tl * 256 + e];
      }
  }

  } else if constexpr (WaveSolve) {
  // Each 16-lane group owns a column of the triangular inverse. Lane g
  // keeps rows g,g+16,g+32,g+48 in registers. Preserve the old 16 partial
  // sums and its sequential pair merges, without publishing every row in LDS.
  static_assert(NT == 1024, "the bit-exact solve uses 16 m-groups");
  {
    const int col = tid / 16, mg = tid % 16;
    float solved[4] = {};
    for (int i = 1; i < CH; ++i) {
      float p = 0.f;
#pragma unroll
      for (int slot = 0; slot < 4; ++slot) {
        int m = mg + 16 * slot;
        if (m < i) p += s_attn[i][m] * solved[slot];
      }
      float pair = p + __shfl_xor_sync(~0ull, p, 1, 16);
      float value = s_attn[i][col];
#pragma unroll
      for (int g = 0; g < 16; g += 2)
        value += __shfl_sync(~0ull, pair, g, 16);
#pragma unroll
      for (int slot = 0; slot < 4; ++slot)
        if (i == mg + 16 * slot && col < i) solved[slot] = value;
    }
    // The attn2 workspace is not live yet. Use it as a transpose buffer;
    // all waves must finish reading the original matrix before LDS changes.
#pragma unroll
    for (int slot = 0; slot < 4; ++slot)
      wsb[GDN_WS_ATTN2 + col * CH + mg + 16 * slot] = solved[slot];
    __syncthreads();
    for (int i = tid; i < CH * CH; i += NT)
      s_attn[i / CH][i % CH] = wsb[GDN_WS_ATTN2 + (i % CH) * CH + i / CH];
  }

  } else {
  // forward substitution: attn[i,:i] += sum_m attn[i,m](old) * attn[m,:i](updated).
  // Rows are serially dependent; one warp processes them with lanes over
  // columns (m ascending per element — same order as the naive loop).
  {
    // NT threads = NT/64 m-groups (tid>>6) x 64 columns (tid&63); per row each
    // group sums its strided m range into s_extra, then group 0 merges.
    const int j = tid & (CH - 1), mg = tid >> 6;
    for (int i = 1; i < CH; i++) {
      float p = 0.f;
      for (int m = mg; m < i; m += NT / CH) p += s_attn[i][m] * s_attn[m][j];
      s_extra[mg * CH + j] = p;
      __syncthreads();
      if (mg == 0 && j < i) {
        float s = s_attn[i][j];
#pragma unroll
        for (int g = 0; g < NT / CH; g += 2)
          s += s_extra[g * CH + j] + s_extra[(g + 1) * CH + j];
        s_attn[i][j] = s;
      }
      __syncthreads();
    }
  }

  }
  __syncthreads();
  PH_ACC(2, t2);
  PH_DECL(t3);
  if (tid < CH) s_attn[tid][tid] += 1.f;
  __syncthreads();
  // value' = attn @ (v*beta); k_cumdecay = attn @ (k*beta*exp(gcum)).
  // Thread owns one d-column (rows r = tid/128 + 2n). v rows are staged
  // through s_extra in 16-row bands (s_extra is dead between the substitution
  // and the attn2 q staging) so the 64 serial global-read latencies collapse
  // into four coalesced band loads; s_attn[r][j] reads broadcast within
  // thread pairs. Values and accumulation order are unchanged.
  {
    const int d = tid & (DK - 1);
    float av[CH * DK / NT], ak[CH * DK / NT];
#pragma unroll
    for (int n = 0; n < CH * DK / NT; n++) av[n] = 0.f, ak[n] = 0.f;
    const int BAND = 16;
    for (int j0 = 0; j0 < CH; j0 += BAND) {
      for (int i = tid; i < BAND * DK; i += NT) {
        int t = i / DK, dd = i % DK;
        s_extra[i] = (t0 + j0 + t < P)
                         ? qkv[(size_t)(t0 + j0 + t) * qkvstride + 4096 + h * DK + dd]
                         : 0.f;
      }
      __syncthreads();
      for (int jj = 0; jj < BAND; jj++) {
        int j = j0 + jj;
        float vjb = s_extra[jj * DK + d] * s_beta[j];
        float kjb = s_k[j][d] * s_beta[j] * s_eg[j];
        int r = tid >> 7;
#pragma unroll
        for (int n = 0; n < CH * DK / NT; n++, r += NT / DK) {
          float a = s_attn[r][j];
          av[n] += a * vjb;
          ak[n] += a * kjb;
        }
      }
      __syncthreads();
    }
    int r = tid >> 7;
#pragma unroll
    for (int n = 0; n < CH * DK / NT; n++, r += NT / DK) {
      wvp[r * DK + d] = av[n];
      wkcd[r * DK + d] = ak[n];
    }
  }
  __syncthreads();
  PH_ACC(3, t3);
  PH_DECL(t4);
  // attn2[r][j] = (q[r].k[j]) * exp(gcum[r]-gcum[j]) for j <= r (overwrite
  // s_attn); q staged in 16-row quarter tiles
  for (int q0 = 0; q0 < CH; q0 += 16) {
    for (int i = tid; i < 16 * DK; i += NT) {
      int t = i / DK, dd = i % DK;
      s_extra[i] = (t0 + q0 + t < P)
                       ? qkv[(size_t)(t0 + q0 + t) * qkvstride + kh * DK + dd]
                       : 0.f;
    }
    __syncthreads();
    for (int i = tid; i < 16 * CH; i += NT) {
      int r = q0 + i / CH, j = i % CH;
      float a = 0.f;
      if (j <= r && t0 + r < P) {
        const float* qr = &s_extra[(i / CH) * DK];
        float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
        for (int dd = 0; dd < DK; dd += 4) {
          e0 += qr[dd] * s_k[j][dd];
          e1 += qr[dd + 1] * s_k[j][dd + 1];
          e2 += qr[dd + 2] * s_k[j][dd + 2];
          e3 += qr[dd + 3] * s_k[j][dd + 3];
        }
        float dot = (e0 + e1) + (e2 + e3);
        a = dot * expf(s_gcum[r] - s_gcum[j]);
      }
      s_attn[r][j] = a;
    }
    __syncthreads();
  }
  // stage attn2 for k_gdn_inter
  for (int i = tid; i < CH * CH; i += NT) wsb[GDN_WS_ATTN2 + i] = ((const float*)s_attn)[i];
  PH_ACC(4, t4);
  PH_ACC(9, tk);
}

// QWENOX_GDN_PIPE2: fp16-resident k_gdn_intra with WMMA matrix phases and a
// 64-chunk loop per block, grid (ceil(nchunks/64), 48). Same ws layout and
// phase math as k_gdn_intra (ut5 solve verbatim), but k/v/q tiles live in
// LDS as fp16 and the attn/vp/kcd/attn2 dots run on WMMA. fp16 input
// rounding makes this NOT bit-exact (proto vs the fp32 kernel at P=8192:
// fro-rel 0.019%); wall 7.8 ms vs 21.9 ms for the fp32 reference
// (tools/gdn_pipe_proto.cu V13 @ ncpb=64).
#define GDN_PIPE2_NCPB 64

using gdn2_shortx16 = __attribute__((ext_vector_type(16))) short;
using gdn2_floatx8 = __attribute__((ext_vector_type(8))) float;
__device__ __forceinline__ uint16_t gdn2_f2h(float f) {
  return __half_as_ushort(__float2half_rn(f));
}
__device__ __forceinline__ float gdn2_h2f(uint16_t u) {
  return __half2float(__ushort_as_half(u));
}
__device__ __forceinline__ gdn2_shortx16 gdn2_ld16(const uint16_t* p) {
  short tmp[16];
  *(uint4*)&tmp[0] = *(const uint4*)p;
  *(uint4*)&tmp[8] = *(const uint4*)(p + 8);
  gdn2_shortx16 v;
  memcpy(&v, tmp, 32);
  return v;
}
// WMMA A-fragment row per lane (hardware lanes + conflict-free dummy rows)
__device__ __forceinline__ int gdn2_rowA(int lane) {
  const int b = lane >> 1;
  return (lane & 1) ? ((lane & 16) ? b : ((b + 4) & 7))
                    : ((lane & 16) ? 8 + ((b + 4) & 7) : b);
}

__global__ void __launch_bounds__(1024)
k_gdn_intra_p2(const float* __restrict__ qkv, const float* __restrict__ gb,
               const float* __restrict__ bb, float* __restrict__ ws, int P,
               int qkvstride) {
  const int CH = 64, DK = 128, NT = 1024;
  const int h = blockIdx.y;
  const int hv = gridDim.y;
  const int kh = h / (hv >> 4);
  const int tid = threadIdx.x;
  const int nchunks_t = (P + CH - 1) / CH;
  for (int ic = 0; ic < GDN_PIPE2_NCPB; ic++) {
    const int c = blockIdx.x * GDN_PIPE2_NCPB + ic;
    if (c >= nchunks_t) break;
    __shared__ float s_attn[CH][CH];
    __shared__ float s_extra[3072];  // solve U/T tiles, then attn fp16 overlay
    __shared__ float s_gcum[CH], s_beta[CH], s_eg[CH];
    __shared__ uint16_t s_k16[CH][136];  // 272B rows: conflict-free WMMA tiles
    __shared__ uint16_t s_bT[DK][72];    // v*beta -> k*beta*eg (transposed)
    float* wsb = ws + ((size_t)c * hv + h) * GDN_SPLIT_WS_FLOATS;
    float* wvp = wsb + GDN_WS_VP;    // value'
    float* wkcd = wsb + GDN_WS_KCD;  // k_cumdecay
    const int t0 = c * CH;

    // staging: k16 + v*beta transposed in one round; gates; per-chunk cumsum
    for (int i = tid; i < CH * DK; i += NT) {
      int t = i / DK, d = i % DK;
      float kv = (t0 + t < P)
                     ? qkv[(size_t)(t0 + t) * qkvstride + 2048 + kh * DK + d]
                     : 0.f;
      s_k16[t][d] = gdn2_f2h(kv);
    }
    {
      const int d = tid & (DK - 1), jg = tid >> 7;
#pragma unroll
      for (int n = 0; n < 4; n++) {
        const int j = (jg + n * 8) * 2;
        float v0 = 0.f, v1 = 0.f, b0 = 0.f, b1 = 0.f;
        if (t0 + j < P) {
          v0 = qkv[(size_t)(t0 + j) * qkvstride + 4096 + h * DK + d];
          b0 = bb[(size_t)(t0 + j) * hv + h];
        }
        if (t0 + j + 1 < P) {
          v1 = qkv[(size_t)(t0 + j + 1) * qkvstride + 4096 + h * DK + d];
          b1 = bb[(size_t)(t0 + j + 1) * hv + h];
        }
        *(uint32_t*)&s_bT[d][j] =
            (uint32_t)gdn2_f2h(v0 * b0) | ((uint32_t)gdn2_f2h(v1 * b1) << 16);
      }
    }
    if (tid < CH) {
      s_gcum[tid] = (t0 + tid < P) ? gb[(size_t)(t0 + tid) * hv + h] : 0.f;
      s_beta[tid] = (t0 + tid < P) ? bb[(size_t)(t0 + tid) * hv + h] : 0.f;
    }
    __syncthreads();
    if (tid == 0) {
      float acc = 0.f;
      for (int i = 0; i < CH; i++) {
        acc += s_gcum[i];
        s_gcum[i] = acc;
      }
    }
    __syncthreads();
    if (tid < CH) {
      s_eg[tid] = expf(s_gcum[tid]);
      wsb[tid] = s_gcum[tid];  // stage gcum for k_gdn_inter
    }

    // attn[r][j] = -beta[r] * (k[r].k[j]) * exp(gcum[r]-gcum[j]) for j < r
    {
      const int lane = tid & 31, w = tid >> 5;
      if (w < 16) {  // 16 warps own a 4x4 grid of 16x16 frags
        const int fr = (w >> 2) * 16, fc = (w & 3) * 16;
        const uint16_t* arow = &s_k16[fr + gdn2_rowA(lane)][0];
        const uint16_t* brow = &s_k16[fc + (lane & 15)][0];
        gdn2_floatx8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < DK / 16; kk++) {
          gdn2_shortx16 a = gdn2_ld16(arow + kk * 16);
          gdn2_shortx16 b = gdn2_ld16(brow + kk * 16);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
        // C(r,c): lane c + 16*(r>=8), elem r%8
        const int col = fc + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int r = fr + (lane < 16 ? e : 8 + e);
          float a = 0.f;
          if (col < r)
            a = -s_beta[r] * acc[e] * expf(s_gcum[r] - s_gcum[col]);
          s_attn[r][col] = a;
        }
      }
    }
    __syncthreads();

    // ut5-style blocked inverse of (I - A), verbatim from k_gdn_intra.
    {
      const int g = tid >> 8, el = tid & 255;
      const int er = el >> 4, ec = el & 15;
      {
        const int col = er, mg = ec, base = g * 16;
        float solved = 0.f;
        for (int i = 1; i < 16; ++i) {
          float p = 0.f;
          if (mg < i) p = s_attn[base + i][base + mg] * solved;
          float pair = p + __shfl_xor_sync(~0ull, p, 1, 16);
          float value = s_attn[base + i][base + col];
#pragma unroll
          for (int gg = 0; gg < 16; gg += 2)
            value += __shfl_sync(~0ull, pair, gg, 16);
          if (i == mg && col < i) solved = value;
        }
        __syncthreads();  // all warps done reading A before it is overwritten
        if (col < mg) s_attn[base + mg][base + col] = solved;
      }
      __syncthreads();
      // stage A: T_10, T_21, T_32 (U = A_jb + A_jb . S_bb)
      if (g < 3) {
        const int j = g + 1, b = g;
        float a[16];
#pragma unroll
        for (int n = 0; n < 16; n++) a[n] = s_attn[j * 16 + er][b * 16 + n];
        float u = a[ec];
#pragma unroll
        for (int n = 0; n < 16; n++)
          u += a[n] * s_attn[b * 16 + n][b * 16 + ec];
        s_extra[g * 256 + el] = u;
      }
      __syncthreads();
      if (g < 3) {
        const int j = g + 1, b = g;
        float sj[16];
#pragma unroll
        for (int m = 0; m < 16; m++) sj[m] = s_attn[j * 16 + er][j * 16 + m];
        float t = s_extra[g * 256 + el];
#pragma unroll
        for (int m = 0; m < 16; m++)
          t += sj[m] * s_extra[g * 256 + m * 16 + ec];
        s_extra[1024 + (j * (j - 1) / 2 + b) * 256 + el] = t;
      }
      __syncthreads();
      // stage B: T_20, T_31 (U = A_jb + A_jb . S_bb + A_j,b+1 . T_b+1,b)
      if (g < 2) {
        const int j = g + 2, b = g;
        float a0[16], a1[16];
#pragma unroll
        for (int n = 0; n < 16; n++) {
          a0[n] = s_attn[j * 16 + er][b * 16 + n];
          a1[n] = s_attn[j * 16 + er][(b + 1) * 16 + n];
        }
        float u = a0[ec];
#pragma unroll
        for (int n = 0; n < 16; n++) {
          u += a0[n] * s_attn[b * 16 + n][b * 16 + ec];
          u += a1[n] * s_extra[1024 + ((b + 1) * b / 2 + b) * 256 + n * 16 + ec];
        }
        s_extra[g * 256 + el] = u;
      }
      __syncthreads();
      if (g < 2) {
        const int j = g + 2, b = g;
        float sj[16];
#pragma unroll
        for (int m = 0; m < 16; m++) sj[m] = s_attn[j * 16 + er][j * 16 + m];
        float t = s_extra[g * 256 + el];
#pragma unroll
        for (int m = 0; m < 16; m++)
          t += sj[m] * s_extra[g * 256 + m * 16 + ec];
        s_extra[1024 + (j * (j - 1) / 2 + b) * 256 + el] = t;
      }
      __syncthreads();
      // stage C: T_30 (U = A_30 + A_30.S_00 + A_31.T_10 + A_32.T_20)
      if (g == 0) {
        float a0[16], a1[16], a2[16];
#pragma unroll
        for (int n = 0; n < 16; n++) {
          a0[n] = s_attn[48 + er][n];
          a1[n] = s_attn[48 + er][16 + n];
          a2[n] = s_attn[48 + er][32 + n];
        }
        float u = a0[ec];
#pragma unroll
        for (int n = 0; n < 16; n++) {
          u += a0[n] * s_attn[n][ec];
          u += a1[n] * s_extra[1024 + n * 16 + ec];        // T_10
          u += a2[n] * s_extra[1024 + 256 + n * 16 + ec];  // T_20
        }
        s_extra[el] = u;
      }
      __syncthreads();
      if (g == 0) {
        float sj[16];
#pragma unroll
        for (int m = 0; m < 16; m++) sj[m] = s_attn[48 + er][48 + m];
        float t = s_extra[el];
#pragma unroll
        for (int m = 0; m < 16; m++)
          t += sj[m] * s_extra[m * 16 + ec];
        s_extra[1024 + 3 * 256 + el] = t;
      }
      __syncthreads();
      // publish the off-diagonal blocks into s_attn
      for (int j = 1; j < 4; j++)
        for (int b = 0; b < j; b++) {
          const int tl = j * (j - 1) / 2 + b;
          for (int e = tid; e < 256; e += NT)
            s_attn[j * 16 + (e >> 4)][b * 16 + (e & 15)] =
                s_extra[1024 + tl * 256 + e];
        }
    }
    __syncthreads();
    if (tid < CH) s_attn[tid][tid] += 1.f;
    __syncthreads();

    // value' = attn @ (v*beta); k_cumdecay = attn @ (k*beta*exp(gcum)) (WMMA).
    // attn is rounded to fp16 (RNE) into an s_extra overlay as the A operand.
    {
      uint16_t(*s_a16)[72] = (uint16_t(*)[72])s_extra;
      for (int i = tid; i < CH * CH; i += NT)
        ((uint16_t*)s_a16)[(i / CH) * 72 + (i % CH)] =
            gdn2_f2h(s_attn[i / CH][i % CH]);
      __syncthreads();
      const int lane = tid & 31, w = tid >> 5;
      const int fr = (w >> 3) * 16, fc = (w & 7) * 16;  // 32 warps: 4x8 frags
      gdn2_shortx16 a[4];
#pragma unroll
      for (int kk = 0; kk < 4; kk++)
        a[kk] = gdn2_ld16(&s_a16[fr + gdn2_rowA(lane)][kk * 16]);
      {
        const uint16_t* bv = &s_bT[fc + (lane & 15)][0];
        gdn2_floatx8 accv = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
          gdn2_shortx16 b16 = gdn2_ld16(bv + kk * 16);
          accv = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[kk], b16, accv);
        }
        const int col = fc + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int r = fr + (lane < 16 ? e : 8 + e);
          wvp[r * DK + col] = accv[e];
        }
      }
      __syncthreads();  // vbT dead; restage as kbT from k16 (fold beta*eg)
      {
        const int d = tid & (DK - 1), jg = tid >> 7;
#pragma unroll
        for (int n = 0; n < 4; n++) {
          const int j = (jg + n * 8) * 2;
          float k0 = gdn2_h2f(s_k16[j][d]), k1 = gdn2_h2f(s_k16[j + 1][d]);
          uint32_t pk =
              (uint32_t)gdn2_f2h(k0 * s_beta[j] * s_eg[j]) |
              ((uint32_t)gdn2_f2h(k1 * s_beta[j + 1] * s_eg[j + 1]) << 16);
          *(uint32_t*)&s_bT[d][j] = pk;
        }
      }
      __syncthreads();
      {
        const uint16_t* bk = &s_bT[fc + (lane & 15)][0];
        gdn2_floatx8 acck = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < 4; kk++) {
          gdn2_shortx16 b16 = gdn2_ld16(bk + kk * 16);
          acck = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[kk], b16, acck);
        }
        const int col = fc + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int r = fr + (lane < 16 ? e : 8 + e);
          wkcd[r * DK + col] = acck[e];
        }
      }
      __syncthreads();  // bT dead; restage as q16 for attn2. stride 136 like
      // k16: rows are 128 halfs wide; a 72-stride layout would overlap row t
      // with row t+1 (two threads, same address -> race).
      for (int i = tid; i < CH * DK; i += NT) {
        int t = i / DK, dd = i % DK;
        float qv = (t0 + t < P)
                       ? qkv[(size_t)(t0 + t) * qkvstride + kh * DK + dd]
                       : 0.f;
        ((uint16_t*)s_bT)[t * 136 + dd] = gdn2_f2h(qv);
      }
    }
    __syncthreads();

    // attn2[r][j] = (q[r].k[j]) * exp(gcum[r]-gcum[j]) for j <= r (WMMA)
    {
      const int lane = tid & 31, w = tid >> 5;
      const uint16_t(*q16)[136] = (const uint16_t(*)[136])s_bT;
      if (w < 16) {
        const int fr = (w >> 2) * 16, fc = (w & 3) * 16;
        const uint16_t* arow = &q16[fr + gdn2_rowA(lane)][0];
        const uint16_t* brow = &s_k16[fc + (lane & 15)][0];
        gdn2_floatx8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < DK / 16; kk++) {
          gdn2_shortx16 a = gdn2_ld16(arow + kk * 16);
          gdn2_shortx16 b = gdn2_ld16(brow + kk * 16);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
        const int col = fc + (lane & 15);
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int r = fr + (lane < 16 ? e : 8 + e);
          float a = 0.f;
          if (col <= r && t0 + r < P)
            a = acc[e] * expf(s_gcum[r] - s_gcum[col]);
          s_attn[r][col] = a;
        }
      }
      __syncthreads();
      // stage attn2 for k_gdn_inter
      for (int i = tid; i < CH * CH; i += NT)
        wsb[GDN_WS_ATTN2 + i] = ((const float*)s_attn)[i];
    }
  }
}

#ifndef GDN_NT_INTER
#define GDN_NT_INTER GDN_NT  // k_gdn_inter block size (bit-exact at any NT)
#endif

template <int NT>
__global__ void k_gdn_inter(const float* __restrict__ qkv, float* __restrict__ S,
                            float* __restrict__ out, const float* __restrict__ ws,
                            int P, int qkvstride) {
  const int CH = 64, DK = 128;
  int h = blockIdx.x;
  int hv = gridDim.x;
  int kh = h / (hv >> 4);
  int tid = threadIdx.x;
  __shared__ float s_k[CH][DK + 4];  // row pad: 32-way bank conflicts -> 4-way
  __shared__ float s_attn[CH][CH];   // attn2 staged from ws
  __shared__ float s_extra[3072];    // S tile [128][16] + vnew [64][16]
  __shared__ float s_gcum[CH], s_beta[CH], s_eg[CH];
  // s_beta holds expf(glast-gcum); glast = gcum[CH-1]
  S += (size_t)h * DK * DK;
  int nchunks = (P + CH - 1) / CH;
  for (int c = 0; c < nchunks; c++) {
    int t0 = c * CH;
    const float* wsb = ws + ((size_t)c * hv + h) * GDN_SPLIT_WS_FLOATS;
    const float* wvp = wsb + GDN_WS_VP;    // value'
    const float* wkcd = wsb + GDN_WS_KCD;  // k_cumdecay
    // stage k rows (S update; pad rows: k=0), gcum, attn2 and the first S tile
    for (int i = tid; i < CH * DK; i += NT) {
      int t = i / DK, d = i % DK;
      s_k[t][d] =
          (t0 + t < P) ? qkv[(size_t)(t0 + t) * qkvstride + 2048 + kh * DK + d] : 0.f;
    }
    if (tid < CH) s_gcum[tid] = wsb[tid];
    for (int i = tid; i < CH * CH; i += NT)
      ((float*)s_attn)[i] = wsb[GDN_WS_ATTN2 + i];
    for (int i = tid; i < DK * 16; i += NT)
      s_extra[i] = S[(i / 16) * DK + (i % 16)];  // S tile d0=0
    __syncthreads();
    // fused d-tile pass over S (16 columns per tile): v_new, out, S update.
    if (tid < CH) {
      s_eg[tid] = expf(s_gcum[tid]);
      s_beta[tid] = expf(s_gcum[CH - 1] - s_gcum[tid]);  // expf(glast - gcum)
    }
    float egl = expf(s_gcum[CH - 1]);  // expf(glast)
    __syncthreads();
    float* s_St = s_extra;          // [DK][16]
    float* s_vn = s_extra + 2048;   // [CH][16]
    const int dc = tid & 15;
    const int RPT = CH * 16 / NT;   // S-phase rows per thread
    const int JPT = DK * 16 / NT;   // S-phase j-rows per thread
    const int RG = NT / 16;         // row-group stride
    for (int d0 = 0; d0 < DK; d0 += 16) {
      // prefetch the next S tile into registers; the loads overlap this
      // tile's compute (disjoint columns, no hazard with the S update below)
      float pf[JPT];
      if (d0 + 16 < DK) {
        int i = tid;
#pragma unroll
        for (int n = 0; n < JPT; n++, i += NT)
          pf[n] = S[(i / 16) * DK + d0 + 16 + (i % 16)];
      }
      // v_new[r][dc] = value'[r][d] - kcd[r] . S[:, d]  (j ascending)
      {
        // j-outer: s_St tile loads shared across the rows per thread
        int r = tid >> 4;
        const float* w0 = wkcd + r * DK;
        float e[RPT][4];
#pragma unroll
        for (int n = 0; n < RPT; n++)
#pragma unroll
          for (int u = 0; u < 4; u++) e[n][u] = 0.f;
        for (int j = 0; j < DK; j += 4) {
          float s0 = s_St[j * 16 + dc], s1 = s_St[(j + 1) * 16 + dc];
          float s2 = s_St[(j + 2) * 16 + dc], s3 = s_St[(j + 3) * 16 + dc];
#pragma unroll
          for (int n = 0; n < RPT; n++) {
            float4 w = *(const float4*)(w0 + n * RG * DK + j);
            e[n][0] += w.x * s0;
            e[n][1] += w.y * s1;
            e[n][2] += w.z * s2;
            e[n][3] += w.w * s3;
          }
        }
#pragma unroll
        for (int n = 0; n < RPT; n++, r += RG)
          s_vn[r * 16 + dc] =
              wvp[r * DK + d0 + dc] - ((e[n][0] + e[n][1]) + (e[n][2] + e[n][3]));
      }
      __syncthreads();
      // out[r][d] = (q[r]*exp(gcum[r])) . S[:, d] + attn2[r] . v_new[:, d]
      {
        // j-outer with row accumulators: s_St / s_vn loads shared across rows
        int r = tid >> 4;
        const float* q0 = qkv + kh * DK;
        bool v[RPT];
        float eg[RPT], o[RPT];
#pragma unroll
        for (int n = 0; n < RPT; n++) {
          v[n] = (t0 + r + n * RG) < P;
          eg[n] = s_eg[r + n * RG];
          o[n] = 0.f;
        }
        for (int j = 0; j < DK; j += 4) {
          float s0 = s_St[j * 16 + dc], s1 = s_St[(j + 1) * 16 + dc];
          float s2 = s_St[(j + 2) * 16 + dc], s3 = s_St[(j + 3) * 16 + dc];
#pragma unroll
          for (int n = 0; n < RPT; n++) {
            const float* qr = q0 + (size_t)(v[n] ? t0 + r + n * RG : t0) * qkvstride;
            float4 q4 = *(const float4*)(qr + j);
            o[n] += q4.x * s0 + q4.y * s1 + q4.z * s2 + q4.w * s3;
          }
        }
#pragma unroll
        for (int n = 0; n < RPT; n++) o[n] *= eg[n];
        for (int j = 0; j < CH; j++) {
          float vn = s_vn[j * 16 + dc];
#pragma unroll
          for (int n = 0; n < RPT; n++)
            o[n] += ((const float*)s_attn)[(r + n * RG) * CH + j] * vn;
        }
#pragma unroll
        for (int n = 0; n < RPT; n++)
          if (v[n])
            out[(size_t)(t0 + r + n * RG) * qkvstride + 4096 + h * DK + d0 + dc] = o[n];
      }
      // S[j][d] = S[j][d]*exp(glast) + sum_r k[r][j]*exp(glast-gcum[r])*vnew[r][d]
      {
        // r-outer with j accumulators: s_vn / s_beta loads shared across j
        int j0 = tid >> 4;
        float a[JPT];
#pragma unroll
        for (int n = 0; n < JPT; n++) a[n] = 0.f;
        for (int r = 0; r < CH; r++) {
          float vn = s_vn[r * 16 + dc];
          float bt = s_beta[r];
          const float* kr = &s_k[r][0];
#pragma unroll
          for (int n = 0; n < JPT; n++) a[n] += kr[j0 + n * RG] * bt * vn;
        }
#pragma unroll
        for (int n = 0; n < JPT; n++) {
          int j = j0 + n * RG;
          S[j * DK + d0 + dc] = s_St[j * 16 + dc] * egl + a[n];
        }
      }
      __syncthreads();  // all reads of the current S tile are done
      // commit the prefetched tile over the dead one, then re-sync
      if (d0 + 16 < DK) {
        int i = tid;
#pragma unroll
        for (int n = 0; n < JPT; n++, i += NT) s_St[i] = pf[n];
      }
      __syncthreads();
    }
  }
}

// --- GDN fused kernel: one block per head (grid 48, NT=1024), serial chunk
// loop; intra (fp16 tiles, WMMA attn, ut5 solve) + strip (v_new/out/S) fused
// with NO workspace DRAM round trip. S is register-resident as two persistent
// 16x16 WMMA C-fragments per warp (fp32 master); k.S/q.S run as WMMA against
// an fp16 transposed S copy staged quarter-wise in the ut5 scratch; W/vn live
// transposed in the v16 tile; the S update accumulates directly into the S
// fragments (A = transposed k*decay staged per r-quarter, B = vnT). proto:
// tools/gdn_fused_proto.cu (fro-rel out 0.040% / S 0.047% vs the fp32 split
// kernels, deterministic, 3.3x proto wall @ P=8192). Nonzero initial S
// supported; S written back at the end. This is the default GDN path.
// Bank-conflict-free XOR-swizzled 16-half load from [N][64] fp16 buffer.
// Row r stores 8-half chunk k (0..7) at physical chunk (k ^ (r & 7)).
__device__ __forceinline__ gdn2_shortx16 gdn2_ld16_sw64(const uint16_t* base,
                                                        int row, int qt) {
  const int sw = row & 7;
  const uint16_t* rptr = base + (size_t)row * 64;
  uint4 a = *(const uint4*)(rptr + (((qt * 2) ^ sw) << 3));
  uint4 b = *(const uint4*)(rptr + (((qt * 2 + 1) ^ sw) << 3));
  uint32_t u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  gdn2_shortx16 r;
  memcpy(&r, u, 32);
  return r;
}

static __device__ __forceinline__ void gdn2_wave_lds_sync() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_wave_barrier();
}

template <class TIO = float, bool FUSED_GN = false>
__global__ void __attribute__((amdgpu_flat_work_group_size(1024, 1024), amdgpu_waves_per_eu(16, 16)))
k_gdn_fused(const TIO* __restrict__ qkv, const float* __restrict__ gb,
            const float* __restrict__ bb, float* __restrict__ Sg,
            TIO* __restrict__ out, int P, int qkvstride,
            const uint16_t* __restrict__ zb = nullptr,
            const float* __restrict__ gnw = nullptr, float eps = 1e-6f,
            int zstride = 0, uint16_t* __restrict__ out_bf16 = nullptr,
            int out_stride = 0) {
  constexpr int CH = 64, DK = 128;
  const int h = blockIdx.x, hv = gridDim.x, kh = h / (hv >> 4);
  const int tid0 = threadIdx.x;
  // Total LDS: 18432 + 17408 + 9216 + 16384 + 1024 = 62,464 B (<= 65,536 B).
  // s_qv16 holds q[64][128] during P0..P3a, then v -> WT -> vnT in P3b..S3.
  // s_attn16 is reused as s_out[32][136] (8,704 B) in S2 when FUSED_GN is true.
  __shared__ uint16_t s_qv16[CH][144];
  __shared__ uint16_t s_k16[CH][136];
  __shared__ uint16_t s_attn16[CH][72];
  __shared__ uint16_t s_extra[8192];
  __shared__ float s_gcum[CH], s_eg[CH], s_beta[CH], s_bb[CH];
  float* S = Sg + (size_t)h * DK * DK;
  const int m0_i = ((tid0 >> 5) >> 3) * 16, n0_i = ((tid0 >> 5) & 7) * 16;
  const int dcS_i = n0_i + (tid0 & 15);
  gdn2_floatx8 Sr0, Sr1;
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const int r_e = (tid0 & 31) < 16 ? e : 8 + e;
    Sr0[e] = S[(size_t)(m0_i + r_e) * DK + dcS_i];
    Sr1[e] = S[(size_t)(m0_i + 64 + r_e) * DK + dcS_i];
  }

  auto load_qk8 = [&](int row, int d8, int off) -> uint4 {
    if constexpr (sizeof(TIO) == 2) {
      return (row < P)
                 ? *reinterpret_cast<const uint4*>(
                       qkv + (size_t)row * qkvstride + off + d8)
                 : make_uint4(0, 0, 0, 0);
    } else {
      if (row >= P) return make_uint4(0, 0, 0, 0);
      const float* p = qkv + (size_t)row * qkvstride + off + d8;
      const float4 a = *(const float4*)p;
      const float4 b = *(const float4*)(p + 4);
      uint16_t h8[8] = {gdn2_f2h(a.x), gdn2_f2h(a.y), gdn2_f2h(a.z),
                        gdn2_f2h(a.w), gdn2_f2h(b.x), gdn2_f2h(b.y),
                        gdn2_f2h(b.z), gdn2_f2h(b.w)};
      uint4 r;
      memcpy(&r, h8, 16);
      return r;
    }
  };

  const int nchunks = (P + CH - 1) / CH;
  const int st_t0 = tid0 >> 4, st_d80 = (tid0 & 15) << 3;
  uint4 q_pf = load_qk8(st_t0, st_d80, kh * DK);
  uint4 k_pf = load_qk8(st_t0, st_d80, 2048 + kh * DK);
  float g_pf = (tid0 < CH && tid0 < P) ? gb[(size_t)tid0 * hv + h] : 0.f;
  float b_pf = (tid0 < CH && tid0 < P) ? bb[(size_t)tid0 * hv + h] : 0.f;

#pragma unroll 1
  for (int c = 0; c < nchunks; c++) {
    // Anti-LICM fence on tid: prevents LLVM from hoisting loop-invariant LDS
    // address arithmetic across the chunk loop and spilling VGPRs to scratch.
    int tid = tid0;
    asm volatile("" : "+v"(tid));
    const int lane = tid & 31, warp = tid >> 5;
    const int m0 = (warp >> 3) * 16, n0 = (warp & 7) * 16;
    const int dcS = n0 + (lane & 15);
    const int st_t = tid >> 4, st_d8 = (tid & 15) << 3;
    const int t0 = c * CH;

    // ---- P0: commit prefetched q, k, g, b + 6-step warp cumsum ----
    *(uint4*)&s_qv16[st_t][st_d8] = q_pf;
    *(uint4*)&s_k16[st_t][st_d8] = k_pf;
    if (tid < CH) {
      s_gcum[tid] = g_pf;
      s_bb[tid] = b_pf;
    }
    gwmma_sync();
    if (warp == 0) {
      float a0 = s_gcum[lane * 2], a1 = s_gcum[lane * 2 + 1], p = a0 + a1,
            s = p;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(~0ull, s, off);
        if (lane >= off) s += prev;
      }
      const float gc0 = (s - p) + a0, gc1 = s;
      const float gl = __shfl_sync(~0ull, gc1, 31);
      s_gcum[lane * 2] = gc0;
      s_gcum[lane * 2 + 1] = gc1;
      s_eg[lane * 2] = __expf(gc0);
      s_eg[lane * 2 + 1] = __expf(gc1);
      s_beta[lane * 2] = __expf(gl - gc0);
      s_beta[lane * 2 + 1] = __expf(gl - gc1);
    }
    gwmma_sync();
    const float egl = __expf(s_gcum[CH - 1]);

    // ---- P1: warps 0..15 compute attn=-bb*(K.K^T)*exp; warps 16..31 compute packed fp16 Q.K^T*exp (a2p) in parallel ----
    uint32_t a2p[4] = {0, 0, 0, 0};
    if (warp < 16) {
      const int br = warp >> 2, bc = warp & 3;
      const int fr = br * 16, fc = bc * 16;
      const int col = fc + (lane & 15);
      if (bc <= br) {
        const uint16_t* arow = &s_k16[fr + gdn2_rowA(lane)][0];
        const uint16_t* brow = &s_k16[fc + (lane & 15)][0];
        gdn2_floatx8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int kk = 0; kk < DK / 16; kk++)
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              gdn2_ld16(arow + kk * 16), gdn2_ld16(brow + kk * 16), acc);
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int r = fr + (lane < 16 ? e : 8 + e);
          const float a =
              (col < r) ? (-s_bb[r] * acc[e] * __expf(s_gcum[r] - s_gcum[col]))
                        : 0.f;
          s_attn16[r][col] = gdn2_f2h(a);
        }
      } else {
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int r = fr + (lane < 16 ? e : 8 + e);
          s_attn16[r][col] = 0;
        }
      }
    } else {
      const int w2 = warp - 16, br = w2 >> 2, bc = w2 & 3;
      if (bc <= br) {
        const int fr = br * 16, fc = bc * 16;
        const int col = fc + (lane & 15);
        const uint16_t* arow = &s_qv16[fr + gdn2_rowA(lane)][0];
        const uint16_t* brow = &s_k16[fc + (lane & 15)][0];
        gdn2_floatx8 a2acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int kk = 0; kk < DK / 16; kk++)
          a2acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              gdn2_ld16(arow + kk * 16), gdn2_ld16(brow + kk * 16), a2acc);
#pragma unroll
        for (int e2 = 0; e2 < 4; e2++) {
          const int r0e = fr + (lane < 16 ? (2 * e2) : (8 + 2 * e2));
          const int r1e = r0e + 1;
          const uint16_t h0 = gdn2_f2h(
              (col <= r0e && t0 + r0e < P) ? (a2acc[2 * e2] * __expf(s_gcum[r0e] - s_gcum[col])) : 0.f);
          const uint16_t h1 = gdn2_f2h(
              (col <= r1e && t0 + r1e < P) ? (a2acc[2 * e2 + 1] * __expf(s_gcum[r1e] - s_gcum[col])) : 0.f);
          a2p[e2] = (uint32_t)h0 | ((uint32_t)h1 << 16);
        }
      }
    }
    gwmma_sync();

    // ---- P2: Recursive block inversion (I - A)^{-1}: 4->8->16 (in-warp) ->32 (in-warp) ->64 ----
    {
      // Steps 1-3: 4 warps each invert one independent 16x16 diagonal block with zero WG barriers
      if (warp < 4) {
        const int b16 = warp, base16 = b16 * 16;
        if (lane < 4) {
          const int r0 = base16 + lane * 4;
          const float a10 = gdn2_h2f(s_attn16[r0 + 1][r0 + 0]);
          const float a20 = gdn2_h2f(s_attn16[r0 + 2][r0 + 0]);
          const float a21 = gdn2_h2f(s_attn16[r0 + 2][r0 + 1]);
          const float a30 = gdn2_h2f(s_attn16[r0 + 3][r0 + 0]);
          const float a31 = gdn2_h2f(s_attn16[r0 + 3][r0 + 1]);
          const float a32 = gdn2_h2f(s_attn16[r0 + 3][r0 + 2]);
          const float s20 = a20 + a21 * a10;
          const float s31 = a31 + a32 * a21;
          const float s30 = a30 + a31 * a10 + a32 * s20;
          s_attn16[r0 + 2][r0 + 0] = gdn2_f2h(s20);
          s_attn16[r0 + 3][r0 + 1] = gdn2_f2h(s31);
          s_attn16[r0 + 3][r0 + 0] = gdn2_f2h(s30);
        }
        if (lane < 16) s_attn16[base16 + lane][base16 + lane] = gdn2_f2h(1.f);
        gdn2_wave_lds_sync();

        // Step 2: 2 off-diagonal 4x4 blocks (4->8) across 32 lanes
        {
          const int b8 = b16 * 2 + (lane >> 4), el = lane & 15, er = el >> 2, ec = el & 3;
          const int r0 = b8 * 8 + 4, c0 = b8 * 8;
          float u = gdn2_h2f(s_attn16[r0 + er][c0 + ec]);
#pragma unroll
          for (int k = 1; k < 4; k++)
            if (k > ec)
              u += gdn2_h2f(s_attn16[r0 + er][c0 + k]) *
                   gdn2_h2f(s_attn16[c0 + k][c0 + ec]);
          float t = u;
#pragma unroll
          for (int k = 0; k < 3; k++) {
            const float uk = __shfl_sync(~0ull, u, k * 4 + ec, 16);
            if (k < er) t += gdn2_h2f(s_attn16[r0 + er][r0 + k]) * uk;
          }
          s_attn16[r0 + er][c0 + ec] = gdn2_f2h(t);
        }
        gdn2_wave_lds_sync();

        // Step 3: 1 off-diagonal 8x8 block (8->16) across 32 lanes (2 elems/lane)
        float* uf = reinterpret_cast<float*>(s_extra) + b16 * 64;
        const int r0 = base16 + 8, c0 = base16;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          const int el = lane + hh * 32, er = el >> 3, ec = el & 7;
          float u = gdn2_h2f(s_attn16[r0 + er][c0 + ec]);
          for (int k = ec + 1; k < 8; k++)
            u += gdn2_h2f(s_attn16[r0 + er][c0 + k]) *
                 gdn2_h2f(s_attn16[c0 + k][c0 + ec]);
          uf[el] = u;
        }
        gdn2_wave_lds_sync();
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          const int el = lane + hh * 32, er = el >> 3, ec = el & 7;
          float t = uf[el];
          for (int k = 0; k < er; k++)
            t += gdn2_h2f(s_attn16[r0 + er][r0 + k]) * uf[k * 8 + ec];
          s_attn16[r0 + er][c0 + ec] = gdn2_f2h(t);
        }
      }
      gwmma_sync();

      // Step 4: 16->32 via WMMA (2 warps in parallel, in-warp transpose -> 1 WG barrier)
      uint16_t* bt16 = s_extra;
      uint16_t* ut16 = s_extra + 768;
      if (warp < 2) {
        const int base = warp * 32, col = lane & 15;
#pragma unroll
        for (int ii = 0; ii < 8; ii++) {
          const int el = lane + ii * 32, rr = el >> 4, cc = el & 15;
          bt16[warp * 384 + cc * 24 + rr] = s_attn16[base + rr][base + cc];
        }
        gdn2_wave_lds_sync();
        gdn2_floatx8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(&s_attn16[base + 16 + gdn2_rowA(lane)][base]),
            gdn2_ld16(bt16 + warp * 384 + col * 24), acc);
        uint16_t* ut = ut16 + warp * 384;
#pragma unroll
        for (int e = 0; e < 8; e++)
          ut[col * 24 + (lane < 16 ? e : 8 + e)] = gdn2_f2h(acc[e]);
        gdn2_wave_lds_sync();
        gdn2_floatx8 tacc = {0, 0, 0, 0, 0, 0, 0, 0};
        tacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(&s_attn16[base + 16 + gdn2_rowA(lane)][base + 16]),
            gdn2_ld16(ut + col * 24), tacc);
#pragma unroll
        for (int e = 0; e < 8; e++)
          s_attn16[base + 16 + (lane < 16 ? e : 8 + e)][base + col] =
              gdn2_f2h(tacc[e]);
      }
      gwmma_sync();

      // Step 5: 32->64 via WMMA (4 warps in parallel; 1024-thread transpose)
      uint16_t* bt32 = s_extra;
      uint16_t* ut32 = s_extra + 1280;
      bt32[lane * 40 + warp] = s_attn16[warp][lane];
      gwmma_sync();
      if (warp < 4) {
        const int tr = warp >> 1, tc = warp & 1, col = lane & 15;
        const uint16_t* arow = &s_attn16[32 + tr * 16 + gdn2_rowA(lane)][0];
        const uint16_t* brow = bt32 + (tc * 16 + col) * 40;
        gdn2_floatx8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(arow), gdn2_ld16(brow), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(arow + 16), gdn2_ld16(brow + 16), acc);
#pragma unroll
        for (int e = 0; e < 8; e++)
          ut32[(tc * 16 + col) * 40 + tr * 16 + (lane < 16 ? e : 8 + e)] =
              gdn2_f2h(acc[e]);
      }
      gwmma_sync();
      if (warp < 4) {
        const int tr = warp >> 1, tc = warp & 1, col = lane & 15;
        const uint16_t* arow = &s_attn16[32 + tr * 16 + gdn2_rowA(lane)][32];
        const uint16_t* brow = ut32 + (tc * 16 + col) * 40;
        gdn2_floatx8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(arow), gdn2_ld16(brow), acc);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(arow + 16), gdn2_ld16(brow + 16), acc);
#pragma unroll
        for (int e = 0; e < 8; e++)
          s_attn16[32 + tr * 16 + (lane < 16 ? e : 8 + e)][tc * 16 + col] =
              gdn2_f2h(acc[e]);
      }
      gwmma_sync();
    }

    // ---- P3a: 2-stage XOR-swizzled S in s_extra[128][64] ----
    float ksc[8], qsc[8], vnc[8];
    {
      const int r0 = (warp >> 3) * 16, c0 = (warp & 7) * 16;
      const uint16_t* karow = &s_k16[r0 + gdn2_rowA(lane)][0];
      const uint16_t* qarow = &s_qv16[r0 + gdn2_rowA(lane)][0];
      uint16_t* s64 = s_extra;
      const int sw_wr = ((m0 + (lane < 16 ? 0 : 8)) >> 3) ^ (dcS & 7);

      {
        uint16_t tmp[8];
#pragma unroll
        for (int e = 0; e < 8; e++) tmp[e] = gdn2_f2h(Sr0[e]);
        *(uint4*)&s64[dcS * 64 + (sw_wr << 3)] = *(const uint4*)tmp;
      }
      gwmma_sync();

      gdn2_floatx8 kacc = {0, 0, 0, 0, 0, 0, 0, 0};
      gdn2_floatx8 qacc = {0, 0, 0, 0, 0, 0, 0, 0};
      const int sb_row = c0 + (lane & 15);
#pragma unroll 1
      for (int qt = 0; qt < 4; qt++) {
        const gdn2_shortx16 bk = gdn2_ld16_sw64(s64, sb_row, qt);
        kacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(karow + qt * 16), bk, kacc);
        qacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(qarow + qt * 16), bk, qacc);
      }
      gwmma_sync();

      {
        uint16_t tmp[8];
#pragma unroll
        for (int e = 0; e < 8; e++) tmp[e] = gdn2_f2h(Sr1[e]);
        *(uint4*)&s64[dcS * 64 + (sw_wr << 3)] = *(const uint4*)tmp;
      }
      gwmma_sync();

#pragma unroll 1
      for (int qt = 0; qt < 4; qt++) {
        const gdn2_shortx16 bk = gdn2_ld16_sw64(s64, sb_row, qt);
        kacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(karow + (qt + 4) * 16), bk, kacc);
        qacc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(qarow + (qt + 4) * 16), bk, qacc);
      }
#pragma unroll
      for (int e = 0; e < 8; e++) {
        ksc[e] = kacc[e];
        qsc[e] = qacc[e];
      }
    }
    gwmma_sync();

    // ---- P3b: load v + commit packed attn2 (from P1 warps 16..31) + build WT ----
    *(uint4*)&s_qv16[st_t][st_d8] = load_qk8(t0 + st_t, st_d8, 4096 + h * DK);
    if (warp >= 16) {
      const int w2 = warp - 16, br = w2 >> 2, bc = w2 & 3;
      const int r0 = br * 16, j0 = bc * 16;
      const int col = j0 + (lane & 15);
      uint16_t* a2w = s_extra;
#pragma unroll
      for (int e2 = 0; e2 < 4; e2++) {
        const int r0e = r0 + (lane < 16 ? (2 * e2) : (8 + 2 * e2));
        a2w[r0e * 72 + col] = (uint16_t)(a2p[e2] & 0xFFFFu);
        a2w[(r0e + 1) * 72 + col] = (uint16_t)(a2p[e2] >> 16);
      }
    }
    gwmma_sync();
    {
      const int r0 = (warp >> 3) * 16, c0 = (warp & 7) * 16;
      const int dc2 = c0 + (lane & 15);
      uint16_t vv[8];
#pragma unroll
      for (int e = 0; e < 8; e++)
        vv[e] = s_qv16[r0 + (lane < 16 ? e : 8 + e)][dc2];
      gwmma_sync();
      uint16_t* WT = (uint16_t*)s_qv16;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        const int l = r0 + (lane < 16 ? e : 8 + e);
        WT[dc2 * 72 + l] =
            gdn2_f2h(s_bb[l] * (gdn2_h2f(vv[e]) - s_eg[l] * ksc[e]));
      }
    }
    gwmma_sync();

    // ---- P3c: vnT[dc][r] = sum_l WT[dc][l] * attn16[r][l] (WMMA) ----
    {
      const uint16_t* WT = (const uint16_t*)s_qv16;
      const int nm0 = (warp >> 2) * 16, nn0 = (warp & 3) * 16;
      const uint16_t* arow = WT + (size_t)(nm0 + gdn2_rowA(lane)) * 72;
      const uint16_t* brow = &s_attn16[nn0 + (lane & 15)][0];
      gdn2_floatx8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
      for (int kk = 0; kk < CH / 16; kk++)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(arow + kk * 16), gdn2_ld16(brow + kk * 16), acc);
#pragma unroll
      for (int e = 0; e < 8; e++) vnc[e] = acc[e];
    }
    gwmma_sync();
    {
      uint16_t* vnT = (uint16_t*)s_qv16;
      const int nm0 = (warp >> 2) * 16, nn0 = (warp & 3) * 16;
      const int rw = nn0 + (lane & 15);
#pragma unroll
      for (int e = 0; e < 8; e++)
        vnT[(nm0 + (lane < 16 ? e : 8 + e)) * 72 + rw] = gdn2_f2h(vnc[e]);
    }
    gwmma_sync();

    // ---- S2: out (+ optional coalesced warp-per-row fused gatednorm) ----
    {
      const int r0 = (warp >> 3) * 16, c0 = (warp & 7) * 16;
      const int dc2 = c0 + (lane & 15);
      const uint16_t* vnT = (const uint16_t*)s_qv16;
      const uint16_t* a2r = s_extra;
      const uint16_t* arow = a2r + (size_t)(r0 + gdn2_rowA(lane)) * 72;
      const uint16_t* brow = vnT + (size_t)(c0 + (lane & 15)) * 72;
      gdn2_floatx8 acc = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
      for (int kk = 0; kk < CH / 16; kk++)
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16(arow + kk * 16), gdn2_ld16(brow + kk * 16), acc);
      if constexpr (!FUSED_GN) {
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int r = r0 + (lane < 16 ? e : 8 + e);
          if (t0 + r < P) {
            const float val = s_eg[r] * qsc[e] + acc[e];
            if constexpr (sizeof(TIO) == 2)
              out[(size_t)(t0 + r) * qkvstride + 4096 + h * DK + dc2] =
                  gdn2_f2h(val);
            else
              out[(size_t)(t0 + r) * qkvstride + 4096 + h * DK + dc2] = val;
          }
        }
      } else {
        // Reuse s_extra[64][128] (16,384 B) in one pass with bit-4 XOR swizzle -> 1 fewer barrier.
        gwmma_sync();
        uint16_t* s_out = s_extra;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const int r = r0 + (lane < 16 ? e : 8 + e);
          const int sw = ((r >> 3) & 1) << 4;
          s_out[r * 128 + (dc2 ^ sw)] = gdn2_f2h(s_eg[r] * qsc[e] + acc[e]);
        }
        gwmma_sync();
        auto do_gn_pass = [&](int row_base) {
          const int rr = row_base + warp;
          if (t0 + rr < P) {
            const uint16_t* sr = s_out + rr * 128;
            const int sw = ((rr >> 3) & 1) << 4;
            const float v0 = gdn2_h2f(sr[lane ^ sw]),
                        v1 = gdn2_h2f(sr[(lane + 32) ^ sw]),
                        v2 = gdn2_h2f(sr[(lane + 64) ^ sw]),
                        v3 = gdn2_h2f(sr[(lane + 96) ^ sw]);
            float q0 = v0 * v0, q1 = v1 * v1, q2 = v2 * v2, q3 = v3 * v3;
            asm volatile("" : "+v"(q0), "+v"(q1), "+v"(q2), "+v"(q3));
            float s = (q0 + q2) + (q1 + q3);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
              s += __shfl_down_sync(~0ull, s, off);
            s = __shfl_sync(~0ull, s, 0);
            const float inv = rsqrtf(s / 128.f + eps);
            const uint16_t* zh = zb + (size_t)(t0 + rr) * zstride + h * 128;
            uint16_t* bp = out_bf16 + (size_t)(t0 + rr) * (out_stride ? out_stride : hv * 128) + h * 128;
            auto rdz = [](uint16_t v) {
              return __uint_as_float((uint32_t)v << 16);
            };
            bp[lane] = f2bf(v0 * inv * gnw[lane] / (1.f + __expf(-rdz(zh[lane]))));
            bp[lane + 32] =
                f2bf(v1 * inv * gnw[lane + 32] / (1.f + __expf(-rdz(zh[lane + 32]))));
            bp[lane + 64] =
                f2bf(v2 * inv * gnw[lane + 64] / (1.f + __expf(-rdz(zh[lane + 64]))));
            bp[lane + 96] =
                f2bf(v3 * inv * gnw[lane + 96] / (1.f + __expf(-rdz(zh[lane + 96]))));
          }
        };
        do_gn_pass(0);
        do_gn_pass(32);
      }
    }
    gwmma_sync();

    // ---- S3: 1-stage XOR-swizzled ktd[128][64] + prefetch chunk c+1 ----
    {
#pragma unroll
      for (int e = 0; e < 8; e++) {
        Sr0[e] *= egl;
        Sr1[e] *= egl;
      }
      uint16_t* ktd = s_extra;
      const float br = s_beta[st_t];
      const uint4 kv = *(const uint4*)&s_k16[st_t][st_d8];
      const uint16_t* karr = reinterpret_cast<const uint16_t*>(&kv);
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const int j = st_d8 + k;
        const int col_sw = st_t ^ ((j & 7) << 3);
        ktd[j * 64 + col_sw] = gdn2_f2h(gdn2_h2f(karr[k]) * br);
      }

      const int nt = (c + 1) * CH + st_t;
      q_pf = load_qk8(nt, st_d8, kh * DK);
      k_pf = load_qk8(nt, st_d8, 2048 + kh * DK);
      const int nt_g = (c + 1) * CH + tid;
      g_pf = (tid < CH && nt_g < P) ? gb[(size_t)nt_g * hv + h] : 0.f;
      b_pf = (tid < CH && nt_g < P) ? bb[(size_t)nt_g * hv + h] : 0.f;
      gwmma_sync();

      const uint16_t* vnT = (const uint16_t*)s_qv16;
      const uint16_t* vn_row = vnT + (size_t)(n0 + (lane & 15)) * 72;
      const int k0_r = m0 + gdn2_rowA(lane);
      const int k1_r = k0_r + 64;
#pragma unroll 1
      for (int qt = 0; qt < 4; qt++) {
        const gdn2_shortx16 b = gdn2_ld16(vn_row + qt * 16);
        Sr0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16_sw64(ktd, k0_r, qt), b, Sr0);
        Sr1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            gdn2_ld16_sw64(ktd, k1_r, qt), b, Sr1);
      }
    }
    gwmma_sync();
  }
#pragma unroll
  for (int e = 0; e < 8; e++) {
    const int r_e = (tid0 & 31) < 16 ? e : 8 + e;
    S[(size_t)(m0_i + r_e) * DK + dcS_i] = Sr0[e];
    S[(size_t)(m0_i + 64 + r_e) * DK + dcS_i] = Sr1[e];
  }
}

// --- Phase 3b-strip: k_gdn_inter with the S v-dimension split into 8 strips.
// grid (8 strips, 48 heads); block (strip s, head h) owns S columns
// [16s, 16s+16) for the whole chunk scan. The strip's S tile [128][16] stays
// resident in LDS (loaded once, written back once; nonzero initial state
// supported), k/attn2 are re-read from global instead of staged, so a block
// needs ~13 KiB LDS and 4 blocks co-reside per CU (vs 1 for k_gdn_inter).
// Every output element keeps k_gdn_inter's accumulation order exactly
// (v_new/out: j ascending, 4-grouped (e0+e1)+(e2+e3); S update: r ascending,
// single thread per element; eg/beta/egl from the same ws gcum values), so
// out and S are bit-identical to k_gdn_inter and k_gdn_chunk. 3 barriers per
// chunk. Selected by default; QWENOX_GDN_NOSTRIP=1 restores k_gdn_inter.
#define GDN_NT_STRIP 256

__global__ void __launch_bounds__(GDN_NT_STRIP)
    k_gdn_inter_strip(const float* __restrict__ qkv, float* __restrict__ S,
                      float* __restrict__ out, const float* __restrict__ ws, int P,
                      int qkvstride) {
  const int CH = 64, DK = 128, NT = GDN_NT_STRIP;
  const int h = blockIdx.y;
  const int hv = gridDim.y;
  const int kh = h / (hv >> 4);
  const int tid = threadIdx.x;
  const int d0 = blockIdx.x * 32;  // strip base column (32-wide: 4 blocks/head)
  __shared__ float s_St[DK][32];   // resident S strip (16 KiB)
  __shared__ float s_vn[CH][32];   // v_new (8 KiB)
  __shared__ float s_eg[CH], s_beta[CH];
  S += (size_t)h * DK * DK;
  PH_DECL(tk);
  // load the strip's initial S (may be a nonzero state)
  for (int i = tid; i < DK * 32; i += NT)
    s_St[i / 32][i % 32] = S[(i / 32) * DK + d0 + (i % 32)];
  __syncthreads();
  PH_ACC(5, tk);
  const int nchunks = (P + CH - 1) / CH;
  const int dc = tid & 31;
  const int RG = NT / 32;        // row-group stride (8)
  const int RPT = CH * 32 / NT;  // rows per thread in the v_new/out phases (8)
  for (int c = 0; c < nchunks; c++) {
    const int t0 = c * CH;
    const float* wsb = ws + ((size_t)c * hv + h) * GDN_SPLIT_WS_FLOATS;
    const float* wvp = wsb + GDN_WS_VP;    // value'
    const float* wkcd = wsb + GDN_WS_KCD;  // k_cumdecay
    const float* wattn2 = wsb + GDN_WS_ATTN2;
    // gates straight from ws (no staging); consumed after the v_new barrier
    if (tid < CH) {
      float gci = wsb[tid];
      s_eg[tid] = expf(gci);
      s_beta[tid] = expf(wsb[CH - 1] - gci);  // expf(glast - gcum)
    }
    const float egl = expf(wsb[CH - 1]);  // expf(glast)
    PH_DECL(t6);
    // v_new[r][dc] = value'[r][d0+dc] - kcd[r] . S[:, d0+dc]  (j ascending)
    {
      int r = tid >> 5;
      const float* w0 = wkcd + r * DK;
      float e[RPT][4];
#pragma unroll
      for (int n = 0; n < RPT; n++)
#pragma unroll
        for (int u = 0; u < 4; u++) e[n][u] = 0.f;
      for (int j = 0; j < DK; j += 4) {
        float s0 = s_St[j][dc], s1 = s_St[j + 1][dc];
        float s2 = s_St[j + 2][dc], s3 = s_St[j + 3][dc];
#pragma unroll
        for (int n = 0; n < RPT; n++) {
          float4 w = *(const float4*)(w0 + n * RG * DK + j);
          e[n][0] += w.x * s0;
          e[n][1] += w.y * s1;
          e[n][2] += w.z * s2;
          e[n][3] += w.w * s3;
        }
      }
#pragma unroll
      for (int n = 0; n < RPT; n++, r += RG)
        s_vn[r][dc] =
            wvp[r * DK + d0 + dc] - ((e[n][0] + e[n][1]) + (e[n][2] + e[n][3]));
    }
    __syncthreads();  // s_vn / s_eg / s_beta ready
    PH_ACC(6, t6);
    PH_DECL(t7);
    // out[r][d0+dc] = (q[r]*exp(gcum[r])) . S[:, d0+dc] + attn2[r] . v_new[:, dc]
    {
      int r = tid >> 5;
      const float* q0 = qkv + kh * DK;
      bool v[RPT];
      float eg[RPT], o[RPT];
#pragma unroll
      for (int n = 0; n < RPT; n++) {
        v[n] = (t0 + r + n * RG) < P;
        eg[n] = s_eg[r + n * RG];
        o[n] = 0.f;
      }
      for (int j = 0; j < DK; j += 4) {
        float s0 = s_St[j][dc], s1 = s_St[j + 1][dc];
        float s2 = s_St[j + 2][dc], s3 = s_St[j + 3][dc];
#pragma unroll
        for (int n = 0; n < RPT; n++) {
          const float* qr = q0 + (size_t)(v[n] ? t0 + r + n * RG : t0) * qkvstride;
          float4 q4 = *(const float4*)(qr + j);
          o[n] += q4.x * s0 + q4.y * s1 + q4.z * s2 + q4.w * s3;
        }
      }
#pragma unroll
      for (int n = 0; n < RPT; n++) o[n] *= eg[n];
      for (int j = 0; j < CH; j++) {
        float vn = s_vn[j][dc];
#pragma unroll
        for (int n = 0; n < RPT; n++)
          o[n] += wattn2[(r + n * RG) * CH + j] * vn;
      }
#pragma unroll
      for (int n = 0; n < RPT; n++)
        if (v[n])
          out[(size_t)(t0 + r + n * RG) * qkvstride + 4096 + h * DK + d0 + dc] = o[n];
    }
    __syncthreads();  // all reads of the old S strip are done
    PH_ACC(7, t7);
    PH_DECL(t8);
    // S[j][d0+dc] = S*egl + sum_r k[r][j]*exp(glast-gcum[r])*vnew[r][dc]
    // (r ascending, single thread per element; lane holds 4 consecutive j so
    // the k reads coalesce into float4)
    {
      const int jg = tid >> 3;        // j = 4*jg .. 4*jg+3
      const int dc2 = (tid & 7) * 4;  // dc = dc2 .. dc2+3
      float a[4][4];
#pragma unroll
      for (int jj = 0; jj < 4; jj++)
#pragma unroll
        for (int u = 0; u < 4; u++) a[jj][u] = 0.f;
      for (int r = 0; r < CH; r++) {
        float4 k4 = {0.f, 0.f, 0.f, 0.f};  // tail chunks: k zero-padded
        if (t0 + r < P)
          k4 = *(const float4*)(qkv + (size_t)(t0 + r) * qkvstride + 2048 +
                                kh * DK + jg * 4);
        const float bt = s_beta[r];
        const float kv[4] = {k4.x, k4.y, k4.z, k4.w};
#pragma unroll
        for (int u = 0; u < 4; u++) {
          const float vn = s_vn[r][dc2 + u];
#pragma unroll
          for (int jj = 0; jj < 4; jj++) a[jj][u] += kv[jj] * bt * vn;
        }
      }
#pragma unroll
      for (int jj = 0; jj < 4; jj++) {
        const int j = jg * 4 + jj;
#pragma unroll
        for (int u = 0; u < 4; u++)
          s_St[j][dc2 + u] = s_St[j][dc2 + u] * egl + a[jj][u];
      }
    }
    __syncthreads();  // S strip updated; s_vn reusable next chunk
    PH_ACC(8, t8);
  }
  // write back the strip's final state
  for (int i = tid; i < DK * 32; i += NT)
    S[(i / 32) * DK + d0 + (i % 32)] = s_St[i / 32][i % 32];
  PH_ACC(10, tk);
}

// ---- GDN front fusion for the P=1 decode step (QWENOX_GDN_PRE) -------------
// grid 32 x 512: blocks 0..15 = q/k head h (conv of q[h], k[h] + l2norm, the
// k_l2norm_qk 128-tree on threads < 128), 16..27 = 512 v channels each (conv),
// 28..31 = in_proj_a rows 0..31 / 32..47, in_proj_b rows 0..31 / 32..47 (the
// k_q4cp_gemv warp math); the last of those 4 to arrive runs k_gdn_gates.
// Explicit fmaf chains reproduce the backend's contraction of the originals.
__device__ __forceinline__ float gdnf_conv(const float* __restrict__ cur, const float* __restrict__ cw,
                                           float* __restrict__ st, int qkv, int ch) {
  const float s0 = st[ch], s1 = st[qkv + ch], s2 = st[2 * qkv + ch], c = cur[ch];
  // k_gdn_conv compiles to fma(c3,cur, fma(c2,s2, fma(c0,s0, c1*s1)))
  const float a = fmaf(cw[ch * 4 + 3], c, fmaf(cw[ch * 4 + 2], s2, fmaf(cw[ch * 4 + 0], s0, cw[ch * 4 + 1] * s1)));
  st[ch] = s1;
  st[qkv + ch] = s2;
  st[2 * qkv + ch] = c;
  const float sg = 1.f / (1.f + expf(-a));
  return a * sg;
}
__global__ __launch_bounds__(512) void k_gdnf_pre(
    float* __restrict__ qkv, const float* __restrict__ cw, float* __restrict__ convst, float qscale,
    const uint8_t* __restrict__ ac, const uint8_t* __restrict__ as_, const float* __restrict__ acb,
    uint64_t a_ss, const uint8_t* __restrict__ bc, const uint8_t* __restrict__ bs,
    const float* __restrict__ bcb, uint64_t b_ss, const float* __restrict__ x, int cols,
    float* __restrict__ ga, float* __restrict__ gb, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, int* __restrict__ cnt) {
  const int bid = blockIdx.x, t = threadIdx.x;
  constexpr int NQKV = 10240;
  if (bid < 16) {
    __shared__ float sm[128];
    const int h = bid;
    float v = 0.f, kv = 0.f;
    if (t < 128) {
      v = gdnf_conv(qkv, cw, convst, NQKV, h * 128 + t);
      kv = gdnf_conv(qkv, cw, convst, NQKV, 2048 + h * 128 + t);
      sm[t] = v * v;
    }
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
      if (t < off) sm[t] += sm[t + off];
      __syncthreads();
    }
    const float iq = rsqrtf(sm[0] + 1e-6f);
    __syncthreads();
    if (t < 128) sm[t] = kv * kv;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
      if (t < off) sm[t] += sm[t + off];
      __syncthreads();
    }
    const float ik = rsqrtf(sm[0] + 1e-6f);
    if (t < 128) {
      qkv[h * 128 + t] = v * iq * qscale;
      qkv[2048 + h * 128 + t] = kv * ik;
    }
    return;
  }
  if (bid < 28) {
    const int ch = 4096 + (bid - 16) * 512 + t;
    qkv[ch] = gdnf_conv(qkv, cw, convst, NQKV, ch);
    return;
  }
  // in_proj_a / in_proj_b, 48 rows each: k_q4cp_gemv (512 threads, 2 rows/warp)
  const int gb_ = bid - 28;  // 0,1 -> a ; 2,3 -> b
  const bool isb = gb_ >= 2;
  const uint8_t* codes = isb ? bc : ac;
  const uint8_t* scales = isb ? bs : as_;
  const float* cb = isb ? bcb : acb;
  const uint64_t ss = isb ? b_ss : a_ss;
  float* y = isb ? gb : ga;
  const uint64_t rows = 48;
  __shared__ float cbf[16];
  if (t < 16) cbf[t] = cb[t];
  __syncthreads();
  const uint64_t groups_per_row = (uint64_t)cols / 32;
  const uint64_t row0 = ((uint64_t)(gb_ & 1) * 16 + t / 32) * 2;
  const int lane = t % 32;
  if (row0 < rows) {
    const uint8_t* rc0 = codes + row0 * (cols / 2);
    const uint8_t* rs0 = scales + row0 * ss;
    const bool has1 = row0 + 1 < rows;
    const uint8_t* rc1 = codes + (row0 + 1) * (cols / 2);
    const uint8_t* rs1 = scales + (row0 + 1) * ss;
    float acc0 = 0.f, acc1 = 0.f;
    for (uint64_t g = lane; g < groups_per_row; g += 32) {
      uint4 pk0 = *(const uint4*)(rc0 + g * 16);
      float s0 = __half2float(*(const __half*)(rs0 + g * 2));
      uint4 pk1 = make_uint4(0, 0, 0, 0);
      float s1 = 0.f;
      if (has1) {
        pk1 = *(const uint4*)(rc1 + g * 16);
        s1 = __half2float(*(const __half*)(rs1 + g * 2));
      }
      const float* xg = x + g * 32;
      float xv[32];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float4 q = *(const float4*)(xg + i * 4);
        xv[i * 4] = q.x; xv[i * 4 + 1] = q.y; xv[i * 4 + 2] = q.z; xv[i * 4 + 3] = q.w;
      }
      uint32_t w0[4] = {pk0.x, pk0.y, pk0.z, pk0.w};
      uint32_t w1[4] = {pk1.x, pk1.y, pk1.z, pk1.w};
      float a0 = 0.f, a1 = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t v0 = w0[i], v1 = w1[i];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          a0 = fmaf(cbf[v0 & 0xf], xv[i * 8 + j], a0);
          a1 = fmaf(cbf[v1 & 0xf], xv[i * 8 + j], a1);
          v0 >>= 4; v1 >>= 4;
        }
      }
      acc0 = fmaf(a0, s0, acc0);
      acc1 = fmaf(a1, s1, acc1);
    }
    for (int off = 16; off > 0; off >>= 1) {
      acc0 += __shfl_down(acc0, off, 32);
      acc1 += __shfl_down(acc1, off, 32);
    }
    if (lane == 0) {
      y[row0] = acc0;
      if (has1) y[row0 + 1] = acc1;
    }
  }
  __shared__ int s_last;
  __threadfence();
  __syncthreads();
  if (t == 0) s_last = atomicAdd(cnt, 1) == 3;
  __syncthreads();
  if (!s_last) return;
  __threadfence();
  if (t < 48) {
    const float av = __builtin_nontemporal_load(ga + t), bv = __builtin_nontemporal_load(gb + t);
    float sp = av + dt_bias[t];
    sp = sp > 20.f ? sp : log1pf(expf(sp));
    ga[t] = -expf(A_log[t]) * sp;
    gb[t] = 1.f / (1.f + expf(-bv));
  }
  if (t == 0) atomicExch(cnt, 0);
}

// ---- Batched GDN verify front fusion (P <= 16 / vseg) -----------------------
// Replaces 7 launches per GDN layer:
//   gemm(in_proj_a) + gemm(in_proj_b) + k_gdn_conv_l2n_b + k_convst_snap +
//   k_convst_update + k_gdn_gates + k_gdn_rowsave
// with 1 launch (256 threads/block):
//   blocks 0..15:  Q/K heads h=0..15 (conv + silu + l2norm + csnap + convst + grow K)
//   blocks 16..39: V channels 4096..10239 (conv + silu + csnap + convst + grow V)
//   blocks 40..40+P-1: in_proj_a + in_proj_b + gates + grow (g, beta) for row p
// Bit-identical to the unfused sequence (same fmaf contraction, 128-tree L2 norm,
// q4cp warp reduction, and softplus/sigmoid math).
__device__ __forceinline__ void gdnf_conv_seg_body(
    int b, int P, const float* __restrict__ qkvb, const float* __restrict__ cw,
    float* __restrict__ convst, float* __restrict__ convb, float* __restrict__ csnap,
    size_t csnap_rs, float* __restrict__ grow, size_t grow_rs, float qscale,
    int nqkv = 10240) {
  const int t = threadIdx.x;
  const int NQKV = nqkv;
  if (b < 16) {
    __shared__ float sm[128];
    const int qch = b * 128 + t;
    const int kch = 2048 + b * 128 + t;
    float qs0 = 0.f, qs1 = 0.f, qs2 = 0.f, qc0 = 0.f, qc1 = 0.f, qc2 = 0.f, qc3 = 0.f;
    float ks0 = 0.f, ks1 = 0.f, ks2 = 0.f, kc0 = 0.f, kc1 = 0.f, kc2 = 0.f, kc3 = 0.f;
    if (t < 128) {
      qs0 = convst[qch]; qs1 = convst[NQKV + qch]; qs2 = convst[2 * NQKV + qch];
      qc0 = cw[qch * 4 + 0]; qc1 = cw[qch * 4 + 1]; qc2 = cw[qch * 4 + 2]; qc3 = cw[qch * 4 + 3];
      ks0 = convst[kch]; ks1 = convst[NQKV + kch]; ks2 = convst[2 * NQKV + kch];
      kc0 = cw[kch * 4 + 0]; kc1 = cw[kch * 4 + 1]; kc2 = cw[kch * 4 + 2]; kc3 = cw[kch * 4 + 3];
    }
    for (int p = 0; p < P; p++) {
      float qv = 0.f, kv = 0.f, qc = 0.f, kc = 0.f;
      if (t < 128) {
        qc = qkvb[(size_t)p * NQKV + qch];
        const float qa = fmaf(qc3, qc, fmaf(qc2, qs2, fmaf(qc0, qs0, qc1 * qs1)));
        qv = qa * (1.f / (1.f + expf(-qa)));
        kc = qkvb[(size_t)p * NQKV + kch];
        const float ka = fmaf(kc3, kc, fmaf(kc2, ks2, fmaf(kc0, ks0, kc1 * ks1)));
        kv = ka * (1.f / (1.f + expf(-ka)));
        sm[t] = qv * qv;
      }
      __syncthreads();
      for (int off = 64; off > 0; off >>= 1) {
        if (t < off) sm[t] += sm[t + off];
        __syncthreads();
      }
      const float iq = rsqrtf(sm[0] + 1e-6f);
      __syncthreads();
      if (t < 128) sm[t] = kv * kv;
      __syncthreads();
      for (int off = 64; off > 0; off >>= 1) {
        if (t < off) sm[t] += sm[t + off];
        __syncthreads();
      }
      const float ik = rsqrtf(sm[0] + 1e-6f);
      if (t < 128) {
        const float q_out = qv * iq * qscale;
        const float k_out = kv * ik;
        convb[(size_t)p * NQKV + qch] = q_out;
        convb[(size_t)p * NQKV + kch] = k_out;
        if (grow) grow[(size_t)p * grow_rs + qch] = k_out;
        qs0 = qs1; qs1 = qs2; qs2 = qc;
        ks0 = ks1; ks1 = ks2; ks2 = kc;
        if (csnap) {
          float* cs = csnap + (size_t)p * csnap_rs;
          cs[qch] = qs0; cs[NQKV + qch] = qs1; cs[2 * NQKV + qch] = qs2;
          cs[kch] = ks0; cs[NQKV + kch] = ks1; cs[2 * NQKV + kch] = ks2;
        }
      }
      __syncthreads();
    }
    if (t < 128) {
      convst[qch] = qs0; convst[NQKV + qch] = qs1; convst[2 * NQKV + qch] = qs2;
      convst[kch] = ks0; convst[NQKV + kch] = ks1; convst[2 * NQKV + kch] = ks2;
    }
  } else {
    const int ch = 4096 + (b - 16) * 256 + t;
    float s0 = convst[ch], s1 = convst[NQKV + ch], s2 = convst[2 * NQKV + ch];
    const float c0 = cw[ch * 4 + 0], c1 = cw[ch * 4 + 1], c2 = cw[ch * 4 + 2], c3 = cw[ch * 4 + 3];
    for (int p = 0; p < P; p++) {
      const float c = qkvb[(size_t)p * NQKV + ch];
      const float a = fmaf(c3, c, fmaf(c2, s2, fmaf(c0, s0, c1 * s1)));
      const float v_out = a * (1.f / (1.f + expf(-a)));
      convb[(size_t)p * NQKV + ch] = v_out;
      if (grow) grow[(size_t)p * grow_rs + (ch - 2048)] = v_out;
      s0 = s1; s1 = s2; s2 = c;
      if (csnap) {
        float* cs = csnap + (size_t)p * csnap_rs;
        cs[ch] = s0; cs[NQKV + ch] = s1; cs[2 * NQKV + ch] = s2;
      }
    }
    convst[ch] = s0; convst[NQKV + ch] = s1; convst[2 * NQKV + ch] = s2;
  }
}

__device__ __forceinline__ void gdnf_ab_gates_slice(
    int slice, const uint8_t* __restrict__ ac, const uint8_t* __restrict__ as_,
    const float* __restrict__ acb, uint64_t a_ss, const uint8_t* __restrict__ bc,
    const uint8_t* __restrict__ bs, const float* __restrict__ bcb, uint64_t b_ss,
    const float* __restrict__ x_row, int cols, float* __restrict__ ga_row,
    float* __restrict__ gb_row, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, float* __restrict__ grow_row) {
  const int t = threadIdx.x;
  __shared__ float xs[2560];
  __shared__ float cbf_a[16], cbf_b[16];
  __shared__ float sa[16], sb[16];
  for (int i = t; i < cols; i += 256) xs[i] = x_row[i];
  if (t < 16) { cbf_a[t] = acb[t]; cbf_b[t] = bcb[t]; }
  __syncthreads();
  const int w = t >> 5, lane = t & 31;
  const int rbase = slice * 16;
  const uint64_t groups_per_row = (uint64_t)cols / 32;
  for (int k = 0; k < 2; k++) {
    const int lrow = w + k * 8;
    const uint64_t row = (uint64_t)(rbase + lrow);
    const uint8_t* rca = ac + row * (cols / 2);
    const uint8_t* rsa = as_ + row * a_ss;
    const uint8_t* rcb = bc + row * (cols / 2);
    const uint8_t* rsb = bs + row * b_ss;
    float acc_a = 0.f, acc_b = 0.f;
    for (uint64_t g = lane; g < groups_per_row; g += 32) {
      const uint4 pka = *(const uint4*)(rca + g * 16);
      const float sc_a = __half2float(*(const __half*)(rsa + g * 2));
      const uint4 pkb = *(const uint4*)(rcb + g * 16);
      const float sc_b = __half2float(*(const __half*)(rsb + g * 2));
      const float* xg = xs + g * 32;
      float xv[32];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float4 q = *(const float4*)(xg + i * 4);
        xv[i * 4] = q.x; xv[i * 4 + 1] = q.y; xv[i * 4 + 2] = q.z; xv[i * 4 + 3] = q.w;
      }
      const uint32_t wa[4] = {pka.x, pka.y, pka.z, pka.w};
      const uint32_t wb[4] = {pkb.x, pkb.y, pkb.z, pkb.w};
      float aa = 0.f, ab = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        uint32_t va = wa[i], vb = wb[i];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          aa = fmaf(cbf_a[va & 0xf], xv[i * 8 + j], aa);
          ab = fmaf(cbf_b[vb & 0xf], xv[i * 8 + j], ab);
          va >>= 4; vb >>= 4;
        }
      }
      acc_a = fmaf(aa, sc_a, acc_a);
      acc_b = fmaf(ab, sc_b, acc_b);
    }
    for (int off = 16; off > 0; off >>= 1) {
      acc_a += __shfl_down(acc_a, off, 32);
      acc_b += __shfl_down(acc_b, off, 32);
    }
    if (lane == 0) { sa[lrow] = acc_a; sb[lrow] = acc_b; }
  }
  __syncthreads();
  if (t < 16) {
    const int row = rbase + t;
    float sp = sa[t] + dt_bias[row];
    sp = sp > 20.f ? sp : log1pf(expf(sp));
    const float gv = -expf(A_log[row]) * sp;
    const float bv = 1.f / (1.f + expf(-sb[t]));
    ga_row[row] = gv;
    gb_row[row] = bv;
    if (grow_row) { grow_row[8192 + row] = gv; grow_row[8240 + row] = bv; }
  }
}

__global__ __launch_bounds__(256) void k_gdnf_verify_pre_b(
    const float* __restrict__ qkvb, const float* __restrict__ cw, float* __restrict__ convst,
    float* __restrict__ convb, float* __restrict__ csnap, size_t csnap_rs,
    float* __restrict__ grow, size_t grow_rs, float qscale,
    const uint8_t* __restrict__ ac, const uint8_t* __restrict__ as_,
    const float* __restrict__ acb, uint64_t a_ss, const uint8_t* __restrict__ bc,
    const uint8_t* __restrict__ bs, const float* __restrict__ bcb, uint64_t b_ss,
    const float* __restrict__ xb, int cols, float* __restrict__ g48b,
    float* __restrict__ beta48b, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, int P) {
  const int bid = blockIdx.x;
  if (bid < 40) {
    gdnf_conv_seg_body(bid, P, qkvb, cw, convst, convb, csnap, csnap_rs, grow, grow_rs, qscale);
  } else {
    const int idx = bid - 40;
    const int p = idx / 3, sl = idx % 3;
    if (p < P)
      gdnf_ab_gates_slice(sl, ac, as_, acb, a_ss, bc, bs, bcb, b_ss, xb + (size_t)p * cols, cols,
                          g48b + (size_t)p * 48, beta48b + (size_t)p * 48, A_log, dt_bias,
                          grow ? grow + (size_t)p * grow_rs : nullptr);
  }
}

__global__ __launch_bounds__(256) void k_gdnf_vseg_pre(
    const float* __restrict__ qkvb, const float* __restrict__ cw, float* __restrict__ convb,
    GdnVSegs sg, size_t csnap_rs, float* __restrict__ grow, size_t grow_rs, float qscale,
    const uint8_t* __restrict__ ac, const uint8_t* __restrict__ as_,
    const float* __restrict__ acb, uint64_t a_ss, const uint8_t* __restrict__ bc,
    const uint8_t* __restrict__ bs, const float* __restrict__ bcb, uint64_t b_ss,
    const float* __restrict__ xb, int cols, float* __restrict__ g48b,
    float* __restrict__ beta48b, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, int R) {
  const int bid = blockIdx.x;
  const int nconv = sg.n * 40;
  if (bid < nconv) {
    const int s = bid / 40, b = bid % 40;
    const GdnVSeg& g = sg.s[s];
    gdnf_conv_seg_body(b, g.P, qkvb + (size_t)g.r0 * 10240, cw, g.convst,
                       convb + (size_t)g.r0 * 10240, g.csnap, csnap_rs,
                       grow + (size_t)g.r0 * grow_rs, grow_rs, qscale);
  } else {
    const int idx = bid - nconv;
    const int r = idx / 3, sl = idx % 3;
    if (r < R)
      gdnf_ab_gates_slice(sl, ac, as_, acb, a_ss, bc, bs, bcb, b_ss, xb + (size_t)r * cols, cols,
                          g48b + (size_t)r * 48, beta48b + (size_t)r * 48, A_log, dt_bias,
                          grow + (size_t)r * grow_rs);
  }
}
QWENOX_TU_API void launch_k_convst_snap_vseg(int gx, int gy, int gz, int nb, int lds, const float* qkvb, GdnVSegs sg, int qkv, size_t snaptstride,
                               hipStream_t st_) {
  k_convst_snap_vseg<<<dim3(gx, gy, gz), nb, lds, st_>>>(qkvb, sg, qkv, snaptstride);
}
QWENOX_TU_API void launch_k_convst_update_v2(int gx, int gy, int gz, int nb, int lds, float* convst, const float* x, int P, int qkv,
                               hipStream_t st_) {
  k_convst_update<float><<<dim3(gx, gy, gz), nb, lds, st_>>>(convst, x, P, qkv);
}
QWENOX_TU_API void launch_k_convst_update_v1(int gx, int gy, int gz, int nb, int lds, float* convst, const uint16_t* x, int P, int qkv,
                               hipStream_t st_) {
  k_convst_update<uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(convst, x, P, qkv);
}
QWENOX_TU_API void launch_k_convst_update_vseg(int gx, int gy, int gz, int nb, int lds, const float* x, GdnVSegs sg, int qkv,
                               hipStream_t st_) {
  k_convst_update_vseg<<<dim3(gx, gy, gz), nb, lds, st_>>>(x, sg, qkv);
}
QWENOX_TU_API void launch_k_gdn_chunk(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* S, float* out, float* ws, int P, int qkvstride,
                               hipStream_t st_) {
  k_gdn_chunk<<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, gb, bb, S, out, ws, P, qkvstride);
}
QWENOX_TU_API void launch_k_gdn_conv_b(int gx, int gy, int gz, int nb, int lds, const float* x, const float* cw, const float* convst, float* out, int P, int qkv,
                               hipStream_t st_) {
  k_gdn_conv_b<<<dim3(gx, gy, gz), nb, lds, st_>>>(x, cw, convst, out, P, qkv);
}
QWENOX_TU_API void launch_k_gdn_conv_l2n_b_v3(int gx, int gy, int gz, int nb, int lds, const float* x, const float* cw, const float* convst, float* out, int P, int qkv, int nqk, float qscale,
                               hipStream_t st_) {
  if (gy == P && P >= 32 && nb == 256 && lds == 0)
    k_gdn_conv_l2n_b_strip<float, float, 32><<<dim3(gx, (P + 31) / 32, gz), 256, 0, st_>>>(x, cw, convst, out, P, qkv, nqk, qscale);
  else
    k_gdn_conv_l2n_b<float, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, cw, convst, out, P, qkv, nqk, qscale);
}
QWENOX_TU_API void launch_k_gdn_conv_l2n_b_v2(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, const float* cw, const float* convst, float* out, int P, int qkv, int nqk, float qscale,
                               hipStream_t st_) {
  if (gy == P && P >= 32 && nb == 256 && lds == 0)
    k_gdn_conv_l2n_b_strip<uint16_t, float, 32><<<dim3(gx, (P + 31) / 32, gz), 256, 0, st_>>>(x, cw, convst, out, P, qkv, nqk, qscale);
  else
    k_gdn_conv_l2n_b<uint16_t, float><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, cw, convst, out, P, qkv, nqk, qscale);
}
QWENOX_TU_API void launch_k_gdn_conv_l2n_b_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* x, const float* cw, const float* convst, uint16_t* out, int P, int qkv, int nqk, float qscale,
                               hipStream_t st_) {
  if (gy == P && P >= 32 && nb == 256 && lds == 0)
    k_gdn_conv_l2n_b_strip<uint16_t, uint16_t, 32><<<dim3(gx, (P + 31) / 32, gz), 256, 0, st_>>>(x, cw, convst, out, P, qkv, nqk, qscale);
  else
    k_gdn_conv_l2n_b<uint16_t, uint16_t><<<dim3(gx, gy, gz), nb, lds, st_>>>(x, cw, convst, out, P, qkv, nqk, qscale);
}
QWENOX_TU_API void launch_k_gdn_conv_l2n_vseg(int gx, int gy, int gz, int nb, int lds, const float* x, const float* cw, float* out, GdnVSegs sg, int qkv, int nqk, float qscale,
                               hipStream_t st_) {
  k_gdn_conv_l2n_vseg<<<dim3(gx, gy, gz), nb, lds, st_>>>(x, cw, out, sg, qkv, nqk, qscale);
}
QWENOX_TU_API void launch_k_gdn_fused_v2(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* Sg, float* out, int P, int qkvstride,
                               hipStream_t st_) {
  k_gdn_fused<float, false><<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, gb, bb, Sg, out, P, qkvstride);
}
QWENOX_TU_API void launch_k_gdn_fused_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* qkv, const float* gb, const float* bb, float* Sg, uint16_t* out, int P, int qkvstride,
                               hipStream_t st_) {
  k_gdn_fused<uint16_t, false><<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, gb, bb, Sg, out, P, qkvstride);
}
QWENOX_TU_API void launch_k_gdn_fused_gn_v1(int gx, int gy, int gz, int nb, int lds, const uint16_t* qkv, const float* gb, const float* bb, float* Sg, const uint16_t* zb, const float* gnw, float eps, int zstride, uint16_t* out_bf16, int P, int qkvstride, int out_stride,
                               hipStream_t st_) {
  k_gdn_fused<uint16_t, true><<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, gb, bb, Sg, nullptr, P, qkvstride, zb, gnw, eps, zstride, out_bf16, out_stride);
}
QWENOX_TU_API void launch_k_gdn_inter(int gx, int gy, int gz, int nb, int lds, const float* qkv, float* S, float* out, const float* ws, int P, int qkvstride,
                               hipStream_t st_) {
  k_gdn_inter<GDN_NT_INTER><<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, S, out, ws, P, qkvstride);
}
QWENOX_TU_API void launch_k_gdn_inter_strip(int gx, int gy, int gz, int nb, int lds, const float* qkv, float* S, float* out, const float* ws, int P, int qkvstride,
                               hipStream_t st_) {
  k_gdn_inter_strip<<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, S, out, ws, P, qkvstride);
}
QWENOX_TU_API void launch_k_gdn_intra_v2(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* ws, int P, int qkvstride,
                               hipStream_t st_) {
  k_gdn_intra<1024, true, false><<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, gb, bb, ws, P, qkvstride);
}
QWENOX_TU_API void launch_k_gdn_intra_v1(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* ws, int P, int qkvstride,
                               hipStream_t st_) {
  k_gdn_intra<1024, true, true><<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, gb, bb, ws, P, qkvstride);
}
QWENOX_TU_API void launch_k_gdn_intra_v3(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* ws, int P, int qkvstride,
                               hipStream_t st_) {
  k_gdn_intra<GDN_NT_INTRA, false, false><<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, gb, bb, ws, P, qkvstride);
}
QWENOX_TU_API void launch_k_gdn_intra_p2(int gx, int gy, int gz, int nb, int lds, const float* qkv, const float* gb, const float* bb, float* ws, int P, int qkvstride,
                               hipStream_t st_) {
  k_gdn_intra_p2<<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, gb, bb, ws, P, qkvstride);
}
QWENOX_TU_API void launch_k_gdn_verify_vseg(int gx, int gy, int gz, int nb, int lds, float* qkv, const float* g48, const float* b48, GdnVSegs sg, int stride,
                               hipStream_t st_) {
  k_gdn_verify_vseg<<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, g48, b48, sg, stride);
}
QWENOX_TU_API void launch_k_gdnf_pre(int gx, int gy, int gz, int nb, int lds, float* qkv, const float* cw, float* convst, float qscale, const uint8_t* ac, const uint8_t* as_, const float* acb, uint64_t a_ss, const uint8_t* bc, const uint8_t* bs, const float* bcb, uint64_t b_ss, const float* x, int cols, float* ga, float* gb, const float* A_log, const float* dt_bias, int* cnt,
                               hipStream_t st_) {
  k_gdnf_pre<<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, cw, convst, qscale, ac, as_, acb, a_ss, bc, bs, bcb, b_ss, x, cols, ga, gb, A_log, dt_bias, cnt);
}
QWENOX_TU_API void launch_k_gdnf_verify_pre_b(int gx, int gy, int gz, int nb, int lds, const float* qkvb, const float* cw, float* convst, float* convb, float* csnap, size_t csnap_rs, float* grow, size_t grow_rs, float qscale, const uint8_t* ac, const uint8_t* as_, const float* acb, uint64_t a_ss, const uint8_t* bc, const uint8_t* bs, const float* bcb, uint64_t b_ss, const float* xb, int cols, float* g48b, float* beta48b, const float* A_log, const float* dt_bias, int P,
                               hipStream_t st_) {
  k_gdnf_verify_pre_b<<<dim3(gx, gy, gz), nb, lds, st_>>>(qkvb, cw, convst, convb, csnap, csnap_rs, grow, grow_rs, qscale, ac, as_, acb, a_ss, bc, bs, bcb, b_ss, xb, cols, g48b, beta48b, A_log, dt_bias, P);
}

// Generalized BF16 in_proj_a/b GDN front fusion (P=1 decode, any nqkv/hv/cols):
// blocks 0..15 = Q/K conv+l2norm, 16..nb_conv-1 = V conv, nb_conv..nb_conv+hv-1 =
// one 256-thread block per v-head computing aw[h].x and bw[h].x (k_bf16_gemv_row
// reduction order) + softplus/sigmoid gates directly, with zero atomics.
__global__ __launch_bounds__(256) void k_gdnf_bf16_pre(
    int nqkv, int hv, float* __restrict__ qkv, const float* __restrict__ cw,
    float* __restrict__ convst, float qscale, const uint16_t* __restrict__ aw,
    const uint16_t* __restrict__ bw, const float* __restrict__ x, int cols,
    float* __restrict__ ga, float* __restrict__ gb, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias) {
  const int bid = blockIdx.x, t = threadIdx.x;
  const int nb_conv = 16 + (nqkv - 4096) / 256;
  if (bid < 16) {
    __shared__ float sm[128];
    const int h = bid;
    float v = 0.f, kv = 0.f;
    if (t < 128) {
      v = gdnf_conv(qkv, cw, convst, nqkv, h * 128 + t);
      kv = gdnf_conv(qkv, cw, convst, nqkv, 2048 + h * 128 + t);
      sm[t] = v * v;
    }
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
      if (t < off) sm[t] += sm[t + off];
      __syncthreads();
    }
    const float iq = rsqrtf(sm[0] + 1e-6f);
    __syncthreads();
    if (t < 128) sm[t] = kv * kv;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
      if (t < off) sm[t] += sm[t + off];
      __syncthreads();
    }
    const float ik = rsqrtf(sm[0] + 1e-6f);
    if (t < 128) {
      qkv[h * 128 + t] = v * iq * qscale;
      qkv[2048 + h * 128 + t] = kv * ik;
    }
    return;
  }
  if (bid < nb_conv) {
    const int ch = 4096 + (bid - 16) * 256 + t;
    if (ch < nqkv) qkv[ch] = gdnf_conv(qkv, cw, convst, nqkv, ch);
    return;
  }
  const int h = bid - nb_conv;
  if (h >= hv) return;
  const uint16_t* rwa = aw + (uint64_t)h * cols;
  const uint16_t* rwb = bw + (uint64_t)h * cols;
  float acc_a = 0.f, acc_b = 0.f;
  for (uint64_t c = (uint64_t)t * 8; c < (uint64_t)cols; c += 256 * 8) {
    const uint4 pka = *(const uint4*)(rwa + c);
    const uint4 pkb = *(const uint4*)(rwb + c);
    const float4 xa = *(const float4*)(x + c);
    const float4 xb = *(const float4*)(x + c + 4);
    const uint32_t pwa[4] = {pka.x, pka.y, pka.z, pka.w};
    const uint32_t pwb[4] = {pkb.x, pkb.y, pkb.z, pkb.w};
    const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      acc_a += __uint_as_float(pwa[j] << 16) * xv[2 * j];
      acc_a += __uint_as_float(pwa[j] & 0xFFFF0000u) * xv[2 * j + 1];
      acc_b += __uint_as_float(pwb[j] << 16) * xv[2 * j];
      acc_b += __uint_as_float(pwb[j] & 0xFFFF0000u) * xv[2 * j + 1];
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc_a += __shfl_down_sync(~0ull, acc_a, off);
    acc_b += __shfl_down_sync(~0ull, acc_b, off);
  }
  __shared__ float reda[8], redb[8];
  const int lane = t & 31, wid = t >> 5;
  if (lane == 0) {
    reda[wid] = acc_a;
    redb[wid] = acc_b;
  }
  __syncthreads();
  if (t == 0) {
    float av = 0.f, bv = 0.f;
    for (int i = 0; i < 8; i++) {
      av += reda[i];
      bv += redb[i];
    }
    float sp = av + dt_bias[h];
    sp = sp > 20.f ? sp : log1pf(expf(sp));
    ga[h] = -expf(A_log[h]) * sp;
    gb[h] = 1.f / (1.f + expf(-bv));
  }
}

// Generalized Q4CP (dtype=5) in_proj_a/b GDN front fusion (P=1 decode, any
// nqkv/hv/cols with cols % 32 == 0): blocks 0..15 = Q/K conv+l2norm,
// 16..nb_conv-1 = V conv, nb_conv..nb_conv+hv-1 = one 256-thread block per
// v-head computing aw[h].x and bw[h].x + softplus/sigmoid gates with zero atomics.
__global__ __launch_bounds__(256) void k_gdnf_q4cp_pre(
    int nqkv, int hv, float* __restrict__ qkv, const float* __restrict__ cw,
    float* __restrict__ convst, float qscale,
    const uint8_t* __restrict__ ac, const uint8_t* __restrict__ as_,
    const float* __restrict__ acb, uint64_t a_ss,
    const uint8_t* __restrict__ bc, const uint8_t* __restrict__ bs,
    const float* __restrict__ bcb, uint64_t b_ss,
    const float* __restrict__ x, int cols, float* __restrict__ ga, float* __restrict__ gb,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias) {
  const int bid = blockIdx.x, t = threadIdx.x;
  const int nb_conv = 16 + (nqkv - 4096) / 256;
  if (bid < 16) {
    __shared__ float sm[128];
    const int h = bid;
    float v = 0.f, kv = 0.f;
    if (t < 128) {
      v = gdnf_conv(qkv, cw, convst, nqkv, h * 128 + t);
      kv = gdnf_conv(qkv, cw, convst, nqkv, 2048 + h * 128 + t);
      sm[t] = v * v;
    }
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
      if (t < off) sm[t] += sm[t + off];
      __syncthreads();
    }
    const float iq = rsqrtf(sm[0] + 1e-6f);
    __syncthreads();
    if (t < 128) sm[t] = kv * kv;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
      if (t < off) sm[t] += sm[t + off];
      __syncthreads();
    }
    const float ik = rsqrtf(sm[0] + 1e-6f);
    if (t < 128) {
      qkv[h * 128 + t] = v * iq * qscale;
      qkv[2048 + h * 128 + t] = kv * ik;
    }
    return;
  }
  if (bid < nb_conv) {
    const int ch = 4096 + (bid - 16) * 256 + t;
    if (ch < nqkv) qkv[ch] = gdnf_conv(qkv, cw, convst, nqkv, ch);
    return;
  }
  const int h = bid - nb_conv;
  if (h >= hv) return;
  __shared__ float cba[16], cbb[16];
  if (t < 16) {
    cba[t] = acb[t];
    cbb[t] = bcb[t];
  }
  __syncthreads();
  const int groups = cols >> 5;
  const int sub = t & 3;
  const uint8_t* rca = ac + (size_t)h * (size_t)(cols >> 1);
  const uint8_t* rsa = as_ + (size_t)h * a_ss;
  const uint8_t* rcb = bc + (size_t)h * (size_t)(cols >> 1);
  const uint8_t* rsb = bs + (size_t)h * b_ss;
  float acc_a = 0.f, acc_b = 0.f;
  for (int g = t >> 2; g < groups; g += 64) {
    uint32_t va = *(const uint32_t*)(rca + (size_t)g * 16 + sub * 4);
    uint32_t vb = *(const uint32_t*)(rcb + (size_t)g * 16 + sub * 4);
    const float sa = __half2float(*(const __half*)(rsa + (size_t)g * 2));
    const float sb = __half2float(*(const __half*)(rsb + (size_t)g * 2));
    const float* xg = x + (size_t)g * 32 + sub * 8;
    const float4 x0 = *(const float4*)xg;
    const float4 x1 = *(const float4*)(xg + 4);
    const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    float la = 0.f, lb = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      la = fmaf(cba[va & 0xfu], xv[j], la);
      lb = fmaf(cbb[vb & 0xfu], xv[j], lb);
      va >>= 4;
      vb >>= 4;
    }
    acc_a = fmaf(la, sa, acc_a);
    acc_b = fmaf(lb, sb, acc_b);
  }
  for (int off = 16; off > 0; off >>= 1) {
    acc_a += __shfl_down_sync(~0ull, acc_a, off);
    acc_b += __shfl_down_sync(~0ull, acc_b, off);
  }
  __shared__ float reda[8], redb[8];
  const int lane = t & 31, wid = t >> 5;
  if (lane == 0) {
    reda[wid] = acc_a;
    redb[wid] = acc_b;
  }
  __syncthreads();
  if (t == 0) {
    float av = 0.f, bv = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      av += reda[i];
      bv += redb[i];
    }
    float sp = av + dt_bias[h];
    sp = sp > 20.f ? sp : log1pf(expf(sp));
    ga[h] = -expf(A_log[h]) * sp;
    gb[h] = 1.f / (1.f + expf(-bv));
  }
}

// Generalized BF16 in_proj_a/b batched GDN verify front fusion (P = 1..8):
// blocks 0..nb_conv-1 run wave32 float4 conv+silu+l2norm+snap+update+rowsave
// (bit-identical to k_gdn_conv_l2n_b + k_convst_snap + k_convst_update +
// k_gdn_rowsave); blocks nb_conv..nb_conv+hv-1 run k_bf16_gemv_row_mp<P, false>
// on aw[h] & bw[h] + gates + grow (g, beta).
template <int P>
__global__ __launch_bounds__(256) void k_gdnf_bf16_verify_pre_b(
    int nqkv, int hv, const float* __restrict__ qkvb, const float* __restrict__ cw,
    float* __restrict__ convst, float* __restrict__ convb, float* __restrict__ csnap,
    size_t csnap_rs, float* __restrict__ grow, size_t grow_rs, float qscale,
    const uint16_t* __restrict__ aw, const uint16_t* __restrict__ bw,
    const float* __restrict__ xb, int cols, float* __restrict__ g48b,
    float* __restrict__ beta48b, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias) {
  const int bid = blockIdx.x, t = threadIdx.x;
  const int nb_conv = (nqkv + 1023) / 1024;
  if (bid < nb_conv) {
    const int lane = t & 31;
    const int slice = bid * 8 + (t >> 5);
    if (slice * 128 >= nqkv) return;
    const int ch = slice * 128 + lane * 4;
    float4 st0 = *reinterpret_cast<const float4*>(convst + ch);
    float4 st1 = *reinterpret_cast<const float4*>(convst + nqkv + ch);
    float4 st2 = *reinterpret_cast<const float4*>(convst + 2 * nqkv + ch);
    const float c0x = cw[(ch + 0) * 4 + 0], c1x = cw[(ch + 0) * 4 + 1], c2x = cw[(ch + 0) * 4 + 2], c3x = cw[(ch + 0) * 4 + 3];
    const float c0y = cw[(ch + 1) * 4 + 0], c1y = cw[(ch + 1) * 4 + 1], c2y = cw[(ch + 1) * 4 + 2], c3y = cw[(ch + 1) * 4 + 3];
    const float c0z = cw[(ch + 2) * 4 + 0], c1z = cw[(ch + 2) * 4 + 1], c2z = cw[(ch + 2) * 4 + 2], c3z = cw[(ch + 2) * 4 + 3];
    const float c0w = cw[(ch + 3) * 4 + 0], c1w = cw[(ch + 3) * 4 + 1], c2w = cw[(ch + 3) * 4 + 2], c3w = cw[(ch + 3) * 4 + 3];
    for (int p = 0; p < P; p++) {
      const float4 xv = *reinterpret_cast<const float4*>(qkvb + (size_t)p * nqkv + ch);
      float4 a;
      a.x = c3x * xv.x;
      a.y = c3y * xv.y;
      a.z = c3z * xv.z;
      a.w = c3w * xv.w;
      asm volatile("" : "+v"(a.x), "+v"(a.y), "+v"(a.z), "+v"(a.w));
      a.x = fmaf(c2x, st2.x, fmaf(c1x, st1.x, fmaf(c0x, st0.x, a.x)));
      a.y = fmaf(c2y, st2.y, fmaf(c1y, st1.y, fmaf(c0y, st0.y, a.y)));
      a.z = fmaf(c2z, st2.z, fmaf(c1z, st1.z, fmaf(c0z, st0.z, a.z)));
      a.w = fmaf(c2w, st2.w, fmaf(c1w, st1.w, fmaf(c0w, st0.w, a.w)));
      float4 o;
      o.x = a.x / (1.f + expf(-a.x));
      o.y = a.y / (1.f + expf(-a.y));
      o.z = a.z / (1.f + expf(-a.z));
      o.w = a.w / (1.f + expf(-a.w));
      if (slice < 32) {
#pragma clang fp contract(off)
        float s0 = o.x * o.x, s1 = o.y * o.y;
        float s2 = o.z * o.z, s3 = o.w * o.w;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
          s0 = s0 + __shfl_down(s0, d, 32);
          s1 = s1 + __shfl_down(s1, d, 32);
          s2 = s2 + __shfl_down(s2, d, 32);
          s3 = s3 + __shfl_down(s3, d, 32);
        }
        float tot = (s0 + s2) + (s1 + s3);
        tot = __shfl(tot, 0, 32);
        const float inv = rsqrtf(tot + 1e-6f);
        if (slice < 16) {
          o.x = o.x * inv * qscale;
          o.y = o.y * inv * qscale;
          o.z = o.z * inv * qscale;
          o.w = o.w * inv * qscale;
        } else {
          o.x = o.x * inv;
          o.y = o.y * inv;
          o.z = o.z * inv;
          o.w = o.w * inv;
        }
      }
      *reinterpret_cast<float4*>(convb + (size_t)p * nqkv + ch) = o;
      if (grow && slice >= 16)
        *reinterpret_cast<float4*>(grow + (size_t)p * grow_rs + (ch - 2048)) = o;
      st0 = st1;
      st1 = st2;
      st2 = xv;
      if (csnap) {
        float* cs = csnap + (size_t)p * csnap_rs;
        *reinterpret_cast<float4*>(cs + ch) = st0;
        *reinterpret_cast<float4*>(cs + nqkv + ch) = st1;
        *reinterpret_cast<float4*>(cs + 2 * nqkv + ch) = st2;
      }
    }
    *reinterpret_cast<float4*>(convst + ch) = st0;
    *reinterpret_cast<float4*>(convst + nqkv + ch) = st1;
    *reinterpret_cast<float4*>(convst + 2 * nqkv + ch) = st2;
    return;
  }
  const int h = bid - nb_conv;
  if (h >= hv) return;
  const uint16_t* rwa = aw + (uint64_t)h * cols;
  const uint16_t* rwb = bw + (uint64_t)h * cols;
  float acc_a[P], acc_b[P];
#pragma unroll
  for (int p = 0; p < P; p++) {
    acc_a[p] = 0.f;
    acc_b[p] = 0.f;
  }
  for (uint64_t c = (uint64_t)t * 8; c < (uint64_t)cols; c += 256 * 8) {
    const uint4 pka = *(const uint4*)(rwa + c);
    const uint4 pkb = *(const uint4*)(rwb + c);
    const uint32_t pwa[4] = {pka.x, pka.y, pka.z, pka.w};
    const uint32_t pwb[4] = {pkb.x, pkb.y, pkb.z, pkb.w};
    float wva[8], wvb[8];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      wva[2 * j] = __uint_as_float(pwa[j] << 16);
      wva[2 * j + 1] = __uint_as_float(pwa[j] & 0xFFFF0000u);
      wvb[2 * j] = __uint_as_float(pwb[j] << 16);
      wvb[2 * j + 1] = __uint_as_float(pwb[j] & 0xFFFF0000u);
    }
#pragma unroll
    for (int p = 0; p < P; p++) {
      const float* xp = xb + (uint64_t)p * cols + c;
      const float4 xa = *(const float4*)xp, xbb = *(const float4*)(xp + 4);
      const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xbb.x, xbb.y, xbb.z, xbb.w};
#pragma unroll
      for (int j = 0; j < 8; j++) {
        acc_a[p] += wva[j] * xv[j];
        acc_b[p] += wvb[j] * xv[j];
      }
    }
  }
  __shared__ float reda[P][8], redb[P][8];
  const int lane = t & 31, wid = t >> 5;
#pragma unroll
  for (int p = 0; p < P; p++) {
    for (int off = 16; off > 0; off >>= 1) {
      acc_a[p] += __shfl_down_sync(~0ull, acc_a[p], off);
      acc_b[p] += __shfl_down_sync(~0ull, acc_b[p], off);
    }
    if (lane == 0) {
      reda[p][wid] = acc_a[p];
      redb[p][wid] = acc_b[p];
    }
  }
  __syncthreads();
  if (t < P) {
    float av = 0.f, bv = 0.f;
    for (int i = 0; i < 8; i++) {
      av += reda[t][i];
      bv += redb[t][i];
    }
    float sp = av + dt_bias[h];
    sp = sp > 20.f ? sp : log1pf(expf(sp));
    const float gv = -expf(A_log[h]) * sp;
    const float bval = 1.f / (1.f + expf(-bv));
    g48b[(size_t)t * hv + h] = gv;
    beta48b[(size_t)t * hv + h] = bval;
    if (grow) {
      const int off_g = nqkv - 2048;
      float* gr = grow + (size_t)t * grow_rs;
      gr[off_g + h] = gv;
      gr[off_g + hv + h] = bval;
    }
  }
}

// Multi-segment BF16 in_proj_a/b batched GDN verify front fusion (R = 1..64):
// replaces 2*ceil(R/8) BF16 in_proj_a/b GEMMs + 5 state launches with 1 launch.
// Blocks 0..nseg*nb_conv-1 run per-segment conv+silu+l2norm+snap+update+rowsave;
// blocks nseg*nb_conv..+hv-1 compute aw[h]/bw[h] + gates + grow over all R rows
// (weight row loaded once into VGPRs when cols == 2048; bit-exact with
// k_gdnf_bf16_verify_pre_b).
__global__ __launch_bounds__(256) void k_gdnf_bf16_vseg_pre(
    int nqkv, int hv, const float* __restrict__ qkvb, const float* __restrict__ cw,
    float* __restrict__ convb, GdnVSegs sg, size_t csnap_rs,
    float* __restrict__ grow, size_t grow_rs, float qscale,
    const uint16_t* __restrict__ aw, const uint16_t* __restrict__ bw,
    const float* __restrict__ xb, int cols, float* __restrict__ g48b,
    float* __restrict__ beta48b, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, int R) {
  const int bid = blockIdx.x, t = threadIdx.x;
  const int nb_conv = (nqkv + 1023) / 1024;
  const int conv_blks = sg.n * nb_conv;
  if (bid < conv_blks) {
    const int s = bid / nb_conv;
    const int cb = bid % nb_conv;
    const GdnVSeg& g = sg.s[s];
    const int lane = t & 31;
    const int slice = cb * 8 + (t >> 5);
    if (slice * 128 >= nqkv) return;
    const int ch = slice * 128 + lane * 4;
    float4 st0 = *reinterpret_cast<const float4*>(g.convst + ch);
    float4 st1 = *reinterpret_cast<const float4*>(g.convst + nqkv + ch);
    float4 st2 = *reinterpret_cast<const float4*>(g.convst + 2 * nqkv + ch);
    const float c0x = cw[(ch + 0) * 4 + 0], c1x = cw[(ch + 0) * 4 + 1], c2x = cw[(ch + 0) * 4 + 2], c3x = cw[(ch + 0) * 4 + 3];
    const float c0y = cw[(ch + 1) * 4 + 0], c1y = cw[(ch + 1) * 4 + 1], c2y = cw[(ch + 1) * 4 + 2], c3y = cw[(ch + 1) * 4 + 3];
    const float c0z = cw[(ch + 2) * 4 + 0], c1z = cw[(ch + 2) * 4 + 1], c2z = cw[(ch + 2) * 4 + 2], c3z = cw[(ch + 2) * 4 + 3];
    const float c0w = cw[(ch + 3) * 4 + 0], c1w = cw[(ch + 3) * 4 + 1], c2w = cw[(ch + 3) * 4 + 2], c3w = cw[(ch + 3) * 4 + 3];
    for (int p = 0; p < g.P; p++) {
      const int row = g.r0 + p;
      const float4 xv = *reinterpret_cast<const float4*>(qkvb + (size_t)row * nqkv + ch);
      float4 a;
      a.x = c3x * xv.x;
      a.y = c3y * xv.y;
      a.z = c3z * xv.z;
      a.w = c3w * xv.w;
      asm volatile("" : "+v"(a.x), "+v"(a.y), "+v"(a.z), "+v"(a.w));
      a.x = fmaf(c2x, st2.x, fmaf(c1x, st1.x, fmaf(c0x, st0.x, a.x)));
      a.y = fmaf(c2y, st2.y, fmaf(c1y, st1.y, fmaf(c0y, st0.y, a.y)));
      a.z = fmaf(c2z, st2.z, fmaf(c1z, st1.z, fmaf(c0z, st0.z, a.z)));
      a.w = fmaf(c2w, st2.w, fmaf(c1w, st1.w, fmaf(c0w, st0.w, a.w)));
      float4 o;
      o.x = a.x / (1.f + expf(-a.x));
      o.y = a.y / (1.f + expf(-a.y));
      o.z = a.z / (1.f + expf(-a.z));
      o.w = a.w / (1.f + expf(-a.w));
      if (slice < 32) {
#pragma clang fp contract(off)
        float s0 = o.x * o.x, s1 = o.y * o.y;
        float s2 = o.z * o.z, s3 = o.w * o.w;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
          s0 = s0 + __shfl_down(s0, d, 32);
          s1 = s1 + __shfl_down(s1, d, 32);
          s2 = s2 + __shfl_down(s2, d, 32);
          s3 = s3 + __shfl_down(s3, d, 32);
        }
        float tot = (s0 + s2) + (s1 + s3);
        tot = __shfl(tot, 0, 32);
        const float inv = rsqrtf(tot + 1e-6f);
        if (slice < 16) {
          o.x = o.x * inv * qscale;
          o.y = o.y * inv * qscale;
          o.z = o.z * inv * qscale;
          o.w = o.w * inv * qscale;
        } else {
          o.x = o.x * inv;
          o.y = o.y * inv;
          o.z = o.z * inv;
          o.w = o.w * inv;
        }
      }
      *reinterpret_cast<float4*>(convb + (size_t)row * nqkv + ch) = o;
      if (grow && slice >= 16)
        *reinterpret_cast<float4*>(grow + (size_t)row * grow_rs + (ch - 2048)) = o;
      st0 = st1;
      st1 = st2;
      st2 = xv;
      if (g.csnap) {
        float* cs = g.csnap + (size_t)p * csnap_rs;
        *reinterpret_cast<float4*>(cs + ch) = st0;
        *reinterpret_cast<float4*>(cs + nqkv + ch) = st1;
        *reinterpret_cast<float4*>(cs + 2 * nqkv + ch) = st2;
      }
    }
    *reinterpret_cast<float4*>(g.convst + ch) = st0;
    *reinterpret_cast<float4*>(g.convst + nqkv + ch) = st1;
    *reinterpret_cast<float4*>(g.convst + 2 * nqkv + ch) = st2;
    return;
  }
  const int h = bid - conv_blks;
  if (h >= hv) return;
  const uint16_t* rwa = aw + (uint64_t)h * cols;
  const uint16_t* rwb = bw + (uint64_t)h * cols;
  __shared__ float reda[8][8], redb[8][8];
  const int lane = t & 31, wid = t >> 5;
  const float alog_h = -expf(A_log[h]);
  const float dtb_h = dt_bias[h];
  const int off_g = nqkv - 2048;
  if (cols == 2048) {
    const uint4 pka = *(const uint4*)(rwa + (uint64_t)t * 8);
    const uint4 pkb = *(const uint4*)(rwb + (uint64_t)t * 8);
    const float wva[8] = {
        __uint_as_float(pka.x << 16), __uint_as_float(pka.x & 0xFFFF0000u),
        __uint_as_float(pka.y << 16), __uint_as_float(pka.y & 0xFFFF0000u),
        __uint_as_float(pka.z << 16), __uint_as_float(pka.z & 0xFFFF0000u),
        __uint_as_float(pka.w << 16), __uint_as_float(pka.w & 0xFFFF0000u)};
    const float wvb[8] = {
        __uint_as_float(pkb.x << 16), __uint_as_float(pkb.x & 0xFFFF0000u),
        __uint_as_float(pkb.y << 16), __uint_as_float(pkb.y & 0xFFFF0000u),
        __uint_as_float(pkb.z << 16), __uint_as_float(pkb.z & 0xFFFF0000u),
        __uint_as_float(pkb.w << 16), __uint_as_float(pkb.w & 0xFFFF0000u)};
    for (int r0 = 0; r0 < R; r0 += 8) {
      const int pn = min(8, R - r0);
      float acc_a[8], acc_b[8];
#pragma unroll
      for (int p = 0; p < 8; p++) {
        if (p < pn) {
          const float* xp = xb + (uint64_t)(r0 + p) * 2048 + (uint64_t)t * 8;
          const float4 xa = *(const float4*)xp, xbb = *(const float4*)(xp + 4);
          const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xbb.x, xbb.y, xbb.z, xbb.w};
          float aa = 0.f, ab = 0.f;
#pragma unroll
          for (int j = 0; j < 8; j++) {
            aa += wva[j] * xv[j];
            ab += wvb[j] * xv[j];
          }
          acc_a[p] = aa;
          acc_b[p] = ab;
        }
      }
#pragma unroll
      for (int p = 0; p < 8; p++) {
        if (p < pn) {
          float aa = acc_a[p], ab = acc_b[p];
          for (int off = 16; off > 0; off >>= 1) {
            aa += __shfl_down_sync(~0ull, aa, off);
            ab += __shfl_down_sync(~0ull, ab, off);
          }
          if (lane == 0) {
            reda[p][wid] = aa;
            redb[p][wid] = ab;
          }
        }
      }
      __syncthreads();
      if (t < pn) {
        float av = 0.f, bv = 0.f;
        for (int i = 0; i < 8; i++) {
          av += reda[t][i];
          bv += redb[t][i];
        }
        float sp = av + dtb_h;
        sp = sp > 20.f ? sp : log1pf(expf(sp));
        const float gv = alog_h * sp;
        const float bval = 1.f / (1.f + expf(-bv));
        const int row = r0 + t;
        g48b[(size_t)row * hv + h] = gv;
        beta48b[(size_t)row * hv + h] = bval;
        if (grow) {
          float* gr = grow + (size_t)row * grow_rs;
          gr[off_g + h] = gv;
          gr[off_g + hv + h] = bval;
        }
      }
      __syncthreads();
    }
    return;
  }
  for (int r0 = 0; r0 < R; r0 += 8) {
    const int pn = min(8, R - r0);
    float acc_a[8], acc_b[8];
#pragma unroll
    for (int p = 0; p < 8; p++) { acc_a[p] = 0.f; acc_b[p] = 0.f; }
    for (uint64_t c = (uint64_t)t * 8; c < (uint64_t)cols; c += 256 * 8) {
      const uint4 pka = *(const uint4*)(rwa + c);
      const uint4 pkb = *(const uint4*)(rwb + c);
      const float wva[8] = {
          __uint_as_float(pka.x << 16), __uint_as_float(pka.x & 0xFFFF0000u),
          __uint_as_float(pka.y << 16), __uint_as_float(pka.y & 0xFFFF0000u),
          __uint_as_float(pka.z << 16), __uint_as_float(pka.z & 0xFFFF0000u),
          __uint_as_float(pka.w << 16), __uint_as_float(pka.w & 0xFFFF0000u)};
      const float wvb[8] = {
          __uint_as_float(pkb.x << 16), __uint_as_float(pkb.x & 0xFFFF0000u),
          __uint_as_float(pkb.y << 16), __uint_as_float(pkb.y & 0xFFFF0000u),
          __uint_as_float(pkb.z << 16), __uint_as_float(pkb.z & 0xFFFF0000u),
          __uint_as_float(pkb.w << 16), __uint_as_float(pkb.w & 0xFFFF0000u)};
#pragma unroll
      for (int p = 0; p < 8; p++) {
        if (p < pn) {
          const float* xp = xb + (uint64_t)(r0 + p) * cols + c;
          const float4 xa = *(const float4*)xp, xbb = *(const float4*)(xp + 4);
          const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xbb.x, xbb.y, xbb.z, xbb.w};
#pragma unroll
          for (int j = 0; j < 8; j++) {
            acc_a[p] += wva[j] * xv[j];
            acc_b[p] += wvb[j] * xv[j];
          }
        }
      }
    }
#pragma unroll
    for (int p = 0; p < 8; p++) {
      if (p < pn) {
        float aa = acc_a[p], ab = acc_b[p];
        for (int off = 16; off > 0; off >>= 1) {
          aa += __shfl_down_sync(~0ull, aa, off);
          ab += __shfl_down_sync(~0ull, ab, off);
        }
        if (lane == 0) {
          reda[p][wid] = aa;
          redb[p][wid] = ab;
        }
      }
    }
    __syncthreads();
    if (t < pn) {
      float av = 0.f, bv = 0.f;
      for (int i = 0; i < 8; i++) {
        av += reda[t][i];
        bv += redb[t][i];
      }
      float sp = av + dtb_h;
      sp = sp > 20.f ? sp : log1pf(expf(sp));
      const float gv = alog_h * sp;
      const float bval = 1.f / (1.f + expf(-bv));
      const int row = r0 + t;
      g48b[(size_t)row * hv + h] = gv;
      beta48b[(size_t)row * hv + h] = bval;
      if (grow) {
        float* gr = grow + (size_t)row * grow_rs;
        gr[off_g + h] = gv;
        gr[off_g + hv + h] = bval;
      }
    }
    __syncthreads();
  }
}

// Generalized Q4C-P in_proj_a/b batched GDN verify front fusion (P = 1..8):
// blocks 0..nb_conv-1 run wave32 float4 conv+silu+l2norm+snap+update+rowsave
// (same conv body as k_gdnf_bf16_verify_pre_b); blocks nb_conv..nb_conv+hv-1
// run Q4C-P in_proj_a & in_proj_b GEMV over P rows + gates + grow (g, beta).
template <int P>
__global__ __launch_bounds__(256) void k_gdnf_q4cp_verify_pre_b(
    int nqkv, int hv, const float* __restrict__ qkvb, const float* __restrict__ cw,
    float* __restrict__ convst, float* __restrict__ convb, float* __restrict__ csnap,
    size_t csnap_rs, float* __restrict__ grow, size_t grow_rs, float qscale,
    const uint8_t* __restrict__ ac, const uint8_t* __restrict__ as_,
    const float* __restrict__ acb, uint64_t a_ss, const uint8_t* __restrict__ bc,
    const uint8_t* __restrict__ bs, const float* __restrict__ bcb, uint64_t b_ss,
    const float* __restrict__ xb, int cols, float* __restrict__ g48b,
    float* __restrict__ beta48b, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias) {
  const int bid = blockIdx.x, t = threadIdx.x;
  const int nb_conv = (nqkv + 1023) / 1024;
  if (bid < nb_conv) {
    const int lane = t & 31;
    const int slice = bid * 8 + (t >> 5);
    if (slice * 128 >= nqkv) return;
    const int ch = slice * 128 + lane * 4;
    float4 st0 = *reinterpret_cast<const float4*>(convst + ch);
    float4 st1 = *reinterpret_cast<const float4*>(convst + nqkv + ch);
    float4 st2 = *reinterpret_cast<const float4*>(convst + 2 * nqkv + ch);
    const float c0x = cw[(ch + 0) * 4 + 0], c1x = cw[(ch + 0) * 4 + 1], c2x = cw[(ch + 0) * 4 + 2], c3x = cw[(ch + 0) * 4 + 3];
    const float c0y = cw[(ch + 1) * 4 + 0], c1y = cw[(ch + 1) * 4 + 1], c2y = cw[(ch + 1) * 4 + 2], c3y = cw[(ch + 1) * 4 + 3];
    const float c0z = cw[(ch + 2) * 4 + 0], c1z = cw[(ch + 2) * 4 + 1], c2z = cw[(ch + 2) * 4 + 2], c3z = cw[(ch + 2) * 4 + 3];
    const float c0w = cw[(ch + 3) * 4 + 0], c1w = cw[(ch + 3) * 4 + 1], c2w = cw[(ch + 3) * 4 + 2], c3w = cw[(ch + 3) * 4 + 3];
    for (int p = 0; p < P; p++) {
      const float4 xv = *reinterpret_cast<const float4*>(qkvb + (size_t)p * nqkv + ch);
      float4 a;
      a.x = c3x * xv.x;
      a.y = c3y * xv.y;
      a.z = c3z * xv.z;
      a.w = c3w * xv.w;
      asm volatile("" : "+v"(a.x), "+v"(a.y), "+v"(a.z), "+v"(a.w));
      a.x = fmaf(c2x, st2.x, fmaf(c1x, st1.x, fmaf(c0x, st0.x, a.x)));
      a.y = fmaf(c2y, st2.y, fmaf(c1y, st1.y, fmaf(c0y, st0.y, a.y)));
      a.z = fmaf(c2z, st2.z, fmaf(c1z, st1.z, fmaf(c0z, st0.z, a.z)));
      a.w = fmaf(c2w, st2.w, fmaf(c1w, st1.w, fmaf(c0w, st0.w, a.w)));
      float4 o;
      o.x = a.x / (1.f + expf(-a.x));
      o.y = a.y / (1.f + expf(-a.y));
      o.z = a.z / (1.f + expf(-a.z));
      o.w = a.w / (1.f + expf(-a.w));
      if (slice < 32) {
#pragma clang fp contract(off)
        float s0 = o.x * o.x, s1 = o.y * o.y;
        float s2 = o.z * o.z, s3 = o.w * o.w;
#pragma unroll
        for (int d = 16; d >= 1; d >>= 1) {
          s0 = s0 + __shfl_down(s0, d, 32);
          s1 = s1 + __shfl_down(s1, d, 32);
          s2 = s2 + __shfl_down(s2, d, 32);
          s3 = s3 + __shfl_down(s3, d, 32);
        }
        float tot = (s0 + s2) + (s1 + s3);
        tot = __shfl(tot, 0, 32);
        const float inv = rsqrtf(tot + 1e-6f);
        if (slice < 16) {
          o.x = o.x * inv * qscale;
          o.y = o.y * inv * qscale;
          o.z = o.z * inv * qscale;
          o.w = o.w * inv * qscale;
        } else {
          o.x = o.x * inv;
          o.y = o.y * inv;
          o.z = o.z * inv;
          o.w = o.w * inv;
        }
      }
      *reinterpret_cast<float4*>(convb + (size_t)p * nqkv + ch) = o;
      if (grow && slice >= 16)
        *reinterpret_cast<float4*>(grow + (size_t)p * grow_rs + (ch - 2048)) = o;
      st0 = st1;
      st1 = st2;
      st2 = xv;
      if (csnap) {
        float* cs = csnap + (size_t)p * csnap_rs;
        *reinterpret_cast<float4*>(cs + ch) = st0;
        *reinterpret_cast<float4*>(cs + nqkv + ch) = st1;
        *reinterpret_cast<float4*>(cs + 2 * nqkv + ch) = st2;
      }
    }
    *reinterpret_cast<float4*>(convst + ch) = st0;
    *reinterpret_cast<float4*>(convst + nqkv + ch) = st1;
    *reinterpret_cast<float4*>(convst + 2 * nqkv + ch) = st2;
    return;
  }
  const int h = bid - nb_conv;
  if (h >= hv) return;
  __shared__ float cba[16], cbb[16];
  if (t < 16) {
    cba[t] = acb[t];
    cbb[t] = bcb[t];
  }
  __syncthreads();
  const int groups = cols >> 5;
  const int sub = t & 3;
  const uint8_t* rca = ac + (size_t)h * (size_t)(cols >> 1);
  const uint8_t* rsa = as_ + (size_t)h * a_ss;
  const uint8_t* rcb = bc + (size_t)h * (size_t)(cols >> 1);
  const uint8_t* rsb = bs + (size_t)h * b_ss;
  float acc_a[P], acc_b[P];
#pragma unroll
  for (int p = 0; p < P; p++) {
    acc_a[p] = 0.f;
    acc_b[p] = 0.f;
  }
  for (int g = t >> 2; g < groups; g += 64) {
    uint32_t va = *(const uint32_t*)(rca + (size_t)g * 16 + sub * 4);
    uint32_t vb = *(const uint32_t*)(rcb + (size_t)g * 16 + sub * 4);
    const float sa = __half2float(*(const __half*)(rsa + (size_t)g * 2));
    const float sb = __half2float(*(const __half*)(rsb + (size_t)g * 2));
    float wva[8], wvb[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
      wva[j] = cba[va & 0xfu];
      wvb[j] = cbb[vb & 0xfu];
      va >>= 4;
      vb >>= 4;
    }
#pragma unroll
    for (int p = 0; p < P; p++) {
      const float* xg = xb + (size_t)p * cols + (size_t)g * 32 + sub * 8;
      const float4 x0 = *(const float4*)xg;
      const float4 x1 = *(const float4*)(xg + 4);
      const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      float la = 0.f, lb = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        la = fmaf(wva[j], xv[j], la);
        lb = fmaf(wvb[j], xv[j], lb);
      }
      acc_a[p] = fmaf(la, sa, acc_a[p]);
      acc_b[p] = fmaf(lb, sb, acc_b[p]);
    }
  }
  __shared__ float reda[P][8], redb[P][8];
  const int lane = t & 31, wid = t >> 5;
#pragma unroll
  for (int p = 0; p < P; p++) {
    for (int off = 16; off > 0; off >>= 1) {
      acc_a[p] += __shfl_down_sync(~0ull, acc_a[p], off);
      acc_b[p] += __shfl_down_sync(~0ull, acc_b[p], off);
    }
    if (lane == 0) {
      reda[p][wid] = acc_a[p];
      redb[p][wid] = acc_b[p];
    }
  }
  __syncthreads();
  if (t < P) {
    float av = 0.f, bv = 0.f;
    for (int i = 0; i < 8; i++) {
      av += reda[t][i];
      bv += redb[t][i];
    }
    float sp = av + dt_bias[h];
    sp = sp > 20.f ? sp : log1pf(expf(sp));
    const float gv = -expf(A_log[h]) * sp;
    const float bval = 1.f / (1.f + expf(-bv));
    g48b[(size_t)t * hv + h] = gv;
    beta48b[(size_t)t * hv + h] = bval;
    if (grow) {
      const int off_g = nqkv - 2048;
      float* gr = grow + (size_t)t * grow_rs;
      gr[off_g + h] = gv;
      gr[off_g + hv + h] = bval;
    }
  }
}

QWENOX_TU_API void launch_k_gdnf_bf16_pre(int nqkv, int hv, float* qkv, const float* cw,
                                          float* convst, float qscale, const uint16_t* aw,
                                          const uint16_t* bw, const float* x, int cols,
                                          float* ga, float* gb, const float* A_log,
                                          const float* dt_bias, hipStream_t st_) {
  const unsigned gx = (unsigned)(16 + (nqkv - 4096) / 256 + hv);
  k_gdnf_bf16_pre<<<gx, 256, 0, st_>>>(nqkv, hv, qkv, cw, convst, qscale, aw, bw, x, cols, ga, gb,
                                       A_log, dt_bias);
}
QWENOX_TU_API void launch_k_gdnf_q4cp_pre(int nqkv, int hv, float* qkv, const float* cw,
                                          float* convst, float qscale,
                                          const uint8_t* ac, const uint8_t* as_, const float* acb,
                                          uint64_t a_ss, const uint8_t* bc, const uint8_t* bs,
                                          const float* bcb, uint64_t b_ss, const float* x, int cols,
                                          float* ga, float* gb, const float* A_log,
                                          const float* dt_bias, hipStream_t st_) {
  const unsigned gx = (unsigned)(16 + (nqkv - 4096) / 256 + hv);
  k_gdnf_q4cp_pre<<<gx, 256, 0, st_>>>(nqkv, hv, qkv, cw, convst, qscale, ac, as_, acb, a_ss, bc,
                                       bs, bcb, b_ss, x, cols, ga, gb, A_log, dt_bias);
}

QWENOX_TU_API void launch_k_gdnf_bf16_verify_pre_b(
    int P, int nqkv, int hv, const float* qkvb, const float* cw, float* convst, float* convb,
    float* csnap, size_t csnap_rs, float* grow, size_t grow_rs, float qscale, const uint16_t* aw,
    const uint16_t* bw, const float* xb, int cols, float* g48b, float* beta48b,
    const float* A_log, const float* dt_bias, hipStream_t st_) {
  const unsigned gx = (unsigned)((nqkv + 1023) / 1024 + hv);
#define QWENOX_GDNF_BF16(PP)                                                                   \
  case PP:                                                                                     \
    k_gdnf_bf16_verify_pre_b<PP><<<gx, 256, 0, st_>>>(                                         \
        nqkv, hv, qkvb, cw, convst, convb, csnap, csnap_rs, grow, grow_rs, qscale, aw, bw, xb, \
        cols, g48b, beta48b, A_log, dt_bias);                                                  \
    break;
  switch (P) {
    QWENOX_GDNF_BF16(1)
    QWENOX_GDNF_BF16(2)
    QWENOX_GDNF_BF16(3)
    QWENOX_GDNF_BF16(4)
    QWENOX_GDNF_BF16(5)
    QWENOX_GDNF_BF16(6)
    QWENOX_GDNF_BF16(7)
    QWENOX_GDNF_BF16(8)
    default:
      break;
  }
#undef QWENOX_GDNF_BF16
}
QWENOX_TU_API void launch_k_gdnf_q4cp_verify_pre_b(
    int P, int nqkv, int hv, const float* qkvb, const float* cw, float* convst, float* convb,
    float* csnap, size_t csnap_rs, float* grow, size_t grow_rs, float qscale,
    const uint8_t* ac, const uint8_t* as_, const float* acb, uint64_t a_ss,
    const uint8_t* bc, const uint8_t* bs, const float* bcb, uint64_t b_ss,
    const float* xb, int cols, float* g48b, float* beta48b,
    const float* A_log, const float* dt_bias, hipStream_t st_) {
  const unsigned gx = (unsigned)((nqkv + 1023) / 1024 + hv);
#define QWENOX_GDNF_Q4CP(PP)                                                                   \
  case PP:                                                                                     \
    k_gdnf_q4cp_verify_pre_b<PP><<<gx, 256, 0, st_>>>(                                         \
        nqkv, hv, qkvb, cw, convst, convb, csnap, csnap_rs, grow, grow_rs, qscale, ac, as_,    \
        acb, a_ss, bc, bs, bcb, b_ss, xb, cols, g48b, beta48b, A_log, dt_bias);                \
    break;
  switch (P) {
    QWENOX_GDNF_Q4CP(1)
    QWENOX_GDNF_Q4CP(2)
    QWENOX_GDNF_Q4CP(3)
    QWENOX_GDNF_Q4CP(4)
    QWENOX_GDNF_Q4CP(5)
    QWENOX_GDNF_Q4CP(6)
    QWENOX_GDNF_Q4CP(7)
    QWENOX_GDNF_Q4CP(8)
    default:
      break;
  }
#undef QWENOX_GDNF_Q4CP
}
QWENOX_TU_API void launch_k_gdnf_vseg_pre(int gx, int gy, int gz, int nb, int lds, const float* qkvb, const float* cw, float* convb, GdnVSegs sg, size_t csnap_rs, float* grow, size_t grow_rs, float qscale, const uint8_t* ac, const uint8_t* as_, const float* acb, uint64_t a_ss, const uint8_t* bc, const uint8_t* bs, const float* bcb, uint64_t b_ss, const float* xb, int cols, float* g48b, float* beta48b, const float* A_log, const float* dt_bias, int R,
                               hipStream_t st_) {
  k_gdnf_vseg_pre<<<dim3(gx, gy, gz), nb, lds, st_>>>(qkvb, cw, convb, sg, csnap_rs, grow, grow_rs, qscale, ac, as_, acb, a_ss, bc, bs, bcb, b_ss, xb, cols, g48b, beta48b, A_log, dt_bias, R);
}
QWENOX_TU_API void launch_k_gdnf_bf16_vseg_pre(int nqkv, int hv, const float* qkvb, const float* cw, float* convb, GdnVSegs sg, size_t csnap_rs, float* grow, size_t grow_rs, float qscale, const uint16_t* aw, const uint16_t* bw, const float* xb, int cols, float* g48b, float* beta48b, const float* A_log, const float* dt_bias, int R,
                               hipStream_t st_) {
  const unsigned gx = (unsigned)(sg.n * ((nqkv + 1023) / 1024) + hv);
  k_gdnf_bf16_vseg_pre<<<gx, 256, 0, st_>>>(nqkv, hv, qkvb, cw, convb, sg, csnap_rs, grow, grow_rs, qscale, aw, bw, xb, cols, g48b, beta48b, A_log, dt_bias, R);
}
QWENOX_TU_API void launch_k_l2norm_qk_b(int gx, int gy, int gz, int nb, int lds, float* qkv, int dk, float qscale, int qkvstride, int hk,
                               hipStream_t st_) {
  k_l2norm_qk_b<<<dim3(gx, gy, gz), nb, lds, st_>>>(qkv, dk, qscale, qkvstride, hk);
}
QWENOX_TU_API void launch_k_set_i32(int gx, int gy, int gz, int nb, int lds, I32Set s,
                               hipStream_t st_) {
  k_set_i32<<<dim3(gx, gy, gz), nb, lds, st_>>>(s);
}
