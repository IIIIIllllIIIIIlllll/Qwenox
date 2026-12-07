// gguf_ht4_patch.hip — Qwenox native Trellis-4 (ht4r, dtype=26) GPU converter.
//
// Clean-room implementation based on QTIP (Quantization with Trellises and
// Incoherence Processing, Apache 2.0):
//   - 128x128 Sylvester Hadamard rotation (H128) with 2D per-expert sidecars
//     (.suh / .svh; shared experts.su for gate_up_proj input).
//   - Qwenox native 14-bit trellis window (L=14, 1024-state exact circular
//     Viterbi on GPU) with original 16-bit prime hash multipliers:
//       M0 = 0x6ef9, M1 = 0x690d  (packed 0x690d6ef9)
//       c  = 1.732421875 / 256 (fp16 0x1eee), d = -10.3828125 (fp16 0xc931)
//   - Pure 4.00 bpw tile payload (8,192 B per 128x128 tile, 64 rings of 256).
//
// Build (Linux / gfx1151):
//   hipcc -O3 -fopenmp -std=c++17 --offload-arch=gfx1151 \
//     -Isrc/engine -Isrc tools/gguf/gguf_ht4_patch.hip -o build/gguf_ht4_patch
//
// Usage:
//   build/gguf_ht4_patch --gguf models/<shard1>.gguf --out patch-ht4r.hgn \
//     [--seed 20261207] [--layers N] [--verify]

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.h"
#include "hgn.h"

namespace {

#define HIP_CK(x)                                                               \
  do {                                                                          \
    hipError_t _e = (x);                                                        \
    if (_e != hipSuccess) {                                                     \
      fprintf(stderr, "HIP error %s (%d) at %s:%d\n", hipGetErrorString(_e),    \
              (int)_e, __FILE__, __LINE__);                                     \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

// Qwenox native ht4r (dtype=26) constants
constexpr uint32_t kDtypeHt4r = 26;
constexpr uint32_t kM0 = 0x6ef9u;
constexpr uint32_t kM1 = 0x690du;
constexpr uint32_t kMask14 = 0x3fffu;
constexpr float kAffineC = 1.732421875f / 256.0f;
constexpr float kAffineD = -10.3828125f;

static inline uint16_t f32_to_f16_bits(float v) {
  __half h = __float2half(v);
  uint16_t bits;
  memcpy(&bits, &h, 2);
  return bits;
}

static inline float f16_bits_to_f32(uint16_t bits) {
  __half h;
  memcpy(&h, &bits, 2);
  return __half2float(h);
}

static inline float ht4r_val_host(uint32_t w14) {
  uint32_t w = w14 & kMask14;
  uint32_t p0 = (w * kM0) & 0xffffu;
  uint32_t p1 = (w * kM1) & 0xffffu;
  uint32_t s = (p0 & 0xffu) + (p0 >> 8) + (p1 & 0xffu) + (p1 >> 8);
  __half h = __float2half(fmaf((float)(1024u + s), kAffineC, kAffineD));
  return __half2float(h);
}

static inline void fwht128(float* a, int stride) {
  for (int h = 1; h < 128; h <<= 1) {
    int step = h << 1;
    for (int i = 0; i < 128; i += step) {
      float* p = a + i * stride;
      float* q = p + h * stride;
      for (int j = 0; j < h; j++) {
        float x = *p, y = *q;
        *p = x + y;
        *q = x - y;
        p += stride;
        q += stride;
      }
    }
  }
}

// 1024-state (L=14) exact circular-closure Viterbi encoder kernel.
// Pass 1: 16 warmup steps (240..255) -> select best boundary state star.
// Pass 2: pin dp[0][star] = 0, run steps 0..255, backtrack from star.
// Guarantees exact circular wrap-around with zero seam error.
__global__ __launch_bounds__(256) void k_viterbi_ht4r_1024(
    const float* __restrict__ rings, const __half* __restrict__ lut16k,
    uint8_t* __restrict__ bp_pool, uint32_t* __restrict__ out_words,
    int n_rings) {
  __shared__ __half s_lut[16384];
  __shared__ float s_dp[2][1024];
  __shared__ uint8_t s_nibs[256];
  __shared__ int s_star;

  const int tid = threadIdx.x;
  for (int i = tid; i < 16384; i += 256) s_lut[i] = lut16k[i];
  __syncthreads();

  uint8_t* bp = bp_pool + (size_t)blockIdx.x * (256u * 512u);

  for (int ring = blockIdx.x; ring < n_rings; ring += gridDim.x) {
    const float* x = rings + (size_t)ring * 256;

    // Pass 1: 16 warmup steps (240..255)
    for (int k = 0; k < 4; k++) s_dp[0][k * 256 + tid] = 0.0f;
    __syncthreads();
    int in_b = 0;
    for (int step = 240; step < 256; step++) {
      const float xt = x[step];
      const int out_b = in_b ^ 1;
      for (int k = 0; k < 4; k++) {
        const int ns = k * 256 + tid;
        const int lo = ns >> 4;
        float best = 1e30f;
#pragma unroll
        for (int hi = 0; hi < 16; hi++) {
          float e = xt - __half2float(s_lut[(hi << 10) | ns]);
          best = fminf(best, fmaf(e, e, s_dp[in_b][(hi << 6) | lo]));
        }
        s_dp[out_b][ns] = best;
      }
      __syncthreads();
      in_b = out_b;
    }

    float my_best = 1e30f;
    int my_idx = 0;
    for (int k = 0; k < 4; k++) {
      const int idx = k * 256 + tid;
      const float v = s_dp[in_b][idx];
      if (v < my_best) {
        my_best = v;
        my_idx = idx;
      }
    }
    s_dp[in_b ^ 1][tid] = my_best;
    s_dp[in_b ^ 1][256 + tid] = __int_as_float(my_idx);
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (tid < off && s_dp[in_b ^ 1][tid + off] < s_dp[in_b ^ 1][tid]) {
        s_dp[in_b ^ 1][tid] = s_dp[in_b ^ 1][tid + off];
        s_dp[in_b ^ 1][256 + tid] = s_dp[in_b ^ 1][256 + tid + off];
      }
      __syncthreads();
    }
    if (tid == 0) s_star = __float_as_int(s_dp[in_b ^ 1][256]);
    __syncthreads();
    const int star = s_star;

    // Pass 2: exact circular closure from star -> star
    for (int k = 0; k < 4; k++) {
      const int idx = k * 256 + tid;
      s_dp[0][idx] = (idx == star) ? 0.0f : 1e20f;
    }
    __syncthreads();
    in_b = 0;
    for (int step = 0; step < 256; step++) {
      const float xt = x[step];
      const int out_b = in_b ^ 1;
      uint8_t* bp_step = bp + (size_t)step * 512u;
      for (int k = 0; k < 4; k += 2) {
        const int ns0 = k * 256 + tid, ns1 = (k + 1) * 256 + tid;
        const int lo0 = ns0 >> 4, lo1 = ns1 >> 4;
        float best0 = 1e30f, best1 = 1e30f;
        int bhi0 = 0, bhi1 = 0;
#pragma unroll
        for (int hi = 0; hi < 16; hi++) {
          float e0 = xt - __half2float(s_lut[(hi << 10) | ns0]);
          float t0 = fmaf(e0, e0, s_dp[in_b][(hi << 6) | lo0]);
          if (t0 < best0) {
            best0 = t0;
            bhi0 = hi;
          }
          float e1 = xt - __half2float(s_lut[(hi << 10) | ns1]);
          float t1 = fmaf(e1, e1, s_dp[in_b][(hi << 6) | lo1]);
          if (t1 < best1) {
            best1 = t1;
            bhi1 = hi;
          }
        }
        s_dp[out_b][ns0] = best0;
        s_dp[out_b][ns1] = best1;
        bp_step[(k >> 1) * 256 + tid] = (uint8_t)(bhi0 | (bhi1 << 4));
      }
      __syncthreads();
      in_b = out_b;
    }

    if (tid == 0) {
      int st = star;
      for (int step = 255; step >= 0; step--) {
        s_nibs[step] = (uint8_t)(st & 15);
        const int k = st >> 8;
        const int t = st & 255;
        const uint8_t packed = bp[(size_t)step * 512u + (k >> 1) * 256 + t];
        const int hi = (k & 1) ? (packed >> 4) : (packed & 15);
        st = (hi << 6) | (st >> 4);
      }
    }
    __syncthreads();

    if (tid < 32) {
      uint32_t word = 0;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        word |= ((uint32_t)s_nibs[tid * 8 + e] << (28 - 4 * e));
      }
      out_words[(size_t)ring * 32 + tid] = word;
    }
    __syncthreads();
  }
}

struct RecSpec {
  std::string name;
  uint32_t dtype;
  uint32_t ndims;
  uint64_t dims[4];
  uint64_t data_offset;
  uint64_t data_size;
};

static uint64_t align64(uint64_t x) { return (x + 63ull) & ~63ull; }

struct GpuEncoder {
  __half* d_lut = nullptr;
  uint8_t* d_bp = nullptr;
  float* d_rings = nullptr;
  uint32_t* d_out = nullptr;
  size_t cap_rings = 0;
  int grid = 320;
  std::vector<float> h_lut;

  GpuEncoder() {
    h_lut.resize(16384);
    std::vector<__half> h_lut16(16384);
    for (uint32_t w = 0; w < 16384; w++) {
      h_lut[w] = ht4r_val_host(w);
      h_lut16[w] = __float2half(h_lut[w]);
    }
    HIP_CK(hipMalloc(&d_lut, 16384 * sizeof(__half)));
    HIP_CK(hipMemcpy(d_lut, h_lut16.data(), 16384 * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CK(hipMalloc(&d_bp, (size_t)grid * 256u * 512u));
  }

  ~GpuEncoder() {
    if (d_lut) (void)hipFree(d_lut);
    if (d_bp) (void)hipFree(d_bp);
    if (d_rings) (void)hipFree(d_rings);
    if (d_out) (void)hipFree(d_out);
  }

  void ensure_cap(size_t n_rings) {
    if (n_rings <= cap_rings) return;
    if (d_rings) (void)hipFree(d_rings);
    if (d_out) (void)hipFree(d_out);
    HIP_CK(hipMalloc(&d_rings, n_rings * 256 * sizeof(float)));
    HIP_CK(hipMalloc(&d_out, n_rings * 32 * sizeof(uint32_t)));
    cap_rings = n_rings;
  }

  void encode(const std::vector<float>& rings, std::vector<uint32_t>& out_words) {
    size_t n_rings = rings.size() / 256;
    ensure_cap(n_rings);
    out_words.resize(n_rings * 32);
    HIP_CK(hipMemcpy(d_rings, rings.data(), rings.size() * sizeof(float), hipMemcpyHostToDevice));
    k_viterbi_ht4r_1024<<<grid, 256>>>(d_rings, d_lut, d_bp, d_out, (int)n_rings);
    HIP_CK(hipGetLastError());
    HIP_CK(hipMemcpy(out_words.data(), d_out, out_words.size() * sizeof(uint32_t),
                     hipMemcpyDeviceToHost));
  }
};

// Build full KxK rotated-domain Block-16 LDLQ feedback matrix M[K][K] in-place
// from full KxK input Hessian H_in[K][K] and pure +-1 su[K].
// H_rot = Q^T H_in Q where Q = diag(su) * block_diag(H128 / sqrt(128)).
// Cholesky H_rot/mean_diag + damp*I = L * L^T; for each 16-col block g,
// M[i, g*16..g*16+15] = L[i, g*16..g*16+15] * inv(L[g, g]) for i >= (g+1)*16.
static void build_full_k_block16_ldlq(const float* H_in, int K, const float* su, double damp,
                                      std::vector<float>& M_out) {
  const int ntx = K / 128;
  const int ng = K / 16;
  const float inv_s128 = 1.0f / sqrtf(128.0f);
  M_out.resize((size_t)K * (size_t)K);

  // 1. Copy H_in with su sign flips and apply block-128 FWHT on rows
  #pragma omp parallel for schedule(static)
  for (int r = 0; r < K; r++) {
    const float sr = su[r];
    const float* src = H_in + (size_t)r * K;
    float* dst = M_out.data() + (size_t)r * K;
    for (int c = 0; c < K; c++) dst[c] = src[c] * sr * su[c];
    for (int tx = 0; tx < ntx; tx++) {
      fwht128(dst + tx * 128, 1);
      for (int i = 0; i < 128; i++) dst[tx * 128 + i] *= inv_s128;
    }
  }
  // 2. Apply block-128 FWHT on columns
  #pragma omp parallel for schedule(static)
  for (int c = 0; c < K; c++) {
    float* col = M_out.data() + c;
    for (int tx = 0; tx < ntx; tx++) {
      fwht128(col + (size_t)tx * 128 * K, K);
      for (int i = 0; i < 128; i++) col[(size_t)(tx * 128 + i) * K] *= inv_s128;
    }
  }
  // 3. Symmetrize, normalize by mean diagonal, and add relative damping
  double diag_sum = 0.0;
  for (int i = 0; i < K; i++) diag_sum += (double)M_out[(size_t)i * K + i];
  const double mean_diag = (diag_sum > 0.0) ? (diag_sum / (double)K) : 1.0;
  const float inv_md = (float)(1.0 / mean_diag);
  #pragma omp parallel for schedule(static)
  for (int i = 0; i < K; i++) {
    for (int j = 0; j <= i; j++) {
      float v = 0.5f * (M_out[(size_t)i * K + j] + M_out[(size_t)j * K + i]) * inv_md;
      if (i == j) v += (float)damp;
      M_out[(size_t)i * K + j] = v;
    }
  }
  // 4. Lower-triangular Cholesky H_rot = L * L^T (right-looking blocked-style, OpenMP on trailing cols)
  // Using column-by-column left/right-looking Cholesky in float (fast & accurate with damp>=1e-3)
  for (int j = 0; j < K; j++) {
    float diag = M_out[(size_t)j * K + j];
    float ljj = sqrtf(diag > 1e-8f ? diag : 1e-8f);
    M_out[(size_t)j * K + j] = ljj;
    const float inv_ljj = 1.0f / ljj;
    for (int i = j + 1; i < K; i++) M_out[(size_t)i * K + j] *= inv_ljj;
    #pragma omp parallel for schedule(static) if (K - j > 128)
    for (int i = j + 1; i < K; i++) {
      const float lij = M_out[(size_t)i * K + j];
      float* row_i = M_out.data() + (size_t)i * K;
      for (int k = j + 1; k <= i; k++) row_i[k] -= lij * M_out[(size_t)k * K + j];
    }
  }
  // 5. Convert lower-block triangle of L into M[i, g] = L[i, g] * inv(L[g, g]) in-place
  float max_abs_m = 0.0f;
  for (int g = 0; g < ng - 1; g++) {
    double Linv[16][16];
    memset(Linv, 0, sizeof(Linv));
    for (int c = 0; c < 16; c++) {
      Linv[c][c] = 1.0 / (double)M_out[(size_t)(g * 16 + c) * K + (g * 16 + c)];
      for (int m = c + 1; m < 16; m++) {
        double s = 0.0;
        for (int p = c; p < m; p++)
          s += (double)M_out[(size_t)(g * 16 + m) * K + (g * 16 + p)] * Linv[p][c];
        Linv[m][c] = -s / (double)M_out[(size_t)(g * 16 + m) * K + (g * 16 + m)];
      }
    }
    #pragma omp parallel for schedule(static) reduction(max : max_abs_m)
    for (int i = (g + 1) * 16; i < K; i++) {
      float* row = M_out.data() + (size_t)i * K + g * 16;
      float tmp[16];
      for (int c = 0; c < 16; c++) {
        double s = 0.0;
        for (int m = c; m < 16; m++) s += (double)row[m] * Linv[m][c];
        tmp[c] = (float)s;
        float av = fabsf(tmp[c]);
        if (av > max_abs_m) max_abs_m = av;
      }
      memcpy(row, tmp, 16 * sizeof(float));
    }
  }
  // Guard against ill-conditioned Hessians (e.g. rank-deficient lm_head): if M
  // has exploding feedback coefficients, clear M_out to fall back cleanly.
  if (!std::isfinite(max_abs_m) || max_abs_m > 4.0f) {
    fprintf(stderr, "[ht4r] WARN: ill-conditioned Hessian (max|M|=%.2f, damp=%.4f), skipping LDLQ\n",
            max_abs_m, damp);
    M_out.clear();
  }
}

// Rotate W[O, K] and quantize with full-K Block-16 LDLQ (G = K/16 - 1 down to 0).
static void encode_matrix_full_ldlq(const float* W, int O, int K, const float* su, const float* sv,
                                    const std::vector<float>& M, GpuEncoder& enc,
                                    std::vector<uint32_t>& out_words) {
  const int nty = O / 128, ntx = K / 128;
  const int ng = K / 16;
  out_words.resize((size_t)nty * (size_t)ntx * 64 * 32);

  // Rotate W into R_orig[O, K] (row-major)
  std::vector<float> R_orig((size_t)O * (size_t)K);
  #pragma omp parallel for schedule(static)
  for (int ty = 0; ty < nty; ty++) {
    float tile[16384];
    for (int tx = 0; tx < ntx; tx++) {
      for (int r = 0; r < 128; r++) {
        const int Rrow = ty * 128 + r;
        const float isv = 1.0f / sv[Rrow];
        const float* wrow = W + (size_t)Rrow * K + tx * 128;
        float* trow = tile + r * 128;
        for (int c = 0; c < 128; c++) trow[c] = wrow[c] * isv * su[tx * 128 + c];
      }
      for (int c = 0; c < 128; c++) fwht128(tile + c, 128);
      for (int r = 0; r < 128; r++) {
        fwht128(tile + r * 128, 1);
        float* dst = R_orig.data() + (size_t)(ty * 128 + r) * K + tx * 128;
        for (int c = 0; c < 128; c++) dst[c] = tile[r * 128 + c] * (1.0f / 128.0f);
      }
    }
  }

  std::vector<float> R_cur = R_orig;
  std::vector<float> h_rings_G((size_t)nty * 8 * 256);
  std::vector<uint32_t> out_G;
  std::vector<float> E_G((size_t)O * 16);
  const float* lut = enc.h_lut.data();

  for (int G = ng - 1; G >= 0; G--) {
    const int tx = G >> 3, g = G & 7;
    const int c_base = G * 16;

    // 1. Pack granule G across all nty row-tiles into GPU ring buffer
    #pragma omp parallel for schedule(static)
    for (int ty = 0; ty < nty; ty++) {
      for (int q = 0; q < 8; q++) {
        float* dst = h_rings_G.data() + (size_t)(ty * 8 + q) * 256;
        for (int lane = 0; lane < 32; lane++) {
          const int r = ty * 128 + q * 16 + (lane & 15);
          const int c0 = c_base + (lane >> 4) * 8;
          const float* src = R_cur.data() + (size_t)r * K + c0;
          for (int ee = 0; ee < 8; ee++) dst[lane * 8 + ee] = src[ee];
        }
      }
    }

    // 2. GPU Viterbi encode granule G
    enc.encode(h_rings_G, out_G);

    // 3. Store codewords and compute error E_G = Q_G - R_orig_G
    #pragma omp parallel for schedule(static)
    for (int ty = 0; ty < nty; ty++) {
      const int tile_idx = ty * ntx + tx;
      for (int q = 0; q < 8; q++) {
        const uint32_t* wsrc = out_G.data() + (size_t)(ty * 8 + q) * 32;
        uint32_t* wdst = out_words.data() + (size_t)(tile_idx * 64 + g * 8 + q) * 32;
        memcpy(wdst, wsrc, 32 * sizeof(uint32_t));
        for (int lane = 0; lane < 32; lane++) {
          const uint64_t comb = ((uint64_t)wsrc[(lane - 1) & 31] << 32) | wsrc[lane];
          const int r = ty * 128 + q * 16 + (lane & 15);
          const int c0 = (lane >> 4) * 8;
          const float* rptr = R_orig.data() + (size_t)r * K + c_base + c0;
          float* eptr = E_G.data() + (size_t)r * 16 + c0;
          for (int ee = 0; ee < 8; ee++) {
            float qv = lut[(comb >> (28 - 4 * ee)) & kMask14];
            eptr[ee] = qv - rptr[ee];
          }
        }
      }
    }

    // 4. Propagate error E_G into all remaining columns c < c_base via M[c_base..c_base+15, 0..c_base-1]
    if (c_base > 0) {
      #pragma omp parallel for schedule(static)
      for (int r = 0; r < O; r++) {
        const float* er = E_G.data() + (size_t)r * 16;
        float* rc = R_cur.data() + (size_t)r * K;
        for (int k = 0; k < 16; k++) {
          const float ek = er[k];
          const float* mk = M.data() + (size_t)(c_base + k) * K;
          for (int c = 0; c < c_base; c++) rc[c] -= ek * mk[c];
        }
      }
    }
  }
}

// Build Block-16 LDLQ feedback matrices M[j][g][16][16] (j > g) from 128-col imatrix in_sum2.
// Rotated Hessian H_rot = H128 * diag(d) * H128 / 128 has exact entry H_rot[a,b] = fwht(d)[a^b]/128.
// Cholesky H_rot + damp*I = L * L^T (lower triangular); M[j][g] = L[j,g] * inv(L[g,g]).
static void build_block16_ldlq(const float* d128, double damp, float M_out[8][8][16][16]) {
  memset(M_out, 0, sizeof(float) * 8 * 8 * 16 * 16);
  double fw[128];
  double sum = 0.0;
  for (int i = 0; i < 128; i++) {
    double v = (d128[i] > 0.f) ? (double)d128[i] : 0.0;
    fw[i] = v;
    sum += v;
  }
  if (sum <= 0.0) return;
  const double inv_mean = 128.0 / sum;
  for (int i = 0; i < 128; i++) fw[i] *= inv_mean;
  // 128-point FWHT in double
  for (int h = 1; h < 128; h <<= 1) {
    for (int i = 0; i < 128; i += h << 1) {
      for (int j = i; j < i + h; j++) {
        double x = fw[j], y = fw[j + h];
        fw[j] = x + y;
        fw[j + h] = x - y;
      }
    }
  }
  double L[128][128];
  for (int i = 0; i < 128; i++) {
    for (int j = 0; j < 128; j++) L[i][j] = 0.0;
    for (int j = 0; j <= i; j++) {
      double s = fw[i ^ j] * (1.0 / 128.0) + (i == j ? damp : 0.0);
      for (int k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      L[i][j] = (i == j) ? sqrt(std::max(s, 1e-12)) : (s / L[j][j]);
    }
  }
  for (int g = 0; g < 7; g++) {
    // Invert 16x16 lower-triangular L[g, g]
    double Linv[16][16];
    memset(Linv, 0, sizeof(Linv));
    for (int c = 0; c < 16; c++) {
      Linv[c][c] = 1.0 / L[g * 16 + c][g * 16 + c];
      for (int m = c + 1; m < 16; m++) {
        double s = 0.0;
        for (int p = c; p < m; p++) s += L[g * 16 + m][g * 16 + p] * Linv[p][c];
        Linv[m][c] = -s / L[g * 16 + m][g * 16 + m];
      }
    }
    for (int j = g + 1; j < 8; j++) {
      for (int k = 0; k < 16; k++) {
        for (int c = 0; c < 16; c++) {
          double s = 0.0;
          for (int m = c; m < 16; m++) s += L[j * 16 + k][g * 16 + m] * Linv[m][c];
          M_out[j][g][k][c] = (float)s;
        }
      }
    }
  }
}

// Rotate W[O, K] into rotated tiles R[nty*ntx][128*128] and quantize with Block-16 LDLQ (g=7..0).
static void encode_matrix_ldlq(const float* W, int O, int K, const float* su, const float* sv,
                               const float* imp_K, double damp, GpuEncoder& enc,
                               std::vector<uint32_t>& out_words) {
  const int nty = O / 128, ntx = K / 128;
  const int ntiles = nty * ntx;
  out_words.resize((size_t)ntiles * 64 * 32);

  // Precompute Block-16 LDLQ matrices per tx
  std::vector<std::array<float, 8 * 8 * 16 * 16>> M_tx(ntx);
  #pragma omp parallel for schedule(static)
  for (int tx = 0; tx < ntx; tx++) {
    build_block16_ldlq(imp_K + tx * 128, damp,
                       reinterpret_cast<float (&)[8][8][16][16]>(M_tx[tx][0]));
  }

  // Rotate all tiles into R[ntiles][128*128]
  std::vector<float> R((size_t)ntiles * 16384);
  #pragma omp parallel for schedule(static)
  for (int ti = 0; ti < ntiles; ti++) {
    const int ty = ti / ntx, tx = ti - ty * ntx;
    float* tile = R.data() + (size_t)ti * 16384;
    for (int r = 0; r < 128; r++) {
      const int Rrow = ty * 128 + r;
      const float isv = 1.0f / sv[Rrow];
      const float* wrow = W + (size_t)Rrow * K + tx * 128;
      float* trow = tile + r * 128;
      for (int c = 0; c < 128; c++) trow[c] = wrow[c] * isv * su[tx * 128 + c];
    }
    for (int c = 0; c < 128; c++) fwht128(tile + c, 128);
    for (int r = 0; r < 128; r++) {
      fwht128(tile + r * 128, 1);
      for (int c = 0; c < 128; c++) tile[r * 128 + c] *= (1.0f / 128.0f);
    }
  }

  // Quantization error buffer E[ntiles][8][128][16]
  std::vector<float> E((size_t)ntiles * 16384, 0.0f);
  std::vector<float> h_rings_g((size_t)ntiles * 8 * 256);
  std::vector<uint32_t> out_g;

  for (int g = 7; g >= 0; g--) {
    // 1. Apply LDLQ feedback from already-quantized granules j = g+1..7 and pack rings for granule g
    #pragma omp parallel for schedule(static)
    for (int ti = 0; ti < ntiles; ti++) {
      const int tx = ti % ntx;
      const float (*M)[8][16][16] =
          reinterpret_cast<const float (*)[8][16][16]>(M_tx[tx].data());
      const float* tile = R.data() + (size_t)ti * 16384;
      const float* etile = E.data() + (size_t)ti * 16384;
      float adj[128 * 16];
      for (int r = 0; r < 128; r++) {
        const float* rptr = tile + r * 128 + g * 16;
        float* aptr = adj + r * 16;
        for (int c = 0; c < 16; c++) aptr[c] = rptr[c];
        for (int j = g + 1; j < 8; j++) {
          const float* eptr = etile + j * 2048 + r * 16;
          for (int k = 0; k < 16; k++) {
            const float ek = eptr[k];
            const float* mk = M[j][g][k];
            for (int c = 0; c < 16; c++) aptr[c] -= ek * mk[c];
          }
        }
      }
      for (int q = 0; q < 8; q++) {
        float* dst = h_rings_g.data() + (size_t)(ti * 8 + q) * 256;
        for (int lane = 0; lane < 32; lane++) {
          const int r = q * 16 + (lane & 15);
          const int c0 = (lane >> 4) * 8;
          for (int ee = 0; ee < 8; ee++) dst[lane * 8 + ee] = adj[r * 16 + c0 + ee];
        }
      }
    }

    // 2. GPU Viterbi encode granule g for all tiles
    enc.encode(h_rings_g, out_g);

    // 3. Copy codewords into out_words and decode Q_g -> record E = Q_g - R_orig
    const float* lut = enc.h_lut.data();
    #pragma omp parallel for schedule(static)
    for (int ti = 0; ti < ntiles; ti++) {
      const float* tile = R.data() + (size_t)ti * 16384;
      float* etile = E.data() + (size_t)ti * 16384 + g * 2048;
      for (int q = 0; q < 8; q++) {
        const uint32_t* wsrc = out_g.data() + (size_t)(ti * 8 + q) * 32;
        uint32_t* wdst = out_words.data() + (size_t)(ti * 64 + g * 8 + q) * 32;
        memcpy(wdst, wsrc, 32 * sizeof(uint32_t));
        for (int lane = 0; lane < 32; lane++) {
          const uint64_t comb = ((uint64_t)wsrc[(lane - 1) & 31] << 32) | wsrc[lane];
          const int r = q * 16 + (lane & 15);
          const int c0 = (lane >> 4) * 8;
          const float* rptr = tile + r * 128 + g * 16 + c0;
          float* eptr = etile + r * 16 + c0;
          for (int ee = 0; ee < 8; ee++) {
            float qv = lut[(comb >> (28 - 4 * ee)) & kMask14];
            eptr[ee] = qv - rptr[ee];
          }
        }
      }
    }
  }
}

// Rotate one expert matrix W[O, K] into ring buffer [nty*ntx*64][256] using su[K], sv[O].
static void rotate_expert_to_rings(const float* W, int O, int K, const float* su, const float* sv,
                                   float* rings_out) {
  const int nty = O / 128, ntx = K / 128;
  float tile[16384];
  for (int ty = 0; ty < nty; ty++) {
    for (int tx = 0; tx < ntx; tx++) {
      for (int r = 0; r < 128; r++) {
        const int R = ty * 128 + r;
        const float isv = 1.0f / sv[R];
        const float* wrow = W + (size_t)R * K + tx * 128;
        float* trow = tile + r * 128;
        for (int c = 0; c < 128; c++) trow[c] = wrow[c] * isv * su[tx * 128 + c];
      }
      for (int c = 0; c < 128; c++) fwht128(tile + c, 128);
      for (int r = 0; r < 128; r++) {
        fwht128(tile + r * 128, 1);
        for (int c = 0; c < 128; c++) tile[r * 128 + c] *= (1.0f / 128.0f);
      }
      const int tile_idx = ty * ntx + tx;
      for (int g = 0; g < 8; g++) {
        for (int q = 0; q < 8; q++) {
          float* dst = rings_out + (size_t)(tile_idx * 64 + g * 8 + q) * 256;
          for (int lane = 0; lane < 32; lane++) {
            const int r = q * 16 + (lane & 15);
            const int c0 = g * 16 + (lane >> 4) * 8;
            for (int ee = 0; ee < 8; ee++) dst[lane * 8 + ee] = tile[r * 128 + c0 + ee];
          }
        }
      }
    }
  }
}

static void verify_expert(const float* W, int O, int K, const float* su, const float* sv,
                          const uint32_t* words_base, const std::vector<float>& lut,
                          double& sum_ref2, double& sum_err2) {
  const int nty = O / 128, ntx = K / 128;
  float tile[16384];
  for (int ty = 0; ty < nty; ty++) {
    for (int tx = 0; tx < ntx; tx++) {
      const int tile_idx = ty * ntx + tx;
      for (int g = 0; g < 8; g++) {
        for (int q = 0; q < 8; q++) {
          const uint32_t* w = words_base + (size_t)(tile_idx * 64 + g * 8 + q) * 32;
          for (int lane = 0; lane < 32; lane++) {
            const uint64_t comb = ((uint64_t)w[(lane - 1) & 31] << 32) | w[lane];
            const int r = q * 16 + (lane & 15);
            const int c0 = g * 16 + (lane >> 4) * 8;
            for (int ee = 0; ee < 8; ee++) {
              tile[r * 128 + c0 + ee] = lut[(comb >> (28 - 4 * ee)) & kMask14];
            }
          }
        }
      }
      for (int c = 0; c < 128; c++) fwht128(tile + c, 128);
      for (int r = 0; r < 128; r++) {
        fwht128(tile + r * 128, 1);
        const int R = ty * 128 + r;
        const float sv_s = sv[R] * (1.0f / 128.0f);
        const float* wrow = W + (size_t)R * K + tx * 128;
        for (int c = 0; c < 128; c++) {
          const float va = tile[r * 128 + c] * sv_s * su[tx * 128 + c];
          const float vb = wrow[c];
          const double e = (double)va - (double)vb;
          sum_ref2 += (double)vb * vb;
          sum_err2 += e * e;
        }
      }
    }
  }
}

static void write_at(FILE* f, uint64_t off, const void* ptr, size_t n) {
#ifdef _WIN32
  int rc = _fseeki64(f, (int64_t)off, SEEK_SET);
#else
  int rc = fseeko(f, (off_t)off, SEEK_SET);
#endif
  if (rc != 0 || fwrite(ptr, 1, n, f) != n) {
    throw std::runtime_error("file write failed");
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string gguf_path, out_path, imatrix_path, hessian_path;
  std::string mode = "experts";  // experts | dense | full
  uint64_t seed = 20261207;
  int max_layers = -1;
  bool verify = false;
  bool include_lm_head = true;
  float imatrix_damp = 0.01f;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (a == "--imatrix" && i + 1 < argc) imatrix_path = argv[++i];
    else if (a == "--hessian" && i + 1 < argc) hessian_path = argv[++i];
    else if (a == "--imatrix-damp" && i + 1 < argc) imatrix_damp = std::stof(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    else if (a == "--layers" && i + 1 < argc) max_layers = std::stoi(argv[++i]);
    else if (a == "--verify") verify = true;
    else if (a == "--no-lm-head") include_lm_head = false;
    else {
      fprintf(stderr,
              "Usage: %s --gguf <shard1.gguf> --out <out.hgn> [--mode experts|dense|full|mtp] "
              "[--hessian <hessian.hgn>] [--imatrix <imatrix.gguf>] [--imatrix-damp D] "
              "[--no-lm-head] [--seed S] [--layers N] [--verify]\n",
              argv[0]);
      return 2;
    }
  }
  if (gguf_path.empty() || out_path.empty()) {
    fprintf(stderr, "Missing --gguf or --out\n");
    return 2;
  }
  const bool do_experts = (mode == "experts" || mode == "full");
  const bool do_dense = (mode == "dense" || mode == "full");
  const bool do_mtp = (mode == "mtp");
  if (!do_experts && !do_dense && !do_mtp) {
    fprintf(stderr, "Invalid --mode '%s' (expected experts, dense, full, or mtp)\n", mode.c_str());
    return 2;
  }

  gguf::File gf(gguf_path);
  std::unique_ptr<gguf::File> imf;
  if (!imatrix_path.empty()) {
    imf = std::make_unique<gguf::File>(imatrix_path);
    fprintf(stderr, "[ht4r] imatrix=%s (Block-16 LDLQ, damp=%.4f)\n", imatrix_path.c_str(),
            imatrix_damp);
  }
  std::unique_ptr<hgn::Checkpoint> hckpt;
  if (!hessian_path.empty()) {
    hckpt = std::make_unique<hgn::Checkpoint>(hessian_path.c_str());
    fprintf(stderr, "[ht4r] hessian=%s (%zu matrices, full-K Block-16 LDLQ, damp=%.4f)\n",
            hessian_path.c_str(), hckpt->tensor_count(), imatrix_damp);
  }
  const std::string arch = gf.arch();
  const int n_mtp = (int)gf.kv_i(arch + ".nextn_predict_layers", 0);
  const int total_blocks = (int)gf.kv_i(arch + ".block_count", 0);
  int trunk_layers = total_blocks - n_mtp;
  while (trunk_layers > 0 &&
         gf.find("blk." + std::to_string(trunk_layers - 1) + ".nextn.eh_proj.weight") != nullptr)
    trunk_layers--;
  const int n_layers = (max_layers > 0 && max_layers < trunk_layers) ? max_layers : trunk_layers;

  const auto& t0_g = gf.at("blk.0.ffn_gate_exps.weight");
  const auto& t0_d = gf.at("blk.0.ffn_down_exps.weight");
  const int D = (int)t0_g.ne[0];
  const int M = (int)t0_g.ne[1];
  const int E = (int)t0_g.ne[2];
  if (D % 128 != 0 || M % 128 != 0 || (int)t0_d.ne[0] != M || (int)t0_d.ne[1] != D ||
      (int)t0_d.ne[2] != E) {
    fprintf(stderr, "Unsupported expert geometry: D=%d M=%d E=%d\n", D, M, E);
    return 1;
  }

  // Dense geometry (qwen4exp)
  const uint32_t gdn_hk = (uint32_t)gf.kv_i(arch + ".ssm.group_count", 16);
  const uint32_t gdn_hv = (uint32_t)gf.kv_i(arch + ".ssm.time_step_rank", 32);
  const uint32_t gdn_dk = (uint32_t)gf.kv_i(arch + ".ssm.state_size", 128);
  const uint32_t gdn_v = (uint32_t)gf.kv_i(arch + ".ssm.inner_size", 4096);
  const uint32_t gdn_dv = gdn_v / gdn_hv;
  const uint32_t gdn_qk = gdn_hk * gdn_dk;
  const uint32_t gdn_nqkv = 2 * gdn_qk + gdn_v;
  auto vhead = [&](uint32_t h) -> uint32_t {
    const uint32_t r = gdn_hv / gdn_hk;
    return (h % r) * gdn_hk + h / r;
  };

  struct DenseJob {
    std::string hgn_base;  // without ".weight"
    std::string cat;       // gdn | qsa | shared | lm_head
    std::string hess_name; // key in hessian.hgn
    int O = 0, K = 0;
    enum Kind { DIRECT, QKV_MERGED, Z_MERGED, GDN_QKV, GDN_Z, GDN_OUT, INDEX_QK } kind = DIRECT;
    std::string g_name1, g_name2;
    size_t rec_su = 0, rec_sv = 0, rec_w = 0;
  };
  std::vector<DenseJob> djobs;
  if (do_dense) {
    auto push_direct = [&](const std::string& hbase, const std::string& cat,
                           const std::string& gname, const std::string& hname) {
      const auto& t = gf.at(gname);
      const int K = (int)t.ne[0], O = (int)t.rows();
      if (O % 128 != 0 || K % 128 != 0)
        throw std::runtime_error("dense tensor off 128 grid: " + hbase);
      DenseJob j;
      j.hgn_base = hbase;
      j.cat = cat;
      j.hess_name = hname;
      j.O = O;
      j.K = K;
      j.kind = DenseJob::DIRECT;
      j.g_name1 = gname;
      djobs.push_back(j);
    };
    for (int l = 0; l < n_layers; l++) {
      const std::string lp = "layers." + std::to_string(l) + ".";
      const std::string bp = "blk." + std::to_string(l) + ".";
      // Shared expert
      push_direct(lp + "mlp.shared_expert.gate_proj", "shared", bp + "ffn_gate_shexp.weight",
                  lp + "mlp_in");
      push_direct(lp + "mlp.shared_expert.up_proj", "shared", bp + "ffn_up_shexp.weight",
                  lp + "mlp_in");
      push_direct(lp + "mlp.shared_expert.down_proj", "shared", bp + "ffn_down_shexp.weight",
                  lp + "se_down");
      if (l % 4 == 3) {
        // QSA
        push_direct(lp + "self_attn.q_proj", "qsa", bp + "attn_q.weight", lp + "attn_in");
        push_direct(lp + "self_attn.k_proj", "qsa", bp + "attn_k.weight", lp + "attn_in");
        push_direct(lp + "self_attn.v_proj", "qsa", bp + "attn_v.weight", lp + "attn_in");
        push_direct(lp + "self_attn.o_proj", "qsa", bp + "attn_output.weight", lp + "attn_out");
        if (gf.find(bp + "indexer.q_proj.weight") && gf.find(bp + "indexer.k_proj.weight")) {
          const auto& iq = gf.at(bp + "indexer.q_proj.weight");
          const auto& ik = gf.at(bp + "indexer.k_proj.weight");
          DenseJob j;
          j.hgn_base = lp + "self_attn.indexer.index_qk_proj";
          j.cat = "qsa";
          j.hess_name = lp + "attn_in";
          j.O = (int)(iq.rows() + ik.rows());
          j.K = (int)iq.ne[0];
          j.kind = DenseJob::INDEX_QK;
          j.g_name1 = bp + "indexer.q_proj.weight";
          j.g_name2 = bp + "indexer.k_proj.weight";
          djobs.push_back(j);
        }
      } else {
        // GDN
        if (gf.find(bp + "attn_qkv_gate.weight")) {
          DenseJob jq;
          jq.hgn_base = lp + "linear_attn.in_proj_qkv";
          jq.cat = "gdn";
          jq.hess_name = lp + "attn_in";
          jq.O = (int)gdn_nqkv;
          jq.K = D;
          jq.kind = DenseJob::QKV_MERGED;
          jq.g_name1 = bp + "attn_qkv_gate.weight";
          djobs.push_back(jq);

          DenseJob jz;
          jz.hgn_base = lp + "linear_attn.in_proj_z";
          jz.cat = "gdn";
          jz.hess_name = lp + "attn_in";
          jz.O = (int)gdn_v;
          jz.K = D;
          jz.kind = DenseJob::Z_MERGED;
          jz.g_name1 = bp + "attn_qkv_gate.weight";
          djobs.push_back(jz);
        } else {
          DenseJob jq;
          jq.hgn_base = lp + "linear_attn.in_proj_qkv";
          jq.cat = "gdn";
          jq.hess_name = lp + "attn_in";
          jq.O = (int)gdn_nqkv;
          jq.K = D;
          jq.kind = DenseJob::GDN_QKV;
          jq.g_name1 = bp + "attn_qkv.weight";
          djobs.push_back(jq);

          DenseJob jz;
          jz.hgn_base = lp + "linear_attn.in_proj_z";
          jz.cat = "gdn";
          jz.hess_name = lp + "attn_in";
          jz.O = (int)gdn_v;
          jz.K = D;
          jz.kind = DenseJob::GDN_Z;
          jz.g_name1 = bp + "attn_gate.weight";
          djobs.push_back(jz);
        }
        DenseJob jo;
        jo.hgn_base = lp + "linear_attn.out_proj";
        jo.cat = "gdn";
        jo.hess_name = lp + "attn_out";
        jo.O = D;
        jo.K = (int)gdn_v;
        jo.kind = DenseJob::GDN_OUT;
        jo.g_name1 = bp + "ssm_out.weight";
        djobs.push_back(jo);
      }
    }
    if (include_lm_head && gf.find("output.weight")) {
      push_direct("lm_head", "lm_head", "output.weight", "lm_head");
    }
  }

  fprintf(stderr,
          "[ht4r] source=%s arch=%s mode=%s layers=%d/%d E=%d D=%d M=%d dense_mats=%zu "
          "(dtype=%u, L=14 1024-state GPU Viterbi)\n",
          gguf_path.c_str(), arch.c_str(), mode.c_str(), n_layers, trunk_layers, E, D, M,
          djobs.size(), kDtypeHt4r);

  // Build HGN1 record table layout upfront
  std::vector<std::pair<int, std::string>> exp_jobs;
  if (do_experts) {
    for (int l = 0; l < n_layers; l++)
      exp_jobs.push_back({l, "layers." + std::to_string(l) + ".mlp.experts."});
  }
  if (do_mtp) {
    const std::string mtp_g = "blk." + std::to_string(trunk_layers) + ".ffn_gate_exps.weight";
    if (!gf.find(mtp_g)) {
      fprintf(stderr, "No embedded MTP experts found at %s\n", mtp_g.c_str());
      return 1;
    }
    exp_jobs.push_back({trunk_layers, "mtp.layers.0.mlp.experts."});
  }
  const size_t total_recs = exp_jobs.size() * 6 + djobs.size() * 3;
  std::vector<RecSpec> recs;
  recs.reserve(total_recs);
  const uint64_t recs_off = sizeof(hgn::Header);
  const uint64_t data_off_base = align64(recs_off + (uint64_t)total_recs * sizeof(hgn::Record));
  uint64_t cur_off = data_off_base;

  auto add_rec = [&](const std::string& nm, uint32_t dt, std::initializer_list<uint64_t> ds,
                     uint64_t nbytes) -> size_t {
    RecSpec r{};
    r.name = nm;
    r.dtype = dt;
    r.ndims = (uint32_t)ds.size();
    int idx = 0;
    for (uint64_t v : ds) r.dims[idx++] = v;
    r.data_offset = cur_off;
    r.data_size = nbytes;
    cur_off = align64(cur_off + nbytes);
    size_t pos = recs.size();
    recs.push_back(r);
    return pos;
  };

  for (const auto& ej : exp_jobs) {
    const std::string& lp = ej.second;
    add_rec(lp + "su", 2, {(uint64_t)D}, (uint64_t)D * 2);
    add_rec(lp + "gate_up_proj.svh", 2, {(uint64_t)E, (uint64_t)(2 * M)}, (uint64_t)E * 2 * M * 2);
    add_rec(lp + "gate_up_proj.weight", kDtypeHt4r, {(uint64_t)E, (uint64_t)(2 * M), (uint64_t)D},
            (uint64_t)E * (2 * M) * D / 2);
    add_rec(lp + "down_proj.suh", 2, {(uint64_t)E, (uint64_t)M}, (uint64_t)E * M * 2);
    add_rec(lp + "down_proj.svh", 2, {(uint64_t)E, (uint64_t)D}, (uint64_t)E * D * 2);
    add_rec(lp + "down_proj.weight", kDtypeHt4r, {(uint64_t)E, (uint64_t)D, (uint64_t)M},
            (uint64_t)E * D * M / 2);
  }
  for (auto& j : djobs) {
    j.rec_su = add_rec(j.hgn_base + ".suh", 2, {(uint64_t)j.K}, (uint64_t)j.K * 2);
    j.rec_sv = add_rec(j.hgn_base + ".svh", 2, {(uint64_t)j.O}, (uint64_t)j.O * 2);
    j.rec_w = add_rec(j.hgn_base + ".weight", kDtypeHt4r, {(uint64_t)j.O, (uint64_t)j.K},
                      (uint64_t)j.O * (uint64_t)j.K / 2);
  }
  const uint64_t file_size = cur_off;

  std::string tmp_path = out_path + ".partial";
  FILE* fout = fopen(tmp_path.c_str(), "wb");
  if (!fout) {
    perror("fopen");
    return 1;
  }

  // Write header + record table
  hgn::Header hdr{};
  memcpy(hdr.magic, "HGN1", 4);
  hdr.version = 2;
  hdr.tensor_count = (uint32_t)recs.size();
  hdr.reserved = 0;
  hdr.records_offset = recs_off;
  hdr.data_offset = data_off_base;
  hdr.file_size = file_size;
  snprintf(hdr.model_name, sizeof(hdr.model_name), "qwenox-ht4r-patch");
  write_at(fout, 0, &hdr, sizeof(hdr));

  std::vector<hgn::Record> hrecs(recs.size());
  for (size_t i = 0; i < recs.size(); i++) {
    memset(&hrecs[i], 0, sizeof(hgn::Record));
    strncpy(hrecs[i].name, recs[i].name.c_str(), sizeof(hrecs[i].name) - 1);
    hrecs[i].dtype = recs[i].dtype;
    hrecs[i].ndims = recs[i].ndims;
    for (int d = 0; d < 4; d++) hrecs[i].dims[d] = recs[i].dims[d];
    hrecs[i].data_offset = recs[i].data_offset;
    hrecs[i].data_size = recs[i].data_size;
    hrecs[i].extra = 0;
  }
  write_at(fout, recs_off, hrecs.data(), hrecs.size() * sizeof(hgn::Record));
  // Pre-extend to final aligned size
  if (file_size > 0) {
    uint8_t zero = 0;
    write_at(fout, file_size - 1, &zero, 1);
  }

  GpuEncoder enc;
  auto t_all = std::chrono::steady_clock::now();

  const int chunk_e = 64;
  const size_t gu_rings_per_e = (size_t)(2 * M / 128) * (D / 128) * 64;
  const size_t dn_rings_per_e = (size_t)(D / 128) * (M / 128) * 64;

  std::vector<float> h_rings_gu, h_rings_dn;
  std::vector<uint32_t> out_gu, out_dn;

  double total_gu_ref2 = 0, total_gu_err2 = 0;
  double total_dn_ref2 = 0, total_dn_err2 = 0;

  if (!exp_jobs.empty()) {
  h_rings_gu.resize((size_t)chunk_e * gu_rings_per_e * 256);
  h_rings_dn.resize((size_t)chunk_e * dn_rings_per_e * 256);
  for (size_t ej = 0; ej < exp_jobs.size(); ej++) {
    const int l = exp_jobs[ej].first;
    auto tl0 = std::chrono::steady_clock::now();
    std::string bp = "blk." + std::to_string(l) + ".";
    const auto& tg = gf.at(bp + "ffn_gate_exps.weight");
    const auto& tu = gf.at(bp + "ffn_up_exps.weight");
    const auto& td = gf.at(bp + "ffn_down_exps.weight");

    // Deterministic Rademacher +-1 sidecars per layer
    std::mt19937_64 rng(seed ^ ((uint64_t)(l + 1) * 0x9e3779b97f4a7c15ull));
    std::vector<float> su_f32(D);
    std::vector<uint16_t> su_f16(D);
    for (int c = 0; c < D; c++) {
      su_f32[c] = (rng() & 1) ? 1.0f : -1.0f;
      su_f16[c] = f32_to_f16_bits(su_f32[c]);
    }
    std::vector<float> dsu_f32((size_t)E * M);
    std::vector<uint16_t> dsu_f16((size_t)E * M);
    for (size_t i = 0; i < (size_t)E * M; i++) {
      dsu_f32[i] = (rng() & 1) ? 1.0f : -1.0f;
      dsu_f16[i] = f32_to_f16_bits(dsu_f32[i]);
    }

    std::vector<float> gu_sv_f32((size_t)E * 2 * M);
    std::vector<uint16_t> gu_sv_f16((size_t)E * 2 * M);
    std::vector<float> dn_sv_f32((size_t)E * D);
    std::vector<uint16_t> dn_sv_f16((size_t)E * D);
    // Deterministic sign bits for svh
    std::vector<int8_t> gu_sgn((size_t)E * 2 * M), dn_sgn((size_t)E * D);
    for (auto& s : gu_sgn) s = (rng() & 1) ? 1 : -1;
    for (auto& s : dn_sgn) s = (rng() & 1) ? 1 : -1;

    const RecSpec& r_su = recs[ej * 6 + 0];
    const RecSpec& r_gusv = recs[ej * 6 + 1];
    const RecSpec& r_guw = recs[ej * 6 + 2];
    const RecSpec& r_dsu = recs[ej * 6 + 3];
    const RecSpec& r_dsv = recs[ej * 6 + 4];
    const RecSpec& r_dnw = recs[ej * 6 + 5];

    double l_gu_ref2 = 0, l_gu_err2 = 0, l_dn_ref2 = 0, l_dn_err2 = 0;

    // Process experts in chunks of chunk_e
    for (int e0 = 0; e0 < E; e0 += chunk_e) {
      int ec = std::min(chunk_e, E - e0);
      h_rings_gu.resize((size_t)ec * gu_rings_per_e * 256);
      h_rings_dn.resize((size_t)ec * dn_rings_per_e * 256);

      std::vector<float> W_gu_chunk;
      std::vector<float> W_dn_chunk;
      if (verify) {
        W_gu_chunk.resize((size_t)ec * (2 * M) * D);
        W_dn_chunk.resize((size_t)ec * D * M);
      }

      const size_t g_rb = tg.row_bytes(), u_rb = tu.row_bytes(), d_rb = td.row_bytes();
      #pragma omp parallel for schedule(static)
      for (int ei = 0; ei < ec; ei++) {
        int e = e0 + ei;
        std::vector<float> Wgu((size_t)(2 * M) * D);
        for (int r = 0; r < M; r++) {
          gguf::dequant_row(tg.type, tg.data + ((size_t)e * M + r) * g_rb,
                            Wgu.data() + (size_t)r * D, D);
          gguf::dequant_row(tu.type, tu.data + ((size_t)e * M + r) * u_rb,
                            Wgu.data() + (size_t)(M + r) * D, D);
        }
        for (int r = 0; r < 2 * M; r++) {
          double s2 = 0;
          const float* row = Wgu.data() + (size_t)r * D;
          for (int c = 0; c < D; c++) {
            double v = (double)row[c] / (double)su_f32[c];
            s2 += v * v;
          }
          float rms = sqrtf((float)(s2 / D));
          if (rms < 1e-8f) rms = 1e-8f;
          uint16_t hbits = f32_to_f16_bits((float)gu_sgn[(size_t)e * 2 * M + r] * rms);
          gu_sv_f16[(size_t)e * 2 * M + r] = hbits;
          gu_sv_f32[(size_t)e * 2 * M + r] = f16_bits_to_f32(hbits);
        }
        rotate_expert_to_rings(Wgu.data(), 2 * M, D, su_f32.data(),
                               gu_sv_f32.data() + (size_t)e * 2 * M,
                               h_rings_gu.data() + (size_t)ei * gu_rings_per_e * 256);
        if (verify) memcpy(W_gu_chunk.data() + (size_t)ei * (2 * M) * D, Wgu.data(), Wgu.size() * 4);

        std::vector<float> Wdn((size_t)D * M);
        for (int r = 0; r < D; r++) {
          gguf::dequant_row(td.type, td.data + ((size_t)e * D + r) * d_rb,
                            Wdn.data() + (size_t)r * M, M);
        }
        for (int r = 0; r < D; r++) {
          double s2 = 0;
          const float* row = Wdn.data() + (size_t)r * M;
          const float* esu = dsu_f32.data() + (size_t)e * M;
          for (int c = 0; c < M; c++) {
            double v = (double)row[c] / (double)esu[c];
            s2 += v * v;
          }
          float rms = sqrtf((float)(s2 / M));
          if (rms < 1e-8f) rms = 1e-8f;
          uint16_t hbits = f32_to_f16_bits((float)dn_sgn[(size_t)e * D + r] * rms);
          dn_sv_f16[(size_t)e * D + r] = hbits;
          dn_sv_f32[(size_t)e * D + r] = f16_bits_to_f32(hbits);
        }
        rotate_expert_to_rings(Wdn.data(), D, M, dsu_f32.data() + (size_t)e * M,
                               dn_sv_f32.data() + (size_t)e * D,
                               h_rings_dn.data() + (size_t)ei * dn_rings_per_e * 256);
        if (verify) memcpy(W_dn_chunk.data() + (size_t)ei * D * M, Wdn.data(), Wdn.size() * 4);
      }

      enc.encode(h_rings_gu, out_gu);
      enc.encode(h_rings_dn, out_dn);

      write_at(fout, r_guw.data_offset + (uint64_t)e0 * (2 * M) * D / 2, out_gu.data(),
               out_gu.size() * 4);
      write_at(fout, r_dnw.data_offset + (uint64_t)e0 * D * M / 2, out_dn.data(),
               out_dn.size() * 4);

      if (verify) {
        #pragma omp parallel for reduction(+ : l_gu_ref2, l_gu_err2, l_dn_ref2, l_dn_err2)
        for (int ei = 0; ei < ec; ei++) {
          int e = e0 + ei;
          verify_expert(W_gu_chunk.data() + (size_t)ei * (2 * M) * D, 2 * M, D, su_f32.data(),
                        gu_sv_f32.data() + (size_t)e * 2 * M,
                        out_gu.data() + (size_t)ei * gu_rings_per_e * 32, enc.h_lut, l_gu_ref2,
                        l_gu_err2);
          verify_expert(W_dn_chunk.data() + (size_t)ei * D * M, D, M,
                        dsu_f32.data() + (size_t)e * M, dn_sv_f32.data() + (size_t)e * D,
                        out_dn.data() + (size_t)ei * dn_rings_per_e * 32, enc.h_lut, l_dn_ref2,
                        l_dn_err2);
        }
      }
    }

    write_at(fout, r_su.data_offset, su_f16.data(), su_f16.size() * 2);
    write_at(fout, r_gusv.data_offset, gu_sv_f16.data(), gu_sv_f16.size() * 2);
    write_at(fout, r_dsu.data_offset, dsu_f16.data(), dsu_f16.size() * 2);
    write_at(fout, r_dsv.data_offset, dn_sv_f16.data(), dn_sv_f16.size() * 2);

    double ls = std::chrono::duration<double>(std::chrono::steady_clock::now() - tl0).count();
    if (verify) {
      total_gu_ref2 += l_gu_ref2;
      total_gu_err2 += l_gu_err2;
      total_dn_ref2 += l_dn_ref2;
      total_dn_err2 += l_dn_err2;
      fprintf(stderr,
              "[ht4r] layer %2d/%d done in %.2fs | gate_up SQNR=%.2f dB (relL2=%.2f%%) | down SQNR=%.2f dB (relL2=%.2f%%)\n",
              l + 1, n_layers, ls, 10.0 * log10(l_gu_ref2 / l_gu_err2),
              100.0 * sqrt(l_gu_err2 / l_gu_ref2), 10.0 * log10(l_dn_ref2 / l_dn_err2),
              100.0 * sqrt(l_dn_err2 / l_dn_ref2));
    } else {
      fprintf(stderr, "[ht4r] layer %2d/%d done in %.2fs\n", l + 1, n_layers, ls);
    }
  }
  }  // if (do_experts)

  // Per-category dense verification stats: 0=gdn, 1=qsa, 2=shared, 3=lm_head
  const char* cat_names[4] = {"gdn", "qsa", "shared", "lm_head"};
  double d_ref2[4] = {0, 0, 0, 0}, d_err2[4] = {0, 0, 0, 0};

  if (do_dense) {
    auto td0 = std::chrono::steady_clock::now();
    std::vector<float> h_rings_d;
    std::vector<uint32_t> out_d;
    for (size_t ji = 0; ji < djobs.size(); ji++) {
      const DenseJob& j = djobs[ji];
      const int O = j.O, K = j.K;
      const RecSpec& r_su = recs[j.rec_su];
      const RecSpec& r_sv = recs[j.rec_sv];
      const RecSpec& r_w = recs[j.rec_w];

      // Deterministic Rademacher +-1 sidecars per dense matrix
      std::mt19937_64 rng(seed ^ ((uint64_t)(ji + 10001) * 0xbf58476d1ce4e5b9ull));
      std::vector<float> su_f32(K);
      std::vector<uint16_t> su_f16(K);
      for (int c = 0; c < K; c++) {
        su_f32[c] = (rng() & 1) ? 1.0f : -1.0f;
        su_f16[c] = f32_to_f16_bits(su_f32[c]);
      }
      std::vector<float> imp;
      if (imf) {
        const gguf::Tensor* it = imf->find(j.g_name1 + ".in_sum2");
        if (it && it->type == gguf::F32 && (int)it->ne[0] == K) {
          imp.resize(K);
          const float* src = (const float*)it->data;
          if (j.kind == DenseJob::GDN_OUT) {
            for (uint32_t h = 0; h < gdn_hv; h++)
              memcpy(imp.data() + (size_t)h * gdn_dv, src + (size_t)vhead(h) * gdn_dv,
                     gdn_dv * sizeof(float));
          } else {
            memcpy(imp.data(), src, (size_t)K * sizeof(float));
          }
        }
      }
      std::vector<float> sv_f32(O);
      std::vector<uint16_t> sv_f16(O);
      std::vector<int8_t> sv_sgn(O);
      for (int r = 0; r < O; r++) sv_sgn[r] = (rng() & 1) ? 1 : -1;

      // Optional full-K Hessian Block-16 LDLQ feedback matrix M (shared across chunks of j)
      std::vector<float> M_full;
      if (hckpt && !j.hess_name.empty()) {
        const hgn::Tensor* ht = hckpt->find(j.hess_name);
        if (ht && ht->dtype == 1 && ht->ndims == 2 && (int)ht->dims[0] == K &&
            (int)ht->dims[1] == K) {
          build_full_k_block16_ldlq((const float*)ht->data, K, su_f32.data(),
                                    (double)imatrix_damp, M_full);
        }
      }

      // Chunk rows (multiple of 128) so lm_head [248320, 2048] stays within ~134 MB
      const int chunk_rows = 8192;
      double j_ref2 = 0, j_err2 = 0;

      for (int r0 = 0; r0 < O; r0 += chunk_rows) {
        const int rc = std::min(chunk_rows, O - r0);
        std::vector<float> W((size_t)rc * K);

        if (j.kind == DenseJob::DIRECT) {
          const auto& t = gf.at(j.g_name1);
          const size_t rb = t.row_bytes();
          #pragma omp parallel for schedule(static)
          for (int r = 0; r < rc; r++) {
            gguf::dequant_row(t.type, t.data + (size_t)(r0 + r) * rb, W.data() + (size_t)r * K, K);
          }
        } else if (j.kind == DenseJob::INDEX_QK) {
          const auto& tq = gf.at(j.g_name1);
          const auto& tk = gf.at(j.g_name2);
          const int nq = (int)tq.rows();
          const size_t rbq = tq.row_bytes(), rbk = tk.row_bytes();
          #pragma omp parallel for schedule(static)
          for (int r = 0; r < rc; r++) {
            const int gr = r0 + r;
            if (gr < nq)
              gguf::dequant_row(tq.type, tq.data + (size_t)gr * rbq, W.data() + (size_t)r * K, K);
            else
              gguf::dequant_row(tk.type, tk.data + (size_t)(gr - nq) * rbk,
                                W.data() + (size_t)r * K, K);
          }
        } else if (j.kind == DenseJob::QKV_MERGED || j.kind == DenseJob::GDN_QKV) {
          const auto& t = gf.at(j.g_name1);
          const size_t rb = t.row_bytes();
          const uint32_t qk2 = 2 * gdn_qk;
          #pragma omp parallel for schedule(static)
          for (int r = 0; r < rc; r++) {
            const uint32_t gr = (uint32_t)(r0 + r);
            uint32_t src_r = gr;
            if (gr >= qk2) {
              const uint32_t vr = gr - qk2;
              src_r = qk2 + vhead(vr / gdn_dv) * gdn_dv + (vr % gdn_dv);
            }
            gguf::dequant_row(t.type, t.data + (size_t)src_r * rb, W.data() + (size_t)r * K, K);
          }
        } else if (j.kind == DenseJob::Z_MERGED || j.kind == DenseJob::GDN_Z) {
          const auto& t = gf.at(j.g_name1);
          const size_t rb = t.row_bytes();
          const uint32_t base_r = (j.kind == DenseJob::Z_MERGED) ? gdn_nqkv : 0u;
          #pragma omp parallel for schedule(static)
          for (int r = 0; r < rc; r++) {
            const uint32_t gr = (uint32_t)(r0 + r);
            const uint32_t src_r = base_r + vhead(gr / gdn_dv) * gdn_dv + (gr % gdn_dv);
            gguf::dequant_row(t.type, t.data + (size_t)src_r * rb, W.data() + (size_t)r * K, K);
          }
        } else if (j.kind == DenseJob::GDN_OUT) {
          const auto& t = gf.at(j.g_name1);
          const size_t rb = t.row_bytes();
          #pragma omp parallel for schedule(static)
          for (int r = 0; r < rc; r++) {
            std::vector<float> tmp(K);
            gguf::dequant_row(t.type, t.data + (size_t)(r0 + r) * rb, tmp.data(), K);
            float* dst = W.data() + (size_t)r * K;
            for (uint32_t h = 0; h < gdn_hv; h++) {
              memcpy(dst + (size_t)h * gdn_dv, tmp.data() + (size_t)vhead(h) * gdn_dv,
                     gdn_dv * sizeof(float));
            }
          }
        }

        // Per-row RMS scale in svh (computed in su-weighted domain)
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < rc; r++) {
          double s2 = 0;
          const float* row = W.data() + (size_t)r * K;
          for (int c = 0; c < K; c++) {
            double v = (double)row[c] / (double)su_f32[c];
            s2 += v * v;
          }
          float rms = sqrtf((float)(s2 / K));
          if (rms < 1e-8f) rms = 1e-8f;
          uint16_t hbits = f32_to_f16_bits((float)sv_sgn[r0 + r] * rms);
          sv_f16[r0 + r] = hbits;
          sv_f32[r0 + r] = f16_bits_to_f32(hbits);
        }

        if (!M_full.empty()) {
          encode_matrix_full_ldlq(W.data(), rc, K, su_f32.data(), sv_f32.data() + r0, M_full, enc,
                                  out_d);
        } else if (!imp.empty()) {
          encode_matrix_ldlq(W.data(), rc, K, su_f32.data(), sv_f32.data() + r0, imp.data(),
                             (double)imatrix_damp, enc, out_d);
        } else {
          const size_t n_rings = (size_t)(rc / 128) * (K / 128) * 64;
          h_rings_d.resize(n_rings * 256);
          rotate_expert_to_rings(W.data(), rc, K, su_f32.data(), sv_f32.data() + r0, h_rings_d.data());
          enc.encode(h_rings_d, out_d);
        }
        write_at(fout, r_w.data_offset + (uint64_t)r0 * (uint64_t)K / 2, out_d.data(),
                 out_d.size() * 4);

        if (verify) {
          verify_expert(W.data(), rc, K, su_f32.data(), sv_f32.data() + r0, out_d.data(),
                        enc.h_lut, j_ref2, j_err2);
        }
      }

      write_at(fout, r_su.data_offset, su_f16.data(), su_f16.size() * 2);
      write_at(fout, r_sv.data_offset, sv_f16.data(), sv_f16.size() * 2);

      if (verify) {
        int ci = (j.cat == "gdn") ? 0 : (j.cat == "qsa") ? 1 : (j.cat == "shared") ? 2 : 3;
        d_ref2[ci] += j_ref2;
        d_err2[ci] += j_err2;
      }
      if ((ji + 1) % 32 == 0 || ji + 1 == djobs.size()) {
        double ds = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        fprintf(stderr, "[ht4r] dense %3zu/%zu (%s %dx%d) elapsed=%.1fs\n", ji + 1, djobs.size(),
                j.hgn_base.c_str(), O, K, ds);
      }
    }
  }  // if (do_dense)

  fclose(fout);
  if (rename(tmp_path.c_str(), out_path.c_str()) != 0) {
    perror("rename");
    return 1;
  }
  double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
  fprintf(stderr, "done: %s (%llu bytes, %.2f GiB) in %.1fs\n", out_path.c_str(),
          (unsigned long long)file_size, file_size / 1073741824.0, tot_s);
  if (verify) {
    if (do_experts) {
      fprintf(stderr,
              "verify experts: gate_up SQNR=%.2f dB (relL2=%.2f%%), down SQNR=%.2f dB (relL2=%.2f%%)\n",
              10.0 * log10(total_gu_ref2 / total_gu_err2),
              100.0 * sqrt(total_gu_err2 / total_gu_ref2),
              10.0 * log10(total_dn_ref2 / total_dn_err2),
              100.0 * sqrt(total_dn_err2 / total_dn_ref2));
    }
    if (do_dense) {
      for (int ci = 0; ci < 4; ci++) {
        if (d_ref2[ci] > 0) {
          fprintf(stderr, "verify dense %-7s: SQNR=%.2f dB (relL2=%.2f%%)\n", cat_names[ci],
                  10.0 * log10(d_ref2[ci] / d_err2[ci]), 100.0 * sqrt(d_err2[ci] / d_ref2[ci]));
        }
      }
    }
  }
  return 0;
}
