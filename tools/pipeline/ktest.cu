// Unit tests for the Phase-3a batched kernels in qwenox.cpp.
// qwenox.cpp's main() is renamed via macro so we can link our own.
#define main qwenox_real_main
#include "qwenox.cpp"
#undef main

#include <cmath>
#include <numeric>
#include <random>
#include <vector>

static std::mt19937 rng(12345);
static float frand() { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); }

#define TCK(x)                                                          \
  do {                                                                  \
    hipError_t e_ = (x);                                                \
    if (e_ != hipSuccess) {                                             \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), \
              __FILE__, __LINE__);                                      \
      exit(1);                                                          \
    }                                                                   \
  } while (0)

static int fails = 0;
static void check(const char* name, double maxrel, double tol) {
  bool ok = maxrel <= tol;
  printf("%-28s maxrel=%.3e tol=%.0e  %s\n", name, maxrel, tol, ok ? "PASS" : "FAIL");
  if (!ok) fails++;
}

static void check_close(const char* name, const std::vector<float>& actual,
                        const std::vector<double>& expected) {
  // Atomic scatter can cancel large expert outputs. Use a tensor-scale absolute
  // floor (1e-6 of peak output), plus a per-element relative tolerance.
  constexpr double rtol = 1e-5;
  double scale = 1.0;
  for (double v : expected) scale = std::max(scale, fabs(v));
  const double atol = std::max(1e-4, 1e-6 * scale);
  double maxabs = 0, maxscaled = 0;
  bool ok = actual.size() == expected.size();
  if (ok)
    for (size_t i = 0; i < actual.size(); i++) {
      if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
        ok = false;
        break;
      }
      double error = fabs((double)actual[i] - expected[i]);
      maxabs = std::max(maxabs, error);
      maxscaled = std::max(maxscaled, error / (atol + rtol * fabs(expected[i])));
    }
  ok = ok && maxscaled <= 1.0;
  printf("%-28s maxabs=%.3e error/tol=%.3e (atol=%.0e rtol=%.0e)  %s\n",
         name, maxabs, maxscaled, atol, rtol, ok ? "PASS" : "FAIL");
  if (!ok) fails++;
}

struct GdnError {
  double maxabs = 0, maxrel = 0, err2 = 0, ref2 = 0;
  size_t different = 0, nonfinite = 0, worst = 0;
  uint64_t maxulp = 0;
  float worst_ref = 0, worst_got = 0;

  void add(float ref, float got, size_t at) {
    if (!std::isfinite(ref) || !std::isfinite(got)) {
      nonfinite++;
      return;
    }
    uint32_t rb, gb;
    memcpy(&rb, &ref, sizeof rb);
    memcpy(&gb, &got, sizeof gb);
    different += rb != gb;
    // 将浮点位模式映射为有序整数，以便比较跨零点的 ULP 距离。
    const uint32_t ro = (rb & 0x80000000u) ? ~rb : rb ^ 0x80000000u;
    const uint32_t go = (gb & 0x80000000u) ? ~gb : gb ^ 0x80000000u;
    maxulp = std::max(maxulp, ro > go ? uint64_t(ro) - go : uint64_t(go) - ro);
    const double error = fabs((double)ref - got);
    if (error > maxabs) {
      maxabs = error;
      worst = at;
      worst_ref = ref;
      worst_got = got;
    }
    if (fabs((double)ref) > 1e-3)
      maxrel = std::max(maxrel, error / fabs((double)ref));
    err2 += error * error;
    ref2 += (double)ref * ref;
  }

  double frorel() const {
    return ref2 > 0 ? sqrt(err2 / ref2) : (err2 == 0 ? 0 : INFINITY);
  }
};

struct GdnComparison {
  GdnError out, state;
  size_t qk_bad = 0, qk_nonfinite = 0;

  bool within_tolerance() const {
    return !out.nonfinite && !state.nonfinite && !qk_nonfinite && !qk_bad &&
           out.maxabs <= 2e-3 && out.maxrel <= 2e-2 && state.maxabs <= 2e-3;
  }
};

static GdnComparison gdn_compare(const std::vector<float>& input,
                                 const std::vector<float>& ref,
                                 const std::vector<float>& got,
                                 const std::vector<float>& ref_s,
                                 const std::vector<float>& got_s, int P) {
  GdnComparison result;
  result.out.worst = 4096;
  for (int t = 0; t < P; t++) {
    const size_t row = (size_t)t * 10240;
    for (int i = 0; i < 4096; i++) {
      const size_t at = row + i;
      result.qk_bad += memcmp(&input[at], &ref[at], sizeof(float)) != 0 ||
                       memcmp(&input[at], &got[at], sizeof(float)) != 0;
      result.qk_nonfinite += !std::isfinite(ref[at]) || !std::isfinite(got[at]);
    }
    for (int i = 4096; i < 10240; i++)
      result.out.add(ref[row + i], got[row + i], row + i);
  }
  for (size_t i = 0; i < ref_s.size(); i++)
    result.state.add(ref_s[i], got_s[i], i);
  return result;
}

static void print_gdn_comparison(const char* name, const char* reference,
                                 const GdnComparison& c) {
  printf("%s vs=%s out_abs=%.3e out_rel=%.3e S_abs=%.3e "
         "out_ulp=%llu S_ulp=%llu out_diff=%zu S_diff=%zu "
         "out_fro=%.3e S_fro=%.3e qk_bad=%zu nonfinite=%zu within=%d\n",
         name, reference, c.out.maxabs, c.out.maxrel, c.state.maxabs,
         (unsigned long long)c.out.maxulp, (unsigned long long)c.state.maxulp,
         c.out.different, c.state.different, c.out.frorel(), c.state.frorel(),
         c.qk_bad, c.out.nonfinite + c.state.nonfinite + c.qk_nonfinite,
         (int)c.within_tolerance());
  if (c.out.different || c.state.different)
    printf("  worst V[t=%zu,h=%zu,d=%zu] ref=%.9g got=%.9g; "
           "S[h=%zu,k=%zu,v=%zu] ref=%.9g got=%.9g\n",
           c.out.worst / 10240, (c.out.worst % 10240 - 4096) / 128,
           c.out.worst % 128, c.out.worst_ref, c.out.worst_got,
           c.state.worst / (128 * 128), c.state.worst / 128 % 128,
           c.state.worst % 128, c.state.worst_ref, c.state.worst_got);
}

static void gdn_comparison_selftest() {
  std::vector<float> input(10240, 0.f), ref = input, state(2, 1.f);
  ref[4096] = 1.f;
  bool ok = gdn_compare(input, ref, ref, state, state, 1).within_tolerance();
  auto got = ref;
  got[4096] += 1e-4f;
  ok &= gdn_compare(input, ref, got, state, state, 1).within_tolerance();
  for (float bad : {NAN, INFINITY, -INFINITY}) {
    got = ref;
    got[4096] = bad;
    ok &= !gdn_compare(input, ref, got, state, state, 1).within_tolerance();
    ok &= !gdn_compare(input, got, ref, state, state, 1).within_tolerance();
    auto bad_s = state;
    bad_s[0] = bad;
    ok &= !gdn_compare(input, ref, ref, state, bad_s, 1).within_tolerance();
    ok &= !gdn_compare(input, ref, ref, bad_s, state, 1).within_tolerance();
  }
  got = ref;
  got[4096] += 1e-2f;
  ok &= !gdn_compare(input, ref, got, state, state, 1).within_tolerance();
  auto bad_s = state;
  bad_s[0] += 1e-2f;
  ok &= !gdn_compare(input, ref, ref, state, bad_s, 1).within_tolerance();
  auto small_ref = ref;
  small_ref[4096] = 1e-2f;
  got = small_ref;
  got[4096] += 1e-3f;
  ok &= !gdn_compare(input, small_ref, got, state, state, 1).within_tolerance();
  got = ref;
  const uint32_t one_bit = 1;
  memcpy(got.data(), &one_bit, sizeof one_bit);
  ok &= !gdn_compare(input, ref, got, state, state, 1).within_tolerance();
  ok &= !gdn_compare(input, got, ref, state, state, 1).within_tolerance();
  printf("%-28s %s\n", "gdn_comparison_guards", ok ? "PASS" : "FAIL");
  fails += !ok;
}

// CPU references -----------------------------------------------------------
static float bf16_round(float f) {  // RNE, same as f2bf
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  uint32_t r = u >> 16;
  u = r << 16;
  float out;
  memcpy(&out, &u, 4);
  return out;
}

static uint16_t bf16_bits(float f) {  // RNE bit pattern, same as f2bf
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}

static float bf16_value(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float out;
  memcpy(&out, &u, 4);
  return out;
}

// MoE rounds codebook entries before scaling, not the dequantized weights.
// Keep the effective weights in fp64 to avoid an extra fp32 rounding here.
static std::vector<double> moe_ref_weights(const std::vector<uint8_t>& buf,
                                          int rows, int cols, int scale_stride) {
  float cb[16];
  memcpy(cb, buf.data(), sizeof cb);
  for (auto& v : cb) v = bf16_round(v);
  const uint8_t* codes = buf.data() + sizeof cb;
  const uint8_t* scales = codes + (size_t)rows * cols / 2;
  std::vector<double> weights((size_t)rows * cols);
  for (int r = 0; r < rows; r++)
    for (int k = 0; k < cols; k++) {
      size_t i = (size_t)r * cols + k;
      int code = (codes[i / 2] >> (4 * (i % 2))) & 15;
      __half hs;
      memcpy(&hs, scales + (size_t)r * scale_stride + (k / 32) * 2, sizeof hs);
      weights[i] = (double)cb[code] * __half2float(hs);
    }
  return weights;
}

// Q4C-P layout: [64B cb (16 f32)] [rows*cols/2 codes] [rows*scale_stride scales]
static std::vector<uint8_t> make_q4cp(int rows, int cols, int scale_stride,
                                      std::vector<float>& wref) {
  std::vector<uint8_t> buf(64 + (size_t)rows * cols / 2 + (size_t)rows * scale_stride);
  float* cb = (float*)buf.data();
  for (int i = 0; i < 16; i++) cb[i] = frand() * 2.f;
  uint8_t* codes = buf.data() + 64;
  uint8_t* scales = codes + (size_t)rows * cols / 2;
  wref.assign((size_t)rows * cols, 0.f);
  for (int r = 0; r < rows; r++) {
    for (int g = 0; g < cols / 32; g++) {
      float s = 0.5f + 0.5f * frand();
      __half hs = __float2half(s);
      memcpy(scales + r * scale_stride + g * 2, &hs, 2);
      s = __half2float(hs);  // kernel reads back the fp16 value
      for (int b = 0; b < 16; b++) {
        int lo = rng() % 16, hi = rng() % 16;
        codes[(size_t)r * cols / 2 + g * 16 + b] = (uint8_t)(lo | (hi << 4));
        wref[(size_t)r * cols + g * 32 + 2 * b] = cb[lo] * s;
        wref[(size_t)r * cols + g * 32 + 2 * b + 1] = cb[hi] * s;
      }
    }
  }
  return buf;
}

// q8g64 layout: per row [cols codes][cols/64 * (fp16 s, fp16 m)]
static std::vector<uint8_t> make_q8g64(int rows, int cols, std::vector<float>& wref) {
  int stride = cols + cols / 64 * 4;
  std::vector<uint8_t> buf((size_t)rows * stride);
  wref.assign((size_t)rows * cols, 0.f);
  for (int r = 0; r < rows; r++) {
    uint8_t* rp = buf.data() + (size_t)r * stride;
    for (int g = 0; g < cols / 64; g++) {
      float s = 0.01f + 0.005f * frand();
      float m = 0.5f * frand();
      __half hs = __float2half(s), hm = __float2half(m);
      __half* sm = (__half*)(rp + cols + g * 4);
      sm[0] = hs;
      sm[1] = hm;
      s = __half2float(hs);
      m = __half2float(hm);
      for (int j = 0; j < 64; j++) {
        uint8_t c = (uint8_t)(rng() % 256);
        rp[g * 64 + j] = c;
        wref[(size_t)r * cols + g * 64 + j] = c * s + m;
      }
    }
  }
  return buf;
}

static double rel_diff(const std::vector<float>& a, const std::vector<float>& b) {
  double mx = 0;
  for (size_t i = 0; i < a.size(); i++) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return INFINITY;
    double d = fabs((double)a[i] - b[i]);
    double denom = fabs((double)b[i]);
    if (denom > 1e-6) d /= denom;
    mx = std::max(mx, d);
  }
  return mx;
}

template <typename T>
static T* dup(const std::vector<T>& v) {
  T* p;
  TCK(hipMalloc(&p, v.size() * sizeof(T)));
  TCK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return p;
}
static float* dalloc(size_t n) {
  float* p;
  TCK(hipMalloc(&p, n * 4));
  TCK(hipMemset(p, 0, n * 4));
  return p;
}
static std::vector<float> dget(const float* p, size_t n) {
  std::vector<float> v(n);
  TCK(hipMemcpy(v.data(), p, n * 4, hipMemcpyDeviceToHost));
  // std::max can silently discard NaNs in the error summaries below.
  for (size_t i = 0; i < n; i++)
    if (!std::isfinite(v[i])) {
      fprintf(stderr, "FAIL: non-finite GPU output at element %zu\n", i);
      exit(1);
    }
  return v;
}

// Verbatim copy of k_gr_scatter_norm_inj_bf16 before the B2-1 y==nullptr
// mode was added; the current kernel's y path must stay bit-identical to it.
template <int T>
__global__ void __launch_bounds__(256) k_gr_scatter_norm_inj_bf16_old(
    const float* __restrict__ pfull, const float* __restrict__ pin,
    uint16_t* __restrict__ R, const float* __restrict__ y,
    const float* __restrict__ w, uint16_t* __restrict__ Rhat,
    const uint16_t* __restrict__ winj, float* __restrict__ pout, int d, int P,
    float eps) {
  const int b = blockIdx.x & 3;
  const int t0 = (blockIdx.x >> 2) * T;
  const int lane = threadIdx.x;
  __shared__ float sm[256];
  __shared__ float red[8][4];
  __shared__ float s_inj[T];
  if (lane < T) {
    const int t = t0 + lane;
    float v = 0.f;
    if (t < P) {
      const float x = pin ? inj_psum(pin + (size_t)t * 16 + b) : pfull[(size_t)t * 4 + b];
      v = 2.f / (1.f + expf(-x * 0.25f));
    }
    s_inj[lane] = v;
  }
  const float* wg = w + (size_t)b * d;
  float wn[10], wr[4][10];
#pragma unroll
  for (int j = 0; j < 10; j++) {
    const int c = lane + j * 256;
    wn[j] = c < d ? 1.f + wg[c] : 0.f;
#pragma unroll
    for (int k = 0; k < 4; k++)
      wr[k][j] = c < d ? bf2f(winj[(size_t)k * 4 * d + (size_t)b * d + c]) : 0.f;
  }
  __syncthreads();
  for (int i = 0; i < T; i++) {
    const int t = t0 + i;
    if (t >= P) break;  // block-uniform
    uint16_t* Rg = R + ((size_t)t * 4 + b) * d;
    const float* yg = y + (size_t)t * d;
    uint16_t* og = Rhat + ((size_t)t * 4 + b) * d;
    const float inject = s_inj[i];
    float values[10];
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < 10; j++) {
      int c = lane + j * 256;
      float rounded = 0.f;
      if (c < d) {
        uint16_t r16 = f2bf(bf2f(Rg[c]) + inject * yg[c]);
        Rg[c] = r16;
        rounded = bf2f(r16);
        ss += rounded * rounded;
      }
      values[j] = rounded;
    }
    sm[lane] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
      if (lane < off) sm[lane] += sm[lane + off];
      __syncthreads();
    }
    float inv = rsqrtf(sm[0] / d + eps);
    float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 10; j++) {
      int c = lane + j * 256;
      if (c < d) {
        const uint16_t o = f2bf(values[j] * inv * wn[j]);
        og[c] = o;
        const float of = bf2f(o);
#pragma unroll
        for (int k = 0; k < 4; k++) a[k] += of * wr[k][j];
      }
    }
#pragma unroll
    for (int k = 0; k < 4; k++)
#pragma unroll
      for (int o = 16; o; o >>= 1) a[k] += __shfl_xor(a[k], o, 32);
    if ((lane & 31) == 0)
#pragma unroll
      for (int k = 0; k < 4; k++) red[lane >> 5][k] = a[k];
    __syncthreads();
    if (lane < 4) {
      float s = red[0][lane];
#pragma unroll
      for (int wv = 1; wv < 8; wv++) s += red[wv][lane];
      pout[((size_t)t * 4 + b) * 4 + lane] = s;
    }
  }
}

#include "../kv/kv_q8_test.inc"
#include "../kv/kv_nvfp4_test.inc"
#include "../kv/kv_fp16_test.inc"
#include "../cvec_test.inc"

int main() {
  test_kv_q8();
  test_kv_nvfp4();
  {
    GpuModel::SpecCostCal cost;
    float survival = 1.f;
    auto pick = [&](int d, float p, float floor) {
      return cost.greedy_decision(d, 7, p, survival, 2048, 0.9f, floor);
    };
    bool ok = pick(0, 0.1f, 0.f) == 1 && pick(0, 0.1f, 0.3f) == 0 &&
              pick(0, 0.3f, 0.3f) == 1 && pick(3, 0.29f, 0.3f) == 3 &&
              pick(1, 0.92f, 0.3f) == -1 && pick(6, 1.f, 0.3f) == 7;
    cost.on = true;
    cost.t_g = 16.f;
    std::fill_n(cost.cal_g, 50, 1.f);
    std::fill_n(cost.abar_g, 8, 1.f);
    ok &= pick(0, 0.1f, 0.3f) == 0 && pick(0, 0.9f, 0.3f) == -1;
    check("spec_greedy_floor", ok ? 0. : 1., 0.);
  }
  test_kv_fp16();
  test_cvec_apply();
  test_cvec_fused();
  test_cvec_fingerprint();
  {
    Tensor t;
    t.ndims = 2;
    t.dims[0] = 8192;
    t.dims[1] = 4096;
    t.dtype = 16;
    const char* proj = "layers.0.linear_attn.in_proj_qkv.weight";
    const char* mix = "layers.0.attn_hyper_connection.input_mix_weight_down.weight";
    auto eligible = [&](const char* name, bool device = true) {
      return GpuModel::dense_shadow_candidate(name, t, device);
    };
    bool ok = eligible(proj) && eligible(proj, false) && !eligible(mix) && !eligible(mix, false);
    t.dims[0]++;
    ok &= !eligible(proj);
    t.dims[0] = 640;
    t.dtype = 8;
    ok &= eligible("layers.1.self_attn.q_proj.weight") &&
          eligible("layers.2.mlp.shared_expert.up_proj.weight") && !eligible(proj, false) &&
          !eligible("mtp.layers.0.linear_attn.in_proj_qkv.weight");
    t.ndims = 3;
    ok &= !eligible(proj);
    t.ndims = 2;
    t.dtype = 0;
    ok &= !eligible(proj);
    check("dense_shadow_selection", ok ? 0 : 1, 0);
  }
  // ---- 1. k_rmsnorm_zc_grouped batched wrap (grid = 4*P, ngroups = 4) ----
  {
    const int P = 3, G = 4, N = 2560;
    std::vector<float> x(P * G * N), w(G * N);
    for (auto& v : x) v = frand();
    for (auto& v : w) v = frand();
    float *dx = dup(x), *dw = dup(w), *dy = dalloc(x.size());
    k_rmsnorm_zc_grouped<<<G * P, 1024>>>(dx, dw, dy, N, 1e-6f, G);
    std::vector<float> y = dget(dy, x.size()), ref(x.size());
    for (int t = 0; t < P * G; t++) {
      double ss = 0;
      for (int i = 0; i < N; i++) ss += (double)x[t * N + i] * x[t * N + i];
      float inv = 1.f / sqrtf((float)(ss / N) + 1e-6f);
      for (int i = 0; i < N; i++)
        ref[t * N + i] = x[t * N + i] * inv * (1.f + w[(t % G) * N + i]);
    }
    check("rmsnorm_zc_grouped_b", rel_diff(y, ref), 1e-5);
    TCK(hipFree(dx));
    TCK(hipFree(dw));
    TCK(hipFree(dy));
  }

  // HC down keeps FP32 through SiLU. Include a partial tile and guard row.
  {
    constexpr int P = 129, D = 2560, RB = 4 * D, GR = 320;
    std::mt19937 gen(731);
    auto input = [&](size_t n) {
      std::vector<uint16_t> v(n);
      for (auto& x : v) x = bf16_bits(std::uniform_real_distribution<float>(-0.1f, 0.1f)(gen));
      return dup(v);
    };
    auto rh = input(P * RB), w = input(GR * RB);
    constexpr int pad = GpuModel::kOprojPad, stride = RB + pad;
    std::vector<uint16_t> packed(P * RB), padded(P * stride, 0xa5a5);
    auto rhp = dup(padded), r0 = input(P * RB), r1 = input(P * RB);
    TCK(hipMemcpy(r1, r0, P * RB * 2, hipMemcpyDeviceToDevice));
    auto residual = input(P * D), inj = input(4 * RB);
    auto norm = dalloc(RB), gates = dalloc(P * 4);
    auto partial0 = dalloc(P * 16), partial1 = dalloc(P * 16);
    k_gr_scatter_norm_inj_bf16_v2<8, true, uint16_t, 5><<<4 * ((P + 7) / 8), 256>>>(
        gates, nullptr, r0, residual, norm, rh, inj, partial0, D, P, 1e-6f);
    launch_k_gr_scatter_norm_inj_bf16_v2_v1(4 * ((P + 1) / 2), 1, 1, 256, 0, gates,
        nullptr, r1, residual, norm, rhp, inj, partial1, D, P, 1e-6f, nullptr, nullptr, pad);
    TCK(hipMemcpy(packed.data(), rh, packed.size() * 2, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(padded.data(), rhp, padded.size() * 2, hipMemcpyDeviceToHost));
    bool exact = dget(partial0, P * 16) == dget(partial1, P * 16);
    for (int t = 0; t < P; t++)
      for (int j = 0; j < stride; j++)
        exact &= padded[t * stride + j] == (j < RB ? packed[t * RB + j] : 0xa5a5);
    check("hc_scatter_padded_exact", exact ? 0 : 1, 0);
    auto tmp = dalloc(P * GR);
    std::vector<uint16_t> ref((P + 1) * GR, 0xa5a5), got = ref;
    auto x0 = dup(ref), x1 = dup(got);
    const int grid = ((P + 63) / 64) * 2;
    k_gemm_wmma<64, 160, 2, 2, 2, 5, 64, 128><<<grid, 128>>>(rh, w, tmp, P, RB, GR, 1);
    k_silu_scale<<<(P * GR + 255) / 256, 256>>>(tmp, 0.25f, P * GR);
    k_f32_to_bf16_v4<<<(P * GR / 4 + 255) / 256, 256>>>(tmp, x0, GR, P, GR);
    launch_k_gemm_wmma_v1(grid, 1, 1, 128, 0, rhp, w, nullptr, P, RB, GR, 1,
                          nullptr, x1, nullptr, nullptr, stride, 0, 0, 0, 0, nullptr);
    TCK(hipMemcpy(ref.data(), x0, ref.size() * 2, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(got.data(), x1, got.size() * 2, hipMemcpyDeviceToHost));
    check("hc_down_silu_bf16_exact", ref == got ? 0 : 1, 0);

    // Full-tile specialization must retain the four-branch accumulation order.
    ref.resize(128 * D);
    got.resize(ref.size());
    auto y0 = dup(ref), y1 = dup(got);
    k_gemm_wmma<128, 128, 4, 2, 2, 4, 32, 256, 1, 3><<<RB / 128, 256>>>(
        x0, w, nullptr, 128, GR, RB, 2, rh, y0);
    k_gemm_wmma<128, 128, 4, 2, 2, 4, 32, 256, 1, 3, true><<<RB / 128, 256>>>(
        x1, w, nullptr, 128, GR, RB, 2, rhp, y1, nullptr, nullptr, 0, 0, 0, 0, 0, pad);
    TCK(hipMemcpy(ref.data(), y0, ref.size() * 2, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(got.data(), y1, got.size() * 2, hipMemcpyDeviceToHost));
    check("hc_up_full_bf16_exact", ref == got ? 0 : 1, 0);
    for (auto p : {rh, rhp, r0, r1, residual, inj, w, x0, x1, y0, y1}) TCK(hipFree(p));
    for (auto p : {tmp, norm, gates, partial0, partial1}) TCK(hipFree(p));
  }
  // ---- 1b. BF16 HC scatter+norm and mixed sigmoid combine ----
  {
    const int P = 3, G = 4, N = 2560;
    const float eps = 1e-6f;
    std::vector<uint16_t> R((size_t)P * G * N);
    std::vector<float> y((size_t)P * N), w((size_t)G * N), w4(P * G),
        gates((size_t)P * G * N);
    for (auto& v : R) v = bf16_bits(frand());
    std::vector<uint16_t> R0 = R;
    for (auto& v : y) v = frand() * 0.25f;
    for (auto& v : w) v = frand() * 0.25f;
    for (auto& v : w4) v = frand();
    for (auto& v : gates) v = frand();
    uint16_t *dR = dup(R), *dRh;
    TCK(hipMalloc(&dRh, R.size() * sizeof(uint16_t)));
    float *dy = dup(y), *dw = dup(w), *dw4 = dup(w4);
    k_gr_scatter_norm_b_hc_bf16<<<P * G, 256>>>(
        dw4, dR, dy, dw, dRh, N, G, P, eps);
    std::vector<uint16_t> Rgot(R.size()), Rhgot(R.size());
    TCK(hipMemcpy(Rgot.data(), dR, Rgot.size() * sizeof(uint16_t),
                  hipMemcpyDeviceToHost));
    TCK(hipMemcpy(Rhgot.data(), dRh, Rhgot.size() * sizeof(uint16_t),
                  hipMemcpyDeviceToHost));
    double rabs = 0, nhabs = 0;
    for (int t = 0; t < P; t++) {
      for (int b = 0; b < G; b++) {
        float inject = 2.f / (1.f + expf(-w4[t * G + b] * 0.25f));
        size_t base = ((size_t)t * G + b) * N;
        double ss = 0;
        for (int c = 0; c < N; c++) {
          float expected = bf16_round(bf16_value(R0[base + c]) +
                                      inject * y[(size_t)t * N + c]);
          rabs = std::max(rabs,
                          (double)fabs(bf16_value(Rgot[base + c]) - expected));
          float rv = bf16_value(Rgot[base + c]);
          ss += (double)rv * rv;
        }
        float inv = 1.f / sqrtf((float)(ss / N) + eps);
        for (int c = 0; c < N; c++) {
          float expected = bf16_round(bf16_value(Rgot[base + c]) * inv *
                                      (1.f + w[(size_t)b * N + c]));
          nhabs = std::max(nhabs,
                           (double)fabs(bf16_value(Rhgot[base + c]) - expected));
        }
      }
    }
    bool scatter_ok = rabs <= 8e-3 && nhabs <= 2e-2;
    printf("%-28s R_abs=%.3e norm_abs=%.3e %s\n", "gr_bf16_scatter_norm",
           rabs, nhabs, scatter_ok ? "PASS" : "FAIL");
    if (!scatter_ok) fails++;

    float* dg = dup(gates);
    float* dx = dalloc((size_t)P * N);
    uint16_t* dx16;
    TCK(hipMalloc(&dx16, (size_t)P * N * sizeof(uint16_t)));
    k_gr_combine_b_hc_bf16<<<P, 256>>>(dg, dRh, dx, N, G, P, dx16, N);
    std::vector<float> xgot = dget(dx, (size_t)P * N);
    std::vector<uint16_t> x16((size_t)P * N);
    TCK(hipMemcpy(x16.data(), dx16, x16.size() * sizeof(uint16_t),
                  hipMemcpyDeviceToHost));
    double xabs = 0;
    bool packed_exact = true;
    for (int t = 0; t < P; t++)
      for (int c = 0; c < N; c++) {
        float acc = 0.f;
        for (int b = 0; b < G; b++) {
          size_t ri = ((size_t)t * G + b) * N + c;
          float gate = gates[ri];
          acc += (1.f / (1.f + expf(-gate))) * bf16_value(Rhgot[ri]);
        }
        float expected = acc / G;
        size_t i = (size_t)t * N + c;
        xabs = std::max(xabs, (double)fabs(xgot[i] - expected));
        packed_exact &= x16[i] == bf16_bits(xgot[i]);
      }
    bool combine_ok = xabs <= 2e-5 && packed_exact;
    printf("%-28s x_abs=%.3e packed_exact=%d %s\n", "gr_bf16_combine", xabs,
           (int)packed_exact, combine_ok ? "PASS" : "FAIL");
    if (!combine_ok) fails++;
    // column split (verify P<=8 path): dim3(P,4), cspan=N/4 must be bit-exact
    {
      float* dx2 = dalloc((size_t)P * N);
      uint16_t* dx16b;
      TCK(hipMalloc(&dx16b, (size_t)P * N * sizeof(uint16_t)));
      TCK(hipMemset(dx2, 0xCD, (size_t)P * N * 4));
      TCK(hipMemset(dx16b, 0xAB, (size_t)P * N * 2));
      k_gr_combine_b_hc_bf16<<<dim3(P, 4), 256>>>(dg, dRh, dx2, N, G, P, dx16b,
                                                  N / 4);
      std::vector<float> xgot2 = dget(dx2, (size_t)P * N);
      std::vector<uint16_t> x16b((size_t)P * N);
      TCK(hipMemcpy(x16b.data(), dx16b, x16b.size() * sizeof(uint16_t),
                    hipMemcpyDeviceToHost));
      size_t mism = 0;
      for (size_t i = 0; i < (size_t)P * N; i++)
        mism += (xgot2[i] != xgot[i]) + (x16b[i] != x16[i]);
      bool cs_ok = mism == 0;
      printf("%-28s mismatches=%zu %s\n", "gr_combine_colsplit", mism,
             cs_ok ? "PASS" : "FAIL");
      if (!cs_ok) fails++;
      TCK(hipFree(dx2));
      TCK(hipFree(dx16b));
    }
    TCK(hipFree(dR));
    TCK(hipFree(dRh));
    TCK(hipFree(dy));
    TCK(hipFree(dw));
    TCK(hipFree(dw4));
    TCK(hipFree(dg));
    TCK(hipFree(dx));
    TCK(hipFree(dx16));
  }

  // ---- 1c. k_f32_gemv_mr (iproj P<=8 decode path): vs fp64 CPU ref ----
  {
    const int rows = 640, cols = 2560;
    std::vector<float> w((size_t)rows * cols), x4((size_t)4 * cols);
    for (auto& v : w) v = frand();
    for (auto& v : x4) v = frand();
    float* dw = dup(w);
    float* dx4 = dup(x4);
    float* dy4 = dalloc((size_t)4 * rows);
    float* dy1 = dalloc((size_t)rows);
    k_f32_gemv_mr<4><<<(rows + 15) / 16, 512>>>(dw, dx4, dy4, rows, cols);
    k_f32_gemv_mr<1><<<(rows + 15) / 16, 512>>>(dw, dx4, dy1, rows, cols);
    std::vector<float> y4 = dget(dy4, (size_t)4 * rows);
    std::vector<float> y1 = dget(dy1, rows);
    double mx = 0;
    size_t p1mism = 0;
    for (int p = 0; p < 4; p++)
      for (int r = 0; r < rows; r++) {
        double ref = 0;
        for (int k = 0; k < cols; k++)
          ref += (double)w[(size_t)r * cols + k] * x4[(size_t)p * cols + k];
        mx = std::max(mx, fabs(y4[(size_t)p * rows + r] - ref) /
                              std::max(1.0, fabs(ref)));
        if (p == 0 && y1[r] != y4[r]) p1mism++;
      }
    printf("%-28s p1_vs_p4row0_mism=%zu %s\n", "f32_gemv_mr_p1", p1mism,
           p1mism == 0 ? "PASS" : "FAIL");
    if (p1mism) fails++;
    check("f32_gemv_mr", mx, 1e-4);
    TCK(hipFree(dw));
    TCK(hipFree(dx4));
    TCK(hipFree(dy4));
    TCK(hipFree(dy1));
  }

  // ---- 1d. k_q8g32_gemv_brow_r (row-tiled HC down): bit-exact vs brow + timing ----
  {
    const uint64_t rows = 320, cols = 10240, gpr = cols / 32;
    std::vector<int8_t> hq(rows * cols);
    for (auto& v : hq) v = (int8_t)(rng() % 256);
    std::vector<__half> hs(rows * gpr);
    for (auto& v : hs) v = __float2half(0.5f + 0.5f * frand());
    std::vector<uint16_t> hx(4 * cols);
    for (auto& v : hx) v = bf16_bits(frand());
    int8_t* dq = dup(hq);
    __half* ds = dup(hs);
    uint16_t* dx = dup(hx);
    float* dy0 = dalloc(4 * rows);
    float* dy1 = dalloc(4 * rows);
    auto timeit = [&](auto fn) {
      hipEvent_t e0, e1;
      TCK(hipEventCreate(&e0));
      TCK(hipEventCreate(&e1));
      fn(); fn();
      TCK(hipEventRecord(e0));
      for (int i = 0; i < 30; i++) fn();
      TCK(hipEventRecord(e1));
      TCK(hipEventSynchronize(e1));
      float ms = 0;
      TCK(hipEventElapsedTime(&ms, e0, e1));
      TCK(hipEventDestroy(e0)); TCK(hipEventDestroy(e1));
      return ms * 1000.0 / 30;
    };
    // timing: does brow P=4 cost >> P=1? (weights constant, only x traffic grows)
    double t_b1 = timeit([&] { k_q8g32_gemv_brow<1, true, 128><<<(unsigned)rows, 128>>>(dq, ds, dx, dy0, rows, cols, cols); });
    double t_b4 = timeit([&] { k_q8g32_gemv_brow<4, true, 128><<<(unsigned)rows, 128>>>(dq, ds, dx, dy0, rows, cols, cols); });
    double t_r2 = timeit([&] { k_q8g32_gemv_brow_r<4, 128, 2><<<(unsigned)((rows + 1) / 2), 128>>>(dq, ds, dx, dy1, rows, cols, cols); });
    double t_r4 = timeit([&] { k_q8g32_gemv_brow_r<4, 128, 4><<<(unsigned)((rows + 3) / 4), 128>>>(dq, ds, dx, dy1, rows, cols, cols); });
    printf("%-28s brow_p1=%.1f brow_p4=%.1f tiled_r2=%.1f tiled_r4=%.1f us\n",
           "brow_r_timing", t_b1, t_b4, t_r2, t_r4);
    // bit-exactness, full + tail rows
    size_t mism = 0;
    for (uint64_t rr : {rows, rows - 1}) {
      TCK(hipMemset(dy1, 0xCD, 4 * rows * 4));
      k_q8g32_gemv_brow<4, true, 128><<<(unsigned)rr, 128>>>(dq, ds, dx, dy0, rr, cols, cols);
      k_q8g32_gemv_brow_r<4, 128, 4><<<(unsigned)((rr + 3) / 4), 128>>>(dq, ds, dx, dy1, rr, cols, cols);
      std::vector<float> y0 = dget(dy0, 4 * rows), y1 = dget(dy1, 4 * rows);
      for (uint64_t i = 0; i < 4 * rr; i++) mism += (y0[i] != y1[i]);
    }
    printf("%-28s mismatches=%zu %s\n", "brow_r_bitexact", mism,
           mism == 0 ? "PASS" : "FAIL");
    if (mism) fails++;
    TCK(hipFree(dq)); TCK(hipFree(ds)); TCK(hipFree(dx));
    TCK(hipFree(dy0)); TCK(hipFree(dy1));
  }

  // ---- 1d2. q8g32_g4 (dtype 25) repack, dequant bit-exactness, WMMA & row-invariance ----
  {
    const uint64_t rows = 256, cols = 2048, blocks = cols / 32;
    const size_t nbytes = (size_t)(rows * cols + rows * blocks * 2);
    std::vector<int8_t> hq(rows * cols);
    std::vector<__half> hs(rows * blocks);
    std::vector<float> hx(5 * cols);
    uint32_t st = 0x9e3779b9u;
    auto rnd = [&]() { st ^= st << 13; st ^= st >> 17; st ^= st << 5; return st; };
    for (auto& v : hq) v = (int8_t)((int)(rnd() % 255) - 127);
    for (auto& v : hs) v = __float2half(((float)(rnd() & 1023) / 1023.f - 0.5f) * 0.05f);
    for (auto& v : hx) v = ((float)(rnd() & 4095) / 4095.f - 0.5f) * 2.0f;

    int8_t* dq = nullptr;
    __half* ds = nullptr;
    uint8_t* dg4 = nullptr;
    uint16_t *dbf0 = nullptr, *dbf1 = nullptr;
    float *dx = nullptr, *dy1 = nullptr, *dy3 = nullptr, *dy5 = nullptr, *dysk = nullptr;
    TCK(hipMalloc(&dq, hq.size()));
    TCK(hipMalloc(&ds, hs.size() * 2));
    TCK(hipMalloc(&dg4, nbytes));
    TCK(hipMalloc(&dbf0, (size_t)rows * cols * 2));
    TCK(hipMalloc(&dbf1, (size_t)rows * cols * 2));
    TCK(hipMalloc(&dx, hx.size() * 4));
    TCK(hipMalloc(&dy1, rows * 4));
    TCK(hipMalloc(&dy3, 3 * rows * 4));
    TCK(hipMalloc(&dy5, 5 * rows * 4));
    TCK(hipMalloc(&dysk, 3 * rows * 4));
    TCK(hipMemcpy(dq, hq.data(), hq.size(), hipMemcpyHostToDevice));
    TCK(hipMemcpy(ds, hs.data(), hs.size() * 2, hipMemcpyHostToDevice));
    TCK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));

    q8g32_repack_g4_st(dq, ds, dg4, rows, cols, nullptr);
    const uint64_t tot = rows * blocks;
    k_dequant_q8g32_bf16<<<(unsigned)((tot + 255) / 256), 256>>>(dq, ds, dbf0, rows, cols);
    k_dequant_q8g32_g4_bf16<<<(unsigned)((tot + 255) / 256), 256>>>(dg4, dbf1, rows, cols);
    std::vector<uint16_t> bf0(rows * cols), bf1(rows * cols);
    TCK(hipMemcpy(bf0.data(), dbf0, bf0.size() * 2, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(bf1.data(), dbf1, bf1.size() * 2, hipMemcpyDeviceToHost));
    size_t deq_mism = 0;
    for (size_t i = 0; i < bf0.size(); ++i) deq_mism += (bf0[i] != bf1[i]);
    printf("%-28s mismatches=%zu %s\n", "q8g32_g4_deq_bitexact", deq_mism,
           deq_mism == 0 ? "PASS" : "FAIL");
    if (deq_mism) fails++;

    // The shadow must decode the repacked view, not the on-disk Q8 layout.
    WView packed{};
    packed.dtype = 25;
    packed.data = dg4;
    packed.rows = rows;
    packed.cols = cols;
    TCK(hipMemset(dbf1, 0, bf1.size() * 2));
    GpuModel::dpf_deq(packed, dbf1, nullptr);
    TCK(hipMemcpy(bf1.data(), dbf1, bf1.size() * 2, hipMemcpyDeviceToHost));
    check("dense_shadow_q8g32_g4_exact", bf0 == bf1 ? 0 : 1, 0);

    k_q8g32_g4_wmma<1, false, 4><<<(unsigned)(((rows >> 2) + 3) / 4), 128>>>(dg4, dx, dy1, rows, cols, cols);
    k_q8g32_g4_wmma<3, false, 4><<<(unsigned)(((rows >> 2) + 3) / 4), 128>>>(dg4, dx, dy3, rows, cols, cols);
    k_q8g32_g4_wmma<5, false, 4><<<(unsigned)(((rows >> 2) + 3) / 4), 128>>>(dg4, dx, dy5, rows, cols, cols);
    k_q8g32_g4_wmma_sk4<3, false><<<(unsigned)(rows >> 2), 128>>>(dg4, dx, dysk, rows, cols, cols);
    std::vector<float> y1 = dget(dy1, rows), y3 = dget(dy3, 3 * rows),
                       y5 = dget(dy5, 5 * rows), ysk = dget(dysk, 3 * rows);

    double max_err_p1 = 0.0, max_err_p3 = 0.0, max_err_sk = 0.0;
    size_t ri_mism = 0;
    for (uint64_t r = 0; r < rows; ++r) {
      for (int p = 0; p < 3; ++p) {
        double ref = 0.0;
        for (uint64_t b = 0; b < blocks; ++b) {
          double d = 0.0;
          for (int k = 0; k < 32; ++k) d += (double)hq[r * cols + b * 32 + k] * (double)hx[p * cols + b * 32 + k];
          ref += d * (double)__half2float(hs[r * blocks + b]);
        }
        if (p == 0) max_err_p1 = std::max(max_err_p1, std::abs(ref - (double)y1[r]));
        max_err_p3 = std::max(max_err_p3, std::abs(ref - (double)y3[p * rows + r]));
        max_err_sk = std::max(max_err_sk, std::abs(ref - (double)ysk[p * rows + r]));
        ri_mism += (y3[p * rows + r] != y5[p * rows + r]);
      }
    }
    const bool g4_ok = (max_err_p1 < 1e-3 && max_err_p3 < 5e-2 && max_err_sk < 5e-2 && ri_mism == 0);
    printf("%-28s p1=%.2e p3=%.2e sk4=%.2e ri_mism=%zu %s\n", "q8g32_g4_wmma_ri",
           max_err_p1, max_err_p3, max_err_sk, ri_mism, g4_ok ? "PASS" : "FAIL");
    if (!g4_ok) fails++;

    TCK(hipFree(dq)); TCK(hipFree(ds)); TCK(hipFree(dg4));
    TCK(hipFree(dbf0)); TCK(hipFree(dbf1));
    TCK(hipFree(dx)); TCK(hipFree(dy1)); TCK(hipFree(dy3)); TCK(hipFree(dy5)); TCK(hipFree(dysk));
  }

  // ---- 1e. P3-A d_vb device-base plumbing: scalar base vs device-mirrored ----
  // base must give bit-identical outputs (same value, read from *d_vb).
  {
    ensure_rope_tab(1e7, 64);
    const int P = 5;
    int* dvb;
    TCK(hipMalloc(&dvb, 4));
    auto bit_eq = [&](const char* name, const float* a, const float* b,
                      size_t n) {
      std::vector<float> va = dget(a, n), vb2 = dget(b, n);
      size_t mism = memcmp(va.data(), vb2.data(), n * 4) ? 1 : 0;
      printf("%-28s bit_mism=%zu %s\n", name, mism, mism ? "FAIL" : "PASS");
      if (mism) fails++;
    };
    for (int base : {0, 8191}) {  // 8191: base%4==3 exercises pool straddle
      TCK(hipMemcpy(dvb, &base, 4, hipMemcpyHostToDevice));
      char nm[64];
      // k_rope_cs
      float2 *cs0, *cs1;
      TCK(hipMalloc(&cs0, (size_t)P * 32 * sizeof(float2)));
      TCK(hipMalloc(&cs1, (size_t)P * 32 * sizeof(float2)));
      k_rope_cs<<<(P * 32 + 255) / 256, 256>>>(cs0, base, P);
      k_rope_cs<<<(P * 32 + 255) / 256, 256>>>(cs1, 0, P, dvb);
      snprintf(nm, sizeof nm, "vbase_rope_cs@%d", base);
      bit_eq(nm, (const float*)cs0, (const float*)cs1, (size_t)P * 64);
      // shared inputs for the indexer kernels
      std::vector<float> proj((size_t)P * 640), nrm(256), ring(4 * 128);
      for (auto& v : proj) v = frand();
      for (auto& v : nrm) v = frand() * 0.1f;
      for (auto& v : ring) v = frand();
      float *dp = dup(proj), *dn = dup(nrm), *dr = dup(ring);
      const int nb = (base + P) / 4, b0 = base / 4;
      // k_index_q
      float *q0 = dalloc((size_t)P * 512), *q1 = dalloc((size_t)P * 512);
      k_index_q<<<dim3(P, 4), 128>>>(dp, dn, q0, P, 1e-6f, 1e7, nullptr, base,
                                     cs0);
      k_index_q<<<dim3(P, 4), 128>>>(dp, dn, q1, P, 1e-6f, 1e7, nullptr, 0,
                                     cs0, nullptr, dvb);
      snprintf(nm, sizeof nm, "vbase_index_q@%d", base);
      bit_eq(nm, q0, q1, (size_t)P * 512);
      // k_index_pool
      float *k0 = dalloc((size_t)nb * 128), *k1 = dalloc((size_t)nb * 128);
      if (nb > b0) {
        k_index_pool<<<nb - b0, 128>>>(dp, dn, k0, 1e-6f, 1e7, base, dr, cs0);
        k_index_pool<<<nb - b0, 128>>>(dp, dn, k1, 1e-6f, 1e7, 0, dr, cs0,
                                       nullptr, dvb);
      }
      snprintf(nm, sizeof nm, "vbase_index_pool@%d", base);
      bit_eq(nm, k0, k1, (size_t)nb * 128);
      // k_index_ring
      float *r0 = dalloc(4 * 128), *r1 = dalloc(4 * 128);
      k_index_ring<<<min(P, 4), 128>>>(dp, r0, P, base);
      k_index_ring<<<min(P, 4), 128>>>(dp, r1, P, 0, dvb);
      snprintf(nm, sizeof nm, "vbase_index_ring@%d", base);
      bit_eq(nm, r0, r1, 4 * 128);
      // k_ple_conv_b / k_ple_ring_wr (n=256 miniature)
      const int n = 256;
      std::vector<float> Un((size_t)P * n), cw((size_t)n * 4), pring(9 * n);
      for (auto& v : Un) v = frand();
      for (auto& v : cw) v = frand() * 0.2f;
      for (auto& v : pring) v = frand();
      float *dU = dup(Un), *dcw = dup(cw);
      float *o0 = dalloc((size_t)P * n), *o1 = dalloc((size_t)P * n);
      float *pr0 = dup(pring), *pr1 = dup(pring);
      k_ple_conv_b<<<(P * n + 255) / 256, 256>>>(dU, dcw, o0, P, n, base, pr0);
      k_ple_conv_b<<<(P * n + 255) / 256, 256>>>(dU, dcw, o1, P, n, 0, pr0,
                                                 dvb);
      snprintf(nm, sizeof nm, "vbase_ple_conv_b@%d", base);
      bit_eq(nm, o0, o1, (size_t)P * n);
      k_ple_ring_wr<<<9, 256>>>(dU, pr0, P, n, base);
      k_ple_ring_wr<<<9, 256>>>(dU, pr1, P, n, 0, dvb);
      snprintf(nm, sizeof nm, "vbase_ple_ring_wr@%d", base);
      bit_eq(nm, pr0, pr1, (size_t)9 * n);
      TCK(hipFree(cs0)); TCK(hipFree(cs1));
      TCK(hipFree(dp)); TCK(hipFree(dn)); TCK(hipFree(dr));
      TCK(hipFree(q0)); TCK(hipFree(q1));
      TCK(hipFree(k0)); TCK(hipFree(k1));
      TCK(hipFree(r0)); TCK(hipFree(r1));
      TCK(hipFree(dU)); TCK(hipFree(dcw));
      TCK(hipFree(o0)); TCK(hipFree(o1));
      TCK(hipFree(pr0)); TCK(hipFree(pr1));
    }
    TCK(hipFree(dvb));
  }

  // ---- 1e2. P3-B graph-capture kernels: scalar base vs device *dvb, and the
  // paged device-side scatter kernels vs the host per-run loop. All bit-eq. ----
  {
    std::mt19937 rng(0x1e2);  // private stream: never disturb later tests
    auto frand = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); };
    const int P = 5, N = 512;
    int* dvb;
    TCK(hipMalloc(&dvb, 4));
    auto bit_eq = [&](const char* name, const void* a, const void* b,
                      size_t nbytes) {
      std::vector<char> va(nbytes), vb2(nbytes);
      TCK(hipMemcpy(va.data(), a, nbytes, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(vb2.data(), b, nbytes, hipMemcpyDeviceToHost));
      size_t mism = memcmp(va.data(), vb2.data(), nbytes) ? 1 : 0;
      printf("%-28s bit_mism=%zu %s\n", name, mism, mism ? "FAIL" : "PASS");
      if (mism) fails++;
    };
    for (int base : {0, 8189, 8191}) {  // 8189: base%4==1, union edges only
      TCK(hipMemcpy(dvb, &base, 4, hipMemcpyHostToDevice));
      char nm[64];
      const int rows = base + P;
      const int npg = (rows + KV_PAGE - 1) / KV_PAGE, prows = npg * KV_PAGE;
      std::vector<int> ptab(npg);
      for (int p = 0; p < npg; p++) ptab[p] = npg - 1 - p;  // reversed pages
      auto prow = [&](int t) {
        return ptab[t / KV_PAGE] * KV_PAGE + t % KV_PAGE;
      };
      int* dptab = dup(ptab);
      // shared source batch: P fp32 rows
      std::vector<float> src((size_t)P * N);
      for (auto& v : src) v = frand();
      float* dsrc = dup(src);
      // poison-filled outputs so untouched slots must match too
      std::vector<uint16_t> poi16((size_t)prows * N);
      for (auto& v : poi16) v = (uint16_t)rng();
      std::vector<float> poi32((size_t)prows * N);
      for (auto& v : poi32) v = frand();

      // k_f32_to_bf16_v4: scalar (offset out) vs dvb
      {
        uint16_t *o0 = dup(poi16), *o1 = dup(poi16);
        k_f32_to_bf16_v4<<<(P * 128 + 255) / 256, 256>>>(dsrc, o0 + (size_t)base * N, N, P, N);
        k_f32_to_bf16_v4<<<(P * 128 + 255) / 256, 256>>>(dsrc, o1, N, P, N, dvb);
        snprintf(nm, sizeof nm, "vbase_f2bf_v4@%d", base);
        bit_eq(nm, o0, o1, poi16.size() * 2);
        TCK(hipFree(o0)); TCK(hipFree(o1));
      }
      // k_f32_to_bf16_v4_bt: scalar vs dvb (unpaged)
      {
        const int nb = (rows + 3) / 4;
        std::vector<uint16_t> poib((size_t)(prows / 4) * 2 * 256 * 4);
        for (auto& v : poib) v = (uint16_t)rng();
        uint16_t *o0 = dup(poib), *o1 = dup(poib);
        const int nb0 = (base + P + 3) / 4 - base / 4;
        k_f32_to_bf16_v4_bt<<<(nb0 * N + 255) / 256, 256>>>(dsrc, o0, N, P, N, base);
        const int nbw = (P + 6) / 4 + 1;  // worst-case baked grid
        k_f32_to_bf16_v4_bt<<<(nbw * N + 255) / 256, 256>>>(dsrc, o1, N, P, N, 0, dvb);
        snprintf(nm, sizeof nm, "vbase_f2bf_v4_bt@%d", base);
        bit_eq(nm, o0, o1, poib.size() * 2);
        (void)nb;
        TCK(hipFree(o0)); TCK(hipFree(o1));
      }
      // paged scatters: device-side ptab+dvb vs host per-run emulation
      {
        uint16_t *o0 = dup(poi16), *o1 = dup(poi16);
        // reference: per-row scalar converts at the physical row
        for (int lr = 0; lr < P; lr++)
          k_f32_to_bf16_v4<<<(128 + 255) / 256, 256>>>(
              dsrc + (size_t)lr * N, o0 + (size_t)prow(base + lr) * N, N, 1, N);
        k_f32_to_bf16_v4_pd<<<(P * 128 + 255) / 256, 256>>>(dsrc, o1, dptab, P, N, dvb);
        snprintf(nm, sizeof nm, "vbase_f2bf_v4_pd@%d", base);
        bit_eq(nm, o0, o1, poi16.size() * 2);
        TCK(hipFree(o0)); TCK(hipFree(o1));
      }
      {
        float *o0 = dup(poi32), *o1 = dup(poi32);
        for (int lr = 0; lr < P; lr++)
          TCK(hipMemcpy(o0 + (size_t)prow(base + lr) * N, dsrc + (size_t)lr * N,
                        N * 4, hipMemcpyDeviceToDevice));
        k_kv_rows_store_pd<<<P, 128>>>(o1, dsrc, dptab, P, dvb);
        snprintf(nm, sizeof nm, "vbase_kv_rows_pd@%d", base);
        bit_eq(nm, o0, o1, poi32.size() * 4);
        TCK(hipFree(o0)); TCK(hipFree(o1));
      }
      {
        // paged bt: reference = production per-run loop on the host
        std::vector<uint16_t> poib((size_t)(prows / 4) * 2 * 256 * 4);
        for (auto& v : poib) v = (uint16_t)rng();
        uint16_t *o0 = dup(poib), *o1 = dup(poib);
        for (int lr = 0; lr < P; ) {
          const int pr0 = prow(base + lr);
          int n = 1;
          while (lr + n < P && prow(base + lr + n) == pr0 + n) n++;
          const int nb0 = (pr0 + n + 3) / 4 - pr0 / 4;
          k_f32_to_bf16_v4_bt<<<(nb0 * N + 255) / 256, 256>>>(
              dsrc + (size_t)lr * N, o0, N, n, N, pr0);
          lr += n;
        }
        const int nbw = (P + 6) / 4 + 1;
        k_f32_to_bf16_v4_bt_pd<<<(nbw * N + 255) / 256, 256>>>(dsrc, o1, dptab, P, N, dvb);
        snprintf(nm, sizeof nm, "vbase_f2bf_bt_pd@%d", base);
        bit_eq(nm, o0, o1, poib.size() * 2);
        TCK(hipFree(o0)); TCK(hipFree(o1));
      }
      // k_qsa_kprep<true>: scalar (kc offset by base) vs dvb
      {
        std::vector<float> kb((size_t)P * N), knw(256);
        std::vector<float2> cs((size_t)P * 32);
        for (auto& v : kb) v = frand();
        for (auto& v : knw) v = frand() * 0.1f;
        for (auto& v : cs) v = make_float2(frand(), frand());
        float *dkb = dup(kb), *dkn = dup(knw);
        float2* dcs = dup(cs);
        float *ko0 = dalloc((size_t)P * N), *ko1 = dalloc((size_t)P * N);
        uint16_t *kc0 = dup(poi16), *kc1 = dup(poi16);
        k_qsa_kprep<true><<<dim3(2, P), 256>>>(dkb, dkn, ko0, kc0 + (size_t)base * N,
                                               1e-6f, base, dcs);
        k_qsa_kprep<true><<<dim3(2, P), 256>>>(dkb, dkn, ko1, kc1, 1e-6f, base,
                                               dcs, dvb);
        snprintf(nm, sizeof nm, "vbase_kprep_out@%d", base);
        bit_eq(nm, ko0, ko1, (size_t)P * N * 4);
        snprintf(nm, sizeof nm, "vbase_kprep_kc@%d", base);
        bit_eq(nm, kc0, kc1, poi16.size() * 2);
        TCK(hipFree(dkb)); TCK(hipFree(dkn)); TCK(hipFree(dcs));
        TCK(hipFree(ko0)); TCK(hipFree(ko1)); TCK(hipFree(kc0)); TCK(hipFree(kc1));
      }
      // sparse attention kernels at this base (rows are batch-local, sel row 0)
      if (base >= 2051) {
        const int HQ = 24, HKV = 2, DH = 256;
        std::vector<float> q((size_t)P * HQ * DH);
        for (auto& v : q) v = frand();
        std::vector<int> sel((size_t)P * 512);
        for (int r = 0; r < P; r++)
          for (int i = 0; i < 512; i++) sel[(size_t)r * 512 + i] = i * 3;
        float* dq = dup(q);
        int* dsel = dup(sel);
        // fp32 KV
        std::vector<float> kf((size_t)rows * HKV * DH), vf(kf.size());
        for (auto& v : kf) v = frand();
        for (auto& v : vf) v = frand();
        float *dkf = dup(kf), *dvf = dup(vf);
        float *fo0 = dalloc((size_t)P * HQ * DH), *fo1 = dalloc((size_t)P * HQ * DH);
        k_qsa_flash<true, false, float><<<dim3(P, HKV), 128>>>(
            dq, dkf, dvf, fo0, P, DH, HKV, HQ, dsel, base, nullptr, nullptr,
            nullptr, base);
        k_qsa_flash<true, false, float><<<dim3(P, HKV), 128>>>(
            dq, dkf, dvf, fo1, P, DH, HKV, HQ, dsel, 0, nullptr, nullptr,
            nullptr, 0, nullptr, dvb);
        snprintf(nm, sizeof nm, "vbase_qsa_flash@%d", base);
        bit_eq(nm, fo0, fo1, (size_t)P * HQ * DH * 4);
        k_qsa_flash<true, true, float><<<dim3(P, HKV), 128>>>(
            dq, dkf, dvf, fo0, P, DH, HKV, HQ, dsel, base, nullptr, nullptr,
            nullptr, base);
        k_qsa_flash<true, true, float><<<dim3(P, HKV), 128>>>(
            dq, dkf, dvf, fo1, P, DH, HKV, HQ, dsel, 0, nullptr, nullptr,
            nullptr, 0, nullptr, dvb);
        snprintf(nm, sizeof nm, "vbase_qsa_flash_sv@%d", base);
        bit_eq(nm, fo0, fo1, (size_t)P * HQ * DH * 4);
        TCK(hipFree(dkf)); TCK(hipFree(dvf));
        // bf16 KV + transposed V, paged (reversed table)
        std::vector<uint16_t> kb((size_t)prows * HKV * DH, 0), vb(kb.size(), 0);
        std::vector<uint16_t> vct((size_t)(prows / 4) * HKV * DH * 4, 0);
        for (int t = 0; t < rows; t++) {
          const int pr = prow(t);
          for (int j = 0; j < HKV * DH; j++) {
            const uint16_t b = bf16_bits(frand());
            kb[(size_t)pr * HKV * DH + j] = b;
            vb[(size_t)pr * HKV * DH + j] = bf16_bits(frand());
            vct[((size_t)(pr / 4) * HKV * DH + j) * 4 + t % 4] = vb[(size_t)pr * HKV * DH + j];
          }
        }
        uint16_t *dkb = dup(kb), *dvb2 = dup(vb), *dvct = dup(vct);
        float *wo0 = dalloc((size_t)P * HQ * DH), *wo1 = dalloc((size_t)P * HQ * DH);
        k_qsa_wmma<true, true><<<dim3(P, HKV), 256>>>(dq, dkb, dvb2, dvct, wo0, P,
                                                      DH, HKV, HQ, dsel, base, base,
                                                      dptab);
        k_qsa_wmma<true, true><<<dim3(P, HKV), 256>>>(dq, dkb, dvb2, dvct, wo1, P,
                                                      DH, HKV, HQ, dsel, 0, 0, dptab,
                                                      dvb, 0);
        snprintf(nm, sizeof nm, "vbase_qsa_wmma@%d", base);
        bit_eq(nm, wo0, wo1, (size_t)P * HQ * DH * 4);
        // flash_bf16 (unpaged bf16 path)
        std::vector<uint16_t> kc16((size_t)rows * HKV * DH), vc16(kc16.size());
        for (int t = 0; t < rows; t++)
          for (int j = 0; j < HKV * DH; j++) {
            kc16[(size_t)t * HKV * DH + j] = kb[(size_t)prow(t) * HKV * DH + j];
            vc16[(size_t)t * HKV * DH + j] = vb[(size_t)prow(t) * HKV * DH + j];
          }
        uint16_t *dkc16 = dup(kc16), *dvc16 = dup(vc16);
        k_qsa_flash_bf16<uint16_t><<<dim3(P, HKV), 128>>>(dq, dkc16, dvc16, wo0, P,
                                                          DH, HKV, HQ, dsel, base,
                                                          base);
        k_qsa_flash_bf16<uint16_t><<<dim3(P, HKV), 128>>>(dq, dkc16, dvc16, wo1, P,
                                                          DH, HKV, HQ, dsel, 0, 0,
                                                          dvb);
        snprintf(nm, sizeof nm, "vbase_qsa_flash16@%d", base);
        bit_eq(nm, wo0, wo1, (size_t)P * HQ * DH * 4);
        // union: merge outputs + wmma_u + both ragged edges
        {
          const int ga = (base + 3) & ~3, ge = (base + P) & ~3;
          const int ng = (ge - ga) >> 2;
          int ngw = 0;
          for (int r = 0; r < 4; r++)
            ngw = std::max(ngw, (((r + P) & ~3) - ((r + 3) & ~3)) >> 2);
          uint32_t *ub0 = (uint32_t*)dalloc((size_t)ngw * QSA_UCAP + 4),
                   *ub1 = (uint32_t*)dalloc((size_t)ngw * QSA_UCAP + 4);
          uint16_t *um0 = (uint16_t*)dalloc((size_t)ngw * QSA_UCAP * 2 / 4 + 4),
                   *um1 = (uint16_t*)dalloc((size_t)ngw * QSA_UCAP * 2 / 4 + 4);
          int *uc0 = (int*)dalloc(ngw + 1), *uc1 = (int*)dalloc(ngw + 1);
          if (ng > 0)
            k_qsa_union_merge<<<ng, 128>>>(dsel, ga, ub0, um0, uc0, QSA_UCAP, base);
          if (ngw > 0)
            k_qsa_union_merge<<<ngw, 128>>>(dsel, 0, ub1, um1, uc1, QSA_UCAP, 0, P, dvb);
          snprintf(nm, sizeof nm, "vbase_union_merge@%d", base);
          bit_eq(nm, ub0, ub1, (size_t)ngw * QSA_UCAP * 4);
          snprintf(nm, sizeof nm, "vbase_union_mask@%d", base);
          bit_eq(nm, um0, um1, (size_t)ngw * QSA_UCAP * 2);
          snprintf(nm, sizeof nm, "vbase_union_cnt@%d", base);
          bit_eq(nm, uc0, uc1, (size_t)ngw * 4);
          if (ng > 0)
            k_qsa_wmma_u<true><<<dim3(ng, HKV), 256>>>(dq, dkb, dvct, wo0, DH, HKV,
                                                       HQ, ub0, um0, uc0, QSA_UCAP,
                                                       ga, base, dptab);
          if (ngw > 0)
            k_qsa_wmma_u<true><<<dim3(ngw, HKV), 256>>>(dq, dkb, dvct, wo1, DH, HKV,
                                                        HQ, ub1, um1, uc1, QSA_UCAP,
                                                        0, 0, dptab, P, dvb);
          snprintf(nm, sizeof nm, "vbase_wmma_u@%d", base);
          bit_eq(nm, wo0, wo1, (size_t)P * HQ * DH * 4);
          // edges: scalar explicit vs dvb edge kinds (grids baked at 3)
          const int ln = std::min(ga, base + P) - base;   // left tokens
          const int rn = base + P - std::max(ge, ga);     // right tokens
          if (ln > 0)
            k_qsa_wmma<true, true><<<dim3(ln, HKV), 256>>>(dq, dkb, dvb2, dvct, wo0,
                                                           P, DH, HKV, HQ, dsel,
                                                           base, base, dptab);
          if (rn > 0)
            k_qsa_wmma<true, true><<<dim3(rn, HKV), 256>>>(
                dq, dkb, dvb2, dvct, wo0, P, DH, HKV, HQ,
                dsel + (size_t)(ge - base) * 512, ge, base, dptab);
          k_qsa_wmma<true, true><<<dim3(3, HKV), 256>>>(dq, dkb, dvb2, dvct, wo1, P,
                                                        DH, HKV, HQ, dsel, 0, 0,
                                                        dptab, dvb, 2);
          k_qsa_wmma<true, true><<<dim3(3, HKV), 256>>>(dq, dkb, dvb2, dvct, wo1, P,
                                                        DH, HKV, HQ, dsel, 0, 0,
                                                        dptab, dvb, 1);
          snprintf(nm, sizeof nm, "vbase_wmma_edges@%d", base);
          bit_eq(nm, wo0, wo1, (size_t)P * HQ * DH * 4);
          TCK(hipFree(ub0)); TCK(hipFree(ub1)); TCK(hipFree(um0)); TCK(hipFree(um1));
          TCK(hipFree(uc0)); TCK(hipFree(uc1));
        }
        TCK(hipFree(dq)); TCK(hipFree(dsel));
        TCK(hipFree(dkb)); TCK(hipFree(dvb2)); TCK(hipFree(dvct));
        TCK(hipFree(dkc16)); TCK(hipFree(dvc16));
        TCK(hipFree(wo0)); TCK(hipFree(wo1));
        TCK(hipFree(fo0)); TCK(hipFree(fo1));
      }
      TCK(hipFree(dptab));
      TCK(hipFree(dsrc));
    }
    TCK(hipFree(dvb));
  }

  // ---- 1f. k_moe_sort_slots + k_q4cp_gemv_gg slot_order: 纯调度排列逐 bit ----
  {
    const int P = 5, k = 10, E = 32;  // E 小 → 强制大量重复专家
    // 独立随机源：不消耗共享 rng，否则其后所有测试的输入整体错位
    // （gr_combine_b 等按相对误差判定的测试会撞上抵消点而误报）。
    std::mt19937 rng(0x1f);
    auto frand = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); };
    const int n = P * k;
    std::vector<int> ids(P * 16, 0);
    for (int t = 0; t < P; t++)
      for (int s = 0; s < k; s++) ids[t * 16 + s] = rng() % E;
    int* dids = dup(ids);
    int* dord;
    TCK(hipMalloc(&dord, 256 * 4));
    k_moe_sort_slots<<<1, 128>>>(dids, P, k, 16, dord);
    std::vector<int> ord(n);
    TCK(hipMemcpy(ord.data(), dord, n * 4, hipMemcpyDeviceToHost));
    // 合法性：[0,n) 的排列 + 按 (expert, slot) 升序 + 确实打乱了顺序
    std::vector<char> seen(n, 0);
    int moved = 0;
    bool ok = true;
    for (int i = 0; i < n; i++) {
      if (ord[i] < 0 || ord[i] >= n || seen[ord[i]]) ok = false;
      else seen[ord[i]] = 1;
      if (ord[i] != i) moved++;
      if (i) {
        int e0 = ids[(ord[i - 1] / k) * 16 + ord[i - 1] % k];
        int e1 = ids[(ord[i] / k) * 16 + ord[i] % k];
        if (e0 > e1 || (e0 == e1 && ord[i - 1] > ord[i])) ok = false;
      }
    }
    printf("%-28s perm_ok=%d moved=%d %s\n", "moe_sort_slots", (int)ok, moved,
           ok && moved > 0 ? "PASS" : "FAIL");
    if (!ok || moved == 0) fails++;
    // gg 带 slot_order vs 不带：逐 bit
    const uint64_t rows_per = 8, cols = 1024, gpr = cols / 32;
    std::vector<uint8_t> codes((size_t)E * rows_per * cols / 2);
    for (auto& v : codes) v = (uint8_t)rng();
    std::vector<uint8_t> scales((size_t)E * rows_per * gpr * 2);
    __half* sh = (__half*)scales.data();
    for (size_t i = 0; i < (size_t)E * rows_per * gpr; i++)
      sh[i] = __float2half(0.01f + 0.005f * frand());
    std::vector<float> cb(16), x((size_t)P * cols);
    for (auto& v : cb) v = frand();
    for (auto& v : x) v = frand();
    uint8_t* dc = dup(codes);
    uint8_t* dsc = dup(scales);
    float *dcb = dup(cb), *dx = dup(x);
    float *y0 = dalloc((size_t)n * rows_per), *y1 = dalloc((size_t)n * rows_per);
    uint64_t pairs = (uint64_t)n * ((rows_per + 1) / 2);
    k_q4cp_gemv_gg<<<(unsigned)((pairs + 15) / 16), 512>>>(
        dc, dsc, dcb, dx, y0, dids, rows_per, cols, gpr * 2, n, cols, 16, k);
    k_q4cp_gemv_gg<<<(unsigned)((pairs + 15) / 16), 512>>>(
        dc, dsc, dcb, dx, y1, dids, rows_per, cols, gpr * 2, n, cols, 16, k,
        dord);
    std::vector<float> va = dget(y0, (size_t)n * rows_per),
                       vb2 = dget(y1, (size_t)n * rows_per);
    size_t mism = memcmp(va.data(), vb2.data(), va.size() * 4) ? 1 : 0;
    printf("%-28s bit_mism=%zu %s\n", "gg_slot_order", mism,
           mism ? "FAIL" : "PASS");
    if (mism) fails++;
    TCK(hipFree(dids)); TCK(hipFree(dord));
    TCK(hipFree(dc)); TCK(hipFree(dsc)); TCK(hipFree(dcb)); TCK(hipFree(dx));
    TCK(hipFree(y0)); TCK(hipFree(y1));
  }

  // ---- 1g. 行不变性审计（D0-M4，HANDOFF-CONCURRENCY §6.3）----
  // D2 合批 verify 把多序列拼成 R 行：按行合批的 kernel 必须对"同一批行在
  // P=R 与 P=P_s 下"逐 bit 一致（y 布局都是 [P, N]，前 Ps*N 个 float 即前
  // Ps 行）。独立 RNG（0x4d），不消耗共享 rng。
  {
    std::mt19937 rng(0x4d);
    auto frand = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); };
    auto bf16b = [&](float f) { return bf16_bits(f); };

    // 通用 family 审计：runP(P, dy) 启动该 kernel 的 P 模板实例；
    // 先跑 R=8 作基准，再与 Ps ∈ {1,3,5} 比前缀 Ps*N。
    auto audit = [&](const char* name, int N, auto runP, float* dy) {
      std::vector<float> yR((size_t)8 * N);
      runP(8, dy);
      TCK(hipMemcpy(yR.data(), dy, (size_t)8 * N * 4, hipMemcpyDeviceToHost));
      size_t m = 0;
      for (int Ps : {1, 3, 5}) {
        runP(Ps, dy);
        std::vector<float> yS = dget(dy, (size_t)Ps * N);
        for (size_t i = 0; i < (size_t)Ps * N; i++) m += (yR[i] != yS[i]);
      }
      printf("ri_%-23s mism=%zu %s\n", name, m, m ? "FAIL" : "PASS");
      if (m) fails++;
    };

    // ri_q4cp_mr：q4cp 稠密 GEMV（P<=8 档），float x 与 bf16 x 两条路
    for (int xbf = 0; xbf <= 1; xbf++) {
      const uint64_t rows = 128, cols = 1024, ss = (cols / 32) * 2;
      std::vector<uint8_t> w(64 + rows * cols / 2 + rows * ss);
      std::vector<float> cb(16);
      for (auto& v : cb) v = frand() * 2.f;
      memcpy(w.data(), cb.data(), 64);
      for (uint64_t i = 0; i < rows * cols / 2; i++) w[64 + i] = (uint8_t)rng();
      __half* hs = (__half*)(w.data() + 64 + rows * cols / 2);
      for (uint64_t i = 0; i < rows * cols / 32; i++)
        hs[i] = __float2half(0.01f + 0.005f * frand());
      std::vector<float> xf(8 * cols);
      for (auto& v : xf) v = frand();
      std::vector<uint16_t> xb(8 * cols);
      for (size_t i = 0; i < xb.size(); i++) xb[i] = bf16b(xf[i]);
      uint8_t* dw = dup(w);
      float* dxf = dup(xf);
      uint16_t* dxb = dup(xb);
      float* dy = dalloc((size_t)8 * rows);
      const unsigned blocks = (unsigned)((rows + 31) / 32);
      auto runP = [&](int P, float* y) {
        auto run = [&](auto Pc) {
          constexpr int PP = decltype(Pc)::value;
          if (xbf)
            k_q4cp_gemv_mr<PP, true><<<blocks, 512>>>(
                dw + 64, dw + 64 + rows * cols / 2, (const float*)dw, dxb, y,
                rows, cols, ss, cols);
          else
            k_q4cp_gemv_mr<PP, false><<<blocks, 512>>>(
                dw + 64, dw + 64 + rows * cols / 2, (const float*)dw, dxf, y,
                rows, cols, ss, cols);
        };
        switch (P) {
          case 1: run(std::integral_constant<int, 1>{}); break;
          case 2: run(std::integral_constant<int, 2>{}); break;
          case 3: run(std::integral_constant<int, 3>{}); break;
          case 4: run(std::integral_constant<int, 4>{}); break;
          case 5: run(std::integral_constant<int, 5>{}); break;
          case 6: run(std::integral_constant<int, 6>{}); break;
          case 7: run(std::integral_constant<int, 7>{}); break;
          case 8: run(std::integral_constant<int, 8>{}); break;
        }
      };
      audit(xbf ? "q4cp_mr_bx" : "q4cp_mr", (int)rows, runP, dy);
      TCK(hipFree(dw)); TCK(hipFree(dxf)); TCK(hipFree(dxb)); TCK(hipFree(dy));
    }

    // ri_bf16_mr / ri_bf16_row_mp（_bx）：bf16 稠密 GEMV 两条路径
    for (int kind = 0; kind < 3; kind++) {  // 0=mr 1=row_mp 2=row_mp bf16x
      const uint64_t rows = kind ? 48 : 64, cols = kind ? 2560 : 2048;
      std::vector<uint16_t> w(rows * cols);
      for (auto& v : w) v = bf16b(frand());
      std::vector<float> xf(8 * cols);
      for (auto& v : xf) v = frand();
      std::vector<uint16_t> xb(8 * cols);
      for (size_t i = 0; i < xb.size(); i++) xb[i] = bf16b(xf[i]);
      uint16_t* dw = dup(w);
      float* dxf = dup(xf);
      uint16_t* dxb = dup(xb);
      float* dy = dalloc((size_t)8 * rows);
      const unsigned blocks = (unsigned)((rows + 31) / 32);
      auto runP = [&](int P, float* y) {
        auto run = [&](auto Pc) {
          constexpr int PP = decltype(Pc)::value;
          if (kind == 0)
            k_bf16_gemv_mr<PP><<<blocks, 512>>>(dw, dxf, y, rows, cols, cols);
          else if (kind == 1)
            k_bf16_gemv_row_mp<PP, false><<<(unsigned)rows, 256>>>(dw, dxf, y,
                                                                   rows, cols,
                                                                   cols);
          else
            k_bf16_gemv_row_mp<PP, true><<<(unsigned)rows, 256>>>(dw, dxb, y,
                                                                  rows, cols,
                                                                  cols);
        };
        switch (P) {
          case 1: run(std::integral_constant<int, 1>{}); break;
          case 2: run(std::integral_constant<int, 2>{}); break;
          case 3: run(std::integral_constant<int, 3>{}); break;
          case 4: run(std::integral_constant<int, 4>{}); break;
          case 5: run(std::integral_constant<int, 5>{}); break;
          case 6: run(std::integral_constant<int, 6>{}); break;
          case 7: run(std::integral_constant<int, 7>{}); break;
          case 8: run(std::integral_constant<int, 8>{}); break;
        }
      };
      audit(kind == 0 ? "bf16_mr" : (kind == 1 ? "bf16_row_mp" : "bf16_row_mp_bx"),
            (int)rows, runP, dy);
      TCK(hipFree(dw)); TCK(hipFree(dxf)); TCK(hipFree(dxb)); TCK(hipFree(dy));
    }

    // ri_q8g64_mr：q8g64 稠密（float x）
    {
      const uint64_t rows = 64, cols = 1024;
      const uint64_t stride = cols + cols / 64 * 4;
      std::vector<uint8_t> w(rows * stride);
      for (uint64_t r = 0; r < rows; r++) {
        uint8_t* rp = w.data() + r * stride;
        for (uint64_t i = 0; i < cols; i++) rp[i] = (uint8_t)rng();
        for (uint64_t g = 0; g < cols / 64; g++) {
          __half* sm = (__half*)(rp + cols + g * 4);
          sm[0] = __float2half(0.01f + 0.005f * frand());
          sm[1] = __float2half(0.5f * frand());
        }
      }
      std::vector<float> xf(8 * cols);
      for (auto& v : xf) v = frand();
      uint8_t* dw = dup(w);
      float* dxf = dup(xf);
      float* dy = dalloc((size_t)8 * rows);
      const unsigned blocks = (unsigned)((rows + 31) / 32);
      auto runP = [&](int P, float* y) {
        auto run = [&](auto Pc) {
          constexpr int PP = decltype(Pc)::value;
          k_q8g64_gemv_mr<PP, false><<<blocks, 512>>>(dw, dxf, y, rows, cols,
                                                      cols);
        };
        switch (P) {
          case 1: run(std::integral_constant<int, 1>{}); break;
          case 2: run(std::integral_constant<int, 2>{}); break;
          case 3: run(std::integral_constant<int, 3>{}); break;
          case 4: run(std::integral_constant<int, 4>{}); break;
          case 5: run(std::integral_constant<int, 5>{}); break;
          case 6: run(std::integral_constant<int, 6>{}); break;
          case 7: run(std::integral_constant<int, 7>{}); break;
          case 8: run(std::integral_constant<int, 8>{}); break;
        }
      };
      audit("q8g64_mr", (int)rows, runP, dy);
      TCK(hipFree(dw)); TCK(hipFree(dxf)); TCK(hipFree(dy));
    }

    // ri_q8g32_multi（HQ 主路径 dtype8，lpr=16 档）/ ri_q8g32_brow_r（bf16 x、
    // 长行少行档）
    for (int kind = 0; kind < 2; kind++) {
      const uint64_t rows = kind ? 320 : 64, cols = kind ? 6144 : 2560;
      std::vector<int8_t> q(rows * cols);
      for (auto& v : q) v = (int8_t)rng();
      std::vector<__half> s(rows * (cols / 32));
      for (auto& v : s) v = __float2half(0.01f + 0.005f * frand());
      std::vector<float> xf(8 * cols);
      for (auto& v : xf) v = frand();
      std::vector<uint16_t> xb(8 * cols);
      for (size_t i = 0; i < xb.size(); i++) xb[i] = bf16b(xf[i]);
      int8_t* dq = dup(q);
      __half* ds = dup(s);
      float* dxf = dup(xf);
      uint16_t* dxb = dup(xb);
      float* dy = dalloc((size_t)8 * rows);
      auto runP = [&](int P, float* y) {
        auto run = [&](auto Pc) {
          constexpr int PP = decltype(Pc)::value;
          if (kind == 0)
            q8g32_gemv_multi<PP, false, 16, 256>(dq, ds, dxf, y, rows, cols,
                                                 cols, (hipStream_t)0);
          else
            k_q8g32_gemv_brow_r<PP, 128, 4>
                <<<(unsigned)((rows + 3) / 4), 128>>>(dq, ds, dxb, y, rows,
                                                      cols, cols);
        };
        switch (P) {
          case 1: run(std::integral_constant<int, 1>{}); break;
          case 2: run(std::integral_constant<int, 2>{}); break;
          case 3: run(std::integral_constant<int, 3>{}); break;
          case 4: run(std::integral_constant<int, 4>{}); break;
          case 5: run(std::integral_constant<int, 5>{}); break;
          case 6: run(std::integral_constant<int, 6>{}); break;
          case 7: run(std::integral_constant<int, 7>{}); break;
          case 8: run(std::integral_constant<int, 8>{}); break;
        }
      };
      audit(kind == 0 ? "q8g32_multi" : "q8g32_brow_r", (int)rows, runP, dy);
      TCK(hipFree(dq)); TCK(hipFree(ds)); TCK(hipFree(dxf)); TCK(hipFree(dxb));
      TCK(hipFree(dy));
    }

    // ri_f32_gemv_mr：iproj GEMV（QWENOX_IPROJ_GEMV 默认开的路径）
    {
      const uint64_t rows = 640, cols = 2560;
      std::vector<float> w(rows * cols);
      for (auto& v : w) v = frand();
      std::vector<float> xf(8 * cols);
      for (auto& v : xf) v = frand();
      float* dw = dup(w);
      float* dxf = dup(xf);
      float* dy = dalloc((size_t)8 * rows);
      const unsigned blocks = (unsigned)((rows + 15) / 16);
      auto runP = [&](int P, float* y) {
        auto run = [&](auto Pc) {
          constexpr int PP = decltype(Pc)::value;
          k_f32_gemv_mr<PP><<<blocks, 512>>>(dw, dxf, y, rows, cols);
        };
        switch (P) {
          case 1: run(std::integral_constant<int, 1>{}); break;
          case 2: run(std::integral_constant<int, 2>{}); break;
          case 3: run(std::integral_constant<int, 3>{}); break;
          case 4: run(std::integral_constant<int, 4>{}); break;
          case 5: run(std::integral_constant<int, 5>{}); break;
          case 6: run(std::integral_constant<int, 6>{}); break;
          case 7: run(std::integral_constant<int, 7>{}); break;
          case 8: run(std::integral_constant<int, 8>{}); break;
        }
      };
      audit("f32_gemv_mr", (int)rows, runP, dy);
      TCK(hipFree(dw)); TCK(hipFree(dxf)); TCK(hipFree(dy));
    }

    // ri_moe_gg / ri_moe_gd_topk：MoE 槽数（nslots=P*k）不变性
    {
      const int k = 10, E = 32;
      const uint64_t rows_per = 8, cols = 1024, gpr = cols / 32;
      std::vector<uint8_t> codes((size_t)E * rows_per * cols / 2);
      for (auto& v : codes) v = (uint8_t)rng();
      std::vector<uint8_t> scales((size_t)E * rows_per * gpr * 2);
      __half* sh = (__half*)scales.data();
      for (size_t i = 0; i < (size_t)E * rows_per * gpr; i++)
        sh[i] = __float2half(0.01f + 0.005f * frand());
      std::vector<float> cb(16);
      for (auto& v : cb) v = frand();
      const int Pmax = 8;
      std::vector<int> ids(Pmax * 16);
      for (int t = 0; t < Pmax; t++)
        for (int s = 0; s < k; s++) ids[t * 16 + s] = (int)(rng() % E);
      std::vector<float> x((size_t)Pmax * k * cols);
      for (auto& v : x) v = frand();
      std::vector<float> ws(Pmax * 16);
      for (auto& v : ws) v = frand() + 1.1f;
      uint8_t* dc = dup(codes);
      uint8_t* dsc = dup(scales);
      float* dcb = dup(cb);
      float* dx = dup(x);
      int* dids = dup(ids);
      float* dws = dup(ws);
      float* dy = dalloc((size_t)Pmax * k * rows_per);
      size_t m = 0;
      {  // gg：槽 = gw/pairs_per_slot，槽内行对与总数无关
        uint64_t pairs = (uint64_t)Pmax * k * ((rows_per + 1) / 2);
        k_q4cp_gemv_gg<<<(unsigned)((pairs + 15) / 16), 512>>>(
            dc, dsc, dcb, dx, dy, dids, rows_per, cols, gpr * 2, Pmax * k,
            cols, 16, k);
        std::vector<float> yR = dget(dy, (size_t)Pmax * k * rows_per);
        for (int Ps : {1, 3, 5}) {
          uint64_t ps = (uint64_t)Ps * k * ((rows_per + 1) / 2);
          k_q4cp_gemv_gg<<<(unsigned)((ps + 15) / 16), 512>>>(
              dc, dsc, dcb, dx, dy, dids, rows_per, cols, gpr * 2, Ps * k,
              cols, 16, k);
          std::vector<float> yS = dget(dy, (size_t)Ps * k * rows_per);
          for (size_t i = 0; i < yS.size(); i++) m += (yR[i] != yS[i]);
        }
        printf("ri_%-23s mism=%zu %s\n", "moe_gg", m, m ? "FAIL" : "PASS");
        if (m) fails++;
      }
      m = 0;
      {  // gd_topk_h16<10>：每 token 独立，y [P, rows_per]
        uint64_t rp = (rows_per + 1) / 2;
        k_q4cp_gemv_gd_topk_h16<10><<<(unsigned)((Pmax * rp + 3) / 4), 128>>>(
            dc, dsc, dcb, dx, dy, dids, dws, rows_per, cols, gpr * 2, cols,
            Pmax, 16, rows_per);
        std::vector<float> yR = dget(dy, (size_t)Pmax * rows_per);
        for (int Ps : {1, 3, 5}) {
          k_q4cp_gemv_gd_topk_h16<10><<<(unsigned)((Ps * rp + 3) / 4), 128>>>(
              dc, dsc, dcb, dx, dy, dids, dws, rows_per, cols, gpr * 2, cols,
              Ps, 16, rows_per);
          std::vector<float> yS = dget(dy, (size_t)Ps * rows_per);
          for (size_t i = 0; i < yS.size(); i++) m += (yR[i] != yS[i]);
        }
        printf("ri_%-23s mism=%zu %s\n", "moe_gd_topk", m, m ? "FAIL" : "PASS");
        if (m) fails++;
      }
      TCK(hipFree(dc)); TCK(hipFree(dsc)); TCK(hipFree(dcb)); TCK(hipFree(dx));
      TCK(hipFree(dids)); TCK(hipFree(dws)); TCK(hipFree(dy));
    }

    // ri_argmax2：两段 argmax 的行不变性
    {
      const int n = 24832, R = 8;
      std::vector<float> x((size_t)R * n);
      for (auto& v : x) v = frand();
      float* dx = dup(x);
      unsigned long long* dcand;
      TCK(hipMalloc(&dcand, (size_t)R * 40 * 8));
      int* dout;
      TCK(hipMalloc(&dout, R * 4));
      k_argmax_p1<<<dim3(40, R), 256>>>(dx, n, dcand);
      k_argmax_p2<<<dim3(1, R), 32>>>(dcand, 40, dout);
      std::vector<int> oR(R);
      TCK(hipMemcpy(oR.data(), dout, R * 4, hipMemcpyDeviceToHost));
      size_t m = 0;
      for (int Ps : {1, 3, 5}) {
        k_argmax_p1<<<dim3(40, Ps), 256>>>(dx, n, dcand);
        k_argmax_p2<<<dim3(1, Ps), 32>>>(dcand, 40, dout);
        std::vector<int> oS(Ps);
        TCK(hipMemcpy(oS.data(), dout, Ps * 4, hipMemcpyDeviceToHost));
        for (int i = 0; i < Ps; i++) m += (oR[i] != oS[i]);
      }
      printf("ri_%-23s mism=%zu %s\n", "argmax2", m, m ? "FAIL" : "PASS");
      if (m) fails++;
      TCK(hipFree(dx)); TCK(hipFree(dcand)); TCK(hipFree(dout));
    }

    // ri_moe_reduce / ri_moe_reduce_fast：累加顺序固定 0..k-1，P 行不变
    for (int fast = 0; fast <= 1; fast++) {
      const int k = 10, D = 64, R = 8;
      std::vector<float> pairs((size_t)R * k * D);
      for (auto& v : pairs) v = frand();
      std::vector<int> pids(R * k);
      for (int t = 0; t < R; t++)
        for (int s = 0; s < k; s++) pids[t * k + s] = t * k + (s * 7 + 3) % k;
      float* dp = dup(pairs);
      int* dpi = dup(pids);
      float* dout = dalloc((size_t)R * D);
      std::vector<float> oR((size_t)R * D);
      if (fast)
        k_moe_reduce_fast<10><<<dim3(1, R), 256>>>(dp, dpi, dout, R, D);
      else
        k_moe_reduce<<<(R * D + 255) / 256, 256>>>(dp, dpi, dout, R, k, D);
      TCK(hipMemcpy(oR.data(), dout, (size_t)R * D * 4, hipMemcpyDeviceToHost));
      size_t m = 0;
      for (int Ps : {1, 3, 5}) {
        if (fast)
          k_moe_reduce_fast<10><<<dim3(1, Ps), 256>>>(dp, dpi, dout, Ps, D);
        else
          k_moe_reduce<<<(Ps * D + 255) / 256, 256>>>(dp, dpi, dout, Ps, k, D);
        std::vector<float> oS = dget(dout, (size_t)Ps * D);
        for (size_t i = 0; i < oS.size(); i++) m += (oR[i] != oS[i]);
      }
      printf("ri_%-23s mism=%zu %s\n", fast ? "moe_reduce_fast" : "moe_reduce",
             m, m ? "FAIL" : "PASS");
      if (m) fails++;
      TCK(hipFree(dp)); TCK(hipFree(dpi)); TCK(hipFree(dout));
    }
  }

  // ---- 1h. gemv_multi 全 P 行不变性（D2-S1b）--------------------------------
  // 性质：同一 x 行内容，在批 P=1..48 的任意行位 / 分块下，y 行必须逐位
  // 相同。参考 = 每行单独跑 P=1；P=2..48 全量逐位比对（P>8 走 le8 的 8 行
  // 分块，顺带锁定分块路径；S3b 把 PMAX 锁到 gemvmr_maxp 上限 48）。覆盖生产 v2 的 ht 全形状族（ks 分裂 / tpc
  // 分级）与 q6g64 的 LPR=8 / LPR=32 / split-K 门控（C>=4096 && R<=2048）
  // 分支；q4cp / q8g32 / bf16-rowfast 抽查分块路径。
  {
    std::mt19937 rng(0x51b);
    auto frand = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); };
    if (!g_ht_zs) {  // ht / q6g64 split-K scratch（生产由 v2_init 分配）
      TCK(hipMalloc(&g_ht_zs, kHtZs * 4));
      TCK(hipMemset(g_ht_zs, 0, kHtZs * 4));
      TCK(hipMalloc(&g_ht_cnt, 4096 * 4));
      TCK(hipMemset(g_ht_cnt, 0, 4096 * 4));
    }
    if (!g_q6g_part) TCK(hipMalloc(&g_q6g_part, (size_t)16 * 8 * 2048 * 4));
    constexpr int PMAX = 48;  // S3b: 锁到 gemvmr_maxp 上限（6 个 8 行块组合）
    // runP(P, r0, dy)：x 第 r0 行起的 P 行过 gemv_multi_q4cp（ys = N）。
    auto audit_full = [&](const char* name, uint64_t N, auto runP, float* dy) {
      std::vector<float> yref((size_t)PMAX * N);
      for (int r = 0; r < PMAX; r++) {
        runP(1, r, dy);
        TCK(hipMemcpy(yref.data() + (size_t)r * N, dy, N * 4,
                      hipMemcpyDeviceToHost));
      }
      size_t m = 0;
      int firstbad = -1, badrow = -1;
      for (int P = 2; P <= PMAX; P++) {
        runP(P, 0, dy);
        std::vector<float> yP = dget(dy, (size_t)P * N);
        for (size_t i = 0; i < yP.size(); i++)
          if (yP[i] != yref[i]) {
            m++;
            if (firstbad < 0) { firstbad = P; badrow = (int)(i / N); }
          }
      }
      printf("ri_%-23s mism=%-9zu firstbad=P%d:row%d %s\n", name, m, firstbad,
             badrow, m ? "FAIL" : "PASS");
      if (m) fails++;
    };

    // ht (dtype 16)：生产形状族 {512x2560, 640x2560, 2560x640, 2560x6144,
    // 6144x2560, 10240x2560, 12288x2560, 248320x2560}（ks = 20/10/4/4/2/1/1/1；
    // 640x2560 是 shared_expert gate_proj（nty=5 的 split-K 档），248320x2560
    // 是 lm_head 本体）。随机 bytes 对 ht 解码均合法。
    for (int xbf = 0; xbf <= 1; xbf++) {
      const int shapes[][2] = {{512, 2560},   {640, 2560},   {2560, 640},
                               {2560, 6144},  {6144, 2560},  {10240, 2560},
                               {12288, 2560}, {248320, 2560}};
      for (const auto& sh : shapes) {
        const int O = sh[0], K = sh[1];
        std::vector<uint8_t> codes((size_t)(O / 128) * (K / 128) * 8192);
        for (auto& v : codes) v = (uint8_t)rng();
        std::vector<float> suh(K), svh(O);
        for (auto& v : suh) v = 0.02f * frand();
        for (auto& v : svh) v = 0.5f + 0.5f * frand();
        std::vector<float> xf((size_t)PMAX * K);
        for (auto& v : xf) v = frand();
        std::vector<uint16_t> xb(xf.size());
        for (size_t i = 0; i < xb.size(); i++) xb[i] = bf16_bits(xf[i]);
        uint8_t* dw = dup(codes);
        float *dsuh = dup(suh), *dsvh = dup(svh), *dxf = dup(xf);
        uint16_t* dxb = dup(xb);
        float* dy = dalloc((size_t)PMAX * O);
        WView w;
        w.dtype = 16;
        w.data = dw;
        w.rows = O;
        w.cols = K;
        w.scale_stride = 0;
        w.suh = dsuh;
        w.svh = dsvh;
        auto runP = [&](int P, int r0, float* y) {
          const void* xp = xbf ? (const void*)(dxb + (size_t)r0 * K)
                               : (const void*)(dxf + (size_t)r0 * K);
          if (!gemv_multi_q4cp(w, xp, y, P, K, xbf != 0)) {
            printf("  ri_ht %dx%d: dispatch refused P=%d\n", O, K, P);
            fails++;
          }
        };
        char nm[64];
        snprintf(nm, sizeof nm, "ht_%dx%d%s", O, K, xbf ? "_bx" : "");
        audit_full(nm, O, runP, dy);
        TCK(hipFree(dw)); TCK(hipFree(dsuh)); TCK(hipFree(dsvh));
        TCK(hipFree(dxf)); TCK(hipFree(dxb)); TCK(hipFree(dy));
      }
    }

    // q6g64 (dtype 24)：{320x10240, 4x10240} 命中 split-K 门控（生产 HC），
    // {2048x2560} LPR=32，{10240x320} LPR=8。行布局：C/2 B 低 4 位 +
    // C/4 B 高 2 位面 + C/64 x (f16 scale, f16 bias)，行距 align16(13C/16)。
    for (int xbf = 0; xbf <= 1; xbf++) {
      const int shapes[][2] = {{320, 10240}, {4, 10240}, {2048, 2560},
                               {10240, 320}};
      for (const auto& sh : shapes) {
        const int R = sh[0], C = sh[1];
        const uint64_t st = q6g64_stride(C);
        std::vector<uint8_t> wbuf((size_t)R * st);
        for (int r = 0; r < R; r++) {
          uint8_t* rp = wbuf.data() + (size_t)r * st;
          for (uint64_t i = 0; i < 3 * (uint64_t)C / 4; i++) rp[i] = (uint8_t)rng();
          for (uint64_t g = 0; g < (uint64_t)C / 64; g++) {
            __half hs = __float2half(0.01f + 0.005f * frand());
            __half hb = __float2half(0.5f * frand());
            memcpy(rp + 3 * (size_t)C / 4 + g * 4, &hs, 2);
            memcpy(rp + 3 * (size_t)C / 4 + g * 4 + 2, &hb, 2);
          }
        }
        std::vector<float> xf((size_t)PMAX * C);
        for (auto& v : xf) v = frand();
        std::vector<uint16_t> xb(xf.size());
        for (size_t i = 0; i < xb.size(); i++) xb[i] = bf16_bits(xf[i]);
        uint8_t* dw = dup(wbuf);
        float* dxf = dup(xf);
        uint16_t* dxb = dup(xb);
        float* dy = dalloc((size_t)PMAX * R);
        WView w;
        w.dtype = 24;
        w.data = dw;
        w.rows = R;
        w.cols = C;
        w.scale_stride = st;
        auto runP = [&](int P, int r0, float* y) {
          const void* xp = xbf ? (const void*)(dxb + (size_t)r0 * C)
                               : (const void*)(dxf + (size_t)r0 * C);
          if (!gemv_multi_q4cp(w, xp, y, P, C, xbf != 0)) {
            printf("  ri_q6g64 %dx%d: dispatch refused P=%d\n", R, C, P);
            fails++;
          }
        };
        char nm[64];
        snprintf(nm, sizeof nm, "q6g64_%dx%d%s", R, C, xbf ? "_bx" : "");
        audit_full(nm, R, runP, dy);
        TCK(hipFree(dw)); TCK(hipFree(dxf)); TCK(hipFree(dxb)); TCK(hipFree(dy));
      }
    }

    // GGUF 原生 dense（dtype 100+GGML type）：k_ggd_wmma 行不变审计（P=1 单行
    // 参考 vs P=2..48 整批逐位一致）+ 与 chunked k_ggd_gemv 的数值接近度。
    // 随机 bytes 对这些格式解码均合法，但块内 f16 头（d/dmin）必须写成正常
    // 小值，否则随机出 NaN/Inf。形状覆盖生产族 + split-K（320x10240、48x2560）。
    for (int xbf = 0; xbf <= 1; xbf++) {
      const struct {
        int t;
        const char* nm;
      } fmts[] = {{ggd::kQ4K, "q4k"}, {ggd::kQ5K, "q5k"}, {ggd::kQ6K, "q6k"},
                  {ggd::kIQ4XS, "iq4xs"}, {ggd::kIQ4NL, "iq4nl"}};
      const int shapes[][2] = {{512, 2560}, {640, 2560},  {2560, 6144}, {6144, 2560},
                               {12288, 2560}, {320, 10240}, {48, 2560},   {10240, 2560}};
      for (const auto& fmt : fmts) {
        for (const auto& sh : shapes) {
          const int R = sh[0], C = sh[1];
          const int bb = fmt.t == ggd::kQ4K   ? 144
                         : fmt.t == ggd::kQ5K ? 176
                         : fmt.t == ggd::kQ6K ? 210
                         : fmt.t == ggd::kIQ4XS ? 136
                                              : 18;
          const int cpb = fmt.t == ggd::kIQ4NL ? 32 : 256;
          if (C % cpb) continue;
          const uint64_t rb = ggd::row_bytes(fmt.t, C);
          std::vector<uint8_t> wbuf((size_t)R * rb);
          for (auto& v : wbuf) v = (uint8_t)rng();
          const int nb = C / cpb;
          for (int r = 0; r < R; r++)
            for (int b = 0; b < nb; b++) {
              uint8_t* bp = wbuf.data() + (size_t)r * rb + (size_t)b * bb;
              __half hs = __float2half(0.004f + 0.002f * frand());
              __half hm = __float2half(0.004f + 0.002f * frand());
              if (fmt.t == ggd::kQ6K)
                memcpy(bp + 208, &hs, 2);
              else if (fmt.t == ggd::kQ4K || fmt.t == ggd::kQ5K) {
                memcpy(bp, &hs, 2);
                memcpy(bp + 2, &hm, 2);
              } else
                memcpy(bp, &hs, 2);
            }
          std::vector<float> xf((size_t)PMAX * C);
          for (auto& v : xf) v = frand();
          std::vector<uint16_t> xb(xf.size());
          for (size_t i = 0; i < xb.size(); i++) xb[i] = bf16_bits(xf[i]);
          uint8_t* dw = dup(wbuf);
          float* dxf = dup(xf);
          uint16_t* dxb = dup(xb);
          float* dy = dalloc((size_t)PMAX * R);
          float* dyg = dalloc((size_t)PMAX * R);
          WView wv;
          wv.dtype = ggd::kDtypeBase + fmt.t;
          wv.data = dw;
          wv.rows = R;
          wv.cols = C;
          wv.scale_stride = 0;
          // 直接调 k_ggd_wmma（gemv_multi 的 maxp 闸在非会合环境只到 24）；
          // 每次先填 sentinel，kernel 没跑会立刻暴露。
          auto runP = [&](int P, int r0, float* y) {
            TCK(hipMemset(y, 0xEE, (size_t)P * R * 4));
            const void* xp = xbf ? (const void*)(dxb + (size_t)r0 * C)
                                 : (const void*)(dxf + (size_t)r0 * C);
            if (!ggd_wmma(wv, xp, xbf != 0, C, y, R, P, 0, R)) {
              printf("  ri_ggd %s %dx%d: wmma refused P=%d\n", fmt.nm, R, C, P);
              fails++;
            }
          };
          char nm[80];
          snprintf(nm, sizeof nm, "ggd_%s_%dx%d%s", fmt.nm, R, C, xbf ? "_bx" : "");
          audit_full(nm, R, runP, dy);
          // 分发路由抽查：gemv_multi(P=9) 必须与直调 P=9 逐位一致（证明走的是同一 kernel）
          {
            TCK(hipMemset(dy, 0xEE, (size_t)9 * R * 4));
            TCK(hipMemset(dyg, 0xEE, (size_t)9 * R * 4));
            const void* xp = xbf ? (const void*)dxb : (const void*)dxf;
            const bool okd = gemv_multi_q4cp(wv, xp, dy, 9, C, xbf != 0);
            const bool okw = ggd_wmma(wv, xp, xbf != 0, C, dyg, R, 9, 0, R);
            if (!okd || !okw) {
              printf("  ri_ggd_route %s: dispatch=%d wmma=%d\n", nm, (int)okd, (int)okw);
              fails++;
            } else {
              std::vector<float> ya = dget(dy, (size_t)9 * R), yb = dget(dyg, (size_t)9 * R);
              size_t m = 0;
              for (size_t i = 0; i < ya.size(); i++) m += ya[i] != yb[i];
              printf("  ri_ggd_route %-30s mism=%zu %s\n", nm, m, m ? "FAIL" : "ok");
              if (m) fails++;
            }
          }
          // CPU f64 参考锚定（本环境 GEMV kernel 惰性不跑，CPU 参考与实现无关）：
          // 抽查 (p, r) 九个点：WMMA PMAX 整批输出 vs gguf::dequant_row + f64
          // 点积。f16 x 舍入是唯一新误差源，阈值 rel 1e-2。dy 由 runP 预填哨兵，
          // 有残留即 kernel 未写 → FAIL（同时证明上面的行不变审计非空转）。
          {
            runP(PMAX, 0, dy);
            std::vector<float> ya = dget(dy, (size_t)PMAX * R);
            const float SENT = [] {
              uint32_t u = 0xEEEEEEEEu;
              float f;
              memcpy(&f, &u, 4);
              return f;
            }();
            size_t sent = 0;
            for (float v : ya) sent += v == SENT;
            std::vector<float> wrow(C);
            auto bf2f = [](uint16_t uu) {
              uint32_t b = (uint32_t)uu << 16;
              float f;
              memcpy(&f, &b, 4);
              return f;
            };
            double worst = 0;
            int bad = 0;
            for (int p : {0, 1, PMAX - 1})
              for (int r : {0, R / 3, R - 1}) {
                if (ya[(size_t)p * R + r] == SENT) continue;
                gguf::dequant_row(fmt.t, wbuf.data() + (size_t)r * rb, wrow.data(), C);
                double acc = 0;
                for (int k = 0; k < C; k++) {
                  // kernel 契约即"x 舍入到 f16"，CPU 参考同样先舍入
                  const double xv0 = xbf ? (double)bf2f(xb[(size_t)p * C + k])
                                         : (double)xf[(size_t)p * C + k];
                  const double xv = (double)__half2float(__float2half((float)xv0));
                  acc += (double)wrow[k] * xv;
                }
                const double rel =
                    std::fabs(acc - (double)ya[(size_t)p * R + r]) / std::max(1.0, std::fabs(acc));
                worst = std::max(worst, rel);
                if (rel > 0.01) bad++;
              }
            printf("  ri_ggd_vs_cpu %-32s sentinel=%zu worstrel=%.4g %s\n", nm, sent, worst,
                   (sent || bad) ? "FAIL" : "ok");
            if (sent || bad) fails++;
          }
          TCK(hipFree(dw));
          TCK(hipFree(dxf));
          TCK(hipFree(dxb));
          TCK(hipFree(dy));
          TCK(hipFree(dyg));
        }
      }
      // lm_head 本体形状（Q6_K 248320x2560，ggw RW=8 无 split-K 档）
      {
        const int R = 248320, C = 2560;
        const uint64_t rb = ggd::row_bytes(ggd::kQ6K, C);
        std::vector<uint8_t> wbuf((size_t)R * rb);
        for (auto& v : wbuf) v = (uint8_t)rng();
        for (int r = 0; r < R; r++)
          for (int b = 0; b < C / 256; b++) {
            __half hs = __float2half(0.004f + 0.002f * frand());
            memcpy(wbuf.data() + (size_t)r * rb + b * 210 + 208, &hs, 2);
          }
        std::vector<float> xf((size_t)PMAX * C);
        for (auto& v : xf) v = frand();
        std::vector<uint16_t> xb(xf.size());
        for (size_t i = 0; i < xb.size(); i++) xb[i] = bf16_bits(xf[i]);
        uint8_t* dw = dup(wbuf);
        float* dxf = dup(xf);
        uint16_t* dxb = dup(xb);
        float* dy = dalloc((size_t)PMAX * R);
        WView wv;
        wv.dtype = ggd::kDtypeBase + ggd::kQ6K;
        wv.data = dw;
        wv.rows = R;
        wv.cols = C;
        wv.scale_stride = 0;
        auto runP = [&](int P, int r0, float* y) {
          TCK(hipMemset(y, 0xEE, (size_t)P * R * 4));
          const void* xp = xbf ? (const void*)(dxb + (size_t)r0 * C)
                               : (const void*)(dxf + (size_t)r0 * C);
          if (!ggd_wmma(wv, xp, xbf != 0, C, y, R, P, 0, R)) {
            printf("  ri_ggd lm_head: wmma refused P=%d\n", P);
            fails++;
          }
        };
        audit_full("ggd_q6k_lmhead", R, runP, dy);
        TCK(hipFree(dw));
        TCK(hipFree(dxf));
        TCK(hipFree(dxb));
        TCK(hipFree(dy));
      }
    }

    // KTEST_GGW_BENCH=1：k_ggd_gemv（chunked）vs k_ggd_wmma 分档墙钟计时。
    // 权重字节/pass 相同，看的是单遍效率与 P>8 的遍数摊薄。
    if (getenv("KTEST_GGW_BENCH")) {
      struct {
        int t;
        const char* nm;
        int R;
        int C;
      } bs[] = {{ggd::kIQ4XS, "iq4xs", 12288, 2560},
                {ggd::kIQ4XS, "iq4xs", 2560, 6144},
                {ggd::kIQ4XS, "iq4xs", 320, 10240},
                {ggd::kQ6K, "q6k", 248320, 2560}};
      for (auto& b : bs) {
        const uint64_t rb = ggd::row_bytes(b.t, b.C);
        std::vector<uint8_t> wbuf((size_t)b.R * rb);
        for (auto& v : wbuf) v = (uint8_t)rng();
        const int bb = b.t == ggd::kQ6K ? 210 : 136;
        const int hboff = b.t == ggd::kQ6K ? 208 : 0;
        for (int r = 0; r < b.R; r++)
          for (int blk = 0; blk < b.C / 256; blk++) {
            __half hs = __float2half(0.004f);
            memcpy(wbuf.data() + (size_t)r * rb + blk * bb + hboff, &hs, 2);
          }
        std::vector<float> xf((size_t)48 * b.C, 0.01f);
        uint8_t* dw = dup(wbuf);
        float* dxf = dup(xf);
        float* dy = dalloc((size_t)48 * b.R);
        WView wv;
        wv.dtype = ggd::kDtypeBase + b.t;
        wv.data = dw;
        wv.rows = b.R;
        wv.cols = b.C;
        wv.scale_stride = 0;
        printf("ggw_bench %s %dx%d (%.1f MB/pass)\n", b.nm, b.R, b.C, b.R * rb / 1e6);
        for (int P : {1, 5, 9, 24, 48}) {
          const int iters = std::max(3, (int)(300e6 / ((double)b.R * rb)));
          double best_g = 1e30, best_w = 1e30;
          for (int rep = 0; rep < 2; rep++) {
            // gemv
            ggd_gemv(wv, dxf, false, b.C, dy, b.R, 1, 0, b.R);  // warm
            CK(hipDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; i++) ggd_gemv(wv, dxf, false, b.C, dy, b.R, P, 0, b.R);
            CK(hipDeviceSynchronize());
            const double g = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count() /
                             iters;
            best_g = std::min(best_g, g);
            // wmma
            ggd_wmma(wv, dxf, false, b.C, dy, b.R, 1, 0, b.R);  // warm
            CK(hipDeviceSynchronize());
            t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; i++) ggd_wmma(wv, dxf, false, b.C, dy, b.R, P, 0, b.R);
            CK(hipDeviceSynchronize());
            const double wms = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - t0)
                                   .count() /
                               iters;
            best_w = std::min(best_w, wms);
          }
          const double gb = (double)b.R * rb / 1e9;
          const int passes = (P + 7) / 8;
          printf("  P=%-3d gemv %7.3f ms (%3d GB/s x%d)   wmma %7.3f ms (%3d GB/s)   wall "
                 "%.2fx\n",
                 P, best_g, (int)(gb * passes / (best_g / 1e3)), passes, best_w,
                 (int)(gb / (best_w / 1e3)), best_g / best_w);
        }
        TCK(hipFree(dw));
        TCK(hipFree(dxf));
        TCK(hipFree(dy));
      }
    }

    // P>8 分块抽查（le8 内无 host 侧 P 参数，分块只是模板切换）：
    // q4cp {128x1024, 1x2560, 48x2560}（后两个是生产形状：shared_expert_gate
    // R=1 与 in_proj_a/b R=48）、q8g32 64x2560 float（lpr=16）、
    // q8g32 320x6144 bf16 x（brow/brow_r 家族，P 3..5 走 brow_r）、
    // bf16 rowfast 48x2560 bf16 x（k_bf16_gemv_row_mp）。
    for (const auto& qsh : {std::pair<uint64_t, uint64_t>{128, 1024},
                            {1, 2560}, {48, 2560}}) {
      const uint64_t rows = qsh.first, cols = qsh.second,
                     ss = ((cols / 32 * 2) + 15) & ~15ull;
      for (int xbf = 0; xbf <= 1; xbf++) {
        std::vector<uint8_t> w(64 + rows * cols / 2 + rows * ss);
        std::vector<float> cb(16);
        for (auto& v : cb) v = frand() * 2.f;
        memcpy(w.data(), cb.data(), 64);
        for (uint64_t i = 0; i < rows * cols / 2; i++) w[64 + i] = (uint8_t)rng();
        __half* hs = (__half*)(w.data() + 64 + rows * cols / 2);
        for (uint64_t i = 0; i < rows * cols / 32; i++)
          hs[i] = __float2half(0.01f + 0.005f * frand());
        std::vector<float> xf((size_t)PMAX * cols);
        for (auto& v : xf) v = frand();
        std::vector<uint16_t> xb(xf.size());
        for (size_t i = 0; i < xb.size(); i++) xb[i] = bf16_bits(xf[i]);
        uint8_t* dw = dup(w);
        float* dxf = dup(xf);
        uint16_t* dxb = dup(xb);
        float* dy = dalloc((size_t)PMAX * rows);
        WView wv;
        wv.dtype = 5;
        wv.data = dw;
        wv.rows = rows;
        wv.cols = cols;
        wv.scale_stride = ss;
        auto runP = [&](int P, int r0, float* y) {
          const void* xp = xbf ? (const void*)(dxb + (size_t)r0 * cols)
                               : (const void*)(dxf + (size_t)r0 * cols);
          if (!gemv_multi_q4cp(wv, xp, y, P, cols, xbf != 0)) {
            printf("  ri_q4cp_chunk: dispatch refused P=%d\n", P);
            fails++;
          }
        };
        char qnm[64];
        snprintf(qnm, sizeof qnm, "q4cp_chunk_%llux%llu%s",
                 (unsigned long long)rows, (unsigned long long)cols,
                 xbf ? "_bx" : "");
        audit_full(qnm, rows, runP, dy);
        TCK(hipFree(dw)); TCK(hipFree(dxf)); TCK(hipFree(dxb)); TCK(hipFree(dy));
      }
    }
    for (int kind = 0; kind < 2; kind++) {  // 0 = multi lpr16 float x, 1 = brow 家族 bf16 x
      const uint64_t rows = kind ? 320 : 64, cols = kind ? 6144 : 2560;
      std::vector<uint8_t> w(rows * cols + rows * (cols / 32) * 2);
      for (uint64_t i = 0; i < rows * cols; i++) w[i] = (uint8_t)rng();
      __half* hs = (__half*)(w.data() + rows * cols);
      for (uint64_t i = 0; i < rows * (cols / 32); i++)
        hs[i] = __float2half(0.01f + 0.005f * frand());
      std::vector<float> xf((size_t)PMAX * cols);
      for (auto& v : xf) v = frand();
      std::vector<uint16_t> xb(xf.size());
      for (size_t i = 0; i < xb.size(); i++) xb[i] = bf16_bits(xf[i]);
      uint8_t* dw = dup(w);
      float* dxf = dup(xf);
      uint16_t* dxb = dup(xb);
      float* dy = dalloc((size_t)PMAX * rows);
      WView wv;
      wv.dtype = 8;
      wv.data = dw;
      wv.rows = rows;
      wv.cols = cols;
      wv.scale_stride = 0;
      auto runP = [&](int P, int r0, float* y) {
        const void* xp = kind ? (const void*)(dxb + (size_t)r0 * cols)
                              : (const void*)(dxf + (size_t)r0 * cols);
        if (!gemv_multi_q4cp(wv, xp, y, P, cols, kind != 0)) {
          printf("  ri_q8g32_chunk kind=%d: dispatch refused P=%d\n", kind, P);
          fails++;
        }
      };
      audit_full(kind ? "q8g32_chunk_brow" : "q8g32_chunk_lpr16", rows, runP, dy);
      TCK(hipFree(dw)); TCK(hipFree(dxf)); TCK(hipFree(dxb)); TCK(hipFree(dy));
    }
    // bf16 mr（dtype 0，fp32 x）：生产形状 512x2560（mlp.gate router，
    // k_bf16_gemv_mr 路径；g_dense_rowfast 此时仍为 false，rows=512>=64
    // 也不会误中 rowfast 档）。
    {
      const uint64_t rows = 512, cols = 2560;
      std::vector<uint16_t> w(rows * cols);
      for (auto& v : w) v = bf16_bits(frand());
      std::vector<float> xf((size_t)PMAX * cols);
      for (auto& v : xf) v = frand();
      uint16_t* dw = dup(w);
      float* dxf = dup(xf);
      float* dy = dalloc((size_t)PMAX * rows);
      WView wv;
      wv.dtype = 0;
      wv.data = (const uint8_t*)dw;
      wv.rows = rows;
      wv.cols = cols;
      wv.scale_stride = 0;
      auto runP = [&](int P, int r0, float* y) {
        const void* xp = (const void*)(dxf + (size_t)r0 * cols);
        if (!gemv_multi_q4cp(wv, xp, y, P, cols, false)) {
          printf("  ri_bf16_mr_512x2560: dispatch refused P=%d\n", P);
          fails++;
        }
      };
      audit_full("bf16_mr_512x2560", rows, runP, dy);
      TCK(hipFree(dw)); TCK(hipFree(dxf)); TCK(hipFree(dy));
    }
    {
      const uint64_t rows = 48, cols = 2560;
      g_dense_rowfast = true;  // 生产由 gguf_dense_apply 在加载时置位
      std::vector<uint16_t> w(rows * cols);
      for (auto& v : w) v = bf16_bits(frand());
      std::vector<float> xf((size_t)PMAX * cols);
      for (auto& v : xf) v = frand();
      std::vector<uint16_t> xb(xf.size());
      for (size_t i = 0; i < xb.size(); i++) xb[i] = bf16_bits(xf[i]);
      uint16_t* dw = dup(w);
      uint16_t* dxb = dup(xb);
      float* dy = dalloc((size_t)PMAX * rows);
      WView wv;
      wv.dtype = 0;
      wv.data = (const uint8_t*)dw;
      wv.rows = rows;
      wv.cols = cols;
      wv.scale_stride = 0;
      auto runP = [&](int P, int r0, float* y) {
        const void* xp = (const void*)(dxb + (size_t)r0 * cols);
        if (!gemv_multi_q4cp(wv, xp, y, P, cols, true)) {
          printf("  ri_bf16_rowfast: dispatch refused P=%d\n", P);
          fails++;
        }
      };
      audit_full("bf16_rowfast_chunk", rows, runP, dy);
      TCK(hipFree(dw)); TCK(hipFree(dxb)); TCK(hipFree(dy));
    }
  }

  // ---- 1i. k_qsa_wmma<TransposedV> P=3 vs P=4 行不变性（D2-S1b 复现）--------
  // 引擎 verify 场景：base=8192，尾块 2048 的 slot 3 在 P=3 时被
  // k_f32_to_bf16_v4_bt 写 0、P=4 时是真实 V（位置 8195）。三轮：
  //   A: P=3 + slot3=0（γ=2 场景）   B: P=4 + slot3=real（γ=3 场景）
  //   C: P=3 + slot3=real（同输入仅 P 变，分离 vct 差异与 grid/P 差异）
  {
    std::mt19937 rng(0x51c);
    auto frand = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(rng); };
    const int base = 8192, HQ = 24, HKV = 2, DH = 256;
    const int rows = 8448, nblk = rows / 4;
    std::vector<int> ptab(33);  // 恒等页表（33 页 x 256）
    for (int i = 0; i < 33; i++) ptab[i] = i;
    int* dptab = dup(ptab);
    std::vector<float> q((size_t)4 * HQ * DH);
    for (auto& v : q) v = frand();
    std::vector<int> sel((size_t)4 * 512);
    for (int r = 0; r < 4; r++)
      for (int i = 0; i < 512; i++) sel[(size_t)r * 512 + i] = (i * 4 + r) % 2048;
    std::vector<uint16_t> kc((size_t)rows * HKV * DH), vc(kc.size());
    for (auto& v : kc) v = bf16_bits(frand());
    for (auto& v : vc) v = bf16_bits(frand());
    std::vector<uint16_t> vctB((size_t)nblk * HKV * DH * 4);
    for (int t = 0; t < rows; t++)
      for (int j = 0; j < HKV * DH; j++)
        vctB[((size_t)(t / 4) * HKV * DH + j) * 4 + t % 4] =
            vc[(size_t)t * HKV * DH + j];
    std::vector<uint16_t> vctA = vctB;  // P=3 场景：尾块 2048 的 slot 3 写 0
    for (int j = 0; j < HKV * DH; j++)
      vctA[((size_t)2048 * HKV * DH + j) * 4 + 3] = 0;
    float* dq = dup(q);
    int* dsel = dup(sel);
    uint16_t *dkc = dup(kc), *dvc = dup(vc);
    uint16_t* dvct = dup(vctB);  // 同一设备缓冲：先写 A 内容跑 P=3，再写 B 内容
    const size_t OB = (size_t)4 * HQ * DH;
    float *oA = dalloc(OB), *oB = dalloc(OB), *oC = dalloc(OB);
    TCK(hipMemcpy(dvct, vctA.data(), vctA.size() * 2, hipMemcpyHostToDevice));
    k_qsa_wmma<true, true><<<dim3(3, HKV), 256>>>(dq, dkc, dvc, dvct, oA, 3,
                                                  DH, HKV, HQ, dsel, base, base,
                                                  dptab);
    TCK(hipMemcpy(dvct, vctB.data(), vctB.size() * 2, hipMemcpyHostToDevice));
    k_qsa_wmma<true, true><<<dim3(4, HKV), 256>>>(dq, dkc, dvc, dvct, oB, 4,
                                                  DH, HKV, HQ, dsel, base, base,
                                                  dptab);
    k_qsa_wmma<true, true><<<dim3(3, HKV), 256>>>(dq, dkc, dvc, dvct, oC, 3,
                                                  DH, HKV, HQ, dsel, base, base,
                                                  dptab);
    char nm[64];
    auto biteq3 = [&](const char* name, float* a, float* b) {
      std::vector<float> ha((size_t)3 * HQ * DH), hb((size_t)3 * HQ * DH);
      TCK(hipMemcpy(ha.data(), a, ha.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hb.data(), b, hb.size() * 4, hipMemcpyDeviceToHost));
      int badrow = -1;
      for (int r = 0; r < 3 && badrow < 0; r++)
        if (memcmp(ha.data() + (size_t)r * HQ * DH, hb.data() + (size_t)r * HQ * DH,
                   (size_t)HQ * DH * 4))
          badrow = r;
      printf("%-28s %s%s\n", name, badrow < 0 ? "PASS" : "FAIL",
             badrow < 0 ? "" : " (first bad row printed)");
      if (badrow >= 0) {
        fails++;
        const float* ra = ha.data() + (size_t)badrow * HQ * DH;
        const float* rb = hb.data() + (size_t)badrow * HQ * DH;
        int nd = 0, first = -1, last = -1;
        uint32_t hdiff[24] = {};  // 每头差异计数（head = idx / 256）
        for (int i = 0; i < HQ * DH; i++)
          if (memcmp(ra + i, rb + i, 4)) {
            nd++;
            if (first < 0) first = i;
            last = i;
            hdiff[i / DH]++;
          }
        printf("  row%d ndiff=%d first=%d last=%d per-head:", badrow, nd, first,
               last);
        for (int h = 0; h < 24; h++)
          if (hdiff[h]) printf(" h%d=%u", h, hdiff[h]);
        printf("\n  A[first]=%a B[first]=%a\n", (double)ra[first],
               (double)rb[first]);
      }
    };
    biteq3("ri_qsa_wmma_A_vs_B", oA, oB);  // 引擎 γ=2 vs γ=3 复现
    biteq3("ri_qsa_wmma_C_vs_B", oC, oB);  // 同 vct，仅 P/grid 变
    biteq3("ri_qsa_wmma_A_vs_C", oA, oC);  // 同 P=3，仅 slot3 变
    TCK(hipFree(dq)); TCK(hipFree(dsel));
    TCK(hipFree(dkc)); TCK(hipFree(dvc)); TCK(hipFree(dvct));
    TCK(hipFree(oA)); TCK(hipFree(oB)); TCK(hipFree(oC));
    TCK(hipFree(dptab));
  }

  // ---- 2. k_router_topk batched (P blocks, ids/ws rows of 16) ----
  {
    const int P = 3, N = 512, K = 10;
    std::vector<float> lg(P * N);
    for (auto& v : lg) v = frand() * 4.f;
    float* dlg = dup(lg);
    int* dids;
    float* dws;
    TCK(hipMalloc(&dids, P * 16 * 4));
    TCK(hipMalloc(&dws, P * 16 * 4));
    k_router_topk<<<P, 512>>>(dlg, dids, dws, N, K, VizTap{});
    std::vector<int> ids(P * 16);
    std::vector<float> ws(P * 16);
    TCK(hipMemcpy(ids.data(), dids, P * 16 * 4, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(ws.data(), dws, P * 16 * 4, hipMemcpyDeviceToHost));
    double mx = 0;
    for (int t = 0; t < P; t++) {
      std::vector<int> idx(N);
      for (int i = 0; i < N; i++) idx[i] = i;
      float m = *std::max_element(lg.begin() + t * N, lg.begin() + (t + 1) * N);
      std::vector<double> p(N);
      double se = 0;
      for (int i = 0; i < N; i++) {
        p[i] = exp((double)lg[t * N + i] - m);
        se += p[i];
      }
      std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                        [&](int a, int b) { return p[a] > p[b]; });
      double sw = 0;
      for (int j = 0; j < K; j++) sw += p[idx[j]] / se;
      for (int j = 0; j < K; j++) {
        if (ids[t * 16 + j] != idx[j]) {
          printf("  router t=%d j=%d: gpu=%d ref=%d\n", t, j, ids[t * 16 + j], idx[j]);
          mx = 1e9;
          continue;
        }
        double d = fabs(ws[t * 16 + j] - (p[idx[j]] / se) / sw);
        mx = std::max(mx, d);
      }
    }
    check("router_topk_b", mx, 1e-5);
    TCK(hipFree(dlg));
    TCK(hipFree(dids));
    TCK(hipFree(dws));
  }

  // ---- 2b. Per-row Q8 router GEMM for 256/512 experts and both small-P kernels ----
  for (int rows : {256, 512}) {
    const int cols = 2048;
    std::vector<uint16_t> w((size_t)rows * cols);
    for (auto& v : w) v = bf16_bits(frand());
    std::vector<float> x((size_t)16 * cols);
    for (auto& v : x) v = frand();
    uint16_t* dw = dup(w);
    float* dx = dup(x);
    int8_t* dq;
    float* dsc;
    float* dy = dalloc((size_t)16 * rows);
    TCK(hipMalloc(&dq, w.size()));
    TCK(hipMalloc(&dsc, (size_t)rows * sizeof(float)));
    launch_k_quant_bf16_to_q8row(rows, 1, 1, 256, 0, dw, dq, dsc, rows, cols, 0);
    std::vector<int8_t> q(w.size());
    std::vector<float> sc(rows);
    TCK(hipMemcpy(q.data(), dq, q.size(), hipMemcpyDeviceToHost));
    TCK(hipMemcpy(sc.data(), dsc, sc.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (int P : {2, 16}) {
      if (P <= 8)
        launch_k_router_q8_gemm_b_v1(rows / 4, 1, 1, 128, 0, dq, dsc, dx, dy, cols, P, 0);
      else
        launch_k_router_q8_gemm_b_v2(rows / 4, 1, 1, 128, 0, dq, dsc, dx, dy, cols, P, 0);
      std::vector<float> y = dget(dy, (size_t)P * rows);
      std::vector<double> ref(y.size());
      for (int p = 0; p < P; p++)
        for (int r = 0; r < rows; r++) {
          double sum = 0;
          for (int c = 0; c < cols; c++)
            sum += (double)q[(size_t)r * cols + c] * x[(size_t)p * cols + c];
          ref[(size_t)p * rows + r] = sum * sc[r];
        }
      std::string name = "router_q8_" + std::to_string(rows) + "_p" + std::to_string(P);
      check_close(name.c_str(), y, ref);
    }
    TCK(hipFree(dw));
    TCK(hipFree(dx));
    TCK(hipFree(dq));
    TCK(hipFree(dsc));
    TCK(hipFree(dy));
  }

  // ---- 3. k_q4cp_gemv_gg batched (slot -> tok/split decode) ----
  {
    const int E = 4, RP = 6, C = 64, P = 3, K = 2;  // experts, rows_per, cols
    const int SS = ((C / 32 * 2) + 15) & ~15;
    std::vector<float> wref;
    std::vector<uint8_t> w = make_q4cp(E * RP, C, SS, wref);
    std::vector<float> x(P * C);
    for (auto& v : x) v = frand();
    std::vector<int> ids(P * 16, 0);
    for (int t = 0; t < P; t++)
      for (int s = 0; s < K; s++) ids[t * 16 + s] = rng() % E;
    uint8_t* dw = dup(w);
    float* dx = dup(x);
    int* dids = dup(ids);
    float* dy = dalloc((size_t)P * K * RP);
    int nslots = P * K;
    uint64_t pairs = (uint64_t)nslots * ((RP + 1) / 2);  // v3: 2 rows/warp
    k_q4cp_gemv_gg<<<(unsigned)((pairs + 15) / 16), 512>>>(
        dw + 64, dw + 64 + (size_t)E * RP * C / 2, (const float*)dw, dx, dy, dids, RP, C,
        SS, nslots, C /*x_stride*/, 16 /*id_stride*/, K);
    uint64_t total = (uint64_t)nslots * RP;
    std::vector<float> y = dget(dy, total), ref(total);
    for (int slot = 0; slot < nslots; slot++) {
      int tok = slot / K, s = slot % K;
      for (int r = 0; r < RP; r++) {
        double acc = 0;
        int row = ids[tok * 16 + s] * RP + r;
        for (int c = 0; c < C; c++) acc += (double)wref[(size_t)row * C + c] * x[tok * C + c];
        ref[slot * RP + r] = (float)acc;
      }
    }
    check("q4cp_gemv_gg_b", rel_diff(y, ref), 1e-4);
    TCK(hipFree(dw));
    TCK(hipFree(dx));
    TCK(hipFree(dids));
    TCK(hipFree(dy));
  }

  // ---- 4. k_q4cp_gemv_gd batched (weighted accumulate per token) ----
  {
    const int E = 4, RP = 5, C = 64, P = 3, K = 2;
    const int SS = ((C / 32 * 2) + 15) & ~15;
    std::vector<float> wref;
    std::vector<uint8_t> w = make_q4cp(E * RP, C, SS, wref);
    std::vector<float> x((size_t)P * K * C);  // per-slot x (x_stride = C)
    for (auto& v : x) v = frand();
    std::vector<int> ids(P * 16, 0);
    std::vector<float> ws(P * 16, 0);
    for (int t = 0; t < P; t++)
      for (int s = 0; s < K; s++) {
        ids[t * 16 + s] = rng() % E;
        ws[t * 16 + s] = frand();
      }
    uint8_t* dw = dup(w);
    float* dx = dup(x);
    int* dids = dup(ids);
    float* dws = dup(ws);
    float* dacc = dalloc((size_t)P * RP);
    int nslots = P * K;
    uint64_t pairs = (uint64_t)nslots * ((RP + 1) / 2);  // v3: 2 rows/warp
    k_q4cp_gemv_gd<<<(unsigned)((pairs + 15) / 16), 512>>>(
        dw + 64, dw + 64 + (size_t)E * RP * C / 2, (const float*)dw, dx, dacc, dids, dws,
        RP, C, SS, C /*x_stride*/, nslots, 16 /*id_stride*/, RP /*acc_stride*/, K);
    std::vector<float> acc = dget(dacc, (size_t)P * RP), ref((size_t)P * RP, 0.f);
    for (int slot = 0; slot < nslots; slot++) {
      int tok = slot / K, s = slot % K;
      for (int r = 0; r < RP; r++) {
        double a = 0;
        int row = ids[tok * 16 + s] * RP + r;
        for (int c = 0; c < C; c++)
          a += (double)wref[(size_t)row * C + c] * x[(size_t)slot * C + c];
        ref[tok * RP + r] += (float)(ws[tok * 16 + s] * a);
      }
    }
    check("q4cp_gemv_gd_b", rel_diff(acc, ref), 1e-4);
    TCK(hipFree(dw));
    TCK(hipFree(dx));
    TCK(hipFree(dids));
    TCK(hipFree(dws));
    TCK(hipFree(dacc));
  }

  // ---- 5. dequant kernels to bf16 ----
  {
    const int R = 8, C = 128;
    const int SS = ((C / 32 * 2) + 15) & ~15;
    std::vector<float> wref;
    std::vector<uint8_t> w = make_q4cp(R, C, SS, wref);
    uint8_t* dw = dup(w);
    uint16_t* dout;
    TCK(hipMalloc(&dout, R * C * 2));
    k_dequant_q4cp_bf16<<<(R * C / 32 + 255) / 256, 256>>>(
        dw + 64, dw + 64 + (size_t)R * C / 2, (const float*)dw, dout, R, C, SS);
    std::vector<uint16_t> o(R * C);
    TCK(hipMemcpy(o.data(), dout, R * C * 2, hipMemcpyDeviceToHost));
    double mx = 0;
    for (int i = 0; i < R * C; i++) {
      uint32_t u = (uint32_t)o[i] << 16;
      float f;
      memcpy(&f, &u, 4);
      double d = fabs(f - bf16_round(wref[i]));
      mx = std::max(mx, d);
    }
    check("dequant_q4cp_bf16", mx, 1e-6);
    TCK(hipFree(dw));
    TCK(hipFree(dout));
  }
  {
    const int R = 8, C = 128;
    std::vector<float> wref;
    std::vector<uint8_t> w = make_q8g64(R, C, wref);
    uint8_t* dw = dup(w);
    uint16_t* dout;
    TCK(hipMalloc(&dout, R * C * 2));
    k_dequant_q8g64_bf16<<<(R * C / 64 + 255) / 256, 256>>>(dw, dout, R, C);
    std::vector<uint16_t> o(R * C);
    TCK(hipMemcpy(o.data(), dout, R * C * 2, hipMemcpyDeviceToHost));
    double mx = 0;
    for (int i = 0; i < R * C; i++) {
      uint32_t u = (uint32_t)o[i] << 16;
      float f;
      memcpy(&f, &u, 4);
      double d = fabs(f - bf16_round(wref[i]));
      mx = std::max(mx, d);
    }
    check("dequant_q8g64_bf16", mx, 1e-6);
    TCK(hipFree(dw));
    TCK(hipFree(dout));
  }
  {
    // Odd row count + C=320 (340B row stride: 4B-aligned, non-8B-aligned, matches HC up)
    const int R = 17, C = 320, gpr = C / 64;
    const size_t rstride = (size_t)C + (size_t)gpr * 4;
    std::vector<uint8_t> w((size_t)R * rstride);
    std::vector<float> wref((size_t)R * C);
    uint32_t st = 0x91827364u;
    for (int r = 0; r < R; r++) {
      uint8_t* rp = w.data() + (size_t)r * rstride;
      for (int g = 0; g < gpr; g++) {
        st = st * 1664525u + 1013904223u;
        float sc = 0.002f + 0.0001f * (float)((st >> 24) & 31);
        st = st * 1664525u + 1013904223u;
        float mn = -0.3f + 0.01f * (float)((st >> 24) & 63);
        __half sm[2] = {__float2half(sc), __float2half(mn)};
        memcpy(rp + C + g * 4, sm, 4);
        float sh = __half2float(sm[0]), mh = __half2float(sm[1]);
        for (int j = 0; j < 64; j++) {
          st = st * 1664525u + 1013904223u;
          uint8_t c = (uint8_t)(st >> 24);
          rp[g * 64 + j] = c;
          wref[(size_t)r * C + g * 64 + j] = (float)c * sh + mh;
        }
      }
    }
    uint8_t* dw = dup(w);
    uint16_t* dout;
    TCK(hipMalloc(&dout, (size_t)R * C * 2));
    k_dequant_q8g64_bf16<<<(R * C / 64 + 255) / 256, 256>>>(dw, dout, R, C);
    std::vector<uint16_t> o((size_t)R * C);
    TCK(hipMemcpy(o.data(), dout, o.size() * 2, hipMemcpyDeviceToHost));
    double mx = 0;
    for (size_t i = 0; i < o.size(); i++) {
      uint32_t u = (uint32_t)o[i] << 16;
      float f;
      memcpy(&f, &u, 4);
      double d = fabs(f - bf16_round(wref[i]));
      mx = std::max(mx, d);
    }
    check("dequant_q8g64_bf16_c320", mx, 1e-6);
    TCK(hipFree(dw));
    TCK(hipFree(dout));
  }

  // ---- 6. k_gr_combine_b / k_gr_write_b / k_axpy_sg ----
  {
    const int P = 3, D = 64, B = 4;
    std::vector<float> G(P * B * D), Rh(P * B * D), R(P * B * D), y(P * D), w4(P * B),
        sg(P), ey(P * D), acc(P * D, 0.f);
    for (auto& v : G) v = frand();
    for (auto& v : Rh) v = frand();
    for (auto& v : R) v = frand();
    for (auto& v : y) v = frand();
    for (auto& v : w4) v = frand();
    for (auto& v : sg) v = frand();
    for (auto& v : ey) v = frand();
    float *dG = dup(G), *dRh = dup(Rh), *dR = dup(R), *dy = dup(y), *dw4 = dup(w4),
          *dsg = dup(sg), *dey = dup(ey), *dacc = dup(acc), *dx = dalloc(P * D);
    k_gr_combine_b<<<(P * D + 255) / 256, 256>>>(dG, dRh, dx, D, B, P);
    k_gr_write_b<<<(P * D + 255) / 256, 256>>>(dw4, dR, dy, D, B, P);
    k_axpy_sg<<<(P * D + 255) / 256, 256>>>(dacc, dey, dsg, D, P * D);
    std::vector<float> x = dget(dx, P * D), Rn = dget(dR, P * B * D),
                       accn = dget(dacc, P * D);
    std::vector<float> xref(P * D), Rref = R, acref(P * D);
    for (int t = 0; t < P; t++) {
      for (int i = 0; i < D; i++) {
        float a = 0;  // float, same order as the kernel
        for (int b = 0; b < B; b++)
          a += G[(t * B + b) * D + i] * Rh[(t * B + b) * D + i];
        xref[t * D + i] = a / B;
        float s = 1.f / (1.f + expf(-sg[t]));
        acref[t * D + i] = s * ey[t * D + i];
        for (int b = 0; b < B; b++) {
          float sc = 2.f / (1.f + expf(-w4[t * B + b] * 0.25f));
          Rref[(t * B + b) * D + i] += sc * y[t * D + i];
        }
      }
    }
    check("gr_combine_b", rel_diff(x, xref), 1e-4);  // FMA fusion noise
    check("gr_write_b", rel_diff(Rn, Rref), 1e-4);  // expf 1-ulp noise
    check("axpy_sg_b", rel_diff(accn, acref), 1e-6);
    TCK(hipFree(dG));
    TCK(hipFree(dRh));
    TCK(hipFree(dR));
    TCK(hipFree(dy));
    TCK(hipFree(dw4));
    TCK(hipFree(dsg));
    TCK(hipFree(dey));
    TCK(hipFree(dacc));
    TCK(hipFree(dx));
  }

  // ---- 6b. B2-1 fused HC write-back (bitwise A/B, no tolerance) ----
  {
    const int P = 5, D = 2560, K = 10, S = P * K, B = 4;
    std::vector<float> pairs(S * D), pw(S), ey(P * D), sg(P), w4(P * B), svh(D),
        y(P * D), hw(B * D), pin(P * 16);
    std::vector<int> pid(P * K);
    std::vector<uint16_t> R0(P * B * D), winj(B * B * D);
    for (auto& v : pairs) v = frand();
    for (auto& v : pw) v = frand();
    for (auto& v : ey) v = frand();
    for (auto& v : sg) v = frand();
    for (auto& v : w4) v = frand();
    for (auto& v : svh) v = frand();
    for (auto& v : y) v = frand();
    for (auto& v : hw) v = frand();
    for (auto& v : pin) v = frand();
    for (int i = 0; i < P * K; i++) pid[i] = (i * 7 + 3) % S;
    for (auto& u : R0) u = bf16_bits(frand());
    for (auto& u : winj) u = bf16_bits(frand());
    float* dpairs = dup(pairs), *dpw = dup(pw), *dey = dup(ey), *dsg = dup(sg),
          *dw4 = dup(w4), *dsvh = dup(svh), *dy = dup(y), *dhw = dup(hw),
          *dpin = dup(pin);
    int* dpid = dup(pid);
    uint16_t* dwinj = dup(winj);
    float* dout = dalloc(P * D);
    const float eps = 1e-6f;
    auto getu16 = [&](const uint16_t* p, size_t n) {
      std::vector<uint16_t> v(n);
      TCK(hipMemcpy(v.data(), p, n * 2, hipMemcpyDeviceToHost));
      return v;
    };
    auto bitdiff = [&](const char* name, const std::vector<uint16_t>& a,
                       const std::vector<uint16_t>& b) {
      size_t mm = 0;
      for (size_t i = 0; i < a.size(); i++) mm += a[i] != b[i];
      check(name, (double)mm, 0);
    };
    auto bitdifff = [&](const char* name, const std::vector<float>& a,
                        const std::vector<float>& b) {
      size_t mm = 0;
      for (size_t i = 0; i < a.size(); i++) mm += memcmp(&a[i], &b[i], 4) != 0;
      check(name, (double)mm, 0);
    };
    auto mkR = [&] { return dup(R0); };

    // w4b: k_moe_reduce_pw_sg -> out + k_gr_write_b_hc_bf16 == *_hc
    uint16_t* dR1 = mkR();
    k_moe_reduce_pw_sg<10><<<dim3(D / 256, P), 256>>>(dpairs, dpid, dpw, dey, dsg,
                                                      dout, P, D);
    k_gr_write_b_hc_bf16<<<(P * D + 255) / 256, 256>>>(dw4, dR1, dout, D, B, P);
    uint16_t* dR2 = mkR();
    k_moe_reduce_pw_sg_hc<10><<<dim3(D / 256, P), 256>>>(dpairs, dpid, dpw, dey, dsg,
                                                         dw4, dR2, P, D);
    bitdiff("hcw_reduce_pw_sg", getu16(dR1, R0.size()), getu16(dR2, R0.size()));
    TCK(hipFree(dR1));
    TCK(hipFree(dR2));

    // v2: k_v2_reduce_rot -> out + k_gr_write_b_hc_bf16 == *_hc
    const unsigned waves = (unsigned)P * (D / 128);
    uint16_t* dR3 = mkR();
    k_v2_reduce_rot<10><<<(waves + 7) / 8, 256>>>(dpairs, dpid, dpw, dsvh, dey, dsg,
                                                  dout, P, D);
    k_gr_write_b_hc_bf16<<<(P * D + 255) / 256, 256>>>(dw4, dR3, dout, D, B, P);
    uint16_t* dR4 = mkR();
    k_v2_reduce_rot_hc<10><<<(waves + 7) / 8, 256>>>(dpairs, dpid, dpw, dsvh, dey,
                                                   dsg, dw4, dR4, P, D);
    bitdiff("hcw_v2_reduce_rot", getu16(dR3, R0.size()), getu16(dR4, R0.size()));
    TCK(hipFree(dR3));
    TCK(hipFree(dR4));

    // Scatter kernel: y path unchanged vs the pre-edit copy, and the split
    // flow (k_inj_psum -> pre-write -> scatter y=null) matches the old fused
    // scatter bit for bit (R, Rhat, pout).
    uint16_t *dRh1, *dRh2, *dRh3;
    float *dpo1, *dpo2, *dpo3;
    TCK(hipMalloc(&dRh1, R0.size() * 2));
    TCK(hipMalloc(&dRh2, R0.size() * 2));
    TCK(hipMalloc(&dRh3, R0.size() * 2));
    TCK(hipMalloc(&dpo1, pin.size() * 4));
    TCK(hipMalloc(&dpo2, pin.size() * 4));
    TCK(hipMalloc(&dpo3, pin.size() * 4));
    const unsigned sgrid = 4 * ((P + 3) / 4);
    uint16_t* dR5 = mkR();
    k_gr_scatter_norm_inj_bf16_old<4><<<sgrid, 256>>>(nullptr, dpin, dR5, dy, dhw,
                                                      dRh1, dwinj, dpo1, D, P, eps);
    uint16_t* dR6 = mkR();
    k_gr_scatter_norm_inj_bf16<4><<<sgrid, 256>>>(nullptr, dpin, dR6, dy, dhw, dRh2,
                                                  dwinj, dpo2, D, P, eps);
    bitdiff("hcw_scat_ypath_R", getu16(dR5, R0.size()), getu16(dR6, R0.size()));
    bitdiff("hcw_scat_ypath_Rhat", getu16(dRh1, R0.size()), getu16(dRh2, R0.size()));
    bitdifff("hcw_scat_ypath_pout", dget(dpo1, pin.size()), dget(dpo2, pin.size()));
    TCK(hipFree(dR5));
    TCK(hipFree(dR6));
    // split flow: dR7 pre-written with the psum inject gates, then norm-only
    uint16_t* dR7 = mkR();
    k_inj_psum<<<(P * 4 + 255) / 256, 256>>>(dpin, dw4, P);
    k_gr_write_b_hc_bf16<<<(P * D + 255) / 256, 256>>>(dw4, dR7, dy, D, B, P);
    k_gr_scatter_norm_inj_bf16<4, false><<<sgrid, 256>>>(nullptr, nullptr, dR7,
                                                         (const float*)nullptr,
                                                         dhw, dRh3, dwinj, dpo3, D, P, eps);
    uint16_t* dR8 = mkR();
    k_gr_scatter_norm_inj_bf16_old<4><<<sgrid, 256>>>(nullptr, dpin, dR8, dy, dhw,
                                                      dRh1, dwinj, dpo1, D, P, eps);
    bitdiff("hcw_scat_split_R", getu16(dR8, R0.size()), getu16(dR7, R0.size()));
    bitdiff("hcw_scat_split_Rhat", getu16(dRh1, R0.size()), getu16(dRh3, R0.size()));
    bitdifff("hcw_scat_split_pout", dget(dpo1, pin.size()), dget(dpo3, pin.size()));
    TCK(hipFree(dR7));
    TCK(hipFree(dR8));
    TCK(hipFree(dRh1));
    TCK(hipFree(dRh2));
    TCK(hipFree(dRh3));
    TCK(hipFree(dpo1));
    TCK(hipFree(dpo2));
    TCK(hipFree(dpo3));
    TCK(hipFree(dpairs));
    TCK(hipFree(dpw));
    TCK(hipFree(dey));
    TCK(hipFree(dsg));
    TCK(hipFree(dw4));
    TCK(hipFree(dsvh));
    TCK(hipFree(dy));
    TCK(hipFree(dhw));
    TCK(hipFree(dpin));
    TCK(hipFree(dpid));
    TCK(hipFree(dwinj));
    TCK(hipFree(dout));
  }

  // ---- 7. k_f32_to_bf16 with row stride ----
  {
    const int P = 3, N = 100, XS = 160;  // N deliberately not multiple of anything
    std::vector<float> x(P * XS);
    for (auto& v : x) v = frand() * 10.f;
    float* dx = dup(x);
    uint16_t* dout;
    TCK(hipMalloc(&dout, P * N * 2));
    k_f32_to_bf16<<<(P * N + 255) / 256, 256>>>(dx, dout, XS, P, N);
    std::vector<uint16_t> o(P * N);
    TCK(hipMemcpy(o.data(), dout, P * N * 2, hipMemcpyDeviceToHost));
    double mx = 0;
    for (int t = 0; t < P; t++)
      for (int i = 0; i < N; i++) {
        uint32_t u = (uint32_t)o[t * N + i] << 16;
        float f;
        memcpy(&f, &u, 4);
        mx = std::max(mx, (double)fabs(f - bf16_round(x[t * XS + i])));
      }
    check("f32_to_bf16_stride", mx, 1e-6);
    TCK(hipFree(dx));
    TCK(hipFree(dout));
  }

  // ---- 7b. k_f32_to_bf16_v4: vectorized path, must be bit-exact vs scalar ----
  {
    const int P = 5, N = 104, XS = 160;  // N%4==0 and XS%4==0 required by v4
    std::vector<float> x(P * XS);
    for (auto& v : x) v = frand() * 10.f;
    float* dx = dup(x);
    uint16_t *dout, *dout4;
    TCK(hipMalloc(&dout, P * N * 2));
    TCK(hipMalloc(&dout4, P * N * 2));
    k_f32_to_bf16<<<(P * N + 255) / 256, 256>>>(dx, dout, XS, P, N);
    k_f32_to_bf16_v4<<<(P * N / 4 + 255) / 256, 256>>>(dx, dout4, XS, P, N);
    std::vector<uint16_t> o(P * N), o4(P * N);
    TCK(hipMemcpy(o.data(), dout, P * N * 2, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(o4.data(), dout4, P * N * 2, hipMemcpyDeviceToHost));
    double mx = 0;
    for (int i = 0; i < P * N; i++)
      mx = std::max(mx, (double)fabs((int)o[i] - (int)o4[i]));
    check("f32_to_bf16_v4", mx, 1e-6);
    TCK(hipFree(dx));
    TCK(hipFree(dout));
    TCK(hipFree(dout4));
  }

  // ---- 8. k_rope_b: per-row positions, must match k_rope semantics ----
  {
    const int P = 37, NH = 24, DH = 256, ROT = 64;
    std::vector<float> v(P * NH * DH);
    for (auto& x : v) x = frand();
    float* dv = dup(v);
    ensure_rope_tab(1e7, ROT);
    k_rope_b<<<dim3((NH * 32 + 127) / 128, P), 128>>>(dv, NH, DH, ROT, 1e7);
    std::vector<float> out(P * NH * DH);
    TCK(hipMemcpy(out.data(), dv, out.size() * 4, hipMemcpyDeviceToHost));
    std::vector<float> ref = v;
    for (int t = 0; t < P; t++)
      for (int h = 0; h < NH; h++)
        for (int i = 0; i < ROT / 2; i++) {
          double ang = t * pow(1e7, -2.0 * i / ROT);
          float cs = (float)cos(ang), sn = (float)sin(ang);
          float* p = ref.data() + ((size_t)t * NH + h) * DH;
          float x0 = p[i], x1 = p[i + ROT / 2];
          p[i] = x0 * cs - x1 * sn;
          p[i + ROT / 2] = x0 * sn + x1 * cs;
        }
    double mabs = 0;  // abs diff: rel metric blows up on near-zero rotated values
    for (size_t i = 0; i < out.size(); i++)
      mabs = std::max(mabs, (double)fabs(out[i] - ref[i]));
    printf("rope_b                       maxabs=%.3e tol=1e-05  %s\n", mabs,
           mabs <= 1e-5 ? "PASS" : "FAIL");
    if (mabs > 1e-5) fails++;
    TCK(hipFree(dv));
  }

  // ---- 9. k_qsa_flash vs CPU two-pass softmax reference (tail block P=37) ----
  for (int P : {37, 64}) {
    const int HQ = 24, HKV = 2, DH = 256;
    std::vector<float> q((size_t)P * HQ * DH), kv((size_t)P * HKV * DH);
    for (auto& x : q) x = frand();
    for (auto& x : kv) x = frand();
    // kc/vc hold the same P rows (pos 0..P-1), interleaved by kv head
    float *dq = dup(q), *dkc = dup(kv), *dvc = dup(kv);
    float* dout = dalloc((size_t)P * HQ * DH);
    char nm[64];
    k_qsa_flash<<<dim3((P + 15) / 16, HQ), 128>>>(dq, dkc, dvc, dout, P, DH, HKV, HQ);
    std::vector<float> out = dget(dout, (size_t)P * HQ * DH);
    std::vector<float> ref((size_t)P * HQ * DH);
    float scale = 1.f / sqrtf((float)DH);
    for (int t = 0; t < P; t++)
      for (int h = 0; h < HQ; h++) {
        int kvh = h / (HQ / HKV);
        const float* qh = q.data() + ((size_t)t * HQ + h) * DH;
        float mx = -1e30f;
        std::vector<float> s(t + 1);
        for (int p = 0; p <= t; p++) {
          const float* kp = kv.data() + ((size_t)p * HKV + kvh) * DH;
          float a = 0;
          for (int i = 0; i < DH; i++) a += qh[i] * kp[i];
          s[p] = a * scale;
          mx = std::max(mx, s[p]);
        }
        float se = 0;
        for (int p = 0; p <= t; p++) se += expf(s[p] - mx);
        for (int i = 0; i < DH; i++) {
          float a = 0;
          for (int p = 0; p <= t; p++)
            a += expf(s[p] - mx) / se * kv[((size_t)p * HKV + kvh) * DH + i];
          ref[((size_t)t * HQ + h) * DH + i] = a;
        }
      }
    snprintf(nm, sizeof nm, "qsa_flash_P%d", P);
    double mabs = 0, mrel = 0;
    for (size_t i = 0; i < out.size(); i++) {
      double d = fabs((double)out[i] - ref[i]);
      mabs = std::max(mabs, d);
      if (fabs((double)ref[i]) > 1e-3) mrel = std::max(mrel, d / fabs((double)ref[i]));
    }
    printf("%-28s maxabs=%.3e maxrel=%.3e  %s\n", nm, mabs, mrel,
           (mabs <= 1e-4 && mrel <= 1e-3) ? "PASS" : "FAIL");
    if (mabs > 1e-4 || mrel > 1e-3) fails++;
    TCK(hipFree(dq));
    TCK(hipFree(dkc));
    TCK(hipFree(dvc));
    TCK(hipFree(dout));
  }

  // ---- 9b. k_qsa_flash over a BF16 KV cache (loads expand to fp32) ----
  for (int P : {37, 64}) {
    const int HQ = 24, HKV = 2, DH = 256;
    std::vector<float> q((size_t)P * HQ * DH), kv((size_t)P * HKV * DH);
    for (auto& x : q) x = frand();
    for (auto& x : kv) x = frand();
    // The GPU reads the rounded bits; the CPU reference uses the same values.
    std::vector<uint16_t> kvb(kv.size());
    std::vector<float> kvr(kv.size());
    for (size_t i = 0; i < kv.size(); i++) {
      kvb[i] = bf16_bits(kv[i]);
      kvr[i] = bf16_round(kv[i]);
    }
    float* dq = dup(q);
    uint16_t *dkc = dup(kvb), *dvc = dup(kvb);
    float* dout = dalloc((size_t)P * HQ * DH);
    char nm[64];
    k_qsa_flash<false, false, uint16_t>
        <<<dim3((P + 15) / 16, HQ), 128>>>(dq, dkc, dvc, dout, P, DH, HKV, HQ);
    std::vector<float> out = dget(dout, (size_t)P * HQ * DH);
    std::vector<float> ref((size_t)P * HQ * DH);
    float scale = 1.f / sqrtf((float)DH);
    for (int t = 0; t < P; t++)
      for (int h = 0; h < HQ; h++) {
        int kvh = h / (HQ / HKV);
        const float* qh = q.data() + ((size_t)t * HQ + h) * DH;
        float mx = -1e30f;
        std::vector<float> s(t + 1);
        for (int p = 0; p <= t; p++) {
          const float* kp = kvr.data() + ((size_t)p * HKV + kvh) * DH;
          float a = 0;
          for (int i = 0; i < DH; i++) a += qh[i] * kp[i];
          s[p] = a * scale;
          mx = std::max(mx, s[p]);
        }
        float se = 0;
        for (int p = 0; p <= t; p++) se += expf(s[p] - mx);
        for (int i = 0; i < DH; i++) {
          float a = 0;
          for (int p = 0; p <= t; p++)
            a += expf(s[p] - mx) / se * kvr[((size_t)p * HKV + kvh) * DH + i];
          ref[((size_t)t * HQ + h) * DH + i] = a;
        }
      }
    snprintf(nm, sizeof nm, "qsa_flash_bf16_P%d", P);
    double mabs = 0, mrel = 0;
    for (size_t i = 0; i < out.size(); i++) {
      double d = fabs((double)out[i] - ref[i]);
      mabs = std::max(mabs, d);
      if (fabs((double)ref[i]) > 1e-3) mrel = std::max(mrel, d / fabs((double)ref[i]));
    }
    printf("%-28s maxabs=%.3e maxrel=%.3e  %s\n", nm, mabs, mrel,
           (mabs <= 1e-4 && mrel <= 1e-3) ? "PASS" : "FAIL");
    if (mabs > 1e-4 || mrel > 1e-3) fails++;
    TCK(hipFree(dq));
    TCK(hipFree(dkc));
    TCK(hipFree(dvc));
    TCK(hipFree(dout));
  }

  // ---- 9c. k_qsa_step over FP32 and BF16 KV caches (dense, visible=100) ----
  for (int bf = 0; bf < 2; bf++) {
    const int HQ = 24, HKV = 2, DH = 256, VIS = 100;
    std::vector<float> q(HQ * DH), kv((size_t)VIS * HKV * DH);
    for (auto& x : q) x = frand();
    for (auto& x : kv) x = frand();
    std::vector<float> kvr = kv;
    if (bf)
      for (auto& x : kvr) x = bf16_round(x);
    float* dq = dup(q);
    float* dout = dalloc(HQ * DH);
    int pos = VIS - 1;
    int* dpos;
    TCK(hipMalloc(&dpos, 4));
    TCK(hipMemcpy(dpos, &pos, 4, hipMemcpyHostToDevice));
    if (bf) {
      std::vector<uint16_t> kvb(kv.size());
      for (size_t i = 0; i < kv.size(); i++) kvb[i] = bf16_bits(kv[i]);
      uint16_t *dkc = dup(kvb), *dvc = dup(kvb);
      k_qsa_step<uint16_t><<<HQ, 256>>>(dq, dkc, dvc, dout, dpos, DH, HKV, HQ);
      TCK(hipFree(dkc));
      TCK(hipFree(dvc));
    } else {
      float *dkc = dup(kv), *dvc = dup(kv);
      k_qsa_step<float><<<HQ, 256>>>(dq, dkc, dvc, dout, dpos, DH, HKV, HQ);
      TCK(hipFree(dkc));
      TCK(hipFree(dvc));
    }
    std::vector<float> out = dget(dout, HQ * DH);
    std::vector<float> ref(HQ * DH);
    float scale = 1.f / sqrtf((float)DH);
    for (int h = 0; h < HQ; h++) {
      int kvh = h / (HQ / HKV);
      const float* qh = q.data() + (size_t)h * DH;
      float mx = -1e30f;
      std::vector<float> s(VIS);
      for (int p = 0; p < VIS; p++) {
        const float* kp = kvr.data() + ((size_t)p * HKV + kvh) * DH;
        float a = 0;
        for (int i = 0; i < DH; i++) a += qh[i] * kp[i];
        s[p] = a * scale;
        mx = std::max(mx, s[p]);
      }
      float se = 0;
      for (int p = 0; p < VIS; p++) se += expf(s[p] - mx);
      for (int i = 0; i < DH; i++) {
        float a = 0;
        for (int p = 0; p < VIS; p++)
          a += expf(s[p] - mx) / se * kvr[((size_t)p * HKV + kvh) * DH + i];
        ref[(size_t)h * DH + i] = a;
      }
    }
    double mabs = 0, mrel = 0;
    for (size_t i = 0; i < out.size(); i++) {
      double d = fabs((double)out[i] - ref[i]);
      mabs = std::max(mabs, d);
      if (fabs((double)ref[i]) > 1e-3) mrel = std::max(mrel, d / fabs((double)ref[i]));
    }
    printf("%-28s maxabs=%.3e maxrel=%.3e  %s\n", bf ? "qsa_step_bf16" : "qsa_step_fp32",
           mabs, mrel, (mabs <= 1e-4 && mrel <= 1e-3) ? "PASS" : "FAIL");
    if (mabs > 1e-4 || mrel > 1e-3) fails++;
    TCK(hipFree(dq));
    TCK(hipFree(dout));
    TCK(hipFree(dpos));
  }

  // ---- 9d. k_store_kv_bf16: bit-exact RNE store, other slots untouched ----
  {
    const int NT = 8, POS = 3;
    std::vector<float> kb(512), vb(512);
    for (auto& x : kb) x = frand();
    for (auto& x : vb) x = frand();
    float* dkb = dup(kb);
    float* dvb = dup(vb);
    uint16_t *dkc, *dvc;
    TCK(hipMalloc(&dkc, (size_t)NT * 512 * 2));
    TCK(hipMalloc(&dvc, (size_t)NT * 512 * 2));
    TCK(hipMemset(dkc, 0xEE, (size_t)NT * 512 * 2));
    TCK(hipMemset(dvc, 0xEE, (size_t)NT * 512 * 2));
    int pos = POS;
    int* dpos;
    TCK(hipMalloc(&dpos, 4));
    TCK(hipMemcpy(dpos, &pos, 4, hipMemcpyHostToDevice));
    k_store_kv_bf16<<<2, 256>>>(dkb, dvb, dkc, dvc, dpos);
    TCK(hipGetLastError());
    std::vector<uint16_t> kc((size_t)NT * 512), vc((size_t)NT * 512);
    TCK(hipMemcpy(kc.data(), dkc, (size_t)NT * 512 * 2, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(vc.data(), dvc, (size_t)NT * 512 * 2, hipMemcpyDeviceToHost));
    double bad = 0;
    for (int t = 0; t < NT; t++)
      for (int i = 0; i < 512; i++) {
        uint16_t ek = t == POS ? bf16_bits(kb[i]) : (uint16_t)0xEEEE;
        uint16_t ev = t == POS ? bf16_bits(vb[i]) : (uint16_t)0xEEEE;
        if (kc[(size_t)t * 512 + i] != ek) bad++;
        if (vc[(size_t)t * 512 + i] != ev) bad++;
      }
    check("qsa_store_bf16_bits", bad, 0);
    TCK(hipFree(dkb));
    TCK(hipFree(dvb));
    TCK(hipFree(dkc));
    TCK(hipFree(dvc));
    TCK(hipFree(dpos));
  }

  // ---- 9d2. BTV transposed V cache: decode store + snapshot rebuild ----
  // k_store_kv_bf16(vct) must write slot pos%4 of block pos/4 with the same
  // bits as the row-major cache; k_bf16_rows_to_bt must reproduce the
  // k_f32_to_bf16_v4_bt layout from the row-major cache for [r0, r1), zero
  // the slots >= r1 of the trailing partial block and leave the rest untouched.
  {
    const int NT = 13, NB = (NT + 3) / 4;
    std::vector<float> v((size_t)NT * 512), kb(512);
    for (auto& x : v) x = frand();
    for (auto& x : kb) x = frand();
    std::vector<uint16_t> vrow((size_t)NT * 512);
    for (size_t i = 0; i < vrow.size(); i++) vrow[i] = bf16_bits(v[i]);
    float* dv = dup(v);
    float* dkb = dup(kb);
    uint16_t *dkc, *dvc, *dref, *dst, *dreb;
    const size_t vt_n = (size_t)NB * 512 * 4;
    TCK(hipMalloc(&dkc, (size_t)NT * 512 * 2));
    TCK(hipMalloc(&dvc, (size_t)NT * 512 * 2));
    TCK(hipMalloc(&dref, vt_n * 2));
    TCK(hipMalloc(&dst, vt_n * 2));
    TCK(hipMalloc(&dreb, vt_n * 2));
    TCK(hipMemset(dref, 0xEE, vt_n * 2));
    TCK(hipMemset(dst, 0xEE, vt_n * 2));
    TCK(hipMemset(dreb, 0xEE, vt_n * 2));
    // reference: the production prefill writer over all NT rows
    k_f32_to_bf16_v4_bt<<<(unsigned)((NB * 512 + 255) / 256), 256>>>(dv, dref, 512,
                                                                     NT, 512, 0);
    TCK(hipGetLastError());
    // decode path: one k_store_kv_bf16 per position
    int* dpos;
    TCK(hipMalloc(&dpos, 4));
    for (int t = 0; t < NT; t++) {
      TCK(hipMemcpy(dpos, &t, 4, hipMemcpyHostToDevice));
      k_store_kv_bf16<<<2, 256>>>(dkb, dv + (size_t)t * 512, dkc, dvc, dpos, dst);
      TCK(hipGetLastError());
    }
    auto get16 = [](const uint16_t* p, size_t n) {
      std::vector<uint16_t> h(n);
      TCK(hipMemcpy(h.data(), p, n * 2, hipMemcpyDeviceToHost));
      return h;
    };
    std::vector<uint16_t> ref = get16(dref, vt_n), st = get16(dst, vt_n);
    std::vector<uint16_t> vcd = get16(dvc, (size_t)NT * 512);
    // slots >= NT of the trailing partial block: the prefill writer zeroes
    // them (k_qsa_wmma<true> WMMA output depends on masked V bits), the
    // decode store leaves them alone (next prefill rewrites from its base)
    double bad_st = 0;
    for (size_t i = 0; i < vt_n; i++)
      bad_st += (int)(i / 2048) * 4 + (int)(i % 4) < NT ? st[i] != ref[i] : ref[i] != 0;
    for (size_t i = 0; i < vcd.size(); i++) bad_st += vcd[i] != vrow[i];
    check("qsa_store_bf16_vct_bits", bad_st, 0);
    // rebuild a ragged sub-range [r0, r1) from the row-major cache
    const int r0 = 2, r1 = 11;
    uint16_t* dvrow = dup(vrow);
    const int nb = (r1 + 3) / 4 - r0 / 4;
    k_bf16_rows_to_bt<<<(unsigned)((nb * 512 + 255) / 256), 256>>>(dvrow, dreb, r0, r1);
    TCK(hipGetLastError());
    std::vector<uint16_t> reb = get16(dreb, vt_n);
    double bad_rb = 0;
    for (int b = 0; b < NB; b++)
      for (int i = 0; i < 512; i++)
        for (int s = 0; s < 4; s++) {
          const size_t o = ((size_t)b * 512 + i) * 4 + s;
          const int t = b * 4 + s;
          const uint16_t e = t < r0 ? (uint16_t)0xEEEE
                             : t < r1 ? ref[o]
                             : b == (r1 - 1) / 4 ? (uint16_t)0 : (uint16_t)0xEEEE;
          bad_rb += reb[o] != e;
        }
    check("qsa_bt_rebuild_bits", bad_rb, 0);
    TCK(hipFree(dv));
    TCK(hipFree(dkb));
    TCK(hipFree(dkc));
    TCK(hipFree(dvc));
    TCK(hipFree(dref));
    TCK(hipFree(dst));
    TCK(hipFree(dreb));
    TCK(hipFree(dvrow));
    TCK(hipFree(dpos));
  }

  // ---- 9e. k_qsa_flash_bf16: sparse SharedV prefill over a BF16 KV cache ----
  // Mirrors the production BF16-mode launch in qsa_flash_b<uint16_t>: grid
  // (P-2051, 2), per-token top-512 block tables, 2048-slot block window plus
  // the incomplete tail (ntok = 2048 + visible%4; P=2056 covers tails 0..3).
  // Q is fp32 global (the kernel stages it to bf16 LDS with f2bf RNE), K/V
  // come from the bf16 cache, so the CPU reference computes in fp32 from the
  // same bf16-rounded q/k/v values, so the residual error is pure fp32
  // accumulation-order noise (measured maxabs 1.7e-7, maxrel 3.3e-5) and the
  // 9/9b tolerance applies. (The 2.8e-3 figure in the 32K bench was against
  // the fp32 kernel on *unrounded* inputs — a different comparison.)
  {
    const int P = 2056, HQ = 24, HKV = 2, DH = 256, FIRST = 2051;
    std::vector<float> q((size_t)P * HQ * DH), k((size_t)P * HKV * DH),
        v((size_t)P * HKV * DH);
    for (auto& x : q) x = frand();
    for (auto& x : k) x = frand();
    for (auto& x : v) x = frand();
    // The GPU reads the rounded bits; the CPU reference uses the same values.
    std::vector<float> qr(q.size()), kr(k.size()), vr(v.size());
    std::vector<uint16_t> kb(k.size()), vb(v.size());
    for (size_t i = 0; i < q.size(); i++) qr[i] = bf16_round(q[i]);
    for (size_t i = 0; i < k.size(); i++) {
      kb[i] = bf16_bits(k[i]);
      kr[i] = bf16_round(k[i]);
      vb[i] = bf16_bits(v[i]);
      vr[i] = bf16_round(v[i]);
    }
    std::vector<int> sel((size_t)P * 512, -1);
    for (int t = FIRST; t < P; t++) {
      int n = (t + 1) / 4;
      std::vector<int> blocks(n);
      for (int i = 0; i < n; i++) blocks[i] = i;
      std::shuffle(blocks.begin(), blocks.end(), rng);
      blocks.resize(512);
      std::sort(blocks.begin(), blocks.end());  // production ids are sorted
      for (int i = 0; i < 512; i++) sel[(size_t)t * 512 + i] = blocks[i];
    }
    float* dq = dup(q);
    uint16_t *dkc = dup(kb), *dvc = dup(vb);
    int* dsel = dup(sel);
    float* dout = dalloc((size_t)P * HQ * DH);
    k_qsa_flash_bf16<uint16_t><<<dim3(P - FIRST, HKV), 128>>>(
        dq, dkc, dvc, dout, P, DH, HKV, HQ, dsel + (size_t)FIRST * 512, FIRST);
    std::vector<float> out = dget(dout, (size_t)P * HQ * DH);
    std::vector<float> ref((size_t)P * HQ * DH, 0.f);
    float scale = 1.f / sqrtf((float)DH);
    for (int t = FIRST; t < P; t++) {
      int visible = t + 1;
      int ntok = 2048 + visible % 4;
      const int* blocks = sel.data() + (size_t)t * 512;
      for (int h = 0; h < HQ; h++) {
        int kvh = h / (HQ / HKV);
        const float* qh = qr.data() + ((size_t)t * HQ + h) * DH;
        float mx = -1e30f;
        std::vector<float> s(ntok);
        std::vector<int> src(ntok);
        for (int p = 0; p < ntok; p++) {
          src[p] = p < 2048 ? 4 * blocks[p / 4] + p % 4
                            : (visible / 4) * 4 + p - 2048;
          const float* kp = kr.data() + ((size_t)src[p] * HKV + kvh) * DH;
          float a = 0;
          for (int i = 0; i < DH; i++) a += qh[i] * kp[i];
          s[p] = a * scale;
          mx = std::max(mx, s[p]);
        }
        float se = 0;
        for (int p = 0; p < ntok; p++) se += expf(s[p] - mx);
        for (int i = 0; i < DH; i++) {
          float a = 0;
          for (int p = 0; p < ntok; p++)
            a += expf(s[p] - mx) / se * vr[((size_t)src[p] * HKV + kvh) * DH + i];
          ref[((size_t)t * HQ + h) * DH + i] = a;
        }
      }
    }
    double mabs = 0, mrel = 0;
    for (size_t i = 0; i < out.size(); i++) {
      double d = fabs((double)out[i] - ref[i]);
      mabs = std::max(mabs, d);
      if (fabs((double)ref[i]) > 1e-3) mrel = std::max(mrel, d / fabs((double)ref[i]));
    }
    printf("%-28s maxabs=%.3e maxrel=%.3e  %s\n", "qsa_flash_bf16lds_sp", mabs, mrel,
           (mabs <= 1e-4 && mrel <= 1e-3) ? "PASS" : "FAIL");
    if (mabs > 1e-4 || mrel > 1e-3) fails++;
    TCK(hipFree(dq));
    TCK(hipFree(dkc));
    TCK(hipFree(dvc));
    TCK(hipFree(dsel));
    TCK(hipFree(dout));
  }

  // ---- 9f. decode sparse flash: Split grid + combine vs unsplit reference ----
  // Same kernel, same per-chunk math; only the online-softmax grouping differs
  // (fp32 association), so expect ~1e-6, not bit-exact.
  {
    const int HQ = 24, HKV = 2, DH = 256, TOKEN = 2100;  // visible = 2101
    const int VIS = TOKEN + 1, NROW = 2112;
    std::vector<float> q(HQ * DH), k((size_t)NROW * HKV * DH),
        v((size_t)NROW * HKV * DH);
    for (auto& x : q) x = frand();
    for (auto& x : k) x = frand();
    for (auto& x : v) x = frand();
    std::vector<int> sel(512);
    for (int i = 0; i < 512; i++) sel[i] = rng() % 525;  // 4*524+3 = 2099 < VIS
    std::sort(sel.begin(), sel.end());
    float* dq = dup(q);
    float *dkc = dup(k), *dvc = dup(v);
    int* dsel = dup(sel);
    int* dpos = dup(std::vector<int>{TOKEN});
    float *dout1 = dalloc(HQ * DH), *dout2 = dalloc(HQ * DH);
    float* dpacc = dalloc((size_t)HKV * QSA_DEC_NSPLIT * (HQ / HKV) * DH);
    float* dpml = dalloc((size_t)HKV * QSA_DEC_NSPLIT * (HQ / HKV) * 2);
    k_qsa_flash<true, false, float><<<dim3(1, HKV), 128>>>(
        dq, dkc, dvc, dout1, 1, DH, HKV, HQ, dsel, 0, dpos);
    k_qsa_flash<true, false, float, true><<<dim3(QSA_DEC_NSPLIT, HKV), 128>>>(
        dq, dkc, dvc, dout2, 1, DH, HKV, HQ, dsel, 0, dpos, dpacc, dpml);
    k_qsa_flash_combine<<<dim3(HQ / HKV, HKV), 64>>>(dpml, dpacc, dout2,
                                                     HQ / HKV, DH, dpos);
    std::vector<float> o1 = dget(dout1, HQ * DH), o2 = dget(dout2, HQ * DH);
    double mabs = 0, mrel = 0;
    for (size_t i = 0; i < o1.size(); i++) {
      double d = fabs((double)o1[i] - o2[i]);
      mabs = std::max(mabs, d);
      if (fabs((double)o1[i]) > 1e-3) mrel = std::max(mrel, d / fabs((double)o1[i]));
    }
    printf("%-28s maxabs=%.3e maxrel=%.3e  %s\n", "qsa_flash_dec_split", mabs, mrel,
           (mabs <= 1e-4 && mrel <= 1e-3) ? "PASS" : "FAIL");
    if (mabs > 1e-4 || mrel > 1e-3) fails++;
    TCK(hipFree(dq));
    TCK(hipFree(dkc));
    TCK(hipFree(dvc));
    TCK(hipFree(dsel));
    TCK(hipFree(dpos));
    TCK(hipFree(dout1));
    TCK(hipFree(dout2));
    TCK(hipFree(dpacc));
    TCK(hipFree(dpml));
  }

  // ---- 9g. k_qsa_wmma6 (dim-split, 128 thr) vs k_qsa_wmma<true> + CPU ref ----
  // Same sparse setup as 9e, plus the transposed-V cache both WMMA kernels
  // read (vct[tok/4][kvh][dim][slot4]). Both kernels use bf16 P + WMMA
  // accumulation, so neither is bitwise fp32: v6 must land within 3x of v5's
  // measured error against the fp32 CPU reference (hard cap 1e-2).
  {
    const int P = 2056, HQ = 24, HKV = 2, DH = 256, FIRST = 2051;
    std::vector<float> q((size_t)P * HQ * DH), k((size_t)P * HKV * DH),
        v((size_t)P * HKV * DH);
    for (auto& x : q) x = frand();
    for (auto& x : k) x = frand();
    for (auto& x : v) x = frand();
    std::vector<float> qr(q.size()), kr(k.size()), vr(v.size());
    std::vector<uint16_t> kb(k.size()), vb(v.size());
    for (size_t i = 0; i < q.size(); i++) qr[i] = bf16_round(q[i]);
    for (size_t i = 0; i < k.size(); i++) {
      kb[i] = bf16_bits(k[i]);
      kr[i] = bf16_round(k[i]);
      vb[i] = bf16_bits(v[i]);
      vr[i] = bf16_round(v[i]);
    }
    std::vector<int> sel((size_t)P * 512, -1);
    for (int t = FIRST; t < P; t++) {
      int n = (t + 1) / 4;
      std::vector<int> blocks(n);
      for (int i = 0; i < n; i++) blocks[i] = i;
      std::shuffle(blocks.begin(), blocks.end(), rng);
      blocks.resize(512);
      std::sort(blocks.begin(), blocks.end());
      for (int i = 0; i < 512; i++) sel[(size_t)t * 512 + i] = blocks[i];
    }
    // transposed V cache, same bits the production k_f32_to_bf16_v4_bt emits
    std::vector<uint16_t> vct(((size_t)(P + 3) / 4) * HKV * DH * 4, 0);
    for (int t = 0; t < P; t++)
      for (int h = 0; h < HKV; h++)
        for (int d = 0; d < DH; d++)
          vct[(((size_t)(t / 4) * HKV + h) * DH + d) * 4 + t % 4] =
              vb[((size_t)t * HKV + h) * DH + d];
    float* dq = dup(q);
    uint16_t *dkc = dup(kb), *dvc = dup(vb), *dvct = dup(vct);
    int* dsel = dup(sel);
    float *dout5 = dalloc((size_t)P * HQ * DH), *dout6 = dalloc((size_t)P * HQ * DH),
          *dout7 = dalloc((size_t)P * HQ * DH);
    const int* sel0 = dsel + (size_t)FIRST * 512;
    k_qsa_wmma<true><<<dim3(P - FIRST, HKV), 256>>>(dq, dkc, dvc, dvct, dout5, P,
                                                    DH, HKV, HQ, sel0, FIRST);
    TCK(hipGetLastError());
    k_qsa_wmma6<<<dim3(P - FIRST, HKV), 128>>>(dq, dkc, dvc, dvct, dout6, P, DH,
                                               HKV, HQ, sel0, FIRST);
    TCK(hipGetLastError());
    // row-major register-transpose path (no vct)
    k_qsa_wmma<false><<<dim3(P - FIRST, HKV), 256>>>(dq, dkc, dvc, nullptr, dout7,
                                                     P, DH, HKV, HQ, sel0, FIRST);
    TCK(hipGetLastError());
    std::vector<float> o5 = dget(dout5, (size_t)P * HQ * DH),
                       o6 = dget(dout6, (size_t)P * HQ * DH),
                       o7 = dget(dout7, (size_t)P * HQ * DH);
    // A1c: paged k_qsa_wmma<*, true> with a reversed page table over a
    // physically permuted copy of kc / vc / vct must be bitwise identical to
    // the contiguous launches above (only addresses change).
    {
      const int NPG = (P + KV_PAGE - 1) / KV_PAGE, PROWS = NPG * KV_PAGE;
      std::vector<int> ptab(NPG);
      for (int p = 0; p < NPG; p++) ptab[p] = NPG - 1 - p;
      auto prow = [&](int t) { return ptab[t / KV_PAGE] * KV_PAGE + t % KV_PAGE; };
      std::vector<uint16_t> kp((size_t)PROWS * HKV * DH, 0), vp(kp.size(), 0),
          vctp((size_t)(PROWS / 4) * HKV * DH * 4, 0);
      for (int t = 0; t < P; t++) {
        const int r = prow(t);
        for (int j = 0; j < HKV * DH; j++) {
          kp[(size_t)r * HKV * DH + j] = kb[(size_t)t * HKV * DH + j];
          vp[(size_t)r * HKV * DH + j] = vb[(size_t)t * HKV * DH + j];
          vctp[((size_t)(r / 4) * HKV * DH + j) * 4 + t % 4] =
              vb[(size_t)t * HKV * DH + j];
        }
      }
      uint16_t *dkp = dup(kp), *dvp = dup(vp), *dvctp = dup(vctp);
      int* dptab = dup(ptab);
      float *dp5 = dalloc((size_t)P * HQ * DH), *dp7 = dalloc((size_t)P * HQ * DH);
      k_qsa_wmma<true, true><<<dim3(P - FIRST, HKV), 256>>>(
          dq, dkp, dvp, dvctp, dp5, P, DH, HKV, HQ, sel0, FIRST, 0, dptab);
      TCK(hipGetLastError());
      k_qsa_wmma<false, true><<<dim3(P - FIRST, HKV), 256>>>(
          dq, dkp, dvp, nullptr, dp7, P, DH, HKV, HQ, sel0, FIRST, 0, dptab);
      TCK(hipGetLastError());
      std::vector<float> p5 = dget(dp5, (size_t)P * HQ * DH),
                         p7 = dget(dp7, (size_t)P * HQ * DH);
      size_t off = (size_t)FIRST * HQ * DH, cnt = (size_t)(P - FIRST) * HQ * DH;
      bool ok5 = memcmp(p5.data() + off, o5.data() + off, cnt * 4) == 0;
      bool ok7 = memcmp(p7.data() + off, o7.data() + off, cnt * 4) == 0;
      printf("%-28s %s\n", "qsa_wmma_btv_paged_bits", ok5 ? "PASS" : "FAIL");
      printf("%-28s %s\n", "qsa_wmma_rm_paged_bits", ok7 ? "PASS" : "FAIL");
      fails += !ok5;
      fails += !ok7;
      TCK(hipFree(dkp));
      TCK(hipFree(dvp));
      TCK(hipFree(dvctp));
      TCK(hipFree(dptab));
      TCK(hipFree(dp5));
      TCK(hipFree(dp7));
    }
    std::vector<float> ref((size_t)P * HQ * DH, 0.f);
    float scale = 1.f / sqrtf((float)DH);
    for (int t = FIRST; t < P; t++) {
      int visible = t + 1;
      int ntok = 2048 + visible % 4;
      const int* blocks = sel.data() + (size_t)t * 512;
      for (int h = 0; h < HQ; h++) {
        int kvh = h / (HQ / HKV);
        const float* qh = qr.data() + ((size_t)t * HQ + h) * DH;
        float mx = -1e30f;
        std::vector<float> s(ntok);
        std::vector<int> src(ntok);
        for (int p = 0; p < ntok; p++) {
          src[p] = p < 2048 ? 4 * blocks[p / 4] + p % 4
                            : (visible / 4) * 4 + p - 2048;
          const float* kp = kr.data() + ((size_t)src[p] * HKV + kvh) * DH;
          float a = 0;
          for (int i = 0; i < DH; i++) a += qh[i] * kp[i];
          s[p] = a * scale;
          mx = std::max(mx, s[p]);
        }
        float se = 0;
        for (int p = 0; p < ntok; p++) se += expf(s[p] - mx);
        for (int i = 0; i < DH; i++) {
          float a = 0;
          for (int p = 0; p < ntok; p++)
            a += expf(s[p] - mx) / se * vr[((size_t)src[p] * HKV + kvh) * DH + i];
          ref[((size_t)t * HQ + h) * DH + i] = a;
        }
      }
    }
    double mabs5 = 0, mrel5 = 0, mabs6 = 0, mrel6 = 0, mabs7 = 0, mrel7 = 0;
    for (size_t i = 0; i < ref.size(); i++) {
      double d5 = fabs((double)o5[i] - ref[i]), d6 = fabs((double)o6[i] - ref[i]),
             d7 = fabs((double)o7[i] - ref[i]);
      mabs5 = std::max(mabs5, d5);
      mabs6 = std::max(mabs6, d6);
      mabs7 = std::max(mabs7, d7);
      if (fabs((double)ref[i]) > 1e-3) {
        mrel5 = std::max(mrel5, d5 / fabs((double)ref[i]));
        mrel6 = std::max(mrel6, d6 / fabs((double)ref[i]));
        mrel7 = std::max(mrel7, d7 / fabs((double)ref[i]));
      }
    }
    // The 1e-2 absolute cap applies to maxabs; maxrel runs ~6e-2 for ALL
    // kernels (bf16 P on near-threshold ref elements), so its tolerance is
    // purely the 3x structural-bug bound relative to v5.
    double tola = std::min(3 * mabs5, 1e-2), tolr = 3 * mrel5;
    printf("%-28s maxabs=%.3e maxrel=%.3e  (reference row)\n", "qsa_wmma_btv", mabs5,
           mrel5);
    printf("%-28s maxabs=%.3e maxrel=%.3e tol=(%.1e, %.1e)  %s\n", "qsa_wmma6",
           mabs6, mrel6, tola, tolr,
           (mabs6 <= tola && mrel6 <= tolr) ? "PASS" : "FAIL");
    if (mabs6 > tola || mrel6 > tolr) fails++;
    printf("%-28s maxabs=%.3e maxrel=%.3e tol=(%.1e, %.1e)  %s\n",
           "qsa_wmma_rm", mabs7, mrel7, tola, tolr,
           (mabs7 <= tola && mrel7 <= tolr) ? "PASS" : "FAIL");
    if (mabs7 > tola || mrel7 > tolr) fails++;
    TCK(hipFree(dq));
    TCK(hipFree(dkc));
    TCK(hipFree(dvc));
    TCK(hipFree(dvct));
    TCK(hipFree(dsel));
    TCK(hipFree(dout5));
    TCK(hipFree(dout6));
    TCK(hipFree(dout7));
  }

  // ---- 9h. k_qsa_wmma_u（4-token 块并集, QWENOX_QSA_UNION）vs 9g 基线 + CPU ref ----
  // Three aligned groups per budget exercise the merge and WMMA kernels. Group 1's last
  // token list deliberately excludes its own block to exercise the merge
  // append + causal-override path. The merge output is checked exactly against
  // a host-side union; attention output uses the same 3x bound as 9g anchored
  // on qsa_wmma_btv (the union stream's key order differs per query, so the
  // result is not bitwise-equal to the per-token kernel).
  for (int budget : {512, 1024}) {
    const auto saved_rng = rng;
    TCK(hipMemcpyToSymbol(g_index_budget_d, &budget, sizeof(budget)));
    const int tokens = 4 * budget, cap = tokens + 4;
    const int P = tokens + 16, HQ = 24, HKV = 2, DH = 256, FIRST = tokens + 3, G0 = tokens + 4;
    const int NG = (P - G0) / 4;
    std::vector<float> q((size_t)P * HQ * DH), k((size_t)P * HKV * DH),
        v((size_t)P * HKV * DH);
    for (auto& x : q) x = frand();
    for (auto& x : k) x = frand();
    for (auto& x : v) x = frand();
    std::vector<float> qr(q.size()), kr(k.size()), vr(v.size());
    std::vector<uint16_t> kb(k.size()), vb(v.size());
    for (size_t i = 0; i < q.size(); i++) qr[i] = bf16_round(q[i]);
    for (size_t i = 0; i < k.size(); i++) {
      kb[i] = bf16_bits(k[i]);
      kr[i] = bf16_round(k[i]);
      vb[i] = bf16_bits(v[i]);
      vr[i] = bf16_round(v[i]);
    }
    std::vector<int> sel((size_t)P * budget, -1);
    for (int t = FIRST; t < P; t++) {
      int n = (t + 1) / 4;
      int own = t / 4;
      std::vector<int> blocks;
      // group 1's last token: exclude its own block (append path)
      int nmax = (t == G0 + 7) ? own : n;
      for (int i = 0; i < nmax; i++) blocks.push_back(i);
      std::shuffle(blocks.begin(), blocks.end(), rng);
      blocks.resize(budget);
      std::sort(blocks.begin(), blocks.end());
      for (int i = 0; i < budget; i++) sel[(size_t)t * budget + i] = blocks[i];
    }
    std::vector<uint16_t> vct(((size_t)(P + 3) / 4) * HKV * DH * 4, 0);
    for (int t = 0; t < P; t++)
      for (int h = 0; h < HKV; h++)
        for (int d = 0; d < DH; d++)
          vct[(((size_t)(t / 4) * HKV + h) * DH + d) * 4 + t % 4] =
              vb[((size_t)t * HKV + h) * DH + d];
    float* dq = dup(q);
    uint16_t *dkc = dup(kb), *dvc = dup(vb), *dvct = dup(vct);
    int* dsel = dup(sel);
    float* dout5 = dalloc((size_t)P * HQ * DH);
    float* doutu = dalloc((size_t)P * HQ * DH);
    uint32_t* dublk;
    uint16_t* dumask;
    int* ducount;
    TCK(hipMalloc(&dublk, (size_t)NG * cap * 4));
    TCK(hipMalloc(&dumask, (size_t)NG * cap * 2));
    TCK(hipMalloc(&ducount, NG * 4));
    const int* sel0 = dsel + (size_t)FIRST * budget;
    k_qsa_wmma<true><<<dim3(P - FIRST, HKV), 256>>>(dq, dkc, dvc, dvct, dout5, P,
                                                    DH, HKV, HQ, sel0, FIRST);
    TCK(hipGetLastError());
    launch_k_qsa_union_merge(NG, 1, 1, 128, 0, dsel, G0, dublk, dumask, ducount,
                             cap, 0, P, nullptr, nullptr);
    TCK(hipGetLastError());
    k_qsa_wmma_u<<<dim3(NG, HKV), 256>>>(dq, dkc, dvct, doutu, DH, HKV, HQ,
                                         dublk, dumask, ducount, cap, G0, 0);
    TCK(hipGetLastError());
    // host 侧精确校验 merge 输出（升序并集 + 掩码 + 自身块补登 + pad）
    {
      std::vector<uint32_t> hblk((size_t)NG * cap);
      std::vector<uint16_t> hmsk((size_t)NG * cap);
      std::vector<int> hcnt(NG);
      TCK(hipMemcpy(hblk.data(), dublk, hblk.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hmsk.data(), dumask, hmsk.size() * 2, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hcnt.data(), ducount, NG * 4, hipMemcpyDeviceToHost));
      int merge_bad = 0;
      for (int g = 0; g < NG; g++) {
        const int t0 = G0 + 4 * g, own = t0 / 4;
        std::map<int, uint32_t> u;
        for (int qi = 0; qi < 4; qi++)
          for (int i = 0; i < budget; i++) {
            int b = sel[(size_t)(t0 + qi) * budget + i];
            u[b] |= 0xFu << (4 * qi);
          }
        std::vector<std::pair<int, uint32_t>> exp(u.begin(), u.end());
        if (u.find(own) == u.end() || !(u[own] & (0xFu << 12)))
          exp.push_back({own, 0});  // 补登（mask=0）
        while (exp.size() & 3) exp.push_back({own - 1, 0});
        if ((int)exp.size() > cap || hcnt[g] != (int)exp.size()) {
          merge_bad++;
          continue;
        }
        for (size_t i = 0; i < exp.size(); i++)
          if (hblk[(size_t)g * cap + i] != (uint32_t)exp[i].first ||
              hmsk[(size_t)g * cap + i] != (uint16_t)exp[i].second)
            merge_bad++;
      }
      printf("%-28s %s\n", "qsa_union_merge", merge_bad ? "FAIL" : "PASS");
      fails += merge_bad != 0;
    }
    std::vector<float> o5 = dget(dout5, (size_t)P * HQ * DH),
                       ou = dget(doutu, (size_t)P * HQ * DH);
    std::vector<float> ref((size_t)P * HQ * DH, 0.f);
    float scale = 1.f / sqrtf((float)DH);
    for (int t = G0; t < P; t++) {
      int visible = t + 1;
      int ntok = tokens + visible % 4;
      const int* blocks = sel.data() + (size_t)t * budget;
      for (int h = 0; h < HQ; h++) {
        int kvh = h / (HQ / HKV);
        const float* qh = qr.data() + ((size_t)t * HQ + h) * DH;
        float mx = -1e30f;
        std::vector<float> s(ntok);
        std::vector<int> src(ntok);
        for (int p = 0; p < ntok; p++) {
          src[p] = p < tokens ? 4 * blocks[p / 4] + p % 4
                            : (visible / 4) * 4 + p - tokens;
          const float* kp = kr.data() + ((size_t)src[p] * HKV + kvh) * DH;
          float a = 0;
          for (int i = 0; i < DH; i++) a += qh[i] * kp[i];
          s[p] = a * scale;
          mx = std::max(mx, s[p]);
        }
        float se = 0;
        for (int p = 0; p < ntok; p++) se += expf(s[p] - mx);
        for (int i = 0; i < DH; i++) {
          float a = 0;
          for (int p = 0; p < ntok; p++)
            a += expf(s[p] - mx) / se * vr[((size_t)src[p] * HKV + kvh) * DH + i];
          ref[((size_t)t * HQ + h) * DH + i] = a;
        }
      }
    }
    double mabs5 = 0, mrel5 = 0, mabsu = 0, mrelu = 0, mabsuv = 0;
    for (int t = G0; t < P; t++)
      for (size_t i = (size_t)t * HQ * DH; i < (size_t)(t + 1) * HQ * DH; i++) {
        double d5 = fabs((double)o5[i] - ref[i]), du = fabs((double)ou[i] - ref[i]);
        mabs5 = std::max(mabs5, d5);
        mabsu = std::max(mabsu, du);
        mabsuv = std::max(mabsuv, (double)fabs(o5[i] - ou[i]));
        if (fabs((double)ref[i]) > 1e-3) {
          mrel5 = std::max(mrel5, d5 / fabs((double)ref[i]));
          mrelu = std::max(mrelu, du / fabs((double)ref[i]));
        }
      }
    double tola = std::min(3 * mabs5, 1e-2), tolr = 3 * mrel5;
    printf("%-28s maxabs=%.3e maxrel=%.3e  (reference row)\n", "qsa_wmma_btv_grp",
           mabs5, mrel5);
    printf("%-28s maxabs=%.3e maxrel=%.3e |o5-ou|=%.3e tol=(%.1e, %.1e)  %s\n",
           "qsa_wmma_u", mabsu, mrelu, mabsuv, tola, tolr,
           (mabsu <= tola && mrelu <= tolr) ? "PASS" : "FAIL");
    if (mabsu > tola || mrelu > tolr) fails++;
    // Fused sigmoid gate epilogue (qg_bf16 -> out_bf16) must be bit-identical
    // to unfused k_qsa_wmma / k_qsa_wmma_u + k_sigmoid_gate_bf16_v4.
    {
      const int QDIM = HQ * DH;
      std::mt19937 rng_qg(98765);
      std::uniform_real_distribution<float> dist_qg(-1.5f, 1.5f);
      std::vector<uint16_t> hqg((size_t)P * 2 * QDIM);
      for (auto& v : hqg) v = bf16_bits(dist_qg(rng_qg));
      uint16_t *dqg = nullptr, *dg5_ref = nullptr, *dg5_fus = nullptr,
               *dgu_ref = nullptr, *dgu_fus = nullptr;
      TCK(hipMalloc(&dqg, hqg.size() * 2));
      TCK(hipMemcpy(dqg, hqg.data(), hqg.size() * 2, hipMemcpyHostToDevice));
      const size_t ob = (size_t)P * QDIM * 2;
      TCK(hipMalloc(&dg5_ref, ob));
      TCK(hipMalloc(&dg5_fus, ob));
      TCK(hipMalloc(&dgu_ref, ob));
      TCK(hipMalloc(&dgu_fus, ob));
      TCK(hipMemset(dg5_ref, 0, ob));
      TCK(hipMemset(dg5_fus, 0, ob));
      TCK(hipMemset(dgu_ref, 0, ob));
      TCK(hipMemset(dgu_fus, 0, ob));
      const uint64_t n4 = (uint64_t)P * QDIM / 4;
      k_sigmoid_gate_bf16_v4<false, uint16_t><<<(unsigned)((n4 + 255) / 256), 256>>>(
          dout5, dqg, dg5_ref, n4, P, QDIM);
      k_sigmoid_gate_bf16_v4<false, uint16_t><<<(unsigned)((n4 + 255) / 256), 256>>>(
          doutu, dqg, dgu_ref, n4, P, QDIM);
      k_qsa_wmma<true><<<dim3(P - FIRST, HKV), 256>>>(
          dq, dkc, dvc, dvct, dout5, P, DH, HKV, HQ, sel0, FIRST, 0, nullptr,
          nullptr, 0, dqg, dg5_fus);
      k_qsa_wmma_u<<<dim3(NG, HKV), 256>>>(
          dq, dkc, dvct, doutu, DH, HKV, HQ, dublk, dumask, ducount, cap,
          G0, 0, nullptr, 0, nullptr, dqg, dgu_fus);
      TCK(hipGetLastError());
      std::vector<uint16_t> g5r((size_t)P * QDIM), g5f((size_t)P * QDIM),
          gur((size_t)P * QDIM), guf((size_t)P * QDIM);
      TCK(hipMemcpy(g5r.data(), dg5_ref, ob, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(g5f.data(), dg5_fus, ob, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(gur.data(), dgu_ref, ob, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(guf.data(), dgu_fus, ob, hipMemcpyDeviceToHost));
      int d5 = 0, du = 0;
      for (size_t i = (size_t)FIRST * QDIM; i < (size_t)P * QDIM; i++)
        d5 += (g5r[i] != g5f[i]);
      for (size_t i = (size_t)G0 * QDIM; i < (size_t)P * QDIM; i++)
        du += (gur[i] != guf[i]);
      printf("%-28s bfdiff=%d  %s\n", "qsa_wmma_gate_fuse", d5,
             d5 == 0 ? "PASS" : "FAIL");
      printf("%-28s bfdiff=%d  %s\n", "qsa_wmma_u_gate_fuse", du,
             du == 0 ? "PASS" : "FAIL");
      fails += (d5 != 0) + (du != 0);
      TCK(hipFree(dqg));
      TCK(hipFree(dg5_ref));
      TCK(hipFree(dg5_fus));
      TCK(hipFree(dgu_ref));
      TCK(hipFree(dgu_fus));
    }
    TCK(hipFree(dq));
    TCK(hipFree(dkc));
    TCK(hipFree(dvc));
    TCK(hipFree(dvct));
    TCK(hipFree(dsel));
    TCK(hipFree(dout5));
    TCK(hipFree(doutu));
    TCK(hipFree(dublk));
    TCK(hipFree(dumask));
    TCK(hipFree(ducount));
    if (budget == 1024) rng = saved_rng;
  }
  TCK(hipMemcpyToSymbol(g_index_budget_d, &g_index_budget, sizeof(g_index_budget)));

  // ---- 9b. 8-query union (HQ=16, HKV=2): k_qsa_union_merge8 + k_qsa_wmma_u8 ----
  {
    const int P = 2088, DH = 256, HKV = 2, HQ = 16, FIRST = 2051, G0 = 2056,
              NG8 = (P - G0) / 8;  // 4 groups of 8 queries
    std::mt19937 r9b(8816);
    auto u9b = [&]() {
      return std::uniform_real_distribution<float>(-0.5f, 0.5f)(r9b);
    };
    std::vector<float> q((size_t)P * HQ * DH), qr((size_t)P * HQ * DH),
        kr((size_t)P * HKV * DH), vr((size_t)P * HKV * DH);
    std::vector<uint16_t> kb((size_t)P * HKV * DH), vb((size_t)P * HKV * DH);
    for (size_t i = 0; i < q.size(); i++) {
      q[i] = u9b();
      qr[i] = bf16_round(q[i]);
    }
    for (size_t i = 0; i < kb.size(); i++) {
      const float xk = u9b(), xv = u9b();
      kb[i] = bf16_bits(xk);
      vb[i] = bf16_bits(xv);
      kr[i] = bf16_round(xk);
      vr[i] = bf16_round(xv);
    }
    std::vector<int> sel((size_t)P * 512, -1);
    for (int t = FIRST; t < P; t++) {
      int nblk = (t + 1) / 4;
      std::vector<int> pool(nblk);
      std::iota(pool.begin(), pool.end(), 0);
      std::shuffle(pool.begin(), pool.end(), r9b);
      std::vector<int> blocks(pool.begin(), pool.begin() + 512);
      std::sort(blocks.begin(), blocks.end());
      // Exercise own0 / own1 missing vs present cases across groups 0..3:
      int g = (t - G0) / 8, qi = (t - G0) % 8;
      if (t >= G0) {
        int own0 = (G0 + 8 * g) / 4, own1 = own0 + 1;
        if (g == 0) {
          // Force neither own0 nor own1 selected -> both appended with mask=0
          if (blocks[511] >= own0) blocks[511] = own0 - 1;
          for (int k = 510; k >= 0 && blocks[k] >= blocks[k + 1]; k--)
            blocks[k] = blocks[k + 1] - 1;
        } else if (g == 1 && qi == 3) {
          // Force qi=3 NOT selecting own0 while qi=5 DOES select own0
          if (blocks[511] == own0) blocks[511] = own0 - 1;
          for (int k = 510; k >= 0 && blocks[k] >= blocks[k + 1]; k--)
            blocks[k] = blocks[k + 1] - 1;
        } else if (g == 1 && qi == 5) {
          blocks[511] = own0;
        } else if (g == 2 && qi == 7) {
          // Force qi=7 having BOTH own0 (at [510]) and own1 (at [511])
          if (blocks[509] >= own0) blocks[509] = own0 - 1;
          for (int k = 508; k >= 0 && blocks[k] >= blocks[k + 1]; k--)
            blocks[k] = blocks[k + 1] - 1;
          blocks[510] = own0;
          blocks[511] = own1;
        }
      }
      for (int i = 0; i < 512; i++) sel[(size_t)t * 512 + i] = blocks[i];
    }
    std::vector<uint16_t> vct(((size_t)(P + 3) / 4) * HKV * DH * 4, 0);
    for (int t = 0; t < P; t++)
      for (int h = 0; h < HKV; h++)
        for (int d = 0; d < DH; d++)
          vct[(((size_t)(t / 4) * HKV + h) * DH + d) * 4 + t % 4] =
              vb[((size_t)t * HKV + h) * DH + d];
    float* dq = dup(q);
    uint16_t *dkc = dup(kb), *dvc = dup(vb), *dvct = dup(vct);
    int* dsel = dup(sel);
    float* dout5 = dalloc((size_t)P * HQ * DH);
    float* doutu = dalloc((size_t)P * HQ * DH);
    uint32_t *dublk, *dumask32;
    int* ducount;
    TCK(hipMalloc(&dublk, (size_t)NG8 * QSA_UCAP8 * 4));
    TCK(hipMalloc(&dumask32, (size_t)NG8 * QSA_UCAP8 * 4));
    TCK(hipMalloc(&ducount, NG8 * 4));
    const int* sel0 = dsel + (size_t)FIRST * 512;
    k_qsa_wmma<true><<<dim3(P - FIRST, HKV), 256>>>(dq, dkc, dvc, dvct, dout5, P,
                                                    DH, HKV, HQ, sel0, FIRST);
    TCK(hipGetLastError());
    k_qsa_union_merge8<<<NG8, 128>>>(dsel, G0, dublk, dumask32, ducount, QSA_UCAP8);
    TCK(hipGetLastError());
    k_qsa_wmma_u8<<<dim3(NG8, HKV), 256>>>(dq, dkc, dvct, doutu, DH, HKV, HQ,
                                           dublk, dumask32, ducount, QSA_UCAP8, G0, 0);
    TCK(hipGetLastError());
    {
      std::vector<uint32_t> hblk((size_t)NG8 * QSA_UCAP8);
      std::vector<uint32_t> hmsk((size_t)NG8 * QSA_UCAP8);
      std::vector<int> hcnt(NG8);
      TCK(hipMemcpy(hblk.data(), dublk, hblk.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hmsk.data(), dumask32, hmsk.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hcnt.data(), ducount, NG8 * 4, hipMemcpyDeviceToHost));
      int merge_bad = 0;
      for (int g = 0; g < NG8; g++) {
        const int t0 = G0 + 8 * g, own0 = t0 / 4, own1 = own0 + 1;
        std::map<int, uint32_t> u;
        for (int qi = 0; qi < 8; qi++)
          for (int i = 0; i < 512; i++) {
            int b = sel[(size_t)(t0 + qi) * 512 + i];
            u[b] |= 0xFu << (4 * qi);
          }
        std::vector<std::pair<int, uint32_t>> exp(u.begin(), u.end());
        if (u.find(own0) == u.end()) exp.push_back({own0, 0u});
        if (u.find(own1) == u.end()) exp.push_back({own1, 0u});
        while (exp.size() & 3) exp.push_back({own0 - 1, 0u});
        if ((int)exp.size() > QSA_UCAP8 || hcnt[g] != (int)exp.size()) {
          merge_bad++;
          continue;
        }
        for (size_t i = 0; i < exp.size(); i++)
          if (hblk[(size_t)g * QSA_UCAP8 + i] != (uint32_t)exp[i].first ||
              hmsk[(size_t)g * QSA_UCAP8 + i] != exp[i].second)
            merge_bad++;
      }
      printf("%-28s %s\n", "qsa_union_merge8", merge_bad ? "FAIL" : "PASS");
      fails += merge_bad != 0;
    }
    std::vector<float> o5 = dget(dout5, (size_t)P * HQ * DH),
                       ou = dget(doutu, (size_t)P * HQ * DH);
    std::vector<float> ref((size_t)P * HQ * DH, 0.f);
    float scale = 1.f / sqrtf((float)DH);
    for (int t = G0; t < P; t++) {
      int visible = t + 1;
      int ntok = 2048 + visible % 4;
      const int* blocks = sel.data() + (size_t)t * 512;
      for (int h = 0; h < HQ; h++) {
        int kvh = h / (HQ / HKV);
        const float* qh = qr.data() + ((size_t)t * HQ + h) * DH;
        float mx = -1e30f;
        std::vector<float> s(ntok);
        std::vector<int> src(ntok);
        for (int p = 0; p < ntok; p++) {
          src[p] = p < 2048 ? 4 * blocks[p / 4] + p % 4
                            : (visible / 4) * 4 + p - 2048;
          const float* kp = kr.data() + ((size_t)src[p] * HKV + kvh) * DH;
          float a = 0;
          for (int i = 0; i < DH; i++) a += qh[i] * kp[i];
          s[p] = a * scale;
          mx = std::max(mx, s[p]);
        }
        float se = 0;
        for (int p = 0; p < ntok; p++) se += expf(s[p] - mx);
        for (int i = 0; i < DH; i++) {
          float a = 0;
          for (int p = 0; p < ntok; p++)
            a += expf(s[p] - mx) / se * vr[((size_t)src[p] * HKV + kvh) * DH + i];
          ref[((size_t)t * HQ + h) * DH + i] = a;
        }
      }
    }
    double mabs5 = 0, mrel5 = 0, mabsu = 0, mrelu = 0, mabsuv = 0;
    for (int t = G0; t < P; t++)
      for (size_t i = (size_t)t * HQ * DH; i < (size_t)(t + 1) * HQ * DH; i++) {
        double d5 = fabs((double)o5[i] - ref[i]), du = fabs((double)ou[i] - ref[i]);
        mabs5 = std::max(mabs5, d5);
        mabsu = std::max(mabsu, du);
        mabsuv = std::max(mabsuv, (double)fabs(o5[i] - ou[i]));
        if (fabs((double)ref[i]) > 1e-3) {
          mrel5 = std::max(mrel5, d5 / fabs((double)ref[i]));
          mrelu = std::max(mrelu, du / fabs((double)ref[i]));
        }
      }
    double tola = std::min(3 * mabs5, 1e-2), tolr = 3 * mrel5;
    printf("%-28s maxabs=%.3e maxrel=%.3e |o5-ou8|=%.3e tol=(%.1e, %.1e)  %s\n",
           "qsa_wmma_u8", mabsu, mrelu, mabsuv, tola, tolr,
           (mabsu <= tola && mrelu <= tolr) ? "PASS" : "FAIL");
    if (mabsu > tola || mrelu > tolr) fails++;
    TCK(hipFree(dq));
    TCK(hipFree(dkc));
    TCK(hipFree(dvc));
    TCK(hipFree(dvct));
    TCK(hipFree(dsel));
    TCK(hipFree(dout5));
    TCK(hipFree(doutu));
    TCK(hipFree(dublk));
    TCK(hipFree(dumask32));
    TCK(hipFree(ducount));
  }

  // ---- 9c. MALL zone-split sparse QSA (HQ=16 & HQ=24, unpaged & paged) ----
  for (int budget : {1024, 512}) for (int HQ : {16, 24}) {
    TCK(hipMemcpyToSymbol(g_index_budget_d, &budget, sizeof(budget)));
    const int tokens = 4 * budget;
    for (int paged : {0, 1}) {
      const int P = tokens + 55, DH = 256, HKV = 2, FIRST = tokens + 3, NSPARSE = P - FIRST,
                NB_MAX = (P + 3) / 4, B_ZONE = 128;
      std::mt19937 r9c(9900 + HQ * 10 + paged);
      auto u9c = [&]() {
        return std::uniform_real_distribution<float>(-0.5f, 0.5f)(r9c);
      };
      std::vector<float> q((size_t)P * HQ * DH), qr((size_t)P * HQ * DH),
          kr((size_t)P * HKV * DH), vr((size_t)P * HKV * DH);
      std::vector<uint16_t> kb((size_t)P * HKV * DH), vb((size_t)P * HKV * DH);
      for (size_t i = 0; i < q.size(); i++) {
        q[i] = u9c();
        qr[i] = bf16_round(q[i]);
      }
      for (size_t i = 0; i < kb.size(); i++) {
        const float xk = u9c(), xv = u9c();
        kb[i] = bf16_bits(xk);
        vb[i] = bf16_bits(xv);
        kr[i] = bf16_round(xk);
        vr[i] = bf16_round(xv);
      }
      std::vector<int> sel((size_t)P * budget, -1);
      for (int t = FIRST; t < P; t++) {
        int nblk = (t + 1) / 4;
        std::vector<int> pool(nblk);
        std::iota(pool.begin(), pool.end(), 0);
        std::shuffle(pool.begin(), pool.end(), r9c);
        std::vector<int> blocks(pool.begin(), pool.begin() + budget);
        std::sort(blocks.begin(), blocks.end());
        for (int i = 0; i < budget; i++) sel[(size_t)t * budget + i] = blocks[i];
      }
      const int npages = (P + KV_PAGE - 1) / KV_PAGE;
      std::vector<int> ptab(npages);
      std::iota(ptab.begin(), ptab.end(), 0);
      if (paged) std::shuffle(ptab.begin(), ptab.end(), r9c);
      const int P_phys = npages * KV_PAGE;
      std::vector<uint16_t> kb_p((size_t)P_phys * HKV * DH, 0),
          vb_p((size_t)P_phys * HKV * DH, 0),
          vct_p(((size_t)P_phys / 4) * HKV * DH * 4, 0);
      for (int t = 0; t < P; t++) {
        int pt = paged ? ptab[t / KV_PAGE] * KV_PAGE + (t % KV_PAGE) : t;
        for (int h = 0; h < HKV; h++)
          for (int d = 0; d < DH; d++) {
            kb_p[((size_t)pt * HKV + h) * DH + d] =
                kb[((size_t)t * HKV + h) * DH + d];
            vb_p[((size_t)pt * HKV + h) * DH + d] =
                vb[((size_t)t * HKV + h) * DH + d];
            vct_p[(((size_t)(pt / 4) * HKV + h) * DH + d) * 4 + pt % 4] =
                vb[((size_t)t * HKV + h) * DH + d];
          }
      }
      float* dq = dup(q);
      uint16_t *dkc = dup(kb_p), *dvc = dup(vb_p), *dvct = dup(vct_p);
      int* dsel = dup(sel);
      int* dptab = paged ? dup(ptab) : nullptr;
      float* dout5 = dalloc((size_t)P * HQ * DH);
      float* doutz = dalloc((size_t)P * HQ * DH);
      uint16_t* dq16;
      float2* dml;
      TCK(hipMalloc(&dq16, (size_t)NSPARSE * HQ * DH * sizeof(uint16_t)));
      TCK(hipMalloc(&dml, (size_t)NSPARSE * HQ * sizeof(float2)));
      const int* sel0 = dsel + (size_t)FIRST * budget;
      if (paged)
        k_qsa_wmma<true, true><<<dim3(NSPARSE, HKV), 256>>>(
            dq, dkc, dvc, dvct, dout5, P, DH, HKV, HQ, sel0, FIRST, 0, dptab);
      else
        k_qsa_wmma<true, false><<<dim3(NSPARSE, HKV), 256>>>(
            dq, dkc, dvc, dvct, dout5, P, DH, HKV, HQ, sel0, FIRST);
      TCK(hipGetLastError());

      k_qsa_zone_pack_q<uint16_t><<<64, 256>>>(
          dq + (size_t)FIRST * HQ * DH, dq16, dml, NSPARSE, HKV, HQ);
      TCK(hipGetLastError());
      const int nzones = (NB_MAX + B_ZONE - 1) / B_ZONE;
      for (int kvh = 0; kvh < HKV; ++kvh)
        for (int z = 0; z < nzones; ++z) {
          if (HQ == 16) {
            if (paged)
              k_qsa_wmma_zone<true, uint16_t, 8><<<NSPARSE, 128>>>(
                  dq16, dkc, dvct, doutz + (size_t)FIRST * HQ * DH, dml, sel0,
                  FIRST, NSPARSE, HKV, HQ, kvh, z * B_ZONE, (z + 1) * B_ZONE,
                  NB_MAX, dptab);
            else
              k_qsa_wmma_zone<false, uint16_t, 8><<<NSPARSE, 128>>>(
                  dq16, dkc, dvct, doutz + (size_t)FIRST * HQ * DH, dml, sel0,
                  FIRST, NSPARSE, HKV, HQ, kvh, z * B_ZONE, (z + 1) * B_ZONE,
                  NB_MAX, nullptr);
          } else {
            if (paged)
              k_qsa_wmma_zone<true, uint16_t, 12><<<NSPARSE, 128>>>(
                  dq16, dkc, dvct, doutz + (size_t)FIRST * HQ * DH, dml, sel0,
                  FIRST, NSPARSE, HKV, HQ, kvh, z * B_ZONE, (z + 1) * B_ZONE,
                  NB_MAX, dptab);
            else
              k_qsa_wmma_zone<false, uint16_t, 12><<<NSPARSE, 128>>>(
                  dq16, dkc, dvct, doutz + (size_t)FIRST * HQ * DH, dml, sel0,
                  FIRST, NSPARSE, HKV, HQ, kvh, z * B_ZONE, (z + 1) * B_ZONE,
                  NB_MAX, nullptr);
          }
        }
      TCK(hipGetLastError());

      std::vector<float> o5 = dget(dout5, (size_t)P * HQ * DH),
                         oz = dget(doutz, (size_t)P * HQ * DH);
      std::vector<float> ref((size_t)P * HQ * DH, 0.f);
      float scale = 1.f / sqrtf((float)DH);
      for (int t = FIRST; t < P; t++) {
        int visible = t + 1;
        int ntok = tokens + visible % 4;
        const int* blocks = sel.data() + (size_t)t * budget;
        for (int h = 0; h < HQ; h++) {
          int kvh = h / (HQ / HKV);
          const float* qh = qr.data() + ((size_t)t * HQ + h) * DH;
          float mx = -1e30f;
          std::vector<float> s(ntok);
          std::vector<int> src(ntok);
          for (int p = 0; p < ntok; p++) {
            src[p] = p < tokens ? 4 * blocks[p / 4] + p % 4
                              : (visible / 4) * 4 + p - tokens;
            const float* kp = kr.data() + ((size_t)src[p] * HKV + kvh) * DH;
            float a = 0;
            for (int i = 0; i < DH; i++) a += qh[i] * kp[i];
            s[p] = a * scale;
            mx = std::max(mx, s[p]);
          }
          float se = 0;
          for (int p = 0; p < ntok; p++) se += expf(s[p] - mx);
          for (int i = 0; i < DH; i++) {
            float a = 0;
            for (int p = 0; p < ntok; p++)
              a += expf(s[p] - mx) / se * vr[((size_t)src[p] * HKV + kvh) * DH + i];
            ref[((size_t)t * HQ + h) * DH + i] = a;
          }
        }
      }
      double mabs5 = 0, mrel5 = 0, mabsz = 0, mrelz = 0, mabs5z = 0;
      for (int t = FIRST; t < P; t++)
        for (size_t i = (size_t)t * HQ * DH; i < (size_t)(t + 1) * HQ * DH; i++) {
          double d5 = fabs((double)o5[i] - ref[i]),
                 dz = fabs((double)oz[i] - ref[i]);
          mabs5 = std::max(mabs5, d5);
          mabsz = std::max(mabsz, dz);
          mabs5z = std::max(mabs5z, (double)fabs(o5[i] - oz[i]));
          if (fabs((double)ref[i]) > 1e-3) {
            mrel5 = std::max(mrel5, d5 / fabs((double)ref[i]));
            mrelz = std::max(mrelz, dz / fabs((double)ref[i]));
          }
        }
      double tola = std::min(3 * mabs5, 1e-2), tolr = 3 * mrel5;
      char tname[64];
      snprintf(tname, sizeof(tname), "qsa_wmma_zone_%d_hq%d_%s", tokens, HQ,
               paged ? "pg" : "unpg");
      printf("%-28s maxabs=%.3e maxrel=%.3e |o5-oz|=%.3e tol=(%.1e, %.1e)  %s\n",
             tname, mabsz, mrelz, mabs5z, tola, tolr,
             (mabsz <= tola && mrelz <= tolr) ? "PASS" : "FAIL");
      if (mabsz > tola || mrelz > tolr) fails++;
      if (HQ == 24) {
        // Exercise both the live and the empty final zone for a fused gate.
        const int cols = HQ * DH, stride = cols + GpuModel::kOprojPad;
        std::vector<uint16_t> gate((size_t)NSPARSE * 2 * cols);
        for (auto& v : gate) v = bf16_bits(u9c());
        auto dg = dup(gate);
        bool exact = true;
        for (int end : {NB_MAX, NB_MAX + B_ZONE}) {
          std::vector<uint16_t> ref((size_t)NSPARSE * cols, 0);
          std::vector<uint16_t> pad((size_t)NSPARSE * stride, 0xa5a5);
          auto dr = dup(ref), dp = dup(pad);
          for (int extra : {0, GpuModel::kOprojPad})
            qsa_wmma_zone_st(paged, 1, dq + (size_t)FIRST * cols, dkc, dvct, doutz,
                             dq16, dml, HKV, HQ, sel0, FIRST, NSPARSE, end, B_ZONE,
                             dptab, nullptr, dg, extra ? dp : dr, false, extra);
          TCK(hipMemcpy(ref.data(), dr, ref.size() * 2, hipMemcpyDeviceToHost));
          TCK(hipMemcpy(pad.data(), dp, pad.size() * 2, hipMemcpyDeviceToHost));
          for (int t = 0; t < NSPARSE; t++)
            for (int j = 0; j < stride; j++)
              exact &= pad[t * stride + j] == (j < cols ? ref[t * cols + j] : 0xa5a5);
          TCK(hipFree(dr));
          TCK(hipFree(dp));
        }
        check(paged ? "zone_pad_paged_exact" : "zone_pad_flat_exact", exact ? 0 : 1, 0);
        TCK(hipFree(dg));
      }
      TCK(hipFree(dq));
      TCK(hipFree(dkc));
      TCK(hipFree(dvc));
      TCK(hipFree(dvct));
      TCK(hipFree(dsel));
      if (dptab) TCK(hipFree(dptab));
      TCK(hipFree(dout5));
      TCK(hipFree(doutz));
      TCK(hipFree(dq16));
      TCK(hipFree(dml));
    }
  }

  // ---- 10. k_qsa_qsplit batched (grid.y = token) ----
  {
    const int P = 5, DH = 256;
    std::vector<float> qg((size_t)P * 48 * DH), qnw(DH);
    for (auto& x : qg) x = frand();
    for (auto& x : qnw) x = frand();
    float* dqg = dup(qg);
    float* dqnw = dup(qnw);
    float* dqs = dalloc((size_t)P * 24 * DH);
    float* dgs = dalloc((size_t)P * 24 * DH);
    k_qsa_qsplit<<<dim3(24, P), 256>>>(dqg, dqnw, dqs, dgs, DH, 1e-6f);
    std::vector<float> qs = dget(dqs, (size_t)P * 24 * DH),
                       gs = dget(dgs, (size_t)P * 24 * DH);
    double mx = 0;
    for (int t = 0; t < P; t++)
      for (int h = 0; h < 24; h++) {
        const float* src = qg.data() + (size_t)t * 48 * DH + h * 2 * DH;
        float ss = 0;
        for (int i = 0; i < DH; i++) ss += src[i] * src[i];
        float inv = 1.f / sqrtf(ss / DH + 1e-6f);
        for (int i = 0; i < DH; i++) {
          size_t o = ((size_t)t * 24 + h) * DH + i;
          mx = std::max(mx, (double)fabs(qs[o] - src[i] * inv * (1.f + qnw[i])));
          mx = std::max(mx, (double)fabs(gs[o] - src[DH + i]));
        }
      }
    check("qsa_qsplit_b", mx, 1e-5);
    TCK(hipFree(dqg));
    TCK(hipFree(dqnw));
    TCK(hipFree(dqs));
    TCK(hipFree(dgs));
  }

  // ---- 10b. fused qsplit+rope (K1) must be bit-identical to the chain ----
  {
    const int P = 7, DH = 256, BASE = 13;
    std::vector<float> qg((size_t)P * 48 * DH), qnw(DH);
    for (auto& x : qg) x = frand();
    for (auto& x : qnw) x = frand();
    float* dqg = dup(qg);
    float* dqnw = dup(qnw);
    float* dqs1 = dalloc((size_t)P * 24 * DH);
    float* dgs1 = dalloc((size_t)P * 24 * DH);
    float* dqs2 = dalloc((size_t)P * 24 * DH);
    float* dgs2 = dalloc((size_t)P * 24 * DH);
    ensure_rope_tab(1e7, 64);
    float2* dcs;
    TCK(hipMalloc(&dcs, (size_t)P * 32 * sizeof(float2)));
    k_rope_cs<<<(P * 32 + 255) / 256, 256>>>(dcs, BASE, P);
    k_qsa_qsplit<<<dim3(24, P), 256>>>(dqg, dqnw, dqs1, dgs1, DH, 1e-6f);
    k_rope_b<<<dim3((24 * 32 + 127) / 128, P), 128>>>(dqs1, 24, DH, 64, 1e7, BASE);
    k_qsa_qsplit<true><<<dim3(24, P), 256>>>(dqg, dqnw, dqs2, dgs2, DH, 1e-6f, BASE,
                                             dcs);
    std::vector<float> qs1 = dget(dqs1, (size_t)P * 24 * DH),
                       qs2 = dget(dqs2, (size_t)P * 24 * DH),
                       gs1 = dget(dgs1, (size_t)P * 24 * DH),
                       gs2 = dget(dgs2, (size_t)P * 24 * DH);
    int bad = memcmp(qs1.data(), qs2.data(), qs1.size() * 4) |
              memcmp(gs1.data(), gs2.data(), gs1.size() * 4);
    printf("%-28s %s\n", "qsa_qsplit_rope_fused", bad ? "FAIL (bit diff)" : "PASS");
    fails += bad != 0;
    TCK(hipFree(dqg));
    TCK(hipFree(dqnw));
    TCK(hipFree(dqs1));
    TCK(hipFree(dgs1));
    TCK(hipFree(dqs2));
    TCK(hipFree(dgs2));
    TCK(hipFree(dcs));
  }

  // ---- 10c. fused kprep (K2) bit-identical to rmsnorm+rope[+convert] ----
  {
    const int P = 7, BASE = 13;
    std::vector<float> kb((size_t)P * 512), knw(512);  // 512: both heads defined
    for (auto& x : kb) x = frand();
    for (auto& x : knw) x = frand();
    float* dkb1 = dup(kb);
    float* dkb2 = dup(kb);
    float* dkb3 = dup(kb);
    float* dknw = dup(knw);
    uint16_t *dkc1, *dkc2;
    TCK(hipMalloc(&dkc1, (size_t)P * 512 * 2));
    TCK(hipMalloc(&dkc2, (size_t)P * 512 * 2));
    ensure_rope_tab(1e7, 64);
    float2* dcs;
    TCK(hipMalloc(&dcs, (size_t)P * 32 * sizeof(float2)));
    k_rope_cs<<<(P * 32 + 255) / 256, 256>>>(dcs, BASE, P);
    k_rmsnorm_zc_grouped<<<2 * P, 256>>>(dkb1, dknw, dkb1, 256, 1e-6f, 1);
    k_rope_b<<<dim3(1, P), 128>>>(dkb1, 2, 256, 64, 1e7, BASE);
    k_f32_to_bf16_v4<<<(unsigned)(((size_t)P * 128 + 255) / 256), 256>>>(
        dkb1, dkc1, 512, P, 512);
    k_qsa_kprep<true><<<dim3(2, P), 256>>>(dkb2, dknw, dkb2, dkc2, 1e-6f, BASE, dcs);
    std::vector<float> o1 = dget(dkb1, (size_t)P * 512),
                       o2 = dget(dkb2, (size_t)P * 512);
    std::vector<uint16_t> c1((size_t)P * 512), c2((size_t)P * 512);
    TCK(hipMemcpy(c1.data(), dkc1, c1.size() * 2, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(c2.data(), dkc2, c2.size() * 2, hipMemcpyDeviceToHost));
    int bad = memcmp(o1.data(), o2.data(), o1.size() * 4) |
              memcmp(c1.data(), c2.data(), c1.size() * 2);
    printf("%-28s %s\n", "qsa_kprep_fused_bf16", bad ? "FAIL (bit diff)" : "PASS");
    fails += bad != 0;
    // fp32 KV variant: kprep<false> vs rmsnorm+rope only (o1 is post-chain kb)
    k_qsa_kprep<false><<<dim3(2, P), 256>>>(dkb3, dknw, dkb3, nullptr, 1e-6f, BASE,
                                            dcs);
    std::vector<float> o3 = dget(dkb3, (size_t)P * 512);
    bad = memcmp(o1.data(), o3.data(), o1.size() * 4);
    printf("%-28s %s\n", "qsa_kprep_fused_fp32", bad ? "FAIL (bit diff)" : "PASS");
    fails += bad != 0;
    TCK(hipFree(dkb1));
    TCK(hipFree(dkb2));
    TCK(hipFree(dkb3));
    TCK(hipFree(dknw));
    TCK(hipFree(dkc1));
    TCK(hipFree(dkc2));
    TCK(hipFree(dcs));
  }

  // ---- 11. MoE vs fp64 reference with BF16 operands (edge expert sizes) ----
  {
    const int E = 6, MID = 256, C = 256, D = 384, P = 65;
    const int counts[E] = {0, 1, 63, 64, 65, 2};  // 0/1/63/64/65 edges + tail
    const int NP = 195;                           // = sum(counts)
    const int SS = ((C / 32 * 2) + 15) & ~15;
    const int SSD = ((MID / 32 * 2) + 15) & ~15;
    std::vector<float> wup, wdn;
    std::vector<uint8_t> wu = make_q4cp(E * 2 * MID, C, SS, wup);
    std::vector<uint8_t> wd = make_q4cp(E * D, MID, SSD, wdn);
    auto wup_bf = moe_ref_weights(wu, E * 2 * MID, C, SS);
    auto wdn_bf = moe_ref_weights(wd, E * D, MID, SSD);
    std::vector<float> x((size_t)P * C);
    for (auto& v : x) v = frand();
    auto xbf = x;
    for (auto& v : xbf) v = bf16_round(v);
    std::vector<int> eoff(E + 1, 0), tokidx(NP);
    std::vector<float> pw(NP);
    for (int e = 0; e < E; e++) eoff[e + 1] = eoff[e] + counts[e];
    for (int p = 0; p < NP; p++) {
      tokidx[p] = rng() % P;
      pw[p] = 0.05f + 0.9f * fabsf(frand());
    }
    uint8_t *dwu = dup(wu), *dwd = dup(wd);
    float* dx = dup(x);
    int* dtok = dup(tokidx);
    float* dpw = dup(pw);
    int* deoff = dup(eoff);
    float* dhid = dalloc((size_t)NP * MID);
    float* dacc = dalloc((size_t)P * D);
    k_moe_w4_up<<<dim3(MID / MOE_CT, E), 256>>>(
        dwu + 64, dwu + 64 + (size_t)E * 2 * MID * C / 2, (const float*)dwu, dx, dtok,
        deoff, dhid, 2 * MID, C, MID, SS);
    std::vector<float> hid = dget(dhid, (size_t)NP * MID);
    std::vector<double> hidref((size_t)NP * MID), accref((size_t)P * D, 0.0),
                        pairref((size_t)NP * D);
    for (int e = 0; e < E; e++)
      for (int p = eoff[e]; p < eoff[e + 1]; p++) {
        const float* xt = xbf.data() + (size_t)tokidx[p] * C;
        for (int c = 0; c < MID; c++) {
          double g = 0, u = 0;
          for (int k = 0; k < C; k++) {
            g += wup_bf[((size_t)e * 2 * MID + c) * C + k] * xt[k];
            u += wup_bf[((size_t)e * 2 * MID + MID + c) * C + k] * xt[k];
          }
          hidref[(size_t)p * MID + c] = g / (1.0 + exp(-g)) * u;
        }
      }
    // Isolate down from up error; round its actual fp32 input to BF16 in the reference.
    std::vector<float> hidf(hidref.begin(), hidref.end());
    auto hidbf = hidf;
    for (auto& v : hidbf) v = bf16_round(v);
    TCK(hipMemcpy(dhid, hidf.data(), hidf.size() * 4, hipMemcpyHostToDevice));
    k_moe_w4_down<<<dim3(D / FD_CT_DN, E), 256>>>(
        dwd + 64, dwd + 64 + (size_t)E * D * MID / 2, (const float*)dwd, dhid, dtok,
        dpw, deoff, dacc, D, MID, SSD);
    std::vector<float> acc = dget(dacc, (size_t)P * D);
    for (int e = 0; e < E; e++)
      for (int p = eoff[e]; p < eoff[e + 1]; p++)
        for (int r = 0; r < D; r++) {
          double a = 0;
          for (int k = 0; k < MID; k++)
            a += wdn_bf[((size_t)e * D + r) * MID + k] * hidbf[(size_t)p * MID + k];
          pairref[(size_t)p * D + r] = pw[p] * a;
          accref[(size_t)tokidx[p] * D + r] += pairref[(size_t)p * D + r];
        }
    check_close("moe_w4_up", hid, hidref);
    check_close("moe_w4_down", acc, accref);
    const int tasks = (NP + 63) / 64 + E;
    MoeTile* dtiles;
    int* dntiles;
    TCK(hipMalloc(&dtiles, tasks * sizeof(MoeTile)));
    TCK(hipMalloc(&dntiles, sizeof(int)));
    k_moe_tiles<<<1, 512>>>(deoff, dtiles, dntiles, E, 64);
    int ntiles;
    TCK(hipMemcpy(&ntiles, dntiles, sizeof(int), hipMemcpyDeviceToHost));
    std::vector<MoeTile> tiles(ntiles);
    TCK(hipMemcpy(tiles.data(), dtiles, ntiles * sizeof(MoeTile), hipMemcpyDeviceToHost));
    int ti = 0;
    bool layout_ok = true;
    for (int e = 0; e < E; e++)
      for (int p = eoff[e]; p < eoff[e + 1]; p += 64) {
        layout_ok &= ti < ntiles && tiles[ti].expert == e && tiles[ti].first == p &&
                     tiles[ti].count == std::min(64, eoff[e + 1] - p);
        ti++;
      }
    check("moe_tiles_layout", layout_ok && ti == ntiles ? 0 : 1, 0);
    float* dtiledhid = dalloc((size_t)NP * MID);
    k_moe_w4_up<true><<<dim3(MID / MOE_CT, tasks), 256>>>(
        dwu + 64, dwu + 64 + (size_t)E * 2 * MID * C / 2, (const float*)dwu, dx, dtok,
        deoff, dtiledhid, 2 * MID, C, MID, SS, dtiles, dntiles);
    check("moe_up_tiled_exact", hid == dget(dtiledhid, (size_t)NP * MID) ? 0 : 1, 0);
    float* dpairs = dalloc((size_t)NP * D);
    k_moe_w4_down<false><<<dim3(D / FD_CT_DN, E), 256>>>(
        dwd + 64, dwd + 64 + (size_t)E * D * MID / 2, (const float*)dwd, dhid, dtok,
        dpw, deoff, dpairs, D, MID, SSD);
    auto pairs = dget(dpairs, (size_t)NP * D);
    check_close("moe_w4_down_pairs", pairs, pairref);
    k_moe_w4_down<false, true><<<dim3(D / FD_CT_DN, tasks), 256>>>(
        dwd + 64, dwd + 64 + (size_t)E * D * MID / 2, (const float*)dwd, dhid, dtok,
        dpw, deoff, dpairs, D, MID, SSD, dtiles, dntiles);
    check("moe_down_tiled_exact", pairs == dget(dpairs, (size_t)NP * D) ? 0 : 1, 0);
    uint16_t *dx16, *dh16;
    TCK(hipMalloc(&dx16, (size_t)P * C * 2));
    TCK(hipMalloc(&dh16, (size_t)NP * MID * 2));
    k_f32_to_bf16<<<(P * C + 255) / 256, 256>>>(dx, dx16, C, P, C);
    k_moe_w4_up<true, true><<<dim3(MID / MOE_CT, tasks), 256>>>(
        dwu + 64, dwu + 64 + (size_t)E * 2 * MID * C / 2, (const float*)dwu, dx, dtok,
        deoff, nullptr, 2 * MID, C, MID, SS, dtiles, dntiles, dx16, dh16);
    std::vector<uint16_t> packed_hid((size_t)NP * MID), expected_hid(packed_hid.size());
    TCK(hipMemcpy(packed_hid.data(), dh16, packed_hid.size() * 2, hipMemcpyDeviceToHost));
    bool packed_finite = true;
    for (size_t i = 0; i < hid.size(); i++) {
      float rounded = bf16_round(hid[i]);
      uint32_t bits;
      memcpy(&bits, &rounded, 4);
      expected_hid[i] = bits >> 16;
      packed_finite &= std::isfinite(hid[i]);
    }
    check("moe_up_packed_exact", packed_finite && packed_hid == expected_hid ? 0 : 1, 0);
    k_moe_w4_up<true, true, false, false><<<dim3(MID / MOE_CT, tasks), 256>>>(
        dwu + 64, dwu + 64 + (size_t)E * 2 * MID * C / 2, (const float*)dwu, dx, dtok,
        deoff, nullptr, 2 * MID, C, MID, SS, dtiles, dntiles, dx16, dh16);
    TCK(hipMemcpy(packed_hid.data(), dh16, packed_hid.size() * 2, hipMemcpyDeviceToHost));
    check("moe_up_legacy_exact", packed_hid == expected_hid ? 0 : 1, 0);
    k_moe_w4_up<true, true, true, false><<<dim3(MID / MOE_CT, tasks), 256>>>(
        dwu + 64, dwu + 64 + (size_t)E * 2 * MID * C / 2, (const float*)dwu, dx, dtok,
        deoff, nullptr, 2 * MID, C, MID, SS, dtiles, dntiles, dx16, dh16);
    TCK(hipMemcpy(packed_hid.data(), dh16, packed_hid.size() * 2, hipMemcpyDeviceToHost));
    check("moe_up_row_only_exact", packed_hid == expected_hid ? 0 : 1, 0);
    k_f32_to_bf16<<<(NP * MID + 255) / 256, 256>>>(dhid, dh16, MID, NP, MID);
    k_moe_w4_down<false, true, true><<<dim3(D / FD_CT_DN, tasks), 256>>>(
        dwd + 64, dwd + 64 + (size_t)E * D * MID / 2, (const float*)dwd, nullptr, dtok,
        dpw, deoff, dpairs, D, MID, SSD, dtiles, dntiles, dh16);
    auto packed_pairs = dget(dpairs, (size_t)NP * D);
    bool pairs_finite = true;
    for (float value : packed_pairs) pairs_finite &= std::isfinite(value);
    check("moe_down_packed_exact", pairs_finite &&
              memcmp(pairs.data(), packed_pairs.data(), pairs.size() * 4) == 0 ? 0 : 1, 0);
    check_close("moe_w4_down_pairs", packed_pairs, pairref);
    k_moe_w4_down<false, true, true, false><<<dim3(D / FD_CT_DN, tasks), 256>>>(
        dwd + 64, dwd + 64 + (size_t)E * D * MID / 2, (const float*)dwd, nullptr, dtok,
        dpw, deoff, dpairs, D, MID, SSD, dtiles, dntiles, dh16);
    auto no_table_pairs = dget(dpairs, (size_t)NP * D);
    check("moe_down_no_table_exact", pairs_finite &&
              memcmp(packed_pairs.data(), no_table_pairs.data(), pairs.size() * 4) == 0 ? 0 : 1, 0);
    const int K = NP / P;
    std::vector<int> pairids(NP);
    std::vector<double> reducedref((size_t)P * D, 0.0);
    for (int t = 0; t < P; t++)
      for (int s = 0; s < K; s++) {
        int p = s * P + t;
        pairids[t * K + s] = p;
        for (int r = 0; r < D; r++) reducedref[t * D + r] += pairref[p * D + r];
      }
    auto* dmap = dup(pairids);
    k_moe_reduce<<<(P * D + 255) / 256, 256>>>(dpairs, dmap, dacc, P, K, D);
    auto reduced = dget(dacc, (size_t)P * D);
    check_close("moe_ordered_reduce", reduced, reducedref);
    k_moe_reduce_fast<K><<<dim3((D + 255) / 256, P), 256>>>(dpairs, dmap, dacc, P, D);
    auto fast_reduced = dget(dacc, (size_t)P * D);
    check("moe_reduce_fast_exact", memcmp(reduced.data(), fast_reduced.data(),
                                         reduced.size() * 4) == 0 ? 0 : 1, 0);
    k_moe_w4_down<false><<<dim3(D / FD_CT_DN, E), 256>>>(
        dwd + 64, dwd + 64 + (size_t)E * D * MID / 2, (const float*)dwd, dhid, dtok,
        dpw, deoff, dpairs, D, MID, SSD);
    k_moe_reduce<<<(P * D + 255) / 256, 256>>>(dpairs, dmap, dacc, P, K, D);
    check("moe_reduce_repeat_exact", reduced == dget(dacc, (size_t)P * D) ? 0 : 1, 0);
    TCK(hipFree(dpairs));
    TCK(hipFree(dx16)); TCK(hipFree(dh16));
    TCK(hipFree(dmap));
    TCK(hipFree(dtiledhid)); TCK(hipFree(dtiles)); TCK(hipFree(dntiles));
    TCK(hipFree(dwu));
    TCK(hipFree(dwd));
    TCK(hipFree(dx));
    TCK(hipFree(dtok));
    TCK(hipFree(dpw));
    TCK(hipFree(deoff));
    TCK(hipFree(dhid));
    TCK(hipFree(dacc));
  }

  // ---- 12. k_gdn_conv_b + k_convst_update vs per-token k_gdn_conv ----
  {
    const int P = 37, QKV = 10240;
    std::vector<float> x((size_t)P * QKV), cw(QKV * 4), st0(3 * QKV);
    for (auto& v : x) v = frand();
    for (auto& v : cw) v = frand() * 0.5f;
    for (auto& v : st0) v = frand();
    // reference: per-token in-place conv on a private copy
    std::vector<float> xref = x, stref = st0;
    float *dxref = dup(xref), *dcw = dup(cw), *dstref = dup(stref);
    for (int t = 0; t < P; t++)
      k_gdn_conv<<<(QKV + 255) / 256, 256>>>(dxref + (size_t)t * QKV, dcw, dstref,
                                             dxref + (size_t)t * QKV, QKV);
    // batched
    float* dx = dup(x);
    float* dst = dup(st0);
    float* dout = dalloc((size_t)P * QKV);
    int64_t tot = (int64_t)P * QKV;
    k_gdn_conv_b<<<(unsigned)((tot / 4 + 255) / 256), 256>>>(dx, dcw, dst, dout, P,
                                                             QKV);
    k_convst_update<<<(QKV + 255) / 256, 256>>>(dst, dx, P, QKV);
    std::vector<float> out = dget(dout, tot), ref = dget(dxref, tot),
                       stn = dget(dst, 3 * QKV), stre = dget(dstref, 3 * QKV);
    double cabs = 0;
    for (size_t i = 0; i < out.size(); i++)
      cabs = std::max(cabs, (double)fabs(out[i] - ref[i]));
    printf("gdn_conv_b                   maxabs=%.3e tol=1e-05  %s\n", cabs,
           cabs <= 1e-5 ? "PASS" : "FAIL");
    if (cabs > 1e-5) fails++;
    check("convst_update", rel_diff(stn, stre), 1e-6);
    TCK(hipFree(dxref));
    TCK(hipFree(dcw));
    TCK(hipFree(dstref));
    TCK(hipFree(dx));
    TCK(hipFree(dst));
    TCK(hipFree(dout));
  }

  // ---- 13. k_gdn_gates / k_l2norm_qk_b / k_gdn_gatednorm batched ----
  {
    const int P = 5, HV = 48;
    std::vector<float> a(P * HV), b(P * HV), al(HV), dt(HV);
    for (auto& v : a) v = frand() * 3.f;
    for (auto& v : b) v = frand() * 3.f;
    for (auto& v : al) v = frand();
    for (auto& v : dt) v = frand();
    float *da1 = dup(a), *db1 = dup(b), *dal = dup(al), *ddt = dup(dt);
    float *da2 = dup(a), *db2 = dup(b);
    k_gdn_gates<<<P, 64>>>(da1, db1, dal, ddt, da1, db1, HV, HV);
    for (int t = 0; t < P; t++)
      k_gdn_gates<<<1, 64>>>(da2 + t * HV, db2 + t * HV, dal, ddt, da2 + t * HV,
                             db2 + t * HV, HV, HV);
    std::vector<float> g1 = dget(da1, P * HV), g2 = dget(da2, P * HV);
    std::vector<float> b1 = dget(db1, P * HV), b2 = dget(db2, P * HV);
    check("gdn_gates_b", std::max(rel_diff(g1, g2), rel_diff(b1, b2)), 1e-6);
    TCK(hipFree(da1));
    TCK(hipFree(db1));
    TCK(hipFree(dal));
    TCK(hipFree(ddt));
    TCK(hipFree(da2));
    TCK(hipFree(db2));
  }
  {
    const int P = 5, QKV = 10240, DK = 128, HK = 16;
    std::vector<float> x((size_t)P * QKV);
    for (auto& v : x) v = frand() * 2.f;
    float* dx1 = dup(x);
    float* dx2 = dup(x);
    float qs = 1.f / sqrtf(128.f);
    k_l2norm_qk_b<<<dim3(HK, P), 128>>>(dx1, DK, qs, QKV, HK);
    for (int t = 0; t < P; t++)
      k_l2norm_qk<<<HK, 128>>>(dx2 + (size_t)t * QKV, dx2 + (size_t)t * QKV + 2048, DK,
                               qs);
    std::vector<float> o1 = dget(dx1, x.size()), o2 = dget(dx2, x.size());
    check("l2norm_qk_b", rel_diff(o1, o2), 1e-6);
    TCK(hipFree(dx1));
    TCK(hipFree(dx2));
  }
  {
    const int P = 5, HV = 48, DV = 128, QKV = 10240, ZS = 6144;
    std::vector<float> y((size_t)P * QKV, 0.f), z((size_t)P * ZS), w(DV);
    for (int t = 0; t < P; t++)
      for (int i = 0; i < HV * DV; i++) y[(size_t)t * QKV + 4096 + i] = frand();
    for (auto& v : z) v = frand();
    for (auto& v : w) v = frand();
    float* dy1 = dup(y);
    float* dy2 = dup(y);
    float* dz = dup(z);
    float* dw = dup(w);
    k_gdn_gatednorm<<<dim3(HV, P), 128>>>(dy1 + 4096, dz, dw, dy1 + 4096, DV, 1e-6f,
                                          QKV, ZS);
    for (int t = 0; t < P; t++)
      k_gdn_gatednorm<<<dim3(HV, 1), 128>>>(dy2 + (size_t)t * QKV + 4096,
                                            dz + (size_t)t * ZS, dw,
                                            dy2 + (size_t)t * QKV + 4096, DV, 1e-6f,
                                            QKV, ZS);
    std::vector<float> o1 = dget(dy1, y.size()), o2 = dget(dy2, y.size());
    check("gatednorm_b", rel_diff(o1, o2), 1e-6);
    // warp-per-token kernel vs the smem-tree kernel: same reduction order by
    // construction, so float out and bf16 out must be bit-identical.
    float* dy1b = dup(y);
    float* dy3 = dup(y);
    uint16_t *dbf1, *dbf3;
    TCK(hipMalloc(&dbf1, (size_t)P * HV * DV * 2));
    TCK(hipMalloc(&dbf3, (size_t)P * HV * DV * 2));
    k_gdn_gatednorm<true><<<dim3(HV, P), 128>>>(dy1b + 4096, dz, dw, dy1b + 4096, DV,
                                                1e-6f, QKV, ZS, dbf1);
    k_gdn_gatednorm_b<true><<<dim3(HV, (P + 31) / 32), 128>>>(
        dy3 + 4096, dz, dw, dy3 + 4096, 1e-6f, QKV, ZS, dbf3, P);
    std::vector<float> o1b = dget(dy1b, y.size()), o3 = dget(dy3, y.size());
    std::vector<uint16_t> bf1((size_t)P * HV * DV), bf3((size_t)P * HV * DV);
    TCK(hipMemcpy(bf1.data(), dbf1, bf1.size() * 2, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(bf3.data(), dbf3, bf3.size() * 2, hipMemcpyDeviceToHost));
    double gabs = 0;
    int bfm = 0;
    for (size_t i = 0; i < o3.size(); i++)
      gabs = std::max(gabs, (double)fabs(o1b[i] - o3[i]));
    for (size_t i = 0; i < bf1.size(); i++) bfm += bf1[i] != bf3[i];
    printf("gatednorm_warp               maxabs=%.3e bfdiff=%d  %s\n", gabs, bfm,
           gabs == 0 && bfm == 0 ? "PASS" : "FAIL");
    if (gabs != 0 || bfm != 0) fails++;
    // null-out mode: fp32 store skipped (dead for the bf16-only consumer),
    // bf16 stream must stay bit-identical
    TCK(hipMemcpy(dy3, y.data(), y.size() * 4, hipMemcpyHostToDevice));
    k_gdn_gatednorm_b<true><<<dim3(HV, (P + 31) / 32), 128>>>(
        dy3 + 4096, dz, dw, nullptr, 1e-6f, QKV, ZS, dbf3, P);
    TCK(hipMemcpy(bf3.data(), dbf3, bf3.size() * 2, hipMemcpyDeviceToHost));
    bfm = 0;
    for (size_t i = 0; i < bf1.size(); i++) bfm += bf1[i] != bf3[i];
    printf("gatednorm_warp_nout          bfdiff=%d  %s\n", bfm,
           bfm == 0 ? "PASS" : "FAIL");
    if (bfm != 0) fails++;
    TCK(hipFree(dy1b));
    TCK(hipFree(dy3));
    TCK(hipFree(dbf1));
    TCK(hipFree(dbf3));
    TCK(hipFree(dy1));
    TCK(hipFree(dy2));
    TCK(hipFree(dz));
    TCK(hipFree(dw));
  }

  // ---- 14. k_gdn_chunk vs per-token k_gdn_step recurrence ----
  gdn_comparison_selftest();
  {
    hipFuncAttributes attr;
    TCK(hipFuncGetAttributes(&attr, (const void*)k_gdn_inter_strip));
    int maxb = 0;
    TCK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxb, (const void*)k_gdn_inter_strip, GDN_NT_STRIP, 0));
    printf("k_gdn_inter_strip: NT=%d regs=%d LDS=%zu maxBlocksPerCU=%d\n",
           GDN_NT_STRIP, attr.numRegs, attr.sharedSizeBytes, maxb);
  }
  for (int P : {37, 64, 128, 200, 257, 513}) {
    for (int nonzero_s : {0, 1}) {
      const int QKV = 10240, HV = 48, DK = 128;
      std::vector<float> x((size_t)P * QKV, 0.f), g((size_t)P * HV),
          be((size_t)P * HV), s0(HV * DK * DK);
      for (int t = 0; t < P; t++)
        for (int i = 0; i < QKV; i++) x[(size_t)t * QKV + i] = frand() * 0.5f;
      for (auto& v : g) v = -0.001f - 0.3f * fabsf(frand());
      for (auto& v : be) v = 0.05f + 0.9f * fabsf(frand());
      for (auto& v : s0) v = nonzero_s ? frand() * 0.1f : 0.f;
      // reference: per-token recurrence on private copies
      float* dxr = dup(x);
      float* dgr = dup(g);
      float* dbr = dup(be);
      float* dsr = dup(s0);
      for (int t = 0; t < P; t++)
        k_gdn_step<<<HV, 512>>>(dxr + (size_t)t * QKV, dxr + (size_t)t * QKV + 2048,
                                dxr + (size_t)t * QKV + 4096, dgr + (size_t)t * HV,
                                dbr + (size_t)t * HV, dsr, dxr + (size_t)t * QKV + 4096,
                                DK, DK, HV, 16);
      // chunked
      float* dxc = dup(x);
      float* dsc = dup(s0);
      float* dws = dalloc((size_t)HV * 2 * 64 * DK);
      k_gdn_chunk<<<HV, GDN_NT>>>(dxc, dgr, dbr, dsc, dxc, dws, P, QKV);
      std::vector<float> vr = dget(dxr, x.size()), vc = dget(dxc, x.size());
      std::vector<float> sr = dget(dsr, s0.size()), sc = dget(dsc, s0.size());
      // compare only v segments + S
      double mabs = 0, mrel = 0;
      for (int t = 0; t < P; t++)
        for (int i = 4096; i < QKV; i++) {
          double d = fabs((double)vr[(size_t)t * QKV + i] - vc[(size_t)t * QKV + i]);
          mabs = std::max(mabs, d);
          if (fabs((double)vr[(size_t)t * QKV + i]) > 1e-3)
            mrel = std::max(mrel, d / fabs((double)vr[(size_t)t * QKV + i]));
        }
      double sabs = 0;
      for (size_t i = 0; i < s0.size(); i++)
        sabs = std::max(sabs, (double)fabs(sr[i] - sc[i]));
      char nm[64];
      snprintf(nm, sizeof nm, "gdn_chunk_P%d_S%d", P, nonzero_s);
      const auto chunk_cmp = gdn_compare(x, vr, vc, sr, sc, P);
      const bool chunk_ok = chunk_cmp.within_tolerance();
      printf("%-28s out_abs=%.3e out_rel=%.3e S_abs=%.3e  %s\n", nm, mabs, mrel, sabs,
             chunk_ok ? "PASS" : "FAIL");
      if (!chunk_ok) print_gdn_comparison(nm, "step", chunk_cmp);
      fails += !chunk_ok;
      // split intra/inter path: same tolerances vs the recurrence, plus a
      // bitwise comparison against k_gdn_chunk (expected identical)
      {
        float* dxs = dup(x);
        float* dss = dup(s0);
        int nchunks = (P + 63) / 64;
        float* dws2 = dalloc((size_t)nchunks * HV * GDN_SPLIT_WS_FLOATS);
        k_gdn_intra<GDN_NT_INTRA><<<dim3(nchunks, HV), GDN_NT_INTRA>>>(dxs, dgr, dbr,
                                                                       dws2, P, QKV);
        k_gdn_inter<GDN_NT_INTER><<<HV, GDN_NT_INTER>>>(dxs, dss, dxs, dws2, P, QKV);
        std::vector<float> vs = dget(dxs, x.size()), ss = dget(dss, s0.size());
        double mabs2 = 0, mrel2 = 0;
        for (int t = 0; t < P; t++)
          for (int i = 4096; i < QKV; i++) {
            double d = fabs((double)vr[(size_t)t * QKV + i] - vs[(size_t)t * QKV + i]);
            mabs2 = std::max(mabs2, d);
            if (fabs((double)vr[(size_t)t * QKV + i]) > 1e-3)
              mrel2 = std::max(mrel2, d / fabs((double)vr[(size_t)t * QKV + i]));
          }
        double sabs2 = 0;
        for (size_t i = 0; i < s0.size(); i++)
          sabs2 = std::max(sabs2, (double)fabs(sr[i] - ss[i]));
        bool bitexact = vc == vs && sc == ss;
        const auto step_cmp = gdn_compare(x, vr, vs, sr, ss, P);
        const bool ok = bitexact && step_cmp.within_tolerance();
        snprintf(nm, sizeof nm, "gdn_split_P%d_S%d", P, nonzero_s);
        printf("%-28s out_abs=%.3e out_rel=%.3e S_abs=%.3e bitexact=%d  %s\n", nm,
               mabs2, mrel2, sabs2, (int)bitexact, ok ? "PASS" : "FAIL");
        if (!ok) print_gdn_comparison(nm, "step", step_cmp);
        fails += !ok;
        TCK(hipFree(dxs));
        TCK(hipFree(dss));
        TCK(hipFree(dws2));
      }
      // strip 输出按既有递推误差门槛验收；最终状态仍与 chunk 位同。
      {
        float* dxt = dup(x);
        float* dst = dup(s0);
        int nchunks = (P + 63) / 64;
        float* dws3 = dalloc((size_t)nchunks * HV * GDN_SPLIT_WS_FLOATS);
        k_gdn_intra<GDN_NT_INTRA><<<dim3(nchunks, HV), GDN_NT_INTRA>>>(dxt, dgr, dbr,
                                                                       dws3, P, QKV);
        k_gdn_inter_strip<<<dim3(4, HV), GDN_NT_STRIP>>>(dxt, dst, dxt, dws3, P, QKV);
        std::vector<float> vt = dget(dxt, x.size()), st = dget(dst, s0.size());
        bool bitexact = vc == vt && sc == st;
        snprintf(nm, sizeof nm, "gdn_strip_P%d_S%d", P, nonzero_s);
        const auto step_cmp = gdn_compare(x, vr, vt, sr, st, P);
        const auto chunk_cmp = gdn_compare(x, vc, vt, sc, st, P);
        print_gdn_comparison(nm, "step", step_cmp);
        print_gdn_comparison(nm, "chunk", chunk_cmp);
        const bool state_exact = memcmp(sc.data(), st.data(), sc.size() * sizeof(float)) == 0;
        const bool ok = state_exact && step_cmp.within_tolerance() && chunk_cmp.within_tolerance();
        printf("%-28s bitexact=%d state_exact=%d %s\n", nm, (int)bitexact,
               (int)state_exact, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        TCK(hipFree(dxt));
        TCK(hipFree(dst));
        TCK(hipFree(dws3));
      }
      // 覆盖窗口边界、尾块、非零状态及两种 intra 路径；
      // 输出按递推数值契约验收，状态保留 byte-exact 交接契约。
      for (bool wave : {false, true}) {
        float* dxw = dup(x);
        float* dsw = dup(s0);
        float* ws = dalloc((size_t)4 * HV * GDN_SPLIT_WS_FLOATS);
        for (int first = 0; first < P; first += 256) {
          int count = std::min(256, P - first);
          float* xx = dxw + (size_t)first * QKV;
          if (wave)
            k_gdn_intra<1024, true><<<dim3((count + 63) / 64, HV), 1024>>>(
                xx, dgr + first * HV, dbr + first * HV, ws, count, QKV);
          else
            k_gdn_intra<GDN_NT_INTRA><<<dim3((count + 63) / 64, HV), GDN_NT_INTRA>>>(
                xx, dgr + first * HV, dbr + first * HV, ws, count, QKV);
          k_gdn_inter_strip<<<dim3(4, HV), GDN_NT_STRIP>>>(xx, dsw, xx, ws, count, QKV);
        }
        auto vw = dget(dxw, x.size()), sw = dget(dsw, s0.size());
        bool exact = memcmp(vc.data(), vw.data(), vc.size() * sizeof(float)) == 0 &&
                     memcmp(sc.data(), sw.data(), sc.size() * sizeof(float)) == 0;
        snprintf(nm, sizeof nm, "gdn_window_P%d_S%d_W%d", P, nonzero_s, (int)wave);
        const auto step_cmp = gdn_compare(x, vr, vw, sr, sw, P);
        const auto chunk_cmp = gdn_compare(x, vc, vw, sc, sw, P);
        print_gdn_comparison(nm, "step", step_cmp);
        print_gdn_comparison(nm, "chunk", chunk_cmp);
        const bool state_exact = memcmp(sc.data(), sw.data(), sc.size() * sizeof(float)) == 0;
        const bool ok = state_exact && step_cmp.within_tolerance() && chunk_cmp.within_tolerance();
        printf("%-28s bitexact=%d state_exact=%d %s\n", nm, (int)exact,
               (int)state_exact, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        TCK(hipFree(dxw)); TCK(hipFree(dsw)); TCK(hipFree(ws));
      }
      // ut5 blocked solve: off-diagonal tiles reassociate in fp32, so compare
      // against the chunk reference with the gdn_chunk tolerances (no memcmp).
      {
        float* dxu = dup(x);
        float* dsu = dup(s0);
        float* ws = dalloc((size_t)4 * HV * GDN_SPLIT_WS_FLOATS);
        for (int first = 0; first < P; first += 256) {
          int count = std::min(256, P - first);
          float* xx = dxu + (size_t)first * QKV;
          k_gdn_intra<1024, true, true><<<dim3((count + 63) / 64, HV), 1024>>>(
              xx, dgr + first * HV, dbr + first * HV, ws, count, QKV);
          k_gdn_inter_strip<<<dim3(4, HV), GDN_NT_STRIP>>>(xx, dsu, xx, ws, count, QKV);
        }
        std::vector<float> vu = dget(dxu, x.size()), su = dget(dsu, s0.size());
        double mabs3 = 0, mrel3 = 0;
        for (int t = 0; t < P; t++)
          for (int i = 4096; i < QKV; i++) {
            double d = fabs((double)vc[(size_t)t * QKV + i] - vu[(size_t)t * QKV + i]);
            mabs3 = std::max(mabs3, d);
            if (fabs((double)vc[(size_t)t * QKV + i]) > 1e-3)
              mrel3 = std::max(mrel3, d / fabs((double)vc[(size_t)t * QKV + i]));
          }
        double sabs3 = 0;
        for (size_t i = 0; i < s0.size(); i++)
          sabs3 = std::max(sabs3, (double)fabs(sc[i] - su[i]));
        snprintf(nm, sizeof nm, "gdn_ut5_P%d_S%d", P, nonzero_s);
        const auto cmp = gdn_compare(x, vc, vu, sc, su, P);
        const bool ok = cmp.within_tolerance();
        printf("%-28s out_abs=%.3e out_rel=%.3e S_abs=%.3e  %s\n", nm, mabs3, mrel3,
               sabs3, ok ? "PASS" : "FAIL");
        if (!ok) print_gdn_comparison(nm, "chunk", cmp);
        fails += !ok;
        TCK(hipFree(dxu)); TCK(hipFree(dsu)); TCK(hipFree(ws));
      }
      TCK(hipFree(dxr));
      TCK(hipFree(dgr));
      TCK(hipFree(dbr));
      TCK(hipFree(dsr));
      TCK(hipFree(dxc));
      TCK(hipFree(dsc));
      TCK(hipFree(dws));
    }
  }

  // 生产 fused GDN：归一化 Q/K、独立随机序列，直接对逐 token 递推验收。
  {
    std::mt19937 fused_rng(0x6f757365);
    auto random = [&] { return std::uniform_real_distribution<float>(-1.f, 1.f)(fused_rng); };
    for (int P : {1, 63, 64, 65, 255, 256, 257, 513}) {
      for (int nonzero_s : {0, 1}) {
        const int QKV = 10240, HV = 48, DK = 128;
        std::vector<float> x((size_t)P * QKV), g((size_t)P * HV),
            beta((size_t)P * HV), s0(HV * DK * DK);
        for (auto& v : x) v = random();
        for (auto& v : g) v = -0.001f - 0.3f * fabsf(random());
        for (auto& v : beta) v = 0.05f + 0.9f * fabsf(random());
        for (auto& v : s0) v = nonzero_s ? random() * 0.1f : 0.f;
        float* dxn = dup(x);
        k_l2norm_qk_b<<<dim3(16, P), 128>>>(dxn, DK, 1.f / sqrtf((float)DK), QKV, 16);
        x = dget(dxn, x.size());
        TCK(hipFree(dxn));
        float* dgr = dup(g);
        float* dbr = dup(beta);
        float* dxr = dup(x);
        float* dsr = dup(s0);
        for (int t = 0; t < P; t++) {
          float* row = dxr + (size_t)t * QKV;
          k_gdn_step<<<HV, 512>>>(row, row + 2048, row + 4096,
                                  dgr + (size_t)t * HV, dbr + (size_t)t * HV,
                                  dsr, row + 4096, DK, DK, HV, 16);
        }
        const auto vr = dget(dxr, x.size()), sr = dget(dsr, s0.size());
        auto run_fused = [&](const char* mode, int cut) {
          float* dx = dup(x);
          float* ds = dup(s0);
          if (cut > 0 && cut < P) {
            k_gdn_fused<<<HV, 1024>>>(dx, dgr, dbr, ds, dx, cut, QKV);
            float* tail = dx + (size_t)cut * QKV;
            k_gdn_fused<<<HV, 1024>>>(tail, dgr + (size_t)cut * HV,
                                      dbr + (size_t)cut * HV, ds, tail, P - cut, QKV);
          } else {
            k_gdn_fused<<<HV, 1024>>>(dx, dgr, dbr, ds, dx, P, QKV);
          }
          auto v = dget(dx, x.size()), s = dget(ds, s0.size());
          const auto cmp = gdn_compare(x, vr, v, sr, s, P);
          char name[80];
          snprintf(name, sizeof name, "gdn_fused_P%d_S%d_%s", P, nonzero_s, mode);
          print_gdn_comparison(name, "step", cmp);
          const bool ok = cmp.within_tolerance();
          printf("%-28s %s\n", name, ok ? "PASS" : "FAIL");
          fails += !ok;
          TCK(hipFree(dx));
          TCK(hipFree(ds));
          return std::make_pair(std::move(v), std::move(s));
        };
        const auto full = run_fused("full", 0);
        const auto repeat = run_fused("repeat", 0);
        const bool deterministic =
            memcmp(full.first.data(), repeat.first.data(), x.size() * sizeof(float)) == 0 &&
            memcmp(full.second.data(), repeat.second.data(), s0.size() * sizeof(float)) == 0;
        printf("gdn_fused_repeat_P%d_S%d bitexact=%d %s\n", P, nonzero_s,
               (int)deterministic, deterministic ? "PASS" : "FAIL");
        fails += !deterministic;
        if (P > 64) {
          const auto aligned = run_fused("cut64", 64);
          const bool exact =
              memcmp(full.first.data(), aligned.first.data(), x.size() * sizeof(float)) == 0 &&
              memcmp(full.second.data(), aligned.second.data(), s0.size() * sizeof(float)) == 0;
          printf("gdn_fused_cut64_P%d_S%d bitexact=%d %s\n", P, nonzero_s,
                 (int)exact, exact ? "PASS" : "FAIL");
          fails += !exact;
        }
        // 非 64 对齐会重启 chunk 网格，只要求满足同一数值契约。
        if (P > 1) run_fused("cut_partial", P > 63 ? 63 : P / 2);
        TCK(hipFree(dgr));
        TCK(hipFree(dbr));
        TCK(hipFree(dxr));
        TCK(hipFree(dsr));
      }
    }
    // Fused GDN scan + gated RMSNorm -> BF16 (P=131 non-multiple of 64, nonzero S)
    {
      const int P = 131, HV = 48, DK = 128, QKV = 10240, ZS = HV * DK;
      std::mt19937 rng_gn(20261209);
      auto uf = [&](float lo, float hi) {
        return std::uniform_real_distribution<float>(lo, hi)(rng_gn);
      };
      std::vector<uint16_t> hx16((size_t)P * QKV), hz16((size_t)P * ZS);
      std::vector<float> hg((size_t)P * HV), hb((size_t)P * HV),
          hs0((size_t)HV * DK * DK), hgnw(DK);
      auto f2h_bits = [](float f) -> uint16_t {
        __half h = __float2half(f);
        uint16_t b = 0;
        memcpy(&b, &h, 2);
        return b;
      };
      for (int t = 0; t < P; t++) {
        for (int kh = 0; kh < 16; kh++) {
          float sq = 0.f, sk = 0.f, qv[128], kv[128];
          for (int d = 0; d < 128; d++) {
            qv[d] = uf(-1.f, 1.f);
            kv[d] = uf(-1.f, 1.f);
            sq += qv[d] * qv[d];
            sk += kv[d] * kv[d];
          }
          float iq = (1.f / sqrtf(sq + 1e-6f)) / sqrtf(128.f),
                ik = 1.f / sqrtf(sk + 1e-6f);
          for (int d = 0; d < 128; d++) {
            hx16[(size_t)t * QKV + kh * 128 + d] = f2h_bits(qv[d] * iq);
            hx16[(size_t)t * QKV + 2048 + kh * 128 + d] = f2h_bits(kv[d] * ik);
          }
        }
        for (int i = 4096; i < QKV; i++)
          hx16[(size_t)t * QKV + i] = f2h_bits(uf(-0.5f, 0.5f));
        for (int i = 0; i < ZS; i++) hz16[(size_t)t * ZS + i] = bf16_bits(uf(-2.f, 2.f));
        for (int h = 0; h < HV; h++) {
          hg[(size_t)t * HV + h] = uf(-0.8f, -0.02f);
          hb[(size_t)t * HV + h] = uf(0.05f, 0.9f);
        }
      }
      for (auto& v : hs0) v = uf(-0.2f, 0.2f);
      for (auto& v : hgnw) v = uf(0.5f, 1.5f);
      uint16_t *dx1 = nullptr, *dx2 = nullptr, *dz = nullptr, *do1 = nullptr, *do2 = nullptr;
      float *dg = nullptr, *db = nullptr, *ds1 = nullptr, *ds2 = nullptr, *dgnw = nullptr;
      TCK(hipMalloc(&dx1, hx16.size() * 2));
      TCK(hipMalloc(&dx2, hx16.size() * 2));
      TCK(hipMalloc(&dz, hz16.size() * 2));
      TCK(hipMalloc(&do1, (size_t)P * ZS * 2));
      TCK(hipMalloc(&do2, (size_t)P * ZS * 2));
      TCK(hipMemcpy(dx1, hx16.data(), hx16.size() * 2, hipMemcpyHostToDevice));
      TCK(hipMemcpy(dx2, hx16.data(), hx16.size() * 2, hipMemcpyHostToDevice));
      TCK(hipMemcpy(dz, hz16.data(), hz16.size() * 2, hipMemcpyHostToDevice));
      dg = dup(hg);
      db = dup(hb);
      ds1 = dup(hs0);
      ds2 = dup(hs0);
      dgnw = dup(hgnw);
      k_gdn_fused<uint16_t, false><<<HV, 1024>>>(dx1, dg, db, ds1, dx1, P, QKV);
      k_gdn_gatednorm_b<true, false, uint16_t, uint16_t><<<dim3(HV, (P + 31) / 32), 128>>>(
          dx1 + 4096, dz, dgnw, nullptr, 1e-6f, QKV, ZS, do1, P);
      k_gdn_fused<uint16_t, true><<<HV, 1024>>>(dx2, dg, db, ds2, nullptr, P, QKV, dz,
                                                dgnw, 1e-6f, ZS, do2);
      TCK(hipGetLastError());
      auto s1 = dget(ds1, hs0.size()), s2 = dget(ds2, hs0.size());
      std::vector<uint16_t> o1((size_t)P * ZS), o2((size_t)P * ZS);
      TCK(hipMemcpy(o1.data(), do1, o1.size() * 2, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(o2.data(), do2, o2.size() * 2, hipMemcpyDeviceToHost));
      const bool s_exact = memcmp(s1.data(), s2.data(), s1.size() * sizeof(float)) == 0;
      std::vector<float> f1(o1.size()), f2(o2.size());
      for (size_t i = 0; i < o1.size(); i++) {
        f1[i] = bf16_value(o1[i]);
        f2[i] = bf16_value(o2[i]);
      }
      const double rel = rel_diff(f1, f2);
      const bool ok = s_exact && rel < 5e-3;
      printf("%-28s s_bitexact=%d rel=%.3e  %s\n", "gdn_fused_gn_fp16",
             (int)s_exact, rel, ok ? "PASS" : "FAIL");
      fails += !ok;
      constexpr int stride = ZS + GpuModel::kOprojPad;
      std::vector<uint16_t> padded((size_t)P * stride, 0xa5a5);
      uint16_t* dp = dup(padded);
      TCK(hipMemcpy(ds2, hs0.data(), hs0.size() * sizeof(float), hipMemcpyHostToDevice));
      for (int start : {0, 64}) {
        const int count = start ? P - start : 64;
        launch_k_gdn_fused_gn_v1(HV, 1, 1, 1024, 0, dx2 + start * QKV, dg + start * HV,
                                 db + start * HV, ds2, dz + start * ZS, dgnw, 1e-6f, ZS,
                                 dp + start * stride, count, QKV, stride, nullptr);
      }
      TCK(hipMemcpy(padded.data(), dp, padded.size() * 2, hipMemcpyDeviceToHost));
      bool exact = dget(ds2, hs0.size()) == s2;
      for (int t = 0; t < P; t++)
        for (int j = 0; j < stride; j++)
          exact &= padded[t * stride + j] == (j < ZS ? o2[t * ZS + j] : 0xa5a5);
      check("gdn_gn_padded_cut_exact", exact ? 0 : 1, 0);
      TCK(hipFree(dp));
      TCK(hipFree(dx1));
      TCK(hipFree(dx2));
      TCK(hipFree(dz));
      TCK(hipFree(do1));
      TCK(hipFree(do2));
      TCK(hipFree(dg));
      TCK(hipFree(db));
      TCK(hipFree(ds1));
      TCK(hipFree(ds2));
      TCK(hipFree(dgnw));
    }
    // Register sliding-window k_gdn_conv_l2n_b_strip must be bit-exact vs k_gdn_conv_l2n_b
    {
      const int P = 71, QKV = 10240, NQK = 16;
      std::mt19937 rng_c(20261210);
      auto uc = [&](float lo, float hi) {
        return std::uniform_real_distribution<float>(lo, hi)(rng_c);
      };
      std::vector<uint16_t> hx((size_t)P * QKV);
      std::vector<float> hcw((size_t)QKV * 4), hst((size_t)3 * QKV);
      for (auto& v : hx) v = bf16_bits(uc(-1.5f, 1.5f));
      for (auto& v : hcw) v = uc(-0.5f, 0.5f);
      for (auto& v : hst) v = uc(-1.5f, 1.5f);
      uint16_t *dx = nullptr, *do_ref = nullptr, *do_str = nullptr;
      TCK(hipMalloc(&dx, hx.size() * 2));
      TCK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
      TCK(hipMalloc(&do_ref, hx.size() * 2));
      TCK(hipMalloc(&do_str, hx.size() * 2));
      float* dcw = dup(hcw);
      float* dst = dup(hst);
      const int nqkv_blk = (QKV + 1023) / 1024;
      const float qscale = 1.f / sqrtf(128.f);
      k_gdn_conv_l2n_b<uint16_t, uint16_t><<<dim3(nqkv_blk, P), 256>>>(
          dx, dcw, dst, do_ref, P, QKV, NQK, qscale);
      k_gdn_conv_l2n_b_strip<uint16_t, uint16_t, 32><<<dim3(nqkv_blk, (P + 31) / 32), 256>>>(
          dx, dcw, dst, do_str, P, QKV, NQK, qscale);
      TCK(hipGetLastError());
      std::vector<uint16_t> oref(hx.size()), ostr(hx.size());
      TCK(hipMemcpy(oref.data(), do_ref, oref.size() * 2, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(ostr.data(), do_str, ostr.size() * 2, hipMemcpyDeviceToHost));
      int diff = 0;
      for (size_t i = 0; i < oref.size(); i++) diff += (oref[i] != ostr[i]);
      printf("%-28s diff=%d  %s\n", "gdn_conv_l2n_strip", diff,
             diff == 0 ? "PASS" : "FAIL");
      fails += (diff != 0);
      TCK(hipFree(dx));
      TCK(hipFree(do_ref));
      TCK(hipFree(do_str));
      TCK(hipFree(dcw));
      TCK(hipFree(dst));
    }
  }

  // ---- 15. PLE batched sequence vs per-token loop (incl. ring handoff) ----
  {
    const int P = 23, N = 10240, D = 2560;
    std::vector<float> keys((size_t)P * N), v((size_t)P * D), R((size_t)P * N),
        nk(3 * N), cw(N * 4);
    for (auto& x : keys) x = frand();
    for (auto& x : v) x = frand();
    for (auto& x : R) x = frand() * 2.f;
    for (auto& x : nk) x = frand() * 0.5f;
    for (auto& x : cw) x = frand() * 0.5f;
    std::vector<int> ringarr(P);
    for (int i = 0; i < P; i++) ringarr[i] = i % 9;
    const float eps = 1e-6f;
    // --- per-token loop path (mirrors ple_gpu_t) ---
    float *dkeys1 = dup(keys), *dv1 = dup(v), *dR1 = dup(R), *dnk = dup(nk),
          *dcw = dup(cw);
    int* dringarr = dup(ringarr);
    float* dring1 = dalloc(9 * N);
    float *dkey1 = dalloc(N), *dqn1 = dalloc(N), *dU1 = dalloc(N),
          *dco1 = dalloc(N), *dvt = dalloc(D), *dkn1 = dalloc(N);
    for (int t = 0; t < P; t++) {
      const float* kt = dkeys1 + (size_t)t * N;
      CK(hipMemcpy(dvt, dv1 + (size_t)t * D, D * 4, hipMemcpyDeviceToDevice));
      k_rmsnorm_zc_grouped<<<4, 1024>>>(kt, dnk, dkn1, D, eps, 4);
      k_rmsnorm_zc_grouped<<<4, 1024>>>(dR1 + (size_t)t * N, dnk + N, dqn1, D, eps, 4);
      k_ple_gate<<<4, 1024>>>(dkn1, dqn1, dvt, dU1, D, 4);
      k_rmsnorm_zc_ring<<<4, 1024>>>(dU1, dnk + 2 * N, dring1, dringarr + t, D, eps);
      k_ple_conv<<<(N + 255) / 256, 256>>>(dring1, dringarr + t, dcw, dco1, N);
      k_add2<<<(N + 255) / 256, 256>>>(dR1 + (size_t)t * N, dU1, dco1, N);
    }
    // --- batched path (mirrors ple_gpu_b post-GEMM stages) ---
    float *dkeys2 = dup(keys), *dv2 = dup(v), *dR2 = dup(R);
    float* dring2 = dalloc(9 * N);
    float *dqn2 = dalloc((size_t)P * N), *dU2 = dalloc((size_t)P * N),
          *dUn2 = dalloc((size_t)P * N), *dco2 = dalloc((size_t)P * N);
    k_rmsnorm_zc_grouped<<<4 * P, 1024>>>(dkeys2, dnk, dkeys2, D, eps, 4);
    k_rmsnorm_zc_grouped<<<4 * P, 1024>>>(dR2, dnk + N, dqn2, D, eps, 4);
    k_ple_gate_b<<<dim3(4, P), 1024>>>(dkeys2, dqn2, dv2, dU2, D, 4);
    k_rmsnorm_zc_grouped<<<4 * P, 1024>>>(dU2, dnk + 2 * N, dUn2, D, eps, 4);
    int64_t tot = (int64_t)P * N;
    k_ple_conv_b<<<(unsigned)((tot + 255) / 256), 256>>>(dUn2, dcw, dco2, P, N);
    k_add2<<<(unsigned)((tot + 255) / 256), 256>>>(dR2, dU2, dco2, (int)tot);
    k_ple_ring_wr<<<9, 256>>>(dUn2, dring2, P, N);
    std::vector<float> R1 = dget(dR1, tot), R2 = dget(dR2, tot);
    std::vector<float> g1 = dget(dring1, 9 * N), g2 = dget(dring2, 9 * N);
    double rabs = 0, gabs = 0;
    for (size_t i = 0; i < R1.size(); i++)
      rabs = std::max(rabs, (double)fabs(R1[i] - R2[i]));
    for (size_t i = 0; i < g1.size(); i++)
      gabs = std::max(gabs, (double)fabs(g1[i] - g2[i]));
    printf("ple_seq_b                    R_abs=%.3e ring_abs=%.3e tol=0  %s\n", rabs,
           gabs, (rabs == 0.0 && gabs == 0.0) ? "PASS" : "FAIL");
    if (rabs != 0.0 || gabs != 0.0) fails++;
    TCK(hipFree(dkeys1));
    TCK(hipFree(dv1));
    TCK(hipFree(dR1));
    TCK(hipFree(dnk));
    TCK(hipFree(dcw));
    TCK(hipFree(dringarr));
    TCK(hipFree(dring1));
    TCK(hipFree(dkey1));
    TCK(hipFree(dqn1));
    TCK(hipFree(dU1));
    TCK(hipFree(dco1));
    TCK(hipFree(dvt));
    TCK(hipFree(dkn1));
    TCK(hipFree(dkeys2));
    TCK(hipFree(dv2));
    TCK(hipFree(dR2));
    TCK(hipFree(dring2));
    TCK(hipFree(dqn2));
    TCK(hipFree(dU2));
    TCK(hipFree(dUn2));
    TCK(hipFree(dco2));
  }

  // ---- 16. PLE fp8 dequant: GPU vs host hgn::fp8e4m3_to_f32, bit-exact ----
  {
    const size_t n = 2560 * 37;  // 37 tokens, multiple of 16
    std::vector<uint8_t> bytes(n);
    for (size_t i = 0; i < n; i++) {
      uint8_t b = (uint8_t)(i * 167 + 13);  // sweeps all 256 codes
      if ((b & 0x7f) == 0x7f) b ^= 1;       // NaN codes: table has none; skip
      bytes[i] = b;
    }
    const float scale = 1.9945e-4f;
    auto ref_exact = [&](const std::vector<float>& got) {
      for (size_t i = 0; i < n; i++) {
        float ref = hgn::fp8e4m3_to_f32(bytes[i]) * scale;
        if (memcmp(&got[i], &ref, 4) != 0) return false;
      }
      return true;
    };
    const size_t n16 = n / 16;
    float* dout = dalloc(n);
    // device-buffer source
    uint8_t* db;
    TCK(hipMalloc(&db, n));
    TCK(hipMemcpy(db, bytes.data(), n, hipMemcpyHostToDevice));
    k_ple_fp8_dequant<<<(unsigned)((n16 + 255) / 256), 256>>>(db, dout, scale, n16);
    bool dev_ok = ref_exact(dget(dout, n));
    // pinned zero-copy source (production path)
    uint8_t *hb = nullptr, *hb_dev = nullptr;
    TCK(hipHostMalloc((void**)&hb, n, hipHostMallocDefault));
    TCK(hipHostGetDevicePointer((void**)&hb_dev, hb, 0));
    memcpy(hb, bytes.data(), n);
    k_ple_fp8_dequant<<<(unsigned)((n16 + 255) / 256), 256>>>(hb_dev, dout, scale,
                                                             n16);
    bool zc_ok = ref_exact(dget(dout, n));
    printf("%-28s dev=%d zerocopy=%d  %s\n", "ple_fp8_dequant", (int)dev_ok,
           (int)zc_ok, (dev_ok && zc_ok) ? "PASS" : "FAIL");
    if (!dev_ok || !zc_ok) fails++;
    TCK(hipFree(db));
    TCK(hipFree(dout));
    TCK(hipHostFree(hb));
  }

  // ---- 17. index select: radix-select vs sort-based, byte-identical ----
  {
    int fails17 = 0;
    auto run_case = [&](const char* tag, int n, int count, bool all_neg) {
      int stride = n + 3;  // exercise stride != n
      std::vector<float> sc((size_t)count * 4 * stride);
      std::mt19937 rr((unsigned)(n * 131 + count * 7));
      std::uniform_real_distribution<float> uf(-1.f, 1.f);
      for (auto& v : sc) v = floorf(uf(rr) * 50.f) / 50.f;  // coarse grid: ties
      if (all_neg)
        for (auto& v : sc) v = -fabsf(v);
      if (stride > 64)  // exact duplicate rows -> heavy threshold ties
        for (size_t t = 0; t < (size_t)count * 4; t++)
          for (int b = 0; b < 64; b++)
            sc[t * stride + 64 + b] = sc[t * stride + b];
      float* d_sc = dup(sc);
      int* sel_old = (int*)dalloc((size_t)count * 512);
      int* sel_new = (int*)dalloc((size_t)count * 512);
      int first = 4 * n - 1 - (count - 1);  // per-token n varies a little
      k_index_select<16, 512><<<count, 256>>>(d_sc, stride, sel_old, first, nullptr);
      k_index_select_rs<<<count, 256>>>(d_sc, stride, sel_new, first, nullptr);
      std::vector<int> a((size_t)count * 512), b((size_t)count * 512);
      TCK(hipMemcpy(a.data(), sel_old, a.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(b.data(), sel_new, b.size() * 4, hipMemcpyDeviceToHost));
      bool exact = memcmp(a.data(), b.data(), a.size() * 4) == 0;
      printf("%-28s n=%d count=%d allneg=%d exact=%d  %s\n", tag, n, count,
             (int)all_neg, (int)exact, exact ? "PASS" : "FAIL");
      if (!exact) fails17++;
      TCK(hipFree(d_sc));
      TCK(hipFree(sel_old));
      TCK(hipFree(sel_new));
    };
    run_case("index_select_rs", 300, 2, false);
    run_case("index_select_rs", 512, 2, false);
    run_case("index_select_rs", 513, 3, false);
    run_case("index_select_rs", 1000, 2, false);
    run_case("index_select_rs", 4096, 2, false);
    run_case("index_select_rs", 8192, 2, false);
    run_case("index_select_rs", 8192, 2, true);
    // k_index_scores_wmma32<false> + k_index_select_tmax bitwise parity vs
    // k_index_scores_wmma16<false> + select_rs/select_2p
    auto run_wmma32 = [&](int nb, int count, int first, bool zero_ties) {
      std::mt19937 rr(9901 + nb * 7 + count + (int)zero_ties * 31);
      std::uniform_real_distribution<float> uf(-1.f, 1.f);
      std::vector<uint16_t> hq((size_t)count * 4 * 128), hk((size_t)nb * 128);
      for (auto& v : hq) v = __half_as_ushort(__float2half_rn(uf(rr)));
      for (size_t i = 0; i < hk.size(); i++) {
        if (zero_ties && (i / 128) >= 300) {
          hk[i] = hq[i % 128] ^ 0x8000u;
        } else {
          hk[i] = __half_as_ushort(__float2half_rn(uf(rr)));
        }
      }
      if (zero_ties && nb > 600) {
        for (int b = 64; b < 280; b++)
          memcpy(&hk[(size_t)b * 128], &hk[(size_t)(b & 15) * 128], 128 * 2);
      }
      const int nb_blocks = (nb + 127) / 128;
      const int count_pad = (count + 31) & ~31;
      const int tmax_stride = nb_blocks * 8;
      uint16_t *dq = dup(hq), *dk = dup(hk);
      uint16_t *dsc, *dout_t, *dtmax;
      TCK(hipMalloc(&dsc, (size_t)count * nb * 2));
      TCK(hipMalloc(&dout_t, (size_t)nb_blocks * count_pad * 128 * 2));
      TCK(hipMalloc(&dtmax, (size_t)count_pad * tmax_stride * 2));
      int *sel_ref = (int*)dalloc((size_t)count * 512),
          *sel_fast = (int*)dalloc((size_t)count * 512);
      k_index_scores_wmma16<false><<<index_wmma16_grid(nb, count), 256>>>(dq, dk, dsc, nb, count, first);
      if ((first + count) / 4 <= 8192)
        k_index_select_rs<true, __half><<<count, 256>>>((const __half*)dsc, nb, sel_ref, first, nullptr);
      else
        k_index_select_2p<__half><<<count, 256>>>((const __half*)dsc, nb, sel_ref, first, ISEL_CAP, nullptr);
      k_index_scores_wmma32<false><<<dim3(nb_blocks, count_pad / 32), 256>>>(
          dq, dk, dout_t, dtmax, nb, count, first, count_pad, tmax_stride);
      k_index_select_tmax<<<count, 256>>>(
          dout_t, dtmax, nb, count_pad, tmax_stride, sel_fast, first);
      std::vector<int> a((size_t)count * 512), b((size_t)count * 512);
      TCK(hipMemcpy(a.data(), sel_ref, a.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(b.data(), sel_fast, b.size() * 4, hipMemcpyDeviceToHost));
      bool exact = memcmp(a.data(), b.data(), a.size() * 4) == 0;
      printf("%-28s nb=%d cnt=%d first=%d ties=%d exact=%d  %s\n",
             "index_wmma32_tmax", nb, count, first, (int)zero_ties, (int)exact,
             exact ? "PASS" : "FAIL");
      if (!exact) fails17++;
      TCK(hipFree(dq));
      TCK(hipFree(dk));
      TCK(hipFree(dsc));
      TCK(hipFree(dout_t));
      TCK(hipFree(dtmax));
      TCK(hipFree(sel_ref));
      TCK(hipFree(sel_fast));
    };
    run_wmma32(525, 37, 2042, false);     // spans n<=512 and n>512 + ragged count
    run_wmma32(4096, 67, 16000, false);   // <= 8192 select_rs parity
    run_wmma32(16384, 65, 65000, false);  // > 8192 select_2p parity (64K ctx)
    run_wmma32(16384, 35, 65000, true);   // heavy duplicate & zero ties fallback
    // q8_128 indexer regression:
    //  (a) k_index_q / k_index_pool / k_index_qa_p1 quantization parity vs CPU ref (paged)
    //  (b) k_index_scores_p1_q8 vs k_index_scores_vg_q8 vs CPU exact int32 ref (paged)
    //  (c) k_ik_gather8 + k_index_scores_wmma32_q8 + k_index_select_tmax bitwise parity vs CPU f16 ref
    //  (d) Top-512 overlap of q8_128 vs FP32 on realistic RMS-normed vectors
    {
      // (a) quantization parity & paged gather8
      const int P = KV_PAGE + 12, base = 0;
      const int nb = (base + P) / 4;
      const int npg = (nb + KV_PAGE_BLOCKS - 1) / KV_PAGE_BLOCKS;
      std::mt19937 rrq(88128);
      std::uniform_real_distribution<float> ufq(-2.f, 2.f);
      std::vector<float> hproj((size_t)P * 640), hnorm(256);
      for (auto& v : hproj) v = ufq(rrq);
      for (auto& v : hnorm) v = ufq(rrq) * 0.25f;
      // Inject an all-zero block and tiny-magnitude block to test scale clamps
      for (int t = 4; t < 8; t++)
        for (int c = 0; c < 640; c++) hproj[(size_t)t * 640 + c] = 0.f;
      for (int t = 8; t < 12; t++)
        for (int c = 0; c < 640; c++) hproj[(size_t)t * 640 + c] *= 1e-18f;
      std::vector<int> hptab(npg);
      for (int i = 0; i < npg; i++) hptab[i] = npg - 1 - i;
      float *dproj = dup(hproj), *dnorm = dup(hnorm);
      int* dptab = dup(hptab);
      float *dqf = dalloc((size_t)P * 512), *dkf = dalloc((size_t)npg * KV_PAGE_BLOCKS * 128);
      int8_t *dq8, *dk8, *dkg8;
      float *dqs, *dks, *dkgs;
      TCK(hipMalloc(&dq8, (size_t)P * 512));
      TCK(hipMalloc(&dqs, (size_t)P * 4 * 4));
      TCK(hipMalloc(&dk8, (size_t)npg * KV_PAGE_BLOCKS * 128));
      TCK(hipMalloc(&dks, (size_t)npg * KV_PAGE_BLOCKS * 4));
      TCK(hipMalloc(&dkg8, (size_t)nb * 128));
      TCK(hipMalloc(&dkgs, (size_t)nb * 4));
      k_index_q<<<dim3(P, 4), 128>>>(dproj, dnorm, dqf, P, 1e-6f, 1e7, nullptr, base,
                                     nullptr, nullptr, nullptr, nullptr, dq8, dqs);
      k_index_pool<<<nb, 128>>>(dproj, dnorm + 128, dkf, 1e-6f, 1e7, base, nullptr,
                                nullptr, dptab, nullptr, nullptr, 0, dk8, dks);
      k_ik_gather8<<<(nb + 7) / 8, 256>>>(dk8, dks, dptab, dkg8, dkgs, nb);
      std::vector<float> hqf = dget(dqf, (size_t)P * 512);
      std::vector<float> hkf = dget(dkf, (size_t)npg * KV_PAGE_BLOCKS * 128);
      std::vector<int8_t> hq8((size_t)P * 512), hkg8((size_t)nb * 128);
      std::vector<float> hqs((size_t)P * 4), hkgs((size_t)nb);
      TCK(hipMemcpy(hq8.data(), dq8, hq8.size(), hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hqs.data(), dqs, hqs.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hkg8.data(), dkg8, hkg8.size(), hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hkgs.data(), dkgs, hkgs.size() * 4, hipMemcpyDeviceToHost));
      int qbad = 0, kbad = 0;
      auto chk_vec = [](const float* vf, const int8_t* v8, float sc) -> int {
        float amax = 0.f;
        for (int d = 0; d < 128; d++) amax = std::max(amax, fabsf(vf[d]));
        float ref_sc = amax == 0.f ? 0.f : std::max(amax / 127.f, 1e-30f);
        if (ref_sc != sc) return 1;
        for (int d = 0; d < 128; d++) {
          int ref_q = ref_sc == 0.f ? 0 : std::max(-127, std::min(127, (int)nearbyintf(vf[d] / ref_sc)));
          if (ref_q != (int)v8[d]) return 1;
        }
        return 0;
      };
      for (int i = 0; i < P * 4; i++) qbad += chk_vec(&hqf[(size_t)i * 128], &hq8[(size_t)i * 128], hqs[i]);
      for (int b = 0; b < nb; b++) {
        int pb = hptab[b / KV_PAGE_BLOCKS] * KV_PAGE_BLOCKS + (b % KV_PAGE_BLOCKS);
        kbad += chk_vec(&hkf[(size_t)pb * 128], &hkg8[(size_t)b * 128], hkgs[b]);
      }
      printf("%-28s qbad=%d kbad=%d  %s\n", "index_q8_quant_gather", qbad, kbad,
             (qbad == 0 && kbad == 0) ? "PASS" : "FAIL");
      if (qbad || kbad) fails17++;
      TCK(hipFree(dproj)); TCK(hipFree(dnorm)); TCK(hipFree(dptab));
      TCK(hipFree(dqf)); TCK(hipFree(dkf)); TCK(hipFree(dq8)); TCK(hipFree(dqs));
      TCK(hipFree(dk8)); TCK(hipFree(dks)); TCK(hipFree(dkg8)); TCK(hipFree(dkgs));
    }
    auto run_wmma32_q8 = [&](int nb, int count, int first, bool zero_ties) {
      std::mt19937 rr(12801 + nb * 5 + count + (int)zero_ties * 29);
      std::uniform_real_distribution<float> uf(-1.f, 1.f);
      std::vector<int8_t> hq8((size_t)count * 4 * 128), hk8((size_t)nb * 128);
      std::vector<float> hqs((size_t)count * 4), hks((size_t)nb);
      std::vector<float> hqf((size_t)count * 4 * 128), hkf((size_t)nb * 128);
      for (int i = 0; i < count * 4; i++) {
        float amax = 0.f;
        for (int d = 0; d < 128; d++) {
          float v = uf(rr);
          hqf[(size_t)i * 128 + d] = v;
          amax = std::max(amax, fabsf(v));
        }
        float sc = amax / 127.f;
        hqs[i] = sc;
        for (int d = 0; d < 128; d++)
          hq8[(size_t)i * 128 + d] = (int8_t)std::max(-127, std::min(127, (int)nearbyintf(hqf[(size_t)i * 128 + d] / sc)));
      }
      for (int b = 0; b < nb; b++) {
        float amax = 0.f;
        for (int d = 0; d < 128; d++) {
          float v = (zero_ties && b >= 300) ? -hqf[d] : uf(rr);
          hkf[(size_t)b * 128 + d] = v;
          amax = std::max(amax, fabsf(v));
        }
        float sc = amax == 0.f ? 0.f : amax / 127.f;
        hks[b] = sc;
        for (int d = 0; d < 128; d++)
          hk8[(size_t)b * 128 + d] = sc == 0.f ? 0 : (int8_t)std::max(-127, std::min(127, (int)nearbyintf(hkf[(size_t)b * 128 + d] / sc)));
      }
      if (zero_ties && nb > 600) {
        for (int b = 64; b < 280; b++) {
          memcpy(&hk8[(size_t)b * 128], &hk8[(size_t)(b & 15) * 128], 128);
          hks[b] = hks[b & 15];
        }
      }
      // Paged layout for p1/vg parity test
      const int npg = (nb + KV_PAGE_BLOCKS - 1) / KV_PAGE_BLOCKS;
      std::vector<int> hptab(npg);
      for (int i = 0; i < npg; i++) hptab[i] = npg - 1 - i;
      std::vector<int8_t> hk8_p((size_t)npg * KV_PAGE_BLOCKS * 128, 0);
      std::vector<float> hks_p((size_t)npg * KV_PAGE_BLOCKS, 0.f);
      for (int b = 0; b < nb; b++) {
        int pb = hptab[b / KV_PAGE_BLOCKS] * KV_PAGE_BLOCKS + (b % KV_PAGE_BLOCKS);
        memcpy(&hk8_p[(size_t)pb * 128], &hk8[(size_t)b * 128], 128);
        hks_p[pb] = hks[b];
      }
      const int nb_blocks = (nb + 127) / 128;
      const int count_pad = (count + 31) & ~31;
      const int tmax_stride = nb_blocks * 8;
      int8_t *dq8 = dup(hq8), *dk8 = dup(hk8), *dk8p = dup(hk8_p);
      float *dqs = dup(hqs), *dks = dup(hks), *dksp = dup(hks_p);
      int* dptab = dup(hptab);
      uint16_t *dout_t, *dtmax;
      TCK(hipMalloc(&dout_t, (size_t)nb_blocks * count_pad * 128 * 2));
      TCK(hipMalloc(&dtmax, (size_t)count_pad * tmax_stride * 2));
      int *sel_fast = (int*)dalloc((size_t)count * 512);
      k_index_scores_wmma32_q8<<<dim3(nb_blocks, count_pad / 32), 256>>>(
          dq8, dqs, dk8, dks, dout_t, dtmax, nb, count, first, count_pad, tmax_stride);
      k_index_select_tmax<<<count, 256>>>(
          dout_t, dtmax, nb, count_pad, tmax_stride, sel_fast, first);
      // Compare p1_q8 vs vg_q8<16> on first min(count, 16) rows (paged!)
      const int vp = std::min(count, 16);
      float *dsc_vg = dalloc((size_t)vp * nb), *dsc_p1 = dalloc((size_t)nb);
      k_index_scores_vg_q8<16><<<80, 256>>>(dq8, dqs, dk8p, dksp, dsc_vg, nb, vp, first, nullptr, dptab);
      std::vector<float> hvg = dget(dsc_vg, (size_t)vp * nb);
      int p1_pos = first + vp - 1;
      int* dpos1 = dup(std::vector<int>{p1_pos});
      int p1_bad = 0, p1_sel_bad = 0;
      if (p1_pos >= g_index_first) {
        float* dtmax16 = dalloc((size_t)((nb + 15) / 16));
        int *dsel_p1_full = (int*)dalloc(512), *dsel_p1_tmax = (int*)dalloc(512);
        k_index_scores_p1_q8<<<80, 256>>>(dq8 + (size_t)(vp - 1) * 512, dqs + (size_t)(vp - 1) * 4,
                                          dk8p, dksp, dsc_p1, dpos1, dptab, dtmax16);
        std::vector<float> hp1 = dget(dsc_p1, (size_t)nb);
        int n1 = std::min(nb, (p1_pos + 1) / 4);
        for (int b = 0; b < n1; b++)
          if (memcmp(&hp1[b], &hvg[(size_t)(vp - 1) * nb + b], 4) != 0) p1_bad++;
        k_index_select_p1<<<1, 256>>>(dsc_p1, dsel_p1_full, dpos1, nullptr);
        k_index_select_p1<<<1, 256>>>(dsc_p1, dsel_p1_tmax, dpos1, dtmax16);
        std::vector<int> spf(512), spt(512);
        TCK(hipMemcpy(spf.data(), dsel_p1_full, 512 * 4, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(spt.data(), dsel_p1_tmax, 512 * 4, hipMemcpyDeviceToHost));
        if (memcmp(spf.data(), spt.data(), 512 * 4) != 0) p1_sel_bad++;
        TCK(hipFree(dtmax16)); TCK(hipFree(dsel_p1_full)); TCK(hipFree(dsel_p1_tmax));
      }
      // On gfx1151, v_fma_mix*_f16 rounds the final scale product once to
      // FP16. Converting the VG kernel's FP32 output to FP16 would round twice
      // at half-way points and can change the 512th block. Check both formats
      // independently against integer dot products and an exact scale product.
      std::vector<uint16_t> hsc16((size_t)count * nb, 0);
      std::vector<uint16_t> tiled((size_t)nb_blocks * count_pad * 128);
      TCK(hipMemcpy(tiled.data(), dout_t, tiled.size() * 2, hipMemcpyDeviceToHost));
      float* dwide = dalloc((size_t)count * nb);
      launch_k_index_scores_wmma32_q8_f32(dim3(nb_blocks, count_pad / 32), 256, 0, nullptr,
                                           dq8, dqs, dk8, dks, dwide, nb, count, first);
      const auto wide = dget(dwide, (size_t)count * nb);
      // Include near-boundary rows, ties and a partial final WMMA tile.
      if (first >= 4099) {
        constexpr int k = 1024;
        TCK(hipMemcpyToSymbol(g_index_budget_d, &k, sizeof(k)));
        int* ids = (int*)dalloc((size_t)count * k);
        if ((first + count) / 4 <= 8192)
          k_index_select_rs<true><<<count, 256>>>(dwide, nb, ids, first);
        else
          k_index_select_2p<<<count, 256>>>(dwide, nb, ids, first);
        std::vector<int> selected((size_t)count * k);
        TCK(hipMemcpy(selected.data(), ids, selected.size() * sizeof(int), hipMemcpyDeviceToHost));
        TCK(hipFree(ids));
        TCK(hipMemcpyToSymbol(g_index_budget_d, &g_index_budget, sizeof(g_index_budget)));
        bool match = true;
        for (int row : {0, count / 2, count - 1}) {
          std::vector<int> order((first + row + 1) / 4);
          std::iota(order.begin(), order.end(), 0);
          const float* scores = wide.data() + (size_t)row * nb;
          std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
          });
          std::sort(order.begin(), order.begin() + k);
          match &= std::equal(order.begin(), order.begin() + k, selected.begin() + (size_t)row * k);
        }
        check("index_q8_top1024_exact", match ? 0 : 1, 0);
      }
      TCK(hipFree(dwide));
      size_t mismatch32 = 0, mismatch16 = 0;
      float* dsc_chunk = dalloc((size_t)16 * nb);
      for (int off = 0; off < count; off += 16) {
        int c = std::min(16, count - off);
        k_index_scores_vg_q8<16><<<80, 256>>>(dq8 + (size_t)off * 512, dqs + (size_t)off * 4,
                                              dk8, dks, dsc_chunk, nb, c, first + off, nullptr, nullptr);
        std::vector<float> hc = dget(dsc_chunk, (size_t)c * nb);
        for (int q = 0; q < c; q++) {
          int nq = std::min(nb, (first + off + q + 1) / 4);
          const int row = off + q;
          for (int b = 0; b < nq; b++) {
            float score = 0.f;
            for (int h = 0; h < 4; h++) {
              const int head = row * 4 + h;
              int dot = 0;
              for (int d = 0; d < 128; d++)
                dot += (int)hq8[head * 128 + d] * (int)hk8[b * 128 + d];
              score += fmaxf(0.f, (float)dot * (hqs[head] * hks[b]));
            }
            const double scaled = (double)score * 0.08838834764831845f;
            const uint16_t bits = __builtin_bit_cast(uint16_t, (_Float16)scaled);
            mismatch32 += hc[(size_t)q * nb + b] != (float)scaled;
            mismatch32 += wide[(size_t)row * nb + b] != (float)scaled;
            mismatch16 += tiled[((size_t)(b / 128) * count_pad + row) * 128 + b % 128] != bits;
            hsc16[(size_t)row * nb + b] = bits;
          }
        }
      }
      uint16_t* dsc16 = dup(hsc16);
      int* sel_ref = (int*)dalloc((size_t)count * 512);
      if ((first + count) / 4 <= 8192)
        k_index_select_rs<true, __half><<<count, 256>>>((const __half*)dsc16, nb, sel_ref, first, nullptr);
      else
        k_index_select_2p<__half><<<count, 256>>>((const __half*)dsc16, nb, sel_ref, first, ISEL_CAP, nullptr);
      std::vector<int> a((size_t)count * 512), b((size_t)count * 512);
      TCK(hipMemcpy(a.data(), sel_ref, a.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(b.data(), sel_fast, b.size() * 4, hipMemcpyDeviceToHost));
      bool exact = !mismatch32 && !mismatch16 && !p1_bad && !p1_sel_bad &&
                   memcmp(a.data(), b.data(), a.size() * 4) == 0;
      printf("%-28s nb=%d cnt=%d first=%d ties=%d p1bad=%d selbad=%d fp32=%zu fp16=%zu exact=%d  %s\n",
             "index_q8_wmma32_tmax", nb, count, first, (int)zero_ties, p1_bad, p1_sel_bad,
             mismatch32, mismatch16, (int)exact, exact ? "PASS" : "FAIL");
      if (!exact) fails17++;
      TCK(hipFree(dq8)); TCK(hipFree(dk8)); TCK(hipFree(dk8p));
      TCK(hipFree(dqs)); TCK(hipFree(dks)); TCK(hipFree(dksp));
      TCK(hipFree(dptab)); TCK(hipFree(dout_t)); TCK(hipFree(dtmax));
      TCK(hipFree(sel_fast)); TCK(hipFree(dsc_vg)); TCK(hipFree(dsc_p1));
      TCK(hipFree(dpos1)); TCK(hipFree(dsc_chunk)); TCK(hipFree(dsc16));
      TCK(hipFree(sel_ref));
    };
    run_wmma32_q8(525, 37, 2042, false);
    run_wmma32_q8(1034, 37, 4099, true);
    run_wmma32_q8(4096, 67, 16000, false);
    run_wmma32_q8(16384, 65, 65000, false);
    run_wmma32_q8(16384, 35, 65000, true);
    run_wmma32_q8(8192, 1536, 32768 - 1536, false);
    run_wmma32_q8(32768, 384, 131072 - 384, false);
    fails += fails17;
  }

  // ---- 18. ixrope: rope-table lookup in index_norm_rope is bit-identical to
  // the inline fp64 cos/sin, on both the Q path and the pooled-K path (incl.
  // the straddle block that falls back to inline below the table edge) ----
  {
    int fails19 = 0;
    auto run_ix = [&](int P, int BASE) {
      const float eps = 1e-6f;
      const double theta = 10000000.0;
      std::vector<float> proj((size_t)P * 640), norm(256);
      for (auto& v : proj) v = frand();
      for (auto& v : norm) v = frand() * 0.5f;
      float *dproj = dup(proj), *dnorm = dup(norm);
      float *dq1 = dalloc((size_t)P * 512), *dq2 = dalloc((size_t)P * 512);
      int nb = (BASE + P) / 4, b0 = BASE / 4, nblk = nb - b0;
      float *dk1 = dalloc((size_t)nb * 128), *dk2 = dalloc((size_t)nb * 128);
      float* draw = dalloc(512);
      ensure_rope_tab(theta, 64);
      float2* dcs;
      TCK(hipMalloc(&dcs, (size_t)P * 32 * sizeof(float2)));
      k_rope_cs<<<(P * 32 + 255) / 256, 256>>>(dcs, BASE, P);
      k_index_q<<<dim3(P, 4), 128>>>(dproj, dnorm, dq1, P, eps, theta, nullptr,
                                     BASE);
      k_index_q<<<dim3(P, 4), 128>>>(dproj, dnorm, dq2, P, eps, theta, nullptr,
                                     BASE, dcs);
      if (nblk > 0) {
        k_index_pool<<<nblk, 128>>>(dproj, dnorm + 128, dk1, eps, theta, BASE,
                                    draw);
        k_index_pool<<<nblk, 128>>>(dproj, dnorm + 128, dk2, eps, theta, BASE,
                                    draw, dcs);
      }
      std::vector<float> q1 = dget(dq1, (size_t)P * 512),
                         q2 = dget(dq2, (size_t)P * 512);
      std::vector<float> k1 = dget(dk1, (size_t)nb * 128),
                         k2 = dget(dk2, (size_t)nb * 128);
      int bad = memcmp(q1.data(), q2.data(), q1.size() * 4) |
                memcmp(k1.data(), k2.data(), k1.size() * 4);
      char nm[64];
      snprintf(nm, sizeof nm, "ixrope_P%d_base%d", P, BASE);
      printf("%-28s %s\n", nm, bad ? "FAIL (bit diff)" : "PASS");
      fails19 += bad != 0;
      TCK(hipFree(dproj));
      TCK(hipFree(dnorm));
      TCK(hipFree(dq1));
      TCK(hipFree(dq2));
      TCK(hipFree(dk1));
      TCK(hipFree(dk2));
      TCK(hipFree(draw));
      TCK(hipFree(dcs));
    };
    run_ix(517, 2051);  // base % 4 == 3: pool block 512 straddles, pos >= 2048
    run_ix(13, 0);      // position 0 covered, small ragged pool
    run_ix(8192, 8192); // aligned chunk shape
    fails += fails19;
  }

  // Short prefill/rejection replay must hand off the same convolution
  // history as sequential decode, including the next token's output.
  {
    constexpr int C = 10240;
    std::vector<float> hx(66 * C), hs(3 * C), hw(4 * C);
    for (auto& v : hx) v = frand();
    for (auto& v : hs) v = frand();
    for (auto& v : hw) v = frand();
    float *x = dup(hx), *w = dup(hw), *sr = dup(hs), *sg = dup(hs);
    float *yr = dalloc(C), *yg = dalloc(C);
    for (int P : {1,2,3,4,8,9,16,17,32,33,64,65}) {
      TCK(hipMemcpy(sr, hs.data(), hs.size()*4, hipMemcpyHostToDevice));
      TCK(hipMemcpy(sg, hs.data(), hs.size()*4, hipMemcpyHostToDevice));
      for (int t = 0; t < P; ++t)
        k_gdn_conv<<<(C+255)/256,256>>>(x+(size_t)t*C, w, sr, yr, C);
      k_convst_update<<<(C+255)/256,256>>>(sg, x, P, C);
      auto ref = dget(sr, 3*C), got = dget(sg, 3*C);
      bool pass = ref == got;
      k_gdn_conv<<<(C+255)/256,256>>>(x+(size_t)P*C, w, sr, yr, C);
      k_gdn_conv<<<(C+255)/256,256>>>(x+(size_t)P*C, w, sg, yg, C);
      pass = pass && dget(yr, C) == dget(yg, C);
      printf("convstate_handoff_P%-9d %s\n", P, pass ? "PASS" : "FAIL");
      fails += !pass;
    }
    for (float* ptr : {x, w, sr, sg, yr, yg}) TCK(hipFree(ptr));
  }

  // ---- A2: host page allocator (KvPagePool) + sequence table (KvSeqTable) ----
  {
    bool ok = true;
    auto expect = [&](bool c, const char* what) {
      if (!c) {
        printf("  kvpool: %s\n", what);
        ok = false;
      }
    };
    {  // order 1: lowest free page first
      KvPagePool pool;
      pool.init(10, 1);
      for (int i = 0; i < 10; i++) expect(pool.alloc() == i, "order1 alloc order");
      expect(pool.alloc() == -1, "order1 exhaustion");
      pool.unref(7);
      pool.unref(3);
      pool.unref(5);
      expect(pool.alloc() == 3 && pool.alloc() == 5 && pool.alloc() == 7,
             "order1 lowest-first reuse");
      pool.addref(4);
      expect(!pool.unref(4) && pool.unref(4) && pool.nfree() == 1, "refcount");
    }
    {  // order 2: scrambled permutation, FIFO reuse
      const int n = 160;
      KvPagePool pool;
      pool.init(n, 2);
      std::vector<int> got;
      for (int i = 0; i < n; i++) got.push_back(pool.alloc());
      expect(pool.alloc() == -1, "order2 exhaustion");
      std::vector<int> s = got;
      std::sort(s.begin(), s.end());
      bool perm = true, mono = true;
      for (int i = 0; i < n; i++) perm = perm && s[i] == i;
      for (int i = 1; i < n; i++) mono = mono && got[i] == got[i - 1] + 1;
      expect(perm, "order2 not a permutation");
      expect(!mono, "order2 not scrambled");
      pool.unref(got[5]);
      pool.unref(got[2]);
      expect(pool.alloc() == got[5] && pool.alloc() == got[2], "order2 FIFO reuse");
    }
    {  // sequence table: prefix mapping, trim, guard entries
      const int n = 160;
      KvPagePool pool;
      pool.init(n, 1);
      KvSeqTable seq;
      seq.init(n, pool.guard());
      expect(seq.reserve(pool, 1) && seq.mapped == 1, "reserve 1 row");
      expect(seq.reserve(pool, 256) && seq.mapped == 1, "reserve full page");
      expect(seq.reserve(pool, 257) && seq.mapped == 2, "reserve page+1");
      expect(seq.reserve(pool, n * KV_PAGE) && seq.mapped == n, "reserve all");
      expect(!seq.reserve(pool, n * KV_PAGE + 1), "reserve beyond table");
      bool ident = true;
      for (int i = 0; i < n; i++) ident = ident && seq.tab[i] == i;
      expect(ident, "order1 fresh sequence is identity");
      expect(seq.trim(pool, 300) == n - 2 && seq.mapped == 2 && pool.nfree() == n - 2,
             "trim keeps the page holding row pos-1");
      bool guard = true;
      for (int i = 2; i < n; i++) guard = guard && seq.tab[i] == pool.guard();
      expect(guard, "trimmed entries point at the guard page");
      expect(seq.trim(pool, 0) == 2 && seq.mapped == 0 && pool.nfree() == n, "trim to 0");
      expect(seq.reserve(pool, 1000) && seq.tab[0] == 0 && seq.tab[3] == 3,
             "order1 re-map after reset is identity again");
    }
    {  // order 2 rotation + conservation under a random reserve/trim workload
      const int n = 64;
      KvPagePool pool;
      pool.init(n, 2);
      KvSeqTable seq;
      seq.init(n, pool.guard());
      std::mt19937 wr(7);
      int first_prev = -1, rotations = 0;
      for (int it = 0; it < 500; it++) {
        const int end = (int)(wr() % (unsigned)(n * KV_PAGE + 1));
        if (wr() % 3 == 0) {
          const bool had = seq.mapped > 0;
          seq.trim(pool, 0);
          seq.reserve(pool, std::max(1, end));
          if (had && seq.tab[0] != first_prev) rotations++;
          first_prev = seq.tab[0];
        } else if (wr() % 2) {
          seq.trim(pool, end);
        } else {
          expect(seq.reserve(pool, end), "random reserve failed");
        }
        std::vector<char> seen((size_t)n, 0);
        bool dup = false;
        for (int i = 0; i < seq.mapped; i++) {
          const int p = seq.tab[i];
          if (p < 0 || p >= n || seen[(size_t)p]) dup = true;
          else seen[(size_t)p] = 1;
        }
        for (int i = seq.mapped; i < n; i++) dup = dup || seq.tab[i] != pool.guard();
        if (dup || pool.nfree() + seq.mapped != n) {
          expect(false, "conservation / double mapping");
          break;
        }
        if (seq.mapped == 0) first_prev = -1;
      }
      expect(rotations > 0, "order2 never rotated physical pages");
    }
    printf("%-28s %s\n", "kvpool_alloc_table", ok ? "PASS" : "FAIL");
    fails += !ok;
    // A3: checkpoint pin / adopt / copy-on-write bookkeeping
    ok = true;
    {
      const int n = 16;
      KvPagePool pool;
      pool.init(n, 1);
      KvSeqTable seq;
      seq.init(n, pool.guard());
      expect(seq.reserve(pool, 1000) && seq.mapped == 4, "a3 reserve");
      std::vector<int> ck = seq.pin(pool, 900);  // ceil(900/256) = 4 pages
      expect(ck.size() == 4 && pool.ref[3] == 2, "a3 pin takes a reference");
      seq.trim(pool, 0);  // reset_state: the pinned pages stay allocated
      expect(pool.nfree() == n - 4, "a3 pinned pages survive reset");
      expect(seq.reserve(pool, 600) && seq.tab[0] == 4, "a3 next sequence gets fresh pages");
      seq.adopt(pool, ck);  // rckpt restore
      expect(seq.mapped == 4 && seq.tab[3] == 3 && pool.nfree() == n - 4 &&
                 pool.ref[3] == 2 && seq.tab[4] == pool.guard(),
             "a3 adopt maps the checkpoint pages");
      const int p = pool.alloc();  // copy-on-write of the tail page
      seq.replace(pool, 3, p);
      expect(seq.tab[3] == p && pool.ref[3] == 1 && pool.ref[(size_t)p] == 1, "a3 replace");
      KvSeqTable::unpin(pool, ck);  // checkpoint evicted
      expect(pool.ref[3] == 0 && pool.ref[0] == 1 && pool.nfree() == n - 4, "a3 unpin");
      seq.trim(pool, 0);
      expect(pool.nfree() == n, "a3 conservation");
      std::vector<int> e = seq.pin(pool, 0);
      expect(e.empty(), "a3 pin of an empty prefix");
    }
    printf("%-28s %s\n", "kvpool_pin_cow", ok ? "PASS" : "FAIL");
    fails += !ok;
  }

  // GDN dynamic row width (gdn_row_f) regression: k_gdn_rowsave,
  // k_gdnf_bf16_verify_pre_b, k_gdn_commit and k_gdn_commit_bf16 across
  // hv = 32 (Qwen4), 48 (Qwen3.8), and 64 (future >48 heads).
  {
    auto run_gdn_grow_case = [&](int hv) {
      const int ngdn = 2, P = 4, n = 3, cols = 256;
      const int nqkv = 4096 + hv * 128;
      const size_t row_f = (size_t)(2048 + hv * 128 + 2 * hv);
      const size_t grow_rs = (size_t)ngdn * row_f;
      const size_t s_elems = (size_t)ngdn * hv * 128 * 128;
      const size_t kCanary = 256;
      const float kCanaryVal = 12345.5f;

      std::vector<float> h_S0(s_elems);
      for (float& v : h_S0) v = frand() * 0.1f;

      float *d_grow = nullptr, *d_S_ref = nullptr, *d_S_com = nullptr, *d_out = nullptr;
      uint16_t* d_S_bf16 = nullptr;
      TCK(hipMalloc(&d_grow, ((size_t)P * grow_rs + kCanary) * sizeof(float)));
      TCK(hipMalloc(&d_S_ref, s_elems * sizeof(float)));
      TCK(hipMalloc(&d_S_com, s_elems * sizeof(float)));
      TCK(hipMalloc(&d_S_bf16, s_elems * sizeof(uint16_t)));
      TCK(hipMalloc(&d_out, (size_t)P * nqkv * sizeof(float)));

      auto reset_grow = [&]() {
        std::vector<float> init((size_t)P * grow_rs + kCanary, kCanaryVal);
        TCK(hipMemcpy(d_grow, init.data(), init.size() * sizeof(float), hipMemcpyHostToDevice));
      };
      auto check_canary = [&]() -> bool {
        std::vector<float> tail(kCanary);
        TCK(hipMemcpy(tail.data(), d_grow + (size_t)P * grow_rs, kCanary * sizeof(float),
                      hipMemcpyDeviceToHost));
        for (float v : tail)
          if (v != kCanaryVal) return false;
        return true;
      };

      // Path A: k_gdn_rowsave -> k_gdn_commit & k_gdn_commit_bf16 vs k_gdn_verify
      {
        reset_grow();
        TCK(hipMemcpy(d_S_ref, h_S0.data(), s_elems * sizeof(float), hipMemcpyHostToDevice));
        TCK(hipMemcpy(d_S_com, h_S0.data(), s_elems * sizeof(float), hipMemcpyHostToDevice));
        std::vector<uint16_t> h_S0_bf16(s_elems);
        for (size_t i = 0; i < s_elems; i++) h_S0_bf16[i] = bf16_bits(h_S0[i]);
        TCK(hipMemcpy(d_S_bf16, h_S0_bf16.data(), s_elems * sizeof(uint16_t),
                      hipMemcpyHostToDevice));

        float *d_convb = nullptr, *d_g = nullptr, *d_b = nullptr;
        TCK(hipMalloc(&d_convb, (size_t)P * nqkv * sizeof(float)));
        TCK(hipMalloc(&d_g, (size_t)P * hv * sizeof(float)));
        TCK(hipMalloc(&d_b, (size_t)P * hv * sizeof(float)));

        for (int gi = 0; gi < ngdn; gi++) {
          std::vector<float> h_convb((size_t)P * nqkv), h_g((size_t)P * hv), h_b((size_t)P * hv);
          for (float& v : h_convb) v = frand() * 0.2f;
          for (float& v : h_g) v = -0.05f - 0.3f * fabsf(frand());
          for (float& v : h_b) v = 0.05f + 0.4f * fabsf(frand());
          TCK(hipMemcpy(d_convb, h_convb.data(), h_convb.size() * sizeof(float),
                        hipMemcpyHostToDevice));
          TCK(hipMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), hipMemcpyHostToDevice));
          TCK(hipMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), hipMemcpyHostToDevice));

          launch_k_gdn_rowsave(P, 1, 1, 256, 0, d_convb, d_g, d_b,
                               d_grow + (size_t)gi * row_f, grow_rs, P, 0, hv);
          launch_k_gdn_verify(hv, 1, 1, 512, 0, d_convb, d_g, d_b,
                              d_S_ref + (size_t)gi * hv * 128 * 128, d_out, n, nqkv, 0);
        }
        launch_k_gdn_commit(hv, (unsigned)ngdn, 1, 512, 0, d_grow, grow_rs, d_S_com, n, 0);
        launch_k_gdn_commit_bf16(hv, (unsigned)ngdn, 1, 512, 0, d_grow, grow_rs, d_S_bf16, n, 0);
        TCK(hipDeviceSynchronize());

        std::vector<float> ref(s_elems), com(s_elems);
        std::vector<uint16_t> com_bf16(s_elems);
        TCK(hipMemcpy(ref.data(), d_S_ref, s_elems * sizeof(float), hipMemcpyDeviceToHost));
        TCK(hipMemcpy(com.data(), d_S_com, s_elems * sizeof(float), hipMemcpyDeviceToHost));
        TCK(hipMemcpy(com_bf16.data(), d_S_bf16, s_elems * sizeof(uint16_t),
                      hipMemcpyDeviceToHost));

        double maxdiff = 0.0, maxdiff_bf16 = 0.0;
        for (size_t i = 0; i < s_elems; i++) {
          maxdiff = std::max(maxdiff, fabs((double)com[i] - (double)ref[i]));
          uint32_t u = (uint32_t)com_bf16[i] << 16;
          float bf = 0.f;
          memcpy(&bf, &u, 4);
          maxdiff_bf16 = std::max(maxdiff_bf16, fabs((double)bf - (double)ref[i]));
        }
        bool canary_ok = check_canary();
        char nm[64];
        snprintf(nm, sizeof nm, "gdn_rowsave_commit_hv%d", hv);
        check(nm, canary_ok ? maxdiff : 1.0, 0.0);
        snprintf(nm, sizeof nm, "gdn_commit_bf16_hv%d", hv);
        check(nm, canary_ok ? maxdiff_bf16 : 1.0, 2e-2);

        TCK(hipFree(d_convb));
        TCK(hipFree(d_g));
        TCK(hipFree(d_b));
      }

      // Path B: k_gdnf_bf16_verify_pre_b -> k_gdn_commit vs k_gdn_verify
      {
        reset_grow();
        TCK(hipMemcpy(d_S_ref, h_S0.data(), s_elems * sizeof(float), hipMemcpyHostToDevice));
        TCK(hipMemcpy(d_S_com, h_S0.data(), s_elems * sizeof(float), hipMemcpyHostToDevice));

        float *d_qkvb = nullptr, *d_cw = nullptr, *d_convst = nullptr, *d_convb = nullptr;
        float *d_csnap = nullptr, *d_xb = nullptr, *d_g = nullptr, *d_b = nullptr;
        float *d_Alog = nullptr, *d_dtb = nullptr;
        uint16_t *d_aw = nullptr, *d_bw = nullptr;
        const size_t csnap_rs = (size_t)ngdn * 3 * nqkv;
        TCK(hipMalloc(&d_qkvb, (size_t)P * nqkv * sizeof(float)));
        TCK(hipMalloc(&d_cw, (size_t)nqkv * 4 * sizeof(float)));
        TCK(hipMalloc(&d_convst, (size_t)3 * nqkv * sizeof(float)));
        TCK(hipMalloc(&d_convb, (size_t)P * nqkv * sizeof(float)));
        TCK(hipMalloc(&d_csnap, (size_t)P * csnap_rs * sizeof(float)));
        TCK(hipMalloc(&d_xb, (size_t)P * cols * sizeof(float)));
        TCK(hipMalloc(&d_g, (size_t)P * hv * sizeof(float)));
        TCK(hipMalloc(&d_b, (size_t)P * hv * sizeof(float)));
        TCK(hipMalloc(&d_Alog, (size_t)hv * sizeof(float)));
        TCK(hipMalloc(&d_dtb, (size_t)hv * sizeof(float)));
        TCK(hipMalloc(&d_aw, (size_t)hv * cols * sizeof(uint16_t)));
        TCK(hipMalloc(&d_bw, (size_t)hv * cols * sizeof(uint16_t)));

        for (int gi = 0; gi < ngdn; gi++) {
          std::vector<float> h_qkvb((size_t)P * nqkv), h_cw((size_t)nqkv * 4),
              h_convst((size_t)3 * nqkv), h_xb((size_t)P * cols), h_Alog((size_t)hv),
              h_dtb((size_t)hv);
          std::vector<uint16_t> h_aw((size_t)hv * cols), h_bw((size_t)hv * cols);
          for (float& v : h_qkvb) v = frand() * 0.2f;
          for (float& v : h_cw) v = frand() * 0.2f;
          for (float& v : h_convst) v = frand() * 0.2f;
          for (float& v : h_xb) v = frand() * 0.1f;
          for (float& v : h_Alog) v = -1.f + 0.5f * frand();
          for (float& v : h_dtb) v = frand() * 0.2f;
          for (uint16_t& v : h_aw) v = bf16_bits(frand() * 0.1f);
          for (uint16_t& v : h_bw) v = bf16_bits(frand() * 0.1f);

          TCK(hipMemcpy(d_qkvb, h_qkvb.data(), h_qkvb.size() * sizeof(float),
                        hipMemcpyHostToDevice));
          TCK(hipMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), hipMemcpyHostToDevice));
          TCK(hipMemcpy(d_convst, h_convst.data(), h_convst.size() * sizeof(float),
                        hipMemcpyHostToDevice));
          TCK(hipMemcpy(d_xb, h_xb.data(), h_xb.size() * sizeof(float), hipMemcpyHostToDevice));
          TCK(hipMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * sizeof(float),
                        hipMemcpyHostToDevice));
          TCK(hipMemcpy(d_dtb, h_dtb.data(), h_dtb.size() * sizeof(float), hipMemcpyHostToDevice));
          TCK(hipMemcpy(d_aw, h_aw.data(), h_aw.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
          TCK(hipMemcpy(d_bw, h_bw.data(), h_bw.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

          launch_k_gdnf_bf16_verify_pre_b(
              P, nqkv, hv, d_qkvb, d_cw, d_convst, d_convb,
              d_csnap + (size_t)gi * 3 * nqkv, csnap_rs,
              d_grow + (size_t)gi * row_f, grow_rs, 1.f / sqrtf(128.f),
              d_aw, d_bw, d_xb, cols, d_g, d_b, d_Alog, d_dtb, 0);
          launch_k_gdn_verify(hv, 1, 1, 512, 0, d_convb, d_g, d_b,
                              d_S_ref + (size_t)gi * hv * 128 * 128, d_out, n, nqkv, 0);
        }
        launch_k_gdn_commit(hv, (unsigned)ngdn, 1, 512, 0, d_grow, grow_rs, d_S_com, n, 0);
        TCK(hipDeviceSynchronize());

        std::vector<float> ref(s_elems), com(s_elems);
        TCK(hipMemcpy(ref.data(), d_S_ref, s_elems * sizeof(float), hipMemcpyDeviceToHost));
        TCK(hipMemcpy(com.data(), d_S_com, s_elems * sizeof(float), hipMemcpyDeviceToHost));
        double maxdiff = 0.0;
        for (size_t i = 0; i < s_elems; i++)
          maxdiff = std::max(maxdiff, fabs((double)com[i] - (double)ref[i]));
        bool canary_ok = check_canary();
        char nm[64];
        snprintf(nm, sizeof nm, "gdnf_bf16_vpre_commit_hv%d", hv);
        check(nm, canary_ok ? maxdiff : 1.0, 0.0);

        TCK(hipFree(d_qkvb));
        TCK(hipFree(d_cw));
        TCK(hipFree(d_convst));
        TCK(hipFree(d_convb));
        TCK(hipFree(d_csnap));
        TCK(hipFree(d_xb));
        TCK(hipFree(d_g));
        TCK(hipFree(d_b));
        TCK(hipFree(d_Alog));
        TCK(hipFree(d_dtb));
        TCK(hipFree(d_aw));
        TCK(hipFree(d_bw));
      }

      TCK(hipFree(d_grow));
      TCK(hipFree(d_S_ref));
      TCK(hipFree(d_S_com));
      TCK(hipFree(d_S_bf16));
      TCK(hipFree(d_out));
    };
    run_gdn_grow_case(32);
    run_gdn_grow_case(48);
    run_gdn_grow_case(64);
  }

  // ---- Halogen 0.22+ HT4 (dtype 27, {0x8d27, 0xb27b}) decode & GEMV/WMMA ----
  {
    const int O = 256, K = 512, P = 9;
    const int nty = O / 128, ntx = K / 128;
    std::vector<uint8_t> codes((size_t)nty * ntx * 8192);
    for (auto& b : codes) b = (uint8_t)rng();
    std::vector<float> suh(K), svh(O), xf((size_t)P * K);
    for (auto& v : suh) v = ((rng() & 1) ? 1.f : -1.f) * (0.5f + 0.2f * frand());
    for (auto& v : svh) v = ((rng() & 1) ? 1.f : -1.f) * (0.05f + 0.02f * frand());
    for (auto& v : xf) v = frand();

    uint8_t* dw = nullptr;
    float *dsuh = nullptr, *dsvh = nullptr, *dx = nullptr, *dy1 = nullptr, *dy9 = nullptr,
          *dyg = nullptr;
    uint16_t *dbf0 = nullptr, *dbf1 = nullptr;
    TCK(hipMalloc(&dw, codes.size()));
    TCK(hipMalloc(&dsuh, suh.size() * 4));
    TCK(hipMalloc(&dsvh, svh.size() * 4));
    TCK(hipMalloc(&dx, xf.size() * 4));
    TCK(hipMalloc(&dy1, (size_t)O * 4));
    TCK(hipMalloc(&dy9, (size_t)P * O * 4));
    TCK(hipMalloc(&dyg, (size_t)P * O * 4));
    TCK(hipMalloc(&dbf0, (size_t)O * K * 2));
    TCK(hipMalloc(&dbf1, (size_t)O * K * 2));
    TCK(hipMemcpy(dw, codes.data(), codes.size(), hipMemcpyHostToDevice));
    TCK(hipMemcpy(dsuh, suh.data(), suh.size() * 4, hipMemcpyHostToDevice));
    TCK(hipMemcpy(dsvh, svh.data(), svh.size() * 4, hipMemcpyHostToDevice));
    TCK(hipMemcpy(dx, xf.data(), xf.size() * 4, hipMemcpyHostToDevice));

    launch_k_ht4n_deq_bf16(nty * ntx, 1, 1, 256, 0, dw, dsuh, dsvh, dbf0, K, g_str);
    launch_k_ht4n_deq_bf16_h(nty * ntx, 1, 1, 256, 0, dw, dsuh, dsvh, dbf1, K, g_str);
    TCK(hipStreamSynchronize(g_str));
    std::vector<uint16_t> hbf0((size_t)O * K), hbf1((size_t)O * K);
    TCK(hipMemcpy(hbf0.data(), dbf0, hbf0.size() * 2, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(hbf1.data(), dbf1, hbf1.size() * 2, hipMemcpyDeviceToHost));
    double deq_diff = 0.0;
    for (size_t i = 0; i < hbf0.size(); i++)
      if (hbf0[i] != hbf1[i]) deq_diff = 1.0;
    check("ht4n_deq_bf16_vs_h", deq_diff, 0.0);

    WView w{};
    w.dtype = 27;
    w.data = dw;
    w.rows = O;
    w.cols = K;
    w.suh = dsuh;
    w.svh = dsvh;
    const bool ok_w9 = ht_wmma(w, dx, false, K, dy9, O, P, 0, O);
    const bool ok_w1 = ht_wmma(w, dx + (size_t)4 * K, false, K, dy1, O, 1, 0, O);
    const bool ok_g1 = ht_gemv(w, dx, false, K, dyg, O, 1, 0, O);
    TCK(hipStreamSynchronize(g_str));
    std::vector<float> hy9((size_t)P * O), hy1(O), hyg(O);
    TCK(hipMemcpy(hy9.data(), dy9, hy9.size() * 4, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(hy1.data(), dy1, hy1.size() * 4, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(hyg.data(), dyg, hyg.size() * 4, hipMemcpyDeviceToHost));
    double ri_diff = (!ok_w9 || !ok_w1) ? 1.0 : 0.0;
    for (int r = 0; r < O; r++)
      if (hy9[(size_t)4 * O + r] != hy1[r]) ri_diff = 1.0;
    check("ht4n_wmma_row_invariance", ri_diff, 0.0);

    auto bf2f = [](uint16_t u) {
      uint32_t b = (uint32_t)u << 16;
      float f;
      memcpy(&f, &b, 4);
      return f;
    };
    double maxrel = ok_g1 ? 0.0 : 1.0, ref_peak = 1e-6;
    std::vector<double> ref0(O, 0.0);
    for (int r = 0; r < O; r++) {
      double s = 0.0;
      for (int c = 0; c < K; c++) s += (double)bf2f(hbf0[(size_t)r * K + c]) * (double)xf[c];
      ref0[r] = s;
      ref_peak = std::max(ref_peak, fabs(s));
    }
    for (int r = 0; r < O; r++)
      maxrel = std::max(maxrel, fabs((double)hyg[r] - ref0[r]) / ref_peak);
    check("ht4n_gemv_vs_deq_bf16", maxrel, 5e-3);

    TCK(hipFree(dw));
    TCK(hipFree(dsuh));
    TCK(hipFree(dsvh));
    TCK(hipFree(dx));
    TCK(hipFree(dy1));
    TCK(hipFree(dy9));
    TCK(hipFree(dyg));
    TCK(hipFree(dbf0));
    TCK(hipFree(dbf1));
  }

  // Native BF16 GGUF support: BF16 embedding gather (FP32 + HC4 BF16),
  // BF16 multi-row GEMV with BF16 activations (row-invariant), and
  // gguf_map::add_q8 native BF16 passthrough (view + row/block remap).
  {
    constexpr int V = 16, C = 2048, P = 5, outstride = C * 4;
    std::vector<uint16_t> hw((size_t)V * C);
    for (size_t i = 0; i < hw.size(); i++) hw[i] = gguf_map::f2bf(frand());
    std::vector<int> htok = {3, 0, 15, 7, 11};
    uint16_t* dw = nullptr;
    int* dtok = nullptr;
    float* dout_f = nullptr;
    uint16_t* dout_hc4 = nullptr;
    TCK(hipMalloc(&dw, hw.size() * 2));
    TCK(hipMalloc(&dtok, P * sizeof(int)));
    TCK(hipMalloc(&dout_f, (size_t)P * outstride * 4));
    TCK(hipMalloc(&dout_hc4, (size_t)P * 4 * C * 2));
    TCK(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
    TCK(hipMemcpy(dtok, htok.data(), P * sizeof(int), hipMemcpyHostToDevice));
    TCK(hipMemset(dout_f, 0, (size_t)P * outstride * 4));
    TCK(hipMemset(dout_hc4, 0, (size_t)P * 4 * C * 2));

    bf16_row_b_st(false, dw, dtok, C, dout_f, outstride, P, g_str);
    bf16_row_b_st(true, dw, dtok, C, dout_hc4, 0, P, g_str);
    TCK(hipStreamSynchronize(g_str));

    std::vector<float> hof((size_t)P * outstride);
    std::vector<uint16_t> hoh((size_t)P * 4 * C);
    TCK(hipMemcpy(hof.data(), dout_f, hof.size() * 4, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(hoh.data(), dout_hc4, hoh.size() * 2, hipMemcpyDeviceToHost));

    double emb_f_diff = 0.0, emb_hc_diff = 0.0;
    for (int p = 0; p < P; p++) {
      const int tid = htok[p];
      for (int c = 0; c < C; c++) {
        const uint16_t bits = hw[(size_t)tid * C + c];
        const uint32_t u = (uint32_t)bits << 16;
        float ref;
        memcpy(&ref, &u, 4);
        if (hof[(size_t)p * outstride + c] != ref) emb_f_diff = 1.0;
        for (int b = 0; b < 4; b++) {
          if (hoh[((size_t)p * 4 + b) * C + c] != bits) emb_hc_diff = 1.0;
        }
      }
    }
    check("bf16_row_b_f32_exact", emb_f_diff, 0.0);
    check("bf16_row_b_hc4_exact", emb_hc_diff, 0.0);

    // bf16_gemv_mr_st with XBF16=true: accuracy vs FP32 ref + row-invariance
    constexpr int R = 128, K = 512;
    std::vector<uint16_t> hwm((size_t)R * K), hxb((size_t)P * K);
    std::vector<float> hxf((size_t)P * K);
    for (auto& v : hwm) v = gguf_map::f2bf(frand());
    for (size_t i = 0; i < hxb.size(); i++) {
      hxb[i] = gguf_map::f2bf(frand());
      uint32_t u = (uint32_t)hxb[i] << 16;
      memcpy(&hxf[i], &u, 4);
    }
    uint16_t *dwm = nullptr, *dxb = nullptr;
    float *dxf = nullptr, *dy_bf = nullptr, *dy_f32 = nullptr, *dy_p1 = nullptr;
    TCK(hipMalloc(&dwm, hwm.size() * 2));
    TCK(hipMalloc(&dxb, hxb.size() * 2));
    TCK(hipMalloc(&dxf, hxf.size() * 4));
    TCK(hipMalloc(&dy_bf, (size_t)P * R * 4));
    TCK(hipMalloc(&dy_f32, (size_t)P * R * 4));
    TCK(hipMalloc(&dy_p1, (size_t)R * 4));
    TCK(hipMemcpy(dwm, hwm.data(), hwm.size() * 2, hipMemcpyHostToDevice));
    TCK(hipMemcpy(dxb, hxb.data(), hxb.size() * 2, hipMemcpyHostToDevice));
    TCK(hipMemcpy(dxf, hxf.data(), hxf.size() * 4, hipMemcpyHostToDevice));
    const int blocks = (R + 31) / 32;
    bf16_gemv_mr_st(P, true, dwm, dxb, dy_bf, R, K, K, blocks, 512, g_str);
    bf16_gemv_mr_st(P, false, dwm, dxf, dy_f32, R, K, K, blocks, 512, g_str);
    bf16_gemv_mr_st(1, true, dwm, dxb + 2 * K, dy_p1, R, K, K, blocks, 512, g_str);
    TCK(hipStreamSynchronize(g_str));
    std::vector<float> hy_bf((size_t)P * R), hy_f32((size_t)P * R), hy_p1(R);
    TCK(hipMemcpy(hy_bf.data(), dy_bf, hy_bf.size() * 4, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(hy_f32.data(), dy_f32, hy_f32.size() * 4, hipMemcpyDeviceToHost));
    TCK(hipMemcpy(hy_p1.data(), dy_p1, hy_p1.size() * 4, hipMemcpyDeviceToHost));
    double mr_xbf_diff = 0.0, mr_ri_diff = 0.0;
    for (size_t i = 0; i < hy_bf.size(); i++)
      mr_xbf_diff = std::max(mr_xbf_diff, (double)fabsf(hy_bf[i] - hy_f32[i]));
    for (int r = 0; r < R; r++)
      if (hy_bf[2 * R + r] != hy_p1[r]) mr_ri_diff = 1.0;
    check("bf16_gemv_mr_xbf16_vs_f32", mr_xbf_diff, 0.0);
    check("bf16_gemv_mr_xbf16_rowinv", mr_ri_diff, 0.0);

    // Expert widening and dense column/row permutations must preserve every code.
    {
      gguf::Tensor src{};
      src.name = "test.q4";
      src.type = gguf::Q4_0;
      src.nd = 2;
      src.ne[0] = 64;
      src.ne[1] = 2;
      uint8_t raw[4 * 18];
      for (int b = 0; b < 4; ++b) {
        const uint16_t scale = gguf_map::f2h((b - 2) * 0.5f);
        memcpy(raw + b * 18, &scale, 2);
        for (int j = 0; j < 16; ++j) raw[b * 18 + j + 2] = j | ((15 - j) << 4);
      }
      src.data = raw;
      src.nbytes = sizeof(raw);
      GgExpandedExpert wide(src);
      float a[128], b[128];
      gguf::dequant_row(src.type, raw, a, 128);
      gguf::dequant_row(wide.tensor.type, wide.tensor.data, b, 128);
      bool exact = wide.tensor.nbytes == 136 && wide.tensor.shard < 0 &&
                   !memcmp(a, b, sizeof(a)) && ((uintptr_t)wide.tensor.data % 4096 == 0);
      hgn::Checkpoint mapped;
      gguf_map::add_q8(mapped, "mtp.test.q4", src, {2, 64}, {1, 0}, {1, 0});
      const auto& dst = mapped.at("mtp.test.q4");
      exact &= dst.dtype == 8 && dst.data_size == 136;
      for (int i = 0; i < 4 && exact; ++i) {
        exact &= !memcmp(dst.data + 128 + 2 * i, raw + (3 - i) * 18, 2);
        for (int j = 0; j < 32; ++j) {
          const int code = j < 16 ? j - 8 : 23 - j;
          exact &= (int8_t)dst.data[i * 32 + j] == code;
          exact &= a[i * 32 + j] == code * ((i - 2) * 0.5f);
        }
      }
      check("gguf_q40_widen_exact", exact ? 0 : 1, 0);
      src.type = gguf::Q4_K;
      src.ne[0] = 256;
      uint8_t packed[288];
      for (int i = 0; i < 288; ++i) packed[i] = (uint8_t)(i * 53 + 17);
      for (int i : {0, 144}) {
        packed[i] = packed[i + 2] = 0;
        packed[i + 1] = 0x38;
        packed[i + 3] = 0x34;
      }
      src.data = packed;
      src.nbytes = sizeof(packed);
      GgExpandedExpert k(src);
      float ref[512], got[512];
      gguf::dequant_row(src.type, packed, ref, 512);
      gguf::dequant_row(k.tensor.type, k.tensor.data, got, 512);
      check("gguf_q4k_q5k_widen_exact",
            k.tensor.nbytes == 352 && !memcmp(ref, got, sizeof(ref)) ? 0 : 1, 0);
      --src.nbytes;
      bool rejected = false;
      try { GgExpandedExpert invalid(src); } catch (const std::runtime_error&) { rejected = true; }
      check("gguf_widen_short_rejected", rejected ? 0 : 1, 0);
    }

    // gguf_map::add_q8 BF16 native passthrough (zero-copy view + row/block remap)
    const bool prev_nat = gguf_map::g_native_dense;
    const bool prev_nat_bf16 = gguf_map::g_native_bf16_dense;
    const bool prev_q6 = gguf_map::g_dense_q6;
    const int prev_q4 = gguf_map::g_dense_q4;
    gguf_map::g_native_dense = true;
    gguf_map::g_native_bf16_dense = true;
    gguf_map::g_dense_q6 = false;
    gguf_map::g_dense_q4 = 0;
    std::vector<uint16_t> raw_bf(4 * 64);
    for (size_t i = 0; i < raw_bf.size(); i++) raw_bf[i] = (uint16_t)(0x3f80u + (uint16_t)i);
    gguf::Tensor gt{};
    gt.name = "test.bf16";
    gt.type = gguf::BF16;
    gt.nd = 2;
    gt.ne[0] = 64;
    gt.ne[1] = 4;
    gt.data = reinterpret_cast<const uint8_t*>(raw_bf.data());
    gt.nbytes = raw_bf.size() * 2;
    hgn::Checkpoint ck;
    gguf_map::add_q8(ck, "m.view", gt, {4, 64});
    gguf_map::add_q8(ck, "m.remap", gt, {2, 64}, {3, 1}, {1, 0});
    gguf_map::g_native_bf16_dense = false;
    gguf_map::add_q8(ck, "m.q8", gt, {4, 64});
    gguf_map::g_native_dense = prev_nat;
    gguf_map::g_native_bf16_dense = prev_nat_bf16;
    gguf_map::g_dense_q6 = prev_q6;
    gguf_map::g_dense_q4 = prev_q4;
    const hgn::Tensor& tv = ck.at("m.view");
    const hgn::Tensor& tr = ck.at("m.remap");
    const hgn::Tensor& tq = ck.at("m.q8");
    bool map_ok = (tv.dtype == 0 && tv.data == gt.data && tv.data_size == gt.nbytes &&
                   tr.dtype == 0 && tr.data_size == 2 * 64 * 2 && tq.dtype == 8);
    if (map_ok) {
      const uint16_t* p = reinterpret_cast<const uint16_t*>(tr.data);
      const uint32_t rm[2] = {3, 1}, bm[2] = {1, 0};
      for (int r = 0; r < 2; r++)
        for (int b = 0; b < 2; b++)
          for (int j = 0; j < 32; j++)
            if (p[r * 64 + b * 32 + j] != raw_bf[rm[r] * 64 + bm[b] * 32 + j]) map_ok = false;
    }
    check("gguf_map_bf16_native", map_ok ? 0.0 : 1.0, 0.0);

    // bf16_gemv_brow (with & without kSilu) on non-power-of-two K=2560
    {
      const int BR = 128, BK = 2560, BP = 5;
      std::vector<uint16_t> hwb((size_t)BR * BK), hxb2((size_t)BP * BK);
      std::vector<float> hxf2((size_t)BP * BK);
      for (size_t i = 0; i < hwb.size(); i++)
        hwb[i] = gguf_map::f2bf((float)(((int)(i * 19 + 5) % 41) - 20) * 0.03f);
      for (size_t i = 0; i < hxb2.size(); i++) {
        uint16_t b = gguf_map::f2bf((float)(((int)(i * 11 + 3) % 29) - 14) * 0.04f);
        hxb2[i] = b;
        uint32_t u = (uint32_t)b << 16;
        memcpy(&hxf2[i], &u, 4);
      }
      uint16_t *dwb = nullptr, *dxb2 = nullptr;
      float *dxf2 = nullptr, *dy_b = nullptr, *dy_f = nullptr, *dy_1 = nullptr, *dy_s = nullptr;
      TCK(hipMalloc(&dwb, hwb.size() * 2));
      TCK(hipMalloc(&dxb2, hxb2.size() * 2));
      TCK(hipMalloc(&dxf2, hxf2.size() * 4));
      TCK(hipMalloc(&dy_b, (size_t)BP * BR * 4));
      TCK(hipMalloc(&dy_f, (size_t)BP * BR * 4));
      TCK(hipMalloc(&dy_1, (size_t)BR * 4));
      TCK(hipMalloc(&dy_s, (size_t)BP * BR * 4));
      TCK(hipMemcpy(dwb, hwb.data(), hwb.size() * 2, hipMemcpyHostToDevice));
      TCK(hipMemcpy(dxb2, hxb2.data(), hxb2.size() * 2, hipMemcpyHostToDevice));
      TCK(hipMemcpy(dxf2, hxf2.data(), hxf2.size() * 4, hipMemcpyHostToDevice));
      bf16_gemv_brow_st(BP, true, dwb, dxb2, dy_b, BR, BK, BK, g_str);
      bf16_gemv_brow_st(BP, false, dwb, dxf2, dy_f, BR, BK, BK, g_str);
      bf16_gemv_brow_st(1, true, dwb, dxb2 + 2 * BK, dy_1, BR, BK, BK, g_str);
      bf16_gemv_brow_silu_st(BP, true, dwb, dxb2, dy_s, BR, BK, BK, g_str);
      launch_k_silu_scale((unsigned)((BP * BR + 255) / 256), 1, 1, 256, 0, dy_f, 0.25f, BP * BR,
                          g_str);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> hy_b((size_t)BP * BR), hy_f((size_t)BP * BR), hy_1(BR),
          hy_s((size_t)BP * BR);
      TCK(hipMemcpy(hy_b.data(), dy_b, hy_b.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hy_f.data(), dy_f, hy_f.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hy_1.data(), dy_1, hy_1.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hy_s.data(), dy_s, hy_s.size() * 4, hipMemcpyDeviceToHost));
      double ref_err = 0.0, ri_err = 0.0, silu_err = 0.0;
      for (int p = 0; p < BP; p++) {
        for (int r = 0; r < BR; r++) {
          double acc = 0.0;
          for (int k = 0; k < BK; k++) {
            uint32_t wu = (uint32_t)hwb[(size_t)r * BK + k] << 16;
            float wf;
            memcpy(&wf, &wu, 4);
            acc += (double)wf * (double)hxf2[(size_t)p * BK + k];
          }
          ref_err = std::max(ref_err, fabs((double)hy_b[(size_t)p * BR + r] - acc) /
                                          std::max(1.0, fabs(acc)));
          if (hy_s[(size_t)p * BR + r] != hy_f[(size_t)p * BR + r]) silu_err = 1.0;
        }
      }
      for (int r = 0; r < BR; r++)
        if (hy_b[2 * BR + r] != hy_1[r]) ri_err = 1.0;
      check("bf16_gemv_brow_vs_ref", ref_err, 1e-5);
      check("bf16_gemv_brow_rowinv", ri_err, 0.0);
      check("bf16_gemv_brow_silu_exact", silu_err, 0.0);
      TCK(hipFree(dwb)); TCK(hipFree(dxb2)); TCK(hipFree(dxf2));
      TCK(hipFree(dy_b)); TCK(hipFree(dy_f)); TCK(hipFree(dy_1)); TCK(hipFree(dy_s));
    }

    // bf16_hc_up_combine (verify BF16 Rhat + P=1 FP32 Rhat)
    {
      const int HD = 256, HGR = 256, HP = 5;
      std::vector<uint16_t> hw_up((size_t)4 * HD * HGR), h_rhb((size_t)HP * 4 * HD);
      std::vector<float> h_t((size_t)HP * HGR), h_rhf((size_t)4 * HD);
      for (size_t i = 0; i < hw_up.size(); i++)
        hw_up[i] = gguf_map::f2bf((float)(((int)(i * 17 + 7) % 31) - 15) * 0.03f);
      for (size_t i = 0; i < h_t.size(); i++)
        h_t[i] = (float)(((int)(i * 13 + 1) % 23) - 11) * 0.05f;
      for (size_t i = 0; i < h_rhb.size(); i++)
        h_rhb[i] = gguf_map::f2bf((float)(((int)(i * 23 + 3) % 37) - 18) * 0.04f);
      for (int i = 0; i < 4 * HD; i++) {
        uint32_t u = (uint32_t)h_rhb[2 * 4 * HD + i] << 16;
        memcpy(&h_rhf[i], &u, 4);
      }
      uint16_t *dwu = nullptr, *drhb = nullptr, *dxbf = nullptr;
      float *dt = nullptr, *drhf = nullptr, *dxf_out = nullptr, *dx1_out = nullptr;
      TCK(hipMalloc(&dwu, hw_up.size() * 2));
      TCK(hipMalloc(&drhb, h_rhb.size() * 2));
      TCK(hipMalloc(&dxbf, (size_t)HP * HD * 2));
      TCK(hipMalloc(&dt, h_t.size() * 4));
      TCK(hipMalloc(&drhf, h_rhf.size() * 4));
      TCK(hipMalloc(&dxf_out, (size_t)HP * HD * 4));
      TCK(hipMalloc(&dx1_out, (size_t)HD * 4));
      TCK(hipMemcpy(dwu, hw_up.data(), hw_up.size() * 2, hipMemcpyHostToDevice));
      TCK(hipMemcpy(drhb, h_rhb.data(), h_rhb.size() * 2, hipMemcpyHostToDevice));
      TCK(hipMemcpy(dt, h_t.data(), h_t.size() * 4, hipMemcpyHostToDevice));
      TCK(hipMemcpy(drhf, h_rhf.data(), h_rhf.size() * 4, hipMemcpyHostToDevice));
      bf16_hc_up_combine_st(HP, dwu, dt, drhb, dxf_out, dxbf, HD, HGR, g_str);
      bf16_hc_up_combine_f32_st(dwu, dt + 2 * HGR, drhf, dx1_out, HD, HGR, g_str);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> hx_out((size_t)HP * HD), hx1_out(HD);
      std::vector<uint16_t> hx_bf((size_t)HP * HD);
      TCK(hipMemcpy(hx_out.data(), dxf_out, hx_out.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hx1_out.data(), dx1_out, hx1_out.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(hx_bf.data(), dxbf, hx_bf.size() * 2, hipMemcpyDeviceToHost));
      double hc_ref_err = 0.0, hc_ri_err = 0.0;
      for (int p = 0; p < HP; p++) {
        for (int j = 0; j < HD; j++) {
          double sum = 0.0;
          for (int b = 0; b < 4; b++) {
            double g = 0.0;
            for (int c = 0; c < HGR; c++) {
              uint32_t wu = (uint32_t)hw_up[(size_t)(b * HD + j) * HGR + c] << 16;
              float wf;
              memcpy(&wf, &wu, 4);
              g += (double)wf * (double)h_t[(size_t)p * HGR + c];
            }
            uint32_t ru = (uint32_t)h_rhb[(size_t)p * 4 * HD + b * HD + j] << 16;
            float rf;
            memcpy(&rf, &ru, 4);
            sum += (1.0 / (1.0 + exp(-g))) * (double)rf;
          }
          double ref = sum * 0.25;
          hc_ref_err = std::max(hc_ref_err, fabs((double)hx_out[(size_t)p * HD + j] - ref) /
                                                std::max(1.0, fabs(ref)));
          if (hx_bf[(size_t)p * HD + j] != gguf_map::f2bf(hx_out[(size_t)p * HD + j]))
            hc_ref_err = 1.0;
        }
      }
      for (int j = 0; j < HD; j++)
        if (hx_out[2 * HD + j] != hx1_out[j]) hc_ri_err = 1.0;
      check("bf16_hc_up_combine_vs_ref", hc_ref_err, 1e-5);
      check("bf16_hc_up_combine_rowinv", hc_ri_err, 0.0);
      TCK(hipFree(dwu)); TCK(hipFree(drhb)); TCK(hipFree(dxbf));
      TCK(hipFree(dt)); TCK(hipFree(drhf)); TCK(hipFree(dxf_out)); TCK(hipFree(dx1_out));
    }

    // Coalesced BF16 MoE GEMV: P=1 vs CPU ref, and P=12 dedup (cnt=1,2,3..4,>4) bit-exact vs P=1
    {
      const int ME = 16, MD = 256, MMID = 64, MK = 8, MSTR = 16, MP = 12;
      std::vector<uint16_t> hgate((size_t)ME * MMID * MD), hup((size_t)ME * MMID * MD),
          hdn((size_t)ME * MD * MMID);
      for (size_t i = 0; i < hgate.size(); i++) {
        hgate[i] = gguf_map::f2bf((float)(((int)(i * 13 + 3) % 31) - 15) * 0.02f);
        hup[i] = gguf_map::f2bf((float)(((int)(i * 17 + 5) % 29) - 14) * 0.02f);
        hdn[i] = gguf_map::f2bf((float)(((int)(i * 19 + 7) % 23) - 11) * 0.02f);
      }
      std::vector<float> hx((size_t)MP * MD), hws((size_t)MP * MSTR, 0.f);
      std::vector<int> hids((size_t)MP * MSTR, -1);
      for (size_t i = 0; i < hx.size(); i++)
        hx[i] = (float)(((int)(i * 11 + 1) % 19) - 9) * 0.05f;
      // Craft routing so experts hit cnt=1, cnt=2, cnt=3..4, and cnt>=6 (tests all fast paths)
      for (int p = 0; p < MP; p++) {
        int e0 = 0;                     // cnt = 12 (>4 -> CH=8 path)
        int e1 = (p < 6) ? 1 : 2;       // cnt = 6 (>4)
        int e2 = 3 + (p / 3);           // cnt = 3 (<=4 path)
        int e3 = 7 + (p / 2);           // cnt = 2 (cnt==2 path)
        int e4 = (p < 3) ? (13 + p) : (4 + (p % 3));  // e=13,14,15 -> cnt=1 (cnt==1 path)
        int row_e[8] = {e0, e1, e2, e3, e4, 0, 1, 2};
        // Ensure 8 distinct expert IDs per token
        int used = 0;
        for (int s = 0; s < MK; s++) {
          int cand = row_e[s];
          while (used & (1 << cand)) cand = (cand + 1) % ME;
          used |= (1 << cand);
          hids[p * MSTR + s] = cand;
          hws[p * MSTR + s] = 0.05f + 0.02f * (float)s;
        }
      }
      uint8_t *dgate = nullptr, *dup = nullptr, *ddn = nullptr;
      float *dx = nullptr, *dws = nullptr, *dhid = nullptr, *dout_uq = nullptr, *dout_p1 = nullptr,
            *dpairs = nullptr;
      int *dids = nullptr, *dmeta = nullptr;
      TCK(hipMalloc(&dgate, hgate.size() * 2));
      TCK(hipMalloc(&dup, hup.size() * 2));
      TCK(hipMalloc(&ddn, hdn.size() * 2));
      TCK(hipMalloc(&dx, hx.size() * 4));
      TCK(hipMalloc(&dids, hids.size() * 4));
      TCK(hipMalloc(&dws, hws.size() * 4));
      TCK(hipMalloc(&dhid, (size_t)MP * MK * MMID * 4));
      TCK(hipMalloc(&dout_uq, (size_t)MP * MD * 4));
      TCK(hipMalloc(&dout_p1, (size_t)MP * MD * 4));
      TCK(hipMalloc(&dmeta, (size_t)moegg::kUqInts * 4));
      TCK(hipMalloc(&dpairs, (size_t)MP * MK * MD * 4));
      TCK(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
      TCK(hipMemcpy(dup, hup.data(), hup.size() * 2, hipMemcpyHostToDevice));
      TCK(hipMemcpy(ddn, hdn.data(), hdn.size() * 2, hipMemcpyHostToDevice));
      TCK(hipMemcpy(dx, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
      TCK(hipMemcpy(dids, hids.data(), hids.size() * 4, hipMemcpyHostToDevice));
      TCK(hipMemcpy(dws, hws.data(), hws.size() * 4, hipMemcpyHostToDevice));
      bool ok_uq = moe_gg_gemv(moegg::kBf16, moegg::kBf16, dgate, dup, ddn, dx, dids, dws, dhid,
                               dout_uq, MP, MD, MMID, MSTR, g_str, dmeta, dpairs, MK);
      bool ok_p1 = true;
      for (int p = 0; p < MP; p++) {
        ok_p1 = ok_p1 && moe_gg_gemv(moegg::kBf16, moegg::kBf16, dgate, dup, ddn, dx + (size_t)p * MD,
                                     dids + (size_t)p * MSTR, dws + (size_t)p * MSTR, dhid,
                                     dout_p1 + (size_t)p * MD, 1, MD, MMID, MSTR, g_str, nullptr,
                                     nullptr, MK);
      }
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> ho_uq((size_t)MP * MD), ho_p1((size_t)MP * MD);
      TCK(hipMemcpy(ho_uq.data(), dout_uq, ho_uq.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(ho_p1.data(), dout_p1, ho_p1.size() * 4, hipMemcpyDeviceToHost));
      double moe_ref_err = ok_p1 ? 0.0 : 1.0, moe_uq_err = (ok_uq && ok_p1) ? 0.0 : 1.0;
      // CPU reference on token 0
      for (int r = 0; r < MD; r++) {
        double yref = 0.0;
        for (int s = 0; s < MK; s++) {
          int e = hids[s];
          double acc_dn = 0.0;
          for (int m = 0; m < MMID; m++) {
            double ag = 0.0, au = 0.0;
            for (int c = 0; c < MD; c++) {
              uint32_t gu = (uint32_t)hgate[((size_t)e * MMID + m) * MD + c] << 16;
              uint32_t uu = (uint32_t)hup[((size_t)e * MMID + m) * MD + c] << 16;
              float gf, uf;
              memcpy(&gf, &gu, 4);
              memcpy(&uf, &uu, 4);
              ag += (double)gf * (double)hx[c];
              au += (double)uf * (double)hx[c];
            }
            double hv = au * ag / (1.0 + exp(-ag));
            uint32_t du = (uint32_t)hdn[((size_t)e * MD + r) * MMID + m] << 16;
            float df;
            memcpy(&df, &du, 4);
            acc_dn += (double)df * hv;
          }
          yref += (double)hws[s] * acc_dn;
        }
        moe_ref_err = std::max(moe_ref_err, fabs((double)ho_p1[r] - yref) /
                                                std::max(1.0, fabs(yref)));
      }
      for (size_t i = 0; i < ho_uq.size(); i++)
        if (ho_uq[i] != ho_p1[i]) moe_uq_err = 1.0;
      check("moe_bf16_gemv_p1_vs_ref", moe_ref_err, 1e-5);
      check("moe_bf16_gemv_uq_bitexact", moe_uq_err, 0.0);

      // Reuse the routing fixture. Compare short Q4_K/Q5_1 verify batches
      // with the first rows from the full 8-member-chunk kernel.
      auto blocks = [](int bytes, int stride) {
        std::vector<uint8_t> w(bytes);
        for (int i = 0; i < bytes; i++) w[i] = (uint8_t)(i * 37 + i / 7);
        for (int i = 0; i < bytes; i += stride) {
          const __half scale = __float2half(0.0003f * (1 + (i / stride) % 5));
          memcpy(w.data() + i, &scale, 2);
          memcpy(w.data() + i + 2, &scale, 2);
        }
        return w;
      };
      auto q4 = blocks(ME * MMID * (MD / 256) * 144, 144);
      auto q5 = blocks(ME * MD * (MMID / 32) * 24, 24);
      TCK(hipMemcpy(dgate, q4.data(), q4.size(), hipMemcpyHostToDevice));
      TCK(hipMemcpy(dup, q4.data(), q4.size(), hipMemcpyHostToDevice));
      TCK(hipMemcpy(ddn, q5.data(), q5.size(), hipMemcpyHostToDevice));
      auto run_verify = [&](int rows, float* out) {
        const bool ok = moe_gg_gemv(moegg::kQ4K, moegg::kQ51, dgate, dup, ddn, dx, dids, dws,
                                    dhid, out, rows, MD, MMID, MSTR, g_str, dmeta, dpairs, MK);
        TCK(hipStreamSynchronize(g_str));
        return ok;
      };
      bool same = run_verify(MP, dout_p1);
      const auto full = dget(dout_p1, MP * MD);
      for (int rows : {2, 5, 8}) {
        same &= run_verify(rows, dout_uq);
        const auto test = dget(dout_uq, rows * MD);
        same &= memcmp(test.data(), full.data(), test.size() * sizeof(float)) == 0;
      }
      check("moe_q4k_q51_verify_exact", same ? 0. : 1., 0.);
      TCK(hipFree(dgate)); TCK(hipFree(dup)); TCK(hipFree(ddn));
      TCK(hipFree(dx)); TCK(hipFree(dids)); TCK(hipFree(dws));
      TCK(hipFree(dhid)); TCK(hipFree(dout_uq)); TCK(hipFree(dout_p1));
      TCK(hipFree(dmeta)); TCK(hipFree(dpairs));
    }

    TCK(hipFree(dw));
    TCK(hipFree(dtok));
    TCK(hipFree(dout_f));
    TCK(hipFree(dout_hc4));
    TCK(hipFree(dwm));
    TCK(hipFree(dxb));
    TCK(hipFree(dxf));
    TCK(hipFree(dy_bf));
    TCK(hipFree(dy_f32));
    TCK(hipFree(dy_p1));
  }

  // ---- 15. Native q8g64 P=1 HC fusion for d=2048, gr=256 (35B HGN) --------
  {
    constexpr int D = 2048, RB = 8192, GR = 256;
    constexpr float EPS = 1e-6f;
    std::vector<float> wdn_ref, wup_ref, winj_ref;
    std::vector<uint8_t> hdn = make_q8g64(GR, RB, wdn_ref);
    std::vector<uint8_t> hup = make_q8g64(RB, GR, wup_ref);
    std::vector<uint8_t> hinj = make_q8g64(4, RB, winj_ref);
    std::vector<float> hrhat(RB), hR0(RB), hy(D), hnw(RB), hse_ey(D), hse_sg(1);
    for (auto& v : hrhat) v = 0.05f * frand();
    for (auto& v : hR0) v = 0.5f * frand();
    for (auto& v : hy) v = 0.5f * frand();
    for (auto& v : hnw) v = 0.25f * frand();
    for (auto& v : hse_ey) v = 0.5f * frand();
    hse_sg[0] = 0.35f;

    uint8_t *ddn = dup(hdn), *dup_w = dup(hup), *dinj = dup(hinj);
    float *drhat = dup(hrhat), *dR = dup(hR0), *dy = dup(hy), *dnw = dup(hnw);
    float *dse_ey = dup(hse_ey), *dse_sg = dup(hse_sg);
    float *dpart = dalloc(16 * 320), *dt = dalloc(GR), *dxo = dalloc(D);
    float *drh_new = dalloc(RB), *dw4 = dalloc(4);
    int* dcnt = nullptr;
    TCK(hipMalloc(&dcnt, 64 * 4));
    TCK(hipMemset(dcnt, 0, 64 * 4));

    // (a) down + silu + up + combine (run twice to verify cnt auto-reset & determinism)
    launch_k_hcf_down_c8k_q8g64(ddn, drhat, dpart, dt, dcnt, g_str);
    launch_k_hcf_upc_128_q8g64(dup_w, dt, drhat, dxo, g_str);
    TCK(hipStreamSynchronize(g_str));
    std::vector<float> ht1 = dget(dt, GR), hxo1 = dget(dxo, D);

    launch_k_hcf_down_c8k_q8g64(ddn, drhat, dpart, dt, dcnt, g_str);
    launch_k_hcf_upc_128_q8g64(dup_w, dt, drhat, dxo, g_str);
    TCK(hipStreamSynchronize(g_str));
    std::vector<float> ht2 = dget(dt, GR), hxo2 = dget(dxo, D);

    std::vector<double> tref(GR), xoref(D, 0.0);
    for (int r = 0; r < GR; r++) {
      double acc = 0.0;
      for (int c = 0; c < RB; c++) acc += (double)wdn_ref[(size_t)r * RB + c] * hrhat[c];
      double z = acc * 0.25;
      tref[r] = z / (1.0 + exp(-z));
    }
    for (int b = 0; b < 4; b++) {
      for (int j = 0; j < D; j++) {
        int r = b * D + j;
        double acc = 0.0;
        for (int c = 0; c < GR; c++) acc += (double)wup_ref[(size_t)r * GR + c] * tref[c];
        double g = 1.0 / (1.0 + exp(-acc));
        xoref[j] += g * hrhat[r];
      }
    }
    for (int j = 0; j < D; j++) xoref[j] *= 0.25;

    check_close("hcf_q8g64_d2048_down", ht1, tref);
    check_close("hcf_q8g64_d2048_upc", hxo1, xoref);
    double replay_err = 0.0;
    for (int i = 0; i < GR; i++)
      if (ht1[i] != ht2[i]) replay_err = 1.0;
    for (int i = 0; i < D; i++)
      if (hxo1[i] != hxo2[i]) replay_err = 1.0;
    check("hcf_q8g64_d2048_replay", replay_err, 0.0);

    // (b) wn (norm=true, plain y)
    launch_k_hcf_wn_q8g64_d2048(true, dinj, drhat, dR, dy, dnw, drh_new, dw4, EPS, g_str);
    TCK(hipStreamSynchronize(g_str));
    std::vector<float> hw4 = dget(dw4, 4), hR_out = dget(dR, RB), hrh_out = dget(drh_new, RB);

    std::vector<double> w4ref(4), Rref(RB), rh_ref(RB);
    for (int b = 0; b < 4; b++) {
      double acc = 0.0;
      for (int c = 0; c < RB; c++) acc += (double)winj_ref[(size_t)b * RB + c] * hrhat[c];
      w4ref[b] = acc;
      double s2 = 2.0 / (1.0 + exp(-acc * 0.25));
      double ss = 0.0;
      for (int i = 0; i < D; i++) {
        double v = (double)hR0[b * D + i] + s2 * hy[i];
        Rref[b * D + i] = v;
        ss += v * v;
      }
      double inv = 1.0 / sqrt(ss / D + EPS);
      for (int i = 0; i < D; i++) rh_ref[b * D + i] = Rref[b * D + i] * inv * (1.0 + hnw[b * D + i]);
    }
    check_close("hcf_q8g64_d2048_wn_w4", hw4, w4ref);
    check_close("hcf_q8g64_d2048_wn_R", hR_out, Rref);
    check_close("hcf_q8g64_d2048_wn_norm", hrh_out, rh_ref);

    // (c) wn_moe (norm=true, folded se_ey/se_sg) + norm=false
    TCK(hipMemcpy(dR, hR0.data(), (size_t)RB * 4, hipMemcpyHostToDevice));
    launch_k_hcf_wn_q8g64_d2048(true, dinj, drhat, dR, dy, dnw, drh_new, dw4, EPS, g_str, dse_ey,
                                dse_sg);
    TCK(hipStreamSynchronize(g_str));
    std::vector<float> hR_moe = dget(dR, RB), hrh_moe = dget(drh_new, RB);

    std::vector<double> Rmoe_ref(RB), rhmoe_ref(RB);
    double sg = 1.0 / (1.0 + exp(-(double)hse_sg[0]));
    for (int b = 0; b < 4; b++) {
      double s2 = 2.0 / (1.0 + exp(-w4ref[b] * 0.25));
      double ss = 0.0;
      for (int i = 0; i < D; i++) {
        double yi = (double)hy[i] + sg * hse_ey[i];
        double v = (double)hR0[b * D + i] + s2 * yi;
        Rmoe_ref[b * D + i] = v;
        ss += v * v;
      }
      double inv = 1.0 / sqrt(ss / D + EPS);
      for (int i = 0; i < D; i++)
        rhmoe_ref[b * D + i] = Rmoe_ref[b * D + i] * inv * (1.0 + hnw[b * D + i]);
    }
    check_close("hcf_q8g64_d2048_wn_moe_R", hR_moe, Rmoe_ref);
    check_close("hcf_q8g64_d2048_wn_moe_norm", hrh_moe, rhmoe_ref);

    TCK(hipMemcpy(dR, hR0.data(), (size_t)RB * 4, hipMemcpyHostToDevice));
    launch_k_hcf_wn_q8g64_d2048(false, dinj, drhat, dR, dy, nullptr, nullptr, dw4, EPS, g_str,
                                dse_ey, dse_sg);
    TCK(hipStreamSynchronize(g_str));
    std::vector<float> hR_nn = dget(dR, RB);
    double nn_err = 0.0;
    for (int i = 0; i < RB; i++)
      if (hR_nn[i] != hR_moe[i]) nn_err = 1.0;
    check("hcf_q8g64_d2048_wn_nonorm", nn_err, 0.0);

    TCK(hipFree(ddn)); TCK(hipFree(dup_w)); TCK(hipFree(dinj));
    TCK(hipFree(drhat)); TCK(hipFree(dR)); TCK(hipFree(dy)); TCK(hipFree(dnw));
    TCK(hipFree(dse_ey)); TCK(hipFree(dse_sg));
    TCK(hipFree(dpart)); TCK(hipFree(dt)); TCK(hipFree(dxo));
    TCK(hipFree(drh_new)); TCK(hipFree(dw4)); TCK(hipFree(dcnt));

    // (d) Native q8g64 P=1 HC wn_moe (d=2560, folded se_ey/se_sg, norm=true/false)
    {
      constexpr int D2560 = 2560, RB2560 = 10240;
      std::vector<float> winj2560_ref;
      std::vector<uint8_t> hinj2560 = make_q8g64(4, RB2560, winj2560_ref);
      std::vector<float> hrhat2(RB2560), hR2(RB2560), hy2(D2560), hnw2(RB2560), hse_ey2(D2560),
          hse_sg2(1);
      for (auto& v : hrhat2) v = 0.05f * frand();
      for (auto& v : hR2) v = 0.5f * frand();
      for (auto& v : hy2) v = 0.5f * frand();
      for (auto& v : hnw2) v = 0.25f * frand();
      for (auto& v : hse_ey2) v = 0.5f * frand();
      hse_sg2[0] = -0.25f;

      uint8_t* dinj2 = dup(hinj2560);
      float *drhat2 = dup(hrhat2), *dR2 = dup(hR2), *dy2 = dup(hy2), *dnw2 = dup(hnw2);
      float *dse_ey2 = dup(hse_ey2), *dse_sg2 = dup(hse_sg2);
      float *drh_new2 = dalloc(RB2560), *dw4_2 = dalloc(4);

      launch_k_hcf_wn_q8g64(true, dinj2, drhat2, dR2, dy2, dnw2, drh_new2, dw4_2, EPS, g_str,
                            dse_ey2, dse_sg2);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> hR2_out = dget(dR2, RB2560), hrh2_out = dget(drh_new2, RB2560);

      std::vector<double> w4ref2(4), Rref2(RB2560), rhref2(RB2560);
      double sg2 = 1.0 / (1.0 + exp(-(double)hse_sg2[0]));
      for (int b = 0; b < 4; b++) {
        double acc = 0.0;
        for (int c = 0; c < RB2560; c++) acc += (double)winj2560_ref[(size_t)b * RB2560 + c] * hrhat2[c];
        w4ref2[b] = acc;
        double s2 = 2.0 / (1.0 + exp(-acc * 0.25));
        double ss = 0.0;
        for (int i = 0; i < D2560; i++) {
          double yi = (double)hy2[i] + sg2 * hse_ey2[i];
          double v = (double)hR2[b * D2560 + i] + s2 * yi;
          Rref2[b * D2560 + i] = v;
          ss += v * v;
        }
        double inv = 1.0 / sqrt(ss / D2560 + EPS);
        for (int i = 0; i < D2560; i++)
          rhref2[b * D2560 + i] = Rref2[b * D2560 + i] * inv * (1.0 + hnw2[b * D2560 + i]);
      }
      check_close("hcf_q8g64_d2560_wn_moe_R", hR2_out, Rref2);
      check_close("hcf_q8g64_d2560_wn_moe_norm", hrh2_out, rhref2);

      TCK(hipMemcpy(dR2, hR2.data(), (size_t)RB2560 * 4, hipMemcpyHostToDevice));
      launch_k_hcf_wn_q8g64(false, dinj2, drhat2, dR2, dy2, nullptr, nullptr, dw4_2, EPS, g_str,
                            dse_ey2, dse_sg2);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> hR2_nn = dget(dR2, RB2560);
      double nn2_err = 0.0;
      for (int i = 0; i < RB2560; i++)
        if (hR2_nn[i] != hR2_out[i]) nn2_err = 1.0;
      check("hcf_q8g64_d2560_wn_nonorm", nn2_err, 0.0);

      TCK(hipFree(dinj2)); TCK(hipFree(drhat2)); TCK(hipFree(dR2)); TCK(hipFree(dy2));
      TCK(hipFree(dnw2)); TCK(hipFree(dse_ey2)); TCK(hipFree(dse_sg2));
      TCK(hipFree(drh_new2)); TCK(hipFree(dw4_2));
    }
  }

  // ---- 16. 35B HGN P=1 fast paths: gdnf_q4cp_pre, router_q8_gemv_rot_p1,
  //          ht43_moe_gu_mid_sk (KS=2/4), ht4r_moe_dn_pairs + hcf_wn moe_k=8 ----
  {
    // (a) k_gdnf_q4cp_pre vs CPU reference (nqkv=8192, hv=32, cols=2048)
    constexpr int NQKV = 8192, HV = 32, COLS = 2048;
    std::vector<float> hqkv(NQKV), hcw((size_t)NQKV * 4), hst((size_t)3 * NQKV);
    std::vector<float> hx(COLS), hAlog(HV), hdt(HV);
    for (auto& v : hqkv) v = frand();
    for (auto& v : hcw) v = 0.5f * frand();
    for (auto& v : hst) v = frand();
    for (auto& v : hx) v = 0.25f * frand();
    for (auto& v : hAlog) v = 0.2f * frand();
    for (auto& v : hdt) v = 0.3f * frand();
    auto make_q4cp_mat = [](int rows, int cols, std::vector<uint8_t>& codes,
                            std::vector<uint8_t>& scales, std::vector<float>& cb,
                            std::vector<float>& wref) {
      cb.resize(16);
      for (int i = 0; i < 16; i++) cb[i] = -1.0f + 2.0f * (float)i / 15.0f;
      int gpr = cols / 32;
      codes.resize((size_t)rows * (cols / 2));
      scales.resize((size_t)rows * gpr * 2);
      wref.assign((size_t)rows * cols, 0.f);
      for (int r = 0; r < rows; r++) {
        for (int g = 0; g < gpr; g++) {
          __half hs = __float2half(0.05f + 0.02f * frand());
          *((__half*)(scales.data() + ((size_t)r * gpr + g) * 2)) = hs;
          float sc = __half2float(hs);
          for (int j = 0; j < 16; j++) {
            uint8_t lo = (uint8_t)(rng() & 15), hi = (uint8_t)(rng() & 15);
            codes[(size_t)r * (cols / 2) + g * 16 + j] = (uint8_t)(lo | (hi << 4));
            wref[(size_t)r * cols + g * 32 + 2 * j] = cb[lo] * sc;
            wref[(size_t)r * cols + g * 32 + 2 * j + 1] = cb[hi] * sc;
          }
        }
      }
    };
    std::vector<uint8_t> ac, as_, bc, bs;
    std::vector<float> acb, bcb, aref, bref;
    make_q4cp_mat(HV, COLS, ac, as_, acb, aref);
    make_q4cp_mat(HV, COLS, bc, bs, bcb, bref);
    float *dqkv = dup(hqkv), *dcw = dup(hcw), *dst = dup(hst), *dx = dup(hx);
    float *dacb = dup(acb), *dbcb = dup(bcb), *dAlog = dup(hAlog), *ddt = dup(hdt);
    float *dga = dalloc(HV), *dgb = dalloc(HV);
    uint8_t *dac = dup(ac), *das = dup(as_), *dbc = dup(bc), *dbs = dup(bs);
    float qscale = 1.f / sqrtf(128.f);
    launch_k_gdnf_q4cp_pre(NQKV, HV, dqkv, dcw, dst, qscale, dac, das, dacb, (uint64_t)(COLS / 32) * 2,
                           dbc, dbs, dbcb, (uint64_t)(COLS / 32) * 2, dx, COLS, dga, dgb, dAlog,
                           ddt, g_str);
    TCK(hipStreamSynchronize(g_str));
    std::vector<float> oqkv = dget(dqkv, NQKV), oga = dget(dga, HV), ogb = dget(dgb, HV);
    std::vector<double> ref_qkv(NQKV), ref_ga(HV), ref_gb(HV);
    for (int ch = 0; ch < NQKV; ch++) {
      double s0 = hst[ch], s1 = hst[NQKV + ch], s2 = hst[2 * NQKV + ch], c = hqkv[ch];
      double a = s0 * hcw[ch * 4] + s1 * hcw[ch * 4 + 1] + s2 * hcw[ch * 4 + 2] + c * hcw[ch * 4 + 3];
      ref_qkv[ch] = a / (1.0 + exp(-a));
    }
    for (int h = 0; h < 16; h++) {
      double sq = 0.0, sk = 0.0;
      for (int i = 0; i < 128; i++) {
        sq += ref_qkv[h * 128 + i] * ref_qkv[h * 128 + i];
        sk += ref_qkv[2048 + h * 128 + i] * ref_qkv[2048 + h * 128 + i];
      }
      double iq = 1.0 / sqrt(sq + 1e-6), ik = 1.0 / sqrt(sk + 1e-6);
      for (int i = 0; i < 128; i++) {
        ref_qkv[h * 128 + i] *= iq * qscale;
        ref_qkv[2048 + h * 128 + i] *= ik;
      }
    }
    for (int h = 0; h < HV; h++) {
      double da = 0.0, db = 0.0;
      for (int c = 0; c < COLS; c++) {
        da += (double)aref[(size_t)h * COLS + c] * hx[c];
        db += (double)bref[(size_t)h * COLS + c] * hx[c];
      }
      double sp = da + hdt[h];
      sp = sp > 20.0 ? sp : log1p(exp(sp));
      ref_ga[h] = -exp((double)hAlog[h]) * sp;
      ref_gb[h] = 1.0 / (1.0 + exp(-db));
    }
    check_close("gdnf_q4cp_pre_qkv", oqkv, ref_qkv);
    check_close("gdnf_q4cp_pre_ga", oga, ref_ga);
    check_close("gdnf_q4cp_pre_gb", ogb, ref_gb);
    TCK(hipFree(dqkv)); TCK(hipFree(dcw)); TCK(hipFree(dst)); TCK(hipFree(dx));
    TCK(hipFree(dacb)); TCK(hipFree(dbcb)); TCK(hipFree(dAlog)); TCK(hipFree(ddt));
    TCK(hipFree(dga)); TCK(hipFree(dgb));
    TCK(hipFree(dac)); TCK(hipFree(das)); TCK(hipFree(dbc)); TCK(hipFree(dbs));
  }

  // ---- 17. 35B HGN MTP verify & drafter kernels: vhc_q8g64_d2048_2k,
  //          gdnf_q4cp_verify_pre_b, vectorized q8g64_gemv / q8g64_gemv_mr ----
  {
    // (a) k_vhc_q8g64_d2048_2k (do_scat=false and do_scat=true, P=2, 5, 8)
    constexpr int D = 2048, GR = 256, RB = 4 * D;
    constexpr float EPS = 1e-6f;
    std::vector<float> wdn_ref, wup_ref;
    std::vector<uint8_t> hdn = make_q8g64(GR, RB, wdn_ref);
    std::vector<uint8_t> hup = make_q8g64(RB, GR, wup_ref);
    uint8_t* ddn = dup(hdn);
    uint8_t* dup_w = dup(hup);
    int* dcnt = nullptr;
    TCK(hipMalloc(&dcnt, 16 * sizeof(int)));
    TCK(hipMemset(dcnt, 0, 16 * sizeof(int)));
    for (int P : {2, 5, 8, 12, 14, 24}) {
      // do_scat = false: rhat -> tout, xo, xo16
      std::vector<uint16_t> hrhat((size_t)P * RB);
      for (auto& v : hrhat) v = bf16_bits(0.5f * frand());
      uint16_t* drhat = dup(hrhat);
      float* dpart = dalloc((size_t)4 * P * GR);
      float* dt = dalloc((size_t)P * GR);
      float* dxo = dalloc((size_t)P * D);
      uint16_t* dxo16 = nullptr;
      TCK(hipMalloc(&dxo16, (size_t)P * D * sizeof(uint16_t)));

      launch_k_vhc_q8g64_d2048_2k(false, P, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, nullptr, EPS, ddn, dup_w,
                                  drhat, dpart, dt, dcnt, dxo, dxo16, g_str);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> ht = dget(dt, (size_t)P * GR);
      std::vector<float> hxo = dget(dxo, (size_t)P * D);
      std::vector<uint16_t> hxo16((size_t)P * D);
      TCK(hipMemcpy(hxo16.data(), dxo16, hxo16.size() * 2, hipMemcpyDeviceToHost));

      // Replay bit-exact check
      launch_k_vhc_q8g64_d2048_2k(false, P, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, nullptr, EPS, ddn, dup_w,
                                  drhat, dpart, dt, dcnt, dxo, dxo16, g_str);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> hxo2 = dget(dxo, (size_t)P * D);
      double rep_err = 0.0;
      for (size_t i = 0; i < hxo.size(); i++)
        if (hxo[i] != hxo2[i]) rep_err = 1.0;

      std::vector<double> tref((size_t)P * GR, 0.0), xoref((size_t)P * D, 0.0);
      for (int p = 0; p < P; p++) {
        for (int r = 0; r < GR; r++) {
          double s = 0.0;
          for (int c = 0; c < RB; c++)
            s += (double)wdn_ref[(size_t)r * RB + c] * (double)bf16_value(hrhat[(size_t)p * RB + c]);
          double xx = s * 0.25;
          tref[(size_t)p * GR + r] = xx / (1.0 + exp(-xx));
        }
        for (int j = 0; j < D; j++) {
          double acc = 0.0;
          for (int b = 0; b < 4; b++) {
            double g = 0.0;
            for (int r = 0; r < GR; r++)
              g += (double)wup_ref[(size_t)(b * D + j) * GR + r] * tref[(size_t)p * GR + r];
            double sig = 1.0 / (1.0 + exp(-g));
            acc += (double)bf16_value(hrhat[(size_t)p * RB + b * D + j]) * sig;
          }
          xoref[(size_t)p * D + j] = acc * 0.25;
        }
      }
      auto maxrel_d = [](const std::vector<float>& a, const std::vector<double>& e) {
        double num = 0.0, den = 1e-6;
        for (size_t i = 0; i < e.size(); i++) den = std::max(den, fabs(e[i]));
        for (size_t i = 0; i < e.size(); i++) num = std::max(num, fabs((double)a[i] - e[i]));
        return num / den;
      };
      char nm[64];
      snprintf(nm, sizeof nm, "vhc_q8g64_d2048_noscat_t_p%d", P);
      check(nm, maxrel_d(ht, tref), 5e-3);
      snprintf(nm, sizeof nm, "vhc_q8g64_d2048_noscat_x_p%d", P);
      check(nm, maxrel_d(hxo, xoref), 5e-3);
      snprintf(nm, sizeof nm, "vhc_q8g64_d2048_noscat_rep_p%d", P);
      check(nm, rep_err, 0.0);

      // do_scat = true: scatter + rmsnorm + pout + down + up-combine
      std::vector<uint16_t> hR((size_t)P * RB), hwinj((size_t)4 * RB);
      std::vector<float> hpfull((size_t)P * 4), hy((size_t)P * D), hnw(RB);
      for (auto& v : hR) v = bf16_bits(0.5f * frand());
      for (auto& v : hwinj) v = bf16_bits(0.1f * frand());
      for (auto& v : hpfull) v = frand();
      for (auto& v : hy) v = 0.25f * frand();
      for (auto& v : hnw) v = 0.25f * frand();
      uint16_t* dR = dup(hR);
      uint16_t* dwinj = dup(hwinj);
      float* dpfull = dup(hpfull);
      float* dy = dup(hy);
      float* dnw = dup(hnw);
      float* dpout = dalloc((size_t)P * 16);

      launch_k_vhc_q8g64_d2048_2k(true, P, dpfull, nullptr, dR, dy, dnw, dwinj,
                                  dpout, EPS, ddn, dup_w, drhat, dpart, dt, dcnt,
                                  dxo, dxo16, g_str);
      TCK(hipStreamSynchronize(g_str));
      std::vector<uint16_t> oR((size_t)P * RB), orhat((size_t)P * RB);
      TCK(hipMemcpy(oR.data(), dR, oR.size() * 2, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(orhat.data(), drhat, orhat.size() * 2, hipMemcpyDeviceToHost));
      std::vector<float> opout = dget(dpout, (size_t)P * 16);
      std::vector<float> oxo = dget(dxo, (size_t)P * D);

      std::vector<double> rref((size_t)P * RB), rhref((size_t)P * RB);
      std::vector<double> pout_ref((size_t)P * 16, 0.0);
      std::vector<float> oR_f((size_t)P * RB), orh_f((size_t)P * RB);
      for (int p = 0; p < P; p++) {
        for (int b = 0; b < 4; b++) {
          double inj = 2.0 / (1.0 + exp(-(double)hpfull[p * 4 + b] * 0.25));
          double ss = 0.0;
          std::vector<double> vals(D);
          for (int c = 0; c < D; c++) {
            size_t idx = (size_t)p * RB + b * D + c;
            uint16_t r16 = bf16_bits((float)((double)bf16_value(hR[idx]) + inj * (double)hy[(size_t)p * D + c]));
            double rf = bf16_value(r16);
            vals[c] = rf;
            rref[idx] = rf;
            oR_f[idx] = bf16_value(oR[idx]);
            ss += rf * rf;
          }
          double inv = 1.0 / sqrt(ss / D + EPS);
          for (int c = 0; c < D; c++) {
            size_t idx = (size_t)p * RB + b * D + c;
            uint16_t rh16 = bf16_bits((float)(vals[c] * inv * (1.0 + hnw[b * D + c])));
            double rhf = bf16_value(rh16);
            rhref[idx] = rhf;
            orh_f[idx] = bf16_value(orhat[idx]);
            for (int k = 0; k < 4; k++)
              pout_ref[((size_t)p * 4 + b) * 4 + k] +=
                  rhf * (double)bf16_value(hwinj[(size_t)k * RB + b * D + c]);
          }
        }
        for (int r = 0; r < GR; r++) {
          double s = 0.0;
          for (int c = 0; c < RB; c++) s += (double)wdn_ref[(size_t)r * RB + c] * rhref[(size_t)p * RB + c];
          double xx = s * 0.25;
          tref[(size_t)p * GR + r] = xx / (1.0 + exp(-xx));
        }
        for (int j = 0; j < D; j++) {
          double acc = 0.0;
          for (int b = 0; b < 4; b++) {
            double g = 0.0;
            for (int r = 0; r < GR; r++)
              g += (double)wup_ref[(size_t)(b * D + j) * GR + r] * tref[(size_t)p * GR + r];
            double sig = 1.0 / (1.0 + exp(-g));
            acc += rhref[(size_t)p * RB + b * D + j] * sig;
          }
          xoref[(size_t)p * D + j] = acc * 0.25;
        }
      }
      snprintf(nm, sizeof nm, "vhc_q8g64_d2048_scat_R_p%d", P);
      check(nm, maxrel_d(oR_f, rref), 1e-2);
      snprintf(nm, sizeof nm, "vhc_q8g64_d2048_scat_rh_p%d", P);
      check(nm, maxrel_d(orh_f, rhref), 1e-2);
      snprintf(nm, sizeof nm, "vhc_q8g64_d2048_scat_pout_p%d", P);
      check(nm, maxrel_d(opout, pout_ref), 5e-3);
      snprintf(nm, sizeof nm, "vhc_q8g64_d2048_scat_x_p%d", P);
      check(nm, maxrel_d(oxo, xoref), 5e-3);

      TCK(hipFree(dR)); TCK(hipFree(dwinj)); TCK(hipFree(dpfull));
      TCK(hipFree(dy)); TCK(hipFree(dnw)); TCK(hipFree(dpout));
      TCK(hipFree(drhat)); TCK(hipFree(dpart)); TCK(hipFree(dt));
      TCK(hipFree(dxo)); TCK(hipFree(dxo16));
    }
    TCK(hipFree(ddn)); TCK(hipFree(dup_w)); TCK(hipFree(dcnt));

    // (b) k_gdnf_q4cp_verify_pre_b (nqkv=8192, hv=32, cols=2048, P=2, 5, 8)
    {
      constexpr int NQKV = 8192, HV = 32, COLS = 2048;
      auto make_q4cp_mat = [](int rows, int cols, std::vector<uint8_t>& codes,
                              std::vector<uint8_t>& scales, std::vector<float>& cb,
                              std::vector<float>& wref) {
        cb.resize(16);
        for (int i = 0; i < 16; i++) cb[i] = -1.0f + 2.0f * (float)i / 15.0f;
        int gpr = cols / 32;
        codes.resize((size_t)rows * (cols / 2));
        scales.resize((size_t)rows * gpr * 2);
        wref.assign((size_t)rows * cols, 0.f);
        for (int r = 0; r < rows; r++) {
          for (int g = 0; g < gpr; g++) {
            __half hs = __float2half(0.05f + 0.02f * frand());
            *((__half*)(scales.data() + ((size_t)r * gpr + g) * 2)) = hs;
            float sc = __half2float(hs);
            for (int j = 0; j < 16; j++) {
              uint8_t lo = (uint8_t)(rng() & 15), hi = (uint8_t)(rng() & 15);
              codes[(size_t)r * (cols / 2) + g * 16 + j] = (uint8_t)(lo | (hi << 4));
              wref[(size_t)r * cols + g * 32 + 2 * j] = cb[lo] * sc;
              wref[(size_t)r * cols + g * 32 + 2 * j + 1] = cb[hi] * sc;
            }
          }
        }
      };
      std::vector<uint8_t> ac, as_, bc, bs;
      std::vector<float> acb, bcb, aref, bref;
      make_q4cp_mat(HV, COLS, ac, as_, acb, aref);
      make_q4cp_mat(HV, COLS, bc, bs, bcb, bref);
      uint8_t *dac = dup(ac), *das = dup(as_), *dbc = dup(bc), *dbs = dup(bs);
      float *dacb = dup(acb), *dbcb = dup(bcb);
      std::vector<float> hcw((size_t)NQKV * 4), hAlog(HV), hdt(HV);
      for (auto& v : hcw) v = 0.3f * frand();
      for (auto& v : hAlog) v = -1.f + 0.5f * frand();
      for (auto& v : hdt) v = 0.2f * frand();
      float *dcw = dup(hcw), *dAlog = dup(hAlog), *ddt = dup(hdt);
      const float qscale = 1.f / sqrtf(128.f);
      const size_t row_f = (size_t)NQKV - 2048 + 2 * HV;
      for (int P : {2, 5, 8}) {
        std::vector<float> hqkvb((size_t)P * NQKV), hxb((size_t)P * COLS), hst((size_t)3 * NQKV);
        for (auto& v : hqkvb) v = 0.25f * frand();
        for (auto& v : hxb) v = 0.2f * frand();
        for (auto& v : hst) v = 0.25f * frand();
        float *dqkvb = dup(hqkvb), *dxb = dup(hxb), *dst = dup(hst);
        float *dconvb = dalloc((size_t)P * NQKV), *dcsnap = dalloc((size_t)P * 3 * NQKV);
        float *dgrow = dalloc((size_t)P * row_f);
        float *dga = dalloc((size_t)P * HV), *dgb = dalloc((size_t)P * HV);
        launch_k_gdnf_q4cp_verify_pre_b(
            P, NQKV, HV, dqkvb, dcw, dst, dconvb, dcsnap, (size_t)3 * NQKV,
            dgrow, row_f, qscale, dac, das, dacb, (uint64_t)(COLS / 32) * 2,
            dbc, dbs, dbcb, (uint64_t)(COLS / 32) * 2, dxb, COLS, dga, dgb,
            dAlog, ddt, g_str);
        TCK(hipStreamSynchronize(g_str));
        std::vector<float> oconvb = dget(dconvb, (size_t)P * NQKV);
        std::vector<float> oga = dget(dga, (size_t)P * HV);
        std::vector<float> ogb = dget(dgb, (size_t)P * HV);
        std::vector<float> ocsnap = dget(dcsnap, (size_t)P * 3 * NQKV);

        // CPU reference
        std::vector<double> ref_cb((size_t)P * NQKV), ref_ga((size_t)P * HV), ref_gb((size_t)P * HV);
        std::vector<double> ref_cs((size_t)P * 3 * NQKV);
        std::vector<double> cur_st(hst.begin(), hst.end());
        for (int p = 0; p < P; p++) {
          for (int ch = 0; ch < NQKV; ch++) {
            double s0 = cur_st[ch], s1 = cur_st[NQKV + ch], s2 = cur_st[2 * NQKV + ch];
            double c = hqkvb[(size_t)p * NQKV + ch];
            double a = s0 * hcw[ch * 4] + s1 * hcw[ch * 4 + 1] + s2 * hcw[ch * 4 + 2] + c * hcw[ch * 4 + 3];
            ref_cb[(size_t)p * NQKV + ch] = a / (1.0 + exp(-a));
            cur_st[ch] = s1;
            cur_st[NQKV + ch] = s2;
            cur_st[2 * NQKV + ch] = c;
            ref_cs[(size_t)p * 3 * NQKV + ch] = s1;
            ref_cs[(size_t)p * 3 * NQKV + NQKV + ch] = s2;
            ref_cs[(size_t)p * 3 * NQKV + 2 * NQKV + ch] = c;
          }
          for (int h = 0; h < 16; h++) {
            double sq = 0.0, sk = 0.0;
            for (int i = 0; i < 128; i++) {
              sq += ref_cb[(size_t)p * NQKV + h * 128 + i] * ref_cb[(size_t)p * NQKV + h * 128 + i];
              sk += ref_cb[(size_t)p * NQKV + 2048 + h * 128 + i] * ref_cb[(size_t)p * NQKV + 2048 + h * 128 + i];
            }
            double iq = 1.0 / sqrt(sq + 1e-6), ik = 1.0 / sqrt(sk + 1e-6);
            for (int i = 0; i < 128; i++) {
              ref_cb[(size_t)p * NQKV + h * 128 + i] *= iq * qscale;
              ref_cb[(size_t)p * NQKV + 2048 + h * 128 + i] *= ik;
            }
          }
          for (int h = 0; h < HV; h++) {
            double da = 0.0, db = 0.0;
            for (int c = 0; c < COLS; c++) {
              da += (double)aref[(size_t)h * COLS + c] * hxb[(size_t)p * COLS + c];
              db += (double)bref[(size_t)h * COLS + c] * hxb[(size_t)p * COLS + c];
            }
            double sp = da + hdt[h];
            sp = sp > 20.0 ? sp : log1p(exp(sp));
            ref_ga[(size_t)p * HV + h] = -exp((double)hAlog[h]) * sp;
            ref_gb[(size_t)p * HV + h] = 1.0 / (1.0 + exp(-db));
          }
        }
        char nm[64];
        snprintf(nm, sizeof nm, "gdnf_q4cp_vpre_qkv_p%d", P);
        check_close(nm, oconvb, ref_cb);
        snprintf(nm, sizeof nm, "gdnf_q4cp_vpre_ga_p%d", P);
        check_close(nm, oga, ref_ga);
        snprintf(nm, sizeof nm, "gdnf_q4cp_vpre_gb_p%d", P);
        check_close(nm, ogb, ref_gb);
        snprintf(nm, sizeof nm, "gdnf_q4cp_vpre_csnap_p%d", P);
        check_close(nm, ocsnap, ref_cs);

        // Verify gdn_verify vs gdn_commit replay using grow produced by verify_pre_b
        std::vector<float> hS((size_t)HV * 128 * 128);
        for (auto& v : hS) v = 0.1f * frand();
        float *dS_ref = dup(hS), *dS_com = dup(hS), *dout = dalloc((size_t)P * HV * 128);
        launch_k_gdn_verify(HV, 1, 1, 512, 0, dconvb, dga, dgb, dS_ref, dout, P, NQKV, g_str);
        launch_k_gdn_commit(HV, 1, 1, 512, 0, dgrow, row_f, dS_com, P, g_str);
        TCK(hipStreamSynchronize(g_str));
        std::vector<float> sref = dget(dS_ref, hS.size()), scom = dget(dS_com, hS.size());
        double sdiff = 0.0;
        for (size_t i = 0; i < sref.size(); i++) sdiff = std::max(sdiff, fabs((double)sref[i] - (double)scom[i]));
        snprintf(nm, sizeof nm, "gdnf_q4cp_vpre_commit_p%d", P);
        check(nm, sdiff, 0.0);

        TCK(hipFree(dS_ref)); TCK(hipFree(dS_com)); TCK(hipFree(dout));
        TCK(hipFree(dqkvb)); TCK(hipFree(dxb)); TCK(hipFree(dst));
        TCK(hipFree(dconvb)); TCK(hipFree(dcsnap)); TCK(hipFree(dgrow));
        TCK(hipFree(dga)); TCK(hipFree(dgb));
      }
      TCK(hipFree(dac)); TCK(hipFree(das)); TCK(hipFree(dbc)); TCK(hipFree(dbs));
      TCK(hipFree(dacb)); TCK(hipFree(dbcb)); TCK(hipFree(dcw));
      TCK(hipFree(dAlog)); TCK(hipFree(ddt));
    }

    // (c) Vectorized k_q8g64_gemv & k_q8g64_gemv_mr (16B-aligned 2048 & 4B-aligned 320, odd rows)
    for (int sc = 0; sc < 2; sc++) {
      const int R = sc == 0 ? 129 : 65;
      const int C = sc == 0 ? 2048 : 320;  // C=320 -> stride=340 (4B aligned, not 16B!)
      std::vector<float> wref;
      std::vector<uint8_t> hw = make_q8g64(R, C, wref);
      std::vector<float> hx((size_t)5 * C);
      for (auto& v : hx) v = 0.5f * frand();
      std::vector<uint16_t> hxb(hx.size());
      for (size_t i = 0; i < hx.size(); i++) hxb[i] = bf16_bits(hx[i]);
      uint8_t* dw = dup(hw);
      float *dx = dup(hx), *dy = dalloc((size_t)5 * R);
      uint16_t* dxb = dup(hxb);

      // P=1 k_q8g64_gemv
      launch_k_q8g64_gemv((unsigned)((R + 7) / 8), 1, 1, 256, 0, dw, dx, dy, R, C, g_str);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> oy1 = dget(dy, R);
      std::vector<double> ref1(R, 0.0);
      for (int r = 0; r < R; r++)
        for (int c = 0; c < C; c++) ref1[r] += (double)wref[(size_t)r * C + c] * hx[c];
      char nm[64];
      snprintf(nm, sizeof nm, "q8g64_gemv_%dx%d", R, C);
      check_close(nm, oy1, ref1);

      // P=5 k_q8g64_gemv_mr (f32 and bf16)
      q8g64_gemv_mr_st(5, false, dw, dx, dy, R, C, C, (R + 15) / 16, 256, g_str);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> oy5f = dget(dy, (size_t)5 * R);
      q8g64_gemv_mr_st(5, true, dw, dxb, dy, R, C, C, (R + 15) / 16, 256, g_str);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> oy5b = dget(dy, (size_t)5 * R);
      std::vector<double> ref5f((size_t)5 * R, 0.0), ref5b((size_t)5 * R, 0.0);
      for (int p = 0; p < 5; p++)
        for (int r = 0; r < R; r++)
          for (int c = 0; c < C; c++) {
            double wv = (double)wref[(size_t)r * C + c];
            ref5f[(size_t)p * R + r] += wv * hx[(size_t)p * C + c];
            ref5b[(size_t)p * R + r] += wv * (double)bf16_value(hxb[(size_t)p * C + c]);
          }
      snprintf(nm, sizeof nm, "q8g64_gemv_mr_f32_%dx%d", R, C);
      check_close(nm, oy5f, ref5f);
      snprintf(nm, sizeof nm, "q8g64_gemv_mr_bf16_%dx%d", R, C);
      check_close(nm, oy5b, ref5b);

      TCK(hipFree(dw)); TCK(hipFree(dx)); TCK(hipFree(dxb)); TCK(hipFree(dy));
    }

    // (d) FP16 fdot2 expert-grouped verify MoE kernels (k_ht43_moe_gu_mid_g2_h & k_ht4r_moe_dn_g2_h)
    // Verify Mode 1..4 (both ns=1 and ns>1 deduped groups) against FP32 g2 reference.
    {
      const int P = 5, K = 4, E = 8, D = 256, MID = 256, ID_STR = 16;
      std::vector<float> hx((size_t)P * D);
      std::vector<__half> hx16((size_t)P * D);
      for (size_t i = 0; i < hx.size(); i++) {
        hx[i] = 0.25f * frand();
        hx16[i] = __float2half(hx[i]);
      }
      std::vector<int> htopids((size_t)P * ID_STR, 0);
      std::vector<float> htopw((size_t)P * ID_STR, 0.0f);
      // Mix of shared (ns>1: experts 0,1,2) and singleton (ns=1: experts 3..7) groups
      const int assign[5][4] = {
          {0, 1, 3, 4}, {0, 2, 5, 1}, {0, 1, 2, 6}, {2, 7, 0, 1}, {1, 2, 0, 3},
      };
      for (int p = 0; p < P; p++) {
        for (int s = 0; s < K; s++) {
          htopids[(size_t)p * ID_STR + s] = assign[p][s];
          htopw[(size_t)p * ID_STR + s] = 0.25f + 0.05f * (float)s;
        }
      }
      std::vector<float> hgu_svh((size_t)E * 2 * MID), hdn_suh((size_t)E * MID),
          hdn_svh((size_t)E * D);
      for (auto& v : hgu_svh) v = 0.5f + 0.3f * frand();
      for (auto& v : hdn_suh) v = 0.5f + 0.3f * frand();
      for (auto& v : hdn_svh) v = 0.5f + 0.3f * frand();

      float* dx = dup(hx);
      __half* dx16 = dup(hx16);
      int* dtopids = dup(htopids);
      float* dtopw = dup(htopw);
      float* dgu_svh = dup(hgu_svh);
      float* ddn_suh = dup(hdn_suh);
      float* ddn_svh = dup(hdn_svh);
      int *dgexp = nullptr, *dgn = nullptr, *dgsl = nullptr, *dngrp = nullptr;
      TCK(hipMalloc(&dgexp, (size_t)P * K * sizeof(int)));
      TCK(hipMalloc(&dgn, (size_t)P * K * sizeof(int)));
      TCK(hipMalloc(&dgsl, (size_t)P * K * 48 * sizeof(int)));
      TCK(hipMalloc(&dngrp, sizeof(int)));
      launch_k_moe_group(1, 1, 1, 128, 0, dtopids, P, K, ID_STR, dgexp, dgn, dgsl, dngrp, g_str);

      float* dhid_f = dalloc((size_t)P * K * MID);
      __half* dhid_h = nullptr;
      TCK(hipMalloc(&dhid_h, (size_t)P * K * MID * sizeof(__half)));
      float* dpairs_f = dalloc((size_t)P * K * D);
      float* dpairs_h = dalloc((size_t)P * K * D);
      float* dacc_f = dalloc((size_t)P * D);
      float* dacc_h = dalloc((size_t)P * D);

      // Bucketed routing tables for BN=16 vs BN=64 WMMA regression
      std::vector<int> htokidx((size_t)P * K), hpairids((size_t)P * K);
      std::vector<float> hpweight((size_t)P * K);
      std::vector<MoeTile> htiles;
      int cur_slot = 0;
      for (int e = 0; e < E; e++) {
        int first = cur_slot;
        for (int p = 0; p < P; p++) {
          for (int s = 0; s < K; s++) {
            if (assign[p][s] == e) {
              htokidx[cur_slot] = p;
              hpweight[cur_slot] = htopw[(size_t)p * ID_STR + s];
              hpairids[(size_t)p * K + s] = cur_slot;
              cur_slot++;
            }
          }
        }
        if (cur_slot > first) htiles.push_back(MoeTile{e, first, cur_slot - first});
      }
      int hntiles = (int)htiles.size();
      int* dtokidx = dup(htokidx);
      int* dpairids = dup(hpairids);
      float* dpweight = dup(hpweight);
      MoeTile* dtiles = nullptr;
      TCK(hipMalloc(&dtiles, htiles.size() * sizeof(MoeTile)));
      TCK(hipMemcpy(dtiles, htiles.data(), htiles.size() * sizeof(MoeTile), hipMemcpyHostToDevice));
      int* dntiles = nullptr;
      TCK(hipMalloc(&dntiles, sizeof(int)));
      TCK(hipMemcpy(dntiles, &hntiles, sizeof(int), hipMemcpyHostToDevice));
      __half *dguv16 = nullptr, *dhid16 = nullptr, *dpairs16 = nullptr;
      TCK(hipMalloc(&dguv16, (size_t)P * K * 2 * MID * sizeof(__half)));
      TCK(hipMalloc(&dhid16, (size_t)P * K * MID * sizeof(__half)));
      TCK(hipMalloc(&dpairs16, (size_t)P * K * D * sizeof(__half)));
      float *dacc_w16 = dalloc((size_t)P * D), *dacc_w64 = dalloc((size_t)P * D);
      float *dacc_f16 = dalloc((size_t)P * D), *dacc_f64 = dalloc((size_t)P * D),
            *dacc_f128 = dalloc((size_t)P * D);

      for (int mode = 1; mode <= 4; mode++) {
        const bool is_l3 = (mode == 2 || mode == 4);
        const size_t gbytes = is_l3 ? 768u : 1024u;
        const size_t gu_bytes = (size_t)E * (size_t)(MID / 128) * (size_t)(D / 128) * 16u * gbytes;
        const size_t dn_bytes = (size_t)E * (size_t)(D / 128) * (size_t)(MID / 128) * 8u * gbytes;
        std::vector<uint8_t> hgu(gu_bytes), hdn(dn_bytes);
        uint32_t st = 0x12345678u + (uint32_t)mode * 997u;
        auto nxt = [&]() -> uint8_t {
          st = st * 1664525u + 1013904223u;
          return (uint8_t)(st >> 24);
        };
        for (auto& b : hgu) b = nxt();
        for (auto& b : hdn) b = nxt();
        uint8_t *dgu = dup(hgu), *ddn = dup(hdn);

        launch_k_ht43_moe_gu_mid_g2(P * K, dgu, dgu_svh, ddn_suh, dx, dgexp, dgn, dgsl, dngrp,
                                    dhid_f, D, MID, K, g_str, mode);
        launch_k_ht4r_moe_dn_g2(P * K, ddn, ddn_svh, dhid_f, dtopw, dgexp, dgn, dgsl, dngrp,
                                dpairs_f, D, MID, K, ID_STR, g_str, mode);
        launch_k_ht4r_reduce_slot_f32(dpairs_f, nullptr, nullptr, dacc_f, P, D, K, g_str);

        launch_k_ht43_moe_gu_mid_g2_h(P * K, dgu, dgu_svh, ddn_suh, dx16, dgexp, dgn, dgsl, dngrp,
                                      dhid_h, D, MID, K, g_str, mode);
        launch_k_ht4r_moe_dn_g2_h(P * K, ddn, ddn_svh, dhid_h, dtopw, dgexp, dgn, dgsl, dngrp,
                                  dpairs_h, D, MID, K, ID_STR, g_str, mode);
        launch_k_ht4r_reduce_slot_f32(dpairs_h, nullptr, nullptr, dacc_h, P, D, K, g_str);

        launch_k_ht4r_wmma_gu(16, hntiles, dgu, dgu_svh, dx16, dtokidx, dtiles, dntiles, dguv16,
                              D, MID, g_str, mode);
        launch_k_ht4r_mid_rot_h(hntiles, dguv16, ddn_suh, dtiles, dntiles, dhid16, MID, g_str);
        launch_k_ht4r_wmma_dn(16, hntiles, ddn, ddn_svh, dhid16, dpweight, dtiles, dntiles,
                              dpairs16, D, MID, g_str, mode);
        launch_k_ht4r_reduce_f16(dpairs16, dpairids, nullptr, false, nullptr, dacc_w16, false,
                                 nullptr, nullptr, P, D, K, g_str);

        launch_k_ht4r_wmma_gu(64, hntiles, dgu, dgu_svh, dx16, dtokidx, dtiles, dntiles, dguv16,
                              D, MID, g_str, mode);
        launch_k_ht4r_mid_rot_h(hntiles, dguv16, ddn_suh, dtiles, dntiles, dhid16, MID, g_str);
        launch_k_ht4r_wmma_dn(64, hntiles, ddn, ddn_svh, dhid16, dpweight, dtiles, dntiles,
                              dpairs16, D, MID, g_str, mode);
        launch_k_ht4r_reduce_f16(dpairs16, dpairids, nullptr, false, nullptr, dacc_w64, false,
                                 nullptr, nullptr, P, D, K, g_str);

        launch_k_ht4r_wmma_gu_mid(16, hntiles, dgu, dgu_svh, ddn_suh, dx16, dtokidx, dtiles,
                                  dntiles, dhid16, D, MID, g_str, mode);
        launch_k_ht4r_wmma_dn(16, hntiles, ddn, ddn_svh, dhid16, dpweight, dtiles, dntiles,
                              dpairs16, D, MID, g_str, mode);
        launch_k_ht4r_reduce_f16(dpairs16, dpairids, nullptr, false, nullptr, dacc_f16, false,
                                 nullptr, nullptr, P, D, K, g_str);

        launch_k_ht4r_wmma_gu_mid(64, hntiles, dgu, dgu_svh, ddn_suh, dx16, dtokidx, dtiles,
                                  dntiles, dhid16, D, MID, g_str, mode);
        launch_k_ht4r_wmma_dn(64, hntiles, ddn, ddn_svh, dhid16, dpweight, dtiles, dntiles,
                              dpairs16, D, MID, g_str, mode);
        launch_k_ht4r_reduce_f16(dpairs16, dpairids, nullptr, false, nullptr, dacc_f64, false,
                                 nullptr, nullptr, P, D, K, g_str);

        launch_k_ht4r_wmma_gu_mid(128, hntiles, dgu, dgu_svh, ddn_suh, dx16, dtokidx, dtiles,
                                  dntiles, dhid16, D, MID, g_str, mode);
        launch_k_ht4r_wmma_dn(128, hntiles, ddn, ddn_svh, dhid16, dpweight, dtiles, dntiles,
                              dpairs16, D, MID, g_str, mode);
        launch_k_ht4r_reduce_f16(dpairs16, dpairids, nullptr, false, nullptr, dacc_f128, false,
                                 nullptr, nullptr, P, D, K, g_str);
        TCK(hipStreamSynchronize(g_str));

        std::vector<float> of = dget(dacc_f, (size_t)P * D);
        std::vector<float> oh = dget(dacc_h, (size_t)P * D);
        std::vector<float> ow16 = dget(dacc_w16, (size_t)P * D);
        std::vector<float> ow64 = dget(dacc_w64, (size_t)P * D);
        std::vector<float> of16 = dget(dacc_f16, (size_t)P * D);
        std::vector<float> of64 = dget(dacc_f64, (size_t)P * D);
        std::vector<float> of128 = dget(dacc_f128, (size_t)P * D);
        double ref_rms = 0.0, err_sq = 0.0, w16_sq = 0.0, w16_64 = 0.0, fused_diff = 0.0;
        for (size_t i = 0; i < of.size(); i++) {
          double diff = fabs((double)oh[i] - (double)of[i]);
          double wd = fabs((double)ow16[i] - (double)of[i]);
          if (ow16[i] != ow64[i]) w16_64 = 1.0;
          if (of16[i] != ow16[i] || of64[i] != ow16[i] || of128[i] != ow16[i]) fused_diff = 1.0;
          ref_rms += (double)of[i] * (double)of[i];
          err_sq += diff * diff;
          w16_sq += wd * wd;
        }
        double rel_rms = sqrt(err_sq / std::max(1e-12, ref_rms));
        double w16_rms = sqrt(w16_sq / std::max(1e-12, ref_rms));
        char nm[64];
        snprintf(nm, sizeof nm, "ht4r_moe_g2_h_mode%d_relrms", mode);
        check(nm, rel_rms, 5e-3);
        snprintf(nm, sizeof nm, "ht4r_wmma_bn16_mode%d_vs_bn64", mode);
        check(nm, w16_64, 0.0);
        snprintf(nm, sizeof nm, "ht4r_wmma_gumid_mode%d_bitexact", mode);
        check(nm, fused_diff, 0.0);
        snprintf(nm, sizeof nm, "ht4r_wmma_bn16_mode%d_relrms", mode);
        check(nm, w16_rms, 5e-3);
        TCK(hipFree(dgu));
        TCK(hipFree(ddn));
      }
      TCK(hipFree(dtokidx)); TCK(hipFree(dpairids)); TCK(hipFree(dpweight));
      TCK(hipFree(dtiles)); TCK(hipFree(dntiles));
      TCK(hipFree(dguv16)); TCK(hipFree(dhid16)); TCK(hipFree(dpairs16));
      TCK(hipFree(dacc_w16)); TCK(hipFree(dacc_w64));
      TCK(hipFree(dacc_f16)); TCK(hipFree(dacc_f64)); TCK(hipFree(dacc_f128));
      TCK(hipFree(dx)); TCK(hipFree(dx16)); TCK(hipFree(dtopids)); TCK(hipFree(dtopw));
      TCK(hipFree(dgu_svh)); TCK(hipFree(ddn_suh)); TCK(hipFree(ddn_svh));
      TCK(hipFree(dgexp)); TCK(hipFree(dgn)); TCK(hipFree(dgsl)); TCK(hipFree(dngrp));
      TCK(hipFree(dhid_f)); TCK(hipFree(dhid_h)); TCK(hipFree(dpairs_f)); TCK(hipFree(dpairs_h));
      TCK(hipFree(dacc_f)); TCK(hipFree(dacc_h));
    }

    // (e) Multi-chunk BN=64/BN=128 fused gu_mid & dn bit-exact test (count=117 > 64, modes 0..4)
    {
      const int P = 117, D = 256, MID = 256;
      std::vector<__half> hx16((size_t)P * D);
      for (size_t i = 0; i < hx16.size(); i++) hx16[i] = __float2half(0.25f * frand());
      std::vector<float> hgu_svh(2 * MID), hdn_suh(MID), hdn_svh(D), hpweight(P);
      for (auto& v : hgu_svh) v = 0.5f + 0.3f * frand();
      for (auto& v : hdn_suh) v = 0.5f + 0.3f * frand();
      for (auto& v : hdn_svh) v = 0.5f + 0.3f * frand();
      for (int i = 0; i < P; i++) hpweight[i] = 0.2f + 0.005f * (float)i;
      std::vector<int> htokidx(P);
      for (int i = 0; i < P; i++) htokidx[i] = (i * 37 + 11) % P;  // scrambled gather order
      MoeTile t128[1] = {MoeTile{0, 0, P}};
      MoeTile t64[2] = {MoeTile{0, 0, 64}, MoeTile{0, 64, P - 64}};
      int n128 = 1, n64 = 2;
      __half* dx16 = dup(hx16);
      float *dgu_svh = dup(hgu_svh), *ddn_suh = dup(hdn_suh), *ddn_svh = dup(hdn_svh),
            *dpweight = dup(hpweight);
      int* dtokidx = dup(htokidx);
      MoeTile *dt128 = nullptr, *dt64 = nullptr;
      int *dn128 = nullptr, *dn64 = nullptr;
      TCK(hipMalloc(&dt128, sizeof(t128)));
      TCK(hipMemcpy(dt128, t128, sizeof(t128), hipMemcpyHostToDevice));
      TCK(hipMalloc(&dt64, sizeof(t64)));
      TCK(hipMemcpy(dt64, t64, sizeof(t64), hipMemcpyHostToDevice));
      TCK(hipMalloc(&dn128, sizeof(int)));
      TCK(hipMemcpy(dn128, &n128, sizeof(int), hipMemcpyHostToDevice));
      TCK(hipMalloc(&dn64, sizeof(int)));
      TCK(hipMemcpy(dn64, &n64, sizeof(int), hipMemcpyHostToDevice));
      __half *dguv16 = nullptr, *dhid_ref = nullptr, *dhid_128 = nullptr, *dhid_64 = nullptr,
             *dp_ref = nullptr, *dp_128 = nullptr, *dp_64 = nullptr;
      TCK(hipMalloc(&dguv16, (size_t)P * 2 * MID * sizeof(__half)));
      TCK(hipMalloc(&dhid_ref, (size_t)P * MID * sizeof(__half)));
      TCK(hipMalloc(&dhid_128, (size_t)P * MID * sizeof(__half)));
      TCK(hipMalloc(&dhid_64, (size_t)P * MID * sizeof(__half)));
      TCK(hipMalloc(&dp_ref, (size_t)P * D * sizeof(__half)));
      TCK(hipMalloc(&dp_128, (size_t)P * D * sizeof(__half)));
      TCK(hipMalloc(&dp_64, (size_t)P * D * sizeof(__half)));

      for (int mode = 0; mode <= 4; mode++) {
        const bool is_l3 = (mode == 2 || mode == 4);
        const size_t gbytes = is_l3 ? 768u : 1024u;
        const size_t gu_bytes = (size_t)(MID / 128) * (size_t)(D / 128) * 16u * gbytes;
        const size_t dn_bytes = (size_t)(D / 128) * (size_t)(MID / 128) * 8u * gbytes;
        std::vector<uint8_t> hgu(gu_bytes), hdn(dn_bytes);
        uint32_t st = 0x51a7b3c9u + (uint32_t)mode * 1319u;
        for (auto& b : hgu) { st = st * 1664525u + 1013904223u; b = (uint8_t)(st >> 24); }
        for (auto& b : hdn) { st = st * 1664525u + 1013904223u; b = (uint8_t)(st >> 24); }
        uint8_t *dgu = dup(hgu), *ddn = dup(hdn);

        launch_k_ht4r_wmma_gu(128, 1, dgu, dgu_svh, dx16, dtokidx, dt128, dn128, dguv16, D, MID,
                              g_str, mode);
        launch_k_ht4r_mid_rot_h(1, dguv16, ddn_suh, dt128, dn128, dhid_ref, MID, g_str);
        launch_k_ht4r_wmma_dn(128, 1, ddn, ddn_svh, dhid_ref, dpweight, dt128, dn128, dp_ref, D,
                              MID, g_str, mode);

        launch_k_ht4r_wmma_gu_mid(128, 1, dgu, dgu_svh, ddn_suh, dx16, dtokidx, dt128, dn128,
                                  dhid_128, D, MID, g_str, mode);
        launch_k_ht4r_wmma_dn(128, 1, ddn, ddn_svh, dhid_128, dpweight, dt128, dn128, dp_128, D,
                              MID, g_str, mode);

        launch_k_ht4r_wmma_gu_mid(64, 2, dgu, dgu_svh, ddn_suh, dx16, dtokidx, dt64, dn64,
                                  dhid_64, D, MID, g_str, mode);
        launch_k_ht4r_wmma_dn(64, 2, ddn, ddn_svh, dhid_64, dpweight, dt64, dn64, dp_64, D, MID,
                              g_str, mode);
        TCK(hipStreamSynchronize(g_str));

        std::vector<uint16_t> hr((size_t)P * MID), h128((size_t)P * MID), h64((size_t)P * MID);
        std::vector<uint16_t> pr((size_t)P * D), p128((size_t)P * D), p64((size_t)P * D);
        TCK(hipMemcpy(hr.data(), dhid_ref, hr.size() * 2, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(h128.data(), dhid_128, h128.size() * 2, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(h64.data(), dhid_64, h64.size() * 2, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(pr.data(), dp_ref, pr.size() * 2, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(p128.data(), dp_128, p128.size() * 2, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(p64.data(), dp_64, p64.size() * 2, hipMemcpyDeviceToHost));
        double hdiff = 0.0, pdiff = 0.0;
        for (size_t i = 0; i < hr.size(); i++)
          if (h128[i] != hr[i] || h64[i] != hr[i]) hdiff = 1.0;
        for (size_t i = 0; i < pr.size(); i++)
          if (p128[i] != pr[i] || p64[i] != pr[i]) pdiff = 1.0;
        char nm[64];
        snprintf(nm, sizeof nm, "ht4r_wmma_p117_gumid_m%d_bitexact", mode);
        check(nm, hdiff, 0.0);
        snprintf(nm, sizeof nm, "ht4r_wmma_p117_dn_m%d_bitexact", mode);
        check(nm, pdiff, 0.0);
        TCK(hipFree(dgu));
        TCK(hipFree(ddn));
      }
      TCK(hipFree(dx16)); TCK(hipFree(dgu_svh)); TCK(hipFree(ddn_suh)); TCK(hipFree(ddn_svh));
      TCK(hipFree(dpweight)); TCK(hipFree(dtokidx));
      TCK(hipFree(dt128)); TCK(hipFree(dt64)); TCK(hipFree(dn128)); TCK(hipFree(dn64));
      TCK(hipFree(dguv16)); TCK(hipFree(dhid_ref)); TCK(hipFree(dhid_128)); TCK(hipFree(dhid_64));
      TCK(hipFree(dp_ref)); TCK(hipFree(dp_128)); TCK(hipFree(dp_64));
    }

    // (f) P=1 FP16 fdot2 ht43 MoE (k_ht43_moe_gu_mid_h & k_ht4r_moe_dn_h) +
    //     multi-pass TM=5 g2_h (P=7, ns=7 > 5) across Mode 1..4
    {
      const int D = 256, MID = 256, ID_STR = 16;
      // P=1 with K=10 experts
      {
        const int P = 1, K = 10, E = 12;
        std::vector<float> hx(D), htopw(ID_STR, 0.0f);
        std::vector<__half> hx16(D);
        std::vector<int> htopids(ID_STR, 0);
        for (int i = 0; i < D; i++) {
          hx[i] = 0.25f * frand();
          hx16[i] = __float2half(hx[i]);
        }
        for (int s = 0; s < K; s++) {
          htopids[s] = (s * 7 + 1) % E;
          htopw[s] = 0.08f + 0.01f * (float)s;
        }
        std::vector<float> hgu_svh((size_t)E * 2 * MID), hdn_suh((size_t)E * MID),
            hdn_svh((size_t)E * D);
        for (auto& v : hgu_svh) v = 0.5f + 0.3f * frand();
        for (auto& v : hdn_suh) v = 0.5f + 0.3f * frand();
        for (auto& v : hdn_svh) v = 0.5f + 0.3f * frand();

        float *dx = dup(hx), *dtopw = dup(htopw), *dgu_svh = dup(hgu_svh),
              *ddn_suh = dup(hdn_suh), *ddn_svh = dup(hdn_svh);
        __half* dx16 = dup(hx16);
        int* dtopids = dup(htopids);
        float *dhid_f = dalloc((size_t)K * MID), *dacc_f = dalloc(D), *dacc_h = dalloc(D);
        __half* dhid_h = nullptr;
        TCK(hipMalloc(&dhid_h, (size_t)K * MID * sizeof(__half)));

        for (int mode = 1; mode <= 4; mode++) {
          const bool is_l3 = (mode == 2 || mode == 4);
          const size_t gbytes = is_l3 ? 768u : 1024u;
          const size_t gu_bytes = (size_t)E * (size_t)(MID / 128) * (size_t)(D / 128) * 16u * gbytes;
          const size_t dn_bytes = (size_t)E * (size_t)(D / 128) * (size_t)(MID / 128) * 8u * gbytes;
          std::vector<uint8_t> hgu(gu_bytes), hdn(dn_bytes);
          uint32_t st = 0x2468ace1u + (uint32_t)mode * 613u;
          for (auto& b : hgu) { st = st * 1664525u + 1013904223u; b = (uint8_t)(st >> 24); }
          for (auto& b : hdn) { st = st * 1664525u + 1013904223u; b = (uint8_t)(st >> 24); }
          uint8_t *dgu = dup(hgu), *ddn = dup(hdn);

          TCK(hipMemsetAsync(dacc_f, 0, (size_t)D * 4, g_str));
          TCK(hipMemsetAsync(dacc_h, 0, (size_t)D * 4, g_str));
          launch_k_ht43_moe_gu_mid(dgu, dgu_svh, ddn_suh, dx, dtopids, dhid_f, P, K, D, MID, ID_STR,
                                   g_str, mode);
          launch_k_ht4r_moe_dn(ddn, ddn_svh, dhid_f, dtopids, dtopw, dacc_f, P, K, D, MID, ID_STR,
                               g_str, mode);
          launch_k_ht43_moe_gu_mid_h(dgu, dgu_svh, ddn_suh, dx16, dtopids, dhid_h, P, K, D, MID,
                                     ID_STR, g_str, mode);
          launch_k_ht4r_moe_dn_h(ddn, ddn_svh, dhid_h, dtopids, dtopw, dacc_h, P, K, D, MID, ID_STR,
                                 g_str, mode);
          TCK(hipStreamSynchronize(g_str));

          std::vector<float> of = dget(dacc_f, D), oh = dget(dacc_h, D);
          double ref_rms = 0.0, err_sq = 0.0;
          for (int i = 0; i < D; i++) {
            double diff = fabs((double)oh[i] - (double)of[i]);
            ref_rms += (double)of[i] * (double)of[i];
            err_sq += diff * diff;
          }
          char nm[64];
          snprintf(nm, sizeof nm, "ht4r_moe_p1_h_mode%d_relrms", mode);
          check(nm, sqrt(err_sq / std::max(1e-12, ref_rms)), 5e-3);
          TCK(hipFree(dgu)); TCK(hipFree(ddn));
        }
        TCK(hipFree(dx)); TCK(hipFree(dx16)); TCK(hipFree(dtopids)); TCK(hipFree(dtopw));
        TCK(hipFree(dgu_svh)); TCK(hipFree(ddn_suh)); TCK(hipFree(ddn_svh));
        TCK(hipFree(dhid_f)); TCK(hipFree(dhid_h)); TCK(hipFree(dacc_f)); TCK(hipFree(dacc_h));
      }

      // Multi-pass TM=5 verify regression: P=7, expert 0 hit 7 times (> 5) + singletons
      {
        const int P = 7, K = 2, E = 8;
        std::vector<float> hx((size_t)P * D);
        std::vector<__half> hx16((size_t)P * D);
        for (size_t i = 0; i < hx.size(); i++) {
          hx[i] = 0.25f * frand();
          hx16[i] = __float2half(hx[i]);
        }
        std::vector<int> htopids((size_t)P * ID_STR, 0);
        std::vector<float> htopw((size_t)P * ID_STR, 0.0f);
        for (int p = 0; p < P; p++) {
          htopids[(size_t)p * ID_STR + 0] = 0;      // ns = 7 (> TM=5)
          htopids[(size_t)p * ID_STR + 1] = p + 1;  // ns = 1
          htopw[(size_t)p * ID_STR + 0] = 0.6f;
          htopw[(size_t)p * ID_STR + 1] = 0.4f;
        }
        std::vector<float> hgu_svh((size_t)E * 2 * MID), hdn_suh((size_t)E * MID),
            hdn_svh((size_t)E * D);
        for (auto& v : hgu_svh) v = 0.5f + 0.3f * frand();
        for (auto& v : hdn_suh) v = 0.5f + 0.3f * frand();
        for (auto& v : hdn_svh) v = 0.5f + 0.3f * frand();

        float *dx = dup(hx), *dtopw = dup(htopw), *dgu_svh = dup(hgu_svh),
              *ddn_suh = dup(hdn_suh), *ddn_svh = dup(hdn_svh);
        __half* dx16 = dup(hx16);
        int* dtopids = dup(htopids);
        int *dgexp = nullptr, *dgn = nullptr, *dgsl = nullptr, *dngrp = nullptr;
        TCK(hipMalloc(&dgexp, (size_t)P * K * sizeof(int)));
        TCK(hipMalloc(&dgn, (size_t)P * K * sizeof(int)));
        TCK(hipMalloc(&dgsl, (size_t)P * K * 48 * sizeof(int)));
        TCK(hipMalloc(&dngrp, sizeof(int)));
        launch_k_moe_group(1, 1, 1, 128, 0, dtopids, P, K, ID_STR, dgexp, dgn, dgsl, dngrp, g_str);
        float *dhid_f = dalloc((size_t)P * K * MID), *dpairs_f = dalloc((size_t)P * K * D),
              *dpairs_h = dalloc((size_t)P * K * D), *dacc_f = dalloc((size_t)P * D),
              *dacc_h = dalloc((size_t)P * D);
        __half* dhid_h = nullptr;
        TCK(hipMalloc(&dhid_h, (size_t)P * K * MID * sizeof(__half)));

        for (int mode = 1; mode <= 4; mode++) {
          const bool is_l3 = (mode == 2 || mode == 4);
          const size_t gbytes = is_l3 ? 768u : 1024u;
          const size_t gu_bytes = (size_t)E * (size_t)(MID / 128) * (size_t)(D / 128) * 16u * gbytes;
          const size_t dn_bytes = (size_t)E * (size_t)(D / 128) * (size_t)(MID / 128) * 8u * gbytes;
          std::vector<uint8_t> hgu(gu_bytes), hdn(dn_bytes);
          uint32_t st = 0x97531bdfu + (uint32_t)mode * 431u;
          for (auto& b : hgu) { st = st * 1664525u + 1013904223u; b = (uint8_t)(st >> 24); }
          for (auto& b : hdn) { st = st * 1664525u + 1013904223u; b = (uint8_t)(st >> 24); }
          uint8_t *dgu = dup(hgu), *ddn = dup(hdn);

          launch_k_ht43_moe_gu_mid_g2(P * K, dgu, dgu_svh, ddn_suh, dx, dgexp, dgn, dgsl, dngrp,
                                      dhid_f, D, MID, K, g_str, mode);
          launch_k_ht4r_moe_dn_g2(P * K, ddn, ddn_svh, dhid_f, dtopw, dgexp, dgn, dgsl, dngrp,
                                  dpairs_f, D, MID, K, ID_STR, g_str, mode);
          launch_k_ht4r_reduce_slot_f32(dpairs_f, nullptr, nullptr, dacc_f, P, D, K, g_str);

          launch_k_ht43_moe_gu_mid_g2_h(P * K, dgu, dgu_svh, ddn_suh, dx16, dgexp, dgn, dgsl, dngrp,
                                        dhid_h, D, MID, K, g_str, mode);
          launch_k_ht4r_moe_dn_g2_h(P * K, ddn, ddn_svh, dhid_h, dtopw, dgexp, dgn, dgsl, dngrp,
                                    dpairs_h, D, MID, K, ID_STR, g_str, mode);
          launch_k_ht4r_reduce_slot_f32(dpairs_h, nullptr, nullptr, dacc_h, P, D, K, g_str);
          TCK(hipStreamSynchronize(g_str));

          std::vector<float> of = dget(dacc_f, (size_t)P * D), oh = dget(dacc_h, (size_t)P * D);
          double ref_rms = 0.0, err_sq = 0.0;
          for (size_t i = 0; i < of.size(); i++) {
            double diff = fabs((double)oh[i] - (double)of[i]);
            ref_rms += (double)of[i] * (double)of[i];
            err_sq += diff * diff;
          }
          char nm[64];
          snprintf(nm, sizeof nm, "ht4r_moe_g2_h_p7_m%d_relrms", mode);
          check(nm, sqrt(err_sq / std::max(1e-12, ref_rms)), 5e-3);
          TCK(hipFree(dgu)); TCK(hipFree(ddn));
        }
        TCK(hipFree(dx)); TCK(hipFree(dx16)); TCK(hipFree(dtopids)); TCK(hipFree(dtopw));
        TCK(hipFree(dgu_svh)); TCK(hipFree(ddn_suh)); TCK(hipFree(ddn_svh));
        TCK(hipFree(dgexp)); TCK(hipFree(dgn)); TCK(hipFree(dgsl)); TCK(hipFree(dngrp));
        TCK(hipFree(dhid_f)); TCK(hipFree(dhid_h)); TCK(hipFree(dpairs_f));
        TCK(hipFree(dpairs_h)); TCK(hipFree(dacc_f)); TCK(hipFree(dacc_h));
      }
    }

    // (g) 512-row fused P=1 Q8 router + Top-10 + x_rot (f32/f16) + moeacc zero
    {
      constexpr int E = 512, K = 10, COLS = 2560;
      std::vector<int8_t> hrq((size_t)E * COLS);
      std::vector<float> hrsc(E), hx(COLS), hsuh(COLS);
      uint32_t st = 0x31415926u;
      for (auto& q : hrq) {
        st = st * 1664525u + 1013904223u;
        q = (int8_t)((int)(st >> 24) - 128);
      }
      for (int e = 0; e < E; e++) hrsc[e] = 0.002f + 0.001f * (float)((e * 17) % 13);
      for (int c = 0; c < COLS; c++) {
        hx[c] = 0.25f * frand();
        hsuh[c] = 0.5f + 0.5f * frand();
      }
      int8_t* drq = nullptr;
      TCK(hipMalloc(&drq, hrq.size()));
      TCK(hipMemcpy(drq, hrq.data(), hrq.size(), hipMemcpyHostToDevice));
      float *drsc = dup(hrsc), *dx = dup(hx), *dsuh = dup(hsuh);
      float *dlogits = dalloc(E), *dws = dalloc(16), *dxr32 = dalloc(COLS);
      float *dacc = dup(std::vector<float>(COLS, 7.5f));
      __half* dxr16 = nullptr;
      TCK(hipMalloc(&dxr16, (size_t)COLS * sizeof(__half)));
      int *dids = nullptr, *dcnt = nullptr;
      TCK(hipMalloc(&dids, 16 * sizeof(int)));
      TCK(hipMalloc(&dcnt, 16 * sizeof(int)));
      TCK(hipMemset(dcnt, 0, 16 * sizeof(int)));

      // FP32 x_rot + zero moeacc
      launch_k_router_q8_topk_p1(drq, drsc, dx, COLS, dlogits, dids, dws, dcnt, VizTap{}, dsuh,
                                 dxr32, g_str, dacc, E, K, false);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> hlog = dget(dlogits, E), hws = dget(dws, K), hxr32 = dget(dxr32, COLS),
                         hacc0 = dget(dacc, COLS);
      std::vector<int> hids(K);
      int hcnt0 = -1;
      TCK(hipMemcpy(hids.data(), dids, K * sizeof(int), hipMemcpyDeviceToHost));
      TCK(hipMemcpy(&hcnt0, dcnt, sizeof(int), hipMemcpyDeviceToHost));

      // Second launch: FP16 x_rot + zero moeacc (verifies cnt reset & f16 output)
      std::vector<float> hdirty(COLS, -3.25f);
      TCK(hipMemcpy(dacc, hdirty.data(), (size_t)COLS * 4, hipMemcpyHostToDevice));
      launch_k_router_q8_topk_p1(drq, drsc, dx, COLS, dlogits, dids, dws, dcnt, VizTap{}, dsuh,
                                 dxr16, g_str, dacc, E, K, true);
      TCK(hipStreamSynchronize(g_str));
      std::vector<__half> hxr16(COLS);
      TCK(hipMemcpy(hxr16.data(), dxr16, (size_t)COLS * sizeof(__half), hipMemcpyDeviceToHost));
      std::vector<float> hacc1 = dget(dacc, COLS);
      std::vector<int> hids2(K);
      TCK(hipMemcpy(hids2.data(), dids, K * sizeof(int), hipMemcpyDeviceToHost));

      // CPU reference
      std::vector<double> ref_log(E);
      double mx = -1e30;
      for (int e = 0; e < E; e++) {
        double a = 0.0;
        for (int c = 0; c < COLS; c++) a += (double)hrq[(size_t)e * COLS + c] * hx[c];
        ref_log[e] = a * hrsc[e];
        if (ref_log[e] > mx) mx = ref_log[e];
      }
      std::vector<double> ref_p(E);
      double se = 0.0;
      for (int e = 0; e < E; e++) { ref_p[e] = exp(ref_log[e] - mx); se += ref_p[e]; }
      for (int e = 0; e < E; e++) ref_p[e] /= se;
      std::vector<int> ord(E);
      for (int e = 0; e < E; e++) ord[e] = e;
      std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) {
        return ref_p[a] > ref_p[b] || (ref_p[a] == ref_p[b] && a < b);
      });
      double sw = 0.0;
      for (int r = 0; r < K; r++) sw += ref_p[ord[r]];
      std::vector<double> ref_ws(K);
      for (int r = 0; r < K; r++) ref_ws[r] = ref_p[ord[r]] / sw;

      check_close("router_q8_p1_e512_logits", hlog, ref_log);
      check_close("router_q8_p1_e512_ws", hws, ref_ws);
      double id_err = 0.0, zero_err = 0.0, f16_err = 0.0;
      for (int r = 0; r < K; r++)
        if (hids[r] != ord[r] || hids2[r] != ord[r]) id_err = 1.0;
      for (int c = 0; c < COLS; c++) {
        zero_err = std::max(zero_err, std::max((double)fabs(hacc0[c]), (double)fabs(hacc1[c])));
        f16_err = std::max(f16_err, fabs((double)__half2float(hxr16[c]) - (double)__half2float(__float2half(hxr32[c]))));
      }
      check("router_q8_p1_e512_ids", id_err, 0.0);
      check("router_q8_p1_e512_cnt_reset", (double)hcnt0, 0.0);
      check("router_q8_p1_e512_moeacc_zero", zero_err, 0.0);
      check("router_q8_p1_e512_xr_f16", f16_err, 0.0);

      TCK(hipFree(drq)); TCK(hipFree(drsc)); TCK(hipFree(dx)); TCK(hipFree(dsuh));
      TCK(hipFree(dlogits)); TCK(hipFree(dws)); TCK(hipFree(dxr32)); TCK(hipFree(dxr16));
      TCK(hipFree(dacc)); TCK(hipFree(dids)); TCK(hipFree(dcnt));
    }

    // (h) Fused verify router + TopK + MoE group + x_rot (BF16 bit-exact & Q8, P=2,5)
    {
      constexpr int E = 256, K = 8, COLS = 2048;
      std::vector<uint16_t> hbf((size_t)E * COLS);
      std::vector<int8_t> hrq((size_t)E * COLS);
      std::vector<float> hrsc(E), hx((size_t)5 * COLS), hsuh(COLS);
      uint32_t st = 0x27182818u;
      auto nextf = [&]() {
        st = st * 1664525u + 1013904223u;
        return ((float)(st >> 16) / 32768.f) - 1.f;
      };
      for (int i = 0; i < E * COLS; i++) {
        float v = 0.25f * nextf();
        uint32_t u;
        memcpy(&u, &v, 4);
        hbf[i] = (uint16_t)(u >> 16);
        hrq[i] = (int8_t)((int)(st >> 24) - 128);
      }
      for (int e = 0; e < E; e++) hrsc[e] = 0.002f + 0.001f * (float)((e * 13) % 11);
      for (auto& v : hx) v = 0.25f * nextf();
      for (auto& v : hsuh) v = ((nextf() > 0.f) ? 1.f : -1.f) * (0.5f + 0.2f * fabsf(nextf()));

      uint16_t* dbf = nullptr;
      int8_t* drq = nullptr;
      TCK(hipMalloc(&dbf, hbf.size() * 2));
      TCK(hipMemcpy(dbf, hbf.data(), hbf.size() * 2, hipMemcpyHostToDevice));
      TCK(hipMalloc(&drq, hrq.size()));
      TCK(hipMemcpy(drq, hrq.data(), hrq.size(), hipMemcpyHostToDevice));
      float *drsc = dup(hrsc), *dx = dup(hx), *dsuh = dup(hsuh);
      float *dl1 = dalloc(5 * E), *dl2 = dalloc(5 * E), *dw1 = dalloc(5 * 16), *dw2 = dalloc(5 * 16);
      int *di1 = nullptr, *di2 = nullptr, *dcnt = nullptr;
      int *dge1 = nullptr, *dgn1 = nullptr, *dgsl1 = nullptr, *dng1 = nullptr;
      int *dge2 = nullptr, *dgn2 = nullptr, *dgsl2 = nullptr, *dng2 = nullptr;
      __half *dxr1 = nullptr, *dxr2 = nullptr;
      TCK(hipMalloc(&di1, 5 * 16 * 4)); TCK(hipMalloc(&di2, 5 * 16 * 4));
      TCK(hipMalloc(&dcnt, 16)); TCK(hipMemset(dcnt, 0, 16));
      TCK(hipMalloc(&dge1, 256 * 4)); TCK(hipMalloc(&dgn1, 256 * 4));
      TCK(hipMalloc(&dgsl1, 256 * 48 * 4)); TCK(hipMalloc(&dng1, 4));
      TCK(hipMalloc(&dge2, 256 * 4)); TCK(hipMalloc(&dgn2, 256 * 4));
      TCK(hipMalloc(&dgsl2, 256 * 48 * 4)); TCK(hipMalloc(&dng2, 4));
      TCK(hipMalloc(&dxr1, 5 * COLS * 2)); TCK(hipMalloc(&dxr2, 5 * COLS * 2));

      for (int P : {2, 5}) {
        bf16_gemv_brow_st(P, false, dbf, dx, dl1, E, COLS, COLS, g_str);
        launch_k_router_topk_w32((P + 7) / 8, 1, 1, 256, 0, dl1, di1, dw1, P, E, VizTap{}, g_str, K);
        launch_k_moe_group(1, 1, 1, 128, 0, di1, P, K, 16, dge1, dgn1, dgsl1, dng1, g_str);
        const unsigned waves = (unsigned)P * (COLS / 128);
        launch_k_v2_rot_v1((waves + 7) / 8, 1, 1, 256, 0, dx, COLS, dxr1, COLS, dsuh, nullptr,
                           COLS, P, g_str);
        launch_k_router_topk_group_b(dbf, nullptr, dx, COLS, P, dl2, di2, dw2, dcnt, VizTap{},
                                     dsuh, dxr2, dge2, dgn2, dgsl2, dng2, g_str, E, K, true, true);
        TCK(hipStreamSynchronize(g_str));
        std::vector<float> l1 = dget(dl1, P * E), l2 = dget(dl2, P * E);
        std::vector<float> w1 = dget(dw1, P * 16), w2 = dget(dw2, P * 16);
        std::vector<int> i1(P * 16), i2(P * 16);
        std::vector<__half> xr1(P * COLS), xr2(P * COLS);
        int ng1 = 0, ng2 = 0, cnt0 = -1;
        TCK(hipMemcpy(i1.data(), di1, P * 16 * 4, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(i2.data(), di2, P * 16 * 4, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(xr1.data(), dxr1, P * COLS * 2, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(xr2.data(), dxr2, P * COLS * 2, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(&ng1, dng1, 4, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(&ng2, dng2, 4, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(&cnt0, dcnt, 4, hipMemcpyDeviceToHost));
        double ldiff = 0.0, idiff = 0.0, wdiff = 0.0, xrdiff = 0.0, gdiff = (ng1 == ng2) ? 0.0 : 1.0;
        for (int i = 0; i < P * E; i++)
          if (memcmp(&l1[i], &l2[i], 4) != 0) ldiff = 1.0;
        for (int p = 0; p < P; p++)
          for (int j = 0; j < K; j++) {
            if (i1[p * 16 + j] != i2[p * 16 + j]) idiff = 1.0;
            if (memcmp(&w1[p * 16 + j], &w2[p * 16 + j], 4) != 0) wdiff = 1.0;
          }
        for (int i = 0; i < P * COLS; i++)
          xrdiff = std::max(xrdiff, fabs((double)__half2float(xr1[i]) - (double)__half2float(xr2[i])));
        if (ng1 == ng2) {
          std::vector<int> ge1(ng1), ge2(ng2), gn1(ng1), gn2(ng2), gsl1(ng1 * 48), gsl2(ng2 * 48);
          TCK(hipMemcpy(ge1.data(), dge1, ng1 * 4, hipMemcpyDeviceToHost));
          TCK(hipMemcpy(ge2.data(), dge2, ng2 * 4, hipMemcpyDeviceToHost));
          TCK(hipMemcpy(gn1.data(), dgn1, ng1 * 4, hipMemcpyDeviceToHost));
          TCK(hipMemcpy(gn2.data(), dgn2, ng2 * 4, hipMemcpyDeviceToHost));
          TCK(hipMemcpy(gsl1.data(), dgsl1, ng1 * 48 * 4, hipMemcpyDeviceToHost));
          TCK(hipMemcpy(gsl2.data(), dgsl2, ng2 * 48 * 4, hipMemcpyDeviceToHost));
          for (int g = 0; g < ng1; g++) {
            if (ge1[g] != ge2[g] || gn1[g] != gn2[g]) gdiff = 1.0;
            for (int s = 0; s < gn1[g]; s++)
              if (gsl1[g * 48 + s] != gsl2[g * 48 + s]) gdiff = 1.0;
          }
        }
        char tag[64];
        snprintf(tag, sizeof tag, "router_fuse_bf16_p%d_logits", P);
        check(tag, ldiff, 0.0);
        snprintf(tag, sizeof tag, "router_fuse_bf16_p%d_ids_ws_grp", P);
        check(tag, idiff + wdiff + gdiff + (cnt0 ? 1.0 : 0.0), 0.0);
        snprintf(tag, sizeof tag, "router_fuse_bf16_p%d_xr", P);
        check(tag, xrdiff, 2e-3);
      }

      // Q8 mode P=2 check
      launch_k_router_q8_gemm_b_v1(E / 4, 1, 1, 128, 0, drq, drsc, dx, dl1, COLS, 2, g_str);
      launch_k_router_topk_w32(1, 1, 1, 256, 0, dl1, di1, dw1, 2, E, VizTap{}, g_str, K);
      launch_k_router_topk_group_b(drq, drsc, dx, COLS, 2, dl2, di2, dw2, dcnt, VizTap{},
                                   dsuh, dxr2, dge2, dgn2, dgsl2, dng2, g_str, E, K, true, false);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> ql1 = dget(dl1, 2 * E), ql2 = dget(dl2, 2 * E);
      double qdiff = 0.0;
      for (int i = 0; i < 2 * E; i++)
        if (memcmp(&ql1[i], &ql2[i], 4) != 0) qdiff = 1.0;
      check("router_fuse_q8_p2_logits", qdiff, 0.0);

      TCK(hipFree(dbf)); TCK(hipFree(drq)); TCK(hipFree(drsc)); TCK(hipFree(dx));
      TCK(hipFree(dsuh)); TCK(hipFree(dl1)); TCK(hipFree(dl2)); TCK(hipFree(dw1));
      TCK(hipFree(dw2)); TCK(hipFree(di1)); TCK(hipFree(di2)); TCK(hipFree(dcnt));
      TCK(hipFree(dge1)); TCK(hipFree(dgn1)); TCK(hipFree(dgsl1)); TCK(hipFree(dng1));
      TCK(hipFree(dge2)); TCK(hipFree(dgn2)); TCK(hipFree(dgsl2)); TCK(hipFree(dng2));
      TCK(hipFree(dxr1)); TCK(hipFree(dxr2));
    }

    // Cross-token routing, GGUF layout. Repeated rows share all ten
    // experts. Disjoint rows span three waves of slots and include id 511.
    {
      constexpr int E = 512, K = 10, C = 256, P = 8, NM = moegg::kUqNM;
      std::vector<uint16_t> w(E * C, 0);
      for (int r = 0; r < P; r++)
        for (int j = 0; j < K; j++)
          w[(511 - r * 64 - j) * C + r] = bf16_bits(1.f + j * 0.125f);
      auto* dw = dup(w);
      auto* logit = dalloc(P * E);
      auto* prob = dalloc(P * 16);
      auto* ids = dup(std::vector<int>(P * 16, -1));
      auto* cnt = dup(std::vector<int>(1, 0));
      auto* meta = dup(std::vector<int>(moegg::kUqInts + 1, -1));
      bool exact = true;
      for (int distinct : {1, 3, 8}) {
        std::vector<float> x(P * C, 0.f);
        for (int r = 0; r < P; r++) x[r * C + r % distinct] = 1.f;
        auto* dx = dup(x);
        for (int rows : {2, 4, 5, 8}) {
          launch_k_router_topk_group_b(dw, nullptr, dx, C, rows, logit, ids, prob, cnt,
                                       VizTap{}, nullptr, nullptr, meta + 1, meta + 1 + NM,
                                       meta + 1 + 2 * NM, meta, g_str, E, K, true, true);
          TCK(hipStreamSynchronize(g_str));
          std::vector<int> got(moegg::kUqInts + 1), top(P * 16);
          TCK(hipMemcpy(got.data(), meta, got.size() * 4, hipMemcpyDeviceToHost));
          TCK(hipMemcpy(top.data(), ids, top.size() * 4, hipMemcpyDeviceToHost));
          int reset = -1;
          TCK(hipMemcpy(&reset, cnt, 4, hipMemcpyDeviceToHost));
          exact &= got.back() == -1 && reset == 0;
          int group = 0;
          for (int d = std::min(distinct, rows) - 1; d >= 0; d--) {
            for (int j = K - 1; j >= 0; j--, group++) {
              const int expert = 511 - d * 64 - j;
              exact &= got[1 + group] == expert;
              int count = 0;
              for (int r = d; r < rows; r += distinct) {
                exact &= top[r * 16 + K - 1 - j] == expert;
                exact &= got[1 + 2 * NM + group * moegg::kUqMaxP + count] == r * K + K - 1 - j;
                count++;
              }
              exact &= got[1 + NM + group] == count;
            }
          }
          exact &= got[0] == group;
        }
        TCK(hipFree(dx));
      }
      check("router_group_e512_exact", exact ? 0. : 1., 0.);
      TCK(hipFree(dw)); TCK(hipFree(logit)); TCK(hipFree(prob));
      TCK(hipFree(ids)); TCK(hipFree(cnt)); TCK(hipFree(meta));
    }

    // (i) DraftQ2Head: input-rotated Q2 coarse + Top-16 block HT4 / HT rescore
    for (int K : {2048, 2560}) {
      const int mode = K == 2048 ? 2 : 0;
      constexpr int O = 4096, NB = O / 128, N = 4;
      const int ntx = K / 128;
      std::vector<uint8_t> codes((size_t)NB * ntx * 8192);
      uint32_t st = 0x13579bdfu;
      for (auto& b : codes) { st = st * 1664525u + 1013904223u; b = (uint8_t)(st >> 24); }
      std::vector<float> suh(K), svh(O), xf((size_t)N * K);
      for (auto& v : suh) { st = st * 1664525u + 1013904223u; v = ((st & 1) ? 1.f : -1.f) * (0.5f + 0.1f * ((st >> 16) & 7)); }
      for (auto& v : svh) { st = st * 1664525u + 1013904223u; v = ((st & 1) ? 1.f : -1.f) * (0.04f + 0.01f * ((st >> 16) & 7)); }
      for (auto& v : xf) { st = st * 1664525u + 1013904223u; v = ((float)(st >> 16) / 32768.f) - 1.f; }
      std::vector<int> dv_ids(O);
      for (int i = 0; i < O; i++) dv_ids[i] = i;

      uint8_t* dw = nullptr;
      TCK(hipMalloc(&dw, codes.size()));
      TCK(hipMemcpy(dw, codes.data(), codes.size(), hipMemcpyHostToDevice));
      float *dsuh = dup(suh), *dsvh = dup(svh), *dx = dup(xf), *dref = dalloc(N * O);
      __half *df16 = nullptr, *dxh = nullptr, *dq2s = nullptr;
      uint4* dq2w = nullptr;
      int *ddv = nullptr, *dcblk = nullptr, *dchosen = nullptr, *dout_ids = nullptr, *damx = nullptr;
      float *dcval = nullptr, *dpart = nullptr, *dout_log = nullptr, *dconf = nullptr;
      TCK(hipMalloc(&df16, (size_t)O * K * 2));
      TCK(hipMalloc(&dxh, (size_t)N * K * 2));
      TCK(hipMalloc(&dq2w, (size_t)O * (K / 64) * sizeof(uint4)));
      TCK(hipMalloc(&dq2s, (size_t)O * 32 * sizeof(__half)));
      TCK(hipMalloc(&ddv, O * 4));
      TCK(hipMemcpy(ddv, dv_ids.data(), O * 4, hipMemcpyHostToDevice));
      const int ncand = NB * 2;
      TCK(hipMalloc(&dcval, (size_t)N * ncand * 4));
      TCK(hipMalloc(&dcblk, (size_t)N * ncand * 4));
      TCK(hipMalloc(&dchosen, (size_t)N * 16 * 4));
      TCK(hipMalloc(&dpart, (size_t)N * 16 * 4 * 128 * 4));
      TCK(hipMalloc(&dout_log, (size_t)N * 2048 * 4));
      TCK(hipMalloc(&dout_ids, (size_t)N * 2048 * 4));
      TCK(hipMalloc(&damx, (size_t)N * 4));
      TCK(hipMalloc(&dconf, (size_t)N * 4));

      launch_k_ht_deq_inrot_f16(NB * ntx, dw, dsvh, df16, K, mode, g_str);
      launch_k_f16_chunk_gather_q2(df16, 0, O, K, ddv, dq2w, dq2s, O, g_str);
      WView w{}; w.dtype = mode ? 27 : 16; w.data = dw; w.rows = O; w.cols = K; w.suh = dsuh; w.svh = dsvh;
      ht_gemv(w, dx, false, K, dref, O, N, 0, O);
      TCK(hipStreamSynchronize(g_str));
      std::vector<float> href = dget(dref, N * O);

      for (int nr : {1, 4}) {
        const unsigned waves = (unsigned)nr * (K / 128);
        launch_k_v2_rot_v1((waves + 7) / 8, 1, 1, 256, 0, dx, K, dxh, K, dsuh, nullptr, K, nr, g_str);
        launch_k_draft_q2_gemv(dq2w, dq2s, dxh, ddv, nr, K, O, dcval, dcblk, g_str);
        launch_k_draft_q2_select_top16(dcval, dcblk, ncand, nr, dchosen, g_str);
        launch_k_draft_q2_rescore_ht(dw, dxh, dchosen, K, nr, dpart, mode, g_str);
        launch_k_draft_q2_rescore_out(dpart, dchosen, dsvh, nr, dout_log, dout_ids, damx, dconf, g_str);
        TCK(hipStreamSynchronize(g_str));
        std::vector<float> hlog = dget(dout_log, nr * 2048), hconf = dget(dconf, nr);
        std::vector<int> hids(nr * 2048), hamx(nr);
        TCK(hipMemcpy(hids.data(), dout_ids, nr * 2048 * 4, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(hamx.data(), damx, nr * 4, hipMemcpyDeviceToHost));
        double max_res_err = 0.0, amx_err = 0.0, conf_err = 0.0;
        for (int r = 0; r < nr; r++) {
          float best_v = -1e30f;
          int best_id = -1;
          for (int j = 0; j < 2048; j++) {
            const int gid = hids[r * 2048 + j];
            if (gid < 0 || gid >= O) { max_res_err = INFINITY; continue; }
            const float lv = hlog[r * 2048 + j];
            max_res_err = std::max(max_res_err, fabs((double)lv - (double)href[r * O + gid]));
            if (lv > best_v || (lv == best_v && gid < best_id)) { best_v = lv; best_id = gid; }
          }
          if (hamx[r] != best_id) amx_err = 1.0;
          double se = 0.0;
          for (int j = 0; j < 2048; j++) se += exp((double)hlog[r * 2048 + j] - (double)best_v);
          conf_err = std::max(conf_err, fabs((double)hconf[r] - 1.0 / se));
        }
        char tag[64];
        snprintf(tag, sizeof tag, "draft_q2_rescore_k%d_n%d_err", K, nr);
        check(tag, max_res_err, 5e-2);
        snprintf(tag, sizeof tag, "draft_q2_rescore_k%d_n%d_amx", K, nr);
        check(tag, amx_err, 0.0);
        snprintf(tag, sizeof tag, "draft_q2_rescore_k%d_n%d_conf", K, nr);
        check(tag, conf_err, 1e-4);
      }

      TCK(hipFree(dw)); TCK(hipFree(dsuh)); TCK(hipFree(dsvh)); TCK(hipFree(dx));
      TCK(hipFree(dref)); TCK(hipFree(df16)); TCK(hipFree(dxh)); TCK(hipFree(dq2w));
      TCK(hipFree(dq2s)); TCK(hipFree(ddv)); TCK(hipFree(dcval)); TCK(hipFree(dcblk));
      TCK(hipFree(dchosen)); TCK(hipFree(dpart)); TCK(hipFree(dout_log));
      TCK(hipFree(dout_ids)); TCK(hipFree(damx)); TCK(hipFree(dconf));
    }

    // Only the fifth packed dword carries signal. Check both the coarse
    // winner and all 2048 original Q8 scores against an exact dyadic dot.
    {
      constexpr int K = 2560, O = 4096, N = 8, NC = O / 64;
      std::vector<int8_t> q((size_t)O * K, 0);
      std::vector<__half> sc((size_t)O * (K / 32), __float2half(1.f / 128));
      std::vector<float> x(N * K, 0.f);
      for (int i = 0; i < O; i++)
        for (int c = 2048; c < K; c++)
          q[i * K + c] = (int8_t)(i == O - 1 ? 100 : 1 + i % 61);
      for (int r = 0; r < N; r++)
        for (int c = 2048; c < K; c++) x[r * K + c] = (r + 1) / 32.f;
      auto* dq = dup(q);
      auto* ds = dup(sc);
      auto* dx = dup(x);
      __half *df = nullptr, *dxh = nullptr, *dsc = nullptr;
      uint4* dw = nullptr;
      TCK(hipMalloc(&df, (size_t)O * K * sizeof(__half)));
      TCK(hipMalloc(&dxh, (size_t)N * K * sizeof(__half)));
      TCK(hipMalloc(&dsc, (size_t)O * 32 * sizeof(__half)));
      TCK(hipMalloc(&dw, (size_t)O * (K / 64) * sizeof(uint4)));
      int *db = nullptr, *dc = nullptr, *di = nullptr, *da = nullptr;
      TCK(hipMalloc(&db, N * NC * 4));
      TCK(hipMalloc(&dc, N * 16 * 4));
      TCK(hipMalloc(&di, N * 2048 * 4));
      TCK(hipMalloc(&da, N * 4));
      float *dv = dalloc(N * NC), *dp = dalloc(N * 4 * 2048), *dl = dalloc(N * 2048);
      launch_k_q8_draft_deq_f16(dq, ds, df, O, g_str);
      launch_k_f16_chunk_gather_q2(df, 0, O, K, nullptr, dw, dsc, O, g_str);
      launch_f32_to_f16_v4(dx, dxh, N * K / 4, g_str);
      launch_k_draft_q2_gemv(dw, dsc, dxh, nullptr, N, K, O, dv, db, g_str);
      launch_k_draft_q2_select_top16(dv, db, NC, N, dc, g_str);
      launch_k_draft_q2_rescore_q8(dq, ds, dx, dc, N, dp, g_str);
      launch_k_draft_q2_rescore_out(dp, dc, nullptr, N, dl, di, da, nullptr, g_str);
      TCK(hipStreamSynchronize(g_str));
      std::vector<int> ids(N * 2048), amx(N);
      TCK(hipMemcpy(ids.data(), di, ids.size() * 4, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(amx.data(), da, N * 4, hipMemcpyDeviceToHost));
      auto logits = dget(dl, N * 2048);
      double err = 0.;
      for (int r = 0; r < N; r++) {
        if (ids[r * 2048] != O - 128 || amx[r] != O - 1) err = INFINITY;
        for (int j = 0; j < 2048; j++) {
          const int id = ids[r * 2048 + j];
          if (id < 0 || id >= O) { err = INFINITY; continue; }
          const double ref = (id == O - 1 ? 100 : 1 + id % 61) * (r + 1) / 8.;
          err = std::max(err, fabs(logits[r * 2048 + j] - ref));
        }
      }
      check("draft_q2_q8_tail_n8_exact", err, 0.);
      TCK(hipFree(dq)); TCK(hipFree(ds)); TCK(hipFree(dx)); TCK(hipFree(df));
      TCK(hipFree(dxh)); TCK(hipFree(dsc)); TCK(hipFree(dw)); TCK(hipFree(db));
      TCK(hipFree(dc)); TCK(hipFree(di)); TCK(hipFree(da)); TCK(hipFree(dv));
      TCK(hipFree(dp)); TCK(hipFree(dl));
    }

    // (j) k_ht_gemv_multi_p (P=2,4, HMode=2, 3 matrices) & ht_wmma_pair (distinct ys2)
    {
      constexpr int K = 512, O0 = 512, O1 = 256, O2 = 128, P = 4;
      const int ntx = K / 128;
      auto mk_ht = [&](int O, uint32_t seed) {
        std::vector<uint8_t> c((size_t)(O / 128) * ntx * 8192);
        std::vector<float> su(K), sv(O);
        uint32_t s = seed;
        for (auto& b : c) { s = s * 1664525u + 1013904223u; b = (uint8_t)(s >> 24); }
        for (auto& v : su) { s = s * 1664525u + 1013904223u; v = ((s & 1) ? 1.f : -1.f) * 0.5f; }
        for (auto& v : sv) { s = s * 1664525u + 1013904223u; v = ((s & 1) ? 1.f : -1.f) * 0.05f; }
        WView w{}; w.dtype = 27; w.rows = O; w.cols = K;
        uint8_t* dc = nullptr; TCK(hipMalloc(&dc, c.size()));
        TCK(hipMemcpy(dc, c.data(), c.size(), hipMemcpyHostToDevice));
        w.data = dc; w.suh = dup(su); w.svh = dup(sv);
        return w;
      };
      WView ws[3] = {mk_ht(O0, 11u), mk_ht(O1, 22u), mk_ht(O2, 33u)};
      std::vector<float> hx((size_t)P * K);
      for (auto& v : hx) v = 0.5f * frand();
      float* dx = dup(hx);
      float *yr0 = dalloc(P * O0), *yr1 = dalloc(P * O1), *yr2 = dalloc(P * O2);
      float *ym0 = dalloc(P * O0), *ym1 = dalloc(P * O1), *ym2 = dalloc(P * O2);
      float* const ys[3] = {ym0, ym1, ym2};
      for (int pp : {2, 4}) {
        ht_gemv(ws[0], dx, false, K, yr0, O0, pp, 0, O0);
        ht_gemv(ws[1], dx, false, K, yr1, O1, pp, 0, O1);
        ht_gemv(ws[2], dx, false, K, yr2, O2, pp, 0, O2);
        const bool ok = ht_gemv_multi_p(ws, ys, 3, dx, pp);
        TCK(hipStreamSynchronize(g_str));
        double err = ok ? 0.0 : 1.0;
        const int Os[3] = {O0, O1, O2};
        float* const rps[3] = {yr0, yr1, yr2};
        for (int m = 0; m < 3; m++) {
          auto a = dget(rps[m], pp * Os[m]), b = dget(ys[m], pp * Os[m]);
          for (size_t i = 0; i < a.size(); i++) err = std::max(err, fabs((double)a[i] - (double)b[i]));
        }
        char tag[64];
        snprintf(tag, sizeof tag, "ht_gemv_multi_p%d_vs_single", pp);
        check(tag, err, 2e-3);
      }
      ht_wmma(ws[0], dx, false, K, yr0, O0, P, 0, O0);
      ht_wmma(ws[1], dx, false, K, yr1, O1, P, 0, O1);
      const bool okp = ht_wmma_pair(ws[0], ws[1], dx, false, K, ym0, ym1, O0, P, O1);
      TCK(hipStreamSynchronize(g_str));
      double perr = okp ? 0.0 : 1.0;
      {
        auto a0 = dget(yr0, P * O0), b0 = dget(ym0, P * O0);
        auto a1 = dget(yr1, P * O1), b1 = dget(ym1, P * O1);
        for (size_t i = 0; i < a0.size(); i++) perr = std::max(perr, fabs((double)a0[i] - (double)b0[i]));
        for (size_t i = 0; i < a1.size(); i++) perr = std::max(perr, fabs((double)a1[i] - (double)b1[i]));
      }
      check("ht_wmma_pair_ys2_vs_single", perr, 2e-3);

      // HT (dtype 16): compare every partial wave tile to a guarded
      // two-tile launch. Keep both output strides and split-K identical.
      ws[0].dtype = ws[1].dtype = 16;
      constexpr int ref_rows = 17;
      std::vector<float> act(ref_rows * K);
      for (auto& v : act) v = frand();
      float *input = dup(act), *a0 = dalloc(ref_rows * O0), *a1 = dalloc(ref_rows * O1);
      bool exact = ht_wmma_pair(ws[0], ws[1], input, false, K, a0, a1, O0, ref_rows, O1);
      TCK(hipStreamSynchronize(g_str));
      const auto ref0 = dget(a0, ref_rows * O0), ref1 = dget(a1, ref_rows * O1);
      for (int rows = 1; rows <= 16; rows++) {
        TCK(hipMemsetAsync(a0, 0, ref_rows * O0 * sizeof(float), g_str));
        TCK(hipMemsetAsync(a1, 0, ref_rows * O1 * sizeof(float), g_str));
        exact &= ht_wmma_pair(ws[0], ws[1], input, false, K, a0, a1, O0, rows, O1);
        TCK(hipStreamSynchronize(g_str));
        const auto got0 = dget(a0, (rows + 1) * O0), got1 = dget(a1, (rows + 1) * O1);
        exact &= memcmp(got0.data(), ref0.data(), rows * O0 * sizeof(float)) == 0;
        exact &= memcmp(got1.data(), ref1.data(), rows * O1 * sizeof(float)) == 0;
        for (int i = rows * O0; i < (rows + 1) * O0; i++) exact &= got0[i] == 0.f;
        for (int i = rows * O1; i < (rows + 1) * O1; i++) exact &= got1[i] == 0.f;
      }
      check("ht_wmma_pair_partial_exact", exact ? 0. : 1., 0.);
      TCK(hipFree(input)); TCK(hipFree(a0)); TCK(hipFree(a1));
      for (int m = 0; m < 3; m++) {
        TCK(hipFree((void*)ws[m].data)); TCK(hipFree((void*)ws[m].suh)); TCK(hipFree((void*)ws[m].svh));
      }
      TCK(hipFree(dx)); TCK(hipFree(yr0)); TCK(hipFree(yr1)); TCK(hipFree(yr2));
      TCK(hipFree(ym0)); TCK(hipFree(ym1)); TCK(hipFree(ym2));
    }

    // (k) Single-pass multi-row VHC q8g64 (d=2048, P=20 NPT=2 and P=40 NPT=3)
    //     bit-exact vs chunked P<=14, plus kpt=8 q4cp_gemv_gdx_h16_v2 + topk_wsum.
    {
      constexpr int DD = 2048, R_DN = DD / 8, C_DN = DD * 4, ST_DN = C_DN + (C_DN / 64) * 4;
      constexpr int G_UP = R_DN / 64, ST_UP = R_DN + G_UP * 4;
      constexpr int PMAX_V = 40;
      std::vector<uint8_t> hwd((size_t)R_DN * ST_DN), hwu((size_t)C_DN * ST_UP);
      uint32_t s = 0x51c7beefu;
      auto next_u32 = [&]() { s = s * 1664525u + 1013904223u; return s; };
      auto fill_q8g64 = [&](std::vector<uint8_t>& buf, int R, int C, int ST) {
        for (int r = 0; r < R; r++) {
          uint8_t* rp = buf.data() + (size_t)r * ST;
          for (int c = 0; c < C; c++) rp[c] = (uint8_t)(next_u32() >> 24);
          for (int g = 0; g < C / 64; g++) {
            __half hs = __float2half(0.002f + 0.001f * ((float)(next_u32() & 1023) / 1024.f));
            __half hb = __float2half(-0.1f + 0.2f * ((float)(next_u32() & 1023) / 1024.f));
            memcpy(rp + C + g * 4, &hs, 2);
            memcpy(rp + C + g * 4 + 2, &hb, 2);
          }
        }
      };
      fill_q8g64(hwd, R_DN, C_DN, ST_DN);
      fill_q8g64(hwu, C_DN, R_DN, ST_UP);
      std::vector<uint16_t> hrh((size_t)PMAX_V * C_DN);
      for (auto& v : hrh) v = bf16_bits(0.5f * frand());
      uint8_t *dwd = dup(hwd), *dwu = dup(hwu);
      uint16_t* drh = dup(hrh);
      float *dpart = dalloc((size_t)4 * 48 * R_DN), *dtout = dalloc((size_t)48 * R_DN);
      float *dxo_ref = dalloc((size_t)PMAX_V * DD), *dxo_mp = dalloc((size_t)PMAX_V * DD);
      uint16_t *dx16_ref = nullptr, *dx16_mp = nullptr;
      int* dcnt = nullptr;
      TCK(hipMalloc(&dx16_ref, (size_t)PMAX_V * DD * 2));
      TCK(hipMalloc(&dx16_mp, (size_t)PMAX_V * DD * 2));
      TCK(hipMalloc(&dcnt, 64 * 4));
      TCK(hipMemset(dcnt, 0, 64 * 4));
      for (int pp : {20, 40}) {
        TCK(hipMemset(dxo_ref, 0, (size_t)pp * DD * 4));
        TCK(hipMemset(dxo_mp, 0, (size_t)pp * DD * 4));
        launch_k_vhc_q8g64_d2048_2k(false, pp, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, 0.f, dwd, dwu, drh, dpart, dtout, dcnt,
                                    dxo_ref, dx16_ref, g_str, false);
        launch_k_vhc_q8g64_d2048_2k(false, pp, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, nullptr, 0.f, dwd, dwu, drh, dpart, dtout, dcnt,
                                    dxo_mp, dx16_mp, g_str, true);
        TCK(hipStreamSynchronize(g_str));
        auto a = dget(dxo_ref, pp * DD), b = dget(dxo_mp, pp * DD);
        std::vector<uint16_t> a16((size_t)pp * DD), b16((size_t)pp * DD);
        TCK(hipMemcpy(a16.data(), dx16_ref, a16.size() * 2, hipMemcpyDeviceToHost));
        TCK(hipMemcpy(b16.data(), dx16_mp, b16.size() * 2, hipMemcpyDeviceToHost));
        double err = 0.0, err16 = 0.0;
        for (size_t i = 0; i < a.size(); i++) {
          err = std::max(err, fabs((double)a[i] - (double)b[i]));
          if (a16[i] != b16[i]) err16 = 1.0;
        }
        char tag[64];
        snprintf(tag, sizeof tag, "vhc_q8g64_d2048_mp_p%d_f32", pp);
        check(tag, err, 0.0);
        snprintf(tag, sizeof tag, "vhc_q8g64_d2048_mp_p%d_bf16", pp);
        check(tag, err16, 0.0);
      }
      TCK(hipFree(dwd)); TCK(hipFree(dwu)); TCK(hipFree(drh));
      TCK(hipFree(dpart)); TCK(hipFree(dtout)); TCK(hipFree(dxo_ref));
      TCK(hipFree(dxo_mp)); TCK(hipFree(dx16_ref)); TCK(hipFree(dx16_mp));
      TCK(hipFree(dcnt));

      // kpt=8 grouped down_proj + topk_wsum (Qwen4-35B MTP batch MoE)
      constexpr int B = 4, KPT = 8, E = 16, D = 256, MID = 512;
      const uint64_t sstr = (MID / 32) * 2;
      std::vector<float> hcb(16);
      for (int i = 0; i < 16; i++) hcb[i] = -1.f + (2.f * i) / 15.f;
      std::vector<uint8_t> hcodes((size_t)E * D * (MID / 2));
      std::vector<uint8_t> hscales((size_t)E * D * sstr);
      for (auto& b : hcodes) b = (uint8_t)(next_u32() >> 24);
      for (size_t i = 0; i < (size_t)E * D * (MID / 32); i++) {
        __half hs = __float2half(0.05f + 0.05f * ((float)(next_u32() & 255) / 255.f));
        memcpy(hscales.data() + i * 2, &hs, 2);
      }
      std::vector<float> hxs((size_t)B * KPT * MID), hws((size_t)B * 16, 0.f);
      std::vector<int> hids((size_t)B * 16, 0);
      for (auto& v : hxs) v = 0.5f * frand();
      for (int b = 0; b < B; b++) {
        for (int ki = 0; ki < KPT; ki++) {
          hids[b * 16 + ki] = (b * 3 + ki) % E;
          hws[b * 16 + ki] = 0.1f + 0.02f * ki;
        }
      }
      uint8_t *dc = dup(hcodes), *ds = dup(hscales);
      float *dcb = dup(hcb), *dxs = dup(hxs), *dws = dup(hws);
      int* dids = dup(hids);
      int *dgexp = nullptr, *dgn = nullptr, *dgsl = nullptr, *dng = nullptr;
      TCK(hipMalloc(&dgexp, B * KPT * 4));
      TCK(hipMalloc(&dgn, B * KPT * 4));
      TCK(hipMalloc(&dgsl, B * KPT * kMoeGslStride * 4));
      TCK(hipMalloc(&dng, 4));
      float *dpairs = dalloc((size_t)B * KPT * D), *dout = dalloc((size_t)B * D);
      launch_k_moe_group(1, 1, 1, 128, 0, dids, B, KPT, 16, dgexp, dgn, dgsl, dng, g_str);
      launch_k_q4cp_gemv_gdx_h16_v2((unsigned)(((D + 1) / 2 + 15) / 16), (unsigned)(B * KPT), 1, 512, 0,
                                    dc, ds, dcb, dxs, dpairs, D, MID, sstr, MID, dgexp, dgn, dgsl, dng, g_str, KPT);
      launch_k_topk_wsum((unsigned)((B * D + 255) / 256), 1, 1, 256, 0, dpairs, dws, dout, D, 16, D, B, g_str, KPT);
      TCK(hipStreamSynchronize(g_str));
      auto hout = dget(dout, B * D);
      double merr = 0.0;
      for (int b = 0; b < B; b++) {
        for (int r = 0; r < D; r++) {
          double ref = 0.0;
          for (int ki = 0; ki < KPT; ki++) {
            const int e = hids[b * 16 + ki];
            const uint8_t* rc = hcodes.data() + ((size_t)e * D + r) * (MID / 2);
            const uint8_t* rs = hscales.data() + ((size_t)e * D + r) * sstr;
            const float* xv = hxs.data() + ((size_t)b * KPT + ki) * MID;
            double acc = 0.0;
            for (int gi = 0; gi < MID / 32; gi++) {
              __half hs;
              memcpy(&hs, rs + gi * 2, 2);
              const float sc = __half2float(hs);
              double gsum = 0.0;
              for (int j = 0; j < 16; j++) {
                const uint8_t pk = rc[gi * 16 + j];
                gsum += (double)hcb[pk & 15] * xv[gi * 32 + 2 * j];
                gsum += (double)hcb[pk >> 4] * xv[gi * 32 + 2 * j + 1];
              }
              acc += gsum * sc;
            }
            ref += (double)hws[b * 16 + ki] * acc;
          }
          merr = std::max(merr, fabs((double)hout[b * D + r] - ref));
        }
      }
      check("mtp_moe_batch_kpt8_gdx_wsum", merr, 1e-4);
      TCK(hipFree(dc)); TCK(hipFree(ds)); TCK(hipFree(dcb)); TCK(hipFree(dxs));
      TCK(hipFree(dws)); TCK(hipFree(dids)); TCK(hipFree(dgexp)); TCK(hipFree(dgn));
      TCK(hipFree(dgsl)); TCK(hipFree(dng)); TCK(hipFree(dpairs)); TCK(hipFree(dout));
    }

    // (l) Wave 2/3 batched-verify kernels: bf16_gemv_mr_mp, gdnf_bf16_vseg_pre,
    //     rope_cs_vseg, store_kv_{nvfp4,q8}_vseg, qsa_wmma_vseg_{nvfp4,q8},
    //     index_pool_vseg / index_ring_vseg (all 0-ULP bit-exact vs per-segment).
    {
      auto f2bf_h = [](float f) -> uint16_t {
        uint32_t u;
        memcpy(&u, &f, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return (uint16_t)(u >> 16);
      };
      // 1) bf16_gemv_mr_mp (P=12, 24, 40; f32 and bf16 x) vs chunked bf16_gemv_mr
      constexpr int ROWS = 64, COLS = 2048, PMAX = 40;
      std::vector<uint16_t> hw((size_t)ROWS * COLS), hx16((size_t)PMAX * COLS);
      std::vector<float> hx((size_t)PMAX * COLS);
      for (auto& v : hw) v = f2bf_h(0.5f * frand());
      for (size_t i = 0; i < hx.size(); i++) {
        hx[i] = 0.5f * frand();
        hx16[i] = f2bf_h(hx[i]);
      }
      uint16_t *dw = dup(hw), *dx16 = dup(hx16);
      float *dx = dup(hx), *dy_ref = dalloc((size_t)PMAX * ROWS),
            *dy_mp = dalloc((size_t)PMAX * ROWS);
      for (int pp : {12, 24, 40}) {
        for (int xb : {0, 1}) {
          TCK(hipMemset(dy_ref, 0, (size_t)pp * ROWS * 4));
          TCK(hipMemset(dy_mp, 0, (size_t)pp * ROWS * 4));
          for (int off = 0; off < pp; off += 8) {
            const int pn = std::min(8, pp - off);
            const void* xp = xb ? (const void*)(dx16 + (size_t)off * COLS)
                                : (const void*)(dx + (size_t)off * COLS);
            bf16_gemv_mr_st(pn, xb != 0, dw, xp, dy_ref + (size_t)off * ROWS, ROWS, COLS, COLS,
                            (ROWS + 15) / 16, 256, g_str);
          }
          bf16_gemv_mr_mp_st(pp, xb != 0, dw, xb ? (const void*)dx16 : (const void*)dx, dy_mp,
                             ROWS, COLS, COLS, g_str);
          TCK(hipStreamSynchronize(g_str));
          auto a = dget(dy_ref, pp * ROWS), b = dget(dy_mp, pp * ROWS);
          int diff = memcmp(a.data(), b.data(), a.size() * 4) != 0;
          char tag[64];
          snprintf(tag, sizeof tag, "bf16_gemv_mr_mp_p%d_%s", pp, xb ? "bf16" : "f32");
          check(tag, diff ? 1.0 : 0.0, 0.0);
        }
      }
      TCK(hipFree(dw)); TCK(hipFree(dx16)); TCK(hipFree(dx));
      TCK(hipFree(dy_ref)); TCK(hipFree(dy_mp));

      // 2) k_gdnf_bf16_vseg_pre (nseg=3, R=14, cols=2048, hv=32, nqkv=8192) vs per-segment
      constexpr int NQKV = 8192, HV = 32, D = 2048, NSEG = 3;
      const int Ps[NSEG] = {4, 6, 4};
      const int r0s[NSEG] = {0, 4, 10};
      const int R = 14;
      const size_t grow_rs = (size_t)(NQKV - 2048 + 2 * HV);
      const size_t csnap_rs = (size_t)3 * NQKV;
      std::vector<float> hqkv((size_t)R * NQKV), hcw((size_t)NQKV * 4), hxb((size_t)R * D),
          hal(HV), hdt(HV), hst_init((size_t)NSEG * 3 * NQKV);
      std::vector<uint16_t> haw((size_t)HV * D), hbw((size_t)HV * D);
      for (auto& v : hqkv) v = 0.5f * frand();
      for (auto& v : hcw) v = 0.25f * frand();
      for (auto& v : hxb) v = 0.5f * frand();
      for (auto& v : hal) v = -0.5f * fabsf(frand());
      for (auto& v : hdt) v = 0.5f * frand();
      for (auto& v : hst_init) v = 0.25f * frand();
      for (auto& v : haw) v = f2bf_h(0.25f * frand());
      for (auto& v : hbw) v = f2bf_h(0.25f * frand());
      float *dqkv = dup(hqkv), *dcw = dup(hcw), *dxb = dup(hxb), *dal = dup(hal), *ddt = dup(hdt);
      uint16_t *daw = dup(haw), *dbw = dup(hbw);
      float *dst_ref = dup(hst_init), *dst_vs = dup(hst_init);
      float *dconv_ref = dalloc((size_t)R * NQKV), *dconv_vs = dalloc((size_t)R * NQKV);
      float *dcs_ref = dalloc((size_t)R * csnap_rs), *dcs_vs = dalloc((size_t)R * csnap_rs);
      float *dgr_ref = dalloc((size_t)R * grow_rs), *dgr_vs = dalloc((size_t)R * grow_rs);
      float *dg_ref = dalloc((size_t)R * HV), *dg_vs = dalloc((size_t)R * HV);
      float *db_ref = dalloc((size_t)R * HV), *db_vs = dalloc((size_t)R * HV);
      TCK(hipMemset(dgr_ref, 0, (size_t)R * grow_rs * 4));
      TCK(hipMemset(dgr_vs, 0, (size_t)R * grow_rs * 4));
      const float qs = 1.f / sqrtf(128.f);
      GdnVSegs sg{};
      sg.n = NSEG;
      for (int s = 0; s < NSEG; s++) {
        launch_k_gdnf_bf16_verify_pre_b(
            Ps[s], NQKV, HV, dqkv + (size_t)r0s[s] * NQKV, dcw, dst_ref + (size_t)s * 3 * NQKV,
            dconv_ref + (size_t)r0s[s] * NQKV, dcs_ref + (size_t)r0s[s] * csnap_rs, csnap_rs,
            dgr_ref + (size_t)r0s[s] * grow_rs, grow_rs, qs, daw, dbw, dxb + (size_t)r0s[s] * D, D,
            dg_ref + (size_t)r0s[s] * HV, db_ref + (size_t)r0s[s] * HV, dal, ddt, g_str);
        sg.s[s].convst = dst_vs + (size_t)s * 3 * NQKV;
        sg.s[s].S = nullptr;
        sg.s[s].csnap = dcs_vs + (size_t)r0s[s] * csnap_rs;
        sg.s[s].r0 = r0s[s];
        sg.s[s].P = Ps[s];
        for (int r = 0; r < Ps[s]; r++) sg.rowseg[r0s[s] + r] = (signed char)s;
      }
      launch_k_gdnf_bf16_vseg_pre(NQKV, HV, dqkv, dcw, dconv_vs, sg, csnap_rs, dgr_vs, grow_rs, qs,
                                  daw, dbw, dxb, D, dg_vs, db_vs, dal, ddt, R, g_str);
      TCK(hipStreamSynchronize(g_str));
      auto cmp_bit = [&](const char* name, float* a, float* b, size_t n) {
        auto va = dget(a, n), vb = dget(b, n);
        int bad = memcmp(va.data(), vb.data(), n * 4) != 0;
        check(name, bad ? 1.0 : 0.0, 0.0);
      };
      cmp_bit("gdnf_bf16_vseg_conv", dconv_ref, dconv_vs, (size_t)R * NQKV);
      cmp_bit("gdnf_bf16_vseg_convst", dst_ref, dst_vs, (size_t)NSEG * 3 * NQKV);
      cmp_bit("gdnf_bf16_vseg_csnap", dcs_ref, dcs_vs, (size_t)R * csnap_rs);
      cmp_bit("gdnf_bf16_vseg_grow", dgr_ref, dgr_vs, (size_t)R * grow_rs);
      cmp_bit("gdnf_bf16_vseg_g", dg_ref, dg_vs, (size_t)R * HV);
      cmp_bit("gdnf_bf16_vseg_beta", db_ref, db_vs, (size_t)R * HV);
      TCK(hipFree(dqkv)); TCK(hipFree(dcw)); TCK(hipFree(dxb)); TCK(hipFree(dal));
      TCK(hipFree(ddt)); TCK(hipFree(daw)); TCK(hipFree(dbw)); TCK(hipFree(dst_ref));
      TCK(hipFree(dst_vs)); TCK(hipFree(dconv_ref)); TCK(hipFree(dconv_vs));
      TCK(hipFree(dcs_ref)); TCK(hipFree(dcs_vs)); TCK(hipFree(dgr_ref));
      TCK(hipFree(dgr_vs)); TCK(hipFree(dg_ref)); TCK(hipFree(dg_vs));
      TCK(hipFree(db_ref)); TCK(hipFree(db_vs));

      // 3) rope_cs_vseg + store_kv_{nvfp4,q8}_vseg + qsa_wmma_vseg_{nvfp4,q8} (0-ULP vs per-seg)
      ensure_rope_tab(1e7, 64);
      const int bases[NSEG] = {3, 17, 255};
      const int pages_total = 6;
      std::vector<int> pt0 = {2, 5}, pt1 = {1, 4}, pt2 = {0, 3};
      int *dpt[NSEG] = {dup(pt0), dup(pt1), dup(pt2)};
      QsaVSegs qsg{};
      for (int s = 0; s < NSEG; s++) {
        qsg.s[s] = QsaVSeg{dpt[s], nullptr, bases[s], bases[s], Ps[s], r0s[s]};
        for (int r = 0; r < Ps[s]; r++) {
          qsg.rowseg[r0s[s] + r] = (signed char)s;
          qsg.rowbx[r0s[s] + r] = (signed char)r;
        }
      }
      float2 *dcs_r = nullptr, *dcs_v = nullptr;
      TCK(hipMalloc(&dcs_r, (size_t)R * 32 * sizeof(float2)));
      TCK(hipMalloc(&dcs_v, (size_t)R * 32 * sizeof(float2)));
      for (int s = 0; s < NSEG; s++)
        launch_k_rope_cs((Ps[s] * 32 + 255) / 256, 1, 1, 256, 0, dcs_r + (size_t)r0s[s] * 32,
                         bases[s], Ps[s], nullptr, g_str);
      launch_k_rope_cs_vseg((R * 32 + 255) / 256, 1, 1, 256, 0, dcs_v, qsg, R, g_str);
      TCK(hipStreamSynchronize(g_str));
      cmp_bit("rope_cs_vseg", (float*)dcs_r, (float*)dcs_v, (size_t)R * 64);
      TCK(hipFree(dcs_r)); TCK(hipFree(dcs_v));

      const size_t pool_rows = (size_t)pages_total * KV_PAGE;
      std::vector<float> hk((size_t)R * 512), hv_in((size_t)R * 512), hq_in((size_t)R * 16 * 256);
      for (auto& v : hk) v = 0.5f * frand();
      for (auto& v : hv_in) v = 0.5f * frand();
      for (auto& v : hq_in) v = 0.5f * frand();
      float *dk = dup(hk), *dv = dup(hv_in), *dq_in = dup(hq_in);
      KvNvfp4Block *dkcn_r = nullptr, *dvcn_r = nullptr, *dkcn_v = nullptr, *dvcn_v = nullptr;
      TCK(hipMalloc(&dkcn_r, pool_rows * 32 * sizeof(KvNvfp4Block)));
      TCK(hipMalloc(&dvcn_r, pool_rows * 32 * sizeof(KvNvfp4Block)));
      TCK(hipMalloc(&dkcn_v, pool_rows * 32 * sizeof(KvNvfp4Block)));
      TCK(hipMalloc(&dvcn_v, pool_rows * 32 * sizeof(KvNvfp4Block)));
      TCK(hipMemset(dkcn_r, 0, pool_rows * 32 * sizeof(KvNvfp4Block)));
      TCK(hipMemset(dvcn_r, 0, pool_rows * 32 * sizeof(KvNvfp4Block)));
      TCK(hipMemset(dkcn_v, 0, pool_rows * 32 * sizeof(KvNvfp4Block)));
      TCK(hipMemset(dvcn_v, 0, pool_rows * 32 * sizeof(KvNvfp4Block)));
      for (int s = 0; s < NSEG; s++)
        launch_k_store_kv_nvfp4(Ps[s] * 4, 1, 1, 128, 0, dk + (size_t)r0s[s] * 512,
                                dv + (size_t)r0s[s] * 512, dkcn_r, dvcn_r, Ps[s], bases[s], dpt[s],
                                nullptr, g_str);
      launch_k_store_kv_nvfp4_vseg(R * 4, 1, 1, 128, 0, dk, dv, dkcn_v, dvcn_v, R, qsg, g_str);
      TCK(hipStreamSynchronize(g_str));
      {
        std::vector<uint8_t> a(pool_rows * 32 * sizeof(KvNvfp4Block)), b(a.size());
        TCK(hipMemcpy(a.data(), dkcn_r, a.size(), hipMemcpyDeviceToHost));
        TCK(hipMemcpy(b.data(), dkcn_v, b.size(), hipMemcpyDeviceToHost));
        int bad = memcmp(a.data(), b.data(), a.size()) != 0;
        TCK(hipMemcpy(a.data(), dvcn_r, a.size(), hipMemcpyDeviceToHost));
        TCK(hipMemcpy(b.data(), dvcn_v, b.size(), hipMemcpyDeviceToHost));
        bad |= memcmp(a.data(), b.data(), a.size()) != 0;
        check("store_kv_nvfp4_vseg", bad ? 1.0 : 0.0, 0.0);
      }
      float *do_r = dalloc((size_t)R * 16 * 256), *do_v = dalloc((size_t)R * 16 * 256);
      for (int s = 0; s < NSEG; s++)
        k_qsa_wmma<false, true, true, KvNvfp4Block><<<dim3(Ps[s], 2), 256, 0, g_str>>>(
            dq_in + (size_t)r0s[s] * 16 * 256, dkcn_v, dvcn_v, nullptr,
            do_r + (size_t)r0s[s] * 16 * 256, Ps[s], 256, 2, 16, nullptr, bases[s], bases[s],
            dpt[s]);
      launch_k_qsa_wmma_vseg_nvfp4_v1((unsigned)R, 2, 1, 256, 0, dq_in, dkcn_v, dvcn_v, do_v, 256,
                                      2, 16, qsg, g_str);
      TCK(hipStreamSynchronize(g_str));
      cmp_bit("qsa_wmma_vseg_nvfp4", do_r, do_v, (size_t)R * 16 * 256);
      TCK(hipFree(dkcn_r)); TCK(hipFree(dvcn_r)); TCK(hipFree(dkcn_v)); TCK(hipFree(dvcn_v));

      KvQ8Block *dkcq_r = nullptr, *dvcq_r = nullptr, *dkcq_v = nullptr, *dvcq_v = nullptr;
      TCK(hipMalloc(&dkcq_r, pool_rows * 16 * sizeof(KvQ8Block)));
      TCK(hipMalloc(&dvcq_r, pool_rows * 16 * sizeof(KvQ8Block)));
      TCK(hipMalloc(&dkcq_v, pool_rows * 16 * sizeof(KvQ8Block)));
      TCK(hipMalloc(&dvcq_v, pool_rows * 16 * sizeof(KvQ8Block)));
      TCK(hipMemset(dkcq_r, 0, pool_rows * 16 * sizeof(KvQ8Block)));
      TCK(hipMemset(dvcq_r, 0, pool_rows * 16 * sizeof(KvQ8Block)));
      TCK(hipMemset(dkcq_v, 0, pool_rows * 16 * sizeof(KvQ8Block)));
      TCK(hipMemset(dvcq_v, 0, pool_rows * 16 * sizeof(KvQ8Block)));
      for (int s = 0; s < NSEG; s++)
        launch_k_store_kv_q8(Ps[s] * 4, 1, 1, 128, 0, dk + (size_t)r0s[s] * 512,
                             dv + (size_t)r0s[s] * 512, dkcq_r, dvcq_r, Ps[s], bases[s], dpt[s],
                             nullptr, g_str);
      launch_k_store_kv_q8_vseg(R * 4, 1, 1, 128, 0, dk, dv, dkcq_v, dvcq_v, R, qsg, g_str);
      TCK(hipStreamSynchronize(g_str));
      {
        std::vector<uint8_t> a(pool_rows * 16 * sizeof(KvQ8Block)), b(a.size());
        TCK(hipMemcpy(a.data(), dkcq_r, a.size(), hipMemcpyDeviceToHost));
        TCK(hipMemcpy(b.data(), dkcq_v, b.size(), hipMemcpyDeviceToHost));
        int bad = memcmp(a.data(), b.data(), a.size()) != 0;
        TCK(hipMemcpy(a.data(), dvcq_r, a.size(), hipMemcpyDeviceToHost));
        TCK(hipMemcpy(b.data(), dvcq_v, b.size(), hipMemcpyDeviceToHost));
        bad |= memcmp(a.data(), b.data(), a.size()) != 0;
        check("store_kv_q8_vseg", bad ? 1.0 : 0.0, 0.0);
      }
      for (int s = 0; s < NSEG; s++)
        k_qsa_wmma<false, true, true, KvQ8Block><<<dim3(Ps[s], 2), 256, 0, g_str>>>(
            dq_in + (size_t)r0s[s] * 16 * 256, dkcq_v, dvcq_v, nullptr,
            do_r + (size_t)r0s[s] * 16 * 256, Ps[s], 256, 2, 16, nullptr, bases[s], bases[s],
            dpt[s]);
      launch_k_qsa_wmma_vseg_q8_v1((unsigned)R, 2, 1, 256, 0, dq_in, dkcq_v, dvcq_v, do_v, 256, 2,
                                   16, qsg, g_str);
      TCK(hipStreamSynchronize(g_str));
      cmp_bit("qsa_wmma_vseg_q8", do_r, do_v, (size_t)R * 16 * 256);
      TCK(hipFree(dkcq_r)); TCK(hipFree(dvcq_r)); TCK(hipFree(dkcq_v)); TCK(hipFree(dvcq_v));
      TCK(hipFree(dk)); TCK(hipFree(dv)); TCK(hipFree(dq_in));
      TCK(hipFree(do_r)); TCK(hipFree(do_v));
      for (int s = 0; s < NSEG; s++) TCK(hipFree(dpt[s]));
    }
  }

  // ---- (m) Phase 3 prefill: k_qsa_wmma_zone_u2 + LastZone fused qsa:gate ----
  {
    const int HQ = 16, HKV = 2, DH = 256, QQ = HQ * DH;
    const int FIRST = 2051, NSPARSE = 7;  // odd count + rem 0..3 + multi-zone
    const int P = FIRST + NSPARSE;
    const int NB_MAX = (P + 3) >> 2;
    const int B_ZONE = 256;  // 3 zones over ~514 blocks (incl. empty-zone edge)
    std::vector<float> q((size_t)NSPARSE * QQ);
    std::vector<uint16_t> kb((size_t)P * HKV * DH), vb((size_t)P * HKV * DH);
    std::vector<uint16_t> qg((size_t)NSPARSE * 2 * QQ);
    for (auto& x : q) x = frand();
    for (auto& x : kb) x = bf16_bits(frand());
    for (auto& x : vb) x = bf16_bits(frand());
    for (auto& x : qg) x = bf16_bits(frand());
    std::vector<uint16_t> vct((size_t)NB_MAX * HKV * DH * 4, 0);
    for (int t = 0; t < P; t++)
      for (int h = 0; h < HKV; h++)
        for (int d = 0; d < DH; d++)
          vct[(((size_t)(t / 4) * HKV + h) * DH + d) * 4 + (t & 3)] =
              vb[((size_t)t * HKV + h) * DH + d];
    std::vector<int> sel((size_t)NSPARSE * 512);
    for (int qi = 0; qi < NSPARSE; qi++) {
      const int t_abs = FIRST + qi;
      const int n_avail = (t_abs + 1) / 4;
      std::vector<int> blks(n_avail);
      for (int i = 0; i < n_avail; i++) blks[i] = i;
      // Token 0..1: force all 512 blocks into zones 0..1 (< 512) so last zone has count_b==0
      if (qi < 2) {
        for (int i = 0; i < 512; i++) sel[(size_t)qi * 512 + i] = i;
      } else {
        std::shuffle(blks.begin(), blks.end(), rng);
        blks.resize(512);
        std::sort(blks.begin(), blks.end());
        for (int i = 0; i < 512; i++) sel[(size_t)qi * 512 + i] = blks[i];
      }
    }
    float* dq = dup(q);
    uint16_t *dkc = dup(kb), *dvct = dup(vct), *dqg = dup(qg);
    int* dsel = dup(sel);
    float *dout_u1 = dalloc((size_t)NSPARSE * QQ), *dout_u2 = dalloc((size_t)NSPARSE * QQ);
    uint16_t *dq16 = nullptr, *dbf_ref1 = nullptr, *dbf_fuse1 = nullptr,
             *dbf_ref2 = nullptr, *dbf_fuse2 = nullptr;
    float2* dml = nullptr;
    TCK(hipMalloc(&dq16, (size_t)NSPARSE * QQ * 2));
    TCK(hipMalloc(&dml, (size_t)HKV * NSPARSE * (HQ / HKV) * sizeof(float2)));
    TCK(hipMalloc(&dbf_ref1, (size_t)NSPARSE * QQ * 2));
    TCK(hipMalloc(&dbf_fuse1, (size_t)NSPARSE * QQ * 2));
    TCK(hipMalloc(&dbf_ref2, (size_t)NSPARSE * QQ * 2));
    TCK(hipMalloc(&dbf_fuse2, (size_t)NSPARSE * QQ * 2));
    hipStream_t st = nullptr;
    // 1. Unfused u1 vs unfused u2
    qsa_wmma_zone_st(false, 1, dq, dkc, dvct, dout_u1, dq16, dml, HKV, HQ, dsel,
                     FIRST, NSPARSE, NB_MAX, B_ZONE, nullptr, st, nullptr, nullptr, false);
    qsa_wmma_zone_st(false, 1, dq, dkc, dvct, dout_u2, dq16, dml, HKV, HQ, dsel,
                     FIRST, NSPARSE, NB_MAX, B_ZONE, nullptr, st, nullptr, nullptr, true);
    TCK(hipDeviceSynchronize());
    {
      std::vector<float> o1 = dget(dout_u1, (size_t)NSPARSE * QQ);
      std::vector<float> o2 = dget(dout_u2, (size_t)NSPARSE * QQ);
      double mabs = 0, mratio = 0;
      const double atol = 1e-4, rtol = 1e-3;
      for (size_t i = 0; i < o1.size(); i++) {
        double d = fabs((double)o1[i] - o2[i]);
        mabs = std::max(mabs, d);
        mratio = std::max(mratio, d / (atol + rtol * fabs((double)o1[i])));
      }
      printf("%-28s maxabs=%.3e error/tol=%.3e (atol=%.0e rtol=%.0e)  %s\n",
             "qsa_wmma_zone_u2", mabs, mratio, atol, rtol,
             mratio <= 1.0 ? "PASS" : "FAIL");
      if (mratio > 1.0) fails++;
    }
    // 2. Unfused + k_sigmoid_gate_bf16_v4 vs fused LastZone gate (0-ULP bit-exact!)
    const uint64_t n4 = (uint64_t)NSPARSE * QQ / 4;
    launch_k_sigmoid_gate_bf16_v4_v3((unsigned)((n4 + 255) / 256), 1, 1, 256, 0,
                                     dout_u1, dqg, dbf_ref1, n4, 0, st, QQ);
    launch_k_sigmoid_gate_bf16_v4_v3((unsigned)((n4 + 255) / 256), 1, 1, 256, 0,
                                     dout_u2, dqg, dbf_ref2, n4, 0, st, QQ);
    qsa_wmma_zone_st(false, 1, dq, dkc, dvct, dout_u1, dq16, dml, HKV, HQ, dsel,
                     FIRST, NSPARSE, NB_MAX, B_ZONE, nullptr, st, dqg, dbf_fuse1, false);
    qsa_wmma_zone_st(false, 1, dq, dkc, dvct, dout_u2, dq16, dml, HKV, HQ, dsel,
                     FIRST, NSPARSE, NB_MAX, B_ZONE, nullptr, st, dqg, dbf_fuse2, true);
    TCK(hipDeviceSynchronize());
    {
      std::vector<uint16_t> a((size_t)NSPARSE * QQ), b(a.size());
      TCK(hipMemcpy(a.data(), dbf_ref1, a.size() * 2, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(b.data(), dbf_fuse1, b.size() * 2, hipMemcpyDeviceToHost));
      int bad1 = memcmp(a.data(), b.data(), a.size() * 2) != 0;
      check("qsa_wmma_zone_gate", bad1 ? 1.0 : 0.0, 0.0);
      TCK(hipMemcpy(a.data(), dbf_ref2, a.size() * 2, hipMemcpyDeviceToHost));
      TCK(hipMemcpy(b.data(), dbf_fuse2, b.size() * 2, hipMemcpyDeviceToHost));
      int bad2 = memcmp(a.data(), b.data(), a.size() * 2) != 0;
      check("qsa_wmma_zone_u2_gate", bad2 ? 1.0 : 0.0, 0.0);
    }
    TCK(hipFree(dq)); TCK(hipFree(dkc)); TCK(hipFree(dvct)); TCK(hipFree(dqg));
    TCK(hipFree(dsel)); TCK(hipFree(dout_u1)); TCK(hipFree(dout_u2));
    TCK(hipFree(dq16)); TCK(hipFree(dml));
    TCK(hipFree(dbf_ref1)); TCK(hipFree(dbf_fuse1));
    TCK(hipFree(dbf_ref2)); TCK(hipFree(dbf_fuse2));
  }

  printf(fails ? "== %d FAILURES ==\n" : "== ALL PASS ==\n", fails);
  return fails ? 1 : 0;
}
