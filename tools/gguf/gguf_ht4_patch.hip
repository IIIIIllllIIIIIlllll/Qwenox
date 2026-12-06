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
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
  std::string gguf_path, out_path;
  uint64_t seed = 20261207;
  int max_layers = -1;
  bool verify = false;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--gguf" && i + 1 < argc) gguf_path = argv[++i];
    else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
    else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
    else if (a == "--layers" && i + 1 < argc) max_layers = std::stoi(argv[++i]);
    else if (a == "--verify") verify = true;
    else {
      fprintf(stderr, "Usage: %s --gguf <shard1.gguf> --out <out.hgn> [--seed S] [--layers N] [--verify]\n",
              argv[0]);
      return 2;
    }
  }
  if (gguf_path.empty() || out_path.empty()) {
    fprintf(stderr, "Missing --gguf or --out\n");
    return 2;
  }

  gguf::File gf(gguf_path);
  const std::string arch = gf.arch();
  const int n_mtp = (int)gf.kv_i(arch + ".nextn_predict_layers", 0);
  const int total_blocks = (int)gf.kv_i(arch + ".block_count", 0);
  const int trunk_layers = total_blocks - n_mtp;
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

  fprintf(stderr,
          "[ht4r] source=%s arch=%s layers=%d/%d E=%d D=%d M=%d (dtype=%u, L=14 1024-state GPU Viterbi)\n",
          gguf_path.c_str(), arch.c_str(), n_layers, trunk_layers, E, D, M, kDtypeHt4r);

  // Build HGN1 record table layout upfront
  std::vector<RecSpec> recs;
  recs.reserve((size_t)n_layers * 6);
  const uint64_t recs_off = sizeof(hgn::Header);
  const uint64_t data_off_base = align64(recs_off + (uint64_t)n_layers * 6 * sizeof(hgn::Record));
  uint64_t cur_off = data_off_base;

  auto add_rec = [&](const std::string& nm, uint32_t dt, std::initializer_list<uint64_t> ds,
                     uint64_t nbytes) {
    RecSpec r{};
    r.name = nm;
    r.dtype = dt;
    r.ndims = (uint32_t)ds.size();
    int idx = 0;
    for (uint64_t v : ds) r.dims[idx++] = v;
    r.data_offset = cur_off;
    r.data_size = nbytes;
    cur_off = align64(cur_off + nbytes);
    recs.push_back(r);
  };

  for (int l = 0; l < n_layers; l++) {
    std::string lp = "layers." + std::to_string(l) + ".mlp.experts.";
    add_rec(lp + "su", 2, {(uint64_t)D}, (uint64_t)D * 2);
    add_rec(lp + "gate_up_proj.svh", 2, {(uint64_t)E, (uint64_t)(2 * M)}, (uint64_t)E * 2 * M * 2);
    add_rec(lp + "gate_up_proj.weight", kDtypeHt4r, {(uint64_t)E, (uint64_t)(2 * M), (uint64_t)D},
            (uint64_t)E * (2 * M) * D / 2);
    add_rec(lp + "down_proj.suh", 2, {(uint64_t)E, (uint64_t)M}, (uint64_t)E * M * 2);
    add_rec(lp + "down_proj.svh", 2, {(uint64_t)E, (uint64_t)D}, (uint64_t)E * D * 2);
    add_rec(lp + "down_proj.weight", kDtypeHt4r, {(uint64_t)E, (uint64_t)D, (uint64_t)M},
            (uint64_t)E * D * M / 2);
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

  std::vector<float> h_rings_gu((size_t)chunk_e * gu_rings_per_e * 256);
  std::vector<float> h_rings_dn((size_t)chunk_e * dn_rings_per_e * 256);
  std::vector<uint32_t> out_gu, out_dn;

  double total_gu_ref2 = 0, total_gu_err2 = 0;
  double total_dn_ref2 = 0, total_dn_err2 = 0;

  for (int l = 0; l < n_layers; l++) {
    auto tl0 = std::chrono::steady_clock::now();
    std::string bp = "blk." + std::to_string(l) + ".";
    const auto& tg = gf.at(bp + "ffn_gate_exps.weight");
    const auto& tu = gf.at(bp + "ffn_up_exps.weight");
    const auto& td = gf.at(bp + "ffn_down_exps.weight");

    // Deterministic Rademacher sidecars per layer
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

    const RecSpec& r_su = recs[(size_t)l * 6 + 0];
    const RecSpec& r_gusv = recs[(size_t)l * 6 + 1];
    const RecSpec& r_guw = recs[(size_t)l * 6 + 2];
    const RecSpec& r_dsu = recs[(size_t)l * 6 + 3];
    const RecSpec& r_dsv = recs[(size_t)l * 6 + 4];
    const RecSpec& r_dnw = recs[(size_t)l * 6 + 5];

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
          for (int c = 0; c < D; c++) s2 += (double)row[c] * row[c];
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
          for (int c = 0; c < M; c++) s2 += (double)row[c] * row[c];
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

  fclose(fout);
  if (rename(tmp_path.c_str(), out_path.c_str()) != 0) {
    perror("rename");
    return 1;
  }
  double tot_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_all).count();
  fprintf(stderr, "done: %s (%llu bytes, %.2f GiB) in %.1fs\n", out_path.c_str(),
          (unsigned long long)file_size, file_size / 1073741824.0, tot_s);
  if (verify) {
    fprintf(stderr, "verify summary: gate_up SQNR=%.2f dB (relL2=%.2f%%), down SQNR=%.2f dB (relL2=%.2f%%)\n",
            10.0 * log10(total_gu_ref2 / total_gu_err2),
            100.0 * sqrt(total_gu_err2 / total_gu_ref2),
            10.0 * log10(total_dn_ref2 / total_dn_err2),
            100.0 * sqrt(total_dn_err2 / total_dn_ref2));
  }
  return 0;
}
