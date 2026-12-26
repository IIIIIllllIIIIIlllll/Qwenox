// gguf_map.h — build the engine's (hgn-named) non-expert tensors from a
// llama.cpp GGUF (qwen4exp arch, e.g. Unsloth Qwen3.8-Flash-Next UD-Q4_K_XL)
// plus the optional MTP sidecar (mtp-*-Q8_0.gguf: blk.48.* + blk.48.nextn.*).
//
// The result is a set of synthetic hgn::Tensor records (hgn::Checkpoint::
// add_synthetic) under the exact hgn names, so the loader, wview/gemv/gemm
// and the small-tensor uploads keep working unchanged:
//   * Q4_0 / Q8_0 matrices -> dtype 8 q8g32 planar (lossless repack)
//   * F32 matrices   -> dtype 0 bf16 (router gate, ssm_alpha/beta, shexp gate,
//                        HC inject; also the Q8_0 MTP inject)
//   * F32 vectors    -> dtype 1 f32 (norms, conv1d, A_log, dt_bias)
//   * BF16 indexer q_proj(512)+k_proj(128) -> one bf16 index_qk_proj(640)
//   * PLE config KV arrays -> dtype 4 u64
// Routed experts are NOT built here (read in place by 26_kernels_moe_gguf.inc);
// the PLE n-gram table is a borrowed view (add_ple_table, dtype 11 IQ4_NL or
// dtype 12 Q5_0).
//
// GGUF vs HF/engine transforms (semantics from gufo reference.cpp, MIT;
// numerically verified against hgn):
//   * layout: GGUF ne[0] is the torch last dim -> no transposes.
//   * GDN value heads are "tiled" in GGUF (value head g reads key head g%16)
//     while HF / the engine read key head h/3; engine head h = GGUF head
//     (h%3)*16 + h/3. Applies to the v rows of attn_qkv, attn_gate (z),
//     ssm_alpha/beta, ssm_a, ssm_dt.bias, the v channels of ssm_conv1d and
//     the 128-col head blocks of ssm_out's input. ssm_norm (128) is shared.
//   * ssm_a = -exp(A_log)  ->  A_log = log(-ssm_a).
//   * zero-centred RMSNorm weights are stored with +1 folded in (llama.cpp
//     converter); the engine's k_rmsnorm_zc* want the raw w -> w - 1.
//   * MTP eh_proj [2560][5120] = [embedding cols | hidden cols].
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "gguf.h"
#include "../hgn.h"

namespace gguf_map {

struct Dims {
  uint64_t d = 2560;
  int layers = 48;
  uint64_t branches = 4;
  uint64_t gdn_hk = 16, gdn_dk = 128;
  uint64_t gdn_hv = 48, gdn_dv = 128;
  uint64_t gdn_conv = 4;
  uint64_t qsa_hq = 24, qsa_hkv = 2, qsa_dh = 256;
  uint64_t gr_rank = 320;
  uint64_t shexp_mid = 640;
  uint64_t ple_row = 160;
  int ple_layer = 1;
  uint64_t rb() const { return branches * d; }
  uint64_t gdn_qk() const { return gdn_hk * gdn_dk; }
  uint64_t gdn_v() const { return gdn_hv * gdn_dv; }
  uint64_t gdn_nqkv() const { return 2 * gdn_qk() + gdn_v(); }
  uint64_t qsa_q() const { return qsa_hq * qsa_dh; }
  uint64_t qsa_qg() const { return 2 * qsa_q(); }
  uint64_t qsa_kv() const { return qsa_hkv * qsa_dh; }
};

struct Opts {
  Dims dims;
  bool vperm = true;  // un-tile GDN value heads
  // +1 folded into these GGUF norm kinds (subtract 1 to get the hgn/HF value)
  bool fold_hc = true, fold_qk = true, fold_idx = true, fold_ssm = false,
       fold_ple = true, fold_mtp = true;
  std::function<bool(int)> layer;  // trunk layer filter (empty = all)
  bool globals = true;             // embed / lm_head / output HC / PLE (non-table)
  bool mtp = true;                 // build mtp.* when an MTP file is given
};

using Map = std::vector<uint32_t>;

// Debug/bisect knob: when set, only hgn names it accepts are written (every
// other tensor keeps its hgn record). Each written tensor is individually
// converted to engine order, so any subset is self-consistent.
inline std::function<bool(const std::string&)> g_keep;
inline void put(hgn::Checkpoint& ck, const hgn::Tensor& d, std::vector<uint8_t>&& buf) {
  if (g_keep && !g_keep(d.name)) return;
  ck.add_synthetic(d, std::move(buf));
}

inline uint16_t f2bf(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}

inline void par_for(uint64_t n, const std::function<void(uint64_t, uint64_t)>& f,
                    uint64_t min_per = 4096) {
  unsigned nt = std::thread::hardware_concurrency();
  nt = nt ? std::min(nt, 16u) : 4u;
  if (n < min_per * 2 || nt < 2) { f(0, n); return; }
  nt = (unsigned)std::min<uint64_t>(nt, n / min_per);
  std::vector<std::thread> th;
  for (unsigned i = 0; i < nt; i++)
    th.emplace_back([&, i] { f(n * i / nt, n * (i + 1) / nt); });
  for (auto& t : th) t.join();
}

inline hgn::Tensor desc(const std::string& name, uint32_t dtype,
                        std::initializer_list<uint64_t> dims) {
  hgn::Tensor t;
  t.name = name;
  t.dtype = dtype;
  t.ndims = (uint32_t)dims.size();
  int i = 0;
  for (uint64_t d : dims) t.dims[i++] = d;
  return t;
}

inline void need(bool c, const std::string& what) {
  if (!c) throw std::runtime_error("gguf_map: " + what);
}

// f32 -> f16 bits, round to nearest even (subnormals, overflow -> inf)
inline uint16_t f2h(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u, a = x & 0x7fffffffu;
  if (a >= 0x7f800000u) return (uint16_t)(sign | (a > 0x7f800000u ? 0x7e00u : 0x7c00u));
  if (a >= 0x477ff000u) return (uint16_t)(sign | 0x7c00u);  // rounds to >= 65536
  if (a < 0x38800000u) {                                     // below 2^-14: subnormal / zero
    if (a < 0x33000000u) return (uint16_t)sign;              // below 2^-25 -> 0
    const uint32_t e = a >> 23, m = (a & 0x7fffffu) | 0x800000u, sh = 126 - e;
    uint32_t r = m >> sh;
    const uint32_t rem = m & ((1u << sh) - 1), half = 1u << (sh - 1);
    if (rem > half || (rem == half && (r & 1))) r++;
    return (uint16_t)(sign | r);
  }
  const uint32_t r = a + 0x0fffu + ((a >> 13) & 1u);
  return (uint16_t)(sign | ((r >> 13) - (112u << 10)));
}

// Native dense (engine opt-in, default off here so tools keep q8g32): Q4_K /
// Q5_K / Q6_K / IQ4_XS / IQ4_NL matrices without a column-block map keep their
// GGUF rows (row map applied) as dtype 100 + GGML type instead of the q8g32
// requant (1.3-2.0x the bytes; decode GEMV is bandwidth-bound). The token
// embedding stays q8g32 (gather kernels). Read by 26_kernels_dense_gguf.inc.
inline bool g_native_dense = false;
// Native BF16 dense passthrough (keep GGUF BF16 dense weights as dtype 0
// instead of requantizing to q8g32) is the default. QWENOX_GGUF_NATIVE=1
// enables automatic format selection instead, preserving BF16 only for full-BF16
// models and requantizing it to q8g32 for quantized-expert models (e.g. UD-Q8_K_XL)
// to reduce memory bandwidth and use q8g32_g4 / 1-launch HC/VHC fusion.
inline bool g_native_bf16_dense = false;
inline bool is_bf16_model(const gguf::File& g, int layers) {
  int found = 0;
  for (int l = 0; l < layers; l++) {
    const std::string p = "blk." + std::to_string(l) + ".ffn_";
    const gguf::Tensor* tg = g.find(p + "gate_exps.weight");
    const gguf::Tensor* td = g.find(p + "down_exps.weight");
    if (!tg || !td) continue;
    found++;
    if (tg->type != gguf::BF16 || td->type != gguf::BF16) return false;
  }
  return found > 0;
}
// QWENOX_GGUF_DENSE_Q6=1: dense matrices that would be requantized to q8g32
// go to dtype 24 q6g64 instead (~0.76x the bytes; decode GEMV is
// bandwidth-bound). The token embedding stays q8g32 (gather kernels), MTP
// tensors keep q8g32. Consumed by the hgn v2 q6g64 kernels.
inline bool g_dense_q6 = false;
// QWENOX_GGUF_DENSE_Q4=1|2: dense matrices (except embed_tokens and mtp.*)
// are requantized to dtype 120 (GGUF IQ4_NL, 18 B / 32 = 4.5 bpw, ~0.53x the
// bytes of q8g32) and run on the native 26_kernels_dense_gguf.inc GEMV/WMMA
// kernels. 1 = include lm_head; 2 = keep lm_head at q8g32/q6g64.
inline int g_dense_q4 = 0;
inline bool native_dense_ok(const std::string& name, const gguf::Tensor& t, const Map& blks) {
  if (!g_native_dense || !blks.empty() || name == "embed_tokens.weight") return false;
  if (!(t.type == gguf::Q4_K || t.type == gguf::Q5_K || t.type == gguf::Q6_K ||
        t.type == gguf::IQ4_XS || t.type == gguf::IQ4_NL))
    return false;
  uint32_t be, bb;
  gguf::block_info(t.type, be, bb);
  return be && t.ne[0] % be == 0 && t.row_bytes() % 4 == 0;  // GEMV stages dwords
}

// Any dense matrix -> dtype 24 q6g64: per 64-col group f16 scale + bias,
// W = code * scale + bias, 6-bit codes packed as C/2 B low nibbles + C/4 B
// high-2-bit plane; row stride align16(13 C / 16) (k_q6g64_* decode kernels).
// Encoding mirrors tools/gguf/v2enc.py q6g64_encode: scale candidates
// (hi - lo) / 63 * {1.0 .. 0.85} in f16, least squared error per group.
inline uint64_t q6g64_st(uint64_t C) { return (13 * C / 16 + 15) & ~15ull; }
inline void add_q6(hgn::Checkpoint& ck, const std::string& name, const gguf::Tensor& t,
                   std::initializer_list<uint64_t> dims, const Map& rows = {},
                   const Map& blks = {}) {
  uint32_t be, bb;
  gguf::block_info(t.type, be, bb);
  need(be != 0, name + " <- " + t.name + ": unsupported type " + gguf::type_name(t.type));
  const uint64_t C = t.ne[0], R = t.rows(), nbs = C / 32, rb = t.row_bytes();
  need(C % 32 == 0, name + ": cols not a multiple of 32");
  const uint64_t Ro = rows.empty() ? R : rows.size();
  const uint64_t nbo = blks.empty() ? nbs : blks.size(), Co = nbo * 32;
  need(Co % 64 == 0, name + ": cols not a multiple of 64");
  hgn::Tensor d = desc(name, 24, dims);
  need(d.numel() == Ro * Co, name + ": shape mismatch vs " + t.name);
  for (uint32_t r : rows) need(r < R, name + ": row map out of range");
  for (uint32_t b : blks) need(b < nbs, name + ": block map out of range");
  const uint64_t st = q6g64_st(Co), ng = Co / 64;
  std::vector<uint8_t> buf(Ro * st);
  static const float mults[6] = {1.0f, 0.97f, 0.94f, 0.91f, 0.88f, 0.85f};
  par_for(Ro, [&](uint64_t r0, uint64_t r1) {
    std::vector<float> f(Co);
    for (uint64_t r = r0; r < r1; r++) {
      if (blks.empty()) {
        gguf::dequant_row(t.type, t.data + (uint64_t)(rows.empty() ? r : rows[r]) * rb,
                          f.data(), C);
      } else {
        std::vector<float> tmp(C);
        gguf::dequant_row(t.type, t.data + (uint64_t)(rows.empty() ? r : rows[r]) * rb,
                          tmp.data(), C);
        for (uint64_t b = 0; b < nbo; b++)
          memcpy(f.data() + b * 32, tmp.data() + (uint64_t)blks[b] * 32, 32 * 4);
      }
      uint8_t* out = buf.data() + r * st;
      uint8_t* lo4 = out;                    // [0, Co/2)
      uint8_t* hi2 = out + Co / 2;           // [Co/2, 3Co/4)
      uint8_t* sb = out + 3 * Co / 4;        // ng x (f16 scale, f16 bias)
      for (uint64_t g = 0; g < ng; g++) {
        const float* v = f.data() + g * 64;
        float lo = v[0], hi = v[0];
        for (int j = 1; j < 64; j++) {
          lo = std::min(lo, v[j]);
          hi = std::max(hi, v[j]);
        }
        float best_e = 0;
        uint16_t best_s = 0, best_b = 0;
        uint8_t best_q[64];
        for (float m : mults) {
          const uint16_t sh = f2h((hi - lo) / 63.f * m);
          const uint16_t bh = f2h(lo);
          const float sf = gguf::h2f(sh), bf = gguf::h2f(bh);
          const float inv = sf > 0.f ? 1.f / sf : 0.f;
          float e = 0.f;
          uint8_t q[64];
          for (int j = 0; j < 64; j++) {
            const float c = std::max(0.f, std::min(63.f, std::nearbyint((v[j] - bf) * inv)));
            q[j] = (uint8_t)c;
            const float df = c * sf + bf - v[j];
            e += df * df;
          }
          if (m == mults[0] || e < best_e) {
            best_e = e;
            best_s = sh;
            best_b = bh;
            memcpy(best_q, q, 64);
          }
        }
        for (int j = 0; j < 32; j++)
          lo4[g * 32 + j] = (best_q[2 * j] & 15) | ((best_q[2 * j + 1] & 15) << 4);
        for (int j = 0; j < 16; j++)
          hi2[g * 16 + j] = (uint8_t)((best_q[4 * j] >> 4) | ((best_q[4 * j + 1] >> 4) << 2) |
                                      ((best_q[4 * j + 2] >> 4) << 4) |
                                      ((best_q[4 * j + 3] >> 4) << 6));
        memcpy(sb + g * 4, &best_s, 2);
        memcpy(sb + g * 4 + 2, &best_b, 2);
      }
    }
  }, 256);
  fprintf(stderr, "gguf_map: %s <- %s requantized %s -> q6g64\n", name.c_str(), t.name.c_str(),
          gguf::type_name(t.type));
  put(ck, d, std::move(buf));
}

// Any dense matrix -> dtype 120 (100 + gguf::IQ4_NL): 18 B / 32 elements
// (f16 scale + 16 packed nibble bytes, nonlinear 16-level kvalues_iq4nl).
// Requires Co % 64 == 0 so row_bytes = (Co/32)*18 is 4-byte aligned for
// 26_kernels_dense_gguf.inc GEMV/WMMA and lm_head draft-vocab gather.
inline void add_q4(hgn::Checkpoint& ck, const std::string& name, const gguf::Tensor& t,
                   std::initializer_list<uint64_t> dims, const Map& rows = {},
                   const Map& blks = {}) {
  uint32_t be, bb;
  gguf::block_info(t.type, be, bb);
  need(be != 0, name + " <- " + t.name + ": unsupported type " + gguf::type_name(t.type));
  const uint64_t C = t.ne[0], R = t.rows(), nbs = C / 32, rb = t.row_bytes();
  need(C % 32 == 0, name + ": cols not a multiple of 32");
  const uint64_t Ro = rows.empty() ? R : rows.size();
  const uint64_t nbo = blks.empty() ? nbs : blks.size(), Co = nbo * 32;
  need(Co % 64 == 0, name + ": cols not a multiple of 64");
  hgn::Tensor d = desc(name, 100 + gguf::IQ4_NL, dims);
  need(d.numel() == Ro * Co, name + ": shape mismatch vs " + t.name);
  for (uint32_t r : rows) need(r < R, name + ": row map out of range");
  for (uint32_t b : blks) need(b < nbs, name + ": block map out of range");
  const uint64_t out_rb = nbo * 18;
  std::vector<uint8_t> buf(Ro * out_rb);
  static constexpr float kv[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
                                   1.f,    13.f,   25.f,  38.f,  53.f,  69.f,  89.f,  113.f};
  // 0.5-step LUT over [-128, 128) -> exact nearest IQ4_NL index in O(1).
  static const std::array<uint8_t, 512> q4_lut = [] {
    static constexpr float mid[15] = {-115.5f, -93.5f, -74.0f, -57.0f, -42.0f, -28.5f, -16.0f, -4.5f,
                                      7.0f,    19.0f,  31.5f,  45.5f,  61.0f,  79.0f,  101.0f};
    std::array<uint8_t, 512> lut{};
    for (int i = 0; i < 512; i++) {
      float x = -128.f + (i + 0.25f) * 0.5f;
      uint8_t q = 0;
      while (q < 15 && x > mid[q]) q++;
      lut[i] = q;
    }
    return lut;
  }();
  auto nearest = [&](float x) -> uint8_t {
    int idx = (int)((x + 128.f) * 2.f);
    if (idx < 0) return 0;
    if (idx > 511) return 15;
    return q4_lut[idx];
  };
  par_for(Ro, [&](uint64_t r0, uint64_t r1) {
    std::vector<float> f(t.type == gguf::Q8_0 && blks.empty() ? 0 : Co);
    std::vector<float> tmp;
    if (!blks.empty()) tmp.resize(C);
    for (uint64_t r = r0; r < r1; r++) {
      uint8_t* out = buf.data() + r * out_rb;
      const uint8_t* src_row = t.data + (uint64_t)(rows.empty() ? r : rows[r]) * rb;
      if (t.type == gguf::Q8_0 && blks.empty()) {
        // Fast path: Q8_0 is already 32-element blocks (f16 d + int8 qs[32]).
        for (uint64_t b = 0; b < nbo; b++) {
          const uint8_t* sb = src_row + b * 34;
          uint16_t d0h;
          memcpy(&d0h, sb, 2);
          const float d0 = gguf::h2f(d0h);
          const int8_t* qs = (const int8_t*)(sb + 2);
          uint8_t* blk = out + b * 18;
          int amax = 0, vmax = 0;
          for (int j = 0; j < 32; j++) {
            int av = qs[j] < 0 ? -qs[j] : qs[j];
            if (av > amax) { amax = av; vmax = qs[j]; }
          }
          if (amax == 0 || d0 == 0.f) {
            memset(blk, 0, 18);
            continue;
          }
          float sc = (float)vmax / -127.f;
          float inv = 1.f / sc;
          uint8_t q[32];
          float sum_vk = 0.f, sum_kk = 0.f;
          for (int j = 0; j < 32; j++) {
            q[j] = nearest((float)qs[j] * inv);
            float k = kv[q[j]];
            sum_vk += (float)qs[j] * k;
            sum_kk += k * k;
          }
          const float sc_rel = sum_kk > 0.f ? sum_vk / sum_kk : sc;
          const uint16_t dh = f2h(d0 * sc_rel);
          const float df = gguf::h2f(dh);
          const float inv2 = df != 0.f ? d0 / df : 0.f;
          for (int j = 0; j < 32; j++) q[j] = nearest((float)qs[j] * inv2);
          memcpy(blk, &dh, 2);
          for (int j = 0; j < 16; j++) blk[2 + j] = (uint8_t)(q[j] | (q[j + 16] << 4));
        }
        continue;
      }
      if (blks.empty()) {
        gguf::dequant_row(t.type, src_row, f.data(), C);
      } else {
        gguf::dequant_row(t.type, src_row, tmp.data(), C);
        for (uint64_t b = 0; b < nbo; b++)
          memcpy(f.data() + b * 32, tmp.data() + (uint64_t)blks[b] * 32, 32 * 4);
      }
      for (uint64_t b = 0; b < nbo; b++) {
        const float* v = f.data() + b * 32;
        float amax = 0.f, vmax = 0.f;
        for (int j = 0; j < 32; j++) {
          float av = std::fabs(v[j]);
          if (av > amax) { amax = av; vmax = v[j]; }
        }
        uint8_t* blk = out + b * 18;
        if (amax == 0.f) {
          memset(blk, 0, 18);
          continue;
        }
        float sc = vmax / -127.f;
        float inv = 1.f / sc;
        uint8_t q[32];
        float sum_vk = 0.f, sum_kk = 0.f;
        for (int j = 0; j < 32; j++) {
          q[j] = nearest(v[j] * inv);
          float k = kv[q[j]];
          sum_vk += v[j] * k;
          sum_kk += k * k;
        }
        const uint16_t dh = f2h(sum_kk > 0.f ? sum_vk / sum_kk : sc);
        const float df = gguf::h2f(dh);
        const float inv2 = df != 0.f ? 1.f / df : 0.f;
        for (int j = 0; j < 32; j++) q[j] = nearest(v[j] * inv2);
        memcpy(blk, &dh, 2);
        for (int j = 0; j < 16; j++) blk[2 + j] = (uint8_t)(q[j] | (q[j + 16] << 4));
      }
    }
  }, 32);
  put(ck, d, std::move(buf));
}

// Q8_0 [R][C] -> q8g32 [R'][C'] taking source row rows[r] (identity if empty)
// and source 32-col block blks[b] (identity if empty). Other block types (the
// UD-IQ4_XS lm_head is Q6_K) are dequantized (ggml semantics) and requantized
// per 32: scale = f16(amax / 127), code = round(v / scale) — 8-bit codes on a
// 6-bit source, error <= 1/8 of the source quant step.
inline void add_q8(hgn::Checkpoint& ck, const std::string& name, const gguf::Tensor& t,
                   std::initializer_list<uint64_t> dims, const Map& rows = {},
                   const Map& blks = {}) {
  // Q6 dense opt-in: everything except the token embedding (gather kernels)
  // and the MTP head goes to q6g64 instead of q8g32. Full conversion measured
  // fastest end-to-end (30.46 ms/tok GPU vs 33.84 q8g32 vs 31.5 with the
  // hyper_connection/shared_expert/ple/kv tensors kept on q8g32, gfx1151
  // 2026-11-27): the q6g64 small-shape kernels' standalone-bench deficit
  // (>96 MB cycling) does not reproduce in-situ.
  if (g_dense_q4 > 0 && name != "embed_tokens.weight" && name.rfind("mtp.", 0) != 0 &&
      !(g_dense_q4 == 2 && name == "lm_head.weight")) {
    uint32_t be, bb;
    gguf::block_info(t.type, be, bb);
    const uint64_t Co = (blks.empty() ? t.ne[0] / 32 : blks.size()) * 32;
    if (be != 0 && t.ne[0] % 32 == 0 && Co % 64 == 0) {
      add_q4(ck, name, t, dims, rows, blks);
      return;
    }
  }
  if (g_dense_q6 && name != "embed_tokens.weight" && name.rfind("mtp.", 0) != 0) {
    uint32_t be, bb;
    gguf::block_info(t.type, be, bb);
    const uint64_t Co = (blks.empty() ? t.ne[0] / 32 : blks.size()) * 32;
    if (be != 0 && t.ne[0] % 32 == 0 && Co % 64 == 0) {
      add_q6(ck, name, t, dims, rows, blks);
      return;
    }
  }
  // Native BF16 dense (when g_native_bf16_dense is on and not overridden by q4/q6):
  // keep raw BF16 weights as HGN dtype 0 without q8g32 requantization. Unmapped
  // tensors are zero-copy views into the GGUF mmap; row/block-remapped tensors
  // copy raw 16-bit BF16 entries losslessly.
  if (g_native_bf16_dense && t.type == gguf::BF16) {
    const uint64_t C = t.ne[0], R = t.rows();
    const uint64_t Ro = rows.empty() ? R : rows.size();
    const uint64_t nbs = C / 32;
    const uint64_t nbo = blks.empty() ? nbs : blks.size();
    const uint64_t Co = blks.empty() ? C : nbo * 32;
    if (Co % 8 == 0 && (blks.empty() || C % 32 == 0)) {
      hgn::Tensor d = desc(name, 0, dims);
      need(d.numel() == Ro * Co, name + ": shape mismatch vs " + t.name);
      for (uint32_t r : rows) need(r < R, name + ": row map out of range");
      for (uint32_t b : blks) need(b < nbs, name + ": block map out of range");
      if (rows.empty() && blks.empty()) {
        if (!g_keep || g_keep(d.name)) {
          d.data = t.data;
          d.data_size = t.nbytes;
          ck.add_view(d);
        }
        return;
      }
      const uint64_t rb = C * 2, out_rb = Co * 2;
      std::vector<uint8_t> buf(Ro * out_rb);
      par_for(Ro, [&](uint64_t r0, uint64_t r1) {
        for (uint64_t r = r0; r < r1; r++) {
          const uint8_t* src = t.data + (uint64_t)(rows.empty() ? r : rows[r]) * rb;
          uint8_t* dst = buf.data() + r * out_rb;
          if (blks.empty()) {
            memcpy(dst, src, out_rb);
          } else {
            for (uint64_t b = 0; b < nbo; b++)
              memcpy(dst + b * 64, src + (uint64_t)blks[b] * 64, 64);
          }
        }
      }, 256);
      put(ck, d, std::move(buf));
      return;
    }
  }
  if (native_dense_ok(name, t, blks)) {
    const uint64_t C = t.ne[0], R = t.rows(), rb = t.row_bytes();
    const uint64_t Ro = rows.empty() ? R : rows.size();
    hgn::Tensor d = desc(name, 100 + t.type, dims);
    need(d.numel() == Ro * C, name + ": shape mismatch vs " + t.name);
    for (uint32_t r : rows) need(r < R, name + ": row map out of range");
    std::vector<uint8_t> buf(Ro * rb);
    par_for(Ro, [&](uint64_t r0, uint64_t r1) {
      for (uint64_t r = r0; r < r1; r++)
        memcpy(buf.data() + r * rb, t.data + (uint64_t)(rows.empty() ? r : rows[r]) * rb, rb);
    }, 256);
    put(ck, d, std::move(buf));
    return;
  }
  if (t.type != gguf::Q8_0 && t.type != gguf::Q4_0) {
    uint32_t be, bb;
    gguf::block_info(t.type, be, bb);
    need(be != 0, name + " <- " + t.name + ": unsupported type " + gguf::type_name(t.type));
    const uint64_t C = t.ne[0], R = t.rows(), nbs = C / 32, rb = t.row_bytes();
    need(C % 32 == 0, name + ": cols not a multiple of 32");
    const uint64_t Ro = rows.empty() ? R : rows.size();
    const uint64_t nbo = blks.empty() ? nbs : blks.size(), Co = nbo * 32;
    hgn::Tensor d = desc(name, 8, dims);
    need(d.numel() == Ro * Co, name + ": shape mismatch vs " + t.name);
    for (uint32_t r : rows) need(r < R, name + ": row map out of range");
    for (uint32_t b : blks) need(b < nbs, name + ": block map out of range");
    std::vector<uint8_t> buf(Ro * Co + Ro * nbo * 2);
    int8_t* q = (int8_t*)buf.data();
    uint16_t* s = (uint16_t*)(buf.data() + Ro * Co);
    par_for(Ro, [&](uint64_t r0, uint64_t r1) {
      std::vector<float> f(C);
      for (uint64_t r = r0; r < r1; r++) {
        gguf::dequant_row(t.type, t.data + (uint64_t)(rows.empty() ? r : rows[r]) * rb, f.data(), C);
        for (uint64_t b = 0; b < nbo; b++) {
          const float* v = &f[(blks.empty() ? b : blks[b]) * 32];
          float amax = 0.f;
          for (int j = 0; j < 32; j++) amax = std::max(amax, std::fabs(v[j]));
          const uint16_t sh = f2h(amax / 127.f);
          s[r * nbo + b] = sh;
          const float sc = gguf::h2f(sh);
          const float inv = sc > 0.f ? 1.f / sc : 0.f;
          for (int j = 0; j < 32; j++) {
            const float c = std::nearbyint(v[j] * inv);
            q[r * Co + b * 32 + j] = (int8_t)std::max(-127.f, std::min(127.f, c));
          }
        }
      }
    }, 256);
    fprintf(stderr, "gguf_map: %s <- %s requantized %s -> q8g32\n", name.c_str(), t.name.c_str(),
            gguf::type_name(t.type));
    put(ck, d, std::move(buf));
    return;
  }
  const uint64_t C = t.ne[0], R = t.rows(), nbs = C / 32;
  const uint64_t Ro = rows.empty() ? R : rows.size();
  const uint64_t nbo = blks.empty() ? nbs : blks.size(), Co = nbo * 32;
  hgn::Tensor d = desc(name, 8, dims);
  need(d.numel() == Ro * Co, name + ": shape mismatch vs " + t.name);
  for (uint32_t r : rows) need(r < R, name + ": row map out of range");
  for (uint32_t b : blks) need(b < nbs, name + ": block map out of range");
  std::vector<uint8_t> buf(Ro * Co + Ro * nbo * 2);
  int8_t* q = (int8_t*)buf.data();
  uint16_t* s = (uint16_t*)(buf.data() + Ro * Co);
  const uint64_t block_bytes = t.type == gguf::Q4_0 ? 18 : 34;
  par_for(Ro, [&](uint64_t r0, uint64_t r1) {
    for (uint64_t r = r0; r < r1; r++) {
      const uint8_t* src = t.data + (uint64_t)(rows.empty() ? r : rows[r]) * nbs * block_bytes;
      for (uint64_t b = 0; b < nbo; b++) {
        const uint8_t* bk = src + (uint64_t)(blks.empty() ? b : blks[b]) * block_bytes;
        memcpy(&s[r * nbo + b], bk, 2);
        int8_t* dst = q + r * Co + b * 32;
        if (t.type == gguf::Q4_0) gguf::unpack_q4_0(bk + 2, dst);
        else memcpy(dst, bk + 2, 32);
      }
    }
  }, 256);
  put(ck, d, std::move(buf));
}

// any GGUF type -> f32 [R'][C] with source row map
inline std::vector<float> rows_f32(const gguf::Tensor& t, const Map& rows = {}) {
  const uint64_t C = t.ne[0], R = t.rows(), rb = t.row_bytes();
  const uint64_t Ro = rows.empty() ? R : rows.size();
  for (uint32_t r : rows) need(r < R, t.name + ": row map out of range");
  std::vector<float> out(Ro * C);
  par_for(Ro, [&](uint64_t r0, uint64_t r1) {
    for (uint64_t r = r0; r < r1; r++)
      gguf::dequant_row(t.type, t.data + (uint64_t)(rows.empty() ? r : rows[r]) * rb,
                        &out[r * C], C);
  }, 64);
  return out;
}

inline void add_bf16v(hgn::Checkpoint& ck, const std::string& name, const std::vector<float>& f,
                      std::initializer_list<uint64_t> dims) {
  hgn::Tensor d = desc(name, 0, dims);
  need(d.numel() == f.size(), name + ": bf16 shape mismatch");
  std::vector<uint8_t> buf(f.size() * 2);
  uint16_t* p = (uint16_t*)buf.data();
  for (size_t i = 0; i < f.size(); i++) p[i] = f2bf(f[i]);
  put(ck, d, std::move(buf));
}
inline void add_bf16(hgn::Checkpoint& ck, const std::string& name, const gguf::Tensor& t,
                     std::initializer_list<uint64_t> dims, const Map& rows = {}) {
  add_bf16v(ck, name, rows_f32(t, rows), dims);
}
inline void add_f32v(hgn::Checkpoint& ck, const std::string& name, const std::vector<float>& f,
                     std::initializer_list<uint64_t> dims) {
  hgn::Tensor d = desc(name, 1, dims);
  need(d.numel() == f.size(), name + ": f32 shape mismatch");
  std::vector<uint8_t> buf(f.size() * 4);
  memcpy(buf.data(), f.data(), buf.size());
  put(ck, d, std::move(buf));
}
inline std::vector<float> norm_vec(const gguf::Tensor& t, bool fold) {
  std::vector<float> v = rows_f32(t);
  if (fold)
    for (float& x : v) x -= 1.f;
  return v;
}
inline void add_u64(hgn::Checkpoint& ck, const std::string& name, const gguf::File& g,
                    const std::string& key, size_t n) {
  const gguf::Value* v = g.kv(key);
  need(v && v->is_array && v->ai.size() == n, "KV " + key + " missing or wrong length");
  std::vector<uint8_t> buf(n * 8);
  for (size_t i = 0; i < n; i++) {
    uint64_t x = (uint64_t)v->ai[i];
    memcpy(buf.data() + i * 8, &x, 8);
  }
  put(ck, desc(name, 4, {(uint64_t)n}), std::move(buf));
}

// GDN head/row/channel maps (engine index -> GGUF index)
inline uint32_t vhead(const Opts& o, uint32_t h) {
  if (!o.vperm) return h;
  const uint32_t hk = (uint32_t)o.dims.gdn_hk;
  const uint32_t r = (uint32_t)(o.dims.gdn_hv / o.dims.gdn_hk);
  return (h % r) * hk + h / r;
}
inline Map map_heads(const Opts& o, uint32_t nh, uint32_t hd, uint32_t base_rows) {
  Map m;
  for (uint32_t r = 0; r < base_rows; r++) m.push_back(r);
  for (uint32_t h = 0; h < nh; h++)
    for (uint32_t d = 0; d < hd; d++) m.push_back(base_rows + vhead(o, h) * hd + d);
  return m;
}

// One transformer block. `g`/`bl`: GGUF file + block index; `P`: hgn prefix
// ("layers.7" / "mtp.layers.0").
inline void build_layer(hgn::Checkpoint& ck, const gguf::File& g, int bl, const std::string& P,
                        bool qsa, const Opts& o) {
  const Dims& D = o.dims;
  const std::string B = "blk." + std::to_string(bl) + ".";
  auto G = [&](const std::string& s) -> const gguf::Tensor& { return g.at(B + s); };
  const char* hk[2] = {"attn", "mlp"};
  const char* gk[2] = {"attn", "ffn"};
  for (int i = 0; i < 2; i++) {
    const std::string hp = P + "." + hk[i] + "_hyper_connection.";
    const std::string gp = std::string("hc_") + gk[i] + "_";
    if (const gguf::Tensor* di = g.find(B + gp + "down_inject.weight")) {
      Map mdown((size_t)D.gr_rank), minj((size_t)D.branches);
      for (uint32_t r = 0; r < D.gr_rank; r++) mdown[r] = r;
      for (uint32_t r = 0; r < D.branches; r++) minj[r] = (uint32_t)D.gr_rank + r;
      add_q8(ck, hp + "input_mix_weight_down.weight", *di, {D.gr_rank, D.rb()}, mdown);
      add_bf16(ck, hp + "block_inject_weight.weight", *di, {D.branches, D.rb()}, minj);
    } else {
      add_q8(ck, hp + "input_mix_weight_down.weight", G(gp + "down.weight"), {D.gr_rank, D.rb()});
      add_bf16(ck, hp + "block_inject_weight.weight", G(gp + "inject.weight"), {D.branches, D.rb()});
    }
    add_q8(ck, hp + "input_mix_weight_up.weight", G(gp + "up.weight"), {D.rb(), D.gr_rank});
    add_f32v(ck, hp + "hc_norm.weight", norm_vec(G(gp + "norm.weight"), o.fold_hc), {D.rb()});
  }
  auto keep_nm = [](const std::string& nm) -> bool { return !g_keep || g_keep(nm); };
  add_bf16(ck, P + ".mlp.gate.weight", G("ffn_gate_inp.weight"),
           {(uint64_t)g.kv_i(g.arch() + ".expert_count", 512), D.d});
  add_bf16(ck, P + ".mlp.shared_expert_gate.weight", G("ffn_gate_inp_shexp.weight"), {1, D.d});
  if (keep_nm(P + ".mlp.shared_expert.gate_proj.weight"))
    add_q8(ck, P + ".mlp.shared_expert.gate_proj.weight", G("ffn_gate_shexp.weight"),
           {D.shexp_mid, D.d});
  if (keep_nm(P + ".mlp.shared_expert.up_proj.weight"))
    add_q8(ck, P + ".mlp.shared_expert.up_proj.weight", G("ffn_up_shexp.weight"),
           {D.shexp_mid, D.d});
  if (keep_nm(P + ".mlp.shared_expert.down_proj.weight"))
    add_q8(ck, P + ".mlp.shared_expert.down_proj.weight", G("ffn_down_shexp.weight"),
           {D.d, D.shexp_mid});
  if (qsa) {
    const std::string A = P + ".self_attn.";
    if (keep_nm(A + "q_proj.weight"))
      add_q8(ck, A + "q_proj.weight", G("attn_q.weight"), {D.qsa_qg(), D.d});
    if (keep_nm(A + "k_proj.weight"))
      add_q8(ck, A + "k_proj.weight", G("attn_k.weight"), {D.qsa_kv(), D.d});
    if (keep_nm(A + "v_proj.weight"))
      add_q8(ck, A + "v_proj.weight", G("attn_v.weight"), {D.qsa_kv(), D.d});
    if (keep_nm(A + "o_proj.weight"))
      add_q8(ck, A + "o_proj.weight", G("attn_output.weight"), {D.d, D.qsa_q()});
    add_f32v(ck, A + "q_norm.weight", norm_vec(G("attn_q_norm.weight"), o.fold_qk), {D.qsa_dh});
    add_f32v(ck, A + "k_norm.weight", norm_vec(G("attn_k_norm.weight"), o.fold_qk), {D.qsa_dh});
    if (keep_nm(A + "indexer.index_qk_proj.weight")) {
      std::vector<float> iq = rows_f32(G("indexer.q_proj.weight"));
      std::vector<float> ik = rows_f32(G("indexer.k_proj.weight"));
      need(iq.size() == 512 * D.d && ik.size() == 128 * D.d, B + "indexer shapes");
      iq.insert(iq.end(), ik.begin(), ik.end());
      add_bf16v(ck, A + "indexer.index_qk_proj.weight", iq, {640, D.d});
    }
    add_f32v(ck, A + "indexer.q_layernorm.weight", norm_vec(G("indexer.q_norm.weight"), o.fold_idx),
             {128});
    add_f32v(ck, A + "indexer.k_layernorm.weight", norm_vec(G("indexer.k_norm.weight"), o.fold_idx),
             {128});
    return;
  }
  const std::string L = P + ".linear_attn.";
  const uint32_t hv = (uint32_t)D.gdn_hv, dv = (uint32_t)D.gdn_dv;
  const Map mqkv = map_heads(o, hv, dv, (uint32_t)(2 * D.gdn_qk()));  // q | k | v
  const Map mz = map_heads(o, hv, dv, 0);
  const Map mhv = map_heads(o, hv, 1, 0);
  Map mout;  // ssm_out input cols: hv heads x (dv/32) Q8_0 blocks
  const uint32_t bph = dv / 32;
  for (uint32_t h = 0; h < hv; h++)
    for (uint32_t j = 0; j < bph; j++) mout.push_back(vhead(o, h) * bph + j);
  if (keep_nm(L + "in_proj_qkv.weight") || keep_nm(L + "in_proj_z.weight")) {
    if (const gguf::Tensor* qkvg = g.find(B + "attn_qkv_gate.weight")) {
      Map mz_m;
      mz_m.reserve(mz.size());
      for (uint32_t r : mz) mz_m.push_back((uint32_t)D.gdn_nqkv() + r);
      if (keep_nm(L + "in_proj_qkv.weight"))
        add_q8(ck, L + "in_proj_qkv.weight", *qkvg, {D.gdn_nqkv(), D.d}, mqkv);
      if (keep_nm(L + "in_proj_z.weight"))
        add_q8(ck, L + "in_proj_z.weight", *qkvg, {D.gdn_v(), D.d}, mz_m);
    } else {
      if (keep_nm(L + "in_proj_qkv.weight"))
        add_q8(ck, L + "in_proj_qkv.weight", G("attn_qkv.weight"), {D.gdn_nqkv(), D.d}, mqkv);
      if (keep_nm(L + "in_proj_z.weight"))
        add_q8(ck, L + "in_proj_z.weight", G("attn_gate.weight"), {D.gdn_v(), D.d}, mz);
    }
  }
  if (const gguf::Tensor* ba = g.find(B + "ssm_beta_alpha.weight")) {
    // Merged layout: [beta (hv rows) | alpha (hv rows)]
    Map malpha;
    malpha.reserve(mhv.size());
    for (uint32_t r : mhv) malpha.push_back(hv + r);
    add_bf16(ck, L + "in_proj_a.weight", *ba, {D.gdn_hv, D.d}, malpha);
    add_bf16(ck, L + "in_proj_b.weight", *ba, {D.gdn_hv, D.d}, mhv);
  } else {
    add_bf16(ck, L + "in_proj_a.weight", G("ssm_alpha.weight"), {D.gdn_hv, D.d}, mhv);
    add_bf16(ck, L + "in_proj_b.weight", G("ssm_beta.weight"), {D.gdn_hv, D.d}, mhv);
  }
  if (keep_nm(L + "out_proj.weight"))
    add_q8(ck, L + "out_proj.weight", G("ssm_out.weight"), {D.d, D.gdn_v()}, {}, mout);
  add_f32v(ck, L + "conv1d.weight", rows_f32(G("ssm_conv1d.weight"), mqkv),
           {D.gdn_nqkv(), 1, D.gdn_conv});
  std::vector<float> a = rows_f32(G("ssm_a")), dt = rows_f32(G("ssm_dt.bias"));
  need(a.size() == D.gdn_hv && dt.size() == D.gdn_hv, B + "ssm_a/dt shapes");
  std::vector<float> alog(hv), dtb(hv);
  for (uint32_t h = 0; h < hv; h++) {
    alog[h] = logf(-a[vhead(o, h)]);
    dtb[h] = dt[vhead(o, h)];
  }
  add_f32v(ck, L + "A_log", alog, {D.gdn_hv});
  add_f32v(ck, L + "dt_bias", dtb, {D.gdn_hv});
  add_f32v(ck, L + "norm.weight", norm_vec(G("ssm_norm.weight"), o.fold_ssm), {D.gdn_dv});
}

// Standalone MTP sidecar GGUF -> synthetic mtp.* tensors in `ck`.
inline size_t build_mtp(hgn::Checkpoint& ck, const gguf::File& m,
                        const Opts& o = Opts()) {
  const Dims& D = o.dims;
  const size_t n0 = ck.synthetic_count();
  int bl = (int)D.layers;
  if (!m.find("blk." + std::to_string(bl) + ".nextn.eh_proj.weight"))
    bl = (int)m.kv_i(m.arch() + ".block_count", D.layers + 1) - 1;
  const std::string N = "blk." + std::to_string(bl) + ".nextn.";
  const gguf::Tensor& eh = m.at(N + "eh_proj.weight");
  need(eh.ne[0] == 2 * D.d && eh.ne[1] == D.d, "eh_proj shape");
  const uint32_t nb = (uint32_t)(D.d / 32);
  Map le, lh;
  for (uint32_t b = 0; b < nb; b++) le.push_back(b), lh.push_back(nb + b);
  add_q8(ck, "mtp.fc_embedding.weight", eh, {D.d, D.d}, {}, le);
  add_q8(ck, "mtp.fc_hidden.weight", eh, {D.d, D.d}, {}, lh);
  add_f32v(ck, "mtp.pre_fc_norm_embedding.weight", norm_vec(m.at(N + "enorm.weight"), o.fold_mtp),
           {D.d});
  add_f32v(ck, "mtp.pre_fc_norm_hidden.weight", norm_vec(m.at(N + "hnorm.weight"), o.fold_mtp),
           {D.rb()});
  add_q8(ck, "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
         m.at(N + "hc_head_down.weight"), {D.gr_rank, D.rb()});
  add_q8(ck, "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
         m.at(N + "hc_head_up.weight"), {D.rb(), D.gr_rank});
  add_f32v(ck, "mtp.hyper_connection_mixer.hc_norm.weight",
           norm_vec(m.at(N + "hc_head_norm.weight"), o.fold_hc), {D.rb()});
  build_layer(ck, m, bl, "mtp.layers.0", true, o);
  return ck.synthetic_count() - n0;
}

// Main GGUF (+ optional MTP sidecar) -> synthetic tensors in `ck`.
// Returns the number of tensors written (new or overriding hgn records).
inline size_t build(hgn::Checkpoint& ck, const gguf::File& g, const gguf::File* mtp,
                    const Opts& o = Opts()) {
  const Dims& D = o.dims;
  const size_t n0 = ck.synthetic_count();
  const std::string arch = g.arch();
  int nl = (int)g.kv_i(arch + ".block_count", D.layers);
  while (nl > 0 && g.find("blk." + std::to_string(nl - 1) + ".nextn.eh_proj.weight") != nullptr)
    nl--;
  need(arch == "qwen4exp", "unexpected arch '" + arch + "'");
  for (int l = 0; l < nl && l < D.layers; l++) {
    if (o.layer && !o.layer(l)) continue;
    build_layer(ck, g, l, "layers." + std::to_string(l), l % 4 == 3, o);
  }
  if (o.globals) {
    add_q8(ck, "embed_tokens.weight", g.at("token_embd.weight"),
           {g.at("token_embd.weight").rows(), D.d});
    if (!g_keep || g_keep("lm_head.weight"))
      add_q8(ck, "lm_head.weight", g.at("output.weight"), {g.at("output.weight").rows(), D.d});
    add_q8(ck, "hyper_connection_mixer.input_mix_weight_down.weight", g.at("output_hc_down.weight"),
           {D.gr_rank, D.rb()});
    add_q8(ck, "hyper_connection_mixer.input_mix_weight_up.weight", g.at("output_hc_up.weight"),
           {D.rb(), D.gr_rank});
    add_f32v(ck, "hyper_connection_mixer.hc_norm.weight",
             norm_vec(g.at("output_hc_norm.weight"), o.fold_hc), {D.rb()});
    const std::string E = "layers." + std::to_string(D.ple_layer) + ".ple.";
    const std::string BP = "blk." + std::to_string(D.ple_layer) + ".";
    add_q8(ck, E + "key_proj.weight", g.at(BP + "ple_key.weight"), {D.rb(), D.d});
    add_q8(ck, E + "value_proj.weight", g.at(BP + "ple_value.weight"), {D.d, D.d});
    add_f32v(ck, E + "conv1d.weight", rows_f32(g.at(BP + "ple_conv1d.weight")), {D.rb(), 1, 4});
    add_f32v(ck, E + "norm_conv.weight", norm_vec(g.at(BP + "ple_norm_conv.weight"), o.fold_ple),
             {D.rb()});
    add_f32v(ck, E + "norm_key.weight", norm_vec(g.at(BP + "ple_norm_key.weight"), o.fold_ple),
             {D.rb()});
    add_f32v(ck, E + "norm_query.weight",
             norm_vec(g.at(BP + "ple_norm_query.weight"), o.fold_ple), {D.rb()});
    add_u64(ck, E + "ple_embedding.layer_multipliers", g, arch + ".ple.layer_multipliers", 3);
    add_u64(ck, E + "ple_embedding.ngram_heads_offsets", g, arch + ".ple.head_offsets", 16);
    add_u64(ck, E + "ple_embedding.ngram_heads_vocab_sizes", g, arch + ".ple.head_vocab_sizes", 16);
  }
  if (mtp && o.mtp) build_mtp(ck, *mtp, o);
  return ck.synthetic_count() - n0;
}

// Qwenox-specific GGUF extension: the file itself carries HGN-compatible i4r
// routed-expert payloads and f16 rotation sidecars. Expose them as borrowed
// hgn::Tensor views so the normal arena, v2_init, wview and MoE paths are shared
// with an external HGN patch. The gguf::File must outlive the checkpoint views.
inline bool has_i4r(const gguf::File& g) {
  return g.kv_i("qwenox.i4r.version", 0) != 0;
}
inline size_t build_i4r(hgn::Checkpoint& ck, const gguf::File& g) {
  const int version = (int)g.kv_i("qwenox.i4r.version", 0);
  if (!version) return 0;
  need(version == 1, "unsupported qwenox.i4r.version " + std::to_string(version));
  const int layers = (int)g.kv_i("qwenox.i4r.layers", 0);
  const int experts = (int)g.kv_i("qwenox.i4r.experts", 0);
  need(layers > 0 && experts > 0, "missing qwenox.i4r.layers/experts");
  const size_t n0 = ck.synthetic_count();
  std::unordered_set<std::string> weights, added;
  auto add_sidecar = [&](const std::string& name, uint64_t want) {
    if (added.count(name)) return;
    need(!ck.find(name), "embedded i4r sidecar conflicts with an overlay: " + name);
    const gguf::Tensor& s = g.at(name);
    need(s.type == gguf::F16 && s.nd == 1 && s.ne[0] == want && s.nbytes == want * 2,
         "embedded i4r sidecar shape/type: " + name);
    hgn::Tensor d = desc(name, 2, {want});
    d.data = s.data;
    d.data_size = s.nbytes;
    ck.add_view(d);
    added.insert(name);
  };
  for (const auto& item : g.tensors()) {
    const gguf::Tensor& t = item.second;
    if (t.type != gguf::QWENOX_I4R) continue;
    const std::string& name = t.name;
    need(t.nd == 3 && name.rfind("layers.", 0) == 0,
         "embedded i4r weight shape/name: " + name);
    const size_t pos = name.find(".mlp.experts.");
    need(pos != std::string::npos, "embedded i4r weight name: " + name);
    const std::string role = name.substr(pos + 13);
    need(role == "gate_up_proj.weight" || role == "down_proj.weight",
         "embedded i4r expert role: " + name);
    size_t consumed = 0;
    const int layer = std::stoi(name.substr(7, pos - 7), &consumed);
    need(consumed == pos - 7 && layer >= 0 && layer < layers,
         "embedded i4r layer: " + name);
    const uint64_t K = t.ne[0], O = t.ne[1], E = t.ne[2];
    need(E == (uint64_t)experts && K % 128 == 0 && O % 128 == 0,
         "embedded i4r weight grid: " + name);
    need(t.nbytes == t.numel() / 128 * 66, "embedded i4r payload size: " + name);
    need(!ck.find(name), "embedded i4r weights conflict with an external patch: " + name);
    hgn::Tensor d = desc(name, 23, {E, O, K});
    d.data = t.data;
    d.data_size = t.nbytes;
    ck.add_view(d);
    weights.insert(name);

    std::string base = name.substr(0, name.size() - 7);  // strip .weight
    if (const gguf::Tensor* in = g.find(base + ".suh")) {
      (void)in;
      add_sidecar(base + ".suh", K);
    } else {
      const size_t dot = base.rfind('.');
      need(dot != std::string::npos, "embedded i4r input sidecar: " + name);
      add_sidecar(base.substr(0, dot) + ".su", K);
    }
    add_sidecar(base + ".svh", O);
  }
  need((int)weights.size() == layers * 2, "embedded i4r layer/role coverage");
  for (int l = 0; l < layers; l++) {
    const std::string p = "layers." + std::to_string(l) + ".mlp.experts.";
    need(weights.count(p + "gate_up_proj.weight") && weights.count(p + "down_proj.weight"),
         "embedded i4r missing expert role at layer " + std::to_string(l));
  }
  return ck.synthetic_count() - n0;
}

// Qwenox-specific GGUF extension for native Trellis-4 (ht4r, HGN dtype 26):
// supports embedded 3D routed experts and/or 2D dense + lm_head weights with
// their f16 rotation sidecars. Exposed as zero-copy hgn::Tensor views.
inline bool has_ht4r(const gguf::File& g) {
  return g.kv_i("qwenox.ht4r.version", 0) != 0;
}
inline bool has_ht4r_experts(const gguf::File& g) {
  return has_ht4r(g) && g.kv_i("qwenox.ht4r.layers", 0) > 0 && g.kv_i("qwenox.ht4r.experts", 0) > 0;
}
inline bool has_ht4r_mtp(const gguf::File& g) {
  return has_ht4r(g) && g.kv_i("qwenox.ht4r.mtp", 0) > 0;
}
inline size_t build_ht4r(hgn::Checkpoint& ck, const gguf::File& g) {
  const int version = (int)g.kv_i("qwenox.ht4r.version", 0);
  if (!version) return 0;
  need(version == 1, "unsupported qwenox.ht4r.version " + std::to_string(version));
  const int layers = (int)g.kv_i("qwenox.ht4r.layers", 0);
  const int experts = (int)g.kv_i("qwenox.ht4r.experts", 0);
  const int dense_want = (int)g.kv_i("qwenox.ht4r.dense", 0);
  const int mtp_want = (int)g.kv_i("qwenox.ht4r.mtp", 0);
  need((layers > 0 && experts > 0) || dense_want > 0 || mtp_want > 0,
       "qwenox.ht4r metadata specifies neither experts nor dense tensors");
  const size_t n0 = ck.synthetic_count();
  std::unordered_set<std::string> exp_weights, mtp_weights, added;
  int dense_found = 0;
  auto add_sidecar = [&](const std::string& name, std::initializer_list<uint64_t> dims) {
    if (added.count(name)) return;
    need(!ck.find(name), "embedded ht4r sidecar conflicts with an overlay: " + name);
    const gguf::Tensor& s = g.at(name);
    uint64_t want = 1;
    for (uint64_t d : dims) want *= d;
    need(s.type == gguf::F16 && s.numel() == want && s.nbytes == want * 2,
         "embedded ht4r sidecar shape/type: " + name);
    hgn::Tensor d = desc(name, 2, dims);
    d.data = s.data;
    d.data_size = s.nbytes;
    ck.add_view(d);
    added.insert(name);
  };
  for (const auto& item : g.tensors()) {
    const gguf::Tensor& t = item.second;
    if (t.type != gguf::QWENOX_HT4R) continue;
    const std::string& name = t.name;
    need(name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0,
         "embedded ht4r weight name: " + name);
    need(!ck.find(name), "embedded ht4r weights conflict with an external patch: " + name);
    const std::string base = name.substr(0, name.size() - 7);
    if (t.nd == 3) {
      const bool is_mtp = name.rfind("mtp.layers.0.mlp.experts.", 0) == 0;
      const size_t pos = name.find(".mlp.experts.");
      need(pos != std::string::npos, "embedded ht4r 3D weight name: " + name);
      const std::string role = name.substr(pos + 13);
      need(role == "gate_up_proj.weight" || role == "down_proj.weight",
           "embedded ht4r expert role: " + name);
      if (is_mtp) {
        need(mtp_want > 0 && experts > 0, "embedded ht4r 3D MTP weight unexpected: " + name);
      } else {
        need(layers > 0 && experts > 0 && name.rfind("layers.", 0) == 0,
             "embedded ht4r 3D weight unexpected: " + name);
        size_t consumed = 0;
        const int layer = std::stoi(name.substr(7, pos - 7), &consumed);
        need(consumed == pos - 7 && layer >= 0 && layer < layers,
             "embedded ht4r layer: " + name);
      }
      const uint64_t K = t.ne[0], O = t.ne[1], E = t.ne[2];
      need(E == (uint64_t)experts && K % 128 == 0 && O % 128 == 0,
           "embedded ht4r weight grid: " + name);
      need(t.nbytes == t.numel() / 2, "embedded ht4r payload size: " + name);
      hgn::Tensor d = desc(name, 26, {E, O, K});
      d.data = t.data;
      d.data_size = t.nbytes;
      ck.add_view(d);
      if (is_mtp) mtp_weights.insert(name);
      else exp_weights.insert(name);
      if (g.find(base + ".suh")) {
        add_sidecar(base + ".suh", {E, K});
      } else {
        const size_t dot = base.rfind('.');
        need(dot != std::string::npos, "embedded ht4r input sidecar: " + name);
        add_sidecar(base.substr(0, dot) + ".su", {K});
      }
      add_sidecar(base + ".svh", {E, O});
    } else if (t.nd == 2) {
      const uint64_t K = t.ne[0], O = t.ne[1];
      need(K % 128 == 0 && O % 128 == 0, "embedded ht4r 2D weight grid: " + name);
      need(t.nbytes == t.numel() / 2, "embedded ht4r 2D payload size: " + name);
      hgn::Tensor d = desc(name, 26, {O, K});
      d.data = t.data;
      d.data_size = t.nbytes;
      ck.add_view(d);
      add_sidecar(base + ".suh", {K});
      add_sidecar(base + ".svh", {O});
      dense_found++;
    } else {
      need(false, "embedded ht4r unsupported rank: " + name);
    }
  }
  if (layers > 0 && experts > 0) {
    need((int)exp_weights.size() == layers * 2, "embedded ht4r expert layer/role coverage");
    for (int l = 0; l < layers; l++) {
      const std::string p = "layers." + std::to_string(l) + ".mlp.experts.";
      need(exp_weights.count(p + "gate_up_proj.weight") && exp_weights.count(p + "down_proj.weight"),
           "embedded ht4r missing expert role at layer " + std::to_string(l));
    }
  }
  if (mtp_want > 0) {
    need(mtp_weights.count("mtp.layers.0.mlp.experts.gate_up_proj.weight") &&
             mtp_weights.count("mtp.layers.0.mlp.experts.down_proj.weight"),
         "embedded ht4r missing MTP expert role");
  }
  if (dense_want > 0) need(dense_found == dense_want, "embedded ht4r dense tensor count mismatch");
  return ck.synthetic_count() - n0;
}

// PLE n-gram table: per_layer_token_embd.weight (BF16 / IQ4_NL / Q5_0 / Q8_0
// [rows][ple_row]) as a zero-copy dtype 0 (BF16) / dtype 11 (IQ4_NL) /
// dtype 12 (Q5_0) / dtype 13 (Q8_0) view of the mmap; the engine streams rows
// from it (40_model.inc ple_rows*, 10_ple_io.inc).
inline void add_ple_table(hgn::Checkpoint& ck, const gguf::File& g, uint64_t ple_row = 160) {
  const std::string name = "layers.1.ple.ngram_embedding.weight";
  if (g_keep && !g_keep(name)) return;
  const gguf::Tensor& t = g.at("per_layer_token_embd.weight");
  if (t.type == gguf::BF16) {
    need(t.ne[0] == ple_row && t.rows() % 128 == 0,
         "per_layer_token_embd: expected BF16 [128*R][" + std::to_string(ple_row) + "]");
    hgn::Tensor d = desc(name, 0, {128, t.rows() / 128, ple_row});
    d.data = t.data;
    d.data_size = t.nbytes;
    ck.add_view(d);
    return;
  }
  need(t.ne[0] == ple_row &&
           (t.type == gguf::IQ4_NL || t.type == gguf::Q5_0 || t.type == gguf::Q8_0),
       "per_layer_token_embd: expected BF16, IQ4_NL, Q5_0, or Q8_0 [rows][" +
           std::to_string(ple_row) + "]");
  const uint64_t expect_rb =
      t.type == gguf::IQ4_NL ? ple_row / 32 * 18
      : t.type == gguf::Q5_0 ? ple_row / 32 * 22
                             : ple_row / 32 * 34;
  need(t.row_bytes() == expect_rb, "per_layer_token_embd: row size mismatch");
  const uint32_t dt = t.type == gguf::IQ4_NL ? 11 : (t.type == gguf::Q5_0 ? 12 : 13);
  hgn::Tensor d = desc(name, dt, {t.rows(), ple_row});
  d.data = t.data;
  d.data_size = t.nbytes;
  ck.add_view(d);
}

// External standalone PLE table (QWENOX_GGUF_PLE=<path>): a GGUF holding
// per_layer_token_embd.weight on its own, either BF16 [rows][ple_row] or
// IQ4_NL/Q5_0/Q8_0 like the built-in table.
inline void add_ple_table_file(hgn::Checkpoint& ck, const gguf::File& g, uint64_t ple_row = 160) {
  add_ple_table(ck, g, ple_row);
}

// mmproj GGUF (general.architecture clip, projector qwen3vl_merger, e.g.
// mmproj-BF16.gguf) -> the vision tower's hgn names (visual.*), all bf16
// (dtype 0) like the hgn vision file; 31_vision.inc then loads it unchanged.
// Only the Conv3d patch embed needs a transform: the converter split it into
// its two temporal slices v.patch_embd.weight / .weight.1 (each torch
// [1152][3][16][16]); the engine wants [1152][3*2*16*16], column
// c*512 + t*256 + y*16 + x. The F32 tensors (biases, norms, patch/pos embed)
// were upcast from bf16 sources, so bf16 is lossless
// (tools/g3_vision_check.cpp: bit-exact vs the hgn vision file).
inline size_t build_vision(hgn::Checkpoint& ck, const gguf::File& g) {
  const size_t n0 = ck.synthetic_count();
  need(g.arch() == "clip" && g.kv_s("clip.projector_type") == "qwen3vl_merger",
       "mmproj: expected a clip / qwen3vl_merger GGUF");
  const int nb = (int)g.kv_i("clip.vision.block_count", 0);
  const uint64_t H = (uint64_t)g.kv_i("clip.vision.embedding_length", 0);
  const uint64_t F = (uint64_t)g.kv_i("clip.vision.feed_forward_length", 0);
  const uint64_t O = (uint64_t)g.kv_i("clip.vision.projection_dim", 0);
  need(nb == 27 && H == 1152 && F == 4304 && (O == 2560 || O == 2048),
       "mmproj: unexpected vision dims");
  const uint64_t M = 4 * H;  // 2x2 spatial merge
  auto mat = [&](const std::string& n, const std::string& gn, uint64_t r, uint64_t c) {
    const gguf::Tensor& t = g.at(gn);
    need(t.ne[0] == c && t.rows() == r, n + " <- " + gn + ": shape");
    add_bf16(ck, n, t, {r, c});
  };
  auto vec = [&](const std::string& n, const std::string& gn, uint64_t c) {
    const gguf::Tensor& t = g.at(gn);
    need(t.numel() == c, n + " <- " + gn + ": shape");
    add_bf16(ck, n, t, {c});
  };
  {
    const gguf::Tensor& t0 = g.at("v.patch_embd.weight");
    const gguf::Tensor& t1 = g.at("v.patch_embd.weight.1");
    need(t0.ne[0] == 16 && t0.ne[1] == 16 && t0.ne[2] == 3 && t0.ne[3] == H &&
             t1.numel() == t0.numel(),
         "v.patch_embd: shape");
    const std::vector<float> a = rows_f32(t0), b = rows_f32(t1);
    std::vector<float> w(H * 1536);
    for (uint64_t o = 0; o < H; o++)
      for (uint64_t c = 0; c < 3; c++)
        for (uint64_t t = 0; t < 2; t++)
          memcpy(&w[o * 1536 + c * 512 + t * 256], &(t ? b : a)[(o * 3 + c) * 256],
                 256 * sizeof(float));
    add_bf16v(ck, "visual.patch_embed.proj.weight", w, {H, 1536});
  }
  vec("visual.patch_embed.proj.bias", "v.patch_embd.bias", H);
  mat("visual.pos_embed.weight", "v.position_embd.weight", 2304, H);
  for (int i = 0; i < nb; i++) {
    const std::string P = "visual.blocks." + std::to_string(i) + ".";
    const std::string B = "v.blk." + std::to_string(i) + ".";
    mat(P + "attn.qkv.weight", B + "attn_qkv.weight", 3 * H, H);
    vec(P + "attn.qkv.bias", B + "attn_qkv.bias", 3 * H);
    mat(P + "attn.proj.weight", B + "attn_out.weight", H, H);
    vec(P + "attn.proj.bias", B + "attn_out.bias", H);
    mat(P + "mlp.linear_fc1.weight", B + "ffn_up.weight", F, H);
    vec(P + "mlp.linear_fc1.bias", B + "ffn_up.bias", F);
    mat(P + "mlp.linear_fc2.weight", B + "ffn_down.weight", H, F);
    vec(P + "mlp.linear_fc2.bias", B + "ffn_down.bias", H);
    vec(P + "norm1.weight", B + "ln1.weight", H);
    vec(P + "norm1.bias", B + "ln1.bias", H);
    vec(P + "norm2.weight", B + "ln2.weight", H);
    vec(P + "norm2.bias", B + "ln2.bias", H);
  }
  vec("visual.merger.norm.weight", "v.post_ln.weight", H);
  vec("visual.merger.norm.bias", "v.post_ln.bias", H);
  mat("visual.merger.linear_fc1.weight", "mm.0.weight", M, M);
  vec("visual.merger.linear_fc1.bias", "mm.0.bias", M);
  mat("visual.merger.linear_fc2.weight", "mm.2.weight", O, M);
  vec("visual.merger.linear_fc2.bias", "mm.2.bias", O);
  return ck.synthetic_count() - n0;
}

}  // namespace gguf_map
