// ---------------- config (matches ref.cpp / config.json) --------------------
#include "../../rope.h"

#ifndef QWENOX_ENGINE_KERNELS_H
__device__ double g_rope_tab[64];
__device__ float g_rope_mscale;
#endif  // QWENOX_ENGINE_KERNELS_H

struct Cfg {
  int d = 2560;
  int layers = 48;
  int branches = 4;
  int gdn_hk = 16, gdn_dk = 128;
  int gdn_hv = 48, gdn_dv = 128;
  int gdn_conv = 4;
  int qsa_hq = 24, qsa_dh = 256;
  int qsa_hkv = 2;
  int rotary_dim = 64;
  int gr_rank = 320;
  int experts = 512, topk = 10, moe_mid = 640;
  int shexp_mid = 640;
  int ple_row = 160;
  int ple_layer = 1;
  int ple_heads = 16;
  int full_attn_interval = 4;
  int context_length = 262144;
  float norm_eps = 1e-6f;
  double rope_theta = 1e7;
  RopeConfig rope;
  int vocab = 248320;
  int rb() const { return branches * d; }
  int gdn_qk() const { return gdn_hk * gdn_dk; }
  int gdn_v() const { return gdn_hv * gdn_dv; }
  int gdn_nqkv() const { return 2 * gdn_qk() + gdn_v(); }
  int qsa_q() const { return qsa_hq * qsa_dh; }
  int qsa_qg() const { return 2 * qsa_q(); }
  int qsa_kv() const { return qsa_hkv * qsa_dh; }
  int gdn_row_f() const { return gdn_qk() + gdn_v() + 2 * gdn_hv; }
};
static Cfg g_cfg;

enum class KvType { F32, BF16, F16, Q8, NVFP4 };
static KvType parse_kv_type_env(const char* env_name) {
  const char* e = getenv(env_name);
  if (!e || !*e) return KvType::BF16;
  if (!strcmp(e, "bf16")) return KvType::BF16;
  if (!strcmp(e, "fp16") || !strcmp(e, "f16")) return KvType::F16;
  if (!strcmp(e, "fp32") || !strcmp(e, "f32")) return KvType::F32;
  if (!strcmp(e, "q8") || !strcmp(e, "q8_0")) return KvType::Q8;
  if (!strcmp(e, "nvfp4") || !strcmp(e, "fp4")) return KvType::NVFP4;
  throw std::runtime_error(std::string(env_name) + " must be bf16, fp16, fp32, q8, or nvfp4");
}
static KvType kv_type_env() { return parse_kv_type_env("QWENOX_KV_TYPE"); }
static KvType mtp_kv_type_env() { return parse_kv_type_env("QWENOX_MTP_KV_TYPE"); }

// Native KV formats:
//   Q8:    symmetric int8, 32 consecutive dimensions per group, FP16 scale (544 B/row).
//   NVFP4: E2M1 codebook {0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}, 16 consecutive
//          dimensions per group, independent FP16 block scale (320 B/row, 64B-aligned).
// Every token owns all its scales: appending or rejecting a draft never re-quantizes history.
#ifndef QWENOX_ENGINE_KERNELS_H
struct KvQ8Block {
  __half scale;
  int8_t q[32];
};
static_assert(sizeof(KvQ8Block) == 34, "Q8 KV block layout");
static constexpr size_t KV_Q8_ROW_BYTES = 16 * sizeof(KvQ8Block);
struct KvNvfp4Block {
  __half scale;
  uint8_t q[8];  // lo nibble = elem 2j, hi nibble = elem 2j+1
};
static_assert(sizeof(KvNvfp4Block) == 10, "NVFP4 KV block layout");
static constexpr size_t KV_NVFP4_ROW_BYTES = 32 * sizeof(KvNvfp4Block);
#endif  // QWENOX_ENGINE_KERNELS_H
// One layer's logical BF16 K + transposed V workspace, reused across layers.
// Shared by Q8 and NVFP4; keep this gate synchronized with the Windows arena estimate.
static bool q8_prefill_expand_env() {
  const KvType t = kv_type_env();
  return (t == KvType::Q8 || t == KvType::NVFP4) &&
         !getenv("QWENOX_QSA_DENSE") && !getenv("QWENOX_QSA_LOOP") &&
         !getenv("QWENOX_QSA_GLOBAL_V");
}
static int q8_prefill_min_env() {
  const char* e = getenv("QWENOX_Q8_PREFILL_MIN");
  return e ? std::max(1, atoi(e)) : 256;
}
static size_t kv_format_row_bytes(int format) {
  // Snapshot tags are encodings, not element sizes: 16 distinguishes FP16
  // from BF16 tag 2 (same row size); 32 identifies NVFP4 E2M1 group-16 (320 B/row).
  if (format == 8) return KV_Q8_ROW_BYTES;
  if (format == 32) return KV_NVFP4_ROW_BYTES;
  return (size_t)512 * (format == 16 ? 2 : format);
}
static int g_index_budget = 512;
// Four sorted lists plus a possible causal tail block, padded to a multiple of four.
static int qsa_union_cap() { return 4 * g_index_budget + 4; }
static int g_index_tokens = 2048;
static int g_index_first = 2051;
static int g_index_sparse = 2052;
static hipStream_t g_str = nullptr;  // capture stream during graph build, else default
// D1b: >0 while the GPU is lent out mid-prefill-chunk; during the window only
// light rounds (chunks of at most QWENOX_CONC_RMAX rows) may start on it.
static std::atomic<int> g_borrow_light{0};

static bool is_qsa(int layer) {
  return layer % g_cfg.full_attn_interval == g_cfg.full_attn_interval - 1;
}
// QWENOX_TURN_PROF diagnostics fed by the batched verify (40_model.inc
// prefill_chunk_vseg), printed with the [turnprof] line (51_host_cfg.inc).
static double g_vseg_ple_ms = 0;  // host time in the per-segment PLE gathers
static double g_vseg_pleh_ms = 0;  // PLE gather spawn -> done (batched verify)
static long g_vseg_rows = 0, g_vseg_calls = 0;
static double g_vseg_enq_ms = 0;  // host enqueue time of batched verifies
