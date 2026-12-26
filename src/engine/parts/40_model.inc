#include "../penalty_state.h"
#include "../prefill_watch.h"
#ifdef _WIN32
#include <psapi.h>
#endif

static void prefill_report(const prefill_watch::State& s, prefill_watch::Ms idle, bool fatal,
                           int hip_error = 0, int query_layer = -1) {
  long long avail = -1, rss = -1;
#ifdef _WIN32
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) avail = (long long)(ms.ullAvailPhys >> 20);
  PROCESS_MEMORY_COUNTERS pm{};
  if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pm, sizeof(pm)))
    rss = (long long)(pm.WorkingSetSize >> 20);
#else
  uint64_t resident = 0, locked = 0;
  memstats_proc(&resident, &locked);
  rss = (long long)(resident >> 20);
  std::ifstream mem("/proc/meminfo");
  std::string key;
  while (mem >> key) {
    if (key == "MemAvailable:") {
      long long kb;
      if (mem >> kb) avail = kb / 1024;
      break;
    }
  }
#endif
  const int next = s.done + 1 < s.layers ? s.done + 1 : -1;
  char msg[512];
  snprintf(msg, sizeof(msg),
           "[prefill-watch] %s req=%lld slot=%d base=%d P=%d layers=%d done=%d next=%d "
           "kind=%s stage=%s idle_ms=%lld cancel=%d hip_error=%d query_layer=%d "
           "avail_mib=%lld rss_mib=%lld",
           hip_error ? "query-error" : fatal ? "timeout" : "stall",
           s.req, s.slot, s.base, s.rows, s.layers, s.done, next,
           next < 0 ? "tail" : is_qsa(next) ? "qsa" : "gdn", s.stage,
           (long long)idle.count(), (int)s.cancelled, hip_error, query_layer, avail, rss);
  fprintf(stderr, "%s %s\n", log_ts(), msg);
  fflush(stderr);
  crashdiag::note("%s", msg);
  if (!fatal) return;
  crashdiag::report_fatal("prefill-watch", msg);
  // A stuck runtime cannot safely unwind slots or run HIP exit handlers.
  const int code = hip_error ? 1 : engine_net::kPrefillStallExit;
#ifdef _WIN32
  TerminateProcess(GetCurrentProcess(), code);
#endif
  std::_Exit(code);
}

#ifndef MOE_KC
#define MOE_KC 32
#endif
#ifndef FD_CT_DN
#ifdef QWENOX_MOE_DOWN_CT256
#define FD_CT_DN 256
#else
#define FD_CT_DN MOE_CT
#endif
#endif

// Concurrent serve (QWENOX_PARALLEL > 1): thrown by kv_reserve / kv_cow when the
// shared KV pool cannot back this sequence's rows (the later request loses),
// and by the serve yield hook when another request aborted this one. Always
// raised before any device write of the step, so the slot can simply reset.
struct KvOverflow : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// 客户端断连/取消打断 prompt 预填（prefill_batch 分段循环检查本次调用的 cancel——
// 与 yield_point 同一个"只有持久槽位状态存活"的安全点）。抛点前已写入的 KV 页
// 属于槽位持久状态，serve 的 catch 走槽位 reset 回收，与 KvOverflow 相同。
// decode/spec 路径不 armed 它：verify 批次有回合本地状态，中途抛会破坏回滚语义，
// 那边的取消仍走 emit/cancel 标志的回合边界回滚。
struct ReqCancelled : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// k_cut_copy_f32x4 lives in parts/wrappers_moe_misc.inc.

#ifdef _WIN32
// QWENOX_WIN_KICK (default on): submit the null stream's queued kernels now
// instead of at the next sync / 256th command (no direct dispatch on Windows).
// Only outside capture.
static inline void win_kick() {
  static const bool on = [] {
    const char* e = getenv("QWENOX_WIN_KICK");
    return !(e && !strcmp(e, "0"));
  }();
  if (!on || g_str != nullptr) return;
  hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(nullptr, &st) != hipSuccess || st != hipStreamCaptureStatusNone) {
    (void)hipGetLastError();
    return;
  }
  // An event record is a marker: the queue thread submits everything queued
  // before it. (hipStreamQuery also submits but can stall ~0.4 ms per call.)
  static hipEvent_t ev = [] {
    hipEvent_t e = nullptr;
    if (hipEventCreateWithFlags(&e, hipEventDisableTiming) != hipSuccess) e = nullptr;
    return e;
  }();
  if (ev) (void)hipEventRecord(ev, nullptr);
}
static inline int win_kick_stride() {
  static const int s = [] {
    const char* e = getenv("QWENOX_WIN_KICK_LAYERS");
    return e ? atoi(e) : 1;
  }();
  return s;
}
#else
static inline void win_kick() {}
static inline int win_kick_stride() { return 0; }
#endif

struct GpuModel {
  const Checkpoint& ckpt;
  bool ple_on = true;
  int maxctx;
  int maxbatch;  // prefill chunk size: batch buffers are allocated at
                 // maxbatch_cap (maxbatch + tail-merge slack)
  int maxbatch_cap;
  int pos = 0;
  NgramMod ngram;
  NgramMod jx_ngram{3};  // 联合起草的短窗表（QWENOX_JOINT_N；halogen PLD 的 N=3）
  // Adaptive ngram verify chunk rows, shared by both chain loops. Per slot
  // and reset per request (ng_reset, 10-12): a value carried over from other
  // requests (or concurrent peers) changes this request's round structure,
  // so the same seed would not reproduce. 0 = re-parse QWENOX_NGRAM_CHUNK.
  int ng_cs = 0;
  bool ng_cs_fixed = false;
  bool ng_legacy = false;  // QWENOX_NGRAM_CHUNK=0: legacy single-pass verify
  void ng_chunk_init() {
    if (ng_cs) return;
    const char* e = getenv("QWENOX_NGRAM_CHUNK");
    const int v = e ? atoi(e) : -1;
    ng_legacy = v == 0;
    ng_cs_fixed = v > 0;
    ng_cs = ng_cs_fixed ? std::max(1, std::min(64, v)) : 16;
  }
  // Adaptive ngram gate (chain drafters): the ngram leg only pays on
  // repetitive content. Track the draft-token accept ratio with an EMA over
  // ngram rounds, close the leg for 32 rounds, then probe again. Like ng_cs
  // it is per slot and reset per request, so a request's output depends only
  // on its own prompt/seed (not on what ran before or alongside it).
  // QWENOX_NGRAM_GATE=0 pins the leg open.
  struct NgGate {
    double ema = 1.0;  // decayed draft-token accept ratio (starts optimistic)
    int cd = 0;        // rounds the leg stays closed (probes when it hits 0)
    int rounds = 0;
    bool last_full = false;  // previous ngram round committed its whole draft
    static bool disabled() {
      static const int v = [] {
        const char* e = getenv("QWENOX_NGRAM_GATE");
        return e ? atoi(e) : 1;
      }();
      return v == 0;
    }
    bool open() {
      if (disabled()) return true;
      if (cd > 0) { --cd; return false; }
      return true;
    }
    // A probe round measures the content with a short capped draft; a good
    // result reopens the leg to full-length drafts on the next round.
    bool probing() const { return !disabled() && rounds >= 4 && ema < 0.7; }
    // QWENOX_NGRAM_SAMPLE_CAP=N (sampled requests, chain-sample; default 0 =
    // off): until an ngram round commits its whole draft, cap the next draft
    // at N tokens. A sampled ngram round costs checkpoint + verify + replay +
    // sync whatever the draft length (Windows 10-16: ~115 ms capped at 8 vs
    // ~135 ms for 64 at depth 0, ~130 vs ~215 ms at 64K; an MTP round is
    // ~61 ms), so the cap only trims part of it and gives up long accepts on
    // repetitive text — A/B (code + prose, 0/64K) was within noise.
    static int sample_cap() {
      static const int v = [] {
        const char* e = getenv("QWENOX_NGRAM_SAMPLE_CAP");
        return e ? std::max(0, std::min(64, atoi(e))) : 0;
      }();
      return v;
    }
    void update(int keep, int proposed) {
      ++rounds;
      last_full = keep >= proposed;
      ema += ((double)keep / std::max(1, proposed) - ema) * 0.25;
      if (rounds >= 4 && ema < 0.7 && cd == 0) cd = 32;
    }
  };
  NgGate ng_gate;
  // Request start (serve): fresh gate, chunk level and joint-draft history.
  void ng_reset() {
    ng_gate = NgGate{};
    ng_cs = 0;
    // The short-window table is slot-local too: reusing a slot must not let
    // an earlier request change this request's proposals or sampling stream.
    jx_ngram.reset();
    pld_ctl_.reset();
  }

  // device state
  float *d_R, *d_Rhat, *d_x, *d_y, *d_emb;
  float *d_t320, *d_G, *d_w4;
  float *d_qkv, *d_g48, *d_beta48, *d_z;  // GDN scratch (z also used by QSA gate)
  float* d_S = nullptr;                   // (gdn_layers, 48, 128, 128)
  uint16_t* d_S_bf16 = nullptr;           // optional BF16 mirror (QWENOX_GDN_STATE_BF16=1)
  bool s_bf16_valid = false;              // true while d_S_bf16 holds the live decode state
  float* d_convst = nullptr;              // (gdn_layers, 3, 10240)
  float* d_convw = nullptr;               // (gdn_layers, 10240, 4) fp32
  float *d_Alog, *d_dtbias;               // (gdn_layers, 48)
  float* d_gdnnorm = nullptr;             // (gdn_layers, 128)
  float *d_kc = nullptr, *d_vc = nullptr;  // (qsa_layers, maxctx, 512), FP32 mode
  KvQ8Block *d_kcq = nullptr, *d_vcq = nullptr;        // packed Q8, 16 blocks/row
  KvNvfp4Block *d_kcn = nullptr, *d_vcn = nullptr;     // packed NVFP4, 32 blocks/row
  uint16_t *d_kcb = nullptr, *d_vcb = nullptr;  // 16-bit KV storage (BF16 / FP16 bits)
  uint16_t *d_vcbt = nullptr;  // optional BF16 V cache: [block][kvh][dim][slot]
  uint16_t *d_q8pk = nullptr, *d_q8pvt = nullptr;  // one-layer prefill scratch
  float *d_qg, *d_qs, *d_gs, *d_kb, *d_vb, *d_attn;
  float *d_pacc = nullptr, *d_pml = nullptr;  // QSA decode flash-decoding partials
  float *d_iproj = nullptr, *d_iq = nullptr, *d_ik = nullptr;
  float *d_iraw = nullptr, *d_inorm = nullptr, *d_iscores = nullptr;
  float* d_iw = nullptr;
  // C1 f16 indexer: f16 twins of d_iq / d_ik / d_ikg（RNE 自同一份 fp32 值），
  // 打分走 k_index_scores_wmma16<false>，score 复用 d_iscores 内存按 f16 存，
  // select 走 ST=__half 变体。原型（logs/c1_f16_proto1.log）：重合率
  // 0.99886-0.99992 ≥ 0.995 门，x1.93-2.00 vs t64。QWENOX_INDEX_F16=0 退出；
  // 其余 index 旧开关（OLDSEL/SCORE64=0/SEL2P=0）任一出现即整路回 fp32。
  uint16_t *d_iqh = nullptr, *d_ikh = nullptr, *d_ikgh = nullptr;
  bool index_f16() const {
    return d_iqh != nullptr;
  }
  // 8-bit (q8_128) indexer: SoA int8[128] + fp32 scale per 4-token block.
  // Replaces both FP32 d_ik and FP16 d_ikh when active (QWENOX_INDEX_Q8=0 opts out).
  // Decode/verify use sudot4 (4x less bandwidth than FP32); prefill uses iu8 WMMA.
  int8_t *d_iq8 = nullptr, *d_ik8 = nullptr, *d_ikg8 = nullptr;
  float *d_iqs = nullptr, *d_iks = nullptr, *d_ikgs = nullptr;
  bool index_q8() const {
    return d_iq8 != nullptr;
  }
  // Block ranking is sensitive to projection rounding; retain FP32 here.
  // aggr 10-05: bf16 indexer projection by default (the fp32 SGEMM ran at
  // ~2.4 TFLOPS: 264 ms per 16K chunk; bf16 gemm path 16K +2.6%, ids equal).
  // QWENOX_INDEX_F32=1 (or QWENOX_INDEX_BF16=0) restores the fp32 projection.
  bool index_f32 = getenv("QWENOX_INDEX_F32") != nullptr || env_zero("QWENOX_INDEX_BF16");
  bool index_fused2 = true;
  bool index_stream_select = true;
  // Fused-path fast kernels (09_kernels_index.inc), bit-exact, default on:
  // QWENOX_INDEX_SCORE64=0 -> old k_index_scores_tiled; QWENOX_INDEX_SEL2P=0 ->
  // old selector for n > 8192.
  bool index_score64 = !env_zero("QWENOX_INDEX_SCORE64");
  bool index_sel2p = !env_zero("QWENOX_INDEX_SEL2P");
  bool index_fast = !env_zero("QWENOX_INDEX_FAST");
  static bool env_zero(const char* k) {
    const char* v = getenv(k);
    return v && v[0] == '0' && v[1] == 0;
  }
  // Windows decode switches default ON (2026-11-28 decision: measured +5.6%
  // MTP throughput, acceptance-neutral on Windows; Linux stays opt-in because
  // the same switches cost acceptance there). Set the var to 0 to opt out.
  static bool win_default_on(const char* k) {
#ifdef _WIN32
    return !env_zero(k);
#else
    const char* v = getenv(k);
    return v && v[0] != 0 && v[0] != '0';
#endif
  }
  // ---- dense dequant look-ahead (dpf, 10-14) ----------------------------------
  // Prefill GEMMs read the dense weights as bf16. gemm_wbf16 used to dequantize
  // each weight into d_wbf16 right before its GEMM, serialized on g_str (a
  // per-chunk fixed cost: 15.7 us/tok at chunk 4096, 7.9 at 8192). dpf
  // dequantizes the whole of layer l+1 on a side stream into one of two slots
  // while layer l computes; gemm_wbf16 then returns the slot copy. Same
  // dequant kernels and bytes -> bit-identical. Events: side waits dpf_free_[s]
  // (g_str past the slot's previous layer) before writing slot s; g_str waits
  // dpf_ready_[s] before the layer that reads it. QWENOX_DEQ_AHEAD=0 = off.
  const uint16_t* wpre_override_ = nullptr;  // one-shot gemm_wbf16 result
  bool se_merge_active_ = false;
  // Shared expert gate + up as ONE N=1280 GEMM into the [P][1280] gate|up
  // layout k_silu_mul_g reads (10-14). Only where gemm() would run both N=640
  // halves on the same k_gemm_wmma 128x128 tile (P >= 1024): per-column K
  // order is tile-independent, so gate/up/hid are bit-identical to the two
  // calls. Weights: the two bf16 halves must be adjacent (dpf slot, or both
  // dequantized into d_wbf16). QWENOX_SE_MERGE=0 = two GEMMs.
  bool se_gate_up_merged(const WView& g, const WView& u, int P, bool out_bf16 = false) {
    static const bool on = !env_zero("QWENOX_SE_MERGE") &&
                           !getenv("QWENOX_GEMM_RB") && !getenv("QWENOX_GEMM_D9_OLD");
    const uint64_t mid = (uint64_t)g_cfg.shexp_mid, dd = (uint64_t)g_cfg.d;
    if (!on || P < 1024 || g.dtype == 0 || g.dtype != u.dtype || g.rows != mid ||
        u.rows != mid || g.cols != dd || u.cols != dd ||
        !((dd == 2560 && mid == 640) || (dd == 2048 && mid == 512)))
      return false;
    const size_t half = (size_t)mid * dd;
    const uint16_t* gp = dpf_lookup(g);
    if (gp) {
      if (dpf_lookup(u) != gp + half) return false;
    } else {
      dpf_deq(g, d_wbf16, g_str);
      dpf_deq(u, d_wbf16 + half, g_str);
      gp = d_wbf16;
    }
    WView m = g;
    m.rows = 2 * mid;
    wpre_override_ = gp;
    se_merge_active_ = true;
    gemm(m, d_xb, d_guvb, P, 0, nullptr, out_bf16 ? reinterpret_cast<uint16_t*>(d_guvb) : nullptr);
    se_merge_active_ = false;
    wpre_override_ = nullptr;
    return true;
  }
  struct DpfW {
    WView w;
    size_t off;  // bytes into the slot
  };
  std::vector<std::vector<DpfW>> dpf_list_;                      // per layer
  std::unordered_map<const uint8_t*, std::pair<int, size_t>> dpf_idx_;  // data -> (layer, off)
  uint8_t* dpf_slot_[2] = {nullptr, nullptr};
  int dpf_slot_layer_[2] = {-1, -1};
  hipStream_t dpf_st_ = nullptr;
  hipEvent_t dpf_free_[2] = {}, dpf_ready_[2] = {};
  int dpf_cur_ = -1;     // layer whose slot gemm_wbf16 may read (main waited its ready event)
  bool dpf_busy_ = false;  // a chunk's pipeline owns the slots (nested borrower chunks skip dpf)
  size_t dpf_bytes_ = 0;   // slot size
  // Immutable BF16 copies for prefill GEMMs. A non-null host pointer owns
  // the pinned allocation; otherwise the device pointer owns the allocation.
  uint8_t* dense_shadow_host_ = nullptr;
  uint8_t* dense_shadow_dev_ = nullptr;
  size_t dense_shadow_bytes_ = 0;
  std::unordered_map<const uint8_t*, size_t> dense_shadow_off_;
  // Measured 10-14 (Windows, v2, 64K): ON is SLOWER -- c4096 1522 -> 1488,
  // c8192 1603 -> 1524, single-chunk 8K 1430 -> 1359, 2K 1241 -> 1205: the
  // side-stream dequant kernels steal CUs / bandwidth from the main GEMMs
  // (same finding as gufo's side-stream overlap). Opt-in QWENOX_DEQ_AHEAD=1.
  static bool dpf_env() {
    static const bool on = getenv("QWENOX_DEQ_AHEAD") && !env_zero("QWENOX_DEQ_AHEAD");
    return on;
  }
  static int dpf_minp() {
    static const int v = [] {
      const char* e = getenv("QWENOX_DEQ_AHEAD_MINP");
      return e && *e ? atoi(e) : 64;
    }();
    return v;
  }
  static bool dpf_dtype(int dt) {
    return dt == 5 || dt == 7 || dt == 8 || dt == 16 || dt == 24 || ggd_dtype(dt);
  }
  // Build the per-layer lists (call once ckpt is loaded); returns slot bytes.
  size_t dpf_plan() {
    dpf_list_.assign(g_cfg.layers, {});
    dpf_idx_.clear();
    std::vector<std::pair<std::string, const Tensor*>> ts;
    for (const auto& kv : ckpt.tensors()) {
      const Tensor& t = kv.second;
      if (!dpf_dtype((int)t.dtype)) continue;
      if (kv.first.rfind("layers.", 0) != 0) continue;
      ts.emplace_back(kv.first, &t);
    }
    std::sort(ts.begin(), ts.end());
    size_t mx = 0;
    std::vector<size_t> used(g_cfg.layers, 0);
    for (const auto& e : ts) {
      const int l = atoi(e.first.c_str() + 7);
      if (l < 0 || l >= g_cfg.layers) continue;
      const WView w = wview(*e.second);
      const size_t b = (size_t)w.rows * w.cols * 2;
      if (b > ((size_t)64 << 20) || w.rows < 2) continue;  // gemm_wbf16 would throw / gemv rows
      dpf_list_[l].push_back({w, used[l]});
      dpf_idx_[w.data] = {l, used[l]};
      used[l] += (b + 255) & ~(size_t)255;
      mx = std::max(mx, used[l]);
    }
    return mx;
  }
  // dequant w into out on stream st (same kernels as gemm_wbf16).
  static void dpf_deq(const WView& w, uint16_t* out, hipStream_t st) {
    const uint64_t N = w.rows, K = w.cols;
    if (w.dtype == 5) {
      const uint64_t tot = N * K / 32;
      launch_k_dequant_q4cp_bf16((unsigned)((tot + 255) / 256), 1, 1, 256, 0, w.data + 64, w.data + 64 + N * K / 2, (const float*)w.data, out, N, K, w.scale_stride, st);
    } else if (w.dtype == 7) {
      const uint64_t tot = N * K / 64;
      launch_k_dequant_q8g64_bf16((unsigned)((tot + 255) / 256), 1, 1, 256, 0, w.data, out, N, K, st);
    } else if (w.dtype == 8) {
      const uint64_t tot = N * K / 32;
      launch_k_dequant_q8g32_bf16((unsigned)((tot + 255) / 256), 1, 1, 256, 0, (const int8_t*)w.data, (const __half*)(w.data + N * K), out, N, K, st);
    } else if (w.dtype == 25) {
      const uint64_t tot = N * K / 32;
      launch_k_dequant_q8g32_g4_bf16((unsigned)((tot + 255) / 256), 1, 1, 256, 0, w.data, out, N, K, st);
    } else if (ggd_dtype(w.dtype)) {
      ggd_deq_bf16(w, out, st);
    } else {
      v2_deq_bf16(w, out, st);
    }
  }
  void dpf_issue(int l) {
    if (l < 0 || l >= g_cfg.layers || dpf_list_[l].empty()) return;
    const int s = l & 1;
    CK(hipEventRecord(dpf_free_[s], g_str));  // g_str is past every earlier reader of slot s
    CK(hipStreamWaitEvent(dpf_st_, dpf_free_[s], 0));
    for (const DpfW& e : dpf_list_[l]) {
      if (dense_shadow_dev_ && dense_shadow_off_.count(e.w.data)) continue;
      dpf_deq(e.w, (uint16_t*)(dpf_slot_[s] + e.off), dpf_st_);
    }
    CK(hipEventRecord(dpf_ready_[s], dpf_st_));
    dpf_slot_layer_[s] = l;
  }
  void dpf_begin(int l) {
    const int s = l & 1;
    if (l < 0 || l >= g_cfg.layers || dpf_slot_layer_[s] != l) {
      dpf_cur_ = -1;
      return;
    }
    CK(hipStreamWaitEvent(g_str, dpf_ready_[s], 0));
    dpf_cur_ = l;
  }
  const uint16_t* dpf_lookup(const WView& w) const {
    if (dense_shadow_dev_) {
      auto it = dense_shadow_off_.find(w.data);
      if (it != dense_shadow_off_.end())
        return (const uint16_t*)(dense_shadow_dev_ + it->second);
    }
    if (dpf_cur_ < 0) return nullptr;
    auto it = dpf_idx_.find(w.data);
    if (it == dpf_idx_.end() || it->second.first != dpf_cur_) return nullptr;
    return (const uint16_t*)(dpf_slot_[dpf_cur_ & 1] + it->second.second);
  }
  struct DpfScope {  // owns the slots for one prefill chunk's layer loop
    GpuModel& m;
    bool on;
    DpfScope(GpuModel& mm, int P) : m(mm) {
      on = m.dpf_st_ && !m.dpf_busy_ && P >= dpf_minp() && !g_kprof_sync;
      if (!on) return;
      m.dpf_busy_ = true;
      m.dpf_slot_layer_[0] = m.dpf_slot_layer_[1] = -1;
      m.dpf_issue(0);
      m.dpf_issue(1);
    }
    void layer(int l) {  // call right before enq_layer_b(l)
      if (!on) return;
      if (l >= 1) m.dpf_issue(l + 1);
      m.dpf_begin(l);
    }
    void pause() { m.dpf_cur_ = -1; }  // before a borrow / anything outside the layer
    ~DpfScope() {
      if (!on) return;
      m.dpf_cur_ = -1;
      m.dpf_busy_ = false;
      // the side stream may still be writing slots: later chunks re-record
      // free events on g_str, so no extra sync is needed for correctness.
    }
  };

  // B3 split-K 门控（d_skx 分配与 gemm() dispatch 共用）：k1 (2560,6144)
  // 在 P>=8192 时把 X 重排成 2 个连续 K=3072 切片跑两次 + slice1 原子加。
  // proto（tools/b3_splitk_proto.cu，logs/b3_splitk3.log）：16K 下
  // 14.5+0.5 ms vs 16.4 ms（x1.13）；收益来自 X 连续切片，strided 版 x0.84
  // 已否决。默认开，QWENOX_GEMM_SPLITK=0 退出。
  // B3 split-K: Windows +1.3% (10-03); Linux 16K −1.6% (aggr 10-05: unsplit
  // k1 16.35 ms vs split+repack ~18.8) -> Linux default off, QWENOX_GEMM_SPLITK=1 on.
  static bool gemm_splitk_on() {
#ifdef _WIN32
    static const bool want = !env_zero("QWENOX_GEMM_SPLITK");
#else
    static const bool want = getenv("QWENOX_GEMM_SPLITK") && !env_zero("QWENOX_GEMM_SPLITK");
#endif
    static const bool on = getenv("QWENOX_GEMM_NO_K64") == nullptr &&
                           getenv("QWENOX_GEMM_RB") == nullptr && want;
    return on;
  }
  int* d_iselected = nullptr;
  int index_blocks = 0;
  // Draft lm_head override: when an
  // overlay upgraded lm_head to a wider dtype, drafting reads the base file's
  // 4-bit copy instead (~0.5x bytes per draft step). Verify/output exactness
  // is unchanged -- only the proposal distribution shifts slightly.
  WView w_dlm{};
  bool dlm_on = false;
  // QWENOX_DRAFT_VOCAB_FILE（QDV1 子词表文件）：草稿头 lm_head 的紧凑子表
  //（ht 重量化为 q4cp；GGUF 原生/bf16/q8g32 保持原 dtype 行收集）。greedy
  // 草稿专用（采样草稿需要完整分布，不受影响）；verify 不经过，提交输出
  // 不变，只影响草稿质量 → 速度。与 QWENOX_DRAFT_VOCAB 前缀截断互斥
  //（子词表优先），且不偏置任何语言（前缀截断把高 id 区的中文 token 排除在
  // 草稿候选外，中文场景接受率崩溃）。
  WView w_dv{};
  int* d_dv_ids = nullptr;  // 子表下标 -> 全局 token id（设备）
  std::vector<int> h_dv_ids;
  int n_dv = 0;
  // Draft Q2 coarse + Top-16 128-row block HT or Q8 rescore (QWENOX_DRAFT_Q2=0 disables).
  bool q2_dv_on = false;
  int q2_hmode = 2;  // 0=ht(16), 1=ht4r(26), 2=ht4(27)
  WView q2_lm{};
  uint4* d_q2_words = nullptr;
  __half* d_q2_scales = nullptr;
  __half* d_q2_xh = nullptr;    // [8][K] fp16 x (rotated for HT)
  float* d_q2_cval = nullptr;   // [8][n_cand]
  int* d_q2_cblk = nullptr;     // [8][n_cand]
  int* d_q2_chosen = nullptr;   // [8][16]
  float* d_q2_part = nullptr;   // [8][16][4][128]
  int* d_q2_amx = nullptr;      // [8] exact argmax global token id over rescored 2048 tokens
  float* d_q2_conf = nullptr;   // [8] exact top-1 softmax prob over rescored 2048 tokens
  int* p_q2_out_ids = nullptr;  // host-mapped zero-copy [8][2048] global ids of rescored logits
  int* d_q2_out_ids = nullptr;
  int q2_ncand = 0;
  // Paged QSA KV (memory model Phase A1). The trunk FP32 KV cache (d_kc/d_vc)
  // and indexer keys (d_ik) are addressed through a logical->physical page
  // table (KV_PAGE = 256 tokens = 64 indexer blocks; one table shared by all
  // QSA layers). QWENOX_KV_PAGED=1: identity table, =2: reversed table
  // (self-test: output must stay bitwise identical to unpaged). Unset/0: legacy
  // addressing (ptab == nullptr in every kernel). A1c: the BF16 cache
  // (d_kcb/d_vcb and the transposed d_vcbt) is paged too when the sparse
  // prefill kernel is k_qsa_wmma (no WMMA6/UNION). B0: the MTP layer's KV and
  // indexer keys are layer nqsa of the same arrays (kv_nl = nqsa + 1), so
  // they share the page table, the pool, checkpoint pins and COW; d_mkcf/
  // d_mvcf/d_mkcb/d_mvcb/d_mik are views of that slice (no transposed V).
  // A2: pages are allocated on demand from a pool (KvPagePool, 10_ple_io.inc)
  // as the live sequence grows (kv_reserve) and returned when it shrinks or
  // resets (kv_trim). QWENOX_KV_PAGED=1: lowest-free-first allocation, =2:
  // scrambled order + FIFO reuse (self-test). Physical page kv_pool.guard()
  // backs every unmapped logical page.
  // A3: RAM checkpoints (49_rckpt.inc) pin their prefix pages by refcount
  // (kv_pin / kv_unpin) and are restored by remapping (kv_adopt) instead of
  // requiring their tokens to be a prefix of the live stream. A write into a
  // page still shared with a checkpoint copies it first (kv_prepare -> kv_cow).
  // When the pool runs dry, kv_evict_fn drops the LRU checkpoint.
  bool kv_paged = false;
  int kv_lpages = 0;            // logical pages per sequence = ceil(maxctx / 256)
  int kv_pool_pages = 0;        // allocatable physical pages (kv_pool_pages_for)
  int kv_mode = 0;              // QWENOX_KV_PAGED value (2 = self-test logging)
  bool (*kv_evict_fn)(GpuModel&) = nullptr;  // A3: drop one pinned checkpoint
  // Concurrent serve: called once no checkpoint is left to evict. Frees pages
  // held by other sequence slots (true -> retry) or throws KvOverflow.
  bool (*kv_starve_fn)(GpuModel&) = nullptr;
  // Concurrent serve: notify kvstat snapshot after page table or refcount changes.
  void (*kv_stat_fn)(const GpuModel&) = nullptr;
  void notify_kv_stat() const {
    if (kv_stat_fn) kv_stat_fn(*this);
  }
  // Concurrent serve: GPU hand-off point between sequence slots (nullptr =
  // single sequence). Called only where no round-local state is live: spec
  // round tops, between prompt prefill chunks, between serial decode steps.
  void (*yield_fn)(GpuModel&) = nullptr;
  void yield_point() {
    if (yield_fn) yield_fn(*this);
  }
  // D1b mid-chunk GPU lending (serve mode, nslots > 1): while a long prompt
  // chunk is enqueued layer by layer, queued decode workers may borrow the
  // GPU for light rounds (chunks of at most conc_rmax_ rows) running on a
  // second, small copy of the P-row workspaces. All callbacks null -> inert.
  bool (*borrow_query_fn)() = nullptr;      // a LIGHT worker queued on the turnstile?
  void (*borrow_fn)(GpuModel&) = nullptr;   // release+reacquire under g_borrow_light
  void (*borrow_skip_fn)(GpuModel&) = nullptr;  // heavy chunk during borrow: requeue
  // 10-13 prefill scheduling between concurrent long prompts. A heavy worker
  // (its next GPU work is a prompt chunk of more than conc_rmax_ rows) queues
  // on the turnstile tagged with its remaining prompt tokens (heavy_rem_,
  // read by borrow_fn/borrow_skip_fn right before they re-acquire), so the
  // owner lends mid-chunk only when a light worker waits (lending to a heavy
  // one was a per-layer sync + a hand-off it immediately gave back), and
  // heavy_gate_fn(m, rem) = "a heavy waiter has less prompt left than rem":
  // the chunk about to start requeues behind it (shortest remaining first;
  // ties keep the running one, so equal prompts run first-come-first-served).
  bool (*heavy_gate_fn)(GpuModel&, int) = nullptr;
  int heavy_rem_ = 0;
  // Remaining prompt tokens of the bound slot's prompt ingest (0 = not
  // ingesting, or only a light tail of <= conc_rmax_ rows left). pf_end is the
  // prompt end set by serve around the ingest (per-slot field).
  int pf_end = 0;
  int pf_rem() const {
    if (pf_end <= 0) return 0;
    const int r = pf_end - pos;
    return r > conc_rmax_ ? r : 0;
  }
  // D2-S2a: verify rendezvous pool (serve mode, nslots > 1). Non-null
  // vseg_pool_fn reroutes the spec loop's eager verify into the pool;
  // false = the pool is unavailable for this round, caller falls back to
  // single-segment verify_segments. vseg_active_fn reports how many workers
  // can submit a round now (gamma clamp for the shared row budget).
  struct VSeg;
  // post (optional, sampled spec loops): run by the executor right after the
  // batched verify, still holding the GPU, with this segment's first row in
  // d_logits_b — the worker's logits rows are only valid until the next
  // batch, so their sampling prep (top-k / D2H) happens there. A non-null
  // post requests logits only; the executor does not fill the int* output.
  bool (*vseg_pool_fn)(GpuModel&, const VSeg&, int*,
                       const std::function<void(int)>*) = nullptr;
  int (*vseg_active_fn)() = nullptr;
  // D2-S2b/c: chain mode joins/leaves the rendezvous membership via these
  // (loop-scope count; ngram rounds excuse themselves per round — they never
  // submit, so counting them would stall the all-arrived trigger).
  void (*vseg_round_enter_fn)() = nullptr;
  void (*vseg_round_exit_fn)() = nullptr;
  void vseg_round_enter() { if (vseg_round_enter_fn) vseg_round_enter_fn(); }
  void vseg_round_exit() { if (vseg_round_exit_fn) vseg_round_exit_fn(); }
  // D2-S3c: draft rendezvous pool (serve mode). Non-null dr_pool_fn reroutes
  // the spec loops' serial per-slot draft burst into the pool (one batched
  // cross-slot pass per step, bit-identical); false = the caller runs the
  // serial burst itself. dr_round_enter/exit_fn: loop-scope membership, same
  // discipline as the verify pool.
  struct DrSeg;
  bool (*dr_pool_fn)(GpuModel&, const DrSeg&) = nullptr;
  void (*dr_round_enter_fn)() = nullptr;
  void (*dr_round_exit_fn)() = nullptr;
  void dr_round_enter() { if (dr_round_enter_fn) dr_round_enter_fn(); }
  void dr_round_exit() { if (dr_round_exit_fn) dr_round_exit_fn(); }
  // S3b: 48 = kVSnapRows。会合 verify 批作为 borrower 在借用窗口内直接跑
  // verify_segments（不经 conc_rmax_ 闸门），S3a 把行预算升到 48 后 32 行的
  // 小工作区会被越界写（B=8 下 "unspecified launch failure"）。
  int conc_rmax_ = 48;                      // borrow round row cap (= small ws rows)
  float conc_quantum_ms_ = 300;             // min GPU-busy ms between lends
  int kv_nl = 0;                // layers in d_kc/d_vc/d_kcb/d_vcb/d_ik (+1 = MTP)
  size_t kv_layer_rows = 0;     // per-layer KV row stride (== maxctx unpaged)
  size_t ik_layer_blocks = 0;   // per-layer d_ik block stride (== index_blocks unpaged)
  int* d_ptab = nullptr;        // [kv_lpages] live logical page -> physical page
  KvPagePool kv_pool;
  KvSeqTable kv_seq;            // live sequence; kv_seq.tab is d_ptab's host mirror
  float* d_ikg = nullptr;       // [index_blocks][128] gathered keys (paged prefill)
  const int* kvpt() const { return kv_paged ? d_ptab : nullptr; }
  bool qsa_dense = getenv("QWENOX_QSA_DENSE") != nullptr;
  // BF16 KV cache: measured parity at 32K (QSA is latency-bound, not DRAM-bound)
  // and flips the 8192 oracle -> opt-in experiment, default stays FP32.
  bool qsa_kv_q8 = kv_type_env() == KvType::Q8;
  bool qsa_kv_nvfp4 = kv_type_env() == KvType::NVFP4;
  bool qsa_kv_fp16 = kv_type_env() == KvType::F16;
  bool qsa_kv_fp32 = kv_type_env() == KvType::F32;  // trunk KV type (QWENOX_KV_TYPE)
  bool mtp_kv_q8 = mtp_kv_type_env() == KvType::Q8;
  bool mtp_kv_nvfp4 = mtp_kv_type_env() == KvType::NVFP4;
  bool mtp_kv_fp16 = mtp_kv_type_env() == KvType::F16;
  bool mtp_kv_fp32 = mtp_kv_type_env() == KvType::F32;  // MTP KV type (QWENOX_MTP_KV_TYPE, default BF16)
  // BF16 and FP16 share byte-oriented allocation/copy paths. Attention and
  // stores use typed FP16 views so the two encodings cannot be confused.
  __half* fp16_kc(size_t off = 0) const { return reinterpret_cast<__half*>(d_kcb) + off; }
  __half* fp16_vc(size_t off = 0) const { return reinterpret_cast<__half*>(d_vcb) + off; }
  // WMMA prefill uses the cache's native 16-bit encoding (BF16 or FP16).
  // FP32 kernels stay the default for direct invocations without this flag.
  bool qsa_wmma = !env_zero("QWENOX_QSA_WMMA");
  // The transposed V twin holds the cache's native 16-bit encoding: bf16
  // bits for KvType::BF16, fp16 bits for KvType::F16 (readers are the
  // KVT-templated k_qsa_wmma<true> / k_qsa_wmma_u).
  bool qsa_wmma_btv = !qsa_kv_q8 && !qsa_kv_nvfp4 && qsa_wmma && !qsa_kv_fp32;
  // QWENOX_QSA_WMMA6=1: dim-split 128-thread rewrite (k_qsa_wmma6); layered on
  // the transposed-V path since it reads B fragments from that cache.
  // k_qsa_wmma6 is bf16-typed; keep it off the FP16 cache.
  bool qsa_wmma6 = !qsa_kv_fp16 && g_index_budget == 512 && qsa_wmma_btv &&
                   getenv("QWENOX_QSA_WMMA6") != nullptr;
  // 4-query 块并集 WMMA prefill（k_qsa_union_merge + k_qsa_wmma_u），叠加在转置 V
  // 路径上；组边缘回退 k_qsa_wmma<true>。2048 默认开，4096 需显式启用以允许归约顺序变化。
  // D2-S1b: spec verify chunks (spec_snap) never take the union path — group
  // membership depends on (base+P)&~3, i.e. on gamma, breaking row invariance
  // (γ=2 vs γ=3 near-tie flip at pos 8193; d2s1b_vgd_* probes pcL3).
  static bool qsa_union_enabled() {
    const char* opt = getenv("QWENOX_QSA_UNION");
    return g_index_budget == 512 ? !env_zero("QWENOX_QSA_UNION") : opt && !strcmp(opt, "1");
  }
  bool qsa_union = qsa_union_enabled() && qsa_wmma_btv && (g_cfg.qsa_hq == 24 || g_cfg.qsa_hq == 16);
  int qsa_union8 = getenv("QWENOX_QSA_UNION8") ? atoi(getenv("QWENOX_QSA_UNION8")) : 1;
  int qsa_zone = getenv("QWENOX_QSA_ZONE") ? atoi(getenv("QWENOX_QSA_ZONE")) : 1;
  bool q8_prefill_expand = q8_prefill_expand_env();
  bool q8_prefill_union = q8_prefill_expand && qsa_union_enabled() && (g_cfg.qsa_hq == 24 || g_cfg.qsa_hq == 16);
  int q8_prefill_min = q8_prefill_min_env();
  uint32_t* d_ublk = nullptr;  // [ngroups][qsa_union_cap()] 并集块号
  uint16_t* d_umask = nullptr; // [ngroups][qsa_union_cap()] 4 query x 4 slot 掩码
  int* d_ucount = nullptr;     // [ngroups] 并集块数（含 pad，4 的倍数）
  size_t qsa_vt_blocks = 0;
  // Per-QSA-layer base of the transposed V cache (nullptr unless BTV).
  uint16_t* vct_layer(int qi) const {
    return qsa_wmma_btv ? d_vcbt + (size_t)qi * qsa_vt_blocks * 2 * 256 * 4 : nullptr;
  }
  bool prefill_fused = getenv("QWENOX_PREFILL_UNFUSED") == nullptr;
  bool gr_bf16 = prefill_fused;
  bool hc_skip_xb_f32_ = false;
  bool gr_scatter_norm = getenv("QWENOX_GR_SCATTER_NORM") != nullptr || gr_bf16;
  // Independent of QWENOX_QSA_DENSE: dense used to force atomic MoE (and so lose
  // MoE_LT), which made it 2x slower in MoE and not a clean attention-only A/B.
  bool moe_deterministic = getenv("QWENOX_MOE_ATOMIC") == nullptr;
  float* d_router;                        // 512
  int* d_topids;                          // 16
  float* d_topw;                          // 16
  float *d_guv, *d_hid, *d_ey, *d_moeacc, *d_sg;
  float *d_e, *d_keys, *d_v, *d_kn, *d_qn, *d_U, *d_ring, *d_convout;
  float* d_ple_convw;                     // 10240*4
  float *d_ple_nk, *d_ple_nq, *d_ple_nc;  // 10240 each
  float* d_logits;
  float* d_logits_b = nullptr;  // [65][vocab] speculative verify lm_head scratch
  // 控制向量（refusal projection，33_cvec.inc）：默认关闭，零开销。
  Cvec cvec_;
  int* d_argmax;
  float* d_hnorm_mixer;  // 10240

  // ---- prefill batch state (Phase 3a), sized maxctx ----
  rocblas_handle rbh = nullptr;
  hipblasLtHandle_t lth = nullptr;   // prefill GEMMs (Phase 3e)
  void* d_ltws = nullptr;            // hipBLASLt workspace
  size_t lt_ws_bytes = (size_t)64 << 20;
  // (N,K,P[,flags]) -> full LT descriptor set. Descriptors are shape-implied
  // and self-contained, so cache them for process lifetime instead of
  // create/destroy per call (~55 ms per 8-token chunk of pure host time).
  struct LtEntry {
    hipblasLtMatmulAlgo_t algo;
    hipblasLtMatmulDesc_t opd = nullptr;
    hipblasLtMatrixLayout_t Al = nullptr, Bl = nullptr, Cl = nullptr,
                          Dl = nullptr;
  };
  std::unordered_map<uint64_t, LtEntry> lt_algos;
  // A1: (N,K,Pb) -> validated algo; Pb buckets P (ceil 64 below 1024, 256
  // above). See the A1 comment in gemm(). Cleared together with lt_algos.
  std::unordered_map<uint64_t, hipblasLtMatmulAlgo_t> lt_buckets;
  std::unordered_map<uint64_t, LtEntry> lt_algos_bf16;
  std::unordered_map<uint64_t, hipblasLtMatmulAlgo_t> lt_buckets_bf16;
  bool yb_bf16_ = false;  // d_yb currently holds BF16 (direct oproj/moe_reduce -> HC write)
  bool ey_bf16_ = false;  // d_eyb currently holds BF16 (direct shared down_proj -> moe_reduce)
  bool xb_bf16_only_ = false;  // hc2 skipped writing FP32 d_xb; moe:rot_in reads d_xbf16
  int* d_posarr;   // [maxctx] d_posarr[i] = i
  int* d_ringarr;  // [maxctx] d_ringarr[i] = i % 9
  int* d_tokarr;   // [maxctx] prefill token ids
  float2* d_ropecs = nullptr;  // [maxbatch][32] per-token rope cos/sin table
  int ropecs_base_ = -1, ropecs_P_ = -1;  // cache key of the last k_rope_cs fill
  unsigned ropecs_gen_ = 0;  // mrope state generation, part of the cache key
  // ---- M-RoPE (vision) request state ----
  // Empty mrope_pos_ = plain text request: rope is untouched (device-table
  // fill, decode delta 0) and bitwise identical to the pre-mrope engine.
  bool mrope_active_ = false;
  int rope_delta_ = 0;                       // host mirror of d_rdelta
  unsigned mrope_gen_ = 0;                   // bumps on set/clear
  std::vector<std::array<int, 3>> mrope_pos_;  // per-prompt-token [T,H,W]
  std::vector<std::array<int, 3>> mrope_grids_;  // request grids (kvsnap meta)
  std::vector<float2> h_ropecs_;             // host fill staging
  int* d_rdelta = nullptr;                   // device scalar: decode rope delta
  float2* d_cs1 = nullptr;                   // dump scratch (32 cos/sin)
  int* d_rpos1 = nullptr;                    // dump scratch (rope position)
  FILE* mrope_dump_ = nullptr;               // QWENOX_MROPE_DUMP sink
  bool mrope_dump_meta_ = false;
  // ---- Vision tower (stage 4) ----
  // vision_on only via load_vision (--vision-tower). Per-request state lives
  // and dies with the mrope request lifecycle (clear_mrope drops it): the
  // stitched bf16 embeds and the (src row, prompt pos) injection map.
  VisionTower vt;
  bool vision_on = false;
  VitEmbedCache vit_cache_;  // shared across slots (host RAM, 0 VRAM)
  uint16_t* d_img_emb = nullptr;   // [img_emb_rows, 2560] bf16
  size_t img_emb_rows = 0, img_emb_cap = 0;
  std::vector<int2> img_inj;       // per image token: (embed row, prompt pos)
  uint64_t img_hash_ = 0;          // FNV-1a of the request's patch bytes (cont guard)
  std::vector<uint64_t> img_single_hashes_;  // per-image FNV-1a (Radix key / pick_slot)
  std::vector<uint64_t> img_prefix_hashes_;  // [k] = fnv1a_patches(patches, k)
  int2* d_img_inj = nullptr;       // [maxbatch] chunk-local upload scratch
  std::vector<int2> h_img_inj;     // host staging for the chunk slice
  float *d_Rb, *d_Rhatb, *d_xb, *d_yb, *d_Gb, *d_t320b, *d_w4b;
  // HC inject fusion (gr_write_read_b): double-buffered [BP][4][4] partials of
  // the site injp_for's w4, valid while injp_cur >= 0 (see inj_fuse_on()).
  float* d_injp[2] = {nullptr, nullptr};
  int injp_cur = -1;
  std::string injp_for;
  // B2-1: site whose HC write was already applied by the moe reduce
  // (k_*_hc); the next gr_write_read_b on it runs y=nullptr (norm only).
  std::string hcw_site_;
  std::unordered_map<std::string, uint16_t*> inj_wcache_;  // bf16 inject W per site
  float *d_qkvb, *d_zb, *d_g48b, *d_beta48b;
  float *d_qgb, *d_qsb, *d_gsb, *d_kbb, *d_vbb, *d_attnb;
  float* d_routerb;
  int* d_topidsb;
  float* d_topwb;
  int* d_slot_order = nullptr;  // verify MoE 槽序（k_moe_sort_slots，按专家排序）
  int* d_pair_a = nullptr;      // QWENOX_MOE_GRP：同专家配对的槽 a / 槽 b / 组数
  int* d_pair_b = nullptr;
  int* d_ngrp = nullptr;
  // QWENOX_MOE_GG (default on, 0 = off): expert-grouped verify gate_up
  // (k_moe_group2 + k_q4cp_gemv_ggx). Each distinct expert's rows are read
  // once for all of its slots; per-slot arithmetic is k_q4cp_gemv_gg's.
  int *d_gx_exp = nullptr, *d_gx_n = nullptr, *d_gx_sl = nullptr, *d_gx_ng = nullptr;
  static bool moe_gg_on() {
    static const bool on = [] {
      const char* e = getenv("QWENOX_MOE_GG");
      return !(e && e[0] == '0');
    }();
    return on;
  }
  float *d_guvb, *d_hidb, *d_moeaccb, *d_eyb, *d_sgb;
  float* d_eb;              // [maxctx, 2560] PLE embeddings
  float* ple_eb = nullptr;  // pinned staging [maxctx, 2560]
  uint8_t* ple_eb_dev = nullptr;  // device alias of ple_eb (zero-copy fp8 staging)
  uint16_t* d_wbf16;        // dequant workspace (64 MiB)
  uint16_t* d_xbf16;        // [maxctx, 10240] bf16 activations
  uint16_t* d_Rhatbf16 = nullptr;  // survives intermediate projection conversions
  float* d_hcsc = nullptr;  // B2-2: [BP,4] rms inv scales（Rhat 不落盘时由 GEMM 现场归一化）
  // Non-cacheable gemm inputs (d_hidb, d_t320b, attn/conv outs) convert here so
  // they don't evict the d_xb/d_Rhatb cache entries in d_xbf16.
  uint16_t* d_xbf16b = nullptr;  // [maxctx, 6144] bf16
  // A3 dense-LUT dispatch (§11.3): single-"expert" 64-slot tiles scratch for
  // the q4cp dense d3/d9 diversion in gemm() (tiny; (BP/64+2) tiles).
  MoeTile* d_dlut_tiles = nullptr;
  int* d_dlut_nt = nullptr;
  // B3 split-K: [BP, 6144] bf16，k1 (2560,6144) 的 X 重排成 2 个连续 K=3072
  // 切片。层边界即死（仅单次 gemm 内活跃），与 d_wbf16 同理性不入 WS 小拷贝。
  uint16_t* d_skx = nullptr;
  // LT 路径缓冲（仅 Q4W=0 回退时分配）：gather 的 bf16 pair 行与每组 dequant 暂存。
  __hip_bfloat16* d_moexg = nullptr;   // [BP*topk, d]
  __hip_bfloat16* d_moewup = nullptr;  // [MOE_LT_GRP(x2 if OVL), 2*moe_mid, d]
  __hip_bfloat16* d_moewdn = nullptr;  // [MOE_LT_GRP(x2 if OVL), d, moe_mid]
  uint16_t* d_hidb2 = nullptr;  // QWENOX_MOE_LT_CMP: fused-reference packed hid
  float* d_pairs2 = nullptr;    // QWENOX_MOE_LT_CMP: fused-reference weighted pairs
  int* d_cmpi = nullptr;        // QWENOX_MOE_LT_CMP: [max|diff|, max|ref|] ordered int
  // bf16 conversion cache: d_xb/d_Rhatb are converted once per layer section
  // instead of once per gemm; invalidated where those buffers are written
  const float* xf16_src = nullptr;
  uint64_t xf16_xs = 0;
  int xf16_P = 0, xf16_K = 0;
  // Expert-bucketed MoE with stable GPU routing and independently scheduled tiles.
  int* d_tokidx;       // [maxctx*topk] expert-sorted token indices
  float* d_pweight;    // [maxctx*topk] expert-sorted router weights
  int* d_eoff;         // [experts+1] expert pair offsets
  int* d_pairids = nullptr;  // [maxctx*topk] pair rows in ascending expert order
  GpuMoeRouting moe_routing;
  MoeTile* d_moetiles = nullptr;
  int* d_moentiles = nullptr;
  MoeTile* d_moetilesA = nullptr;  // hybrid tiling: <=64-slot remainder tiles
  int* d_moentilesA = nullptr;
  // QWENOX_MOE_A4 (moe_b_v2): int4 activations + per-128 scales, P-row
  // prefill scratch like d_hidb (written and consumed inside one MoE call).
  uint8_t *d_a4x = nullptr, *d_a4h = nullptr;  // [P][d/2], [P*topk][mid/2]
  float *d_a4xs = nullptr, *d_a4hs = nullptr;  // [P][d/128], [P*topk][mid/128]
  // GGUF W4A4: [IQ4_NL | IQ4_XS | IQ3_S][sign][16 ratio levels][256 pair bytes]
  uint8_t *d_gg_qt = nullptr;
  // GGUF routed experts (gg_on()): P == 1 scratch used by the decode graph;
  // batches reuse the prefill workspaces (see moe_gguf).
  __half* d_gg_x16 = nullptr;   // [d] F16 x
  __half* d_gg_hid = nullptr;   // [topk][moe_mid] F16 up*silu(gate)
  float* d_gg_pairs = nullptr;  // [topk][d] unweighted expert outputs
  float* d_gg_pw = nullptr;     // [topk]
  int *d_gg_tok = nullptr, *d_gg_pid = nullptr, *d_gg_nt = nullptr;
  MoeTile* d_gg_tiles = nullptr;  // [topk]
  int* d_gg_uq = nullptr;         // expert-dedup metadata (moegg::kUqInts), 2 <= P <= 48
  // GDN chunked prefill (Phase 3b)
  float* d_convb;    // [maxctx, 10240] post-conv qkv (conv is not in-place)
  float* d_gdn_ws;   // [48, 2, 64, 128] per-head chunk scratch
  float* d_gdn_split_ws = nullptr;  // [nchunks, 48] intra->inter staging (80.25 KiB each)
  // PLE batched prefill (Phase 3d-1)
  float* d_keysb;     // [maxctx, 10240] key_proj out, normed in place
  float* d_plevb;     // [maxctx, 2560] value_proj out
  float* d_qnb;       // [maxctx, 10240] normed R rows
  float* d_Ub;        // [maxctx, 10240] gated values (pre-norm)
  float* d_Unb;       // [maxctx, 10240] normed U (conv input / ring source)
  float* d_convoutb;  // [maxctx, 10240] conv outputs

  // PLE host state
  std::vector<int64_t> chist;
  int64_t ple_mult[3], ple_vsz[16], ple_voff[16];
  const Tensor* ple_table = nullptr;
  float ple_tscale = 1.f;
  bool ple_iq4 = false;  // table is the GGUF IQ4_NL view (dtype 11)
  bool ple_q50 = false;  // table is the GGUF Q5_0 view (dtype 12)
  bool ple_q80 = false;  // table is the GGUF Q8_0 view (dtype 13)
  bool ple_bf16 = false;  // table is raw bf16 (dtype 0, no scale)
  int ple_ringpos = 0;           // host mirror for direct mode
  int* d_token = nullptr;        // device scalars for graph-replayable kernels
  int* d_pos = nullptr;
  int* d_ringpos = nullptr;
  int* p_token = nullptr;        // pinned staging for token id
  int* p_zc_tok = nullptr;       // coherent mapped token input for gall_exec
  int* d_zc_tok = nullptr;
  int* p_zc_amx = nullptr;       // coherent mapped argmax output for gall_exec
  int* d_zc_amx = nullptr;
  uint8_t* p_zc_ple = nullptr;   // coherent mapped 16-row raw PLE staging
  uint8_t* d_zc_ple = nullptr;
  uint32_t* p_zc_ple_seq = nullptr;
  uint32_t* d_zc_ple_seq = nullptr;
  // ceil_probe R2 移植：gall 图跑在高优先级流上 + 图尾序号旗标自旋（宿主侧
  // 免 hipStreamSynchronize）。Windows 默认开（QWENOX_GALL_HISPIN=0 关）；
  // Linux 默认关（=1 开）——WDDM 才有的收益，Linux 侧未测量不擅自翻默认。
  hipStream_t gall_hi_st_ = nullptr;
  uint32_t* p_gall_seq_ = nullptr;   // host 读侧（coherent mapped）
  uint32_t* d_gall_seq_ = nullptr;   // 设备写侧别名
  uint32_t gall_seq_expect_ = 0;
  int* p_sm_ci = nullptr;        // pinned shared-correction id staging
  int* d_sm_ci_zc = nullptr;
  float* p_sm_cv = nullptr;      // pinned shared-correction val staging
  float* d_sm_cv_zc = nullptr;
  int* d_vbase = nullptr;        // P3-A: device mirror of the batch base position
  // QWENOX_VIZ taps (19_viz.inc). Batched rows are tagged with the position
  // source the engine kernels of the current batch use: set by enq_layer_b
  // (dvb ? *dvb : base) and vgraph_run; enq_layer_vseg builds a per-row
  // (slot, position) table. Single-token steps read *d_pos.
  int vz_base_ = 0;
  const int* vz_dvb_ = nullptr;
  const int* vz_rowtab_ = nullptr;
  bool vz_rows_ = false;
  // host = the pinned host rings (fenced, top-5 and publish target); else the
  // device mirror the router taps write.
  // rows: the batch's row count (wrap guard, see VizTap::skip_rows).
  // QWENOX_VIZ_PARTS bitmask (diagnostics): 1 routing, 2 top-5; default 3.
  VizTap vz_tap(int layer, bool batched, bool host = false, int rows = 1) const {
    VizTap t;
    if (!viz::on()) return t;
    static const int parts = [] {
      const char* e = getenv("QWENOX_VIZ_PARTS");
      return e && *e ? atoi(e) : 3;
    }();
    if (!(parts & (layer == g_cfg.layers ? 2 : 1))) return t;
    uint32_t* r = host ? viz::ring(bound_) : viz::dev(bound_);
    if (!r) return t;
    if (batched) {
      if (!vz_rows_) return t;
      t.rowtab = vz_rowtab_;
      t.dpos = vz_rowtab_ ? nullptr : vz_dvb_;
      t.base = vz_rowtab_ || vz_dvb_ ? 0 : vz_base_;
    } else {
      t.dpos = d_pos;
    }
    t.ring = r;
    t.sys = host;
    t.slot = bound_;
    t.layer = layer;
    t.recs = viz::recs();
    t.skip_rows = rows > viz::kRing ? rows - viz::kRing : 0;
    return t;
  }
  // After the last layer's router: copy this pass's rows x layers records
  // from the device mirror to the host rings (one launch per pass).
  void vz_publish(int rows, bool batched) {
    if (!viz::on()) return;
    const VizTap d = vz_tap(0, batched, false, rows), h = vz_tap(0, batched, true, rows);
    if (!d.ring || !h.ring) return;
    const int n = rows * g_cfg.layers;
    launch_k_viz_publish((n + 255) / 256, 256, 0, g_str, d, h, rows, g_cfg.layers);
  }
  int* p_vbase = nullptr;        // pinned staging for d_vbase
  int pad_id = 248044;

  // PLE chunk-ahead prefetch: row addresses are pure functions of the last
  // two token ids, so the next chunks' disk gathers run on host threads while
  // this chunk's layers occupy the GPU (the gather otherwise leaves the GPU
  // idle behind embed+L0). Two flights (N+1, N+2) with three pinned staging
  // buffers: a multi-second disk stall is hidden behind two chunks of layer
  // compute instead of one. Same rows, same bytes, same consumers.
  float* ple_eb2 = nullptr;        // second pinned staging [maxbatch_cap, 2560]
  uint8_t* ple_eb_dev2 = nullptr;  // its device alias
  float* ple_eb3 = nullptr;        // third pinned staging (lookahead)
  uint8_t* ple_eb_dev3 = nullptr;
  hipEvent_t ple_stg_ev[3] = {};   // recorded after each staging consume
  bool ple_stg_ev_ok[3] = {};
  int ple_par = 0;                 // next staging index (rotates 0..2)
  uint8_t* ple_stgbuf(int b) const {
    return (uint8_t*)(b == 0 ? ple_eb : b == 1 ? ple_eb2 : ple_eb3);
  }
  uint8_t* ple_stgdev(int b) const {
    return b == 0 ? ple_eb_dev : b == 1 ? ple_eb_dev2 : ple_eb_dev3;
  }
  int ple_take_buf() {
    const int b = ple_par;
    ple_par = (ple_par + 1) % 3;
    return b;
  }
  struct PleFlight {
    std::vector<std::thread> pool;
    std::vector<uint64_t> addrs, keys;
    std::vector<int> toks;       // the chunk's tokens (cat() window)
    std::atomic<int> barrier{0};
    std::atomic<int> workers{0};
    int64_t pre0 = 0, pre1 = 0;  // tokens before the window (pad_id at start)
    uint8_t* fp8 = nullptr;      // staging this flight fills
    int base = -1, P = 0, buf = 0;
    // Owner slot (bound_ at spawn). ple_fl is NOT per-slot state: with two
    // concurrent prefills in lockstep (same chunk grid from base 0) slot B's
    // chunk-ahead flight has the same base/P as slot A's next chunk, so a
    // base/P-only match fed A with B's PLE rows (10-13). Hits now require
    // owner + tokens + history pair (ple_flight_hit).
    int slot = -1;
    bool valid = false;
    bool inline_io = false;    // small batch: reads posted to IOCP/io_uring, no threads (ple_join waits)
    bool inline_madv = false;  // small batch without io_uring: madvise issued inline, ple_join copies
    int inline_ring = 0;       // ring index holding the split batch lock
    std::chrono::steady_clock::time_point start, done;
    // Batched verify (prefill_chunk_vseg): toks = nseg concatenated segments
    // of different slots; segment s spans [seg_start[s], seg_start[s+1]) and
    // has its own history pair. nseg == 0: one window (pre0/pre1 above).
    int nseg = 0;
    int seg_start[9] = {};
    int64_t seg_pre0[8] = {}, seg_pre1[8] = {};
  } ple_fls[2];
  int ple_cur_i = 0;
  PleFlight& ple_cur() { return ple_fls[ple_cur_i]; }
  PleFlight& ple_next() { return ple_fls[ple_cur_i ^ 1]; }
  void ple_drop_one(PleFlight& fl) {
    if (fl.valid || fl.inline_io || fl.inline_madv || !fl.pool.empty()) ple_join(fl);
    fl.valid = false;
  }
  void ple_drop_all() {
    ple_drop_one(ple_fls[0]);
    ple_drop_one(ple_fls[1]);
  }
  // Persistent single-token decode PLE gather thread: overlaps ple_rows_fp8 (~0.31 ms)
  // with hipGraphLaunch(gall_exec) + Embed + Layer 0 on Windows WDDM.
  std::thread ple_dec_thr_;
  std::mutex ple_dec_mu_;
  std::condition_variable ple_dec_cv_;
  std::atomic<int> ple_dec_state_{0};  // 0=idle/done, 1=work, -1=stop
  int ple_dec_t_ = 0;
  void ple_dec_init() {
    if (env_zero("QWENOX_PLE_ASYNC")) return;
    ple_dec_thr_ = std::thread([this] {
      for (;;) {
        int s = ple_dec_state_.load(std::memory_order_acquire);
        if (s == 0) {
          for (int sp = 0; sp < 400 && (s = ple_dec_state_.load(std::memory_order_acquire)) == 0; ++sp) {
#ifdef _WIN32
            YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
          }
          if (s == 0) {
            std::unique_lock<std::mutex> lk(ple_dec_mu_);
            ple_dec_cv_.wait(lk, [this] { return ple_dec_state_.load(std::memory_order_acquire) != 0; });
            s = ple_dec_state_.load(std::memory_order_acquire);
          }
        }
        if (s < 0) break;
        // gather 失败也必须推进序号与状态：graph 内的 ple_wait_ready 和宿主
        // 侧的 gall_wait_zc 都在等这两个旗标，异常=永久挂起。
        try {
          ple_rows_fp8(ple_dec_t_, p_zc_ple);
        } catch (const std::exception& e) {
          fprintf(stderr, "ple_dec thread: gather failed: %s\n", e.what());
        } catch (...) {
          fprintf(stderr, "ple_dec thread: gather failed\n");
        }
        __atomic_store_n(p_zc_ple_seq, 1u, __ATOMIC_RELEASE);
        ple_dec_state_.store(0, std::memory_order_release);
      }
    });
  }
  void ple_dec_kick(int token) {
    chist.push_back(token);
    if (!ple_dec_thr_.joinable() || !p_zc_ple_seq) {
      ple_rows_fp8((int)chist.size() - 1, p_zc_ple);
      return;
    }
    ple_dec_t_ = (int)chist.size() - 1;
    __atomic_store_n(p_zc_ple_seq, 0u, __ATOMIC_RELEASE);
    {
      std::lock_guard<std::mutex> lk(ple_dec_mu_);
      ple_dec_state_.store(1, std::memory_order_release);
    }
    ple_dec_cv_.notify_one();
  }
  void ple_dec_wait() {
    if (!ple_dec_thr_.joinable()) return;
    while (ple_dec_state_.load(std::memory_order_acquire) != 0) {
#ifdef _WIN32
      YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
    }
  }
  void ple_dec_stop() {
    if (!ple_dec_thr_.joinable()) return;
    {
      std::lock_guard<std::mutex> lk(ple_dec_mu_);
      ple_dec_state_.store(-1, std::memory_order_release);
    }
    ple_dec_cv_.notify_one();
    ple_dec_thr_.join();
  }
  struct PleSegs {  // ple_spawn argument for a multi-segment flight
    int n = 0;
    int start[9] = {};
    int64_t pre0[8] = {}, pre1[8] = {};
  };

  // ---- MTP speculative draft head (Phase A) ----
  // Single QSA+MoE layer on top of the trunk's 48-layer stream; predicts
  // t_{p+2} from (trunk h_p, emb(t_{p+1})) (DeepSeek-style wiring). Owns its
  // stream/KV/indexer state; reuses trunk scratch (strictly serial use).
  bool mtp_avail = false;      // checkpoint has mtp.* tensors and env is default
  // mtp_avail's condition, known before the KV pool is sized (B0: the MTP
  // layer is pool layer nqsa).
  bool mtp_moe_default() const {
    const char* ns = getenv("QWENOX_NOSPEC");
    const bool nospec = ns != nullptr && strcmp(ns, "0") != 0;
    return !nospec && moe_deterministic && !moe_ordered && !moe_host_route && !moe_untiled &&
           !moe_fp32_io;
  }
  bool mtp_kv_wanted() const {
    return ckpt.find("mtp.fc_hidden.weight") && mtp_moe_default();
  }
  bool ngram_verify_active = false;
  bool spec_row_invariant = !env_zero("QWENOX_SPEC_ROW_INVARIANT");
  bool ngram_legacy_gdn = getenv("QWENOX_NGRAM_LEGACY_GDN") != nullptr;
  bool ngram_legacy_final = getenv("QWENOX_NGRAM_LEGACY_FINAL") != nullptr;
  bool mtp_tap_capture = false;  // prefill_chunk copies d_Rb rows into d_mtap
  bool bench_quiet = false;      // offline bench: suppress per-layer/per-run diagnostics
  int mtp_pos = 0;             // host mirror of the MTP stream position
  float* d_mR = nullptr;       // MTP hyper stream (10240)
  float* d_mRhat = nullptr;    // MTP normed stream (10240)
  // S3c: d_mR 入 SLOT_FIELDS 后指向本池的第 bound_ 行（[nslots][10240] 连续，
  // 供 draft 跨槽合批按行直读）；nslots==1 时为空、d_mR 用构造器独立分配。
  float* d_mRpool = nullptr;
  float* d_me = nullptr;       // input e-path normed embed (2560)
  float* d_meo = nullptr;      // input e-path fc_embedding out (2560)
  float* d_mnorm_e = nullptr;  // mtp.pre_fc_norm_embedding [2560] fp32
  float* d_mnorm_h = nullptr;  // mtp.pre_fc_norm_hidden [10240] fp32
  int* d_mtok = nullptr;       // device scalar: draft input token
  int* d_mpos = nullptr;       // device scalar: MTP position
  // MTP KV (standalone 1-layer pool sharing ptab, typed by QWENOX_MTP_KV_TYPE)
  // and indexer keys (view of pool layer nqsa).
  float* d_mkcf = nullptr;     // FP32 mode (kv_layer_rows, 512)
  float* d_mvcf = nullptr;
  KvQ8Block *d_mkcq = nullptr, *d_mvcq = nullptr;        // MTP Q8 KV (kv_layer_rows, 16 blocks)
  KvNvfp4Block *d_mkcn = nullptr, *d_mvcn = nullptr;     // MTP NVFP4 KV (kv_layer_rows, 32 blocks)
  uint16_t* d_mkcb = nullptr;  // MTP BF16 / FP16 storage (kv_layer_rows, 512)
  uint16_t* d_mvcb = nullptr;
  float* d_mik = nullptr;      // pooled keys (ik_layer_blocks, 128)
  int8_t* d_mik8 = nullptr;    // q8_128 pooled keys (ik_layer_blocks, 128)
  float* d_miks = nullptr;     // q8_128 pooled key scales (ik_layer_blocks)
  float* d_miraw = nullptr;    // MTP indexer raw ring (4, 128)
  float* d_minorm = nullptr;   // MTP indexer norms q[128] + k[128]
  float* d_miw = nullptr;      // MTP indexer fp32 proj (640, 2560)
  float* d_mRb = nullptr;      // batch stream (maxbatch, 10240)
  float* d_mRhatb = nullptr;   // batch normed stream
  float* d_mtap = nullptr;     // captured trunk taps (maxbatch, 10240)
  // ---- DFlash2 draft head (sidecar GGUF, 41_dflash2.inc) ----
  // Independent of MTP: a 5-block masked draft with its own KV ring and a
  // selector. Context features are HC-mean taps of trunk layers 5/15/25/35/45.
  Df2State df2;
  bool df2_init();
  void df2_capture_layer(int l, int P, int base, int mode);
  bool df2_need_mixed(int l) const;
  void df2_capture_mixed_layer(int l, int P);
  void df2_hc_capture(const std::string& prefix, int P);
  void df2_inject(int base, int P, bool verify_rows);
  void df2_inject_chunk(int base, int P);
  void df2_propose(int anchor, int g, int* drafts, bool select = true);
  template <typename Sampler>
  std::vector<int> df2_spec_loop_sample(int cur, int gen, Sampler& sampler,
                                        const std::function<bool(int, float)>& emit);
  void df2_round_dump(int round, int anchor, int g, const int* drafts);
  std::vector<int> df2_spec_loop(int cur, int gen, int gamma,
                                 const std::function<bool(int)>& emit,
                                 bool hybrid = false, int mtp_gamma = 4);
  // Offline test hook (--spec-gen + QWENOX_SPEC_FORCE=<ids file>): greedy
  // spec_loop verifies drafts against these ids instead of the trunk argmax,
  // so every γ policy commits the same trajectory (paired γ A/B without greedy
  // near-tie divergence; verify cost unchanged). Empty = off.
  std::vector<int> spec_force;
  // Stats for the most recent speculative request, emitted on the terminal
  // serve D line so clients can distinguish MTP from serial decode.
  int last_spec_rounds = 0;
  int last_spec_commit = 0;
  int last_spec_rollbacks = 0;
  int last_spec_proposed = 0;  // sum of drafts offered (D line trailing field)
  // The n-gram (prompt lookup) rounds' share of the counters above, so the
  // draft head's own acceptance can be reported apart (D line, 11-10).
  int last_ng_rounds = 0;
  int last_ng_proposed = 0;
  int last_ng_accepted = 0;  // drafts committed by n-gram rounds
  // Live progress reporting (2026-09-13): 1s-cadence prefill/decode stats on
  // stderr. Prefill is armed by serve around the prompt ingest only (never
  // for spec-verify batches) and uses NON-BLOCKING event probes — no stream
  // sync, so the pipeline is undisturbed. Decode reads the live spec
  // counters the loops bump every round.
  int prog_total = 0;         // prompt tokens to prefill this request (0=off)
  int64_t prog_base = 0;      // prompt tokens completed before current chunk
  int64_t prog_last_est = 0;  // est tokens at the last report (interval rate)
  int64_t prog_req = -1;      // request id stamped on progress lines
  std::chrono::steady_clock::time_point prog_t0, prog_last;
  // perfsnap（tooltip/悬浮窗）200ms 节奏，与 1s stderr 日志行解耦
  std::chrono::steady_clock::time_point prog_snap_last;
  int64_t prog_snap_last_est = 0;
  // A light borrower can record its own probes while the owner is parked.
  // Only [0, prog_recorded) belongs to the current chunk of this slot.
  struct LayerProbe {
    hipEvent_t end = nullptr, part[3] = {};
  };
  std::vector<LayerProbe> prog_ev;
  int prog_recorded = 0, prog_done = -1;
  int live_spec_rounds = 0;
  int live_spec_commits = 0;
  int live_spec_proposed = 0;
  // Trunk rollback checkpoint for verify: S + convst + PLE ring + trunk iraw,
  // plus a separate tiny slot for the MTP indexer ring (saved post-draft-1).
  float* d_ckpt = nullptr;
  size_t ckpt_S = 0, ckpt_convst = 0, ckpt_ring = 0, ckpt_iraw = 0;
  float* d_mring_ckpt = nullptr;  // 512 floats
  float* d_mtap_pend = nullptr;   // per-slot deferred MTP ingest taps [8][rb]
  int mtp_ing_p_ = 0;             // deferred MTP ingest token count (0 = none)
  int mtp_ing_base_ = 0;          // deferred MTP ingest base position
  std::array<int, 8> mtp_ing_toks_{};
  int* d_argmax_arr = nullptr;    // per-row verify argmax (<= 65 rows)
  int* d_tokmat = nullptr;  // D2-S3c: [8 step][8 row] batched draft argmax
  unsigned long long* d_amx_cand = nullptr;  // two-stage argmax scratch
  // GPU sampling prep (spec sampling fast path): correction lists, radix
  // top-k scratch and per-row candidate blocks. Rows are capped at 65 (ngram
  // <= 64 + 1); the dense path stays as fallback (top_k unset/>64, candidate
  // overflow).
  static constexpr int SMS_ROWS = 65, SMS_TCAP = 512, SMS_PCAP = 64, SMS_LCAP = 1024;
  static constexpr int SMS_BIAS_CAP = 20480, SMS_HIST_CAP = 120000;
  int* d_sm_ctrl = nullptr;        // [SMS_ROWS][8]
  unsigned* d_sm_hist = nullptr;   // [SMS_ROWS][4096]
  int* d_sm_cand_ids = nullptr;    // [SMS_ROWS][SMS_TCAP]
  float* d_sm_cand_vals = nullptr; // [SMS_ROWS][SMS_TCAP]
  int* d_sm_cand_n = nullptr;      // [SMS_ROWS]
  int* d_sm_bids = nullptr;        // bias list (shared per round)
  float* d_sm_bvals = nullptr;
  int* d_sm_hids = nullptr;        // penalty list from sampler hist (shared)
  float* d_sm_hvals = nullptr;
  int* d_sm_pids = nullptr;        // per-row draft-prefix penalties
  float* d_sm_pvals = nullptr;     // [SMS_ROWS][SMS_LCAP]
  int* d_sm_pn = nullptr;          // [SMS_ROWS]
  float* d_sm_scratch = nullptr;   // corrected-logits copy (lazy, corr only)
  int sm_nb = 0, sm_nh = 0;        // uploaded shared correction counts
  int sm_pcap = SMS_PCAP;          // legacy prefix / llama full-window stride
  float sm_repeat = 1.0f;          // llama repeat for shared/per-row lists
  std::vector<int> h_sm_ids;       // D2H landing + host truncation staging
  std::vector<float> h_sm_vals;
  std::vector<int> h_sm_ci;        // shared-correction upload staging
  std::vector<float> h_sm_cv;
  std::vector<int> h_sm_pi;        // prefix upload staging (separate: the
  std::vector<float> h_sm_pv;      //   shared H2D may still be in flight)
  std::vector<int> sms_out_ids;    // truncated top-k results [rows][k]
  std::vector<float> sms_out_vals;
  // Graph-tail sampling (QWENOX_SMS_GRAPH, default on when available): the
  // decode graph's tail runs the corrections + radix top-k chain itself,
  // reading a coherent control header and writing candidates into coherent
  // zero-copy memory, so the host round has no eager launches and no D2H.
  int* p_zc_sm_hdr = nullptr;      // coherent [4]: nb, nh, k, repeat bits
  int* d_zc_sm_hdr = nullptr;
  int* p_sm_cand_n_zc = nullptr;   // coherent cand_n [SMS_ROWS]
  int* d_sm_cand_n_zc = nullptr;
  int* p_sm_cand_ids_zc = nullptr; // coherent cand ids [SMS_ROWS][SMS_TCAP]
  int* d_sm_cand_ids_zc = nullptr;
  float* p_sm_cand_vals_zc = nullptr;
  float* d_sm_cand_vals_zc = nullptr;
  // Pipelined GPU self-drive sampling (QWENOX_SAMP_GPU, opt-in): the decode
  // graph's tail samples on device (RNG splitmix64 identical to the host;
  // device expf is distribution-equivalent, NOT bit-exact vs host), and the
  // host submits the next graph without waiting for the previous one.
  uint32_t* p_zc_ple_cnt = nullptr;  // monotonic ple gather counter (coherent)
  uint32_t* d_zc_ple_cnt = nullptr;
  uint8_t* p_zc_ple2 = nullptr;      // 2x ple rows double buffer (coherent)
  uint8_t* d_zc_ple2 = nullptr;
  int* p_pipe_req_base_ = nullptr;   // d_pos at pipeline start (coherent)
  int* d_pipe_req_base_ = nullptr;
  int* p_pipe_ring_tok = nullptr;    // coherent ring (128): tokens
  float* p_pipe_ring_lp = nullptr;   // coherent ring (128): logprobs
  uint32_t* p_pipe_ring_w_ = nullptr;  // ring write counter (device writes)
  uint32_t* d_pipe_ring_w_ = nullptr;
  uint64_t* p_pipe_rng_ = nullptr;   // splitmix64 state (coherent)
  uint64_t* d_pipe_rng_ = nullptr;
  float* p_pipe_out_lp_ = nullptr;   // k_samp_prepare_draw lp output buffer
  float* d_pipe_out_lp_ = nullptr;
  int* p_pipe_out_flag_ = nullptr;   // overflow flag output buffer
  int* d_pipe_out_flag_ = nullptr;
  uint16_t* d_samp_hist = nullptr;   // vocab count array for GPU-side penalties
  std::vector<int> sms_ord_;       // reused sort index scratch for samp_wait_draw
  // Direction 2A/2B optional decode weight mirrors (opt-in):
  struct RouterQ8Entry { int8_t* q = nullptr; float* sc = nullptr; };
  std::vector<RouterQ8Entry> rt_q8_;
  struct HcQ4Entry { uint8_t* data = nullptr; int st4 = 0; };
  std::unordered_map<std::string, HcQ4Entry> hc_q4_cache_;
  static bool router_q8_on() {
    static const bool v = getenv("QWENOX_ROUTER_Q8") && !env_zero("QWENOX_ROUTER_Q8");
    return v;
  }
  static bool hc_q4_on() { return false; }
  RouterQ8Entry ensure_router_q8(int l, const WView& rtw) {
    if ((int)rt_q8_.size() < g_cfg.layers) rt_q8_.resize((size_t)g_cfg.layers);
    auto& e = rt_q8_[(size_t)l];
    if (!e.q && rtw.dtype == 0 && (rtw.rows == 512 || rtw.rows == 256)) {
      DALLOC(&e.q, (size_t)rtw.rows * rtw.cols);
      DALLOC(&e.sc, (size_t)rtw.rows * 4);
      launch_k_quant_bf16_to_q8row((unsigned)rtw.rows, 1, 1, 256, 0, (const uint16_t*)rtw.data, e.q, e.sc, (int)rtw.rows, (int)rtw.cols, g_str);
    }
    return e;
  }
  HcQ4Entry ensure_hc_q4(const char* name, const WView& w) {
    auto it = hc_q4_cache_.find(name);
    if (it != hc_q4_cache_.end()) return it->second;
    HcQ4Entry e{};
    if (w.dtype == 24) {
      const int ng = (int)(w.cols >> 6);
      e.st4 = ((int)(w.cols / 2) + ng * 4 + 15) & ~15;
      DALLOC(&e.data, (size_t)w.rows * e.st4);
      const unsigned total = (unsigned)(w.rows * ng);
      launch_k_q6g64_to_q4g64((total + 255) / 256, 1, 1, 256, 0, w.data, (int)w.scale_stride, e.data, e.st4, (int)w.rows, (int)w.cols, g_str);
    } else if (w.dtype == 8 && (w.cols & 63) == 0) {
      const int ng = (int)(w.cols >> 6);
      e.st4 = ((int)(w.cols / 2) + ng * 4 + 15) & ~15;
      DALLOC(&e.data, (size_t)w.rows * e.st4);
      const unsigned total = (unsigned)(w.rows * ng);
      launch_k_q8g32_to_q4g64((total + 255) / 256, 1, 1, 256, 0, (const int8_t*)w.data,
                              (const __half*)(w.data + w.rows * w.cols), e.data, e.st4,
                              (int)w.rows, (int)w.cols, g_str);
    }
    hc_q4_cache_.emplace(name, e);
    return e;
  }
  // Rollback snapshots (spec verify): S/convst per accepted depth, indexer
  // proj rows per QSA layer. Written only when spec_snap is set. One slot's
  // verify chunk needs gamma+1 <= 9 rows (gamma <= 8); kVSnapRows reserves
  // extra rows so several slots' chunks can coexist (D2 rendezvous), each
  // slot addressing its segment via vsnap_row0_.
  // 48 = 8 slots × (gamma 5 + 1): B=8 rendezvous no longer clamps gamma
  // (24-row budget forced gamma<=2 there). Cost: +2.8 GiB arena (S0 的
  // 9→24 为 +1.73 GiB)，devarena estimate 86.4→89.2 + 4 slack = 93.2 < 95。
  // Runtime since 10-12: 48 with several slots (rendezvous), else 9 — a
  // single sequence paid ~4.4 GiB of arena for rows it never used.
  const int kVSnapRows = vsnap_rows_cfg();
  // GDN replay inputs per verify row (k_gdn_rowsave): [kVSnapRows][ngdn]
  // [g_cfg.gdn_row_f()]; replaced the per-row S snapshots [kVSnapRows][ngdn][3.1 MB].
  float* d_grow = nullptr;
  float* d_csnap = nullptr;    // [kVSnapRows][ngdn][3*10240]
  float* d_iproj_snap = nullptr;  // [nqsa][kVSnapRows][128]
  int vsnap_row0_ = 0;         // row base of the bound slot's snap segment
  bool spec_snap = false;         // set around spec verify chunks only
  // aggr 10-05 in-pass snapshot cut: the serve loop used to split the prompt
  // at the frontend snapshot point cc (prefill [0,cc), checkpoint, then a tiny
  // [cc,N) pass ~70 ms of extra TTFT). With cut_abs = cc the single pass
  // assembles the recurrent state at cc into shadow buffers instead (GDN S by
  // splitting the fused scan at the cut row, conv / PLE ring / indexer rings
  // by replaying their update with the first r rows, d_R = stream row cc-1,
  // MTP ring at cc-1); with_cut_state() swaps them in for rckpt / kvsnap.
  static constexpr int kMaxChunkCuts = 16;
  struct CutShadow {
    int idx = -1;               // index in cut_plan_
    int abs = -1;               // absolute cut position (>0)
    int r = 0;                  // chunk-local cut row in [1, P]
    bool hit = false;
    bool mtp_hit = false;
    float* h_S = nullptr;       // pinned host buffer [ngdn * 48 * 128 * 128]
    float* d_hS = nullptr;      // device-mapped alias of h_S (hipHostGetDevicePointer)
    float* d_cconvst = nullptr; // carved out of slot's d_ckpt
    float* d_cring = nullptr;
    float* d_ciraw = nullptr;
    float* d_cR = nullptr;
    float* d_cmiraw = nullptr;
  };
  int cut_abs = -1;   // legacy scalar guard (-1 = off)
  int cut_r_ = 0;     // non-zero while chunk_cuts_ is active in this chunk
  bool cut_hit = false, cut_mtp_hit = false;
  std::vector<int> cut_plan_;  // sorted absolute cut positions for current prompt
  std::function<float*(int, size_t)> cut_alloc_s_fn;
  std::function<void(int, int, bool, bool)> cut_done_fn;
  std::vector<CutShadow> chunk_cuts_;
  float *d_cS = nullptr, *d_cconvst = nullptr, *d_cring = nullptr, *d_ciraw = nullptr,
        *d_cR = nullptr, *d_cmiraw = nullptr;
  bool cut_busy = false;
  hipGraphExec_t g1_exec = nullptr, g2_exec = nullptr, gall_exec = nullptr,
                 gall_samp_exec = nullptr, gall_pipe_exec = nullptr,
                 gall_pipe_exec2 = nullptr;  // per-slot decode graphs

  // ---- Sequence slots (concurrent serve, QWENOX_PARALLEL) ----
  // Everything one sequence carries from step to step: host mirrors, GDN /
  // conv / PLE ring / indexer ring state, the KV page table (the KV pages live
  // in the shared pool, MTP layer included), the MTP indexer ring and
  // position, the verify rollback checkpoints (d_ckpt / d_mring_ckpt — D2
  // swaps slots between checkpoint save and restore), per-slot decode graphs
  // (they bake these
  // pointers) and the request-scoped flags/stats. Weights, prefill/decode
  // scratch, logits and the KV pool are shared: slots
  // time-slice the GPU and hand it over only at yield_point(), where none of
  // the shared buffers holds live data. bind(s) swaps slot s into the model
  // members, so every kernel path runs unchanged on the bound slot.
  // mrope_gen_ is NOT per slot: it is a global generation for the ropecs
  // cache key (bind also drops that cache).
  // V2 MTP drafter calibrated economic continuation gate (mtp.spec_cost.*).
  // All five f32 tensors (cal_g[50], abar_g[8], cal_s[50], abar_s[8], t[2])
  // must be present; otherwise falls back to the fixed confidence thresholds.
  // Exact marginal-value rule:
  //   T = steady-state ms/token (t_g greedy, t_s sampled)
  //   S = prod_{i=0..d} cal[floor(50 * p_i)]
  //   1) Keep vs drop token d (d >= 1): if S * T_eff < v_ms[d+2] - v_ms[d+1] + dv_ctx -> drop (return d)
  //   2) Continue to d+1 vs stop:       if S * abar[d+2] * T_eff >= H + v_ms[d+3] - v_ms[d+2] + dv_ctx -> continue (-1)
  //                                     else stop (return d+1)
  struct SpecCostCal {
    bool on = false;
    float cal_g[50] = {};
    float abar_g[8] = {};
    float cal_s[50] = {};
    float abar_s[8] = {};
    float v_ms[9] = {0.f, 13.3f, 16.9f, 20.6f, 22.7f, 25.1f, 27.4f, 29.9f, 30.8f};
    float h_g = 1.45f;
    float h_s = 1.74f;
    float t_g = 0.f;
    float t_s = 0.f;

    void init_geometry(int d_model, int experts) {
      if (experts >= 128 && d_model <= 2048) {
        // 35B-A3B HGN (gfx1151 measured VGRAPH verify + fdot2 g2_h + auto QDV1 draft)
        const float vm[9] = {0.f, 13.3f, 16.9f, 20.4f, 22.7f, 25.1f, 27.5f, 29.9f, 32.3f};
        memcpy(v_ms, vm, sizeof(v_ms));
        h_g = 1.50f;
        h_s = 1.95f;
      } else if (experts >= 128) {
        // 80B-A3B HGN
        const float vm[9] = {0.f, 24.1f, 28.4f, 32.1f, 36.0f, 40.3f, 44.7f, 49.5f, 55.2f};
        memcpy(v_ms, vm, sizeof(v_ms));
        h_g = 1.28f;
        h_s = 2.00f;
      } else {
        // Dense 27B
        const float vm[9] = {0.f, 69.5f, 73.1f, 76.7f, 80.3f, 83.9f, 87.5f, 91.1f, 94.6f};
        memcpy(v_ms, vm, sizeof(v_ms));
        h_g = 2.06f;
        h_s = 2.50f;
      }
    }

    static float ctx_row_extra(int ctx_pos) {
      if (ctx_pos < 16384) return 0.f;
      const float ex = ((float)ctx_pos * 0.03035f - 497.37f) * 0.001f;
      return ex > 0.f ? ex : 0.f;
    }

    float cal(bool sample, float p) const {
      int b = (int)(p * 50.f);
      if (b < 0) b = 0;
      if (b > 49) b = 49;
      return sample ? cal_s[b] : cal_g[b];
    }

    // Returns -1 to continue drafting step d+1, or >=1 (either d if dropping
    // token d, or d+1 if keeping token d and stopping).
    int step_decision(bool sample, int d, int gd, float p_obs, float& s_acc,
                      int ctx_pos = 0) const {
      const float a = cal(sample, p_obs);
      s_acc *= a;
      const int k = d + 1;
      const float dv_ctx = ctx_row_extra(ctx_pos);
      const float T_eff = (sample ? t_s : t_g) + 1.37f * dv_ctx;
      const float H = sample ? h_s : h_g;
      // Decision 1 (d >= 1): drop just-drafted token d if its marginal value < marginal verify cost
      if (d >= 1 && d <= 6) {
        const float dv_keep = (v_ms[d + 2] - v_ms[d + 1]) + dv_ctx;
        if (s_acc * T_eff < dv_keep) return d;
      }
      if (k >= gd || d >= 6) return k;
      // Decision 2: continue drafting token d+1 iff expected value >= draft + marginal verify cost
      const float* abar = sample ? abar_s : abar_g;
      const float s_next = s_acc * abar[d + 2];
      const float dv_next = (v_ms[d + 3] - v_ms[d + 2]) + dv_ctx;
      if (s_next * T_eff >= H + dv_next) return -1;
      return k;
    }

    // Greedy only. Dropping a sampled token based on its own probability
    // would change the proposal law used by rejection sampling.
    int greedy_decision(int d, int cap, float p, float& survival, int ctx_pos,
                        float stop, float floor) const {
      if (floor > 0.f && p < floor) return d;
      if (on) return step_decision(false, d, cap, p, survival, ctx_pos);
      return (d + 1 == cap || p < stop) ? d + 1 : -1;
    }
  };
  SpecCostCal spec_cost_;

  // Cost-gated lossless Prompt Lookup Decoding (PLD): 0 ms suffix match + copy
  // pointer from recent token history, gated by Halogen lookup893 per-step
  // Bernoulli EWMA and verify cost surplus (hands back to MTP if surplus <= 0).
  struct PldCostCtl {
    double acc_ema = 3.6;    // Halogen lookup893 prior: r0 = 3.6 / 4.0 = 0.90
    double prop_ema = 4.0;
    int64_t copy_pos = -1;   // continuation cursor inside chist after full-accept PLD
    long rounds = 0;
    long drafted = 0;
    long accepted = 0;
    long from_copy = 0;
    long ceded = 0;          // matches handed back to MTP by cost gate

    void reset() {
      acc_ema = 3.6;
      prop_ema = 4.0;
      copy_pos = -1;
      rounds = drafted = accepted = from_copy = ceded = 0;
    }

    // Per-observed-step Bernoulli EWMA (only the a accepted tokens + the 1
    // tested rejection position are observed; untested tail behind a rejection
    // is never penalized).
    void update(int acc, int prop) {
      ++rounds;
      drafted += prop;
      accepted += acc;
      const int n_obs = acc + (acc < prop ? 1 : 0);
      for (int c = 0; c < n_obs; ++c) {
        acc_ema = acc_ema * 0.97 + (c < acc ? 1.0 : 0.0);
        prop_ema = prop_ema * 0.97 + 1.0;
      }
      if (acc == prop && copy_pos >= 0) {
        copy_pos += (int64_t)prop + 1;
      } else {
        copy_pos = -1;
      }
    }

    static bool sampled_on() {
      static const bool on = !env_zero("QWENOX_PLD_SAMPLED");
      return on;
    }

    static bool greedy_on() {
      static const bool on = !env_zero("QWENOX_PLD_GREEDY");
      return on;
    }

    // Search backward in recent chist (up to 16384 tokens) for a copy-pointer
    // continuation or the most recent >=4-gram match ending with (c3, c2, c1, cur).
    // Picks optimal length m* in 1..min(L, max_m) maximizing E(m) * T - v_ms[m+1] - c_ov;
    // returns 0 (with gentle prior relaxation) if surplus <= 0.
    int propose(const std::vector<int64_t>& chist, int cur, int max_m,
                const SpecCostCal& sc, bool sample, int ctx_pos,
                std::vector<int>& out, const std::unordered_set<int>* eos = nullptr) {
      out.clear();
      const size_t n = chist.size();
      if (max_m < 1 || n < 4) return 0;
      const int cap = std::min(max_m, 7);
      size_t best_pos = 0;
      bool found = false;
      bool used_copy = false;
      if (copy_pos >= 0 && (size_t)copy_pos + 1 < n && chist[(size_t)copy_pos] == (int64_t)cur) {
        best_pos = (size_t)copy_pos;
        found = true;
        used_copy = true;
      } else {
        copy_pos = -1;
        const int64_t c0 = (int64_t)cur;
        const int64_t c1 = chist[n - 1];
        const int64_t c2 = chist[n - 2];
        const int64_t c3 = chist[n - 3];
        const size_t lo = (n > 16384) ? (n - 16384) : 3;
        for (size_t i = n - 1; i >= lo; --i) {
          if (chist[i] == c0 && chist[i - 1] == c1 && chist[i - 2] == c2 && chist[i - 3] == c3) {
            if (i + 1 < n) {
              best_pos = i;
              found = true;
              break;  // most recent >=4-gram match wins immediately
            }
          }
          if (i == lo) break;
        }
      }
      if (!found) return 0;
      const int avail = std::min(cap, (int)(n - 1 - best_pos));
      if (avail < 1) return 0;
      int L = avail;
      if (eos) {
        for (int j = 0; j < avail; ++j) {
          if (eos->count((int)chist[best_pos + 1 + (size_t)j])) {
            L = j + 1;
            break;
          }
        }
      }
      double r = prop_ema > 1e-9 ? acc_ema / prop_ema : 0.0;
      if (r < 0.0) r = 0.0;
      if (r > 1.0) r = 1.0;
      const double dv_ctx = (double)SpecCostCal::ctx_row_extra(ctx_pos);
      const double T_ref = (sc.on ? (double)(sample ? sc.t_s : sc.t_g)
                                  : (sample ? 10.2 : 9.8)) + 1.37 * dv_ctx;
      const double c_ov = 0.97;
      double best_surplus = 0.0;
      int best_m = 0;
      double e_tok = 1.0;
      double r_pow = 1.0;
      for (int m = 1; m <= L; ++m) {
        r_pow *= r;
        e_tok += r_pow;
        const double v_cost = (double)sc.v_ms[m + 1] + (double)m * dv_ctx;
        const double surplus = e_tok * T_ref - v_cost - c_ov;
        if (surplus > best_surplus) {
          best_surplus = surplus;
          best_m = m;
        }
      }
      if (best_m <= 0) {
        ++ceded;
        copy_pos = -1;
        // Exact Halogen lookup893 relaxation toward prior (3.6, 4.0)
        acc_ema = acc_ema * 0.97 + 0.108;
        prop_ema = prop_ema * 0.97 + 0.120;
        return 0;
      }
      copy_pos = (int64_t)best_pos;
      if (used_copy) ++from_copy;
      out.resize((size_t)best_m);
      for (int j = 0; j < best_m; ++j) out[(size_t)j] = (int)chist[best_pos + 1 + (size_t)j];
      return best_m;
    }
  };
  PldCostCtl pld_ctl_;

  static constexpr int kVGMaxP = 16;   // graphs for P in [2, 16]
  static constexpr int kVGMaxSeg = 16; // 1 + layers/4 QSA segments
  struct VGraph {
    hipGraphExec_t seg[kVGMaxSeg] = {};
    int nseg = 0;  // 0 = not built, -1 = capture failed (permanent fallback)
    bool one_seg = false;  // true = single full-pass graph (all 48 layers + logits)
    // Host-side HC inject-partials pipeline state as the captured sequence
    // left it after each segment (graph replay runs no host code, so
    // vgraph_run restores this after each launch; otherwise the eager
    // inter-segment norm would misjudge have_p and recompute the inject
    // GEMM — same math, different summation order, different bits).
    int bnd_injp_cur[kVGMaxSeg] = {};
    std::string bnd_injp_for[kVGMaxSeg];
  };
  std::array<VGraph, kVGMaxP - 1> vg_{};       // sparse verify graphs (base >= g_index_first)
  std::array<int, kVGMaxP - 1> vg_warm_{};     // eager rounds per P (sparse warmup)
  std::array<VGraph, kVGMaxP - 1> vgd_{};      // dense short-ctx verify graphs (base+P <= g_index_first)
  std::array<int, kVGMaxP - 1> vgd_warm_{};    // eager rounds per P (dense warmup)
  std::array<hipGraphExec_t, 2> mg_exec_{};      // per-slot MTP step graphs (0=d_R, 1=d_mR)
  std::array<int8_t, 2> mg_state_{};             // 0=cold, 1=warmed, 2=ready, -1=failed
  std::array<hipGraphExec_t, 2> mg_samp_exec_{}; // per-slot MTP step + zero-copy top-k graphs
  std::array<int8_t, 2> mg_samp_state_{};        // 0=cold, 1=warmed, 2=ready, -1=failed
#define QWENOX_SLOT_FIELDS(X)                                                    \
  X(pos) X(ple_ringpos) X(chist) X(ngram) X(jx_ngram) X(ng_gate) X(ng_cs) X(pld_ctl_) X(mtp_pos) \
  X(kv_seq) X(d_ptab)                                                         \
  X(mrope_active_) X(rope_delta_) X(mrope_pos_) X(mrope_grids_) X(d_rdelta)   \
  X(img_inj) X(img_hash_) X(img_single_hashes_) X(img_prefix_hashes_) X(d_img_emb) X(img_emb_rows) X(img_emb_cap) \
  X(mtp_tap_capture) X(spec_snap) X(vsnap_row0_) X(ngram_verify_active)       \
  X(cut_abs) X(cut_r_) X(cut_hit) X(cut_mtp_hit) X(cut_plan_)                 \
  X(cut_alloc_s_fn) X(cut_done_fn) X(d_mR)                                    \
  X(prog_total) X(prog_base) X(prog_last_est) X(prog_req) X(prog_t0) X(pf_end) \
  X(prog_ev) X(prog_recorded) X(prog_done) \
  X(prog_last) X(prog_snap_last) X(prog_snap_last_est) X(last_spec_rounds) X(last_spec_commit) X(last_spec_rollbacks) \
  X(last_spec_proposed) X(last_ng_rounds) X(last_ng_proposed)                \
  X(last_ng_accepted) X(live_spec_rounds) X(live_spec_commits)                \
  X(live_spec_proposed) X(g1_exec) X(g2_exec) X(gall_exec) X(gall_samp_exec)   \
  X(gall_pipe_exec) X(gall_pipe_exec2) X(vg_) X(vg_warm_) X(vgd_) X(vgd_warm_) X(mg_exec_) X(mg_state_) X(mg_samp_exec_) X(mg_samp_state_) X(d_S) X(d_S_bf16) X(s_bf16_valid) X(d_convst) X(d_ring) X(d_iraw) X(d_R) X(d_pos) X(d_ringpos) \
  X(d_miraw) X(d_mpos) X(d_ckpt) X(d_mring_ckpt) X(d_mtap_pend) X(mtp_ing_p_) X(mtp_ing_base_) X(mtp_ing_toks_)
  struct SeqState {
#define QWENOX_SLOT_DECL(f) decltype(GpuModel::f) f{};
    QWENOX_SLOT_FIELDS(QWENOX_SLOT_DECL)
#undef QWENOX_SLOT_DECL
  };
  // Invariant: the bound slot's state is in the members and slots_[bound_]
  // holds a placeholder; every other slots_[i] holds slot i's state.
  std::vector<SeqState> slots_;
  int nslots = 1, bound_ = 0;
  void swap_slot(SeqState& s) {
    using std::swap;
#define QWENOX_SLOT_SWAP(f) swap(f, s.f);
    QWENOX_SLOT_FIELDS(QWENOX_SLOT_SWAP)
#undef QWENOX_SLOT_SWAP
  }
  void bind(int s) {
    if (s == bound_) return;
    gdn_s_to_f32();
    // All slots execute on the same stream g_str (se_st_ joins g_str before
    // moe returns), so GPU stream ordering already serializes outgoing vs
    // incoming slot work without a full-device stall. QWENOX_BIND_SYNC=1
    // restores the legacy hipDeviceSynchronize() for diagnostics.
    static const bool bind_sync =
        getenv("QWENOX_BIND_SYNC") && !env_zero("QWENOX_BIND_SYNC");
    if (bind_sync) CK(hipDeviceSynchronize());
    swap_slot(slots_[(size_t)bound_]);  // members <- placeholder
    swap_slot(slots_[(size_t)s]);       // members <- slot s
    bound_ = s;
    ropecs_base_ = -1;   // rope cos/sin table belongs to the previous slot
    xf16_src = nullptr;  // so does the bf16 conversion cache
    viz::ensure(s);      // QWENOX_VIZ: slot ring exists before any capture on it
  }

  // D2-S1c: per-slot state accessors for multi-segment verify. The bound
  // slot's state lives in the members (bind() swaps it in), every other
  // slot's in slots_[s]. slot_f(bound_) reads the member, so code written
  // against these accessors behaves exactly like the member path whenever
  // the segment's slot is the bound one.
#define QWENOX_SLOT_ACC(f)                                                     \
  auto& slot_##f(int s) { return s == bound_ ? f : slots_[(size_t)s].f; }      \
  const auto& slot_##f(int s) const {                                         \
    return s == bound_ ? f : slots_[(size_t)s].f;                              \
  }
  QWENOX_SLOT_FIELDS(QWENOX_SLOT_ACC)
#undef QWENOX_SLOT_ACC
  // Paged-KV fast path for large prefill chunks: when the live sequence's
  // pages are the identity map, the kernels' legacy ptab==nullptr addressing
  // reads/writes the same bytes and skips the per-block lookup. Decode,
  // verify and graph-captured paths (P < 256) keep the real table so baked
  // pointers stay valid; the scrambled self-test (kv_mode==2) also keeps it.
  const int* slot_ptab_eff(int s, int P) {
    if (!kv_paged) return nullptr;
    if (kv_mode == 2 || P < 256) return slot_d_ptab(s);
    if (env_zero("QWENOX_KV_IDENTITY")) return slot_d_ptab(s);  // A/B escape
    if (slot_kv_seq(s).identity) return nullptr;
    return slot_d_ptab(s);
  }
  // Greedy draft chain without per-step D2H: step j reads step j-1's argmax
  // via D2D, one blocking D2H collects the chain. 0 restores per-step sync.
  const bool draft_desync =
      !getenv("QWENOX_DRAFT_DESYNC") || atoi(getenv("QWENOX_DRAFT_DESYNC")) != 0;
  // Draft-only vocab subset (first N rows of lm_head, FR-Spec style): greedy
  // draft argmax over the subset; verify is untouched, so committed output is
  // unchanged even when the true argmax lies outside. 0 = full vocab.
  // Greedy argmax path only; sampling drafts keep the full distribution.
  const int draft_vocab = [] {
    const char* e = getenv("QWENOX_DRAFT_VOCAB");
    return e ? atoi(e) : 0;
  }();

  explicit GpuModel(const Checkpoint& c, int mc, bool want_ple = true)
      : ckpt(c), ple_on(want_ple), maxctx(mc) {
    rope_tab_ensure_all(g_cfg.rope_theta, g_cfg.rotary_dim);
    CK(hipStreamSynchronize(nullptr));
    // Prefill workspace is sized by maxbatch, NOT maxctx: long prompts are
    // processed in maxbatch-token chunks via the same continuation path as
    // KV reuse, so a 256K context costs chunk-sized workspace (~4.5 GB at
    // 8192) instead of ~541 KB/token of context.
    maxbatch = eff_maxbatch(maxctx);
    maxbatch_cap = std::min(maxctx, maxbatch + eff_tail_slack());
    const int rb = g_cfg.rb(), gd = g_cfg.d;
    const int nqkv = g_cfg.gdn_nqkv(), gv = g_cfg.gdn_v(), hv = g_cfg.gdn_hv;
    const int qq = g_cfg.qsa_q(), qqg = g_cfg.qsa_qg();
    DALLOC(&d_R, rb * 4);
    DALLOC(&d_Rhat, rb * 4);
    DALLOC(&d_x, rb * 4);
    DALLOC(&d_y, rb * 4);
    DALLOC(&d_emb, gd * 4);
    DALLOC(&d_t320, g_cfg.gr_rank * 4);
    DALLOC(&d_G, rb * 4);
    DALLOC(&d_w4, 16);
    DALLOC(&d_qkv, nqkv * 4);
    DALLOC(&d_g48, hv * 4);
    DALLOC(&d_beta48, hv * 4);
    DALLOC(&d_z, std::max(gv, qq) * 4);
    int ngdn = g_cfg.layers - g_cfg.layers / 4;
    DALLOC(&d_S, (size_t)ngdn * hv * 128 * 128 * 4);
    CK(hipMemset(d_S, 0, (size_t)ngdn * hv * 128 * 128 * 4));
    if (gdn_state_bf16_on()) {
      DALLOC(&d_S_bf16, (size_t)ngdn * hv * 128 * 128 * 2);
      CK(hipMemset(d_S_bf16, 0, (size_t)ngdn * hv * 128 * 128 * 2));
      fprintf(stderr, "gdn state: BF16 decode mirror enabled (QWENOX_GDN_STATE_BF16=1)\n");
    }
    DALLOC(&d_convst, (size_t)ngdn * 3 * nqkv * 4);
    CK(hipMemset(d_convst, 0, (size_t)ngdn * 3 * nqkv * 4));
    DALLOC(&d_convw, (size_t)ngdn * nqkv * 4 * 4);
    DALLOC(&d_Alog, (size_t)ngdn * hv * 4);
    DALLOC(&d_dtbias, (size_t)ngdn * hv * 4);
    DALLOC(&d_gdnnorm, (size_t)ngdn * 128 * 4);
    // ---- prefill batch buffers (Phase 3a), allocated once at maxctx ----
    // 提到最前（紧随权重 arena）：批缓冲的 gemm 速度随 arena 内绝对地址升高
    // 单调变差（139264 pads 1→12 GiB 实测稳态 1310→1240 tok/s、gdn:proj
    // 2257→2639 ms，无周期）；而 maxctx 尺寸的 KV/ik/vcbt/iscores 对位置
    // 不敏感（qsa:flash/idx 在两位形间不变）。固定低位摆放同时让布局与
    // maxctx 无关——此前 262144 仅因这些缓冲被 maxctx 增长顶高 5.21 GiB
    // 就掉 14%（1464.5→1253.8 tok/s @128k，E1 用 QWENOX_PAD_BATCH 复现）。
    // QWENOX_PAD_BATCH (bytes)：调试开关——哑分配整体推移批缓冲的 arena 偏移。
    {
      const char* pbs = getenv("QWENOX_PAD_BATCH");
      if (pbs && atoll(pbs) > 0) {
        void* pad_dummy = nullptr;
        DALLOC(&pad_dummy, (size_t)atoll(pbs));
      }
    }
    {
      size_t BP = (size_t)maxbatch_cap;
      DALLOC(&d_Rb, BP * rb * 4);
      DALLOC(&d_Rhatb, BP * rb * 4);
      DALLOC(&d_xb, BP * gd * 4);
      DALLOC(&d_yb, BP * gd * 4);
      DALLOC(&d_Gb, BP * rb * 4);
      DALLOC(&d_t320b, BP * g_cfg.gr_rank * 4);
      DALLOC(&d_w4b, BP * 4 * 4);
      DALLOC(&d_injp[0], BP * 16 * 4);
      DALLOC(&d_injp[1], BP * 16 * 4);
      DALLOC(&d_qkvb, BP * nqkv * 4);
      DALLOC(&d_zb, BP * std::max(gv, qq) * 4);
      DALLOC(&d_g48b, BP * hv * 4);
      DALLOC(&d_beta48b, BP * hv * 4);
      DALLOC(&d_qgb, BP * qqg * 4);
      DALLOC(&d_qsb, BP * qq * 4);
      DALLOC(&d_gsb, BP * qq * 4);
      DALLOC(&d_kbb, BP * 512 * 4);
      DALLOC(&d_vbb, BP * 512 * 4);
      DALLOC(&d_ropecs, BP * 32 * sizeof(float2));
      DALLOC(&d_attnb, BP * std::max(gv, qq) * 4);
      DALLOC(&d_routerb, BP * 512 * 4);
      DALLOC(&d_topidsb, BP * 16 * 4);
      DALLOC(&d_topwb, BP * 16 * 4);
      DALLOC(&d_slot_order, 256 * 4);  // k_moe_sort_slots 输出（P*k ≤ 256）
      DALLOC(&d_pair_a, 256 * 4);      // k_moe_pair_slots 输出（同上限）
      DALLOC(&d_pair_b, 256 * 4);
      DALLOC(&d_ngrp, 4);
      // Fused down reuses the otherwise idle gate/up workspace for pair outputs.
      // B1：v2+w4b pairs 全 f16（guvb_f16_env，与 30_host_util 估算同步）后按
      // f16 尺寸分配，省一半；任一回退 env 在位则保持 f32 全尺寸。
      const size_t guvb_bytes = std::max<size_t>(
          (size_t)BP * g_cfg.topk * (moe_deterministic ? (size_t)gd : (size_t)g_cfg.moe_mid * 2) *
              (guvb_f16_env() ? 2 : 4),
          std::min<size_t>(BP, 48) * g_cfg.topk * (size_t)gd * 4);
      DALLOC(&d_guvb, guvb_bytes);
      DALLOC(&d_hidb, BP * g_cfg.topk * g_cfg.moe_mid * 4);
      DALLOC(&d_moeaccb, BP * gd * 4);
      DALLOC(&d_eyb, BP * gd * 4);
      DALLOC(&d_sgb, BP * 4);
      DALLOC(&d_eb, BP * gd * 4);
      CK(hipHostMalloc((void**)&ple_eb, BP * gd * 4, hipHostMallocDefault));
      CK(hipHostGetDevicePointer((void**)&ple_eb_dev, ple_eb, 0));
      CK(hipHostMalloc((void**)&ple_eb2, BP * gd * 4, hipHostMallocDefault));
      CK(hipHostGetDevicePointer((void**)&ple_eb_dev2, ple_eb2, 0));
      CK(hipHostMalloc((void**)&ple_eb3, BP * gd * 4, hipHostMallocDefault));
      CK(hipHostGetDevicePointer((void**)&ple_eb_dev3, ple_eb3, 0));
      CK(hipEventCreateWithFlags(&ple_stg_ev[0], hipEventDisableTiming));
      CK(hipEventCreateWithFlags(&ple_stg_ev[1], hipEventDisableTiming));
      CK(hipEventCreateWithFlags(&ple_stg_ev[2], hipEventDisableTiming));
      DALLOC(&d_wbf16, (size_t)64 << 20);  // fits q_proj 12288x2560 bf16
      DALLOC(&d_xbf16, BP * std::max(rb, nqkv) * 2);
      DALLOC(&d_xbf16b, BP * std::max(gv, qq) * 2);
      if (gemm_splitk_on()) DALLOC(&d_skx, BP * std::max(gv, qq) * 2);
      if (prefill_fused) DALLOC(&d_Rhatbf16, BP * rb * 2);
      if (prefill_fused) DALLOC(&d_hcsc, BP * 4 * 4);
      DALLOC(&d_tokidx, BP * g_cfg.topk * 4);
      DALLOC(&d_pweight, BP * g_cfg.topk * 4);
      DALLOC(&d_eoff, (g_cfg.experts + 1) * 4);
      if (moe_deterministic) DALLOC(&d_pairids, BP * g_cfg.topk * 4);
      if (!moe_host_route && !moe_ordered) moe_routing.init(BP * g_cfg.topk, g_cfg.experts);
      if (!moe_untiled && !moe_ordered) {
        DALLOC(&d_moetiles, ((BP * g_cfg.topk + 63) / 64 + g_cfg.experts) * sizeof(MoeTile));
        DALLOC(&d_moentiles, sizeof(int));
      }
      if (moe_lt && g_cfg.topk == 10 && moe_deterministic && !moe_host_route && !moe_ordered) {
        // 4-expert dequant groups: scratch stays MALL-resident between dequant
        // and its GEMMs (measured in tools/moe_lt_bench.cu). QWENOX_MOE_LT_OVL
        // doubles it for the A/B slot rotation of the overlap pipeline.
        DALLOC(&d_moexg, (size_t)BP * g_cfg.topk * g_cfg.d * 2);
        DALLOC(&d_moewup, (size_t)4 * 2 * g_cfg.moe_mid * g_cfg.d * 2 * (moe_lt_ovl ? 2 : 1));
        DALLOC(&d_moewdn, (size_t)4 * g_cfg.d * g_cfg.moe_mid * 2 * (moe_lt_ovl ? 2 : 1));
        if (moe_lt_cmp) {
          DALLOC(&d_hidb2, (size_t)BP * g_cfg.topk * g_cfg.moe_mid * 2);
          DALLOC(&d_pairs2, (size_t)BP * g_cfg.topk * g_cfg.d * 4);
          DALLOC(&d_cmpi, 8);
        }
      }
      DALLOC(&d_convb, BP * nqkv * 4);
      DALLOC(&d_gdn_ws, (size_t)hv * 2 * 64 * 128 * 4);
      if (!gdn_nosplit && !gdn_loop && !gdn_fused)  // fused needs no ws; streaming caps it at window chunks (15.05 MiB @4); pipeline double-buffers the slots
        DALLOC(&d_gdn_split_ws,
                     (size_t)(gdn_stream ? std::min<size_t>(gdn_window_chunks, (BP + 63) / 64)
                                         : (BP + 63) / 64) * hv * GDN_SPLIT_WS_FLOATS * 4 *
                         (gdn_pipe ? 2 : 1));
      DALLOC(&d_keysb, BP * rb * 4);
      DALLOC(&d_plevb, BP * gd * 4);
      DALLOC(&d_qnb, BP * rb * 4);
      DALLOC(&d_Ub, BP * rb * 4);
      DALLOC(&d_Unb, BP * rb * 4);
      DALLOC(&d_convoutb, BP * rb * 4);
      // d_posarr/d_ringarr are indexed by ABSOLUTE position (qsa_loop debug,
      // ple_gpu_t): they stay maxctx-sized. d_tokarr only ever holds one
      // prefill chunk.
      DALLOC(&d_posarr, (size_t)maxctx * 4);
      DALLOC(&d_ringarr, (size_t)maxctx * 4);
      DALLOC(&d_tokarr, BP * 4);
      DALLOC(&d_img_inj, BP * sizeof(int2));  // vision injection map
      std::vector<int> h(maxctx);
      for (int i = 0; i < maxctx; i++) h[i] = i;
      CK(hipMemcpy(d_posarr, h.data(), (size_t)maxctx * 4, hipMemcpyHostToDevice));
      for (int i = 0; i < maxctx; i++) h[i] = i % 9;
      CK(hipMemcpy(d_ringarr, h.data(), (size_t)maxctx * 4, hipMemcpyHostToDevice));
      if (rocblas_create_handle(&rbh) != rocblas_status_success) {
        fprintf(stderr, "rocblas_create_handle failed\n");
        exit(1);
      }
      if (hipblasLtCreate(&lth) != HIPBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "hipblasLtCreate failed\n");
        exit(1);
      }
      DALLOC(&d_ltws, lt_ws_bytes);
      // dlut 小分配一律放 WS 末尾：插在中间会把其后所有缓冲推开（256 B 对齐后
      // 768 B），gdn/gr 工作区地址敏感（§13.8：P=2048 hc +20 µs/tok 的成因）。
      DALLOC(&d_dlut_tiles, (BP / 64 + 2) * sizeof(MoeTile));
      DALLOC(&d_dlut_nt, sizeof(int));
      if (!moe_untiled && !moe_ordered) {  // hybrid MoE tiling (WS end: keep the layout above)
        DALLOC(&d_moetilesA, (size_t)g_cfg.experts * sizeof(MoeTile));
        DALLOC(&d_moentilesA, sizeof(int));
      }
      if (dpf_env()) {  // dense dequant look-ahead slots (WS end, see dpf_*)
        dpf_bytes_ = dpf_plan();
        if (dpf_bytes_) {
          DALLOC(&dpf_slot_[0], dpf_bytes_);
          DALLOC(&dpf_slot_[1], dpf_bytes_);
          int lo = 0, hi = 0;
          CK(hipDeviceGetStreamPriorityRange(&lo, &hi));
          if (getenv("QWENOX_DPF_LOWPRIO"))
            CK(hipStreamCreateWithPriority(&dpf_st_, hipStreamNonBlocking, lo));
          else
            CK(hipStreamCreateWithFlags(&dpf_st_, hipStreamNonBlocking));
          fprintf(stderr, "dpf: stream priority range least=%d greatest=%d%s\n", lo, hi,
                  getenv("QWENOX_DPF_LOWPRIO") ? " (side stream = least)" : "");
          for (int i = 0; i < 2; i++) {
            CK(hipEventCreateWithFlags(&dpf_free_[i], hipEventDisableTiming));
            CK(hipEventCreateWithFlags(&dpf_ready_[i], hipEventDisableTiming));
          }
          fprintf(stderr, "dpf: dense dequant look-ahead on, 2 x %.1f MiB slots\n",
                  dpf_bytes_ / 1048576.0);
        }
      }
      if ((moe_a4_env() && g_hgn_v2 && moe_q4w) || gg_a4_env()) {  // A4 (WS end, opt-in)
        const size_t d = g_cfg.d, km = (size_t)g_cfg.topk * g_cfg.moe_mid;
        DALLOC(&d_a4x, BP * d / 2);
        DALLOC(&d_a4xs, BP * (d / 128) * 4);
        DALLOC(&d_a4h, BP * km / 2);
        DALLOC(&d_a4hs, BP * (km / 128) * 4);
        if (gg_on()) {
          fprintf(stderr,
                  "警告: QWENOX_GG_A4 已废弃（KLD +0.13 换 prefill +4%%，见 "
                  "29_kernels_moe_gg_iu4.inc），禁止用于生产或测速口径\n");
          DALLOC(&d_gg_qt, 3 * 8192);
          gg_init_qtab(moegg::kIq4nl, d_gg_qt + 0 * 8192, 9.0f, g_str);
          gg_init_qtab(moegg::kIq4xs, d_gg_qt + 1 * 8192, 9.0f, g_str);
          gg_init_qtab(moegg::kIq3s, d_gg_qt + 2 * 8192, 9.0f, g_str);
        }
      }
    }
    int nqsa = g_cfg.layers / 4;  // 12
    kv_nl = nqsa + (mtp_kv_wanted() ? 1 : 0);
    {
      const char* pe = getenv("QWENOX_KV_PAGED");
      int mode = pe ? atoi(pe) : 0;
      // A1c: the BF16 cache is paged on the k_qsa_flash (dense / decode) and
      // k_qsa_wmma<*, true> (sparse prefill, with or without BTV) kernels.
      // The union / wmma6 / k_qsa_flash_bf16 sparse kernels are not paged.
      const bool bf16_ok = qsa_dense || (qsa_wmma && !qsa_wmma6);  // union: paged since aggr
      const bool need_bf16_pg = (!qsa_kv_q8 && !qsa_kv_nvfp4 && !qsa_kv_fp16 && !qsa_kv_fp32) ||
                                (kv_nl > nqsa && !mtp_kv_q8 && !mtp_kv_nvfp4 && !mtp_kv_fp16 && !mtp_kv_fp32);
      if (mode && need_bf16_pg && !bf16_ok) {
        fprintf(stderr, "[kvpage] QWENOX_KV_PAGED ignored: with BF16 KV, paging "
                        "needs QWENOX_QSA_DENSE or the WMMA sparse path without "
                        "WMMA6\n");
        mode = 0;
      }
      kv_paged = mode != 0;
      kv_mode = mode;
      kv_lpages = (maxctx + KV_PAGE - 1) / KV_PAGE;
      // A3: at least one full-length sequence; pinned checkpoints share the
      // pool (QWENOX_KV_POOL_TOKENS enlarges it); +1 physical guard page.
      kv_pool_pages = kv_pool_pages_for(maxctx);
      kv_layer_rows =
          kv_paged ? (size_t)(kv_pool_pages + 1) * KV_PAGE : (size_t)maxctx;
      if (kv_paged) {
        kv_pool.init(kv_pool_pages, mode == 2 ? 2 : 1);
        kv_seq.init(kv_lpages, kv_pool.guard());
        DALLOC(&d_ptab, (size_t)kv_lpages * 4);
        CK(hipMemcpy(d_ptab, kv_seq.tab.data(), (size_t)kv_lpages * 4,
                     hipMemcpyHostToDevice));
        fprintf(stderr,
                "[kvpage] paged QSA KV on: %d pages x %d tokens (+1 guard), "
                "on-demand alloc=%s, kv=%s\n",
                kv_pool_pages, KV_PAGE,
                mode == 2 ? "scrambled+fifo(self-test)" : "lowest-first",
                qsa_kv_nvfp4 ? "nvfp4 (e2m1 g16, no BF16 twin)" : (qsa_kv_q8 ? "q8g32 (no BF16 twin)" : (qsa_kv_fp16 ? (qsa_wmma_btv ? "fp16+btv" : "fp16") : (qsa_kv_fp32 ? "fp32" : (qsa_wmma_btv ? "bf16+btv" : "bf16")))));
        if (kv_pool_pages > kv_lpages)
          fprintf(stderr, "[kvpage] pool enlarged: %d pages = %.2fx one sequence "
                          "(QWENOX_KV_POOL_TOKENS)\n",
                  kv_pool_pages, (double)kv_pool_pages / kv_lpages);
      }
    }
    if (!qsa_dense) {
      index_blocks = (maxctx + 3) / 4;
      ik_layer_blocks = kv_paged ? (size_t)(kv_pool_pages + 1) * KV_PAGE_BLOCKS
                                 : (size_t)index_blocks;
      // A1b: per-query indexer buffers are batch-local (row = abs - base), so
      // they are sized by one prefill chunk (maxbatch_cap), not by maxctx.
      // At 256K ctx / 16K chunk this is ~1.6 GB less. d_ik (per-block keys
      // of the whole history) stays maxctx-sized.
      DALLOC(&d_iproj, (size_t)maxbatch_cap * 640 * 4);
      const bool want_index_q8 = !env_zero("QWENOX_INDEX_Q8") &&
                                 !env_zero("QWENOX_INDEX_F16") &&
                                 !env_zero("QWENOX_INDEX_DEC_FAST") &&
                                 index_score64 && index_sel2p && index_fast &&
                                 getenv("QWENOX_INDEX_OLDSEL") == nullptr &&
                                 getenv("QWENOX_MTP_INDEX_SGEMM") == nullptr;
      if (want_index_q8) {
        DALLOC(&d_iq8, (size_t)maxbatch_cap * 512);
        DALLOC(&d_iqs, (size_t)maxbatch_cap * 4 * 4);
        DALLOC(&d_ik8, (size_t)kv_nl * ik_layer_blocks * 128);
        DALLOC(&d_iks, (size_t)kv_nl * ik_layer_blocks * 4);
        if (kv_paged) {
          DALLOC(&d_ikg8, (size_t)index_blocks * 128);
          DALLOC(&d_ikgs, (size_t)index_blocks * 4);
        }
        fprintf(stderr, "indexer: q8_128 (132 B/block, %.3f GiB; sudot4 decode + iu8 WMMA prefill)\n",
                (double)kv_nl * ik_layer_blocks * 132.0 / (1ull << 30));
      } else {
        DALLOC(&d_iq, (size_t)maxbatch_cap * 512 * 4);
        DALLOC(&d_ik, (size_t)kv_nl * ik_layer_blocks * 128 * 4);
        if (kv_paged) DALLOC(&d_ikg, (size_t)index_blocks * 128 * 4);
        // C1 f16 twins（门控与 30_host_util.inc 的 arena 估算同步）
        if (!env_zero("QWENOX_INDEX_F16") && index_score64 && index_sel2p &&
            getenv("QWENOX_INDEX_OLDSEL") == nullptr) {
          DALLOC(&d_iqh, (size_t)maxbatch_cap * 512 * 2);
          DALLOC(&d_ikh, (size_t)kv_nl * ik_layer_blocks * 128 * 2);
          if (kv_paged) DALLOC(&d_ikgh, (size_t)index_blocks * 128 * 2);
        }
      }
      DALLOC(&d_iraw, (size_t)nqsa * 4 * 128 * 4);
      CK(hipMemset(d_iraw, 0, (size_t)nqsa * 4 * 128 * 4));
      DALLOC(&d_inorm, (size_t)nqsa * 256 * 4);
      if (index_f32) DALLOC(&d_iw, (size_t)nqsa * 640 * gd * 4);
      DALLOC(&d_iscores, (size_t)std::min(maxctx, INDEX_BATCH) * 4 * index_blocks * 4);
      DALLOC(&d_iselected, (size_t)maxbatch_cap * INDEX_BUDGET * 4);
    }
    if (qsa_kv_q8) {
      DALLOC(&d_kcq, (size_t)nqsa * kv_layer_rows * KV_Q8_ROW_BYTES);
      DALLOC(&d_vcq, (size_t)nqsa * kv_layer_rows * KV_Q8_ROW_BYTES);
      fprintf(stderr, "kv: q8g32, 34 bytes/32 elements, trunk K+V %.3f GiB; dequantize on load\n",
              2.0 * nqsa * kv_layer_rows * KV_Q8_ROW_BYTES / (1ull << 30));
      if (q8_prefill_expand) {
        const size_t rows = ((size_t)maxctx + 3) & ~(size_t)3;
        DALLOC(&d_q8pk, rows * 512 * 2);
        DALLOC(&d_q8pvt, rows * 512 * 2);
        fprintf(stderr, "kv: Q8 prefill expand K+Vt scratch %.3f GiB, min=%d, union=%d\n",
                2.0 * rows * 512 * 2 / (1ull << 30), q8_prefill_min, (int)q8_prefill_union);
      }
    } else if (qsa_kv_nvfp4) {
      DALLOC(&d_kcn, (size_t)nqsa * kv_layer_rows * KV_NVFP4_ROW_BYTES);
      DALLOC(&d_vcn, (size_t)nqsa * kv_layer_rows * KV_NVFP4_ROW_BYTES);
      fprintf(stderr, "kv: nvfp4 (e2m1 g16 + fp16 scale), 10 bytes/16 elements (320 B/row), trunk K+V %.3f GiB; dequantize on load\n",
              2.0 * nqsa * kv_layer_rows * KV_NVFP4_ROW_BYTES / (1ull << 30));
      if (q8_prefill_expand) {
        const size_t rows = ((size_t)maxctx + 3) & ~(size_t)3;
        DALLOC(&d_q8pk, rows * 512 * 2);
        DALLOC(&d_q8pvt, rows * 512 * 2);
        fprintf(stderr, "kv: NVFP4 prefill expand K+Vt scratch %.3f GiB, min=%d, union=%d\n",
                2.0 * rows * 512 * 2 / (1ull << 30), q8_prefill_min, (int)q8_prefill_union);
      }
    } else if (qsa_kv_fp32) {
      DALLOC(&d_kc, (size_t)nqsa * kv_layer_rows * 512 * 4);
      DALLOC(&d_vc, (size_t)nqsa * kv_layer_rows * 512 * 4);
    } else {
      DALLOC(&d_kcb, (size_t)nqsa * kv_layer_rows * 512 * 2);
      DALLOC(&d_vcb, (size_t)nqsa * kv_layer_rows * 512 * 2);
      if (qsa_kv_fp16)
        fprintf(stderr, "kv: fp16, trunk K+V %.3f GiB; native FP16 WMMA%s, FP32 decode\n",
                2.0 * nqsa * kv_layer_rows * 512 * 2 / (1ull << 30),
                qsa_wmma_btv ? " + transposed V twin (btv)" : "");
      if (qsa_wmma_btv) {
        // paged: kv_layer_rows = (pool + 1) * 256 -> (pool + 1) * 64 blocks,
        // and physical page p owns physical blocks [p*64, p*64+64)
        qsa_vt_blocks = (kv_layer_rows + 3) / 4;
        DALLOC(&d_vcbt, (size_t)nqsa * qsa_vt_blocks * 2 * 256 * 4 * 2);
      }
    }
    if (kv_nl > nqsa) {
      // Standalone MTP KV layer (shares kv_pool / d_ptab, typed by QWENOX_MTP_KV_TYPE).
      // Allocated before kv_guard_regions() below so the guard page is zeroed.
      if (mtp_kv_q8) {
        DALLOC(&d_mkcq, kv_layer_rows * KV_Q8_ROW_BYTES);
        DALLOC(&d_mvcq, kv_layer_rows * KV_Q8_ROW_BYTES);
      } else if (mtp_kv_nvfp4) {
        DALLOC(&d_mkcn, kv_layer_rows * KV_NVFP4_ROW_BYTES);
        DALLOC(&d_mvcn, kv_layer_rows * KV_NVFP4_ROW_BYTES);
      } else if (mtp_kv_fp32) {
        DALLOC(&d_mkcf, kv_layer_rows * 512 * 4);
        DALLOC(&d_mvcf, kv_layer_rows * 512 * 4);
      } else {
        DALLOC(&d_mkcb, kv_layer_rows * 512 * 2);
        DALLOC(&d_mvcb, kv_layer_rows * 512 * 2);
      }
    }
    if (qsa_union || q8_prefill_union) {
      const auto ws = qsa_union_workspace(maxbatch_cap);
      DALLOC(&d_ublk, ws.blocks);
      DALLOC(&d_umask, ws.masks);
      DALLOC(&d_ucount, ws.counts);
    }
    if (kv_paged)  // A2: the guard page must read as finite data (zeros)
      kv_guard_regions([&](void* p, size_t n) { CK(hipMemset(p, 0, n)); });
    DALLOC(&d_qg, qqg * 4);
    DALLOC(&d_qs, qq * 4);
    DALLOC(&d_gs, qq * 4);
    DALLOC(&d_kb, 512 * 4);
    DALLOC(&d_vb, 512 * 4);
    DALLOC(&d_attn, qq * 4);
    const size_t pacc_slots =
        (size_t)std::max(QSA_DEC_NSPLIT, QSA_VFY_MAXN * QSA_VFY_NSPLIT);
    DALLOC(&d_pacc, (size_t)2 * pacc_slots * 12 * 256 * 4);
    DALLOC(&d_pml, (size_t)2 * pacc_slots * 12 * 2 * 4);
    DALLOC(&d_router, 512 * 4);
    DALLOC(&d_topids, 16 * 4);
    DALLOC(&d_topw, 16 * 4);
    DALLOC(&d_guv, 16 * (size_t)g_cfg.moe_mid * 2 * 4);
    DALLOC(&d_hid, 16 * (size_t)g_cfg.moe_mid * 4);
    DALLOC(&d_ey, g_cfg.d * 4);
    DALLOC(&d_moeacc, g_cfg.d * 4);
    if (gg_on() || gg_mtp_on()) {
      const int k = g_cfg.topk;
      if ((k != 10 && k != 8) || !moe_deterministic || moe_host_route || moe_ordered || moe_untiled)
        throw std::runtime_error(
            "QWENOX_GGUF needs top-8/10 and the default MoE routing (no QWENOX_MOE_ATOMIC / "
            "HOST_ROUTE / ORDERED / UNTILED)");
      DALLOC(&d_gg_x16, (size_t)g_cfg.d * 2);
      DALLOC(&d_gg_hid, (size_t)k * g_cfg.moe_mid * 2);
      DALLOC(&d_gg_pairs, (size_t)k * g_cfg.d * 4);
      DALLOC(&d_gg_pw, k * 4);
      DALLOC(&d_gg_tok, k * 4);
      DALLOC(&d_gg_pid, k * 4);
      DALLOC(&d_gg_nt, 4);
      DALLOC(&d_gg_tiles, k * sizeof(MoeTile));
      DALLOC(&d_gg_uq, moegg::kUqInts * 4);
    }
    DALLOC(&d_sg, 4);
    DALLOC(&d_e, gd * 4);
    CK(hipHostMalloc((void**)&ple_e, gd * 4, hipHostMallocDefault));
    DALLOC(&d_token, 4);
    DALLOC(&d_pos, 4);
    DALLOC(&d_ringpos, 4);
    DALLOC(&d_rdelta, 4);
    DALLOC(&d_vbase, 4);
    CK(hipMemset(d_pos, 0, 4));
    CK(hipMemset(d_ringpos, 0, 4));
    CK(hipMemset(d_rdelta, 0, 4));
    if (getenv("QWENOX_MROPE_DUMP")) {
      DALLOC(&d_cs1, 32 * sizeof(float2));
      DALLOC(&d_rpos1, 4);
    }
    CK(hipHostMalloc((void**)&p_token, 4, hipHostMallocDefault));
    CK(hipHostMalloc((void**)&p_vbase, 4 * kVbRing, hipHostMallocDefault));
    {
      const unsigned zc_flags = hipHostMallocCoherent | hipHostMallocMapped;
      CK(hipHostMalloc((void**)&p_zc_tok, 4, zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_zc_tok, p_zc_tok, 0));
      CK(hipHostMalloc((void**)&p_zc_amx, 4, zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_zc_amx, p_zc_amx, 0));
      CK(hipHostMalloc((void**)&p_zc_ple, 16 * 320, zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_zc_ple, p_zc_ple, 0));
      CK(hipHostMalloc((void**)&p_zc_ple_seq, 16, zc_flags));
      *p_zc_ple_seq = 1u;
      CK(hipHostGetDevicePointer((void**)&d_zc_ple_seq, p_zc_ple_seq, 0));
      CK(hipHostMalloc((void**)&p_sm_ci, (SMS_BIAS_CAP + SMS_HIST_CAP) * sizeof(int),
                       zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_sm_ci_zc, p_sm_ci, 0));
      CK(hipHostMalloc((void**)&p_sm_cv, (SMS_BIAS_CAP + SMS_HIST_CAP) * sizeof(float),
                       zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_sm_cv_zc, p_sm_cv, 0));
      CK(hipHostMalloc((void**)&p_zc_sm_hdr, 16, zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_zc_sm_hdr, p_zc_sm_hdr, 0));
      CK(hipHostMalloc((void**)&p_sm_cand_n_zc, SMS_ROWS * sizeof(int), zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_sm_cand_n_zc, p_sm_cand_n_zc, 0));
      CK(hipHostMalloc((void**)&p_sm_cand_ids_zc,
                       (size_t)SMS_ROWS * SMS_TCAP * sizeof(int), zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_sm_cand_ids_zc, p_sm_cand_ids_zc, 0));
      CK(hipHostMalloc((void**)&p_sm_cand_vals_zc,
                       (size_t)SMS_ROWS * SMS_TCAP * sizeof(float), zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_sm_cand_vals_zc, p_sm_cand_vals_zc, 0));
      CK(hipHostMalloc((void**)&p_zc_ple_cnt, 16, zc_flags));
      *p_zc_ple_cnt = 0u;
      CK(hipHostGetDevicePointer((void**)&d_zc_ple_cnt, p_zc_ple_cnt, 0));
      CK(hipHostMalloc((void**)&p_zc_ple2, 2 * 16 * 320, zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_zc_ple2, p_zc_ple2, 0));
      CK(hipHostMalloc((void**)&p_pipe_req_base_, 16, zc_flags));
      *p_pipe_req_base_ = 0;
      CK(hipHostGetDevicePointer((void**)&d_pipe_req_base_, p_pipe_req_base_, 0));
      CK(hipHostMalloc((void**)&p_pipe_ring_tok, 128 * sizeof(int), zc_flags));
      CK(hipHostMalloc((void**)&p_pipe_ring_lp, 128 * sizeof(float), zc_flags));
      CK(hipHostMalloc((void**)&p_pipe_ring_w_, 16, zc_flags));
      *p_pipe_ring_w_ = 0u;
      CK(hipHostGetDevicePointer((void**)&d_pipe_ring_w_, p_pipe_ring_w_, 0));
      CK(hipHostMalloc((void**)&p_pipe_rng_, 16, zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_pipe_rng_, p_pipe_rng_, 0));
      CK(hipHostMalloc((void**)&p_pipe_out_lp_, 16, zc_flags));
      CK(hipHostGetDevicePointer((void**)&d_pipe_out_lp_, p_pipe_out_lp_, 0));
      CK(hipHostMalloc((void**)&p_pipe_out_flag_, 16, zc_flags));
      *p_pipe_out_flag_ = 0;
      CK(hipHostGetDevicePointer((void**)&d_pipe_out_flag_, p_pipe_out_flag_, 0));
    }
    DALLOC(&d_keys, rb * 4);
    DALLOC(&d_v, gd * 4);
    DALLOC(&d_kn, rb * 4);
    DALLOC(&d_qn, rb * 4);
    DALLOC(&d_U, rb * 4);
    DALLOC(&d_ring, (size_t)9 * rb * 4);
    CK(hipMemset(d_ring, 0, (size_t)9 * rb * 4));
    DALLOC(&d_convout, rb * 4);
    DALLOC(&d_ple_convw, rb * 4 * 4);
    DALLOC(&d_ple_nk, rb * 3 * 4);
    DALLOC(&d_logits, (size_t)g_cfg.vocab * 4);
    // Ngram verifies up to 64 drafts plus the current token; MTP needs nine
    // rows at most. Keep logits independent of the much larger prefill chunk.
    DALLOC(&d_logits_b, (size_t)g_cfg.vocab * 4 * 65);
    DALLOC(&d_argmax_arr, 65 * sizeof(int));
    DALLOC(&d_amx_cand, 65 * ARGMAX_B1 * sizeof(unsigned long long));
    DALLOC(&d_sm_ctrl, SMS_ROWS * 8 * sizeof(int));
    DALLOC(&d_sm_hist, (size_t)SMS_ROWS * 4096 * sizeof(unsigned));
    DALLOC(&d_sm_cand_ids, (size_t)SMS_ROWS * SMS_TCAP * sizeof(int));
    DALLOC(&d_sm_cand_vals, (size_t)SMS_ROWS * SMS_TCAP * sizeof(float));
    DALLOC(&d_sm_cand_n, SMS_ROWS * sizeof(int));
    DALLOC(&d_sm_bids, SMS_BIAS_CAP * sizeof(int));
    DALLOC(&d_sm_bvals, SMS_BIAS_CAP * sizeof(float));
    DALLOC(&d_sm_hids, SMS_HIST_CAP * sizeof(int));
    DALLOC(&d_sm_hvals, SMS_HIST_CAP * sizeof(float));
    DALLOC(&d_sm_pids, (size_t)SMS_ROWS * SMS_LCAP * sizeof(int));
    DALLOC(&d_sm_pvals, (size_t)SMS_ROWS * SMS_LCAP * sizeof(float));
    DALLOC(&d_sm_pn, SMS_ROWS * sizeof(int));
    DALLOC(&d_samp_hist, (size_t)g_cfg.vocab * sizeof(uint16_t));
    h_sm_ids.resize((size_t)SMS_ROWS * SMS_TCAP);
    h_sm_vals.resize((size_t)SMS_ROWS * SMS_TCAP);
    // Trunk checkpoint belongs to the verifier, independently of MTP weights.
    {
      int ngdn = g_cfg.layers - g_cfg.layers / 4;
      ckpt_S = (size_t)ngdn * hv * 128 * 128 * 4;
      ckpt_convst = (size_t)ngdn * 3 * nqkv * 4;
      ckpt_ring = (size_t)9 * rb * 4;
      ckpt_iraw = qsa_dense ? 0 : (size_t)(g_cfg.layers / 4) * 4 * 128 * 4;
      DALLOC(&d_ckpt, ckpt_S + ckpt_convst + ckpt_ring + ckpt_iraw);
      if (cut_snap_supported()) {
        DALLOC(&d_cR, (size_t)rb * 4);
        if (!qsa_dense) DALLOC(&d_cmiraw, 4 * 128 * 4);
      }
    }
    DALLOC(&d_argmax, 4);
    DALLOC(&d_hnorm_mixer, rb * 4);

    // ---- upload small fp32 weights (norms, conv, A_log, dt_bias) ----
    char buf[128];
    std::vector<float> tmp;
    auto upload = [&](const char* name, float* dst, size_t n) {
      const Tensor& t = ckpt.at(name);
      if (is_ht_dtype(t.dtype) || t.dtype == 24) {  // hgn v2 / ht4r / ht4 (fp32 indexer projection): decode on GPU
        uint16_t* bf;
        CK(hipMalloc(&bf, n * 2));
        v2_deq_bf16(wview(t), bf, g_str);
        launch_k_bf16_to_f32((unsigned)((n + 255) / 256), 1, 1, 256, 0, bf, dst, n, g_str);
        CK(hipStreamSynchronize(g_str));
        CK(hipFree(bf));
        return;
      }
      tmp.resize(n);
      ckpt.dequant(t, tmp.data());
      CK(hipMemcpy(dst, tmp.data(), n * 4, hipMemcpyHostToDevice));
    };
    int gi = 0;
    for (int l = 0; l < g_cfg.layers; l++) {
      if (is_qsa(l)) {
        if (!qsa_dense) {
          snprintf(buf, sizeof buf, "layers.%d.self_attn.indexer.q_layernorm.weight", l);
          upload(buf, d_inorm + (l / 4) * 256, 128);
          snprintf(buf, sizeof buf, "layers.%d.self_attn.indexer.k_layernorm.weight", l);
          upload(buf, d_inorm + (l / 4) * 256 + 128, 128);
          if (index_f32) {
            snprintf(buf, sizeof buf, "layers.%d.self_attn.indexer.index_qk_proj.weight", l);
            upload(buf, d_iw + (size_t)(l / 4) * 640 * gd, 640 * (size_t)gd);
          }
        }
        continue;
      }
      snprintf(buf, sizeof buf, "layers.%d.linear_attn.conv1d.weight", l);
      upload(buf, d_convw + (size_t)gi * nqkv * 4, (size_t)nqkv * 4);
      snprintf(buf, sizeof buf, "layers.%d.linear_attn.A_log", l);
      upload(buf, d_Alog + (size_t)gi * hv, hv);
      snprintf(buf, sizeof buf, "layers.%d.linear_attn.dt_bias", l);
      upload(buf, d_dtbias + (size_t)gi * hv, hv);
      snprintf(buf, sizeof buf, "layers.%d.linear_attn.norm.weight", l);
      upload(buf, d_gdnnorm + (size_t)gi * 128, 128);
      gi++;
    }
    upload("hyper_connection_mixer.hc_norm.weight", d_hnorm_mixer, rb);
    if (ple_on) {
      upload("layers.1.ple.conv1d.weight", d_ple_convw, (size_t)rb * 4);
      upload("layers.1.ple.norm_key.weight", d_ple_nk, rb);
      upload("layers.1.ple.norm_query.weight", d_ple_nk + rb, rb);
      upload("layers.1.ple.norm_conv.weight", d_ple_nk + 2 * rb, rb);

      // PLE config tensors
      const Tensor& mt = ckpt.at("layers.1.ple.ple_embedding.layer_multipliers");
      memcpy(ple_mult, mt.data, 24);
      const Tensor& vs = ckpt.at("layers.1.ple.ple_embedding.ngram_heads_vocab_sizes");
      memcpy(ple_vsz, vs.data, 128);
      const Tensor& vo = ckpt.at("layers.1.ple.ple_embedding.ngram_heads_offsets");
      memcpy(ple_voff, vo.data, 128);
      ple_table = ckpt.find("layers.1.ple.ngram_embedding.weight");
      if (!ple_table)
        throw std::runtime_error(
            "PLE n-gram table (layers.1.ple.ngram_embedding.weight) not found: hgn v2/v3 keeps it "
            "in a separate file — pass that .hgn or .gguf as an overlay, set QWENOX_GGUF_PLE=<path>, "
            "or pass --no-ple");
      ple_iq4 = ple_table->dtype == 11;
      ple_q50 = ple_table->dtype == 12;
      ple_q80 = ple_table->dtype == 13;
      ple_bf16 = ple_table->dtype == 0;
      if (ple_iq4 || ple_q50 || ple_q80) {
        // GGUF IQ4_NL / Q5_0 / Q8_0 table: no global scale.
        g_ple_rb = (unsigned)(g_cfg.ple_row / 32 * (ple_iq4 ? 18 : (ple_q50 ? 22 : 34)));
        // The batch reader is re-pointed at the file holding the table: a
        // g_gguf shard for the built-in one, g_gguf_ple for an external
        // QWENOX_GGUF_PLE=<path> file.
        for (const gguf::File* pf : {g_gguf, g_gguf_ple})
          if (pf)
            for (const auto& mp : pf->mappings())
              if (ple_table->data >= mp.base && ple_table->data < mp.base + mp.len) {
                ple_uring_open(mp.path.c_str());
                g_ple_foff = (uint64_t)(ple_table->data - mp.base);
#ifdef _WIN32
                g_ple_off_ok = g_ple_win.fh != INVALID_HANDLE_VALUE;
#else
                g_ple_off_ok = g_ple_fd >= 0;
#endif
                fprintf(stderr, "ple: %s n-gram table from %s%s\n",
                        ple_iq4 ? "IQ4_NL" : (ple_q50 ? "Q5_0" : "Q8_0"), mp.path.c_str(),
                        g_ple_off_ok ? "" : " (batch reader unavailable: mapped reads)");
              }
      } else {
      if (ple_bf16) {
        // Raw bf16 table (dtype 0): 2*ple_row B rows, values used as-is (no trailing
        // global scale — the fp8 layout's extra 4 B do not exist here).
        if (ple_table->ndims != 3 || (int)ple_table->dims[2] != g_cfg.ple_row ||
            ple_table->data_size != ple_table->numel() * 2)
          throw std::runtime_error("PLE bf16 table: bad shape/size");
        g_ple_rb = (unsigned)(g_cfg.ple_row * 2);
        ple_tscale = 1.f;
      } else if (ple_table->dtype == 10) {
        g_ple_rb = (unsigned)g_cfg.ple_row;
        memcpy(&ple_tscale, ple_table->data + ple_table->numel(), 4);
      } else {
        throw std::runtime_error("PLE n-gram table: unsupported dtype " +
                                 std::to_string(ple_table->dtype));
      }
      // io_uring / IOCP path: file offset of the PLE table in the file that
      // holds it. open_base opened the base .hgn; a separate n-gram file
      // (NGRAM_FILE, passed as an overlay — hgn v2 ships the table on its
      // own) re-points the reader at that file. Every mapping maps its file
      // from offset 0. QWENOX_GGUF_PLE=<path>: the table views the external
      // GGUF's mapping, which ckpt.mapping_of cannot see — same re-point.
      bool ple_ext = false;
      for (const gguf::File* pf : {g_gguf, g_gguf_ple})
        if (pf)
          for (const auto& mp : pf->mappings())
            if (ple_table->data >= mp.base && ple_table->data < mp.base + mp.len) {
              ple_uring_open(mp.path.c_str());
              g_ple_foff = (uint64_t)(ple_table->data - mp.base);
#ifdef _WIN32
              g_ple_off_ok = g_ple_win.fh != INVALID_HANDLE_VALUE;
#else
              g_ple_off_ok = g_ple_fd >= 0;
#endif
              fprintf(stderr, "ple: %sn-gram table from %s%s\n",
                      ple_bf16 ? "BF16 " : "", mp.path.c_str(),
                      g_ple_off_ok ? "" : " (batch reader unavailable: mapped reads)");
              ple_ext = true;
            }
      if (!ple_ext)
      if (const auto* mp = ckpt.mapping_of(ple_table->data)) {
#ifdef _WIN32
        const bool reader_was_ok = g_ple_win.fh != INVALID_HANDLE_VALUE;
#else
        const bool reader_was_ok = g_ple_fd >= 0;
#endif
        // mp == mappings()[0] means the table lives in the base file the
        // reader already points at — unless the base is a GGUF (open_base
        // opened nothing), e.g. pure GGUF + an .hgn n-gram overlay.
        if (!ckpt.mappings().empty() && (mp != &ckpt.mappings()[0] || !reader_was_ok)) {
          ple_uring_open(mp->path.c_str());
          fprintf(stderr, "ple: n-gram table from %s\n", mp->path.c_str());
        }
#ifdef _WIN32
        if (g_ple_win.fh != INVALID_HANDLE_VALUE) {
#else
        if (g_ple_fd >= 0) {
#endif
          g_ple_foff = (uint64_t)(ple_table->data - mp->base);
          g_ple_off_ok = true;
        }
      }
      }
    }

    // ---- MTP draft head: detect weights, allocate own state ----
    if (ckpt.find("mtp.fc_hidden.weight")) {
      // moe_lt is compatible: it only activates at P >= moe_lt_min (4096) in
      // the trunk batch MoE, while MTP draft/ingest/verify run their own
      // fixed kernels at P <= gamma+1 <= 9. gr_bf16 taps are converted
      // bf16->f32 at capture/rollback/ingest (see spec_taps/restore_dR_row).
      bool moe_default = mtp_moe_default();
      if (!moe_default) {
        fprintf(stderr, "mtp: disabled (moe_default=%d)\n", (int)moe_default);
      } else {
        // Validated wiring (mtp-test 0.855): branch-grouped norm + per-branch
        // fc_hidden + broadcast e. (The QWENOX_MTP_NORM/HAGG debug switches
        // and the H1 fallback wiring were retired 2026-12.)

        DALLOC(&d_mR, rb * 4);
        DALLOC(&d_mRhat, rb * 4);
        DALLOC(&d_me, g_cfg.d * 4);
        DALLOC(&d_meo, g_cfg.d * 4);
        DALLOC(&d_mtok, 4);
        DALLOC(&d_mpos, 4);
        DALLOC(&d_mnorm_e, g_cfg.d * 4);
        DALLOC(&d_mnorm_h, rb * 4);
        upload("mtp.pre_fc_norm_embedding.weight", d_mnorm_e, g_cfg.d);
        upload("mtp.pre_fc_norm_hidden.weight", d_mnorm_h, rb);
        // Standalone MTP KV layer was allocated above (before kv_guard_regions).
        DALLOC(&d_mRb, (size_t)maxbatch_cap * rb * 4);
        DALLOC(&d_mRhatb, (size_t)maxbatch_cap * rb * 4);
        DALLOC(&d_mtap, (size_t)maxbatch_cap * rb * 4);
        {
          int ngdn = g_cfg.layers - g_cfg.layers / 4;
          DALLOC(&d_mring_ckpt, 512 * 4);
          DALLOC(&d_mtap_pend, (size_t)8 * rb * 4);
          // Rollback snapshots: per-row GDN S / convst / indexer-proj state
          // captured during a spec verify chunk, indexed by accepted depth.
          // Spec chunks are gamma+1 <= 9 rows (gamma <= 8), not maxbatch;
          // kVSnapRows rows are allocated for the multi-slot rendezvous (D2).
          DALLOC(&d_grow, (size_t)kVSnapRows * ngdn * g_cfg.gdn_row_f() * 4);
          DALLOC(&d_csnap, (size_t)kVSnapRows * ngdn * 3 * g_cfg.gdn_nqkv() * 4);
          DALLOC(&d_iproj_snap, (size_t)(g_cfg.layers / 4) * kVSnapRows * 128 * 4);
        }
        if (!qsa_dense) {
          if (index_q8()) {
            d_mik8 = d_ik8 + (size_t)nqsa * ik_layer_blocks * 128;
            d_miks = d_iks + (size_t)nqsa * ik_layer_blocks;
          } else {
            d_mik = d_ik + (size_t)nqsa * ik_layer_blocks * 128;
          }
          DALLOC(&d_miraw, 4 * 128 * 4);
          CK(hipMemset(d_miraw, 0, 4 * 128 * 4));
          DALLOC(&d_minorm, 256 * 4);
          upload("mtp.layers.0.self_attn.indexer.q_layernorm.weight", d_minorm, 128);
          upload("mtp.layers.0.self_attn.indexer.k_layernorm.weight", d_minorm + 128,
                 128);
          if (index_f32) {
            DALLOC(&d_miw, (size_t)640 * g_cfg.d * 4);
            upload("mtp.layers.0.self_attn.indexer.index_qk_proj.weight", d_miw,
                   (size_t)640 * g_cfg.d);
          }
        }
        mtp_avail = true;
        spec_cost_.init_geometry(g_cfg.d, g_cfg.experts);
        if (!env_zero("QWENOX_SPEC_COST")) {
          const Tensor* cg = ckpt.find("mtp.spec_cost.cal_g");
          const Tensor* ag = ckpt.find("mtp.spec_cost.abar_g");
          const Tensor* cs = ckpt.find("mtp.spec_cost.cal_s");
          const Tensor* as = ckpt.find("mtp.spec_cost.abar_s");
          const Tensor* ct = ckpt.find("mtp.spec_cost.t");
          if (cg && ag && cs && as && ct &&
              cg->dtype == 1 && ag->dtype == 1 && cs->dtype == 1 && as->dtype == 1 && ct->dtype == 1 &&
              cg->numel() == 50 && ag->numel() == 8 && cs->numel() == 50 && as->numel() == 8 && ct->numel() == 2) {
            memcpy(spec_cost_.cal_g, cg->data, sizeof(spec_cost_.cal_g));
            memcpy(spec_cost_.abar_g, ag->data, sizeof(spec_cost_.abar_g));
            memcpy(spec_cost_.cal_s, cs->data, sizeof(spec_cost_.cal_s));
            memcpy(spec_cost_.abar_s, as->data, sizeof(spec_cost_.abar_s));
            float tv[2] = {};
            memcpy(tv, ct->data, sizeof(tv));
            spec_cost_.t_g = tv[0];
            spec_cost_.t_s = tv[1];
            if (const char* et = getenv("QWENOX_SPEC_COST_T"); et && *et) {
              float t0 = 0.f, t1 = 0.f;
              int nc = sscanf(et, "%f,%f", &t0, &t1);
              if (nc >= 1 && t0 > 0.f && std::isfinite(t0)) {
                spec_cost_.t_g = t0;
                spec_cost_.t_s = (nc >= 2 && t1 > 0.f && std::isfinite(t1)) ? t1 : t0;
              }
            }
            if (spec_cost_.t_g > 0.f && spec_cost_.t_s > 0.f &&
                std::isfinite(spec_cost_.t_g) && std::isfinite(spec_cost_.t_s)) {
              spec_cost_.on = true;
            }
          }
        }
        const size_t mtp_row_b = mtp_kv_nvfp4 ? KV_NVFP4_ROW_BYTES
                                 : mtp_kv_q8  ? KV_Q8_ROW_BYTES
                                 : mtp_kv_fp32 ? (size_t)512 * 4
                                               : (size_t)512 * 2;
        fprintf(stderr,
                "mtp: draft head enabled (kv=%s %.3f GiB fc_hidden dtype=%d%s",
                mtp_kv_nvfp4 ? "nvfp4" : (mtp_kv_q8 ? "q8g32" : (mtp_kv_fp16 ? "fp16" : (mtp_kv_fp32 ? "fp32" : "bf16"))),
                2.0 * kv_layer_rows * mtp_row_b / (1ull << 30),
                (int)ckpt.at("mtp.fc_hidden.weight").dtype,
                spec_cost_.on ? "" : ")\n");
        if (spec_cost_.on)
          fprintf(stderr, " spec_cost=on T=%.2f/%.2f)\n", spec_cost_.t_g, spec_cost_.t_s);
      }
    }
    // DFlash2 verify rollback snapshots (per-row GDN/conv/indexer state) are
    // also needed without MTP weights: plain DFlash2 rolls back partial
    // accepts through gdn_commit() and the same snapshot buffers.
    if (!mtp_avail && getenv("QWENOX_DFLASH2")) {
      int ngdn = g_cfg.layers - g_cfg.layers / 4;
      DALLOC(&d_grow, (size_t)kVSnapRows * ngdn * g_cfg.gdn_row_f() * 4);
      DALLOC(&d_csnap, (size_t)kVSnapRows * ngdn * 3 * g_cfg.gdn_nqkv() * 4);
      DALLOC(&d_iproj_snap, (size_t)(g_cfg.layers / 4) * kVSnapRows * 128 * 4);
    }
    df2_init();  // no-op unless QWENOX_DFLASH2 is set
    viz::g_meta.has_indexer = !qsa_dense;
    viz::g_meta.ple_on = ple_on;
    viz::g_meta.mtp_on = mtp_avail;
    viz::g_meta.df2_on = df2.on;
    if (df2.on) {
      viz::g_meta.df2_layers = kDf2Layers;
      viz::g_meta.df2_h = df2.H;
      viz::g_meta.df2_nh = df2.NH;
      viz::g_meta.df2_nkv = df2.NKV;
      viz::g_meta.df2_ff = df2.FF;
      viz::g_meta.df2_causal = df2.causal;
      viz::g_meta.df2_hc_mixed = df2.use_hc_mixed;
      for (int i = 0; i < kDf2Layers; i++) viz::g_meta.df2_trunk[i] = df2.trunk_layer[i];
    }
    dense_shadow_init();
    // 控制向量（33_cvec.inc）：启动期固定；必须在 build_graphs 之前加载。
    // 配置/文件错误直接退出（不静默降级），与其它启动期致命错误一致。
    try {
      cvec_.load();
    } catch (const std::exception& e) {
      fprintf(stderr, "qwenox: cvec: %s\n", e.what());
      exit(1);
    }
    if (cvec_.on()) {
      // The fused scatter+norm kernels implement projection only. Add must
      // keep the standalone write -> cvec_.apply -> read order for prefill
      // and speculative verification, matching ordinary decode.
      if (!cvec_.project()) {
        gr_scatter_norm = false;
        fprintf(stderr, "cvec: add uses standalone HC write+apply (projection-only fusion disabled)\n");
      } else {
        fprintf(stderr, "cvec: projection folded into the fused HC write+norm kernel%s\n",
                gr_scatter_norm ? "" : " (fused write is off)");
      }
      if (cvec_.probe_on() && gr_scatter_norm) {
        // 诊断用：融合 kernel 里没有 host 可读的中间值，probe 走独立投影 kernel。
        fprintf(stderr, "cvec: probe disables the fused write (diagnostic)\n");
        gr_scatter_norm = false;
      }
    }
    pf_init();
    hcf_init();
    vhc_init();
    se_par_init();
    moepp_init();
    gdnf_init();
    ple_dec_init();
    if (moe_gg_on()) {
      DALLOC(&d_gx_exp, 512 * 4);
      DALLOC(&d_gx_n, 512 * 4);
      DALLOC(&d_gx_sl, 512 * 48 * 4);
      DALLOC(&d_gx_ng, 16);
    }
    fprintf(stderr, "qwenox: state allocated (maxctx=%d)\n", maxctx);
  }

  ~GpuModel() {
    hess_save();
    ple_dec_stop();
    ple_drop_all();  // no joinable PLE worker may outlive the model
    if (cvec_.on()) {
      CK(hipDeviceSynchronize());  // no cvec kernel may still read the vectors
      cvec_.release();
    }
    if (dense_shadow_dev_) {
      CK(hipDeviceSynchronize());  // no GEMM may still read the shadow
      if (dense_shadow_host_) CK(hipHostFree(dense_shadow_host_));
      else CK(hipFree(dense_shadow_dev_));
      dense_shadow_host_ = nullptr;
      dense_shadow_dev_ = nullptr;
      dense_shadow_off_.clear();
    }
    if (p_q2_out_ids) {
      CK(hipDeviceSynchronize());  // captured draft graphs write these mapped ids
      CK(hipHostFree(p_q2_out_ids));
    }
    if (rbh) rocblas_destroy_handle(rbh);
    if (lth) hipblasLtDestroy(lth);
#ifndef _WIN32
    // Windows 下 d_Rhatbf16 来自 devarena bump 分配，不能单独 hipFree
    if (d_Rhatbf16) CK(hipFree(d_Rhatbf16));
#endif
  }

  // ---- Full KxK Hessian collector (QWENOX_HESSIAN_OUT=<path.hgn>) ---------
  // Opt-in calibration hook: accumulates H = (1/N) sum x_t x_t^T on GPU via
  // rocblas_sgemm during prefill (f32 activations) and saves as HGN1 (dtype=1).
  struct HessSlot {
    float* d_H = nullptr;
    int K = 0;
    uint64_t ntok = 0;
  };
  std::string hess_out_path_ = [] {
    const char* e = getenv("QWENOX_HESSIAN_OUT");
    return (e && *e) ? std::string(e) : std::string();
  }();
  std::unordered_map<std::string, HessSlot> hess_map_;
  float* d_hess_f32_ = nullptr;
  size_t d_hess_f32_cap_ = 0;

  void hess_acc(const std::string& name, const float* x, int P, int K, int xstride = 0) {
    if (hess_out_path_.empty() || !x || P <= 0 || K <= 0 || !rbh) return;
    HessSlot& s = hess_map_[name];
    if (!s.d_H) {
      s.K = K;
      CK(hipMalloc(&s.d_H, (size_t)K * (size_t)K * sizeof(float)));
      CK(hipMemsetAsync(s.d_H, 0, (size_t)K * (size_t)K * sizeof(float), g_str));
    }
    const float one = 1.0f;
    const int ld = xstride ? xstride : K;
    if (rocblas_sgemm(rbh, rocblas_operation_none, rocblas_operation_transpose, K, K, P, &one,
                      x, ld, x, ld, &one, s.d_H, K) != rocblas_status_success) {
      throw std::runtime_error("hess_acc: rocblas_sgemm failed on " + name);
    }
    s.ntok += (uint64_t)P;
  }
  void hess_acc_bf16(const std::string& name, const uint16_t* x16, int P, int K) {
    if (hess_out_path_.empty() || !x16 || P <= 0 || K <= 0 || !rbh) return;
    const size_t need = (size_t)P * (size_t)K;
    if (need > d_hess_f32_cap_) {
      if (d_hess_f32_) CK(hipFree(d_hess_f32_));
      CK(hipMalloc(&d_hess_f32_, need * sizeof(float)));
      d_hess_f32_cap_ = need;
    }
    launch_k_bf16_to_f32((unsigned)((need + 255) / 256), 1, 1, 256, 0, x16, d_hess_f32_, need, g_str);
    hess_acc(name, d_hess_f32_, P, K, K);
  }
  void hess_acc_l(int l, const char* tag, const float* x, int P, int K, int xstride = 0) {
    if (hess_out_path_.empty()) return;
    char nm[96];
    snprintf(nm, sizeof nm, "layers.%d.%s", l, tag);
    hess_acc(nm, x, P, K, xstride);
  }
  void hess_acc_bf16_l(int l, const char* tag, const uint16_t* x16, int P, int K) {
    if (hess_out_path_.empty()) return;
    char nm[96];
    snprintf(nm, sizeof nm, "layers.%d.%s", l, tag);
    hess_acc_bf16(nm, x16, P, K);
  }
  void hess_save() {
    if (hess_out_path_.empty() || hess_map_.empty()) return;
    CK(hipStreamSynchronize(g_str));
    std::vector<std::string> keys;
    keys.reserve(hess_map_.size());
    for (const auto& kv : hess_map_) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());

    auto align64 = [](uint64_t v) { return (v + 63ull) & ~63ull; };
    const uint64_t roff = sizeof(hgn::Header);
    uint64_t cur = align64(roff + (uint64_t)keys.size() * sizeof(hgn::Record));
    std::vector<hgn::Record> recs(keys.size());
    for (size_t i = 0; i < keys.size(); i++) {
      const HessSlot& s = hess_map_[keys[i]];
      memset(&recs[i], 0, sizeof(hgn::Record));
      strncpy(recs[i].name, keys[i].c_str(), sizeof(recs[i].name) - 1);
      recs[i].dtype = 1;  // F32
      recs[i].ndims = 2;
      recs[i].dims[0] = (uint64_t)s.K;
      recs[i].dims[1] = (uint64_t)s.K;
      recs[i].data_offset = cur;
      recs[i].data_size = (uint64_t)s.K * (uint64_t)s.K * sizeof(float);
      cur = align64(cur + recs[i].data_size);
    }
    const std::string tmp = hess_out_path_ + ".partial";
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("hess_save: cannot open " + tmp);
    hgn::Header hdr{};
    memcpy(hdr.magic, "HGN1", 4);
    hdr.version = 2;
    hdr.tensor_count = (uint32_t)recs.size();
    hdr.records_offset = roff;
    hdr.data_offset = align64(roff + (uint64_t)recs.size() * sizeof(hgn::Record));
    hdr.file_size = cur;
    snprintf(hdr.model_name, sizeof(hdr.model_name), "qwenox-hessian");
    fwrite(&hdr, 1, sizeof(hdr), f);
    fwrite(recs.data(), sizeof(hgn::Record), recs.size(), f);
    std::vector<float> hbuf;
    for (size_t i = 0; i < keys.size(); i++) {
      HessSlot& s = hess_map_[keys[i]];
      const size_t n = (size_t)s.K * (size_t)s.K;
      hbuf.resize(n);
      CK(hipMemcpy(hbuf.data(), s.d_H, n * sizeof(float), hipMemcpyDeviceToHost));
      CK(hipFree(s.d_H));
      s.d_H = nullptr;
      const float inv = s.ntok ? (float)(1.0 / (double)s.ntok) : 1.0f;
      for (size_t j = 0; j < n; j++) hbuf[j] *= inv;
#ifdef _WIN32
      _fseeki64(f, (int64_t)recs[i].data_offset, SEEK_SET);
#else
      fseeko(f, (off_t)recs[i].data_offset, SEEK_SET);
#endif
      fwrite(hbuf.data(), sizeof(float), n, f);
    }
    if (cur > 0) {
      uint8_t z = 0;
#ifdef _WIN32
      _fseeki64(f, (int64_t)(cur - 1), SEEK_SET);
#else
      fseeko(f, (off_t)(cur - 1), SEEK_SET);
#endif
      fwrite(&z, 1, 1, f);
    }
    fclose(f);
    rename(tmp.c_str(), hess_out_path_.c_str());
    fprintf(stderr, "[hessian] saved %zu matrices (%.2f GiB) to %s\n",
            keys.size(), cur / 1073741824.0, hess_out_path_.c_str());
    hess_map_.clear();
    if (d_hess_f32_) { CK(hipFree(d_hess_f32_)); d_hess_f32_ = nullptr; d_hess_f32_cap_ = 0; }
  }

  // ---- decode prefetch (QWENOX_DECODE_PF, default on; =0 off) -------------
  // P=1 decode only (gdn()/qsa() via enq_layer). Fork after the layer's
  // attention-side projections, join at the end of enq_layer so every graph
  // capture closes. QWENOX_DECODE_PF_BLOCKS (default 16).
  hipStream_t pf_st_ = nullptr;
  hipEvent_t pf_fork_ev_ = nullptr, pf_join_ev_ = nullptr;
  std::vector<DpfSet> pf_sets_;
  unsigned* d_pf_sink_ = nullptr;
  bool pf_pending_ = false;
  int pf_blocks_ = 16;
  void pf_init() {
#ifdef _WIN32
    // Windows WDDM: 48 cross-stream hipEventRecord/hipStreamWaitEvent pairs inside
    // captured decode graphs break AQL packet batching and add ~11.5 ms/token.
    const char* pf_env = getenv("QWENOX_DECODE_PF");
    if (!pf_env || strcmp(pf_env, "1") != 0) return;
#else
    if (env_zero("QWENOX_DECODE_PF")) return;
#endif
    if (const char* e = getenv("QWENOX_DECODE_PF_BLOCKS")) pf_blocks_ = std::max(1, atoi(e));
    else if (g_cfg.d == 2048) pf_blocks_ = 20;
    pf_sets_.assign(g_cfg.layers, DpfSet{});
    double tot = 0;
    static const bool pf_next_hc = !env_zero("QWENOX_DECODE_PF_NEXT_HC");
    for (int l = 0; l < g_cfg.layers; l++) {
      static const char* names[] = {
          "layers.%d.linear_attn.out_proj.weight",
          "layers.%d.self_attn.o_proj.weight",
          "layers.%d.attn_hyper_connection.block_inject_weight.weight",
          "layers.%d.mlp_hyper_connection.input_mix_weight_down.weight",
          "layers.%d.mlp_hyper_connection.input_mix_weight_up.weight",
          "layers.%d.mlp_hyper_connection.block_inject_weight.weight",
          "layers.%d.mlp.gate.weight",
          "layers.%d.mlp.shared_expert.gate_proj.weight",
          "layers.%d.mlp.shared_expert.up_proj.weight",
          "layers.%d.mlp.shared_expert.down_proj.weight",
          "layers.%d.mlp.shared_expert_gate.weight"};
      DpfSet& S = pf_sets_[l];
      for (const char* f : names) {
        char b[160];
        snprintf(b, sizeof b, f, l);
        const Tensor* t = ckpt.find(b);
        if (!t || S.nr >= 12) continue;
        const uint8_t* d = dev_ptr(*t);
        if (!d || ((uintptr_t)d & 15) || t->data_size < 16) continue;
        S.r[S.nr].p = (const uint4*)d;
        S.r[S.nr].n = t->data_size / 16;
        S.nr++;
        tot += (double)t->data_size;
      }
      if (pf_next_hc) {
        static const char* nhc_sfx[] = {"input_mix_weight_down.weight", "input_mix_weight_up.weight"};
        for (const char* sfx : nhc_sfx) {
          if (S.nr >= 12) break;
          char b[160];
          if (l + 1 < g_cfg.layers)
            snprintf(b, sizeof b, "layers.%d.attn_hyper_connection.%s", l + 1, sfx);
          else
            snprintf(b, sizeof b, "hyper_connection_mixer.%s", sfx);
          const Tensor* t = ckpt.find(b);
          if (!t) continue;
          const uint8_t* d = dev_ptr(*t);
          if (!d || ((uintptr_t)d & 15) || t->data_size < 16) continue;
          S.r[S.nr].p = (const uint4*)d;
          S.r[S.nr].n = t->data_size / 16;
          S.nr++;
          tot += (double)t->data_size;
        }
      }
    }
    CK(hipStreamCreateWithFlags(&pf_st_, hipStreamNonBlocking));
    CK(hipEventCreateWithFlags(&pf_fork_ev_, hipEventDisableTiming));
    CK(hipEventCreateWithFlags(&pf_join_ev_, hipEventDisableTiming));
    DALLOC(&d_pf_sink_, 64);
    fprintf(stderr, "decode prefetch: on, %d blocks, %.2f MB/layer avg\n", pf_blocks_,
            tot / g_cfg.layers / 1e6);
  }
  // Re-point decode prefetch ranges to quantized HC_Q4 / ROUTER_Q8 buffers after
  // build_graphs() populates those caches so prefetch warms the active weights
  // instead of evicting them with unused original copies.
  void pf_refresh() {
    if (!pf_st_ || pf_sets_.empty()) return;
    double tot = 0;
    static const bool pf_next_hc = !env_zero("QWENOX_DECODE_PF_NEXT_HC");
    for (int l = 0; l < g_cfg.layers; l++) {
      static const char* names[] = {
          "layers.%d.linear_attn.out_proj.weight",
          "layers.%d.self_attn.o_proj.weight",
          "layers.%d.attn_hyper_connection.block_inject_weight.weight",
          "layers.%d.mlp_hyper_connection.input_mix_weight_down.weight",
          "layers.%d.mlp_hyper_connection.input_mix_weight_up.weight",
          "layers.%d.mlp_hyper_connection.block_inject_weight.weight",
          "layers.%d.mlp.gate.weight",
          "layers.%d.mlp.shared_expert.gate_proj.weight",
          "layers.%d.mlp.shared_expert.up_proj.weight",
          "layers.%d.mlp.shared_expert.down_proj.weight",
          "layers.%d.mlp.shared_expert_gate.weight"};
      DpfSet& S = pf_sets_[l];
      S.nr = 0;
      for (const char* f : names) {
        char b[160];
        snprintf(b, sizeof b, f, l);
        const Tensor* t = ckpt.find(b);
        if (!t || S.nr >= 12) continue;
        const uint8_t* d = nullptr;
        size_t nb = 0;
        auto hit = hc_q4_cache_.find(b);
        if (hit != hc_q4_cache_.end() && hit->second.data) {
          d = hit->second.data;
          nb = (size_t)wview(*t).rows * (size_t)hit->second.st4;
        } else if (strstr(f, "mlp.gate.weight") && l < (int)rt_q8_.size() && rt_q8_[l].q) {
          const WView w = wview(*t);
          d = (const uint8_t*)rt_q8_[l].q;
          nb = (size_t)w.rows * (size_t)w.cols;
        } else {
          d = dev_ptr(*t);
          nb = t->data_size;
        }
        if (!d || ((uintptr_t)d & 15) || nb < 16) continue;
        S.r[S.nr].p = (const uint4*)d;
        S.r[S.nr].n = nb / 16;
        S.nr++;
        tot += (double)nb;
      }
      if (pf_next_hc) {
        static const char* nhc_sfx[] = {"input_mix_weight_down.weight", "input_mix_weight_up.weight"};
        for (const char* sfx : nhc_sfx) {
          if (S.nr >= 12) break;
          char b[160];
          if (l + 1 < g_cfg.layers)
            snprintf(b, sizeof b, "layers.%d.attn_hyper_connection.%s", l + 1, sfx);
          else
            snprintf(b, sizeof b, "hyper_connection_mixer.%s", sfx);
          const Tensor* t = ckpt.find(b);
          if (!t) continue;
          const uint8_t* d = nullptr;
          size_t nb = 0;
          auto hit = hc_q4_cache_.find(b);
          if (hit != hc_q4_cache_.end() && hit->second.data) {
            d = hit->second.data;
            nb = (size_t)wview(*t).rows * (size_t)hit->second.st4;
          } else {
            d = dev_ptr(*t);
            nb = t->data_size;
          }
          if (!d || ((uintptr_t)d & 15) || nb < 16) continue;
          S.r[S.nr].p = (const uint4*)d;
          S.r[S.nr].n = nb / 16;
          S.nr++;
          tot += (double)nb;
        }
      }
    }
    fprintf(stderr, "decode prefetch: refreshed for quantized caches, %.2f MB/layer avg\n",
            tot / g_cfg.layers / 1e6);
  }
  void pf_fork(int l) {
    if (!pf_st_ || l < 0 || l >= (int)pf_sets_.size() || !pf_sets_[l].nr) return;
    CK(hipEventRecord(pf_fork_ev_, g_str));
    CK(hipStreamWaitEvent(pf_st_, pf_fork_ev_, 0));
    launch_k_decode_pf(pf_blocks_, 1, 1, 256, 0, pf_sets_[l], d_pf_sink_, pf_st_);
    CK(hipEventRecord(pf_join_ev_, pf_st_));
    pf_pending_ = true;
  }
  void pf_join() {
    if (!pf_pending_) return;
    CK(hipStreamWaitEvent(g_str, pf_join_ev_, 0));
    pf_pending_ = false;
  }

  // GR read: R -> Rhat -> t320 -> G -> x. prefix like
  // "layers.3.attn_hyper_connection" or "hyper_connection_mixer".
  void gr_read(const std::string& prefix, float* x_out) {
    char buf[128];
    snprintf(buf, sizeof buf, "%s.hc_norm.weight", prefix.c_str());
    // hc_norm: BF16 10240 — needs fp32; we did NOT upload per-layer norms!
    // per-layer hc_norm weights are uploaded lazily on first use (see ensure_hcnorm)
    float* hw = ensure_hcnorm(prefix);
    launch_k_rmsnorm_zc_grouped_v1(g_cfg.branches, 1, 1, 1024, 0, d_R, hw, d_Rhat, g_cfg.d, g_cfg.norm_eps, g_cfg.branches, nullptr, g_str);
    snprintf(buf, sizeof buf, "%s.input_mix_weight_down.weight", prefix.c_str());
    gemv_silu(wview(ckpt.at(buf)), d_Rhat, d_t320);  // D3: silu*0.25 epilogue
    snprintf(buf, sizeof buf, "%s.input_mix_weight_up.weight", prefix.c_str());
    const WView up = wview(ckpt.at(buf));
    // D1: fold k_sigmoid_inplace into k_gr_combine (same expression). d_G is
    // not read after this point. QWENOX_GR_COMBINE_SIG=0 restores the launch.
    static const bool gr_sig = !env_zero("QWENOX_GR_COMBINE_SIG");
    static const bool hc_upc_q8 = !env_zero("QWENOX_HC_FUSE");
    if (gr_sig && hc_upc_q8 && up.dtype == 8 && g_cfg.branches == 4 &&
        up.rows == (uint64_t)4 * g_cfg.d && (up.cols % 32) == 0 && up.cols < 1024) {
      q8g32_hc_up_combine_f32_st((const int8_t*)up.data,
                                 (const __half*)(up.data + up.rows * up.cols), d_t320, d_Rhat,
                                 x_out, (uint64_t)g_cfg.d, up.cols, g_str);
    } else if (gr_sig && hc_upc_q8 && up.dtype == 0 && g_cfg.branches == 4 &&
               up.rows == (uint64_t)4 * g_cfg.d && (up.cols % 8) == 0 && up.cols < 1024) {
      bf16_hc_up_combine_f32_st((const uint16_t*)up.data, d_t320, d_Rhat, x_out, (uint64_t)g_cfg.d,
                                up.cols, g_str);
    } else if (gr_sig) {
      gemv(up, d_t320, d_G);
      launch_k_gr_combine_v1((g_cfg.d + 255) / 256, 1, 1, 256, 0, d_G, d_Rhat, x_out, g_cfg.d, g_cfg.branches, g_str);
    } else {
      gemv(up, d_t320, d_G);
      const int rb = g_cfg.rb();
      launch_k_sigmoid_inplace((rb + 255) / 256, 1, 1, 256, 0, d_G, rb, g_str);
      launch_k_gr_combine_v2((g_cfg.d + 255) / 256, 1, 1, 256, 0, d_G, d_Rhat, x_out, g_cfg.d, g_cfg.branches, g_str);
    }
  }

  void gr_write(const std::string& prefix, const float* y) {
    char buf[128];
    snprintf(buf, sizeof buf, "%s.block_inject_weight.weight", prefix.c_str());
    gemv(wview(ckpt.at(buf)), d_Rhat, d_w4);
    launch_k_gr_write((g_cfg.d + 255) / 256, 1, 1, 256, 0, d_w4, d_R, y, g_cfg.d, g_cfg.branches, g_str);
  }

  // lazy cache of per-layer hc_norm + q/k_norm fp32 uploads
  std::unordered_map<std::string, float*> hcnorm_cache_;
  float* ensure_hcnorm(const std::string& prefix) {
    auto it = hcnorm_cache_.find(prefix);
    if (it != hcnorm_cache_.end()) return it->second;
    char buf[128];
    snprintf(buf, sizeof buf, "%s.hc_norm.weight", prefix.c_str());
    const size_t rb = (size_t)g_cfg.rb();
    float* p;
    CK(hipMalloc(&p, rb * 4));
    std::vector<float> tmp(rb);
    ckpt.dequant(ckpt.at(buf), tmp.data());
    CK(hipMemcpy(p, tmp.data(), rb * 4, hipMemcpyHostToDevice));
    hcnorm_cache_[prefix] = p;
    return p;
  }
  float* ensure_norm256(const std::string& name) {
    auto it = hcnorm_cache_.find(name);
    if (it != hcnorm_cache_.end()) return it->second;
    float* p;
    CK(hipMalloc(&p, 256 * 4));
    std::vector<float> tmp(256);
    ckpt.dequant(ckpt.at(name), tmp.data());
    CK(hipMemcpy(p, tmp.data(), 256 * 4, hipMemcpyHostToDevice));
    hcnorm_cache_[name] = p;
    return p;
  }

  // Draft lm_head override: keep a private device copy of the BASE file's
  // q4cp lm_head when an overlay replaced it with a wider dtype. Drafting
  // reads it instead (~0.5x bytes per draft step); verify and serial decode
  // host f32 -> f16（RNE；scale 为正且远离次正规区，异常路径截断即可）
  static uint16_t f32_to_f16_host(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int e = (int)((x >> 23) & 0xff) - 112;  // f16 域内的指数（127-15）
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t)sign;             // 次正规/零：截断
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);  // 上溢：inf
    m += 0x1000u + ((m >> 13) & 1u);               // RNE
    if (m & 0x800000u) { m = 0; e++; }
    return (uint16_t)(sign | ((uint32_t)e << 10) | (m >> 13));
  }

  // Shared QDV1 auto-builder: keeps [0, prefix) + special/added tokens + all
  // CJK tokens (decoding GPT-2 byte-level BPE pieces), aligned to 128 (or 4).
  bool build_auto_draft_vocab_from_tokens(
      const std::vector<std::string>& tokens,
      const std::function<bool(size_t)>& is_special_fn) {
    const size_t nv = std::min<size_t>(tokens.size(), (size_t)g_cfg.vocab);
    if (nv <= 32768) return false;

    int u2b[324];
    for (int i = 0; i < 324; i++) u2b[i] = -1;
    bool in_bs[256] = {};
    for (int b = 33; b <= 126; b++) { in_bs[b] = true; u2b[b] = b; }
    for (int b = 161; b <= 172; b++) { in_bs[b] = true; u2b[b] = b; }
    for (int b = 174; b <= 255; b++) { in_bs[b] = true; u2b[b] = b; }
    int extra = 0;
    for (int b = 0; b < 256; b++) {
      if (!in_bs[b]) u2b[256 + extra++] = b;
    }

    auto has_cjk = [&](const std::string& raw) -> bool {
      std::string bytes;
      bytes.reserve(raw.size());
      for (size_t i = 0; i < raw.size();) {
        const unsigned char c0 = (unsigned char)raw[i];
        uint32_t cp = 0;
        if (c0 < 0x80) {
          cp = c0;
          i += 1;
        } else if ((c0 & 0xE0) == 0xC0 && i + 1 < raw.size()) {
          cp = ((uint32_t)(c0 & 0x1F) << 6) | ((unsigned char)raw[i + 1] & 0x3F);
          i += 2;
        } else {
          bytes = raw;
          break;
        }
        if (cp < 324 && u2b[cp] >= 0) {
          bytes.push_back((char)(unsigned char)u2b[cp]);
        } else {
          bytes = raw;
          break;
        }
      }
      for (size_t i = 0; i < bytes.size();) {
        const unsigned char b0 = (unsigned char)bytes[i];
        uint32_t cp = 0;
        if (b0 < 0x80) {
          i += 1;
          continue;
        } else if ((b0 & 0xE0) == 0xC0 && i + 1 < bytes.size()) {
          cp = ((uint32_t)(b0 & 0x1F) << 6) | ((unsigned char)bytes[i + 1] & 0x3F);
          i += 2;
        } else if ((b0 & 0xF0) == 0xE0 && i + 2 < bytes.size()) {
          cp = ((uint32_t)(b0 & 0x0F) << 12) |
               ((uint32_t)((unsigned char)bytes[i + 1] & 0x3F) << 6) |
               ((unsigned char)bytes[i + 2] & 0x3F);
          i += 3;
        } else if ((b0 & 0xF8) == 0xF0 && i + 3 < bytes.size()) {
          cp = ((uint32_t)(b0 & 0x07) << 18) |
               ((uint32_t)((unsigned char)bytes[i + 1] & 0x3F) << 12) |
               ((uint32_t)((unsigned char)bytes[i + 2] & 0x3F) << 6) |
               ((unsigned char)bytes[i + 3] & 0x3F);
          i += 4;
        } else {
          i += 1;
          continue;
        }
        if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
            (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x2A6DF))
          return true;
      }
      return false;
    };

    std::vector<uint8_t> keep(nv, 0);
    size_t req_prefix = 98304;
    if (const char* ep = getenv("QWENOX_DRAFT_VOCAB_PREFIX"); ep && *ep) {
      const long v = strtol(ep, nullptr, 10);
      if (v >= 0) req_prefix = (size_t)v;
    }
    const size_t prefix = std::min<size_t>(req_prefix, nv);
    for (size_t i = 0; i < prefix; i++) keep[i] = 1;
    for (size_t i = prefix; i < nv; i++) {
      if (is_special_fn(i) || has_cjk(tokens[i])) keep[i] = 1;
    }
    size_t cnt = 0;
    for (size_t i = 0; i < nv; i++) cnt += keep[i];
    const size_t align_mask = ((cnt + 127) & ~(size_t)127) < nv ? 127 : 3;
    for (size_t i = prefix; (cnt & align_mask) != 0 && i < nv; i++) {
      if (!keep[i]) { keep[i] = 1; cnt++; }
    }
    if (cnt == 0 || cnt >= nv) return false;
    h_dv_ids.clear();
    h_dv_ids.reserve(cnt);
    for (size_t i = 0; i < nv; i++)
      if (keep[i]) h_dv_ids.push_back((int)i);
    return true;
  }

  // 从已加载的 GGUF 内嵌词表（tokenizer.ggml.tokens / token_type）自动构建
  // QDV1 高频子词表：前缀 98304 + 特殊 token + 全部 CJK token。
  bool build_auto_gguf_draft_vocab() {
    const gguf::File* gf = g_gguf ? g_gguf : (g_gguf_ple ? g_gguf_ple : g_gguf_mtp);
    if (!gf || !mtp_avail) return false;
    const auto* tv = gf->kv("tokenizer.ggml.tokens");
    if (!tv || !tv->is_array || tv->as.empty()) return false;
    const auto* tt = gf->kv("tokenizer.ggml.token_type");
    const size_t nv = std::min<size_t>(tv->as.size(), (size_t)g_cfg.vocab);
    const bool has_tt = tt && tt->is_array && tt->ai.size() >= nv;
    return build_auto_draft_vocab_from_tokens(tv->as, [&](size_t i) {
      return has_tt && (tt->ai[i] == 3 || tt->ai[i] == 4);
    });
  }

  // 从 HGN 模型目录旁的 tokenizer/tokenizer.json（或 tokenizer.json /
  // QWENOX_TOKENIZER_DIR）自动构建 QDV1 高频子词表（前缀 98304 + 特殊 + CJK）。
  bool build_auto_hgn_draft_vocab() {
    if (!mtp_avail) return false;
    std::vector<std::filesystem::path> dirs;
    if (const char* td = getenv("QWENOX_TOKENIZER_DIR"); td && *td)
      dirs.emplace_back(td);
    if (!ckpt.mappings().empty() && !ckpt.mappings()[0].path.empty()) {
      std::error_code ec;
      const auto base_dir = std::filesystem::path(ckpt.mappings()[0].path).parent_path();
      if (!base_dir.empty()) {
        dirs.push_back(base_dir / "tokenizer");
        dirs.push_back(base_dir);
      }
    }
    for (const auto& dir : dirs) {
      std::error_code ec;
      if (!std::filesystem::is_regular_file(dir / "tokenizer.json", ec)) continue;
      qwenox::Tokenizer tok;
      if (!tok.load(dir.string())) continue;
      return build_auto_draft_vocab_from_tokens(tok.id_to_token(), [&](size_t i) {
        return tok.is_special_token((int)i) || tok.is_added_token((int)i);
      });
    }
    return false;
  }

  // QWENOX_DRAFT_VOCAB_FILE=<QDV1>：草稿头 lm_head 的子词表重打包。
  // 文件：u32 magic 0x31564451('QDV1') + u32 n + n 个升序 u32 全局 id。
  // 设 "0"/"off"/"none" 可显式关闭；未设且为 GGUF/HGN + MTP 时自动从内嵌或同目录
  // tokenizer.json 构建高频子词表（前缀 98304 + CJK + 特殊 token）。
  // verify 始终走完整 lm_head，提交输出/采样分布数学严格无偏。
  void setup_draft_vocab_list() {
    const char* path = getenv("QWENOX_DRAFT_VOCAB_FILE");
    if (path && *path) {
      if (strcmp(path, "0") == 0 || strcmp(path, "off") == 0 || strcmp(path, "none") == 0)
        return;
      FILE* f = fopen(path, "rb");
      if (!f)
        throw std::runtime_error(std::string("draft vocab: cannot open ") + path);
      uint32_t magic = 0, n = 0;
      bool ok = fread(&magic, 4, 1, f) == 1 && magic == 0x31564451u &&
                fread(&n, 4, 1, f) == 1 && n > 0 && n <= (uint32_t)g_cfg.vocab;
      if (ok) {
        h_dv_ids.resize(n);
        ok = fread(h_dv_ids.data(), 4, n, f) == n;
      }
      fclose(f);
      if (!ok) throw std::runtime_error("draft vocab: bad or truncated QDV1 file");
      for (size_t i = 0; i < h_dv_ids.size(); i++) {
        const int v = h_dv_ids[i];
        if (v < 0 || v >= g_cfg.vocab || (i && v <= h_dv_ids[i - 1]))
          throw std::runtime_error("draft vocab: ids must be sorted, unique, in range");
      }
    } else {
      if (!build_auto_gguf_draft_vocab() && !build_auto_hgn_draft_vocab()) return;
    }
    const uint32_t n = (uint32_t)h_dv_ids.size();
    const Tensor& lm = ckpt.at("lm_head.weight");
    // Changing the shortlist changes draft probabilities and may change
    // verify batch sizes. Keep 2560 opt-in for reproducible deployments.
    const char* q2_env = getenv("QWENOX_DRAFT_Q2");
    const bool q2_shape = (g_cfg.d == 2048 && (lm.dtype == 26 || lm.dtype == 27)) ||
                          (g_cfg.d == 2560 && (lm.dtype == 16 || lm.dtype == 8) &&
                           q2_env && strcmp(q2_env, "1") == 0);
    const bool q2 = q2_shape && !df2.on && !env_zero("QWENOX_DRAFT_Q2") &&
                    n >= 2048 && n <= 262144 && (wview(lm).rows % 128) == 0 &&
                    !(lm.dtype == 8 && keep_draft_q8());
    if (lm.dtype != 16 || q2) {
      setup_draft_vocab_gather(lm, q2);
      return;
    }
    const Tensor& emb = ckpt.at("embed_tokens.weight");  // q4cp codebook 来源
    if (emb.dtype != 5)
      throw std::runtime_error("draft vocab: embed_tokens is not q4cp");
    float cb[16];
    memcpy(cb, emb.data, 64);
    float cbmax = 0.f;
    for (float v : cb) cbmax = std::max(cbmax, fabsf(v));
    if (cbmax <= 0.f) throw std::runtime_error("draft vocab: empty codebook");

    const WView wlm = wview(lm);
    const int K = (int)g_cfg.d, ntx = K >> 7;
    const int rowblk = g_cfg.vocab / 128;
    const int RB = 32;  // 4096 行/chunk（21 MiB bf16）
    uint16_t* d_bf = nullptr;
    CK(hipMalloc(&d_bf, (size_t)RB * 128 * K * 2));  // 一次性 scratch：不用 arena
                                                     //（arena 内指针不能 hipFree）
    std::vector<uint16_t> h_bf((size_t)RB * 128 * K);
    const int gs = K / 32;
    std::vector<uint8_t> codes((size_t)n * K / 2);
    std::vector<uint8_t> scales((size_t)n * gs * 2);
    std::vector<float> wrow(K);
    size_t out_r = 0, idi = 0;
    for (int b0 = 0; b0 < rowblk; b0 += RB) {
      const int nb = std::min(RB, rowblk - b0);
      if (idi >= h_dv_ids.size() ||
          (uint64_t)h_dv_ids[idi] >= (uint64_t)(b0 + nb) * 128)
        continue;  // 本 chunk 无选中行
      launch_k_ht_deq_bf16(nb * ntx, 1, 1, 256, 0, wlm.data + (size_t)b0 * ntx * 8192, wlm.suh, wlm.svh + (size_t)b0 * 128, d_bf, K, g_str);
      CK(hipMemcpy(h_bf.data(), d_bf, (size_t)nb * 128 * K * 2,
                   hipMemcpyDeviceToHost));
      while (idi < h_dv_ids.size() &&
             (uint64_t)h_dv_ids[idi] < (uint64_t)(b0 + nb) * 128) {
        const uint16_t* row = h_bf.data() + (size_t)(h_dv_ids[idi] - b0 * 128) * K;
        for (int c = 0; c < K; c++) wrow[c] = hgn::bf16_to_f32(row[c]);
        uint8_t* crow = codes.data() + out_r * (K / 2);
        uint16_t* srow = (uint16_t*)(scales.data() + out_r * gs * 2);
        for (int g = 0; g < gs; g++) {
          float mx = 0.f;
          for (int c = 0; c < 32; c++) mx = std::max(mx, fabsf(wrow[g * 32 + c]));
          const uint16_t sh = f32_to_f16_host(mx / cbmax);
          const float scq = f16_to_f32_host(sh);
          srow[g] = sh;
          for (int c = 0; c < 32; c++) {
            const float w = wrow[g * 32 + c];
            int best = 0;
            float bd = FLT_MAX;
            if (scq > 0.f)
              for (int j = 0; j < 16; j++) {
                const float dd = fabsf(cb[j] * scq - w);
                if (dd < bd) { bd = dd; best = j; }
              }
            uint8_t& byte = crow[(g * 32 + c) / 2];
            if (c & 1) byte |= (uint8_t)(best << 4);
            else byte = (uint8_t)best;
          }
        }
        out_r++;
        idi++;
      }
    }
    CK(hipFree(d_bf));
    if (out_r != n) throw std::runtime_error("draft vocab: row count mismatch");

    const size_t total = 64 + codes.size() + scales.size();
    uint8_t* p = nullptr;
    DALLOC(&p, total);
    CK(hipMemcpy(p, cb, 64, hipMemcpyHostToDevice));
    CK(hipMemcpy(p + 64, codes.data(), codes.size(), hipMemcpyHostToDevice));
    CK(hipMemcpy(p + 64 + codes.size(), scales.data(), scales.size(),
                 hipMemcpyHostToDevice));
    w_dv.dtype = 5;
    w_dv.data = p;
    w_dv.rows = n;
    w_dv.cols = K;
    w_dv.scale_stride = ((uint64_t)(gs * 2) + 15) & ~15ull;
    CK(hipMalloc(&d_dv_ids, (size_t)n * 4));
    CK(hipMemcpy(d_dv_ids, h_dv_ids.data(), (size_t)n * 4, hipMemcpyHostToDevice));
    n_dv = (int)n;
    fprintf(stderr, "draft vocab: %d ids (%.1f%% of vocab), q4cp table %.0f MiB\n",
            n_dv, 100.0 * n / g_cfg.vocab, total / 1048576.0);
  }

  static bool keep_draft_q8() {
    const char* q8 = getenv("QWENOX_DRAFT_LM_Q8");
    return (q8 && strcmp(q8, "0") != 0) || env_zero("QWENOX_DRAFT_LM_IQ4");
  }

  // Q2 keeps original block ids for rescoring. Other formats materialize
  // w_dv in shortlist order and map the winning row through d_dv_ids.
  void setup_draft_vocab_gather(const Tensor& lm, bool q2) {
    const int n = (int)h_dv_ids.size();
    const uint64_t K = g_cfg.d;
    const WView wlm = wview(lm);
    uint64_t tbl = 0;
    uint8_t* p = nullptr;
    CK(hipMalloc(&d_dv_ids, (size_t)n * 4));
    CK(hipMemcpy(d_dv_ids, h_dv_ids.data(), (size_t)n * 4, hipMemcpyHostToDevice));
    const char* tname = "gguf-native";
    int out_dtype = lm.dtype;
    if (ggd_dtype(lm.dtype) || lm.dtype == 0 || lm.dtype == 24) {
      const uint64_t rb =
          ggd_dtype(lm.dtype) ? ggd::row_bytes(lm.dtype - ggd::kDtypeBase, K)
          : lm.dtype == 24    ? ((13 * K / 16 + 15) & ~15ull)
                              : K * 2;
      if (rb % 4) {
        fprintf(stderr, "draft vocab: lm_head row bytes %llu not dword-aligned; off\n",
                (unsigned long long)rb);
        goto off;
      }
      tbl = (size_t)n * rb;
      DALLOC(&p, tbl);
      launch_rows_gather32(wlm.data, rb, d_dv_ids, p, n, rb / 4, g_str);
      tname = ggd_dtype(lm.dtype) ? "gguf-native" : (lm.dtype == 24 ? "q6g64" : "bf16");
    } else if (lm.dtype == 8 && !q2) {
      if (!keep_draft_q8() && (K % 64) == 0) {
        const uint64_t rb = K / 32 * 18;
        tbl = (size_t)n * rb;
        DALLOC(&p, tbl);
        launch_q8g32_gather_iq4nl((const int8_t*)wlm.data,
                                  (const __half*)(wlm.data + wlm.rows * K), wlm.rows, K,
                                  d_dv_ids, p, (uint64_t)n, g_str);
        out_dtype = ggd::kDtypeBase + ggd::kIQ4NL;
        tname = "iq4_nl";
      } else {
        const uint64_t sb = K / 32 * 2;
        tbl = (size_t)n * (K + sb);
        DALLOC(&p, tbl);
        launch_rows_gather32(wlm.data, K, d_dv_ids, p, n, K / 4, g_str);
        launch_rows_gather32(wlm.data + wlm.rows * K, sb, d_dv_ids, p + (size_t)n * K, n, sb / 4,
                             g_str);
        tname = "q8g32";
      }
    } else if (q2 || ((lm.dtype == 26 || lm.dtype == 27) &&
                      (K % 128) == 0 && (wlm.rows % 128) == 0)) {
      if (q2) {
        const int hmode = (lm.dtype == 27) ? 2 : (lm.dtype == 26 ? 1 : 0);
        const size_t n_pad = ((size_t)n + 127u) & ~127u;
        const size_t L = (size_t)K / 64;
        const size_t w_bytes = n_pad * L * sizeof(uint4);
        const size_t s_bytes = n_pad * 32 * sizeof(__half);
        DALLOC(&d_q2_words, w_bytes);
        DALLOC(&d_q2_scales, s_bytes);
        if (n_pad > (size_t)n) {
          CK(hipMemsetAsync(d_q2_words + (size_t)n * L, 0, (n_pad - (size_t)n) * L * sizeof(uint4),
                            g_str));
          CK(hipMemsetAsync(d_q2_scales + (size_t)n * 32, 0,
                            (n_pad - (size_t)n) * 32 * sizeof(__half), g_str));
        }
        const uint64_t chunk = 16384;
        __half* d_tmp = nullptr;
        CK(hipMalloc(&d_tmp, (size_t)chunk * K * sizeof(__half)));
        const uint64_t ntx = K / 128;
        for (uint64_t r0 = 0; r0 < wlm.rows; r0 += chunk) {
          const uint64_t cr = std::min(chunk, wlm.rows - r0);
          const int nty = (int)(cr / 128);
          if (lm.dtype == 8)
            launch_k_q8_draft_deq_f16((const int8_t*)wlm.data + r0 * K,
                (const __half*)(wlm.data + wlm.rows * K) + r0 * (K / 32), d_tmp, (int)cr, g_str);
          else
            launch_k_ht_deq_inrot_f16(nty * (int)ntx, wlm.data + (r0 / 128) * ntx * 8192,
                                      wlm.svh + r0, d_tmp, (int)K, hmode, g_str);
          launch_k_f16_chunk_gather_q2(d_tmp, r0, cr, (int)K, d_dv_ids, d_q2_words, d_q2_scales,
                                       n, g_str);
        }
        CK(hipStreamSynchronize(g_str));
        CK(hipFree(d_tmp));
        q2_ncand = (int)(n_pad / 128) * 2;
        DALLOC(&d_q2_xh, (size_t)8 * K * sizeof(__half));
        DALLOC(&d_q2_cval, (size_t)8 * q2_ncand * sizeof(float));
        DALLOC(&d_q2_cblk, (size_t)8 * q2_ncand * sizeof(int));
        DALLOC(&d_q2_chosen, 8 * 16 * sizeof(int));
        DALLOC(&d_q2_part, 8 * 16 * 4 * 128 * sizeof(float));
        DALLOC(&d_q2_amx, 8 * sizeof(int));
        DALLOC(&d_q2_conf, 8 * sizeof(float));
        const unsigned zc_flags = hipHostMallocMapped | hipHostMallocCoherent;
        CK(hipHostMalloc((void**)&p_q2_out_ids, (size_t)8 * 2048 * sizeof(int), zc_flags));
        CK(hipHostGetDevicePointer((void**)&d_q2_out_ids, p_q2_out_ids, 0));
        q2_lm = wlm;
        q2_hmode = hmode;
        q2_dv_on = true;
        n_dv = n;
        CK(hipGetLastError());
        fprintf(stderr,
                "draft vocab: %d ids (%.1f%% of vocab), q2+top16-rescore(%s) table %.0f MiB\n",
                n_dv, 100.0 * n / g_cfg.vocab, lm.dtype == 8 ? "q8g32" :
                lm.dtype == 16 ? "ht" : lm.dtype == 27 ? "ht4" : "ht4r",
                (w_bytes + s_bytes) / 1048576.0);
        return;
      }
      const uint64_t rb = K / 32 * 18;
      tbl = (size_t)n * rb;
      DALLOC(&p, tbl);
      const uint64_t chunk = 16384;
      uint16_t* d_tmp = nullptr;
      CK(hipMalloc(&d_tmp, (size_t)chunk * K * 2));
      const uint64_t ntx = K / 128;
      for (uint64_t r0 = 0; r0 < wlm.rows; r0 += chunk) {
        const uint64_t cr = std::min(chunk, wlm.rows - r0);
        const int nty = (int)(cr / 128);
        if (lm.dtype == 27)
          launch_k_ht4n_deq_bf16_h(nty * (int)ntx, 1, 1, 256, 0,
                                   wlm.data + (r0 / 128) * ntx * 8192, wlm.suh, wlm.svh + r0,
                                   d_tmp, (int)K, g_str);
        else
          launch_k_ht4r_deq_bf16_h(nty * (int)ntx, 1, 1, 256, 0,
                                   wlm.data + (r0 / 128) * ntx * 8192, wlm.suh, wlm.svh + r0,
                                   d_tmp, (int)K, g_str);
        launch_bf16_chunk_gather_iq4nl(d_tmp, r0, cr, K, d_dv_ids, p, (uint64_t)n, g_str);
      }
      CK(hipStreamSynchronize(g_str));
      CK(hipFree(d_tmp));
      out_dtype = ggd::kDtypeBase + ggd::kIQ4NL;
      tname = lm.dtype == 27 ? "iq4_nl(from ht4)" : "iq4_nl(from ht4r)";
    } else {
      fprintf(stderr, "draft vocab: lm_head dtype %d has no gather path; off\n",
              (int)lm.dtype);
      goto off;
    }
    CK(hipGetLastError());
    w_dv.dtype = out_dtype;
    w_dv.data = p;
    w_dv.rows = n;
    w_dv.cols = K;
    w_dv.scale_stride = wlm.scale_stride;
    n_dv = n;
    fprintf(stderr, "draft vocab: %d ids (%.1f%% of vocab), gathered %s table %.0f MiB\n",
            n_dv, 100.0 * n / g_cfg.vocab, tname, tbl / 1048576.0);
    return;
  off:
    h_dv_ids.clear();
    CK(hipFree(d_dv_ids));
    d_dv_ids = nullptr;
  }

  // still use the production lm_head, so committed outputs are unchanged.
  void setup_draft_lmhead(const Tensor* base_lm) {
    if (!base_lm || base_lm->dtype != 5) return;
    const Tensor& cur = ckpt.at("lm_head.weight");
    if (cur.data == base_lm->data) return;  // no overlay override
    uint64_t cols = base_lm->dims[base_lm->ndims - 1];
    uint64_t rows = base_lm->numel() / cols;
    if (rows != (uint64_t)g_cfg.vocab || cols != (uint64_t)g_cfg.d) return;
    uint8_t* p = nullptr;
    DALLOC(&p, base_lm->data_size);
    CK(hipMemcpy(p, base_lm->data, base_lm->data_size, hipMemcpyHostToDevice));
    w_dlm.dtype = base_lm->dtype;
    w_dlm.data = p;
    w_dlm.rows = rows;
    w_dlm.cols = cols;
    w_dlm.scale_stride = ((cols / 32 * 2) + 15) & ~15ull;
    dlm_on = true;
    fprintf(stderr,
            "draft lm_head: base q4cp %.0f MiB (overlay dtype %d skipped for drafts)\n",
            base_lm->data_size / 1048576.0, (int)cur.dtype);
  }

  // ---- M-RoPE (vision) ----
  // set_mrope expands the request's image grid_thw triples into per-token
  // 3-row positions, replicating HF get_rope_index semantics:
  // text runs take arange+current_pos on all 3 rows; an image run consumes
  // one grid (t, h, w) -> t*(h/2)*(w/2) placeholder tokens on a 3D grid
  // (t outer, h mid, w inner; each row offset by the run's start), and
  // current_pos advances only max(h, w)//2. rope_delta = max(pos)+1-N is the
  // decode offset (HF modeling_qwen4_exp.py:2121,2237-2241).
  bool set_mrope(const std::vector<int>& ids,
                 const std::vector<std::array<int, 3>>& grids) {
    clear_mrope();
    const int IMG = 248056, VID = 248057, MERGE = 2;
    const int N = (int)ids.size();
    mrope_pos_.assign(N, {0, 0, 0});
    auto type = [&](int id) { return id == IMG ? 1 : id == VID ? 2 : 0; };
    size_t gi = 0;
    int cur = 0;
    long long pmax = -1;
    for (int i = 0; i < N;) {
      int tp = type(ids[i]), j = i + 1;
      while (j < N && type(ids[j]) == tp) j++;
      if (tp == 0) {
        for (int k = i; k < j; k++) {
          int p = cur + (k - i);
          mrope_pos_[k] = {p, p, p};
        }
        pmax = std::max<long long>(pmax, cur + (j - i) - 1);
        cur += j - i;
      } else {
        if (gi >= grids.size()) return false;
        auto g = grids[gi++];
        if (g[0] < 1 || g[1] <= 0 || g[2] <= 0 || g[1] % MERGE || g[2] % MERGE)
          return false;
        int t = g[0], h = g[1] / MERGE, w = g[2] / MERGE;
        if ((long long)t * h * w != j - i) return false;
        int k = i;
        for (int tt = 0; tt < t; tt++)
          for (int hh = 0; hh < h; hh++)
            for (int ww = 0; ww < w; ww++, k++)
              mrope_pos_[k] = {cur + tt, cur + hh, cur + ww};
        pmax = std::max<long long>(pmax, cur + std::max({t - 1, h - 1, w - 1}));
        cur += std::max(g[1], g[2]) / MERGE;
      }
      i = j;
    }
    if (gi != grids.size()) return false;  // unconsumed grids
    rope_delta_ = (int)(pmax + 1 - N);
    mrope_active_ = true;
    mrope_grids_ = grids;  // kvsnap meta: pixel-agnostic placeholders need this
    mrope_gen_++;
    CK(hipMemcpy(d_rdelta, &rope_delta_, 4, hipMemcpyHostToDevice));
    return true;
  }

  void clear_mrope() {
    img_inj.clear();  // vision per-request state dies with the mrope request
    img_emb_rows = 0;
    img_hash_ = 0;
    img_single_hashes_.clear();
    img_prefix_hashes_.clear();
    mrope_grids_.clear();
    if (!mrope_active_ && rope_delta_ == 0) return;
    mrope_active_ = false;
    rope_delta_ = 0;
    mrope_pos_.clear();
    mrope_gen_++;
    CK(hipMemcpy(d_rdelta, &rope_delta_, 4, hipMemcpyHostToDevice));
  }

  // ---- Vision tower wiring (stage 4) ----
  void load_vision(const char* path) {
    vt.lth = lth;
    vt.rbh = rbh;
    vt.d_ltws = d_ltws;
    vt.lt_ws = lt_ws_bytes;
    vt.load(path);
    if (vt.out_dim != g_cfg.d) {
      throw std::runtime_error("vision: projection_dim " + std::to_string(vt.out_dim) +
                               " != model d " + std::to_string(g_cfg.d));
    }
    vit_cache_.clear();
    vision_on = true;
  }

  // Estimate the additional allocation peak for this request on candidate slot s.
  // The shared ViT workspace and per-slot embedding high-water marks are already
  // committed and must not be charged a second time. When the device arena can
  // hold the workspace's one-shot reservation (ensure() uses the same test),
  // that part is charged to *arena_need instead of the returned hipMalloc peak.
  size_t vision_memory_need(int s, const VisionMemDemand& demand,
                            size_t* arena_need) const {
    const size_t cap_rows = s == bound_ ? img_emb_cap : slots_[(size_t)s].img_emb_cap;
    return vision_memory_budget(vt.capP, cap_rows, demand,
                                devarena_free_bytes(), arena_need);
  }

  // Run the ViT over each image's patches and build the injection map.
  // grids/ids were already validated by set_mrope (same run-walking logic
  // here); images are t==1 only at this stage. Returns false on any
  // patches/grid mismatch (stderr carries the position).
  bool vision_embeds(const std::vector<int>& ids,
                     const std::vector<std::array<int, 3>>& grids,
                     const std::vector<std::vector<float>>& patches,
                     int cached = 0,
                     const std::vector<uint64_t>* pre_single = nullptr,
                     const std::vector<uint64_t>* pre_prefix = nullptr) {
    img_inj.clear();
    img_emb_rows = 0;
    const int IMG = 248056, VID = 248057, MERGE = 2;
    const int N = (int)ids.size();
    auto type = [&](int id) { return id == IMG ? 1 : id == VID ? 2 : 0; };
    size_t gi = 0, emb_off = 0;
    for (int i = 0; i < N;) {
      int tp = type(ids[i]), j = i + 1;
      while (j < N && type(ids[j]) == tp) j++;
      if (tp == 0) {
        i = j;
        continue;
      }
      if (tp != 1 || gi >= grids.size() || gi >= patches.size()) {
        fprintf(stderr, "vision: unsupported run at prompt pos %d\n", i);
        return false;
      }
      auto g = grids[gi];
      const std::vector<float>& px = patches[gi];
      gi++;
      int gh = g[1], gw = g[2];
      if (g[0] != 1 || gh <= 0 || gw <= 0 || gh % MERGE || gw % MERGE) {
        fprintf(stderr, "vision: bad grid t=%d h=%d w=%d at prompt pos %d\n",
                g[0], g[1], g[2], i);
        return false;
      }
      int P = gh * gw, M = P / 4;
      if ((int)px.size() != P * 1536 || j - i != M) {
        fprintf(stderr,
                "vision: patches/grid mismatch at prompt pos %d "
                "(patches=%zu floats, grid P=%d, run=%d tokens)\n",
                i, px.size(), P, j - i);
        return false;
      }
      if (j <= cached) {
        // Fully inside the reused live prefix: the KV already carries this
        // image's injected embeds. Shape validation above still applies;
        // skip the forward (and the injection rows, which would all fall
        // below the chunk base and be filtered out anyway).
        fprintf(stderr, "vision: image %zu grid=(%d,%d,%d) cached, forward "
                "skipped\n", gi, g[0], gh, gw);
        i = j;
        continue;
      }
      if (emb_off + (size_t)M > img_emb_cap) {
        // Grow WITHOUT losing the rows already written for earlier images of
        // this request: they are only consumed at prefill (k_img_inject), so
        // the old free-then-malloc dropped images 1..k-1 whenever image k
        // overflowed (first multi-image request per slot past 4096 rows).
        size_t ncap = std::max<size_t>(emb_off + M, 4096);
        uint16_t* nbuf = nullptr;
        const size_t bytes = ncap * (size_t)g_cfg.d * 2;
        static std::atomic<bool> test_fired{false};
        const char* test = getenv("QWENOX_VISION_EMBED_OOM");
        const bool inject = test && atoi(test) != 0 && !test_fired.exchange(true);
        hipError_t error = hipSuccess;
        if (inject) {
          fprintf(stderr, "vision: injected allocation failure at d_img_emb (P=%d)\n", P);
          error = hipErrorMemoryAllocation;
        } else {
          error = hipMalloc(&nbuf, bytes);
        }
        if (error != hipSuccess)
          vision_alloc_fail("d_img_emb", bytes, P, error, memstats_snapshot());
        if (d_img_emb && emb_off)
          CK(hipMemcpy(nbuf, d_img_emb, emb_off * (size_t)g_cfg.d * 2,
                       hipMemcpyDeviceToDevice));
        if (d_img_emb) (void)hipFree(d_img_emb);
        d_img_emb = nbuf;
        img_emb_cap = ncap;
      }
      auto t0 = std::chrono::steady_clock::now();
      const uint64_t h1 = (pre_single && (gi - 1) < pre_single->size())
                              ? (*pre_single)[gi - 1]
                              : fnv1a_patches({px});
      const VitCacheKey vkey{g[0], gh, gw, h1,
                             vit_cache_.enabled() ? vit_word_hash64(px.data(), px.size()) : 0,
                             px.size()};
      const size_t emb_elems = (size_t)M * (size_t)g_cfg.d;
      const std::vector<uint16_t>* vhit = vit_cache_.get(vkey);
      if (vhit && vhit->size() == emb_elems) {
        CK(hipMemcpy(d_img_emb + emb_off * (size_t)g_cfg.d, vhit->data(),
                     emb_elems * 2, hipMemcpyHostToDevice));
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
        fprintf(stderr, "vision: image %zu grid=(%d,%d,%d) P=%d M=%d "
                "vit-cache hit (%.1f ms)\n", gi, g[0], gh, gw, P, M, ms);
      } else {
        int Mr = vt.forward(px.data(), P, gh, gw);
        if (Mr != M) return false;
        // forward only enqueues; the stitch copy must observe the finished
        // embeds (and the log line should report real forward time).
        CK(hipStreamSynchronize(g_str));
        CK(hipMemcpy(d_img_emb + emb_off * (size_t)g_cfg.d, vt.d_emb_bf16,
                     emb_elems * 2, hipMemcpyDeviceToDevice));
        if (vit_cache_.can_store(emb_elems * 2)) {
          std::vector<uint16_t> host_emb(emb_elems);
          if (hipMemcpy(host_emb.data(), vt.d_emb_bf16, emb_elems * 2,
                        hipMemcpyDeviceToHost) == hipSuccess) {
            vit_cache_.put(vkey, std::move(host_emb));
          } else {
            (void)hipGetLastError();
          }
        }
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
        fprintf(stderr, "vision: image %zu grid=(%d,%d,%d) P=%d M=%d "
                "forward %.0f ms\n", gi, g[0], gh, gw, P, M, ms);
      }
      for (int k = 0; k < M; k++)
        img_inj.push_back(make_int2((int)emb_off + k, i + k));
      emb_off += M;
      i = j;
    }
    if (gi != grids.size() || gi != patches.size()) {
      fprintf(stderr, "vision: %zu grids/patches for unconsumed runs\n",
              grids.size() - gi);
      return false;
    }
    img_emb_rows = emb_off;
    if (pre_single && pre_prefix &&
        pre_single->size() == patches.size() &&
        pre_prefix->size() == patches.size() + 1) {
      img_single_hashes_ = *pre_single;
      img_prefix_hashes_ = *pre_prefix;
    } else {
      fnv1a_patch_hashes(patches, &img_single_hashes_, &img_prefix_hashes_);
    }
    img_hash_ = img_prefix_hashes_.empty() ? 0 : img_prefix_hashes_.back();
    return true;
  }


  // ---- M-RoPE debug dump (QWENOX_MROPE_DUMP=<file>; syncs the stream) ----
  // Format: "META rope_delta=<d>", then per table fill one line per row:
  //   ROW <base> <row> <pT> <pH> <pW> <cos0> <sin0> ... <cos31> <sin31>
  // and per decode step:
  //   DEC <tag> <rpos> <rdelta> <cos0> <sin0> ... <cos31> <sin31>
  // cos/sin as C %a hexfloats (exact binary value of the fp32 table entry).
  FILE* mrope_dump() {
    if (mrope_dump_ || !getenv("QWENOX_MROPE_DUMP")) return mrope_dump_;
    mrope_dump_ = fopen(getenv("QWENOX_MROPE_DUMP"), "w");
    if (mrope_dump_) fprintf(mrope_dump_, "# qwenox-mrope-dump v1\n");
    return mrope_dump_;
  }

  void dump_rope_cs(int base, int P) {
    FILE* f = mrope_dump();
    if (!f) return;
    if (!mrope_dump_meta_) {
      fprintf(f, "META rope_delta=%d\n", rope_delta_);
      mrope_dump_meta_ = true;
    }
    std::vector<float2> h((size_t)P * 32);
    CK(hipMemcpy(h.data(), d_ropecs, h.size() * sizeof(float2),
                 hipMemcpyDeviceToHost));
    for (int r = 0; r < P; r++) {
      int pT = base + r, pH = base + r, pW = base + r;
      if (mrope_active_ && base + r < (int)mrope_pos_.size()) {
        pT = mrope_pos_[base + r][0];
        pH = mrope_pos_[base + r][1];
        pW = mrope_pos_[base + r][2];
      } else if (mrope_active_) {
        pT = pH = pW = base + r + rope_delta_;
      }
      fprintf(f, "ROW %d %d %d %d %d", base, r, pT, pH, pW);
      for (int i = 0; i < 32; i++)
        fprintf(f, " %a %a", (double)h[(size_t)r * 32 + i].x,
                (double)h[(size_t)r * 32 + i].y);
      fprintf(f, "\n");
    }
    fflush(f);
  }

  void dump_decode_step(int tag) {
    FILE* f = mrope_dump();
    if (!f || !d_cs1) return;
    if (!mrope_dump_meta_) {
      fprintf(f, "META rope_delta=%d\n", rope_delta_);
      mrope_dump_meta_ = true;
    }
    launch_k_rope_dump(1, 1, 1, 32, 0, d_cs1, d_rpos1, d_pos, d_rdelta, g_cfg.rope_theta, g_str);
    float2 h[32];
    int rpos = -1;
    CK(hipMemcpy(h, d_cs1, sizeof h, hipMemcpyDeviceToHost));
    CK(hipMemcpy(&rpos, d_rpos1, 4, hipMemcpyDeviceToHost));
    fprintf(f, "DEC %d %d %d", tag, rpos, rope_delta_);
    for (int i = 0; i < 32; i++)
      fprintf(f, " %a %a", (double)h[i].x, (double)h[i].y);
    fprintf(f, "\n");
    fflush(f);
  }

  // P3-A: mirror the batch base position to device so batch-path kernels read
  // it from memory (a fixed pointer arg replays correctly under graph capture;
  // a baked scalar would freeze the capture-time base). Same value, same math
  // -> bit-identical. Stream-ordered: every consumer's public entry re-writes
  // it before launching. QWENOX_VBASE=0 falls back to scalar args everywhere.
  static bool vbase_on() { return !env_zero("QWENOX_VBASE"); }
  const int* vbptr() const { return vbase_on() ? d_vbase : nullptr; }
  // Staging is a small pinned ring, not one slot: a pinned async copy reads
  // host memory when the stream reaches it, so rewriting a single slot before
  // the GPU got there would hand an earlier chunk the later chunk's base.
  // Each slot's copy is fenced by an event and waited on before reuse (in
  // practice never blocks). NOTE (stage 2 / graph capture): hipEventSynchronize
  // is illegal while capturing -- a captured round needs its own staging slot
  // written before each replay, with the per-round readback as the fence.
  static constexpr int kVbRing = 4;
  hipEvent_t vb_ev[kVbRing] = {};
  int vb_slot = 0;
  void set_vbase(int base) {
    if (!vbase_on()) return;
    const int s = vb_slot;
    vb_slot = (vb_slot + 1) % kVbRing;
    if (vb_ev[s]) CK(hipEventSynchronize(vb_ev[s]));
    else CK(hipEventCreateWithFlags(&vb_ev[s], hipEventDisableTiming));
    p_vbase[s] = base;
    CK(hipMemcpyAsync(d_vbase, p_vbase + s, 4, hipMemcpyHostToDevice, g_str));
    CK(hipEventRecord(vb_ev[s], g_str));
    vb_str[s] = g_str;
  }
  // Before destroying a temporary stream (the graph-capture stream, whose
  // eager boundary ops between segments call set_vbase): retire the slots
  // last recorded on it. A later hipEventSynchronize on an event whose
  // stream is gone reads freed runtime memory (random access violation).
  hipStream_t vb_str[kVbRing] = {};
  void vb_forget_stream(hipStream_t st) {
    for (int s = 0; s < kVbRing; s++)
      if (vb_ev[s] && vb_str[s] == st) {
        CK(hipEventSynchronize(vb_ev[s]));  // stream still alive: completes
        CK(hipEventDestroy(vb_ev[s]));
        vb_ev[s] = nullptr;  // recreated on next use
        vb_str[s] = nullptr;
      }
  }

  // Refill the rope cos/sin table only when the chunk's (base, P) changes:
  // one compute per chunk, shared by all 12 QSA layers (stream-ordered).
  // M-RoPE: host fill with the request's per-token 3-row positions,
  // slot-interleaved; same fp64 expression as k_rope_cs (pow + libm cos/sin,
  // cast to float). Text requests keep the device-kernel fill untouched.
  void ensure_rope_cs(int base, int P) {
    if (base == ropecs_base_ && P == ropecs_P_ && mrope_gen_ == ropecs_gen_)
      return;
    if (mrope_active_) {
      double tab[32];
      for (int i = 0; i < 32; i++)
        tab[i] = rope_inv_freq(g_cfg.rope, g_cfg.rope_theta, 64, i);
      h_ropecs_.resize((size_t)P * 32);
      const int mropeN = (int)mrope_pos_.size();
      for (int r = 0; r < P; r++)
        for (int i = 0; i < 32; i++) {
          // Spec verify runs with base=q+1 >= N: mrope_pos_ only holds the
          // prompt's N rows. Verified positions keep advancing from the last
          // mrope row by +1 (same linear sequence mrope_step_ produces), so
          // fall back to rope_delta_ + absolute position out of range.
          int p = (base + r < mropeN)
                      ? mrope_pos_[base + r][mrope_slot_row(i)]
                      : (base + r + rope_delta_);
          double ang = (double)p * tab[i];
          h_ropecs_[(size_t)r * 32 + i] =
              make_float2((float)cos(ang), (float)sin(ang));
        }
      CK(hipMemcpy(d_ropecs, h_ropecs_.data(),
                   (size_t)P * 32 * sizeof(float2), hipMemcpyHostToDevice));
    } else {
      if (!vg_capturing_) set_vbase(base);
      launch_k_rope_cs((P * 32 + 255) / 256, 1, 1, 256, 0, d_ropecs, base, P, vbptr(), g_str);
    }
    ropecs_base_ = base;
    ropecs_P_ = P;
    ropecs_gen_ = mrope_gen_;
    dump_rope_cs(base, P);
  }

  // ---- GDN front fusion (QWENOX_GDN_PRE, default on; =0 off) --------------
  bool gdnf_on_ = false;
  int* gdnf_cnt_ = nullptr;
  int* gdn_step_cnt_ = nullptr;
  float* d_gdn_ytmp_ = nullptr;
  bool gdnf_ok(const WView& a, const WView& b) const {
    return gdnf_on_ && a.dtype == 5 && b.dtype == 5 && a.rows == 48 && b.rows == 48 &&
           a.cols == b.cols && a.cols % 32 == 0 && g_cfg.gdn_nqkv() == 10240;
  }
  bool gdnf_q4cp_ok(const WView& a, const WView& b) const {
    const int nqkv = g_cfg.gdn_nqkv(), hv = g_cfg.gdn_hv;
    return gdnf_on_ && a.dtype == 5 && b.dtype == 5 &&
           a.rows == (uint64_t)hv && b.rows == (uint64_t)hv && a.cols == b.cols &&
           a.cols > 0 && (a.cols % 32) == 0 && nqkv > 4096 && ((nqkv - 4096) % 256) == 0 &&
           hv > 0 && hv <= 64;
  }
  bool gdnf_bf16_ok(const WView& a, const WView& b) const {
    const int nqkv = g_cfg.gdn_nqkv(), hv = g_cfg.gdn_hv;
    return gdnf_on_ && g_dense_rowfast && a.dtype == 0 && b.dtype == 0 &&
           a.rows == (uint64_t)hv && b.rows == (uint64_t)hv && a.cols == b.cols &&
           a.cols >= 2048 && (a.cols % 8) == 0 && nqkv > 4096 && ((nqkv - 4096) % 256) == 0 &&
           hv > 0 && hv <= 64;
  }
  void gdnf_init() {
    DALLOC(&gdn_step_cnt_, 64 * sizeof(int));
    CK(hipMemset(gdn_step_cnt_, 0, 64 * sizeof(int)));
    DALLOC(&d_gdn_ytmp_, 6144 * sizeof(float));
    if (env_zero("QWENOX_GDN_PRE")) return;
    DALLOC(&gdnf_cnt_, 64);
    CK(hipMemset(gdnf_cnt_, 0, 64));
    gdnf_on_ = true;
    fprintf(stderr, "GDN front fusion: on (P=1 decode)\n");
  }
  void gdn(int l, int gi, const float* x, float* y) {
    char buf[128];
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_qkv.weight", l);
    const WView qkvw = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_z.weight", l);
    const WView zw = wview(ckpt.at(buf));
    // D4: qkv and z share x; merge when the dtypes match (mixed -> fallback).
    const WView gdn_ws[2] = {qkvw, zw};
    float* const gdn_ys[2] = {d_qkv, d_z};
    const bool gdn_pair = gemv2(qkvw, zw, x, d_qkv, d_z);
    if (!gdn_pair) gemv(qkvw, x, d_qkv);
    // conv + silu (state per layer)
    const int nqkv = g_cfg.gdn_nqkv(), hv = g_cfg.gdn_hv, gv = g_cfg.gdn_v();
    float* convst = d_convst + (size_t)gi * 3 * nqkv;
    const float* cw = d_convw + (size_t)gi * nqkv * 4;
    // split: q [0,2048) k [2048,4096) v [4096,nqkv)
    float* qp = d_qkv;
    float* kp = d_qkv + 2048;
    float* vp = d_qkv + 4096;
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_a.weight", l);
    const WView aw = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_b.weight", l);
    const WView bw = wview(ckpt.at(buf));
    if (gdnf_ok(aw, bw)) {
      // conv + l2norm + a/b + gates in one launch (bit-identical, see k_gdnf_pre)
      launch_k_gdnf_pre(32, 1, 1, 512, 0, d_qkv, cw, convst, 1.f / sqrtf(128.f), aw.data + 64, aw.data + 64 + aw.rows * aw.cols / 2, (const float*)aw.data, aw.scale_stride, bw.data + 64, bw.data + 64 + bw.rows * bw.cols / 2, (const float*)bw.data, bw.scale_stride, x, (int)aw.cols, d_g48, d_beta48, d_Alog + (size_t)gi * hv, d_dtbias + (size_t)gi * hv, gdnf_cnt_, g_str);
    } else if (gdnf_q4cp_ok(aw, bw)) {
      launch_k_gdnf_q4cp_pre(nqkv, hv, d_qkv, cw, convst, 1.f / sqrtf(128.f),
                             aw.data + 64, aw.data + 64 + aw.rows * aw.cols / 2,
                             (const float*)aw.data, aw.scale_stride,
                             bw.data + 64, bw.data + 64 + bw.rows * bw.cols / 2,
                             (const float*)bw.data, bw.scale_stride,
                             x, (int)aw.cols, d_g48, d_beta48,
                             d_Alog + (size_t)gi * hv, d_dtbias + (size_t)gi * hv, g_str);
    } else if (gdnf_bf16_ok(aw, bw)) {
      launch_k_gdnf_bf16_pre(nqkv, hv, d_qkv, cw, convst, 1.f / sqrtf(128.f),
                             (const uint16_t*)aw.data, (const uint16_t*)bw.data, x, (int)aw.cols,
                             d_g48, d_beta48, d_Alog + (size_t)gi * hv,
                             d_dtbias + (size_t)gi * hv, g_str);
    } else {
    launch_k_gdn_conv((nqkv + 255) / 256, 1, 1, 256, 0, d_qkv, cw, convst, d_qkv, nqkv, g_str);
    // note: in-place (cur==out) is safe: read cur[ch] before write out[ch]
    launch_k_l2norm_qk(16, 1, 1, 128, 0, qp, kp, 128, 1.f / sqrtf(128.f), g_str);
    gemv(aw, x, d_g48 /*tmp*/);
    gemv(bw, x, d_beta48 /*tmp: raw b*/);
    launch_k_gdn_gates(1, 1, 1, 64, 0, d_g48, d_beta48, d_Alog + (size_t)gi * hv, d_dtbias + (size_t)gi * hv, d_g48, d_beta48, hv, hv, g_str);
    }
    pf_fork(l);  // decode prefetch: overlaps step/norm/out_proj
    static const bool gdn_step_gn = !env_zero("QWENOX_GDN_STEP_GN");
    static const bool gdn_step_fast = !env_zero("QWENOX_GDN_STEP_FAST");
    static const bool gdn_step_f2_set = getenv("QWENOX_GDN_STEP_F2") != nullptr;
    static const bool gdn_step_f2_env =
        gdn_step_f2_set && !env_zero("QWENOX_GDN_STEP_F2");
    const bool gdn_step_f2 = gdn_step_f2_set ? gdn_step_f2_env : (hv <= 40);
    static const bool gdn_step_f3 =
        getenv("QWENOX_GDN_STEP_F3") != nullptr && !env_zero("QWENOX_GDN_STEP_F3");
    if (gdn_step_gn) {
      if (!gdn_pair) gemv(zw, x, d_z);
      if (gdn_step_fast && d_S_bf16 && d_gdn_ytmp_ && gdn_step_cnt_) {
        launch_k_gdn_step_gn_128_bf16(4 * hv, 1, 1, 128, 0, qp, kp, vp, d_g48, d_beta48, d_S_bf16 + (size_t)gi * hv * 128 * 128, d_z, d_gdnnorm + (size_t)gi * 128, d_gdn_ytmp_, vp, gdn_step_cnt_, g_cfg.norm_eps, g_str);
      } else if (gdn_step_fast && gdn_step_f3 && d_gdn_ytmp_) {
        launch_k_gdn_step_gn_yt(4 * hv, 1, 1, 128, 0, qp, kp, vp, d_g48, d_beta48, d_S + (size_t)gi * hv * 128 * 128, d_z, d_gdn_ytmp_, g_str);
        launch_k_gdn_norm_128(hv, 1, 1, 128, 0, d_gdn_ytmp_, d_z, d_gdnnorm + (size_t)gi * 128, vp, g_cfg.norm_eps, g_str);
      } else if (gdn_step_fast && gdn_step_f2) {
        launch_k_gdn_step_gn_f2(hv, 1, 1, 256, 0, qp, kp, vp, d_g48, d_beta48, d_S + (size_t)gi * hv * 128 * 128, d_z, d_gdnnorm + (size_t)gi * 128, vp, g_cfg.norm_eps, g_str);
      } else if (gdn_step_fast && d_gdn_ytmp_ && gdn_step_cnt_) {
        launch_k_gdn_step_gn_128(4 * hv, 1, 1, 128, 0, qp, kp, vp, d_g48, d_beta48, d_S + (size_t)gi * hv * 128 * 128, d_z, d_gdnnorm + (size_t)gi * 128, d_gdn_ytmp_, vp, gdn_step_cnt_, g_cfg.norm_eps, g_str);
      } else {
        launch_k_gdn_step_gn(hv, 1, 1, 512, 0, qp, kp, vp, d_g48, d_beta48, d_S + (size_t)gi * hv * 128 * 128, d_z, d_gdnnorm + (size_t)gi * 128, vp, g_cfg.norm_eps, g_str);
      }
    } else {
      launch_k_gdn_step(hv, 1, 1, 512, 0, qp, kp, vp, d_g48, d_beta48, d_S + (size_t)gi * hv * 128 * 128, vp /*out in place*/, 128, 128, hv, g_cfg.gdn_hk, g_str);
      // out written over vp is safe: k_gdn_step reads vh before writing out
      if (!gdn_pair) gemv(zw, x, d_z);
      launch_k_gdn_gatednorm(hv, 1, 1, 128, 0, vp, d_z, d_gdnnorm + (size_t)gi * 128, vp, 128, g_cfg.norm_eps, nqkv, gv, nullptr, g_str);
    }
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.out_proj.weight", l);
    gemv(wview(ckpt.at(buf)), vp, y);
  }

  template <typename KVT>
  void qsa_attn(const KVT* kc, const KVT* vc, const int* ptab = nullptr,
                const float* gs = nullptr) {
    // QWENOX_QSA_DEC_SHV=1（opt-in 实验）：SharedV 特化快 ~0.3ms/tok 但不逐位
    // （43.5K 自检 diff=70/6144，bisect 唯一分歧项；10K 下偶然一致）。
    static const bool dec_shv =
        getenv("QWENOX_QSA_DEC_SHV") && !env_zero("QWENOX_QSA_DEC_SHV");
    const int hq = g_cfg.qsa_hq, hkv = g_cfg.qsa_hkv, hqk = hq / hkv;
    if (dec_shv) {
      qsa_flash_st(true, true, true, qsa_kvt_id<KVT>(), d_qs, kc, vc, d_attn, 1, 256, hkv, hq, qsa_dense ? nullptr : d_iselected, 0, d_pos, d_pacc, d_pml, 0, ptab, nullptr, QSA_DEC_NSPLIT, hkv, g_str);
    } else {
      qsa_flash_st(true, false, true, qsa_kvt_id<KVT>(), d_qs, kc, vc, d_attn, 1, 256, hkv, hq, qsa_dense ? nullptr : d_iselected, 0, d_pos, d_pacc, d_pml, 0, ptab, nullptr, QSA_DEC_NSPLIT, hkv, g_str);
    }
    launch_k_qsa_flash_combine_v1(hqk, hkv, 1, 64, 0, d_pml, d_pacc, d_attn, hqk, 256, d_pos, gs, 0, 0, nullptr, g_str);
  }

  void qsa(int l, int qi, const float* x, float* y) {
    char buf[128];
    rope_tab_ensure_all(g_cfg.rope_theta, g_cfg.rotary_dim);
    snprintf(buf, sizeof buf, "layers.%d.self_attn.q_proj.weight", l);
    const WView qw = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "layers.%d.self_attn.k_proj.weight", l);
    const WView kw = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "layers.%d.self_attn.v_proj.weight", l);
    const WView vw = wview(ckpt.at(buf));
    bool qkv_done = false;
    if (!qsa_dense) {
      snprintf(buf, sizeof buf, "layers.%d.self_attn.indexer.index_qk_proj.weight", l);
      const WView idxw = wview(ckpt.at(buf));
      if (gemv4(qw, kw, vw, idxw, x, d_qg, d_kb, d_vb, d_iproj)) {
        qkv_done = true;
      } else {
        gemv(idxw, x, d_iproj);
      }
      if (index_q8()) {
        int8_t* keys8 = d_ik8 + (size_t)qi * ik_layer_blocks * 128;
        float* keys_s = d_iks + (size_t)qi * ik_layer_blocks;
        launch_k_index_qa_p1(5, 128, 0, g_str, d_iproj, d_inorm + qi * 256, nullptr,
                                            d_iraw + qi * 512, nullptr, d_pos,
                                            g_cfg.norm_eps, g_cfg.rope_theta,
                                            d_rdelta, kvpt(), nullptr,
                                            d_iq8, d_iqs, keys8, keys_s);
        launch_k_index_scores_p1_q8(80, 256, 0, g_str, d_iq8, d_iqs, keys8, keys_s,
                                    d_iscores, d_pos, kvpt(), d_iscores + index_blocks);
        launch_k_index_select_p1(1, 256, 0, g_str, d_iscores, d_iselected, d_pos,
                                 d_iscores + index_blocks);
      } else {
        float* keys = d_ik + (size_t)qi * ik_layer_blocks * 128;
        uint16_t* keys16 =
            d_ikh ? d_ikh + (size_t)qi * ik_layer_blocks * 128 : nullptr;
        static const bool idx_fast = !env_zero("QWENOX_INDEX_DEC_FAST");
        if (idx_fast) {
          launch_k_index_qa_p1(5, 128, 0, g_str, d_iproj, d_inorm + qi * 256, d_iq,
                                              d_iraw + qi * 512, keys, d_pos,
                                              g_cfg.norm_eps, g_cfg.rope_theta,
                                              d_rdelta, kvpt(), keys16);
          launch_k_index_scores_p1(80, 256, 0, g_str, d_iq, keys, d_iscores, d_pos, kvpt());
          launch_k_index_select_p1(1, 256, 0, g_str, d_iscores, d_iselected, d_pos);
        } else {
          launch_k_index_q(dim3(1, 4), 128, 0, g_str, d_iproj, d_inorm + qi * 256, d_iq,
                                                  1, g_cfg.norm_eps, g_cfg.rope_theta, d_pos,
                                                  0, nullptr, d_rdelta);
          launch_k_index_append(1, 128, 0, g_str, d_iproj, d_inorm + qi * 256 + 128,
                                               d_iraw + qi * 512, keys, d_pos,
                                               g_cfg.norm_eps, g_cfg.rope_theta,
                                               d_rdelta, kvpt(), keys16);
          launch_k_index_scores((index_blocks + 3) / 4, 128, 0, g_str, d_iq, keys, d_iscores,
                                                                   index_blocks, d_pos,
                                                                   kvpt());
          index_select(d_iscores, index_blocks, d_iselected, 0, 1, d_pos);
        }
      }
    }
    if (!qkv_done && !gemv3(qw, kw, vw, x, d_qg, d_kb, d_vb)) {
      gemv(qw, x, d_qg);
      if (!gemv2(kw, vw, x, d_kb, d_vb)) {  // D4: k/v share the dtype in GGUF
        gemv(kw, x, d_kb);
        gemv(vw, x, d_vb);
      }
    }
    snprintf(buf, sizeof buf, "layers.%d.self_attn.q_norm.weight", l);
    float* qnw = ensure_norm256(buf);
    snprintf(buf, sizeof buf, "layers.%d.self_attn.k_norm.weight", l);
    float* knw = ensure_norm256(buf);
    static const bool qsa_fuse = !env_zero("QWENOX_QSA_FUSE") && g_cfg.rotary_dim == 64;
    const int hq = g_cfg.qsa_hq;
    if (qsa_fuse) {
      pf_fork(l);  // decode prefetch (QSA)
      if (qsa_kv_q8) {
        auto* kc = d_kcq + (size_t)qi * kv_layer_rows * 16;
        auto* vc = d_vcq + (size_t)qi * kv_layer_rows * 16;
        launch_k_qsa_prep_p1_v1(hq + 2, 1, 1, 256, 0, d_qg, qnw, d_qs, d_gs, d_kb, d_vb, knw, kc, vc, nullptr, kvpt(), d_pos, d_rdelta, g_cfg.norm_eps, g_str);
        qsa_attn(kc, vc, kvpt(), d_gs);
      } else if (qsa_kv_nvfp4) {
        auto* kc = d_kcn + (size_t)qi * kv_layer_rows * 32;
        auto* vc = d_vcn + (size_t)qi * kv_layer_rows * 32;
        launch_k_qsa_prep_p1_v5(hq + 2, 1, 1, 256, 0, d_qg, qnw, d_qs, d_gs, d_kb, d_vb, knw, kc, vc, nullptr, kvpt(), d_pos, d_rdelta, g_cfg.norm_eps, g_str);
        qsa_attn(kc, vc, kvpt(), d_gs);
      } else if (qsa_kv_fp16) {
        auto* kc = fp16_kc((size_t)qi * kv_layer_rows * 512);
        auto* vc = fp16_vc((size_t)qi * kv_layer_rows * 512);
        launch_k_qsa_prep_p1_v2(hq + 2, 1, 1, 256, 0, d_qg, qnw, d_qs, d_gs, d_kb, d_vb, knw, kc, vc, vct_layer(qi), kvpt(), d_pos, d_rdelta, g_cfg.norm_eps, g_str);
        qsa_attn(kc, vc, kvpt(), d_gs);
      } else if (qsa_kv_fp32) {
        float* kc = d_kc + (size_t)qi * kv_layer_rows * 512;
        float* vc = d_vc + (size_t)qi * kv_layer_rows * 512;
        launch_k_qsa_prep_p1_v3(hq + 2, 1, 1, 256, 0, d_qg, qnw, d_qs, d_gs, d_kb, d_vb, knw, kc, vc, nullptr, kvpt(), d_pos, d_rdelta, g_cfg.norm_eps, g_str);
        qsa_attn(kc, vc, kvpt(), d_gs);
      } else {
        uint16_t* kc = d_kcb + (size_t)qi * kv_layer_rows * 512;
        uint16_t* vc = d_vcb + (size_t)qi * kv_layer_rows * 512;
        launch_k_qsa_prep_p1_v4(hq + 2, 1, 1, 256, 0, d_qg, qnw, d_qs, d_gs, d_kb, d_vb, knw, kc, vc, vct_layer(qi), kvpt(), d_pos, d_rdelta, g_cfg.norm_eps, g_str);
        qsa_attn(kc, vc, kvpt(), d_gs);
      }
      snprintf(buf, sizeof buf, "layers.%d.self_attn.o_proj.weight", l);
      gemv(wview(ckpt.at(buf)), d_attn, y);
      return;
    }
    // per-head: q[h] = zcnorm(qg[h*512 .. +256]); gate[h] = qg[h*512+256 ..]
    launch_k_qsa_qsplit_v1(hq, 1, 1, 256, 0, d_qg, qnw, d_qs, d_gs, 256, g_cfg.norm_eps, 0, nullptr, g_str);
    launch_k_rmsnorm_zc_grouped_v1(2, 1, 1, 256, 0, d_kb, knw, d_kb, 256, g_cfg.norm_eps, 1, nullptr, g_str);
    launch_k_rope((hq * 32 + 127) / 128, 1, 1, 128, 0, d_qs, hq, 256, 64, d_pos, g_cfg.rope_theta, d_rdelta, g_str);
    launch_k_rope((2 * 32 + 127) / 128, 1, 1, 128, 0, d_kb, 2, 256, 64, d_pos, g_cfg.rope_theta, d_rdelta, g_str);
    pf_fork(l);  // decode prefetch (QSA)
    // append to cache at *d_pos
    if (qsa_kv_q8) {
      auto* kc = d_kcq + (size_t)qi * kv_layer_rows * 16;
      auto* vc = d_vcq + (size_t)qi * kv_layer_rows * 16;
      launch_k_store_kv_q8(4, 1, 1, 128, 0, d_kb, d_vb, kc, vc, 1, 0, kvpt(), d_pos, g_str);
      qsa_attn(kc, vc, kvpt());
    } else if (qsa_kv_nvfp4) {
      auto* kc = d_kcn + (size_t)qi * kv_layer_rows * 32;
      auto* vc = d_vcn + (size_t)qi * kv_layer_rows * 32;
      launch_k_store_kv_nvfp4(4, 1, 1, 128, 0, d_kb, d_vb, kc, vc, 1, 0, kvpt(), d_pos, g_str);
      qsa_attn(kc, vc, kvpt());
    } else if (qsa_kv_fp16) {
      auto* kc = fp16_kc((size_t)qi * kv_layer_rows * 512);
      auto* vc = fp16_vc((size_t)qi * kv_layer_rows * 512);
      launch_k_store_kv_fp16(2, 1, 1, 256, 0, d_kb, d_vb, kc, vc, 1, 0, kvpt(), d_pos, vct_layer(qi), g_str);
      qsa_attn(kc, vc, kvpt());
    } else if (qsa_kv_fp32) {
      float* kc = d_kc + (size_t)qi * kv_layer_rows * 512;
      float* vc = d_vc + (size_t)qi * kv_layer_rows * 512;
      launch_k_store_kv(2, 1, 1, 256, 0, d_kb, d_vb, kc, vc, d_pos, kvpt(), g_str);
      qsa_attn(kc, vc, kvpt());
    } else {
      uint16_t* kc = d_kcb + (size_t)qi * kv_layer_rows * 512;
      uint16_t* vc = d_vcb + (size_t)qi * kv_layer_rows * 512;
      // BTV: keep the transposed prefill V cache complete for decoded
      // positions (read later by sparse prefill/verify via k_qsa_wmma<true>)
      launch_k_store_kv_bf16(2, 1, 1, 256, 0, d_kb, d_vb, kc, vc, d_pos, vct_layer(qi), kvpt(), g_str);
      qsa_attn(kc, vc, kvpt());
    }
    launch_k_sigmoid_gate((hq * 256 + 255) / 256, 1, 1, 256, 0, d_attn, d_gs, d_attn, hq * 256, g_str);
    snprintf(buf, sizeof buf, "layers.%d.self_attn.o_proj.weight", l);
    gemv(wview(ckpt.at(buf)), d_attn, y);
  }


  // ---- 专家权重直读(零拷贝,gfx1151 统一内存;唯一形态,全量 arena 已移除)
  // load_arena 已把 .mlp.experts. 张量登记为 host mmap 指针;kernel 直读
  // 页缓存实测 224 GB/s(tools/tgv2_probe,与 GTT 同一片 DRAM),gather
  // kernel 按专家 id 索引全量张量,读到的字节与 arena 逐位一致 → 数值
  // 不变、kernel 零改动。decode 无 D2H routing 同步、无 H2D staging,
  // 指针全程静态,图捕获照常。
  // (2026-09-12 staging 方案曾记"裸指针 Memory Fault",与今日实测矛盾;
  //  当时 fault 应另有原因,本路径以 oracle 验证为准。)
  // Single-token routed down projection (trunk decode + MTP draft) into
  // d_moeacc. The atomic kernel sums the 10 expert partials in wave-schedule
  // order, so a decode step was not bit-reproducible: timing changes (another
  // slot's work in between, a debug sync) flipped near-tie tokens thousands of
  // steps later. The top-k kernel keeps the partials in registers and sums in
  // expert order, overwriting every row (no memset). QWENOX_MOE_DOWN_ATOMIC /
  // QWENOX_MOE_ATOMIC restore the old path.
  bool moe_down_direct(int k, const WView& dn) const {
    return moe_down_topk && ((k == 10 && dn.cols == 640) || (k == 8 && dn.cols == 512));
  }
  // Routed-expert tensor -> operands of the q4cp-style grouped kernels. q4cp
  // (dtype 5): 64 B codebook header, one f16 scale per 32 cols (GSH 0). hgn v2
  // i4r (dtype 23): codes at 0, linear -8..7 book, one scale per 128 (GSH 2).
  struct XCodes {
    const uint8_t* codes;
    const uint8_t* scales;
    const float* cb;
  };
  static XCodes xcodes(const WView& w) {
    if (w.dtype == 23) return {w.data, w.data + w.rows * w.cols / 2, g_i4r_cb};
    return {w.data + 64, w.data + 64 + w.rows * w.cols / 2, (const float*)w.data};
  }
  template <int GSH>
  void moe_down1_t(int k, const WView& dn, const int* topids) {
    const XCodes c = xcodes(dn);
    if (moe_down_direct(k, dn)) {
      static const bool moe_dn_fast =
          getenv("QWENOX_MOE_DN_FAST") != nullptr && !env_zero("QWENOX_MOE_DN_FAST");
      if (moe_dn_fast && k == 10 && g_cfg.d % 8 == 0) {
        launch_k_q4cp_gemv_gd_topk_5w_gsh(GSH, (unsigned)(g_cfg.d / 8), 1, 1, 160, 0, c.codes, c.scales, c.cb, d_hid, d_moeacc, topids, d_topw, (uint64_t)g_cfg.d, dn.cols, dn.scale_stride, (uint64_t)g_cfg.moe_mid, g_str);
        return;
      }
      const uint64_t row_pairs = (g_cfg.d + 1) / 2, warps_per_block = 128 / 32;
      if constexpr (GSH == 2)
        launch_k_q4cp_gemv_gd_topk_h16_v3((unsigned)((row_pairs + warps_per_block - 1) / warps_per_block), 1, 1, 128, 0, c.codes, c.scales, c.cb, d_hid, d_moeacc, topids, d_topw, (uint64_t)g_cfg.d, dn.cols, dn.scale_stride, (uint64_t)g_cfg.moe_mid, 1, 16 /*id_stride*/, (uint64_t)g_cfg.d, g_str, k);
      else
        launch_k_q4cp_gemv_gd_topk_h16_v2((unsigned)((row_pairs + warps_per_block - 1) / warps_per_block), 1, 1, 128, 0, c.codes, c.scales, c.cb, d_hid, d_moeacc, topids, d_topw, (uint64_t)g_cfg.d, dn.cols, dn.scale_stride, (uint64_t)g_cfg.moe_mid, 1, 16 /*id_stride*/, (uint64_t)g_cfg.d, g_str, k);
      return;
    }
    // v3 kernel: 2 rows per warp -> k * (d/2) warp-pairs
    uint64_t pairs = (uint64_t)k * ((g_cfg.d + 1) / 2);
    if constexpr (GSH == 2)
      launch_k_q4cp_gemv_gd_v3((unsigned)((pairs + 15) / 16), 1, 1, 512, 0, c.codes, c.scales, c.cb, d_hid, d_moeacc, topids, d_topw, (uint64_t)g_cfg.d, dn.cols, dn.scale_stride, (uint64_t)g_cfg.moe_mid, k, 16 /*id_stride*/, 0 /*acc_stride*/, k, g_str);
    else
      launch_k_q4cp_gemv_gd_v2((unsigned)((pairs + 15) / 16), 1, 1, 512, 0, c.codes, c.scales, c.cb, d_hid, d_moeacc, topids, d_topw, (uint64_t)g_cfg.d, dn.cols, dn.scale_stride, (uint64_t)g_cfg.moe_mid, k, 16 /*id_stride*/, 0 /*acc_stride*/, k, g_str);
  }
  void moe_down1(int k, const WView& dn, const int* topids) {
    if (dn.dtype == 23)
      moe_down1_t<2>(k, dn, topids);
    else
      moe_down1_t<0>(k, dn, topids);
  }
  // hgn v2 rotation helpers (k_v2_rot): P rows of n values, f32 in / f32 or
  // f16 out; pre = input plane (rot_in), post = output plane (rot_out).
  void v2_rot(const float* x, uint64_t xs, void* y, uint64_t ys, const float* pre,
              const float* post, int n, int P, bool outh = false) {
    const unsigned waves = (unsigned)P * (n / 128);
    if (outh)
      launch_k_v2_rot_v1((waves + 7) / 8, 1, 1, 256, 0, x, xs, y, ys, pre, post, n, P, g_str);
    else
      launch_k_v2_rot_v2((waves + 7) / 8, 1, 1, 256, 0, x, xs, y, ys, pre, post, n, P, g_str);
  }
  // i4r routed experts for one token (decode / MTP-free trunk): x -> d_moeacc.
  //   rot_in(x, su) -> gate_up (rotated) -> k_i4r_mid (rot_out, silu*u,
  //   rot_in(down.suh)) -> down (rotated, weighted sum over experts) ->
  //   rot_out(acc, down.svh). svh is shared by all experts of a layer, so the
  //   output rotation runs once on the weighted sum.
  void moe_v2_1(int k, const WView& gu, const WView& dn, const float* x, const int* topids,
                bool pp = false) {
    const int d = g_cfg.d, mid = g_cfg.moe_mid;
    if (!moe_down_direct(k, dn)) CK(hipMemsetAsync(d_moeacc, 0, d * 4, g_str));
    // pp: k_moe_pre already wrote the rotated x to d_moe_xr
    float* const xr = pp ? d_moe_xr : d_ey;
    if (!pp) v2_rot(x, 0, d_ey, 0, gu.suh, nullptr, d, 1);  // d_ey: free until the shared expert
    const XCodes c = xcodes(gu);
    const uint64_t pairs = (uint64_t)k * mid;
    launch_k_q4cp_gemv_gg_v1((unsigned)((pairs + 15) / 16), 1, 1, 512, 0, c.codes, c.scales, c.cb, xr, d_guv, topids, (uint64_t)2 * mid, gu.cols, gu.scale_stride, k, 0 /*x_stride*/, 16 /*id_stride*/, k, nullptr, g_str);
    launch_k_i4r_mid(k, 1, 1, 2 * mid / 128 * 32, 0, d_guv, 2 * mid, d_hid, mid, gu.svh, dn.suh, mid, 0, nullptr, nullptr, 0, g_str);
    moe_down1(k, dn, topids);
    if (!pp) v2_rot(d_moeacc, 0, d_moeacc, 0, nullptr, dn.svh, d, 1);  // pp: in k_moe_post
  }
  // Trellis 3D routed-expert mode: 0 = Qwenox ht4r (dtype=26), 1 = Halogen v2 ht4 (dtype=16 L4),
  // 2 = Halogen v2 ht3 (dtype=16 L3), 3 = Halogen 0.22+ ht4 (dtype=27 L4),
  // 4 = Halogen 0.22+ ht3 (dtype=27 L3).
  static int ht_moe_mode(const WView& w) {
    if (w.dtype == 26) return 0;
    if (w.dtype == 27) return (w.scale_stride == 3) ? 4 : 3;
    return (w.scale_stride == 3) ? 2 : 1;
  }
  static bool ht4r_p1_f16_on() {
    static const bool v = !env_zero("QWENOX_HT4R_P1_F16");
    return v;
  }
  // Trellis (ht4r dtype=26 / Halogen ht4,ht3 dtype=16,27) 3D routed-expert decode (P=1):
  // Mode 1..4 default to FP16-activation / fdot2 kernels (k_ht43_moe_gu_mid_h -> k_ht4r_moe_dn_h)
  // unless QWENOX_HT4R_P1_F16=0. Mode 0 uses the FP32 path.
  void moe_ht4r_1(int k, const WView& gu, const WView& dn, const float* x, const int* topids,
                  bool x_rotated = false, bool acc_zeroed = false, bool x_is_f16 = false) {
    const int d = g_cfg.d, mid = g_cfg.moe_mid;
    const int gu_m = ht_moe_mode(gu), dn_m = ht_moe_mode(dn);
    if (!acc_zeroed) CK(hipMemsetAsync(d_moeacc, 0, (size_t)d * 4, g_str));
    const bool use_f16 =
        (gu_m >= 1 && gu_m <= 4 && dn_m >= 1 && dn_m <= 4 && ht4r_p1_f16_on());
    if (use_f16) {
      if (!x_rotated || !x_is_f16) v2_rot(x, 0, d_ey, 0, gu.suh, nullptr, d, 1, true);
      launch_k_ht43_moe_gu_mid_h(gu.data, gu.svh, dn.suh, (const __half*)d_ey, topids,
                                 (__half*)d_hid, 1, k, d, mid, 16, g_str, gu_m);
      launch_k_ht4r_moe_dn_h(dn.data, dn.svh, (const __half*)d_hid, topids, d_topw, d_moeacc,
                             1, k, d, mid, 16, g_str, dn_m);
      return;
    }
    if (!x_rotated || x_is_f16) v2_rot(x, 0, d_ey, 0, gu.suh, nullptr, d, 1);  // d_ey: free until shared expert
    static const bool gu_mid_on = !env_zero("QWENOX_HT4R_GU_MID");
    if (gu_m != 0 || gu_mid_on) {
      launch_k_ht43_moe_gu_mid(gu.data, gu.svh, dn.suh, d_ey, topids, d_hid, 1, k, d, mid, 16, g_str, gu_m);
    } else {
      launch_k_ht4r_moe_gu(gu.data, gu.svh, d_ey, topids, d_guv, 1, k, d, mid, 16, g_str, gu_m);
      launch_k_ht4r_mid_rot(d_guv, dn.suh, topids, d_hid, 1, k, mid, 16, g_str);
    }
    launch_k_ht4r_moe_dn(dn.data, dn.svh, d_hid, topids, d_topw, d_moeacc, 1, k, d, mid, 16, g_str, dn_m);
  }
  // GGUF routed experts g (trunk layer g_ggx[l] or the MTP layer g_ggx_mtp;
  // needs gg_on() || gg_mtp_on() for the scratch buffers): x f32 [P][d] with top-k
  // rows (16 wide) -> acc f32 [P][d], every element overwritten (no memset).
  // P == 1 (decode graph): sort-free per-pair tiles on private scratch.
  // P > 1: stable GPU bucketing + 64-slot tiles on the prefill workspaces
  // (F16 x in d_xbf16b, which is never cached; hid F16 in d_hidb; unweighted
  // pairs in d_guvb, dead again once the weighted reduce has run).
  // ey/sg (optional, P > 48 only): the shared-expert output/gate logit are
  // added in the reduce (k_moe_reduce_pw_sg) instead of by k_axpy_sg after the
  // call. Returns true when they were consumed; false means the caller must
  // still add them (small-P GEMV path).
  bool moe_gguf(const GgExperts& g, const float* x, const int* topids, const float* topw,
                float* acc, int P, const float* ey = nullptr, const float* sg = nullptr,
                hipEvent_t se_wait = nullptr, bool ey_bf16 = false, bool out_bf16 = false,
                int layer_idx = -1, bool grouped = false) {
    const int k = g_cfg.topk, E = g_cfg.experts, d = g_cfg.d, mid = g_cfg.moe_mid;
    // Small P (decode, spec verify): raw-block GEMVs, FP32 hid, weighted sum in
    // expert-rank order written straight to acc (26_kernels_moe_gguf.inc).
    // QWENOX_GG_GEMV=<max P> (default 48 = moegg::kUqMaxP, 0 = always WMMA).
    // Every P <= 48 (decode, spec verify, batched verify / drafts, small
    // prefill tails) takes the GEMV family, whose per-(token, slot) arithmetic
    // does not depend on P -> concurrent == single-run bit for bit (with the
    // row-invariant dense q8g32 WMMA). P > 48 is prefill: WMMA tiles.
    static const int gemv_max = [] {
      const char* s = getenv("QWENOX_GG_GEMV");
      return std::min(s && *s ? atoi(s) : moegg::kUqMaxP, moegg::kUqMaxP);
    }();
    // 2 <= P <= 48: experts shared between the P tokens are read once
    // (bit-identical to the plain path); unweighted pairs go to d_guvb.
    // QWENOX_GG_UQ=0 disables (then P > 8 re-reads per slot: slow).
    static const bool uq_on = [] {
      const char* s = getenv("QWENOX_GG_UQ");
      return !(s && *s == '0');
    }();
    const bool uq = uq_on && P >= 2;
    if (P <= gemv_max && P <= maxbatch_cap) {
      // Strata-style dynamic cold-expert pruning (decode P=1 and verify P<=48;
      // trunk layers only, never MTP). Default off (bit-identical when unset).
      static const struct MoePruneCfg {
        int min_k, max_k, max_uniq, protect_ends;
        float drop_ratio, drop_mass, sing_ratio;
        bool on;
        MoePruneCfg() {
          auto ei = [](const char* n, int d) { const char* s = getenv(n); return s && *s ? atoi(s) : d; };
          auto ef = [](const char* n, float d) { const char* s = getenv(n); return s && *s ? (float)atof(s) : d; };
          min_k = std::max(1, ei("QWENOX_MOE_MIN_K", 2));
          max_k = ei("QWENOX_MOE_MAX_K", 0);
          max_uniq = ei("QWENOX_MOE_MAX_UNIQ", 0);
          protect_ends = std::max(0, ei("QWENOX_MOE_PROTECT_ENDS", 0));
          drop_ratio = ef("QWENOX_MOE_DROP_RATIO", 0.f);
          drop_mass = ef("QWENOX_MOE_DROP_MASS", 0.f);
          sing_ratio = ef("QWENOX_MOE_SING_RATIO", 0.f);
          on = (max_k > 0) || (max_uniq > 0) || (drop_ratio > 0.f) || (drop_mass > 0.f) || (sing_ratio > 0.f);
          if (on)
            fprintf(stderr,
                    "moe prune: on (min_k=%d max_k=%d max_uniq=%d protect_ends=%d "
                    "drop_ratio=%.2f drop_mass=%.2f sing_ratio=%.2f)\n",
                    min_k, max_k, max_uniq, protect_ends, drop_ratio, drop_mass, sing_ratio);
        }
      } mp_cfg;
      const bool layer_ok = layer_idx < 0 || mp_cfg.protect_ends == 0 ||
                            (layer_idx >= mp_cfg.protect_ends &&
                             layer_idx < g_cfg.layers - mp_cfg.protect_ends);
      if (mp_cfg.on && &g != &g_ggx_mtp && layer_ok) {
        grouped = false;  // pruning mutates the slot ids after routing
        launch_moe_gg_prune(const_cast<int*>(topids), const_cast<float*>(topw), P, k, 16,
                            mp_cfg.min_k, mp_cfg.max_k, mp_cfg.drop_ratio, mp_cfg.drop_mass,
                            mp_cfg.sing_ratio, mp_cfg.max_uniq, g_str);
      }
      if (moe_gg_gemv(g.tgu, g.tdn, g.gate, g.up, g.down, x, topids, topw,
                      P == 1 ? d_hid : d_hidb, acc, P, d, mid, 16, g_str,
                      uq ? d_gg_uq : nullptr, uq ? d_guvb : nullptr, k,
                      uq ? ey : nullptr, uq ? sg : nullptr, uq ? se_wait : nullptr, grouped))
        return uq && ey && sg;  // dedup path consumes ey/sg directly into acc
    }
    if (se_wait) CK(hipStreamWaitEvent(g_str, se_wait, 0));
    int *tokidx, *pairids, *ntiles;
    float *pw, *pairs;
    MoeTile* tiles;
    __half *x16, *hid;
    int max_tiles_up, max_tiles_dn;
    bool mt_up = false, mt_dn = false;
    if (P == 1) {
      launch_moe_gg_route1(topids, topw, 1, k, 16, d_gg_tok, d_gg_pw, d_gg_pid,
                           d_gg_tiles, d_gg_nt, g_str);
      tokidx = d_gg_tok, pairids = d_gg_pid, ntiles = d_gg_nt, pw = d_gg_pw;
      tiles = d_gg_tiles, x16 = d_gg_x16, hid = d_gg_hid, pairs = d_gg_pairs;
      max_tiles_up = max_tiles_dn = k;
    } else {
      if (P > maxbatch_cap) throw std::runtime_error("moe_gguf: P exceeds the batch buffers");
      moe_routing.run(topids, topw, d_tokidx, d_pweight, d_eoff, d_pairids, P, k, E);
      // mt (§11.5 contract, hgn v2 / q4cp parity): merge the 64-slot tiles of
      // one expert into 128-slot super-tiles so each weight K stage is decoded
      // once for both halves. Decoupled per half (up/down) so mixed layers
      // (e.g. UD-IQ4_XS IQ3_XXS/IQ4_XS gate+up + Q5_0 down) still run BN=128
      // on their LUT half; per-(slot, row) K order is unchanged -> bit-identical.
      static const bool gg_mt_env = [] {
        const char* s = getenv("QWENOX_GG_MT");
        return !(s && *s == '0');
      }();
      const bool mt_ok = gg_mt_env && P > 1 && (int64_t)P * k >= 80 * E;
      auto gg_has_mt_up = [](int t) {
        return ggx_is_lut(t) || t == moegg::kQ80 || t == moegg::kQ4K || t == moegg::kQ5K ||
               t == moegg::kBf16;
      };
      auto gg_has_mt_dn = [](int t) {
        return ggx_is_lut(t) || t == moegg::kQ80 || t == moegg::kQ4K || t == moegg::kQ5K ||
               t == moegg::kQ6K || t == moegg::kQ50 || t == moegg::kQ51 || t == moegg::kBf16;
      };
      mt_up = mt_ok && gg_has_mt_up(g.tgu);
      mt_dn = mt_ok && gg_has_mt_dn(g.tdn);
      launch_k_moe_tiles(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, E, mt_up ? 128 : 64);
      tokidx = d_tokidx, pairids = d_pairids, ntiles = d_moentiles, pw = d_pweight;
      tiles = d_moetiles, x16 = (__half*)d_xbf16b, hid = (__half*)d_hidb, pairs = d_guvb;
      max_tiles_up = mt_up ? (P * k + 127) / 128 + E : (P * k + 63) / 64 + E;
      max_tiles_dn = mt_dn ? (P * k + 127) / 128 + E : (P * k + 63) / 64 + E;
      if (mt_up || mt_dn) {
        static bool logged = false;
        if (!logged) {
          logged = true;
          fprintf(stderr, "gguf moe prefill: mt BN=128 (QWENOX_GG_MT=0 disables)\n");
        }
      }
    }
    const bool x16_in = xb_bf16_only_ && x == d_xb;
    if (x16_in) {
      xb_bf16_only_ = false;
      launch_bf16_to_f16_v8(d_xbf16, x16, (size_t)P * d / 8, g_str);
    } else {
      const size_t n4 = (size_t)P * d / 4;
      launch_f32_to_f16_v4(x, x16, n4, g_str);
    }
    // QWENOX_GG_A4 (deprecated, forbidden for production/benchmarks, default
    // off): linearizes each 128-K weight group in-kernel (per-32 GGUF scales
    // -> one per-128 q map) and runs iu4 WMMA. Q8_0 down and MTP experts keep
    // the F16 path. Verdict/evidence: see 29_kernels_moe_gg_iu4.inc header.
    const int a4m = gg_a4_env();
    auto qt_for = [&](int t) {
      if (t == moegg::kIq4nl) return d_gg_qt + 0 * 8192;
      if (t == moegg::kIq4xs) return d_gg_qt + 1 * 8192;
      return d_gg_qt + 2 * 8192;
    };
    bool a4_up_ok = !mt_up && (a4m & 1) && d_a4x && d_gg_qt &&
                    (g.tgu == moegg::kIq3s || g.tgu == moegg::kIq4xs || g.tgu == moegg::kIq4nl);
    bool a4_dn_ok = !mt_dn && (a4m & 2) && d_a4h && d_gg_qt &&
                    (g.tdn == moegg::kIq4nl || g.tdn == moegg::kIq4xs);
    if (a4_up_ok) {
      launch_quant_a4(x16, P, d, d_a4x, d_a4xs, g_str);
      a4_up_ok = moe_gg_iu4_up(g.tgu, g.gate, g.up, d_a4x, d_a4xs, tokidx, tiles, ntiles,
                               max_tiles_up, hid, mid, d, qt_for(g.tgu), 9.0f, g_str);
    }
    if (!a4_up_ok &&
        !moe_ggx_up(g.tgu, g.gate, g.up, x16, tokidx, tiles, ntiles, max_tiles_up, hid, mid, d,
                    g_str, mt_up))
      throw std::runtime_error("moe_gguf: unsupported expert type");
    if (mt_dn != mt_up)
      launch_k_moe_tiles(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, E, mt_dn ? 128 : 64);
    if (a4_dn_ok) {
      launch_quant_a4(hid, P * k, mid, d_a4h, d_a4hs, g_str);
      a4_dn_ok = moe_gg_iu4_down(g.tdn, g.down, d_a4h, d_a4hs, tiles, ntiles, max_tiles_dn,
                                 (__half*)pairs, d, mid, qt_for(g.tdn), 9.0f, g_str);
    }
    // P2: GGUF down writes f16 pairs (both k_moe_lut and k_moe_gg; half the
    // reduce traffic; reduce widens exactly and accumulates in f32). Default on;
    // QWENOX_GG_PAIRS_F16=0 keeps f32 pairs.
    static const bool gg_pairs_f16_env = !env_zero("QWENOX_GG_PAIRS_F16");
    const bool pairs_f16 = gg_pairs_f16_env && !a4_dn_ok;
    if (!a4_dn_ok &&
        !moe_ggx_down(g.tdn, g.down, hid, tiles, ntiles, max_tiles_dn, pairs, d, mid, g_str,
                      mt_dn, pairs_f16))
      throw std::runtime_error("moe_gguf: unsupported expert type");
    if (a4_up_ok || a4_dn_ok) {
      static bool logged = false;
      if (!logged) {
        logged = true;
        fprintf(stderr,
                "gguf moe prefill: W4A4 iu4 DEPRECATED (up=%d down=%d; per-32 GGUF scales -> per-128 qtab)\n",
                (int)a4_up_ok, (int)a4_dn_ok);
      }
    }
    const dim3 rgrid((d + 255) / 256, P);
    const dim3 rgrid2(((d >> 1) + 255) / 256, P);
    if (k == 10) {
      if (a4_dn_ok || pairs_f16)
        if (ey) {
          if (d % 2 == 0) {
            launch_k_moe_reduce_pw_sg_v2_10(rgrid2, 256, 0, g_str, (const __half*)pairs, pairids, pw, ey, sg, acc, P, d, ey_bf16, out_bf16);
            if (out_bf16 && acc == d_yb) yb_bf16_ = true;
          } else {
            launch_k_moe_reduce_pw_sg_10___half(rgrid, 256, 0, g_str, (const __half*)pairs, pairids, pw, ey, sg, acc, P, d);
          }
        } else
          launch_k_moe_reduce_pw_10___half(rgrid, 256, 0, g_str, (const __half*)pairs, pairids, pw, acc, P, d);
      else if (ey)
        launch_k_moe_reduce_pw_sg_10(rgrid, 256, 0, g_str, pairs, pairids, pw, ey, sg, acc, P, d);
      else
        launch_k_moe_reduce_pw_10(rgrid, 256, 0, g_str, pairs, pairids, pw, acc, P, d);
    } else if (k == 8) {
      if (a4_dn_ok || pairs_f16)
        if (ey) {
          if (d % 2 == 0) {
            launch_k_moe_reduce_pw_sg_v2_8(rgrid2, 256, 0, g_str, (const __half*)pairs, pairids, pw, ey, sg, acc, P, d, ey_bf16, out_bf16);
            if (out_bf16 && acc == d_yb) yb_bf16_ = true;
          } else {
            launch_k_moe_reduce_pw_sg_8___half(rgrid, 256, 0, g_str, (const __half*)pairs, pairids, pw, ey, sg, acc, P, d);
          }
        } else
          launch_k_moe_reduce_pw_8___half(rgrid, 256, 0, g_str, (const __half*)pairs, pairids, pw, acc, P, d);
      else if (ey)
        launch_k_moe_reduce_pw_sg_8(rgrid, 256, 0, g_str, pairs, pairids, pw, ey, sg, acc, P, d);
      else
        launch_k_moe_reduce_pw_8(rgrid, 256, 0, g_str, pairs, pairids, pw, acc, P, d);
    } else {
      throw std::runtime_error("moe_gguf: unsupported topk=" + std::to_string(k));
    }
    return ey != nullptr;
  }

  // hgn q4cp routed experts through the LUT-decode WMMA kernels (QWENOX_MOE_Q4W):
  // same prefill workspaces / dataflow as moe_gguf's P > 1 branch; acc f32
  // [P][d] fully overwritten. Returns false (nothing launched) if unsupported.
  // Whether moe_q4w_run(gu, dn, ..., P) will take the LUT path (no launches).
  bool moe_q4w_ok(const WView& gu, const WView& dn, int P) const {
    const int k = g_cfg.topk, E = g_cfg.experts, d = g_cfg.d, mid = g_cfg.moe_mid;
    if (!moe_q4w || k != 10 || !moe_deterministic || moe_host_route || moe_ordered ||
        moe_untiled || P > maxbatch_cap || gu.dtype != 5 || dn.dtype != 5 ||
        gu.cols != (uint64_t)d || gu.rows != (uint64_t)E * 2 * mid || dn.cols != (uint64_t)mid ||
        dn.rows != (uint64_t)E * d)
      return false;
    const moelut::LutW pgu = lut_q4cp_view(gu.data, gu.rows, gu.cols, gu.scale_stride, 2 * mid, mid);
    const moelut::LutW pdn = lut_q4cp_view(dn.data, dn.rows, dn.cols, dn.scale_stride, d, 0);
    return !(mid % 64 || d % 128 || !moelut::lut_ok(moelut::kQ4CP, pgu, true, d) ||
             !moelut::lut_ok(moelut::kQ4CP, pdn, false, mid));
  }
  // ey/sg (optional): shared-expert output + gate logit, added in the reduce
  // (k_moe_reduce_pw_sg) instead of by k_axpy_sg afterwards.
  // w4hc/Rhc (optional, requires ey): the reduce fuses the HC write-back
  // (k_moe_reduce_pw_sg_hc) and acc is left untouched.
  bool moe_q4w_run(const WView& gu, const WView& dn, const float* x, const int* topids,
                   const float* topw, float* acc, int P, const float* ey = nullptr,
                   const float* sg = nullptr, const float* w4hc = nullptr,
                   uint16_t* Rhc = nullptr) {
    const int k = g_cfg.topk, E = g_cfg.experts, d = g_cfg.d, mid = g_cfg.moe_mid;
    if (!moe_q4w_ok(gu, dn, P)) return false;
    const moelut::LutW pgu = lut_q4cp_view(gu.data, gu.rows, gu.cols, gu.scale_stride, 2 * mid, mid);
    const moelut::LutW pdn = lut_q4cp_view(dn.data, dn.rows, dn.cols, dn.scale_stride, d, 0);
    static bool logged = false;
    if (!logged) {
      logged = true;
      fprintf(stderr, "moe prefill: q4cp LUT WMMA (QWENOX_MOE_Q4W=0 disables)\n");
    }
    KP("moe:route");
    moe_routing.run(topids, topw, d_tokidx, d_pweight, d_eoff, d_pairids, P, k, E);
    // §11.5 mt（q4cp 站）：同专家双 64-tile 合并 BN=128，每个 K stage 的权重
    // 解码一次供两个 tile 半用，逐 bit 不变；默认开，QWENOX_MOE_MT=0 回退。
    // 门槛同 v2：平均每专家 slot >= 80（P=2048 档 v2 实测 −5.2%，小 P 走原
    // 路径）。w4b 与 v2 不同：moe 在关键路径上（segsum==wall，见 §11.5）。
    static const bool moe_mt_env = !env_zero("QWENOX_MOE_MT");
    const bool mt = moe_mt_env && (int64_t)P * k >= 80 * E;
    launch_k_moe_tiles(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, E, mt ? 128 : 64);
    const int max_tiles = mt ? (P * k + 127) / 128 + E : (P * k + 63) / 64 + E;
    __half* x16 = (__half*)d_xbf16b;
    __half* hid = (__half*)d_hidb;
    const size_t n4 = (size_t)P * d / 4;
    launch_f32_to_f16_v4(x, x16, n4, g_str);
    KP("moe:up");
    if (mt)
      moe_lut_up_mt_q4cp(pgu, x16, d_tokidx, d_moetiles, d_moentiles, max_tiles, hid, mid, d,
                         g_str);
    else
      moe_lut_up(moelut::kQ4CP, pgu, x16, d_tokidx, d_moetiles, d_moentiles, max_tiles, hid, mid, d,
                 g_str);
    KP("moe:down");
    // B1 w4b f16 pairs（与 v2 QWENOX_V2_PAIRS_F16 同款）：down 写 f16、reduce 读
    // f16（__half2float 精确拓宽，fp32 累加不变），reduce 读流量减半。默认开
    // （KLD 过线后翻转，=0 回退）。w4b_pairs_f16_env 与分配门控
    // guvb_f16_env 语义同步。
    static const bool pairs_f16 = w4b_pairs_f16_env();
    if (mt)
      moe_lut_down_mt_q4cp(pdn, hid, d_moetiles, d_moentiles, max_tiles, d_guvb, d, mid, g_str,
                           pairs_f16);
    else
      moe_lut_down(moelut::kQ4CP, pdn, hid, d_moetiles, d_moentiles, max_tiles, d_guvb, d, mid,
                   g_str, pairs_f16);
    KP("moe:reduce");
    if (ey)
      if (Rhc)
        if (pairs_f16)
          launch_k_moe_reduce_pw_sg_hc_10___half(dim3((d + 255) / 256, P), 256, 0, g_str, (const __half*)d_guvb, d_pairids, d_pweight, ey, sg, w4hc, Rhc, P, d);
        else
          launch_k_moe_reduce_pw_sg_hc_10(dim3((d + 255) / 256, P), 256, 0, g_str, d_guvb, d_pairids, d_pweight, ey, sg, w4hc, Rhc, P, d);
      else if (pairs_f16)
        launch_k_moe_reduce_pw_sg_10___half(dim3((d + 255) / 256, P), 256, 0, g_str, (const __half*)d_guvb, d_pairids, d_pweight, ey, sg, acc, P, d);
      else
        launch_k_moe_reduce_pw_sg_10(dim3((d + 255) / 256, P), 256, 0, g_str, d_guvb, d_pairids, d_pweight, ey, sg, acc, P, d);
    else if (pairs_f16)
      launch_k_moe_reduce_pw_10___half(dim3((d + 255) / 256, P), 256, 0, g_str, (const __half*)d_guvb, d_pairids, d_pweight, acc, P, d);
    else
      launch_k_moe_reduce_pw_10(dim3((d + 255) / 256, P), 256, 0, g_str, d_guvb, d_pairids,
                                                                       d_pweight, acc, P, d);
    return true;
  }

  // ---- MoE pre/post fusion (QWENOX_MOE_PP, default on; =0 off) ------------
  bool moepp_on_ = false;
  int* moepp_cnt_ = nullptr;
  float* d_moe_xr = nullptr;
  bool moepp_ok(int l, const WView& rtw, int k) const {
    if (!moepp_on_ || dbg || k != 10 || rtw.dtype != 0 || rtw.rows != 512 || rtw.cols % 256 ||
        g_cfg.d % 128 || g_cfg.d / 128 > 64 * 16)
      return false;
    if (gg_on() || !moe_down_direct(k, wview(ckpt.at(lname(l, "mlp.experts.down_proj.weight")))))
      return false;
    const Tensor* t = ckpt.find(lname(l, "mlp.experts.gate_up_proj.weight"));
    return t && t->dtype == 23 && env_router_w32();
  }
  static bool env_router_w32() {
    static const bool w = !env_zero("QWENOX_ROUTER_W32");
    return w;
  }
  static std::string lname(int l, const char* sfx) {
    char b[160];
    snprintf(b, sizeof b, "layers.%d.%s", l, sfx);
    return b;
  }
  void moepp_init() {
    if (env_zero("QWENOX_MOE_PP")) return;
    DALLOC(&moepp_cnt_, 64);
    CK(hipMemset(moepp_cnt_, 0, 64));
    DALLOC(&d_moe_xr, (size_t)g_cfg.d * 4);
    moepp_on_ = true;
    fprintf(stderr, "MoE pre/post fusion: on (P=1 decode)\n");
  }
  // ---- shared expert || routed experts (QWENOX_SE_PAR) ---------------------
  // P=1 decode only. The shared expert reads x alone; its result meets the
  // routed sum in k_axpy_sg_out. Same kernels, private gate/up/hid buffers
  // (the routed path uses d_guv/d_hid) -> bit-identical. No ht split-K
  // scratch (g_ht_zs/g_ht_cnt) user runs on the main stream inside the window.
  // Windows graph execution can fall back with this cross-stream path, so
  // Windows defaults off; QWENOX_SE_PAR=1 restores the old behavior. Linux
  // defaults on, and QWENOX_SE_PAR=0 disables it on both platforms.
  hipStream_t se_st_ = nullptr;
  hipEvent_t se_fork_ev_ = nullptr, se_join_ev_ = nullptr;
  float* d_se_guv = nullptr;
  float* d_se_hid = nullptr;
  float* d_se_ey = nullptr;  // moe_v2_1 uses d_ey as its x-rotation scratch
  float* d_se_sg = nullptr;
  void se_par_init() {
    // Always allocate P=1 SE private scratch (18 KiB) so single-stream MoE+SE
    // overlap never aliases routed d_guv/d_hid/d_ey/d_sg.
    DALLOC(&d_se_guv, 1280 * 4);
    DALLOC(&d_se_hid, 640 * 4);
    DALLOC(&d_se_ey, 2560 * 4);
    DALLOC(&d_se_sg, 64);
#ifdef _WIN32
    const char* se_par = getenv("QWENOX_SE_PAR");
    if (!se_par || strcmp(se_par, "1") != 0) return;
#else
    if (env_zero("QWENOX_SE_PAR")) return;
#endif
    CK(hipStreamCreateWithFlags(&se_st_, hipStreamNonBlocking));
    CK(hipEventCreateWithFlags(&se_fork_ev_, hipEventDisableTiming));
    CK(hipEventCreateWithFlags(&se_join_ev_, hipEventDisableTiming));
    DALLOC(&d_se_guvb, 48 * 2 * (size_t)g_cfg.shexp_mid * 4);
    DALLOC(&d_se_hidb, 48 * (size_t)g_cfg.shexp_mid * 4);
    DALLOC(&d_se_eyb, 48 * (size_t)g_cfg.d * 4);
    DALLOC(&d_se_sgb, 64 * 4);
    fprintf(stderr, "shared expert: parallel stream (P=1 decode)\n");
  }
  // Eager cross-stream hipStreamWaitEvent on se_st_ (40 layers/round) wakes
  // ROCm's internal HSA signal thread to 40-64% CPU on Linux (~15-20 W extra
  // APU package power, pushing C=2/C=4 concurrent verify above 120 W).
  // Inside HIP Graph capture (vg_capturing_), cross-stream edges lower to
  // in-graph hardware dependencies with zero host spin, so Linux defaults to
  // se_pv only while capturing verify graphs (C=1 vgraph) and runs shared
  // expert inline on g_str for eager/concurrent verify (prefill_chunk_vseg).
  // Explicit QWENOX_SE_PAR_V=1/0 overrides on both platforms.
  bool se_par_v_on() const {
    if (se_st_ == nullptr || !d_se_guvb || dbg) return false;
    const char* e = getenv("QWENOX_SE_PAR_V");
    if (e && *e) return strcmp(e, "0") != 0;
#ifdef _WIN32
    return true;
#else
    return vg_capturing_;
#endif
  }
  void se_chain(int l, const float* x, float* guv, float* hid, float* ey, float* sg) {
    char buf[128], ub[128];
    const int sm = g_cfg.shexp_mid;
    snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert.gate_proj.weight", l);
    snprintf(ub, sizeof ub, "layers.%d.mlp.shared_expert.up_proj.weight", l);
    se_gate_up(buf, ub, x, guv, guv + sm, 1, true);
    launch_k_silu_mul((sm + 255) / 256, 1, 1, 256, 0, guv, guv + sm, hid, sm, g_str);
    snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert.down_proj.weight", l);
    gemv(wview(ckpt.at(buf)), hid, ey);
    snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert_gate.weight", l);
    gemv(wview(ckpt.at(buf)), x, sg);
  }
  void moe(int l, const float* x, float* y, const float** defer_post_svh = nullptr) {
    if (defer_post_svh) *defer_post_svh = nullptr;
    char buf[128], ub[128];
    const bool se_par = se_st_ != nullptr && !dbg;
    if (se_par) {
      CK(hipEventRecord(se_fork_ev_, g_str));
      CK(hipStreamWaitEvent(se_st_, se_fork_ev_, 0));
      hipStream_t m = g_str;
      g_str = se_st_;
      se_chain(l, x, d_se_guv, d_se_hid, d_se_ey, d_se_sg);
      CK(hipEventRecord(se_join_ev_, se_st_));
      g_str = m;
    }
    snprintf(buf, sizeof buf, "layers.%d.mlp.gate.weight", l);
    const WView rtw = wview(ckpt.at(buf));
    int k = g_cfg.topk;
    // MOE_PP: router + x rotation + top-k in one launch; moe_v2_1 then skips
    // its own rotation and moe() the output rotation + axpy.
    const bool pp = moepp_ok(l, rtw, k);
    static const bool moe_se_fuse_env = !env_zero("QWENOX_MOE_SE_FUSE");
    if (pp && !se_par && !dbg && !gg_on() && moe_se_fuse_env) {
      snprintf(buf, sizeof buf, "layers.%d.mlp.experts.gate_up_proj.weight", l);
      const WView gu = wview(ckpt.at(buf));
      snprintf(buf, sizeof buf, "layers.%d.mlp.experts.down_proj.weight", l);
      const WView dn = wview(ckpt.at(buf));
      snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert.down_proj.weight", l);
      const WView se_dn = wview(ckpt.at(buf));
      snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert_gate.weight", l);
      const WView se_gw = wview(ckpt.at(buf));
      const int ntx = (int)se_dn.cols / 128, nty = (int)((se_dn.rows + 127) / 128);
      int se_ks = std::max(1, std::min((80 + nty - 1) / nty, ntx));
      while (se_ks > 1 && (size_t)se_ks * nty * 128 > kHtZs) se_ks = (se_ks + 1) / 2;
      const int se_tpb = (ntx + se_ks - 1) / se_ks;
      se_ks = (ntx + se_tpb - 1) / se_tpb;
      const int se_tpc = std::min(se_tpb, 24);
      const size_t se_lds = (size_t)std::max(se_tpc, 8) * 128 * 4;
      if (gu.dtype == 23 && dn.dtype == 23 && moe_down_direct(k, dn) &&
          se_dn.dtype == 16 && !(dense_wmma_on() && dense_wmma_p1_on()) &&
          se_lds <= 16384 && (se_gw.dtype == 0 || se_gw.dtype == 5) && g_cfg.moe_mid == 640) {
        snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert.gate_proj.weight", l);
        snprintf(ub, sizeof ub, "layers.%d.mlp.shared_expert.up_proj.weight", l);
        const WView sg = wview(ckpt.at(buf));
        const WView su = wview(ckpt.at(ub));
        // ceil_probe R2 移植：k_moe_pre_segu 单 launch = router（64 CTA）+
        // SE gate Q4CP + SE gate/up WMMA，替代 se_gate_up + k_moe_pre 两路
        //（探针 10K/43.5K 逐位 diff=0；P=1 图节点 1075→883）。QWENOX_MOE_SEGU=0
        // 回退旧两路；se_gw 非 Q4CP（dtype 5）时也回退。
        static const bool segu_on = !env_zero("QWENOX_MOE_SEGU");
        if (segu_on && se_gw.dtype == 5 && sg.dtype == 16 && su.dtype == 16) {
          const int K2 = (int)sg.cols, ntx2 = K2 / 128;
          const int na2 = (int)(sg.rows / 128), nb2 = (int)(su.rows / 128);
          const int nty2 = na2 + nb2;
          int sg_ks = 0, sg_tpb = 0;
          ht_wmma_split(ntx2, nty2, sg_ks, sg_tpb);
          const int sg_tpc = std::max(1, std::min(sg_tpb, 24 * 1024 / (128 * 2)));
          const size_t lds2 = std::max((size_t)(sg_tpc * 128 + 8) * 2, (size_t)512);
          const unsigned total_blk = (unsigned)(65 + nty2 * sg_ks);
          if (router_q8_on() && rtw.dtype == 0 && rtw.rows == 512) {
            const auto rq = ensure_router_q8(l, rtw);
            launch_k_moe_pre_segu_v1(total_blk, 1, 1, 256, lds2, (const uint16_t*)rtw.data, x, (int)rtw.cols, d_router, gu.suh, d_moe_xr, g_cfg.d, d_topids, d_topw, moepp_cnt_, vz_tap(l, false), se_gw.data, d_se_sg, nty2, na2, sg_tpb, sg_tpc, sg.data, sg.suh, sg.svh, d_se_guv, (int)sg.rows, su.data, su.suh, su.svh, d_se_guv + 640, (int)su.rows, g_ht_zs, g_ht_cnt, rq.q, rq.sc, g_str);
          } else {
            launch_k_moe_pre_segu_v2(total_blk, 1, 1, 256, lds2, (const uint16_t*)rtw.data, x, (int)rtw.cols, d_router, gu.suh, d_moe_xr, g_cfg.d, d_topids, d_topw, moepp_cnt_, vz_tap(l, false), se_gw.data, d_se_sg, nty2, na2, sg_tpb, sg_tpc, sg.data, sg.suh, sg.svh, d_se_guv, (int)sg.rows, su.data, su.suh, su.svh, d_se_guv + 640, (int)su.rows, g_ht_zs, g_ht_cnt, nullptr, nullptr, g_str);
          }
        } else {
        se_gate_up(buf, ub, x, d_se_guv, d_se_guv + 640, 1, true);
        if (se_gw.dtype == 5) {
          launch_k_moe_pre(65, 1, 1, 256, 0, (const uint16_t*)rtw.data, x, (int)rtw.cols, d_router, gu.suh, d_moe_xr, g_cfg.d, d_topids, d_topw, moepp_cnt_, vz_tap(l, false), nullptr, d_se_sg, false, se_gw.data + 64, se_gw.data + 64 + se_gw.rows * se_gw.cols / 2, (const float*)se_gw.data, g_str);
        } else {
          const bool seg_rf = g_dense_rowfast && se_gw.cols % 8 == 0 && se_gw.cols >= 2048;
          launch_k_moe_pre(65, 1, 1, 256, 0, (const uint16_t*)rtw.data, x, (int)rtw.cols, d_router, gu.suh, d_moe_xr, g_cfg.d, d_topids, d_topw, moepp_cnt_, vz_tap(l, false), (const uint16_t*)se_gw.data, d_se_sg, seg_rf, nullptr, nullptr, nullptr, g_str);
        }
        }  // !segu_on / 形状不符的回退块
        if (l == g_cfg.layers - 1) vz_publish(1, false);
        const XCodes cgu = xcodes(gu);
        const uint64_t pairs = (uint64_t)k * g_cfg.moe_mid;
        launch_k_q4cp_gemv_gg_v1((unsigned)((pairs + 15) / 16), 1, 1, 512, 0, cgu.codes, cgu.scales, cgu.cb, d_moe_xr, d_guv, d_topids, (uint64_t)2 * g_cfg.moe_mid, gu.cols, gu.scale_stride, k, 0 /*x_stride*/, 16 /*id_stride*/, k, nullptr, g_str);
        launch_k_i4r_mid((unsigned)(k + (640 + 255) / 256), 1, 1, 2 * g_cfg.moe_mid / 128 * 32, 0, d_guv, 2 * g_cfg.moe_mid, d_hid, g_cfg.moe_mid, gu.svh, dn.suh, g_cfg.moe_mid, k, d_se_guv, d_se_hid, 640, g_str);
        static const bool dn_se_merge = getenv("QWENOX_MOE_DN_SE") && !env_zero("QWENOX_MOE_DN_SE");
        if (dn_se_merge) {
          const XCodes cdn = xcodes(dn);
          const int dn_blocks = (int)(((g_cfg.d + 1) / 2 + 7) / 8);
          launch_k_moe_dn_se((unsigned)(dn_blocks + nty * se_ks), 1, 1, 256, se_lds, dn_blocks, cdn.codes, cdn.scales, cdn.cb, d_hid, d_moeacc, d_topids, d_topw, (uint64_t)g_cfg.d, dn.cols, dn.scale_stride, (uint64_t)g_cfg.moe_mid, se_dn.data, se_dn.suh, se_dn.svh, d_se_hid, d_se_ey, nty, se_ks, nty * 128, (int)se_dn.cols, (int)se_dn.rows, se_tpb, se_tpc, g_ht_zs, g_ht_cnt, g_str);
        } else {
          moe_down1(k, dn, d_topids);
          gemv(se_dn, d_se_hid, d_se_ey);
        }
        if (defer_post_svh && g_cfg.d == 2560) {
          *defer_post_svh = dn.svh;
          return;
        }
        launch_k_moe_post((g_cfg.d / 128 + 7) / 8, 1, 1, 256, 0, d_moeacc, dn.svh, d_se_ey, d_se_sg, y, g_cfg.d, g_str);
        return;
      }
    }
    bool router_done = false;
    bool ht4r_x_rot = false;
    bool ht4r_x_f16 = false;
    if (pp) {
      snprintf(buf, sizeof buf, "layers.%d.mlp.experts.gate_up_proj.weight", l);
      const WView gu0 = wview(ckpt.at(buf));
      launch_k_moe_pre(64, 1, 1, 256, 0, (const uint16_t*)rtw.data, x, (int)rtw.cols, d_router, gu0.suh, d_moe_xr, g_cfg.d, d_topids, d_topw, moepp_cnt_, vz_tap(l, false), nullptr, nullptr, false, nullptr, nullptr, nullptr, g_str);
      router_done = true;
    } else if (router_q8_on() && rtw.dtype == 0 &&
               ((rtw.rows == 256 && k == 8) || (rtw.rows == 512 && k == 10)) &&
               (rtw.cols % 512) == 0 && moepp_cnt_) {
      const auto rq = ensure_router_q8(l, rtw);
      if (rq.q && rq.sc) {
        const float* gu_suh = nullptr;
        void* xr = nullptr;
        if (!gg_on() && (g_cfg.d % 128) == 0) {
          snprintf(buf, sizeof buf, "layers.%d.mlp.experts.gate_up_proj.weight", l);
          const Tensor* gut = ckpt.find(buf);
          snprintf(buf, sizeof buf, "layers.%d.mlp.experts.down_proj.weight", l);
          const Tensor* dnt = ckpt.find(buf);
          if (gut && dnt && is_ht_dtype(gut->dtype) && is_ht_dtype(dnt->dtype)) {
            gu_suh = wview(*gut).suh;
            xr = d_ey;
            ht4r_x_rot = true;
            const int gu_m = ht_moe_mode(wview(*gut)), dn_m = ht_moe_mode(wview(*dnt));
            ht4r_x_f16 = (gu_m >= 1 && gu_m <= 4 && dn_m >= 1 && dn_m <= 4 && ht4r_p1_f16_on());
          }
        }
        launch_k_router_q8_topk_p1(rq.q, rq.sc, x, (int)rtw.cols, d_router, d_topids, d_topw,
                                   moepp_cnt_, vz_tap(l, false), gu_suh, xr, g_str,
                                   ht4r_x_rot ? d_moeacc : nullptr, (int)rtw.rows, k, ht4r_x_f16);
        router_done = true;
      }
    }
    if (!router_done) {
      gemv(rtw, x, d_router);
      // Same switch as router_topk_b: the wave32 kernel is bit-identical and
      // needs no block barriers (1 block of n: ~10.5 us -> 1 wave).
      static const bool w32 = !env_zero("QWENOX_ROUTER_W32");
      if (w32 && (k == 10 || k == 8))
        launch_k_router_topk_w32(1, 1, 1, 32, 0, d_router, d_topids, d_topw, 1, g_cfg.experts, vz_tap(l, false), g_str, k);
      else
        launch_k_router_topk(1, 1, 1, 512, 0, d_router, d_topids, d_topw, g_cfg.experts, k, vz_tap(l, false), g_str);
    }
    if (l == g_cfg.layers - 1) vz_publish(1, false);
    if (dbg) {
      int hi[16];
      float hw[16];
      CK(hipMemcpy(hi, d_topids, k * 4, hipMemcpyDeviceToHost));
      CK(hipMemcpy(hw, d_topw, k * 4, hipMemcpyDeviceToHost));
      fprintf(stderr, "gpu L%02d moe topk:", l);
      for (int i = 0; i < k; i++) fprintf(stderr, " %d:%.5f", hi[i], (double)hw[i]);
      fprintf(stderr, "\n");
    }

    if (gg_on()) {
      moe_gguf(g_ggx.at(l), x, d_topids, d_topw, d_moeacc, 1, nullptr, nullptr, nullptr, false, false, l);
    } else {
      snprintf(buf, sizeof buf, "layers.%d.mlp.experts.gate_up_proj.weight", l);
      WView gu = wview(ckpt.at(buf));
      snprintf(buf, sizeof buf, "layers.%d.mlp.experts.down_proj.weight", l);
      WView dn = wview(ckpt.at(buf));
      if (gu.dtype == 23) {
        moe_v2_1(k, gu, dn, x, d_topids, pp);
      } else if (is_ht_dtype(gu.dtype)) {
        moe_ht4r_1(k, gu, dn, x, d_topids, ht4r_x_rot, ht4r_x_rot, ht4r_x_f16);
      } else {
      if (!moe_down_direct(k, dn)) CK(hipMemsetAsync(d_moeacc, 0, g_cfg.d * 4, g_str));
      const int* topids = d_topids;  // 直读:ids 即专家号,免 D2H 同步
      // fused experts: one grouped launch each for gate_up / silu / down+accum
      {
        // v3 kernel: 2 rows per warp -> k * moe_mid warp-pairs
        uint64_t pairs = (uint64_t)k * g_cfg.moe_mid;
        launch_k_q4cp_gemv_gg_v2((unsigned)((pairs + 15) / 16), 1, 1, 512, 0, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2, (const float*)gu.data, x, d_guv, topids, (uint64_t)2 * g_cfg.moe_mid, gu.cols, gu.scale_stride, k, 0 /*x_stride*/, 16 /*id_stride*/, k, nullptr, g_str);
      }
      launch_k_silu_mul_g_v1((k * g_cfg.moe_mid + 255) / 256, 1, 1, 256, 0, d_guv, d_hid, g_cfg.moe_mid, k, g_str);
      moe_down1(k, dn, topids);
      }
    }
    // shared expert (on se_st_ when se_par: joined here)
    float* const sey = se_par ? d_se_ey : d_ey;
    float* const ssg = se_par ? d_se_sg : d_sg;
    if (se_par)
      CK(hipStreamWaitEvent(g_str, se_join_ev_, 0));
    else
      se_chain(l, x, d_guv, d_hid, d_ey, d_sg);
    // D2: write y directly instead of acc += ... followed by a 40 KiB D2D.
    static const bool axpy_out = !env_zero("QWENOX_AXPY_SG_OUT");
    if (pp) {
      snprintf(buf, sizeof buf, "layers.%d.mlp.experts.down_proj.weight", l);
      launch_k_moe_post((g_cfg.d / 128 + 7) / 8, 1, 1, 256, 0, d_moeacc, wview(ckpt.at(buf)).svh, sey, ssg, y, g_cfg.d, g_str);
    } else if (axpy_out) {
      if (defer_post_svh && (hcf_q8_on_ || hcf_q8g64_on_) && se_par) {
        *defer_post_svh = reinterpret_cast<const float*>(1);
        return;
      }
      launch_k_axpy_sg_out((g_cfg.d + 255) / 256, 1, 1, 256, 0, d_moeacc, sey, ssg, y, g_cfg.d, g_cfg.d, g_str);
    } else {
      launch_k_axpy_sg((g_cfg.d + 255) / 256, 1, 1, 256, 0, d_moeacc, sey, ssg, g_cfg.d, g_cfg.d, g_str);
      CK(hipMemcpyAsync(y, d_moeacc, g_cfg.d * 4, hipMemcpyDeviceToDevice, g_str));
    }
  }

  // PLE host phase: hash + read 16 rows into pinned staging (disk latency — overlapped).
  float* ple_e = nullptr;  // pinned
  // one raw table row (g_ple_rb bytes) -> 160 f32
  void ple_deq(const uint8_t* p, float* dst) const {
    const int pr = g_cfg.ple_row;
    if (ple_iq4) {
      gguf::dequant_row(gguf::IQ4_NL, p, dst, pr);
      return;
    }
    if (ple_q50) {
      gguf::dequant_row(gguf::Q5_0, p, dst, pr);
      return;
    }
    if (ple_q80) {
      gguf::dequant_row(gguf::Q8_0, p, dst, pr);
      return;
    }
    if (ple_bf16) {
      const uint16_t* p16 = (const uint16_t*)p;
      for (int i = 0; i < pr; i++) dst[i] = hgn::bf16_to_f32(p16[i]);
      return;
    }
    for (int i = 0; i < pr; i++) dst[i] = hgn::fp8e4m3_to_f32(p[i]) * ple_tscale;
  }
  // reads the 16 PLE rows for chist position t into dst (pure read of chist;
  // safe to call concurrently for distinct t/dst).
  void ple_rows(int t, float* dst) {
    const int pr = g_cfg.ple_row;
    auto cat = [&](int back) -> int64_t {
      int j = t - back;
      return j < 0 ? pad_id : chist[j];
    };
    const uint8_t* addrs[16];
    // pass 1: compute rows, kick async readahead on all 16 pages (concurrent I/O)
    for (int h = 0; h < 16; h++) {
      int64_t mix = cat(0) * ple_mult[0] ^ (cat(1) * ple_mult[1]);
      if (h >= 8) mix ^= cat(2) * ple_mult[2];
      uint64_t row = (uint64_t)(ple_voff[h] + (int64_t)(mix % ple_vsz[h]));
      const uint8_t* p = ple_table->data + row * g_ple_rb;
      addrs[h] = p;
      madvise((void*)(uintptr_t)((uintptr_t)p & ~4095ull), 4096, MADV_WILLNEED);
    }
#ifdef _WIN32
    static const bool ple_map_on = !env_zero("QWENOX_PLE_MAP");
    if (!ple_map_on && g_ple_win.ok()) {
      uint64_t a64[16];
      uint8_t stg[16 * 320];  // largest PLE row: bf16, 160 values * 2 bytes
      for (int h = 0; h < 16; h++) a64[h] = (uint64_t)(uintptr_t)addrs[h];
      g_ple_win.run(a64, stg, (uint64_t)(uintptr_t)ple_table->data, 16);
      for (int h = 0; h < 16; h++) ple_deq(stg + h * g_ple_rb, dst + h * pr);
      return;
    }
    os_prefetch_ple(addrs, 16, g_ple_rb);
#endif
    // pass 2: read (pages already in flight)
    for (int h = 0; h < 16; h++) ple_deq(addrs[h], dst + h * pr);
  }
  // raw variant: staging keeps the g_ple_rb row bytes per head (fp8 codes,
  // IQ4_NL / Q5_0 / Q8_0 blocks or bf16 values); dequant happens on GPU.
  void ple_rows_fp8(int t, uint8_t* dst) {
    auto cat = [&](int back) -> int64_t {
      int j = t - back;
      return j < 0 ? pad_id : chist[j];
    };
    const uint8_t* addrs[16];
    for (int h = 0; h < 16; h++) {
      int64_t mix = cat(0) * ple_mult[0] ^ (cat(1) * ple_mult[1]);
      if (h >= 8) mix ^= cat(2) * ple_mult[2];
      uint64_t row = (uint64_t)(ple_voff[h] + (int64_t)(mix % ple_vsz[h]));
      const uint8_t* p = ple_table->data + row * g_ple_rb;
      addrs[h] = p;
      madvise((void*)(uintptr_t)((uintptr_t)p & ~4095ull), 4096, MADV_WILLNEED);
    }
#ifdef _WIN32
    static const bool ple_map_on = !env_zero("QWENOX_PLE_MAP");
    if (!ple_map_on && g_ple_win.ok()) {
      uint64_t a64[16];
      for (int h = 0; h < 16; h++) a64[h] = (uint64_t)(uintptr_t)addrs[h];
      g_ple_win.run(a64, dst, (uint64_t)(uintptr_t)ple_table->data, 16);
      return;
    }
    os_prefetch_ple(addrs, 16, g_ple_rb);
#endif
    for (int h = 0; h < 16; h++) memcpy(dst + h * g_ple_rb, addrs[h], g_ple_rb);
  }
  void ple_host(int token, float* dst) {
    chist.push_back(token);
    ple_rows((int)chist.size() - 1, dst);
  }
  void ple_host_raw(int token, uint8_t* dst) {
    chist.push_back(token);
    ple_rows_fp8((int)chist.size() - 1, dst);
  }

  void ple_gpu_proj_tail() {
    const WView kw = wview(ckpt.at("layers.1.ple.key_proj.weight"));
    const WView vw = wview(ckpt.at("layers.1.ple.value_proj.weight"));
    if (kw.dtype == 0 && vw.dtype == 0 && kw.cols == vw.cols && kw.cols >= 2048 &&
        (kw.cols % 8) == 0 && kw.rows >= 64 && vw.rows >= 64) {
      bf16_gemv_brow_st(1, false, (const uint16_t*)kw.data, d_e, d_keys, kw.rows, kw.cols,
                        kw.cols, g_str);
      bf16_gemv_brow_st(1, false, (const uint16_t*)vw.data, d_e, d_v, vw.rows, vw.cols,
                        vw.cols, g_str);
    } else if (kw.dtype == 0 && vw.dtype == 0 && kw.cols == vw.cols &&
               !(g_dense_rowfast && vw.rows < 64 && vw.cols % 8 == 0 && vw.cols >= 2048)) {
      const unsigned b0 = (unsigned)((kw.rows + 15) / 16);
      const unsigned b1 = (unsigned)((vw.rows + 15) / 16);
      launch_k_bf16_gemv_2m(b0 + b1, 1, 1, 512, 0, (const uint16_t*)kw.data, d_keys, kw.rows, b0, (const uint16_t*)vw.data, d_v, vw.rows, d_e, kw.cols, g_str);
    } else if (!gemv2(kw, vw, d_e, d_keys, d_v)) {
      gemv(kw, d_e, d_keys);
      gemv(vw, d_e, d_v);
    }
    // 默认关（opt-in =1）：融合核对部分输入仍有未定位的 1-ulp 级分歧
    //（cw 场景 hash 漂移，其余 6 个融合开关全部逐位通过；保留代码待
    // 用 ring/conv 中间值 dump 做数据级定位后再放开）。其余开关默认开。
    static const bool ple_tail = getenv("QWENOX_PLE_TAIL") &&
                                 !env_zero("QWENOX_PLE_TAIL");
    if (ple_tail && g_cfg.d == 2560 && g_cfg.branches == 4) {
      launch_k_ple_tail(4, 1, 1, 1024, 0, d_keys, d_v, d_R, d_ple_nk, d_ring, d_ringpos, d_ple_convw, g_cfg.norm_eps, g_str);
      return;
    }
    const int d = g_cfg.d, rb = g_cfg.rb(), br = g_cfg.branches;
    launch_k_rmsnorm_zc_grouped_v1(br, 1, 1, 1024, 0, d_keys, d_ple_nk, d_kn, d, g_cfg.norm_eps, br, nullptr, g_str);
    launch_k_rmsnorm_zc_grouped_v1(br, 1, 1, 1024, 0, d_R, d_ple_nk + rb, d_qn, d, g_cfg.norm_eps, br, nullptr, g_str);
    launch_k_ple_gate(br, 1, 1, 1024, 0, d_kn, d_qn, d_v, d_U, d, br, g_str);
    // ring[ringpos] = norm_conv(U)
    launch_k_rmsnorm_zc_ring(br, 1, 1, 1024, 0, d_U, d_ple_nk + 2 * rb, d_ring, d_ringpos, d, g_cfg.norm_eps, g_str);
    launch_k_ple_conv((rb + 255) / 256, 1, 1, 256, 0, d_ring, d_ringpos, d_ple_convw, d_convout, rb, g_str);
    launch_k_add2((rb + 255) / 256, 1, 1, 256, 0, d_R, d_U, d_convout, rb, g_str);
    // device ringpos advanced by k_step_incr (graph) or host upload (direct)
  }
  // PLE device phase: upload + gate/conv kernels (must be enqueued after L0).
  void ple_gpu() {
    CK(hipMemcpyAsync(d_e, ple_e, (size_t)g_cfg.d * 4, hipMemcpyHostToDevice, g_str));
    ple_gpu_proj_tail();
  }
  // Zero-copy PLE device phase for unified decode graph (reads mapped d_zc_ple).
  void enq_ple_zc() {
    const int d = g_cfg.d;
    if (ple_iq4) {
      launch_k_ple_iq4nl_dequant(1, 256, 0, g_str, d_zc_ple, d_e, d / 32, d_zc_ple_seq);
    } else if (ple_q50) {
      launch_k_ple_q50_dequant(1, 256, 0, g_str, d_zc_ple, d_e, d / 32, d_zc_ple_seq);
    } else if (ple_q80) {
      launch_k_ple_q80_dequant(1, 256, 0, g_str, d_zc_ple, d_e, d / 32, d_zc_ple_seq);
    } else if (ple_bf16) {
      launch_k_ple_bf16_dequant(1, 256, 0, g_str, d_zc_ple, d_e, d / 16, d_zc_ple_seq);
    } else {
      launch_k_ple_fp8_dequant(1, 256, 0, g_str, d_zc_ple, d_e, ple_tscale, d / 16, d_zc_ple_seq);
    }
    ple_gpu_proj_tail();
  }
  // Pipeline variant (QWENOX_SAMP_GPU): fp8 tables only; graph ordinal comes
  // from d_pos - req_base, gather counter is monotonic, rows double buffered.
  void enq_ple_zc_pipe() {
    launch_k_ple_fp8_dequant_pipe(1, 256, 0, g_str, d_zc_ple2, d_e, ple_tscale,
                                                 g_cfg.d / 16, 16 * 320, d_zc_ple_cnt,
                                                 d_pos, d_pipe_req_base_);
    ple_gpu_proj_tail();
  }

  // one token; returns true + writes argmax id when want_token
  bool dbg = getenv("QWENOX_DEBUG") != nullptr;
  bool perf = getenv("QWENOX_PERF") != nullptr;
  bool qsa_loop = getenv("QWENOX_QSA_LOOP") != nullptr;  // prefill QSA fallback
  bool qsa_global_v = getenv("QWENOX_QSA_GLOBAL_V") != nullptr;
  bool moe_naive = getenv("QWENOX_MOE_NAIVE") != nullptr;  // prefill MoE fallback
  // Small batches: per-pair naive gemv reads ~the same expert bytes as the
  // packed path (few shared experts) but at ~2x its effective bandwidth
  // (measured: P=8 chunk 0.19s -> 0.14s). 0 disables the auto switch.
  int moe_naive_max = [] {
    const char* e = getenv("QWENOX_MOE_NAIVE_MAX");
    return e ? atoi(e) : 16;
  }();
  // Default small-P down path; QWENOX_MOE_DOWN_ATOMIC restores the old
  // per-expert atomic accumulation for numerical/performance comparisons.
  bool moe_down_topk =
      moe_deterministic && getenv("QWENOX_MOE_DOWN_ATOMIC") == nullptr;
  bool moe_ordered = getenv("QWENOX_MOE_ORDERED") != nullptr;  // diagnostic: expert-order scatter
  bool moe_host_route = getenv("QWENOX_MOE_HOST_ROUTE") != nullptr;
  bool moe_untiled = getenv("QWENOX_MOE_UNTILED") != nullptr;
  bool moe_fp32_io = getenv("QWENOX_MOE_FP32_IO") != nullptr;
  bool moe_up_legacy = getenv("QWENOX_MOE_UP_LEGACY") != nullptr;
  bool moe_up_no_table = getenv("QWENOX_MOE_UP_NO_TABLE") != nullptr;
  bool moe_down_no_table = getenv("QWENOX_MOE_DOWN_NO_TABLE") != nullptr;
  bool moe_reduce_old = getenv("QWENOX_MOE_REDUCE_OLD") != nullptr;
  // bf16 pair rows from the deterministic down kernel; the router weight is
  // applied in fp32 by k_moe_reduce_pw_bf16 instead of pre-multiplied in fp32.
  bool moe_pairs_bf16 = getenv("QWENOX_MOE_PAIRS_BF16") != nullptr;
  // hgn q4cp prefill MoE (P > moe_naive_max) via the LUT-decode F16 WMMA kernels
  // (27_kernels_moe_lut.inc, same dataflow as moe_gguf). Default on,
  // QWENOX_MOE_Q4W=0 回退 tiled k_moe_w4（LT 路径）。开启时 LT 缓冲不分配；
  // decode (P <= moe_naive_max) 不受影响。
  bool moe_q4w = moe_q4w_env();
  bool moe_lt = !moe_q4w;  // prefill MoE: dequant + per-expert hipBLASLt
  bool pp_moe_out = true;
  bool moe_lt_bf16 = true;  // bf16 GEMM outputs (LT path)
  bool moe_lt_cmp = getenv("QWENOX_MOE_LT_CMP") != nullptr;  // debug: in-run fused reference diff
  bool moe_lt_ovl = getenv("QWENOX_MOE_LT_OVL") != nullptr;  // overlap next group's dequant with current GEMMs (LT path)
  // LT loses below ~4K tokens (512 tiny per-expert launches + the d_eoff sync
  // cost more than the GEMM wins; measured 2026-09-10: +0.7s @2K, wash @8K).
  int moe_lt_min = getenv("QWENOX_MOE_LT_MIN") ? atoi(getenv("QWENOX_MOE_LT_MIN")) : 4096;
  bool gdn_loop = getenv("QWENOX_GDN_LOOP") != nullptr;  // prefill GDN fallback
  bool gdn_nosplit = getenv("QWENOX_GDN_NOSPLIT") != nullptr;  // single-kernel GDN fallback
  bool gdn_nostrip = getenv("QWENOX_GDN_NOSTRIP") != nullptr;  // old inter (no strip)
  bool gdn_stream = true;  // four-chunk workspace window
  int gdn_window_chunks = [] {
    const char* e = getenv("QWENOX_GDN_WINDOW_CHUNKS");
    return e ? std::max(1, atoi(e)) : 4;
  }();
  bool gdn_wave = true;  // column-local triangular solve
  bool gdn_pipe = getenv("QWENOX_GDN_PIPE") != nullptr;  // intra/strip two-stream window pipeline (strip path)
  bool gdn_pipe2 = getenv("QWENOX_GDN_PIPE2") != nullptr;  // fp16-resident WMMA intra (chunk-looped)
  bool gdn_fused = true;  // intra+strip fused, block-per-head persistent (no ws)
  bool gr_scat4 = getenv("QWENOX_GR_SCAT4") != nullptr;  // one-block-per-token GR scatter+norm
  bool gdn_ut5 = getenv("QWENOX_GDN_UT5") != nullptr;  // blocked triangular inverse
  bool ple_loop = getenv("QWENOX_PLE_LOOP") != nullptr;  // prefill PLE fallback
  bool prof = getenv("QWENOX_PROF") != nullptr;  // host-side phase timing
  double p_topk_wait = 0, p_bucket = 0, p_gemm = 0, p_pleh = 0,
         p_ple_wait = 0;
  // perf accumulators (ms): embed, ple, attn, moe, head
  double t_acc[5] = {0, 0, 0, 0, 0};
  double t_enq = 0, t_sync = 0, t_lch = 0, t_kv = 0;
  int t_n = 0;
  std::chrono::steady_clock::time_point tick() {
    if (!perf) return std::chrono::steady_clock::time_point{};
    CK(hipDeviceSynchronize());
    return std::chrono::steady_clock::now();
  }
  void tock(int slot, std::chrono::steady_clock::time_point t0) {
    if (!perf) return;
    CK(hipDeviceSynchronize());
    t_acc[slot] +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
            .count();
  }
  void h_rms(const char* tag, int l, const char* sub, const float* p, int n) {
    if (!dbg) return;
    std::vector<float> h(n);
    CK(hipMemcpy(h.data(), (void*)p, n * 4, hipMemcpyDeviceToHost));
    double s = 0;
    for (int i = 0; i < n; i++) s += (double)h[i] * h[i];
    fprintf(stderr, "%s L%02d %s rms=%.4f [0..3]=%.5f %.5f %.5f %.5f\n", tag, l, sub,
            sqrt(s / n), h[0], h[1], h[2], h[3]);
  }
  void enq_embed_src(const int* tok_src) {
    embed_rows(wview(ckpt.at("embed_tokens.weight")), tok_src, 1, d_emb, 0);
    launch_k_repeat4((g_cfg.d + 255) / 256, 256, 0, g_str, d_emb, d_R, g_cfg.d);
    h_rms("gpu", -1, "emb", d_emb, g_cfg.d);
  }
  void enq_embed() { enq_embed_src(d_token); }
  // ---- verify HC (P <= gemvmr_maxp) ------------------------------------------
  // QWENOX_VHC (default on; =0 off): gr_mix_b's 5-launch chain ->
  // 2 x k_vhc_wmma, bit-identical (see 28_kernels_hgn_v2.inc). Only taken where
  // the old chain is k_q6g64_wmma(down, ns 3) + wred + silu + k_q6g64_wmma(up)
  // + combine, i.e. the default dense-WMMA HC config.
  bool vhc_on_ = false;
  bool vhc_fused_on_ = false;
  bool vhc_q8_d2048_on_ = false;
  int vhc_dtype_ = 0;  // 24 (q6g64), 8 (q8g32), or 7 (q8g64)
  float* vhc_part_ = nullptr;
  int* vhc_cnt_ = nullptr;
  uint64_t* vhc_bar_ = nullptr;
  bool vhc_wq_ok(const char* prefix, int& dtype_out) {
    char b[160];
    const char* sfx[2] = {"input_mix_weight_down", "input_mix_weight_up"};
    const uint64_t rr[2] = {320, 10240}, cc[2] = {10240, 320};
    for (int k = 0; k < 2; k++) {
      snprintf(b, sizeof b, "%s.%s.weight", prefix, sfx[k]);
      const Tensor* t = ckpt.find(b);
      if (!t || (t->dtype != 24 && t->dtype != 8 && t->dtype != 7)) return false;
      if (dtype_out == 0) dtype_out = t->dtype;
      else if (t->dtype != dtype_out) return false;
      const WView w = wview(*t);
      if (w.rows != rr[k] || w.cols != cc[k]) return false;
    }
    return true;
  }
  void vhc_init() {
    if (g_cfg.branches != 4) return;
    if (env_zero("QWENOX_VHC")) return;
    if (g_cfg.d == 2048 && g_cfg.gr_rank == 256) {
      auto chk2048_dt = [&](const char* prefix, int want_dt) -> bool {
        char b[160];
        const char* sfx[2] = {"input_mix_weight_down", "input_mix_weight_up"};
        const uint64_t rr[2] = {256, 8192}, cc[2] = {8192, 256};
        for (int k = 0; k < 2; k++) {
          snprintf(b, sizeof b, "%s.%s.weight", prefix, sfx[k]);
          const Tensor* t = ckpt.find(b);
          if (!t || (int)t->dtype != want_dt) return false;
          const WView w = wview(*t);
          if (w.rows != rr[k] || w.cols != cc[k]) return false;
        }
        return true;
      };
      char p[128];
      // q8g64 (dtype 7) deadlock-free 2-kernel verify HC fusion (d=2048, gr=256, P<=8)
      {
        bool ok7 = chk2048_dt("hyper_connection_mixer", 7);
        for (int l = 0; ok7 && l < g_cfg.layers; l++) {
          snprintf(p, sizeof p, "layers.%d.attn_hyper_connection", l);
          ok7 = chk2048_dt(p, 7);
          snprintf(p, sizeof p, "layers.%d.mlp_hyper_connection", l);
          ok7 = ok7 && chk2048_dt(p, 7);
        }
        if (ok7 && !getenv("QWENOX_NO_GEMVMR")) {
          DALLOC(&vhc_part_, (size_t)4 * 48 * 256 * 4);
          DALLOC(&vhc_cnt_, 64 * 4);
          CK(hipMemset(vhc_cnt_, 0, 64 * 4));
          vhc_on_ = true;
          vhc_dtype_ = 7;
          fprintf(stderr, "verify HC fusion: on (q8g64 d=2048 gr=256, P<=%d, 2 launches)\n",
                  std::min(48, gemvmr_maxp()));
          return;
        }
      }
      if (env_zero("QWENOX_VHC_Q8_FUSED")) return;
      bool ok = true;
      for (int l = 0; ok && l < g_cfg.layers; l++) {
        snprintf(p, sizeof p, "layers.%d.attn_hyper_connection", l);
        ok = chk2048_dt(p, 8);
        snprintf(p, sizeof p, "layers.%d.mlp_hyper_connection", l);
        ok = ok && chk2048_dt(p, 8);
      }
      if (!ok) return;
      int cu_cnt = 0;
      CK(hipDeviceGetAttribute(&cu_cnt, hipDeviceAttributeMultiprocessorCount, 0));
      int min_act = 99;
      for (int pp = 1; pp <= 8; pp++) {
        min_act = std::min(min_act, vhc_q8_d2048_occupancy(pp, true));
        min_act = std::min(min_act, vhc_q8_d2048_occupancy(pp, false));
      }
      if (min_act * cu_cnt >= 40) {
        DALLOC(&vhc_bar_, 64);
        CK(hipMemset(vhc_bar_, 0, 64));
        vhc_q8_d2048_on_ = true;
        fprintf(stderr, "verify HC fusion: on (q8g32 d=2048 gr=256, 1 launch, P<=8, cu=%d, active=%d)\n",
                cu_cnt, min_act);
      }
      return;
    }
    if (g_cfg.d != 2560) return;
    char p[128];
    int dt = 0;
    bool ok = vhc_wq_ok("hyper_connection_mixer", dt);
    for (int l = 0; ok && l < g_cfg.layers; l++) {
      snprintf(p, sizeof p, "layers.%d.attn_hyper_connection", l);
      ok = vhc_wq_ok(p, dt);
      snprintf(p, sizeof p, "layers.%d.mlp_hyper_connection", l);
      ok = ok && vhc_wq_ok(p, dt);
    }
    if (!ok) {
      fprintf(stderr, "verify HC fusion: weights not q6g64/q8g32/q8g64 320x10240/10240x320 -> off\n");
      return;
    }
    if (dt == 7) {
      if (!getenv("QWENOX_NO_GEMVMR")) {
        DALLOC(&vhc_part_, (size_t)4 * 48 * 320 * 4);
        DALLOC(&vhc_cnt_, 64 * 4);
        CK(hipMemset(vhc_cnt_, 0, 64 * 4));
        vhc_on_ = true;
        vhc_dtype_ = 7;
        fprintf(stderr, "verify HC fusion: on (q8g64, P<=%d, 2 launches)\n",
                std::min(48, gemvmr_maxp()));
      }
      return;
    }
    if (dt == 8) {
      if (!getenv("QWENOX_NO_GEMVMR")) {
        DALLOC(&vhc_part_, (size_t)4 * 48 * 320 * 4);
        DALLOC(&vhc_cnt_, 64 * 4);
        CK(hipMemset(vhc_cnt_, 0, 64 * 4));
        vhc_on_ = true;
        vhc_dtype_ = 8;
        fprintf(stderr, "verify HC fusion: on (q8g32, P<=%d, 2 launches)\n",
                std::min(48, gemvmr_maxp()));
      }
      return;
    }
    if (dense_wmma_hc_on() && !getenv("QWENOX_Q6W_SK") &&
        !getenv("QWENOX_Q6W_BLOCKS") && !getenv("QWENOX_NO_GEMVMR")) {
      DALLOC(&vhc_part_, (size_t)4 * 48 * 320 * 4);
      DALLOC(&vhc_cnt_, 64 * 4);
      CK(hipMemset(vhc_cnt_, 0, 64 * 4));
      DALLOC(&vhc_bar_, 64);
      CK(hipMemset(vhc_bar_, 0, 64));
      vhc_on_ = true;
      vhc_dtype_ = 24;
      int cu_cnt = 0, ma_s4 = 0, ma_s0 = 0, ma_n4 = 0, ma_n0 = 0;
      CK(hipDeviceGetAttribute(&cu_cnt, hipDeviceAttributeMultiprocessorCount, 0));
      ma_s4 = vhc_fused_occupancy(4, true);
      ma_s0 = vhc_fused_occupancy(0, true);
      ma_n4 = vhc_fused_occupancy(4, false);
      ma_n0 = vhc_fused_occupancy(0, false);
      const int min_active = std::min(std::min(ma_s4, ma_s0), std::min(ma_n4, ma_n0));
      // Grid-fused verify HC (k_vhc_fused) uses a non-cooperative 80-block
      // spin-barrier (vhc_grid_barrier). On shared desktop APUs (e.g. Linux
      // gnome-shell / browser on the same iGPU), concurrent graphics/compute
      // queues can prevent all 80 blocks from being co-resident simultaneously,
      // causing a grid-barrier deadlock and amdgpu ring timeout / GPU reset.
      // Default to the deadlock-free 2-launch path; opt in via QWENOX_VHC_FUSED=1
      // on dedicated/headless GPUs.
      const bool vhc_fused_req = [] {
        const char* e = getenv("QWENOX_VHC_FUSED");
        return e && e[0] != '0' && e[0] != '\0';
      }();
      vhc_fused_on_ = vhc_fused_req && !hc_q4_on() && (min_active * cu_cnt >= 80);
      fprintf(stderr,
              "verify HC fusion: on (P<=%d, 2 launches; grid-fused=%s, cu=%d, active=%d/%d/%d/%d)\n",
              std::min(48, gemvmr_maxp()), vhc_fused_on_ ? "on(1 launch, P<=16)" : "off",
              cu_cnt, ma_s4, ma_s0, ma_n4, ma_n0);
    }
  }
  // gr_mix_b's non-norhat route at verify sizes. false -> caller runs the old chain.
  bool vhc_try(const std::string& prefix, int P) {
    if (!vhc_on_ || !prefill_fused || !gr_bf16 || P < 1 || P > 48 || P > gemvmr_maxp())
      return false;
    if ((((uintptr_t)d_Rhatbf16 | (uintptr_t)d_xb | (uintptr_t)d_xbf16) & 15) != 0) return false;
    char b_dn[160], b_up[160];
    snprintf(b_dn, sizeof b_dn, "%s.input_mix_weight_down.weight", prefix.c_str());
    const Tensor* td = ckpt.find(b_dn);
    snprintf(b_up, sizeof b_up, "%s.input_mix_weight_up.weight", prefix.c_str());
    const Tensor* tu = ckpt.find(b_up);
    if (!td || !tu || td->dtype != vhc_dtype_ || tu->dtype != vhc_dtype_) return false;
    const WView dn = wview(*td), up = wview(*tu);
    if (vhc_dtype_ == 7 && g_cfg.d == 2048 && dn.rows == 256 && dn.cols == 8192 &&
        up.rows == 8192 && up.cols == 256) {
      static const bool vhc_2k_on = !env_zero("QWENOX_VHC_2K");
      static const bool vhc_mp_on = !env_zero("QWENOX_VHC_MP");
      if (vhc_2k_on && P <= 48) {
        launch_k_vhc_q8g64_d2048_2k(false, P, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, 0.f, dn.data, up.data, d_Rhatbf16, vhc_part_, d_t320b,
                                    vhc_cnt_, d_xb, d_xbf16, g_str, vhc_mp_on);
        xf16_src = d_xb;
        xf16_xs = xf16_K = g_cfg.d;
        xf16_P = P;
        return true;
      }
      return false;
    }
    if (dn.rows != 320 || dn.cols != 10240 || up.rows != 10240 || up.cols != 320) return false;
    const int R = 320, C = 10240, dd = 2560;
    const uint16_t* xr = d_Rhatbf16;
    if (vhc_dtype_ == 7) {
      static const bool vhc_2k_on = !env_zero("QWENOX_VHC_2K");
      if (vhc_2k_on && P <= 48) {
        launch_k_vhc_q8g64_d2560_2k(false, P, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                    nullptr, 0.f, dn.data, up.data, d_Rhatbf16, vhc_part_, d_t320b,
                                    vhc_cnt_, d_xb, d_xbf16, g_str);
        xf16_src = d_xb;
        xf16_xs = xf16_K = g_cfg.d;
        xf16_P = P;
        return true;
      }
      return false;
    }
    if (vhc_dtype_ == 8) {
      static const bool vhc_2k_on = !env_zero("QWENOX_VHC_2K");
      if (vhc_2k_on && P <= 8) {
        launch_k_vhc_q8_d2560_2k(false, P, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, 0.f, dn.data, up.data, d_Rhatbf16, vhc_part_, d_t320b,
                                 vhc_cnt_, d_xb, d_xbf16, g_str);
        xf16_src = d_xb;
        xf16_xs = xf16_K = g_cfg.d;
        xf16_P = P;
        return true;
      }
      vhc_dn_q8_wmma_st(dn.data, xr, (uint64_t)C, vhc_part_, R, C, 107, P, d_t320b, vhc_cnt_,
                        g_str);
      vhc_up_q8_wmma_st(up.data, d_t320b, (uint64_t)320, (int)up.rows, 320, 10, P, xr, dd, d_xb,
                        d_xbf16, g_str);
      xf16_src = d_xb;
      xf16_xs = xf16_K = g_cfg.d;
      xf16_P = P;
      return true;
    }
    // q6g64_wmma's config for these shapes at defaults: down ns 3 x gps 54, up 4x2 no split
    const int gps = 54, ns = 3;
    if (hc_q4_on()) {
      const auto q4d = ensure_hc_q4(b_dn, dn);
      const auto q4u = ensure_hc_q4(b_up, up);
      if (q4d.data && q4u.data) {
        vhc_dn_wmma_st(true, q4d.data, xr, (uint64_t)C, vhc_part_, R, C, q4d.st4, gps,
                       P, d_t320b, vhc_cnt_, g_str);
        vhc_up_wmma_st(true, q4u.data, d_t320b, (uint64_t)320, (int)up.rows, 320,
                       q4u.st4, 5, P, xr, dd, d_xb, d_xbf16, g_str);
        xf16_src = d_xb;
        xf16_xs = xf16_K = g_cfg.d;
        xf16_P = P;
        return true;
      }
    }
    if (vhc_fused_on_ && P <= 16) {
      if (P <= 4) {
        launch_k_vhc_fused_v1(80, 1, 1, 256, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0.f, dn.data, (int)dn.scale_stride, up.data, (int)up.scale_stride, d_Rhatbf16, vhc_part_, d_t320b, vhc_cnt_, vhc_bar_, P, d_xb, d_xbf16, g_str);
      } else {
        launch_k_vhc_fused_v2(80, 1, 1, 256, 0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0.f, dn.data, (int)dn.scale_stride, up.data, (int)up.scale_stride, d_Rhatbf16, vhc_part_, d_t320b, vhc_cnt_, vhc_bar_, P, d_xb, d_xbf16, g_str);
      }
      xf16_src = d_xb;
      xf16_xs = xf16_K = g_cfg.d;
      xf16_P = P;
      return true;
    }
    static const bool vhc_2k_on = !env_zero("QWENOX_VHC_2K");
    if (vhc_2k_on && P <= 8) {
      launch_k_vhc_q6_d2560_2k(false, P, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                               nullptr, 0.f, dn.data, (int)dn.scale_stride, up.data,
                               (int)up.scale_stride, d_Rhatbf16, vhc_part_, d_t320b, vhc_cnt_,
                               d_xb, d_xbf16, g_str);
      xf16_src = d_xb;
      xf16_xs = xf16_K = g_cfg.d;
      xf16_P = P;
      return true;
    }
    vhc_dn_wmma_st(false, dn.data, xr, (uint64_t)C, vhc_part_, R, C,
                   (int)dn.scale_stride, gps, P, d_t320b, vhc_cnt_, g_str);
    vhc_up_wmma_st(false, up.data, d_t320b, (uint64_t)320, (int)up.rows, 320,
                   (int)up.scale_stride, 5, P, xr, dd, d_xb, d_xbf16, g_str);
    xf16_src = d_xb;
    xf16_xs = xf16_K = g_cfg.d;
    xf16_P = P;
    return true;
  }
  // ---- HC chain fusion, P=1 decode (QWENOX_HC_FUSE, default on; =0 off) ---
  // enq_layer/enq_final only. The norm of the NEXT HC read is folded into the
  // preceding write (k_hcf_wn<true>) unless something touches R in between
  // (PLE after layer 0, cvec -> fusion off). Rhat ping-pongs between d_Rhat
  // (A) and d_RhatB (B); every step ends on A (the mixer read) as before.
  bool hcf_on_ = false;
  bool hcf_q8_on_ = false;
  bool hcf_q8_has_q8_ = false;
  bool hcf_q8_has_bf16_ = false;
  bool hcf_q8g64_on_ = false;
  float* d_RhatB = nullptr;
  float* hcf_part_ = nullptr;
  int* hcf_cnt_ = nullptr;
  uint64_t* hcf_bar_ = nullptr;
  float* hcf_rh_ = nullptr;
  bool hcf_ready_ = false;
  bool hcf_check_dt(const char* prefix, uint32_t want_dt) {
    char b[160];
    const char* sfx[3] = {"block_inject_weight", "input_mix_weight_down", "input_mix_weight_up"};
    const uint64_t rb = (uint64_t)g_cfg.rb(), gr = (uint64_t)g_cfg.gr_rank;
    const uint64_t rr[3] = {4, gr, rb}, cc[3] = {rb, rb, gr};
    for (int k = 0; k < 3; k++) {
      snprintf(b, sizeof b, "%s.%s.weight", prefix, sfx[k]);
      const Tensor* t = ckpt.find(b);
      if (!t || t->dtype != want_dt) return false;
      const WView w = wview(*t);
      if (w.rows != rr[k] || w.cols != cc[k]) return false;
      if (want_dt == 7 && (((uintptr_t)w.data) & 15) != 0) return false;
    }
    return true;
  }
  bool hcf_check(const char* prefix) { return hcf_check_dt(prefix, 24); }
  bool hcf_check_q8(const char* prefix, bool need_inj, bool& has_q8, bool& has_bf16) {
    char b[160];
    const uint64_t rb = (uint64_t)g_cfg.rb(), gr = (uint64_t)g_cfg.gr_rank;
    if (need_inj) {
      snprintf(b, sizeof b, "%s.block_inject_weight.weight", prefix);
      const Tensor* ti = ckpt.find(b);
      if (!ti || ti->dtype != 0) return false;
      const WView wi = wview(*ti);
      if (wi.rows != 4 || wi.cols != rb) return false;
    }
    snprintf(b, sizeof b, "%s.input_mix_weight_down.weight", prefix);
    const Tensor* td = ckpt.find(b);
    if (!td || (td->dtype != 8 && td->dtype != 0)) return false;
    const WView wd = wview(*td);
    if (wd.rows != gr || wd.cols != rb) return false;
    if (td->dtype == 8 && ((rb % 32) != 0 || (gr % 32) != 0)) return false;
    if (td->dtype == 0 && ((rb % 8) != 0 || rb < 1024)) return false;
    snprintf(b, sizeof b, "%s.input_mix_weight_up.weight", prefix);
    const Tensor* tu = ckpt.find(b);
    if (!tu || (tu->dtype != 8 && tu->dtype != 0)) return false;
    const WView wu = wview(*tu);
    if (wu.rows != rb || wu.cols != gr || gr >= 1024) return false;
    if (tu->dtype == 8 && (gr % 32) != 0) return false;
    if (tu->dtype == 0 && (gr % 8) != 0) return false;
    has_q8 |= (td->dtype == 8 || tu->dtype == 8);
    has_bf16 |= (td->dtype == 0 || tu->dtype == 0);
    return true;
  }
  void hcf_init() {
    if (env_zero("QWENOX_HC_FUSE")) return;
    if (g_cfg.branches != 4) return;
    char p[128];
    if (g_cfg.d <= 4096 && g_dense_rowfast && (g_cfg.rb() % 8) == 0 && g_cfg.rb() >= 2048 &&
        !env_zero("QWENOX_GR_COMBINE_SIG")) {
      bool has_q8 = false, has_bf16 = false;
      bool q8_ok = hcf_check_q8("hyper_connection_mixer", false, has_q8, has_bf16);
      for (int l = 0; q8_ok && l < g_cfg.layers; l++) {
        snprintf(p, sizeof p, "layers.%d.attn_hyper_connection", l);
        q8_ok = q8_ok && hcf_check_q8(p, true, has_q8, has_bf16);
        snprintf(p, sizeof p, "layers.%d.mlp_hyper_connection", l);
        q8_ok = q8_ok && hcf_check_q8(p, true, has_q8, has_bf16);
      }
      if (q8_ok) {
        DALLOC(&d_RhatB, (size_t)g_cfg.rb() * 4);
        DALLOC(&hcf_part_, 16 * 320 * 4);
        DALLOC(&hcf_cnt_, 64 * 4);
        CK(hipMemset(hcf_cnt_, 0, 64 * 4));
        DALLOC(&hcf_bar_, 16);
        CK(hipMemset(hcf_bar_, 0, 16));
        hcf_rh_ = d_Rhat;
        hcf_q8_on_ = true;
        hcf_q8_has_q8_ = has_q8;
        hcf_q8_has_bf16_ = has_bf16;
        const char* tag = (has_q8 && has_bf16) ? "q8g32+bf16 mixed"
                          : has_bf16           ? "bf16"
                                               : "q8g32+bf16";
        fprintf(stderr, "HC fusion: on (P=1 decode %s, 2 launches per HC)\n", tag);
        return;
      }
    }
    if (g_cfg.d != 2560 && g_cfg.d != 2048) return;
    if (dense_wmma_hc_on() && dense_wmma_p1_on()) return;  // P=1 HC on WMMA: not this math
    {
      const uint64_t rb = (uint64_t)g_cfg.rb(), gr = (uint64_t)g_cfg.gr_rank;
      bool q8g64_ok = ((g_cfg.d == 2560 && gr == 320 && rb == 10240) ||
                       (g_cfg.d == 2048 && gr == 256 && rb == 8192));
      for (int l = 0; q8g64_ok && l < g_cfg.layers; l++) {
        snprintf(p, sizeof p, "layers.%d.attn_hyper_connection", l);
        q8g64_ok = hcf_check_dt(p, 7);
        snprintf(p, sizeof p, "layers.%d.mlp_hyper_connection", l);
        q8g64_ok = q8g64_ok && hcf_check_dt(p, 7);
      }
      if (q8g64_ok) {
        const Tensor* td = ckpt.find("hyper_connection_mixer.input_mix_weight_down.weight");
        const Tensor* tu = ckpt.find("hyper_connection_mixer.input_mix_weight_up.weight");
        if (td && tu && td->dtype == 7 && tu->dtype == 7) {
          const WView wd = wview(*td), wu = wview(*tu);
          if (wd.rows == gr && wd.cols == rb && wu.rows == rb && wu.cols == gr &&
              (((uintptr_t)wd.data | (uintptr_t)wu.data) & 15) == 0) {
            DALLOC(&d_RhatB, (size_t)rb * 4);
            DALLOC(&hcf_part_, 16 * 320 * 4);
            DALLOC(&hcf_cnt_, 64 * 4);
            CK(hipMemset(hcf_cnt_, 0, 64 * 4));
            hcf_rh_ = d_Rhat;
            hcf_q8g64_on_ = true;
            fprintf(stderr, "HC fusion: on (P=1 decode q8g64 d=%d, 3 launches per HC)\n", g_cfg.d);
            return;
          }
        }
      }
    }
    if (g_cfg.d != 2560) return;
    if (const char* e = getenv("QWENOX_Q6G_SPLITK")) if (e[0] == '0' && e[1] == 0) return;
    for (int l = 0; l < g_cfg.layers; l++) {
      snprintf(p, sizeof p, "layers.%d.attn_hyper_connection", l);
      if (!hcf_check(p)) return;
      snprintf(p, sizeof p, "layers.%d.mlp_hyper_connection", l);
      if (!hcf_check(p)) return;
    }
    if (!hcf_check("hyper_connection_mixer")) {
      // the mixer has no inject: only down/up are used
      char b[160];
      snprintf(b, sizeof b, "hyper_connection_mixer.input_mix_weight_down.weight");
      const Tensor* t = ckpt.find(b);
      if (!t || t->dtype != 24) return;
    }
    DALLOC(&d_RhatB, 10240 * 4);
    DALLOC(&hcf_part_, 16 * 320 * 4);
    DALLOC(&hcf_cnt_, 64 * 4);
    CK(hipMemset(hcf_cnt_, 0, 64 * 4));
    hcf_rh_ = d_Rhat;
    hcf_on_ = true;
    fprintf(stderr, "HC fusion: on (P=1 decode, 3 launches per HC)\n");
  }
  bool hcf_active() const { return (hcf_on_ || hcf_q8_on_ || hcf_q8g64_on_) && !cvec_.on() && !dbg; }
  // standalone grouped norm of R into A (same launch as gr_read's first kernel)
  void hcf_norm(const char* prefix) {
    float* hw = ensure_hcnorm(prefix);
    launch_k_rmsnorm_zc_grouped_v1(4, 1, 1, 1024, 0, d_R, hw, d_Rhat, g_cfg.d, g_cfg.norm_eps, 4, nullptr, g_str);
    hcf_rh_ = d_Rhat;
    hcf_ready_ = true;
  }
  // down + silu, up + combine on the current Rhat
  void hcf_rest(const char* prefix, float* x_out) {
    char b_dn[160], b_up[160];
    snprintf(b_dn, sizeof b_dn, "%s.input_mix_weight_down.weight", prefix);
    const WView dn = wview(ckpt.at(b_dn));
    snprintf(b_up, sizeof b_up, "%s.input_mix_weight_up.weight", prefix);
    const WView up = wview(ckpt.at(b_up));
    if (hcf_q8g64_on_) {
      if (g_cfg.d == 2048) {
        launch_k_hcf_down_c8k_q8g64(dn.data, hcf_rh_, hcf_part_, d_t320, hcf_cnt_, g_str);
        launch_k_hcf_upc_128_q8g64(up.data, d_t320, hcf_rh_, x_out, g_str);
      } else {
        launch_k_hcf_down_c10k_q8g64(dn.data, hcf_rh_, hcf_part_, d_t320, hcf_cnt_, g_str);
        launch_k_hcf_upc_160_q8g64(up.data, d_t320, hcf_rh_, x_out, g_str);
      }
      hcf_ready_ = false;
      return;
    }
    if (hcf_q8_on_) {
      if (hc_q4_on() && dn.dtype == 8 && up.dtype == 8 && up.rows == 8192 && up.cols == 256 &&
          (dn.cols & 63) == 0 && hcf_part_ && hcf_cnt_) {
        const auto q4d = ensure_hc_q4(b_dn, dn);
        const auto q4u = ensure_hc_q4(b_up, up);
        if (q4d.data && q4u.data) {
          const int gps = 32, ns = (int)((dn.cols / 64 + gps - 1) / gps);
          launch_k_hcf_down_q4((unsigned)((dn.rows + 7) / 8), (unsigned)ns, 1, 256, 0, q4d.data,
                               hcf_rh_, hcf_part_, d_t320, (int)dn.rows, (int)dn.cols, q4d.st4,
                               gps, hcf_cnt_, g_str);
          launch_k_hcf_upc_q4_d2048(256, 1, 1, 256, 0, q4u.data, d_t320, hcf_rh_, x_out, q4u.st4,
                                    g_str);
          hcf_ready_ = false;
          return;
        }
      }
      static const bool hcf_q8_fuse = !env_zero("QWENOX_HCF_Q8_FUSE");
      if (hcf_q8_fuse && dn.dtype == 8 && up.dtype == 8 && dn.rows == 256 && dn.cols == 8192 &&
          up.rows == 8192 && up.cols == 256 && hcf_bar_) {
        launch_k_hcf_q8_d2048_fused(dn.data, up.data, hcf_rh_, d_t320, hcf_bar_, x_out, g_str);
        hcf_ready_ = false;
        return;
      }
      gemv_silu(dn, hcf_rh_, d_t320);
      if (up.dtype == 0) {
        bf16_hc_up_combine_f32_st((const uint16_t*)up.data, d_t320, hcf_rh_, x_out,
                                  (uint64_t)g_cfg.d, up.cols, g_str);
      } else {
        q8g32_hc_up_combine_f32_st((const int8_t*)up.data,
                                   (const __half*)(up.data + up.rows * up.cols), d_t320, hcf_rh_,
                                   x_out, (uint64_t)g_cfg.d, up.cols, g_str);
      }
      hcf_ready_ = false;
      return;
    }
    static const bool hcf_fast = !env_zero("QWENOX_HCF_FAST");
    static const bool hcf_down_nsk =
        getenv("QWENOX_HCF_DOWN_NSK") != nullptr && !env_zero("QWENOX_HCF_DOWN_NSK");
    static const bool hcf_down_c10k =
        getenv("QWENOX_HCF_DOWN_C10K") != nullptr && !env_zero("QWENOX_HCF_DOWN_C10K");
    const int gps = 32, ns = (int)((dn.cols / 64 + gps - 1) / gps);
    if (hcf_fast && hc_q4_on() && dn.dtype == 24) {
      const auto q4d = ensure_hc_q4(b_dn, dn);
      launch_k_hcf_down_q4((unsigned)((dn.rows + 7) / 8), (unsigned)ns, 1, 256, 0, q4d.data, hcf_rh_, hcf_part_, d_t320, (int)dn.rows, (int)dn.cols, q4d.st4, gps, hcf_cnt_, g_str);
    } else if (hcf_fast && hcf_down_nsk && dn.rows == 320 && dn.cols == 10240 && ns == 5) {
      launch_k_hcf_down_c10k_nsk(80, 1, 1, 128, 0, dn.data, hcf_rh_, d_t320, (int)dn.scale_stride, g_str);
    } else if (hcf_fast && hcf_down_c10k && dn.rows == 320 && dn.cols == 10240 && ns == 5) {
      launch_k_hcf_down_c10k(40, 5, 1, 256, 0, dn.data, hcf_rh_, hcf_part_, d_t320, (int)dn.scale_stride, hcf_cnt_, g_str);
    } else {
      launch_k_hcf_down((unsigned)((dn.rows + 7) / 8), (unsigned)ns, 1, 256, 0, dn.data, hcf_rh_, hcf_part_, d_t320, (int)dn.rows, (int)dn.cols, (int)dn.scale_stride, gps, hcf_cnt_, g_str);
    }
    static const bool hcf_upc_coal =
        getenv("QWENOX_HCF_UPC_COAL") != nullptr && !env_zero("QWENOX_HCF_UPC_COAL");
    if (hcf_fast && hc_q4_on() && up.dtype == 24 && up.rows == 10240 && up.cols == 320) {
      const auto q4u = ensure_hc_q4(b_up, up);
      launch_k_hcf_upc_q4(320, 1, 1, 256, 0, q4u.data, d_t320, hcf_rh_, x_out, q4u.st4, g_str);
    } else if (hcf_fast && hcf_upc_coal && up.rows == 10240 && up.cols == 320) {
      launch_k_hcf_upc_coal(320, 1, 1, 256, 0, up.data, d_t320, hcf_rh_, x_out, (int)up.scale_stride, g_str);
    } else if (hcf_fast && up.rows == 10240 && up.cols == 320) {
      launch_k_hcf_upc_160(320, 1, 1, 160, 0, up.data, d_t320, hcf_rh_, x_out, (int)up.scale_stride, g_str);
    } else {
      launch_k_hcf_upc(2560 / 8, 1, 1, 256, 0, up.data, d_t320, hcf_rh_, x_out, 2560, (int)up.cols, (int)up.scale_stride, g_str);
    }
    hcf_ready_ = false;
  }
  // inject + write (+ norm with next_prefix's hc_norm into the other buffer)
  void hcf_wn(const char* prefix, const float* y, const char* next_prefix) {
    char b[160];
    snprintf(b, sizeof b, "%s.block_inject_weight.weight", prefix);
    const WView inj = wview(ckpt.at(b));
    float* out = hcf_rh_ == d_Rhat ? d_RhatB : d_Rhat;
    if (hcf_q8g64_on_) {
      float* hw = next_prefix ? ensure_hcnorm(next_prefix) : nullptr;
      if (g_cfg.d == 2048) {
        launch_k_hcf_wn_q8g64_d2048(next_prefix != nullptr, inj.data, hcf_rh_, d_R, y, hw,
                                    next_prefix ? out : nullptr, d_w4, g_cfg.norm_eps, g_str);
      } else {
        launch_k_hcf_wn_q8g64(next_prefix != nullptr, inj.data, hcf_rh_, d_R, y, hw,
                              next_prefix ? out : nullptr, d_w4, g_cfg.norm_eps, g_str);
      }
      if (next_prefix) {
        hcf_rh_ = out;
        hcf_ready_ = true;
      } else {
        hcf_ready_ = false;
      }
      return;
    }
    if (hcf_q8_on_) {
      float* hw = next_prefix ? ensure_hcnorm(next_prefix) : nullptr;
      launch_k_hcf_wn_bf16(next_prefix != nullptr, (const uint16_t*)inj.data, (int)inj.cols,
                           hcf_rh_, d_R, y, hw, next_prefix ? out : nullptr, d_w4, g_cfg.d,
                           g_cfg.norm_eps, g_str);
      if (next_prefix) {
        hcf_rh_ = out;
        hcf_ready_ = true;
      } else {
        hcf_ready_ = false;
      }
      return;
    }
    const int gps = 32, ns = (int)((inj.cols / 64 + gps - 1) / gps);
    if (next_prefix) {
      float* hw = ensure_hcnorm(next_prefix);
      launch_k_hcf_wn_v1(4, 1, 1, 1024, 0, inj.data, (int)inj.cols, (int)inj.scale_stride, gps, ns, hcf_rh_, d_R, y, hw, out, d_w4, 2560, g_cfg.norm_eps, g_str);
      hcf_rh_ = out;
      hcf_ready_ = true;
    } else {
      launch_k_hcf_wn_v2(4, 1, 1, 1024, 0, inj.data, (int)inj.cols, (int)inj.scale_stride, gps, ns, hcf_rh_, d_R, y, nullptr, nullptr, d_w4, 2560, g_cfg.norm_eps, g_str);
      hcf_ready_ = false;
    }
  }
  void hcf_wn_moe(const char* prefix, const float* moe_acc, const float* dn_svh,
                  const float* se_ey, const float* se_sg, const char* next_prefix) {
    char b[160];
    snprintf(b, sizeof b, "%s.block_inject_weight.weight", prefix);
    const WView inj = wview(ckpt.at(b));
    float* out = hcf_rh_ == d_Rhat ? d_RhatB : d_Rhat;
    if (hcf_q8g64_on_) {
      float* hw = next_prefix ? ensure_hcnorm(next_prefix) : nullptr;
      if (g_cfg.d == 2048) {
        launch_k_hcf_wn_q8g64_d2048(next_prefix != nullptr, inj.data, hcf_rh_, d_R, moe_acc, hw,
                                    next_prefix ? out : nullptr, d_w4, g_cfg.norm_eps, g_str, se_ey,
                                    se_sg);
      } else {
        launch_k_hcf_wn_q8g64(next_prefix != nullptr, inj.data, hcf_rh_, d_R, moe_acc, hw,
                              next_prefix ? out : nullptr, d_w4, g_cfg.norm_eps, g_str, se_ey,
                              se_sg);
      }
      if (next_prefix) {
        hcf_rh_ = out;
        hcf_ready_ = true;
      } else {
        hcf_ready_ = false;
      }
      return;
    }
    if (hcf_q8_on_) {
      float* hw = next_prefix ? ensure_hcnorm(next_prefix) : nullptr;
      launch_k_hcf_wn_bf16(next_prefix != nullptr, (const uint16_t*)inj.data, (int)inj.cols,
                           hcf_rh_, d_R, moe_acc, hw, next_prefix ? out : nullptr, d_w4, g_cfg.d,
                           g_cfg.norm_eps, g_str, se_ey, se_sg);
      if (next_prefix) {
        hcf_rh_ = out;
        hcf_ready_ = true;
      } else {
        hcf_ready_ = false;
      }
      return;
    }
    const int gps = 32, ns = (int)((inj.cols / 64 + gps - 1) / gps);
    if (next_prefix) {
      float* hw = ensure_hcnorm(next_prefix);
      launch_k_hcf_wn_moe_v1(4, 1, 1, 1024, 0, inj.data, (int)inj.cols, (int)inj.scale_stride, gps, ns, hcf_rh_, d_R, moe_acc, dn_svh, se_ey, se_sg, hw, out, d_w4, 2560, g_cfg.norm_eps, g_str);
      hcf_rh_ = out;
      hcf_ready_ = true;
    } else {
      launch_k_hcf_wn_moe_v2(4, 1, 1, 1024, 0, inj.data, (int)inj.cols, (int)inj.scale_stride, gps, ns, hcf_rh_, d_R, moe_acc, dn_svh, se_ey, se_sg, nullptr, nullptr, d_w4, 2560, g_cfg.norm_eps, g_str);
      hcf_ready_ = false;
    }
  }
  void enq_layer_hcf(int l) {
    char pa[96], pm[96], pn[96];
    snprintf(pa, sizeof pa, "layers.%d.attn_hyper_connection", l);
    snprintf(pm, sizeof pm, "layers.%d.mlp_hyper_connection", l);
    if (l + 1 < g_cfg.layers) snprintf(pn, sizeof pn, "layers.%d.attn_hyper_connection", l + 1);
    else snprintf(pn, sizeof pn, "hyper_connection_mixer");
    auto t2 = tick();
    if (!hcf_ready_) hcf_norm(pa);
    hcf_rest(pa, d_x);
    if (is_qsa(l))
      qsa(l, l / 4, d_x, d_y);
    else
      gdn(l, l - (l + 1) / 4, d_x, d_y);
    hcf_wn(pa, d_y, pm);
    tock(2, t2);
    auto t3 = tick();
    hcf_rest(pm, d_x);
    static const bool hcf_moe_post = !env_zero("QWENOX_HCF_MOE_POST");
    const float* moe_svh = nullptr;
    moe(l, d_x, d_y, hcf_moe_post ? &moe_svh : nullptr);
    // PLE (ple_gpu, between layer 0 and 1) adds into R: no norm fold there
    const char* next_p = (l == 0 && ple_on) ? nullptr : pn;
    if (moe_svh)
      hcf_wn_moe(pm, d_moeacc, moe_svh, d_se_ey, d_se_sg, next_p);
    else
      hcf_wn(pm, d_y, next_p);
    pf_join();
    tock(3, t3);
  }

  void enq_layer(int l) {
    if (hcf_active()) {
      enq_layer_hcf(l);
      return;
    }
    char prefix[128];
    snprintf(prefix, sizeof prefix, "layers.%d.attn_hyper_connection", l);
    auto t2 = tick();
    gr_read(prefix, d_x);
    if (is_qsa(l))
      qsa(l, l / 4, d_x, d_y);
    else
      gdn(l, l - (l + 1) / 4, d_x, d_y);
    h_rms("gpu", l, "attn-x", d_x, g_cfg.d);
    h_rms("gpu", l, "attn-y", d_y, g_cfg.d);
    gr_write(prefix, d_y);
    tock(2, t2);
    snprintf(prefix, sizeof prefix, "layers.%d.mlp_hyper_connection", l);
    auto t3 = tick();
    gr_read(prefix, d_x);
    moe(l, d_x, d_y);
    h_rms("gpu", l, "mlp-x", d_x, g_cfg.d);
    h_rms("gpu", l, "mlp-y", d_y, g_cfg.d);
    gr_write(prefix, d_y);
    // 控制向量 hook：decode 残差 d_R（f32，单行；进 decode graph 捕获）。
    cvec_.apply(l, d_R, 1, false, g_str);
    pf_join();
    tock(3, t3);
  }
  void enq_final(bool with_argmax = true) {
    if (hcf_active()) {
      if (!hcf_ready_) hcf_norm("hyper_connection_mixer");
      hcf_rest("hyper_connection_mixer", d_x);
      hcf_rh_ = d_Rhat;
    } else {
      gr_read("hyper_connection_mixer", d_x /*h*/);
    }
    gemv(wview(ckpt.at("lm_head.weight")), d_x, d_logits);
    if (viz::on()) {
      const VizTap t = vz_tap(g_cfg.layers, false, true);
      if (t.ring) launch_k_viz_top5(1, 256, 0, g_str, d_logits, g_cfg.vocab, t);
    }
    if (with_argmax) argmax_rows(d_logits, g_cfg.vocab, 1, d_amx_cand, d_argmax, g_str);
  }

  // =================== prefill batch (Phase 3a) ==============================
  // Batched GEMM: Y[P,N] = X[P,K] . W[N,K]^T. W dequanted to bf16 workspace,
  // X converted to bf16; rocBLAS col-major mapping: C_cm[N,P] with
  // A = W (transa=T, lda=K), B = X (transb=N, ldb=K), C = Y (ldc=N).
  // W -> bf16 for the LT / WMMA paths: dense bf16 is used in place, the
  // quantized dtypes dequant into the shared d_wbf16 scratch (<= 64 MiB).
  static bool dense_shadow_candidate(const std::string& name, const Tensor& t, bool device) {
    if (t.ndims != 2 || name.rfind("layers.", 0) != 0 || t.dims[0] < 2 ||
        !t.dims[1] || t.dims[0] > (32ull << 20) / t.dims[1]) return false;
    // HC mix-down can scale its scratch in place. Never cache that matrix.
    if (name.find(".input_mix_weight_down.") != std::string::npos) return false;
    if (!device) return is_ht_dtype(t.dtype) || t.dtype == 24;
    return (dpf_dtype(t.dtype) || is_ht_dtype(t.dtype)) &&
           (name.find(".linear_attn.") != std::string::npos ||
            name.find(".self_attn.") != std::string::npos ||
            name.find(".mlp.shared_expert.") != std::string::npos);
  }

  // QWENOX_DENSE_SHADOW=1: pinned HT/Q6 weights. "device": cache read-only
  // attention and shared-expert projections in a single HIP allocation.
  void dense_shadow_init() {
    const char* mode = getenv("QWENOX_DENSE_SHADOW");
    if (!mode || !*mode || !strcmp(mode, "0")) return;
    const bool device = !strcmp(mode, "device");
    if (!device && !g_hgn_v2) {
      fprintf(stderr, "dense shadow: only hgn v2; off\n");
      return;
    }
    std::vector<std::pair<std::string, WView>> items;
    size_t total = 0;
    for (const auto& kv : ckpt.tensors()) {
      const Tensor& t = kv.second;
      if (dense_shadow_candidate(kv.first, t, device)) items.emplace_back(kv.first, wview(t));
    }
    if (items.empty()) return;
    // Keep gate/up and in_proj_a/b adjacent for the merged GEMMs.
    std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
      return a.first < b.first;
    });
    std::unordered_map<const uint8_t*, size_t> offsets;
    for (const auto& e : items) {
      const WView& w = e.second;
      if (!offsets.emplace(w.data, total).second) {
        fprintf(stderr, "dense shadow: aliased weight %s; off\n", e.first.c_str());
        return;
      }
      total += (w.rows * w.cols * 2 + 255) & ~(size_t)255;
    }
    void *host = nullptr, *dev = nullptr;
    const hipError_t err = device ? hipMalloc(&dev, total)
                                  : hipHostMalloc(&host, total, hipHostMallocDefault);
    if (err != hipSuccess) {
      fprintf(stderr, "dense shadow: %s %.2f GiB failed (%s); off\n",
              device ? "hipMalloc" : "hipHostMalloc", total / 1073741824.0, hipGetErrorString(err));
      (void)hipGetLastError();
      return;
    }
    if (host) CK(hipHostGetDevicePointer(&dev, host, 0));
    for (const auto& e : items) {
      const WView& w = e.second;
      dpf_deq(w, (uint16_t*)((char*)dev + offsets.at(w.data)), g_str);
    }
    CK(hipStreamSynchronize(g_str));
    dense_shadow_off_.swap(offsets);
    dense_shadow_host_ = (uint8_t*)host;
    dense_shadow_dev_ = (uint8_t*)dev;
    dense_shadow_bytes_ = total;
    fprintf(stderr, "dense shadow: %zu weights, %.2f GiB %s\n",
            dense_shadow_off_.size(), total / 1073741824.0, device ? "device" : "pinned host");
  }

  const uint16_t* gemm_wbf16(const WView& w) {
    uint64_t N = w.rows, K = w.cols;
    const uint16_t* wp = nullptr;
    if (wpre_override_) {  // se_gate_up_merged: caller staged the bf16 weight
      const uint16_t* p = wpre_override_;
      wpre_override_ = nullptr;
      return p;
    }
    if (w.dtype != 0)
      if (const uint16_t* pre = dpf_lookup(w)) return pre;  // dequantized ahead (dpf)
    if (w.dtype == 0) {
      wp = (const uint16_t*)w.data;
    } else if (w.dtype == 5) {
      if (N * K * 2 > ((size_t)64 << 20))
        throw std::runtime_error("gemm: weight too big for d_wbf16");
      uint64_t tot = N * K / 32;
      KP_SUB("ht_deq");
      launch_k_dequant_q4cp_bf16((unsigned)((tot + 255) / 256), 1, 1, 256, 0, w.data + 64, w.data + 64 + N * K / 2, (const float*)w.data, d_wbf16, N, K, w.scale_stride, g_str);
      KP_SUB_END();
      wp = d_wbf16;
    } else if (w.dtype == 7) {
      if (N * K * 2 > ((size_t)64 << 20))
        throw std::runtime_error("gemm: weight too big for d_wbf16");
      uint64_t tot = N * K / 64;
      KP_SUB("ht_deq");
      launch_k_dequant_q8g64_bf16((unsigned)((tot + 255) / 256), 1, 1, 256, 0, w.data, d_wbf16, N, K, g_str);
      KP_SUB_END();
      wp = d_wbf16;
    } else if (w.dtype == 8) {
      if (N * K * 2 > ((size_t)64 << 20))
        throw std::runtime_error("gemm: weight too big for d_wbf16");
      uint64_t tot = N * K / 32;
      KP_SUB("ht_deq");
      launch_k_dequant_q8g32_bf16((unsigned)((tot + 255) / 256), 1, 1, 256, 0, (const int8_t*)w.data, (const __half*)(w.data + N * K), d_wbf16, N, K, g_str);
      KP_SUB_END();
      wp = d_wbf16;
    } else if (w.dtype == 25) {
      if (N * K * 2 > ((size_t)64 << 20))
        throw std::runtime_error("gemm: weight too big for d_wbf16");
      uint64_t tot = N * K / 32;
      KP_SUB("ht_deq");
      launch_k_dequant_q8g32_g4_bf16((unsigned)((tot + 255) / 256), 1, 1, 256, 0, w.data, d_wbf16, N, K, g_str);
      KP_SUB_END();
      wp = d_wbf16;
    } else if (is_ht_dtype(w.dtype) || w.dtype == 24) {  // hgn v2 ht / q6g64 / ht4r / ht4
      if (N * K * 2 > ((size_t)64 << 20))
        throw std::runtime_error("gemm: weight too big for d_wbf16");
      KP_SUB("ht_deq");
      v2_deq_bf16(w, d_wbf16, g_str);
      KP_SUB_END();
      wp = d_wbf16;
    } else if (ggd_dtype(w.dtype)) {  // GGUF native dense
      if (N * K * 2 > ((size_t)64 << 20))
        throw std::runtime_error("gemm: weight too big for d_wbf16");
      KP_SUB("ht_deq");
      ggd_deq_bf16(w, d_wbf16, g_str);
      KP_SUB_END();
      wp = d_wbf16;
    } else {
      throw std::runtime_error("gemm: unsupported dtype");
    }
    return wp;
  }


  static int lt_bf16_mask() {
    static const int m = [] {
      const char* s = getenv("QWENOX_LT_BF16OUT");
      if (!s || !*s) return 15;  // bit 0: gdn qkv/z, bit 1: oproj, bit 2: qsa q, bit 3: moe shared/reduce
      return atoi(s);
    }();
    return m;
  }
  static bool lt_bf16_on(int bit = 0) {
    return (lt_bf16_mask() & (1 << bit)) != 0;
  }
  // Break the 12 KiB row stride of the 6144-wide output projection input.
  // The extra cache line is padding only. GEMM still reduces exactly K values.
  static constexpr int kOprojPad = 64;
  bool pad_oproj(int P) const {
    static const bool enabled = !env_zero("QWENOX_OPROJ_PAD") && !getenv("QWENOX_GEMM_RB");
    return enabled && P >= 8192 && g_cfg.d == 2560 && gr_bf16 && lt_bf16_on(1) &&
           inj_fuse_on() && hess_out_path_.empty();
  }

  void gemm_lt_bf16_run(const uint16_t* wp, const uint16_t* xp, uint16_t* y_bf16,
                        uint64_t N, uint64_t K, int P, uint64_t ldC = 0, bool padded = false) {
    static const bool split_n8k = !env_zero("QWENOX_LT_SPLITN");
    if (split_n8k && ldC == 0 && N == 8192 && K == 2048 && P >= 1024) {
      // On gfx1151, N=4096 K=2048 with ldC=8192 hits ~42 TFLOPS (hres[52]/[53])
      // vs ~35.6 TFLOPS for monolithic N=8192 K=2048 (~15-18% faster, bit-exact).
      gemm_lt_bf16_run(wp, xp, y_bf16, 4096, K, P, 8192);
      gemm_lt_bf16_run(wp + (size_t)4096 * K, xp, y_bf16 + 4096, 4096, K, P, 8192);
      return;
    }
    const uint64_t ldc = ldC ? ldC : N;
    const uint64_t ldb = padded ? K + kOprojPad : K;
    static const bool lt_bucket = [] {
      const char* s = getenv("QWENOX_LT_BUCKET");
      return !s || strcmp(s, "0") != 0;
    }();
    const int Pb = !lt_bucket ? P
                   : P < 1024  ? ((P + 63) / 64) * 64
                               : ((P + 255) / 256) * 256;
    // Padded and contiguous inputs require distinct descriptors and heuristics.
    const uint64_t ldc_mix = padded ? (1ULL << 63) : (ldc == N) ? 0ULL
        : ((ldc << 48) ^ (ldc << 13) ^ 0x9e3779b97f4a7c15ULL);
    uint64_t key = ((N << 40) ^ (K << 20) ^ (uint64_t)P) ^ ldc_mix;
    float one = 1.f, zero = 0.f;
    auto it = lt_algos_bf16.find(key);
    if (it == lt_algos_bf16.end()) {
      LtEntry e;
      hipblasLtMatmulDescCreate(&e.opd, HIPBLAS_COMPUTE_32F, HIP_R_32F);
      hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
      hipblasLtMatmulDescSetAttribute(e.opd, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
      hipblasLtMatmulDescSetAttribute(e.opd, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
      hipblasLtMatrixLayoutCreate(&e.Al, HIP_R_16BF, K, N, K);
      hipblasLtMatrixLayoutCreate(&e.Bl, HIP_R_16BF, K, P, ldb);
      hipblasLtMatrixLayoutCreate(&e.Cl, HIP_R_16BF, N, P, ldc);
      hipblasLtMatrixLayoutCreate(&e.Dl, HIP_R_16BF, N, P, ldc);
      const uint64_t bkey = ((N << 40) ^ (K << 20) ^ (uint64_t)Pb) ^ ldc_mix;
      auto bt = lt_buckets_bf16.find(bkey);
      if (bt != lt_buckets_bf16.end()) {
        e.algo = bt->second;
      } else {
        hipblasLtMatrixLayout_t bBl, bCl, bDl;
        hipblasLtMatrixLayoutCreate(&bBl, HIP_R_16BF, K, Pb, ldb);
        hipblasLtMatrixLayoutCreate(&bCl, HIP_R_16BF, N, Pb, ldc);
        hipblasLtMatrixLayoutCreate(&bDl, HIP_R_16BF, N, Pb, ldc);
        hipblasLtMatmulPreference_t pref;
        hipblasLtMatmulPreferenceCreate(&pref);
        hipblasLtMatmulPreferenceSetAttribute(
            pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
        hipblasLtMatmulHeuristicResult_t hres[64];
        int nres = 0;
        hipblasLtMatmulAlgoGetHeuristic(lth, e.opd, e.Al, bBl, bCl, bDl, pref, 64, hres, &nres);
        hipblasLtMatrixLayoutDestroy(bBl);
        hipblasLtMatrixLayoutDestroy(bCl);
        hipblasLtMatrixLayoutDestroy(bDl);
        auto try_run = [&](int i) {
          hipblasStatus_t st = hipblasLtMatmul(lth, e.opd, &one, wp, e.Al, xp, e.Bl, &zero,
                                               y_bf16, e.Cl, y_bf16, e.Dl, &hres[i].algo,
                                               d_ltws, lt_ws_bytes, g_str);
          if (st != HIPBLAS_STATUS_SUCCESS || hipStreamSynchronize(g_str) != hipSuccess) {
            (void)hipGetLastError();
            return false;
          }
          return true;
        };
        int bi = -1;
        // Fast path: on ROCm 10.1 gfx1151, hres[15] beats hres[0] on large
        // K=2560 projections (N>=6144) across P=2048..16384; hres[1] is 38.7
        // TFLOPS for (2560,6144) oproj; hres[28]/hres[19] win on (320,10240)
        // HC down-proj. Avoid slow multi-algo scans on cold chunks.
        if (N >= 6144 && K == 2560 && nres > 15 && hres[15].state == HIPBLAS_STATUS_SUCCESS &&
            hres[15].workspaceSize <= lt_ws_bytes && try_run(15)) {
          bi = 15;
        } else if (N >= 6144 && K == 2560 && nres > 0 &&
                   hres[0].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[0].workspaceSize <= lt_ws_bytes && try_run(0)) {
          bi = 0;
        } else if (N == 320 && K == 10240 && Pb <= 1536 && nres > 21 &&
                   hres[21].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[21].workspaceSize <= lt_ws_bytes && try_run(21)) {
          bi = 21;
        } else if (N == 320 && K == 10240 && Pb <= 3072 && nres > 19 &&
                   hres[19].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[19].workspaceSize <= lt_ws_bytes && try_run(19)) {
          bi = 19;
        } else if (N == 320 && K == 10240 && nres > 28 &&
                   hres[28].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[28].workspaceSize <= lt_ws_bytes && try_run(28)) {
          bi = 28;
        } else if (N == 2560 && K == 6144 && nres > 1 &&
                   hres[1].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[1].workspaceSize <= lt_ws_bytes && try_run(1)) {
          bi = 1;
        } else if (N == 1280 && K == 2560 && nres > 4 &&
                   hres[4].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[4].workspaceSize <= lt_ws_bytes && try_run(4)) {
          bi = 4;
        } else if (N == 2560 && K == 640 && nres > 2 &&
                   hres[2].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[2].workspaceSize <= lt_ws_bytes && try_run(2)) {
          bi = 2;
        } else if (N == 8192 && K == 2048 && Pb >= 4096 && nres > 0 &&
                   hres[0].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[0].workspaceSize <= lt_ws_bytes && try_run(0)) {
          bi = 0;
        } else if (N == 8192 && K == 2048 && Pb < 4096 && nres > 14 &&
                   hres[14].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[14].workspaceSize <= lt_ws_bytes && try_run(14)) {
          bi = 14;
        } else if (N == 4096 && K == 2048 && Pb >= 4096 && nres > 52 &&
                   hres[52].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[52].workspaceSize <= lt_ws_bytes && try_run(52)) {
          bi = 52;
        } else if (N == 4096 && K == 2048 && Pb < 4096 && nres > 3 &&
                   hres[3].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[3].workspaceSize <= lt_ws_bytes && try_run(3)) {
          bi = 3;
        } else if (N == 640 && K == 2048 && Pb >= 4096 && nres > 15 &&
                   hres[15].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[15].workspaceSize <= lt_ws_bytes && try_run(15)) {
          bi = 15;
        } else if (N == 512 && K == 2048 && Pb >= 8192 && nres > 15 &&
                   hres[15].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[15].workspaceSize <= lt_ws_bytes && try_run(15)) {
          bi = 15;
        } else if (N == 64 && K == 2048 && Pb >= 8192 && nres > 58 &&
                   hres[58].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[58].workspaceSize <= lt_ws_bytes && try_run(58)) {
          bi = 58;
        } else if (N == 2048 && K == 4096 && Pb >= 8192 && nres > 57 &&
                   hres[57].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[57].workspaceSize <= lt_ws_bytes && try_run(57)) {
          bi = 57;
        } else if (N == 2048 && K == 4096 && Pb >= 4096 && nres > 12 &&
                   hres[12].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[12].workspaceSize <= lt_ws_bytes && try_run(12)) {
          bi = 12;
        } else if (N == 2048 && K == 4096 && Pb < 4096 && nres > 0 &&
                   hres[0].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[0].workspaceSize <= lt_ws_bytes && try_run(0)) {
          bi = 0;
        } else if (N == 1024 && K == 2048 && Pb >= 8192 && nres > 5 &&
                   hres[5].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[5].workspaceSize <= lt_ws_bytes && try_run(5)) {
          bi = 5;
        } else if (N == 1024 && K == 2048 && Pb >= 4096 && Pb < 8192 && nres > 11 &&
                   hres[11].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[11].workspaceSize <= lt_ws_bytes && try_run(11)) {
          bi = 11;
        } else if (N == 1024 && K == 2048 && Pb < 4096 && nres > 29 &&
                   hres[29].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[29].workspaceSize <= lt_ws_bytes && try_run(29)) {
          bi = 29;
        } else if (N == 2048 && K == 512 && Pb >= 8192 && nres > 8 &&
                   hres[8].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[8].workspaceSize <= lt_ws_bytes && try_run(8)) {
          bi = 8;
        } else if (N == 2048 && K == 512 && Pb >= 4096 && Pb < 8192 && nres > 23 &&
                   hres[23].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[23].workspaceSize <= lt_ws_bytes && try_run(23)) {
          bi = 23;
        } else if (N == 2048 && K == 512 && Pb < 4096 && nres > 2 &&
                   hres[2].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[2].workspaceSize <= lt_ws_bytes && try_run(2)) {
          bi = 2;
        } else if (N == 256 && K == 8192 && Pb >= 16384 && nres > 23 &&
                   hres[23].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[23].workspaceSize <= lt_ws_bytes && try_run(23)) {
          bi = 23;
        } else if (N == 256 && K == 8192 && Pb >= 4096 && Pb < 16384 && nres > 0 &&
                   hres[0].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[0].workspaceSize <= lt_ws_bytes && try_run(0)) {
          bi = 0;
        } else if (N == 256 && K == 8192 && Pb < 4096 && nres > 1 &&
                   hres[1].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[1].workspaceSize <= lt_ws_bytes && try_run(1)) {
          bi = 1;
        } else if (N == 10240 && K == 2048 && Pb >= 8192 && nres > 0 &&
                   hres[0].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[0].workspaceSize <= lt_ws_bytes && try_run(0)) {
          bi = 0;
        } else if (N == 6144 && K == 2048 && Pb >= 8192 && nres > 1 &&
                   hres[1].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[1].workspaceSize <= lt_ws_bytes && try_run(1)) {
          bi = 1;
        } else if (N == 2048 && K == 6144 && Pb >= 8192 && nres > 5 &&
                   hres[5].state == HIPBLAS_STATUS_SUCCESS &&
                   hres[5].workspaceSize <= lt_ws_bytes && try_run(5)) {
          bi = 5;
        } else {
          const int scan_lim = std::min(nres, 4);
          double best = 1e30;
          for (int i = 0; i < scan_lim; i++) {
            if (hres[i].state != HIPBLAS_STATUS_SUCCESS) continue;
            if (hres[i].workspaceSize > lt_ws_bytes) continue;
            if (!try_run(i)) continue;
            auto t0 = std::chrono::steady_clock::now();
            try_run(i);
            double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
            if (ms < best) {
              best = ms;
              bi = i;
            }
          }
        }
        if (bi < 0) {
          fprintf(stderr, "hipBLASLt BF16: no algo for N=%llu K=%llu P=%d\n",
                  (unsigned long long)N, (unsigned long long)K, P);
          exit(1);
        }
        e.algo = hres[bi].algo;
        hipblasLtMatmulPreferenceDestroy(pref);
        lt_buckets_bf16.emplace(bkey, e.algo);
      }
      it = lt_algos_bf16.emplace(key, e).first;
    }
    const LtEntry& e = it->second;
    hipblasStatus_t lst = hipblasLtMatmul(lth, e.opd, &one, wp, e.Al, xp, e.Bl, &zero,
                                          y_bf16, e.Cl, y_bf16, e.Dl, &e.algo,
                                          d_ltws, lt_ws_bytes, g_str);
    if (lst != HIPBLAS_STATUS_SUCCESS) {
      fprintf(stderr, "hipblasLtMatmul BF16 failed: %d (N=%llu K=%llu P=%d)\n", (int)lst,
              (unsigned long long)N, (unsigned long long)K, P);
      exit(1);
    }
  }
  void gemm(const WView& w, const float* x, float* y, int P, uint64_t xstride = 0,
            const uint16_t* xbf = nullptr, uint16_t* y_bf16 = nullptr) {
    auto pt0 = std::chrono::steady_clock::now();
    uint64_t N = w.rows, K = w.cols;
    if (!xstride) xstride = K;
    // Small P: direct multi-row q4 gemv reads the weight once (~0.56x bytes
    // of the dequant->bf16->LT path's traffic) and skips 3 launches/gemm.
    // xbf inputs are bf16 with row stride K (the LT B layout).
    bool mr_done =
        xbf ? gemv_multi_q4cp(w, xbf, y, P, K, true)
            : gemv_multi_q4cp(w, x, y, P, xstride);
    if (mr_done) {
      if (prof)
        p_gemm += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - pt0)
                      .count();
      return;
    }
    // A3 (§11.3): dense q4cp direct-read LUT for the d3/d9/dz/dq projection
    // shapes at P in [MINP, MAXP]. Harness ratios (deq+gemm_wmma)/lut with the
    // L2-hot dequant lower bound: d3 (2560,6144) 1.25/1.13 at P=1024/2048,
    // crossover ~4000; d9 (10240,2560) 1.11 at P=1024, crossover ~1500
    // (logs/a3_dense_lut.md); dz (6144,2560) 1.18@1024 crossover ~2000, dq
    // (12288,2560) 1.12@1024 crossover ~1800. In-engine (32k@1024 KPROF):
    // ht_deq -24 ms/chunk, gdn:proj -15, qsa:proj -4, qsa:oproj ~0 — the
    // engine's k1 WMMA config for (2560,6144) is ~1.3x faster than the
    // harness's old-d3 reference, so the true d3 ratio vs the OFF path is
    // ~1.0, not 1.25; end-to-end +1.8% < the 3% default-on bar, so MAXP
    // defaults are 0 (off). Opt in with QWENOX_DENSE_LUT_MAXP_{D3,D9,DZ,DQ}
    // (80%-of-crossover values 3200/1200/1600/1400). The weight runs as a
    // single-"expert" moe_lut_down with plain 64-slot tiles — the MoE-mt
    // BN=128 path (v2 MoE station) is not involved; the activation enters as
    // f16 (xbf calls: exact bf16->f16 of the live gated/normed input — the
    // f32 x there is the stale pre-gate/norm pre-image; f32 calls:
    // k_f32_to_f16_v4 rounding as in the MoE LUT station) — NOT bit-identical
    // vs the bf16 path, non-bit-exact by design, KLD-gated (c8192@4096:
    // mean 0.121637 vs off 0.121246, +0.0004 << 0.002). P<1024 keeps the Lt
    // fallback (MINP); =0 disables.
    static const int dlut_minp = [] {
      const char* s = getenv("QWENOX_DENSE_LUT_MINP");
      return s && *s ? atoi(s) : 1024;
    }();
    static const int dlut_d3 = [] {
      const char* s = getenv("QWENOX_DENSE_LUT_MAXP_D3");
      return s && *s ? atoi(s) : 0;
    }();
    static const int dlut_d9 = [] {
      const char* s = getenv("QWENOX_DENSE_LUT_MAXP_D9");
      return s && *s ? atoi(s) : 0;
    }();
    static const int dlut_dz = [] {
      const char* s = getenv("QWENOX_DENSE_LUT_MAXP_DZ");
      return s && *s ? atoi(s) : 0;
    }();
    static const int dlut_dq = [] {
      const char* s = getenv("QWENOX_DENSE_LUT_MAXP_DQ");
      return s && *s ? atoi(s) : 0;
    }();
    if (w.dtype == 5 && P >= dlut_minp && P <= maxbatch_cap && !(N % 128) &&
        K % 4 == 0 && xstride % 4 == 0 && (((uintptr_t)x & 15) == 0) &&
        (!xbf || ((((uintptr_t)xbf & 15) == 0) && K % 8 == 0))) {
      const int dlut_maxp = (N == 2560 && K == 6144) ? dlut_d3
                          : (N == 10240 && K == 2560) ? dlut_d9
                          : (N == 6144 && K == 2560) ? dlut_dz
                          : (N == 12288 && K == 2560) ? dlut_dq : 0;
      const moelut::LutW pdn =
          lut_q4cp_view(w.data, N, K, w.scale_stride, (int)N, 0);
      if (dlut_maxp && P <= dlut_maxp &&
          moelut::lut_ok(moelut::kQ4CP, pdn, false, (int)K)) {
        static bool dllog = false;
        if (!dllog) {
          dllog = true;
          fprintf(stderr,
                  "dense lut: q4cp d3<=%d d9<=%d dz<=%d dq<=%d minp=%d "
                  "(QWENOX_DENSE_LUT_MAXP_D3/D9/DZ/DQ, QWENOX_DENSE_LUT_MINP)\n",
                  dlut_d3, dlut_d9, dlut_dz, dlut_dq, dlut_minp);
        }
        const int nt = (P + 63) / 64;
        launch_dense_tiles(d_dlut_tiles, d_dlut_nt, P, g_str);
        // x16 借用 d_xbf16b。xbf 调用点（qsa:oproj、fused gdn:oproj）的 f32 x
        // 是 gate/norm 前的旧值——活输入是 xbf（bf16, packed [P][K]），原地
        // bf16→f16（值精确）；非 xbf 调用点 x 即活 f32 输入，直接转。
        __half* x16 = (__half*)d_xbf16b;
        if (xbf) {
          const size_t n8 = (size_t)P * K / 8;
          launch_bf16_to_f16_v8(xbf, x16, n8, g_str);
        } else if (xstride == (uint64_t)K) {
          const size_t n4 = (size_t)P * K / 4;
          launch_f32_to_f16_v4(x, x16, n4, g_str);
        } else {
          const size_t n4 = (size_t)P * (K / 4);
          launch_f32_to_f16_v4s(x, x16, xstride, P, (int)K, g_str);
        }
        moe_lut_down(moelut::kQ4CP, pdn, x16, d_dlut_tiles, d_dlut_nt, nt, y,
                     (int)N, (int)K, g_str);
        if (prof)
          p_gemm += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - pt0)
                        .count();
        return;
      }
    }
    const uint16_t* wp = gemm_wbf16(w);
    uint64_t tot = (uint64_t)P * K;
    bool residual_ready =
        !xbf && prefill_fused && x == d_Rhatb && K == (uint64_t)g_cfg.rb() && xstride == K;
    bool cacheable = (x == d_xb || x == d_Rhatb);
    // Non-cacheable inputs convert into d_xbf16b, leaving the d_xb/d_Rhatb
    // cache entries (xf16_*) untouched; xbf bypasses conversion entirely.
    uint16_t* dst = cacheable ? d_xbf16 : d_xbf16b;
    const uint16_t* xp = xbf ? xbf : residual_ready ? d_Rhatbf16 : dst;
    if (!xbf && !residual_ready &&
        !(cacheable && xf16_src == x && xf16_xs == xstride && xf16_P == P &&
          xf16_K == (int)K)) {
      if (K % 4 == 0 && xstride % 4 == 0 &&
          (((uintptr_t)x | (uintptr_t)dst) & 15) == 0)
        launch_k_f32_to_bf16_v4((unsigned)((tot / 4 + 255) / 256), 1, 1, 256, 0, x, dst, xstride, P, (int)K, nullptr, g_str);
      else
        launch_k_f32_to_bf16((unsigned)((tot + 255) / 256), 1, 1, 256, 0, x, dst, xstride, P, (int)K, g_str);
      if (cacheable) {
        xf16_src = x;
        xf16_xs = xstride;
        xf16_P = P;
        xf16_K = (int)K;
      }
    }
    float one = 1.f, zero = 0.f;
    if (y_bf16) {
      gemm_lt_bf16_run(wp, xp, y_bf16, N, K, P);
      if (prof)
        p_gemm += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - pt0)
                      .count();
      return;
    }
    if (P >= 1024 && !getenv("QWENOX_GEMM_RB") && (P * N) % 8 == 0 &&
        lt_bf16_on(1) && N == 2560 && K == 6144 && xp != d_xbf16) {
      xf16_src = nullptr;
      gemm_lt_bf16_run(wp, xp, d_xbf16, N, K, P);
      const size_t n8 = (size_t)P * N / 8;
      launch_k_bf16_to_f32_v8((unsigned)((n8 + 255) / 256), 1, 1, 256, 0, d_xbf16, y, n8, g_str);
      if (prof)
        p_gemm += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - pt0)
                      .count();
      return;
    }
    if (getenv("QWENOX_GEMM_RB")) {  // fallback: rocBLAS default algo
      rocblas_set_stream(rbh, g_str);
      rocblas_status st = rocblas_gemm_ex(
          rbh, rocblas_operation_transpose, rocblas_operation_none, (rocblas_int)N,
          (rocblas_int)P, (rocblas_int)K, &one, wp, rocblas_datatype_bf16_r,
          (rocblas_int)K, xp, rocblas_datatype_bf16_r, (rocblas_int)K, &zero, y,
          rocblas_datatype_f32_r, (rocblas_int)N, y, rocblas_datatype_f32_r,
          (rocblas_int)N, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
      if (st != rocblas_status_success) {
        fprintf(stderr, "rocblas_gemm_ex failed: %d (N=%llu K=%llu P=%d)\n", (int)st,
                (unsigned long long)N, (unsigned long long)K, P);
        exit(1);
      }
      if (prof)
        p_gemm += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - pt0)
                      .count();
      return;
    }
    // Phase 3g: self-written bf16 WMMA GEMM. Diverts the
    // winning projection shapes at P >= 1024 to k_gemm_wmma — d3 config
    // (512t w2x8 f4x2, gm=16) for N=2560 K=6144, d9 (256t w2x4 f4x4) for
    // N=6144/10240/12288 K=2560 (gm=4) and the narrow-K/N winners
    // N=10240 K=320 / N=512 K=2560 / N=2560 K=640 (gm=2, 1.25-2.0x vs Lt in
    // tools/gemm_lt_bench.cu); every other shape and the default flag-off
    // state fall through to hipBLASLt unchanged. Purely async. The kernel
    // requires K % 32 == 0; P and N tails are handled inside the kernel
    // (staging row clamps + predicated epilogue; the grid must be ceiled to
    // match). (640,2560) was measured and stays on Lt — 1.08-1.13x, under
    // the 1.15x bar. KST=64 family (128B per row per staging step, the
    // tools/gr320_proto.cu lesson; re-swept 2026-09-24 with
    // tools/gemm_lt_bench.cu at P=8192/16384, gm=1 best for both):
    //  - (320,10240) GR mix: h1 BM=64 BP=160 (num_n=2 exact), 3.9 ms vs
    //    5.3 ms Lt idx4 (x1.35); LDS 65,152B of 65,536 — any layout growth
    //    in the kernel breaks it.
    //  - (2560,6144) out-proj: k1 BM=64 BP=128, 16.4 ms vs 21.1-21.6 ms for
    //    the old d3 512t config and Lt (x1.3).
    // The K=2560 d9 shapes and (2560,640) stay on d9 (KST=64 configs lose
    // there). QWENOX_GEMM_NO_K64 restores the old routing (Lt / d3) for A/B.
    // QWENOX_GEMM_RB above takes precedence if both are set.
    static const bool gemm_k64 = getenv("QWENOX_GEMM_NO_K64") == nullptr;
    if (P >= 1024) {
      if (gemm_k64 && ((N == 320 && K == 10240) || (N == 2560 && K == 6144) ||
                       (N == 256 && K == 8192) || (N == 2048 && K == 4096))) {
        if (N == 320)
          launch_k_gemm_wmma_v1((unsigned)(((P + 63) / 64) * 2), 1, 1, 128, 0, xp, wp, y, P, (int)K, (int)N, 1, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, g_str);
        else if (N == 2560 && K == 6144 && gemm_splitk_on() && P >= 8192 && d_skx) {
          // B3 split-K：X 重排成 2 个连续 K=3072 切片（W 维持原布局 strided
          // 读），slice0 写 Y，slice1 Epi=3 顺序加。T2b: 若上游已直写 d_skx 则免重排。
          const int ks = 3072;
          const unsigned grid = (unsigned)(((P + 63) / 64) * 20);
          if (xp != d_skx) launch_k_splitk_repack2(1024, 1, 1, 256, 0, xp, d_skx, P, (int)K, g_str);
          launch_k_gemm_wmma_v2(grid, 1, 1, 128, 0, d_skx, wp, y, P, ks, (int)N, 1, nullptr, nullptr, nullptr, nullptr, 0, (unsigned)K, 0, 0, 0, g_str);
          launch_k_gemm_wmma_v3(grid, 1, 1, 128, 0, d_skx + (size_t)P * ks, wp + ks, y, P, ks, (int)N, 1, nullptr, nullptr, nullptr, nullptr, 0, (unsigned)K, 0, 0, 0, g_str);
        } else
          launch_k_gemm_wmma_v2((unsigned)(((P + 63) / 64) * (int)(N / 128)), 1, 1, 128, 0, xp, wp, y, P, (int)K, (int)N, 1, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, g_str);
        if (prof)
          p_gemm += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - pt0)
                        .count();
        return;
      }
      const bool gw_d3 = (N == 2560 && K == 6144) || (N == 2048 && K == 4096);
      static const bool d9_old0 = getenv("QWENOX_GEMM_D9_OLD") != nullptr;
      // aggr: N=640 (shared gate/up, indexer proj; was hipBLASLt ~1.7 ms @16K)
      // and N=512 join the 128x128 tile route (1.33 / 1.06 ms @16K).
      const bool gw_d9 = (K == 2560 && (N == 6144 || N == 10240 || N == 12288 ||
                                        (!d9_old0 && (N == 640 || N == 512)) ||
                                        (N == 1280 && se_merge_active_))) ||
                         (K == 2048 && (N == 4096 || N == 8192 ||
                                        (!d9_old0 && N == 512) ||
                                        (N == 1024 && se_merge_active_)));
      const bool gw_d9n = !gw_d9 && ((N == 10240 && K == 320) ||
                                     (N == 512 && K == 2560) || (N == 2560 && K == 640) ||
                                     (N == 8192 && K == 256) ||
                                     (N == 512 && K == 2048) || (N == 2048 && K == 512));
      if (gw_d3 || gw_d9 || gw_d9n) {
        const unsigned gw_grid =
            (unsigned)(((P + 127) / 128) * (int)((N + 255) / 256));
        // aggr 10-05 (tools/gemm_tune d9 @16384): 128x128 w2x2 f4x4 128-thread
        // tile beats the 128x256 d9 one — qkv N=10240 22.0 vs 22.8 ms (gm=4),
        // z N=6144 12.8 vs 13.8 ms (gm=1). QWENOX_GEMM_D9_OLD=1 restores.
        static const bool d9_old = getenv("QWENOX_GEMM_D9_OLD") != nullptr;
        if (gw_d9 && !d9_old) {
          const unsigned g2 = (unsigned)(((P + 127) / 128) * (int)((N + 127) / 128));
          launch_k_gemm_wmma_v4(g2, 1, 1, 128, 0, xp, wp, y, P, (int)K, (int)N, (N == 10240 || N == 12288 || N == 8192) ? 4 : 1, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, g_str);
        } else if (gw_d3)
          launch_k_gemm_wmma_v5(gw_grid, 1, 1, 512, 0, xp, wp, y, P, (int)K, (int)N, 16, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, g_str);
        else if (gw_d9)
          launch_k_gemm_wmma_v6(gw_grid, 1, 1, 256, 0, xp, wp, y, P, (int)K, (int)N, 4, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, g_str);
        else
          launch_k_gemm_wmma_v6(gw_grid, 1, 1, 256, 0, xp, wp, y, P, (int)K, (int)N, 2, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0, g_str);
        if (prof)
          p_gemm += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - pt0)
                        .count();
        return;
      }
    }
    // hipBLASLt path: ~30 TFLOPS vs ~5.6 for the rocBLAS default algo on
    // gfx1151. The heuristic's rank order is misleading — index 4 is the fast
    // tensile kernel for every projection shape measured (5-6x over index 0),
    // so use it after a validation run; fall back to a timing scan if the
    // list is short or index 4 fails. Full descriptor set cached per (N,K,P).
    // A1 (2026-10-17, HANDOFF-AGENT-SHORT-PREFILL): the algo is selected per
    // (N,K,Pb), Pb = P ceiled to 64 (256 at P>=1024) — agent increments arrive
    // with a fresh exact P every round and each exact-P miss paid a heuristic
    // plus a queue-draining validation sync (30-90 ms, R1 lt_miss log). The
    // layouts' leading dims (K,N,N) do not depend on P, so an algo validated
    // at one P in the bucket is valid at every P; the descriptor set is still
    // built per exact P (host-only, no sync). The heuristic runs with Pb
    // layouts so the pick is uniform within a bucket (deterministic per P).
    // QWENOX_LT_BUCKET=0 restores exact-P selection.
    static const bool lt_bucket = [] {
      const char* s = getenv("QWENOX_LT_BUCKET");
      return !s || strcmp(s, "0") != 0;
    }();
    const int Pb = !lt_bucket ? P
                   : P < 1024  ? ((P + 63) / 64) * 64
                               : ((P + 255) / 256) * 256;
    uint64_t key = (N << 40) ^ (K << 20) ^ (uint64_t)P;
    auto it = lt_algos.find(key);
    if (it == lt_algos.end()) {
      LtEntry e;
      hipblasLtMatmulDescCreate(&e.opd, HIPBLAS_COMPUTE_32F, HIP_R_32F);
      hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
      hipblasLtMatmulDescSetAttribute(e.opd, HIPBLASLT_MATMUL_DESC_TRANSA, &opT,
                                      sizeof(opT));
      hipblasLtMatmulDescSetAttribute(e.opd, HIPBLASLT_MATMUL_DESC_TRANSB, &opN,
                                      sizeof(opN));
      hipblasLtMatrixLayoutCreate(&e.Al, HIP_R_16BF, K, N, K);
      hipblasLtMatrixLayoutCreate(&e.Bl, HIP_R_16BF, K, P, K);
      hipblasLtMatrixLayoutCreate(&e.Cl, HIP_R_32F, N, P, N);
      hipblasLtMatrixLayoutCreate(&e.Dl, HIP_R_32F, N, P, N);
      const uint64_t bkey = (N << 40) ^ (K << 20) ^ (uint64_t)Pb;
      auto bt = lt_buckets.find(bkey);
      if (bt != lt_buckets.end()) {
        e.algo = bt->second;  // validated at the bucket's first miss, host-only
      } else {
        // Heuristic on bucket layouts so the pick is uniform within a bucket;
        // the validation run below uses the exact-P set (real operands).
        hipblasLtMatrixLayout_t bBl, bCl, bDl;
        hipblasLtMatrixLayoutCreate(&bBl, HIP_R_16BF, K, Pb, K);
        hipblasLtMatrixLayoutCreate(&bCl, HIP_R_32F, N, Pb, N);
        hipblasLtMatrixLayoutCreate(&bDl, HIP_R_32F, N, Pb, N);
        hipblasLtMatmulPreference_t pref;
        hipblasLtMatmulPreferenceCreate(&pref);
        hipblasLtMatmulPreferenceSetAttribute(
            pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes,
            sizeof(lt_ws_bytes));
        hipblasLtMatmulHeuristicResult_t hres[16];
        int nres = 0;
        hipblasLtMatmulAlgoGetHeuristic(lth, e.opd, e.Al, bBl, bCl, bDl, pref,
                                        16, hres, &nres);
        hipblasLtMatrixLayoutDestroy(bBl);
        hipblasLtMatrixLayoutDestroy(bCl);
        hipblasLtMatrixLayoutDestroy(bDl);
        auto try_run = [&](int i) {
          hipblasLtMatmul(lth, e.opd, &one, wp, e.Al, xp, e.Bl, &zero, y, e.Cl, y,
                          e.Dl, &hres[i].algo, d_ltws, lt_ws_bytes, g_str);
          if (hipStreamSynchronize(g_str) != hipSuccess) {
            (void)hipGetLastError();
            return false;
          }
          return true;
        };
        int bi = -1;
        if (N == 256 && K == 2048 && nres > 6 &&
            hres[6].state == HIPBLAS_STATUS_SUCCESS &&
            hres[6].workspaceSize <= lt_ws_bytes && try_run(6))
          bi = 6;
        else if (N == 64 && K == 2048 && Pb <= 4096 && nres > 8 &&
                 hres[8].state == HIPBLAS_STATUS_SUCCESS &&
                 hres[8].workspaceSize <= lt_ws_bytes && try_run(8))
          bi = 8;
        else if (nres > 4 && hres[4].state == HIPBLAS_STATUS_SUCCESS &&
                 hres[4].workspaceSize <= lt_ws_bytes && try_run(4))
          bi = 4;
        else {  // fallback: time all candidates
          double best = 1e30;
          for (int i = 0; i < nres; i++) {
            if (hres[i].state != HIPBLAS_STATUS_SUCCESS) continue;
            if (hres[i].workspaceSize > lt_ws_bytes) continue;
            if (!try_run(i)) continue;
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 3; r++) try_run(i);
            double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
            if (ms < best) {
              best = ms;
              bi = i;
            }
          }
        }
        if (bi < 0) {
          fprintf(stderr, "hipBLASLt: no algo for N=%llu K=%llu P=%d\n",
                  (unsigned long long)N, (unsigned long long)K, P);
          exit(1);
        }
        e.algo = hres[bi].algo;
        hipblasLtMatmulPreferenceDestroy(pref);
        lt_buckets.emplace(bkey, e.algo);
      }
      it = lt_algos.emplace(key, e).first;
    }
    const LtEntry& e = it->second;
    hipblasStatus_t lst =
        hipblasLtMatmul(lth, e.opd, &one, wp, e.Al, xp, e.Bl, &zero, y, e.Cl, y,
                        e.Dl, &e.algo, d_ltws, lt_ws_bytes, g_str);
    if (lst != HIPBLAS_STATUS_SUCCESS) {
      fprintf(stderr, "hipblasLtMatmul failed: %d (N=%llu K=%llu P=%d)\n", (int)lst,
              (unsigned long long)N, (unsigned long long)K, P);
      exit(1);
    }
    if (prof)
      p_gemm += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - pt0)
                    .count();
  }

  // gemm variant for inputs that are already bf16 was used by the 3a' grouped
  // MoE path; removed with it (3d-1 fused W4 kernels replace it).

  // bf16 A (weights, [N][K] k-contiguous -> op T) x bf16 B ([P][K] k-contiguous
  // -> op N) -> C[N,P] (n-contiguous), fp32 or bf16 out. Used by the LT path
  // per-expert GEMMs. Algo cached per (N,K,P,outbf16); on miss trust heuristic
  // index 4 (the fast Tensile kernel for every projection shape measured in
  // tools/moe_lt_bench.cu scan mode; per-M validation syncs would stall the
  // per-layer expert loop). Bit 62 keeps keys disjoint from dense gemm's.
  void gemm_bf16(const __hip_bfloat16* A, const __hip_bfloat16* B, void* C,
                 int N, int K, int P, bool outbf16) {
    float one = 1.f, zero = 0.f;
    uint64_t key = (1ULL << 62) ^ ((uint64_t)outbf16 << 63) ^ ((uint64_t)N << 40) ^
                   ((uint64_t)K << 20) ^ (uint64_t)P;
    auto it = lt_algos.find(key);
    hipDataType dtout = outbf16 ? HIP_R_16BF : HIP_R_32F;
    if (it == lt_algos.end()) {
      LtEntry e;
      hipblasLtMatmulDescCreate(&e.opd, HIPBLAS_COMPUTE_32F, HIP_R_32F);
      hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
      hipblasLtMatmulDescSetAttribute(e.opd, HIPBLASLT_MATMUL_DESC_TRANSA, &opT,
                                      sizeof(opT));
      hipblasLtMatmulDescSetAttribute(e.opd, HIPBLASLT_MATMUL_DESC_TRANSB, &opN,
                                      sizeof(opN));
      hipblasLtMatrixLayoutCreate(&e.Al, HIP_R_16BF, K, N, K);
      hipblasLtMatrixLayoutCreate(&e.Bl, HIP_R_16BF, K, P, K);
      hipblasLtMatrixLayoutCreate(&e.Cl, dtout, N, P, N);
      hipblasLtMatrixLayoutCreate(&e.Dl, dtout, N, P, N);
      hipblasLtMatmulPreference_t pref;
      hipblasLtMatmulPreferenceCreate(&pref);
      hipblasLtMatmulPreferenceSetAttribute(
          pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes,
          sizeof(lt_ws_bytes));
      hipblasLtMatmulHeuristicResult_t hres[8];
      int nres = 0;
      hipblasLtMatmulAlgoGetHeuristic(lth, e.opd, e.Al, e.Bl, e.Cl, e.Dl, pref,
                                      8, hres, &nres);
      if (nres <= 0) {
        fprintf(stderr, "moe_lt: no algo for N=%d K=%d P=%d\n", N, K, P);
        exit(1);
      }
      int bi = (nres > 4 && hres[4].state == HIPBLAS_STATUS_SUCCESS &&
                hres[4].workspaceSize <= lt_ws_bytes)
                   ? 4
                   : 0;
      e.algo = hres[bi].algo;
      hipblasLtMatmulPreferenceDestroy(pref);
      it = lt_algos.emplace(key, e).first;
    }
    const LtEntry& e = it->second;
    hipblasStatus_t lst =
        hipblasLtMatmul(lth, e.opd, &one, A, e.Al, B, e.Bl, &zero, C, e.Cl, C,
                        e.Dl, &e.algo, d_ltws, lt_ws_bytes, g_str);
    if (lst != HIPBLAS_STATUS_SUCCESS) {
      fprintf(stderr, "moe_lt: hipblasLtMatmul failed: %d (N=%d K=%d P=%d)\n",
              (int)lst, N, K, P);
      exit(1);
    }
  }

  // #51 HC gate fusion: the mix-up GEMM (N=10240 K=320) with the
  // k_gr_combine_b_hc_bf16 epilogue folded in (k_gemm_wmma Epi=1, W rows
  // permuted at LDS staging so one lane holds the 4 branch gates of its
  // channel). Same X and W bf16 prep as the gw_d9n route in gemm(); the
  // tile / column->block assignment changes but not the K order -> G and x are
  // bit-identical, and the P x 10240 fp32 G never goes to DRAM. Writes d_xb
  // (fp32) + d_xbf16 exactly like the unfused pair. Returns false (caller
  // runs the unfused pair) unless that exact route would have been taken.
  // Opt-out QWENOX_HC_FUSE=0.
  // B2-2 (QWENOX_HC_NORHAT=1 显式开启，默认关): sc 非空时 Rh 实参应是未归一化
  // 的 d_Rb，epilogue 现场乘 (R*sc)*(1+Hw)（见 k_gemm_wmma Epi=1 注释），Rhat
  // 不落盘。终判否决（2026-10-03，128k@16384 背靠背 1175.7 vs 1216.4 = -3.3%，
  // KPROF hc+hc2 +293ms/chunk）：Epi=2 staging 归一化的 VALU + Sc/Hw 额外读
  // 超过省下的 Rhat 落盘带宽；正确性全过（c8192 0.08129 vs 0.08249），代码留存。
  bool hc_norhat(int P) const {
    static const bool on = getenv("QWENOX_HC_NORHAT") != nullptr &&
                           !env_zero("QWENOX_HC_NORHAT") &&
                           !env_zero("QWENOX_HC_FUSE") &&
                           getenv("QWENOX_GEMM_RB") == nullptr &&
                           getenv("QWENOX_GEMM_NO_K64") == nullptr;
    return on && prefill_fused && gr_bf16 && P >= 1024 && g_cfg.branches == 4 &&
           (uint64_t)g_cfg.d * 4 == 10240 &&
           ((((uintptr_t)d_t320b | (uintptr_t)d_xbf16b) & 15) == 0);
  }
  bool hc_up_fused(const WView& w, int P, const float* sc = nullptr,
                   const float* hw = nullptr, bool x_ready = false, int rh_pad = 0) {
    static const bool on = !env_zero("QWENOX_HC_FUSE") &&
                           getenv("QWENOX_GEMM_RB") == nullptr;
    const uint64_t N = w.rows, K = w.cols;
    if (!on || P < 1024 || !((N == 10240 && K == 320) || (N == 8192 && K == 256)) ||
        g_cfg.branches != 4 || (uint64_t)g_cfg.d * 4 != N)
      return false;
    if ((((uintptr_t)d_t320b | (uintptr_t)d_xbf16b) & 15) != 0) return false;
    auto pt0 = std::chrono::steady_clock::now();
    const uint16_t* wp = gemm_wbf16(w);
    const uint64_t tot = (uint64_t)P * K;
    if (!x_ready)  // aggr: k_hc_mixcomb already wrote the bf16 X into d_xbf16b
      launch_k_f32_to_bf16_v4((unsigned)((tot / 4 + 255) / 256), 1, 1, 256, 0, d_t320b, d_xbf16b, K, P, (int)K, nullptr, g_str);
    // 128x128 w4x2 f2x4: for d=2048 (N=8192), Rh row stride is 16 KiB (exact
    // power of 2) and 128 rows = 2 MiB; gm=2 causes L2/MALL set conflicts
    // between paired bm tiles (5.86 -> 3.67 ms at P=16384 with gm=1, bit-exact).
    const unsigned grid = (unsigned)(((P + 127) / 128) * (int)(N / 128));
    const int hc_gm = (N == 8192) ? 1 : 2;
    const uint16_t* rh = rh_pad ? reinterpret_cast<const uint16_t*>(d_Rhatb)
                               : sc ? (const uint16_t*)d_Rb : d_Rhatbf16;
    launch_k_gemm_wmma_v7(grid, 1, 1, 256, 0, d_xbf16b, wp, hc_skip_xb_f32_ ? nullptr : d_xb,
                          P, (int)K, (int)N, hc_gm, rh, d_xbf16, sc, hw, 0, 0, 0, 0, 0, g_str, rh_pad);
    if (prof)
      p_gemm += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - pt0)
                    .count();
    return true;
  }

  void gr_mix_b(const std::string& prefix, int P, float* hw = nullptr,
                bool norhat = false, int rh_pad = 0) {
    char buf[128];
    snprintf(buf, sizeof buf, "%s.input_mix_weight_down.weight", prefix.c_str());
    static const bool mixsplit = !env_zero("QWENOX_HC_MIXSPLIT");
    const WView wdn = wview(ckpt.at(buf));
    if (norhat && mixsplit && wdn.dtype != 0 && wdn.rows == 320 && wdn.cols == 10240) {
      // aggr 10-05: branch-split mix-down. W' = W*(1+hw) (dequant scratch,
      // scaled in place), 4 K=2560 slice GEMMs in one launch on the raw R'
      // (blockIdx.y = branch, partials in the fused path's idle d_Gb), then
      // t = silu(0.25 * sum_b sc_b * part_b) straight to bf16 for the up GEMM.
      // Not bit-identical to the Rhat path (bf16 W' vs bf16 Rhat rounding).
      uint16_t* wp = (uint16_t*)gemm_wbf16(wdn);
      launch_k_scale_cols_bf16(640, 1, 1, 256, 0, wp, hw, 320, 10240, g_str);
      float* parts = d_Gb;
      launch_k_gemm_wmma_v1((unsigned)(((P + 63) / 64) * 2), 4, 1, 128, 0, (const uint16_t*)d_Rb, wp, parts, P, 2560, 320, 1, nullptr, nullptr, nullptr, nullptr, 10240, 10240, 2560, 2560, (size_t)P * 320, g_str);
      launch_k_hc_mixcomb((P * 320 + 255) / 256, 1, 1, 256, 0, parts, d_hcsc, d_xbf16b, P, 320, g_str);
      const WView wup = wview(ckpt.at(std::string(prefix) + ".input_mix_weight_up.weight"));
      if (!hc_up_fused(wup, P, d_hcsc, hw, true)) {
        fprintf(stderr, "hc_norhat: up-fused route fell back with Rhat unwritten\n");
        exit(1);
      }
      xf16_src = d_xb;
      xf16_xs = xf16_K = g_cfg.d;
      xf16_P = P;
      return;
    }
    if (norhat) {
      // B2-2: mix-down 的 A = 未归一化的 d_Rb，Epi=2 在 staging 现场归一化
      //（与 rmsnorm 同一表达式 -> A tile 与被取代的 Rhat 逐 bit）。路线条件与
      // gemm() 的 (320,10240) k64 分流一致（hc_norhat 已核）。
      auto pt0 = std::chrono::steady_clock::now();
      const uint16_t* wp = gemm_wbf16(wview(ckpt.at(buf)));
      launch_k_gemm_wmma_v8((unsigned)(((P + 63) / 64) * 2), 1, 1, 128, 0, (const uint16_t*)d_Rb, wp, d_t320b, P, 10240, 320, 1, nullptr, nullptr, d_hcsc, hw, 0, 0, 0, 0, 0, g_str);
      if (prof)
        p_gemm += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - pt0)
                      .count();
    } else {
      if (vhc_try(prefix, P)) return;
      const int gr = g_cfg.gr_rank, gd = g_cfg.d, rb = g_cfg.rb(), br = g_cfg.branches;
      // q8g32 小 P (P<=8) 融合 HC：wdn+silu_scale (1 launch) + wup+sigmoid+combine (1 launch)，
      // 省去 k_silu_scale、k_gr_combine_b_hc_bf16 与 d_Gb 全局内存写读。QWENOX_Q8_FUSE=0 可关。
      static const bool q8_fuse = !env_zero("QWENOX_Q8_FUSE");
      if (q8_fuse && prefill_fused && gr_bf16 && P >= 1 && P <= 8 && br == 4 &&
          wdn.dtype == 8 && wdn.cols == (uint64_t)rb && wdn.rows == (uint64_t)gr &&
          (gr % 32) == 0 && (rb % 32) == 0 &&
          ((((uintptr_t)d_Rhatbf16 | (uintptr_t)d_t320b | (uintptr_t)d_xb | (uintptr_t)d_xbf16) & 15) == 0)) {
        snprintf(buf, sizeof buf, "%s.input_mix_weight_up.weight", prefix.c_str());
        const WView wup = wview(ckpt.at(buf));
        if (wup.dtype == 8 && wup.rows == (uint64_t)rb && wup.cols == (uint64_t)gr) {
          if (vhc_q8_d2048_on_ && gd == 2048 && gr == 256 && P >= 1 && P <= 8) {
            launch_k_vhc_q8_d2048_fused(false, P, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        nullptr, nullptr, 0.f, wdn.data, wup.data, d_Rhatbf16,
                                        d_t320b, vhc_bar_, d_xb, d_xbf16, g_str);
            xf16_src = d_xb;
            xf16_xs = xf16_K = gd;
            xf16_P = P;
            return;
          }
          static const bool brow_r = !env_zero("QWENOX_BROW_R");
          const bool use_br = brow_r && P >= 3 && P <= 5;
          q8g32_gemv_brow_silu_st(P, use_br, (const int8_t*)wdn.data,
                                  (const __half*)(wdn.data + wdn.rows * wdn.cols),
                                  d_Rhatbf16, d_t320b, wdn.rows, wdn.cols, (uint64_t)rb, g_str);
          q8g32_hc_up_combine_st(P, (const int8_t*)wup.data,
                                 (const __half*)(wup.data + wup.rows * wup.cols),
                                 d_t320b, d_Rhatbf16, d_xb, d_xbf16, (uint64_t)gd, (uint64_t)gr,
                                 g_str);
          xf16_src = d_xb;
          xf16_xs = xf16_K = gd;
          xf16_P = P;
          return;
        }
      }
      static const bool bf16_hc_fuse = !env_zero("QWENOX_HC_FUSE");
      if (q8_fuse && bf16_hc_fuse && prefill_fused && gr_bf16 && P >= 1 && P <= gemvmr_maxp() &&
          br == 4 && wdn.dtype == 0 && wdn.cols == (uint64_t)rb && wdn.rows == (uint64_t)gr &&
          (gr % 8) == 0 && (rb % 8) == 0 && rb >= 1024 &&
          ((((uintptr_t)d_Rhatbf16 | (uintptr_t)d_t320b | (uintptr_t)d_xb | (uintptr_t)d_xbf16) & 15) == 0)) {
        snprintf(buf, sizeof buf, "%s.input_mix_weight_up.weight", prefix.c_str());
        const WView wup = wview(ckpt.at(buf));
        if (wup.dtype == 0 && wup.rows == (uint64_t)rb && wup.cols == (uint64_t)gr) {
          for (int off = 0; off < P; off += 8) {
            const int pn = std::min(8, P - off);
            bf16_gemv_brow_silu_st(pn, true, (const uint16_t*)wdn.data,
                                   d_Rhatbf16 + (size_t)off * rb, d_t320b + (size_t)off * gr,
                                   wdn.rows, wdn.cols, (uint64_t)rb, g_str);
            bf16_hc_up_combine_st(pn, (const uint16_t*)wup.data, d_t320b + (size_t)off * gr,
                                  d_Rhatbf16 + (size_t)off * rb, d_xb + (size_t)off * gd,
                                  d_xbf16 + (size_t)off * gd, (uint64_t)gd, (uint64_t)gr, g_str);
          }
          xf16_src = d_xb;
          xf16_xs = xf16_K = gd;
          xf16_P = P;
          return;
        }
      }
      // 混合精度 (q8g32 + bf16) 小 P (P<=8) 两段式融合 HC（如 UD-Q8_K_XL 中 down=Q8_0, up=BF16）。
      if (q8_fuse && bf16_hc_fuse && prefill_fused && gr_bf16 && P >= 1 && P <= 8 && br == 4 &&
          (wdn.dtype == 8 || wdn.dtype == 0) && wdn.cols == (uint64_t)rb &&
          wdn.rows == (uint64_t)gr &&
          ((((uintptr_t)d_Rhatbf16 | (uintptr_t)d_t320b | (uintptr_t)d_xb | (uintptr_t)d_xbf16) & 15) == 0)) {
        snprintf(buf, sizeof buf, "%s.input_mix_weight_up.weight", prefix.c_str());
        const WView wup = wview(ckpt.at(buf));
        const bool dn_ok = wdn.dtype == 8
                               ? ((gr % 32) == 0 && (rb % 32) == 0)
                               : ((gr % 8) == 0 && (rb % 8) == 0 && rb >= 1024);
        const bool up_ok = wup.rows == (uint64_t)rb && wup.cols == (uint64_t)gr &&
                           ((wup.dtype == 8 && (gr % 32) == 0 && (rb % 32) == 0) ||
                            (wup.dtype == 0 && (gr % 8) == 0 && (rb % 8) == 0 && rb >= 1024));
        if (dn_ok && up_ok && wdn.dtype != wup.dtype) {
          if (wdn.dtype == 8) {
            static const bool brow_r = !env_zero("QWENOX_BROW_R");
            const bool use_br = brow_r && P >= 3 && P <= 5;
            q8g32_gemv_brow_silu_st(P, use_br, (const int8_t*)wdn.data,
                                    (const __half*)(wdn.data + wdn.rows * wdn.cols),
                                    d_Rhatbf16, d_t320b, wdn.rows, wdn.cols, (uint64_t)rb, g_str);
          } else {
            bf16_gemv_brow_silu_st(P, true, (const uint16_t*)wdn.data, d_Rhatbf16, d_t320b,
                                   wdn.rows, wdn.cols, (uint64_t)rb, g_str);
          }
          if (wup.dtype == 8) {
            q8g32_hc_up_combine_st(P, (const int8_t*)wup.data,
                                   (const __half*)(wup.data + wup.rows * wup.cols),
                                   d_t320b, d_Rhatbf16, d_xb, d_xbf16, (uint64_t)gd, (uint64_t)gr,
                                   g_str);
          } else {
            bf16_hc_up_combine_st(P, (const uint16_t*)wup.data, d_t320b, d_Rhatbf16, d_xb,
                                  d_xbf16, (uint64_t)gd, (uint64_t)gr, g_str);
          }
          xf16_src = d_xb;
          xf16_xs = xf16_K = gd;
          xf16_P = P;
          return;
        }
      }
      if (prefill_fused && gr_bf16 && P >= 1024 && lt_bf16_on(1) &&
          !getenv("QWENOX_GEMM_RB") && !env_zero("QWENOX_HC_FUSE") &&
          ((wdn.rows == 256 && wdn.cols == 8192 && gr == 256) ||
           (wdn.rows == 320 && wdn.cols == 10240 && gr == 320 && P <= 4096))) {
        KP_SUB("hc:dn");
        gemm(wdn, d_Rhatb, d_t320b, P, 0, d_Rhatbf16, d_xbf16b);
        const int n2 = (P * gr) >> 1;
        launch_k_silu_scale_bf16((n2 + 255) / 256, 1, 1, 256, 0, d_xbf16b, 0.25f, n2, g_str);
        KP_SUB_END();
        snprintf(buf, sizeof buf, "%s.input_mix_weight_up.weight", prefix.c_str());
        const WView wup = wview(ckpt.at(buf));
        KP_SUB("hc:up");
        const bool up_ok = hc_up_fused(wup, P, nullptr, nullptr, /*x_ready=*/true);
        KP_SUB_END();
        if (up_ok) {
          xf16_src = d_xb;
          xf16_xs = xf16_K = g_cfg.d;
          xf16_P = P;
          return;
        }
      }
      // Feed the HC up projection directly from the down projection epilogue.
      // Keep the FP32 accumulator through SiLU even with BF16 output enabled.
      if (P >= 8192 && prefill_fused && gr_bf16 && bf16_hc_fuse &&
          !getenv("QWENOX_GEMM_RB") && !getenv("QWENOX_GEMM_NO_K64") &&
          wdn.rows == 320 && wdn.cols == 10240 && gr == 320 && gd == 2560 && br == 4) {
        const uint16_t* wd = gemm_wbf16(wdn);
        const uint16_t* rh = rh_pad ? reinterpret_cast<const uint16_t*>(d_Rhatb) : d_Rhatbf16;
        launch_k_gemm_wmma_v1((unsigned)(((P + 63) / 64) * 2), 1, 1, 128, 0, rh, wd,
                              nullptr, P, rb, gr, 1, nullptr, d_xbf16b, nullptr, nullptr,
                              rb + rh_pad, 0, 0, 0, 0, g_str);
        snprintf(buf, sizeof buf, "%s.input_mix_weight_up.weight", prefix.c_str());
        if (hc_up_fused(wview(ckpt.at(buf)), P, nullptr, nullptr, /*x_ready=*/true, rh_pad)) {
          xf16_src = d_xb;
          xf16_xs = xf16_K = gd;
          xf16_P = P;
          return;
        }
      }
      if (rh_pad) throw std::runtime_error("HC padded mix requires fused 10240 x 320 projections");
      gemm(wdn, d_Rhatb, d_t320b, P, 0,
           gr_bf16 ? d_Rhatbf16 : nullptr);
    }
    const int gr = g_cfg.gr_rank, gd = g_cfg.d, rb = g_cfg.rb(), br = g_cfg.branches;
    launch_k_silu_scale((P * gr + 255) / 256, 1, 1, 256, 0, d_t320b, 0.25f, P * gr, g_str);
    snprintf(buf, sizeof buf, "%s.input_mix_weight_up.weight", prefix.c_str());
    const WView wup = wview(ckpt.at(buf));
    if (norhat) {
      // hc_norhat 与 hc_up_fused 条件逐一对应；仍失败说明 Rhat 未落盘而
      // 后续读者存在——不能静默走旧路（会读 stale Rhat），直接 fatal。
      if (!hc_up_fused(wup, P, d_hcsc, hw)) {
        fprintf(stderr, "hc_norhat: up-fused route fell back with Rhat unwritten\n");
        exit(1);
      }
      xf16_src = d_xb;
      xf16_xs = xf16_K = g_cfg.d;
      xf16_P = P;
      return;
    }
    if (prefill_fused && gr_bf16 && hc_up_fused(wup, P)) {
      xf16_src = d_xb;
      xf16_xs = xf16_K = g_cfg.d;
      xf16_P = P;
      return;
    }
    gemm(wup, d_t320b, d_Gb, P);
    if (prefill_fused) {
      if (gr_bf16) {
        // verify sizes: 4 column slices over P*4 blocks (per-column arithmetic
        // single-thread, unchanged). QWENOX_COMBINE_CS=0 keeps P blocks.
        static const bool comb_cs = !env_zero("QWENOX_COMBINE_CS");
        if (comb_cs && P <= 8)
          launch_k_gr_combine_b_hc_bf16(P, 4, 1, 256, 0, d_Gb, d_Rhatbf16, d_xb, gd, br, P, d_xbf16, gd / 4, g_str);
        else
          launch_k_gr_combine_b_hc_bf16(P, 1, 1, 256, 0, d_Gb, d_Rhatbf16, d_xb, gd, br, P, d_xbf16, gd, g_str);
      } else
        launch_k_gr_combine_b_v1((P * gd + 255) / 256, 1, 1, 256, 0, d_Gb, d_Rhatb, d_xb, gd, br, P, d_xbf16, g_str);
      xf16_src = d_xb;
      xf16_xs = xf16_K = g_cfg.d;
      xf16_P = P;
    } else {
      launch_k_sigmoid_inplace((P * rb + 255) / 256, 1, 1, 256, 0, d_Gb, P * rb, g_str);
      launch_k_gr_combine_b_v2((P * gd + 255) / 256, 1, 1, 256, 0, d_Gb, d_Rhatb, d_xb, gd, br, P, nullptr, g_str);
      if (xf16_src == d_xb) xf16_src = nullptr;
    }
  }

  void gr_read_b(const std::string& prefix, int P) {
    float* hw = ensure_hcnorm(prefix);
    const int gd = g_cfg.d, br = g_cfg.branches;
    if (gr_bf16)
      launch_k_rmsnorm_zc_grouped_bf16(br * P, 1, 1, 1024, 0, (const uint16_t*)d_Rb, hw, d_Rhatbf16, gd, g_cfg.norm_eps, br, nullptr, g_str);
    else if (prefill_fused)
      launch_k_rmsnorm_zc_grouped_v2(br * P, 1, 1, 1024, 0, d_Rb, hw, d_Rhatb, gd, g_cfg.norm_eps, br, d_Rhatbf16, g_str);
    else
      launch_k_rmsnorm_zc_grouped_v1(br * P, 1, 1, 1024, 0, d_Rb, hw, d_Rhatb, gd, g_cfg.norm_eps, br, nullptr, g_str);
    if (xf16_src == d_Rhatb) xf16_src = nullptr;  // d_Rhatb overwritten
    injp_cur = -1;  // new Rhat without inject partials
    gr_mix_b(prefix, P);
  }

  // HC inject fusion (k_gr_scatter_norm_inj_bf16): the scatter+norm that
  // produces a site's Rhat also emits that site's inject projection as
  // per-branch partials, so the later N=4 inject GEMM (which re-read the
  // whole P x 10240 bf16 Rhat, ~0.97 ms at P=8192) is skipped. R / Rhat are
  // bit-identical; w4 differs in summation order only (fp32, err/sum|terms|
  // ~1e-8 vs ~1e-7 for any sequential fp32 dot; tools/injfuse_proto.cu).
  // Opt-out QWENOX_HC_INJ_FUSE=0.
  bool inj_fuse_on() const {
    static const bool on = !env_zero("QWENOX_HC_INJ_FUSE");
    return on && gr_bf16 && prefill_fused && !gr_scat4 && g_cfg.d <= 2560 &&
           g_cfg.branches == 4;
  }
  // Private bf16 copy of a site's inject weight (4 x 4d). gemm_wbf16 dequants
  // quantized weights into the shared d_wbf16 scratch, which later GEMMs
  // overwrite, so quantized ones are copied out once (~80 KB per site).
  const uint16_t* inj_wbf16(const std::string& prefix) {
    auto it = inj_wcache_.find(prefix);
    if (it != inj_wcache_.end()) return it->second;
    char buf[128];
    snprintf(buf, sizeof buf, "%s.block_inject_weight.weight", prefix.c_str());
    const auto* ct = ckpt.find(buf);
    if (!ct) return inj_wcache_[prefix] = nullptr;
    const WView w = wview(*ct);
    if ((uint64_t)w.rows != 4 || (uint64_t)w.cols != (uint64_t)4 * g_cfg.d ||
        !(w.dtype == 0 || w.dtype == 5 || w.dtype == 7 || w.dtype == 8 || w.dtype == 24))
      return inj_wcache_[prefix] = nullptr;
    const uint16_t* src = gemm_wbf16(w);
    uint16_t* dst = (uint16_t*)src;
    if (w.dtype != 0) {
      CK(hipMalloc(&dst, (size_t)w.rows * w.cols * 2));
      CK(hipMemcpyAsync(dst, src, (size_t)w.rows * w.cols * 2,
                        hipMemcpyDeviceToDevice, g_str));
    }
    return inj_wcache_[prefix] = dst;
  }

  // First half of gr_write_b: make d_w4b for prefix (inject partials psum or
  // the N=4 GEMM). Bit-identical to what gr_write_b would compute; injp_cur
  // is left untouched so a non-fused fallback recomputes the same d_w4b.
  void gr_write_prep_b(const std::string& prefix, int P) {
    char buf[128];
    if (injp_cur >= 0 && injp_for == prefix) {
      launch_k_inj_psum((P * 4 + 255) / 256, 1, 1, 256, 0, d_injp[injp_cur], d_w4b, P, g_str);
    } else {
      snprintf(buf, sizeof buf, "%s.block_inject_weight.weight", prefix.c_str());
      gemm(wview(ckpt.at(buf)), d_Rhatb, d_w4b, P, 0,
           gr_bf16 ? d_Rhatbf16 : nullptr);
    }
  }

  void gr_write_b(const std::string& prefix, int P) {
    const bool y16 = yb_bf16_;
    yb_bf16_ = false;
    const bool had_p = injp_cur >= 0 && injp_for == prefix;
    gr_write_prep_b(prefix, P);
    if (had_p) injp_cur = -1;
    if (gr_bf16) {
      if (y16)
        launch_k_gr_write_b_hc_bf16_v1((P * g_cfg.d + 255) / 256, 1, 1, 256, 0, d_w4b, (uint16_t*)d_Rb, (const uint16_t*)d_yb, g_cfg.d, g_cfg.branches, P, g_str);
      else
        launch_k_gr_write_b_hc_bf16_v2((P * g_cfg.d + 255) / 256, 1, 1, 256, 0, d_w4b, (uint16_t*)d_Rb, d_yb, g_cfg.d, g_cfg.branches, P, g_str);
    } else
      launch_k_gr_write_b((P * g_cfg.d + 255) / 256, 1, 1, 256, 0, d_w4b, d_Rb, d_yb, g_cfg.d, g_cfg.branches, P, g_str);
    // 控制向量 hook：mlp 侧写入之后。DF2 tap 在投影之后抓取，与融合写路径
    // （gr_write_read_b 的 kernel 内投影、末尾 capture）保持一致：草稿头的
    // 上下文与目标模型实际续算的残差同源。
    if (const int cl = Cvec::mlp_prefix_layer(prefix); cl >= 0)
      cvec_.apply(cl, d_Rb, P, gr_bf16, g_str);
    df2_hc_capture(prefix, P);
  }

  void gr_write_read_b(const std::string& write_prefix,
                       const std::string& read_prefix, int P) {
    const bool y16 = yb_bf16_;
    yb_bf16_ = false;
    char buf[128];
    // B2-1: the moe reduce already applied this site's write (R is
    // post-write); the scatter below only norms. pfull/pin go unused.
    const bool write_done = !hcw_site_.empty() && hcw_site_ == write_prefix;
    if (write_done) hcw_site_.clear();
    const bool have_p = injp_cur >= 0 && injp_for == write_prefix;
    if (!have_p && !write_done) {
      snprintf(buf, sizeof buf, "%s.block_inject_weight.weight",
               write_prefix.c_str());
      gemm(wview(ckpt.at(buf)), d_Rhatb, d_w4b, P, 0,
           gr_bf16 ? d_Rhatbf16 : nullptr);
    }
    float* hw = ensure_hcnorm(read_prefix);
    // 控制向量（33_cvec.inc）：mlp 站的融合写在这里，投影折进 kernel（写与 norm
    // 之间），所以融合写可以保持开启。attn 站不投影。
    const int cvec_l = Cvec::mlp_prefix_layer(write_prefix);
    const bool cvec_p = cvec_.in_range(cvec_l);
    const float* cdir = cvec_p ? cvec_.dir(cvec_l) : nullptr;
    const float csc = cvec_p ? cvec_.s(cvec_l) : 0.f;
    const uint16_t* wn = inj_fuse_on() ? inj_wbf16(read_prefix) : nullptr;
    if (!wn && write_done)  // R is already post-write; a writing scatter would double-apply
      throw std::runtime_error("gr_write_read_b: fused HC write but read site can't fuse");
    if (!wn && have_p && !write_done)  // partials exist but this site can't fuse (defensive)
      launch_k_inj_psum((P * 4 + 255) / 256, 1, 1, 256, 0, d_injp[injp_cur], d_w4b, P, g_str);
    int rh_pad = 0;
    if (wn) {
      static bool said = false;
      if (!said) { said = true; fprintf(stderr, "[hc-inj-fuse] on (inject GEMM folded into scatter_norm)\n"); }
      const int nxt = injp_cur == 0 ? 1 : 0;  // pin != pout
      const float* pfull = (have_p || write_done) ? nullptr : d_w4b;
      const float* pin = (have_p && !write_done) ? d_injp[injp_cur] : nullptr;
      const float* y = write_done ? nullptr : d_yb;
      // B2-2: Rhat 不落盘，scatter 只写 P×4 inv scales（gr_read_b 站除外——
      // 那里的 Rhat 还要喂后续 inject GEMM，维持旧路，见 gr_read_b）。
      const bool nr = hc_norhat(P);
      if (vhc_q8_d2048_on_ && prefill_fused && gr_bf16 && !write_done && !cvec_p && !nr &&
          P >= 1 && P <= 8 && P <= gemvmr_maxp() && g_cfg.d == 2048 && g_cfg.gr_rank == 256 &&
          ((((uintptr_t)d_Rhatbf16 | (uintptr_t)d_xb | (uintptr_t)d_xbf16) & 15) == 0)) {
        char b_dn[160], b_up[160];
        snprintf(b_dn, sizeof b_dn, "%s.input_mix_weight_down.weight", read_prefix.c_str());
        const Tensor* td = ckpt.find(b_dn);
        snprintf(b_up, sizeof b_up, "%s.input_mix_weight_up.weight", read_prefix.c_str());
        const Tensor* tu = ckpt.find(b_up);
        if (td && tu && td->dtype == 8 && tu->dtype == 8) {
          const WView dn = wview(*td), up = wview(*tu);
          if (dn.rows == 256 && dn.cols == 8192 && up.rows == 8192 && up.cols == 256) {
            launch_k_vhc_q8_d2048_fused(true, P, pfull, pin, (uint16_t*)d_Rb, y, hw, wn,
                                        d_injp[nxt], g_cfg.norm_eps, dn.data, up.data, d_Rhatbf16,
                                        d_t320b, vhc_bar_, d_xb, d_xbf16, g_str);
            injp_cur = nxt;
            injp_for = read_prefix;
            xf16_src = d_xb;
            xf16_xs = xf16_K = g_cfg.d;
            xf16_P = P;
            df2_hc_capture(read_prefix, P);
            df2_hc_capture(write_prefix, P);
            return;
          }
        }
      }
      if (vhc_fused_on_ && prefill_fused && gr_bf16 && !write_done && !cvec_p && !nr &&
          P >= 1 && P <= 16 && P <= gemvmr_maxp() &&
          ((((uintptr_t)d_Rhatbf16 | (uintptr_t)d_xb | (uintptr_t)d_xbf16) & 15) == 0)) {
        char b_dn[160], b_up[160];
        snprintf(b_dn, sizeof b_dn, "%s.input_mix_weight_down.weight", read_prefix.c_str());
        const Tensor* td = ckpt.find(b_dn);
        snprintf(b_up, sizeof b_up, "%s.input_mix_weight_up.weight", read_prefix.c_str());
        const Tensor* tu = ckpt.find(b_up);
        if (td && tu && td->dtype == 24 && tu->dtype == 24) {
          const WView dn = wview(*td), up = wview(*tu);
          if (dn.rows == 320 && dn.cols == 10240 && up.rows == 10240 && up.cols == 320) {
            if (P <= 4) {
              launch_k_vhc_fused_v3(80, 1, 1, 256, 0, pfull, pin, (uint16_t*)d_Rb, y, hw, wn, d_injp[nxt], g_cfg.norm_eps, dn.data, (int)dn.scale_stride, up.data, (int)up.scale_stride, d_Rhatbf16, vhc_part_, d_t320b, vhc_cnt_, vhc_bar_, P, d_xb, d_xbf16, g_str);
            } else {
              launch_k_vhc_fused_v4(80, 1, 1, 256, 0, pfull, pin, (uint16_t*)d_Rb, y, hw, wn, d_injp[nxt], g_cfg.norm_eps, dn.data, (int)dn.scale_stride, up.data, (int)up.scale_stride, d_Rhatbf16, vhc_part_, d_t320b, vhc_cnt_, vhc_bar_, P, d_xb, d_xbf16, g_str);
            }
            injp_cur = nxt;
            injp_for = read_prefix;
            xf16_src = d_xb;
            xf16_xs = xf16_K = g_cfg.d;
            xf16_P = P;
            df2_hc_capture(read_prefix, P);
            df2_hc_capture(write_prefix, P);
            return;
          }
        }
      }
      static const bool vhc_2k_on = !env_zero("QWENOX_VHC_2K");
      if (vhc_2k_on && vhc_on_ && !hc_q4_on() && prefill_fused && gr_bf16 && !write_done &&
          !cvec_p && !nr && !y16 && P >= 1 && P <= 48 && P <= gemvmr_maxp() &&
          ((((uintptr_t)d_Rhatbf16 | (uintptr_t)d_xb | (uintptr_t)d_xbf16) & 15) == 0)) {
        char b_dn[160], b_up[160];
        snprintf(b_dn, sizeof b_dn, "%s.input_mix_weight_down.weight", read_prefix.c_str());
        const Tensor* td = ckpt.find(b_dn);
        snprintf(b_up, sizeof b_up, "%s.input_mix_weight_up.weight", read_prefix.c_str());
        const Tensor* tu = ckpt.find(b_up);
        if (td && tu && ((td->dtype == 7 && tu->dtype == 7) ||
                         (P <= 8 && ((td->dtype == 24 && tu->dtype == 24) ||
                                     (td->dtype == 8 && tu->dtype == 8))))) {
          const WView dn = wview(*td), up = wview(*tu);
          static const bool vhc_mp_on = !env_zero("QWENOX_VHC_MP");
          if (td->dtype == 7 && g_cfg.d == 2048 && dn.rows == 256 && dn.cols == 8192 &&
              up.rows == 8192 && up.cols == 256 && (!vhc_mp_on || P <= 14)) {
            launch_k_vhc_q8g64_d2048_2k(true, P, pfull, pin, (uint16_t*)d_Rb, y, hw, wn,
                                        d_injp[nxt], g_cfg.norm_eps, dn.data, up.data, d_Rhatbf16,
                                        vhc_part_, d_t320b, vhc_cnt_, d_xb, d_xbf16, g_str, vhc_mp_on);
            injp_cur = nxt;
            injp_for = read_prefix;
            xf16_src = d_xb;
            xf16_xs = xf16_K = g_cfg.d;
            xf16_P = P;
            df2_hc_capture(read_prefix, P);
            df2_hc_capture(write_prefix, P);
            return;
          }
          if (dn.rows == 320 && dn.cols == 10240 && up.rows == 10240 && up.cols == 320) {
            if (td->dtype == 7) {
              launch_k_vhc_q8g64_d2560_2k(true, P, pfull, pin, (uint16_t*)d_Rb, y, hw, wn,
                                          d_injp[nxt], g_cfg.norm_eps, dn.data, up.data, d_Rhatbf16,
                                          vhc_part_, d_t320b, vhc_cnt_, d_xb, d_xbf16, g_str);
            } else if (td->dtype == 8) {
              launch_k_vhc_q8_d2560_2k(true, P, pfull, pin, (uint16_t*)d_Rb, y, hw, wn,
                                       d_injp[nxt], g_cfg.norm_eps, dn.data, up.data, d_Rhatbf16,
                                       vhc_part_, d_t320b, vhc_cnt_, d_xb, d_xbf16, g_str);
            } else {
              launch_k_vhc_q6_d2560_2k(true, P, pfull, pin, (uint16_t*)d_Rb, y, hw, wn,
                                       d_injp[nxt], g_cfg.norm_eps, dn.data, (int)dn.scale_stride,
                                       up.data, (int)up.scale_stride, d_Rhatbf16, vhc_part_,
                                       d_t320b, vhc_cnt_, d_xb, d_xbf16, g_str);
            }
            injp_cur = nxt;
            injp_for = read_prefix;
            xf16_src = d_xb;
            xf16_xs = xf16_K = g_cfg.d;
            xf16_P = P;
            df2_hc_capture(read_prefix, P);
            df2_hc_capture(write_prefix, P);
            return;
          }
        }
      }
      uint16_t* const rh = nr ? nullptr : d_Rhatbf16;
      float* const sc = nr ? d_hcsc : nullptr;
      // Verify sizes (P<=8): 1 token/block -> 4P blocks instead of 4*ceil(P/4).
      // Per-(t,b) arithmetic is T-invariant (proto: R/Rhat bit-identical), the
      // 4-token serial loop was pure latency at 4 blocks. QWENOX_SCAT_T1=0: T=4.
      // cvec 时把 T=1 放到会合 verify 的上限（多槽 kVSnapRows = 48）：T=4 会把
      // 投影归约按 token 串行，多路 decode 只在这条路上变慢。逐 (t,b) 仍逐 bit 相同。
      static const bool scat_t1 = !env_zero("QWENOX_SCAT_T1");
      const bool cvec_t1 = cvec_p && scat_t1 && !write_done && P <= 48;
      if (cvec_t1)
        launch_k_gr_scatter_norm_inj_bf16_v1(4 * P, 1, 1, 256, 0, pfull, pin, (uint16_t*)d_Rb, y, hw, rh, wn, d_injp[nxt], g_cfg.d, P, g_cfg.norm_eps, sc, cdir, csc, g_str);
      else if (scat_t1 && P <= 48 && !write_done && !y16)
        launch_k_gr_scatter_norm_inj_bf16_v2(4 * P, 1, 1, 256, 0, pfull, pin, (uint16_t*)d_Rb, y, hw, rh, wn, d_injp[nxt], g_cfg.d, P, g_cfg.norm_eps, sc, nullptr, 0.f, g_str);
      else if (write_done && cvec_p)
        launch_k_gr_scatter_norm_inj_bf16_v3(4 * ((P + 3) / 4), 1, 1, 256, 0, nullptr, nullptr, (uint16_t*)d_Rb, (const float*)nullptr, hw, rh, wn, d_injp[nxt], g_cfg.d, P, g_cfg.norm_eps, sc, cdir, csc, g_str);
      else if (write_done)
        launch_k_gr_scatter_norm_inj_bf16_v4(4 * ((P + 3) / 4), 1, 1, 256, 0, nullptr, nullptr, (uint16_t*)d_Rb, (const float*)nullptr, hw, rh, wn, d_injp[nxt], g_cfg.d, P, g_cfg.norm_eps, sc, nullptr, 0.f, g_str);
      else if (cvec_p) {
        if (y16)
          launch_k_gr_scatter_norm_inj_bf16_v5(4 * ((P + 3) / 4), 1, 1, 256, 0, pfull, pin, (uint16_t*)d_Rb, (const uint16_t*)y, hw, rh, wn, d_injp[nxt], g_cfg.d, P, g_cfg.norm_eps, sc, cdir, csc, g_str);
        else
          launch_k_gr_scatter_norm_inj_bf16_v6(4 * ((P + 3) / 4), 1, 1, 256, 0, pfull, pin, (uint16_t*)d_Rb, y, hw, rh, wn, d_injp[nxt], g_cfg.d, P, g_cfg.norm_eps, sc, cdir, csc, g_str);
      } else {
        static const bool scat_vec = !env_zero("QWENOX_SCAT_VEC");
        KP_SUB("hc:scat");
        if (scat_vec && (g_cfg.d == 2560 || g_cfg.d == 2048) && P >= 1024) {
          if (g_cfg.d == 2560) {
            if (y16) {
              // Injection partials are already saved. Only HC down/up consume
              // this Rhat, so reuse the idle FP32 buffer for padded BF16 rows.
              if (!nr && d_Rb != d_Rhatb && g_cfg.gr_rank == 320 && pad_oproj(P) &&
                  !getenv("QWENOX_GEMM_NO_K64") && !env_zero("QWENOX_HC_FUSE"))
                rh_pad = kOprojPad;
              uint16_t* dst = rh_pad ? reinterpret_cast<uint16_t*>(d_Rhatb) : rh;
              launch_k_gr_scatter_norm_inj_bf16_v2_v1(4 * ((P + 1) / 2), 1, 1, 256, 0, pfull,
                  pin, (uint16_t*)d_Rb, (const uint16_t*)y, hw, dst, wn, d_injp[nxt], g_cfg.d,
                  P, g_cfg.norm_eps, sc, g_str, rh_pad);
            } else
              launch_k_gr_scatter_norm_inj_bf16_v2_v2(4 * ((P + 7) / 8), 1, 1, 256, 0, pfull, pin, (uint16_t*)d_Rb, y, hw, rh, wn, d_injp[nxt], g_cfg.d, P, g_cfg.norm_eps, sc, g_str);
          } else {
            if (y16)
              launch_k_gr_scatter_norm_inj_bf16_v2_d2048_v1(4 * ((P + 7) / 8), 1, 1, 256, 0, pfull, pin, (uint16_t*)d_Rb, (const uint16_t*)y, hw, rh, wn, d_injp[nxt], g_cfg.d, P, g_cfg.norm_eps, sc, g_str);
            else
              launch_k_gr_scatter_norm_inj_bf16_v2_d2048_v2(4 * ((P + 7) / 8), 1, 1, 256, 0, pfull, pin, (uint16_t*)d_Rb, y, hw, rh, wn, d_injp[nxt], g_cfg.d, P, g_cfg.norm_eps, sc, g_str);
          }
        } else if (y16)
          launch_k_gr_scatter_norm_inj_bf16_v7(4 * ((P + 3) / 4), 1, 1, 256, 0, pfull, pin, (uint16_t*)d_Rb, (const uint16_t*)y, hw, rh, wn, d_injp[nxt], g_cfg.d, P, g_cfg.norm_eps, sc, nullptr, 0.f, g_str);
        else
          launch_k_gr_scatter_norm_inj_bf16_v8(4 * ((P + 3) / 4), 1, 1, 256, 0, pfull, pin, (uint16_t*)d_Rb, y, hw, rh, wn, d_injp[nxt], g_cfg.d, P, g_cfg.norm_eps, sc, nullptr, 0.f, g_str);
        KP_SUB_END();
      }
      injp_cur = nxt;
      injp_for = read_prefix;
    } else if (gr_bf16)
      if (gr_scat4 && g_cfg.d <= 2560)
        launch_k_gr_scatter_norm_b_hc_bf16_f4(P, 1, 1, 256, 0, d_w4b, (uint16_t*)d_Rb, d_yb, hw, d_Rhatbf16, g_cfg.d, g_cfg.branches, P, g_cfg.norm_eps, cdir, csc, g_str);
      else
        launch_k_gr_scatter_norm_b_hc_bf16(4 * P, 1, 1, 256, 0, d_w4b, (uint16_t*)d_Rb, d_yb, hw, d_Rhatbf16, g_cfg.d, g_cfg.branches, P, g_cfg.norm_eps, cdir, csc, g_str);
    else if (prefill_fused)
      launch_k_gr_scatter_norm_b_v1(4 * P, 1, 1, 1024, 0, d_w4b, d_Rb, d_yb, hw, d_Rhatb, g_cfg.d, g_cfg.branches, P, g_cfg.norm_eps, d_Rhatbf16, cdir, csc, g_str);
    else
      launch_k_gr_scatter_norm_b_v2(4 * P, 1, 1, 1024, 0, d_w4b, d_Rb, d_yb, hw, d_Rhatb, g_cfg.d, g_cfg.branches, P, g_cfg.norm_eps, nullptr, cdir, csc, g_str);
    if (!wn) injp_cur = -1;
    if (xf16_src == d_Rhatb) xf16_src = nullptr;
    gr_mix_b(read_prefix, P, hw, wn && hc_norhat(P), rh_pad);
    df2_hc_capture(write_prefix, P);
  }

  // GDN: projections batched. Chunked path: conv/l2norm/gates batched, then
  // k_gdn_chunk (chunk=64, fp32) advances S and writes all outputs at once.
  // QWENOX_GDN_LOOP=1 falls back to the per-token recurrence loop.
  // GDN in/out projections over P rows starting at the given workspace rows.
  // Row-invariant gemv (ktest ri_*): a row's result does not depend on P, so
  // one R-row call equals per-segment calls bit for bit.
  bool gdn_proj_in_b(int l, int P, float* xb, float* qkvb, float* g48b,
                     float* beta48b, float* zb, bool skip_ab = false,
                     bool bf16_io = false, float* ab_merged = nullptr) {
    char buf[128];
    KP_SUB("gdn:proj");
    if (!bf16_io) hess_acc_l(l, "attn_in", xb, P, g_cfg.d);
    int npu_z_nr = 0;  // M3：NPU 覆盖的 z 行数（0 = 全 GPU）
#ifdef QWENOX_NPU
    npu_z_nr = npu_z_submit(l, P, xb);  // 先提交，NPU 与下面三个 GEMM 重叠
#endif
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_qkv.weight", l);
    const WView wqkv = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_z.weight", l);
    const WView wz = wview(ckpt.at(buf));
    static const bool q8_fuse = !env_zero("QWENOX_Q8_FUSE");
    if (q8_fuse && !bf16_io && npu_z_nr == 0 && P >= 1 && P <= 8 &&
        wqkv.dtype == 25 && wz.dtype == 25 && wqkv.cols == (uint64_t)g_cfg.d &&
        wz.cols == (uint64_t)g_cfg.d && (g_cfg.d & 127) == 0 &&
        ((((uintptr_t)xb | (uintptr_t)qkvb | (uintptr_t)zb) & 15) == 0)) {
      Q8G4Mat4 m{};
      m.w[0] = wqkv.data;
      m.y[0] = qkvb;
      m.rows[0] = wqkv.rows;
      m.w[1] = wz.data;
      m.y[1] = zb;
      m.rows[1] = wz.rows;
      m.n = 2;
      bool ab_fused = skip_ab;
      WView wa{}, wb{};
      if (!skip_ab) {
        snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_a.weight", l);
        wa = wview(ckpt.at(buf));
        snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_b.weight", l);
        wb = wview(ckpt.at(buf));
        if (wa.dtype == 25 && wb.dtype == 25 && wa.cols == (uint64_t)g_cfg.d &&
            wb.cols == (uint64_t)g_cfg.d &&
            ((((uintptr_t)g48b | (uintptr_t)beta48b) & 15) == 0)) {
          m.w[2] = wa.data;
          m.y[2] = g48b;
          m.rows[2] = wa.rows;
          m.w[3] = wb.data;
          m.y[3] = beta48b;
          m.rows[3] = wb.rows;
          m.n = 4;
          ab_fused = true;
        }
      }
      if (q8g32_g4_wmma_fused4_st(P, false, m, (const void*)xb, (uint64_t)g_cfg.d,
                                  (uint64_t)g_cfg.d, g_str)) {
        if (!ab_fused) {
          gemm(wa, xb, g48b, P);
          gemm(wb, xb, beta48b, P);
        }
        KP_SUB_END();
        return false;
      }
    }
    if (q8_fuse && !bf16_io && npu_z_nr == 0 && P >= 1 && P <= 8 &&
        wqkv.dtype == 8 && wz.dtype == 8 && wqkv.cols == (uint64_t)g_cfg.d &&
        wz.cols == (uint64_t)g_cfg.d && (g_cfg.d % 32) == 0 &&
        ((((uintptr_t)xb | (uintptr_t)qkvb | (uintptr_t)zb) & 15) == 0)) {
      Q8Mat4 m{};
      m.q[0] = (const int8_t*)wqkv.data;
      m.s[0] = (const __half*)(wqkv.data + wqkv.rows * wqkv.cols);
      m.y[0] = qkvb;
      m.rows[0] = wqkv.rows;
      m.q[1] = (const int8_t*)wz.data;
      m.s[1] = (const __half*)(wz.data + wz.rows * wz.cols);
      m.y[1] = zb;
      m.rows[1] = wz.rows;
      m.n = 2;
      bool ab_fused = skip_ab;
      WView wa{}, wb{};
      if (!skip_ab) {
        snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_a.weight", l);
        wa = wview(ckpt.at(buf));
        snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_b.weight", l);
        wb = wview(ckpt.at(buf));
        if (wa.dtype == 8 && wb.dtype == 8 && wa.cols == (uint64_t)g_cfg.d &&
            wb.cols == (uint64_t)g_cfg.d &&
            ((((uintptr_t)g48b | (uintptr_t)beta48b) & 15) == 0)) {
          m.q[2] = (const int8_t*)wa.data;
          m.s[2] = (const __half*)(wa.data + wa.rows * wa.cols);
          m.y[2] = g48b;
          m.rows[2] = wa.rows;
          m.q[3] = (const int8_t*)wb.data;
          m.s[3] = (const __half*)(wb.data + wb.rows * wb.cols);
          m.y[3] = beta48b;
          m.rows[3] = wb.rows;
          m.n = 4;
          ab_fused = true;
        }
      }
      if (!dense_wmma_q8_on() || (g_cfg.d >= 256 && (g_cfg.d & (g_cfg.d - 1)) == 0)) {
        const int lpr = (g_cfg.d >= 4096 || (g_cfg.d >= 2048 && g_cfg.d % 1024 == 0)) ? 32 : 16;
        q8g32_gemv_fused4_st(P, false, lpr, m, (const void*)xb, (uint64_t)g_cfg.d,
                             (uint64_t)g_cfg.d, g_str);
        if (!ab_fused) {
          gemm(wa, xb, g48b, P);
          gemm(wb, xb, beta48b, P);
        }
        KP_SUB_END();
        return false;
      }
    }
    static const bool ht_proj_fuse = !env_zero("QWENOX_HT_PROJ_FUSE");
    bool qkv_z_fused = false;
    if (ht_proj_fuse && !bf16_io && npu_z_nr == 0 && !getenv("QWENOX_NO_GEMVMR") &&
        P >= 2 && P <= gemvmr_maxp() && is_ht_dtype(wqkv.dtype) && wz.dtype == wqkv.dtype &&
        wqkv.cols == (uint64_t)g_cfg.d && wz.cols == (uint64_t)g_cfg.d) {
      const int minp = (wqkv.dtype == 26 || wqkv.dtype == 27) ? ht4_wmma_minp() : 1;
      if (P <= 4 && (!dense_wmma_on() || P < minp)) {
        const WView ws[2] = {wqkv, wz};
        float* const ys[2] = {qkvb, zb};
        qkv_z_fused = ht_gemv_multi_p(ws, ys, 2, xb, P);
      } else if (dense_wmma_on() && P >= minp && P <= kHtWmmaMaxP) {
        qkv_z_fused = ht_wmma_pair(wqkv, wz, xb, false, (uint64_t)g_cfg.d, qkvb, zb, wqkv.rows, P,
                                   wz.rows);
      }
    }
    if (!qkv_z_fused)
      gemm(wqkv, xb, qkvb, P, 0, nullptr, bf16_io ? (uint16_t*)qkvb : nullptr);
    bool ab_is_merged = false;
    if (!skip_ab) {
      snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_a.weight", l);
      const WView wa = wview(ckpt.at(buf));
      snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_b.weight", l);
      const WView wb = wview(ckpt.at(buf));
      static const bool ab_merge_on = !env_zero("QWENOX_GDN_AB_MERGE");
      if (ab_merge_on && ab_merged && P >= 1024 && !getenv("QWENOX_GEMM_RB") &&
          wa.rows == wb.rows && wa.cols == wb.cols && wa.dtype == wb.dtype &&
          wa.rows * wa.cols * 4 <= ((size_t)64 << 20)) {
        const size_t half = (size_t)wa.rows * wa.cols;
        const uint16_t* ap = (wa.dtype == 0) ? nullptr : dpf_lookup(wa);
        if (ap && dpf_lookup(wb) == ap + half) {
          wpre_override_ = ap;
        } else if (wa.dtype == 0) {
          CK(hipMemcpyAsync(d_wbf16, wa.data, half * 2, hipMemcpyDeviceToDevice, g_str));
          CK(hipMemcpyAsync(d_wbf16 + half, wb.data, half * 2, hipMemcpyDeviceToDevice, g_str));
          wpre_override_ = d_wbf16;
        } else {
          KP_SUB("ht_deq");
          dpf_deq(wa, d_wbf16, g_str);
          dpf_deq(wb, d_wbf16 + half, g_str);
          KP_SUB_END();
          wpre_override_ = d_wbf16;
        }
        WView m = wa;
        m.rows = 2 * wa.rows;
        gemm(m, xb, ab_merged, P);
        wpre_override_ = nullptr;
        ab_is_merged = true;
      } else {
        gemm(wa, xb, g48b, P);
        gemm(wb, xb, beta48b, P);
      }
    }
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_z.weight", l);
#ifdef QWENOX_NPU
    if (npu_z_nr > 0) {
      if (P > npu_z_nr)  // NPU 固定算满 4096 行，剩余行 GPU 补（GEMM 行独立）
        gemm(wview(ckpt.at(buf)), xb + (size_t)npu_z_nr * 2560,
             zb + (size_t)npu_z_nr * 6144, P - npu_z_nr);
      npu_pend_z_l_ = l;  // 收尾推迟到 conv+scan 之后（zb 首个消费点前）
      npu_pend_z_P_ = P;
    } else
#endif
    if (!qkv_z_fused)
      gemm(wview(ckpt.at(buf)), xb, zb, P, 0, nullptr, bf16_io ? (uint16_t*)zb : nullptr);
    KP_SUB_END();
    return ab_is_merged;
  }
  void gdn_proj_out_b(int l, int P, float* convb, float* yb, uint16_t* xbf16b,
                      bool padded = false) {
    char buf[128];
    KP_SUB("gdn:oproj");
    if (xbf16b) hess_acc_bf16_l(l, "attn_out", xbf16b, P, g_cfg.gdn_v());
    else hess_acc_l(l, "attn_out", convb + 4096, P, g_cfg.gdn_v(), g_cfg.gdn_nqkv());
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.out_proj.weight", l);
    const bool direct_yb16 = P >= 1024 && lt_bf16_on(1) && gr_bf16 && inj_fuse_on() &&
                             yb == d_yb && !getenv("QWENOX_GEMM_RB");
    const WView w = wview(ckpt.at(buf));
    if (padded)
      gemm_lt_bf16_run(gemm_wbf16(w), xbf16b, (uint16_t*)yb, w.rows, w.cols, P, 0, true);
    else
      gemm(w, convb + 4096, yb, P, g_cfg.gdn_nqkv() /*row stride*/,
           xbf16b, direct_yb16 ? (uint16_t*)yb : nullptr);
    if (direct_yb16) yb_bf16_ = true;
    KP_SUB_END();
  }
  // Batched-verify GDN state ops for all segments of one layer: the same
  // kernel sequence gdn_b(state_only) runs per segment on the spec-verify
  // path (conv+l2n, conv snap, conv update, gates, S snap, k_gdn_verify,
  // gated norm), each as ONE launch over all segments (blockIdx picks the
  // segment; bodies shared with the per-segment kernels -> bit-identical).
  // Returns false (caller runs the per-segment loop) unless every segment is
  // on that path. Projections are the caller's (gdn_proj_in_b/out_b).
  bool gdn_vpre_ok(int l, int P, bool vseg = false) const {
    static const bool on = !env_zero("QWENOX_GDN_VPRE");
    if (!on || !gdnf_on_ || gdn_loop || P < 1 || P > 64) return false;
    char ba[128], bb[128];
    snprintf(ba, sizeof ba, "layers.%d.linear_attn.in_proj_a.weight", l);
    snprintf(bb, sizeof bb, "layers.%d.linear_attn.in_proj_b.weight", l);
    const Tensor *ta = ckpt.find(ba), *tb = ckpt.find(bb);
    if (!ta || !tb) return false;
    const WView aw = wview(*ta), bw = wview(*tb);
    if (gdnf_ok(aw, bw) && aw.cols == 2560) return true;
    if (vseg && gdnf_bf16_ok(aw, bw)) return true;
    return !vseg && !vseg_multi() && P <= 8 && (gdnf_bf16_ok(aw, bw) || gdnf_q4cp_ok(aw, bw));
  }
  bool gdn_state_vseg(int l, int gi, const int* Ps, const int* sl,
                      const int* voffs, int nseg, int R, bool fused_ab = false) {
    static const bool off = env_zero("QWENOX_VSEG_GDN_BATCH");
    static const bool convl2 = !env_zero("QWENOX_GDN_CONVL2");
    if (off || gdn_loop || !convl2 || ngram_legacy_gdn || nseg < 2 || R > 64)
      return false;
    const int ngdn = g_cfg.layers - g_cfg.layers / 4;
    GdnVSegs sg{};
    sg.n = nseg;
    for (int s = 0; s < nseg; s++) {
      const int t = sl[s];
      if (!slot_spec_snap(t) || slot_ngram_verify_active(t) || slot_cut_r_(t) ||
          Ps[s] > 65)
        return false;
      const int vrow0 = slot_vsnap_row0_(t);
      const int hv = g_cfg.gdn_hv, nqkv = g_cfg.gdn_nqkv(), gv = g_cfg.gdn_v();
      const int nqkv_blk = (nqkv + 1023) / 1024;
      GdnVSeg& g = sg.s[s];
      g.convst = slot_d_convst(t) + (size_t)gi * 3 * nqkv;
      g.S = slot_d_S(t) + (size_t)gi * hv * 128 * 128;
      g.csnap = d_csnap + ((size_t)vrow0 * ngdn + gi) * 3 * nqkv;
      g.r0 = voffs[s];
      g.P = Ps[s];
      for (int r = 0; r < Ps[s]; r++) sg.rowseg[voffs[s] + r] = (signed char)s;
    }
    const int hv = g_cfg.gdn_hv, nqkv = g_cfg.gdn_nqkv(), gv = g_cfg.gdn_v();
    const size_t grow_f = (size_t)g_cfg.gdn_row_f();
    const int nqkv_blk = (nqkv + 1023) / 1024;
    const float* cw = d_convw + (size_t)gi * nqkv * 4;
    const float* Alog = d_Alog + (size_t)gi * hv;
    const float* dtb = d_dtbias + (size_t)gi * hv;
    const float* gnw = d_gdnnorm + (size_t)gi * 128;
    const float qscale = 1.f / sqrtf(128.f);
    KP_SUB("gdn:conv");
    if (fused_ab) {
      char ba[128], bb[128];
      snprintf(ba, sizeof ba, "layers.%d.linear_attn.in_proj_a.weight", l);
      snprintf(bb, sizeof bb, "layers.%d.linear_attn.in_proj_b.weight", l);
      const WView aw = wview(ckpt.at(ba)), bw = wview(ckpt.at(bb));
      if (aw.dtype == 0) {
        launch_k_gdnf_bf16_vseg_pre(nqkv, hv, d_qkvb, cw, d_convb, sg, (size_t)ngdn * 3 * nqkv,
                                    d_grow + (size_t)gi * grow_f, (size_t)ngdn * grow_f, qscale,
                                    (const uint16_t*)aw.data, (const uint16_t*)bw.data, d_xb,
                                    (int)aw.cols, d_g48b, d_beta48b, Alog, dtb, R, g_str);
      } else {
        launch_k_gdnf_vseg_pre((unsigned)(nseg * 40 + R * 3), 1, 1, 256, 0, d_qkvb, cw, d_convb, sg, (size_t)ngdn * 3 * nqkv, d_grow + (size_t)gi * grow_f, (size_t)ngdn * grow_f, qscale, aw.data + 64, aw.data + 64 + aw.rows * aw.cols / 2, (const float*)aw.data, aw.scale_stride, bw.data + 64, bw.data + 64 + bw.rows * bw.cols / 2, (const float*)bw.data, bw.scale_stride, d_xb, (int)aw.cols, d_g48b, d_beta48b, Alog, dtb, R, g_str);
      }
      KP_SUB_END();
    } else {
      launch_k_gdn_conv_l2n_vseg(nqkv_blk, (unsigned)R, 1, 256, 0, d_qkvb, cw, d_convb, sg, nqkv, 16, qscale, g_str);
      launch_k_convst_snap_vseg((unsigned)R, 1, 1, 512, 0, d_qkvb, sg, nqkv, (size_t)ngdn * 3 * nqkv, g_str);
      launch_k_convst_update_vseg((nqkv + 255) / 256, (unsigned)nseg, 1, 256, 0, d_qkvb, sg, nqkv, g_str);
      launch_k_gdn_gates((unsigned)R, 1, 1, 64, 0, d_g48b, d_beta48b, Alog, dtb, d_g48b, d_beta48b, hv, hv, g_str);
      KP_SUB_END();
      // replay inputs of every row (batch row r -> d_grow row r: segment s's
      // vsnap_row0_ == its batch offset), then the read-only verify
      launch_k_gdn_rowsave((unsigned)R, 1, 1, 256, 0, d_convb, d_g48b, d_beta48b, d_grow + (size_t)gi * grow_f, (size_t)ngdn * grow_f, R, g_str, hv);
    }
    KP_SUB("gdn:scan");
    launch_k_gdn_verify_vseg(hv, (unsigned)nseg, 1, 512, 0, d_convb, d_g48b, d_beta48b, sg, nqkv, g_str);
    KP_SUB_END();
#ifdef QWENOX_NPU
    npu_z_pend_finish(l, R, d_xb, d_zb);  // M3：合批 verify 路径同样收尾
#endif
    KP_SUB("gdn:norm");
    launch_k_gdn_gatednorm_b_v1(hv, (unsigned)((R + 31) / 32), 1, 128, 0, d_convb + 4096, d_zb, gnw, nullptr, g_cfg.norm_eps, nqkv, gv, d_xbf16b, R, g_str);
    KP_SUB_END();
    return true;
  }
  // state_only (batched verify): the caller runs the in/out projections over
  // all R rows at once (gdn_proj_in_b / gdn_proj_out_b); this call does only
  // the segment's conv/gates/scan/gatednorm on its slot's state.
  void gdn_b(int l, int gi, int P, int slot = -1, int r0 = 0,
             bool state_only = false) {
    char buf[128];
    // D2-S1c: slot >= 0 runs the segment on that slot's state (accessors
    // resolve bound_ back to the members); r0 shifts the batch-row bases of
    // the [BP] workspaces. slot == -1 && r0 == 0 is the old call, unchanged.
    const int bs = slot < 0 ? bound_ : slot;
    const int gd = g_cfg.d, nqkv = g_cfg.gdn_nqkv(), hv = g_cfg.gdn_hv, gv = g_cfg.gdn_v();
    const int nqkv_blk = (nqkv + 1023) / 1024;
    float* const xb = d_xb + (size_t)r0 * gd;
    float* const qkvb = d_qkvb + (size_t)r0 * nqkv;
    float* const g48b = d_g48b + (size_t)r0 * hv;
    float* const beta48b = d_beta48b + (size_t)r0 * hv;
    float* const zb = d_zb + (size_t)r0 * gv;
    float* const convb = d_convb + (size_t)r0 * nqkv;
    float* const yb = d_yb + (size_t)r0 * gd;
    uint16_t* const xbf16b = d_xbf16b + (size_t)r0 * gv;
    const bool usnap = slot_spec_snap(bs);
    const bool ung = slot_ngram_verify_active(bs);
    const int vrow0 = slot_vsnap_row0_(bs);
    const int cutr = slot_cut_r_(bs);
    const bool vpre = !state_only && usnap && !cutr && P <= 16 && gdn_vpre_ok(l, P);
    static const bool convl2_env = !env_zero("QWENOX_GDN_CONVL2");
    static const bool conv_f16_env = !env_zero("QWENOX_GDN_CONV_F16");
    const bool gdn_bf16_io = !state_only && !gdn_loop && !usnap && !vpre && convl2_env &&
                             P >= 1024 && P <= 65535 && lt_bf16_on();
    const bool gdn_conv_f16 = conv_f16_env && gdn_bf16_io && gdn_fused && !gdn_nosplit && !ung;
    float* const ab_buf = (!state_only && !gdn_loop && r0 == 0) ? d_guvb : nullptr;
    const bool ab_merged = !state_only && gdn_proj_in_b(l, P, xb, qkvb, g48b, beta48b, zb, vpre, gdn_bf16_io, ab_buf);
    float* convst = slot_d_convst(bs) + (size_t)gi * 3 * nqkv;
    const float* cw = d_convw + (size_t)gi * nqkv * 4;
    const float* Alog = d_Alog + (size_t)gi * hv;
    const float* dtb = d_dtbias + (size_t)gi * hv;
    float* S = slot_d_S(bs) + (size_t)gi * hv * 128 * 128;
    const float* gnw = d_gdnnorm + (size_t)gi * 128;
    float qscale = 1.f / sqrtf(128.f);
    if (!gdn_loop) {
      KP_SUB("gdn:conv");
      const int ngdn = g_cfg.layers - g_cfg.layers / 4;
      const size_t grow_f = (size_t)g_cfg.gdn_row_f();
      if (vpre) {
        char ba[128], bb[128];
        snprintf(ba, sizeof ba, "layers.%d.linear_attn.in_proj_a.weight", l);
        snprintf(bb, sizeof bb, "layers.%d.linear_attn.in_proj_b.weight", l);
        const WView aw = wview(ckpt.at(ba)), bw = wview(ckpt.at(bb));
        if (aw.dtype == 0) {
          launch_k_gdnf_bf16_verify_pre_b(
              P, nqkv, hv, qkvb, cw, convst, convb,
              d_csnap + ((size_t)vrow0 * ngdn + gi) * 3 * nqkv, (size_t)ngdn * 3 * nqkv,
              d_grow + ((size_t)vrow0 * ngdn + gi) * grow_f, (size_t)ngdn * grow_f, qscale,
              (const uint16_t*)aw.data, (const uint16_t*)bw.data, xb, (int)aw.cols, g48b, beta48b,
              Alog, dtb, g_str);
        } else if (gdnf_ok(aw, bw) && aw.cols == 2560) {
          launch_k_gdnf_verify_pre_b((unsigned)(40 + P * 3), 1, 1, 256, 0, qkvb, cw, convst, convb, d_csnap + ((size_t)vrow0 * ngdn + gi) * 3 * nqkv, (size_t)ngdn * 3 * nqkv, d_grow + ((size_t)vrow0 * ngdn + gi) * grow_f, (size_t)ngdn * grow_f, qscale, aw.data + 64, aw.data + 64 + aw.rows * aw.cols / 2, (const float*)aw.data, aw.scale_stride, bw.data + 64, bw.data + 64 + bw.rows * bw.cols / 2, (const float*)bw.data, bw.scale_stride, xb, (int)aw.cols, g48b, beta48b, Alog, dtb, P, g_str);
        } else {
          launch_k_gdnf_q4cp_verify_pre_b(
              P, nqkv, hv, qkvb, cw, convst, convb,
              d_csnap + ((size_t)vrow0 * ngdn + gi) * 3 * nqkv, (size_t)ngdn * 3 * nqkv,
              d_grow + ((size_t)vrow0 * ngdn + gi) * grow_f, (size_t)ngdn * grow_f, qscale,
              aw.data + 64, aw.data + 64 + aw.rows * aw.cols / 2, (const float*)aw.data, aw.scale_stride,
              bw.data + 64, bw.data + 64 + bw.rows * bw.cols / 2, (const float*)bw.data, bw.scale_stride,
              xb, (int)aw.cols, g48b, beta48b, Alog, dtb, g_str);
        }
        KP_SUB_END();
      } else {
      // conv+silu and the q/k l2norm in one pass (k_gdn_conv_l2n_b, bit-exact
      // vs the pair); opt-out QWENOX_GDN_CONVL2=0.
      static const bool convl2 = !env_zero("QWENOX_GDN_CONVL2");
      const bool cl2 = convl2 && P <= 65535;
      int64_t tot = (int64_t)P * nqkv / 4;  // 4 channels per thread (float4)
      if (gdn_bf16_io) {
        const uint16_t* qkv16 = reinterpret_cast<const uint16_t*>(qkvb);
        if (gdn_conv_f16)
          launch_k_gdn_conv_l2n_b_v1(nqkv_blk, (unsigned)P, 1, 256, 0, qkv16, cw, convst, reinterpret_cast<uint16_t*>(convb), P, nqkv, 16, qscale, g_str);
        else
          launch_k_gdn_conv_l2n_b_v2(nqkv_blk, (unsigned)P, 1, 256, 0, qkv16, cw, convst, convb, P, nqkv, 16, qscale, g_str);
        if (cutr && bs == bound_) {
          for (const auto& cs : chunk_cuts_)
            launch_k_convst_update_v1((nqkv + 255) / 256, 1, 1, 256, 0, cs.d_cconvst + (size_t)gi * 3 * nqkv, qkv16, cs.r, nqkv, g_str);
        }
        launch_k_convst_update_v1((nqkv + 255) / 256, 1, 1, 256, 0, convst, qkv16, P, nqkv, g_str);
        if (ab_merged)
          launch_k_gdn_gates(P, 1, 1, 64, 0, ab_buf, ab_buf + hv, Alog, dtb, g48b, beta48b, hv, hv, g_str, 2 * hv);
        else
          launch_k_gdn_gates(P, 1, 1, 64, 0, g48b, beta48b, Alog, dtb, g48b, beta48b, hv, hv, g_str);
        KP_SUB_END();
      } else {
      if (cl2)
        launch_k_gdn_conv_l2n_b_v3(nqkv_blk, (unsigned)P, 1, 256, 0, qkvb, cw, convst, convb, P, nqkv, 16, qscale, g_str);
      else
        launch_k_gdn_conv_b((unsigned)((tot + 255) / 256), 1, 1, 256, 0, qkvb, cw, convst, convb, P, nqkv, g_str);
      if (usnap) {
        launch_k_convst_snap(P, 1, 1, 512, 0, qkvb, convst, d_csnap + ((size_t)vrow0 * ngdn + gi) * 3 * nqkv, P, nqkv, (size_t)ngdn * 3 * nqkv, g_str);
      }
      if (cutr && bs == bound_) {  // in-pass cuts: conv state after first r rows
        for (const auto& cs : chunk_cuts_)
          launch_k_convst_update_v2((nqkv + 255) / 256, 1, 1, 256, 0, cs.d_cconvst + (size_t)gi * 3 * nqkv, qkvb, cs.r, nqkv, g_str);
      }
      launch_k_convst_update_v2((nqkv + 255) / 256, 1, 1, 256, 0, convst, qkvb, P, nqkv, g_str);
      if (!cl2)
        launch_k_l2norm_qk_b(16, P, 1, 128, 0, convb, 128, qscale, nqkv, 16, g_str);
      if (ab_merged)
        launch_k_gdn_gates(P, 1, 1, 64, 0, ab_buf, ab_buf + hv, Alog, dtb, g48b, beta48b, hv, hv, g_str, 2 * hv);
      else
        launch_k_gdn_gates(P, 1, 1, 64, 0, g48b, beta48b, Alog, dtb, g48b, beta48b, hv, hv, g_str);
      KP_SUB_END();
      }
      }
      static const bool sk_fuse = !env_zero("QWENOX_SPLITK_FUSE");
      static const bool sk_gemm_ok = getenv("QWENOX_GEMM_RB") == nullptr &&
                                     getenv("QWENOX_GEMM_NO_K64") == nullptr;
      static const bool gdn_fused_gn_on = !env_zero("QWENOX_GDN_FUSED_GN");
      const bool gdn_sk2 = !state_only && !lt_bf16_on(1) && sk_fuse && sk_gemm_ok &&
                           gemm_splitk_on() && g_cfg.d == 2560 && gv == 6144 && P >= 8192 && d_skx;
      int out_stride = gv;
      uint16_t* gdn_op_in = gdn_sk2 ? d_skx : xbf16b;
      bool gdn_gn_done = false;
      KP_SUB("gdn:scan");
      if (usnap && P <= 65) {
        const int ngdn = g_cfg.layers - g_cfg.layers / 4;
        if (!vpre)
          launch_k_gdn_rowsave(P, 1, 1, 256, 0, convb, g48b, beta48b, d_grow + ((size_t)vrow0 * ngdn + gi) * grow_f, (size_t)ngdn * grow_f, P, g_str, hv);
        if (d_S_bf16 && gdn_state_bf16_on() && bs == bound_) {
          if (!vg_capturing_ && !s_bf16_valid) gdn_s_to_bf16(g_str);
          launch_k_gdn_verify_ro_bf16(hv, 1, 1, 512, 0, convb, g48b, beta48b, d_S_bf16 + (size_t)gi * hv * 128 * 128, convb, P, nqkv, g_str);
        } else {
          launch_k_gdn_verify_ro(hv, 1, 1, 512, 0, convb, g48b, beta48b, S, convb, P, nqkv, g_str);
        }
      } else {
        if (bs == bound_ && s_bf16_valid) gdn_s_to_f32(g_str);
      if (ung && !ngram_legacy_gdn && P <= 65) {
        launch_k_gdn_verify(hv, 1, 1, 512, 0, convb, g48b, beta48b, S, convb, P, nqkv, g_str);
      } else if (gdn_nosplit) {
        launch_k_gdn_chunk(hv, 1, 1, GDN_NT, 0, convb, g48b, beta48b, S, convb, d_gdn_ws, P, nqkv, g_str);
      } else if (gdn_fused) {
#ifdef QWENOX_NPU
        const bool fuse_gn = false;
#else
        const bool fuse_gn = gdn_fused_gn_on && gdn_conv_f16 && !gdn_sk2 && !state_only;
#endif
        // Convolution and its state saves have consumed qkvb on g_str.
        // Its P x nqkv float allocation fits P x (gv + 64) BF16 values.
        if (fuse_gn && !r0 && gv == 6144 && yb == d_yb && pad_oproj(P)) {
          out_stride += kOprojPad;
          gdn_op_in = reinterpret_cast<uint16_t*>(qkvb);
        }
        const uint16_t* const zb16 = reinterpret_cast<const uint16_t*>(zb);
        // one launch for all of P unless in-pass cuts split the recurrent scan
        if (cutr && bs == bound_ && !chunk_cuts_.empty()) {
          int prev = 0;
          for (const auto& cs : chunk_cuts_) {
            const int seg = cs.r - prev;
            if (seg > 0) {
              if (fuse_gn) {
                const uint16_t* c16 = reinterpret_cast<const uint16_t*>(convb) + (size_t)prev * nqkv;
                launch_k_gdn_fused_gn_v1(hv, 1, 1, 1024, 0, c16, g48b + (size_t)prev * hv, beta48b + (size_t)prev * hv, S, zb16 + (size_t)prev * gv, gnw, g_cfg.norm_eps, gv, gdn_op_in + (size_t)prev * out_stride, seg, nqkv, out_stride, g_str);
              } else if (gdn_conv_f16) {
                uint16_t* c16 = reinterpret_cast<uint16_t*>(convb) + (size_t)prev * nqkv;
                launch_k_gdn_fused_v1(hv, 1, 1, 1024, 0, c16, g48b + (size_t)prev * hv, beta48b + (size_t)prev * hv, S, c16, seg, nqkv, g_str);
              } else {
                launch_k_gdn_fused_v2(hv, 1, 1, 1024, 0, convb + (size_t)prev * nqkv, g48b + (size_t)prev * hv, beta48b + (size_t)prev * hv, S, convb + (size_t)prev * nqkv, seg, nqkv, g_str);
              }
            }
            if (cs.d_hS) {
              const size_t n4 = (size_t)hv * 128 * 128 / 4;
              launch_k_cut_copy_f32x4((unsigned)((n4 + 255) / 256), 256, 0, g_str, (float4*)(cs.d_hS + (size_t)gi * hv * 128 * 128),
                  (const float4*)S, n4);
            } else if (cs.h_S) {
              CK(hipMemcpyAsync(cs.h_S + (size_t)gi * hv * 128 * 128, S,
                                (size_t)hv * 128 * 128 * 4,
                                hipMemcpyDeviceToHost, g_str));
            }
            prev = cs.r;
          }
          if (prev < P) {
            if (fuse_gn) {
              const uint16_t* c16 = reinterpret_cast<const uint16_t*>(convb) + (size_t)prev * nqkv;
              launch_k_gdn_fused_gn_v1(hv, 1, 1, 1024, 0, c16, g48b + (size_t)prev * hv, beta48b + (size_t)prev * hv, S, zb16 + (size_t)prev * gv, gnw, g_cfg.norm_eps, gv, gdn_op_in + (size_t)prev * out_stride, P - prev, nqkv, out_stride, g_str);
            } else if (gdn_conv_f16) {
              uint16_t* c16 = reinterpret_cast<uint16_t*>(convb) + (size_t)prev * nqkv;
              launch_k_gdn_fused_v1(hv, 1, 1, 1024, 0, c16, g48b + (size_t)prev * hv, beta48b + (size_t)prev * hv, S, c16, P - prev, nqkv, g_str);
            } else {
              launch_k_gdn_fused_v2(hv, 1, 1, 1024, 0, convb + (size_t)prev * nqkv, g48b + (size_t)prev * hv, beta48b + (size_t)prev * hv, S, convb + (size_t)prev * nqkv, P - prev, nqkv, g_str);
            }
          }
          if (fuse_gn) gdn_gn_done = true;
        } else if (fuse_gn) {
          const uint16_t* c16 = reinterpret_cast<const uint16_t*>(convb);
          launch_k_gdn_fused_gn_v1(hv, 1, 1, 1024, 0, c16, g48b, beta48b, S, zb16, gnw, g_cfg.norm_eps, gv, gdn_op_in, P, nqkv, out_stride, g_str);
          gdn_gn_done = true;
        } else if (gdn_conv_f16) {
          uint16_t* c16 = reinterpret_cast<uint16_t*>(convb);
          launch_k_gdn_fused_v1(hv, 1, 1, 1024, 0, c16, g48b, beta48b, S, c16, P, nqkv, g_str);
        } else {
          launch_k_gdn_fused_v2(hv, 1, 1, 1024, 0, convb, g48b, beta48b, S, convb, P, nqkv, g_str);
        }
      } else {
        int window = gdn_stream ? 64 * gdn_window_chunks : P;
        const bool pipe = gdn_pipe && gdn_stream && !gdn_nostrip;
        static hipStream_t pipe_str = nullptr;
        static hipEvent_t ev_i[2] = {nullptr, nullptr}, ev_s[2] = {nullptr, nullptr};
        if (pipe && !pipe_str) {
          CK(hipStreamCreateWithFlags(&pipe_str, hipStreamNonBlocking));
          for (int i = 0; i < 2; i++) {
            CK(hipEventCreateWithFlags(&ev_i[i], hipEventDisableTiming));
            CK(hipEventCreateWithFlags(&ev_s[i], hipEventDisableTiming));
          }
        }
        const size_t ws_slot =
            (size_t)std::min<size_t>(gdn_window_chunks, (maxbatch_cap + 63) / 64) *
            hv * GDN_SPLIT_WS_FLOATS;
        int w = 0, lastw = -1;
        for (int first = 0; first < P; first += window, w++) {
          int count = std::min(window, P - first), nchunks = (count + 63) / 64;
          float* conv = convb + (size_t)first * nqkv;
          float* ws = d_gdn_split_ws + (pipe ? (w & 1) * ws_slot : 0);
          if (pipe && w >= 2) CK(hipStreamWaitEvent(g_str, ev_s[w & 1], 0));
          if (gdn_pipe2)
            launch_k_gdn_intra_p2((nchunks + GDN_PIPE2_NCPB - 1) / GDN_PIPE2_NCPB, hv, 1, 1024, 0, conv, g48b + first * hv, beta48b + first * hv, ws, count, nqkv, g_str);
          else if (gdn_wave)
            if (gdn_ut5)
              launch_k_gdn_intra_v1(nchunks, hv, 1, 1024, 0, conv, g48b + first * hv, beta48b + first * hv, ws, count, nqkv, g_str);
            else
              launch_k_gdn_intra_v2(nchunks, hv, 1, 1024, 0, conv, g48b + first * hv, beta48b + first * hv, ws, count, nqkv, g_str);
          else
            launch_k_gdn_intra_v3(nchunks, hv, 1, GDN_NT_INTRA, 0, conv, g48b + first * hv, beta48b + first * hv, ws, count, nqkv, g_str);
          if (!pipe) {
            if (gdn_nostrip)
              launch_k_gdn_inter(hv, 1, 1, GDN_NT_INTER, 0, conv, S, conv, ws, count, nqkv, g_str);
            else
              launch_k_gdn_inter_strip(4, hv, 1, GDN_NT_STRIP, 0, conv, S, conv, ws, count, nqkv, g_str);
          } else {
            CK(hipEventRecord(ev_i[w & 1], g_str));
            CK(hipStreamWaitEvent(pipe_str, ev_i[w & 1], 0));
            launch_k_gdn_inter_strip(4, hv, 1, GDN_NT_STRIP, 0, conv, S, conv, ws, count, nqkv, pipe_str);
            CK(hipEventRecord(ev_s[w & 1], pipe_str));
            lastw = w;
          }
        }
        if (pipe) CK(hipStreamWaitEvent(g_str, ev_s[lastw & 1], 0));
      }
      }
      KP_SUB_END();
#ifdef QWENOX_NPU
      npu_z_pend_finish(l, P, xb, zb);  // M3：conv+scan 已盖过 NPU，收尾 z
#endif
      if (!gdn_gn_done) {
        KP_SUB("gdn:norm");
        if (gdn_conv_f16)
          launch_k_gdn_gatednorm_b_v2(hv, (P + 31) / 32, 1, 128, 0, reinterpret_cast<const uint16_t*>(convb) + 4096, reinterpret_cast<const uint16_t*>(zb), gnw, nullptr, g_cfg.norm_eps, nqkv, gv, gdn_op_in, P, g_str);
        else if (gdn_bf16_io)
          launch_k_gdn_gatednorm_b_v3(hv, (P + 31) / 32, 1, 128, 0, convb + 4096, reinterpret_cast<const uint16_t*>(zb), gnw, nullptr, g_cfg.norm_eps, nqkv, gv, gdn_op_in, P, g_str);
        else if (gdn_sk2)
          launch_k_gdn_gatednorm_b_v4(hv, (P + 31) / 32, 1, 128, 0, convb + 4096, zb, gnw, nullptr, g_cfg.norm_eps, nqkv, gv, gdn_op_in, P, g_str);
        else
          launch_k_gdn_gatednorm_b_v1(hv, (P + 31) / 32, 1, 128, 0, convb + 4096, zb, gnw, nullptr, g_cfg.norm_eps, nqkv, gv, gdn_op_in, P, g_str);
        KP_SUB_END();
      }
      if (!state_only) gdn_proj_out_b(l, P, convb, yb, gdn_op_in, out_stride != gv);
      return;
    }
    if (state_only)
      throw std::runtime_error("gdn_b: state_only needs the batched (non-loop) path");
#ifdef QWENOX_NPU
    npu_z_pend_finish(l, P, xb, zb);  // M3：loop 路径消费 zb 前收尾
#endif
    for (int t = 0; t < P; t++) {
      float* qkv = qkvb + (size_t)t * nqkv;
      launch_k_gdn_conv((nqkv + 255) / 256, 1, 1, 256, 0, qkv, cw, convst, qkv, nqkv, g_str);
      launch_k_l2norm_qk(16, 1, 1, 128, 0, qkv, qkv + 2048, 128, qscale, g_str);
      launch_k_gdn_gates(1, 1, 1, 64, 0, g48b + t * hv, beta48b + t * hv, Alog, dtb, g48b + t * hv, beta48b + t * hv, hv, hv, g_str);
      launch_k_gdn_step(hv, 1, 1, 512, 0, qkv, qkv + 2048, qkv + 4096, g48b + t * hv, beta48b + t * hv, S, qkv + 4096, 128, 128, hv, g_cfg.gdn_hk, g_str);
      launch_k_gdn_gatednorm(hv, 1, 1, 128, 0, qkv + 4096, zb + (size_t)t * gv, gnw, qkv + 4096, 128, g_cfg.norm_eps, nqkv, gv, nullptr, g_str);
    }
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.out_proj.weight", l);
    gemm(wview(ckpt.at(buf)), qkvb + 4096, yb, P, nqkv /*row stride*/);
  }


  // Native Q8 / FP16 row-major attention; no persistent transposed V twin.
  template <class KVT>
  void qsa_flash_native(const KVT* kc, const KVT* vc, int P,
                   int dense_P, int base = 0, const uint16_t* = nullptr,
                   const int* ptab = nullptr, const int* dvb = nullptr,
                   int row0 = 0, int = -1) {
    const int hq = g_cfg.qsa_hq, hkv = g_cfg.qsa_hkv, hqk = hq / hkv, qq = g_cfg.qsa_q();
    const float* q = d_qsb + (size_t)row0 * qq;
    float* out = d_attnb + (size_t)row0 * qq;
    const int* sel = d_iselected + (size_t)row0 * g_index_budget;
    constexpr bool is_fp16 = std::is_same<KVT, __half>::value;
    if (dense_P > 0) {
      if (qsa_dense || (is_fp16 && !qsa_wmma)) {
        qsa_flash_st(false, false, false, qsa_kvt_id<KVT>(), q, kc, vc, out, dense_P, 256, hkv, hq, nullptr, 0, nullptr, nullptr, nullptr, base, ptab, dvb, (dense_P + 15) / 16, hq, g_str);
      } else if (ptab) {
        qsa_wmma_st(false, true, true, qsa_kvt_id<KVT>(), q, kc, vc, nullptr, out, dense_P, 256, hkv, hq, nullptr, base, base, ptab, dvb, 0, dense_P, hkv, g_str);
      } else {
        qsa_wmma_st(false, false, true, qsa_kvt_id<KVT>(), q, kc, vc, nullptr, out, dense_P, 256, hkv, hq, nullptr, base, base, nullptr, dvb, 0, dense_P, hkv, g_str);
      }
    }
    const int first = std::max(base, g_index_first);
    const int n = dvb ? P : base + P - first;
    if (!qsa_dense && n > 0) {
      if (!dvb) sel += (size_t)(first - base) * g_index_budget;
      static const bool vfy_split = !env_zero("QWENOX_QSA_VFY_SPLIT");
      if (vfy_split && n <= QSA_VFY_MAXN && !(is_fp16 && (qsa_global_v || !qsa_wmma))) {
        if (ptab)
          qsa_wmma_split_st(true, qsa_kvt_id<KVT>(), q, kc, vc, nullptr, d_pacc, d_pml, P, 256, hkv, hq, sel, first, base, ptab, dvb, QSA_WMMA_NSPLIT, hkv, (unsigned)n, g_str);
        else
          qsa_wmma_split_st(false, qsa_kvt_id<KVT>(), q, kc, vc, nullptr, d_pacc, d_pml, P, 256, hkv, hq, sel, first, base, nullptr, dvb, QSA_WMMA_NSPLIT, hkv, (unsigned)n, g_str);
        launch_k_qsa_flash_combine_v2(hqk, hkv, (unsigned)n, 64, 0, d_pml, d_pacc, out, hqk, 256, nullptr, nullptr, first, base, dvb, g_str);
      } else if (is_fp16 && qsa_global_v)
        qsa_flash_st(true, false, false, qsa_kvt_id<KVT>(), q, kc, vc, out, P, 256, hkv, hq, sel, first, nullptr, nullptr, nullptr, base, ptab, dvb, n, hkv, g_str);
      else if (is_fp16 && !qsa_wmma)
        qsa_flash_st(true, true, false, qsa_kvt_id<KVT>(), q, kc, vc, out, P, 256, hkv, hq, sel, first, nullptr, nullptr, nullptr, base, ptab, dvb, n, hkv, g_str);
      else if (ptab)
        qsa_wmma_st(false, true, false, qsa_kvt_id<KVT>(), q, kc, vc, nullptr, out, P, 256, hkv, hq, sel, first, base, ptab, dvb, 0, n, hkv, g_str);
      else
        qsa_wmma_st(false, false, false, qsa_kvt_id<KVT>(), q, kc, vc, nullptr, out, P, 256, hkv, hq, sel, first, base, nullptr, dvb, 0, n, hkv, g_str);
    }
  }

  bool qsa_flash_b(const __half* kc, const __half* vc, int P, int dense_P,
                   int base = 0, const uint16_t* vt = nullptr,
                   const int* pt = nullptr, const int* db = nullptr,
                   int row0 = 0, int spec = -1,
                   const uint16_t* qg_bf16 = nullptr,
                   uint16_t* out_bf16 = nullptr) {
    // FP16 KV + BTV：走模板化主路径（转置 V / union kernel 均为 KVT 模板实例）。
    if (vt) {
      return qsa_flash_b<__half>(kc, vc, P, dense_P, base, vt, pt, db, row0, spec, false, qg_bf16, out_bf16);
    }
    qsa_flash_native(kc, vc, P, dense_P, base, vt, pt, db, row0, spec);
    return false;
  }
  bool qsa_flash_b(const KvQ8Block* kc, const KvQ8Block* vc, int P, int dense_P,
                   int base = 0, const uint16_t* vt = nullptr,
                   const int* pt = nullptr, const int* db = nullptr,
                   int row0 = 0, int spec = -1,
                   const uint16_t* = nullptr, uint16_t* = nullptr) {
    qsa_flash_native(kc, vc, P, dense_P, base, vt, pt, db, row0, spec);
    return false;
  }
  bool qsa_flash_b(const KvNvfp4Block* kc, const KvNvfp4Block* vc, int P, int dense_P,
                   int base = 0, const uint16_t* vt = nullptr,
                   const int* pt = nullptr, const int* db = nullptr,
                   int row0 = 0, int spec = -1,
                   const uint16_t* = nullptr, uint16_t* = nullptr) {
    qsa_flash_native(kc, vc, P, dense_P, base, vt, pt, db, row0, spec);
    return false;
  }

  // QSA prefill flash over the KV cache: dense prefix plus the sparse tail.
  // base = absolute position of batch row 0 (0 for a fresh prefill; > 0 when
  // continuing from live KV/state). Dense rows are the batch-local prefix,
  // sparse queries are the absolute positions >= g_index_first within the batch.
  // Returns true when fused BF16 sigmoid-gate output was written directly into
  // out_bf16 for every row in [0, P), allowing the caller to skip qsa:gate.
  template <typename KVT>
  bool qsa_flash_b(const KVT* kc, const KVT* vc, int P, int dense_P, int base = 0,
                   const uint16_t* vc_transposed = nullptr,
                   const int* ptab = nullptr, const int* dvb = nullptr,
                   int row0 = 0, int spec_ovr = -1, bool expanded_q8 = false,
                   const uint16_t* qg_bf16 = nullptr,
                   uint16_t* out_bf16 = nullptr, bool* padded = nullptr) {
    // D2-S1c: row0 shifts the batch-local row bases of the [BP] workspaces
    // (d_qsb/d_attnb/d_iselected) so one segment of a multi-segment verify
    // batch reads/writes only its own rows; spec_ovr >= 0 overrides the
    // spec_snap gate (per-slot flag). row0 == 0 && spec_ovr == -1 reproduces
    // the old single-segment behaviour exactly.
    const int hq = g_cfg.qsa_hq, hkv = g_cfg.qsa_hkv, qq = g_cfg.qsa_q();
    float* const qsb = d_qsb + (size_t)row0 * qq;
    float* const attnb = d_attnb + (size_t)row0 * qq;
    const int* const iselb = d_iselected + (size_t)row0 * g_index_budget;
    const bool usnap = spec_ovr >= 0 ? spec_ovr != 0 : spec_snap;
    int first_abs = std::max(base, g_index_first), nsparse = base + P - first_abs;
    if (dvb && dense_P == 0) nsparse = P;  // gate: base >= g_index_first -> first_abs == base
    const int nb_max = (base + P + 3) >> 2;
    const int b_zone = qsa_zone >= 512 ? qsa_zone : 4096;
    const int z_trig = qsa_zone >= 512 ? b_zone : 8192;
    const bool use_union = (qsa_union || (expanded_q8 && q8_prefill_union)) &&
                           vc_transposed && !usnap &&
                           !(spec_row_invariant && ngram_verify_active);
    const bool use_zone = use_union && qsa_zone > 0 && !dvb && first_abs >= 2048 &&
                          nsparse >= 64 && hkv == 2 &&
                          (hq / hkv == 8 || hq / hkv == 12) && d_xbf16b &&
                          d_kbb && (qsa_zone == 2 || nb_max > z_trig);
    const bool use_wmma6 = !use_union && qsa_wmma6 && vc_transposed &&
                           !std::is_same<KVT, __half>::value;
    const bool use_vfy_split = !use_union && !use_wmma6 && !vseg_multi() && usnap &&
                               qsa_wmma && nsparse <= QSA_VFY_MAXN &&
                               !env_zero("QWENOX_QSA_VFY_SPLIT");
    const bool fuse_gate = (sizeof(KVT) == 2) && qg_bf16 != nullptr &&
                           out_bf16 != nullptr && qsa_wmma && !qsa_dense &&
                           !qsa_global_v &&
                           (nsparse <= 0 || (!use_wmma6 && !use_vfy_split));
    const uint16_t* const f_qg = fuse_gate ? qg_bf16 : nullptr;
    uint16_t* const f_out = fuse_gate ? out_bf16 : nullptr;
    if (dense_P > 0) {
      bool dense_launched = false;
      if constexpr (sizeof(KVT) == 2) {
        if (qsa_wmma && !qsa_dense) {
          dense_launched = true;
          if (vc_transposed) {
            if (ptab)
              qsa_wmma_st(true, true, true, qsa_kvt_id<KVT>(), qsb, kc, vc, vc_transposed, attnb, dense_P, 256, hkv, hq, nullptr, base, base, ptab, dvb, 0, dense_P, hkv, g_str, f_qg, f_out);
            else
              qsa_wmma_st(true, false, true, qsa_kvt_id<KVT>(), qsb, kc, vc, vc_transposed, attnb, dense_P, 256, hkv, hq, nullptr, base, base, nullptr, dvb, 0, dense_P, hkv, g_str, f_qg, f_out);
          } else {
            if (ptab)
              qsa_wmma_st(false, true, true, qsa_kvt_id<KVT>(), qsb, kc, vc, nullptr, attnb, dense_P, 256, hkv, hq, nullptr, base, base, ptab, dvb, 0, dense_P, hkv, g_str, f_qg, f_out);
            else
              qsa_wmma_st(false, false, true, qsa_kvt_id<KVT>(), qsb, kc, vc, nullptr, attnb, dense_P, 256, hkv, hq, nullptr, base, base, nullptr, dvb, 0, dense_P, hkv, g_str, f_qg, f_out);
          }
        }
      }
      if (!dense_launched)
        qsa_flash_st(false, false, false, qsa_kvt_id<KVT>(), qsb, kc, vc, attnb, dense_P, 256, hkv, hq, nullptr, 0, nullptr, nullptr, nullptr, base, ptab, dvb, (dense_P + 15) / 16, hq, g_str);
    }
    if (!qsa_dense && nsparse > 0) {
      const int* sel = dvb ? iselb
                           : iselb + (size_t)(first_abs - base) * g_index_budget;
      if (qsa_global_v)
        qsa_flash_st(true, false, false, qsa_kvt_id<KVT>(), qsb, kc, vc, attnb, P, 256, hkv, hq, sel, first_abs, nullptr, nullptr, nullptr, base, ptab, dvb, nsparse, hkv, g_str);
      else if constexpr (sizeof(KVT) == 2) {
        if (use_union) {
          auto edge = [&](int f, int n) {
            const int* es = sel + (size_t)(f - first_abs) * g_index_budget;
            if (ptab)
              qsa_wmma_st(true, true, false, qsa_kvt_id<KVT>(), qsb, kc, vc, vc_transposed, attnb, P, 256, hkv, hq, es, f, base, ptab, nullptr, 0, n, hkv, g_str, f_qg, f_out);
            else
              qsa_wmma_st(true, false, false, qsa_kvt_id<KVT>(), qsb, kc, vc, vc_transposed, attnb, P, 256, hkv, hq, es, f, base, nullptr, nullptr, 0, n, hkv, g_str, f_qg, f_out);
          };
          if (use_zone) {
            static const bool zone_u2 = !env_zero("QWENOX_QSA_ZONE_U2");
            const size_t sp_off = (size_t)(first_abs - base);
            // When fusing qsa:gate into the final zone pass, out_bf16 aliases
            // d_xbf16b, so stage q16_ws in d_gsb (unused when gate_bf16 is on).
            uint16_t* const q16_ws =
                fuse_gate ? reinterpret_cast<uint16_t*>(d_gsb + (size_t)row0 * qq)
                          : (d_xbf16b + (size_t)row0 * qq);
            float2* const ml_ws =
                reinterpret_cast<float2*>(d_kbb + (size_t)row0 * 512);
            const uint16_t* const z_qg =
                f_qg ? (f_qg + sp_off * (size_t)(2 * qq)) : nullptr;
            // Only a wholly zoned batch may use the padded projection input.
            // Mixed dense/sparse batches share the original packed output.
            const bool pad = padded && fuse_gate && !sp_off && !dense_P && hq == 24 && hkv == 2;
            if (pad) *padded = true;
            uint16_t* const z_out = pad ? reinterpret_cast<uint16_t*>(d_qkvb)
                                       : f_out ? (f_out + sp_off * (size_t)qq) : nullptr;
            qsa_wmma_zone_st(ptab != nullptr, qsa_kvt_id<KVT>(),
                             qsb + sp_off * qq, kc, vc_transposed,
                             attnb + sp_off * qq, q16_ws, ml_ws, hkv, hq, sel,
                             first_abs, nsparse, nb_max, b_zone, ptab, g_str,
                             z_qg, z_out, zone_u2 && g_index_budget == 512, pad ? kOprojPad : 0);
          } else if (g_index_budget == 512 && qsa_union8 > 0 && hq / hkv == 8 && !dvb &&
                     (qsa_union8 >= 2 || base + P > 65536)) {
            const int ga = (first_abs + 7) & ~7;
            const int ge = (base + P) & ~7;
            const int ngroups = ge > ga ? ((ge - ga) >> 3) : 0;
            if (ngroups > 0) {
              uint32_t* const umask32 = reinterpret_cast<uint32_t*>(d_umask);
              launch_k_qsa_union_merge8(ngroups, 1, 1, 128, 0, iselb, ga, d_ublk, umask32, d_ucount, QSA_UCAP8, base, P, nullptr, g_str);
              qsa_wmma_u8_st(ptab != nullptr, qsa_kvt_id<KVT>(), qsb, kc, vc_transposed, attnb, 256, hkv, hq, d_ublk, umask32, d_ucount, QSA_UCAP8, ga, base, ptab, P, nullptr, ngroups, hkv, g_str, f_qg, f_out);
            }
            if (ga > first_abs) edge(first_abs, std::min(ga, base + P) - first_abs);
            if (base + P > ge && ge >= ga) edge(ge, base + P - ge);
          } else {
            const int ga = (first_abs + 3) & ~3;
            const int ge = (base + P) & ~3;
            int ngroups = ge > ga ? ((ge - ga) >> 2) : 0;
            if (dvb) {
              ngroups = 0;
              for (int r = 0; r < 4; r++)
                ngroups = std::max(ngroups, (((r + P) & ~3) - ((r + 3) & ~3)) >> 2);
            }
            if (ngroups > 0) {
              launch_k_qsa_union_merge(ngroups, 1, 1, 128, 0, iselb, ga, d_ublk, d_umask, d_ucount, qsa_union_cap(), base, P, dvb, g_str);
              if (ptab)
                qsa_wmma_u_st(true, qsa_kvt_id<KVT>(), qsb, kc, vc_transposed, attnb, 256, hkv, hq, d_ublk, d_umask, d_ucount, qsa_union_cap(), ga, base, ptab, P, dvb, ngroups, hkv, g_str, f_qg, f_out);
              else
                qsa_wmma_u_st(false, qsa_kvt_id<KVT>(), qsb, kc, vc_transposed, attnb, 256, hkv, hq, d_ublk, d_umask, d_ucount, qsa_union_cap(), ga, base, nullptr, P, dvb, ngroups, hkv, g_str, f_qg, f_out);
            }
            if (dvb) {
              for (int ek = 2; ek >= 1; ek--) {
                if (ptab)
                  qsa_wmma_st(true, true, false, qsa_kvt_id<KVT>(), qsb, kc, vc, vc_transposed, attnb, P, 256, hkv, hq, iselb, 0, 0, ptab, dvb, ek, 3, hkv, g_str, f_qg, f_out);
                else
                  qsa_wmma_st(true, false, false, qsa_kvt_id<KVT>(), qsb, kc, vc, vc_transposed, attnb, P, 256, hkv, hq, iselb, 0, 0, nullptr, dvb, ek, 3, hkv, g_str, f_qg, f_out);
              }
            } else {
              if (ga > first_abs) edge(first_abs, std::min(ga, base + P) - first_abs);
              if (base + P > ge && ge >= ga) edge(ge, base + P - ge);
            }
          }
        }
        else if (use_wmma6) {
          if constexpr (!std::is_same<KVT, __half>::value)
            launch_k_qsa_wmma6(nsparse, hkv, 1, 128, 0, qsb, kc, vc, vc_transposed, attnb, P, 256, hkv, hq, sel, first_abs, base, g_str);
        }
        else if (use_vfy_split) {
          if (ptab)
            qsa_wmma_split_st(true, qsa_kvt_id<KVT>(), qsb, kc, vc, nullptr, d_pacc, d_pml, P, 256,
                              hkv, hq, sel, first_abs, base, ptab, dvb, QSA_WMMA_NSPLIT, hkv,
                              (unsigned)nsparse, g_str);
          else
            qsa_wmma_split_st(false, qsa_kvt_id<KVT>(), qsb, kc, vc, nullptr, d_pacc, d_pml, P, 256,
                              hkv, hq, sel, first_abs, base, nullptr, dvb, QSA_WMMA_NSPLIT, hkv,
                              (unsigned)nsparse, g_str);
          launch_k_qsa_flash_combine_v2(hq / hkv, hkv, (unsigned)nsparse, 64, 0, d_pml, d_pacc,
                                        attnb, hq / hkv, 256, nullptr, nullptr, first_abs, base,
                                        dvb, g_str);
        }
        else if ((qsa_wmma_btv || expanded_q8) && vc_transposed) {
          if (ptab)
            qsa_wmma_st(true, true, false, qsa_kvt_id<KVT>(), qsb, kc, vc, vc_transposed, attnb, P, 256, hkv, hq, sel, first_abs, base, ptab, dvb, 0, nsparse, hkv, g_str, f_qg, f_out);
          else
            qsa_wmma_st(true, false, false, qsa_kvt_id<KVT>(), qsb, kc, vc, vc_transposed, attnb, P, 256, hkv, hq, sel, first_abs, base, nullptr, dvb, 0, nsparse, hkv, g_str, f_qg, f_out);
        } else if (qsa_wmma) {
          if (ptab)
            qsa_wmma_st(false, true, false, qsa_kvt_id<KVT>(), qsb, kc, vc, nullptr, attnb, P, 256, hkv, hq, sel, first_abs, base, ptab, dvb, 0, nsparse, hkv, g_str, f_qg, f_out);
          else
            qsa_wmma_st(false, false, false, qsa_kvt_id<KVT>(), qsb, kc, vc, nullptr, attnb, P, 256, hkv, hq, sel, first_abs, base, nullptr, dvb, 0, nsparse, hkv, g_str, f_qg, f_out);
        } else
          qsa_flash_bf16_st(qsa_kvt_id<KVT>(), qsb, kc, vc, attnb, P, 256, hkv, hq, sel, first_abs, base, dvb, nsparse, hkv, g_str);
      }
      else
        qsa_flash_st(true, true, false, qsa_kvt_id<KVT>(), qsb, kc, vc, attnb, P, 256, hkv, hq, sel, first_abs, nullptr, nullptr, nullptr, base, ptab, dvb, nsparse, hkv, g_str);
    }
    return fuse_gate;
  }

  // Copy P rows (512 floats) for absolute positions [base, base+P) from a
  // contiguous batch buffer into one layer of the FP32 KV cache. Unpaged: one
  // bulk copy (legacy behaviour). Paged: one copy per physically contiguous
  // run of pages (a single copy for the identity table).
  void kv_rows_store(float* layer, const float* src, int base, int P) {
    kv_rows_store_seq(kv_seq, layer, src, base, P);
  }
  // D2-S1c: sequence-explicit variant (multi-segment verify stores into a
  // non-bound slot's page table).
  void kv_rows_store_seq(const KvSeqTable& seq, float* layer, const float* src,
                         int base, int P) {
    kv_runs_seq(seq, base, base + P, KV_PAGE, [&](int lr, size_t pr, int n) {
      CK(hipMemcpyAsync(layer + pr * 512, src + (size_t)(lr - base) * 512,
                        (size_t)n * 512 * 4, hipMemcpyDeviceToDevice, g_str));
    });
  }

  // Visit logical rows [r0, r1) of one paged per-layer region as physically
  // contiguous runs: fn(first_logical_row, first_physical_row, nrows).
  // per_page = KV_PAGE for KV rows, KV_PAGE_BLOCKS for indexer key blocks.
  // Unpaged: a single identity run. Paged: requires r1 <= mapped pages *
  // per_page (A2: rows beyond the live mapping have no backing page).
  template <typename F>
  void kv_runs(int r0, int r1, int per_page, F&& fn) const {
    kv_runs_seq(kv_seq, r0, r1, per_page, fn);
  }
  // D2-S1c: sequence-explicit variants; the member wrappers above delegate
  // with (kv_seq, d_ptab), so the bound-slot path is byte-identical.
  template <typename F>
  void kv_runs_seq(const KvSeqTable& seq, int r0, int r1, int per_page, F&& fn) const {
    if (r1 <= r0) return;
    if (!kv_paged) {
      fn(r0, (size_t)r0, r1 - r0);
      return;
    }
    if ((size_t)r1 > (size_t)seq.mapped * per_page) {
      fprintf(stderr, "[kvpage] FATAL: kv_runs [%d, %d) x%d beyond the %d mapped pages\n",
              r0, r1, per_page, seq.mapped);
      abort();
    }
    const std::vector<int>& h_ptab = seq.tab;
    for (int t = r0; t < r1;) {
      const int lp = t / per_page, pp = h_ptab[lp];
      int q = lp + 1;
      while ((size_t)q * per_page < (size_t)r1 && h_ptab[q] == pp + (q - lp)) q++;
      const int re = (int)std::min<size_t>((size_t)r1, (size_t)q * per_page);
      fn(t, (size_t)pp * per_page + (size_t)(t % per_page), re - t);
      t = re;
    }
  }

  // ---- A2: on-demand page mapping of the live sequence ----
  // Every device write to the trunk QSA KV / indexer keys goes through
  // prefill_chunk (rows [base, base+P)) or forward (row pos), and both call
  // kv_prepare first; the only other writer is kvsnap::restore, which
  // reserves fresh rows itself. New entries were guard entries that no
  // in-flight kernel reads, so the table upload needs no extra sync.
  // A3: drop the LRU pinned checkpoint; false when there is none left.
  bool kv_evict_one() {
    return (kv_evict_fn && kv_evict_fn(*this)) || (kv_starve_fn && kv_starve_fn(*this));
  }
  [[noreturn]] void kv_fatal(const char* what, int end) {
    kv_fatal_seq(what, end, kv_seq.mapped);
  }
  [[noreturn]] void kv_fatal_seq(const char* what, int end, int mapped) {
    fprintf(stderr,
            "[kvpage] FATAL: %s (%d tokens; pool %d pages, %d free, table %d "
            "pages, mapped %d)\n",
            what, end, kv_pool_pages, kv_pool.nfree(), kv_lpages, mapped);
    crashdiag::report_fatal("fatal", what);
    exit(1);
  }
  void kv_reserve(int end) { kv_reserve_seq(kv_seq, d_ptab, end); }
  void kv_reserve_seq(KvSeqTable& seq, int* ptab, int end) {
    if (!kv_paged || end <= seq.rows()) return;
    if ((end + KV_PAGE - 1) / KV_PAGE > kv_lpages)
      kv_fatal_seq("beyond maxctx", end, seq.mapped);
    const int m0 = seq.mapped;
    // pool dry: evict pinned checkpoints (LRU first) until the rows fit
    try {
      while (!seq.reserve(kv_pool, end))
        if (!kv_evict_one()) kv_fatal_seq("pool exhausted", end, seq.mapped);
    } catch (...) {
      if (seq.mapped > m0)
        CK(hipMemcpy(ptab + m0, seq.tab.data() + m0,
                     (size_t)(seq.mapped - m0) * 4, hipMemcpyHostToDevice));
      throw;
    }
    CK(hipMemcpy(ptab + m0, seq.tab.data() + m0,
                 (size_t)(seq.mapped - m0) * 4, hipMemcpyHostToDevice));
    notify_kv_stat();
    if (kv_mode == 2 && m0 == 0)
      fprintf(stderr, "[kvpage] seq map: logical 0 -> phys %d (free %d/%d)\n",
              seq.tab[0], kv_pool.nfree(), kv_pool_pages);
  }
  // A3: rows [start, end) are about to be written. Pages there that a pinned
  // checkpoint shares are copied first (in practice only the partial page
  // holding `start`), then the tail is mapped. Cheap host check otherwise.
  void kv_prepare(int start, int end) { kv_prepare_seq(kv_seq, d_ptab, start, end); }
  void kv_prepare_seq(KvSeqTable& seq, int* ptab, int start, int end) {
    if (!kv_paged) return;
    // Reclaim before the first COW or tail mapping. If eviction throws, this
    // sequence and its device page table are still at the same boundary.
    while (kv_pool.nfree() < seq.prepare_need(kv_pool, start, end))
      if (!kv_evict_one()) kv_fatal_seq("pool exhausted (prepare)", end, seq.mapped);
    const int lp1 = std::min(seq.mapped, (end + KV_PAGE - 1) / KV_PAGE);
    for (int lp = std::max(0, start) / KV_PAGE; lp < lp1; lp++)
      if (kv_pool.ref[(size_t)seq.tab[(size_t)lp]] > 1) kv_cow_seq(seq, ptab, lp);
    kv_reserve_seq(seq, ptab, end);
  }
  void kv_cow(int lp) { kv_cow_seq(kv_seq, d_ptab, lp); }
  void kv_cow_seq(KvSeqTable& seq, int* ptab, int lp) {
    const int old = seq.tab[(size_t)lp];
    int p;
    while ((p = kv_pool.alloc()) < 0) {
      if (!kv_evict_one())
        kv_fatal_seq("pool exhausted (copy-on-write)", lp * KV_PAGE, seq.mapped);
      if (kv_pool.ref[(size_t)old] == 1) return;  // the other holder was evicted
    }
    CK(hipDeviceSynchronize());  // no in-flight kernel may still write `old`
    std::vector<std::pair<void*, size_t>> src, dst;
    kv_page_regions(old, [&](void* q, size_t n) { src.emplace_back(q, n); });
    kv_page_regions(p, [&](void* q, size_t n) { dst.emplace_back(q, n); });
    for (size_t i = 0; i < src.size(); i++)
      CK(hipMemcpy(dst[i].first, src[i].first, src[i].second, hipMemcpyDeviceToDevice));
    seq.replace(kv_pool, lp, p);
    CK(hipMemcpy(ptab + lp, &p, 4, hipMemcpyHostToDevice));
    kv_cow_count++;
    notify_kv_stat();
    if (kv_mode == 2)
      fprintf(stderr, "[kvpage] cow logical %d: phys %d -> %d (free %d/%d)\n", lp,
              old, p, kv_pool.nfree(), kv_pool_pages);
  }
  long long kv_cow_count = 0;
  // A3: pin / unpin / adopt the live prefix for RAM checkpoints.
  std::vector<int> kv_pin(int pos) {
    if (!kv_paged) return {};
    if ((pos + KV_PAGE - 1) / KV_PAGE > kv_seq.mapped) kv_fatal("pin beyond mapped", pos);
    std::vector<int> v = kv_seq.pin(kv_pool, pos);
    notify_kv_stat();
    if (kv_mode == 2)
      fprintf(stderr, "[kvpage] pin %zu pages for %d tokens (free %d/%d)\n", v.size(),
              pos, kv_pool.nfree(), kv_pool_pages);
    return v;
  }
  void kv_unpin(const std::vector<int>& pages) {
    if (!kv_paged || pages.empty()) return;
    KvSeqTable::unpin(kv_pool, pages);
    notify_kv_stat();
    if (kv_mode == 2)
      fprintf(stderr, "[kvpage] unpin %zu pages (free %d/%d)\n", pages.size(),
              kv_pool.nfree(), kv_pool_pages);
  }
  void kv_adopt(const std::vector<int>& pages) {
    if (!kv_paged) return;
    CK(hipDeviceSynchronize());  // entries about to change may still be read
    const int m1 = kv_seq.mapped;
    kv_seq.adopt(kv_pool, pages);
    const int n = std::max(m1, kv_seq.mapped);
    if (n > 0)
      CK(hipMemcpy(d_ptab, kv_seq.tab.data(), (size_t)n * 4, hipMemcpyHostToDevice));
    notify_kv_stat();
    if (kv_mode == 2) {
      fprintf(stderr, "[kvpage] adopt %d pages (was %d mapped, free %d/%d)\n",
              kv_seq.mapped, m1, kv_pool.nfree(), kv_pool_pages);
      if (kv_guard_dirty())
        fprintf(stderr, "[kvpage] ERROR: GUARD PAGE WRITTEN — some kernel wrote "
                        "through an unmapped logical page\n");
    }
  }
  // Release the pages that hold no row < keep_pos (reset_state: 0; RAM/SSD
  // checkpoint restores: the restored length). Waits for the device first:
  // in-flight work may still read the entries being reset to the guard.
  void kv_trim(int keep_pos) {
    if (!kv_paged) return;
    const int m1 = kv_seq.mapped;
    if (kv_seq.trim(kv_pool, keep_pos) == 0) return;
    const int m0 = kv_seq.mapped;
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(d_ptab + m0, kv_seq.tab.data() + m0, (size_t)(m1 - m0) * 4,
                 hipMemcpyHostToDevice));
    notify_kv_stat();
    if (kv_mode == 2) {
      fprintf(stderr, "[kvpage] released %d pages (mapped %d, free %d/%d)\n",
              m1 - m0, m0, kv_pool.nfree(), kv_pool_pages);
      if (kv_guard_dirty())
        fprintf(stderr, "[kvpage] ERROR: GUARD PAGE WRITTEN — some kernel wrote "
                        "through an unmapped logical page\n");
    }
  }
  // The guard page's slice of every paged buffer: fn(device ptr, bytes).
  template <typename F>
  void kv_guard_regions(F&& fn) {
    kv_page_regions(kv_pool.guard(), fn);
  }
  // Physical page `page`'s slice of every paged buffer, in a fixed order.
  template <typename F>
  void kv_page_regions(int page, F&& fn) {
    kv_page_regions_k(page, [&](void* q, size_t n, char) { fn(q, n); });
  }
  // Same, fn(device ptr, bytes, kind) with kind k / v / t (transposed V) / i.
  // Layers 0..kv_nl-1: the trunk QSA layers, then the MTP layer (no t).
  template <typename F>
  void kv_page_regions_k(int page, F&& fn) {
    const int nqsa = g_cfg.layers / 4;
    const size_t g = (size_t)page;
    for (int qi = 0; qi < kv_nl; qi++) {
      if (qi < nqsa) {
        const size_t row0 = (size_t)qi * kv_layer_rows + g * KV_PAGE;
        if (qsa_kv_q8) {
          fn(d_kcq + row0 * 16, (size_t)KV_PAGE * KV_Q8_ROW_BYTES, 'k');
          fn(d_vcq + row0 * 16, (size_t)KV_PAGE * KV_Q8_ROW_BYTES, 'v');
        } else if (qsa_kv_nvfp4) {
          fn(d_kcn + row0 * 32, (size_t)KV_PAGE * KV_NVFP4_ROW_BYTES, 'k');
          fn(d_vcn + row0 * 32, (size_t)KV_PAGE * KV_NVFP4_ROW_BYTES, 'v');
        } else if (qsa_kv_fp32) {
          fn(d_kc + row0 * 512, (size_t)KV_PAGE * 512 * 4, 'k');
          fn(d_vc + row0 * 512, (size_t)KV_PAGE * 512 * 4, 'v');
        } else {
          fn(d_kcb + row0 * 512, (size_t)KV_PAGE * 512 * 2, 'k');
          fn(d_vcb + row0 * 512, (size_t)KV_PAGE * 512 * 2, 'v');
          if (qsa_wmma_btv)
            fn(vct_layer(qi) + g * KV_PAGE_BLOCKS * 2 * 256 * 4,
               (size_t)KV_PAGE_BLOCKS * 2 * 256 * 4 * 2, 't');
        }
      } else {
        const size_t mrow0 = g * KV_PAGE;
        if (mtp_kv_q8) {
          fn(d_mkcq + mrow0 * 16, (size_t)KV_PAGE * KV_Q8_ROW_BYTES, 'k');
          fn(d_mvcq + mrow0 * 16, (size_t)KV_PAGE * KV_Q8_ROW_BYTES, 'v');
        } else if (mtp_kv_nvfp4) {
          fn(d_mkcn + mrow0 * 32, (size_t)KV_PAGE * KV_NVFP4_ROW_BYTES, 'k');
          fn(d_mvcn + mrow0 * 32, (size_t)KV_PAGE * KV_NVFP4_ROW_BYTES, 'v');
        } else if (mtp_kv_fp32) {
          fn(d_mkcf + mrow0 * 512, (size_t)KV_PAGE * 512 * 4, 'k');
          fn(d_mvcf + mrow0 * 512, (size_t)KV_PAGE * 512 * 4, 'v');
        } else {
          fn(d_mkcb + mrow0 * 512, (size_t)KV_PAGE * 512 * 2, 'k');
          fn(d_mvcb + mrow0 * 512, (size_t)KV_PAGE * 512 * 2, 'v');
        }
      }
      if (d_ik)
        fn(d_ik + ((size_t)qi * ik_layer_blocks + g * KV_PAGE_BLOCKS) * 128,
           (size_t)KV_PAGE_BLOCKS * 128 * 4, 'i');
      if (d_ikh)  // C1 f16 twin: COW/zero/guard treat it like the fp32 page
        fn(d_ikh + ((size_t)qi * ik_layer_blocks + g * KV_PAGE_BLOCKS) * 128,
           (size_t)KV_PAGE_BLOCKS * 128 * 2, 'i');
      if (d_ik8)
        fn(d_ik8 + ((size_t)qi * ik_layer_blocks + g * KV_PAGE_BLOCKS) * 128,
           (size_t)KV_PAGE_BLOCKS * 128, 'i');
      if (d_iks)
        fn(d_iks + ((size_t)qi * ik_layer_blocks + g * KV_PAGE_BLOCKS),
           (size_t)KV_PAGE_BLOCKS * 4, 'i');
    }
  }
  bool kv_guard_dirty() {
    std::vector<uint8_t> h;
    bool dirty = false;
    kv_guard_regions([&](void* p, size_t n) {
      if (dirty) return;
      h.resize(n);
      CK(hipMemcpy(h.data(), p, n, hipMemcpyDeviceToHost));
      for (uint8_t b : h)
        if (b) {
          dirty = true;
          break;
        }
    });
    return dirty;
  }

  // FP32 indexer projection y[640,P] = w[640,2560] . x[P,2560]^T (index_f32).
  // rocblas_sgemm's own pick for this shape is a MT32x32x8 kernel at ~2.7
  // TFLOPS; the rocBLAS solution list for the same fp32 problem (hipBLASLt-
  // backed, negative indices) holds kernels at 6.2-7.4 TFLOPS (x2.35-2.7 for
  // P >= 1024, slower at P=53). tools/sgemm_iproj_check.cu: deterministic
  // run-to-run, maxrel ~7e-6 vs sgemm — the same order as sgemm's own error vs
  // fp64 (~4.5e-6); still fp32 in/accumulate, only the K order differs. For
  // P >= 1024 the fastest listed solution is timed once (first such call,
  // one ~0.1 s sync stall) and reused for every P; it is only adopted if it
  // beats sgemm, and any non-success launch falls back to sgemm.
  // QWENOX_IPROJ_SGEMM=1 keeps plain rocblas_sgemm (A/B).
  int iproj_sol = INT_MIN;  // INT_MIN = not picked yet, INT_MAX = use sgemm
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"  // beta API
  void iproj_sgemm(const float* w, const float* x, float* y, int P) {
    const float one = 1.f, zero = 0.f;
    static const bool plain = getenv("QWENOX_IPROJ_SGEMM") != nullptr;
    // decode-P (<=8) multi-row fp32 GEMV in place of rocblas_sgemm's
    // MT32x32x8 (20 blocks, ~110 us at P=4 vs ~36 us streaming the 6.5 MB
    // weight once). NOT bit-exact vs sgemm (lane-split reorder); ktest
    // maxrel 1e-5 vs fp64 (same order as sgemm's own fp32 error) and
    // 8K/32K MTP+chain ids matched base exactly. QWENOX_IPROJ_GEMV=0 opt-out.
    static const bool use_gemv = !env_zero("QWENOX_IPROJ_GEMV");
    const int gd = g_cfg.d;
    if (use_gemv && !plain && P >= 1 && P <= 8) {
      const unsigned blocks = (640 + 15) / 16;  // 16 warps (512 thr) per block
      f32_gemv_mr_st(P, blocks, w, x, y, 640, gd, g_str);
      return;
    }
    auto sol_run = [&](int idx) {
      return rocblas_gemm_ex(
          rbh, rocblas_operation_transpose, rocblas_operation_none, 640, P,
          gd, &one, w, rocblas_datatype_f32_r, gd, x,
          rocblas_datatype_f32_r, gd, &zero, y, rocblas_datatype_f32_r, 640,
          y, rocblas_datatype_f32_r, 640, rocblas_datatype_f32_r,
          rocblas_gemm_algo_solution_index, idx, 0);
    };
    auto sgemm_run = [&]() {
      return rocblas_sgemm(rbh, rocblas_operation_transpose,
                           rocblas_operation_none, 640, P, gd, &one, w, gd,
                           x, gd, &zero, y, 640);
    };
    if (!plain && P >= 1024) {
      if (iproj_sol == INT_MIN) {
        iproj_sol = INT_MAX;
        rocblas_int n = 0;
        rocblas_gemm_ex_get_solutions(
            rbh, rocblas_operation_transpose, rocblas_operation_none, 640, P,
            gd, &one, w, rocblas_datatype_f32_r, gd, x,
            rocblas_datatype_f32_r, gd, &zero, y, rocblas_datatype_f32_r,
            640, y, rocblas_datatype_f32_r, 640, rocblas_datatype_f32_r,
            rocblas_gemm_algo_solution_index, 0, nullptr, &n);
        std::vector<rocblas_int> sols(std::max<rocblas_int>(n, 1));
        if (n > 0)
          rocblas_gemm_ex_get_solutions(
              rbh, rocblas_operation_transpose, rocblas_operation_none, 640, P,
              gd, &one, w, rocblas_datatype_f32_r, gd, x,
              rocblas_datatype_f32_r, gd, &zero, y, rocblas_datatype_f32_r,
              640, y, rocblas_datatype_f32_r, 640, rocblas_datatype_f32_r,
              rocblas_gemm_algo_solution_index, 0, sols.data(), &n);
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0));
        CK(hipEventCreate(&e1));
        auto time2 = [&](auto&& fn) {  // validate once, then time 2 runs
          if (fn() != rocblas_status_success ||
              hipStreamSynchronize(g_str) != hipSuccess) {
            (void)hipGetLastError();
            return 1e30f;
          }
          float ms = 0;
          CK(hipEventRecord(e0, g_str));
          fn();
          fn();
          CK(hipEventRecord(e1, g_str));
          CK(hipEventSynchronize(e1));
          CK(hipEventElapsedTime(&ms, e0, e1));
          return ms;
        };
        const float t_sgemm = time2(sgemm_run);
        float best = t_sgemm;
        for (int i = 0; i < (int)n; i++) {
          const float t = time2([&] { return sol_run(sols[i]); });
          if (t < best * 0.95f) {
            best = t;
            iproj_sol = sols[i];
          }
        }
        CK(hipEventDestroy(e0));
        CK(hipEventDestroy(e1));
        fprintf(stderr, "iproj: fp32 indexer projection P=%d sgemm %.2f ms, %s\n",
                P, t_sgemm / 2,
                iproj_sol == INT_MAX
                    ? "keeping sgemm"
                    : ("solution " + std::to_string(iproj_sol) + " " +
                       std::to_string(best / 2) + " ms")
                          .c_str());
      }
      if (iproj_sol != INT_MAX && sol_run(iproj_sol) == rocblas_status_success)
        return;
    }
    if (sgemm_run() != rocblas_status_success) {
      fprintf(stderr, "indexer fp32 projection failed (P=%d)\n", P);
      exit(1);
    }
  }
#pragma clang diagnostic pop

  bool run_index_wmma32_q8_fast(const int8_t* q8, const float* qs,
                                const int8_t* k8, const float* ks,
                                int* sel_out, int nb, int a0, int total_count) {
    if (!index_fused2 || !index_q8() || !index_fast || ws_lent_ ||
        getenv("QWENOX_INDEX_OLDSEL") != nullptr ||
        total_count < 32 || nb <= 0)
      return false;
    const int nb_blocks = (nb + 127) / 128;
    const int tmax_stride = nb_blocks * 8;
    // More query tiles per launch for long prefill. Keep the score tiles
    // within 24 MiB on gfx1151 and preserve each row's absolute causal limit.
    const bool wide = total_count >= 8192 && nb >= 4096 && nb <= 32768;
    const int budget = (wide ? 24 : 12) * 1024 * 1024;
    const bool fp32_scores = g_index_budget == 1024;
    const int rows = budget / (nb_blocks * (fp32_scores ? 512 : 256)) / 32 * 32;
    const int ib = std::clamp(rows, 64, wide ? 1536 : 512);
    const size_t iscores_cap =
        (size_t)std::min(maxctx, INDEX_BATCH) * 4 * index_blocks * 4;
    const int max_cpad = std::min(ib, (total_count + 31) & ~31);
    const size_t bytes_per_row = fp32_scores ? (size_t)nb * sizeof(float)
                                            : (size_t)nb_blocks * 136 * sizeof(uint16_t);
    if (bytes_per_row * max_cpad > iscores_cap) return false;
    uint16_t* const sc_buf = reinterpret_cast<uint16_t*>(d_iscores);
    for (int off = 0; off < total_count; off += ib) {
      const int cnt = std::min(ib, total_count - off);
      const int cpad = (cnt + 31) & ~31;
      if (fp32_scores) {
        launch_k_index_scores_wmma32_q8_f32(
            dim3((unsigned)nb_blocks, (unsigned)(cpad / 32)), 256, 0, g_str,
            q8 + (size_t)off * 512, qs + (size_t)off * 4, k8, ks, d_iscores, nb, cnt, a0 + off);
        int* selrow = sel_out + (size_t)off * g_index_budget;
        if ((a0 + off + cnt) / 4 <= 8192)
          launch_k_index_select_rs_true(cnt, 256, 0, g_str, d_iscores, nb, selrow, a0 + off);
        else
          launch_k_index_select_2p(cnt, 256, 0, g_str, d_iscores, nb, selrow, a0 + off);
        continue;
      }
      uint16_t* const out_t = sc_buf;
      uint16_t* const tmax_r = sc_buf + (size_t)nb_blocks * cpad * 128;
      launch_k_index_scores_wmma32_q8(
          dim3((unsigned)nb_blocks, (unsigned)(cpad / 32)), 256, 0, g_str,
          q8 + (size_t)off * 512, qs + (size_t)off * 4, k8, ks, out_t, tmax_r,
          nb, cnt, a0 + off, cpad, tmax_stride);
      launch_k_index_select_tmax(
          dim3((unsigned)cnt), 256, 0, g_str, out_t, tmax_r, nb, cpad,
          tmax_stride, sel_out + (size_t)off * 512, a0 + off);
    }
    return true;
  }

  // Row-invariant q8_128 scoring for verify, small batches (<32), and lent-ws
  // rounds. Reads paged keys directly via ptab (no gather), computes exact
  // int32 sudot4 dot products bitwise-identical to k_index_scores_p1_q8.
  void run_index_vg_q8_chunked(const int8_t* q8, const float* qs,
                               const int8_t* k8, const float* ks,
                               int* sel_out, int nb, int a0, int total_count,
                               const int* ptab) {
    if (total_count <= 0 || nb <= 0) return;
    for (int off = 0; off < total_count; off += 16) {
      const int cnt = std::min(16, total_count - off);
      const int first = a0 + off;
      const int8_t* const q8p = q8 + (size_t)off * 512;
      const float* const qsp = qs + (size_t)off * 4;
      int* const selrow = sel_out + (size_t)off * g_index_budget;
      if (cnt <= 8)
        launch_k_index_scores_vg_q8_8(80, 256, 0, g_str, q8p, qsp, k8, ks,
                                      d_iscores, nb, cnt, first, nullptr, ptab);
      else
        launch_k_index_scores_vg_q8_16(80, 256, 0, g_str, q8p, qsp, k8, ks,
                                       d_iscores, nb, cnt, first, nullptr, ptab);
      if ((first + cnt) / 4 <= 8192)
        launch_k_index_select_rs_true(cnt, 256, 0, g_str, d_iscores, nb, selrow, first);
      else
        launch_k_index_select_2p(cnt, 256, 0, g_str, d_iscores, nb, selrow, first);
    }
  }

  bool run_index_wmma32_fast(const uint16_t* q16, const uint16_t* k16,
                             int* sel_out, int nb, int a0, int total_count) {
    if (!index_fused2 || !index_f16() || !index_fast || ws_lent_ ||
        g_index_budget != 512 || getenv("QWENOX_INDEX_OLDSEL") != nullptr ||
        total_count < 32 || nb <= 0)
      return false;
    const int nb_blocks = (nb + 127) / 128;
    const int tmax_stride = nb_blocks * 8;
    int ib = (12 * 1024 * 1024) / (std::max(1, nb_blocks) * 256) / 32 * 32;
    ib = std::max(64, std::min(512, ib));
    const size_t iscores_cap =
        (size_t)std::min(maxctx, INDEX_BATCH) * 4 * index_blocks * 4;
    const int max_cpad = std::min(ib, (total_count + 31) & ~31);
    if ((size_t)nb_blocks * max_cpad * 136 * 2 > iscores_cap) return false;
    uint16_t* const sc_buf = reinterpret_cast<uint16_t*>(d_iscores);
    for (int off = 0; off < total_count; off += ib) {
      const int cnt = std::min(ib, total_count - off);
      const int cpad = (cnt + 31) & ~31;
      uint16_t* const out_t = sc_buf;
      uint16_t* const tmax_r = sc_buf + (size_t)nb_blocks * cpad * 128;
      launch_k_index_scores_wmma32_false(
          dim3((unsigned)nb_blocks, (unsigned)(cpad / 32)), 256, 0, g_str,
          q16 + (size_t)off * 512, k16, out_t, tmax_r, nb, cnt, a0 + off, cpad,
          tmax_stride);
      launch_k_index_select_tmax(
          dim3((unsigned)cnt), 256, 0, g_str, out_t, tmax_r, nb, cpad,
          tmax_stride, sel_out + (size_t)off * 512, a0 + off);
    }
    return true;
  }

  // QSA: projections batched. Flash path: qsplit/norm/rope batched, KV rows
  // bulk-copied to cache slots 0..P-1, one causal flash kernel over all
  // positions. QWENOX_QSA_LOOP=1 falls back to the per-token loop (debug).
  // Indexer + score/select phase of qsa_b: host-driven, base-dependent grids,
  // so verify graph capture (P3-B) runs it eagerly between graph segments.
  void qsa_idx_b(int l, int qi, int P, int base, int slot = -1, int r0 = 0,
                 bool state_only = false) {
    if (qsa_dense) return;
    char buf[128];
    // D2-S1c: slot >= 0 runs the segment on that slot's state (iraw ring,
    // page table, snap rows) with explicit scalar base (no d_vbase), and r0
    // shifts the batch-row bases of the [BP] workspaces. slot == -1 &&
    // r0 == 0 is the old call, unchanged.
    const int bs = slot < 0 ? bound_ : slot;
    const bool vseg = slot >= 0;
    float* const xb = d_xb + (size_t)r0 * g_cfg.d;
    float* const iproj = d_iproj + (size_t)r0 * 640;
    float* const iq = d_iq ? d_iq + (size_t)r0 * 512 : nullptr;
    uint16_t* const iqh = d_iqh ? d_iqh + (size_t)r0 * 512 : nullptr;
    int8_t* const iq8 = d_iq8 ? d_iq8 + (size_t)r0 * 512 : nullptr;
    float* const iqs = d_iqs ? d_iqs + (size_t)r0 * 4 : nullptr;
    int* const iselb = d_iselected + (size_t)r0 * g_index_budget;
    float2* const ropecs = d_ropecs + (size_t)r0 * 32;
    float* const iraw = slot_d_iraw(bs);
    const int* const ptabc = slot_ptab_eff(bs, P);
    const bool usnap = slot_spec_snap(bs);
    const bool verify = spec_row_invariant && (usnap || slot_ngram_verify_active(bs));
    const int vrow0 = slot_vsnap_row0_(bs);
    const int cutr = slot_cut_r_(bs);
    const int* const vb = vseg ? nullptr : vbptr();
#ifdef QWENOX_NPU
    // M4：xb 此刻就绪；提交 q_proj 后整个 indexer + k/v GEMM 都是 NPU 窗口
    if (!state_only && slot < 0 && r0 == 0) npu_qg_submit(l, P, xb);
#endif
    {
      KP_SUB("qsa:idx");
      // rope cos/sin table for the indexer kernels below (idempotent; the QSA
      // prep path re-ensures the same (base, P) later and hits the cache)
      rope_tab_ensure_all(g_cfg.rope_theta, 64);
      if (vseg)  // per-segment rows [r0, r0+P); the bound slot's (base, P)
        // table cache stays untouched
        launch_k_rope_cs((P * 32 + 255) / 256, 1, 1, 256, 0, ropecs, base, P, nullptr, g_str);
      else
        ensure_rope_cs(base, P);
      snprintf(buf, sizeof buf, "layers.%d.self_attn.indexer.index_qk_proj.weight", l);
      if (state_only && !index_f32) {
        // projection hoisted (qsa_proj_in_b over all R rows)
      } else if (index_f32) {
        iproj_sgemm(d_iw + (size_t)qi * 640 * g_cfg.d, xb, iproj, P);
      } else {
        gemm(wview(ckpt.at(buf)), xb, iproj, P);
      }
      if (index_q8()) {
        int8_t* keys8 = d_ik8 + (size_t)qi * ik_layer_blocks * 128;
        float* keys_s = d_iks + (size_t)qi * ik_layer_blocks;
        if (vg_capturing_ || base + P > g_index_first)
          launch_k_index_q(dim3(P, 4), 128, 0, g_str, iproj, d_inorm + qi * 256, nullptr,
                           P, g_cfg.norm_eps, g_cfg.rope_theta, nullptr, base, ropecs,
                           nullptr, vb, nullptr, iq8, iqs);
        int nb = (base + P) / 4, b0 = base / 4;
        if (vg_capturing_ && !vseg && vb != nullptr && P <= kVGMaxP) {
          launch_k_index_pool((P + 3) / 4, 128, 0, g_str, iproj, d_inorm + qi * 256 + 128,
                              nullptr, g_cfg.norm_eps, g_cfg.rope_theta, base,
                              iraw + qi * 512, ropecs, ptabc, vb, nullptr, P, keys8, keys_s);
          launch_k_index_ring(min(P, 4), 128, 0, g_str, iproj, iraw + qi * 512, P, base, vb);
          if (usnap)
            launch_k_iproj_snap(P, 1, 1, 128, 0, iproj,
                                d_iproj_snap + ((size_t)qi * kVSnapRows + vrow0) * 128, P, g_str);
          if (base >= g_index_first) {
            if (P <= 8)
              launch_k_index_scores_vg_q8_8(80, 256, 0, g_str, iq8, iqs, keys8, keys_s,
                                            d_iscores, index_blocks, P, base, vb,
                                            kv_paged ? ptabc : nullptr);
            else
              launch_k_index_scores_vg_q8_16(80, 256, 0, g_str, iq8, iqs, keys8, keys_s,
                                             d_iscores, index_blocks, P, base, vb,
                                             kv_paged ? ptabc : nullptr);
            launch_k_index_select_2p(P, 256, 0, g_str, d_iscores, index_blocks, iselb, 0,
                                     ISEL_CAP, vb);
          }
          KP_SUB_END();
          return;
        }
        if (nb > b0)
          launch_k_index_pool(nb - b0, 128, 0, g_str, iproj, d_inorm + qi * 256 + 128,
                              nullptr, g_cfg.norm_eps, g_cfg.rope_theta, base,
                              iraw + qi * 512, ropecs, ptabc, vb, nullptr, 0, keys8, keys_s);
        launch_k_index_ring(min(P, 4), 128, 0, g_str, iproj, iraw + qi * 512, P, base, vb);
        if (cutr && bs == bound_) {
          for (const auto& cs : chunk_cuts_)
            if (cs.d_ciraw)
              launch_k_index_ring(min(cs.r, 4), 128, 0, g_str, iproj, cs.d_ciraw + qi * 512,
                                  cs.r, base, vb);
        }
        if (usnap)
          launch_k_iproj_snap(P, 1, 1, 128, 0, iproj,
                              d_iproj_snap + ((size_t)qi * kVSnapRows + vrow0) * 128, P, g_str);
        const int a0 = std::max(g_index_first, base);
        const int total_count = base + P - a0;
        if (total_count > 0 && nb > 0) {
          const int8_t* const qa8 = iq8 + (size_t)(a0 - base) * 512;
          const float* const qas = iqs + (size_t)(a0 - base) * 4;
          int* const sela = iselb + (size_t)(a0 - base) * g_index_budget;
          bool done = false;
          if (!verify && total_count >= 32 && !ws_lent_) {
            const int8_t* sk8 = keys8;
            const float* sks = keys_s;
            if (kv_paged && ptabc) {
              launch_k_ik_gather8((nb + 7) / 8, 256, 0, g_str, keys8, keys_s, ptabc,
                                  d_ikg8, d_ikgs, nb);
              sk8 = d_ikg8;
              sks = d_ikgs;
            }
            done = run_index_wmma32_q8_fast(qa8, qas, sk8, sks, sela, nb, a0, total_count);
          }
          if (!done)
            run_index_vg_q8_chunked(qa8, qas, keys8, keys_s, sela, nb, a0, total_count,
                                    kv_paged ? ptabc : nullptr);
        }
        KP_SUB_END();
        return;
      }
      float* keys = d_ik + (size_t)qi * ik_layer_blocks * 128;
      uint16_t* keys16 =
          d_ikh ? d_ikh + (size_t)qi * ik_layer_blocks * 128 : nullptr;
      if (vg_capturing_ || base + P > g_index_first)
        launch_k_index_q(dim3(P, 4), 128, 0, g_str, iproj, d_inorm + qi * 256, iq,
                                                P, g_cfg.norm_eps, g_cfg.rope_theta,
                                                nullptr, base, ropecs, nullptr,
                                                vb, iqh);
      // absolute 4-token blocks [base/4, (base+P)/4); a left-straddling block
      // (base%4 != 0) is completed with history rows from the raw ring
      int nb = (base + P) / 4, b0 = base / 4;
      if (vg_capturing_ && !vseg && vb != nullptr && P <= kVGMaxP) {
        // Fixed-grid graph-capturable indexer path (both dense and sparse verify graphs):
        // k_index_pool reads base = *vb and masks blocks past (base+P)/4.
        launch_k_index_pool((P + 3) / 4, 128, 0, g_str, iproj, d_inorm + qi * 256 + 128, keys, g_cfg.norm_eps,
            g_cfg.rope_theta, base, iraw + qi * 512, ropecs, ptabc, vb, keys16, P);
        launch_k_index_ring(min(P, 4), 128, 0, g_str, iproj, iraw + qi * 512, P, base,
                                                   vb);
        if (usnap)
          launch_k_iproj_snap(P, 1, 1, 128, 0, iproj, d_iproj_snap + ((size_t)qi * kVSnapRows + vrow0) * 128, P, g_str);
        if (base >= g_index_first) {
          if (P <= 8)
            launch_k_index_scores_vg_8(80, 256, 0, g_str, iq, keys, d_iscores, index_blocks, P, base, vb,
                kv_paged ? ptabc : nullptr);
          else
            launch_k_index_scores_vg_16(80, 256, 0, g_str, iq, keys, d_iscores, index_blocks, P, base, vb,
                kv_paged ? ptabc : nullptr);
          launch_k_index_select_2p(P, 256, 0, g_str, d_iscores, index_blocks, iselb, 0,
                                                  ISEL_CAP, vb);
        }
        KP_SUB_END();
        return;
      }
      if (nb > b0)
        launch_k_index_pool(nb - b0, 128, 0, g_str, iproj, d_inorm + qi * 256 + 128,
                                                 keys, g_cfg.norm_eps,
                                                 g_cfg.rope_theta, base,
                                                 iraw + qi * 512, ropecs, ptabc,
                                                 vb, keys16);
      launch_k_index_ring(min(P, 4), 128, 0, g_str, iproj, iraw + qi * 512, P, base,
                                                 vb);
      if (cutr && bs == bound_) {  // in-pass cuts: raw ring after first r rows
        for (const auto& cs : chunk_cuts_)
          if (cs.d_ciraw)
            launch_k_index_ring(min(cs.r, 4), 128, 0, g_str, iproj, cs.d_ciraw + qi * 512, cs.r, base, vb);
      }
      if (usnap)
        launch_k_iproj_snap(P, 1, 1, 128, 0, iproj, d_iproj_snap + ((size_t)qi * kVSnapRows + vrow0) * 128, P, g_str);
      // Paged: the score sgemm / tiled kernel read keys [0, nb) contiguously;
      // gather them into d_ikg first (same values, same sgemm shape -> the
      // scores and selections stay bit-identical to the unpaged layout).
      const float* skeys = keys;
      const uint16_t* skeys16 = keys16;
      if (kv_paged && ptabc && nb > 0 && std::max(g_index_first, base) < base + P) {
        launch_k_ik_gather(nb, 128, 0, g_str, keys, ptabc, d_ikg, nb);
        skeys = d_ikg;
        if (keys16) {
          launch_k_ik_gather16(nb, 128, 0, g_str, keys16, ptabc, d_ikgh, nb);
          skeys16 = d_ikgh;
        }
      }
      const float one = 1.f, zero = 0.f;
      // NOTE: nb (m/ldc) is the absolute pooled-block count, matching the
      // shape a from-scratch prefill of the same total length would use —
      // the sgemm shape stays numerically locked across request splits.
      // Chunk starts are additionally aligned to the from-scratch grid
      // (g_index_first + k*INDEX_BATCH): with the same (m, n, k) every full chunk
      // replays bitwise-identical scores and selections, so a continuation
      // prefill can only diverge inside the leading ragged chunk [a0, grid).
      const int a0 = std::max(g_index_first, base);
      if (!verify &&
          run_index_wmma32_fast(iqh + (size_t)(a0 - base) * 512, skeys16,
                                iselb + (size_t)(a0 - base) * g_index_budget,
                                nb, a0, base + P - a0)) {
        KP_SUB_END();
        return;
      }
      const int grid =
          g_index_first + (a0 - g_index_first + INDEX_BATCH - 1) / INDEX_BATCH * INDEX_BATCH;
      for (int first = a0; first < base + P;) {
        int nxt = first < grid ? min(grid, base + P)
                               : min(first + INDEX_BATCH, base + P);
        int count = nxt - first;
        // 验证和重放不能随块大小切换 FP16 排名或 SGEMM 归约顺序。
        if ((verify || (index_fused2 && count >= 16)) &&
            getenv("QWENOX_INDEX_OLDSEL") == nullptr) {
          int* const selrow = iselb + (size_t)(first - base) * g_index_budget;  // batch-local
          if (index_f16() && !verify) {
            // C1: f16 WMMA 打分 + f16 score（复用 d_iscores 内存）+ f16 select
            uint16_t* const sc16 = (uint16_t*)d_iscores;
            launch_k_index_scores_wmma16_false(index_wmma16_grid(nb, count), 256, 0, g_str, iqh + (size_t)(first - base) * 512, skeys16, sc16, nb,
                    count, first);
            if ((first + count) / 4 <= 8192)
              launch_k_index_select_rs_true___half(count, 256, 0, g_str, (const __half*)sc16, nb, selrow, first);
            else
              launch_k_index_select_2p_half(count, 256, 0, g_str, (const __half*)sc16, nb, selrow, first);
            first = nxt;
            continue;
          }
          if (index_score64)
            launch_k_index_scores_t64(index_t64_grid(nb, count), 256, 0, g_str, iq + (size_t)(first - base) * 512, skeys, d_iscores, nb, count, first);
          else
            launch_k_index_scores_tiled(dim3((nb + 31) / 32, (count + 15) / 16), 256, 0, g_str, iq + (size_t)(first - base) * 512, skeys, d_iscores, nb, count, first);
          if ((first + count) / 4 <= 8192)
            launch_k_index_select_rs_true(count, 256, 0, g_str, d_iscores, nb, selrow, first);
          else if (index_sel2p)
            launch_k_index_select_2p(count, 256, 0, g_str, d_iscores, nb, selrow, first);
          else if (index_stream_select)
            launch_k_index_select_stream_true(count, 256, 0, g_str, d_iscores, nb, selrow, first);
          else
            index_select_rocprim<true>(d_iscores, nb, selrow, first, count);
          first = nxt;
          continue;
        }
        auto status = rocblas_sgemm(rbh, rocblas_operation_transpose, rocblas_operation_none,
                                    nb, count * 4, 128, &one, skeys, 128,
                                    iq + (size_t)(first - base) * 512, 128, &zero,
                                    d_iscores, nb);
        if (status != rocblas_status_success) {
          fprintf(stderr, "indexer sgemm failed: %d\n", (int)status);
          exit(1);
        }
        index_select(d_iscores, nb, iselb + (size_t)(first - base) * g_index_budget, first,
                     count);
        first = nxt;
      }
      KP_SUB_END();
    }
  }

  void qsa_b(int l, int qi, int P, int base = 0, const int* dvb = nullptr,
             int slot = -1, int r0 = 0, bool state_only = false,
             bool defer_attn = false) {
    qsa_idx_b(l, qi, P, base, slot, r0, state_only);
    qsa_main_b(l, qi, P, base, dvb, slot, r0, state_only, defer_attn);
  }
  // Batched-verify attention: can every segment's qsa_flash_b be replaced by
  // the one-launch k_qsa_wmma_vseg? Only the production bf16-KV configuration
  // whose per-segment launches are k_qsa_wmma<true, true, Dense> (paged KV,
  // transposed V, WMMA, per-token sparse kernel because spec_snap is on).
  bool qsa_attn_vseg_ok(int qi, const int* sl, int nseg) {
    static const bool off = env_zero("QWENOX_VSEG_ATTN_BATCH");
    if (off || nseg < 2 || qsa_loop || qsa_kv_fp16 || qsa_kv_fp32 || qsa_dense || !kv_paged)
      return false;
    const bool native_q = (qsa_kv_nvfp4 && d_kcn && d_vcn) || (qsa_kv_q8 && d_kcq && d_vcq);
    if (!native_q && (!qsa_wmma || !qsa_wmma_btv || qsa_wmma6 || qsa_global_v || !vct_layer(qi)))
      return false;
    for (int s = 0; s < nseg; s++)
      if (!slot_spec_snap(sl[s])) return false;  // union path would differ
    return true;
  }
  // All segments' attention (dense prefix rows, then sparse rows) in at most
  // two launches, then the output gate over all R rows (elementwise). Same
  // kernels/arguments per row as qsa_flash_b + the vseg gate, so the output
  // bits match the per-segment loop.
  void qsa_attn_vseg(int qi, const int* Ps, const int* bases, const int* sl,
                     const int* voffs, int nseg, int R) {
    const size_t qsa_off = (size_t)qi * kv_layer_rows * 512;
    QsaVSegs dn{}, sp{};
    int nd = 0, ns = 0;
    for (int s = 0; s < nseg; s++) {
      const int P = Ps[s], base = bases[s];
      const int* ptab = slot_d_ptab(sl[s]);
      const int* iselb = d_iselected + (size_t)voffs[s] * g_index_budget;
      const int dense_P = std::min(P, std::max(0, g_index_first - base));
      const int first_abs = std::max(base, g_index_first), nsparse = base + P - first_abs;
      dn.s[s] = QsaVSeg{ptab, nullptr, base, base, dense_P, voffs[s]};
      for (int b = 0; b < dense_P; b++, nd++) {
        dn.rowseg[nd] = (signed char)s;
        dn.rowbx[nd] = (signed char)b;
      }
      sp.s[s] = QsaVSeg{ptab, iselb + (size_t)(first_abs - base) * g_index_budget, first_abs,
                        base, P, voffs[s]};
      for (int b = 0; b < nsparse; b++, ns++) {
        sp.rowseg[ns] = (signed char)s;
        sp.rowbx[ns] = (signed char)b;
      }
    }
    KP_SUB("qsa:flash");
    const int hq = g_cfg.qsa_hq, hkv = g_cfg.qsa_hkv, qq = g_cfg.qsa_q();
    if (qsa_kv_nvfp4) {
      const KvNvfp4Block* kc = d_kcn + qsa_off / 16;
      const KvNvfp4Block* vc = d_vcn + qsa_off / 16;
      if (nd)
        launch_k_qsa_wmma_vseg_nvfp4_v1((unsigned)nd, hkv, 1, 256, 0, d_qsb, kc, vc, d_attnb, 256, hkv, hq, dn, g_str);
      if (ns)
        launch_k_qsa_wmma_vseg_nvfp4_v2((unsigned)ns, hkv, 1, 256, 0, d_qsb, kc, vc, d_attnb, 256, hkv, hq, sp, g_str);
    } else if (qsa_kv_q8) {
      const KvQ8Block* kc = d_kcq + qsa_off / 32;
      const KvQ8Block* vc = d_vcq + qsa_off / 32;
      if (nd)
        launch_k_qsa_wmma_vseg_q8_v1((unsigned)nd, hkv, 1, 256, 0, d_qsb, kc, vc, d_attnb, 256, hkv, hq, dn, g_str);
      if (ns)
        launch_k_qsa_wmma_vseg_q8_v2((unsigned)ns, hkv, 1, 256, 0, d_qsb, kc, vc, d_attnb, 256, hkv, hq, sp, g_str);
    } else {
      const uint16_t* kc = d_kcb + qsa_off;
      const uint16_t* vc = d_vcb + qsa_off;
      const uint16_t* vct = vct_layer(qi);
      if (nd)
        launch_k_qsa_wmma_vseg_v1((unsigned)nd, hkv, 1, 256, 0, d_qsb, kc, vc, vct, d_attnb, 256, hkv, hq, dn, g_str);
      if (ns)
        launch_k_qsa_wmma_vseg_v2((unsigned)ns, hkv, 1, 256, 0, d_qsb, kc, vc, vct, d_attnb, 256, hkv, hq, sp, g_str);
    }
    KP_SUB_END();
    KP_SUB("qsa:gate");
    launch_k_sigmoid_gate((R * qq + 255) / 256, 1, 1, 256, 0, d_attnb, d_gsb, d_attnb, R * qq, g_str);
    KP_SUB_END();
  }
  // Batched-verify QSA indexer + prep across all nseg segments (NVFP4/Q8 paged
  // KV): 1 k_rope_cs_vseg + 1 k_index_pool_vseg + 1 k_index_ring_vseg +
  // 1 k_iproj_snap + 1 k_qsa_qsplit_v3 + 1 k_qsa_kprep_v1 + 1 k_store_kv_*_vseg
  // (plus per-segment sparse indexer scoring only when base + P > g_index_first).
  bool qsa_prep_idx_vseg(int l, int qi, const int* Ps, const int* bases,
                         const int* sl, const int* voffs, int nseg, int R) {
    static const bool on = !env_zero("QWENOX_VSEG_QSA_PREP");
    if (!on || nseg < 2 || R > 64 || qsa_loop || qsa_dense || index_f32 || !kv_paged)
      return false;
    if (!(qsa_kv_nvfp4 && d_kcn && d_vcn) && !(qsa_kv_q8 && d_kcq && d_vcq))
      return false;
    QsaVSegs kvsg{};
    IdxVSegs isg{};
    isg.n = nseg;
    int max_nblk = 0;
    for (int s = 0; s < nseg; s++) {
      const int t = sl[s];
      if (!slot_spec_snap(t) || slot_cut_r_(t) || slot_vsnap_row0_(t) != voffs[s])
        return false;
      const int P = Ps[s], base = bases[s];
      const int* ptab = slot_ptab_eff(t, P);
      kvsg.s[s] = QsaVSeg{ptab, nullptr, base, base, P, voffs[s]};
      for (int r = 0; r < P; r++) kvsg.rowseg[voffs[s] + r] = (signed char)s;
      const int b0 = base / 4, nb = (base + P) / 4;
      isg.s[s] = IdxVSeg{ptab, slot_d_iraw(t) + (size_t)qi * 512, base, P, voffs[s], b0, nb};
      if (nb - b0 > max_nblk) max_nblk = nb - b0;
    }
    rope_tab_ensure_all(g_cfg.rope_theta, 64);
    KP_SUB("qsa:idx");
    launch_k_rope_cs_vseg((R * 32 + 255) / 256, 1, 1, 256, 0, d_ropecs, kvsg, R, g_str);
    if (index_q8()) {
      int8_t* keys8 = d_ik8 + (size_t)qi * ik_layer_blocks * 128;
      float* keys_s = d_iks + (size_t)qi * ik_layer_blocks;
      if (max_nblk > 0)
        launch_k_index_pool_vseg(dim3(max_nblk, nseg), 128, 0, g_str, d_iproj,
                                 d_inorm + qi * 256 + 128, nullptr, g_cfg.norm_eps,
                                 g_cfg.rope_theta, d_ropecs, isg, nullptr, keys8, keys_s);
      launch_k_index_ring_vseg(dim3(4, nseg), 128, 0, g_str, d_iproj, isg);
      launch_k_iproj_snap(R, 1, 1, 128, 0, d_iproj,
                          d_iproj_snap + (size_t)qi * kVSnapRows * 128, R, g_str);
      for (int s = 0; s < nseg; s++) {
        const int P = Ps[s], base = bases[s], r0 = voffs[s];
        const int a0 = std::max(g_index_first, base);
        const int total_count = base + P - a0;
        const int nb = (base + P) / 4;
        if (total_count > 0 && nb > 0) {
          float* const iproj = d_iproj + (size_t)r0 * 640;
          int8_t* const iq8 = d_iq8 + (size_t)r0 * 512;
          float* const iqs = d_iqs + (size_t)r0 * 4;
          int* const iselb = d_iselected + (size_t)r0 * g_index_budget;
          float2* const ropecs = d_ropecs + (size_t)r0 * 32;
          launch_k_index_q(dim3(P, 4), 128, 0, g_str, iproj, d_inorm + qi * 256, nullptr,
                           P, g_cfg.norm_eps, g_cfg.rope_theta, nullptr, base, ropecs,
                           nullptr, nullptr, nullptr, iq8, iqs);
          run_index_vg_q8_chunked(iq8 + (size_t)(a0 - base) * 512,
                                  iqs + (size_t)(a0 - base) * 4, keys8, keys_s,
                                  iselb + (size_t)(a0 - base) * g_index_budget, nb, a0,
                                  total_count, isg.s[s].ptab);
        }
      }
    } else {
      float* keys = d_ik + (size_t)qi * ik_layer_blocks * 128;
      uint16_t* keys16 = d_ikh ? d_ikh + (size_t)qi * ik_layer_blocks * 128 : nullptr;
      if (max_nblk > 0)
        launch_k_index_pool_vseg(dim3(max_nblk, nseg), 128, 0, g_str, d_iproj,
                                 d_inorm + qi * 256 + 128, keys, g_cfg.norm_eps,
                                 g_cfg.rope_theta, d_ropecs, isg, keys16);
      launch_k_index_ring_vseg(dim3(4, nseg), 128, 0, g_str, d_iproj, isg);
      launch_k_iproj_snap(R, 1, 1, 128, 0, d_iproj,
                          d_iproj_snap + (size_t)qi * kVSnapRows * 128, R, g_str);
      for (int s = 0; s < nseg; s++) {
        const int P = Ps[s], base = bases[s], r0 = voffs[s];
        const int a0 = std::max(g_index_first, base);
        const int nb = (base + P) / 4;
        if (a0 < base + P && nb > 0) {
          float* const iproj = d_iproj + (size_t)r0 * 640;
          float* const iq = d_iq + (size_t)r0 * 512;
          uint16_t* const iqh = d_iqh ? d_iqh + (size_t)r0 * 512 : nullptr;
          int* const iselb = d_iselected + (size_t)r0 * g_index_budget;
          float2* const ropecs = d_ropecs + (size_t)r0 * 32;
          launch_k_index_q(dim3(P, 4), 128, 0, g_str, iproj, d_inorm + qi * 256, iq,
                           P, g_cfg.norm_eps, g_cfg.rope_theta, nullptr, base, ropecs,
                           nullptr, nullptr, iqh);
          const float* skeys = keys;
          if (isg.s[s].ptab) {
            launch_k_ik_gather(nb, 128, 0, g_str, keys, isg.s[s].ptab, d_ikg, nb);
            skeys = d_ikg;
          }
          const int grid = g_index_first +
                           (a0 - g_index_first + INDEX_BATCH - 1) / INDEX_BATCH * INDEX_BATCH;
          for (int first = a0; first < base + P;) {
            int nxt = first < grid ? min(grid, base + P) : min(first + INDEX_BATCH, base + P);
            int count = nxt - first;
            int* const selrow = iselb + (size_t)(first - base) * g_index_budget;
            if (getenv("QWENOX_INDEX_OLDSEL") == nullptr) {
              if (index_score64)
                launch_k_index_scores_t64(index_t64_grid(nb, count), 256, 0, g_str,
                                          iq + (size_t)(first - base) * 512, skeys, d_iscores, nb,
                                          count, first);
              else
                launch_k_index_scores_tiled(dim3((nb + 31) / 32, (count + 15) / 16), 256, 0, g_str,
                                            iq + (size_t)(first - base) * 512, skeys, d_iscores, nb,
                                            count, first);
              if ((first + count) / 4 <= 8192)
                launch_k_index_select_rs_true(count, 256, 0, g_str, d_iscores, nb, selrow, first);
              else if (index_sel2p)
                launch_k_index_select_2p(count, 256, 0, g_str, d_iscores, nb, selrow, first);
              else if (index_stream_select)
                launch_k_index_select_stream_true(count, 256, 0, g_str, d_iscores, nb, selrow,
                                                  first);
              else
                index_select_rocprim<true>(d_iscores, nb, selrow, first, count);
            } else {
              const float one = 1.f, zero = 0.f;
              rocblas_sgemm(rbh, rocblas_operation_transpose, rocblas_operation_none, nb, count * 4,
                            128, &one, skeys, 128, iq + (size_t)(first - base) * 512, 128, &zero,
                            d_iscores, nb);
              index_select(d_iscores, nb, selrow, first, count);
            }
            first = nxt;
          }
        }
      }
    }
    KP_SUB_END();
    char buf[128];
    snprintf(buf, sizeof buf, "layers.%d.self_attn.q_norm.weight", l);
    float* qnw = ensure_norm256(buf);
    snprintf(buf, sizeof buf, "layers.%d.self_attn.k_norm.weight", l);
    float* knw = ensure_norm256(buf);
    const size_t qsa_off = (size_t)qi * kv_layer_rows * 512;
    const int hq = g_cfg.qsa_hq;
    KP_SUB("qsa:prep");
    launch_k_qsa_qsplit_v3(hq, R, 1, 256, 0, d_qgb, qnw, d_qsb, d_gsb, 256, g_cfg.norm_eps, 0,
                           d_ropecs, g_str);
    launch_k_qsa_kprep_v1(2, R, 1, 256, 0, d_kbb, knw, d_kbb, nullptr, g_cfg.norm_eps, 0, d_ropecs,
                          nullptr, g_str);
    if (qsa_kv_nvfp4)
      launch_k_store_kv_nvfp4_vseg(R * 4, 1, 1, 128, 0, d_kbb, d_vbb, d_kcn + qsa_off / 16,
                                   d_vcn + qsa_off / 16, R, kvsg, g_str);
    else
      launch_k_store_kv_q8_vseg(R * 4, 1, 1, 128, 0, d_kbb, d_vbb, d_kcq + qsa_off / 32,
                                d_vcq + qsa_off / 32, R, kvsg, g_str);
    KP_SUB_END();
    return true;
  }
  // QSA q/k/v + indexer projections / o_proj over P batch rows (row-invariant
  // gemv: one R-row call == per-segment calls bit for bit). Batched verify
  // hoists these out of the per-segment loop (state_only below).
  void qsa_proj_in_b(int l, int qi, int P) {
    char buf[128];
    KP_SUB("qsa:proj");
    // Indexer projection only on the bf16/quantized gemm path: the fp32
    // iproj_sgemm switches kernel family at P > 8 (gemv -> rocBLAS, not
    // bit-exact), so under index_f32 it stays per segment (qsa_idx_b).
    if (!qsa_dense && !index_f32) {
      snprintf(buf, sizeof buf, "layers.%d.self_attn.indexer.index_qk_proj.weight", l);
      gemm(wview(ckpt.at(buf)), d_xb, d_iproj, P);
    }
    snprintf(buf, sizeof buf, "layers.%d.self_attn.q_proj.weight", l);
    const WView wq = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "layers.%d.self_attn.k_proj.weight", l);
    const WView wk = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "layers.%d.self_attn.v_proj.weight", l);
    const WView wv = wview(ckpt.at(buf));
    static const bool ht_proj_fuse_qsa_in = !env_zero("QWENOX_HT_PROJ_FUSE");
    bool qsa_ht_fused = false;
    if (ht_proj_fuse_qsa_in && !getenv("QWENOX_NO_GEMVMR") && P >= 2 && P <= gemvmr_maxp() &&
        is_ht_dtype(wq.dtype) && wk.dtype == wq.dtype && wv.dtype == wq.dtype &&
        wq.cols == (uint64_t)g_cfg.d && wk.cols == (uint64_t)g_cfg.d &&
        wv.cols == (uint64_t)g_cfg.d) {
      const int minp = (wq.dtype == 26 || wq.dtype == 27) ? ht4_wmma_minp() : 1;
      if (P <= 4 && (!dense_wmma_on() || P < minp)) {
        const WView ws[3] = {wq, wk, wv};
        float* const ys[3] = {d_qgb, d_kbb, d_vbb};
        qsa_ht_fused = ht_gemv_multi_p(ws, ys, 3, d_xb, P);
      } else if (dense_wmma_on() && P >= minp && P <= kHtWmmaMaxP) {
        gemm(wq, d_xb, d_qgb, P);
        qsa_ht_fused = ht_wmma_pair(wk, wv, d_xb, false, (uint64_t)g_cfg.d, d_kbb, d_vbb, wk.rows,
                                    P, wv.rows);
        if (!qsa_ht_fused) {
          gemm(wk, d_xb, d_kbb, P);
          gemm(wv, d_xb, d_vbb, P);
          qsa_ht_fused = true;
        }
      }
    }
    if (!qsa_ht_fused) {
      gemm(wq, d_xb, d_qgb, P);
      gemm(wk, d_xb, d_kbb, P);
      gemm(wv, d_xb, d_vbb, P);
    }
    KP_SUB_END();
  }
  void qsa_proj_out_b(int l, int P) {
    char buf[128];
    KP_SUB("qsa:oproj");
    snprintf(buf, sizeof buf, "layers.%d.self_attn.o_proj.weight", l);
    gemm(wview(ckpt.at(buf)), d_attnb, d_yb, P, 0, nullptr);
    KP_SUB_END();
  }

  // Graphable remainder of qsa_b (P3-B): dvb = device base mirror (graph
  // capture) or nullptr (direct execution, identical scalar path).
  // defer_attn (batched verify, with state_only): stop after the KV store —
  // the caller runs every segment's attention + output gate in one launch
  // (qsa_attn_vseg). Only the bf16-KV non-loop path supports it.
  void qsa_main_b(int l, int qi, int P, int base, const int* dvb, int slot = -1,
                  int r0 = 0, bool state_only = false, bool defer_attn = false) {
    char buf[128];
    // D2-S1c: slot >= 0 runs the segment on that slot's state (page table,
    // snap flag) with explicit scalar base (no d_vbase); r0 shifts the
    // batch-row bases of the [BP] workspaces. slot == -1 && r0 == 0 is the
    // old call, unchanged.
    const int bs = slot < 0 ? bound_ : slot;
    const bool vseg = slot >= 0;
    if (vseg) dvb = nullptr;  // graph capture is bound-slot only
    const int gd = g_cfg.d, hq = g_cfg.qsa_hq, qq = g_cfg.qsa_q(), qqg = g_cfg.qsa_qg();
    float* const xb = d_xb + (size_t)r0 * gd;
    float* const qgb = d_qgb + (size_t)r0 * qqg;
    float* const kbb = d_kbb + (size_t)r0 * 512;
    float* const vbb = d_vbb + (size_t)r0 * 512;
    float* const qsb = d_qsb + (size_t)r0 * qq;
    float* const gsb = d_gsb + (size_t)r0 * qq;
    float* const attnb = d_attnb + (size_t)r0 * qq;
    float* const yb = d_yb + (size_t)r0 * gd;
    if (!vseg) hess_acc_l(l, "attn_in", xb, P, gd);
    uint16_t* const xbf16b = d_xbf16b + (size_t)r0 * qq;
    int* const iselb = d_iselected + (size_t)r0 * g_index_budget;
    float2* const ropecs = d_ropecs + (size_t)r0 * 32;
    KvSeqTable& seq = slot_kv_seq(bs);
    const int* const ptabc = slot_ptab_eff(bs, P);
    const int sovr = vseg ? (slot_spec_snap(bs) ? 1 : 0) : -1;
    bool padded = false;
    const uint16_t* attn_bf = nullptr;  // gated o_proj input already in bf16
    static const bool gate_bf16_on = !env_zero("QWENOX_QSA_GATE_BF16");
    const bool verify_qsa = spec_row_invariant &&
                            (slot_spec_snap(bs) || slot_ngram_verify_active(bs));
    const bool gate_bf16 = !qsa_loop && gate_bf16_on && P > 8 && !vseg && !verify_qsa;
    const bool qsa_q_bf16 = !state_only && gate_bf16 && P >= 1024 && lt_bf16_on(2);
    if (!state_only) {
    KP_SUB("qsa:proj");
    snprintf(buf, sizeof buf, "layers.%d.self_attn.q_proj.weight", l);
    const WView wq = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "layers.%d.self_attn.k_proj.weight", l);
    const WView wk = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "layers.%d.self_attn.v_proj.weight", l);
    const WView wv = wview(ckpt.at(buf));
    static const bool q8_fuse_qsa = !env_zero("QWENOX_Q8_FUSE");
    bool qsa_fused = false;
    if (q8_fuse_qsa && !qsa_q_bf16 && P >= 1 && P <= 8 &&
        wq.dtype == 25 && wk.dtype == 25 && wv.dtype == 25 &&
        wq.cols == (uint64_t)gd && wk.cols == (uint64_t)gd && wv.cols == (uint64_t)gd &&
        (gd & 127) == 0 &&
        ((((uintptr_t)xb | (uintptr_t)qgb | (uintptr_t)kbb | (uintptr_t)vbb) & 15) == 0)) {
#ifdef QWENOX_NPU
      const bool has_npu = npu_qg_pend_rows(l) > 0;
#else
      const bool has_npu = false;
#endif
      if (!has_npu) {
        Q8G4Mat4 m{};
        m.w[0] = wq.data;
        m.y[0] = qgb;
        m.rows[0] = wq.rows;
        m.w[1] = wk.data;
        m.y[1] = kbb;
        m.rows[1] = wk.rows;
        m.w[2] = wv.data;
        m.y[2] = vbb;
        m.rows[2] = wv.rows;
        m.n = 3;
        const bool use_bf16 = (xf16_src == xb && xf16_P >= P && xf16_K == gd &&
                               xf16_xs == gd && (((uintptr_t)d_xbf16 & 15) == 0));
        qsa_fused = q8g32_g4_wmma_fused4_st(P, use_bf16, m,
                                            use_bf16 ? (const void*)d_xbf16 : (const void*)xb,
                                            (uint64_t)gd, (uint64_t)gd, g_str);
      }
    }
    if (!qsa_fused && q8_fuse_qsa && !qsa_q_bf16 && P >= 1 && P <= 8 &&
        wq.dtype == 8 && wk.dtype == 8 && wv.dtype == 8 &&
        wq.cols == (uint64_t)gd && wk.cols == (uint64_t)gd && wv.cols == (uint64_t)gd &&
        (gd % 32) == 0 &&
        ((((uintptr_t)xb | (uintptr_t)qgb | (uintptr_t)kbb | (uintptr_t)vbb) & 15) == 0)) {
#ifdef QWENOX_NPU
      const bool has_npu = npu_qg_pend_rows(l) > 0;
#else
      const bool has_npu = false;
#endif
      if (!has_npu) {
        Q8Mat4 m{};
        m.q[0] = (const int8_t*)wq.data;
        m.s[0] = (const __half*)(wq.data + wq.rows * wq.cols);
        m.y[0] = qgb;
        m.rows[0] = wq.rows;
        m.q[1] = (const int8_t*)wk.data;
        m.s[1] = (const __half*)(wk.data + wk.rows * wk.cols);
        m.y[1] = kbb;
        m.rows[1] = wk.rows;
        m.q[2] = (const int8_t*)wv.data;
        m.s[2] = (const __half*)(wv.data + wv.rows * wv.cols);
        m.y[2] = vbb;
        m.rows[2] = wv.rows;
        m.n = 3;
        const bool use_bf16 = (xf16_src == xb && xf16_P >= P && xf16_K == gd &&
                               xf16_xs == gd && (((uintptr_t)d_xbf16 & 15) == 0));
        const int lpr = (gd >= 4096 || (gd >= 2048 && gd % 1024 == 0)) ? 32 : 16;
        q8g32_gemv_fused4_st(P, use_bf16, lpr, m, use_bf16 ? (const void*)d_xbf16 : (const void*)xb,
                             (uint64_t)gd, (uint64_t)gd, g_str);
        qsa_fused = true;
      }
    }
    if (!qsa_fused) {
      static const bool ht_proj_fuse_qsa = !env_zero("QWENOX_HT_PROJ_FUSE");
#ifdef QWENOX_NPU
      const int nqg = npu_qg_pend_rows(l);  // M4：NPU 已覆盖的行数
#else
      const int nqg = 0;
#endif
      bool qsa_ht_fused = false;
      if (ht_proj_fuse_qsa && !qsa_q_bf16 && nqg == 0 && !getenv("QWENOX_NO_GEMVMR") &&
          P >= 2 && P <= gemvmr_maxp() && is_ht_dtype(wq.dtype) && wk.dtype == wq.dtype &&
          wv.dtype == wq.dtype && wq.cols == (uint64_t)gd && wk.cols == (uint64_t)gd &&
          wv.cols == (uint64_t)gd) {
        const int minp = (wq.dtype == 26 || wq.dtype == 27) ? ht4_wmma_minp() : 1;
        if (P <= 4 && (!dense_wmma_on() || P < minp)) {
          const WView ws[3] = {wq, wk, wv};
          float* const ys[3] = {qgb, kbb, vbb};
          qsa_ht_fused = ht_gemv_multi_p(ws, ys, 3, xb, P);
        } else if (dense_wmma_on() && P >= minp && P <= kHtWmmaMaxP) {
          gemm(wq, xb, qgb, P);
          qsa_ht_fused = ht_wmma_pair(wk, wv, xb, false, (uint64_t)gd, kbb, vbb, wk.rows, P,
                                      wv.rows);
          if (!qsa_ht_fused) {
            gemm(wk, xb, kbb, P);
            gemm(wv, xb, vbb, P);
            qsa_ht_fused = true;
          }
        }
      }
      if (!qsa_ht_fused) {
#ifdef QWENOX_NPU
        if (nqg > 0) {
          if (P > nqg)  // 尾部行 GPU 补（GEMM 行独立），与 NPU 并行
            gemm(wq, xb + (size_t)nqg * 2560,
                 qgb + (size_t)nqg * 12288, P - nqg);
        } else
#endif
        gemm(wq, xb, qgb, P, 0, nullptr, qsa_q_bf16 ? (uint16_t*)qgb : nullptr);
        gemm(wk, xb, kbb, P);
        gemm(wv, xb, vbb, P);
      }
    }
    KP_SUB_END();
    }
    snprintf(buf, sizeof buf, "layers.%d.self_attn.q_norm.weight", l);
    float* qnw = ensure_norm256(buf);
    snprintf(buf, sizeof buf, "layers.%d.self_attn.k_norm.weight", l);
    float* knw = ensure_norm256(buf);
    // kv_layer_rows == maxctx unless paged (FP32 or BF16 cache, A1c)
    const size_t qsa_off = (size_t)qi * kv_layer_rows * 512;
    if (!qsa_loop) {
      rope_tab_ensure_all(g_cfg.rope_theta, 64);
      if (vseg)  // per-segment rows [r0, r0+P); the bound slot's (base, P)
        // table cache stays untouched
        launch_k_rope_cs((P * 32 + 255) / 256, 1, 1, 256, 0, ropecs, base, P, nullptr, g_str);
      else
        ensure_rope_cs(base, P);
      // fused: qsplit+rope (K1) and knorm+rope[+bf16 store] (K2), bit-exact
      // vs the previous qsplit / rmsnorm_zc / rope_b x2 / convert chain
      // P > 8: o_proj takes the dequant->bf16->GEMM path (P <= 8 would run
      // the multi-row GEMV on fp32 x), so the output gate + bf16 convert fuse
      // into k_sigmoid_gate_bf16_v4, which reads the gate half of d_qgb
      // directly (qsplit skips its gs copy). QWENOX_QSA_GATE_BF16=0 disables.
#ifdef QWENOX_NPU
      npu_qg_finish_q(l);  // M4：qsplit 读 q 半前收尾（qsa:idx+k/v 已盖窗口）
#endif
      KP_SUB("qsa:prep");
      if (qsa_q_bf16)
        launch_k_qsa_qsplit_v2(hq, P, 1, 256, 0, reinterpret_cast<const uint16_t*>(qgb), qnw, qsb, nullptr, 256, g_cfg.norm_eps, base, ropecs, g_str);
      else
        launch_k_qsa_qsplit_v3(hq, P, 1, 256, 0, qgb, qnw, qsb, gate_bf16 ? nullptr : gsb, 256, g_cfg.norm_eps, base, ropecs, g_str);
#ifdef QWENOX_NPU
      npu_qg_submit_g(l, xb);  // M4：gate 半趁 qsa:flash（~200ms）跑
#endif
      static const bool sk_fuse_q = !env_zero("QWENOX_SPLITK_FUSE");
      static const bool sk_gemm_ok_q = getenv("QWENOX_GEMM_RB") == nullptr &&
                                       getenv("QWENOX_GEMM_NO_K64") == nullptr;
      static const bool qsa_gate_fuse_on = !env_zero("QWENOX_QSA_GATE_FUSE");
      const bool qsa_sk2 = !state_only && !lt_bf16_on(1) && sk_fuse_q && sk_gemm_ok_q &&
                           gemm_splitk_on() && g_cfg.d == 2560 && qq == 6144 && P >= 8192 && d_skx;
#ifdef QWENOX_NPU
      const bool try_gate_fuse = false;
#else
      const bool try_gate_fuse = qsa_gate_fuse_on && gate_bf16 && qsa_q_bf16 && !qsa_sk2 && !defer_attn;
#endif
      const uint16_t* const fg_qg = try_gate_fuse ? reinterpret_cast<const uint16_t*>(qgb) : nullptr;
      uint16_t* const fg_out = try_gate_fuse ? xbf16b : nullptr;
      bool gate_fused_done = false;
      int dense_P = qsa_dense ? P : min(P, std::max(0, g_index_first - base));
      if (qsa_kv_q8) {
        auto* kc = d_kcq + qsa_off / 32;
        auto* vc = d_vcq + qsa_off / 32;
        launch_k_qsa_kprep_v1(2, P, 1, 256, 0, kbb, knw, kbb, nullptr, g_cfg.norm_eps, base, ropecs, nullptr, g_str);
        launch_k_store_kv_q8(P * 4, 1, 1, 128, 0, kbb, vbb, kc, vc, P, base, ptabc, dvb, g_str);
        KP_SUB_END();
        // Expand after the canonical Q8 store. Reuse this layer's scratch
        // only for ordinary prefill; verify keeps its row-invariant Q8 math.
        const bool expand = q8_prefill_expand && P >= q8_prefill_min &&
                            !vseg && !dvb && !defer_attn && !state_only &&
                            !slot_spec_snap(bs) && !slot_ngram_verify_active(bs);
        if (expand) {
          KP_SUB("qsa:expand");
          const int n = base + P;
          launch_k_q8_prefill_expand(((n + 3) / 4 * 16 + 3) / 4, 1, 1, 128, 0, kc, vc, d_q8pk, d_q8pvt, n, ptabc, g_str);
          KP_SUB_END();
        }
        KP_SUB("qsa:flash");
        if (expand)
          gate_fused_done = qsa_flash_b<uint16_t>(d_q8pk, nullptr, P, dense_P, base,
                               d_q8pvt, nullptr, nullptr, r0, sovr, true, fg_qg, fg_out);
        else if (!defer_attn)
          qsa_flash_b(kc, vc, P, dense_P, base, nullptr, ptabc, dvb, r0, sovr);
        KP_SUB_END();
        if (defer_attn) return;
      } else if (qsa_kv_nvfp4) {
        auto* kc = d_kcn + qsa_off / 16;
        auto* vc = d_vcn + qsa_off / 16;
        launch_k_qsa_kprep_v1(2, P, 1, 256, 0, kbb, knw, kbb, nullptr, g_cfg.norm_eps, base, ropecs, nullptr, g_str);
        launch_k_store_kv_nvfp4(P * 4, 1, 1, 128, 0, kbb, vbb, kc, vc, P, base, ptabc, dvb, g_str);
        KP_SUB_END();
        const bool expand = q8_prefill_expand && P >= q8_prefill_min &&
                            !vseg && !dvb && !defer_attn && !state_only &&
                            !slot_spec_snap(bs) && !slot_ngram_verify_active(bs);
        if (expand) {
          KP_SUB("qsa:expand");
          const int n = base + P;
          launch_k_nvfp4_prefill_expand(((n + 3) / 4 * 16 + 3) / 4, 1, 1, 128, 0, kc, vc, d_q8pk, d_q8pvt, n, ptabc, g_str);
          KP_SUB_END();
        }
        KP_SUB("qsa:flash");
        if (expand)
          gate_fused_done = qsa_flash_b<uint16_t>(d_q8pk, nullptr, P, dense_P, base,
                               d_q8pvt, nullptr, nullptr, r0, sovr, true, fg_qg, fg_out);
        else if (!defer_attn)
          qsa_flash_b(kc, vc, P, dense_P, base, nullptr, ptabc, dvb, r0, sovr);
        KP_SUB_END();
        if (defer_attn) return;
      } else if (qsa_kv_fp16) {
        auto* kc = fp16_kc(qsa_off);
        auto* vc = fp16_vc(qsa_off);
        uint16_t* vct = vct_layer(qi);
        launch_k_qsa_kprep_v1(2, P, 1, 256, 0, kbb, knw, kbb, nullptr, g_cfg.norm_eps, base, ropecs, nullptr, g_str);
        launch_k_store_kv_fp16(P * 2, 1, 1, 256, 0, kbb, vbb, kc, vc, P, base, ptabc, dvb, nullptr, g_str);
        if (vct) {
          // BTV 孪生：fp16 位流的转置 V，与 bf16 路径同布局同边缘语义
          // （部分块 slot < base 保留、>= base+P 清零）。
          if (dvb) {  // P3-B graph capture: baked worst-case grid, in-kernel mask
            launch_k_f32_to_bf16_v4_bt_pd_v1((unsigned)(((((size_t)P + 6) / 4 + 1) *
                                                     512 + 255) /
                                                    256), 1, 1, 256, 0, vbb, vct, ptabc, P, 512, dvb, g_str);
          } else if (!kv_paged) {
            const int btb = (base + P + 3) / 4 - base / 4;
            launch_k_f32_to_bf16_v4_bt_v1((unsigned)(((size_t)btb * 512 + 255) / 256), 1, 1, 256, 0, vbb, vct, 512, P, 512, base, nullptr, g_str);
          } else {
            kv_runs_seq(seq, base, base + P, KV_PAGE, [&](int lr, size_t prz, int n) {
              const int pr = (int)prz;
              const size_t so = (size_t)(lr - base) * 512;
              launch_k_f32_to_bf16_v4_bt_v1((unsigned)(((size_t)((pr + n + 3) / 4 - pr / 4) * 512 + 255) /
                                 256), 1, 1, 256, 0, vbb + so, vct, 512, n, 512, pr, nullptr, g_str);
            });
          }
        }
        KP_SUB_END();
        KP_SUB("qsa:flash");
        if (!defer_attn)
          gate_fused_done = qsa_flash_b(kc, vc, P, dense_P, base, vct, ptabc, dvb, r0, sovr, fg_qg, fg_out);
        KP_SUB_END();
      } else if (qsa_kv_fp32) {
        float* kc = d_kc + qsa_off;
        float* vc = d_vc + qsa_off;
        launch_k_qsa_kprep_v1(2, P, 1, 256, 0, kbb, knw, kbb, nullptr, g_cfg.norm_eps, base, ropecs, nullptr, g_str);
        // absolute positions base..base+P-1 are logically contiguous: one bulk
        // copy (unpaged) or one copy per physically contiguous page run
        if (dvb) {  // P3-B graph capture: device-side base + page mapping
          launch_k_kv_rows_store_pd(P, 1, 1, 128, 0, kc, kbb, ptabc, P, dvb, g_str);
          launch_k_kv_rows_store_pd(P, 1, 1, 128, 0, vc, vbb, ptabc, P, dvb, g_str);
        } else {
          kv_rows_store_seq(seq, kc, kbb, base, P);
          kv_rows_store_seq(seq, vc, vbb, base, P);
        }
        KP_SUB_END();
        KP_SUB("qsa:flash");
        qsa_flash_b(kc, vc, P, dense_P, base, nullptr, ptabc, dvb, r0, sovr);
        KP_SUB_END();
      } else {
        uint16_t* kc = d_kcb + qsa_off;
        uint16_t* vc = d_vcb + qsa_off;
        uint16_t* vct = vct_layer(qi);
        if (!kv_paged) {
          launch_k_qsa_kprep_v2(2, P, 1, 256, 0, kbb, knw, kbb, dvb ? kc : kc + (size_t)base * 512, g_cfg.norm_eps, base, ropecs, dvb, g_str);
          // absolute positions base..base+P-1 are contiguous: one bulk convert
          launch_k_f32_to_bf16_v4((unsigned)(((size_t)P * 128 + 255) / 256), 1, 1, 256, 0, vbb, dvb ? vc : vc + (size_t)base * 512, 512, P, 512, dvb, g_str);
          if (vct) {
            // dvb: baked worst-case grid (base mod 4 unknown at capture)
            const int btb = dvb ? (P + 6) / 4 + 1 : (base + P + 3) / 4 - base / 4;
            launch_k_f32_to_bf16_v4_bt_v2((unsigned)(((size_t)btb * 512 + 255) / 256), 1, 1, 256, 0, vbb, vct, 512, P, 512, base, dvb, g_str);
          }
        } else {
          // A1c paged: kprep writes the fp32 K rows only (kprep<true> stores
          // f2bf of exactly those values, so converting afterwards is the same
          // bits), then K / V / transposed V are converted per physically
          // contiguous page run. The transposed-V kernel is called with the
          // run's physical base: a page holds whole 4-token blocks, so the
          // slot (pos & 3) and the partial-edge-block masking are unchanged and
          // block pr/4 is the physical block ik_blk(lr/4).
          launch_k_qsa_kprep_v1(2, P, 1, 256, 0, kbb, knw, kbb, nullptr, g_cfg.norm_eps, base, ropecs, nullptr, g_str);
          if (dvb) {  // P3-B graph capture: one launch per output, device-side
                      // base + page mapping (same bits as the per-run loop)
            const unsigned g = (unsigned)(((size_t)P * 128 + 255) / 256);
            launch_k_f32_to_bf16_v4_pd(g, 1, 1, 256, 0, kbb, kc, ptabc, P, 512, dvb, g_str);
            launch_k_f32_to_bf16_v4_pd(g, 1, 1, 256, 0, vbb, vc, ptabc, P, 512, dvb, g_str);
            if (vct)  // baked worst-case grid; the kernel masks by *dvb
              launch_k_f32_to_bf16_v4_bt_pd_v2((unsigned)(((((size_t)P + 6) / 4 + 1) *
                                                   512 + 255) /
                                                  256), 1, 1, 256, 0, vbb, vct, ptabc, P, 512, dvb, g_str);
          } else {
            kv_runs_seq(seq, base, base + P, KV_PAGE, [&](int lr, size_t prz, int n) {
              const int pr = (int)prz;
              const size_t so = (size_t)(lr - base) * 512;
              const unsigned g = (unsigned)(((size_t)n * 128 + 255) / 256);
              launch_k_f32_to_bf16_v4(g, 1, 1, 256, 0, kbb + so, kc + prz * 512, 512, n, 512, nullptr, g_str);
              launch_k_f32_to_bf16_v4(g, 1, 1, 256, 0, vbb + so, vc + prz * 512, 512, n, 512, nullptr, g_str);
              if (vct)
                launch_k_f32_to_bf16_v4_bt_v2((unsigned)(((size_t)((pr + n + 3) / 4 - pr / 4) *
                                                  512 + 255) /
                                                     256), 1, 1, 256, 0, vbb + so, vct, 512, n, 512, pr, nullptr, g_str);
            });
          }
        }
        KP_SUB_END();
        if (defer_attn) return;  // KV is stored; attention + gate batched later
        KP_SUB("qsa:flash");
        const bool allow_pad = !vseg && !state_only && !r0 && yb == d_yb && pad_oproj(P);
        gate_fused_done = qsa_flash_b(kc, vc, P, dense_P, base, vct, ptabc, dvb, r0, sovr,
                                      false, fg_qg, fg_out, allow_pad ? &padded : nullptr);
        KP_SUB_END();
      }
      if (gate_fused_done) {
        attn_bf = padded ? reinterpret_cast<const uint16_t*>(d_qkvb) : xbf16b;
      } else {
        KP_SUB("qsa:gate");
        if (gate_bf16) {  // see qsplit above
#ifdef QWENOX_NPU
          npu_qg_finish_g(l);  // M4：qsa:flash 已跑完，收尾 gate 半
#endif
          const uint64_t n4 = (uint64_t)P * qq / 4;
          if (qsa_sk2) {
            if (qsa_q_bf16)
              launch_k_sigmoid_gate_bf16_v4_v1((unsigned)((n4 + 255) / 256), 1, 1, 256, 0, attnb, reinterpret_cast<const uint16_t*>(qgb), d_skx, n4, P, g_str, qq);
            else
              launch_k_sigmoid_gate_bf16_v4_v2((unsigned)((n4 + 255) / 256), 1, 1, 256, 0, attnb, qgb, d_skx, n4, P, g_str, qq);
            attn_bf = d_skx;
          } else {
            if (qsa_q_bf16)
              launch_k_sigmoid_gate_bf16_v4_v3((unsigned)((n4 + 255) / 256), 1, 1, 256, 0, attnb, reinterpret_cast<const uint16_t*>(qgb), xbf16b, n4, 0, g_str, qq);
            else
              launch_k_sigmoid_gate_bf16_v4_v4((unsigned)((n4 + 255) / 256), 1, 1, 256, 0, attnb, qgb, xbf16b, n4, 0, g_str, qq);
            attn_bf = xbf16b;
          }
        } else {
          launch_k_sigmoid_gate((P * qq + 255) / 256, 1, 1, 256, 0, attnb, gsb, attnb, P * qq, g_str);
        }
        KP_SUB_END();
      }
    } else {
#ifdef QWENOX_NPU
      npu_qg_finish_all(l, xb);  // M4：loop 逐 token 读 qg 全部
#endif
      for (int t = 0; t < P; t++) {
        const int* pabs = d_posarr + base + t;  // absolute position
        const float* qg = qgb + (size_t)t * qqg;
        float* qs = qsb + (size_t)t * qq;
        float* gs = gsb + (size_t)t * qq;
        float* kb = kbb + (size_t)t * 512;
        float* vb = vbb + (size_t)t * 512;
        float* att = attnb + (size_t)t * qq;
        launch_k_qsa_qsplit_v1(hq, 1, 1, 256, 0, qg, qnw, qs, gs, 256, g_cfg.norm_eps, 0, nullptr, g_str);
        launch_k_rmsnorm_zc_grouped_v1(2, 1, 1, 256, 0, kb, knw, kb, 256, g_cfg.norm_eps, 1, nullptr, g_str);
        launch_k_rope((hq * 32 + 127) / 128, 1, 1, 128, 0, qs, hq, 256, 64, pabs, g_cfg.rope_theta, nullptr, g_str);
        launch_k_rope((2 * 32 + 127) / 128, 1, 1, 128, 0, kb, 2, 256, 64, pabs, g_cfg.rope_theta, nullptr, g_str);
        if (qsa_kv_q8) {
          auto* kc = d_kcq + qsa_off / 32;
          auto* vc = d_vcq + qsa_off / 32;
          launch_k_store_kv_q8(4, 1, 1, 128, 0, kb, vb, kc, vc, 1, 0, ptabc, pabs, g_str);
          launch_k_qsa_step_v1(hq, 1, 1, 256, 0, qs, kc, vc, att, pabs, 256, 2, hq, qsa_dense ? nullptr : iselb + (size_t)t * g_index_budget, false, ptabc, g_str);
        } else if (qsa_kv_nvfp4) {
          auto* kc = d_kcn + qsa_off / 16;
          auto* vc = d_vcn + qsa_off / 16;
          launch_k_store_kv_nvfp4(4, 1, 1, 128, 0, kb, vb, kc, vc, 1, 0, ptabc, pabs, g_str);
          launch_k_qsa_step_v5(hq, 1, 1, 256, 0, qs, kc, vc, att, pabs, 256, 2, hq, qsa_dense ? nullptr : iselb + (size_t)t * g_index_budget, false, ptabc, g_str);
        } else if (qsa_kv_fp16) {
          auto* kc = fp16_kc(qsa_off);
          auto* vc = fp16_vc(qsa_off);
          launch_k_store_kv_fp16(2, 1, 1, 256, 0, kb, vb, kc, vc, 1, 0, ptabc, pabs, vct_layer(qi), g_str);
          launch_k_qsa_step_v2(hq, 1, 1, 256, 0, qs, kc, vc, att, pabs, 256, 2, hq, qsa_dense ? nullptr : iselb + (size_t)t * g_index_budget, false, ptabc, g_str);
        } else if (qsa_kv_fp32) {
          launch_k_store_kv(2, 1, 1, 256, 0, kb, vb, d_kc + qsa_off, d_vc + qsa_off, pabs, ptabc, g_str);
          launch_k_qsa_step_v3(hq, 1, 1, 256, 0, qs, d_kc + qsa_off, d_vc + qsa_off, att, pabs, 256, 2, hq, qsa_dense ? nullptr : iselb + (size_t)t * g_index_budget, false, ptabc, g_str);
        } else {
          launch_k_store_kv_bf16(2, 1, 1, 256, 0, kb, vb, d_kcb + qsa_off, d_vcb + qsa_off, pabs, vct_layer(qi), ptabc, g_str);
          launch_k_qsa_step_v4(hq, 1, 1, 256, 0, qs, d_kcb + qsa_off, d_vcb + qsa_off, att, pabs, 256, 2, hq, qsa_dense ? nullptr : iselb + (size_t)t * g_index_budget, false, ptabc, g_str);
        }
        launch_k_sigmoid_gate((qq + 255) / 256, 1, 1, 256, 0, att, gs, att, qq, g_str);
      }
    }
    if (state_only) {
      if (qsa_loop || attn_bf)  // hoisted o_proj needs the fp32 gated attnb
        throw std::runtime_error("qsa_main_b: state_only needs fp32 gate path");
    } else {
    KP_SUB("qsa:oproj");
    if (attn_bf) hess_acc_bf16_l(l, "attn_out", attn_bf, P, qq);
    else hess_acc_l(l, "attn_out", attnb, P, qq);
    snprintf(buf, sizeof buf, "layers.%d.self_attn.o_proj.weight", l);
    const bool direct_yb16 = P >= 1024 && lt_bf16_on(1) && gr_bf16 && inj_fuse_on() &&
                             !vseg && yb == d_yb && !getenv("QWENOX_GEMM_RB");
    const WView w = wview(ckpt.at(buf));
    if (padded)
      gemm_lt_bf16_run(gemm_wbf16(w), attn_bf, (uint16_t*)yb, w.rows, w.cols, P, 0, true);
    else
      gemm(w, attnb, yb, P, 0, attn_bf, direct_yb16 ? (uint16_t*)yb : nullptr);
    if (direct_yb16) yb_bf16_ = true;
    KP_SUB_END();
    }
  }

  // MoE: router batched; expert GEMVs grouped over P*k slots (naive: full
  // weight traffic per token — correct but slow; optimized in a later phase).
  // Returns true when the HC write-back of the moe output was fused into the
  // reduce (B2-1; only on the LUT sg_fuse paths with try_hcw set): R is
  // updated, acc/d_yb are not written and the caller skips gr_write_b.
  // ---- in-pass snapshot cuts (multi-cut, see cut_plan_ / chunk_cuts_) ----
  int cut_inpass_mode() const {
    // QWENOX_CUT_INPASS: unset / >=2 = all cuts in-pass; 1 = last cut only; 0 = off
    static const int mode = [] {
      const char* e = getenv("QWENOX_CUT_INPASS");
      return e ? atoi(e) : 2;
    }();
    return (mode > 0 && gdn_fused && !gdn_loop && !gdn_nosplit && gr_bf16 && !ple_loop)
               ? mode
               : 0;
  }
  bool cut_snap_supported() const { return cut_inpass_mode() > 0; }
  int clamp_chunk_for_cuts(int c0, int n) const {
    if (cut_plan_.empty() || n <= 0) return n;
    int cnt = 0;
    for (int cc : cut_plan_) {
      if (cc <= c0) continue;
      if (cc > c0 + n) break;
      if (++cnt == kMaxChunkCuts) return cc - c0;
    }
    return n;
  }
  // chunk start: carve per-cut shadow state from the bound slot's d_ckpt and
  // acquire pinned host S buffers for every cut in (base, base + P].
  void cut_begin_chunk(int base, int P) {
    chunk_cuts_.clear();
    cut_r_ = 0;
    if (cut_plan_.empty()) return;
    const int nqsa = g_cfg.layers / 4, ngdn = g_cfg.layers - nqsa;
    const int hv = g_cfg.gdn_hv, nqkv = g_cfg.gdn_nqkv(), rb = g_cfg.rb();
    const size_t conv_f = (size_t)ngdn * 3 * nqkv;
    const size_t ring_f = (size_t)9 * rb;
    const size_t iraw_f = d_iraw ? (size_t)nqsa * 4 * 128 : 0;
    const size_t cR_f = (size_t)g_cfg.branches * g_cfg.d;
    const size_t mir_f = d_miraw ? (size_t)4 * 128 : 0;
    const size_t stride_f = conv_f + ring_f + iraw_f + cR_f + mir_f;
    const size_t cap_f = (ckpt_S + ckpt_convst + ckpt_ring + ckpt_iraw) / 4;
    for (size_t i = 0; i < cut_plan_.size(); i++) {
      const int cc = cut_plan_[i];
      if (cc <= base) continue;
      if (cc > base + P) break;
      if ((chunk_cuts_.size() + 1) * stride_f > cap_f) break;
      CutShadow cs;
      cs.idx = (int)i;
      cs.abs = cc;
      cs.r = cc - base;
      float* p = d_ckpt + chunk_cuts_.size() * stride_f;
      cs.d_cconvst = p;
      p += conv_f;
      cs.d_cring = p;
      p += ring_f;
      cs.d_ciraw = iraw_f ? p : nullptr;
      p += iraw_f;
      cs.d_cR = p;
      p += cR_f;
      cs.d_cmiraw = mir_f ? p : nullptr;
      if (cut_alloc_s_fn) {
        cs.h_S = cut_alloc_s_fn((int)i, (size_t)ngdn * hv * 128 * 128);
        if (cs.h_S) {
          void* dp = nullptr;
          if (hipHostGetDevicePointer(&dp, cs.h_S, 0) == hipSuccess)
            cs.d_hS = (float*)dp;
          else
            (void)hipGetLastError();
        }
      }
      auto copy4 = [](float* dst, const float* src, size_t nf) {
        const size_t n4 = nf / 4;
        launch_k_cut_copy_f32x4((unsigned)((n4 + 255) / 256), 256, 0, g_str, (float4*)dst, (const float4*)src, n4);
      };
      copy4(cs.d_cconvst, d_convst, conv_f);
      copy4(cs.d_cring, d_ring, ring_f);
      if (cs.d_ciraw) copy4(cs.d_ciraw, d_iraw, iraw_f);
      chunk_cuts_.push_back(cs);
    }
    if (!chunk_cuts_.empty()) cut_r_ = chunk_cuts_[0].r;
  }
  void cut_abort_chunk() noexcept {
    cut_r_ = 0;
    chunk_cuts_.clear();
  }
  void cut_finish_chunk() {
    cut_r_ = 0;
    if (chunk_cuts_.empty()) return;
    std::vector<CutShadow> done = std::move(chunk_cuts_);
    chunk_cuts_.clear();
    for (auto& cs : done) {
      if (!cs.hit || !cut_done_fn) {
        if (cut_done_fn) cut_done_fn(cs.idx, cs.abs, false, false);
        continue;
      }
      const int sv_pos = pos, sv_ring = ple_ringpos, sv_mpos = mtp_pos;
      const bool mtp = cs.mtp_hit;
      auto swp = [&] {
        std::swap(d_convst, cs.d_cconvst);
        std::swap(d_ring, cs.d_cring);
        if (d_iraw && cs.d_ciraw) std::swap(d_iraw, cs.d_ciraw);
        std::swap(d_R, cs.d_cR);
        if (mtp && d_miraw && cs.d_cmiraw) std::swap(d_miraw, cs.d_cmiraw);
      };
      swp();
      pos = cs.abs;
      ple_ringpos = cs.abs % 9;
      if (mtp) mtp_pos = cs.abs - 1;
      try {
        cut_done_fn(cs.idx, cs.abs, true, mtp);
      } catch (...) {
        swp();
        pos = sv_pos;
        ple_ringpos = sv_ring;
        mtp_pos = sv_mpos;
        throw;
      }
      swp();
      pos = sv_pos;
      ple_ringpos = sv_ring;
      mtp_pos = sv_mpos;
    }
  }

  // d_routerb [P][experts] -> d_topidsb/d_topwb. wave-per-token kernel (bit-
  // identical, aggr 10-05); QWENOX_ROUTER_W32=0 restores the block-per-token one.
  void router_topk_b(int P, int k, VizTap vt = {}) {
    static const bool w32 = !env_zero("QWENOX_ROUTER_W32");
    if (w32 && (k == 10 || k == 8))
      launch_k_router_topk_w32((P + 7) / 8, 1, 1, 256, 0, d_routerb, d_topidsb, d_topwb, P, g_cfg.experts, vt, g_str, k);
    else
      launch_k_router_topk(P, 1, 1, 512, 0, d_routerb, d_topidsb, d_topwb, g_cfg.experts, k, vt, g_str);
  }
  int ht4r_wmma_minp() const {
    static const int v = [] {
      const char* e = getenv("QWENOX_HT4R_WMMA_MINP");
      if (e && *e) return std::max(2, atoi(e));
      return vseg_multi() ? 2 : 17;
    }();
    return v;
  }
  bool moe_b(int l, int P, bool try_hcw = false, bool vseg = false) {
    char buf[128];
    // D2-S1c: vseg = one segment of a multi-segment verify batch. Force the
    // per-row naive path so the batched rows stay bit-identical to each
    // segment's serial P<=8 run (the direct_output/q4w gates are P-dependent).
    const bool direct_output = pp_moe_out && P > 8 && !vseg;
    float* const acc = direct_output ? d_yb : d_moeaccb;
    snprintf(buf, sizeof buf, "layers.%d.mlp.gate.weight", l);
    const WView rtw = wview(ckpt.at(buf));
    const int k = g_cfg.topk;
    const int E = g_cfg.experts;
    static const bool router_fuse_v = !env_zero("QWENOX_ROUTER_FUSE_V");
    static const bool ht4r_wmma_vseg = !env_zero("QWENOX_HT4R_WMMA_VSEG");
    static const bool g2_f16 = !env_zero("QWENOX_HT4R_G2_F16");
    bool ht4r_pre_done = false, gg_grouped = false;
    WView gu_pre{}, dn_pre{};
    bool have_gudn = false;
    if (router_fuse_v && P >= 2 && P <= 8 && rtw.dtype == 0 &&
        ((rtw.rows == 256 && k == 8) || (rtw.rows == 512 && k == 10)) &&
        (rtw.cols % 128) == 0 && moepp_cnt_ != nullptr) {
      const bool use_q8 = router_q8_on();
      const void* rw_ptr = rtw.data;
      const float* rsc_ptr = nullptr;
      if (use_q8) {
        const auto rq = ensure_router_q8(l, rtw);
        rw_ptr = rq.q;
        rsc_ptr = rq.sc;
      }
      const float* gu_suh = nullptr;
      void* xr = nullptr;
      int *gexp = nullptr, *gn = nullptr, *gsl = nullptr, *ngrp = nullptr;
      if (gg_on()) {
        // GGUF GEMV uses the same 48-slot member stride as HT. Populate
        // its private metadata directly in the last router block.
        static const bool gg_uq = !env_zero("QWENOX_GG_UQ");
        if (d_gg_uq && gg_uq) {
          static_assert(moegg::kUqMaxP == 48, "router group member stride");
          ngrp = d_gg_uq;
          gexp = ngrp + 1;
          gn = gexp + moegg::kUqNM;
          gsl = gn + moegg::kUqNM;
          gg_grouped = true;
        }
      } else {
        snprintf(buf, sizeof buf, "layers.%d.mlp.experts.gate_up_proj.weight", l);
        gu_pre = wview(ckpt.at(buf));
        snprintf(buf, sizeof buf, "layers.%d.mlp.experts.down_proj.weight", l);
        dn_pre = wview(ckpt.at(buf));
        have_gudn = true;
        if (is_ht_dtype(gu_pre.dtype)) {
          const int gu_m = ht_moe_mode(gu_pre);
          const bool use_wmma = (!vseg || ht4r_wmma_vseg) && !moe_naive &&
                                P >= ht4r_wmma_minp() && P <= maxbatch_cap &&
                                !moe_host_route && !moe_ordered && d_moetiles && d_moentiles;
          const bool use_grp = !use_wmma && P <= maxbatch_cap && !moe_host_route &&
                               !moe_ordered && d_moetiles && d_moentiles &&
                               !env_zero("QWENOX_HT4R_GRP");
          const bool use_g2 = use_grp && (gu_m >= 1 && gu_m <= 4) && d_gx_exp != nullptr &&
                              P * k <= 512 && !env_zero("QWENOX_HT4R_G2");
          if (use_g2) {
            gu_suh = gu_pre.suh;
            xr = d_eyb;
            gexp = d_gx_exp;
            gn = d_gx_n;
            gsl = d_gx_sl;
            ngrp = d_gx_ng;
            ht4r_pre_done = true;
          }
        }
      }
      launch_k_router_topk_group_b(rw_ptr, rsc_ptr, d_xb, (int)rtw.cols, P, d_routerb,
                                   d_topidsb, d_topwb, moepp_cnt_, vz_tap(l, true, false, P),
                                   gu_suh, xr, gexp, gn, gsl, ngrp, g_str, E, k, g2_f16, !use_q8);
      if (l == g_cfg.layers - 1) vz_publish(P, true);
    } else {
      if (router_q8_on() && P <= 48 && rtw.dtype == 0 &&
          (rtw.rows == 512 || rtw.rows == 256) && (rtw.cols & 15) == 0) {
        const auto rq = ensure_router_q8(l, rtw);
        const int rblk = (int)(rtw.rows / 4);
        for (int r0 = 0; r0 < P; r0 += 16) {
          const int pr = std::min(16, P - r0);
          const float* x_in = d_xb + (size_t)r0 * rtw.cols;
          float* r_out = d_routerb + (size_t)r0 * rtw.rows;
          if (pr <= 8)
            launch_k_router_q8_gemm_b_v1(rblk, 1, 1, 128, 0, rq.q, rq.sc, x_in, r_out, (int)rtw.cols, pr, g_str);
          else
            launch_k_router_q8_gemm_b_v2(rblk, 1, 1, 128, 0, rq.q, rq.sc, x_in, r_out, (int)rtw.cols, pr, g_str);
        }
      } else {
        gemm(rtw, d_xb, d_routerb, P);
      }
      router_topk_b(P, k, vz_tap(l, true, false, P));  // vseg rows: per-row table
      if (l == g_cfg.layers - 1) vz_publish(P, true);
    }
    if (gg_on()) {
      // P1: shared expert first (its d_guvb/d_hidb/d_xbf16b scratch is dead
      // after it returns), then fold its add directly into k_moe_gg_pairs_sum /
      // routed reduce -> d_yb (skips k_axpy_sg + D2D copy).
      // QWENOX_GG_SG_FUSE=0 restores the old order + k_axpy_sg.
      static const bool gg_sg_fuse = !env_zero("QWENOX_GG_SG_FUSE");
      if (gg_sg_fuse) {
        KP("moe:shared");
        const bool gg_bf16_io = !dbg && P >= 1024 && gr_bf16 && lt_bf16_on(1) &&
                                !getenv("QWENOX_GEMM_RB") && !env_zero("QWENOX_GG_PAIRS_F16");
        // QWENOX_SE_PAR_V (verify): run shared expert concurrently on se_st_
        // with private buffers while routed MoE executes on g_str (matches moe_b_v2).
        const bool se_pv = se_par_v_on() && P >= 2 && P <= 48 && !gg_bf16_io;
        float* se_ey = d_eyb;
        float* se_sg = d_sgb;
        bool se_ey16 = false;
        if (se_pv) {
          CK(hipEventRecord(se_fork_ev_, g_str));
          CK(hipStreamWaitEvent(se_st_, se_fork_ev_, 0));
          hipStream_t m = g_str;
          g_str = se_st_;
          se_chain_b(l, P, d_se_guvb, d_se_hidb, d_se_eyb, d_se_sgb);
          CK(hipEventRecord(se_join_ev_, se_st_));
          g_str = m;
          se_ey = d_se_eyb;
          se_sg = d_se_sgb;
        } else {
          moe_b_shared_ey(l, P, gg_bf16_io);
          se_ey16 = ey_bf16_;
          ey_bf16_ = false;
        }
        if (!moe_gguf(g_ggx.at(l), d_xb, d_topidsb, d_topwb, d_yb, P, se_ey, se_sg,
                      se_pv ? se_join_ev_ : nullptr, se_ey16, gg_bf16_io, l, gg_grouped)) {
          // Non-dedup GEMV path (P=1 or QWENOX_GG_UQ=0): shared add runs separately on d_yb.
          if (se_pv) CK(hipStreamWaitEvent(g_str, se_join_ev_, 0));
          launch_k_axpy_sg((P * g_cfg.d + 255) / 256, 1, 1, 256, 0, d_yb,
                           se_ey, se_sg, g_cfg.d, P * g_cfg.d, g_str);
        }
      } else {
        moe_gguf(g_ggx.at(l), d_xb, d_topidsb, d_topwb, acc, P, nullptr, nullptr, nullptr, false, false, l, gg_grouped);
        moe_b_shared(l, P, acc, direct_output);
      }
      return false;
    }
    WView gu, dn;
    if (have_gudn) {
      gu = gu_pre;
      dn = dn_pre;
    } else {
      snprintf(buf, sizeof buf, "layers.%d.mlp.experts.gate_up_proj.weight", l);
      gu = wview(ckpt.at(buf));
      snprintf(buf, sizeof buf, "layers.%d.mlp.experts.down_proj.weight", l);
      dn = wview(ckpt.at(buf));
    }
    if (gu.dtype == 23) {  // hgn v2 i4r: own paths (q4cp fast paths do not apply)
      return moe_b_v2(l, gu, dn, acc, P, direct_output, try_hcw ? d_w4b : nullptr,
                      try_hcw ? (uint16_t*)d_Rb : nullptr, vseg);
    }
    if (is_ht_dtype(gu.dtype)) {  // Trellis (ht4r dtype=26 / Halogen ht4,ht3 dtype=16,27) 3D routed experts
      return moe_b_ht4r(l, gu, dn, acc, P, direct_output, try_hcw ? d_w4b : nullptr,
                        try_hcw ? (uint16_t*)d_Rb : nullptr, vseg, ht4r_pre_done);
    }
    // Shared expert first (its scratch d_guvb/d_hidb/d_xbf16b is dead before
    // the routed experts reuse it), so its add folds into the routed reduce.
    // QWENOX_MOE_SG_FUSE=0: old order + k_axpy_sg.
    static const bool sg_fuse = !env_zero("QWENOX_MOE_SG_FUSE");
    if (!vseg && !moe_naive && P > moe_naive_max && sg_fuse && moe_q4w_ok(gu, dn, P)) {
      KP("moe:shared");
      moe_b_shared_ey(l, P);
      moe_q4w_run(gu, dn, d_xb, d_topidsb, d_topwb, acc, P, d_eyb, d_sgb,
                  try_hcw ? d_w4b : nullptr, try_hcw ? (uint16_t*)d_Rb : nullptr);
      if (try_hcw) return true;
      if (!direct_output)
        CK(hipMemcpyAsync(d_yb, acc, (size_t)P * g_cfg.d * 4, hipMemcpyDeviceToDevice,
                          g_str));
      return false;
    }
    if (!vseg && !moe_naive && P > moe_naive_max &&
        moe_q4w_run(gu, dn, d_xb, d_topidsb, d_topwb, acc, P)) {
      KP("moe:shared");
      moe_b_shared(l, P, acc, direct_output);
      return false;
    }
    // fused kernels require exact tiling (guards would spill accumulators)
    bool fused_ok = g_cfg.moe_mid % MOE_CT == 0 && g_cfg.d % MOE_CT == 0 &&
                    g_cfg.d % FD_CT_DN == 0 &&
                    gu.cols % MOE_KC == 0 && dn.cols % MOE_KC == 0;
    bool naive_path = vseg || moe_naive || !fused_ok || P <= moe_naive_max;
    bool direct_down = naive_path && moe_down_topk && k == 10 && dn.cols == 640;
    // Direct-down and deterministic reductions overwrite every output element.
    // Atomic/ordered accumulation still requires a zero destination.
    if (!direct_down && (!direct_output || naive_path || moe_ordered || !moe_deterministic))
      CK(hipMemsetAsync(acc, 0, (size_t)P * g_cfg.d * 4, g_str));
    const int* topidsb = d_topidsb;
    if (naive_path) {
      // 同专家槽相邻化（k_moe_sort_slots 排序 + gg 查表，纯 warp 调度排列，逐 bit
      // 不变）。09-28 HQ γ=4 实测：verify gg 351→338µs/层，减去 sort 7.3µs/层后
      // 净 +0.26 ms/轮（0.3%）——Cache 层级已接住绝大部分重复专家读（未排序 gg 等效
      // 262 GB/s，已超 DRAM 冷流率），单序列 P=5 收益低于门槛。
      // 默认关，QWENOX_MOE_SORT=1 启用（留待 D2 合批 R≥16、工作集远超 Cache 的场景）。
      // P=1（串行/draft）单 token topk 专家天然不重复，跳过。
      static const bool moe_sort =
          getenv("QWENOX_MOE_SORT") != nullptr && !env_zero("QWENOX_MOE_SORT");
      const int* slot_order = nullptr;
      if (moe_sort && P >= 2 && P * k <= 256) {
        launch_k_moe_sort_slots(1, 1, 1, 128, 0, topidsb, P, k, 16, d_slot_order, g_str);
        slot_order = d_slot_order;
      }
      // v3 kernels: 2 rows per warp -> halved warp counts
      uint64_t pairs = (uint64_t)P * k * g_cfg.moe_mid;
      // QWENOX_MOE_GRP: verify rows that routed to the same expert share one
      // weight pass + one dequant (k_q4cp_gemv_gg2), bit-exact per slot. Unlike
      // MOE_SORT (a pure warp permutation, 09-28: +0.3%) this removes groups
      // from the grid, which is where halogen's 1600-vs-2000 blocks come from.
      static const bool moe_grp =
          getenv("QWENOX_MOE_GRP") != nullptr && !env_zero("QWENOX_MOE_GRP");
      if (moe_grp && P >= 2 && P * k <= 256 && !slot_order) {
        launch_k_moe_pair_slots(1, 1, 1, 64, 0, topidsb, P, k, 16, d_pair_a, d_pair_b, d_ngrp, g_str);
        launch_k_q4cp_gemv_gg2_v1((unsigned)((pairs + 15) / 16), 1, 1, 512, 0, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2, (const float*)gu.data, d_xb, d_guvb, topidsb, (uint64_t)2 * g_cfg.moe_mid, gu.cols, gu.scale_stride, (uint64_t)g_cfg.d, 16, k, d_pair_a, d_pair_b, d_ngrp, g_str);
      } else
      launch_k_q4cp_gemv_gg_v2((unsigned)((pairs + 15) / 16), 1, 1, 512, 0, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2, (const float*)gu.data, d_xb, d_guvb, topidsb, (uint64_t)2 * g_cfg.moe_mid, gu.cols, gu.scale_stride, P * k, (uint64_t)g_cfg.d, 16, k, slot_order, g_str);
      launch_k_silu_mul_g_v1((P * k * g_cfg.moe_mid + 255) / 256, 1, 1, 256, 0, d_guvb, d_hidb, g_cfg.moe_mid, P * k, g_str);
      if (direct_down) {
        uint64_t row_pairs = (g_cfg.d + 1) / 2;
        constexpr uint64_t warps_per_block = 128 / 32;
        launch_k_q4cp_gemv_gd_topk_h16_v2((unsigned)(((uint64_t)P * row_pairs + warps_per_block - 1) /
                       warps_per_block), 1, 1, 128, 0, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data, d_hidb, acc, topidsb, d_topwb, (uint64_t)g_cfg.d, dn.cols, dn.scale_stride, (uint64_t)g_cfg.moe_mid, P, 16, (uint64_t)g_cfg.d, g_str);
      } else {
        uint64_t pairs2 = (uint64_t)P * k * ((g_cfg.d + 1) / 2);
        launch_k_q4cp_gemv_gd_v2((unsigned)((pairs2 + 15) / 16), 1, 1, 512, 0, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data, d_hidb, acc, topidsb, d_topwb, (uint64_t)g_cfg.d, dn.cols, dn.scale_stride, (uint64_t)g_cfg.moe_mid, P * k, 16, (uint64_t)g_cfg.d, k, g_str);
      }
    } else {
      // Stable expert bucketing preserves token order and deterministic reduction.
      int E = g_cfg.experts, npairs = P * k;
      if (!moe_host_route && !moe_ordered) {
        moe_routing.run(d_topidsb, d_topwb, d_tokidx, d_pweight, d_eoff,
                        moe_deterministic ? d_pairids : nullptr, P, k, E);
      } else {
        std::vector<int> hids(P * 16);  // topids rows are 16 wide, first k valid
        std::vector<float> hws(P * 16);
        auto pt1 = std::chrono::steady_clock::now();
        CK(hipMemcpy(hids.data(), d_topidsb, (size_t)P * 16 * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(hws.data(), d_topwb, (size_t)P * 16 * 4, hipMemcpyDeviceToHost));
        auto pt2 = std::chrono::steady_clock::now();
        std::vector<int> off(E + 1, 0);
        for (int t = 0; t < P; t++)
          for (int s = 0; s < k; s++) off[hids[t * 16 + s] + 1]++;
        for (int e = 0; e < E; e++) off[e + 1] += off[e];
        std::vector<int> cur(off.begin(), off.end() - 1);
        std::vector<int> tidx(npairs);
        std::vector<float> pw(npairs);
        for (int t = 0; t < P; t++)
          for (int s = 0; s < k; s++) {
            int slot = cur[hids[t * 16 + s]]++;
            tidx[slot] = t;
            pw[slot] = hws[t * 16 + s];
          }
        CK(hipMemcpy(d_tokidx, tidx.data(), npairs * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_pweight, pw.data(), npairs * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(d_eoff, off.data(), (E + 1) * 4, hipMemcpyHostToDevice));
        if (moe_deterministic && !moe_ordered) {
          std::vector<int> pairids(npairs), next(P, 0);
          for (int p = 0; p < npairs; p++) {
            int t = tidx[p];
            pairids[t * k + next[t]++] = p;
          }
          CK(hipMemcpy(d_pairids, pairids.data(), npairs * 4, hipMemcpyHostToDevice));
        }
        if (prof) {
          auto pt3 = std::chrono::steady_clock::now();
          p_topk_wait +=
              std::chrono::duration<double, std::milli>(pt2 - pt1).count();
          p_bucket += std::chrono::duration<double, std::milli>(pt3 - pt2).count();
        }
      }
      bool tiled = !moe_untiled && !moe_ordered;
      // Packed bf16 x/hid no longer requires the tiled grid: the untiled
      // expert-major grid resolves rows from eoff and is bit-identical.
      bool packed = !moe_ordered && moe_deterministic && !moe_fp32_io;
      int tasks = (npairs + 63) / 64 + E;
      bool lt_ran = false;
      if (moe_lt && k == 10 && moe_deterministic && !moe_host_route && !moe_ordered &&
          P >= moe_lt_min) {
        lt_ran = true;
        // Dequant + per-expert hipBLASLt path (see kernels' banner comment).
        // One host readback per layer to get expert offsets for the launch
        // loop. Async into a pinned buffer + event, issued BEFORE the
        // convert+gather launches: the host waits only for the 2KB copy
        // while the GPU works through gather (~16 ms), instead of the GPU
        // draining idle before a blocking sync (~5.5 ms/layer of GPU gap).
        const int mid = g_cfg.moe_mid, dd = g_cfg.d;
        static int* hoff_pin = nullptr;
        static hipEvent_t ev_eoff = nullptr;
        if (!hoff_pin) {
          CK(hipHostMalloc((void**)&hoff_pin, (size_t)(E + 1) * 4,
                           hipHostMallocDefault));
          CK(hipEventCreateWithFlags(&ev_eoff, hipEventDisableTiming));
        }
        CK(hipMemcpyAsync(hoff_pin, d_eoff, (E + 1) * 4, hipMemcpyDeviceToHost,
                          g_str));
        CK(hipEventRecord(ev_eoff, g_str));
        if (!(xf16_src == d_xb && xf16_xs == g_cfg.d && xf16_K == g_cfg.d && xf16_P == P)) {
          launch_k_f32_to_bf16_v4(((size_t)P * dd / 4 + 255) / 256, 1, 1, 256, 0, d_xb, d_xbf16, dd, P, dd, nullptr, g_str);
          xf16_src = d_xb;
          xf16_xs = xf16_K = dd;
          xf16_P = P;
        }
        launch_k_moe_gather_bf16(npairs, 256, 0, g_str, d_moexg, (const __hip_bfloat16*)d_xbf16, d_tokidx, dd);
        CK(hipEventSynchronize(ev_eoff));
        const int* hoff = hoff_pin;
        bool b16 = moe_lt_bf16;
        __hip_bfloat16* guv16 = (__hip_bfloat16*)d_guvb;
        // up phase: group dequant -> per-expert GEMM -> segment silu
        // QWENOX_MOE_LT_OVL pipeline: scratch is double-buffered (slots gi&1);
        // group gi+1's dequant runs on ovl_str while g_str runs group gi's
        // GEMMs. ovl_deq[b] = deq into slot b done; ovl_gemm[b] = GEMMs that
        // read slot b done. deq(gi+1) waits on the group gi-1 GEMMs (the
        // previous reader of its slot). g_str never touches slot b before
        // waiting ovl_deq[b], and by loop end has waited on every ovl_str
        // deq, so the next phase/layer (whose ovl_str work chains behind
        // these deqs and g_str's later GEMM event records) cannot race the
        // slots either. Prefill only runs outside graph capture.
        static hipStream_t ovl_str = nullptr;
        static hipEvent_t ovl_deq[2] = {nullptr, nullptr};
        static hipEvent_t ovl_gemm[2] = {nullptr, nullptr};
        if (moe_lt_ovl && !ovl_str) {
          // Non-blocking: g_str is the legacy default stream outside graph
          // capture, and a blocking side stream would implicitly serialize
          // with it (measured: -16% at 8K, no overlap at all).
          CK(hipStreamCreateWithFlags(&ovl_str, hipStreamNonBlocking));
          for (int i = 0; i < 2; i++) {
            CK(hipEventCreateWithFlags(&ovl_deq[i], hipEventDisableTiming));
            CK(hipEventCreateWithFlags(&ovl_gemm[i], hipEventDisableTiming));
          }
        }
        const int ngrp = (E + 3) / 4;
        auto deq_up = [&](int gi, hipStream_t st) {
          int e0 = gi * 4, g = std::min(4, E - e0);
          int64_t total = (int64_t)g * 2 * mid * (dd / 32);
          launch_k_moe_deq_bf16((unsigned)((total + 255) / 256), 256, 0, st, gu.data + 64 + (size_t)e0 * 2 * mid * (dd / 2),
              gu.data + 64 + gu.rows * gu.cols / 2 +
                  (size_t)e0 * 2 * mid * gu.scale_stride,
              (const float*)gu.data,
              d_moewup + (size_t)(moe_lt_ovl ? (gi & 1) : 0) * 4 * 2 * mid * dd,
              g * 2 * mid, dd, gu.scale_stride);
        };
        auto deq_dn = [&](int gi, hipStream_t st) {
          int e0 = gi * 4, g = std::min(4, E - e0);
          int64_t total = (int64_t)g * dd * (mid / 32);
          launch_k_moe_deq_bf16((unsigned)((total + 255) / 256), 256, 0, st, dn.data + 64 + (size_t)e0 * dd * (mid / 2),
              dn.data + 64 + dn.rows * dn.cols / 2 +
                  (size_t)e0 * dd * dn.scale_stride,
              (const float*)dn.data,
              d_moewdn + (size_t)(moe_lt_ovl ? (gi & 1) : 0) * 4 * dd * mid,
              g * dd, mid, dn.scale_stride);
        };
        if (moe_lt_ovl) {
          deq_up(0, ovl_str);
          CK(hipEventRecord(ovl_deq[0], ovl_str));
        }
        for (int gi = 0; gi < ngrp; gi++) {
          int e0 = gi * 4, g = std::min(4, E - e0);
          __hip_bfloat16* wup =
              d_moewup + (size_t)(moe_lt_ovl ? (gi & 1) : 0) * 4 * 2 * mid * dd;
          if (moe_lt_ovl) {
            if (gi + 1 < ngrp) {
              if (gi >= 1)
                CK(hipStreamWaitEvent(ovl_str, ovl_gemm[(gi + 1) & 1], 0));
              deq_up(gi + 1, ovl_str);
              CK(hipEventRecord(ovl_deq[(gi + 1) & 1], ovl_str));
            }
            CK(hipStreamWaitEvent(g_str, ovl_deq[gi & 1], 0));
          } else {
            deq_up(gi, g_str);
          }
          for (int e = e0; e < e0 + g; e++) {
            int n0 = hoff[e], m = hoff[e + 1] - n0;
            if (!m) continue;
            void* cup = b16 ? (void*)(guv16 + (size_t)n0 * 2 * mid)
                            : (void*)(d_guvb + (size_t)n0 * 2 * mid);
            gemm_bf16(wup + (size_t)(e - e0) * 2 * mid * dd,
                      d_moexg + (size_t)n0 * dd, cup, 2 * mid, dd, m, b16);
            int64_t seg = (int64_t)m * mid;
            if (b16)
              launch_k_moe_silu_bf16((unsigned)((seg + 255) / 256), 256, 0, g_str, guv16 + (size_t)n0 * 2 * mid,
                  (__hip_bfloat16*)d_hidb + (size_t)n0 * mid, mid, m);
            else
              launch_k_moe_silu_f32_bf16((unsigned)((seg + 255) / 256), 256, 0, g_str, d_guvb + (size_t)n0 * 2 * mid,
                  (__hip_bfloat16*)d_hidb + (size_t)n0 * mid, mid, m);
          }
          if (moe_lt_ovl) CK(hipEventRecord(ovl_gemm[gi & 1], g_str));
        }
        if (moe_lt_cmp && l == 0) {
          // Reference: fused packed up on identical inputs -> d_hidb2.
          launch_k_moe_tiles(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, E, 64);
          launch_k_moe_w4_up_true_true(dim3(g_cfg.moe_mid / MOE_CT, tasks), 256, 0, g_str, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2,
              (const float*)gu.data, d_xb, d_tokidx, d_eoff, nullptr, 2 * mid,
              gu.cols, mid, gu.scale_stride, d_moetiles, d_moentiles, d_xbf16,
              (uint16_t*)d_hidb2);
          CK(hipMemsetAsync(d_cmpi, 0, 8, g_str));
          int64_t nh = (int64_t)npairs * mid;
          launch_k_cmp_absmax_bf16((unsigned)std::min<int64_t>(1024, (nh + 255) / 256), 256, 0, g_str, (const __hip_bfloat16*)d_hidb, (const __hip_bfloat16*)d_hidb2, nh,
              d_cmpi);
          int hc[2];
          CK(hipMemcpy(hc, d_cmpi, 8, hipMemcpyDeviceToHost));
          float fd, fr;
          memcpy(&fd, &hc[0], 4);
          memcpy(&fr, &hc[1], 4);
          fprintf(stderr, "moe_lt cmp up-hid: max|d|=%g max|ref|=%g\n", fd, fr);
        }
        // down phase: d_guvb is dead after silu; pair outputs alias it.
        if (moe_lt_ovl) {
          deq_dn(0, ovl_str);
          CK(hipEventRecord(ovl_deq[0], ovl_str));
        }
        for (int gi = 0; gi < ngrp; gi++) {
          int e0 = gi * 4, g = std::min(4, E - e0);
          __hip_bfloat16* wdn =
              d_moewdn + (size_t)(moe_lt_ovl ? (gi & 1) : 0) * 4 * dd * mid;
          if (moe_lt_ovl) {
            if (gi + 1 < ngrp) {
              if (gi >= 1)
                CK(hipStreamWaitEvent(ovl_str, ovl_gemm[(gi + 1) & 1], 0));
              deq_dn(gi + 1, ovl_str);
              CK(hipEventRecord(ovl_deq[(gi + 1) & 1], ovl_str));
            }
            CK(hipStreamWaitEvent(g_str, ovl_deq[gi & 1], 0));
          } else {
            deq_dn(gi, g_str);
          }
          for (int e = e0; e < e0 + g; e++) {
            int n0 = hoff[e], m = hoff[e + 1] - n0;
            if (!m) continue;
            void* cdn = b16 ? (void*)(guv16 + (size_t)n0 * dd)
                            : (void*)(d_guvb + (size_t)n0 * dd);
            gemm_bf16(wdn + (size_t)(e - e0) * dd * mid,
                      (const __hip_bfloat16*)d_hidb + (size_t)n0 * mid, cdn, dd,
                      mid, m, b16);
          }
          if (moe_lt_ovl) CK(hipEventRecord(ovl_gemm[gi & 1], g_str));
        }
        if (moe_lt_cmp && l == 0 && b16) {
          // Reference: fused packed down on LT's hid -> weighted fp32 pairs.
          launch_k_moe_w4_down_false_true_true(dim3(g_cfg.d / FD_CT_DN, tasks), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2,
              (const float*)dn.data, nullptr, d_tokidx, d_pweight, d_eoff,
              d_pairs2, dd, dn.cols, dn.scale_stride, d_moetiles, d_moentiles,
              (const uint16_t*)d_hidb);
          CK(hipMemsetAsync(d_cmpi, 0, 8, g_str));
          int64_t npr = (int64_t)npairs * dd;
          launch_k_cmp_absmax_pw((unsigned)std::min<int64_t>(1024, (npr + 255) / 256), 256, 0, g_str, d_pairs2, (const __hip_bfloat16*)d_guvb, d_pweight, npairs, dd,
              d_cmpi);
          int hc[2];
          CK(hipMemcpy(hc, d_cmpi, 8, hipMemcpyDeviceToHost));
          float fd, fr;
          memcpy(&fd, &hc[0], 4);
          memcpy(&fr, &hc[1], 4);
          fprintf(stderr, "moe_lt cmp down-pairs: max|d|=%g max|ref|=%g\n", fd,
                  fr);
        }
        if (b16)
          launch_k_moe_reduce_pw_bf16_10(dim3((dd + 255) / 256, P), 256, 0, g_str, (const __hip_bfloat16*)d_guvb, d_pairids, d_pweight, acc, P, dd);
        else
          launch_k_moe_reduce_pw_10(dim3((dd + 255) / 256, P), 256, 0, g_str, d_guvb, d_pairids, d_pweight, acc, P, dd);
      } else if (tiled) {
        launch_k_moe_tiles(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, E, 64);
        if (packed) {
          if (!(xf16_src == d_xb && xf16_xs == g_cfg.d && xf16_K == g_cfg.d && xf16_P == P)) {
            launch_k_f32_to_bf16_v4(((size_t)P * g_cfg.d / 4 + 255) / 256, 1, 1, 256, 0, d_xb, d_xbf16, g_cfg.d, P, g_cfg.d, nullptr, g_str);
            xf16_src = d_xb;
            xf16_xs = xf16_K = g_cfg.d;
            xf16_P = P;
          }
          // Hidden BF16 occupies the existing workspace until the shared expert rewrites it.
          if (moe_up_legacy)
            launch_k_moe_w4_up_true_true_false_false(dim3(g_cfg.moe_mid / MOE_CT, tasks), 256, 0, g_str, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2, (const float*)gu.data,
                d_xb, d_tokidx, d_eoff, nullptr, 2 * g_cfg.moe_mid, gu.cols, g_cfg.moe_mid,
                gu.scale_stride, d_moetiles, d_moentiles, d_xbf16, (uint16_t*)d_hidb);
          else if (moe_up_no_table)
            launch_k_moe_w4_up_true_true_true_false(dim3(g_cfg.moe_mid / MOE_CT, tasks), 256, 0, g_str, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2, (const float*)gu.data,
                d_xb, d_tokidx, d_eoff, nullptr, 2 * g_cfg.moe_mid, gu.cols, g_cfg.moe_mid,
                gu.scale_stride, d_moetiles, d_moentiles, d_xbf16, (uint16_t*)d_hidb);
          else
            launch_k_moe_w4_up_true_true(dim3(g_cfg.moe_mid / MOE_CT, tasks), 256, 0, g_str, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2, (const float*)gu.data,
                d_xb, d_tokidx, d_eoff, nullptr, 2 * g_cfg.moe_mid, gu.cols, g_cfg.moe_mid,
                gu.scale_stride, d_moetiles, d_moentiles, d_xbf16, (uint16_t*)d_hidb);
        } else {
          launch_k_moe_w4_up_true(dim3(g_cfg.moe_mid / MOE_CT, tasks), 256, 0, g_str, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2, (const float*)gu.data,
              d_xb, d_tokidx, d_eoff, d_hidb, 2 * g_cfg.moe_mid, gu.cols, g_cfg.moe_mid,
              gu.scale_stride, d_moetiles, d_moentiles);
        }
      } else {
        if (packed) {
          if (!(xf16_src == d_xb && xf16_xs == g_cfg.d && xf16_K == g_cfg.d && xf16_P == P)) {
            launch_k_f32_to_bf16_v4(((size_t)P * g_cfg.d / 4 + 255) / 256, 1, 1, 256, 0, d_xb, d_xbf16, g_cfg.d, P, g_cfg.d, nullptr, g_str);
            xf16_src = d_xb;
            xf16_xs = xf16_K = g_cfg.d;
            xf16_P = P;
          }
          launch_k_moe_w4_up_false_true(dim3(g_cfg.moe_mid / MOE_CT, E), 256, 0, g_str, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2, (const float*)gu.data,
              d_xb, d_tokidx, d_eoff, nullptr, 2 * g_cfg.moe_mid, gu.cols, g_cfg.moe_mid,
              gu.scale_stride, nullptr, nullptr, d_xbf16, (uint16_t*)d_hidb);
        } else {
          launch_k_moe_w4_up(dim3(g_cfg.moe_mid / MOE_CT, E), 256, 0, g_str, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2, (const float*)gu.data,
              d_xb, d_tokidx, d_eoff, d_hidb, 2 * g_cfg.moe_mid, gu.cols, g_cfg.moe_mid,
              gu.scale_stride);
        }
      }
      if (lt_ran) {
        // LT branch already produced acc (down + weighted reduce).
      } else if (moe_ordered) {
        for (int e = 0; e < E; e++)
          launch_k_moe_w4_down(dim3(g_cfg.d / FD_CT_DN, 1), 256, 0, g_str, dn.data + 64 + (size_t)e * g_cfg.d * dn.cols / 2,
              dn.data + 64 + dn.rows * dn.cols / 2 + (size_t)e * g_cfg.d * dn.scale_stride,
              (const float*)dn.data, d_hidb, d_tokidx, d_pweight, d_eoff + e,
              acc, g_cfg.d, dn.cols, dn.scale_stride);
      } else if (moe_deterministic) {
        // QWENOX_MOE_PAIRS_BF16: down writes unweighted bf16 pair rows; the
        // router weight moves to the reduce (fp32 multiply). Requires the
        // fixed top-10 reduce below.
        bool pairs_bf16 = moe_pairs_bf16 && k == 10 && !moe_reduce_old;
        if (packed) {
          if (tiled) {
            if (moe_down_no_table) {
              if (pairs_bf16)
                launch_k_moe_w4_down_false_true_true_false_true(dim3(g_cfg.d / FD_CT_DN, tasks), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
                    nullptr, d_tokidx, d_pweight, d_eoff, d_guvb, g_cfg.d, dn.cols,
                    dn.scale_stride, d_moetiles, d_moentiles, (const uint16_t*)d_hidb);
              else
                launch_k_moe_w4_down_false_true_true_false(dim3(g_cfg.d / FD_CT_DN, tasks), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
                    nullptr, d_tokidx, d_pweight, d_eoff, d_guvb, g_cfg.d, dn.cols,
                    dn.scale_stride, d_moetiles, d_moentiles, (const uint16_t*)d_hidb);
            } else {
              if (pairs_bf16)
                launch_k_moe_w4_down_false_true_true_true_true(dim3(g_cfg.d / FD_CT_DN, tasks), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
                    nullptr, d_tokidx, d_pweight, d_eoff, d_guvb, g_cfg.d, dn.cols,
                    dn.scale_stride, d_moetiles, d_moentiles, (const uint16_t*)d_hidb);
              else
                launch_k_moe_w4_down_false_true_true(dim3(g_cfg.d / FD_CT_DN, tasks), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
                    nullptr, d_tokidx, d_pweight, d_eoff, d_guvb, g_cfg.d, dn.cols,
                    dn.scale_stride, d_moetiles, d_moentiles, (const uint16_t*)d_hidb);
            }
          } else {
            if (pairs_bf16)
              launch_k_moe_w4_down_false_false_true_true_true(dim3(g_cfg.d / FD_CT_DN, E), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
                  nullptr, d_tokidx, d_pweight, d_eoff, d_guvb, g_cfg.d, dn.cols,
                  dn.scale_stride, nullptr, nullptr, (const uint16_t*)d_hidb);
            else
              launch_k_moe_w4_down_false_false_true(dim3(g_cfg.d / FD_CT_DN, E), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
                  nullptr, d_tokidx, d_pweight, d_eoff, d_guvb, g_cfg.d, dn.cols,
                  dn.scale_stride, nullptr, nullptr, (const uint16_t*)d_hidb);
          }
        } else if (tiled) {
          if (pairs_bf16)
            launch_k_moe_w4_down_false_true_false_false_true(dim3(g_cfg.d / FD_CT_DN, tasks), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
                d_hidb, d_tokidx, d_pweight, d_eoff, d_guvb, g_cfg.d, dn.cols,
                dn.scale_stride, d_moetiles, d_moentiles);
          else
            launch_k_moe_w4_down_false_true(dim3(g_cfg.d / FD_CT_DN, tasks), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
                d_hidb, d_tokidx, d_pweight, d_eoff, d_guvb, g_cfg.d, dn.cols,
                dn.scale_stride, d_moetiles, d_moentiles);
        } else {
          if (pairs_bf16)
            launch_k_moe_w4_down_false_false_false_false_true(dim3(g_cfg.d / FD_CT_DN, E), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
                d_hidb, d_tokidx, d_pweight, d_eoff, d_guvb, g_cfg.d, dn.cols,
                dn.scale_stride);
          else
            launch_k_moe_w4_down_false(dim3(g_cfg.d / FD_CT_DN, E), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
                d_hidb, d_tokidx, d_pweight, d_eoff, d_guvb, g_cfg.d, dn.cols,
                dn.scale_stride);
        }
        if (pairs_bf16)
          launch_k_moe_reduce_pw_bf16_10(dim3((g_cfg.d + 255) / 256, P), 256, 0, g_str, (const __hip_bfloat16*)d_guvb, d_pairids, d_pweight, acc, P, g_cfg.d);
        else if (k == 10 && !moe_reduce_old)
          launch_k_moe_reduce_fast_10(dim3((g_cfg.d + 255) / 256, P), 256, 0, g_str, d_guvb, d_pairids, acc, P, g_cfg.d);
        else
          launch_k_moe_reduce((P * g_cfg.d + 255) / 256, 256, 0, g_str, d_guvb, d_pairids, acc, P, k, g_cfg.d);
      } else {
        if (tiled) {
          launch_k_moe_w4_down_true_true(dim3(g_cfg.d / FD_CT_DN, tasks), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
              d_hidb, d_tokidx, d_pweight, d_eoff, acc, g_cfg.d, dn.cols,
              dn.scale_stride, d_moetiles, d_moentiles);
        } else {
          launch_k_moe_w4_down(dim3(g_cfg.d / FD_CT_DN, E), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data,
              d_hidb, d_tokidx, d_pweight, d_eoff, acc, g_cfg.d, dn.cols,
              dn.scale_stride);
        }
      }
    }
    moe_b_shared(l, P, acc, direct_output);
    return false;
  }

  // hgn v2 i4r MoE of trunk layer l for P rows of d_xb (topk in d_topidsb /
  // d_topwb): routed + shared expert -> acc f32 [P][d] (then d_yb unless
  // direct_output). Same dataflow as moe_v2_1; small P (verify) runs the
  // grouped GEMVs, larger P the kI4R LUT WMMA kernels on the moe_q4w_run
  // workspaces (moe_lut_up_mid writes the F16 down input straight to d_hidb;
  // d_guvb takes the down pairs). LUT path: the
  // shared expert runs first (its d_guvb / d_hidb scratch is dead by then) and
  // k_v2_reduce_rot folds reduce + rot_out + shared add into one pass
  // (QWENOX_MOE_SG_FUSE=0: shared expert afterwards via k_axpy_sg).
  // w4hc/Rhc: fuse the HC write-back into k_v2_reduce_rot_hc (B2-1) and
  // return true; only on the LUT sg_fuse path.
  bool moe_b_ht4r(int l, const WView& gu, const WView& dn, float* acc, int P, bool direct_output,
                  const float* w4hc = nullptr, uint16_t* Rhc = nullptr, bool vseg = false,
                  bool pre_done = false) {
    const int k = g_cfg.topk, E = g_cfg.experts, d = g_cfg.d, mid = g_cfg.moe_mid;
    if (gu.cols != (uint64_t)d || gu.rows != (uint64_t)E * 2 * mid ||
        !is_ht_dtype(dn.dtype) ||
        dn.cols != (uint64_t)mid || dn.rows != (uint64_t)E * d || mid % 128 || d % 128)
      throw std::runtime_error("moe_b_ht4r: unexpected trellis expert shapes");
    const int gu_m = ht_moe_mode(gu), dn_m = ht_moe_mode(dn);
    const int minp = ht4r_wmma_minp();
    static const bool ht4r_wmma_vseg = !env_zero("QWENOX_HT4R_WMMA_VSEG");
    const bool use_wmma = (!vseg || ht4r_wmma_vseg) && !moe_naive && P >= minp &&
                          P <= maxbatch_cap && !moe_host_route && !moe_ordered &&
                          d_moetiles && d_moentiles;
    const bool use_grp = !use_wmma && P >= 2 && P <= 48 && P <= maxbatch_cap &&
                         !moe_host_route && !moe_ordered && d_moetiles && d_moentiles &&
                         !env_zero("QWENOX_HT4R_GRP");
    if (!use_wmma && !use_grp) CK(hipMemsetAsync(acc, 0, (size_t)P * d * 4, g_str));
    if (use_wmma) {
      static bool logged = false;
      if (!logged) {
        logged = true;
        fprintf(stderr, "moe prefill: trellis (%s) bucketed FP16 WMMA (minP=%d)\n",
                gu.dtype == 26 ? "ht4r" : (gu.dtype == 27 ? "ht4" : "ht4/ht3"), minp);
      }
      const bool use_bn16 = (P <= 48);
      const bool se_pv = use_bn16 && se_par_v_on() && !(Rhc && w4hc);
      if (se_pv) {
        CK(hipEventRecord(se_fork_ev_, g_str));
        CK(hipStreamWaitEvent(se_st_, se_fork_ev_, 0));
        hipStream_t m = g_str;
        g_str = se_st_;
        se_chain_b(l, P, d_se_guvb, d_se_hidb, d_se_eyb, d_se_sgb);
        CK(hipEventRecord(se_join_ev_, se_st_));
        g_str = m;
      } else {
        KP("moe:shared");
        moe_b_shared_ey(l, P, !dbg);
      }
      KP("moe:route");
      moe_routing.run(d_topidsb, d_topwb, d_tokidx, d_pweight, d_eoff, d_pairids, P, k, E);
      const bool use_hyb = !use_bn16 && d_moetilesA != nullptr &&
                           d_moentilesA != nullptr && (int64_t)P * k >= 32 * E;
      int max_tiles = 0;
      const int max_tiles_a = std::min(E, P * k);
      if (use_bn16) {
        launch_k_moe_tiles(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, E, 16);
        max_tiles = std::min(P * k, (P * k + 15) / 16 + E);
      } else if (use_hyb) {
        launch_k_moe_tiles_hyb(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, d_moetilesA,
                               d_moentilesA, E);
        max_tiles = std::min((P * k) / 65 + 1, (P * k + 127) / 128 + E);
      } else {
        launch_k_moe_tiles(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, E, 64);
        max_tiles = (P * k + 63) / 64 + E;
      }
      __half* x16 = se_pv ? (__half*)d_eyb : (__half*)d_xbf16b;
      __half* guv16 = (__half*)d_guvb;
      __half* hid16 = (__half*)d_hidb;
      KP("moe:rot_in");
      const bool x16_in = xb_bf16_only_;
      xb_bf16_only_ = false;
      if (x16_in) {
        const unsigned waves = (unsigned)P * (d / 128);
        launch_k_v2_rot_v3((waves + 7) / 8, 1, 1, 256, 0, d_xbf16, d, x16, d, gu.suh, nullptr, d, P, g_str);
      } else {
        v2_rot(d_xb, d, x16, d, gu.suh, nullptr, d, P, true);
      }
      KP("moe:up");
      if (use_bn16) {
        launch_k_ht4r_wmma_gu_mid(16, max_tiles, gu.data, gu.svh, dn.suh, x16, d_tokidx,
                                  d_moetiles, d_moentiles, hid16, d, mid, g_str, gu_m);
      } else if (use_hyb) {
        launch_k_ht4r_wmma_gu_mid(128, max_tiles, gu.data, gu.svh, dn.suh, x16, d_tokidx,
                                  d_moetiles, d_moentiles, hid16, d, mid, g_str, gu_m);
        launch_k_ht4r_wmma_gu_mid(64, max_tiles_a, gu.data, gu.svh, dn.suh, x16, d_tokidx,
                                  d_moetilesA, d_moentilesA, hid16, d, mid, g_str, gu_m);
      } else {
        launch_k_ht4r_wmma_gu_mid(64, max_tiles, gu.data, gu.svh, dn.suh, x16, d_tokidx,
                                  d_moetiles, d_moentiles, hid16, d, mid, g_str, gu_m);
      }
      KP("moe:down");
      if (use_bn16) {
        launch_k_ht4r_wmma_dn(16, max_tiles, dn.data, dn.svh, hid16, d_pweight,
                              d_moetiles, d_moentiles, guv16, d, mid, g_str, dn_m);
      } else if (use_hyb) {
        launch_k_ht4r_wmma_dn(128, max_tiles, dn.data, dn.svh, hid16, d_pweight,
                              d_moetiles, d_moentiles, guv16, d, mid, g_str, dn_m);
        launch_k_ht4r_wmma_dn(64, max_tiles_a, dn.data, dn.svh, hid16, d_pweight,
                              d_moetilesA, d_moentilesA, guv16, d, mid, g_str, dn_m);
      } else {
        launch_k_ht4r_wmma_dn(64, max_tiles, dn.data, dn.svh, hid16, d_pweight,
                              d_moetiles, d_moentiles, guv16, d, mid, g_str, dn_m);
      }
      if (se_pv) CK(hipStreamWaitEvent(g_str, se_join_ev_, 0));
      KP("moe:reduce");
      const bool ey16 = se_pv ? false : ey_bf16_;
      ey_bf16_ = false;
      const float* se_ey_ptr = se_pv ? d_se_eyb : d_eyb;
      const float* se_sg_ptr = se_pv ? d_se_sgb : d_sgb;
      if (Rhc && w4hc) {
        launch_k_ht4r_reduce_f16(guv16, d_pairids, se_ey_ptr, ey16, se_sg_ptr, acc, false, w4hc, Rhc,
                                 P, d, k, g_str);
        return true;
      }
      const bool out16 = lt_bf16_on(3) && direct_output && gr_bf16 && prefill_fused && !dbg &&
                         P >= 1024 && (!gr_scatter_norm || inj_fuse_on());
      launch_k_ht4r_reduce_f16(guv16, d_pairids, se_ey_ptr, ey16, se_sg_ptr, acc, out16, nullptr, nullptr,
                               P, d, k, g_str);
      if (out16) yb_bf16_ = true;
      if (!direct_output)
        CK(hipMemcpyAsync(d_yb, acc, (size_t)P * d * 4, hipMemcpyDeviceToDevice, g_str));
      return false;
    } else if (use_grp) {
      const bool se_pv = se_par_v_on();
      if (se_pv) {
        CK(hipEventRecord(se_fork_ev_, g_str));
        CK(hipStreamWaitEvent(se_st_, se_fork_ev_, 0));
        hipStream_t m = g_str;
        g_str = se_st_;
        se_chain_b(l, P, d_se_guvb, d_se_hidb, d_se_eyb, d_se_sgb);
        CK(hipEventRecord(se_join_ev_, se_st_));
        g_str = m;
      }
      const bool use_g2 = (gu_m >= 1 && gu_m <= 4) && d_gx_exp != nullptr && P * k <= 512 &&
                          !env_zero("QWENOX_HT4R_G2");
      if (use_g2) {
        static const bool g2_f16 = !env_zero("QWENOX_HT4R_G2_F16");
        if (!pre_done) {
          KP("moe:route");
          if (E == 512)
            launch_k_moe_group2(1, 1, 1, 256, 0, d_topidsb, P, k, 16, d_gx_exp, d_gx_n, d_gx_sl,
                                d_gx_ng, g_str);
          else
            launch_k_moe_group(1, 1, 1, 128, 0, d_topidsb, P, k, 16, d_gx_exp, d_gx_n, d_gx_sl,
                               d_gx_ng, g_str);
        }
        if (g2_f16) {
          __half* x16 = (__half*)d_eyb;
          __half* hid16 = (__half*)d_hidb;
          if (!pre_done) {
            KP("moe:rot_in");
            v2_rot(d_xb, d, x16, d, gu.suh, nullptr, d, P, true);  // d_eyb free until reduce
          }
          KP("moe:up");
          launch_k_ht43_moe_gu_mid_g2_h(P * k, gu.data, gu.svh, dn.suh, x16, d_gx_exp, d_gx_n,
                                        d_gx_sl, d_gx_ng, hid16, d, mid, k, g_str, gu_m);
          KP("moe:down");
          launch_k_ht4r_moe_dn_g2_h(P * k, dn.data, dn.svh, hid16, d_topwb, d_gx_exp, d_gx_n,
                                    d_gx_sl, d_gx_ng, (float*)d_guvb, d, mid, k, 16, g_str, dn_m);
        } else {
          if (!pre_done) {
            KP("moe:rot_in");
            v2_rot(d_xb, d, d_eyb, d, gu.suh, nullptr, d, P);  // d_eyb free until reduce
          }
          KP("moe:up");
          launch_k_ht43_moe_gu_mid_g2(P * k, gu.data, gu.svh, dn.suh, d_eyb, d_gx_exp, d_gx_n,
                                      d_gx_sl, d_gx_ng, d_hidb, d, mid, k, g_str, gu_m);
          KP("moe:down");
          launch_k_ht4r_moe_dn_g2(P * k, dn.data, dn.svh, d_hidb, d_topwb, d_gx_exp, d_gx_n,
                                  d_gx_sl, d_gx_ng, (float*)d_guvb, d, mid, k, 16, g_str, dn_m);
        }
      } else {
        const int tile_cap = (P <= 8) ? 4 : 8;
        KP("moe:route");
        moe_routing.run(d_topidsb, d_topwb, d_tokidx, d_pweight, d_eoff, d_pairids, P, k, E);
        launch_k_moe_tiles(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, E, tile_cap);
        const int max_tiles = std::min(P * k, (P * k + tile_cap - 1) / tile_cap + E);
        KP("moe:rot_in");
        v2_rot(d_xb, d, d_eyb, d, gu.suh, nullptr, d, P);  // d_eyb free until reduce
        KP("moe:up");
        launch_k_ht4r_moe_gu_grp(max_tiles, gu.data, gu.svh, d_eyb, d_tokidx, d_moetiles,
                                 d_moentiles, (float*)d_guvb, d, mid, g_str, gu_m, tile_cap);
        KP("moe:mid");
        launch_k_ht4r_mid_rot_grp(max_tiles, (const float*)d_guvb, dn.suh, d_moetiles, d_moentiles,
                                  d_hidb, mid, g_str);
        KP("moe:down");
        launch_k_ht4r_moe_dn_grp(max_tiles, dn.data, dn.svh, d_hidb, d_pweight, d_moetiles,
                                 d_moentiles, (float*)d_guvb, d, mid, g_str, dn_m, tile_cap);
      }
      if (se_pv) {
        CK(hipStreamWaitEvent(g_str, se_join_ev_, 0));
        KP("moe:reduce");
        if (use_g2)
          launch_k_ht4r_reduce_slot_f32((const float*)d_guvb, d_se_eyb, d_se_sgb, acc, P, d, k, g_str);
        else
          launch_k_ht4r_reduce_f32((const float*)d_guvb, d_pairids, d_se_eyb, d_se_sgb, acc, P, d, k, g_str);
        if (!direct_output)
          CK(hipMemcpyAsync(d_yb, acc, (size_t)P * d * 4, hipMemcpyDeviceToDevice, g_str));
        return false;
      }
      KP("moe:reduce");
      if (use_g2)
        launch_k_ht4r_reduce_slot_f32((const float*)d_guvb, nullptr, nullptr, acc, P, d, k, g_str);
      else
        launch_k_ht4r_reduce_f32((const float*)d_guvb, d_pairids, nullptr, nullptr, acc, P, d, k, g_str);
      KP("moe:shared");
      moe_b_shared(l, P, acc, direct_output);
      return false;
    } else {
      v2_rot(d_xb, d, d_eyb, d, gu.suh, nullptr, d, P);  // d_eyb: free until shared expert
      launch_k_ht4r_moe_gu(gu.data, gu.svh, d_eyb, d_topidsb, d_guvb, P, k, d, mid, 16, g_str, gu_m);
      launch_k_ht4r_mid_rot(d_guvb, dn.suh, d_topidsb, d_hidb, P, k, mid, 16, g_str);
      launch_k_ht4r_moe_dn(dn.data, dn.svh, d_hidb, d_topidsb, d_topwb, acc, P, k, d, mid, 16, g_str, dn_m);
    }
    KP("moe:shared");
    moe_b_shared(l, P, acc, direct_output);
    return false;
  }
  bool moe_b_v2(int l, const WView& gu, const WView& dn, float* acc, int P,
                bool direct_output, const float* w4hc = nullptr, uint16_t* Rhc = nullptr,
                bool vseg = false) {
    bool se_pv = false;  // verify shared expert on the side stream (small-P branch)
    const int k = g_cfg.topk, E = g_cfg.experts, d = g_cfg.d, mid = g_cfg.moe_mid;
    if (gu.cols != (uint64_t)d || gu.rows != (uint64_t)E * 2 * mid || dn.dtype != 23 ||
        dn.cols != (uint64_t)mid || dn.rows != (uint64_t)E * d || mid % 128 || d % 128 ||
        2 * mid > 2048)
      throw std::runtime_error("moe_b_v2: unexpected i4r expert shapes");
    const unsigned mid_threads = 2 * mid / 128 * 32;
    const moelut::LutW pgu = lut_i4r_view(gu.data, gu.rows, gu.cols, g_i4r_cb, 2 * mid, mid);
    const moelut::LutW pdn = lut_i4r_view(dn.data, dn.rows, dn.cols, g_i4r_cb, d, 0);
    // D2-S1c: vseg = batched multi-segment verify (R can exceed moe_naive_max
    // while each segment's serial run takes the per-row path) — force the
    // non-LUT per-row path so batched rows stay bit-identical to serial.
    // ngram 长验证块和短前缀重放须与 MTP 保持同一精度。
    const bool lut = !vseg && !(spec_row_invariant && (spec_snap || ngram_verify_active)) &&
                     moe_q4w && !moe_naive && P > moe_naive_max && (k == 10 || k == 8) && moe_deterministic &&
                     !moe_host_route && !moe_ordered && !moe_untiled && P <= maxbatch_cap &&
                     mid % 64 == 0 &&
                     moelut::lut_ok(moelut::kI4R, pgu, true, d) &&
                     moelut::lut_ok(moelut::kI4R, pdn, false, mid);
    if (lut) {
      static bool logged = false;
      if (!logged) {
        logged = true;
        fprintf(stderr, "moe prefill: hgn v2 i4r LUT WMMA\n");
      }
      static const bool sg_fuse = !env_zero("QWENOX_MOE_SG_FUSE");
      KP("moe:shared");
#ifdef QWENOX_NPU
      // M2 重叠：共享专家 gate/up 提交给 NPU 后继续跑路由专家（占 MoE 时间
      // 大头），收尾压在 moe:reduce 前——NPU 的 ~1.5ms 被整个路由阶段盖住。
      // sg_fuse 关时共享专家在 moe_b_shared（路由之后）算，没有重叠点。
      bool npu_pend = false;
      if (sg_fuse) {
        char sg[128], su[128];
        snprintf(sg, sizeof sg, "layers.%d.mlp.shared_expert.gate_proj.weight", l);
        snprintf(su, sizeof su, "layers.%d.mlp.shared_expert.up_proj.weight", l);
        npu_pend = npu_shexp_submit(l, P, sg, su);
      }
      if (sg_fuse && !npu_pend) moe_b_shared_ey(l, P);
#else
      if (sg_fuse) moe_b_shared_ey(l, P, !Rhc && !dbg);
#endif
      KP("moe:route");
      moe_routing.run(d_topidsb, d_topwb, d_tokidx, d_pweight, d_eoff, d_pairids, P, k, E);
      // §11.5 多 tile 共享解码（mt）：tile 按 128 slot 合并（同专家两个 64-slot
      // tile 一个 CTA 解码一遍），逐 bit 不变；默认开，QWENOX_MOE_MT=0 回退。
      // microbench：P=2048 亏 5%、4096 +1.8%、8192 +7.5%、16384 +5.5%——按平均
      // 每专家 slot 数 >= 80 设门槛，小 P（tail chunk / 短 prompt）走原路径。
      // QWENOX_MOE_A4 —— 可选的 prefill 提速开关（hipfire IU4 路线），默认关。
      // 路由专家的激活按 128 元素量化成 int4（k_quant_a4），GEMM 走
      // v_wmma_i32_16x16x16_iu4（k_moe_iu4，gfx1151 上是 f16 WMMA 的 2 倍算力）。
      // 取值为位掩码：1 = gate/up，2 = down，3 = 两者。
      //   * 收益：64K 稳态 1609 → 1752（=3，+8.9%；=1 +6.8%，=2 +0.4%）。
      //   * 代价：不逐 bit。Windows KLD（bf16_c512，逐 token 走 prefill 打分）
      //     0.1075 → 0.1427（=3；=1 0.1280，=2 0.1226）。只影响 prompt 部分，
      //     生成的 token 走 decode，不经过这条路径；hipfire 在 27B 上的任务
      //     评测（HumanEval / GSM8K / MMLU-Pro）两条路径互有胜负，在噪声内。
      //   * 打开时 MoE 固定 BN64 tile（不走 mt/hyb）。
      // 并发：d_a4* 与 d_hidb / d_guvb 一样是 P 行 prefill 工作区，在一次 MoE
      // 调用内写完即读完；并发 slot 只在 chunk 之间或层边界（D1b 先排空 GPU）
      // 交接，交接时这些缓冲不含活数据，多路 prefill 共用一份即可。verify /
      // 合批 verify / D1b 借用的小 P 不进 LUT 路径。
      const int a4m = (!vseg && d_a4x && !env_zero("QWENOX_V2_PAIRS_F16")) ? moe_a4_env() : 0;
      const bool a4 = a4m != 0, a4_up = a4m & 1, a4_dn = a4m & 2;
      if (a4) {
        static bool la = false;
        if (!la) {
          la = true;
          fprintf(stderr,
                  "moe prefill: QWENOX_MOE_A4=%d W4A4 iu4 on (%s%s; faster prefill, "
                  "prompt KLD +0.015~0.035, decode unaffected)\n",
                  a4m, a4_up ? "up " : "", a4_dn ? "down" : "");
        }
      }
      static const bool a4_opt = !env_zero("QWENOX_MOE_A4_OPT");
      static const bool a4_fuse_dn = !env_zero("QWENOX_MOE_A4_FUSE_DN");
      static const bool a4_mt_up_env = getenv("QWENOX_MOE_A4_MT_UP") != nullptr &&
                                       strcmp(getenv("QWENOX_MOE_A4_MT_UP"), "0") != 0;
      static const bool a4_mt_dn_env = !env_zero("QWENOX_MOE_A4_MT_DN");
      const bool a4_mt_up = a4_up && a4_mt_up_env;
      const bool a4_mt_dn = a4_dn && a4_mt_dn_env;
      static const bool moe_mt_env = !env_zero("QWENOX_MOE_MT");
      const bool mt_up = moe_mt_env && (!a4_up || a4_mt_up) && (int64_t)P * k >= 80 * E;
      const bool mt_dn = moe_mt_env && (!a4_dn || a4_mt_dn) && (int64_t)P * k >= 80 * E;
      static const bool moe_hyb_env = !env_zero("QWENOX_MOE_HYB") && d_moetilesA;
      const bool hyb_up = moe_hyb_env && !vseg && (!a4_up || a4_mt_up);
      const bool hyb_dn = moe_hyb_env && !vseg && (!a4_dn || a4_mt_dn);
      auto build_tiles = [&](bool use_hyb, bool use_mt) -> int {
        if (use_hyb) {
          launch_k_moe_tiles_hyb(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, d_moetilesA,
                                                d_moentilesA, E);
          return std::min((P * k) / 65 + 1, (P * k + 127) / 128 + E);
        }
        launch_k_moe_tiles(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, E, use_mt ? 128 : 64);
        return use_mt ? (P * k + 127) / 128 + E : (P * k + 63) / 64 + E;
      };
      int max_tiles = build_tiles(hyb_up, mt_up);
      const int max_tiles_a = std::min(E, P * k);
      __half* x16 = (__half*)d_xbf16b;
      __half* hid = (__half*)d_hidb;
      KP("moe:rot_in");
      const bool x16_in = xb_bf16_only_;
      xb_bf16_only_ = false;
      if (a4_up && a4_opt) {
        const unsigned waves = (unsigned)P * (d / 128);
        if (x16_in)
          launch_k_v2_rot_a4_v1((waves + 7) / 8, 1, 1, 256, 0, d_xbf16, d, d_a4x, d_a4xs, gu.suh, d, P, g_str);
        else
          launch_k_v2_rot_a4_v2((waves + 7) / 8, 1, 1, 256, 0, d_xb, d, d_a4x, d_a4xs, gu.suh, d, P, g_str);
      } else if (x16_in) {
        const unsigned waves = (unsigned)P * (d / 128);
        launch_k_v2_rot_v3((waves + 7) / 8, 1, 1, 256, 0, d_xbf16, d, x16, d, gu.suh, nullptr, d, P, g_str);
      } else {
        v2_rot(d_xb, d, x16, d, gu.suh, nullptr, d, P, true);
      }
      KP("moe:up");
      // up + mid fused (方向 3): hid = fwht(silu(g)*u*suh) 直接落盘，
      // 省掉 guv16 的写读往返和 k_i4r_mid 那次 launch，数学逐位一致。
      const bool fused_dn_q = a4_opt && a4_up && a4_dn && a4_fuse_dn;
      if (a4_up) {
        if (!a4_opt)
          launch_quant_a4(x16, P, d, d_a4x, d_a4xs, g_str);
        const Iu4W qgu{gu.data, gu.data + gu.rows * gu.cols / 2, 2 * mid, mid};
        if (hyb_up) {
          if (fused_dn_q) {
            launch_moe_iu4(true, true, 128, mid / 128, max_tiles, qgu, d_a4x, d_a4xs,
                           d_tokidx, d_moetiles, d_moentiles, hid, mid, d, gu.svh, dn.suh,
                           d_a4h, d_a4hs, g_str);
            launch_moe_iu4(true, true, 64, mid / 128, max_tiles_a, qgu, d_a4x, d_a4xs,
                           d_tokidx, d_moetilesA, d_moentilesA, hid, mid, d, gu.svh, dn.suh,
                           d_a4h, d_a4hs, g_str);
          } else {
            launch_moe_iu4(true, false, 128, mid / 128, max_tiles, qgu, d_a4x, d_a4xs,
                           d_tokidx, d_moetiles, d_moentiles, hid, mid, d, gu.svh, dn.suh,
                           nullptr, nullptr, g_str);
            launch_moe_iu4(true, false, 64, mid / 128, max_tiles_a, qgu, d_a4x, d_a4xs,
                           d_tokidx, d_moetilesA, d_moentilesA, hid, mid, d, gu.svh, dn.suh,
                           nullptr, nullptr, g_str);
          }
        } else if (mt_up) {
          if (fused_dn_q)
            launch_moe_iu4(true, true, 128, mid / 128, max_tiles, qgu, d_a4x, d_a4xs,
                           d_tokidx, d_moetiles, d_moentiles, hid, mid, d, gu.svh, dn.suh,
                           d_a4h, d_a4hs, g_str);
          else
            launch_moe_iu4(true, false, 128, mid / 128, max_tiles, qgu, d_a4x, d_a4xs,
                           d_tokidx, d_moetiles, d_moentiles, hid, mid, d, gu.svh, dn.suh,
                           nullptr, nullptr, g_str);
        } else if (fused_dn_q)
          launch_moe_iu4(true, true, 64, mid / 128, max_tiles, qgu, d_a4x, d_a4xs, d_tokidx,
                         d_moetiles, d_moentiles, hid, mid, d, gu.svh, dn.suh, d_a4h, d_a4hs,
                         g_str);
        else
          launch_moe_iu4(true, false, 64, mid / 128, max_tiles, qgu, d_a4x, d_a4xs, d_tokidx,
                         d_moetiles, d_moentiles, hid, mid, d, gu.svh, dn.suh, nullptr, nullptr,
                         g_str);
      } else if (hyb_up) {
        moe_lut_up_mid_mt(pgu, x16, d_tokidx, d_moetiles, d_moentiles, max_tiles, hid, gu.svh,
                          dn.suh, mid, d, g_str);
        moe_lut_up_mid(pgu, x16, d_tokidx, d_moetilesA, d_moentilesA, max_tiles_a, hid, gu.svh,
                       dn.suh, mid, d, g_str);
      } else if (mt_up)
        moe_lut_up_mid_mt(pgu, x16, d_tokidx, d_moetiles, d_moentiles, max_tiles, hid, gu.svh,
                          dn.suh, mid, d, g_str);
      else
        moe_lut_up_mid(pgu, x16, d_tokidx, d_moetiles, d_moentiles, max_tiles, hid, gu.svh, dn.suh,
                       mid, d, g_str);
      KP("moe:mid");
      KP("moe:down");
      if (hyb_dn != hyb_up || mt_dn != mt_up) max_tiles = build_tiles(hyb_dn, mt_dn);
      static const bool pairs_f16 = !env_zero("QWENOX_V2_PAIRS_F16");
      if (a4_dn) {
        if (!fused_dn_q)
          launch_quant_a4(hid, P * k, mid, d_a4h, d_a4hs, g_str);
        const Iu4W qdn{dn.data, dn.data + dn.rows * dn.cols / 2, d, 0};
        if (hyb_dn) {
          launch_moe_iu4(false, false, 128, d / 128, max_tiles, qdn, d_a4h, d_a4hs, nullptr,
                         d_moetiles, d_moentiles, (__half*)d_guvb, d, mid, nullptr, nullptr,
                         nullptr, nullptr, g_str);
          launch_moe_iu4(false, false, 64, d / 128, max_tiles_a, qdn, d_a4h, d_a4hs,
                         nullptr, d_moetilesA, d_moentilesA, (__half*)d_guvb, d, mid, nullptr,
                         nullptr, nullptr, nullptr, g_str);
        } else if (mt_dn)
          launch_moe_iu4(false, false, 128, d / 128, max_tiles, qdn, d_a4h, d_a4hs, nullptr,
                         d_moetiles, d_moentiles, (__half*)d_guvb, d, mid, nullptr, nullptr,
                         nullptr, nullptr, g_str);
        else
          launch_moe_iu4(false, false, 64, d / 128, max_tiles, qdn, d_a4h, d_a4hs, nullptr,
                         d_moetiles, d_moentiles, (__half*)d_guvb, d, mid, nullptr, nullptr,
                         nullptr, nullptr, g_str);
      } else if (hyb_dn) {
        moe_lut_down_mt(pdn, hid, d_moetiles, d_moentiles, max_tiles, d_guvb, d, mid, g_str,
                        pairs_f16);
        moe_lut_down(moelut::kI4R, pdn, hid, d_moetilesA, d_moentilesA, max_tiles_a, d_guvb, d,
                     mid, g_str, pairs_f16);
      } else if (mt_dn)
        moe_lut_down_mt(pdn, hid, d_moetiles, d_moentiles, max_tiles, d_guvb, d, mid, g_str,
                        pairs_f16);
      else
        moe_lut_down(moelut::kI4R, pdn, hid, d_moetiles, d_moentiles, max_tiles, d_guvb, d, mid,
                     g_str, pairs_f16);
      KP("moe:reduce");
#ifdef QWENOX_NPU
      // NPU 收尾压在 reduce 入队前：host 在此 WaitHost 时 GPU 仍在跑路由专家，
      // finish 的 down_proj+sgate 入队早于 reduce，与 M1 的 GPU 侧顺序一致。
      if (npu_pend) moe_b_shared_ey(l, P);
#endif
      const unsigned waves = (unsigned)P * (d / 128);
      if (sg_fuse && Rhc) {
        if (pairs_f16)
          launch_k_v2_reduce_rot_hc_v1((waves + 7) / 8, 1, 1, 256, 0, (const __half*)d_guvb, d_pairids, d_pweight, dn.svh, d_eyb, d_sgb, w4hc, Rhc, P, d, g_str, k);
        else
          launch_k_v2_reduce_rot_hc_v2((waves + 7) / 8, 1, 1, 256, 0, d_guvb, d_pairids, d_pweight, dn.svh, d_eyb, d_sgb, w4hc, Rhc, P, d, g_str, k);
        KP("moe:tail");
        return true;
      }
      const bool ey16 = ey_bf16_;
      ey_bf16_ = false;
      const bool out16 = lt_bf16_on(3) && direct_output && gr_bf16 && prefill_fused && !dbg &&
                         P >= 1024 && (!gr_scatter_norm || inj_fuse_on());
      if (pairs_f16) {
        if (ey16 && out16)
          launch_k_v2_reduce_rot_v1((waves + 7) / 8, 1, 1, 256, 0, (const __half*)d_guvb, d_pairids, d_pweight, dn.svh, sg_fuse ? (const uint16_t*)d_eyb : nullptr, d_sgb, (uint16_t*)acc, P, d, g_str, k);
        else if (ey16)
          launch_k_v2_reduce_rot_v2((waves + 7) / 8, 1, 1, 256, 0, (const __half*)d_guvb, d_pairids, d_pweight, dn.svh, sg_fuse ? (const uint16_t*)d_eyb : nullptr, d_sgb, acc, P, d, g_str, k);
        else if (out16)
          launch_k_v2_reduce_rot_v3((waves + 7) / 8, 1, 1, 256, 0, (const __half*)d_guvb, d_pairids, d_pweight, dn.svh, sg_fuse ? d_eyb : nullptr, d_sgb, (uint16_t*)acc, P, d, g_str, k);
        else
          launch_k_v2_reduce_rot_v4((waves + 7) / 8, 1, 1, 256, 0, (const __half*)d_guvb, d_pairids, d_pweight, dn.svh, sg_fuse ? d_eyb : nullptr, d_sgb, acc, P, d, g_str, k);
        if (out16) yb_bf16_ = true;
      } else {
        launch_k_v2_reduce_rot_v5((waves + 7) / 8, 1, 1, 256, 0, d_guvb, d_pairids, d_pweight, dn.svh, sg_fuse ? d_eyb : nullptr, d_sgb, acc, P, d, g_str, k);
      }
      KP("moe:tail");
      if (sg_fuse) {
        if (!direct_output)
          CK(hipMemcpyAsync(d_yb, acc, (size_t)P * d * 4, hipMemcpyDeviceToDevice, g_str));
      } else {
        moe_b_shared(l, P, acc, direct_output);
      }
      return false;
    } else {
      const XCodes cg = xcodes(gu), cd = xcodes(dn);
      const bool direct_down = moe_down_topk && (k == 10 || k == 8);
      // QWENOX_SE_PAR (verify): shared expert || routed experts, private buffers.
      se_pv = se_par_v_on() && P >= 2 && P <= 48;
      if (se_pv) {
        CK(hipEventRecord(se_fork_ev_, g_str));
        CK(hipStreamWaitEvent(se_st_, se_fork_ev_, 0));
        hipStream_t m = g_str;
        g_str = se_st_;
        se_chain_b(l, P, d_se_guvb, d_se_hidb, d_se_eyb, d_se_sgb);
        CK(hipEventRecord(se_join_ev_, se_st_));
        g_str = m;
      }
      if (!direct_down) CK(hipMemsetAsync(acc, 0, (size_t)P * d * 4, g_str));
      v2_rot(d_xb, d, d_eyb, d, gu.suh, nullptr, d, P);  // d_eyb: free until the shared expert
      const uint64_t pairs = (uint64_t)P * k * mid;
      // QWENOX_MOE_GRP: verify rows that routed to the same expert share one
      // weight pass and one dequant (k_q4cp_gemv_gg2), bit-exact per slot.
      // Dequant (codebook lookup + shift) costs ~3x the dot products, so the
      // duplicate experts of a P-row verify are pure waste: at P=5 our grid is
      // 2000 blocks where halogen's equivalent is 1600, exactly the dup ratio.
      // MOE_SORT only permutes warps (09-28: +0.3%); this removes groups.
      static const bool moe_grp_v2 =
          getenv("QWENOX_MOE_GRP") != nullptr && !env_zero("QWENOX_MOE_GRP");
      if (moe_gg_on() && d_gx_exp && P >= 2 && P <= 48 && P * k <= 512) {
        if (g_cfg.experts == 512)
          launch_k_moe_group2(1, 1, 1, 256, 0, d_topidsb, P, k, 16, d_gx_exp, d_gx_n, d_gx_sl, d_gx_ng, g_str);
        else
          launch_k_moe_group(1, 1, 1, 128, 0, d_topidsb, P, k, 16, d_gx_exp, d_gx_n, d_gx_sl, d_gx_ng, g_str);
        // Zero-idle-lane verify MoE up (16 lanes/row, 80/16=5 passes) with
        // singleton (ns==1) fast path. Row-invariant; KLD-gated.
        if ((gu.cols % 512) == 0) {
          launch_k_q4cp_gemv_ggx_16l((unsigned)((2 * mid + 31) / 32), (unsigned)(P * k), 1, 512, 0, cg.codes, cg.scales, cg.cb, d_eyb, d_guvb, (uint64_t)2 * mid, gu.cols, gu.scale_stride, (uint64_t)d, k, d_gx_exp, d_gx_n, d_gx_sl, d_gx_ng, g_str);
        } else {
          const uint64_t pps = (uint64_t)mid;  // (2*mid + 1) / 2 row pairs
          launch_k_q4cp_gemv_ggx_v1((unsigned)((pps + 15) / 16), (unsigned)(P * k), 1, 512, 0, cg.codes, cg.scales, cg.cb, d_eyb, d_guvb, (uint64_t)2 * mid, gu.cols, gu.scale_stride, (uint64_t)d, k, d_gx_exp, d_gx_n, d_gx_sl, d_gx_ng, g_str);
        }
      } else if (moe_grp_v2 && P >= 2 && P * k <= 256) {
        launch_k_moe_pair_slots(1, 1, 1, 64, 0, d_topidsb, P, k, 16, d_pair_a, d_pair_b, d_ngrp, g_str);
        launch_k_q4cp_gemv_gg2_v2((unsigned)((pairs + 15) / 16), 1, 1, 512, 0, cg.codes, cg.scales, cg.cb, d_eyb, d_guvb, d_topidsb, (uint64_t)2 * mid, gu.cols, gu.scale_stride, (uint64_t)d, 16, k, d_pair_a, d_pair_b, d_ngrp, g_str);
      } else
      launch_k_q4cp_gemv_gg_v1((unsigned)((pairs + 15) / 16), 1, 1, 512, 0, cg.codes, cg.scales, cg.cb, d_eyb, d_guvb, d_topidsb, (uint64_t)2 * mid, gu.cols, gu.scale_stride, P * k, (uint64_t)d, 16, k, nullptr, g_str);
      launch_k_i4r_mid(P * k, 1, 1, mid_threads, 0, d_guvb, 2 * mid, d_hidb, mid, gu.svh, dn.suh, mid, 0, nullptr, nullptr, 0, g_str);
      if (direct_down) {
        // QWENOX_MOE_GDX=0 opt-out: grouped down_proj reusing the up phase's
        // expert groups — each distinct expert's down weights are read once
        // (see k_q4cp_gemv_gdx_h16; bit-identical to the fused kernel).
        static const bool moe_gdx = !env_zero("QWENOX_MOE_GDX");
        if (moe_gdx && moe_gg_on() && d_gx_exp && P >= 2 && P <= 48 && P * k <= 512) {
          if ((dn.cols % 128) == 0) {
            launch_k_q4cp_gemv_gdx_4l((unsigned)((d + 127) / 128), (unsigned)(P * k), 1, 512, 0, cd.codes, cd.scales, cd.cb, d_hidb, d_guvb, (uint64_t)d, dn.cols, dn.scale_stride, (uint64_t)mid, d_gx_exp, d_gx_n, d_gx_sl, d_gx_ng, g_str, k);
          } else {
            const uint64_t row_pairs = (d + 1) / 2;
            launch_k_q4cp_gemv_gdx_h16_v1((unsigned)((row_pairs + 15) / 16), (unsigned)(P * k), 1, 512, 0, cd.codes, cd.scales, cd.cb, d_hidb, d_guvb, (uint64_t)d, dn.cols, dn.scale_stride, (uint64_t)mid, d_gx_exp, d_gx_n, d_gx_sl, d_gx_ng, g_str, k);
          }
          const unsigned waves = (unsigned)P * (d / 128);
          if (se_pv) {
            CK(hipStreamWaitEvent(g_str, se_join_ev_, 0));
            launch_k_v2_wsum_rot_sg((waves + 7) / 8, 1, 1, 256, 0, d_guvb, d_topwb, dn.svh, d_se_eyb, d_se_sgb, direct_output ? acc : d_yb, P, d, 16, g_str, k);
            return false;
          }
          launch_k_v2_wsum_rot_sg((waves + 7) / 8, 1, 1, 256, 0, d_guvb, d_topwb, dn.svh, nullptr, nullptr, acc, P, d, 16, g_str, k);
          moe_b_shared_ey(l, P);
          if (!direct_output) {
            launch_k_axpy_sg_out((P * d + 255) / 256, 1, 1, 256, 0, acc, d_eyb, d_sgb, d_yb, d, P * d, g_str);
          } else {
            launch_k_axpy_sg((P * d + 255) / 256, 1, 1, 256, 0, acc, d_eyb, d_sgb, d, P * d, g_str);
          }
          return false;
        } else {
        const uint64_t row_pairs = (d + 1) / 2, warps_per_block = 128 / 32;
        launch_k_q4cp_gemv_gd_topk_h16_v3((unsigned)(((uint64_t)P * row_pairs + warps_per_block - 1) / warps_per_block), 1, 1, 128, 0, cd.codes, cd.scales, cd.cb, d_hidb, acc, d_topidsb, d_topwb, (uint64_t)d, dn.cols, dn.scale_stride, (uint64_t)mid, P, 16, (uint64_t)d, g_str, k);
        }
      } else {
        const uint64_t pairs2 = (uint64_t)P * k * ((d + 1) / 2);
        launch_k_q4cp_gemv_gd_v3((unsigned)((pairs2 + 15) / 16), 1, 1, 512, 0, cd.codes, cd.scales, cd.cb, d_hidb, acc, d_topidsb, d_topwb, (uint64_t)d, dn.cols, dn.scale_stride, (uint64_t)mid, P * k, 16, (uint64_t)d, k, g_str);
      }
    }
    v2_rot(acc, d, acc, d, nullptr, dn.svh, d, P);
    if (se_pv) {
      CK(hipStreamWaitEvent(g_str, se_join_ev_, 0));
      launch_k_axpy_sg((P * g_cfg.d + 255) / 256, 1, 1, 256, 0, acc, d_se_eyb, d_se_sgb, g_cfg.d, P * g_cfg.d, g_str);
      if (!direct_output)
        CK(hipMemcpyAsync(d_yb, acc, (size_t)P * g_cfg.d * 4, hipMemcpyDeviceToDevice, g_str));
    } else {
      moe_b_shared(l, P, acc, direct_output);
    }
    return false;
  }

  // Shared expert of trunk layer l added into acc (routed sum), then acc -> d_yb.
  void moe_b_shared(int l, int P, float* acc, bool direct_output) {
    moe_b_shared_ey(l, P);
    launch_k_axpy_sg((P * g_cfg.d + 255) / 256, 1, 1, 256, 0, acc, d_eyb, d_sgb, g_cfg.d, P * g_cfg.d, g_str);
    if (!direct_output)
      CK(hipMemcpyAsync(d_yb, acc, (size_t)P * g_cfg.d * 4, hipMemcpyDeviceToDevice,
                        g_str));
  }
  // Shared-expert gate + up projections: P rows of x (row stride K) -> yg / yu
  // ([P][rows] each). QWENOX_DENSE_WMMA: one k_ht_wmma pair launch on every
  // path (decode gemv, draft, verify -- the pair's numerics differ from two
  // separate launches, so all P must take it); otherwise, or when the pair
  // does not apply (non-ht weights), exactly the old two calls: gemv() at the
  // single-row decode sites (one_row), gemm() at the batched ones.
  void se_gate_up(const char* gname, const char* uname, const float* x, float* yg, float* yu,
                  int P, bool one_row) {
    const WView g = wview(ckpt.at(gname)), u = wview(ckpt.at(uname));
    static const bool no_mr = getenv("QWENOX_NO_GEMVMR") != nullptr;
    if (one_row && !dense_wmma_p1_on() && gemv2(g, u, x, yg, yu)) return;  // P=1: stay on k_ht_gemv_multi
    if (dense_wmma_on() && (one_row || (!no_mr && P <= gemvmr_maxp())) &&
        ht_wmma_pair(g, u, x, false, g.cols, yg, yu, g.rows, P))
      return;
    if (one_row && gemv2(g, u, x, yg, yu)) return;  // D4: same dtype/cols
    static const bool q8_fuse_se = !env_zero("QWENOX_Q8_FUSE");
    if (!one_row && !no_mr && q8_fuse_se && P >= 1 && P <= 8 && g.dtype == 25 && u.dtype == 25 &&
        g.cols == u.cols && g.rows > 0 && u.rows > 0 && (g.cols & 127) == 0 &&
        ((((uintptr_t)x | (uintptr_t)yg | (uintptr_t)yu) & 15) == 0)) {
      Q8G4Mat4 m{};
      m.w[0] = g.data;
      m.y[0] = yg;
      m.rows[0] = g.rows;
      m.w[1] = u.data;
      m.y[1] = yu;
      m.rows[1] = u.rows;
      m.n = 2;
      if (q8g32_g4_wmma_fused4_st(P, false, m, (const void*)x, g.cols, g.cols, g_str))
        return;
    }
    if (!one_row && !no_mr && q8_fuse_se && P >= 1 && P <= 8 && g.dtype == 8 && u.dtype == 8 &&
        g.cols == u.cols && g.rows > 0 && u.rows > 0 && (g.cols % 32) == 0 &&
        (!dense_wmma_q8_on() || (g.cols >= 256 && (g.cols & (g.cols - 1)) == 0)) &&
        ((((uintptr_t)x | (uintptr_t)yg | (uintptr_t)yu) & 15) == 0)) {
      Q8Mat4 m{};
      m.q[0] = (const int8_t*)g.data;
      m.s[0] = (const __half*)(g.data + g.rows * g.cols);
      m.y[0] = yg;
      m.rows[0] = g.rows;
      m.q[1] = (const int8_t*)u.data;
      m.s[1] = (const __half*)(u.data + u.rows * u.cols);
      m.y[1] = yu;
      m.rows[1] = u.rows;
      m.n = 2;
      const int lpr = g.cols < 1024 ? 8
                    : (g.cols >= 4096 || (g.cols >= 2048 && g.cols % 1024 == 0)) ? 32 : 16;
      q8g32_gemv_fused4_st(P, false, lpr, m, (const void*)x, g.cols, g.cols, g_str);
      return;
    }
    if (one_row) {
      gemv(g, x, yg);
      gemv(u, x, yu);
    } else {
      gemm(g, x, yg, P);
      gemm(u, x, yu, P);
    }
  }
#ifdef QWENOX_NPU
  // ---- NPU 卸载（29_npu.inc；运行时 QWENOX_NPU=1 启用，QWENOX_NPU_MINP 调
  // 行数门槛，默认 4097——NPU kernel 固定算满 4096 行，P 不超过它时纯亏）----
  std::unique_ptr<NpuGemm> npu_;
  bool npu_off_ = false;  // 初始化或运行失败过一次 -> 永久回退 GPU
  int npu_a_ = -1, npu_cg_ = -1, npu_cu_ = -1;
  std::vector<int> npu_bg_, npu_bu_;  // 每层 gate/up 的 B 缓冲
  std::vector<char> npu_wready_;      // 每层：B 已编码
  float* d_npu_se_ = nullptr;         // [maxbatch][1280] gate|up 两半（M2 收尾用：
                                      // d_guvb/d_hidb 那时被路由专家 pairs 占用）
  int npu_pend_l_ = -1, npu_pend_P_ = 0;  // 已提交未收尾的共享专家（M2 重叠）
  // M3：GDN z 门控（in_proj_z 6144x2560 = 6 片 N=1024）。gdn_proj_in_b 提交，
  // gdn_b 的 gated norm（z 消费点）前收尾：NPU 的 ~4.4ms 被 qkv GEMM +
  // conv + scan（~42ms）盖住。B 缓冲按 GDN 序号 gi = l-(l+1)/4 索引。
  // 实测稳态仅 +0.4%（gdn:proj -95ms/chunk，被带宽争抢抵消大半），且 NPU
  // 高频提交在多租户下触发过整机挂死——默认关，QWENOX_NPU_Z=1 开。
  std::vector<std::array<int, 6>> npu_bz_;  // [ngdn][6] z 的 B 切片
  std::vector<char> npu_zready_;            // [ngdn]
  int npu_cz_[6] = {-1, -1, -1, -1, -1, -1};
  int npu_pend_z_l_ = -1, npu_pend_z_P_ = 0;  // 已提交未收尾的 z
  static bool npu_z_on() {
    static const bool on = [] {
      const char* s = getenv("QWENOX_NPU_Z");
      return s && *s && strcmp(s, "0") != 0;
    }();
    return on;
  }
  // M4：QSA q/gate（q_proj 12288x2560 = q 6 片 + gate 6 片），分半提交：
  // 单段 NPU 连续负载压到 6 片 ~4.4ms（12 片 ~9ms 在独占下也硬死机过）。
  // q 半在 qsa_idx_b 入口提交（窗口 = qsa:idx ~5ms + k/v GEMM），qsplit 前
  // 收尾；gate 半在 qsa:flash 前提交（~200ms 窗口），sigmoid gate 前收尾。
  // 依赖 gate_bf16 路径（默认开；QWENOX_QSA_GATE_BF16=0 时 qsplit 提前消费
  // gate 半，与分半冲突 -> 不卸载）。B 缓冲按 QSA 序号 qi=l/4。
  // QWENOX_NPU_QG=1 开（默认关：分半提交版仍触发硬死机，方向已封，
  // 见 NPU-WIN-FEASIBILITY.md §6f；仅 slot<0 && r0==0 的正常 prefill 提交）。
  std::vector<std::array<int, 12>> npu_bqg_;  // [nqsa][12]
  std::vector<char> npu_qgready_;             // [nqsa]
  int npu_cqg_[12] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  int npu_pend_qg_l_ = -1, npu_pend_qg_P_ = 0;  // 已提交未收尾的 qg
  int npu_pend_qg_stage_ = 0;  // 1=q 半在飞 2=q 半已收尾 3=gate 半在飞
  static bool npu_qg_on() {
    static const bool on = [] {
      const char* s = getenv("QWENOX_NPU_QG");
      return s && *s && strcmp(s, "0") != 0;
    }();
    return on;
  }

  static int npu_minp() {
    static const int v = [] {
      const char* s = getenv("QWENOX_NPU_MINP");
      return s && *s ? atoi(s) : 4097;
    }();
    return v;
  }

  bool npu_init() {
    std::string err;
    npu_.reset(NpuGemm::Create(err));
    if (!npu_) {
      fprintf(stderr, "%s NPU 卸载不可用：%s（回退 GPU）\n", log_ts(), err.c_str());
      npu_off_ = true;
      return false;
    }
    npu_a_ = npu_->NewBuffer(NpuGemm::kABytes);
    npu_cg_ = npu_->NewBuffer(NpuGemm::kCBytes);
    npu_cu_ = npu_->NewBuffer(NpuGemm::kCBytes);
    bool ok = npu_a_ >= 0 && npu_cg_ >= 0 && npu_cu_ >= 0;
    npu_bg_.resize(g_cfg.layers, -1);
    npu_bu_.resize(g_cfg.layers, -1);
    for (int l = 0; ok && l < g_cfg.layers; ++l) {
      npu_bg_[l] = npu_->NewBuffer(NpuGemm::kBBytes);
      npu_bu_[l] = npu_->NewBuffer(NpuGemm::kBBytes);
      ok = npu_bg_[l] >= 0 && npu_bu_[l] >= 0;
    }
    const int ngdn = g_cfg.layers - g_cfg.layers / 4;
    if (ok && npu_z_on()) {
      npu_bz_.resize(ngdn);
      npu_zready_.assign(ngdn, 0);
      for (int i = 0; ok && i < 6; ++i) {
        npu_cz_[i] = npu_->NewBuffer(NpuGemm::kCBytes);
        ok = npu_cz_[i] >= 0;
      }
      for (int gi = 0; ok && gi < ngdn; ++gi)
        for (int s = 0; s < 6; ++s) {
          npu_bz_[gi][s] = npu_->NewBuffer(NpuGemm::kBBytes);
          ok = npu_bz_[gi][s] >= 0;
        }
    }
    const int nqsa = g_cfg.layers / 4;
    if (ok && npu_qg_on()) {
      npu_bqg_.resize(nqsa);
      npu_qgready_.assign(nqsa, 0);
      for (int i = 0; ok && i < 12; ++i) {
        npu_cqg_[i] = npu_->NewBuffer(NpuGemm::kCBytes);
        ok = npu_cqg_[i] >= 0;
      }
      for (int qi = 0; ok && qi < nqsa; ++qi)
        for (int s = 0; s < 12; ++s) {
          npu_bqg_[qi][s] = npu_->NewBuffer(NpuGemm::kBBytes);
          ok = npu_bqg_[qi][s] >= 0;
        }
    }
    if (!ok) {
      fprintf(stderr, "%s NPU 卸载不可用：固定页分配失败（回退 GPU）\n", log_ts());
      npu_off_ = true;
      npu_.reset();
      return false;
    }
    // A 缓冲清一次零：NPU kernel 固定读满 4096 行，本 chunk 未编码的行得是零
    memset(npu_->Host(npu_a_), 0, NpuGemm::kABytes);
    npu_wready_.assign(g_cfg.layers, 0);
    CK(hipMalloc(&d_npu_se_, (size_t)maxbatch * 1280 * 4));
    const double mb =
        (g_cfg.layers * 2.0 * NpuGemm::kBBytes + NpuGemm::kABytes +
         2.0 * NpuGemm::kCBytes +
         (npu_z_on() ? (double)ngdn * 6 * NpuGemm::kBBytes + 6.0 * NpuGemm::kCBytes : 0) +
         (npu_qg_on() ? (double)nqsa * 12 * NpuGemm::kBBytes + 12.0 * NpuGemm::kCBytes : 0)) /
        1e6;
    fprintf(stderr,
            "%s NPU 卸载就绪：共享专家 gate/up（%d 层）%s%s（%.0f MB 固定页，P>=%d 时 "
            "前 4096 行给 NPU）\n",
            log_ts(), g_cfg.layers, npu_z_on() ? " + GDN z 门控（6 片/层）" : "",
            npu_qg_on() ? " + QSA q/gate（12 片/层）" : "", mb,
            npu_minp());
    return true;
  }

  // 层 l 的 gate/up 权重编码进 pinned B 缓冲（每层一次；gemm_wbf16 把任意
  // dtype 反量化成 bf16——数值与 GPU GEMM 的输入一致，之后才是 NPU 的
  // 块浮点量化，误差由 KLD 把关）。
  bool npu_enc_layer(int l, const char* gname, const char* uname) {
    const WView ws[2] = {wview(ckpt.at(gname)), wview(ckpt.at(uname))};
    if (ws[0].rows != 640 || ws[0].cols != 2560 || ws[1].rows != 640 ||
        ws[1].cols != 2560) {
      npu_off_ = true;  // 形状不符（不是本模型）：整体回退
      return false;
    }
    const int bids[2] = {npu_bg_[l], npu_bu_[l]};
    constexpr size_t groups = (size_t)2560 * 1024 / 8;
    for (int i = 0; i < 2; ++i) {
      const uint16_t* wbf = gemm_wbf16(ws[i]);
      launch_k_npu_enc_w((unsigned)((groups + 255) / 256), 256, 0, g_str, wbf, (uint8_t*)npu_->Dev(bids[i]), 640);
    }
    CK(hipStreamSynchronize(g_str));
    npu_->FinalizeWeights(bids[0]);
    npu_->FinalizeWeights(bids[1]);
    npu_wready_[l] = 1;
    return true;
  }

  // M2 提交：编码 A（行 [0, min(P,4096))）后把 gate/up 两次 run 交给 worker，
  // 立即返回——NPU 与后续 GPU 路由专家阶段重叠。true = 已挂上
  // npu_pend_，调用方必须在消费 d_eyb/d_sgb 之前调 npu_shexp_finish()。
  bool npu_shexp_submit(int l, int P, const char* gname, const char* uname) {
    static const bool want = [] {
      const char* s = getenv("QWENOX_NPU");
      return s && *s && strcmp(s, "0") != 0;
    }();
    if (!want || npu_off_ || P < npu_minp() || npu_pend_l_ >= 0) return false;
    if (!npu_ && !npu_init()) return false;
    if (!npu_->Healthy()) {
      npu_off_ = true;
      return false;
    }
    if (!npu_wready_[l] && !npu_enc_layer(l, gname, uname)) return false;
    const int nr = (int)std::min<uint64_t>(P, NpuGemm::kM);
    const unsigned mt = (nr + kNpuTileM - 1) / kNpuTileM;
    launch_k_npu_enc_a(mt * (2560 / kNpuTileK), 256, 0, g_str, d_xb, (uint8_t*)npu_->Dev(npu_a_), nr, 2560);
    const int bs[2] = {npu_bg_[l], npu_bu_[l]}, cs[2] = {npu_cg_, npu_cu_};
    if (!npu_->Submit(g_str, npu_a_, bs, cs, 2)) {
      npu_off_ = true;  // host func 没排上：什么都没写，安全回退
      return false;
    }
    npu_pend_l_ = l;
    npu_pend_P_ = P;
    return true;
  }

  // M2 收尾（也供 M1 提交后立即调用）：GPU 算剩余行（GEMM 行独立）-> 等
  // NPU -> 解码到 d_npu_se_ 两半 -> silu 到 d_hidb。之后 d_eyb/d_sgb 由
  // moe_b_shared_ey 尾部公共代码产出。d_npu_se_ 而不是 d_guvb：收尾发生在
  // 路由专家阶段之后，d_guvb 正装着路由 pairs 等 reduce。
  void npu_shexp_finish(int l, int P) {
    npu_pend_l_ = -1;
    const int nr = (int)std::min<uint64_t>(P, NpuGemm::kM);
    char buf[128], ub[128];
    snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert.gate_proj.weight", l);
    snprintf(ub, sizeof ub, "layers.%d.mlp.shared_expert.up_proj.weight", l);
    if (P > nr) {
      const WView g = wview(ckpt.at(buf)), u = wview(ckpt.at(ub));
      gemm(g, d_xb + (size_t)nr * 2560, d_npu_se_ + (size_t)nr * 640, P - nr);
      gemm(u, d_xb + (size_t)nr * 2560, d_npu_se_ + (size_t)P * 640 + (size_t)nr * 640,
           P - nr);
    }
    if (!npu_->Wait(g_str)) {  // host func 排不上：CPU 侧直接等，结果仍有效
      npu_->WaitHost();
      npu_off_ = true;
    }
    constexpr size_t groups = (size_t)NpuGemm::kM * NpuGemm::kN / 8;
    constexpr unsigned blocks = (unsigned)((groups + 255) / 256);
    launch_k_npu_dec_c(blocks, 256, 0, g_str, (const uint8_t*)npu_->Dev(npu_cg_), d_npu_se_,
                                           nr, 640, 640);
    launch_k_npu_dec_c(blocks, 256, 0, g_str, (const uint8_t*)npu_->Dev(npu_cu_),
                                           d_npu_se_ + (size_t)P * 640, nr, 640, 640);
    launch_k_silu_mul((P * 640 + 255) / 256, 1, 1, 256, 0, d_npu_se_, d_npu_se_ + (size_t)P * 640, d_hidb, P * 640, g_str);
  }

  // ---- M3：GDN z 门控（in_proj_z 6144x2560 = 6 片 N=1024）------------------
  // 提交/收尾都在 gdn_proj_in_b 内：NPU 的 ~4.4ms 被同函数的 qkv GEMM
  // （~12ms）盖住，无需跨函数 pend。z 消费点（gated norm）在 conv/scan 之后，
  // 收尾只是等 NPU + 解码，不进关键路径。
  bool npu_enc_z(int gi, const WView& w) {
    const uint16_t* wbf = gemm_wbf16(w);  // [6144][2560] bf16（d_wbf16）
    constexpr size_t groups = (size_t)2560 * 1024 / 8;
    for (int s = 0; s < 6; ++s)
      launch_k_npu_enc_w((unsigned)((groups + 255) / 256), 256, 0, g_str, wbf + (size_t)s * 1024 * 2560, (uint8_t*)npu_->Dev(npu_bz_[gi][s]), 1024);
    CK(hipStreamSynchronize(g_str));
    for (int s = 0; s < 6; ++s) npu_->FinalizeWeights(npu_bz_[gi][s]);
    npu_zready_[gi] = 1;
    return true;
  }

  // 返回 NPU 覆盖的行数 nr（0 = 未提交，调用方走全 GPU z GEMM）。
  int npu_z_submit(int l, int P, const float* xb) {
    static const bool want = [] {
      const char* s = getenv("QWENOX_NPU");
      return s && *s && strcmp(s, "0") != 0;
    }();
    if (!want || !npu_z_on() || npu_off_ || P < npu_minp()) return 0;
    if (!npu_ && !npu_init()) return 0;
    if (!npu_->Healthy()) {
      npu_off_ = true;
      return 0;
    }
    char buf[128];
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_z.weight", l);
    const WView w = wview(ckpt.at(buf));
    if (w.rows != 6144 || w.cols != 2560) {
      npu_off_ = true;  // 形状不符（不是本模型）：整体回退
      return 0;
    }
    const int gi = l - (l + 1) / 4;
    if (!npu_zready_[gi] && !npu_enc_z(gi, w)) return 0;
    const int nr = (int)std::min<uint64_t>(P, NpuGemm::kM);
    const unsigned mt = (nr + kNpuTileM - 1) / kNpuTileM;
    launch_k_npu_enc_a(mt * (2560 / kNpuTileK), 256, 0, g_str, xb, (uint8_t*)npu_->Dev(npu_a_), nr, 2560);
    if (!npu_->Submit(g_str, npu_a_, npu_bz_[gi].data(), npu_cz_, 6)) {
      npu_off_ = true;  // host func 没排上：什么都没写，安全回退
      return 0;
    }
    return nr;
  }

  // 等 NPU + 把 6 条 C 流解码进 zb 的列区间 [s*1024, s*1024+1024)。
  void npu_z_finish(float* zb, int nr) {
    if (!npu_->Wait(g_str)) {  // host func 排不上：CPU 侧直接等，结果仍有效
      npu_->WaitHost();
      npu_off_ = true;
    }
    constexpr size_t groups = (size_t)NpuGemm::kM * NpuGemm::kN / 8;
    constexpr unsigned blocks = (unsigned)((groups + 255) / 256);
    for (int s = 0; s < 6; ++s)
      launch_k_npu_dec_c(blocks, 256, 0, g_str, (const uint8_t*)npu_->Dev(npu_cz_[s]), zb + s * 1024, nr, 1024, 6144);
  }

  // zb 首个消费点前的兜底收尾：提交与消费之间隔着 conv+scan，NPU 有充足窗口。
  // 层/P 不匹配（不该发生）时禁用 NPU 并用 GPU 全量重算 z 保正确性。
  void npu_z_pend_finish(int l, int P, const float* xb, float* zb) {
    if (npu_pend_z_l_ < 0) return;
    const int pl = npu_pend_z_l_, pP = npu_pend_z_P_;
    npu_pend_z_l_ = -1;
    if (pl == l && pP == P) {
      npu_z_finish(zb, (int)std::min<uint64_t>(P, NpuGemm::kM));
      return;
    }
    fprintf(stderr,
            "[npu] z pend mismatch: submitted l=%d P=%d, consumed l=%d P=%d; "
            "disabling NPU\n",
            pl, pP, l, P);
    npu_->WaitHost();
    npu_off_ = true;
    char buf[128];
    snprintf(buf, sizeof buf, "layers.%d.linear_attn.in_proj_z.weight", l);
    gemm(wview(ckpt.at(buf)), xb, zb, P);
  }

  // ---- M4：QSA q/gate（q_proj [12288][2560]，q=片 0..5，gate=片 6..11）----
  bool npu_enc_qg(int qi, const WView& w) {
    const uint16_t* wbf = gemm_wbf16(w);  // [12288][2560] bf16（d_wbf16）
    constexpr size_t groups = (size_t)2560 * 1024 / 8;
    for (int s = 0; s < 12; ++s)
      launch_k_npu_enc_w((unsigned)((groups + 255) / 256), 256, 0, g_str, wbf + (size_t)s * 1024 * 2560, (uint8_t*)npu_->Dev(npu_bqg_[qi][s]),
          1024);
    CK(hipStreamSynchronize(g_str));
    for (int s = 0; s < 12; ++s) npu_->FinalizeWeights(npu_bqg_[qi][s]);
    npu_qgready_[qi] = 1;
    return true;
  }

  // q 半提交（qsa_idx_b 入口，xb 此刻就绪；到 qsplit 消费还有整个
  // indexer + k/v GEMM 的窗口）。只交片 0..5，单段 ~4.4ms。
  int npu_qg_submit(int l, int P, const float* xb) {
    static const bool want = [] {
      const char* s = getenv("QWENOX_NPU");
      return s && *s && strcmp(s, "0") != 0;
    }();
    if (!want || !npu_qg_on() || npu_off_ || P < npu_minp()) return 0;
    if (npu_pend_qg_l_ >= 0) return 0;  // 上一个还没收尾（不该发生）：不叠提交
    static const bool gate_bf16_ok = !env_zero("QWENOX_QSA_GATE_BF16");
    if (!gate_bf16_ok) return 0;  // qsplit 会提前读 gate 半，与分半提交冲突
    if (!npu_ && !npu_init()) return 0;
    if (!npu_->Healthy()) {
      npu_off_ = true;
      return 0;
    }
    char buf[128];
    snprintf(buf, sizeof buf, "layers.%d.self_attn.q_proj.weight", l);
    const WView w = wview(ckpt.at(buf));
    if (w.rows != 12288 || w.cols != 2560) {
      npu_off_ = true;  // 形状不符（不是本模型）：整体回退
      return 0;
    }
    const int qi = l / 4;
    if (!npu_qgready_[qi] && !npu_enc_qg(qi, w)) return 0;
    const int nr = (int)std::min<uint64_t>(P, NpuGemm::kM);
    const unsigned mt = (nr + kNpuTileM - 1) / kNpuTileM;
    launch_k_npu_enc_a(mt * (2560 / kNpuTileK), 256, 0, g_str, xb, (uint8_t*)npu_->Dev(npu_a_), nr, 2560);
    if (!npu_->Submit(g_str, npu_a_, npu_bqg_[qi].data(), npu_cqg_, 6)) {
      npu_off_ = true;  // host func 没排上：什么都没写，安全回退
      return 0;
    }
    npu_pend_qg_l_ = l;
    npu_pend_qg_P_ = P;
    npu_pend_qg_stage_ = 1;
    return nr;
  }

  // 本层有未收尾 qg 时返回 NPU 覆盖行数（qsa_main_b 据此跳过/补尾 GPU gemm）
  int npu_qg_pend_rows(int l) const {
    return npu_pend_qg_l_ == l
               ? (int)std::min<uint64_t>(npu_pend_qg_P_, NpuGemm::kM)
               : 0;
  }

  // q 半收尾（qsplit 前）：Wait + 解码片 0..5 到 d_qgb 列 [0,6144)。
  // 层不匹配（不该发生）：禁 NPU + GPU 全量重算 q_proj 保正确性。
  void npu_qg_finish_q(int l) {
    if (npu_pend_qg_l_ < 0) return;
    if (npu_pend_qg_l_ != l) {
      fprintf(stderr,
              "[npu] qg pend mismatch: submitted l=%d, consumed l=%d; "
              "disabling NPU\n",
              npu_pend_qg_l_, l);
      npu_->WaitHost();
      npu_off_ = true;
      char buf[128];
      snprintf(buf, sizeof buf, "layers.%d.self_attn.q_proj.weight",
               npu_pend_qg_l_);
      gemm(wview(ckpt.at(buf)), d_xb, d_qgb, npu_pend_qg_P_);
      npu_pend_qg_l_ = -1;
      npu_pend_qg_stage_ = 0;
      return;
    }
    if (npu_pend_qg_stage_ != 1) return;
    if (!npu_->Wait(g_str)) {  // host func 排不上：CPU 侧直接等，结果仍有效
      npu_->WaitHost();
      npu_off_ = true;
    }
    const int nr = (int)std::min<uint64_t>(npu_pend_qg_P_, NpuGemm::kM);
    constexpr size_t groups = (size_t)NpuGemm::kM * NpuGemm::kN / 8;
    constexpr unsigned blocks = (unsigned)((groups + 255) / 256);
    for (int s = 0; s < 6; ++s)
      launch_k_npu_dec_c(blocks, 256, 0, g_str, (const uint8_t*)npu_->Dev(npu_cqg_[s]), d_qgb + s * 1024, nr, 1024,
          12288);
    npu_pend_qg_stage_ = 2;
  }

  // gate 半提交（qsa:flash 前，~200ms 窗口）。失败则 GPU 全量重算覆盖行
  // （q 半已被 qsplit 消费，重写无害；gate 列必须补上）。
  void npu_qg_submit_g(int l, const float* xb) {
    if (npu_pend_qg_l_ != l || npu_pend_qg_stage_ != 2) return;
    const int nr = (int)std::min<uint64_t>(npu_pend_qg_P_, NpuGemm::kM);
    const unsigned mt = (nr + kNpuTileM - 1) / kNpuTileM;
    launch_k_npu_enc_a(mt * (2560 / kNpuTileK), 256, 0, g_str, xb, (uint8_t*)npu_->Dev(npu_a_), nr, 2560);
    if (!npu_->Submit(g_str, npu_a_, npu_bqg_[l / 4].data() + 6, npu_cqg_ + 6,
                      6)) {
      fprintf(stderr, "[npu] qg gate submit 失败，GPU 重算（禁用 NPU）\n");
      npu_off_ = true;
      char buf[128];
      snprintf(buf, sizeof buf, "layers.%d.self_attn.q_proj.weight", l);
      gemm(wview(ckpt.at(buf)), d_xb, d_qgb, nr);
      npu_pend_qg_l_ = -1;
      npu_pend_qg_stage_ = 0;
      return;
    }
    npu_pend_qg_stage_ = 3;
  }

  // gate 半收尾（sigmoid gate 前，qsa:flash 已跑完）：解码片 6..11。
  void npu_qg_finish_g(int l) {
    if (npu_pend_qg_l_ != l || npu_pend_qg_stage_ != 3) return;
    if (!npu_->Wait(g_str)) {
      npu_->WaitHost();
      npu_off_ = true;
    }
    const int nr = (int)std::min<uint64_t>(npu_pend_qg_P_, NpuGemm::kM);
    constexpr size_t groups = (size_t)NpuGemm::kM * NpuGemm::kN / 8;
    constexpr unsigned blocks = (unsigned)((groups + 255) / 256);
    for (int s = 6; s < 12; ++s)
      launch_k_npu_dec_c(blocks, 256, 0, g_str, (const uint8_t*)npu_->Dev(npu_cqg_[s]), d_qgb + s * 1024, nr, 1024,
          12288);
    npu_pend_qg_l_ = -1;
    npu_pend_qg_stage_ = 0;
  }

  // 调试路径（vgdump/qsa_loop）用：q 收尾 -> gate 提交 -> gate 收尾。
  void npu_qg_finish_all(int l, const float* xb) {
    npu_qg_finish_q(l);
    npu_qg_submit_g(l, xb);
    npu_qg_finish_g(l);
  }
#endif  // QWENOX_NPU

  // Shared expert output d_eyb [P][d] and gate logit d_sgb [P].
  // moe_b_shared_ey's small-P computation (no merged / NPU path) into private
  // buffers, for the verify side stream.
  float *d_se_guvb = nullptr, *d_se_hidb = nullptr, *d_se_eyb = nullptr, *d_se_sgb = nullptr;
  void se_chain_b(int l, int P, float* guv, float* hid, float* ey, float* sg) {
    char buf[128], ub[128];
    const int sm = g_cfg.shexp_mid;
    snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert.gate_proj.weight", l);
    snprintf(ub, sizeof ub, "layers.%d.mlp.shared_expert.up_proj.weight", l);
    se_gate_up(buf, ub, d_xb, guv, guv + (size_t)P * sm, P, false);
    launch_k_silu_mul((P * sm + 255) / 256, 1, 1, 256, 0, guv, guv + (size_t)P * sm, hid, P * sm, g_str);
    snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert.down_proj.weight", l);
    gemm(wview(ckpt.at(buf)), hid, ey, P);
    snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert_gate.weight", l);
    gemm(wview(ckpt.at(buf)), d_xb, sg, P);
  }
  void moe_b_shared_ey(int l, int P, bool allow_bf16 = false) {
    hess_acc_l(l, "mlp_in", d_xb, P, g_cfg.d);
    ey_bf16_ = false;
    char buf[128];
    bool se_bf16 = false;
    const int sm = g_cfg.shexp_mid;
    // shared expert (gate/up scratch in d_guvb head, silu out in d_hidb head)
    {
      char ub[128];
      snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert.gate_proj.weight", l);
      snprintf(ub, sizeof ub, "layers.%d.mlp.shared_expert.up_proj.weight", l);
#ifdef QWENOX_NPU
      bool npu_did = false;
      if (npu_pend_l_ >= 0) {
        if (npu_pend_l_ == l && npu_pend_P_ == P) {  // M2：moe_b_v2 入口已提交，收尾
          npu_shexp_finish(l, P);
          npu_did = true;
        } else {  // 挂着不匹配的提交——不该发生；丢弃在飞结果，永久回退
          fprintf(stderr, "%s NPU: pend L%d/P%d != L%d/P%d，丢弃并回退 GPU\n", log_ts(),
                  npu_pend_l_, npu_pend_P_, l, P);
          npu_->WaitHost();
          npu_pend_l_ = -1;
          npu_off_ = true;
        }
      } else if (npu_shexp_submit(l, P, buf, ub)) {
        npu_shexp_finish(l, P);  // 无重叠点的调用点：提交完立即收尾
        npu_did = true;
      }
      if (!npu_did) {
#endif
      const bool try_bf16 = allow_bf16 && lt_bf16_on(3) && P >= 1024 && !getenv("QWENOX_GEMM_RB");
      if (se_gate_up_merged(wview(ckpt.at(buf)), wview(ckpt.at(ub)), P, try_bf16)) {
        if (try_bf16) {
          launch_k_silu_mul_g_v2((P * sm + 255) / 256, 1, 1, 256, 0, (const uint16_t*)d_guvb, d_xbf16b, sm, P, g_str);
          se_bf16 = true;
        } else {
          launch_k_silu_mul_g_v1((P * sm + 255) / 256, 1, 1, 256, 0, d_guvb, d_hidb, sm, P, g_str);
        }
      } else {
        se_gate_up(buf, ub, d_xb, d_guvb, d_guvb + (size_t)P * sm, P, false);
        launch_k_silu_mul((P * sm + 255) / 256, 1, 1, 256, 0, d_guvb, d_guvb + (size_t)P * sm, d_hidb, P * sm, g_str);
      }
#ifdef QWENOX_NPU
      }
#endif
    }
    snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert.down_proj.weight", l);
    if (!se_bf16) hess_acc_l(l, "se_down", d_hidb, P, sm);
    if (se_bf16) {
      gemm(wview(ckpt.at(buf)), d_hidb, d_eyb, P, 0, d_xbf16b, reinterpret_cast<uint16_t*>(d_eyb));
      ey_bf16_ = true;
    } else {
      gemm(wview(ckpt.at(buf)), d_hidb, d_eyb, P);
    }
    snprintf(buf, sizeof buf, "layers.%d.mlp.shared_expert_gate.weight", l);
    gemm(wview(ckpt.at(buf)), d_xb, d_sgb, P);
  }

  // PLE device phase for one prefill token (embeddings already in d_eb).
  void ple_gpu_t(int t, int base = 0) {
    const int gd = g_cfg.d, rb = g_cfg.rb(), br = g_cfg.branches;
    const float* e = d_eb + (size_t)t * gd;
    gemv(wview(ckpt.at("layers.1.ple.key_proj.weight")), e, d_keys);
    gemv(wview(ckpt.at("layers.1.ple.value_proj.weight")), e, d_v);
    launch_k_rmsnorm_zc_grouped_v1(br, 1, 1, 1024, 0, d_keys, d_ple_nk, d_kn, gd, g_cfg.norm_eps, br, nullptr, g_str);
    launch_k_rmsnorm_zc_grouped_v1(br, 1, 1, 1024, 0, d_Rb + (size_t)t * rb, d_ple_nk + rb, d_qn, gd, g_cfg.norm_eps, br, nullptr, g_str);
    launch_k_ple_gate(br, 1, 1, 1024, 0, d_kn, d_qn, d_v, d_U, gd, br, g_str);
    launch_k_rmsnorm_zc_ring(br, 1, 1, 1024, 0, d_U, d_ple_nk + 2 * rb, d_ring, d_ringarr + base + t, gd, g_cfg.norm_eps, g_str);
    launch_k_ple_conv((rb + 255) / 256, 1, 1, 256, 0, d_ring, d_ringarr + base + t, d_ple_convw, d_convout, rb, g_str);
    launch_k_add2((rb + 255) / 256, 1, 1, 256, 0, d_Rb + (size_t)t * rb, d_U, d_convout, rb, g_str);
  }

  // Batched PLE over all P positions (embeddings already in d_eb). Bitwise
  // matches the ple_gpu_t loop: same per-block reductions, ring semantics of
  // k_ple_conv (tap back-9 aliases the current slot) folded into k_ple_conv_b.
  void ple_gpu_b(int P, int base = 0) {
    const int gd = g_cfg.d, rb = g_cfg.rb(), br = g_cfg.branches;
    gemm(wview(ckpt.at("layers.1.ple.key_proj.weight")), d_eb, d_keysb, P);
    gemm(wview(ckpt.at("layers.1.ple.value_proj.weight")), d_eb, d_plevb, P);
    launch_k_rmsnorm_zc_grouped_v1(br * P, 1, 1, 1024, 0, d_keysb, d_ple_nk, d_keysb, gd, g_cfg.norm_eps, br, nullptr, g_str);
    launch_k_rmsnorm_zc_grouped_v1(br * P, 1, 1, 1024, 0, d_Rb, d_ple_nk + rb, d_qnb, gd, g_cfg.norm_eps, br, nullptr, g_str);
    launch_k_ple_gate_b(dim3(br, P), 1024, 0, g_str, d_keysb, d_qnb, d_plevb, d_Ub, gd, br);
    launch_k_rmsnorm_zc_grouped_v1(br * P, 1, 1, 1024, 0, d_Ub, d_ple_nk + 2 * rb, d_Unb, gd, g_cfg.norm_eps, br, nullptr, g_str);
    int64_t tot = (int64_t)P * rb;
    launch_k_ple_conv_b((unsigned)((tot + 255) / 256), 256, 0, g_str, d_Unb, d_ple_convw, d_convoutb, P, rb, base, d_ring, vbptr());
    launch_k_add2((unsigned)((tot + 255) / 256), 1, 1, 256, 0, d_Rb, d_Ub, d_convoutb, (int)tot, g_str);
    launch_k_ple_ring_wr(9, 256, 0, g_str, d_Unb, d_ring, P, rb, base, vbptr());
    if (cut_r_) {  // in-pass cuts: PLE ring after first r rows
      for (const auto& cs : chunk_cuts_)
        launch_k_ple_ring_wr(9, 256, 0, g_str, d_Unb, cs.d_cring, cs.r, rb, base, vbptr());
    }
  }

  void ple_gpu_b_vseg(int P, int base, int r0, float* ring) {
    const int gd = g_cfg.d, rb = g_cfg.rb(), br = g_cfg.branches;
    float* const eb = d_eb + (size_t)r0 * gd;
    float* const Rb = d_Rb + (size_t)r0 * rb;
    float* const keysb = d_keysb + (size_t)r0 * rb;
    float* const plevb = d_plevb + (size_t)r0 * gd;
    float* const qnb = d_qnb + (size_t)r0 * rb;
    float* const Ub = d_Ub + (size_t)r0 * rb;
    float* const Unb = d_Unb + (size_t)r0 * rb;
    float* const convoutb = d_convoutb + (size_t)r0 * rb;
    gemm(wview(ckpt.at("layers.1.ple.key_proj.weight")), eb, keysb, P);
    gemm(wview(ckpt.at("layers.1.ple.value_proj.weight")), eb, plevb, P);
    launch_k_rmsnorm_zc_grouped_v1(br * P, 1, 1, 1024, 0, keysb, d_ple_nk, keysb, gd, g_cfg.norm_eps, br, nullptr, g_str);
    launch_k_rmsnorm_zc_grouped_v1(br * P, 1, 1, 1024, 0, Rb, d_ple_nk + rb, qnb, gd, g_cfg.norm_eps, br, nullptr, g_str);
    launch_k_ple_gate_b(dim3(br, P), 1024, 0, g_str, keysb, qnb, plevb, Ub, gd, br);
    launch_k_rmsnorm_zc_grouped_v1(br * P, 1, 1, 1024, 0, Ub, d_ple_nk + 2 * rb, Unb, gd, g_cfg.norm_eps, br, nullptr, g_str);
    int64_t tot = (int64_t)P * rb;
    launch_k_ple_conv_b((unsigned)((tot + 255) / 256), 256, 0, g_str, Unb, d_ple_convw, convoutb, P, rb, base, ring, nullptr);
    launch_k_add2((unsigned)((tot + 255) / 256), 1, 1, 256, 0, Rb, Ub, convoutb, (int)tot, g_str);
    launch_k_ple_ring_wr(9, 256, 0, g_str, Unb, ring, P, rb, base, nullptr);
  }

  // P3-B: the layer's HC read + attention norm as a standalone step. A
  // verify-graph segment boundary runs this eagerly ahead of qsa_idx_b,
  // because the indexer reads d_xb, which this norm writes (it also carries
  // layer l-1's deferred MLP write-back under gr_scatter_norm).
  void enq_layer_norm_b(int l, int P, bool fuse_prev_mlp) {
    char attn_prefix[128], mlp_prefix[128];
    snprintf(attn_prefix, sizeof attn_prefix,
             "layers.%d.attn_hyper_connection", l);
    KP("hc");
    static const bool hc_noxb = !env_zero("QWENOX_HC_NOXB");
    static const bool hc_noxb_all = !env_zero("QWENOX_HC_NOXB_ALL");
    const bool df2_mix = df2_need_mixed(l);
#ifndef QWENOX_NPU
    hc_skip_xb_f32_ = hc_noxb && !df2_mix && (!is_qsa(l) || (hc_noxb_all && !index_f32)) && P >= 1024 && !dbg;
#endif
    if (fuse_prev_mlp) {
      snprintf(mlp_prefix, sizeof mlp_prefix,
               "layers.%d.mlp_hyper_connection", l - 1);
      gr_write_read_b(mlp_prefix, attn_prefix, P);
    } else {
      gr_read_b(attn_prefix, P);
    }
    hc_skip_xb_f32_ = false;
    if (df2_mix) df2_capture_mixed_layer(l, P);
  }

  void enq_layer_b(int l, int P, bool fuse_prev_mlp = false,
                   bool flush_mlp = true, int base = 0,
                   const int* dvb = nullptr, bool skip_qsa_idx = false,
                   bool trace_parts = false) {
    vz_base_ = base;  // QWENOX_VIZ: this batch's row positions
    vz_dvb_ = dvb;
    vz_rowtab_ = nullptr;
    vz_rows_ = true;
    char attn_prefix[128], mlp_prefix[128];
    snprintf(attn_prefix, sizeof attn_prefix,
             "layers.%d.attn_hyper_connection", l);
    // skip_qsa_idx (P3-B): norm + indexer ran eagerly between graph segments
    // (enq_layer_norm_b + qsa_idx_b); start at the attention projections.
    // Callers pass it only for QSA layers.
    if (!skip_qsa_idx) enq_layer_norm_b(l, P, fuse_prev_mlp);
    if (trace_parts) prog_record(prog_ev[l].part[0]);
    KP(is_qsa(l) ? "qsa" : "gdn");
    if (is_qsa(l)) {
      if (skip_qsa_idx)  // P3-B: indexer ran eagerly between graph segments
        qsa_main_b(l, l / 4, P, base, dvb);
      else
        qsa_b(l, l / 4, P, base, dvb);
    } else
      gdn_b(l, l - (l + 1) / 4, P);
    if (trace_parts) prog_record(prog_ev[l].part[1]);
    if (dbg) {
      h_rms("gpu", l, "attn-x", d_xb + (size_t)(P - 1) * 2560, 2560);
      h_rms("gpu", l, "attn-y", d_yb + (size_t)(P - 1) * 2560, 2560);
    }
    snprintf(mlp_prefix, sizeof mlp_prefix,
             "layers.%d.mlp_hyper_connection", l);
    KP("hc2");
    static const bool hc_noxb2 = !env_zero("QWENOX_HC_NOXB") && !env_zero("QWENOX_HC_NOXB_ALL");
    const Tensor* gu_t = ckpt.find("layers.0.mlp.experts.gate_up_proj.weight");
    const bool hc2_skip_xb = hc_noxb2 && !dbg && P >= 1024 && P <= maxbatch_cap &&
                             !(spec_row_invariant && (spec_snap || ngram_verify_active)) &&
                             ((gu_t && (gu_t->dtype == 23 || is_ht_dtype(gu_t->dtype)) && !gg_on() && moe_q4w && !moe_naive &&
                               P > moe_naive_max && (g_cfg.topk == 10 || g_cfg.topk == 8) && moe_deterministic &&
                               !moe_host_route && !moe_ordered && !moe_untiled &&
                               g_cfg.moe_mid % 64 == 0) ||
                              (gg_on() && gr_bf16 && prefill_fused && g_cfg.d % 8 == 0));
#ifndef QWENOX_NPU
    hc_skip_xb_f32_ = hc2_skip_xb;
    xb_bf16_only_ = hc2_skip_xb;
#endif
    if (gr_scatter_norm)
      gr_write_read_b(attn_prefix, mlp_prefix, P);
    else {
      gr_write_b(attn_prefix, P);
      gr_read_b(mlp_prefix, P);
    }
    hc_skip_xb_f32_ = false;
    if (trace_parts) prog_record(prog_ev[l].part[2]);
    KP("moe");
    // B2-1 (QWENOX_HC_FUSE_WRITE, 默认关 — KPROF 实测回退，见 HANDOFF-PREFILL-ALL
    // §4 B2-1 状态段): fold the mlp site's HC write-back into the moe reduce
    // (saves the d_yb f32 write + re-read; R bit-identical). Requires the
    // gr_bf16 write path; the deferred (flush_mlp=false) consumer additionally
    // needs the inj-fused scatter's Write=false mode. moe_b fuses only on the
    // LUT sg_fuse paths and reports back; otherwise the precomputed d_w4b is
    // recomputed bit-identically by the normal write path.
    static const bool hcw_env =
        getenv("QWENOX_HC_FUSE_WRITE") != nullptr && !env_zero("QWENOX_HC_FUSE_WRITE");
    // cvec：融合写回会绕过投影 hook，必须走普通 gr_write_b（见 33_cvec.inc）。
    const bool can_hcw = hcw_env && !cvec_.on() && !dbg && gr_bf16 &&
                         (flush_mlp || (gr_scatter_norm && inj_fuse_on()));
    bool hcw = false;
    if (can_hcw) {
      gr_write_prep_b(mlp_prefix, P);
      hcw = moe_b(l, P, true);
    } else {
      moe_b(l, P);
    }
    if (dbg) {
      h_rms("gpu", l, "mlp-x", d_xb + (size_t)(P - 1) * 2560, 2560);
      h_rms("gpu", l, "mlp-y", d_yb + (size_t)(P - 1) * 2560, 2560);
    }
    KP("hc3");
    if (flush_mlp) {
      if (!hcw) gr_write_b(mlp_prefix, P);
      else df2_hc_capture(mlp_prefix, P);  // moe_b already applied the write
    } else if (hcw) {
      hcw_site_ = mlp_prefix;
    }
    if (!dbg && !bench_quiet && isatty(2)) {  // per-layer \r is terminal-only; logs use prefill-live
      fprintf(stderr, "\rprefill L%02d/%d", l + 1, g_cfg.layers);
      fflush(stderr);
    }
  }

  // D2-S1c: one layer of a multi-segment verify batch. Row-parallel ops (HC
  // read/write, MoE) run once over the R = sum(Ps) concatenated rows; the
  // state operators (QSA indexer+attention, GDN recurrence) run per segment
  // with (slot, r0) so each touches only its own slot's state and rows.
  // Bit-identical to each segment's serial enq_layer_b(l, P_s, ...) on its
  // rows: gemm/norm are row-invariant (ktest ri_ anchors), moe_b is forced to
  // the row-invariant naive path (vseg=true, same path the serial P<=8 verify
  // takes), hcw fusion stays off (try_hcw=false).
  void enq_layer_vseg(int l, const int* Ps, const int* bases, const int* sl,
                      const int* voffs, int nseg, int R, bool fuse_prev_mlp,
                      bool flush_mlp) {
    if (l == 0 && viz::on()) {  // QWENOX_VIZ: rows of several sequences
      vz_rowtab_ = viz::rows_table(Ps, bases, sl, voffs, nseg, R);
      vz_rows_ = vz_rowtab_ != nullptr;
    }
    char attn_prefix[128], mlp_prefix[128];
    snprintf(attn_prefix, sizeof attn_prefix,
             "layers.%d.attn_hyper_connection", l);
    enq_layer_norm_b(l, R, fuse_prev_mlp);
    KP(is_qsa(l) ? "qsa" : "gdn");
    // Projections once over all R rows (one weight stream instead of one
    // per segment); only the state ops run per segment on their slot state.
    // QWENOX_VSEG_PROJ_SPLIT=0: old per-segment projections (A/B control).
    static const bool hoist = !env_zero("QWENOX_VSEG_PROJ_SPLIT");
    if (is_qsa(l)) {
      if (hoist && !qsa_loop) {
        qsa_proj_in_b(l, l / 4, R);
        const bool batt = qsa_attn_vseg_ok(l / 4, sl, nseg);
        if (!(batt && qsa_prep_idx_vseg(l, l / 4, Ps, bases, sl, voffs, nseg, R))) {
          for (int s = 0; s < nseg; s++)
            qsa_b(l, l / 4, Ps[s], bases[s], nullptr, sl[s], voffs[s],
                  /*state_only=*/true, /*defer_attn=*/batt);
        }
        if (batt) qsa_attn_vseg(l / 4, Ps, bases, sl, voffs, nseg, R);
        qsa_proj_out_b(l, R);
      } else {
        for (int s = 0; s < nseg; s++)
          qsa_b(l, l / 4, Ps[s], bases[s], nullptr, sl[s], voffs[s]);
      }
    } else {
      const int gi = l - (l + 1) / 4;
      if (hoist) {
        static const bool vseg_batch_on = !env_zero("QWENOX_VSEG_GDN_BATCH");
        static const bool convl2_on = !env_zero("QWENOX_GDN_CONVL2");
        bool vseg_ok = vseg_batch_on && convl2_on && !ngram_legacy_gdn && nseg >= 2 &&
                       R <= 64 && gdn_vpre_ok(l, R, /*vseg=*/true);
        for (int s = 0; vseg_ok && s < nseg; s++) {
          const int t = sl[s];
          if (!slot_spec_snap(t) || slot_ngram_verify_active(t) || slot_cut_r_(t) || Ps[s] > 65)
            vseg_ok = false;
        }
        gdn_proj_in_b(l, R, d_xb, d_qkvb, d_g48b, d_beta48b, d_zb, vseg_ok);
        if (!gdn_state_vseg(l, gi, Ps, sl, voffs, nseg, R, vseg_ok))
          for (int s = 0; s < nseg; s++)
            gdn_b(l, gi, Ps[s], sl[s], voffs[s], /*state_only=*/true);
        gdn_proj_out_b(l, R, d_convb, d_yb, d_xbf16b);
      } else {
        for (int s = 0; s < nseg; s++) gdn_b(l, gi, Ps[s], sl[s], voffs[s]);
      }
    }
    snprintf(mlp_prefix, sizeof mlp_prefix,
             "layers.%d.mlp_hyper_connection", l);
    KP("hc2");
    if (gr_scatter_norm)
      gr_write_read_b(attn_prefix, mlp_prefix, R);
    else {
      gr_write_b(attn_prefix, R);
      gr_read_b(mlp_prefix, R);
    }
    KP("moe");
    moe_b(l, R, false, true);  // vseg: row-invariant naive path, no hcw
    KP("hc3");
    if (flush_mlp) gr_write_b(mlp_prefix, R);
  }

  // Batched prefill: returns first generated token (argmax at last position).
  // Batched prefill: returns first generated token (argmax at last position).
  // base = absolute position of tokens[0] (KV-continuation); state handoff:
  // d_R = last row, pos = base+P, d_pos/d_ringpos absolute, chist/ring/KV/GDN
  // state fully advanced.
  // Chunked prefill: prompts longer than maxbatch are processed in
  // maxbatch-token continuations (the same path KV reuse uses), so batch
  // workspace stays chunk-sized regardless of maxctx.
  // Prefill progress: record a completion probe after layer l's enqueue, and
  // report the highest COMPLETED layer as an estimated token count — stderr
  // log keeps the 1s cadence while perfsnap (tray tooltip / overlay) writes
  // at 200ms, so sub-second prefills still leave a snapshot. hipEventQuery
  // is non-blocking (hipErrorNotReady is the expected answer for in-flight
  // layers), so this never serializes the pipeline the way the
  // QWENOX_PHASE sync profiling does.
  static void prog_record(hipEvent_t& ev) {
    if (!ev) CK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    CK(hipEventRecord(ev, g_str));
  }
  bool prog_ready(hipEvent_t ev, int layer, int base, int P, const char* stage,
                  const std::atomic<bool>* cancel) {
    const hipError_t e = hipEventQuery(ev);
    if (e == hipSuccess) return true;
    if (e != hipErrorNotReady)
      prefill_report({prog_req, bound_, base, P, g_cfg.layers, prog_done, stage,
                      cancel && cancel->load(std::memory_order_relaxed)},
                     prefill_watch::Ms(0), true, (int)e, layer);
    return false;
  }
  void prog_print(int base, int P, const std::atomic<bool>* cancel,
                  prefill_watch::Watch::Scope* watch = nullptr) {
    auto now = std::chrono::steady_clock::now();
    const double siv = std::chrono::duration<double>(now - prog_snap_last).count();
    const double iv = std::chrono::duration<double>(now - prog_last).count();
    if (siv < 0.05 && iv < 1.0) return;
    for (int k = prog_recorded - 1; k > prog_done; --k)
      if (prog_ready(prog_ev[k].end, k, base, P, "layer", cancel)) {
        prog_done = k;
        break;
      }
    const int done = prog_done;
    if (watch) {
      const int next = done + 1;
      const char* stage = "layer";
      int i = 0;
      if (next < prog_recorded && prog_ev[next].part[0]) {
        const char* parts[] = {"hc-in", "attention", "hc-mlp", "moe+write"};
        while (i < 3 && prog_ready(prog_ev[next].part[i], next, base, P, parts[i], cancel)) ++i;
        stage = parts[i];
      }
      watch->progress(done, stage, i);
    }
    // done+1 of g_cfg.layers layers finished (L0 counts as one layer).
    double frac = double(done + 1) / g_cfg.layers;
    int64_t est = prog_base + (int64_t)(P * frac);
    double el = std::chrono::duration<double>(now - prog_t0).count();
    if (siv >= 0.05) {
      const int64_t delta = est > prog_snap_last_est ? (est - prog_snap_last_est) : 0;
      perfsnap::write_prefill(bound_, (uint64_t)prog_req, (double)delta / siv,
                              (uint64_t)est, (uint64_t)prog_total);
      kvstat::update_slot_progress(bound_, (int)est, "prefill");
      prog_snap_last = now;
      prog_snap_last_est = est;
    }
    if (iv >= 1.0) {
      fprintf(stderr,
              "%s req %lld | prompt processing | n_tokens = %lld/%d (%.0f%%) "
              "| t = %.1f s | %.0f tok/s (avg %.0f)\n",
              log_ts(), (long long)prog_req, (long long)est, prog_total,
              100.0 * est / prog_total, el, (est - prog_last_est) / iv,
              el > 0 ? est / el : 0.0);
      crashdiag::note("req %lld prefill %lld/%d", (long long)prog_req, (long long)est, prog_total);
      prog_last = now;
      prog_last_est = est;
    }
  }
  void prog_probe(int l, int base, int P, const std::atomic<bool>* cancel) {
    prog_record(prog_ev[l].end);
    prog_recorded = l + 1;
    prog_print(base, P, cancel);
  }
  // The layer enqueue is fully asynchronous: every probe above fires within
  // the first fraction of a second of host time, then the host blocks on the
  // final readback. Real progress is therefore reported while WAITING for
  // the graph to drain. No slot handoff or PLE disk wait in this scope.
  void prog_wait(int base, int P, const std::atomic<bool>* cancel, int* id) {
    using namespace prefill_watch;
    static Watch monitor([](const State& s, Ms idle, bool fatal) {
      prefill_report(s, idle, fatal);
    }, std::chrono::seconds(timeout_seconds(getenv("QWENOX_PREFILL_STALL_SEC"))));
    Watch::Scope watch(monitor, {prog_req, bound_, base, P, g_cfg.layers, prog_done}, cancel);
    const int last = g_cfg.layers - 1;
    while (!prog_ready(prog_ev[last].end, last, base, P, "layer", cancel)) {
      prog_print(base, P, cancel, &watch);
      std::this_thread::sleep_for(std::chrono::microseconds(1000));
    }
    watch.progress(last, "readback");
    // Cancellation cannot release pages or pinned buffers before the tail drains.
    CK(hipMemcpy(id, d_argmax, sizeof(*id), hipMemcpyDeviceToHost));
  }

  // ---- PLE gather flights ---------------------------------------------------
  // cat() window for a flight: token at window position t-back, falling back
  // to the two history tokens carried with the flight (pad_id at sequence
  // start). Matches the chist[ple_base0 + t - back] reads of the old inline
  // gather exactly.
  static int64_t ple_cat(const PleFlight& fl, int t, int back) {
    int j = t - back;
    if (fl.nseg > 0) {
      // Multi-segment flight: the window of token t is its own segment, so a
      // look-back past the segment start reads that segment's history pair —
      // the same bytes a per-segment flight would gather.
      int s = 0;
      while (s + 1 < fl.nseg && t >= fl.seg_start[s + 1]) s++;
      const int r = j - fl.seg_start[s];
      return r >= 0 ? fl.toks[j] : (r == -1 ? fl.seg_pre0[s] : fl.seg_pre1[s]);
    }
    return j >= 0 ? fl.toks[j] : (j == -1 ? fl.pre0 : fl.pre1);
  }
  // per-token NOSORT fallback, window variant of ple_rows_fp8.
  void ple_rows_fp8_win(const PleFlight& fl, int t, uint8_t* dst) {
    const uint8_t* addrs[16];
    for (int h = 0; h < 16; h++) {
      int64_t mix = ple_cat(fl, t, 0) * ple_mult[0] ^ (ple_cat(fl, t, 1) * ple_mult[1]);
      if (h >= 8) mix ^= ple_cat(fl, t, 2) * ple_mult[2];
      uint64_t row = (uint64_t)(ple_voff[h] + (int64_t)(mix % ple_vsz[h]));
      const uint8_t* p = ple_table->data + row * g_ple_rb;
      addrs[h] = p;
      madvise((void*)(uintptr_t)((uintptr_t)p & ~4095ull), 4096, MADV_WILLNEED);
    }
#ifdef _WIN32
    if (g_ple_win.ok()) {
      uint64_t a64[16];
      for (int h = 0; h < 16; h++) a64[h] = (uint64_t)(uintptr_t)addrs[h];
      g_ple_win.run(a64, dst, (uint64_t)(uintptr_t)ple_table->data, 16);
      return;
    }
#endif
    for (int h = 0; h < 16; h++) memcpy(dst + h * g_ple_rb, addrs[h], g_ple_rb);
  }
  // pre0/pre1 = the two tokens preceding the window (pad_id at stream start).
  // D2-S1c: takes the history explicitly so a non-bound slot's chist works.
  void ple_pre01(const std::vector<int64_t>& ch, int64_t& pre0, int64_t& pre1) const {
    pre0 = ch.empty() ? pad_id : ch.back();
    pre1 = ch.size() < 2 ? pad_id : ch[ch.size() - 2];
  }
  // Spawn the disk gather for toks (global position base) into staging fp8.
  // Same three pipelines as the old inline gather (IOCP/io_uring, madvise
  // two-phase, NOSORT per-token); the flight owns all worker-visible state so
  // it can be joined from a later prefill_chunk call.
  void ple_spawn(PleFlight& fl, std::vector<int>&& toks, int base, int64_t pre0, int64_t pre1,
                 uint8_t* fp8, int buf, const PleSegs* segs = nullptr) {
    fl.toks = std::move(toks);
    fl.slot = bound_;
    fl.base = base;
    fl.P = (int)fl.toks.size();
    fl.pre0 = pre0;
    fl.pre1 = pre1;
    fl.nseg = segs ? segs->n : 0;
    if (segs) {
      for (int s = 0; s <= segs->n; s++) fl.seg_start[s] = segs->start[s];
      for (int s = 0; s < segs->n; s++) {
        fl.seg_pre0[s] = segs->pre0[s];
        fl.seg_pre1[s] = segs->pre1[s];
      }
    }
    fl.fp8 = fp8;
    fl.buf = buf;
    fl.start = std::chrono::steady_clock::now();
    if (ple_stg_ev_ok[buf]) {
      // Staging was last consumed by an earlier chunk's dequant; in steady
      // state that kernel finished two chunks ago, so this never blocks.
      CK(hipEventSynchronize(ple_stg_ev[buf]));
    }
    const int P = fl.P;
    PleFlight* f = &fl;
    // Address shards: one thread per token up to 16 (a 5-row verify used to
    // spawn 16 threads, 11 with no tokens; each token's rows are computed
    // independently, so the staging bytes do not depend on nt).
    const int nt = std::max(1, std::min(16, P));
    fl.workers.store(nt);
    fl.pool.clear();
    fl.pool.reserve(nt);
    if (!getenv("QWENOX_PLE_NOSORT")) {
      fl.barrier.store(0, std::memory_order_relaxed);
      if (ple_uring_ready()) {
        // Small batch (decode / spec verify / batched verify): compute row
        // addresses on this thread, submit every read asynchronously to IOCP or
        // io_uring now, and reap completions in ple_join -- zero helper threads.
        // Same rows and staging bytes as the threaded pump below.
        // QWENOX_PLE_INLINE=0: off.
        static const bool ple_inline = !env_zero("QWENOX_PLE_INLINE");
        const int r = (&fl == &ple_fls[1] && ple_pump_count() > 1) ? 1 : 0;
#ifdef _WIN32
        const size_t inline_cap = PleWin::DEPTH;
#else
        const size_t inline_cap = PLE_PUMP_I(r).entries;
#endif
        if (ple_inline && (size_t)P * 16 <= inline_cap) {
          fl.addrs.resize((size_t)P * 16);
          for (int t = 0; t < P; t++)
            for (int h = 0; h < 16; h++) {
              int64_t mix = ple_cat(*f, t, 0) * ple_mult[0] ^ (ple_cat(*f, t, 1) * ple_mult[1]);
              if (h >= 8) mix ^= ple_cat(*f, t, 2) * ple_mult[2];
              uint64_t row = (uint64_t)(ple_voff[h] + (int64_t)(mix % ple_vsz[h]));
              fl.addrs[(size_t)t * 16 + h] =
                  (uint64_t)(uintptr_t)(ple_table->data + row * g_ple_rb);
            }
          PLE_PUMP_I(r).issue(fl.addrs.data(), fl.fp8, (uint64_t)(uintptr_t)ple_table->data,
                              (size_t)P * 16);
          fl.inline_io = true;
          fl.inline_ring = r;
          fl.workers.store(0);
          fl.valid = true;
          return;
        }
        // IOCP/io_uring batch-pread gather: phase A is the same 16-thread row
        // address computation; the pump threads then push all 16*P rows in
        // token order through the deep rings straight into pinned staging
        // (same multi-ring split as the inline gather; tiny P keeps one ring).
        fl.addrs.resize((size_t)P * 16);
        const int npump = P >= 64 ? std::min(nt, ple_pump_count()) : 1;
        fl.workers.store(npump);  // only the pump threads account for fl.done
        for (int w = 0; w < nt; w++)
          fl.pool.emplace_back([this, f, w, npump, nt] {
            const int t0 = (int)((size_t)w * f->P / nt),
                      t1 = (int)((size_t)(w + 1) * f->P / nt);
            for (int t = t0; t < t1; t++)
              for (int h = 0; h < 16; h++) {
                int64_t mix = ple_cat(*f, t, 0) * ple_mult[0] ^
                              (ple_cat(*f, t, 1) * ple_mult[1]);
                if (h >= 8) mix ^= ple_cat(*f, t, 2) * ple_mult[2];
                uint64_t row =
                    (uint64_t)(ple_voff[h] + (int64_t)(mix % ple_vsz[h]));
                f->addrs[(size_t)t * 16 + h] =
                    (uint64_t)(uintptr_t)(ple_table->data + row * g_ple_rb);
              }
            f->barrier.fetch_add(1, std::memory_order_acq_rel);
            if (w >= npump) return;
            while (f->barrier.load(std::memory_order_acquire) < nt)
              std::this_thread::yield();
            const size_t nrow = (size_t)f->P * 16;
            const size_t r0 = nrow * w / npump, r1 = nrow * (w + 1) / npump;
            PLE_PUMP_I(w).run(f->addrs.data() + r0, f->fp8 + r0 * g_ple_rb,
                              (uint64_t)(uintptr_t)ple_table->data, r1 - r0);
            if (f->workers.fetch_sub(1) == 1)
              f->done = std::chrono::steady_clock::now();
          });
      } else {
        static const bool ple_inline = !env_zero("QWENOX_PLE_INLINE");
        // Cover all concurrent verify batches (up to kVSnapRows=48) inline on
        // the calling thread instead of spawning/joining up to 16 threads with
        // yield()-spin barriers every verify round.
        if (ple_inline && P <= kVSnapRows) {
          fl.addrs.resize((size_t)P * 16);
          fl.keys.resize((size_t)P * 16);
          for (int t = 0; t < P; t++)
            for (int h = 0; h < 16; h++) {
              int64_t mix = ple_cat(*f, t, 0) * ple_mult[0] ^
                            (ple_cat(*f, t, 1) * ple_mult[1]);
              if (h >= 8) mix ^= ple_cat(*f, t, 2) * ple_mult[2];
              uint64_t row =
                  (uint64_t)(ple_voff[h] + (int64_t)(mix % ple_vsz[h]));
              fl.addrs[(size_t)t * 16 + h] =
                  (uint64_t)(uintptr_t)(ple_table->data + row * g_ple_rb);
            }
          std::memcpy(fl.keys.data(), fl.addrs.data(), (size_t)P * 16 * 8);
          std::sort(fl.keys.begin(), fl.keys.end());
          uint64_t prev = ~0ull;
          for (size_t i = 0; i < (size_t)P * 16; i++) {
            uint64_t pg = fl.keys[i] & ~4095ull;
            if (pg != prev) {
              madvise((void*)(uintptr_t)pg, 4096, MADV_WILLNEED);
              prev = pg;
            }
          }
          fl.inline_madv = true;
          fl.workers.store(0);
          fl.valid = true;
          return;
        }
        // Two-phase gather: phase A computes all 16*P row addresses, sorts
        // each shard by page and issues madvise in ascending order; phase B
        // copies rows in token order with pages already in flight. Output
        // staging bytes are identical to the per-token pipeline.
        fl.addrs.resize((size_t)P * 16);
        fl.keys.resize((size_t)P * 16);
        for (int w = 0; w < nt; w++)
          fl.pool.emplace_back([this, f, w, nt] {
            const int t0 = (int)((size_t)w * f->P / nt),
                      t1 = (int)((size_t)(w + 1) * f->P / nt);
            for (int t = t0; t < t1; t++)
              for (int h = 0; h < 16; h++) {
                int64_t mix = ple_cat(*f, t, 0) * ple_mult[0] ^
                              (ple_cat(*f, t, 1) * ple_mult[1]);
                if (h >= 8) mix ^= ple_cat(*f, t, 2) * ple_mult[2];
                uint64_t row =
                    (uint64_t)(ple_voff[h] + (int64_t)(mix % ple_vsz[h]));
                f->addrs[(size_t)t * 16 + h] =
                    (uint64_t)(uintptr_t)(ple_table->data + row * g_ple_rb);
              }
            uint64_t* kb = f->keys.data() + (size_t)t0 * 16;
            std::memcpy(kb, f->addrs.data() + (size_t)t0 * 16,
                        (size_t)(t1 - t0) * 16 * 8);
            std::sort(kb, kb + (size_t)(t1 - t0) * 16);
            uint64_t prev = ~0ull;
            for (int64_t i = 0; i < (int64_t)(t1 - t0) * 16; i++) {
              uint64_t pg = kb[i] & ~4095ull;
              if (pg != prev) {
                madvise((void*)(uintptr_t)pg, 4096, MADV_WILLNEED);
                prev = pg;
              }
            }
            f->barrier.fetch_add(1, std::memory_order_acq_rel);
            while (f->barrier.load(std::memory_order_acquire) < nt)
              std::this_thread::yield();
            for (int t = t0; t < t1; t++) {
              uint8_t* dst = f->fp8 + (size_t)t * 16 * g_ple_rb;
              const uint64_t* ap = f->addrs.data() + (size_t)t * 16;
              for (int h = 0; h < 16; h++)
                std::memcpy(dst + h * g_ple_rb, (const void*)(uintptr_t)ap[h],
                            g_ple_rb);
            }
            if (f->workers.fetch_sub(1) == 1)
              f->done = std::chrono::steady_clock::now();
          });
      }
    } else {
      for (int w = 0; w < nt; w++)
        fl.pool.emplace_back([this, f, w, nt] {
          for (int t = w; t < f->P; t += nt)
            ple_rows_fp8_win(*f, t, f->fp8 + (size_t)t * 16 * g_ple_rb);
          if (f->workers.fetch_sub(1) == 1)
            f->done = std::chrono::steady_clock::now();
        });
    }
    fl.valid = true;
  }
  // The in-flight gather is exactly this chunk's rows: same owner slot, window,
  // tokens and the two history tokens the cat() window reads before it.
  bool ple_flight_hit(const PleFlight& fl, const std::vector<int>& tokens, int base) const {
    if (!fl.valid || fl.nseg != 0 || fl.slot != bound_ || fl.base != base ||
        fl.P != (int)tokens.size() || fl.toks != tokens)
      return false;
    int64_t pre0, pre1;
    ple_pre01(chist, pre0, pre1);
    return fl.pre0 == pre0 && fl.pre1 == pre1;
  }
  void ple_join(PleFlight& fl) {
    if (fl.inline_io) {
      PLE_PUMP_I(fl.inline_ring).wait_all();
      fl.done = std::chrono::steady_clock::now();
      fl.inline_io = false;
    }
    if (fl.inline_madv) {
      for (int t = 0; t < fl.P; t++) {
        uint8_t* dst = fl.fp8 + (size_t)t * 16 * g_ple_rb;
        const uint64_t* ap = fl.addrs.data() + (size_t)t * 16;
        for (int h = 0; h < 16; h++)
          std::memcpy(dst + h * g_ple_rb, (const void*)(uintptr_t)ap[h],
                      g_ple_rb);
      }
      fl.done = std::chrono::steady_clock::now();
      fl.inline_madv = false;
    }
    for (auto& th : fl.pool) th.join();
    fl.pool.clear();
  }

  // embed all tokens: gather rows then repeat to 4 branches (in-place safe).
  // src is the H2D source: pageable in direct prefill, the pinned staging
  // p_vgtok under verify graph capture (P3-B).
  void enq_embed_body(const int* src, int P) {
    CK(hipMemcpyAsync(d_tokarr, src, P * 4, hipMemcpyHostToDevice, g_str));
    WView et = wview(ckpt.at("embed_tokens.weight"));
    if (gr_bf16)
      embed_rows(et, d_tokarr, P, d_Rb, 0, true);
    else {
      embed_rows(et, d_tokarr, P, d_Rb, g_cfg.rb());
      launch_k_repeat4_b((P * g_cfg.d + 255) / 256, 256, 0, g_str, d_Rb, d_Rb, g_cfg.d);
    }
  }

  // PLE device phase on a gathered staging buffer: dequant -> conv/ring ->
  // add. Under verify graph capture (P3-B) the staging-free event is skipped:
  // the round's closing blocking D2H fences the staging reuse instead.
  void enq_ple_device_b(int P, int base, int buf) {
    uint8_t* stg_dev = ple_stgdev(buf);
    const int gd = g_cfg.d, rb = g_cfg.rb();
    // dequant staging -> f32 d_eb on GPU (zero-copy read of pinned staging)
    if (ple_iq4) {
      size_t nb = (size_t)P * gd / 32;
      launch_k_ple_iq4nl_dequant((unsigned)((nb + 255) / 256), 256, 0, g_str, stg_dev, d_eb, nb);
    } else if (ple_q50) {
      size_t nb = (size_t)P * gd / 32;
      launch_k_ple_q50_dequant((unsigned)((nb + 255) / 256), 256, 0, g_str, stg_dev, d_eb, nb);
    } else if (ple_q80) {
      size_t nb = (size_t)P * gd / 32;
      launch_k_ple_q80_dequant((unsigned)((nb + 255) / 256), 256, 0, g_str, stg_dev, d_eb, nb);
    } else if (ple_bf16) {
      size_t n16 = (size_t)P * gd / 16;
      launch_k_ple_bf16_dequant((unsigned)((n16 + 255) / 256), 256, 0, g_str, stg_dev, d_eb, n16);
    } else {
      size_t n16 = (size_t)P * gd / 16;
      launch_k_ple_fp8_dequant((unsigned)((n16 + 255) / 256), 256, 0, g_str, stg_dev, d_eb, ple_tscale, n16);
    }
    // staging is free once the dequant ran; gates the next gather into buf.
    if (!vg_capturing_) {
      CK(hipEventRecord(ple_stg_ev[buf], g_str));
      ple_stg_ev_ok[buf] = true;
    }
    float* hc_storage = d_Rb;
    if (gr_bf16) {
      uint64_t n = (uint64_t)P * rb;
      launch_k_bf16_to_f32((unsigned)((n + 255) / 256), 1, 1, 256, 0, (const uint16_t*)hc_storage, d_Rhatb, n, g_str);
      d_Rb = d_Rhatb;
    }
    if (ple_loop)
      for (int t = 0; t < P; t++) ple_gpu_t(t, base);
    else
      ple_gpu_b(P, base);
    if (gr_bf16) {
      uint64_t n = (uint64_t)P * rb;
      launch_k_f32_to_bf16_v4((unsigned)((n / 4 + 255) / 256), 1, 1, 256, 0, d_Rb, (uint16_t*)hc_storage, rb, P, rb, nullptr, g_str);
      d_Rb = hc_storage;
    }
  }

  int prefill_batch(const std::vector<int>& tokens, int base = 0, bool final = true,
                    bool quiet = false, const std::atomic<bool>* cancel = nullptr) {
    int N = (int)tokens.size();
    int id = -1;
    for (int off = 0; off < N;) {
      // The call may resume after another slot used this shared model. Keep
      // cancellation on this call's stack, and check before starting more work.
      if (cancel && cancel->load(std::memory_order_relaxed))
        throw ReqCancelled("prefill aborted: client gone");
      int rem = N - off;
      // Absorb a small tail into this chunk instead of running a tiny final
      // chunk whose per-chunk fixed cost (~0.9 s) dwarfs its token count.
      int n = clamp_chunk_for_cuts(base + off,
                                   ple_prefetch::chunk_size(rem, maxbatch, maxbatch_cap));
      // D1b: while the GPU is lent mid-chunk, only light rounds may start;
      // a heavy chunk requeues behind the owner and retries. 10-13: it also
      // requeues while a heavy waiter has less prompt left (heavy_gate_fn).
      if (n > conc_rmax_ && borrow_skip_fn) {
        const int rem = pf_end > 0 ? std::max(pf_end - (base + off), n) : N - off;
        while (g_borrow_light.load(std::memory_order_acquire) ||
               (heavy_gate_fn && heavy_gate_fn(*this, rem))) {
          heavy_rem_ = rem;
          borrow_skip_fn(*this);
        }
      }
      // Next chunks (same sizing rule) feed the two-flight PLE prefetch:
      // their gathers run on host threads under this chunk's layer compute.
      std::vector<int> nxt, nxt2;
      if (off + n < N) {
        int rem2 = N - (off + n);
        int n2 = clamp_chunk_for_cuts(
            base + off + n, ple_prefetch::chunk_size(rem2, maxbatch, maxbatch_cap));
        nxt.assign(tokens.begin() + off + n, tokens.begin() + off + n + n2);
        if (off + n + n2 < N) {
          int rem3 = N - (off + n + n2);
          int n3 = clamp_chunk_for_cuts(
              base + off + n + n2, ple_prefetch::chunk_size(rem3, maxbatch, maxbatch_cap));
          nxt2.assign(tokens.begin() + off + n + n2,
                      tokens.begin() + off + n + n2 + n3);
        }
      }
      struct CutChunkGuard {
        GpuModel& m;
        bool committed = false;
        ~CutChunkGuard() { if (!committed) m.cut_abort_chunk(); }
      } cut_guard{*this};
      id = prefill_chunk(
          std::vector<int>(tokens.begin() + off, tokens.begin() + off + n),
          base + off, final, quiet, nxt.empty() ? nullptr : &nxt,
          nxt2.empty() ? nullptr : &nxt2, cancel);
      if (cancel && cancel->load(std::memory_order_relaxed))
        throw ReqCancelled("prefill aborted: client gone");
      // DFlash2: build the draft context K/V for this chunk's (last <= 2048)
      // positions before the next chunk overwrites the tap ring.
      if (df2.on && df2.cap_mode == 1) df2_inject_chunk(base + off, n);
      if (mtp_tap_capture) {
        // Ingest this chunk's taps (chunk-local rows in d_mtap) into the MTP
        // layer before the next chunk overwrites them. MTP position i takes
        // token i+1, so the very last prompt row is left to the spec loop.
        int c0 = base + off;
        int count = std::min(n, base + N - 1 - c0);
        if (count > 0) {
          std::vector<int> shifted(tokens.begin() + off + 1,
                                   tokens.begin() + off + 1 + count);
          std::chrono::steady_clock::time_point mt0;
          if (prof) {
            CK(hipStreamSynchronize(g_str));
            mt0 = std::chrono::steady_clock::now();
          }
          mtp_ingest_b(d_mtap, shifted, count, c0);
          if (prof) {
            CK(hipStreamSynchronize(g_str));
            fprintf(stderr, "prof-mtp: P=%d ingest=%.1fms\n", count,
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - mt0).count());
          }
        }
      }
      cut_guard.committed = true;
      cut_finish_chunk();
      off += n;
      // 客户端已断连/取消：不再为已断开的请求预填剩余分段（长 prompt 可能还有
      // 几万 token）。段间取消延迟 ≤ 一个分段；抛点状态语义同 yield_point。
      if (cancel && cancel->load(std::memory_order_relaxed))
        throw ReqCancelled("prefill aborted: client gone");
      // Concurrent serve: prompt prefill hands the GPU over between chunks
      // (only persistent slot state is live here; spec verify never yields).
      if (prog_total > 0 && off < N) yield_point();
    }
    return id;
  }

  int prefill_chunk(const std::vector<int>& tokens, int base = 0, bool final = true,
                    bool quiet = false, const std::vector<int>* nxt = nullptr,
                    const std::vector<int>* nxt2 = nullptr,
                    const std::atomic<bool>* cancel = nullptr) {
    int P = (int)tokens.size();
    if (P < 1 || base + P > maxctx || base < 0 || P > maxbatch_cap) {
      fprintf(stderr, "prefill_chunk: base=%d P=%d out of range "
              "(maxctx=%d maxbatch_cap=%d)\n", base, P, maxctx, maxbatch_cap);
      exit(1);
    }
    vr_flush_pending();  // save any unconsumed verify-pool windows before overwriting d_Rb/d_grow/d_csnap
    static const bool parts = getenv("QWENOX_PREFILL_TRACE") && !env_zero("QWENOX_PREFILL_TRACE");
    const bool trace_parts = prog_total > 0 && parts;
    if (prog_total > 0) {
      prog_ev.resize(g_cfg.layers);
      prog_recorded = 0;
      prog_done = -1;
    }
    kv_prepare(base, base + P);  // A2/A3: back (and unshare) rows [base, base+P)
    set_vbase(base);  // P3-A: all base-reading batch kernels this chunk read d_vbase
    cut_begin_chunk(base, P);
    static const bool phase_prof = getenv("QWENOX_PHASE") != nullptr;
    auto phase = [&](const char* tag, std::chrono::steady_clock::time_point& tp) {
      if (!phase_prof) return;
      CK(hipStreamSynchronize(g_str));
      auto now = std::chrono::steady_clock::now();
      fprintf(stderr, "phase %-10s %8.1f ms\n", tag,
              std::chrono::duration<double, std::milli>(now - tp).count());
      tp = now;
    };
    xf16_src = nullptr;  // a new batch invalidates the bf16 conversion cache
#ifdef QWENOX_PHASE_PROF
    {
      static const unsigned long long zeros[16] = {};
      CK(hipMemcpyToSymbol(g_ph, zeros, sizeof(zeros)));
    }
#endif
    auto T0 = std::chrono::steady_clock::now();
    auto TP = T0;
    // PLE rows depend only on token history. This chunk's gather may already
    // be inflight — prefetched one or two chunks ahead so the disk pump
    // overlaps layer compute; otherwise gather now (first chunk, quiet
    // re-ingest, or a flight mismatch). Either way the gather fills a
    // rotating staging buffer and its GPU consumer stays ordered after L0.
    // quiet 只表示"spec-verify 小块重灌/离线 bench 静默日志"，不再参与
    // 预取决策：--bench 曾对整段长 prompt 传 quiet=true，把跨块双缓冲
    // 预取（nxt+nxt2，可提前两块盖住 7-17 s 读盘）误降为单块。verify 小块
    // 本就被 P >= 64 挡在门外，无需 quiet 兜底。
    const bool ple_lookahead = ple_on && P >= 64;
    if (ple_on) {
      if (!ple_lookahead) ple_drop_one(ple_next());  // small/quiet: one flight only
      if (!ple_flight_hit(ple_cur(), tokens, base)) {
        ple_drop_all();
        int64_t pre0, pre1;
        ple_pre01(chist, pre0, pre1);
        const int b = ple_take_buf();
        ple_spawn(ple_cur(), std::vector<int>(tokens), base, pre0, pre1,
                  ple_stgbuf(b), b);
      }
      for (int t = 0; t < P; t++) chist.push_back(tokens[t]);
    }
    KP("embed_ple");
    enq_embed_body(tokens.data(), P);
    if (dbg && !gr_bf16)
      h_rms("gpu", -1, "emb", d_Rb + (size_t)(P - 1) * 10240, g_cfg.d);
    // Vision (stage 4): masked_scatter the ViT embeds over this chunk's image
    // placeholder rows (HF inputs_embeds semantics; bf16-quantized source).
    if (mrope_active_ && !img_inj.empty()) {
      h_img_inj.clear();
      for (const int2& e : img_inj)
        if (e.y >= base && e.y < base + P)
          h_img_inj.push_back(make_int2(e.x, e.y - base));
      if (!h_img_inj.empty()) {
        CK(hipMemcpyAsync(d_img_inj, h_img_inj.data(),
                          h_img_inj.size() * sizeof(int2),
                          hipMemcpyHostToDevice, g_str));
        if (gr_bf16)
          launch_img_inject_bf16(d_img_emb, d_img_inj, (uint16_t*)d_Rb,
                                 (unsigned)h_img_inj.size(), g_str, g_cfg.d);
        else
          launch_img_inject_f32(d_img_emb, d_img_inj, d_Rb, (unsigned)h_img_inj.size(), g_str, g_cfg.d);
      }
    }
    DpfScope dpf(*this, P);
    dpf.layer(0);
    enq_layer_b(0, P, false, true, base, nullptr, false, trace_parts);
    win_kick();
    dpf.pause();
    if (prog_total > 0) prog_probe(0, base, P, cancel);
    phase("embed+L0", TP);
    if (ple_on) {
      KP("ple_wait");  // 否则 join 的磁盘等待会落进上一个分段（hc3）
      auto wait_start = std::chrono::steady_clock::now();
      ple_join(ple_cur());
      auto wait_done = std::chrono::steady_clock::now();
      if (prof) {
        p_pleh += std::chrono::duration<double, std::milli>(ple_cur().done - ple_cur().start)
                      .count();
        p_ple_wait +=
            std::chrono::duration<double, std::milli>(wait_done - wait_start).count();
      }
      const int buf = ple_cur().buf;
      ple_cur().valid = false;
      KP("ple_dev");
      enq_ple_device_b(P, base, buf);
    }
    phase("ple", TP);
    if (ws_ok_) CK(hipEventRecord(conc_ev_a_, g_str));  // D1b quantum clock
    for (int l = 1; l < g_cfg.layers; l++) {
      bool fuse_prev = gr_scatter_norm && l > 1;
      bool flush_mlp = !gr_scatter_norm || l == g_cfg.layers - 1;
      dpf.layer(l);
      enq_layer_b(l, P, fuse_prev, flush_mlp, base, nullptr, false, trace_parts);
      dpf.pause();
      if (win_kick_stride() > 0 && l % win_kick_stride() == 0) win_kick();
      if (prog_total > 0) prog_probe(l, base, P, cancel);
      conc_borrow_yield(base, P, l);  // D1b: no-op unless armed and contended
      if (l == 24) phase("L01-24", TP);
      if (phase_prof && getenv("QWENOX_PHASE")[0] == '2') {
        char lbuf[16];
        snprintf(lbuf, sizeof lbuf, "L%02d", l);
        phase(lbuf, TP);
      }
    }
    phase("L25-47", TP);
    // PLE chunk-ahead prefetch: keep two flights in the air (N+1, N+2) while
    // the GPU drains this chunk's layer queue below (row addresses are pure
    // functions of token ids, all known now; staging rotates over 3 buffers).
    // QWENOX_PLE_NOPREFETCH disables for A/B.
    static const bool ple_noprefetch = getenv("QWENOX_PLE_NOPREFETCH") != nullptr;
    if (ple_on && !ple_noprefetch) {
      int64_t pre0, pre1;
      ple_pre01(chist, pre0, pre1);
      if (ple_lookahead) {
        // N+1: normally already in flight (spawned two chunks ago). Re-validate
        // it against the actual next chunk before trusting it (slot switch,
        // tail absorption or a cancelled request can leave a stale flight).
        if (nxt && !nxt->empty()) {
          if (ple_next().valid && !ple_flight_hit(ple_next(), *nxt, base + P))
            ple_drop_one(ple_next());
          if (!ple_next().valid) {
            const int b = ple_take_buf();
            ple_spawn(ple_next(), std::vector<int>(*nxt), base + P, pre0, pre1,
                      ple_stgbuf(b), b);
          }
        }
        // N+2 into the flight object just consumed.
        if (nxt2 && !nxt2->empty()) {
          if (ple_cur().valid) ple_drop_one(ple_cur());
          int64_t p0 = pre0, p1 = pre1;
          if (nxt && !nxt->empty()) {
            p0 = nxt->back();
            p1 = nxt->size() >= 2 ? (*nxt)[nxt->size() - 2] : pre0;
          }
          const int nb = base + P + (nxt ? (int)nxt->size() : 0);
          const int b = ple_take_buf();
          ple_spawn(ple_cur(), std::vector<int>(*nxt2), nb, p0, p1,
                    ple_stgbuf(b), b);
        }
        ple_cur_i ^= 1;  // next chunk consumes the object holding N+1
      } else if (nxt && !nxt->empty() && !ple_cur().valid) {
        const int b = ple_take_buf();
        ple_spawn(ple_cur(), std::vector<int>(*nxt), base + P, pre0, pre1,
                  ple_stgbuf(b), b);
      }
    }
    KP("tail");
    // MTP tap capture: d_Rb now holds the final 48-layer stream for every row.
    if (mtp_tap_capture) {
      // Taps are stored at chunk-local rows (0..P) regardless of the absolute
      // base; prefill_batch ingests each chunk right after it completes, so
      // prompts longer than maxbatch work.
      if (P > maxbatch_cap) {
        fprintf(stderr, "mtp tap capture: unsupported (P=%d maxbatch_cap=%d)\n", P,
                maxbatch_cap);
        exit(1);
      }
      if (gr_bf16) {  // d_Rb rows are bf16; d_mtap stays fp32 for ingest
        uint64_t n = (uint64_t)P * g_cfg.rb();
        launch_k_bf16_to_f32((unsigned)((n + 255) / 256), 1, 1, 256, 0, (const uint16_t*)d_Rb, d_mtap, n, g_str);
      } else {
        CK(hipMemcpyAsync(d_mtap, d_Rb, (size_t)P * g_cfg.rb() * 4,
                          hipMemcpyDeviceToDevice, g_str));
      }
    }
    const int rb = g_cfg.rb();
    if (cut_r_) {  // in-pass cuts: d_R(cut) = final stream row cut-1
      for (auto& cs : chunk_cuts_) {
        if (gr_bf16)
          launch_k_bf16_to_f32((rb + 255) / 256, 1, 1, 256, 0, (const uint16_t*)d_Rb + (size_t)(cs.r - 1) * rb, cs.d_cR, rb, g_str);
        else
          CK(hipMemcpyAsync(cs.d_cR, d_Rb + (size_t)(cs.r - 1) * rb, (size_t)rb * 4,
                            hipMemcpyDeviceToDevice, g_str));
        cs.hit = (cs.h_S != nullptr);
      }
    }
    // hand off last row to the single-token decode state
    if (gr_bf16)
      launch_k_bf16_to_f32((rb + 255) / 256, 1, 1, 256, 0, (const uint16_t*)d_Rb + (size_t)(P - 1) * rb, d_R, rb, g_str);
    else
      CK(hipMemcpyAsync(d_R, d_Rb + (size_t)(P - 1) * rb, (size_t)rb * 4,
                        hipMemcpyDeviceToDevice, g_str));
    pos = base + P;
    ple_ringpos = (base + P) % 9;
    // Match the multi-segment tail: pass scalar values in kernel arguments
    // so pageable host copies do not drain the stream before the lm_head.
    I32Set iset{{d_pos, d_ringpos}, {pos, ple_ringpos}, 2};
    launch_k_set_i32(1, 1, 1, 32, 0, iset, g_str);
    // Verify consumes batch logits; do not compute and synchronously read
    // the last row's lm_head a second time.
    if (final) enq_final();
    phase("final", TP);
    int id = -1;
    if (final && prog_total > 0) prog_wait(base, P, cancel, &id);
    else if (final) CK(hipMemcpy(&id, d_argmax, 4, hipMemcpyDeviceToHost));
    if (final && cvec_.probe_on()) {  // 诊断：投影 hook 的 host 端读回（非捕获路径）
      CK(hipStreamSynchronize(g_str));
      cvec_.probe_report();
    }
    phase("argmax_d2h", TP);
    KP("end");
    if (g_kprof_on) g_kprof_ring.flush(base, P, quiet || bench_quiet);
    double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - T0).count();
    // quiet: spec-verify re-ingest chunks (<= gamma+1 tokens each round);
    // bench_quiet: offline bench（自带汇总输出，不再需要逐 chunk 静默——
    // quiet 已不再关 ple_lookahead，bench 传 quiet=false 以获得双块预取）。
    // Serve-mode prompt chunks use the live progress and request summary logs;
    // keep this legacy line only for offline prefill benchmarks.
    if (!quiet && !bench_quiet && prog_total <= 0)
      fprintf(stderr, "\n%s prefill: %d tokens in %.2f s = %.1f tok/s\n", log_ts(),
              P, sec, P / sec);
    if (prog_total > 0) prog_base += P;  // live progress: chunk complete
    if (prof)
      fprintf(stderr,
              "prof: gemm_host=%.0fms topk_wait=%.0fms bucket+h2d=%.0fms "
              "ple_host=%.0fms ple_wait=%.0fms\n",
              p_gemm, p_topk_wait, p_bucket, p_pleh, p_ple_wait);
    if (prof && P >= 64) {  // per-chunk view: zero the accumulators (aggr 10-05)
      fprintf(stderr, "prof-chunk: P=%d wall=%.1fms\n", P, sec * 1e3);
      p_gemm = p_topk_wait = p_bucket = p_pleh = p_ple_wait = 0;
    }
#ifdef QWENOX_PHASE_PROF
    if (getenv("QWENOX_PHASE_PROF")) {
      CK(hipStreamSynchronize(g_str));
      unsigned long long h[16];
      CK(hipMemcpyFromSymbol(h, g_ph, sizeof(h)));
      hipDeviceProp_t dp;
      CK(hipGetDeviceProperties(&dp, g_hip_device));
      double cyc2ms = 1.0 / (dp.clockRate * 1e3);  // clockRate is kHz
      const char* names[11] = {"in_staging", "in_dots",   "in_solve", "in_vpkcd",
                               "in_attn2",   "st_Sstage", "st_vnew",  "st_out",
                               "st_Supd",    "in_TOTAL",  "st_TOTAL"};
      for (int s = 0; s < 11; ++s)
        fprintf(stderr, "ph %-10s %12llu cyc  %9.1f CU-ms\n", names[s], h[s],
                h[s] * cyc2ms);
    }
#endif
    return id;
  }

  // ---- D2 verify_segments --------------------------------------------------
  // Multi-segment spec verify. One segment = one slot's verify chunk: toks[0]
  // is the last committed token, the rest are the drafts; base = absolute
  // position of toks[0]. nseg==1 on the bound slot keeps the S1a path: exactly
  // prefill_batch(toks, base, final=false, quiet=true) + batch_argmax(P, vout)
  // (or batch_logits_device(P) when vout is null).
  // (a verify chunk never exceeds maxbatch_cap, so prefill_batch degenerates
  // to one prefill_chunk with no tap capture, no PLE next-chunk prefetch and
  // no inter-chunk yield). nseg>1 (or a non-bound slot) goes through
  // prefill_chunk_vseg: one batched pass over the R = sum(P_s) concatenated
  // rows, bit-identical to running each segment through the serial path.
  // Returns false -> caller falls back to the per-segment serial path
  // (QWENOX_NO_VSEG=1 forces the fallback at the call site).
  struct VSeg {
    int slot;  // owner of the state this segment advances
    const std::vector<int>* toks;
    int base;
  };

  // D2-S3c: one worker's draft-round submission to the rendezvous pool:
  // slot drafts g tokens from (slot d_R, tok0); drafts receives g ints.
  struct DrSeg {
    int slot;
    int g;
    int tok0;
    int* drafts;  // worker stack
    // C7 (sampled drafts): called by the executor after step j with this
    // member's raw logits row (device); sets tok to the drawn draft, returns
    // false to stop after this step. nullptr = greedy (device argmax).
    const std::function<bool(int, const float*, int&)>* step = nullptr;
    // Batched sparse top-k fast path: >0 when this sampled member uses GPU
    // sparse top-k with no bias/penalties (sm_nb==0 && sm_nh==0), so all B
    // members share one sms_topk_rows(..., rows=B) + single hipStreamSynchronize.
    int sms_topk = 0;
    const std::function<bool(int, int, int&)>* step_sparse = nullptr;
  };

  // D2-S1c: the multi-segment verify chunk. Guards (any failure -> false, the
  // caller falls back to serial): nseg in [1,8], P_s in [1,8], R <= kVSnapRows
  // rows,
  // distinct live slots, no mrope / in-pass cut / progress / MTP tap on any
  // segment's slot, the loop debug paths off, no HC inject state in flight.
  bool prefill_chunk_vseg(const VSeg* segs, int nseg) {
    if (!segs || nseg < 1 || nseg > 8) return false;
    if (gdn_loop || qsa_loop || ple_loop || qsa_dense) return false;
    if (vg_capturing_ || injp_cur >= 0 || !hcw_site_.empty() || yb_bf16_) return false;
    int Ps[8], bases[8], sl[8], voffs[8], R = 0;
    for (int s = 0; s < nseg; s++) {
      if (!segs[s].toks) return false;
      const int P = (int)segs[s].toks->size(), b = segs[s].base, t = segs[s].slot;
      if (P < 1 || P > 8 || b < 0 || b + P > maxctx) return false;
      if (t < 0 || t >= nslots) return false;
      for (int q = 0; q < s; q++) if (sl[q] == t) return false;
      if (slot_mrope_active_(t) || slot_cut_abs(t) >= 0 ||
          !slot_cut_plan_(t).empty() || slot_cut_r_(t) ||
          slot_prog_total(t) > 0 || slot_mtp_tap_capture(t) ||
          slot_ngram_verify_active(t))
        return false;
      if (slot_spec_snap(t) &&
          (slot_vsnap_row0_(t) < 0 || slot_vsnap_row0_(t) + P > kVSnapRows))
        return false;  // snap rows [row0, row0+P) must fit
      Ps[s] = P; bases[s] = b; sl[s] = t; voffs[s] = R; R += P;
    }
    if (R > kVSnapRows || R > maxbatch_cap) return false;
    vr_flush_pending();  // save any unconsumed verify-pool windows before overwriting shared scratch
    xf16_src = nullptr;  // a new batch invalidates the bf16 conversion cache
    for (int s = 0; s < nseg; s++)  // back (and unshare) each segment's rows
      kv_prepare_seq(slot_kv_seq(sl[s]), slot_d_ptab(sl[s]), bases[s],
                     bases[s] + Ps[s]);
    // PLE: ONE disk-gather flight for all R rows (segment s = staging rows
    // [voffs[s], voffs[s]+P_s), each token's n-gram window read from its own
    // slot's history — the same staging bytes as per-segment flights). Like
    // the serial chunk it is spawned before embed and joined after L0 is
    // enqueued, so the host IO overlaps embed+L0 instead of idling the GPU.
    // The dequant is elementwise per row: one launch over R rows writes the
    // same d_eb bytes as per-segment launches. The conv/gate device phase
    // runs after L0, in the serial chunk's order.
    g_vseg_rows += R;
    g_vseg_calls++;
    int ple_buf = 0;
    if (ple_on) {
      ple_drop_all();  // verify uses one flight; no two-chunk lookahead here
      PleSegs ps;
      ps.n = nseg;
      std::vector<int> cat;
      cat.reserve((size_t)R);
      for (int s = 0; s < nseg; s++) {
        ps.start[s] = voffs[s];
        ple_pre01(slot_chist(sl[s]), ps.pre0[s], ps.pre1[s]);
        cat.insert(cat.end(), segs[s].toks->begin(), segs[s].toks->end());
        for (int t = 0; t < Ps[s]; t++)
          slot_chist(sl[s]).push_back((*segs[s].toks)[(size_t)t]);
      }
      ps.start[nseg] = R;
      ple_buf = ple_take_buf();
      ple_spawn(ple_cur(), std::move(cat), bases[0], 0, 0,
                ple_stgbuf(ple_buf), ple_buf, &ps);
    }
    // embed: one gather pass over the concatenated rows (row-independent)
    int all[8 * 8];
    for (int s = 0; s < nseg; s++)
      memcpy(all + voffs[s], segs[s].toks->data(), (size_t)Ps[s] * 4);
    enq_embed_body(all, R);
    enq_layer_vseg(0, Ps, bases, sl, voffs, nseg, R, false, true);
    if (ple_on) {
      KP("ple_wait");
      const auto ple_t0 = std::chrono::steady_clock::now();
      ple_join(ple_cur());
      g_vseg_ple_ms += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - ple_t0).count();
      g_vseg_pleh_ms +=
          std::chrono::duration<double, std::milli>(ple_cur().done - ple_cur().start).count();
      ple_cur().valid = false;
      ple_cur().nseg = 0;  // later single-window flights must not see segments
      KP("ple_dev");
      uint8_t* stg_dev = ple_stgdev(ple_buf);
      const int gd = g_cfg.d;
      if (ple_iq4) {
        size_t nb = (size_t)R * gd / 32;
        launch_k_ple_iq4nl_dequant((unsigned)((nb + 255) / 256), 256, 0, g_str, stg_dev, d_eb, nb);
      } else if (ple_q50) {
        size_t nb = (size_t)R * gd / 32;
        launch_k_ple_q50_dequant((unsigned)((nb + 255) / 256), 256, 0, g_str, stg_dev, d_eb, nb);
      } else if (ple_q80) {
        size_t nb = (size_t)R * gd / 32;
        launch_k_ple_q80_dequant((unsigned)((nb + 255) / 256), 256, 0, g_str, stg_dev, d_eb, nb);
      } else if (ple_bf16) {
        size_t n16 = (size_t)R * gd / 16;
        launch_k_ple_bf16_dequant((unsigned)((n16 + 255) / 256), 256, 0, g_str, stg_dev, d_eb, n16);
      } else {
        size_t n16 = (size_t)R * gd / 16;
        launch_k_ple_fp8_dequant((unsigned)((n16 + 255) / 256), 256, 0, g_str, stg_dev, d_eb, ple_tscale, n16);
      }
      // staging is free once the dequant ran; gates the next gather into buf
      CK(hipEventRecord(ple_stg_ev[ple_buf], g_str));
      ple_stg_ev_ok[ple_buf] = true;
    }
    if (ple_on) {  // device phase: hoist row-independent projections/norms/gate/add over all R rows
      const int gd = g_cfg.d, rb = g_cfg.rb(), br = g_cfg.branches;
      float* hc_storage = d_Rb;
      if (gr_bf16) {
        uint64_t n = (uint64_t)R * rb;
        launch_k_bf16_to_f32((unsigned)((n + 255) / 256), 1, 1, 256, 0, (const uint16_t*)hc_storage, d_Rhatb, n, g_str);
        d_Rb = d_Rhatb;
      }
      gemm(wview(ckpt.at("layers.1.ple.key_proj.weight")), d_eb, d_keysb, R);
      gemm(wview(ckpt.at("layers.1.ple.value_proj.weight")), d_eb, d_plevb, R);
      launch_k_rmsnorm_zc_grouped_v1(br * R, 1, 1, 1024, 0, d_keysb, d_ple_nk, d_keysb, gd, g_cfg.norm_eps, br, nullptr, g_str);
      launch_k_rmsnorm_zc_grouped_v1(br * R, 1, 1, 1024, 0, d_Rb, d_ple_nk + rb, d_qnb, gd, g_cfg.norm_eps, br, nullptr, g_str);
      launch_k_ple_gate_b(dim3(br, R), 1024, 0, g_str, d_keysb, d_qnb, d_plevb, d_Ub, gd, br);
      launch_k_rmsnorm_zc_grouped_v1(br * R, 1, 1, 1024, 0, d_Ub, d_ple_nk + 2 * rb, d_Unb, gd, g_cfg.norm_eps, br, nullptr, g_str);
      for (int s = 0; s < nseg; s++) {
        const int64_t tot_s = (int64_t)Ps[s] * rb;
        float* const Unb_s = d_Unb + (size_t)voffs[s] * rb;
        float* const convout_s = d_convoutb + (size_t)voffs[s] * rb;
        float* const ring_s = slot_d_ring(sl[s]);
        launch_k_ple_conv_b((unsigned)((tot_s + 255) / 256), 256, 0, g_str, Unb_s, d_ple_convw, convout_s, Ps[s], rb, bases[s], ring_s, nullptr);
        launch_k_ple_ring_wr(9, 256, 0, g_str, Unb_s, ring_s, Ps[s], rb, bases[s], nullptr);
      }
      const int64_t tot_r = (int64_t)R * rb;
      launch_k_add2((unsigned)((tot_r + 255) / 256), 1, 1, 256, 0, d_Rb, d_Ub, d_convoutb, (int)tot_r, g_str);
      if (gr_bf16) {
        uint64_t n = (uint64_t)R * rb;
        launch_k_f32_to_bf16_v4((unsigned)((n / 4 + 255) / 256), 1, 1, 256, 0, d_Rb, (uint16_t*)hc_storage, rb, R, rb, nullptr, g_str);
        d_Rb = hc_storage;
      }
    }
    for (int l = 1; l < g_cfg.layers; l++) {
      bool fuse_prev = gr_scatter_norm && l > 1;
      bool flush_mlp = !gr_scatter_norm || l == g_cfg.layers - 1;
      enq_layer_vseg(l, Ps, bases, sl, voffs, nseg, R, fuse_prev, flush_mlp);
    }
    // per-segment tail: hand the last row to that slot's decode state
    I32Set iset{};
    const int rb = g_cfg.rb();
    for (int s = 0; s < nseg; s++) {
      const int lastrow = voffs[s] + Ps[s] - 1;
      if (gr_bf16)
        launch_k_bf16_to_f32((rb + 255) / 256, 1, 1, 256, 0, (const uint16_t*)d_Rb + (size_t)lastrow * rb, slot_d_R(sl[s]), rb, g_str);
      else
        CK(hipMemcpyAsync(slot_d_R(sl[s]), d_Rb + (size_t)lastrow * rb,
                          (size_t)rb * 4, hipMemcpyDeviceToDevice, g_str));
      int& p = slot_pos(sl[s]);
      int& rp = slot_ple_ringpos(sl[s]);
      p = bases[s] + Ps[s];
      rp = (bases[s] + Ps[s]) % 9;
      // device mirrors: one stream-ordered kernel for all segments (no
      // pageable H2D round trips); same values the copies used to write
      iset.p[iset.n] = slot_d_pos(sl[s]);
      iset.v[iset.n++] = p;
      iset.p[iset.n] = slot_d_ringpos(sl[s]);
      iset.v[iset.n++] = rp;
    }
    launch_k_set_i32(1, 1, 1, 32, 0, iset, g_str);
    return true;
  }

  // vout == nullptr requests logits only (sampled verify callbacks).
  bool verify_segments(const VSeg* segs, int nseg, int* vout) {
    if (!segs || nseg < 1) return false;
    if (nseg == 1 && segs[0].toks && segs[0].slot == bound_) {
      // S1a: members are the bound slot's — the original path, unchanged
      const VSeg& sg = segs[0];
      const int P = (int)sg.toks->size();
      if (P < 1 || P > maxbatch_cap) return false;
      prefill_chunk(*sg.toks, sg.base, false, true, nullptr);
      if (vout) batch_argmax(P, vout);
      else batch_logits_device(P);
      return true;
    }
    // D2-S1c: multi-segment (or non-bound slot) batched pass. vout receives
    // all R rows concatenated in segment order; row voff_s+P_s-1 is segment
    // s's next token. Guards failed -> false -> caller runs serial per segment.
    // Pack each segment's rollback-snapshot window at its batch row offset so
    // the post-verify restore/ingest (vsnap_row0_-relative) finds its own rows.
    int voff = 0;
    const size_t s_elems = (size_t)(g_cfg.layers - g_cfg.layers / 4) * g_cfg.gdn_hv * 128 * 128;
    for (int s = 0; s < nseg; s++) {
      const int sl = segs[s].slot;
      if (slot_d_S_bf16(sl) && slot_s_bf16_valid(sl)) {
        launch_k_bf16_to_f32_vec(256, 1, 1, 256, 0, slot_d_S_bf16(sl), slot_d_S(sl), s_elems, g_str);
        slot_s_bf16_valid(sl) = false;
      }
      slot_vsnap_row0_(sl) = voff;
      voff += (int)segs[s].toks->size();
    }
    KP("vseg_begin");
    const auto te0 = std::chrono::steady_clock::now();
    if (!prefill_chunk_vseg(segs, nseg)) return false;
    int R = 0;
    for (int s = 0; s < nseg; s++) R += (int)segs[s].toks->size();
    KP("lm_head");
    batch_logits_device(R);
    // host time to enqueue the whole pass (layers + lm_head); compare with
    // the wall time: equal means the pass is launch-bound, not GPU-bound
    g_vseg_enq_ms += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - te0).count();
    if (vout) {
      argmax_rows(d_logits_b, g_cfg.vocab, R, d_amx_cand, d_argmax_arr, g_str);
      CK(hipMemcpy(vout, d_argmax_arr, R * 4, hipMemcpyDeviceToHost));
    }
    KP("end");
    if (g_kprof_on) g_kprof_ring.flush(segs[0].base, R, true);
    return true;
  }

  // ---- 10-13 并发分叉排查：会合 verify 之后的共享行窗口 ----
  // The batched verify leaves each segment's post-verify inputs in SHARED
  // scratch at its row window [row0, row0+P): trunk streams d_Rb (rollback
  // d_R, MTP ingest taps), GDN replay rows d_grow, conv snapshots d_csnap,
  // indexer proj rows d_iproj_snap. The executor then releases the FIFO
  // turn, so a non-member (prefill, ngram verify, a serial spec verify that
  // packs at row 0, ...) may run before the member re-acquires it and reads
  // its window (Windows v2 C4: 2-3 grants in between, outputs forked at
  // tokens 5-86). QWENOX_VR_RESTORE (default on, =0 off) saves the window
  // per slot in the executor and copies it back when the member resumes
  // (~50 MB per slot, ~0.3 ms per member round).

  static bool vr_restore_env() {
    static const bool v = !env_zero("QWENOX_VR_RESTORE");
    return v;
  }
  template <class F>
  void vr_rows_each(int row0, int P, F f) {
    const size_t ngdn = (size_t)(g_cfg.layers - g_cfg.layers / 4),
                 nqsa = (size_t)(g_cfg.layers / 4);
    const size_t esz = gr_bf16 ? 2 : 4;
    const size_t rb = (size_t)g_cfg.rb(), nqkv = (size_t)g_cfg.gdn_nqkv(),
                 grow_f = (size_t)g_cfg.gdn_row_f();
    f(0, (char*)d_Rb + (size_t)row0 * rb * esz, (size_t)P * rb * esz);
    if (d_grow)
      f(1, (char*)(d_grow + (size_t)row0 * ngdn * grow_f), (size_t)P * ngdn * grow_f * 4);
    if (d_csnap)
      f(2, (char*)(d_csnap + (size_t)row0 * ngdn * 3 * nqkv), (size_t)P * ngdn * 3 * nqkv * 4);
    if (d_iproj_snap)
      for (size_t qi = 0; qi < nqsa; qi++)
        f(3, (char*)(d_iproj_snap + (qi * kVSnapRows + row0) * 128), (size_t)P * 128 * 4);
  }
  // Per slot, room for kVrSaveRows rows of every buffer (a spec segment is
  // γ+1 <= 9 rows). Allocated by slots_init (devarena_estimate counts it).
  static constexpr int kVrSaveRows = 9;
  std::vector<char*> vr_save_;
  // Lazy save/load for vr_rows: after batched verify_segments, each member's
  // row window [row0, row0+P) is already live in d_Rb/d_grow/d_csnap/d_iproj_snap.
  // Register pending windows here and only D2D-save them (vr_flush_pending) if
  // another prefill/verify/ws_lend/ws_takeback runs before the member resumes.
  // In steady-state multi-lane decode, all members claim their windows before
  // the next batch -> 0 saves and 0 loads (saving ~240 MB D2D/round at B=4).
  struct VrPending {
    int slot = -1;
    int row0 = 0;
    int P = 0;
    bool* saved_flag = nullptr;
  };
  std::vector<VrPending> vr_pending_;
  void vr_defer_save(int slot, int row0, int P, bool* saved_flag) {
    if (saved_flag) *saved_flag = false;
    vr_pending_.push_back(VrPending{slot, row0, P, saved_flag});
  }
  bool vr_claim_pending(int slot) {
    for (size_t i = 0; i < vr_pending_.size(); i++) {
      if (vr_pending_[i].slot == slot) {
        vr_pending_.erase(vr_pending_.begin() + (ptrdiff_t)i);
        return true;
      }
    }
    return false;
  }
  void vr_flush_pending() {
    if (vr_pending_.empty()) return;
    for (const auto& p : vr_pending_) {
      const bool ok = vr_rows_save(p.slot, p.row0, p.P);
      if (p.saved_flag) *p.saved_flag = ok;
    }
    vr_pending_.clear();
  }
  size_t vr_save_bytes(int P) {
    size_t n = 0;
    vr_rows_each(0, P, [&](int, char*, size_t b) { n += b; });
    return n;
  }
  bool vr_rows_save(int slot, int row0, int P) {
    if (P > kVrSaveRows || slot < 0 || slot >= (int)vr_save_.size()) return false;
    char* s = vr_save_[(size_t)slot];
    if (!s) return false;
    size_t off = 0;
    vr_rows_each(row0, P, [&](int, char* p, size_t n) {
      CK(hipMemcpyAsync(s + off, p, n, hipMemcpyDeviceToDevice, g_str));
      off += n;
    });
    return true;
  }
  void vr_rows_load(int slot, int row0, int P) {
    char* s = slot < (int)vr_save_.size() ? vr_save_[(size_t)slot] : nullptr;
    if (!s) return;
    size_t off = 0;
    vr_rows_each(row0, P, [&](int, char* p, size_t n) {
      CK(hipMemcpyAsync(p, s + off, n, hipMemcpyDeviceToDevice, g_str));
      off += n;
    });
  }

  // Wiring: MTP stream position p takes (trunk h_p, emb(t_{p+1})) and predicts
  // t_{p+2}. Input: e = fc_embedding(norm_e(embed(tok))), branch-grouped norm
  // (4x2560) over the tap, stream[b] = fc_hidden(norm_h[b]) + e.
  void mtp_input_1(const float* tap) {
    const int d = g_cfg.d;
    embed_rows(wview(ckpt.at("embed_tokens.weight")), d_mtok, 1, d_emb, 0);
    launch_k_rmsnorm_zc_grouped_v1(1, 1, 1, 1024, 0, d_emb, d_mnorm_e, d_me, d, g_cfg.norm_eps, 1, nullptr, g_str);
    gemv(wview(ckpt.at("mtp.fc_embedding.weight")), d_me, d_meo);
    launch_k_rmsnorm_zc_grouped_v1(4, 1, 1, 1024, 0, tap, d_mnorm_h, d_mRhat, d, g_cfg.norm_eps, 4, nullptr, g_str);
    // stream[b] = fc_hidden(norm_h[b]) + e (branch identity kept). d_mRhat IS
    // a contiguous [4][d] batch of branch rows, so one 4-row gemm streams
    // fc_hidden once instead of once per branch.
    gemm(wview(ckpt.at("mtp.fc_hidden.weight")), d_mRhat, d_mR, 4, d);
    launch_k_acc_broadcast4((d + 255) / 256, 1, 1, 256, 0, d_meo, d_mR, d, g_str);
  }

  // GR read/write on the MTP stream (mirrors gr_read/gr_write with d_mR).
  void mtp_gr_read(const std::string& prefix, float* x_out) {
    char buf[128];
    const int d = g_cfg.d, rb = g_cfg.rb();
    float* hw = ensure_hcnorm(prefix);
    launch_k_rmsnorm_zc_grouped_v1(4, 1, 1, 1024, 0, d_mR, hw, d_mRhat, d, g_cfg.norm_eps, 4, nullptr, g_str);
    snprintf(buf, sizeof buf, "%s.input_mix_weight_down.weight", prefix.c_str());
    const WView dn = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "%s.input_mix_weight_up.weight", prefix.c_str());
    const WView up = wview(ckpt.at(buf));
    static const bool gr_sig = !env_zero("QWENOX_GR_COMBINE_SIG");
    static const bool hc_upc_q8 = !env_zero("QWENOX_HC_FUSE");
    if (gr_sig && hc_upc_q8 && dn.dtype == 7 && up.dtype == 7 && g_cfg.branches == 4 &&
        hcf_part_ && hcf_cnt_ && (((uintptr_t)dn.data | (uintptr_t)up.data) & 15) == 0 &&
        ((d == 2048 && dn.rows == 256 && dn.cols == 8192 && up.rows == 8192 && up.cols == 256) ||
         (d == 2560 && dn.rows == 320 && dn.cols == 10240 && up.rows == 10240 && up.cols == 320))) {
      if (d == 2048) {
        launch_k_hcf_down_c8k_q8g64(dn.data, d_mRhat, hcf_part_, d_t320, hcf_cnt_, g_str);
        launch_k_hcf_upc_128_q8g64(up.data, d_t320, d_mRhat, x_out, g_str);
      } else {
        launch_k_hcf_down_c10k_q8g64(dn.data, d_mRhat, hcf_part_, d_t320, hcf_cnt_, g_str);
        launch_k_hcf_upc_160_q8g64(up.data, d_t320, d_mRhat, x_out, g_str);
      }
      return;
    }
    gemv_silu(dn, d_mRhat, d_t320);  // D3: silu*0.25 epilogue
    if (gr_sig && hc_upc_q8 && up.dtype == 8 && g_cfg.branches == 4 &&
        up.rows == (uint64_t)4 * d && (up.cols % 32) == 0 && up.cols < 1024) {
      q8g32_hc_up_combine_f32_st((const int8_t*)up.data,
                                 (const __half*)(up.data + up.rows * up.cols), d_t320, d_mRhat,
                                 x_out, (uint64_t)d, up.cols, g_str);
    } else if (gr_sig) {
      gemv(up, d_t320, d_G);
      launch_k_gr_combine_v1((d + 255) / 256, 1, 1, 256, 0, d_G, d_mRhat, x_out, d, g_cfg.branches, g_str);
    } else {
      gemv(up, d_t320, d_G);
      launch_k_sigmoid_inplace((rb + 255) / 256, 1, 1, 256, 0, d_G, rb, g_str);
      launch_k_gr_combine_v2((d + 255) / 256, 1, 1, 256, 0, d_G, d_mRhat, x_out, d, g_cfg.branches, g_str);
    }
  }
  void mtp_gr_write(const std::string& prefix, const float* y) {
    char buf[128];
    snprintf(buf, sizeof buf, "%s.block_inject_weight.weight", prefix.c_str());
    gemv(wview(ckpt.at(buf)), d_mRhat, d_w4);
    launch_k_gr_write((g_cfg.d + 255) / 256, 1, 1, 256, 0, d_w4, d_mR, y, g_cfg.d, g_cfg.branches, g_str);
  }

  template <typename KVT>
  void mtp_qsa_attn_slot(int s, const float* q, float* out, const KVT* kc,
                         const KVT* vc, const float* gs = nullptr) {
    auto* const mp = slot_d_mpos(s);
    const auto* const pt = kv_paged ? slot_d_ptab(s) : nullptr;
    const int hq = g_cfg.qsa_hq, hkv = g_cfg.qsa_hkv, gqa = hq / hkv;
    qsa_flash_st(true, false, true, qsa_kvt_id<KVT>(), q, kc, vc, out, 1, 256, hkv, hq, qsa_dense ? nullptr : d_iselected, 0, mp, d_pacc, d_pml, 0, pt, nullptr, QSA_DEC_NSPLIT, hkv, g_str);
    launch_k_qsa_flash_combine_v1(gqa, hkv, 1, 64, 0, d_pml, d_pacc, out, gqa, 256, mp, gs, 0, 0, nullptr, g_str);
  }
  void mtp_index_slot(int s, const float* x, const float* pre_iproj = nullptr) {
    const char* pfx = "mtp.layers.0.self_attn";
    char buf[128];
    auto* const mp = slot_d_mpos(s);
    const auto* const rd = slot_d_rdelta(s);
    const auto* const pt = kv_paged ? slot_d_ptab(s) : nullptr;
    auto* const ir = slot_d_miraw(s);
    rope_tab_ensure_all(g_cfg.rope_theta, g_cfg.rotary_dim);
    if (!qsa_dense) {
      const float* ipr = pre_iproj;
      if (!ipr) {
        snprintf(buf, sizeof buf, "%s.indexer.index_qk_proj.weight", pfx);
        gemv(wview(ckpt.at(buf)), x, d_iproj);
        ipr = d_iproj;
      }
      if (index_q8()) {
        launch_k_index_qa_p1(5, 128, 0, g_str, ipr, d_minorm, nullptr, ir,
                             nullptr, mp, g_cfg.norm_eps, g_cfg.rope_theta, rd, pt,
                             nullptr, d_iq8, d_iqs, d_mik8, d_miks);
        launch_k_index_scores_p1_q8(80, 256, 0, g_str, d_iq8, d_iqs, d_mik8, d_miks,
                                    d_iscores, mp, pt, d_iscores + index_blocks);
        launch_k_index_select_p1(1, 256, 0, g_str, d_iscores, d_iselected, mp,
                                 d_iscores + index_blocks);
      } else {
        uint16_t* keys16 =
            d_ikh ? d_ikh + (size_t)(g_cfg.layers / 4) * ik_layer_blocks * 128
                  : nullptr;
        static const bool idx_fast = !env_zero("QWENOX_INDEX_DEC_FAST");
        if (idx_fast) {
          launch_k_index_qa_p1(5, 128, 0, g_str, ipr, d_minorm, d_iq, ir,
                                              d_mik, mp, g_cfg.norm_eps,
                                              g_cfg.rope_theta, rd, pt,
                                              keys16);
          launch_k_index_scores_p1(80, 256, 0, g_str, d_iq, d_mik, d_iscores, mp,
                                                   pt);
          launch_k_index_select_p1(1, 256, 0, g_str, d_iscores, d_iselected, mp);
        } else {
          launch_k_index_q(dim3(1, 4), 128, 0, g_str, ipr, d_minorm, d_iq, 1,
                                                   g_cfg.norm_eps, g_cfg.rope_theta,
                                                   mp, 0, nullptr, rd);
          launch_k_index_append(1, 128, 0, g_str, ipr, d_minorm + 128, ir,
                                               d_mik, mp, g_cfg.norm_eps,
                                               g_cfg.rope_theta, rd, pt,
                                               keys16);
          launch_k_index_scores((index_blocks + 3) / 4, 128, 0, g_str, d_iq, d_mik, d_iscores, index_blocks, mp, pt);
          index_select(d_iscores, index_blocks, d_iselected, 0, 1, mp);
        }
      }
    }
  }

  // The slot owns position, page table and indexer state. Q/K/V and attention
  // output can be either serial scratch or one row of a batched projection.
  void mtp_qsa_row(int s, float* qg, float* kb, float* vb, float* qs,
                   float* gs, float* at) {
    const char* pfx = "mtp.layers.0.self_attn";
    char buf[128];
    auto* const mp = slot_d_mpos(s);
    const auto* const rd = slot_d_rdelta(s);
    const auto* const pt = kv_paged ? slot_d_ptab(s) : nullptr;
    snprintf(buf, sizeof buf, "%s.q_norm.weight", pfx);
    float* qnw = ensure_norm256(buf);
    snprintf(buf, sizeof buf, "%s.k_norm.weight", pfx);
    float* knw = ensure_norm256(buf);
    static const bool qsa_fuse = !env_zero("QWENOX_QSA_FUSE") && g_cfg.rotary_dim == 64;
    const int hq = g_cfg.qsa_hq, qq = g_cfg.qsa_q();
    if (qsa_fuse) {
      if (mtp_kv_q8) {
        launch_k_qsa_prep_p1_v1(hq + 2, 1, 1, 256, 0, qg, qnw, qs, gs, kb, vb, knw, d_mkcq, d_mvcq, nullptr, pt, mp, rd, g_cfg.norm_eps, g_str);
        mtp_qsa_attn_slot(s, qs, at, d_mkcq, d_mvcq, gs);
      } else if (mtp_kv_nvfp4) {
        launch_k_qsa_prep_p1_v5(hq + 2, 1, 1, 256, 0, qg, qnw, qs, gs, kb, vb, knw, d_mkcn, d_mvcn, nullptr, pt, mp, rd, g_cfg.norm_eps, g_str);
        mtp_qsa_attn_slot(s, qs, at, d_mkcn, d_mvcn, gs);
      } else if (mtp_kv_fp16) {
        auto* kc = reinterpret_cast<__half*>(d_mkcb);
        auto* vc = reinterpret_cast<__half*>(d_mvcb);
        launch_k_qsa_prep_p1_v2(hq + 2, 1, 1, 256, 0, qg, qnw, qs, gs, kb, vb, knw, kc, vc, nullptr, pt, mp, rd, g_cfg.norm_eps, g_str);
        mtp_qsa_attn_slot(s, qs, at, kc, vc, gs);
      } else if (mtp_kv_fp32) {
        launch_k_qsa_prep_p1_v3(hq + 2, 1, 1, 256, 0, qg, qnw, qs, gs, kb, vb, knw, d_mkcf, d_mvcf, nullptr, pt, mp, rd, g_cfg.norm_eps, g_str);
        mtp_qsa_attn_slot(s, qs, at, d_mkcf, d_mvcf, gs);
      } else {
        launch_k_qsa_prep_p1_v4(hq + 2, 1, 1, 256, 0, qg, qnw, qs, gs, kb, vb, knw, d_mkcb, d_mvcb, nullptr, pt, mp, rd, g_cfg.norm_eps, g_str);
        mtp_qsa_attn_slot(s, qs, at, d_mkcb, d_mvcb, gs);
      }
      return;
    }
    launch_k_qsa_qsplit_v1(hq, 1, 1, 256, 0, qg, qnw, qs, gs, 256, g_cfg.norm_eps, 0, nullptr, g_str);
    launch_k_rmsnorm_zc_grouped_v1(2, 1, 1, 256, 0, kb, knw, kb, 256, g_cfg.norm_eps, 1, nullptr, g_str);
    launch_k_rope((hq * 32 + 127) / 128, 1, 1, 128, 0, qs, hq, 256, 64, mp, g_cfg.rope_theta, rd, g_str);
    launch_k_rope((2 * 32 + 127) / 128, 1, 1, 128, 0, kb, 2, 256, 64, mp, g_cfg.rope_theta, rd, g_str);
    if (mtp_kv_q8) {
      launch_k_store_kv_q8(4, 1, 1, 128, 0, kb, vb, d_mkcq, d_mvcq, 1, 0, pt, mp, g_str);
      mtp_qsa_attn_slot(s, qs, at, d_mkcq, d_mvcq);
    } else if (mtp_kv_nvfp4) {
      launch_k_store_kv_nvfp4(4, 1, 1, 128, 0, kb, vb, d_mkcn, d_mvcn, 1, 0, pt, mp, g_str);
      mtp_qsa_attn_slot(s, qs, at, d_mkcn, d_mvcn);
    } else if (mtp_kv_fp16) {
      auto* kc = reinterpret_cast<__half*>(d_mkcb);
      auto* vc = reinterpret_cast<__half*>(d_mvcb);
      launch_k_store_kv_fp16(2, 1, 1, 256, 0, kb, vb, kc, vc, 1, 0, pt, mp, nullptr, g_str);
      mtp_qsa_attn_slot(s, qs, at, kc, vc);
    } else if (mtp_kv_fp32) {
      launch_k_store_kv(2, 1, 1, 256, 0, kb, vb, d_mkcf, d_mvcf, mp, pt, g_str);
      mtp_qsa_attn_slot(s, qs, at, d_mkcf, d_mvcf);
    } else {
      launch_k_store_kv_bf16(2, 1, 1, 256, 0, kb, vb, d_mkcb, d_mvcb, mp, nullptr, pt, g_str);
      mtp_qsa_attn_slot(s, qs, at, d_mkcb, d_mvcb);
    }
    launch_k_sigmoid_gate((qq + 255) / 256, 1, 1, 256, 0, at, gs, at, qq, g_str);
  }

  void mtp_qsa(const float* x, float* y) {
    const char* pfx = "mtp.layers.0.self_attn";
    char buf[128];
    mtp_index_slot(bound_, x);
    snprintf(buf, sizeof buf, "%s.q_proj.weight", pfx);
    const WView mqw = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "%s.k_proj.weight", pfx);
    const WView mkw = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "%s.v_proj.weight", pfx);
    const WView mvw = wview(ckpt.at(buf));
    if (!gemv3(mqw, mkw, mvw, x, d_qg, d_kb, d_vb)) {
      gemv(mqw, x, d_qg);
      if (!gemv2(mkw, mvw, x, d_kb, d_vb)) {  // D4
        gemv(mkw, x, d_kb);
        gemv(mvw, x, d_vb);
      }
    }
    mtp_qsa_row(bound_, d_qg, d_kb, d_vb, d_qs, d_gs, d_attn);
    snprintf(buf, sizeof buf, "%s.o_proj.weight", pfx);
    gemv(wview(ckpt.at(buf)), d_attn, y);
  }

  void mtp_qsa_core_slot(int s, int r, const float* pre_iproj = nullptr) {
    const int qq = g_cfg.qsa_q(), qqg = g_cfg.qsa_qg();
    mtp_index_slot(s, d_xb + (size_t)r * g_cfg.d, pre_iproj);
    mtp_qsa_row(s, d_qgb + (size_t)r * qqg, d_kbb + (size_t)r * 512,
                d_vbb + (size_t)r * 512, d_qsb + (size_t)r * qq,
                d_gsb + (size_t)r * qq, d_attnb + (size_t)r * qq);
  }

  // Row-invariant grouped batched MTP MoE for mtp_draft_batch (B>=2):
  // groups identical experts across B slots via k_q4cp_gemv_ggx<0,4> +
  // k_q4cp_gemv_gdx_h16<10,0,4> + k_topk_wsum<10> (bit-identical to B serial
  // mtp_moe calls) and reads router + shared expert weights once per step.
  bool mtp_moe_batch_ri(int B) {
    if (B >= 2 && B <= 8 && !gg_mtp_on() && d_moetiles && d_moentiles) {
      const Tensor* gt = ckpt.find("mtp.layers.0.mlp.experts.gate_up_proj.weight");
      if (gt && is_ht_dtype(gt->dtype)) {
        mtp_moe_b(B);
        return true;
      }
    }
    if (B < 2 || B > 8 || gg_mtp_on() || (g_cfg.topk != 10 && g_cfg.topk != 8) ||
        !d_gx_exp || !moe_gg_on())
      return false;
    const char* pfx = "mtp.layers.0.mlp";
    char buf[128], ub[128];
    snprintf(buf, sizeof buf, "%s.experts.gate_up_proj.weight", pfx);
    WView gu = wview(ckpt.at(buf));
    snprintf(buf, sizeof buf, "%s.experts.down_proj.weight", pfx);
    WView dn = wview(ckpt.at(buf));
    if (gu.dtype == 23 || dn.dtype == 23 || !moe_down_direct(g_cfg.topk, dn)) return false;
    const int k = g_cfg.topk, d = g_cfg.d, mid = g_cfg.moe_mid, smid = g_cfg.shexp_mid;
    snprintf(buf, sizeof buf, "%s.gate.weight", pfx);
    gemm(wview(ckpt.at(buf)), d_xb, d_routerb, B);
    router_topk_b(B, k);
    if (g_cfg.experts == 512)
      launch_k_moe_group2(1, 1, 1, 256, 0, d_topidsb, B, k, 16, d_gx_exp, d_gx_n, d_gx_sl, d_gx_ng, g_str);
    else
      launch_k_moe_group(1, 1, 1, 128, 0, d_topidsb, B, k, 16, d_gx_exp, d_gx_n, d_gx_sl, d_gx_ng, g_str);
    launch_k_q4cp_gemv_ggx_v2((unsigned)((mid + 15) / 16), (unsigned)(B * k), 1, 512, 0, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2, (const float*)gu.data, d_xb, d_guvb, (uint64_t)2 * mid, gu.cols, gu.scale_stride, (uint64_t)d, k, d_gx_exp, d_gx_n, d_gx_sl, d_gx_ng, g_str);
    launch_k_silu_mul_g_v1((B * k * mid + 255) / 256, 1, 1, 256, 0, d_guvb, d_hidb, mid, B * k, g_str);
    const uint64_t row_pairs = (d + 1) / 2;
    launch_k_q4cp_gemv_gdx_h16_v2((unsigned)((row_pairs + 15) / 16), (unsigned)(B * k), 1, 512, 0, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2, (const float*)dn.data, d_hidb, d_guvb, (uint64_t)d, dn.cols, dn.scale_stride, (uint64_t)mid, d_gx_exp, d_gx_n, d_gx_sl, d_gx_ng, g_str, k);
    const uint64_t n2 = (uint64_t)B * d;
    launch_k_topk_wsum((unsigned)((n2 + 255) / 256), 1, 1, 256, 0, d_guvb, d_topwb, d_moeaccb, (uint64_t)d, 16, (uint64_t)d, B, g_str, k);
    snprintf(buf, sizeof buf, "%s.shared_expert.gate_proj.weight", pfx);
    snprintf(ub, sizeof ub, "%s.shared_expert.up_proj.weight", pfx);
    se_gate_up(buf, ub, d_xb, d_guvb, d_guvb + (size_t)B * smid, B, false);
    launch_k_silu_mul((B * smid + 255) / 256, 1, 1, 256, 0, d_guvb, d_guvb + (size_t)B * smid, d_hidb, B * smid, g_str);
    snprintf(buf, sizeof buf, "%s.shared_expert.down_proj.weight", pfx);
    gemm(wview(ckpt.at(buf)), d_hidb, d_eyb, B);
    snprintf(buf, sizeof buf, "%s.shared_expert_gate.weight", pfx);
    gemm(wview(ckpt.at(buf)), d_xb, d_sgb, B);
    launch_k_axpy_sg_out((B * d + 255) / 256, 1, 1, 256, 0, d_moeaccb, d_eyb, d_sgb, d_yb, d, B * d, g_str);
    return true;
  }

  // MTP MoE step (mirrors moe()).
  void mtp_moe(const float* x, float* y) {
    const char* pfx = "mtp.layers.0.mlp";
    char buf[128];
    snprintf(buf, sizeof buf, "%s.gate.weight", pfx);
    gemv(wview(ckpt.at(buf)), x, d_router);
    int k = g_cfg.topk;
    launch_k_router_topk(1, 1, 1, 512, 0, d_router, d_topids, d_topw, g_cfg.experts, k, VizTap{}, g_str);
    if (gg_mtp_on()) {  // GGUF sidecar experts (Q8_0)
      moe_gguf(g_ggx_mtp, x, d_topids, d_topw, d_moeacc, 1);
    } else {
      snprintf(buf, sizeof buf, "%s.experts.gate_up_proj.weight", pfx);
      WView gu = wview(ckpt.at(buf));
      snprintf(buf, sizeof buf, "%s.experts.down_proj.weight", pfx);
      WView dn = wview(ckpt.at(buf));
      if (is_ht_dtype(gu.dtype)) {
        moe_ht4r_1(k, gu, dn, x, d_topids);
      } else {
      if (!moe_down_direct(k, dn)) CK(hipMemsetAsync(d_moeacc, 0, g_cfg.d * 4, g_str));
      const int* topids = d_topids;  // 直读:ids 即专家号,免 D2H 同步
      uint64_t pairs = (uint64_t)k * g_cfg.moe_mid;
      launch_k_q4cp_gemv_gg_v2((unsigned)((pairs + 15) / 16), 1, 1, 512, 0, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2, (const float*)gu.data, x, d_guv, topids, (uint64_t)2 * g_cfg.moe_mid, gu.cols, gu.scale_stride, k, 0 /*x_stride*/, 16 /*id_stride*/, k, nullptr, g_str);
      launch_k_silu_mul_g_v1((k * g_cfg.moe_mid + 255) / 256, 1, 1, 256, 0, d_guv, d_hid, g_cfg.moe_mid, k, g_str);
      moe_down1(k, dn, topids);
      }
    }
    const int smid = g_cfg.shexp_mid;
    {
      char ub[128];
      snprintf(buf, sizeof buf, "%s.shared_expert.gate_proj.weight", pfx);
      snprintf(ub, sizeof ub, "%s.shared_expert.up_proj.weight", pfx);
      se_gate_up(buf, ub, x, d_guv, d_guv + smid, 1, true);
    }
    launch_k_silu_mul((smid + 255) / 256, 1, 1, 256, 0, d_guv, d_guv + smid, d_hid, smid, g_str);
    snprintf(buf, sizeof buf, "%s.shared_expert.down_proj.weight", pfx);
    gemv(wview(ckpt.at(buf)), d_hid, d_ey);
    snprintf(buf, sizeof buf, "%s.shared_expert_gate.weight", pfx);
    gemv(wview(ckpt.at(buf)), x, d_sg);
    static const bool axpy_out = !env_zero("QWENOX_AXPY_SG_OUT");
    if (axpy_out) {
      launch_k_axpy_sg_out((g_cfg.d + 255) / 256, 1, 1, 256, 0, d_moeacc, d_ey, d_sg, y, g_cfg.d, g_cfg.d, g_str);
    } else {
      launch_k_axpy_sg((g_cfg.d + 255) / 256, 1, 1, 256, 0, d_moeacc, d_ey, d_sg, g_cfg.d, g_cfg.d, g_str);
      CK(hipMemcpyAsync(y, d_moeacc, g_cfg.d * 4, hipMemcpyDeviceToDevice, g_str));
    }
  }

  // Score n (1..8) draft rows with Q2 coarse GEMV + Top-16 128-row block HT or Q8 rescore.
  // Writes compact exact [n][2048] logits into dst_logits, their global token ids into
  // d_q2_out_ids, exact argmax global token id into d_q2_amx, and top-1 prob into d_q2_conf.
  void draft_q2_logits(const float* x_in, float* dst_logits, int n) {
    const int K = g_cfg.d;
    const bool q8 = q2_lm.dtype == 8;
    if (q8)
      launch_f32_to_f16_v4(x_in, d_q2_xh, (size_t)n * K / 4, g_str);
    else
      v2_rot(x_in, K, d_q2_xh, K, q2_lm.suh, nullptr, K, n, true);
    launch_k_draft_q2_gemv(d_q2_words, d_q2_scales, d_q2_xh, d_dv_ids, n, K, n_dv,
                           d_q2_cval, d_q2_cblk, g_str);
    launch_k_draft_q2_select_top16(d_q2_cval, d_q2_cblk, q2_ncand, n, d_q2_chosen, g_str);
    if (q8)
      launch_k_draft_q2_rescore_q8((const int8_t*)q2_lm.data,
          (const __half*)(q2_lm.data + q2_lm.rows * K), x_in, d_q2_chosen, n, d_q2_part, g_str);
    else
      launch_k_draft_q2_rescore_ht(q2_lm.data, d_q2_xh, d_q2_chosen, K, n, d_q2_part,
                                   q2_hmode, g_str);
    launch_k_draft_q2_rescore_out(d_q2_part, d_q2_chosen, q8 ? nullptr : q2_lm.svh, n, dst_logits,
                                  d_q2_out_ids, d_q2_amx, d_q2_conf, g_str);
  }

  // MTP draft body (capturable into per-slot mg_exec_[0/1] / mg_samp_exec_[0/1]:
  // every kernel reads d_mpos/d_mtok/d_ptab on device and uses static grids).
  void mtp_step_body(const float* tap, bool capturing, bool use_dv = false) {
    mtp_input_1(tap);
    if (!capturing) win_kick();
    mtp_gr_read("mtp.layers.0.attn_hyper_connection", d_x);
    mtp_qsa(d_x, d_y);
    mtp_gr_write("mtp.layers.0.attn_hyper_connection", d_y);
    mtp_gr_read("mtp.layers.0.mlp_hyper_connection", d_x);
    mtp_moe(d_x, d_y);
    mtp_gr_write("mtp.layers.0.mlp_hyper_connection", d_y);
    mtp_gr_read("mtp.hyper_connection_mixer", d_x);
    if (use_dv) {
      if (q2_dv_on)
        draft_q2_logits(d_x, d_logits, 1);
      else
        gemv(w_dv, d_x, d_logits, 0, (uint64_t)n_dv);
    } else {
      WView lm = dlm_on ? w_dlm : wview(ckpt.at("lm_head.weight"));
      gemv(lm, d_x, d_logits);
    }
  }

  // One full MTP draft step: appends (tap, tok) at mtp_pos. Greedy callers get
  // the argmax; sampling callers request the full logits instead.
  // d_tok_in: read the input token from this device pointer instead of the
  // host `tok`. d_amx_out: write argmax here on-device and skip the D2H.
  int mtp_step(const float* tap, int tok,
               std::vector<float>* host_logits = nullptr,
               bool argmax_out = true, const int* d_tok_in = nullptr,
               int* d_amx_out = nullptr) {
    // B0: row mtp_pos is in the shared pool; drafts run ahead of the trunk
    // (rows pos-1 .. pos+gamma-2), so map / un-share the page first
    kv_prepare(mtp_pos, mtp_pos + 1);
    I32Set iset{{d_mpos}, {mtp_pos}, 1};
    if (d_tok_in)
      CK(hipMemcpyAsync(d_mtok, d_tok_in, 4, hipMemcpyDeviceToDevice, g_str));
    else {
      iset.p[iset.n] = d_mtok;
      iset.v[iset.n++] = tok;
    }
    launch_k_set_i32(1, 1, 1, 32, 0, iset, g_str);
    WView lm = dlm_on ? w_dlm : wview(ckpt.at("lm_head.weight"));
    // 子词表草稿头（QDV1 文件）：只算选中行的 logits，argmax 后经 k_dv_map
    // 映回全局 id。采样路径（host_logits / argmax_out=false）需要完整分布，
    // 不走子表。
    const bool dvl = n_dv > 0 && !host_logits && argmax_out;
    const int dvn =
        (!dvl && draft_vocab > 0 && !host_logits) ? std::min(draft_vocab, g_cfg.vocab)
                                                  : 0;
    static const bool mgraph_off = env_zero("QWENOX_MGRAPH");
    // mg_exec_ 在 n_dv > 0 时捕获子词表 body，因此要求 dvl 与 (n_dv > 0) 一致
    const bool can_mg = !mgraph_off && dvn == 0 && (dvl == (n_dv > 0)) &&
                        (tap == d_R || tap == d_mR) && !dbg && !perf &&
                        !g_kprof_on && !ws_lent_;
    bool ran_graph = false;
    if (can_mg) {
      const int gk = (tap == d_mR) ? 1 : 0;
      if (mg_state_[gk] == 2) {
        xf16_src = nullptr;
        CK(hipGraphLaunch(mg_exec_[gk], g_str));
        xf16_src = nullptr;
        ran_graph = true;
      } else if (mg_state_[gk] == 1) {
        hipStream_t cap = nullptr;
        bool ok = hipStreamCreate(&cap) == hipSuccess;
        if (ok) {
          hipStream_t save = g_str;
          g_str = cap;
          g_kprof_mute = true;
          xf16_src = nullptr;
          if (hipStreamBeginCapture(cap, hipStreamCaptureModeGlobal) == hipSuccess) {
            mtp_step_body(tap, true, dvl);
            hipGraph_t gr = nullptr;
            if (hipStreamEndCapture(cap, &gr) == hipSuccess && gr) {
              ok = hipGraphInstantiate(&mg_exec_[gk], gr, nullptr, nullptr, 0) ==
                   hipSuccess;
              (void)hipGraphDestroy(gr);
            } else {
              ok = false;
            }
          } else {
            ok = false;
          }
          g_kprof_mute = false;
          g_str = save;
          xf16_src = nullptr;
          (void)hipStreamDestroy(cap);
        }
        if (ok) {
          mg_state_[gk] = 2;
          fprintf(stderr, "mtp graph captured (slot %d, tap=%s)\n", bound_,
                  gk ? "mR" : "R");
          CK(hipGraphLaunch(mg_exec_[gk], g_str));
          xf16_src = nullptr;
          ran_graph = true;
        } else {
          mg_state_[gk] = -1;
          fprintf(stderr, "mtp graph: capture failed (slot %d, tap=%s), staying eager\n",
                  bound_, gk ? "mR" : "R");
        }
      } else if (mg_state_[gk] == 0) {
        mtp_step_body(tap, false, dvl);
        mg_state_[gk] = 1;  // warmed lazy norms and GEMM descriptors
        ran_graph = true;
      }
    }
    if (!ran_graph) {
      mtp_input_1(tap);
      win_kick();
      mtp_gr_read("mtp.layers.0.attn_hyper_connection", d_x);
      mtp_qsa(d_x, d_y);
      mtp_gr_write("mtp.layers.0.attn_hyper_connection", d_y);
      mtp_gr_read("mtp.layers.0.mlp_hyper_connection", d_x);
      mtp_moe(d_x, d_y);
      mtp_gr_write("mtp.layers.0.mlp_hyper_connection", d_y);
      mtp_gr_read("mtp.hyper_connection_mixer", d_x);
      if (dvl) {
        if (q2_dv_on)
          draft_q2_logits(d_x, d_logits, 1);
        else
          gemv(w_dv, d_x, d_logits, 0, (uint64_t)n_dv);
      } else if (dvn)  // q4cp scales sit behind a codes region sized by lm.rows; nrows
        gemv(lm, d_x, d_logits, 0, (uint64_t)dvn);  // keeps that base intact
      else
        gemv(lm, d_x, d_logits);
    }
    int id = -1;
    if (host_logits) {
      host_logits->resize(g_cfg.vocab);
      CK(hipMemcpy(host_logits->data(), d_logits, (size_t)g_cfg.vocab * 4,
                   hipMemcpyDeviceToHost));
    } else if (argmax_out) {
      int* dst = d_amx_out ? d_amx_out : d_argmax;
      if (dvl && q2_dv_on) {
        if (d_amx_out)
          CK(hipMemcpyAsync(d_amx_out, d_q2_amx, 4, hipMemcpyDeviceToDevice, g_str));
        else
          CK(hipMemcpy(&id, d_q2_amx, 4, hipMemcpyDeviceToHost));
      } else {
        if (dvl) {
          argmax_rows(d_logits, n_dv, 1, d_amx_cand, dst, g_str);
          launch_k_dv_map(1, 1, 0, g_str, d_dv_ids, dst);  // 子表下标 -> 全局 id
        } else {
          argmax_rows(d_logits, dvn ? dvn : g_cfg.vocab, 1, d_amx_cand, dst,
                      g_str);
        }
        if (!d_amx_out) CK(hipMemcpy(&id, d_argmax, 4, hipMemcpyDeviceToHost));
      }
    }
    mtp_pos++;
    return id;
  }

  // Fused MTP draft + zero-copy radix top-k graph (per-slot mg_samp_exec_[0/1]).
  // Return: 1 = top-k written to out_ids/out_vals (mtp_pos advanced),
  //         0 = candidate overflow (mtp_pos advanced, d_logits pristine for dense fallback),
  //        -1 = graph unavailable (caller falls back to mtp_step + sms_topk_rows).
  int mtp_step_sample_graph(const float* tap, int tok, int k,
                            int* out_ids, float* out_vals) {
    static const bool mgraph_off = env_zero("QWENOX_MGRAPH");
    const bool use_dv = (n_dv > 0);
    if (mgraph_off || draft_vocab > 0 ||
        (use_dv && ((n_dv & 3) != 0 || (q2_dv_on ? 2048 : n_dv) < k)) ||
        (tap != d_R && tap != d_mR) || dbg || perf || g_kprof_on || ws_lent_ ||
        !p_zc_sm_hdr || !d_zc_sm_hdr || !p_sm_ci || !p_sm_cv || !d_sm_ci_zc ||
        !d_sm_cv_zc || !p_sm_cand_n_zc || !d_sm_cand_n_zc ||
        !p_sm_cand_ids_zc || !d_sm_cand_ids_zc || !p_sm_cand_vals_zc ||
        !d_sm_cand_vals_zc || sm_nb > SMS_BIAS_CAP || sm_nh > SMS_HIST_CAP)
      return -1;
    const int gk = (tap == d_mR) ? 1 : 0;
    if (mg_samp_state_[gk] < 0) return -1;
    if (!d_sm_scratch)
      DALLOC(&d_sm_scratch, (size_t)SMS_ROWS * g_cfg.vocab * 4);
    const int vocab = (use_dv && q2_dv_on) ? 2048 : (use_dv ? n_dv : g_cfg.vocab);
    const int* q2_blocks = use_dv && q2_dv_on ? d_q2_chosen : nullptr;
    auto enq_samp_tail = [&](hipStream_t st) {
      launch_k_f32_copy_vec4_hdr(std::min<unsigned>(256u, (unsigned)((vocab / 4 + 255) / 256)), 256, 0, st, d_sm_scratch, d_logits, vocab, d_zc_sm_hdr);
      launch_k_corr_apply_hdr(dim3(1, 1), 256, 0, st, d_sm_scratch, vocab, d_sm_ci_zc,
                                                   d_sm_cv_zc, d_zc_sm_hdr, q2_blocks);
      launch_k_tk_init_hdr(1, 32, 0, st, d_sm_ctrl, d_zc_sm_hdr);
      launch_k_zero_u32(1, 256, 0, st, d_sm_hist, 4096);
      launch_k_tk_hist_hdr_0(dim3(8, 1), 256, 0, st, d_logits, d_sm_scratch, vocab, vocab,
                                                   d_sm_ctrl, d_sm_hist, d_zc_sm_hdr);
      launch_k_tk_scan_0(dim3(1, 1), 256, 0, st, d_sm_hist, d_sm_ctrl, d_sm_cand_n_zc);
      launch_k_zero_u32(1, 256, 0, st, d_sm_hist, 4096);
      launch_k_tk_hist_hdr_1(dim3(8, 1), 256, 0, st, d_logits, d_sm_scratch, vocab, vocab,
                                                   d_sm_ctrl, d_sm_hist, d_zc_sm_hdr);
      launch_k_tk_scan_1(dim3(1, 1), 256, 0, st, d_sm_hist, d_sm_ctrl, d_sm_cand_n_zc);
      launch_k_tk_collect_hdr(dim3(8, 1), 256, 0, st, d_logits, d_sm_scratch, vocab, vocab,
                                                   d_sm_ctrl, d_sm_cand_ids_zc,
                                                   d_sm_cand_vals_zc, d_sm_cand_n_zc,
                                                   SMS_TCAP, d_zc_sm_hdr);
    };
    kv_prepare(mtp_pos, mtp_pos + 1);
    // Full-vocabulary and Q2 drafts can apply global-id corrections.
    // A plain QDV1 table has no block map and keeps its original policy.
    const bool correct = !use_dv || q2_blocks;
    p_zc_sm_hdr[0] = correct ? sm_nb : 0;
    p_zc_sm_hdr[1] = correct ? sm_nh : 0;
    p_zc_sm_hdr[2] = k;
    int rb;
    memcpy(&rb, &sm_repeat, 4);
    p_zc_sm_hdr[3] = rb;
    I32Set iset{{d_mpos, d_mtok}, {mtp_pos, tok}, 2};
    launch_k_set_i32(1, 1, 1, 32, 0, iset, g_str);
    if (mg_samp_state_[gk] == 2) {
      xf16_src = nullptr;
      CK(hipGraphLaunch(mg_samp_exec_[gk], g_str));
      xf16_src = nullptr;
    } else if (mg_samp_state_[gk] == 1) {
      hipStream_t cap = nullptr;
      bool ok = hipStreamCreate(&cap) == hipSuccess;
      if (ok) {
        hipStream_t save = g_str;
        g_str = cap;
        g_kprof_mute = true;
        xf16_src = nullptr;
        if (hipStreamBeginCapture(cap, hipStreamCaptureModeGlobal) == hipSuccess) {
          mtp_step_body(tap, true, use_dv);
          enq_samp_tail(cap);
          hipGraph_t gr = nullptr;
          if (hipStreamEndCapture(cap, &gr) == hipSuccess && gr) {
            ok = hipGraphInstantiate(&mg_samp_exec_[gk], gr, nullptr, nullptr, 0) ==
                 hipSuccess;
            (void)hipGraphDestroy(gr);
          } else {
            ok = false;
          }
        } else {
          ok = false;
        }
        g_kprof_mute = false;
        g_str = save;
        xf16_src = nullptr;
        (void)hipStreamDestroy(cap);
      }
      if (ok) {
        mg_samp_state_[gk] = 2;
        fprintf(stderr, "mtp samp graph captured (slot %d, tap=%s, dv=%d)\n", bound_,
                gk ? "mR" : "R", use_dv ? n_dv : 0);
        CK(hipGraphLaunch(mg_samp_exec_[gk], g_str));
        xf16_src = nullptr;
      } else {
        mg_samp_state_[gk] = -1;
        fprintf(stderr, "mtp samp graph: capture failed (slot %d, tap=%s)\n",
                bound_, gk ? "mR" : "R");
        mtp_step_body(tap, false, use_dv);
        enq_samp_tail(g_str);
      }
    } else {
      mtp_step_body(tap, false, use_dv);
      enq_samp_tail(g_str);
      mg_samp_state_[gk] = 1;
    }
    CK(hipStreamSynchronize(g_str));
    mtp_pos++;
    const int cn = *(volatile const int*)p_sm_cand_n_zc;
    if (cn < k || cn > SMS_TCAP) return 0;
    const int* ids = p_sm_cand_ids_zc;
    const float* vals = p_sm_cand_vals_zc;
    sms_ord_.resize((size_t)cn);
    for (int j = 0; j < cn; j++) sms_ord_[j] = j;
    std::sort(sms_ord_.begin(), sms_ord_.end(), [&](int a, int b) {
      if (vals[a] != vals[b]) return vals[a] > vals[b];
      return ids[a] < ids[b];
    });
    for (int j = 0; j < k; j++) {
      const int rid = ids[sms_ord_[j]];
      out_ids[j] = (use_dv && q2_dv_on) ? p_q2_out_ids[rid] : (use_dv ? h_dv_ids[rid] : rid);
      out_vals[j] = vals[sms_ord_[j]];
    }
    return 1;
  }

  // ---- batch ingest: build MTP KV over a token range (prompt/accepted) ----
  // Row j takes (tap[j] = trunk h_{base+j}, toks[j] = t_{base+j+1}) at MTP
  // position base+j. No mixer/lm_head: only the layer state (KV) is built.
  void mtp_input_b(const float* taps, int P) {
    const int d = g_cfg.d;
    embed_rows(wview(ckpt.at("embed_tokens.weight")), d_tokarr, P, d_eb, d);
    launch_k_rmsnorm_zc_grouped_v1(P, 1, 1, 1024, 0, d_eb, d_mnorm_e, d_eb, d, g_cfg.norm_eps, 1, nullptr, g_str);
    gemm(wview(ckpt.at("mtp.fc_embedding.weight")), d_eb, d_qnb, P);
    launch_k_rmsnorm_zc_grouped_v1(4 * P, 1, 1, 1024, 0, taps, d_mnorm_h, d_mRhatb, d, g_cfg.norm_eps, 4, nullptr, g_str);
    // Branch-batched: d_mRhatb/d_mRb rows are [p*4+b], so fc_hidden runs as
    // one R=4P-row pass (chunked <=8-row direct reads for spec-depth R, a
    // single LT gemm past that) instead of 4 full passes + 4 row copies.
    const WView& hw = wview(ckpt.at("mtp.fc_hidden.weight"));
    const int R = 4 * P;
    bool done = false;
    if (R <= 32) {
      done = true;
      for (int off = 0; off < R && done; off += 8)
        done = gemv_multi_q4cp(hw, d_mRhatb + (size_t)off * d,
                               d_mRb + (size_t)off * d,
                               std::min(8, R - off), d);
    }
    if (!done) {
      // d_xbf16b overflows past P > 0.6*BP, so convert into the
      // rb-wide d_xbf16 ourselves (mtp_gr_read_b pattern).
      uint64_t tot = (uint64_t)R * d;
      launch_k_f32_to_bf16_v4((unsigned)((tot / 4 + 255) / 256), 1, 1, 256, 0, d_mRhatb, d_xbf16, d, R, d, nullptr, g_str);
      gemm(hw, d_mRhatb, d_mRb, R, d, d_xbf16);
      if (xf16_src == d_xb) xf16_src = nullptr;  // d_xbf16 clobbered
    }
    launch_k_acc_broadcast4((unsigned)(((size_t)P * d + 255) / 256), 1, 1, 256, 0, d_qnb, d_mRb, d, g_str);
  }

  void mtp_gr_read_b(const std::string& prefix, int P) {
    char buf[128];
    const int d = g_cfg.d, rb = g_cfg.rb(), gr = g_cfg.gr_rank;
    float* hw = ensure_hcnorm(prefix);
    launch_k_rmsnorm_zc_grouped_v1(4 * P, 1, 1, 1024, 0, d_mRb, hw, d_mRhatb, d, g_cfg.norm_eps, 4, nullptr, g_str);
    uint64_t tot = (uint64_t)P * rb;
    launch_k_f32_to_bf16_v4((unsigned)((tot / 4 + 255) / 256), 1, 1, 256, 0, d_mRhatb, d_xbf16, rb, P, rb, nullptr, g_str);
    snprintf(buf, sizeof buf, "%s.input_mix_weight_down.weight", prefix.c_str());
    gemm(wview(ckpt.at(buf)), d_mRhatb, d_t320b, P, 0, d_xbf16);
    launch_k_silu_scale((P * gr + 255) / 256, 1, 1, 256, 0, d_t320b, 0.25f, P * gr, g_str);
    snprintf(buf, sizeof buf, "%s.input_mix_weight_up.weight", prefix.c_str());
    gemm(wview(ckpt.at(buf)), d_t320b, d_Gb, P);
    launch_k_sigmoid_inplace((unsigned)(((size_t)P * rb + 255) / 256), 1, 1, 256, 0, d_Gb, P * rb, g_str);
    launch_k_gr_combine_b_v2((P * d + 255) / 256, 1, 1, 256, 0, d_Gb, d_mRhatb, d_xb, d, g_cfg.branches, P, nullptr, g_str);
    if (xf16_src == d_xb) xf16_src = nullptr;
  }
  void mtp_gr_write_b(const std::string& prefix, int P) {
    char buf[128];
    const int d = g_cfg.d, rb = g_cfg.rb();
    snprintf(buf, sizeof buf, "%s.block_inject_weight.weight", prefix.c_str());
    uint64_t tot = (uint64_t)P * rb;
    launch_k_f32_to_bf16_v4((unsigned)((tot / 4 + 255) / 256), 1, 1, 256, 0, d_mRhatb, d_xbf16, rb, P, rb, nullptr, g_str);
    gemm(wview(ckpt.at(buf)), d_mRhatb, d_w4b, P, 0, d_xbf16);
    launch_k_gr_write_b((P * d + 255) / 256, 1, 1, 256, 0, d_w4b, d_mRb, d_yb, d, g_cfg.branches, P, g_str);
  }

  void mtp_gr_read_d(const std::string& prefix, int P) {
    char buf[128];
    const int d = g_cfg.d, rb = g_cfg.rb(), gr = g_cfg.gr_rank;
    float* hw = ensure_hcnorm(prefix);
    launch_k_rmsnorm_zc_grouped_v1(4 * P, 1, 1, 1024, 0, d_mRb, hw, d_mRhatb, d, g_cfg.norm_eps, 4, nullptr, g_str);
    snprintf(buf, sizeof buf, "%s.input_mix_weight_down.weight",
             prefix.c_str());
    gemm(wview(ckpt.at(buf)), d_mRhatb, d_t320b, P);
    launch_k_silu_scale((P * gr + 255) / 256, 1, 1, 256, 0, d_t320b, 0.25f, P * gr, g_str);
    snprintf(buf, sizeof buf, "%s.input_mix_weight_up.weight", prefix.c_str());
    gemm(wview(ckpt.at(buf)), d_t320b, d_Gb, P);
    launch_k_sigmoid_inplace((unsigned)(((size_t)P * rb + 255) / 256), 1, 1, 256, 0, d_Gb, P * rb, g_str);
    launch_k_gr_combine_b_v2((P * d + 255) / 256, 1, 1, 256, 0, d_Gb, d_mRhatb, d_xb, d, g_cfg.branches, P, nullptr, g_str);
    if (xf16_src == d_xb) xf16_src = nullptr;  // d_xb clobbered
  }
  void mtp_gr_write_d(const std::string& prefix, int P) {
    char buf[128];
    snprintf(buf, sizeof buf, "%s.block_inject_weight.weight", prefix.c_str());
    gemm(wview(ckpt.at(buf)), d_mRhatb, d_w4b, P);
    launch_k_gr_write_b((P * g_cfg.d + 255) / 256, 1, 1, 256, 0, d_w4b, d_mRb, d_yb, g_cfg.d, g_cfg.branches, P, g_str);
  }

  // One-time gate: every gemm on the batched path must land on the fp32
  // multi-row gemv, whose per-row results must be bit-identical to the
  // serial single-row gemv. Established for q4cp (k_q4cp_gemv_mr shares the
  // v3 fma order and reduction tree), q8g64 (same per-row math in
  // k_q8g64_gemv_mr) and ht/q6g64 (ktest 1h locks gemv_multi row invariance
  // for P=1..48 on the full production shape family). q8g32/bf16 multi-row
  // kernels are NOT proven against their serial gemv -> keep the serial
  // per-slot burst for those.
  bool mtp_draft_batch_ok() {
    if (dr_ok_ >= 0) return dr_ok_ > 0;
    bool ok = !qsa_dense && draft_vocab <= 0 && !getenv("QWENOX_NO_GEMVMR") &&
              gemvmr_maxp() >= 8;
    const char* wts[] = {
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    };
    auto dr_dtype_ok = [](uint32_t dt) {
      return dt == 0 || dt == 5 || dt == 7 || dt == 8 || dt == 16 || dt == 24 || dt == 25 ||
             dt == 26 || dt == 27;
    };
    for (const char* w : wts)
      if (ok && !dr_dtype_ok(wview(ckpt.at(w)).dtype)) ok = false;
    if (ok && !dr_dtype_ok((dlm_on ? w_dlm : wview(ckpt.at("lm_head.weight"))).dtype))
      ok = false;
    dr_ok_ = ok ? 1 : 0;
    return ok;
  }
  int dr_ok_ = -1;
  // Would this worker join the draft rendezvous for this request? The
  // membership count (DrActive/DrLoop) and the submit checks must use this
  // one predicate, else the all-arrived trigger stalls to the timeout.
  bool dr_worker_ok() {
    return dr_pool_fn && mtp_draft_batch_ok() && !mrope_active_;
  }

  // Run one draft round for n slots as a per-step batch. segs[i]: slot s_i
  // drafts g_i tokens from (slot_d_R(s_i), tok0_i). Step j batches the
  // members {i : g_i > j} through the P-row buffers; the QSA q/k/v/o
  // projections run batched (row-invariant gemv_multi), the QSA mid-section
  // (indexer, rope, KV store, flash, gate) and MoE run serially per member
  // on its own slot state via the slot accessors (no bind).
  // Every kernel is per-row identical to the serial mtp_step chain, so the
  // drafts -- and therefore the accept stats -- match the serial burst bit
  // for bit. Guards run before any GPU work; a refusal (false) leaves every
  // slot untouched and the callers fall back to their serial bursts.
  // Defer post-verify MTP ingest into this slot's private staging buffer so the
  // next mtp_draft_batch executes one cross-slot batched ingest (1x weight read
  // of fc_embedding/fc_hidden/attn_hc/index_qk/k_proj/v_proj instead of B serial
  // passes). Opt-out: QWENOX_MTP_INGEST_BATCH=0.
  void defer_or_mtp_ingest(const float* taps, const int* toks, int d, int base, bool can_defer) {
    static const bool batch_ing = !env_zero("QWENOX_MTP_INGEST_BATCH");
    static const bool kvo_ok = !getenv("QWENOX_MTP_INGEST_FULL") &&
                               !env_zero("QWENOX_MTP_KVO_QSA") &&
                               !env_zero("QWENOX_MTP_KVO_REST");
    if (can_defer && batch_ing && kvo_ok && d > 0 && d <= 8 && d_mtap_pend && kv_paged &&
        !mtp_kv_fp32 && chunk_cuts_.empty() && dr_worker_ok() && !ws_lent_ &&
        (vseg_active_fn ? vseg_active_fn() > 1 : false)) {
      CK(hipMemcpyAsync(d_mtap_pend, taps, (size_t)d * g_cfg.rb() * 4,
                        hipMemcpyDeviceToDevice, g_str));
      mtp_ing_p_ = d;
      mtp_ing_base_ = base;
      for (int i = 0; i < d; i++) mtp_ing_toks_[(size_t)i] = toks[i];
      return;
    }
    std::vector<int> mtoks(toks, toks + d);
    mtp_ingest_b(taps, mtoks, d, base);
  }
  void flush_pending_mtp_ingest() {
    if (mtp_ing_p_ <= 0) return;
    const int d = mtp_ing_p_, base = mtp_ing_base_;
    mtp_ing_p_ = 0;
    std::vector<int> mtoks(mtp_ing_toks_.begin(), mtp_ing_toks_.begin() + d);
    mtp_ingest_b(d_mtap_pend, mtoks, d, base);
  }
  // Batched KV-only MTP ingest for all slots with pending post-verify commits
  // right before step 0 of mtp_draft_batch. Every projection runs once over all
  // R = sum(P_i) rows (row-invariant gemm); per-slot indexer/KV writes advance
  // each slot's own pool pages and mtp_pos.
  void mtp_ingest_vseg(const DrSeg* segs, int n) {
    int isl[8], ip[8], ib[8], ir0[8], ni = 0, R = 0;
    for (int i = 0; i < n; i++) {
      const int s = segs[i].slot;
      const int p = slot_mtp_ing_p_(s);
      if (p > 0) {
        isl[ni] = s;
        ip[ni] = p;
        ib[ni] = slot_mtp_ing_base_(s);
        ir0[ni] = R;
        R += p;
        ni++;
      }
    }
    if (ni == 0) return;
    if (R > maxbatch || R > 48 || !kv_paged || mtp_kv_fp32) {
      const int sv = bound_;
      for (int m = 0; m < ni; m++) {
        bind(isl[m]);
        flush_pending_mtp_ingest();
      }
      bind(sv);
      return;
    }
    const int rb = g_cfg.rb();
    int htoks[64];
    for (int m = 0; m < ni; m++) {
      const int s = isl[m], P_s = ip[m], base_s = ib[m], r0 = ir0[m];
      kv_prepare_seq(slot_kv_seq(s), slot_d_ptab(s), base_s, base_s + P_s);
      CK(hipMemcpyAsync(d_mtap + (size_t)r0 * rb, slot_d_mtap_pend(s),
                        (size_t)P_s * rb * 4, hipMemcpyDeviceToDevice, g_str));
      const auto& tk = slot_mtp_ing_toks_(s);
      for (int j = 0; j < P_s; j++) htoks[r0 + j] = tk[(size_t)j];
    }
    CK(hipMemcpyAsync(d_tokarr, htoks, (size_t)R * 4, hipMemcpyHostToDevice, g_str));
    mtp_input_b(d_mtap, R);
    win_kick();
    xf16_src = nullptr;
    mtp_gr_read_b("mtp.layers.0.attn_hyper_connection", R);
    const char* pfx = "mtp.layers.0.self_attn";
    char buf[128];
    rope_tab_ensure_all(g_cfg.rope_theta, 64);
    if (!qsa_dense) {
      if (index_f32) {
        iproj_sgemm(d_miw, d_xb, d_iproj, R);
      } else {
        snprintf(buf, sizeof buf, "%s.indexer.index_qk_proj.weight", pfx);
        gemm(wview(ckpt.at(buf)), d_xb, d_iproj, R);
      }
    }
    snprintf(buf, sizeof buf, "%s.k_proj.weight", pfx);
    gemm(wview(ckpt.at(buf)), d_xb, d_kbb, R);
    snprintf(buf, sizeof buf, "%s.v_proj.weight", pfx);
    gemm(wview(ckpt.at(buf)), d_xb, d_vbb, R);
    snprintf(buf, sizeof buf, "%s.k_norm.weight", pfx);
    float* knw = ensure_norm256(buf);
    uint16_t* const mikh =
        d_ikh ? d_ikh + (size_t)(g_cfg.layers / 4) * ik_layer_blocks * 128 : nullptr;
    I32Set iset{};
    for (int m = 0; m < ni; m++) {
      const int s = isl[m], P_s = ip[m], base_s = ib[m], r0 = ir0[m];
      const int* pt = slot_d_ptab(s);
      ensure_rope_cs(base_s, P_s);
      if (!qsa_dense) {
        float* const ipr = d_iproj + (size_t)r0 * 512;
        float* const ir = slot_d_miraw(s);
        const int nb = (base_s + P_s) / 4, b0 = base_s / 4;
        if (index_q8()) {
          if (nb > b0)
            launch_k_index_pool(nb - b0, 128, 0, g_str, ipr, d_minorm + 128, nullptr,
                                g_cfg.norm_eps, g_cfg.rope_theta, base_s, ir, d_ropecs, pt,
                                nullptr, nullptr, 0, d_mik8, d_miks);
          launch_k_index_ring(min(P_s, 4), 128, 0, g_str, ipr, ir, P_s, base_s);
        } else {
          if (nb > b0)
            launch_k_index_pool(nb - b0, 128, 0, g_str, ipr, d_minorm + 128, d_mik,
                                g_cfg.norm_eps, g_cfg.rope_theta, base_s, ir, d_ropecs, pt,
                                nullptr, mikh);
          launch_k_index_ring(min(P_s, 4), 128, 0, g_str, ipr, ir, P_s, base_s);
        }
      }
      float* const kbs = d_kbb + (size_t)r0 * 512;
      const float* const vbs = d_vbb + (size_t)r0 * 512;
      launch_k_qsa_kprep_v1(2, P_s, 1, 256, 0, kbs, knw, kbs, nullptr, g_cfg.norm_eps, base_s,
                            d_ropecs, nullptr, g_str);
      if (mtp_kv_q8) {
        launch_k_store_kv_q8(P_s * 4, 1, 1, 128, 0, kbs, vbs, d_mkcq, d_mvcq, P_s, base_s, pt,
                             nullptr, g_str);
      } else if (mtp_kv_nvfp4) {
        launch_k_store_kv_nvfp4(P_s * 4, 1, 1, 128, 0, kbs, vbs, d_mkcn, d_mvcn, P_s, base_s, pt,
                                nullptr, g_str);
      } else if (mtp_kv_fp16) {
        auto* kc = reinterpret_cast<__half*>(d_mkcb);
        auto* vc = reinterpret_cast<__half*>(d_mvcb);
        launch_k_store_kv_fp16(P_s * 2, 1, 1, 256, 0, kbs, vbs, kc, vc, P_s, base_s, pt, nullptr,
                               nullptr, g_str);
      } else {
        kv_runs_seq(slot_kv_seq(s), base_s, base_s + P_s, KV_PAGE,
                    [&](int lr, size_t pr, int cnt) {
                      const size_t so = (size_t)(lr - base_s) * 512;
                      const unsigned g = (unsigned)(((size_t)cnt * 128 + 255) / 256);
                      launch_k_f32_to_bf16_v4(g, 1, 1, 256, 0, kbs + so, d_mkcb + pr * 512, 512,
                                              cnt, 512, nullptr, g_str);
                      launch_k_f32_to_bf16_v4(g, 1, 1, 256, 0, vbs + so, d_mvcb + pr * 512, 512,
                                              cnt, 512, nullptr, g_str);
                    });
      }
      slot_mtp_pos(s) = base_s + P_s;
      iset.p[iset.n] = slot_d_mpos(s);
      iset.v[iset.n++] = base_s + P_s;
      slot_mtp_ing_p_(s) = 0;
    }
    launch_k_set_i32(1, 1, 1, 32, 0, iset, g_str);
    xf16_src = nullptr;
  }

  bool mtp_draft_batch(const DrSeg* segs, int n) {
    if (!segs || n < 1 || n > 8 || n > maxbatch || ws_lent_) return false;
    if (!mtp_draft_batch_ok()) return false;
    int gmax = 0;
    bool need_greedy_ids = false;
    for (int i = 0; i < n; i++) {
      const int s = segs[i].slot;
      if (s < 0 || s >= nslots || segs[i].g < 1 || segs[i].g > 8 ||
          !segs[i].drafts)
        return false;
      if (slot_mrope_active_(s) || slot_mtp_tap_capture(s) ||
          slot_prog_total(s) > 0)
        return false;
      need_greedy_ids |= !segs[i].step;
      gmax = std::max(gmax, segs[i].g);
    }
    mtp_ingest_vseg(segs, n);
    if (!d_tokmat) DALLOC(&d_tokmat, 64 * sizeof(int));
    const int rb = g_cfg.branches * g_cfg.d;
    int lists[8][8];  // step j's member seg indices (submission order)
    int ln[8] = {};
    int gcur[8];      // steps each member still runs (a sampled member may stop early)
    int stok[8][8];   // sampled draws, host copy (lives until the final D2H)
    for (int i = 0; i < n; i++) gcur[i] = segs[i].g;
    for (int j = 0; j < gmax; j++) {
      int cur[8], prow[8], B = 0;
      if (j == 0) {
        for (int i = 0; i < n; i++) { cur[B] = i; prow[B] = -1; B++; }
      } else {
        for (int r = 0; r < ln[j - 1]; r++)
          if (gcur[lists[j - 1][r]] > j) {
            cur[B] = lists[j - 1][r];
            prow[B] = r;
            B++;
          }
      }
      if (B == 0) break;  // every member stopped
      for (int r = 0; r < B; r++) lists[j][r] = cur[r];
      ln[j] = B;
      // mtp_step's per-slot prologue: map the MTP KV row, upload the position
      for (int r = 0; r < B; r++) {
        const int s = segs[cur[r]].slot;
        const int mp = slot_mtp_pos(s);
        kv_prepare_seq(slot_kv_seq(s), slot_d_ptab(s), mp, mp + 1);
        CK(hipMemcpyAsync(slot_d_mpos(s), &mp, 4, hipMemcpyHostToDevice,
                          g_str));
      }
      // tokens: step 0 takes the committed token from the host; later steps
      // gather each member's own previous argmax out of the token matrix
      if (j == 0) {
        int t0[8];
        for (int r = 0; r < B; r++) t0[r] = segs[cur[r]].tok0;
        CK(hipMemcpyAsync(d_tokarr, t0, (size_t)B * 4, hipMemcpyHostToDevice,
                          g_str));
      } else {
        for (int r = 0; r < B; r++)
          CK(hipMemcpyAsync(d_tokarr + r, d_tokmat + (j - 1) * 8 + prow[r], 4,
                            hipMemcpyDeviceToDevice, g_str));
      }
      // taps: step 0 reads the trunk h (slot d_R), later steps the slot's
      // own draft R (scattered back to its home row at each step's end)
      for (int r = 0; r < B; r++) {
        const float* src = j == 0 ? slot_d_R(segs[cur[r]].slot)
                                  : slot_d_mR(segs[cur[r]].slot);
        CK(hipMemcpyAsync(d_mtap + (size_t)r * rb, src, (size_t)rb * 4,
                          hipMemcpyDeviceToDevice, g_str));
      }
      mtp_input_b(d_mtap, B);
      mtp_gr_read_d("mtp.layers.0.attn_hyper_connection", B);
      {
        const char* pfx = "mtp.layers.0.self_attn";
        char buf[128];
        snprintf(buf, sizeof buf, "%s.q_proj.weight", pfx);
        gemm(wview(ckpt.at(buf)), d_xb, d_qgb, B);
        snprintf(buf, sizeof buf, "%s.k_proj.weight", pfx);
        gemm(wview(ckpt.at(buf)), d_xb, d_kbb, B);
        snprintf(buf, sizeof buf, "%s.v_proj.weight", pfx);
        gemm(wview(ckpt.at(buf)), d_xb, d_vbb, B);
        if (!qsa_dense) {
          if (index_f32)
            iproj_sgemm(d_miw, d_xb, d_iproj, B);
          else {
            snprintf(buf, sizeof buf, "%s.indexer.index_qk_proj.weight", pfx);
            gemm(wview(ckpt.at(buf)), d_xb, d_iproj, B);
          }
        }
        for (int r = 0; r < B; r++)
          mtp_qsa_core_slot(segs[cur[r]].slot, r,
                            qsa_dense ? nullptr : (d_iproj + (size_t)r * 512));
        snprintf(buf, sizeof buf, "%s.o_proj.weight", pfx);
        gemm(wview(ckpt.at(buf)), d_attnb, d_yb, B);
      }
      mtp_gr_write_d("mtp.layers.0.attn_hyper_connection", B);
      mtp_gr_read_d("mtp.layers.0.mlp_hyper_connection", B);
      if (!mtp_moe_batch_ri(B)) {
        for (int r = 0; r < B; r++)
          mtp_moe(d_xb + (size_t)r * g_cfg.d, d_yb + (size_t)r * g_cfg.d);
      }
      mtp_gr_write_d("mtp.layers.0.mlp_hyper_connection", B);
      mtp_gr_read_d("mtp.hyper_connection_mixer", B);
      const int tk0 = segs[cur[0]].sms_topk;
      bool all_sp = tk0 > 0 && segs[cur[0]].step_sparse != nullptr;
      for (int r = 1; all_sp && r < B; r++)
        if (segs[cur[r]].sms_topk != tk0 || !segs[cur[r]].step_sparse) all_sp = false;
      bool any_dense_step = false;
      if (!all_sp) {
        for (int r = 0; r < B; r++)
          if (segs[cur[r]].step != nullptr) any_dense_step = true;
      }
      const bool use_q2 = q2_dv_on && n_dv > 0 && B <= 8 && !any_dense_step &&
                          (!all_sp || tk0 <= 2048);
      if (use_q2) {
        draft_q2_logits(d_xb, d_logits_b, B);
        if (need_greedy_ids)
          CK(hipMemcpyAsync(d_tokmat + j * 8, d_q2_amx, (size_t)B * 4,
                            hipMemcpyDeviceToDevice, g_str));
      } else {
        WView lm = dlm_on ? w_dlm : wview(ckpt.at("lm_head.weight"));
        gemm(lm, d_xb, d_logits_b, B);
        if (need_greedy_ids)
          argmax_rows(d_logits_b, g_cfg.vocab, B, d_amx_cand, d_tokmat + j * 8,
                      g_str);
      }
      for (int r = 0; r < B; r++) {
        const int s = segs[cur[r]].slot;
        CK(hipMemcpyAsync(slot_d_mR(s), d_mRb + (size_t)r * rb, (size_t)rb * 4,
                          hipMemcpyDeviceToDevice, g_str));
        slot_mtp_pos(s)++;
        // draft 1's indexer ring rows are truth; later steps pollute them
        if (j == 0)
          CK(hipMemcpyAsync(slot_d_mring_ckpt(s), slot_d_miraw(s), 512 * 4,
                            hipMemcpyDeviceToDevice, g_str));
      }
      // C7: sampled members draw on the host from their own row (same logits
      // as the serial mtp_step: row-invariant kernels), then the draw replaces
      // the argmax in the token matrix that step j+1 gathers from.
      // Batched sparse fast path: when all B members share the same top_k and
      // have no bias/penalties, run ONE sms_topk_rows(..., rows=B) + 1 sync +
      // 1 H2D instead of B serial syncs (100% bit-identical).
      bool did_batch_samp = false;
      if (all_sp) {
        if ((int)sms_out_ids.size() < B * tk0) {
          sms_out_ids.resize((size_t)B * tk0);
          sms_out_vals.resize((size_t)B * tk0);
        }
        sm_nb = 0;
        sm_nh = 0;
        sm_repeat = 1.0f;
        const int sp_stride = use_q2 ? 2048 : g_cfg.vocab;
        if (sms_topk_rows(d_logits_b, sp_stride, B, tk0, false,
                          sms_out_ids.data(), sms_out_vals.data())) {
          if (use_q2) {
            for (int r = 0; r < B; r++) {
              const int* mrow = p_q2_out_ids + (size_t)r * 2048;
              int* irow = sms_out_ids.data() + (size_t)r * tk0;
              for (int ii = 0; ii < tk0; ii++) irow[ii] = mrow[irow[ii]];
            }
          }
          for (int r = 0; r < B; r++) {
            if (!(*segs[cur[r]].step_sparse)(j, r, stok[j][r]))
              gcur[cur[r]] = j + 1;
          }
          CK(hipMemcpyAsync(d_tokmat + j * 8, stok[j], (size_t)B * 4,
                            hipMemcpyHostToDevice, g_str));
          did_batch_samp = true;
        } else if (use_q2) {
          // Rare candidate overflow on compact Q2 logits: materialize full lm_head for dense fallback.
          WView lm = dlm_on ? w_dlm : wview(ckpt.at("lm_head.weight"));
          gemm(lm, d_xb, d_logits_b, B);
        }
      }
      if (!did_batch_samp) {
        for (int r = 0; r < B; r++) {
          const DrSeg& sg = segs[cur[r]];
          if (!sg.step) continue;
          if (!(*sg.step)(j, d_logits_b + (size_t)r * g_cfg.vocab, stok[j][r]))
            gcur[cur[r]] = j + 1;
          CK(hipMemcpyAsync(d_tokmat + j * 8 + r, &stok[j][r], 4, hipMemcpyHostToDevice,
                            g_str));
        }
      }
    }
    // Each sampled callback already stored its token in the worker's draft array.
    if (!need_greedy_ids) return true;
    int host[64];
    CK(hipMemcpy(host, d_tokmat, sizeof host, hipMemcpyDeviceToHost));
    for (int j = 0; j < gmax; j++)
      for (int r = 0; r < ln[j]; r++)
        segs[lists[j][r]].drafts[j] = host[j * 8 + r];
    return true;
  }

  // Fast paths may finish index selection early. They must still return to
  // mtp_qsa_b for the K/V projections and stores, including KV-only ingest.
  void mtp_index_b(int P, int base, bool kv_only) {
    const char* pfx = "mtp.layers.0.self_attn";
    char buf[128];
    if (qsa_dense) {
      for (auto& cs : chunk_cuts_)
        if (cs.abs > 0 && cs.abs - 1 >= base && cs.abs - 1 <= base + P)
          cs.mtp_hit = true;
    } else {
      if (index_f32) {
        iproj_sgemm(d_miw, d_xb, d_iproj, P);
      } else {
        snprintf(buf, sizeof buf, "%s.indexer.index_qk_proj.weight", pfx);
        gemm(wview(ckpt.at(buf)), d_xb, d_iproj, P);
      }
      if (index_q8()) {
        if (!kv_only)
          launch_k_index_q(dim3(P, 4), 128, 0, g_str, d_iproj, d_minorm, nullptr, P,
                           g_cfg.norm_eps, g_cfg.rope_theta, nullptr, base, d_ropecs,
                           nullptr, nullptr, nullptr, d_iq8, d_iqs);
        int nb = (base + P) / 4, b0 = base / 4;
        if (nb > b0)
          launch_k_index_pool(nb - b0, 128, 0, g_str, d_iproj, d_minorm + 128, nullptr,
                              g_cfg.norm_eps, g_cfg.rope_theta, base, d_miraw,
                              d_ropecs, kvpt(), nullptr, nullptr, 0, d_mik8, d_miks);
        for (auto& cs : chunk_cuts_) {
          if (cs.abs > 0 && cs.d_cmiraw && cs.abs - 1 >= base && cs.abs - 1 <= base + P) {
            launch_k_cut_copy_f32x4(2, 256, 0, g_str, (float4*)cs.d_cmiraw,
                                    (const float4*)d_miraw, 128);
            const int rr = cs.abs - 1 - base;
            if (rr > 0)
              launch_k_index_ring(min(rr, 4), 128, 0, g_str, d_iproj, cs.d_cmiraw, rr, base);
            cs.mtp_hit = true;
          }
        }
        launch_k_index_ring(min(P, 4), 128, 0, g_str, d_iproj, d_miraw, P, base);
        const int a0 = std::max(g_index_first, base);
        const int total_count = base + P - a0;
        if (!kv_only && total_count > 0 && nb > 0) {
          const int8_t* const qa8 = d_iq8 + (size_t)(a0 - base) * 512;
          const float* const qas = d_iqs + (size_t)(a0 - base) * 4;
          int* const sela = d_iselected + (size_t)(a0 - base) * g_index_budget;
          bool done = false;
          if (total_count >= 32 && !ws_lent_) {
            const int8_t* sk8 = d_mik8;
            const float* sks = d_miks;
            if (kv_paged) {
              launch_k_ik_gather8((nb + 7) / 8, 256, 0, g_str, d_mik8, d_miks, d_ptab,
                                  d_ikg8, d_ikgs, nb);
              sk8 = d_ikg8;
              sks = d_ikgs;
            }
            done = run_index_wmma32_q8_fast(qa8, qas, sk8, sks, sela, nb, a0, total_count);
          }
          if (!done)
            run_index_vg_q8_chunked(qa8, qas, d_mik8, d_miks, sela, nb, a0, total_count,
                                    kv_paged ? d_ptab : nullptr);
        }
        return;
      }
      if (!kv_only)
        launch_k_index_q(dim3(P, 4), 128, 0, g_str, d_iproj, d_minorm, d_iq, P,
                         g_cfg.norm_eps, g_cfg.rope_theta, nullptr, base, d_ropecs,
                         nullptr, nullptr, d_iqh);
      uint16_t* const mikh =
          d_ikh ? d_ikh + (size_t)(g_cfg.layers / 4) * ik_layer_blocks * 128
                : nullptr;
      int nb = (base + P) / 4, b0 = base / 4;
      if (nb > b0)
        launch_k_index_pool(nb - b0, 128, 0, g_str, d_iproj, d_minorm + 128, d_mik,
                                                 g_cfg.norm_eps,
                                                 g_cfg.rope_theta, base, d_miraw,
                                                 d_ropecs, kvpt(), nullptr, mikh);
      for (auto& cs : chunk_cuts_) {
        if (cs.abs > 0 && cs.d_cmiraw && cs.abs - 1 >= base && cs.abs - 1 <= base + P) {
          // in-pass cut: MTP lockstep at the cut = rows [0, cut-1) ingested
          launch_k_cut_copy_f32x4(2, 256, 0, g_str, (float4*)cs.d_cmiraw,
                                                 (const float4*)d_miraw, 128);
          const int rr = cs.abs - 1 - base;
          if (rr > 0)
            launch_k_index_ring(min(rr, 4), 128, 0, g_str, d_iproj, cs.d_cmiraw, rr, base);
          cs.mtp_hit = true;
        }
      }
      launch_k_index_ring(min(P, 4), 128, 0, g_str, d_iproj, d_miraw, P, base);
      // paged: gather the keys contiguous for the scores (as trunk qsa_b)
      const float* skeys = d_mik;
      const uint16_t* skeys16 = mikh;
      if (!kv_only && kv_paged && nb > 0 && std::max(g_index_first, base) < base + P) {
        launch_k_ik_gather(nb, 128, 0, g_str, d_mik, d_ptab, d_ikg, nb);
        skeys = d_ikg;
        if (mikh) {
          launch_k_ik_gather16(nb, 128, 0, g_str, mikh, d_ptab, d_ikgh, nb);
          skeys16 = d_ikgh;
        }
      }
      const float one = 1.f, zero = 0.f;
      const int a0 = std::max(g_index_first, base);
      static const bool mtp_sgemm_early = getenv("QWENOX_MTP_INDEX_SGEMM") != nullptr;
      if (!kv_only && !mtp_sgemm_early &&
          run_index_wmma32_fast(d_iqh + (size_t)(a0 - base) * 512, skeys16,
                                d_iselected + (size_t)(a0 - base) * g_index_budget,
                                nb, a0, base + P - a0)) {
        return;
      }
      const int grid =
          g_index_first + (a0 - g_index_first + INDEX_BATCH - 1) / INDEX_BATCH * INDEX_BATCH;
      for (int first = kv_only ? base + P : a0; first < base + P;) {
        int nxt = first < grid ? min(grid, base + P)
                               : min(first + INDEX_BATCH, base + P);
        int count = nxt - first;
        // Same fused tiled scores + select as the trunk qsa_b path (the MTP
        // sgemm alone was ~0.23 s per 32K prompt, the tiled kernel ~0.03 s).
        // Only the MTP draft path sees these selections.
        // QWENOX_MTP_INDEX_SGEMM=1 keeps the old sgemm + index_select.
        static const bool mtp_sgemm = getenv("QWENOX_MTP_INDEX_SGEMM") != nullptr;
        if (index_fused2 && !mtp_sgemm && count >= 16 &&
            getenv("QWENOX_INDEX_OLDSEL") == nullptr) {
          int* const selrow = d_iselected + (size_t)(first - base) * g_index_budget;
          if (index_f16()) {
            uint16_t* const sc16 = (uint16_t*)d_iscores;
            launch_k_index_scores_wmma16_false(index_wmma16_grid(nb, count), 256, 0, g_str, d_iqh + (size_t)(first - base) * 512, skeys16, sc16, nb,
                    count, first);
            if ((first + count) / 4 <= 8192)
              launch_k_index_select_rs_true___half(count, 256, 0, g_str, (const __half*)sc16, nb, selrow, first);
            else
              launch_k_index_select_2p_half(count, 256, 0, g_str, (const __half*)sc16, nb, selrow, first);
            first = nxt;
            continue;
          }
          if (index_score64)
            launch_k_index_scores_t64(index_t64_grid(nb, count), 256, 0, g_str, d_iq + (size_t)(first - base) * 512, skeys, d_iscores, nb, count, first);
          else
            launch_k_index_scores_tiled(dim3((nb + 31) / 32, (count + 15) / 16), 256, 0, g_str, d_iq + (size_t)(first - base) * 512, skeys, d_iscores, nb, count, first);
          if ((first + count) / 4 <= 8192)
            launch_k_index_select_rs_true(count, 256, 0, g_str, d_iscores, nb, selrow, first);
          else if (index_sel2p)
            launch_k_index_select_2p(count, 256, 0, g_str, d_iscores, nb, selrow, first);
          else if (index_stream_select)
            launch_k_index_select_stream_true(count, 256, 0, g_str, d_iscores, nb, selrow, first);
          else
            index_select_rocprim<true>(d_iscores, nb, selrow, first, count);
          first = nxt;
          continue;
        }
        auto status = rocblas_sgemm(rbh, rocblas_operation_transpose,
                                    rocblas_operation_none, nb, count * 4, 128,
                                    &one, skeys, 128,
                                    d_iq + (size_t)(first - base) * 512, 128,
                                    &zero, d_iscores, nb);
        if (status != rocblas_status_success) {
          fprintf(stderr, "mtp indexer sgemm failed: %d\n", (int)status);
          exit(1);
        }
        index_select(d_iscores, nb, d_iselected + (size_t)(first - base) * g_index_budget,
                     first, count);
        first = nxt;
      }
    }
  }

  // Batch QSA for the MTP layer (mirrors qsa_b flash path).
  // kv_only (aggr 10-05): ingest needs only the persistent state this layer
  // leaves behind — indexer keys + raw ring and the K/V rows. The query path,
  // selection, flash, gate and o_proj outputs are never read by any ingest
  // caller, so they are skipped (identical KV -> identical drafts).
  void mtp_qsa_b(int P, int base, bool kv_only = false) {
    const char* pfx = "mtp.layers.0.self_attn";
    char buf[128];
    // Table-driven rope (M-RoPE requests carry their 3-row positions in the
    // table; text gets the same absolute-position table, bit-identical to
    // the inline fp64 path it replaces).
    rope_tab_ensure_all(g_cfg.rope_theta, 64);
    ensure_rope_cs(base, P);
    mtp_index_b(P, base, kv_only);
    if (!kv_only) {
      snprintf(buf, sizeof buf, "%s.q_proj.weight", pfx);
      gemm(wview(ckpt.at(buf)), d_xb, d_qgb, P);
    }
    snprintf(buf, sizeof buf, "%s.k_proj.weight", pfx);
    gemm(wview(ckpt.at(buf)), d_xb, d_kbb, P);
    snprintf(buf, sizeof buf, "%s.v_proj.weight", pfx);
    gemm(wview(ckpt.at(buf)), d_xb, d_vbb, P);
    snprintf(buf, sizeof buf, "%s.q_norm.weight", pfx);
    float* qnw = ensure_norm256(buf);
    snprintf(buf, sizeof buf, "%s.k_norm.weight", pfx);
    float* knw = ensure_norm256(buf);
    if (!kv_only)
      launch_k_qsa_qsplit_v3(g_cfg.qsa_hq, P, 1, 256, 0, d_qgb, qnw, d_qsb, d_gsb, 256, g_cfg.norm_eps, base, d_ropecs, g_str);
    launch_k_qsa_kprep_v1(2, P, 1, 256, 0, d_kbb, knw, d_kbb, nullptr, g_cfg.norm_eps, base, d_ropecs, nullptr, g_str);
    int dense_P = qsa_dense ? P : min(P, std::max(0, g_index_first - base));
    // rows [base, base+P) of pool layer nqsa: one copy / convert per
    // physically contiguous page run (a single one unpaged)
    if (mtp_kv_q8) {
      launch_k_store_kv_q8(P * 4, 1, 1, 128, 0, d_kbb, d_vbb, d_mkcq, d_mvcq, P, base, kvpt(), nullptr, g_str);
      if (!kv_only) qsa_flash_b(d_mkcq, d_mvcq, P, dense_P, base, nullptr, kvpt());
    } else if (mtp_kv_nvfp4) {
      launch_k_store_kv_nvfp4(P * 4, 1, 1, 128, 0, d_kbb, d_vbb, d_mkcn, d_mvcn, P, base, kvpt(), nullptr, g_str);
      if (!kv_only) qsa_flash_b(d_mkcn, d_mvcn, P, dense_P, base, nullptr, kvpt());
    } else if (mtp_kv_fp16) {
      auto* kc = reinterpret_cast<__half*>(d_mkcb);
      auto* vc = reinterpret_cast<__half*>(d_mvcb);
      launch_k_store_kv_fp16(P * 2, 1, 1, 256, 0, d_kbb, d_vbb, kc, vc, P, base, kvpt(), nullptr, nullptr, g_str);
      if (!kv_only) qsa_flash_b(kc, vc, P, dense_P, base, nullptr, kvpt());
    } else if (mtp_kv_fp32) {
      kv_rows_store(d_mkcf, d_kbb, base, P);
      kv_rows_store(d_mvcf, d_vbb, base, P);
      if (!kv_only) qsa_flash_b(d_mkcf, d_mvcf, P, dense_P, base, nullptr, kvpt());
    } else {
      kv_runs(base, base + P, KV_PAGE, [&](int lr, size_t pr, int n) {
        const size_t so = (size_t)(lr - base) * 512;
        const unsigned g = (unsigned)(((size_t)n * 128 + 255) / 256);
        launch_k_f32_to_bf16_v4(g, 1, 1, 256, 0, d_kbb + so, d_mkcb + pr * 512, 512, n, 512, nullptr, g_str);
        launch_k_f32_to_bf16_v4(g, 1, 1, 256, 0, d_vbb + so, d_mvcb + pr * 512, 512, n, 512, nullptr, g_str);
      });
      if (!kv_only) qsa_flash_b(d_mkcb, d_mvcb, P, dense_P, base, nullptr, kvpt());
    }
    if (kv_only) return;
    const int qq = g_cfg.qsa_q();
    launch_k_sigmoid_gate((P * qq + 255) / 256, 1, 1, 256, 0, d_attnb, d_gsb, d_attnb, P * qq, g_str);
    snprintf(buf, sizeof buf, "%s.o_proj.weight", pfx);
    gemm(wview(ckpt.at(buf)), d_attnb, d_yb, P);
  }

  // Batch MoE for the MTP layer: default deterministic packed path only
  // (mtp_init refuses non-default MoE flags).
  void mtp_moe_b(int P) {
    const char* pfx = "mtp.layers.0.mlp";
    char buf[128];
    snprintf(buf, sizeof buf, "%s.gate.weight", pfx);
    gemm(wview(ckpt.at(buf)), d_xb, d_routerb, P);
    int k = g_cfg.topk, E = g_cfg.experts, npairs = P * k;
    router_topk_b(P, k);
    if (gg_mtp_on()) {  // GGUF sidecar experts; overwrites d_moeaccb
      moe_gguf(g_ggx_mtp, d_xb, d_topidsb, d_topwb, d_moeaccb, P);
      mtp_moe_b_shared(P);
      return;
    }
    snprintf(buf, sizeof buf, "%s.experts.gate_up_proj.weight", pfx);
    const Tensor& gu_t = ckpt.at(buf);
    WView gu = wview(gu_t);
    snprintf(buf, sizeof buf, "%s.experts.down_proj.weight", pfx);
    const Tensor& dn_t = ckpt.at(buf);
    WView dn = wview(dn_t);
    if (is_ht_dtype(gu.dtype)) {
      const int d = g_cfg.d, mid = g_cfg.moe_mid;
      const int gu_m = ht_moe_mode(gu), dn_m = ht_moe_mode(dn);
      moe_routing.run(d_topidsb, d_topwb, d_tokidx, d_pweight, d_eoff, d_pairids, P, k, E);
      launch_k_moe_tiles(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, E, 8);
      const int max_tiles = std::min(npairs, (npairs + 7) / 8 + E);
      v2_rot(d_xb, d, d_eyb, d, gu.suh, nullptr, d, P);
      launch_k_ht4r_moe_gu_grp(max_tiles, gu.data, gu.svh, d_eyb, d_tokidx, d_moetiles,
                               d_moentiles, (float*)d_guvb, d, mid, g_str, gu_m, 8);
      launch_k_ht4r_mid_rot_grp(max_tiles, (const float*)d_guvb, dn.suh, d_moetiles, d_moentiles,
                                d_hidb, mid, g_str);
      launch_k_ht4r_moe_dn_grp(max_tiles, dn.data, dn.svh, d_hidb, d_pweight, d_moetiles,
                               d_moentiles, (float*)d_guvb, d, mid, g_str, dn_m, 8);
      launch_k_ht4r_reduce_f32((const float*)d_guvb, d_pairids, nullptr, nullptr, d_moeaccb,
                               P, d, k, g_str);
      mtp_moe_b_shared(P);
      return;
    }
    if (P > moe_naive_max && moe_q4w_run(gu, dn, d_xb, d_topidsb, d_topwb, d_moeaccb, P)) {
      mtp_moe_b_shared(P);
      return;
    }
    CK(hipMemsetAsync(d_moeaccb, 0, (size_t)P * g_cfg.d * 4, g_str));
    moe_routing.run(d_topidsb, d_topwb, d_tokidx, d_pweight, d_eoff, d_pairids,
                    P, k, E);
    int tasks = (npairs + 63) / 64 + E;
    launch_k_moe_tiles(1, 512, 0, g_str, d_eoff, d_moetiles, d_moentiles, E, 64);
    launch_k_f32_to_bf16_v4((unsigned)(((size_t)P * g_cfg.d / 4 + 255) / 256), 1, 1, 256, 0, d_xb, d_xbf16, g_cfg.d, P, g_cfg.d, nullptr, g_str);
    launch_k_moe_w4_up_true_true(dim3(g_cfg.moe_mid / MOE_CT, tasks), 256, 0, g_str, gu.data + 64, gu.data + 64 + gu.rows * gu.cols / 2,
        (const float*)gu.data, d_xb, d_tokidx, d_eoff, nullptr,
        2 * g_cfg.moe_mid, gu.cols, g_cfg.moe_mid, gu.scale_stride, d_moetiles,
        d_moentiles, d_xbf16, (uint16_t*)d_hidb);
    launch_k_moe_w4_down_false_true_true(dim3(g_cfg.d / FD_CT_DN, tasks), 256, 0, g_str, dn.data + 64, dn.data + 64 + dn.rows * dn.cols / 2,
        (const float*)dn.data, nullptr, d_tokidx, d_pweight, d_eoff, d_guvb,
        g_cfg.d, dn.cols, dn.scale_stride, d_moetiles, d_moentiles,
        (const uint16_t*)d_hidb);
    if (k == 10 && !moe_reduce_old)
      launch_k_moe_reduce_fast_10(dim3((g_cfg.d + 255) / 256, P), 256, 0, g_str, d_guvb, d_pairids, d_moeaccb, P, g_cfg.d);
    else
      launch_k_moe_reduce((P * g_cfg.d + 255) / 256, 256, 0, g_str, d_guvb, d_pairids, d_moeaccb, P, k, g_cfg.d);
    mtp_moe_b_shared(P);
  }
  // shared expert + gate into d_moeaccb, then d_yb = d_moeaccb
  void mtp_moe_b_shared(int P) {
    const char* pfx = "mtp.layers.0.mlp";
    const int smid = g_cfg.shexp_mid;
    char buf[128];
    {
      char ub[128];
      snprintf(buf, sizeof buf, "%s.shared_expert.gate_proj.weight", pfx);
      snprintf(ub, sizeof ub, "%s.shared_expert.up_proj.weight", pfx);
      se_gate_up(buf, ub, d_xb, d_guvb, d_guvb + (size_t)P * smid, P, false);
    }
    launch_k_silu_mul((P * smid + 255) / 256, 1, 1, 256, 0, d_guvb, d_guvb + (size_t)P * smid, d_hidb, P * smid, g_str);
    snprintf(buf, sizeof buf, "%s.shared_expert.down_proj.weight", pfx);
    gemm(wview(ckpt.at(buf)), d_hidb, d_eyb, P);
    snprintf(buf, sizeof buf, "%s.shared_expert_gate.weight", pfx);
    gemm(wview(ckpt.at(buf)), d_xb, d_sgb, P);
    launch_k_axpy_sg((P * g_cfg.d + 255) / 256, 1, 1, 256, 0, d_moeaccb, d_eyb, d_sgb, g_cfg.d, P * g_cfg.d, g_str);
    CK(hipMemcpyAsync(d_yb, d_moeaccb, (size_t)P * g_cfg.d * 4,
                      hipMemcpyDeviceToDevice, g_str));
  }

  void mtp_ingest_b(const float* taps, const std::vector<int>& toks, int P,
                    int base) {
    if (P < 1) return;
    kv_prepare(base, base + P);  // B0: MTP rows live in the shared pool
    CK(hipMemcpyAsync(d_tokarr, toks.data(), P * 4, hipMemcpyHostToDevice,
                      g_str));
    mtp_input_b(taps, P);
    win_kick();
    xf16_src = nullptr;
    mtp_gr_read_b("mtp.layers.0.attn_hyper_connection", P);
    // aggr 10-05: ingest = KV/indexer build only (see mtp_qsa_b kv_only). The
    // attention output, the MLP-site HC and the MoE of ingested rows were
    // never consumed (~80% of a 16K prompt's 425 ms MTP ingest).
    // QWENOX_MTP_INGEST_FULL=1 runs the full layer as before.
    static const bool full = getenv("QWENOX_MTP_INGEST_FULL") != nullptr;
    static const bool kvo_qsa = !full && !env_zero("QWENOX_MTP_KVO_QSA");
    static const bool kvo_rest = !full && !env_zero("QWENOX_MTP_KVO_REST");
    mtp_qsa_b(P, base, kvo_qsa);
    static const int rest_lvl = [] {  // bisect: how many of the 4 rest steps run
      const char* e = getenv("QWENOX_MTP_REST_LVL");
      return e ? atoi(e) : -1;
    }();
    const int lvl = rest_lvl >= 0 ? rest_lvl : (kvo_rest ? 0 : 4);
    if (lvl >= 1) mtp_gr_write_b("mtp.layers.0.attn_hyper_connection", P);
    if (lvl >= 2) mtp_gr_read_b("mtp.layers.0.mlp_hyper_connection", P);
    if (lvl >= 3) mtp_moe_b(P);
    if (lvl >= 4) mtp_gr_write_b("mtp.layers.0.mlp_hyper_connection", P);
    // The MTP layer's d_xb rows live in the trunk's shared batch buffers: never
    // leave a bf16-conversion cache entry for them behind (with the KV-only
    // ingest a later same-shape gemm(d_xb) reused the MTP input — bisected
    // 10-05: output diverged from plain greedy until this reset).
    xf16_src = nullptr;
    mtp_pos = base + P;
    I32Set iset{{d_mpos}, {mtp_pos}, 1};
    launch_k_set_i32(1, 1, 1, 32, 0, iset, g_str);
  }

  // Acceptance-rate harness: after prefill_batch(prompt) with tap capture,
  // ingest the prompt into the MTP layer, then walk K trunk steps; at each,
  // the draft (from the frozen pre-step d_R) must match the trunk's next
  // argmax. Prints top-1 acceptance.
  void mtp_accept_test(const std::vector<int>& prompt, int first_id, int K) {
    int P = (int)prompt.size();
    if (P > maxbatch) {
      fprintf(stderr, "mtp-test: prompt %d > maxbatch %d\n", P, maxbatch);
      exit(1);
    }
    std::vector<int> shifted(prompt.begin() + 1, prompt.end());
    // Prefill already populated these rows. Poison only the draft layer so
    // a skipped store cannot pass this replay by reading the previous K/V.
    auto check_ingest = [&](void* keys, void* values, size_t row_bytes) {
      kv_runs(0, P - 1, KV_PAGE, [&](int, size_t pr, int n) {
        for (void* buf : {keys, values})
          CK(hipMemsetAsync((uint8_t*)buf + pr * row_bytes, 0xff,
                            (size_t)n * row_bytes, g_str));
      });
      mtp_ingest_b(d_mtap, shifted, P - 1, 0);
      CK(hipStreamSynchronize(g_str));
      std::vector<uint8_t> rows;
      kv_runs(0, P - 1, KV_PAGE, [&](int lr, size_t pr, int n) {
        rows.resize((size_t)n * row_bytes);
        for (void* buf : {keys, values}) {
          CK(hipMemcpy(rows.data(), (uint8_t*)buf + pr * row_bytes, rows.size(),
                       hipMemcpyDeviceToHost));
          for (int i = 0; i < n; ++i) {
            const auto* row = rows.data() + (size_t)i * row_bytes;
            if (std::all_of(row, row + row_bytes, [](uint8_t b) { return b == 0xff; })) {
              fprintf(stderr, "mtp-test: missing %s write at row %d\n",
                      buf == keys ? "K" : "V", lr + i);
              exit(1);
            }
          }
        }
      });
    };
    if (mtp_kv_q8)
      check_ingest(d_mkcq, d_mvcq, KV_Q8_ROW_BYTES);
    else if (mtp_kv_nvfp4)
      check_ingest(d_mkcn, d_mvcn, KV_NVFP4_ROW_BYTES);
    else if (mtp_kv_fp32)
      check_ingest(d_mkcf, d_mvcf, 512 * sizeof(float));
    else
      check_ingest(d_mkcb, d_mvcb, 512 * sizeof(uint16_t));
    if (P > 1) fprintf(stderr, "mtp-test: K/V writes PASS (%d rows)\n", P - 1);
    int cur = first_id, hits = 0, n = 0;
    auto T0 = std::chrono::steady_clock::now();
    for (int g = 0; g < K; g++) {
      int draft = mtp_step(d_R, cur);  // predicts the token after next
      int nxt = forward(cur);          // trunk commits cur
      hits += (draft == nxt);
      n++;
      cur = nxt;
      if (g % 32 == 31 || g == K - 1) {
        double sec = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - T0)
                         .count();
        fprintf(stderr, "\rmtp-test %d/%d acc=%.4f (%.1f steps/s)", n, K,
                (double)hits / n, n / sec);
        fflush(stderr);
      }
    }
    fprintf(stderr, "\nmtp-test: top-1 acceptance %d/%d = %.4f\n", hits, n,
            (double)hits / n);
  }

  // =================== MTP speculative loop (Phase B) ========================
  // gr_bf16 shims: d_Rb rows are bf16 under gr_bf16, but the MTP ingest
  // path and the decode state d_R are fp32. spec_taps stages rows
  // row0..row0+P-1 as fp32 in d_Rhatb (scratch outside prefill; consumed by
  // mtp_input_b before anything else touches it). row0 is the slot's row base
  // in d_Rb for the D2 rendezvous; 0 for B=1.
  const float* spec_taps(int P, int row0 = 0) {
    const int rb = g_cfg.rb();
    if (!gr_bf16) return d_Rb + (size_t)row0 * rb;
    uint64_t n = (uint64_t)P * rb;
    launch_k_bf16_to_f32((unsigned)((n + 255) / 256), 1, 1, 256, 0, (const uint16_t*)d_Rb + (size_t)row0 * rb, d_Rhatb, n, g_str);
    return d_Rhatb;
  }
  void restore_dR_row(int d, int row0 = 0) {
    const int rb = g_cfg.rb();
    if (gr_bf16)
      launch_k_bf16_to_f32((rb + 255) / 256, 1, 1, 256, 0, (const uint16_t*)d_Rb + (size_t)(row0 + d) * rb, d_R, rb, g_str);
    else
      CK(hipMemcpyAsync(d_R, d_Rb + (size_t)(row0 + d) * rb, (size_t)rb * 4,
                        hipMemcpyDeviceToDevice, g_str));
  }
  // Spec checkpoints: only the position-mod rings (PLE ring + QSA indexer raw
  // ring) are needed — GDN S / convst are restored from per-row snapshots.
  void mtp_ckpt_save() {
    float* p = d_ckpt + (ckpt_S + ckpt_convst) / 4;
    CK(hipMemcpyAsync(p, d_ring, ckpt_ring, hipMemcpyDeviceToDevice, g_str));
    p += ckpt_ring / 4;
    if (ckpt_iraw)
      CK(hipMemcpyAsync(p, d_iraw, ckpt_iraw, hipMemcpyDeviceToDevice, g_str));
  }

  // Produce logits for every batch row's final stream. Rows remain live in
  // d_Rb after prefill_batch, and the multi-row lm_head streams weights once.
  void batch_logits_device(int P) {
    batch_logits_device_(P);
    if (viz::on()) {  // QWENOX_VIZ: top-5 of each row (row positions as tapped)
      const VizTap t = vz_tap(g_cfg.layers, true, true, P);
      if (t.ring) launch_k_viz_top5(P, 256, 0, g_str, d_logits_b, g_cfg.vocab, t);
    }
  }
  void batch_logits_device_(int P) {
    gr_read_b("hyper_connection_mixer", P);
    hess_acc("lm_head", d_xb, P, g_cfg.d);
    const WView& lw = wview(ckpt.at("lm_head.weight"));
    const int d = g_cfg.d;
    // QWENOX_DENSE_WMMA: k_ht_wmma takes all P <= 48 rows in one weight
    // stream (rows are independent, so == the 8-row groups bit for bit).
    // GGUF native lm_head does the same through k_ggd_wmma (QWENOX_GG_WMMA).
    if (((is_ht_dtype(lw.dtype) && dense_wmma_on()) || (lw.dtype == 24 && dense_wmma_hc_on()) ||
         (lw.dtype == 8 && dense_wmma_q8_on()) ||
         (ggd_dtype(lw.dtype) && dense_wmma_gg_on())) &&
        gemv_multi_q4cp(lw, d_xb, d_logits_b, P, d))
      return;
    // The multi-row kernel is specialized for up to eight rows. Chunk larger
    // ngram proposals into groups of eight so lm_head weights are streamed
    // once per group instead of once per row.
    for (int off = 0; off < P; ) {
      const int q = std::min(8, P - off);
      const bool ok = gemv_multi_q4cp(
          lw, d_xb + (size_t)off * d,
          d_logits_b + (size_t)off * g_cfg.vocab, q, d);
      if (!ok) {
        for (int r = 0; r < q; r++) {
          gemv(lw, d_xb + (size_t)(off + r) * d,
               d_logits_b + (size_t)(off + r) * g_cfg.vocab);
        }
      }
      off += q;
    }
  }

  void batch_logits(int P, std::vector<float>& host) {
    batch_logits_device(P);
    host.resize((size_t)P * g_cfg.vocab);
    CK(hipMemcpy(host.data(), d_logits_b, host.size() * sizeof(float),
                 hipMemcpyDeviceToHost));
  }

  void batch_nll(int P, int first, int scored, const int* targets,
                 std::vector<float>& losses) {
    losses.resize(scored);
    if (!scored) return;
    gr_read_b("hyper_connection_mixer", P);
    const WView& lw = wview(ckpt.at("lm_head.weight"));
    const int d = g_cfg.d;
    float* d_losses = d_logits_b + (size_t)64 * g_cfg.vocab;
    for (int off = first; off < first + scored; off += 64) {
      int rows = std::min(64, first + scored - off);
      for (int group = 0; group < rows; group += 8) {
        int count = std::min(8, rows - group);
        if (!gemv_multi_q4cp(lw, d_xb + (size_t)(off + group) * d,
                              d_logits_b + (size_t)group * g_cfg.vocab,
                              count, d)) {
          for (int row = 0; row < count; row++)
            gemv(lw, d_xb + (size_t)(off + group + row) * d,
                 d_logits_b + (size_t)(group + row) * g_cfg.vocab);
        }
      }
      CK(hipMemcpyAsync(d_argmax_arr, targets + off - first, rows * sizeof(int),
                        hipMemcpyHostToDevice, g_str));
      launch_k_batch_nll(rows, 256, 0, g_str, d_logits_b, g_cfg.vocab,
                                           d_argmax_arr, d_losses);
      CK(hipMemcpy(losses.data() + off - first, d_losses, rows * sizeof(float),
                   hipMemcpyDeviceToHost));
    }
  }

  // Full logits of rows [first, first+n) of the last prefill chunk (P rows),
  // row-major [n][vocab] on the host; same 64-row lm_head passes as batch_nll.
  void batch_logits_rows(int P, int first, int n, std::vector<float>& host) {
    host.resize((size_t)n * g_cfg.vocab);
    if (!n) return;
    gr_read_b("hyper_connection_mixer", P);
    hess_acc("lm_head", d_xb, P, g_cfg.d);
    const WView& lw = wview(ckpt.at("lm_head.weight"));
    const int d = g_cfg.d;
    for (int off = first; off < first + n; off += 64) {
      int rows = std::min(64, first + n - off);
      for (int group = 0; group < rows; group += 8) {
        int count = std::min(8, rows - group);
        if (!gemv_multi_q4cp(lw, d_xb + (size_t)(off + group) * d,
                              d_logits_b + (size_t)group * g_cfg.vocab,
                              count, d)) {
          for (int row = 0; row < count; row++)
            gemv(lw, d_xb + (size_t)(off + group + row) * d,
                 d_logits_b + (size_t)(group + row) * g_cfg.vocab);
        }
      }
      CK(hipMemcpy(host.data() + (size_t)(off - first) * g_cfg.vocab, d_logits_b,
                   (size_t)rows * g_cfg.vocab * sizeof(float), hipMemcpyDeviceToHost));
    }
  }

  // Greedy reduction of the same batched logits.
  void batch_argmax(int P, int* host) {
    batch_logits_device(P);
    argmax_rows(d_logits_b, g_cfg.vocab, P, d_amx_cand, d_argmax_arr, g_str);
    CK(hipMemcpy(host, d_argmax_arr, P * 4, hipMemcpyDeviceToHost));
  }

  // ---- GPU sampling prep (spec sampling fast path) ----
  // Corrections (bias/penalties) and the top-k pre-filter of
  // HostSampler::prepare run on device; only k (id, logit) pairs per row come
  // back and the host replays the remaining filter chain on them. The
  // distribution is unchanged; candidate order is (value desc, id asc)
  // instead of nth_element's arbitrary order, so same-seed draws can differ
  // from the dense path (allowed: nth_element never promised an order).
  // Bias-list eligibility for the GPU correction phase (k-independent).
  template <typename Sampler>
  bool sms_bias_ok(const Sampler& s) const {
    if ((int)s.bias.size() > SMS_BIAS_CAP) return false;
    if (s.bias.size() > 1) {
      // The GPU bias phase applies entries in parallel; duplicate ids would
      // race instead of adding sequentially, so those requests stay dense.
      std::vector<int> ids;
      ids.reserve(s.bias.size());
      for (auto& b : s.bias) ids.push_back(b.first);
      std::sort(ids.begin(), ids.end());
      for (size_t i = 1; i < ids.size(); i++)
        if (ids[i] == ids[i - 1]) return false;
    }
    return true;
  }

  template <typename Sampler>
  bool sms_gpu_active(const Sampler& s) const {
    if (s.top_k <= 0 || s.top_k > 64 || s.top_k >= g_cfg.vocab) return false;
    return sms_bias_ok(s);
  }

  // Effective sparse-k for the serial sampled path: only use the GPU top-k
  // fast path when the requested top_k is exact and fits the candidate buffer
  // (1 <= top_k <= min(SMS_TCAP, vocab - 1)). top_k <= 0 (full vocab),
  // top_k >= vocab, and top_k > SMS_TCAP return 0 so callers fall back to the
  // exact dense path instead of silently truncating the support.
  template <typename Sampler>
  int sms_serial_k(const Sampler& s) const {
    if (s.top_k <= 0 || s.top_k >= g_cfg.vocab || s.top_k > SMS_TCAP) return 0;
    if (!sms_bias_ok(s)) return 0;
    return s.top_k;
  }

  // Upload the round-shared correction lists (bias, then hist penalties).
  // False when top_k exceeds the sparse buffer cap or the active penalty
  // window overflows the buffer: dense fallback.
  template <typename Sampler>
  bool sms_round_shared(const Sampler& s) {
    if (s.top_k <= 0 || s.top_k > SMS_TCAP) return false;
    const size_t need = (size_t)SMS_ROWS * (size_t)s.top_k;
    if (sms_out_ids.size() < need) {
      sms_out_ids.resize(need);
      sms_out_vals.resize(need);
    }
    sm_nb = (int)s.bias.size();
    sm_nh = 0;
    sm_pcap = SMS_PCAP;
    sm_repeat = 1.0f;
    const bool llama = s.llama_penalties && s.llama.active();
    if (s.llama_penalties) {
      if (llama) {
        if ((int)s.llama.counts.size() > SMS_HIST_CAP) return false;
        sm_nh = (int)s.llama.counts.size();
        sm_repeat = s.llama.repeat;
      }
    } else if (s.presence != 0.0f || s.frequency != 0.0f) {
      if ((int)s.hist.size() > SMS_HIST_CAP) return false;
      sm_nh = (int)s.hist.size();
    }
    if (!sm_nb && !sm_nh) return true;
    const bool use_pin = p_sm_ci && p_sm_cv && sm_nb <= SMS_BIAS_CAP && sm_nh <= SMS_HIST_CAP;
    const bool zc_corr = use_pin && d_sm_ci_zc && d_sm_cv_zc;
    if (!use_pin) {
      h_sm_ci.clear();
      h_sm_cv.clear();
    }
    int w = 0;
    for (auto& b : s.bias) {
      if (use_pin) {
        p_sm_ci[w] = b.first;
        p_sm_cv[w] = b.second;
      } else {
        h_sm_ci.push_back(b.first);
        h_sm_cv.push_back(b.second);
      }
      w++;
    }
    const int* ci_ptr = use_pin ? p_sm_ci : h_sm_ci.data();
    const float* cv_ptr = use_pin ? p_sm_cv : h_sm_cv.data();
    if (sm_nb && !zc_corr) {
      CK(hipMemcpyAsync(d_sm_bids, ci_ptr, sm_nb * 4,
                        hipMemcpyHostToDevice, g_str));
      CK(hipMemcpyAsync(d_sm_bvals, cv_ptr, sm_nb * 4,
                        hipMemcpyHostToDevice, g_str));
    }
    if (sm_nh) {
      if (llama) {
        for (const auto& h : s.llama.counts) {
          const float v = (float)h.second * s.llama.frequency + s.llama.presence;
          if (use_pin) {
            p_sm_ci[w] = h.first;
            p_sm_cv[w] = v;
          } else {
            h_sm_ci.push_back(h.first);
            h_sm_cv.push_back(v);
          }
          w++;
        }
      } else {
        for (auto& h : s.hist) {
          const float v = s.presence + s.frequency * (float)h.second;
          if (use_pin) {
            p_sm_ci[w] = h.first;
            p_sm_cv[w] = v;
          } else {
            h_sm_ci.push_back(h.first);
            h_sm_cv.push_back(v);
          }
          w++;
        }
      }
      if (!use_pin) {
        ci_ptr = h_sm_ci.data();
        cv_ptr = h_sm_cv.data();
      }
      if (!zc_corr) {
        CK(hipMemcpyAsync(d_sm_hids, ci_ptr + sm_nb, sm_nh * 4,
                          hipMemcpyHostToDevice, g_str));
        CK(hipMemcpyAsync(d_sm_hvals, cv_ptr + sm_nb, sm_nh * 4,
                          hipMemcpyHostToDevice, g_str));
      }
    }
    return true;
  }

  // Per-row penalties. Llama rows use a full hypothetical window so eviction,
  // shared draft ids and rollback match LlamaPenaltyState::apply exactly.
  // Return -1 for dense fallback, 0 for no prefix, 1 for an uploaded prefix.
  template <typename Sampler>
  int sms_prefix_upload(const Sampler& s, const int* drafts, int base_off,
                        int rows) {
    if (s.llama_penalties) {
      LlamaPenaltyRows plan;
      if (!llama_penalty_rows(s.llama, drafts, base_off, rows, SMS_LCAP, plan))
        return -1;
      h_sm_pi = std::move(plan.ids);
      h_sm_pv = std::move(plan.values);
      std::vector<int>& pn = plan.counts;
      bool any = false;
      for (int n : pn) any |= n != 0;
      sm_nh = 0;  // every llama row carries its complete window in the prefix
      sm_pcap = SMS_LCAP;
      if (!any) return 0;
      CK(hipMemcpyAsync(d_sm_pids, h_sm_pi.data(), (size_t)rows * SMS_LCAP * 4,
                        hipMemcpyHostToDevice, g_str));
      CK(hipMemcpyAsync(d_sm_pvals, h_sm_pv.data(), (size_t)rows * SMS_LCAP * 4,
                        hipMemcpyHostToDevice, g_str));
      CK(hipMemcpyAsync(d_sm_pn, pn.data(), rows * 4, hipMemcpyHostToDevice,
                        g_str));
      return 1;
    }

    // Legacy additive draft-prefix penalties. An id already in the base hist
    // gains only frequency * extra; a new id costs presence + frequency * count.
    const bool pen = (s.presence != 0.0f || s.frequency != 0.0f);
    if (!pen) return 0;
    std::vector<int> pn(rows, 0);
    h_sm_pi.assign((size_t)rows * SMS_PCAP, 0);
    h_sm_pv.assign((size_t)rows * SMS_PCAP, 0.0f);
    bool any = false;
    for (int a = 0; a < rows; a++) {
      const int nd = std::min(base_off + a, SMS_PCAP);
      int used = 0;
      int* rids = h_sm_pi.data() + (size_t)a * SMS_PCAP;
      float* rvals = h_sm_pv.data() + (size_t)a * SMS_PCAP;
      for (int j = 0; j < nd; j++) {
        const int id = drafts[j];
        int slot = -1;
        for (int u = 0; u < used; u++)
          if (rids[u] == id) { slot = u; break; }
        if (slot < 0) {
          slot = used++;
          rids[slot] = id;
          rvals[slot] = s.hist.count(id) ? 0.0f : s.presence;
        }
        rvals[slot] += s.frequency;
      }
      pn[a] = used;
      if (used) any = true;
    }
    if (!any) return 0;
    CK(hipMemcpyAsync(d_sm_pids, h_sm_pi.data(), (size_t)rows * SMS_PCAP * 4,
                      hipMemcpyHostToDevice, g_str));
    CK(hipMemcpyAsync(d_sm_pvals, h_sm_pv.data(), (size_t)rows * SMS_PCAP * 4,
                      hipMemcpyHostToDevice, g_str));
    CK(hipMemcpyAsync(d_sm_pn, pn.data(), rows * 4, hipMemcpyHostToDevice,
                      g_str));
    return 1;
  }

  // Corrections + two-pass radix top-k + collect for `rows` logit rows
  // (stride floats each), then D2H and an exact top-k truncation ordered by
  // (value desc, id asc). On success out_ids/out_vals hold rows*k pairs.
  // Returns false on candidate overflow: the caller re-runs the dense path
  // (logits may already carry corrections, so the dense path must regenerate
  // or read a pristine copy -- hence the scratch bounce when corrections
  // exist).
  bool sms_topk_rows(float* x, int stride, int rows, int k, bool use_pfx,
                     int* out_ids, float* out_vals) {
    float* src = x;
    if (sm_nb > 0 || sm_nh > 0 || use_pfx) {
      if (!d_sm_scratch)
        DALLOC(&d_sm_scratch, (size_t)SMS_ROWS * g_cfg.vocab * 4);
      const bool zc_corr = p_sm_ci && p_sm_cv && d_sm_ci_zc && d_sm_cv_zc &&
                           sm_nb <= SMS_BIAS_CAP && sm_nh <= SMS_HIST_CAP;
      const size_t n_copy = (size_t)rows * stride;
      launch_k_f32_copy_vec4(std::min<unsigned>(256u, (unsigned)((n_copy / 4 + 255) / 256)), 1, 1, 256, 0, d_sm_scratch, x, n_copy, g_str);
      const int* bids = zc_corr ? d_sm_ci_zc : d_sm_bids;
      const float* bvals = zc_corr ? d_sm_cv_zc : d_sm_bvals;
      const int* hids = zc_corr ? (d_sm_ci_zc + sm_nb) : d_sm_hids;
      const float* hvals = zc_corr ? (d_sm_cv_zc + sm_nb) : d_sm_hvals;
      launch_k_corr_apply(dim3(1, rows), 256, 0, g_str, d_sm_scratch, stride, bids, bvals, sm_nb, hids, hvals, sm_nh,
          d_sm_pids, d_sm_pvals, use_pfx ? d_sm_pn : nullptr, sm_pcap, sm_repeat);
      src = d_sm_scratch;
    }
    const bool zc_out = p_sm_cand_n_zc && d_sm_cand_n_zc &&
                        p_sm_cand_ids_zc && d_sm_cand_ids_zc &&
                        p_sm_cand_vals_zc && d_sm_cand_vals_zc &&
                        rows <= SMS_ROWS;
    int* const cand_n = zc_out ? d_sm_cand_n_zc : d_sm_cand_n;
    int* const cand_ids = zc_out ? d_sm_cand_ids_zc : d_sm_cand_ids;
    float* const cand_vals = zc_out ? d_sm_cand_vals_zc : d_sm_cand_vals;
    const unsigned zgrid = std::min<unsigned>((unsigned)rows * 16u, 256u);
    launch_k_tk_init(rows, 32, 0, g_str, d_sm_ctrl, k);
    launch_k_zero_u32(zgrid, 256, 0, g_str, d_sm_hist, rows * 4096);
    launch_k_tk_hist_0(dim3(8, rows), 256, 0, g_str, src, stride, stride,
                                                   d_sm_ctrl, d_sm_hist);
    launch_k_tk_scan_0(dim3(1, rows), 256, 0, g_str, d_sm_hist, d_sm_ctrl,
                                                   cand_n);
    launch_k_zero_u32(zgrid, 256, 0, g_str, d_sm_hist, rows * 4096);
    launch_k_tk_hist_1(dim3(8, rows), 256, 0, g_str, src, stride, stride,
                                                   d_sm_ctrl, d_sm_hist);
    launch_k_tk_scan_1(dim3(1, rows), 256, 0, g_str, d_sm_hist, d_sm_ctrl,
                                                   cand_n);
    launch_k_tk_collect(dim3(8, rows), 256, 0, g_str, src, stride, stride, d_sm_ctrl, cand_ids, cand_vals,
        cand_n, SMS_TCAP);
    const int* h_cn = nullptr;
    const int* h_ids = nullptr;
    const float* h_vals = nullptr;
    std::vector<int> cn;
    if (zc_out) {
      CK(hipStreamSynchronize(g_str));
      h_cn = p_sm_cand_n_zc;
      h_ids = p_sm_cand_ids_zc;
      h_vals = p_sm_cand_vals_zc;
      for (int r = 0; r < rows; r++)
        if (h_cn[r] < k || h_cn[r] > SMS_TCAP) return false;
    } else {
      cn.resize(rows);
      bool got = false;
#ifdef _WIN32
      {  // Windows: the three reads share one sync (see wsc_d2hv)
        const WscSeg sg[3] = {
            {cn.data(), d_sm_cand_n, (size_t)rows * 4},
            {h_sm_ids.data(), d_sm_cand_ids, (size_t)rows * SMS_TCAP * 4},
            {h_sm_vals.data(), d_sm_cand_vals, (size_t)rows * SMS_TCAP * 4}};
        got = wsc_d2hv(sg, 3, g_str);
      }
#endif
      if (!got)
        CK(hipMemcpy(cn.data(), d_sm_cand_n, rows * 4, hipMemcpyDeviceToHost));
      for (int r = 0; r < rows; r++)
        if (cn[r] < k || cn[r] > SMS_TCAP) return false;
      if (!got) {
        CK(hipMemcpy(h_sm_ids.data(), d_sm_cand_ids, (size_t)rows * SMS_TCAP * 4,
                     hipMemcpyDeviceToHost));
        CK(hipMemcpy(h_sm_vals.data(), d_sm_cand_vals,
                     (size_t)rows * SMS_TCAP * 4, hipMemcpyDeviceToHost));
      }
      h_cn = cn.data();
      h_ids = h_sm_ids.data();
      h_vals = h_sm_vals.data();
    }
    for (int r = 0; r < rows; r++) {
      const int m = h_cn[r];
      const int* ids = h_ids + (size_t)r * SMS_TCAP;
      const float* vals = h_vals + (size_t)r * SMS_TCAP;
      sms_ord_.resize((size_t)m);
      for (int j = 0; j < m; j++) sms_ord_[j] = j;
      std::sort(sms_ord_.begin(), sms_ord_.end(), [&](int a, int b) {
        if (vals[a] != vals[b]) return vals[a] > vals[b];
        return ids[a] < ids[b];
      });
      for (int j = 0; j < k; j++) {
        out_ids[(size_t)r * k + j] = ids[sms_ord_[j]];
        out_vals[(size_t)r * k + j] = vals[sms_ord_[j]];
      }
    }
    return true;
  }

  // sms_serial: one sampled serial decode token from d_logits through the
  // GPU top-k path (draft-row semantics: round-shared corrections only).
  // False -> caller takes the dense host path (buffer overflow, duplicate
  // bias ids, QWENOX_SMS_SERIAL=0). Same distribution; candidate order
  // (value desc, id asc) differs from nth_element, as on the spec rows.
  template <typename Sampler>
  bool sms_sample_serial(Sampler& s, int* out, float* lp) {
    static const bool off = env_zero("QWENOX_SMS_SERIAL");
    if (off) return false;
    const int k = sms_serial_k(s);
    if (!k || !sms_round_shared(s)) return false;
    if ((int)sms_out_ids.size() < SMS_ROWS * k) {
      sms_out_ids.resize((size_t)SMS_ROWS * k);
      sms_out_vals.resize((size_t)SMS_ROWS * k);
    }
    if (!sms_topk_rows(d_logits, g_cfg.vocab, 1, k, false,
                       sms_out_ids.data(), sms_out_vals.data()))
      return false;
    typename Sampler::SDist sd;
    sms_prep(s, 0, true, sd, k);
    *out = s.draw_sparse(sd, lp, true);
    return true;
  }

  // prepare_sparse on candidate row `row` (draft: row 0 of the d_logits
  // pass). k <= 0 means the sampler's own top_k.
  template <typename Sampler>
  void sms_prep(Sampler& s, int row, bool /*draft*/,
                typename Sampler::SDist& out, int k_eff = 0) {
    const int k = k_eff > 0 ? k_eff : s.top_k;
    s.prepare_sparse(sms_out_ids.data() + (size_t)row * k,
                     sms_out_vals.data() + (size_t)row * k, k, out);
  }

  std::vector<int> spec_loop_ngram(int cur, int gen, int gamma,
      const std::function<bool(int)>& emit = nullptr) {
    last_spec_rounds = last_spec_commit = last_spec_rollbacks = last_spec_proposed = 0;
    last_ng_rounds = last_ng_proposed = last_ng_accepted = 0;
    live_spec_rounds = live_spec_commits = live_spec_proposed = 0;
    std::vector<int> out;
    out.reserve(std::max(0, gen));
    const int maxg = std::min({64, std::max(1, gamma), maxbatch - 1});
    int accepted = 0, fallback = 0;
    double verify_ms = 0, replay_ms = 0;
    auto elapsed = [](auto t) {
      return std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t).count();
    };
    auto step = [&](int tok) {
      int nx = forward(tok);
      if (!ple_on) chist.push_back(tok);
      ple_ringpos = pos % 9;  // graph advances the device scalar, not the host mirror
      return nx;
    };
    auto verify = [&](const std::vector<int>& tokens, int base) {
      ngram_verify_active = true;
      prefill_batch(tokens, base, ngram_legacy_final, true);
      ngram_verify_active = false;
      if (!ple_on) chist.insert(chist.end(), tokens.begin(), tokens.end());
    };
    while ((int)out.size() < gen && pos < maxctx) {
      yield_point();  // round top: only persistent slot state is live
      if (chist.size() != (size_t)pos)
        throw std::runtime_error("ngram: token history and trunk position disagree");
      ngram.observe(chist);
      // Leave one slot for the target-model continuation. Never verify past
      // the generation budget or context boundary, including the final round.
      int want = std::min({maxg, gen - (int)out.size() - 1, maxctx - pos - 1});
      std::vector<int> draft = want > 0 ? ngram.draft(chist, cur, want) : std::vector<int>{};
      if (draft.empty()) {
        int next = step(cur);
        ++fallback;
        if (emit && !emit(next)) break;
        out.push_back(next);
        cur = next;
        continue;
      }
      const int base = pos;
      const size_t history_size = chist.size();
      ngram_ckpt_save();
      std::vector<int> tokens{cur};
      tokens.insert(tokens.end(), draft.begin(), draft.end());
      auto t = std::chrono::steady_clock::now();
      verify(tokens, base);
      std::vector<int> targets(tokens.size());
      batch_argmax((int)tokens.size(), targets.data());
      verify_ms += elapsed(t);
      int a = 0;
      while (a < (int)draft.size() && draft[a] == targets[a]) ++a;
      int keep = a;
      bool stop = false;
      for (int j = 0; j < a; ++j) {
        if (emit && !emit(draft[j])) { keep = j; stop = true; break; }
        out.push_back(draft[j]);
      }
      if (!stop) {
        if (emit && !emit(targets[a])) stop = true;
        else out.push_back(targets[a]);
      }
      if (keep != (int)draft.size()) {
        // Restore every overwritten position-mod state, then replay exactly
        // [cur, accepted drafts]. Causal KV/indexer entries are overwritten
        // before they are visible. Replaying a batch preserves verify math.
        t = std::chrono::steady_clock::now();
        ngram_ckpt_restore();
        chist.resize(history_size);
        pos = base;
        ple_ringpos = base % 9;
        CK(hipMemcpyAsync(d_pos, &pos, 4, hipMemcpyHostToDevice, g_str));
        CK(hipMemcpyAsync(d_ringpos, &ple_ringpos, 4, hipMemcpyHostToDevice, g_str));
        tokens.resize(keep + 1);
        verify(tokens, base);
        CK(hipStreamSynchronize(g_str));
        replay_ms += elapsed(t);
        ++last_spec_rollbacks;
      }
      cur = targets[keep];
      accepted += keep;
      ++last_spec_rounds;
      last_spec_proposed += draft.size();
      ++last_ng_rounds;
      last_ng_proposed += (int)draft.size();
      last_ng_accepted += keep;
      live_spec_rounds = last_spec_rounds;
      live_spec_commits = accepted + last_spec_rounds;
      live_spec_proposed = last_spec_proposed;
      if (stop) break;
    }
    last_spec_commit = accepted + last_spec_rounds;
    fprintf(stderr, "%s ngram: tokens=%d rounds=%d accepted=%d proposed=%d "
                    "fallback=%d rollbacks=%d verify=%.1fms replay=%.1fms\n",
            log_ts(), (int)out.size(), last_spec_rounds, accepted,
            last_spec_proposed, fallback, last_spec_rollbacks, verify_ms,
            replay_ms);
    return out;
  }

  void ngram_ckpt_save() {
    if (s_bf16_valid) gdn_s_to_f32(g_str);
    CK(hipMemcpyAsync(d_ckpt,d_S,ckpt_S,hipMemcpyDeviceToDevice,g_str));
    CK(hipMemcpyAsync(d_ckpt+ckpt_S/4,d_convst,ckpt_convst,hipMemcpyDeviceToDevice,g_str));
    float* p=d_ckpt+(ckpt_S+ckpt_convst)/4; CK(hipMemcpyAsync(p,d_ring,ckpt_ring,hipMemcpyDeviceToDevice,g_str)); p+=ckpt_ring/4;
    if(ckpt_iraw) CK(hipMemcpyAsync(p,d_iraw,ckpt_iraw,hipMemcpyDeviceToDevice,g_str));
  }
  void ngram_ckpt_restore() {
    CK(hipMemcpyAsync(d_S,d_ckpt,ckpt_S,hipMemcpyDeviceToDevice,g_str));
    s_bf16_valid = false;
    CK(hipMemcpyAsync(d_convst,d_ckpt+ckpt_S/4,ckpt_convst,hipMemcpyDeviceToDevice,g_str));
    const float* p=d_ckpt+(ckpt_S+ckpt_convst)/4; CK(hipMemcpyAsync(d_ring,p,ckpt_ring,hipMemcpyDeviceToDevice,g_str)); p+=ckpt_ring/4;
    if(ckpt_iraw) CK(hipMemcpyAsync(d_iraw,p,ckpt_iraw,hipMemcpyDeviceToDevice,g_str));
  }

  // Draft length policy: greedy rounds plan a fixed γ (default 4;
  // QWENOX_SPEC_GAMMA overrides, clamped to 8); sampled rounds are planned by
  // the confidence gates below (spec-conf θ / sampled gate t1,t2, cap
  // kSpecConfMax = 7). The GammaCtl adaptive controller and its
  // QWENOX_SPEC_ADAPT_* knobs were retired 2026-12 — gate planning won the
  // A/B (see spec_conf) and a fixed greedy γ keeps runs reproducible.
  // Spec verify commit (10-12): install the bound slot's GDN S after the first
  // n rows of the last verify round (n = commit depth + 1, or all P rows on a
  // full accept) by replaying the saved rows (d_grow at vsnap_row0_) through
  // gdn_rec_body. The verify left S at the round start; one launch covers all
  // GDN layers.
  void gdn_commit(int n) {
    if (n < 1) return;
    const int ngdn = g_cfg.layers - g_cfg.layers / 4;
    const int hv = g_cfg.gdn_hv;
    const size_t grow_f = (size_t)g_cfg.gdn_row_f();
    if (d_S_bf16 && gdn_state_bf16_on() && s_bf16_valid) {
      launch_k_gdn_commit_bf16(hv, (unsigned)ngdn, 1, 512, 0, d_grow + (size_t)vsnap_row0_ * ngdn * grow_f, (size_t)ngdn * grow_f, d_S_bf16, n, g_str);
    } else {
      launch_k_gdn_commit(hv, (unsigned)ngdn, 1, 512, 0, d_grow + (size_t)vsnap_row0_ * ngdn * grow_f, (size_t)ngdn * grow_f, d_S, n, g_str);
    }
  }

  // Sampled MTP rounds: per-round draft length from the draft's own
  // confidence — the sampled gate below (drawn-token probability t1/t2) plans
  // the chain up to kSpecConfMax steps (OccGamma still caps rows under
  // concurrency). Draft step j is always verified; the rule reads only q, so
  // a seeded request stays reproducible and the target distribution is exact.
  // The older top-1 θ = 0.9 gate and its QWENOX_SPEC_CONF knob were retired
  // 2026-12 with the adaptive controller (the sampled gate superseded both).
  // Windows 10-16 (round cost T = 35 + 7.9·γ ms, early stops cost nothing):
  // offline replay of a forced-γ7 SPEC_DUMP picked θ 0.9 (stopping before
  // verifying a low-confidence draft and reshaping the draft temperature
  // were worse); serve A/B vs adaptive γ, seeds 1-3, 512 tok — code 0K
  // 57.5 -> 63.2, 64K 51.3 -> 63.4; prose 0K 40.2 -> 42.2, 64K 36.4 -> 39.3.
  static constexpr int kSpecConfMax = 7;
  // greedy MTP 轮的置信门（θ = 0.9 固定；QWENOX_GREEDY_CONF 已随门控默认化
  // 退役）：halogen MTP_GATE_P 风格的置信度门控。草稿链在每个 draft 后看
  // 草稿头自己分布的 top-1 概率，跌破 θ 即在该草稿后收链（该草稿仍被验证）。
  // greedy 下逐位接受只取决于前缀，截断尾部 verify 行不改变输出，只改变
  // 速度。11-20 Linux（v2，chain，600 tok，γ4）：关 -> 0.9 代码 80.8 -> 86.1、
  // 散文 54.4 -> 65.5、8K 上下文 56.3 -> 65.4；θ 0.8 / 0.95、γ 5/6/7 都不
  // 更好。（11-09 Windows 测到"总速反降"是当时 verify 轮固定成本高，已过时。）
  static float greedy_conf() { return 0.9f; }
  float greedy_verify_floor() const {
    if (nslots != 1) return 0.f;
    static const float floor = [] {
      const char* value = getenv("QWENOX_SPEC_GREEDY_FLOOR");
      if (!value || !*value) return 0.f;
      char* end = nullptr;
      const float p = strtof(value, &end);
      if (*end || !std::isfinite(p) || p < 0.f || p > 1.f) {
        fprintf(stderr, "QWENOX_SPEC_GREEDY_FLOOR expects a probability in [0,1], disabled\n");
        return 0.f;
      }
      return p;
    }();
    return floor;
  }
  // QWENOX_JOINT（默认开；0 = 关）：联合起草。ngram 表在轮首未命中时，
  // 走 MTP 轮；MTP 草稿链定稿后，用"历史 + cur + 草稿"的扩展历史再查一次
  // ngram 表，命中则把接续（至多 8-g 个，与 halogen 的 8 个 verify 行一致）
  // 接在链尾，同一轮 verify。头草稿必须开链、接续只接链尾（halogen PLD
  // 语义）；greedy 逐位接受只取决于前缀，输出与串行逐字节一致。
  static bool joint_on() {
    static const bool on = [] {
      const char* e = getenv("QWENOX_JOINT");
      return !(e && e[0] == '0');
    }();
    return on;
  }
  // QWENOX_JOINT_SAMPLED：采样路径的联合起草（默认随 QWENOX_JOINT；显式设
  // 0/1 可独立开关）。halogen 的 PLD 只限 greedy；本引擎的采样 ngram 轮
  // 本来就有"对齐抽中即提交"的无模型草稿验证语义，接续位置沿用同一规则。
  static bool joint_sampled_on() {
    static const bool on = [] {
      const char* e = getenv("QWENOX_JOINT_SAMPLED");
      if (e) return e[0] != '0';
      return joint_on();
    }();
    return on;
  }
  // 每个 draft 步的 top-1 概率（stream 内序，至多 8 步）。静态 32 字节。
  static float* conf_arr() {
    static float* d_arr = nullptr;
    if (!d_arr) CK(hipMalloc(&d_arr, 8 * sizeof(float)));
    return d_arr;
  }
  // 读回逐步置信度，在第一个未通过门控的草稿后收链（spec_cost 可直接丢弃低收益尾 token）。
  // 全程通过则返回原 g。gd = 本轮实际草稿步数（≥1）。
  int conf_truncate(int g, int gd, float th, const float* d_arr) {
    float ph[8];
    CK(hipMemcpy(ph, d_arr, (size_t)gd * sizeof(float), hipMemcpyDeviceToHost));
    float sc_s = 1.f;
    const int cap = std::min(gd, g);
    for (int j = 0; j < cap; j++) {
      const int dec = spec_cost_.greedy_decision(j, cap, ph[j], sc_s, pos, th, greedy_verify_floor());
      if (dec >= 0) return dec;
    }
    return cap;
  }
  // 采样置信门（上游 HALOGEN_SAMPLED_GATE 口径，t1 = 0.95、t2 = 0.98 与上游
  // 一致；QWENOX_SAMPLED_GATE 已随门控默认化退役）：第二个草稿需第一次
  // 抽中的概率 >= t1，第三个起各需前一次抽中 >= t2。
  static float sampled_gate(int k) { return k ? 0.98f : 0.95f; }
  // Returns -1 to continue drafting, or >= 1 (final g to verify; may be j if
  // spec_cost drops the just-drafted token j, or j + 1 to keep and stop).
  int spec_conf_decide(int j, int g, const std::vector<float>* sparse,
                       const std::vector<float>& dense, float qlp,
                       float* sc_s = nullptr) {
    (void)sparse;
    (void)dense;
    if (g <= 0) return 0;
    const float p = expf(qlp);
    if (spec_cost_.on && sc_s)
      return spec_cost_.step_decision(true, j, g, p, *sc_s, pos);
    if (j + 1 >= g) return j + 1;
    return (p < (j == 0 ? sampled_gate(0) : sampled_gate(1))) ? (j + 1) : -1;
  }


  // Per-round γ bookkeeping for the serve logs. cur is the greedy fixed γ
  // (offline --gamma 0 = auto: 4, or kSpecConfMax when spec_cost is active);
  // sampled rounds ignore it — the confidence / cost gates plan the chain.
  struct GammaCtl {
    int cur = 4;
    int hist[9] = {0};
    GammaCtl(int gamma, bool sample, int greedy_auto = 4) {
      cur = gamma > 0 ? std::min(8, gamma) : (sample ? kSpecConfMax : greedy_auto);
    }
    void update(int g, int) { hist[std::min(8, g)]++; }
    void report(const char* tag) const {
      if (!strstr(tag, "sample")) return;
      fprintf(stderr, "%s sampled-gate (%.2f,%.2f): rounds per γ", tag,
              sampled_gate(0), sampled_gate(1));
      for (int G = 1; G <= 8; G++)
        if (hist[G]) fprintf(stderr, " %d:%d", G, hist[G]);
      fprintf(stderr, "\n");
    }
  };

  // D2 阶段 3（10-12）：按会合路数选 γ。B 路同时 verify 时一轮的成本近似
  //   T(B, γ) = A + B·(SEQ + ROW·(γ+1)) + DRAFT(B)·max(γ, 1)
  // 常数按服务端实测拟合（conc_bench 代码题，强制 γ=0/1/2 与旧逻辑 γ=4，
  // 每轮墙钟 = B·E(γ)/吞吐：C8 ≈ 135 + 81γ ms，C4 ≈ 75 + 43γ ms；合批 draft
  // 每步的增量测不出来，DRAFT 取 0），
  // 所以每多投机一步的边际成本随 B 增大，而单序列最优是按 B = 1
  // 算的。实测 C8：γ0 59.3 / γ1 69.9 / γ2 71.1 / γ4 65.7 tok/s——纯合批 AR
  // 最差（每路私有状态成本合不掉），γ1/γ2 近乎打平。这里另记一份逐深度接受率，
  // 在 [0, base] 里选 E(γ)/T(B, γ) 最大的 γ。B ≤ 1 时原样
  // 返回 base：单用户行为不变。
  // γ = 0 仍跑第 1 步 MTP draft（它写入位置 q 的 MTP KV，即轮首不变量），
  // 但 verify 只送 cur 一行，等于一次合批 AR。
  // greedy 输出与 γ 无关（D2-S1b γ 调查），用实时会合人数。采样请求的 γ 会改变
  // RNG 消耗：客户端显式给了 seed（协议 SEEDED）的请求用确定的 B = nslots，
  // 只依赖本请求自己的接受历史，同 seed 在并发下仍可复现（代价：单用户时也按
  // 满并发选 γ，实测 C1 慢约 11%）；未给 seed 的请求输出本来就随机，用实时人数。
  // QWENOX_OCC_SAMPLE：auto【默认，按 SEEDED】/ fixed / live / off。
  // 开关：QWENOX_OCC=0 关闭（退回旧的行预算截断）；QWENOX_OCC_FORCE=G 校准 /
  // 对拍用，任何 B 下都把 γ 钉在 min(G, 预算)；成本常数 QWENOX_OCC_A / _SEQ /
  // _ROW / _DRAFT（合批 draft 每步）/ _DRAFT1（串行 draft 每路每步），单位 ms。
  struct OccGamma {
    static float env_f(const char* k, float def) {
      const char* e = getenv(k);
      return e && *e ? (float)atof(e) : def;
    }
    static int mode_sample() {  // 0 off, 1 fixed (nslots), 2 live, 3 auto
      static const int m = [] {
        const char* e = getenv("QWENOX_OCC_SAMPLE");
        if (!e || !*e || !strcmp(e, "auto")) return 3;
        if (!strcmp(e, "fixed")) return 1;
        if (!strcmp(e, "live")) return 2;
        return 0;
      }();
      return m;
    }
    bool on = true, sample = false, draft_batched = true, fixed = false;
    int force = -1, fixed_b = 1, last = -1;
    float A = 10.f, SEQ = 5.5f, ROW = 10.f, DRAFT = 0.f, DRAFT1 = 3.f, hyst = 0.01f;
    float p[8], n[8];
    long rounds = 0, hist[9] = {0};
    OccGamma(bool sample_, int nslots_, bool draft_batched_, bool seeded = false)
        : sample(sample_), draft_batched(draft_batched_) {
      static const bool off = env_zero("QWENOX_OCC");
      static const int env_force = [] {
        const char* e = getenv("QWENOX_OCC_FORCE");
        return e && *e ? std::max(0, std::min(8, atoi(e))) : -1;
      }();
      // QWENOX_DENSE_WMMA (10-12 refit): a verify row costs ~5 ms instead of ~10
      // (VSEG: T ≈ 26 + 5.1·R ms for R = 6..40) while the per-round fixed part
      // (host enqueue, worker, PLE) stays, so the optimum γ moves deeper.
      // Serving sweep, forced γ1/2/3/4 (tok/s): C2 greedy 62.4/67.8/70.2/68.6,
      // C2 sampled 57.6/63.7/63.9/62.0, C8 greedy 92.8/96.6/96.8/92.0 — the
      // fp32-era constants picked γ≈2 at C2. Batched draft ≈ 3 ms per step
      // (TURN_PROF draft-exec 8 ms per C2 round).
      static const bool dw = dense_wmma_on();
      const bool is35b = (g_cfg.d == 2048);
      const float defA = dw ? (is35b ? 26.f : 40.f) : 10.f;
      const float defS = dw ? (is35b ? 1.2f : 2.f) : 5.5f;
      const float defR = dw ? (is35b ? 1.55f : 5.f) : 10.f;
      const float defD = dw ? (is35b ? 2.0f : 3.f) : 0.f;
      const float eA = env_f("QWENOX_OCC_A", defA),
                  eS = env_f("QWENOX_OCC_SEQ", defS),
                  eR = env_f("QWENOX_OCC_ROW", defR),
                  eD = env_f("QWENOX_OCC_DRAFT", defD),
                  eD1 = env_f("QWENOX_OCC_DRAFT1", is35b ? 2.f : 3.f),
                  eH = env_f("QWENOX_OCC_HYST", 0.01f);
      on = !off && (!sample || mode_sample() != 0);
      fixed = sample && (mode_sample() == 1 || (mode_sample() == 3 && seeded));
      force = env_force;
      fixed_b = std::max(1, nslots_);
      A = eA, SEQ = eS, ROW = std::max(0.01f, eR), DRAFT = eD, DRAFT1 = eD1;
      hyst = std::max(0.f, eH);
      // Prior 0.85 (measured conditional acceptance on code ≈ 0.90 / 0.82 /
      // 0.82 / 0.81 by depth): slightly optimistic so a deeper γ gets tried —
      // a γ1 round never observes depth 2, a low prior would lock γ1 in.
      for (int j = 0; j < 8; j++) p[j] = 0.85f, n[j] = 4.f;
    }
    // B the policy sees: live members, or nslots for a fixed (seeded sampled)
    // request (QWENOX_OCC=0 / QWENOX_OCC_SAMPLE=off: the old live-member clamp).
    int eff_b(int live) const {
      if (!on || !fixed) return live;
      return live > 0 ? fixed_b : 1;  // live 0 = not in the rendezvous at all
    }
    double cost(int B, int G) const {
      const double dr = draft_batched ? DRAFT : DRAFT1 * B;
      return A + B * (SEQ + ROW * (G + 1)) + dr * std::max(G, 1);
    }
    double gain(int G) const {
      double e = 1.0, pr = 1.0;
      for (int k = 0; k < G; k++) e += (pr *= p[k]);
      return e;
    }
    // g: γ after the gen/ctx bounds; live: rendezvous members (1 = alone);
    // rows: the batched verify's row budget (kVSnapRows). Returns γ ≥ 0.
    int pick(int g, int live, int rows) {
      const int B = eff_b(live);
      // Shared row budget of the batched verify (the executor re-checks the
      // hard cap per segment and drops overflow to the serial path).
      if (B > 1) g = std::min(g, std::max(1, rows / B - 1));
      if (force >= 0) return std::min(g, force);
      if (!on || B <= 1) return g;
      int best = g;
      double sb = gain(g) / cost(B, g);
      for (int G = 0; G < g; G++) {
        const double s = gain(G) / cost(B, G);
        if (s > sb) best = G, sb = s;
      }
      // Hysteresis: keep the previous choice unless the new one wins clearly.
      if (last >= 0 && last <= g && best != last &&
          sb <= (1.0 + hyst) * gain(last) / cost(B, last))
        best = last;
      last = best;
      rounds++;
      // Probe one step deeper every 8th capped round: depth best+1 is never
      // observed otherwise, and a noisy low estimate there would lock the
      // policy in. Depends only on this request's own round count.
      const int out = (best < g && (rounds & 7) == 0) ? best + 1 : best;
      hist[out]++;
      return out;
    }
    // g = drafts verified this round, a = accepted prefix length.
    void update(int g, int a) {
      for (int j = 0; j < g && j <= a; j++) {
        n[j] += 1.f;
        p[j] += std::max(0.02f, 1.f / n[j]) * ((j < a ? 1.f : 0.f) - p[j]);
      }
    }
    void report(const char* tag) const {
      if (!rounds) return;
      fprintf(stderr, "%s occ-gamma: %ld rounds at B>1, γ", tag, rounds);
      for (int G = 0; G <= 8; G++)
        if (hist[G]) fprintf(stderr, " %d:%ld", G, hist[G]);
      fprintf(stderr, " | p:");
      for (int j = 0; j < 6; j++) fprintf(stderr, " %.2f", p[j]);
      fprintf(stderr, "\n");
    }
  };

  // Speculative decode driver. cur = emitted token for position pos (trunk
  // state processed through pos-1, MTP KV covers 0..pos-2). Greedy accept:
  // draft j committed iff it equals the trunk argmax at its verify row; the
  // correction (or full-accept continuation) comes from the trunk.
  // emit (optional): called with each committed token as it lands; returning
  // false aborts the loop early (serve: eos/cancel/streaming).
  std::vector<int> spec_loop(int cur, int gen, int gamma,
                             const std::function<bool(int)>& emit = nullptr,
                             bool limit_gamma = true, const std::unordered_set<int>* eos = nullptr) {
    last_spec_rounds = last_spec_commit = last_spec_rollbacks = 0;
    last_ng_rounds = last_ng_proposed = last_ng_accepted = 0;
    live_spec_rounds = live_spec_commits = live_spec_proposed = 0;
    std::vector<int> out;
    out.reserve(gen + 1);
    GammaCtl gctl(gamma, false, spec_cost_.on ? kSpecConfMax : 4);
    std::vector<int> drafts(8), v(9);
    // D2-S3c: submit this loop's draft bursts to the rendezvous pool when
    // wired and batch-safe (the serve call site counts membership with the
    // same predicate -- see dr_worker_ok).
    const bool dr_join = dr_worker_ok();
    OccGamma occ(false, nslots, dr_join);
    int depth_hits[8] = {0}, depth_tot[8] = {0};
    int rounds = 0, rollbacks = 0, spec_accepted = 0;
    double t_draft = 0, t_verify = 0, t_roll = 0, t_ingest = 0;
    pld_ctl_.reset();
    std::vector<int> pld_buf;
    auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto T0 = std::chrono::steady_clock::now();
    while ((int)out.size() < gen) {
      yield_point();  // round top: mtp_pos == pos-1, d_R == h_{pos-1}
      int q = pos - 1;  // trunk processed through q
      int g = std::min(gctl.cur,
                       gen - (int)out.size());
      // D2-S2a row budget + D2 阶段 3 occupancy γ (round-top snapshot of the
      // rendezvous membership; may return 0 = batched AR round).
      const int vseg_live = vseg_active_fn ? vseg_active_fn() : 1;
      g = occ.pick(g, vseg_live, (int)kVSnapRows);
      const int gd = std::max(1, g);  // draft steps: γ = 0 still writes MTP KV at q
      size_t chist_sz = chist.size();
      const int cur0 = cur;
      bool is_pld = false;
      int pld_m = 0;
      if (PldCostCtl::greedy_on() && g >= 1 && vseg_live <= 1 && !ws_lent_ && d_mtap) {
        const int pld_cap = std::min({7, g, gen - (int)out.size(), maxctx - pos - 1});
        pld_m = pld_ctl_.propose(chist, cur, pld_cap, spec_cost_, false, pos, pld_buf, eos);
      }
      if (pld_m > 0) {
        is_pld = true;
        g = pld_m;
        for (int j = 0; j < g; ++j) drafts[j] = pld_buf[(size_t)j];
        CK(hipMemcpyAsync(d_mtap, d_R, (size_t)g_cfg.rb() * 4, hipMemcpyDeviceToDevice, g_str));
      }
      mtp_ckpt_save();
      auto t0 = std::chrono::steady_clock::now();
      // D2-S3c: hand the whole draft burst to the rendezvous pool (one
      // batched cross-slot pass per step, bit-identical to the serial burst
      // below); false = this round keeps the serial burst.
      const bool dr_done =
          is_pld || (dr_join && dr_pool_fn(*this, DrSeg{bound_, gd, cur, drafts.data()}));
      if (!dr_done) {
      flush_pending_mtp_ingest();
      // draft 1 used the committed (h_q, cur): its indexer ring rows are
      // truth. Later drafts pollute the ring; save/restore around them.
      // 置信度/成本门控：每步草稿后把草稿分布的 top-1 概率流式写入 conf_arr，
      // 按 spec_cost 或固定阈值决定是否继续起草（只截 verify 行数，输出不变）。
      const float gth = greedy_conf();
      const float floor = greedy_verify_floor();
      float* d_conf = (gth > 0.f || spec_cost_.on) ? conf_arr() : nullptr;
      // 置信度门控的口径跟随草稿实际打分范围：QDV1 子表只写了 n_dv 项（Q2 重算为 2048 项）。
      const int dvn_conf = (n_dv > 0 && q2_dv_on) ? 2048
                           : n_dv > 0             ? n_dv
                           : draft_vocab > 0      ? std::min(draft_vocab, g_cfg.vocab)
                                                  : g_cfg.vocab;
      auto enq_draft_conf = [&](float* dst_c) {
        if (n_dv > 0 && q2_dv_on)
          CK(hipMemcpyAsync(dst_c, d_q2_conf, sizeof(float), hipMemcpyDeviceToDevice, g_str));
        else
          top1_prob_enq(d_logits, dvn_conf, dst_c, g_str);
      };
      static const bool conf_early = !env_zero("QWENOX_CONF_EARLY_STOP");
      if (draft_desync) {
        mtp_step(d_R, cur, nullptr, true, nullptr, d_argmax_arr);
        if (d_conf) enq_draft_conf(d_conf);
        CK(hipMemcpyAsync(d_mring_ckpt, d_miraw, 512 * 4, hipMemcpyDeviceToDevice,
                          g_str));
        int produced = 1;
        if (d_conf && conf_early && gd > 1) {
          float p0 = 1.f;
          CK(hipMemcpy(&p0, d_conf, sizeof(float), hipMemcpyDeviceToHost));
          float sc_s = 1.f;
          const int dec0 = spec_cost_.greedy_decision(0, gd, p0, sc_s, pos, gth, floor);
          if (dec0 < 0) {
            for (; produced < gd; ++produced) {
              const int j = produced;
              mtp_step(d_mR, 0, nullptr, true, d_argmax_arr + j - 1,
                       d_argmax_arr + j);
              if (j + 1 < gd || spec_cost_.on || floor > 0.f) {
                enq_draft_conf(d_conf + j);
                float pj = 1.f;
                CK(hipMemcpy(&pj, d_conf + j, sizeof(float), hipMemcpyDeviceToHost));
                const int decj = spec_cost_.greedy_decision(j, gd, pj, sc_s, pos, gth, floor);
                if (decj >= 0) { produced = decj; break; }
              }
            }
          } else {
            produced = dec0;
          }
          if (produced > 0)
            CK(hipMemcpy(drafts.data(), d_argmax_arr, (size_t)produced * sizeof(int),
                         hipMemcpyDeviceToHost));
          g = std::min(g, produced);
        } else {
          for (int j = 1; j < gd; j++) {
            mtp_step(d_mR, 0, nullptr, true, d_argmax_arr + j - 1,
                     d_argmax_arr + j);
            if (d_conf) enq_draft_conf(d_conf + j);
          }
          CK(hipMemcpy(drafts.data(), d_argmax_arr, (size_t)gd * sizeof(int),
                       hipMemcpyDeviceToHost));
          if (d_conf) g = conf_truncate(g, gd, gth, d_conf);
        }
      } else {
        drafts[0] = mtp_step(d_R, cur);
        if (d_conf) enq_draft_conf(d_conf);
        CK(hipMemcpyAsync(d_mring_ckpt, d_miraw, 512 * 4, hipMemcpyDeviceToDevice,
                          g_str));
        int produced = 1;
        if (d_conf && conf_early && gd > 1) {
          float p0 = 1.f;
          CK(hipMemcpy(&p0, d_conf, sizeof(float), hipMemcpyDeviceToHost));
          float sc_s = 1.f;
          const int dec0 = spec_cost_.greedy_decision(0, gd, p0, sc_s, pos, gth, floor);
          if (dec0 < 0) {
            for (; produced < gd && !(eos && eos->count(drafts[produced - 1])); ++produced) {
              const int j = produced;
              drafts[j] = mtp_step(d_mR, drafts[j - 1]);
              if (eos && eos->count(drafts[j])) { ++produced; break; }
              if (j + 1 < gd || spec_cost_.on || floor > 0.f) {
                enq_draft_conf(d_conf + j);
                float pj = 1.f;
                CK(hipMemcpy(&pj, d_conf + j, sizeof(float), hipMemcpyDeviceToHost));
                const int decj = spec_cost_.greedy_decision(j, gd, pj, sc_s, pos, gth, floor);
                if (decj >= 0) { produced = decj; break; }
              }
            }
          } else {
            produced = dec0;
          }
          g = std::min(g, produced);
        } else {
          for (; produced < gd && !(eos && eos->count(drafts[produced - 1])); ++produced) {
            const int j = produced;
            drafts[j] = mtp_step(d_mR, drafts[j - 1]);
            if (d_conf) enq_draft_conf(d_conf + j);
          }
          g = std::min(g, produced);
          if (d_conf) g = conf_truncate(g, produced, gth, d_conf);
        }
      }
      }
      // Asynchronous and pooled draft bursts already have their ids on host.
      // Keep the first EOS as a proposal so the target can accept or reject it.
      if (eos) {
        for (int j = 0; j < g; ++j)
          if (eos->count(drafts[j])) { g = j + 1; break; }
      }
      auto t1 = std::chrono::steady_clock::now();
      std::vector<int> vt;
      vt.reserve(g + 1);
      vt.push_back(cur);
      for (int j = 0; j < g; j++) vt.push_back(drafts[j]);
      spec_snap = true;  // capture per-row rollback snapshots during verify
      // D2-S2a: the pool's batched verify repacks this slot's snap window at
      // its segment row offset; serial paths (and slot reuse) start at row 0.
      vsnap_row0_ = 0;
      if (!verify_graph_round_try(vt, q + 1, v.data())) {
        // D2-S1a: single-segment verify_segments (bit-identical); the env
        // opt-out and any misfit (multi-slot, oversize) keep the old path.
        static const bool no_vseg =
            getenv("QWENOX_NO_VSEG") && !env_zero("QWENOX_NO_VSEG");
        const VSeg vseg{bound_, &vt, q + 1};
        // D2-S2a: rendezvous verify — the pool's executor already ran this
        // segment (rollback snapshots included) when it returns true; false
        // (dropped / pool idle) -> run the serial verify here.
        if (vseg_pool_fn && vseg_pool_fn(*this, vseg, v.data(), nullptr))
          spec_snap = false;
        else if (no_vseg || !verify_segments(&vseg, 1, v.data())) {
          prefill_batch(vt, q + 1, false, true);
          batch_argmax(g + 1, v.data());
        }
        spec_snap = false;
      } else
        spec_snap = false;
      if (!spec_force.empty())  // v[j] predicts out[out.size() + j]
        for (int j = 0; j <= g; j++)
          if (out.size() + j < spec_force.size()) v[j] = spec_force[out.size() + j];
      auto t2 = std::chrono::steady_clock::now();
      int a = 0;
      while (a < g && drafts[a] == v[a]) a++;
      for (int j = 0; j < g; j++) {
        depth_tot[j]++;
        if (j < a) depth_hits[j]++;
      }
      if (g > 0) gctl.update(g, a);  // γ = 0 rounds carry no draft evidence
      occ.update(g, a);
      rounds++;
      // emit() streams each committed token as it lands; returning false
      // stops the round and leaves THIS token out of the trunk state (eos,
      // or cancel after it was streamed — the next turn re-ingests it via
      // ordinary KV-reuse continuation). d = commit depth: keep
      // drafts[0..d-1]; keep_v = also keep the correction/continuation v[a].
      int d = a;
      bool stop = false, keep_v = true;
      if (emit) {
        for (int j = 0; j < a; j++)
          if (!emit(drafts[j])) { d = j; stop = true; keep_v = false; break; }
        if (!stop && !emit(v[a])) { stop = true; keep_v = false; }
      }
      for (int j = 0; j < d; j++) out.push_back(drafts[j]);
      if (keep_v) out.push_back(v[a]);
      spec_accepted += d;
      live_spec_rounds = rounds;
      live_spec_proposed += g;
      live_spec_commits = spec_accepted + rounds;
      auto t3 = std::chrono::steady_clock::now();
      if (!stop && d == g) {
        gdn_commit(g + 1);  // GDN S: replay all rows (verify left it read-only)
        cur = v[g];  // full accept; state at q+1+g
      } else {
        rollbacks++;
        // Install the state at commit depth d from the verify snapshots —
        // no re-prefill. KV pool entries and pooled indexer keys for the
        // accepted positions were written causally by the verify pass (and
        // rejected positions are rewritten before they can be read), so only
        // the position-mod ring slots polluted by rejected rows are restored
        // from the checkpoint. d_Rb rows 0..d hold the accepted tokens'
        // streams for the MTP ingest below.
        int ngdn = g_cfg.layers - g_cfg.layers / 4;
        gdn_commit(d + 1);  // S after the committed rows (replay)
        CK(hipMemcpyAsync(d_convst, d_csnap + (size_t)(vsnap_row0_ + d) * ngdn * 3 * g_cfg.gdn_nqkv(),
                          (size_t)ngdn * 3 * g_cfg.gdn_nqkv() * 4,
                          hipMemcpyDeviceToDevice, g_str));
        if (ckpt_iraw)
          launch_k_iraw_restore(g_cfg.layers / 4, 1, 1, 128, 0, d_iproj_snap + (size_t)vsnap_row0_ * 128, d_ckpt + (ckpt_S + ckpt_convst + ckpt_ring) / 4, d_iraw, q + 1, q + d + 1, kVSnapRows, g_str);
        const float* ckring = d_ckpt + (ckpt_S + ckpt_convst) / 4;
        for (int p = q + d + 2; p <= q + g + 1; p++)
          CK(hipMemcpyAsync(d_ring + (size_t)(p % 9) * g_cfg.rb(),
                            ckring + (size_t)(p % 9) * g_cfg.rb(), (size_t)g_cfg.rb() * 4,
                            hipMemcpyDeviceToDevice, g_str));
        pos = q + d + 2;
        ple_ringpos = pos % 9;
        CK(hipMemcpyAsync(d_pos, &pos, 4, hipMemcpyHostToDevice, g_str));
        CK(hipMemcpyAsync(d_ringpos, &ple_ringpos, 4, hipMemcpyHostToDevice,
                          g_str));
        // vsnap_row0_ = this slot's d_Rb row base (D2-S2a rendezvous packing;
        // 0 on the serial path).
        restore_dR_row(d, vsnap_row0_);
        cur = v[d];
      }
      if (is_pld) pld_ctl_.update(a, g);
      // Keep committed token history exact regardless of ple_on (used by PLE and jx_ngram).
      chist.resize(chist_sz);
      chist.insert(chist.end(), vt.begin(), vt.begin() + d + 1);
      auto t4 = std::chrono::steady_clock::now();
      // Rebuild MTP KV over committed positions with trunk taps and committed tokens.
      if (is_pld) {
        flush_pending_mtp_ingest();
        if (d > 0)
          CK(hipMemcpyAsync(d_mtap + g_cfg.rb(), spec_taps(d, vsnap_row0_),
                            (size_t)d * g_cfg.rb() * 4, hipMemcpyDeviceToDevice, g_str));
        std::vector<int> mtoks;
        mtoks.reserve((size_t)d + 1);
        mtoks.push_back(cur0);
        for (int j = 0; j < d; j++) mtoks.push_back(drafts[j]);
        mtp_ingest_b(d_mtap, mtoks, d + 1, q);
      } else {
        CK(hipMemcpyAsync(d_miraw, d_mring_ckpt, 512 * 4, hipMemcpyDeviceToDevice,
                          g_str));
        if (d > 0) {
          defer_or_mtp_ingest(spec_taps(d, vsnap_row0_), drafts.data(), d, q + 1, !stop);
        } else {
          mtp_pos = q + 1;
          CK(hipMemcpyAsync(d_mpos, &mtp_pos, 4, hipMemcpyHostToDevice, g_str));
        }
      }
      if (stop) break;
      auto t5 = std::chrono::steady_clock::now();
      t_draft += ms(t0, t1);
      t_verify += ms(t1, t2);
      t_roll += ms(t3, t4);
      t_ingest += ms(t4, t5);
    }
    flush_pending_mtp_ingest();
    double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - T0)
            .count();
    const int spec_commits = spec_accepted + rounds;
    if (!bench_quiet) {
      fprintf(stderr,
              "\nspec: %d tokens in %.2f s = %.1f tok/s | rounds=%d commit/round=%.2f "
              "rollbacks=%d\n",
              (int)out.size(), sec, out.size() / sec, rounds,
              rounds ? (double)spec_commits / rounds : 0.0, rollbacks);
      fprintf(stderr, "spec depth acc:");
      for (int j = 0; j < 8 && depth_tot[j]; j++)
        fprintf(stderr, " %d:%.3f", j + 1, (double)depth_hits[j] / depth_tot[j]);
      fprintf(stderr,
              "\nspec time: draft=%.0fms verify=%.0fms rollback+reprefill=%.0fms "
              "ingest=%.0fms\n",
              t_draft, t_verify, t_roll, t_ingest);
      if (pld_ctl_.rounds > 0 || pld_ctl_.ceded > 0)
        fprintf(stderr, "spec pld: rounds=%ld drafted=%ld accepted=%ld ceded=%ld\n",
                pld_ctl_.rounds, pld_ctl_.drafted, pld_ctl_.accepted, pld_ctl_.ceded);
    }
    gctl.report("spec");
    occ.report("spec");
    last_spec_rounds = rounds;
    last_spec_commit = spec_commits;
    last_spec_proposed = live_spec_proposed;
    last_spec_rollbacks = rollbacks;
    return out;
  }

  // Chain speculative driver (llama.cpp common/speculative.cpp style): every
  // round asks the ngram table first; an empty draft hands the round to MTP.
  // Both drafters stay live — ngram observes every round, and ngram rounds
  // patch the MTP KV over the committed positions — so either can draft the
  // next round. Round-start invariant (same as spec_loop): mtp_pos = pos-1,
  // MTP KV covers 0..pos-2, d_R = h_{pos-1} pending pairing with cur.
  std::vector<int> spec_loop_chain(int cur, int gen, int gamma,
      const std::function<bool(int)>& emit = nullptr, bool limit_gamma = true) {
    last_spec_rounds = last_spec_commit = last_spec_rollbacks =
        last_spec_proposed = 0;
    last_ng_rounds = last_ng_proposed = last_ng_accepted = 0;
    live_spec_rounds = live_spec_commits = live_spec_proposed = 0;
    std::vector<int> out;
    out.reserve(std::max(0, gen));
    const int maxg = std::min({64, std::max(1, ngram.n_max), maxbatch - 1});
    GammaCtl gctl(std::max(0, gamma), false, spec_cost_.on ? kSpecConfMax : 4);  // 0 = adaptive MTP rounds
    std::vector<int> drafts(8), v(9);
    int depth_hits[8] = {0}, depth_tot[8] = {0};
    int accepted = 0, ng_rounds = 0, mtp_rounds = 0, ng_roll = 0, mtp_roll = 0;
    double verify_ms = 0, replay_ms = 0;
    // D2-S2c 瓶颈分析：MTP 轮三段耗时（verify 段含会合等待）。
    double mtp_draft_ms = 0, mtp_vrfy_ms = 0, mtp_commit_ms = 0;
    // ngram verify chunking: QWENOX_NGRAM_CHUNK=0 keeps the legacy single-pass
    // 65-row verify; N pins the chunk size; unset adapts within [8,64]
    // (init 16), doubling after fully-accepted rounds, halving after rejects.
    // The level is a Model member shared with the sampling chain and kept
    // across requests (workload property, not per-request).
    ng_chunk_init();
    auto elapsed = [](auto t) {
      return std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t).count();
    };
    auto verify_ng = [&](const std::vector<int>& tokens, int base) {
      ngram_verify_active = true;
      prefill_batch(tokens, base, ngram_legacy_final, true);
      ngram_verify_active = false;
      if (!ple_on) chist.insert(chist.end(), tokens.begin(), tokens.end());
    };
    auto T0 = std::chrono::steady_clock::now();
    // D2-S2c: count this worker for the WHOLE chain loop (same shape as
    // spec_loop's VrActive). Per-MTP-round counting was dead: the round body
    // runs only while holding the GPU turn, so the count never exceeded 1 and
    // chain rounds never joined the rendezvous. ngram rounds excuse
    // themselves per round (VrExcuse) — they never submit, so counting them
    // would stall the all-arrived trigger until every timeout.
    struct VrLoop {
      GpuModel& m;
      VrLoop(GpuModel& m) : m(m) { m.vseg_round_enter(); }
      ~VrLoop() { m.vseg_round_exit(); }
    } vr_loop(*this);
    struct VrExcuse {
      GpuModel& m;
      VrExcuse(GpuModel& m) : m(m) { m.vseg_round_exit(); }
      ~VrExcuse() { m.vseg_round_enter(); }
    };
    // D2-S3c: draft rendezvous membership mirrors the verify one -- ngram
    // rounds never submit an MTP draft, so they excuse themselves per round.
    const bool dr_on = dr_round_enter_fn && dr_worker_ok();
    OccGamma occ(false, nslots, dr_on);
    struct DrLoop {
      GpuModel& m;
      bool on;
      DrLoop(GpuModel& m, bool on) : m(m), on(on) {
        if (on) m.dr_round_enter();
      }
      ~DrLoop() { if (on) m.dr_round_exit(); }
    } dr_loop(*this, dr_on);
    struct DrExcuse {
      GpuModel& m;
      bool on;
      DrExcuse(GpuModel& m, bool on) : m(m), on(on) {
        if (on) m.dr_round_exit();
      }
      ~DrExcuse() { if (on) m.dr_round_enter(); }
    };
    while ((int)out.size() < gen && pos < maxctx) {
      yield_point();  // round top: only persistent slot state is live
      if (chist.size() != (size_t)pos)
        throw std::runtime_error(
            "chain: token history and trunk position disagree");
      ngram.observe(chist);
      jx_ngram.observe(chist);  // 联合起草的短窗表同步学习
      // Same budget math as the pure-ngram loop: one slot stays for the
      // target-model continuation, never verify past gen or maxctx.
      int want = std::min({maxg, gen - (int)out.size() - 1, maxctx - pos - 1});
      const bool ng_open = ng_gate.open();
      if (ng_open && ng_gate.probing())
        want = std::min(want, std::max(8, ngram.n_min));
      std::vector<int> draft =
          (want > 0 && ng_open)
              ? ngram.draft(chist, cur, want)
              : std::vector<int>{};
      bool stop = false;
      if (!draft.empty()) flush_pending_mtp_ingest();
      if (!draft.empty() && ng_legacy) {
        // ---- ngram round: long draft, whole-state checkpoint + replay ----
        // Never submits to the rendezvous: excuse this worker for the round.
        VrExcuse vr_x(*this);
        DrExcuse dr_x(*this, dr_on);
        const int base = pos;
        const size_t history_size = chist.size();
        // Stash h_{base-1} (d_R) for the MTP patch below: prefill_batch
        // overwrites d_R with its last row. d_mtap is idle outside prefill.
        CK(hipMemcpyAsync(d_mtap, d_R, (size_t)g_cfg.rb() * 4, hipMemcpyDeviceToDevice,
                          g_str));
        ngram_ckpt_save();
        std::vector<int> tokens{cur};
        tokens.insert(tokens.end(), draft.begin(), draft.end());
        auto t = std::chrono::steady_clock::now();
        verify_ng(tokens, base);
        std::vector<int> targets(tokens.size());
        batch_argmax((int)tokens.size(), targets.data());
        verify_ms += elapsed(t);
        int a = 0;
        while (a < (int)draft.size() && draft[a] == targets[a]) ++a;
        int keep = a;
        for (int j = 0; j < a; ++j) {
          if (emit && !emit(draft[j])) { keep = j; stop = true; break; }
          out.push_back(draft[j]);
        }
        if (!stop) {
          if (emit && !emit(targets[a])) stop = true;
          else out.push_back(targets[a]);
        }
        if (keep != (int)draft.size()) {
          // Restore every overwritten position-mod state, then replay exactly
          // [cur, accepted drafts] (same as spec_loop_ngram).
          t = std::chrono::steady_clock::now();
          ngram_ckpt_restore();
          chist.resize(history_size);
          pos = base;
          ple_ringpos = base % 9;
          CK(hipMemcpyAsync(d_pos, &pos, 4, hipMemcpyHostToDevice, g_str));
          CK(hipMemcpyAsync(d_ringpos, &ple_ringpos, 4, hipMemcpyHostToDevice,
                            g_str));
          tokens.resize(keep + 1);
          verify_ng(tokens, base);
          CK(hipStreamSynchronize(g_str));
          replay_ms += elapsed(t);
          ++ng_roll;
        }
        cur = targets[keep];
        accepted += keep;
        ++ng_rounds;
        ng_gate.update(keep, (int)draft.size());
        last_spec_proposed += (int)draft.size();
        ++last_ng_rounds;
        last_ng_proposed += (int)draft.size();
        last_ng_accepted += keep;
        // Patch the MTP KV over committed positions base-1..base+keep-1: tap
        // row 0 = stashed h_{base-1} paired with cur; rows 1..keep = d_Rb
        // rows 0..keep-1 (the committed tokens' trunk streams — the replay
        // re-generated them on partial accept). This restores the round-start
        // invariant (mtp_pos = pos-1), keeping MTP drafts live for later
        // rounds. d_R itself already holds h_{pos-1} (verify/replay leave the
        // last processed row's stream there; mtp_ingest_b does not touch it).
        if (keep > 0)
          CK(hipMemcpyAsync(d_mtap + g_cfg.rb(), spec_taps(keep),
                            (size_t)keep * g_cfg.rb() * 4, hipMemcpyDeviceToDevice,
                            g_str));
        mtp_ingest_b(d_mtap,
                     std::vector<int>(tokens.begin(),
                                      tokens.begin() + keep + 1),
                     keep + 1, base - 1);
      } else if (!draft.empty()) {
        // ---- ngram round: chunked verify, tokens emit as each chunk ----
        // accepts. A rejection restores only this chunk's checkpoint and
        // replays its committed prefix (bounded by ng_cs), replacing the
        // legacy 65-row verify + keep-sized replay. ng_cs doubles after a
        // fully-accepted round (hot tables return to single-pass 65-row
        // throughput) and halves after a rejection. MTP KV is patched per
        // chunk while its d_Rb rows are still live; d_mtap row 0 carries the
        // h_{base-1} stash for the chunk about to verify (verify/replay never
        // touch d_mtap — mtp_tap_capture is off outside prefill).
        // Never submits to the rendezvous: excuse this worker for the round.
        VrExcuse vr_x(*this);
        DrExcuse dr_x(*this, dr_on);
        CK(hipMemcpyAsync(d_mtap, d_R, (size_t)g_cfg.rb() * 4, hipMemcpyDeviceToDevice,
                          g_str));
        int cur_c = cur, keep_round = 0;
        bool round_full = true;
        int di = 0;
        while (di < (int)draft.size()) {
          const int cs = std::min(ng_cs, (int)draft.size() - di);
          const int base = pos;
          const size_t history_size = chist.size();
          ngram_ckpt_save();
          std::vector<int> tokens{cur_c};
          tokens.insert(tokens.end(), draft.begin() + di,
                        draft.begin() + di + cs);
          auto t = std::chrono::steady_clock::now();
          verify_ng(tokens, base);
          std::vector<int> targets(tokens.size());
          batch_argmax((int)tokens.size(), targets.data());
          verify_ms += elapsed(t);
          int a = 0;
          while (a < cs && draft[di + a] == targets[a]) ++a;
          int keep = a;
          for (int j = 0; j < a; ++j) {
            if (emit && !emit(draft[di + j])) { keep = j; stop = true; break; }
            out.push_back(draft[di + j]);
          }
          if (!stop) {
            if (emit && !emit(targets[a])) stop = true;
            else out.push_back(targets[a]);
          }
          if (keep != cs) {
            // Mid-chunk rejection (or consumer stop): rows keep+1..cs
            // polluted the state — restore this chunk's checkpoint and
            // replay exactly its committed prefix. The round ends here.
            t = std::chrono::steady_clock::now();
            ngram_ckpt_restore();
            chist.resize(history_size);
            pos = base;
            ple_ringpos = base % 9;
            CK(hipMemcpyAsync(d_pos, &pos, 4, hipMemcpyHostToDevice, g_str));
            CK(hipMemcpyAsync(d_ringpos, &ple_ringpos, 4,
                              hipMemcpyHostToDevice, g_str));
            tokens.resize(keep + 1);
            verify_ng(tokens, base);
            CK(hipStreamSynchronize(g_str));
            replay_ms += elapsed(t);
            ++ng_roll;
            round_full = false;
          }
          // MTP patch for this chunk's committed positions (same tap layout
          // as the legacy round: row 0 = stash, rows 1..keep = d_Rb rows).
          if (keep > 0)
            CK(hipMemcpyAsync(d_mtap + g_cfg.rb(), spec_taps(keep),
                              (size_t)keep * g_cfg.rb() * 4,
                              hipMemcpyDeviceToDevice, g_str));
          mtp_ingest_b(d_mtap,
                       std::vector<int>(tokens.begin(),
                                        tokens.begin() + keep + 1),
                       keep + 1, base - 1);
          keep_round += keep;
          cur_c = targets[keep];
          if (!round_full || stop) break;
          // Chunk fully accepted: the continuation targets[cs] fills the
          // position the next draft token proposes. Chain into the next
          // chunk only when it equals that draft token (a mismatch is a
          // boundary rejection: the correction is already committed, the
          // state is clean, and the round ends without a replay).
          if (di + cs >= (int)draft.size()) break;  // bonus row: draft done
          if (targets[cs] != draft[di + cs]) { round_full = false; break; }
          ++keep_round;  // the splice committed draft[di+cs] as a draft
          di += cs + 1;
          // Stash h_{pos-1} (d_R = the accepted chunk's last row) as the next
          // chunk's tap pair before its verify overwrites d_R.
          CK(hipMemcpyAsync(d_mtap, d_R, (size_t)g_cfg.rb() * 4, hipMemcpyDeviceToDevice,
                            g_str));
        }
        cur = cur_c;
        accepted += keep_round;
        ++ng_rounds;
        ng_gate.update(keep_round, (int)draft.size());
        last_spec_proposed += (int)draft.size();
        ++last_ng_rounds;
        last_ng_proposed += (int)draft.size();
        last_ng_accepted += keep_round;
        if (!ng_cs_fixed) {
          if (round_full && (int)draft.size() > ng_cs)
            ng_cs = std::min(64, ng_cs * 2);
          else if (!round_full)
            ng_cs = std::max(8, ng_cs / 2);
        }
      } else {
        // ---- MTP round (ngram table missed): short draft, snapshot rollback
        // ---- (same machinery as spec_loop). This worker is counted by the
        // ---- loop-scope VrLoop; the rendezvous happens at the verify below.
        int q = pos - 1;
        int g = std::min({gctl.cur,
                          gen - (int)out.size(), maxctx - pos - 1});
        if (g < 1) break;  // context edge: no room for even one draft
        // Shared row budget + occupancy γ, as spec_loop (may return 0: the
        // round still drafts one step to keep the MTP KV, verifies cur only).
        g = occ.pick(g, vseg_active_fn ? vseg_active_fn() : 1, (int)kVSnapRows);
        const int gd = std::max(1, g);
        size_t chist_sz = chist.size();
        mtp_ckpt_save();
        auto t0 = std::chrono::steady_clock::now();
        // D2-S3c: rendezvous draft (see spec_loop); false -> serial burst.
        const bool dr_done =
            dr_on && dr_pool_fn(*this, DrSeg{bound_, gd, cur, drafts.data()});
        if (!dr_done) {
        flush_pending_mtp_ingest();
        // draft 1's indexer ring rows are truth; later drafts pollute them.
        // 置信度门控：同 spec_loop，逐步写 top-1 概率，突发结束一次读回。
        const float gth = greedy_conf();
        const float floor = greedy_verify_floor();
        float* d_conf = (gth > 0.f || spec_cost_.on) ? conf_arr() : nullptr;
        const int dvn_conf = q2_dv_on ? 2048 : n_dv > 0 ? n_dv
                             : draft_vocab > 0 ? std::min(draft_vocab, g_cfg.vocab) : g_cfg.vocab;
        static const bool conf_early = !env_zero("QWENOX_CONF_EARLY_STOP");
        if (draft_desync) {
          mtp_step(d_R, cur, nullptr, true, nullptr, d_argmax_arr);
          if (d_conf) top1_prob_enq(d_logits, dvn_conf, d_conf, g_str);
          CK(hipMemcpyAsync(d_mring_ckpt, d_miraw, 512 * 4,
                            hipMemcpyDeviceToDevice, g_str));
          if (d_conf && conf_early && gd > 1) {
            int produced = 1;
            float p0 = 1.f;
            CK(hipMemcpy(&p0, d_conf, sizeof(float), hipMemcpyDeviceToHost));
            float sc_s = 1.f;
            const int dec0 = spec_cost_.greedy_decision(0, gd, p0, sc_s, pos, gth, floor);
            if (dec0 < 0) {
              for (; produced < gd; ++produced) {
                const int j = produced;
                mtp_step(d_mR, 0, nullptr, true, d_argmax_arr + j - 1,
                         d_argmax_arr + j);
                if (j + 1 < gd || spec_cost_.on || floor > 0.f) {
                  top1_prob_enq(d_logits, dvn_conf, d_conf + j, g_str);
                  float pj = 1.f;
                  CK(hipMemcpy(&pj, d_conf + j, sizeof(float), hipMemcpyDeviceToHost));
                  const int decj = spec_cost_.greedy_decision(j, gd, pj, sc_s, pos, gth, floor);
                  if (decj >= 0) { produced = decj; break; }
                }
              }
            } else {
              produced = dec0;
            }
            if (produced > 0)
              CK(hipMemcpy(drafts.data(), d_argmax_arr, (size_t)produced * sizeof(int),
                           hipMemcpyDeviceToHost));
            g = std::min(g, produced);
          } else {
            for (int j = 1; j < gd; j++) {
              mtp_step(d_mR, 0, nullptr, true, d_argmax_arr + j - 1,
                       d_argmax_arr + j);
              if (d_conf) top1_prob_enq(d_logits, dvn_conf, d_conf + j, g_str);
            }
            CK(hipMemcpy(drafts.data(), d_argmax_arr, (size_t)gd * sizeof(int),
                         hipMemcpyDeviceToHost));
            if (d_conf) g = conf_truncate(g, gd, gth, d_conf);
          }
        } else {
          drafts[0] = mtp_step(d_R, cur);
          if (d_conf) top1_prob_enq(d_logits, dvn_conf, d_conf, g_str);
          CK(hipMemcpyAsync(d_mring_ckpt, d_miraw, 512 * 4,
                            hipMemcpyDeviceToDevice, g_str));
          if (d_conf && conf_early && gd > 1) {
            int produced = 1;
            float p0 = 1.f;
            CK(hipMemcpy(&p0, d_conf, sizeof(float), hipMemcpyDeviceToHost));
            float sc_s = 1.f;
            const int dec0 = spec_cost_.greedy_decision(0, gd, p0, sc_s, pos, gth, floor);
            if (dec0 < 0) {
              for (; produced < gd; ++produced) {
                const int j = produced;
                drafts[j] = mtp_step(d_mR, drafts[j - 1]);
                if (j + 1 < gd || spec_cost_.on || floor > 0.f) {
                  top1_prob_enq(d_logits, dvn_conf, d_conf + j, g_str);
                  float pj = 1.f;
                  CK(hipMemcpy(&pj, d_conf + j, sizeof(float), hipMemcpyDeviceToHost));
                  const int decj = spec_cost_.greedy_decision(j, gd, pj, sc_s, pos, gth, floor);
                  if (decj >= 0) { produced = decj; break; }
                }
              }
            } else {
              produced = dec0;
            }
            g = std::min(g, produced);
          } else {
            for (int j = 1; j < gd; j++) {
              drafts[j] = mtp_step(d_mR, drafts[j - 1]);
              if (d_conf) top1_prob_enq(d_logits, dvn_conf, d_conf + j, g_str);
            }
            if (d_conf) g = conf_truncate(g, gd, gth, d_conf);
          }
        }
        }
        // 联合起草（QWENOX_JOINT）：MTP 链定稿后按扩展历史（chist + cur +
        // 已草稿）再查一次 ngram 表，命中的接续接在链尾，同一轮 verify。
        // 轮首表未命中不代表扩展后也不命中（草稿把窗口推回重复区）。总链长
        // 仍封顶 8（kVSnapRows 9 行不变），输出与串行逐字节一致。
        // 与其他槽会合验证时每段至多 8 行（prefill_chunk_vseg 的 P≤8 守卫），
        // 总链长封顶 7：一段 9 行会让整批退回逐段串行验证（MarkPC 11-09：
        // C2 每轮 "batched verify refused"，聚合低于单路）。
        const int jcap = (vseg_active_fn && vseg_active_fn() > 1) ? 7 : 8;
        if (joint_on() && g >= 1 && g < jcap && ng_open && want > g) {
          std::vector<int64_t> ext(chist.begin(), chist.end());
          ext.push_back(cur);
          for (int j = 0; j + 1 < g; j++) ext.push_back(drafts[j]);
          std::vector<int> cont =
              jx_ngram.draft(ext, drafts[g - 1], std::min(jcap - g, want - g));
          for (int t : cont) {
            if (g >= jcap) break;
            drafts[g++] = t;
          }
        }
        std::vector<int> vt;
        vt.reserve(g + 1);
        vt.push_back(cur);
        for (int j = 0; j < g; j++) vt.push_back(drafts[j]);
        auto t1 = std::chrono::steady_clock::now();
        mtp_draft_ms += elapsed(t0);
        spec_snap = true;  // capture per-row rollback snapshots during verify
        vsnap_row0_ = 0;  // D2-S2a: serial verify always packs at row 0
        if (!verify_graph_round_try(vt, q + 1, v.data())) {
          // D2-S2b: rendezvous verify (same shape as spec_loop); false ->
          // this slot runs the serial verify itself.
          const VSeg vseg{bound_, &vt, q + 1};
          if (vseg_pool_fn && vseg_pool_fn(*this, vseg, v.data(), nullptr))
            spec_snap = false;
          else {
            static const bool no_vseg =
                getenv("QWENOX_NO_VSEG") && !env_zero("QWENOX_NO_VSEG");
            if (no_vseg || !verify_segments(&vseg, 1, v.data())) {
              prefill_batch(vt, q + 1, false, true);
              batch_argmax(g + 1, v.data());
            }
            spec_snap = false;
          }
        } else
          spec_snap = false;
        mtp_vrfy_ms += elapsed(t1);  // 含会合等待（池内等同伴到齐/超时）
        auto t2 = std::chrono::steady_clock::now();
        int a = 0;
        while (a < g && drafts[a] == v[a]) a++;
        for (int j = 0; j < g; j++) {
          depth_tot[j]++;
          if (j < a) depth_hits[j]++;
        }
        if (g > 0) gctl.update(g, a);  // γ = 0 rounds carry no draft evidence
        occ.update(g, a);
        ++mtp_rounds;
        last_spec_proposed += g;
        int d = a;
        bool keep_v = true;
        if (emit) {
          for (int j = 0; j < a; j++)
            if (!emit(drafts[j])) { d = j; stop = true; keep_v = false; break; }
          if (!stop && !emit(v[a])) { stop = true; keep_v = false; }
        }
        for (int j = 0; j < d; j++) out.push_back(drafts[j]);
        if (keep_v) out.push_back(v[a]);
        accepted += d;
        if (!stop && d == g) {
          gdn_commit(g + 1);  // GDN S: replay all rows (verify left it read-only)
        cur = v[g];  // full accept; state at q+1+g
        } else {
          ++mtp_roll;
          // Install the state at commit depth d from the verify snapshots —
          // identical to spec_loop's rollback.
          int ngdn = g_cfg.layers - g_cfg.layers / 4;
          gdn_commit(d + 1);  // S after the committed rows (replay)
          CK(hipMemcpyAsync(d_convst, d_csnap + (size_t)(vsnap_row0_ + d) * ngdn * 3 * g_cfg.gdn_nqkv(),
                            (size_t)ngdn * 3 * g_cfg.gdn_nqkv() * 4,
                            hipMemcpyDeviceToDevice, g_str));
          if (ckpt_iraw)
            launch_k_iraw_restore(g_cfg.layers / 4, 1, 1, 128, 0, d_iproj_snap + (size_t)vsnap_row0_ * 128, d_ckpt + (ckpt_S + ckpt_convst + ckpt_ring) / 4, d_iraw, q + 1, q + d + 1, kVSnapRows, g_str);
          const float* ckring = d_ckpt + (ckpt_S + ckpt_convst) / 4;
          for (int p = q + d + 2; p <= q + g + 1; p++)
            CK(hipMemcpyAsync(d_ring + (size_t)(p % 9) * g_cfg.rb(),
                              ckring + (size_t)(p % 9) * g_cfg.rb(), (size_t)g_cfg.rb() * 4,
                              hipMemcpyDeviceToDevice, g_str));
          pos = q + d + 2;
          ple_ringpos = pos % 9;
          CK(hipMemcpyAsync(d_pos, &pos, 4, hipMemcpyHostToDevice, g_str));
          CK(hipMemcpyAsync(d_ringpos, &ple_ringpos, 4, hipMemcpyHostToDevice,
                            g_str));
          // vsnap_row0_ = this slot's d_Rb row base (D2-S2 rendezvous
          // packing; 0 on the serial path).
          restore_dR_row(d, vsnap_row0_);
          cur = v[d];
        }
        // Committed-token history: rebuild explicitly so it is right whether
        // or not ple_on made the verify append (spec_loop relies on ple_on).
        chist.resize(chist_sz);
        chist.insert(chist.end(), vt.begin(), vt.begin() + d + 1);
        // MTP self-repair over committed positions q+1..q+d (as spec_loop).
        CK(hipMemcpyAsync(d_miraw, d_mring_ckpt, 512 * 4,
                          hipMemcpyDeviceToDevice, g_str));
        if (d > 0) {
          defer_or_mtp_ingest(spec_taps(d, vsnap_row0_), drafts.data(), d, q + 1, !stop);
        } else {
          mtp_pos = q + 1;
          CK(hipMemcpyAsync(d_mpos, &mtp_pos, 4, hipMemcpyHostToDevice, g_str));
        }
        mtp_commit_ms += elapsed(t2);
      }
      ++last_spec_rounds;
      live_spec_rounds = last_spec_rounds;
      live_spec_commits = accepted + last_spec_rounds;
      live_spec_proposed = last_spec_proposed;
      if (stop) break;
    }
    flush_pending_mtp_ingest();
    double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - T0)
            .count();
    last_spec_commit = accepted + last_spec_rounds;
    last_spec_rollbacks = ng_roll + mtp_roll;
    fprintf(stderr,
            "%s chain: %d tokens in %.2f s = %.1f tok/s | rounds=%d (ngram=%d "
            "mtp=%d) commit/round=%.2f accepted=%d proposed=%d rollbacks=%d\n",
            log_ts(), (int)out.size(), sec, sec > 0 ? out.size() / sec : 0.0,
            last_spec_rounds, ng_rounds, mtp_rounds,
            last_spec_rounds ? (double)last_spec_commit / last_spec_rounds : 0.0,
            accepted, last_spec_proposed, last_spec_rollbacks);
    if (mtp_rounds) {
      fprintf(stderr, "chain mtp depth acc:");
      for (int j = 0; j < 8 && depth_tot[j]; j++)
        fprintf(stderr, " %d:%.3f", j + 1, (double)depth_hits[j] / depth_tot[j]);
      fprintf(stderr, "\n");
      // D2-S2c: per-phase ms/round (verify 段含会合等待；残差 = 轮转等待 +
      // ngram 轮 + emit)。
      fprintf(stderr,
              "chain mtp ms/round: draft=%.1f verify=%.1f commit=%.1f "
              "other=%.1f\n",
              mtp_draft_ms / mtp_rounds, mtp_vrfy_ms / mtp_rounds,
              mtp_commit_ms / mtp_rounds,
              (sec * 1000.0 - mtp_draft_ms - mtp_vrfy_ms - mtp_commit_ms -
               verify_ms - replay_ms) /
                  last_spec_rounds);
      gctl.report("chain");
      occ.report("chain");
    }
    return out;
  }

  template <typename Sampler>
  void sample_draft_burst(int cur, int& g, int gd, Sampler& sampler,
                          Sampler& draft_sampler, bool smg, bool dr_on,
                          std::vector<int>& drafts, std::vector<float>& draft_lps,
                          std::vector<std::vector<float>>& q_rows,
                          std::vector<typename Sampler::SDist>& q_sd,
                          std::vector<char>& q_sparse,
                          const std::unordered_set<int>* eos = nullptr) {
    // Draw draft j from its logits row. src: d_logits after the serial
    // mtp_step, a batched step's row of d_logits_b (C7), or nullptr when
    // the serial dense mtp_step already filled q_rows[j]. False = stop
    // drafting after this step (sampled / spec_cost gate), g = dec (j or j+1).
    float sc_s = 1.f;
    auto draw = [&](int j, const float* src) -> bool {
      bool dense = true;
      if (smg) {
        // A batched step runs between peers' rounds: re-upload this
        // request's correction lists first (no-op without bias/penalties).
        if (src != d_logits) sms_round_shared(sampler);
        if (sms_topk_rows(const_cast<float*>(src), g_cfg.vocab, 1, sampler.top_k, false,
                          sms_out_ids.data(), sms_out_vals.data())) {
          dense = false;
        } else {
          // Candidate overflow: go dense on the raw row (sms_topk_rows
          // only reads it; the serial path regenerates it as before).
          if (src == d_logits)
            gemv(dlm_on ? w_dlm : wview(ckpt.at("lm_head.weight")), d_x, d_logits);
          q_rows[j].resize(g_cfg.vocab);
          CK(hipMemcpy(q_rows[j].data(), src, (size_t)g_cfg.vocab * 4,
                       hipMemcpyDeviceToHost));
        }
      } else if (src) {
        q_rows[j].resize(g_cfg.vocab);
        CK(hipMemcpy(q_rows[j].data(), src, (size_t)g_cfg.vocab * 4,
                     hipMemcpyDeviceToHost));
      }
      // Provisional drafts stay out of the penalty history (as
      // spec_loop_sample): q_rows[j]/q_sd[j] records the distribution.
      if (dense) {
        draft_sampler.prepare(q_rows[j]);
        drafts[j] =
            draft_sampler.draw_prepared(q_rows[j], &draft_lps[j], false);
      } else {
        sms_prep(draft_sampler, 0, true, q_sd[j]);
        drafts[j] =
            draft_sampler.draw_sparse(q_sd[j], &draft_lps[j], false);
        q_sparse[j] = 1;
      }
      if (g <= 0) return false;
      if (eos && eos->count(drafts[j])) {
        g = j + 1;
        return false;
      }
      const int dec = spec_conf_decide(j, g, q_sparse[j] ? &q_sd[j].pr : nullptr,
                                       q_rows[j], draft_lps[j], &sc_s);
      if (dec >= 0) {
        g = dec;
        return false;
      }
      return true;
    };
    // C7: one batched pass per step across the rendezvous members (the
    // executor calls draw on our row; logits are the serial ones bit for
    // bit, so seeded output does not depend on batching); false = this
    // round keeps the serial burst below.
    bool dr_done = false;
    if (dr_on) {
      const std::function<bool(int, const float*, int&)> step =
          [&](int j, const float* row, int& tok) {
            const bool more = draw(j, row);
            tok = drafts[j];
            return more;
          };
      const bool no_corr =
          smg && sampler.bias.empty() &&
          !(sampler.llama_penalties ? sampler.llama.active()
                                    : (sampler.presence != 0.0f || sampler.frequency != 0.0f));
      const std::function<bool(int, int, int&)> step_sparse =
          [&](int j, int sms_row, int& tok) {
            sms_prep(draft_sampler, sms_row, true, q_sd[j]);
            drafts[j] = draft_sampler.draw_sparse(q_sd[j], &draft_lps[j], false);
            q_sparse[j] = 1;
            tok = drafts[j];
            if (g <= 0) return false;
            if (eos && eos->count(drafts[j])) {
              g = j + 1;
              return false;
            }
            const int dec = spec_conf_decide(j, g, &q_sd[j].pr, q_rows[j], draft_lps[j], &sc_s);
            if (dec >= 0) {
              g = dec;
              return false;
            }
            return true;
          };
      dr_done = dr_pool_fn(
          *this, DrSeg{bound_, gd, cur, drafts.data(), &step,
                       no_corr ? sampler.top_k : 0, no_corr ? &step_sparse : nullptr});
      // peers ran while we waited: restore our lists for the verify below
      if (smg) sms_round_shared(sampler);
    }
    if (dr_done) return;
    flush_pending_mtp_ingest();
    for (int j = 0; j < gd; j++) {
      bool more = true;
      if (smg) {
        const int gres = mtp_step_sample_graph(
            j ? d_mR : d_R, j ? drafts[j - 1] : cur, sampler.top_k,
            sms_out_ids.data(), sms_out_vals.data());
        if (gres == 1) {
          sms_prep(draft_sampler, 0, true, q_sd[j]);
          drafts[j] = draft_sampler.draw_sparse(q_sd[j], &draft_lps[j], false);
          q_sparse[j] = 1;
          if (eos && eos->count(drafts[j])) {
            g = j + 1;
            more = false;
          } else {
            const int dec = spec_conf_decide(j, g, &q_sd[j].pr, q_rows[j], draft_lps[j], &sc_s);
            if (dec >= 0) { g = dec; more = false; }
          }
        } else if (gres == 0) {
          // Candidate overflow: d_logits is pristine; run dense draw on it.
          if (n_dv > 0) {
            const int count = q2_dv_on ? 2048 : n_dv;
            std::vector<float> sub((size_t)count);
            CK(hipMemcpy(sub.data(), d_logits, (size_t)count * 4, hipMemcpyDeviceToHost));
            q_rows[j].assign(g_cfg.vocab, -1e30f);
            const int* ids = q2_dv_on ? p_q2_out_ids : h_dv_ids.data();
            for (int ii = 0; ii < count; ii++)
              if (std::isfinite(sub[ii])) q_rows[j][ids[ii]] = sub[ii];
          } else {
            q_rows[j].resize(g_cfg.vocab);
            CK(hipMemcpy(q_rows[j].data(), d_logits, (size_t)g_cfg.vocab * 4,
                         hipMemcpyDeviceToHost));
          }
          draft_sampler.prepare(q_rows[j]);
          drafts[j] = draft_sampler.draw_prepared(q_rows[j], &draft_lps[j], false);
          if (eos && eos->count(drafts[j])) {
            g = j + 1;
            more = false;
          } else {
            const int dec = spec_conf_decide(j, g, nullptr, q_rows[j], draft_lps[j], &sc_s);
            if (dec >= 0) { g = dec; more = false; }
          }
        } else {
          mtp_step(j ? d_mR : d_R, j ? drafts[j - 1] : cur, nullptr, false);
          more = draw(j, d_logits);
        }
      } else {
        mtp_step(j ? d_mR : d_R, j ? drafts[j - 1] : cur, &q_rows[j]);
        more = draw(j, nullptr);
      }
      if (j == 0) {
        // Draft 1's indexer ring rows are truth; later drafts pollute.
        CK(hipMemcpyAsync(d_mring_ckpt, d_miraw, 512 * 4,
                          hipMemcpyDeviceToDevice, g_str));
      }
      if (!more) break;
    }
  }

  // Copy this slot's verify rows before the executor lends the GPU to another
  // worker. The sampling buffers and correction lists are otherwise shared.
  template <typename Sampler>
  bool sample_verify_pool(const std::vector<int>& vt, int base, Sampler& sampler,
                          bool smg, std::vector<int>& pool_ids,
                          std::vector<float>& pool_vals, std::vector<float>& verify_logits,
                          bool& sparse) {
    const int P = (int)vt.size();
    const std::function<void(int)> post = [&](int r0) {
      float* rows = d_logits_b + (size_t)r0 * g_cfg.vocab;
      sparse = false;
      if (smg && sms_round_shared(sampler)) {
        const int pfx = sms_prefix_upload(sampler, vt.data() + 1, 0, P);
        if (pfx >= 0) {
          pool_ids.resize((size_t)P * sampler.top_k);
          pool_vals.resize((size_t)P * sampler.top_k);
          sparse = sms_topk_rows(rows, g_cfg.vocab, P, sampler.top_k, pfx > 0,
                                 pool_ids.data(), pool_vals.data());
        }
      }
      if (!sparse) {
        verify_logits.resize((size_t)P * g_cfg.vocab);
        CK(hipMemcpy(verify_logits.data(), rows,
                     verify_logits.size() * sizeof(float),
                     hipMemcpyDeviceToHost));
      }
    };
    const VSeg seg{bound_, &vt, base};
    // A lone worker never lends its turn. A refused batch may already have
    // lent it, so restore this request's corrections before serial fallback.
    if (vseg_active_fn && vseg_active_fn() <= 1) return false;
    if (!vseg_pool_fn(*this, seg, nullptr, &post)) {
      vsnap_row0_ = 0;
      if (smg) sms_round_shared(sampler);
      return false;
    }
    if (sparse) {
      std::copy(pool_ids.begin(), pool_ids.end(), sms_out_ids.begin());
      std::copy(pool_vals.begin(), pool_vals.end(), sms_out_vals.begin());
    }
    return true;
  }

  // Sampling speculative decode. The sampler supplies normalized filtered
  // distributions, independent draft/accept RNG streams, and residual draws.
  // Accepted draft tokens use p/q rejection sampling; a rejection draws from
  // normalized max(p-q, 0), while full acceptance draws the verify continuation.
  template <typename Sampler>
  std::vector<int> spec_loop_sample(
      int cur, int gen, int gamma, Sampler& sampler,
      const std::function<bool(int, float)>& emit = nullptr,
      bool limit_gamma = true, const std::unordered_set<int>* eos = nullptr,
      bool pool_verify = false, bool pool_draft = false) {
    last_spec_rounds = last_spec_commit = last_spec_rollbacks = 0;
    last_ng_rounds = last_ng_proposed = last_ng_accepted = 0;
    live_spec_rounds = live_spec_commits = live_spec_proposed = 0;
    std::vector<int> out;
    out.reserve(gen + 1);
    GammaCtl gctl(gamma, true);
    std::vector<int> drafts(8);
    std::vector<float> draft_lps(8), verify_logits, p_row(g_cfg.vocab);
    std::vector<std::vector<float>> q_rows(8);
    std::vector<int> pool_ids;
    std::vector<float> pool_vals;
    int depth_hits[8] = {0}, depth_tot[8] = {0};
    int rounds = 0, rollbacks = 0, spec_accepted = 0;
    double t_draft = 0, t_verify = 0, t_roll = 0, t_ingest = 0;
    // halogen-style adaptive cooldown (fixed W=32, floor=0.35, R=64). When
    // acceptance over the last W rounds drops below floor, decode R tokens
    // serially (unified gall_samp_exec / forward_step) and catch up MTP KV
    // via one batched mtp_ingest_b before resuming MTP.
    struct SpecAdaptCfg {
      int W = 32, R = 64;
      float floor = 0.35f;
      bool on = true;
    };
    static const SpecAdaptCfg sa;
    std::vector<int> sa_g(sa.on ? sa.W : 0, 0), sa_a(sa.on ? sa.W : 0, 0);
    int sa_pos = 0, sa_cnt = 0, sa_prop = 0, sa_acc = 0;
    int sa_cools = 0, sa_serial_toks = 0;
    pld_ctl_.reset();
    std::vector<int> pld_buf;
    auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    auto T0 = std::chrono::steady_clock::now();
    while ((int)out.size() < gen) {
      yield_point();  // round top: mtp_pos == pos-1, d_R == h_{pos-1}
      int q = pos - 1;
      int plan = kSpecConfMax;
      if (gamma > 0 && limit_gamma) plan = std::min(plan, gctl.cur);
      int g = std::min(plan,
                       gen - (int)out.size());
      size_t chist_sz = chist.size();
      const int cur0 = cur;
      bool is_pld = false;
      int pld_m = 0;
      const bool single_stream = (!pool_verify || !vseg_active_fn || vseg_active_fn() <= 1);
      if (PldCostCtl::sampled_on() && single_stream && !ws_lent_ && d_mtap && g >= 1) {
        const int pld_cap = std::min({7, g, gen - (int)out.size(), maxctx - pos - 1});
        pld_m = pld_ctl_.propose(chist, cur, pld_cap, spec_cost_, true, pos, pld_buf, eos);
      }
      if (pld_m > 0) {
        is_pld = true;
        g = pld_m;
        for (int j = 0; j < g; ++j) drafts[j] = pld_buf[(size_t)j];
        CK(hipMemcpyAsync(d_mtap, d_R, (size_t)g_cfg.rb() * 4, hipMemcpyDeviceToDevice, g_str));
      }
      mtp_ckpt_save();
      Sampler draft_sampler = sampler.fork_stream(
          0xd1b54a32d192ed03ull ^ (uint64_t)(q + 1));
      Sampler accept_sampler = sampler.fork_stream(
          0x3c6ef372fe94f82aull ^ (uint64_t)(q + 1));
      auto t0 = std::chrono::steady_clock::now();
      // GPU sampling prep (direction A): corrections + top-k on device, host
      // replays the filter chain on <= top_k candidates per row. The dense
      // path remains as fallback (top_k unset/>64, overflow).
      const bool smg = sms_gpu_active(sampler) && sms_round_shared(sampler);
      std::vector<typename Sampler::SDist> q_sd(smg && !is_pld ? g : 0);
      std::vector<char> q_sparse(g, 0);
      if (!is_pld) {
        sample_draft_burst(cur, g, g, sampler, draft_sampler, smg, pool_draft,
                           drafts, draft_lps, q_rows, q_sd, q_sparse, eos);
      }
      auto t1 = std::chrono::steady_clock::now();
      std::vector<int> vt;
      vt.reserve(g + 1);
      vt.push_back(cur);
      for (int j = 0; j < g; j++) vt.push_back(drafts[j]);
      spec_snap = true;
      vsnap_row0_ = 0;  // D2-S2a: serial verify always packs at row 0
      bool smg_v = false;
      if (!(!is_pld && pool_verify && sample_verify_pool(vt, q + 1, sampler, smg, pool_ids,
                                                         pool_vals, verify_logits, smg_v))) {
        static const bool svf = !env_zero("QWENOX_SVF");
        // P3-Bs: graph replay of the same verify pass (logits land in
        // d_logits_b); eager fallback while the per-P graph warms or misfits.
        // svf is the default (final=false); QWENOX_SVF=0 (final=true) stays eager.
        const bool vgraphed = svf && verify_graph_sample_try(vt, q + 1);
        // Sampling below uses batched logits; final=true adds lm_head+argmax+D2H.
        if (!vgraphed) prefill_batch(vt, q + 1, !svf, true);
        if (smg) {
          const int pfx = sms_prefix_upload(sampler, drafts.data(), 0, g + 1);
          if (pfx >= 0) {
            if (!vgraphed) batch_logits_device(g + 1);
            smg_v = sms_topk_rows(d_logits_b, g_cfg.vocab, g + 1, sampler.top_k,
                                  pfx > 0, sms_out_ids.data(), sms_out_vals.data());
          }
        }
        if (!smg_v) {
          if (vgraphed) {
            verify_logits.resize((size_t)(g + 1) * g_cfg.vocab);
            CK(hipMemcpy(verify_logits.data(), d_logits_b,
                         verify_logits.size() * sizeof(float),
                         hipMemcpyDeviceToHost));
          } else {
            batch_logits(g + 1, verify_logits);
          }
        }
      }
      spec_snap = false;
      const int smk = sampler.top_k;

      Sampler target_view = sampler;
      std::vector<typename Sampler::SDist> p_sd(smg_v ? g + 1 : 0);
      int a = 0;
      // q_dense[a]: q_rows[a] holds a real dense distribution. The sparse
      // draft path leaves q_rows[a] stale, so scatter q_sd[a] when the two
      // sides disagree (rare per-row fallback mixing).
      auto q_dense = [&](int r) -> std::vector<float>& {
        if (q_sparse[r]) {
          q_sparse[r] = 0;
          q_rows[r].assign(g_cfg.vocab, 0.0f);
          for (size_t u = 0; u < q_sd[r].ids.size(); u++)
            q_rows[r][q_sd[r].ids[u]] = q_sd[r].pr[u];
        }
        return q_rows[r];
      };
      if (is_pld) {
        // Exact lossless rejection sampling against 1-hot proposal q(drafts[a]) = 1:
        // accept with probability p(drafts[a]); on rejection sample residual p(x) for x != drafts[a].
        for (; a < g; a++) {
          float px;
          if (smg_v) {
            sms_prep(target_view, a, false, p_sd[a]);
            px = Sampler::sdist_prob(p_sd[a], drafts[a]);
          } else {
            std::copy_n(verify_logits.data() + (size_t)a * g_cfg.vocab,
                        g_cfg.vocab, p_row.data());
            target_view.prepare(p_row);
            px = p_row[drafts[a]];
          }
          draft_lps[a] = px > 0.0f ? logf(px) : -INFINITY;
          if (accept_sampler.uniform() >= (double)px) break;
          target_view.remember(drafts[a]);
        }
      } else {
        for (; a < g; a++) {
          float px, qx;
          const bool q_sp = q_sparse[a];
          if (smg_v && q_sp) {
            sms_prep(target_view, a, false, p_sd[a]);
            px = Sampler::sdist_prob(p_sd[a], drafts[a]);
            qx = Sampler::sdist_prob(q_sd[a], drafts[a]);
          } else {
            if (smg_v) {
              // Sparse verify but dense draft row: materialize p densely.
              sms_prep(target_view, a, false, p_sd[a]);
              p_row.assign(g_cfg.vocab, 0.0f);
              for (size_t u = 0; u < p_sd[a].ids.size(); u++)
                p_row[p_sd[a].ids[u]] = p_sd[a].pr[u];
            } else {
              std::copy_n(verify_logits.data() + (size_t)a * g_cfg.vocab,
                          g_cfg.vocab, p_row.data());
              target_view.prepare(p_row);
            }
            px = p_row[drafts[a]];
            qx = q_dense(a)[drafts[a]];
          }
          draft_lps[a] = px > 0.0f ? logf(px) : -INFINITY;
          double threshold = qx > 0.0f ? std::min(1.0, (double)px / qx) : 0.0;
          if (accept_sampler.uniform() >= threshold) break;
          target_view.remember(drafts[a]);
        }
      }

      int next;
      float next_lp = 0.0f;
      target_view.rng = sampler.rng;
      if (a < g) {
        if (is_pld) {
          if (smg_v) {
            typename Sampler::SDist q1;
            q1.ids.push_back(drafts[a]);
            q1.pr.push_back(1.0f);
            next = target_view.sample_residual_sparse(p_sd[a], q1, &next_lp);
          } else {
            next = target_view.sample_residual_onehot(p_row, drafts[a], &next_lp);
          }
        } else {
          next = (smg_v && q_sparse[a])
                     ? target_view.sample_residual_sparse(p_sd[a], q_sd[a],
                                                          &next_lp)
                     : target_view.sample_residual(p_row, q_dense(a),
                                                   &next_lp);
        }
      } else if (smg_v) {
        sms_prep(target_view, g, false, p_sd[g]);
        next = target_view.draw_sparse(p_sd[g], &next_lp, false);
      } else {
        std::copy_n(verify_logits.data() + (size_t)g * g_cfg.vocab,
                    g_cfg.vocab, p_row.data());
        target_view.prepare(p_row);
        next = target_view.draw_prepared(p_row, &next_lp, false);
      }
      sampler.rng = target_view.rng;
      auto t2 = std::chrono::steady_clock::now();
      if (is_pld) pld_ctl_.update(a, g);
      for (int j = 0; j < g; j++) {
        depth_tot[j]++;
        if (j < a) depth_hits[j]++;
      }
      gctl.update(g, a);
      rounds++;

      int d = a, stopped_token = -1;
      bool stop = false, keep_next = true;
      if (emit) {
        for (int j = 0; j < a; j++)
          if (!emit(drafts[j], draft_lps[j])) {
            d = j;
            stopped_token = drafts[j];
            stop = true;
            keep_next = false;
            break;
          }
        if (!stop && !emit(next, next_lp)) {
          stop = true;
          keep_next = false;
        }
      }
      for (int j = 0; j < d; j++) {
        out.push_back(drafts[j]);
        sampler.remember(drafts[j]);
      }
      if (keep_next) {
        out.push_back(next);
        sampler.remember(next);
      }
      spec_accepted += d;
      live_spec_rounds = rounds;
      live_spec_proposed += g;
      live_spec_commits = spec_accepted + rounds;

      auto t3 = std::chrono::steady_clock::now();
      if (!stop && d == g) {
        gdn_commit(g + 1);  // GDN S: replay all rows
        cur = next;
      } else {
        rollbacks++;
        int ngdn = g_cfg.layers - g_cfg.layers / 4;
        gdn_commit(d + 1);  // S after the committed rows (replay)
        CK(hipMemcpyAsync(d_convst, d_csnap + (size_t)(vsnap_row0_ + d) * ngdn * 3 * g_cfg.gdn_nqkv(),
                          (size_t)ngdn * 3 * g_cfg.gdn_nqkv() * 4,
                          hipMemcpyDeviceToDevice, g_str));
        if (ckpt_iraw)
          launch_k_iraw_restore(g_cfg.layers / 4, 1, 1, 128, 0, d_iproj_snap + (size_t)vsnap_row0_ * 128, d_ckpt + (ckpt_S + ckpt_convst + ckpt_ring) / 4, d_iraw, q + 1, q + d + 1, kVSnapRows, g_str);
        const float* ckring = d_ckpt + (ckpt_S + ckpt_convst) / 4;
        for (int p = q + d + 2; p <= q + g + 1; p++)
          CK(hipMemcpyAsync(d_ring + (size_t)(p % 9) * g_cfg.rb(),
                            ckring + (size_t)(p % 9) * g_cfg.rb(), (size_t)g_cfg.rb() * 4,
                            hipMemcpyDeviceToDevice, g_str));
        pos = q + d + 2;
        ple_ringpos = pos % 9;
        CK(hipMemcpyAsync(d_pos, &pos, 4, hipMemcpyHostToDevice, g_str));
        CK(hipMemcpyAsync(d_ringpos, &ple_ringpos, 4, hipMemcpyHostToDevice,
                          g_str));
        restore_dR_row(d, vsnap_row0_);
        cur = stopped_token >= 0 ? stopped_token : next;
      }
      // Keep committed token history exact regardless of ple_on (used by PLE and PLD).
      chist.resize(chist_sz);
      chist.insert(chist.end(), vt.begin(), vt.begin() + d + 1);
      auto t4 = std::chrono::steady_clock::now();
      if (is_pld) {
        flush_pending_mtp_ingest();
        if (d > 0)
          CK(hipMemcpyAsync(d_mtap + g_cfg.rb(), spec_taps(d, vsnap_row0_),
                            (size_t)d * g_cfg.rb() * 4, hipMemcpyDeviceToDevice, g_str));
        std::vector<int> mtoks;
        mtoks.reserve((size_t)d + 1);
        mtoks.push_back(cur0);
        for (int j = 0; j < d; j++) mtoks.push_back(drafts[j]);
        mtp_ingest_b(d_mtap, mtoks, d + 1, q);
      } else {
        CK(hipMemcpyAsync(d_miraw, d_mring_ckpt, 512 * 4,
                          hipMemcpyDeviceToDevice, g_str));
        if (d > 0) {
          defer_or_mtp_ingest(spec_taps(d, vsnap_row0_), drafts.data(), d, q + 1, !stop);
        } else {
          mtp_pos = q + 1;
          CK(hipMemcpyAsync(d_mpos, &mtp_pos, 4, hipMemcpyHostToDevice, g_str));
        }
      }
      vsnap_row0_ = 0;
      if (stop) break;
      auto t5 = std::chrono::steady_clock::now();
      t_draft += ms(t0, t1);
      t_verify += ms(t1, t2);
      t_roll += ms(t3, t4);
      t_ingest += ms(t4, t5);
      // Adaptive cooldown check (single-stream only, so concurrent peers stay in lockstep).
      if (sa.on && (!pool_verify || !vseg_active_fn || vseg_active_fn() <= 1) &&
          !ws_lent_ && d_mtap && (int)out.size() < gen) {
        if (sa_cnt == sa.W) {
          sa_prop -= sa_g[sa_pos];
          sa_acc -= sa_a[sa_pos];
        } else {
          sa_cnt++;
        }
        sa_g[sa_pos] = g;
        sa_a[sa_pos] = a;
        sa_prop += g;
        sa_acc += a;
        sa_pos = (sa_pos + 1) % sa.W;
        if (sa_cnt == sa.W && sa_prop > 0 &&
            (float)sa_acc / (float)sa_prop < sa.floor &&
            (float)(sa_acc + sa.W) / (float)sa.W < 1.55f) {
          flush_pending_mtp_ingest();
          sa_cnt = sa_pos = sa_prop = sa_acc = 0;
          sa_cools++;
          const int cool_max = std::min({sa.R, maxbatch_cap, gen - (int)out.size()});
          const int cool_base = pos - 1;
          std::vector<int> cool_toks;
          cool_toks.reserve(cool_max);
          bool cool_stop = false;
          CK(hipStreamSynchronize(g_str));
          for (int ci = 0; ci < cool_max; ci++) {
            yield_point();
            const int sk = sms_serial_k(sampler);
            const bool use_gs = gall_samp_exec && sk > 0 && sms_round_shared(sampler);
            hipStream_t cst = (use_gs && gall_hi_st_) ? gall_hi_st_ : g_str;
            CK(hipMemcpyAsync(d_mtap + (size_t)ci * g_cfg.rb(), d_R, (size_t)g_cfg.rb() * 4,
                              hipMemcpyDeviceToDevice, cst));
            cool_toks.push_back(cur);
            int cnext = -1;
            float clp = 0.0f;
            bool drew = false;
            if (use_gs) {
              samp_launch(cur, sk);
              drew = samp_wait_draw(sampler, &cnext, &clp);
              if (!drew) {
                CK(hipMemcpy(p_row.data(), d_logits, (size_t)g_cfg.vocab * 4,
                             hipMemcpyDeviceToHost));
                cnext = sampler.sample(p_row, &clp);
                drew = true;
              }
            }
            if (!drew) {
              forward_step(cur, false);
              if (!sms_sample_serial(sampler, &cnext, &clp)) {
                CK(hipMemcpy(p_row.data(), d_logits, (size_t)g_cfg.vocab * 4,
                             hipMemcpyDeviceToHost));
                cnext = sampler.sample(p_row, &clp);
              }
            }
            sa_serial_toks++;
            if (emit && !emit(cnext, clp)) {
              cool_stop = true;
              break;
            }
            out.push_back(cnext);
            cur = cnext;
          }
          if (!cool_toks.empty()) {
            auto ti0 = std::chrono::steady_clock::now();
            mtp_ingest_b(d_mtap, cool_toks, (int)cool_toks.size(), cool_base);
            t_ingest += ms(ti0, std::chrono::steady_clock::now());
          }
          if (cool_stop) break;
        }
      }
    }
    flush_pending_mtp_ingest();
    double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - T0)
            .count();
    const int spec_commits = spec_accepted + rounds;
    fprintf(stderr,
            "\nspec-sample: %d tokens in %.2f s = %.1f tok/s | rounds=%d "
            "commit/round=%.2f rollbacks=%d\n",
            (int)out.size(), sec, out.size() / sec, rounds,
            rounds ? (double)spec_commits / rounds : 0.0, rollbacks);
    if (sa_cools > 0)
      fprintf(stderr, "spec-sample adapt: cooldowns=%d serial_toks=%d\n",
              sa_cools, sa_serial_toks);
    fprintf(stderr, "spec-sample depth acc:");
    for (int j = 0; j < 8 && depth_tot[j]; j++)
      fprintf(stderr, " %d:%.3f", j + 1,
              (double)depth_hits[j] / depth_tot[j]);
    fprintf(stderr,
            "\nspec-sample time: draft=%.0fms verify=%.0fms "
            "rollback=%.0fms ingest=%.0fms\n",
            t_draft, t_verify, t_roll, t_ingest);
    if (pld_ctl_.rounds > 0 || pld_ctl_.ceded > 0)
      fprintf(stderr, "spec-sample pld: rounds=%ld drafted=%ld accepted=%ld ceded=%ld\n",
              pld_ctl_.rounds, pld_ctl_.drafted, pld_ctl_.accepted, pld_ctl_.ceded);
    gctl.report("spec-sample");
    last_spec_rounds = rounds;
    last_spec_commit = spec_commits;
    last_spec_proposed = live_spec_proposed;
    last_spec_rollbacks = rollbacks;
    return out;
  }

  // Sampling chain (llama.cpp ngram semantics + rejection-sampled MTP leg).
  // ngram round: a draft token is committed only when it equals a fresh draw
  // from the target distribution at its verify row; the first mismatching
  // draw becomes the correction token. Every emitted token is therefore an
  // exact target-distribution sample — the draft only decides how many
  // verify rows stay usable. Rollback/replay is the greedy ngram round's
  // checkpoint machinery; the MTP patch over committed positions is the
  // greedy chain's. The MTP round is spec_loop_sample's round body with the
  // greedy chain's explicit chist rebuild. mtp_ok=false degrades empty-draft
  // rounds to plain serial sampling steps (MTP KV unavailable).
  template <typename Sampler>
  std::vector<int> spec_loop_chain_sample(
      int cur, int gen, int gamma, Sampler& sampler, bool mtp_ok,
      const std::function<bool(int, float)>& emit = nullptr, bool seeded = false,
      bool limit_gamma = true) {
    last_spec_rounds = last_spec_commit = last_spec_rollbacks =
        last_spec_proposed = 0;
    last_ng_rounds = last_ng_proposed = last_ng_accepted = 0;
    live_spec_rounds = live_spec_commits = live_spec_proposed = 0;
    std::vector<int> out;
    out.reserve(std::max(0, gen));
    const int maxg = std::min({64, std::max(1, ngram.n_max), maxbatch - 1});
    GammaCtl gctl(std::max(0, gamma), true);  // 0 = adaptive MTP rounds
    std::vector<int> drafts(8);
    std::vector<float> draft_lps(8), verify_logits, p_row(g_cfg.vocab);
    std::vector<std::vector<float>> q_rows(8);
    int depth_hits[8] = {0}, depth_tot[8] = {0};
    int accepted = 0, ng_rounds = 0, mtp_rounds = 0, ng_roll = 0,
        mtp_roll = 0, fallback = 0, ng_keep = 0, ng_prop = 0;
    int jx_rounds = 0, jx_tokens = 0;  // 联合起草：带接续的 MTP 轮数 / 接续 token 数
    double verify_ms = 0, replay_ms = 0, ng_ms = 0;
    // ngram verify chunking: same env semantics as the greedy chain; the
    // level lives in the shared Model member (see ng_chunk_init).
    ng_chunk_init();
    auto elapsed = [](auto t) {
      return std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t).count();
    };
    auto verify_ng = [&](const std::vector<int>& tokens, int base) {
      ngram_verify_active = true;
      prefill_batch(tokens, base, ngram_legacy_final, true);
      ngram_verify_active = false;
      if (!ple_on) chist.insert(chist.end(), tokens.begin(), tokens.end());
    };
    auto T0 = std::chrono::steady_clock::now();
    // Verify rendezvous membership (as spec_loop_chain): count this worker for
    // the whole loop when its MTP rounds can submit; ngram rounds and plain
    // serial steps never submit, so they excuse themselves per round.
    const bool vr_on = mtp_ok && vseg_pool_fn != nullptr;
    // C7: MTP draft bursts go to the draft rendezvous pool too (one batched
    // MTP layer + lm_head pass per step; each member draws on the host from
    // its own row, see DrSeg::step). Same membership discipline as the
    // verify pool: the whole loop counts, ngram rounds and serial steps
    // excuse themselves.
    const bool dr_on = mtp_ok && dr_round_enter_fn && dr_worker_ok();
    OccGamma occ(true, nslots, dr_on, seeded);
    struct DrLoopS {
      GpuModel& m;
      bool on;
      DrLoopS(GpuModel& m, bool on) : m(m), on(on) { if (on) m.dr_round_enter(); }
      ~DrLoopS() { if (on) m.dr_round_exit(); }
    } dr_loop(*this, dr_on);
    struct DrExcuseS {
      GpuModel& m;
      bool on;
      DrExcuseS(GpuModel& m, bool on) : m(m), on(on) { if (on) m.dr_round_exit(); }
      ~DrExcuseS() { if (on) m.dr_round_enter(); }
    };
    struct VrLoopS {
      GpuModel& m;
      bool on;
      VrLoopS(GpuModel& m, bool on) : m(m), on(on) { if (on) m.vseg_round_enter(); }
      ~VrLoopS() { if (on) m.vseg_round_exit(); }
    } vr_loop(*this, vr_on);
    struct VrExcuseS {
      GpuModel& m;
      bool on;
      VrExcuseS(GpuModel& m, bool on) : m(m), on(on) { if (on) m.vseg_round_exit(); }
      ~VrExcuseS() { if (on) m.vseg_round_enter(); }
    };
    std::vector<int> pool_ids;  // post-callback top-k rows (worker-local)
    std::vector<float> pool_vals;
    // QWENOX_SYNC_PROF (T1): per-MTP-round wall split, host-side clock only.
    // GPU work is async, so a segment holds its enqueue time plus whatever it
    // blocked on (syncprof attributes the blocking to call sites).
    enum { RP_YIELD, RP_TOP, RP_PRE, RP_DRAFT, RP_VERIFY, RP_VPOOL, RP_JUDGE, RP_EMIT,
           RP_COMMIT, RP_WALL, RP_N };
    double rp[RP_N] = {};
    using sclk = std::chrono::steady_clock;
    sclk::time_point rp_t;
    auto rp_lap = [&](int k) {  // add time since the last lap to segment k
      if (!g_sp_on) return;
      const auto n = sclk::now();
      rp[k] += std::chrono::duration<double, std::milli>(n - rp_t).count();
      rp_t = n;
    };
    while ((int)out.size() < gen && pos < maxctx) {
      const sclk::time_point rp_top = g_sp_on ? sclk::now() : sclk::time_point{};
      rp_t = rp_top;
      yield_point();  // round top: only persistent slot state is live
      rp_lap(RP_YIELD);
      if (chist.size() != (size_t)pos)
        throw std::runtime_error(
            "chain-sample: token history and trunk position disagree");
      ngram.observe(chist);
      jx_ngram.observe(chist);  // 联合起草的短窗表同步学习
      // Same budget math as the greedy chain: one slot stays for the
      // target-model continuation, never verify past gen or maxctx.
      int want = std::min({maxg, gen - (int)out.size() - 1, maxctx - pos - 1});
      const bool ng_open = ng_gate.open();
      if (ng_open && ng_gate.probing())
        want = std::min(want, std::max(8, ngram.n_min));
      if (ng_open && NgGate::sample_cap() > 0 && !ng_gate.last_full)
        want = std::min(want, std::max(NgGate::sample_cap(), ngram.n_min));
      // Skip standalone serial ngram rounds while peers are active in the
      // rendezvous (they excuse the slot from VerifyPool/DraftPool and stall
      // peers behind a serial verify); joint ngram extension still runs inside
      // the batched MTP round. Seeded requests use occ.eff_b for determinism.
      const int ng_live = vr_on && vseg_active_fn ? vseg_active_fn() : 0;
      const bool ng_allow = !(vr_on && occ.eff_b(ng_live) > 1);
      std::vector<int> draft =
          (want > 0 && ng_open && ng_allow)
              ? ngram.draft(chist, cur, want)
              : std::vector<int>{};
      bool stop = false;
      const auto t_round = std::chrono::steady_clock::now();
      // GPU sampling prep (direction A) applies to draft/MTP legs; plain serial
      // fallback calls sms_sample_serial -> sms_round_shared after forward_step.
      const bool smg = (!draft.empty() || mtp_ok) && sms_gpu_active(sampler) &&
                       sms_round_shared(sampler);
      if (!draft.empty() && ng_legacy) {
        // ---- ngram round: long draft, whole-state checkpoint + replay ----
        VrExcuseS vr_x(*this, vr_on);
        DrExcuseS dr_x(*this, dr_on);
        const int base = pos;
        const size_t history_size = chist.size();
        if (mtp_ok)
          // Stash h_{base-1} (d_R) for the MTP patch below (as spec_loop_chain).
          CK(hipMemcpyAsync(d_mtap, d_R, (size_t)g_cfg.rb() * 4, hipMemcpyDeviceToDevice,
                            g_str));
        ngram_ckpt_save();
        std::vector<int> tokens{cur};
        tokens.insert(tokens.end(), draft.begin(), draft.end());
        auto t = std::chrono::steady_clock::now();
        verify_ng(tokens, base);
        const int ngP = (int)tokens.size();
        bool smg_v = false;
        if (smg) {
          const int pfx = sms_prefix_upload(sampler, draft.data(), 0, ngP);
          if (pfx >= 0) {
            batch_logits_device(ngP);
            smg_v = sms_topk_rows(d_logits_b, g_cfg.vocab, ngP, sampler.top_k,
                                  pfx > 0, sms_out_ids.data(), sms_out_vals.data());
          }
        }
        if (!smg_v) batch_logits(ngP, verify_logits);
        const int smk = sampler.top_k;
        verify_ms += elapsed(t);
        // Walk the draft rows with a scratch sampler view: accept draft[a]
        // iff it equals this round's draw from row a, else the draw is the
        // correction. keep = committed draft count (emit may stop early).
        Sampler view = sampler;
        const size_t committed0 = out.size();
        std::vector<typename Sampler::SDist> p_sd(smg_v ? ngP : 0);
        int a = 0, next = -1;
        float next_lp = 0.0f;
        for (; a < (int)draft.size(); a++) {
          int s;
          float lp_a = 0.0f;
          if (smg_v) {
            sms_prep(view, a, false, p_sd[a]);
            s = view.draw_sparse(p_sd[a], &lp_a, true);
          } else {
            std::copy_n(verify_logits.data() + (size_t)a * g_cfg.vocab,
                        g_cfg.vocab, p_row.data());
            s = view.sample(p_row, &lp_a);
          }
          if (s != draft[a]) {
            next = s;
            next_lp = lp_a;
            break;
          }
          if (emit && !emit(draft[a], lp_a)) { stop = true; break; }
          out.push_back(draft[a]);
        }
        const int keep = a;
        if (!stop) {
          if (next < 0) {
            // Full accept: the bonus row continues the sequence.
            if (smg_v) {
              sms_prep(view, draft.size(), false, p_sd[draft.size()]);
              next = view.draw_sparse(p_sd[draft.size()], &next_lp, true);
            } else {
              std::copy_n(verify_logits.data() +
                              (size_t)draft.size() * g_cfg.vocab,
                          g_cfg.vocab, p_row.data());
              next = view.sample(p_row, &next_lp);
            }
          }
          if (emit && !emit(next, next_lp)) stop = true;
          else out.push_back(next);
        }
        sampler.rng = view.rng;
        for (size_t j = committed0; j < out.size(); j++)
          sampler.remember(out[j]);
        if (keep != (int)draft.size()) {
          // Restore every overwritten position-mod state, then replay exactly
          // [cur, accepted drafts] (same as the greedy ngram round).
          t = std::chrono::steady_clock::now();
          ngram_ckpt_restore();
          chist.resize(history_size);
          pos = base;
          ple_ringpos = base % 9;
          CK(hipMemcpyAsync(d_pos, &pos, 4, hipMemcpyHostToDevice, g_str));
          CK(hipMemcpyAsync(d_ringpos, &ple_ringpos, 4, hipMemcpyHostToDevice,
                            g_str));
          tokens.resize(keep + 1);
          verify_ng(tokens, base);
          CK(hipStreamSynchronize(g_str));
          replay_ms += elapsed(t);
          ++ng_roll;
        }
        if (next >= 0) cur = next;
        accepted += keep;
        ++ng_rounds;
        ng_keep += keep;
        ng_prop += (int)draft.size();
        ng_gate.update(keep, (int)draft.size());
        last_spec_proposed += (int)draft.size();
        ++last_ng_rounds;
        last_ng_proposed += (int)draft.size();
        last_ng_accepted += keep;
        if (mtp_ok) {
          // Patch the MTP KV over committed positions (as spec_loop_chain):
          // tap row 0 = stashed h_{base-1} paired with cur; rows 1..keep the
          // committed tokens' trunk streams. Restores mtp_pos = pos-1.
          if (keep > 0)
            CK(hipMemcpyAsync(d_mtap + g_cfg.rb(), spec_taps(keep),
                              (size_t)keep * g_cfg.rb() * 4,
                              hipMemcpyDeviceToDevice, g_str));
          mtp_ingest_b(d_mtap,
                       std::vector<int>(tokens.begin(),
                                        tokens.begin() + keep + 1),
                       keep + 1, base - 1);
        }
        ng_ms += elapsed(t_round);
      } else if (!draft.empty()) {
        // ---- chunked ngram round, sampling semantics: the Sampler view ----
        // walks rows in draft order across chunks, so the draw stream matches
        // the single-pass form; tokens emit per chunk (see the greedy chain).
        VrExcuseS vr_x(*this, vr_on);
        DrExcuseS dr_x(*this, dr_on);
        if (mtp_ok)
          // Stash h_{base-1} (d_R) for the per-chunk MTP patch below.
          CK(hipMemcpyAsync(d_mtap, d_R, (size_t)g_cfg.rb() * 4, hipMemcpyDeviceToDevice,
                            g_str));
        Sampler view = sampler;
        const size_t committed0 = out.size();
        int cur_c = cur, keep_round = 0;
        bool round_full = true;
        int cont = -1;
        float cont_lp = 0.0f;
        int di = 0;
        while (di < (int)draft.size()) {
          const int cs = std::min(ng_cs, (int)draft.size() - di);
          const int base = pos;
          const size_t history_size = chist.size();
          ngram_ckpt_save();
          std::vector<int> tokens{cur_c};
          tokens.insert(tokens.end(), draft.begin() + di,
                        draft.begin() + di + cs);
          auto t = std::chrono::steady_clock::now();
          verify_ng(tokens, base);
          const int ngP = (int)tokens.size();
          bool smg_v = false;
          if (smg) {
            // Row a of this chunk is prepared with draft[0..di+a) in the
            // penalty history (the walk only reaches it via matching draws).
            const int pfx = sms_prefix_upload(sampler, draft.data(), di, ngP);
            if (pfx >= 0) {
              batch_logits_device(ngP);
              smg_v =
                  sms_topk_rows(d_logits_b, g_cfg.vocab, ngP, sampler.top_k,
                                pfx > 0, sms_out_ids.data(), sms_out_vals.data());
            }
          }
          if (!smg_v) batch_logits(ngP, verify_logits);
          const int smk = sampler.top_k;
          verify_ms += elapsed(t);
          std::vector<typename Sampler::SDist> p_sd(smg_v ? ngP : 0);
          cont = -1;
          int a = 0;
          for (; a < cs; a++) {
            int s;
            float lp_a = 0.0f;
            if (smg_v) {
              sms_prep(view, a, false, p_sd[a]);
              s = view.draw_sparse(p_sd[a], &lp_a, true);
            } else {
              std::copy_n(verify_logits.data() + (size_t)a * g_cfg.vocab,
                          g_cfg.vocab, p_row.data());
              s = view.sample(p_row, &lp_a);
            }
            if (s != draft[di + a]) { cont = s; cont_lp = lp_a; break; }
            if (emit && !emit(draft[di + a], lp_a)) { stop = true; break; }
            out.push_back(draft[di + a]);
          }
          const int keep = a;
          if (!stop) {
            if (cont < 0) {
              // Full chunk accept: the bonus row continues the sequence.
              if (smg_v) {
                sms_prep(view, cs, false, p_sd[cs]);
                cont = view.draw_sparse(p_sd[cs], &cont_lp, true);
              } else {
                std::copy_n(verify_logits.data() + (size_t)cs * g_cfg.vocab,
                            g_cfg.vocab, p_row.data());
                cont = view.sample(p_row, &cont_lp);
              }
            }
            if (emit && !emit(cont, cont_lp)) stop = true;
            else out.push_back(cont);
          }
          if (keep != cs) {
            // Mid-chunk rejection: restore + replay only this chunk's
            // committed prefix (the greedy block has the full commentary).
            t = std::chrono::steady_clock::now();
            ngram_ckpt_restore();
            chist.resize(history_size);
            pos = base;
            ple_ringpos = base % 9;
            CK(hipMemcpyAsync(d_pos, &pos, 4, hipMemcpyHostToDevice, g_str));
            CK(hipMemcpyAsync(d_ringpos, &ple_ringpos, 4,
                              hipMemcpyHostToDevice, g_str));
            tokens.resize(keep + 1);
            verify_ng(tokens, base);
            CK(hipStreamSynchronize(g_str));
            replay_ms += elapsed(t);
            ++ng_roll;
            round_full = false;
          }
          if (mtp_ok) {
            if (keep > 0)
              CK(hipMemcpyAsync(d_mtap + g_cfg.rb(), spec_taps(keep),
                                (size_t)keep * g_cfg.rb() * 4,
                                hipMemcpyDeviceToDevice, g_str));
            mtp_ingest_b(d_mtap,
                         std::vector<int>(tokens.begin(),
                                          tokens.begin() + keep + 1),
                         keep + 1, base - 1);
          }
          keep_round += keep;
          if (cont >= 0) cur_c = cont;
          if (!round_full || stop) break;
          // Full chunk accept: chain into the next chunk only when the drawn
          // continuation equals the next draft token (see the greedy block);
          // a mismatch is a clean boundary rejection — no replay needed.
          if (di + cs >= (int)draft.size()) break;  // bonus row: draft done
          if (cont != draft[di + cs]) { round_full = false; break; }
          ++keep_round;  // the splice committed draft[di+cs] as a draft
          di += cs + 1;
          if (mtp_ok)
            CK(hipMemcpyAsync(d_mtap, d_R, (size_t)g_cfg.rb() * 4, hipMemcpyDeviceToDevice,
                              g_str));
        }
        sampler.rng = view.rng;
        for (size_t j = committed0; j < out.size(); j++)
          sampler.remember(out[j]);
        if (cont >= 0) cur = cur_c;
        accepted += keep_round;
        ++ng_rounds;
        ng_keep += keep_round;
        ng_prop += (int)draft.size();
        ng_gate.update(keep_round, (int)draft.size());
        last_spec_proposed += (int)draft.size();
        ++last_ng_rounds;
        last_ng_proposed += (int)draft.size();
        last_ng_accepted += keep_round;
        if (!ng_cs_fixed) {
          if (round_full && (int)draft.size() > ng_cs)
            ng_cs = std::min(64, ng_cs * 2);
          else if (!round_full)
            ng_cs = std::max(8, ng_cs / 2);
        }
        ng_ms += elapsed(t_round);
      } else if (mtp_ok) {
        // ---- MTP round (ngram table missed): spec_loop_sample's round ----
        rp_lap(RP_TOP);
        int q = pos - 1;
        int plan = kSpecConfMax;
        if (gamma > 0 && limit_gamma) plan = std::min(plan, gctl.cur);
        int g = std::min({plan,
                          gen - (int)out.size(), maxctx - pos - 1});
        if (g < 1) break;  // context edge: no room for even one draft
        // Row budget + occupancy γ. A sampled round's γ shapes its RNG draws:
        // for a client-seeded request OccGamma sees a deterministic B (nslots)
        // so the output does not depend on peers (the old live-member clamp
        // here let C7/C8 peers change it: 48/8 - 1 = 5 < adaptive γ max 7);
        // unseeded requests use the live B. γ = 0 still drafts one step (MTP
        // KV at q; the draft stream is forked per position) and verifies cur.
        g = occ.pick(g, vr_on ? (vseg_active_fn ? vseg_active_fn() : 1) : 0,
                     (int)kVSnapRows);
        const int gd = std::max(1, g);
        size_t chist_sz = chist.size();
        const int cur0 = cur;
        bool is_pld = false;
        const int joint_live = vr_on && vseg_active_fn ? vseg_active_fn() : 0;
        if (PldCostCtl::sampled_on() && occ.eff_b(joint_live) <= 1 && !ws_lent_ && d_mtap && g >= 1) {
          std::vector<int> pld_buf;
          const int pld_cap = std::min({7, g, gen - (int)out.size(), maxctx - pos - 1});
          const int pld_m = pld_ctl_.propose(chist, cur, pld_cap, spec_cost_, true, pos, pld_buf);
          if (pld_m > 0) {
            is_pld = true;
            g = pld_m;
            for (int j = 0; j < g; ++j) drafts[j] = pld_buf[(size_t)j];
            CK(hipMemcpyAsync(d_mtap, d_R, (size_t)g_cfg.rb() * 4, hipMemcpyDeviceToDevice, g_str));
          }
        }
        mtp_ckpt_save();
        Sampler draft_sampler = sampler.fork_stream(
            0xd1b54a32d192ed03ull ^ (uint64_t)(q + 1));
        Sampler accept_sampler = sampler.fork_stream(
            0x3c6ef372fe94f82aull ^ (uint64_t)(q + 1));
        auto t = std::chrono::steady_clock::now();
        // GPU sampling prep (direction A), as in spec_loop_sample.
        std::vector<typename Sampler::SDist> q_sd(smg && !is_pld ? gd : 0);
        std::vector<char> q_sparse(gd, 0);
        rp_lap(RP_PRE);
        if (!is_pld) {
          sample_draft_burst(cur, g, gd, sampler, draft_sampler, smg, dr_on,
                             drafts, draft_lps, q_rows, q_sd, q_sparse);
        }
        // 联合起草（采样路径）：MTP 草稿链定稿后按扩展历史再查 ngram 表，
        // 命中的接续接在链尾同一轮 verify。g_mtp 是链内边界：[0, g_mtp) 是
        // 头草稿（p/q 拒绝采样，q 来自草稿头）；[g_mtp, g) 是查表接续（无
        // 模型提案，"对齐抽中即提交"，与采样 ngram 轮同规则）。每轮总链长
        // 仍封顶 8（kVSnapRows 9 行不变）；与其他槽会合验证时封顶 7（同 greedy
        // 路径：合批每段至多 8 行）。
        const int g_mtp = g;
        // A seeded request must use the same joint-extension limit whenever
        // its occupancy policy fixes the peer count. Otherwise peers entering
        // or leaving the rendezvous can change how many ngram tokens are
        // verified, and hence the request's sampling stream.
        const int jcap = occ.eff_b(joint_live) > 1 ? 7 : 8;
        if (!is_pld && joint_sampled_on() && g >= 1 && g < jcap && ng_open && want > g) {
          std::vector<int64_t> ext(chist.begin(), chist.end());
          ext.push_back(cur);
          for (int j = 0; j + 1 < g; j++) ext.push_back(drafts[j]);
          std::vector<int> cont =
              jx_ngram.draft(ext, drafts[g - 1], std::min(jcap - g, want - g));
          for (int t : cont) {
            if (g >= jcap) break;
            drafts[g++] = t;
          }
          if (g > g_mtp) { ++jx_rounds; jx_tokens += g - g_mtp; }
        }
        rp_lap(RP_DRAFT);
        std::vector<int> vt;
        vt.reserve(g + 1);
        vt.push_back(cur);
        for (int j = 0; j < g; j++) vt.push_back(drafts[j]);
        spec_snap = true;  // capture per-row rollback snapshots during verify
        vsnap_row0_ = 0;  // D2-S2a: serial verify always packs at row 0
        bool smg_v = false, pooled = false;
        if (vr_on && !is_pld) {
          rp_lap(RP_VERIFY);
          pooled = sample_verify_pool(vt, q + 1, sampler, smg, pool_ids,
                                      pool_vals, verify_logits, smg_v);
          rp_lap(RP_VPOOL);
        }
        if (!pooled) {
          vsnap_row0_ = 0;
          static const bool svf = !env_zero("QWENOX_SVF");
          // P3-Bs: graph replay of the same verify pass (logits land in
          // d_logits_b); eager fallback while the per-P graph warms or
          // misfits. svf default (final=false); QWENOX_SVF=0 stays eager.
          const bool vgraphed = svf && verify_graph_sample_try(vt, q + 1);
          // Sampling below uses batched logits; final=true adds lm_head+argmax+D2H.
          if (!vgraphed) prefill_batch(vt, q + 1, !svf, true);
          if (smg) {
            const int pfx = sms_prefix_upload(sampler, drafts.data(), 0, g + 1);
            if (pfx >= 0) {
              if (!vgraphed) batch_logits_device(g + 1);
              smg_v = sms_topk_rows(d_logits_b, g_cfg.vocab, g + 1, sampler.top_k,
                                    pfx > 0, sms_out_ids.data(), sms_out_vals.data());
            }
          }
          if (!smg_v) {
            if (vgraphed) {
              verify_logits.resize((size_t)(g + 1) * g_cfg.vocab);
              CK(hipMemcpy(verify_logits.data(), d_logits_b,
                           verify_logits.size() * sizeof(float),
                           hipMemcpyDeviceToHost));
            } else {
              batch_logits(g + 1, verify_logits);
            }
          }
        }
        spec_snap = false;
        const int smk = sampler.top_k;
        verify_ms += elapsed(t);
        rp_lap(RP_VERIFY);
        Sampler target_view = sampler;
        std::vector<typename Sampler::SDist> p_sd(smg_v ? g + 1 : 0);
        int a = 0;
        auto q_dense = [&](int r) -> std::vector<float>& {
          if (q_sparse[r]) {
            q_sparse[r] = 0;
            q_rows[r].assign(g_cfg.vocab, 0.0f);
            for (size_t u = 0; u < q_sd[r].ids.size(); u++)
              q_rows[r][q_sd[r].ids[u]] = q_sd[r].pr[u];
          }
          return q_rows[r];
        };
        int jx_cont = -1;  // 查表接续位的错位修正（抽中的即是目标分布的一抽）
        float jx_cont_lp = 0.0f;
        bool jx_drew = false;  // 接续位在主码流上抽过（target_view 不可回卷）
        if (is_pld) {
          for (; a < g; a++) {
            float px;
            if (smg_v) {
              sms_prep(target_view, a, false, p_sd[a]);
              px = Sampler::sdist_prob(p_sd[a], drafts[a]);
            } else {
              std::copy_n(verify_logits.data() + (size_t)a * g_cfg.vocab,
                          g_cfg.vocab, p_row.data());
              target_view.prepare(p_row);
              px = p_row[drafts[a]];
            }
            draft_lps[a] = px > 0.0f ? logf(px) : -INFINITY;
            if (accept_sampler.uniform() >= (double)px) break;
            target_view.remember(drafts[a]);
          }
        } else {
        for (; a < g; a++) {
          if (a >= g_mtp) {
            // 查表接续位：无 q 的确定性提案，对齐抽中即提交（采样 ngram 轮
            // 同规则）；未中时抽到的 token 就是修正，不走残差重采。
            int s;
            float lp_a = 0.0f;
            if (smg_v) {
              sms_prep(target_view, a, false, p_sd[a]);
              s = target_view.draw_sparse(p_sd[a], &lp_a, false);
            } else {
              std::copy_n(verify_logits.data() + (size_t)a * g_cfg.vocab,
                          g_cfg.vocab, p_row.data());
              target_view.prepare(p_row);
              s = target_view.draw_prepared(p_row, &lp_a, false);
            }
            jx_drew = true;
            if (s != drafts[a]) { jx_cont = s; jx_cont_lp = lp_a; break; }
            draft_lps[a] = lp_a;
            target_view.remember(drafts[a]);
            continue;
          }
          float px, qx;
          const bool q_sp = q_sparse[a];
          if (smg_v && q_sp) {
            sms_prep(target_view, a, false, p_sd[a]);
            px = Sampler::sdist_prob(p_sd[a], drafts[a]);
            qx = Sampler::sdist_prob(q_sd[a], drafts[a]);
          } else {
            if (smg_v) {
              // Sparse verify but dense draft row: materialize p densely.
              sms_prep(target_view, a, false, p_sd[a]);
              p_row.assign(g_cfg.vocab, 0.0f);
              for (size_t u = 0; u < p_sd[a].ids.size(); u++)
                p_row[p_sd[a].ids[u]] = p_sd[a].pr[u];
            } else {
              std::copy_n(verify_logits.data() + (size_t)a * g_cfg.vocab,
                          g_cfg.vocab, p_row.data());
              target_view.prepare(p_row);
            }
            px = p_row[drafts[a]];
            qx = q_dense(a)[drafts[a]];
          }
          draft_lps[a] = px > 0.0f ? logf(px) : -INFINITY;
          double threshold = qx > 0.0f ? std::min(1.0, (double)px / qx) : 0.0;
          if (accept_sampler.uniform() >= threshold) break;
          target_view.remember(drafts[a]);
        }
        }
        int next;
        float next_lp = 0.0f;
        if (!jx_drew)
          target_view.rng = sampler.rng;  // 接续位已抽过主码流：不可回卷
        if (jx_cont >= 0) {
          next = jx_cont;  // 接续位错位：修正即目标分布的一抽，无残差
          next_lp = jx_cont_lp;
        } else if (a < g) {
          if (is_pld) {
            if (smg_v) {
              typename Sampler::SDist q1;
              q1.ids.push_back(drafts[a]);
              q1.pr.push_back(1.0f);
              next = target_view.sample_residual_sparse(p_sd[a], q1, &next_lp);
            } else {
              next = target_view.sample_residual_onehot(p_row, drafts[a], &next_lp);
            }
          } else {
            next = (smg_v && q_sparse[a])
                       ? target_view.sample_residual_sparse(p_sd[a], q_sd[a],
                                                            &next_lp)
                       : target_view.sample_residual(p_row, q_dense(a),
                                                     &next_lp);
          }
        } else if (smg_v) {
          sms_prep(target_view, g, false, p_sd[g]);
          next = target_view.draw_sparse(p_sd[g], &next_lp, false);
        } else {
          std::copy_n(verify_logits.data() + (size_t)g * g_cfg.vocab,
                      g_cfg.vocab, p_row.data());
          target_view.prepare(p_row);
          next = target_view.draw_prepared(p_row, &next_lp, false);
        }
        sampler.rng = target_view.rng;
        if (is_pld) pld_ctl_.update(a, g);
        for (int j = 0; j < g; j++) {
          depth_tot[j]++;
          if (j < a) depth_hits[j]++;
        }
        if (g > 0) gctl.update(g, a);  // γ = 0 rounds carry no draft evidence
        occ.update(g, a);
        ++mtp_rounds;
        last_spec_proposed += g;
        int d = a, stopped_token = -1;
        bool keep_next = true;
        rp_lap(RP_JUDGE);
        if (emit) {
          for (int j = 0; j < a; j++)
            if (!emit(drafts[j], draft_lps[j])) {
              d = j;
              stopped_token = drafts[j];
              stop = true;
              keep_next = false;
              break;
            }
          if (!stop && !emit(next, next_lp)) { stop = true; keep_next = false; }
        }
        rp_lap(RP_EMIT);
        for (int j = 0; j < d; j++) {
          out.push_back(drafts[j]);
          sampler.remember(drafts[j]);
        }
        if (keep_next) {
          out.push_back(next);
          sampler.remember(next);
        }
        accepted += d;
        if (!stop && d == g) {
          gdn_commit(g + 1);  // GDN S: replay all rows
          cur = next;  // full accept; state at q+1+g
        } else {
          ++mtp_roll;
          // Install the state at commit depth d from the verify snapshots —
          // identical to spec_loop_sample's rollback.
          int ngdn = g_cfg.layers - g_cfg.layers / 4;
          gdn_commit(d + 1);  // S after the committed rows (replay)
          CK(hipMemcpyAsync(d_convst, d_csnap + (size_t)(vsnap_row0_ + d) * ngdn * 3 * g_cfg.gdn_nqkv(),
                            (size_t)ngdn * 3 * g_cfg.gdn_nqkv() * 4,
                            hipMemcpyDeviceToDevice, g_str));
          if (ckpt_iraw)
            launch_k_iraw_restore(g_cfg.layers / 4, 1, 1, 128, 0, d_iproj_snap + (size_t)vsnap_row0_ * 128, d_ckpt + (ckpt_S + ckpt_convst + ckpt_ring) / 4, d_iraw, q + 1, q + d + 1, kVSnapRows, g_str);
          const float* ckring = d_ckpt + (ckpt_S + ckpt_convst) / 4;
          for (int p = q + d + 2; p <= q + g + 1; p++)
            CK(hipMemcpyAsync(d_ring + (size_t)(p % 9) * g_cfg.rb(),
                              ckring + (size_t)(p % 9) * g_cfg.rb(), (size_t)g_cfg.rb() * 4,
                              hipMemcpyDeviceToDevice, g_str));
          pos = q + d + 2;
          ple_ringpos = pos % 9;
          I32Set iset{{d_pos, d_ringpos}, {pos, ple_ringpos}, 2};
          launch_k_set_i32(1, 1, 1, 32, 0, iset, g_str);
          restore_dR_row(d, vsnap_row0_);  // row base 0 unless pooled
          cur = stopped_token >= 0 ? stopped_token : next;
        }
        // Committed-token history: rebuild explicitly so it is right whether
        // or not ple_on made the verify append (as spec_loop_chain).
        chist.resize(chist_sz);
        chist.insert(chist.end(), vt.begin(), vt.begin() + d + 1);
        // MTP self-repair over committed positions.
        if (is_pld) {
          if (d > 0)
            CK(hipMemcpyAsync(d_mtap + g_cfg.rb(), spec_taps(d, vsnap_row0_),
                              (size_t)d * g_cfg.rb() * 4, hipMemcpyDeviceToDevice, g_str));
          std::vector<int> mtoks;
          mtoks.reserve((size_t)d + 1);
          mtoks.push_back(cur0);
          for (int j = 0; j < d; j++) mtoks.push_back(drafts[j]);
          mtp_ingest_b(d_mtap, mtoks, d + 1, q);
        } else {
          CK(hipMemcpyAsync(d_miraw, d_mring_ckpt, 512 * 4,
                            hipMemcpyDeviceToDevice, g_str));
          if (d > 0) {
            std::vector<int> mtoks(drafts.begin(), drafts.begin() + d);
            mtp_ingest_b(spec_taps(d, vsnap_row0_), mtoks, d, q + 1);
          } else {
            mtp_pos = q + 1;
            I32Set miset{{d_mpos}, {mtp_pos}, 1};
            launch_k_set_i32(1, 1, 1, 32, 0, miset, g_str);
          }
        }
        vsnap_row0_ = 0;
        rp_lap(RP_COMMIT);
        if (g_sp_on)
          rp[RP_WALL] += std::chrono::duration<double, std::milli>(sclk::now() - rp_top).count();
      } else {
        // ---- no draft, no MTP: plain serial sampling step ----
        VrExcuseS vr_x(*this, vr_on);
        DrExcuseS dr_x(*this, dr_on);
        ++fallback;
        forward_step(cur, false);
        if (!ple_on) chist.push_back(cur);
        ple_ringpos = pos % 9;  // graph advances the device scalar
        // GPU corrections + top-k prefilter first (as the pure serial loop
        // does); dense host sampling only when SMS is ineligible.
        float lp_s = 0.0f;
        int nx = -1;
        if (!sms_sample_serial(sampler, &nx, &lp_s)) {
          get_logits(p_row);
          nx = sampler.sample(p_row, &lp_s);
        }
        if (emit && !emit(nx, lp_s)) break;
        out.push_back(nx);
        cur = nx;
        continue;  // serial steps are not speculation rounds
      }
      ++last_spec_rounds;
      live_spec_rounds = last_spec_rounds;
      live_spec_commits = accepted + last_spec_rounds;
      live_spec_proposed = last_spec_proposed;
      if (stop) break;
    }
    double sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - T0)
            .count();
    last_spec_commit = accepted + last_spec_rounds;
    last_spec_rollbacks = ng_roll + mtp_roll;
    fprintf(stderr,
            "%s chain-sample: %d tokens in %.2f s = %.1f tok/s | rounds=%d "
            "(ngram=%d mtp=%d serial=%d) commit/round=%.2f accepted=%d "
            "proposed=%d rollbacks=%d joint-ext=%d/%d\n",
            log_ts(), (int)out.size(), sec, sec > 0 ? out.size() / sec : 0.0,
            last_spec_rounds, ng_rounds, mtp_rounds, fallback,
            last_spec_rounds ? (double)last_spec_commit / last_spec_rounds : 0.0,
            accepted, last_spec_proposed, last_spec_rollbacks, jx_tokens,
            jx_rounds);
    if (ng_rounds)
      fprintf(stderr,
              "chain-sample ngram: rounds=%d accepted=%d proposed=%d "
              "time=%.0f ms (%.1f ms/round)\n",
              ng_rounds, ng_keep, ng_prop, ng_ms, ng_ms / ng_rounds);
    if (mtp_rounds) {
      fprintf(stderr, "chain-sample mtp depth acc:");
      for (int j = 0; j < 8 && depth_tot[j]; j++)
        fprintf(stderr, " %d:%.3f", j + 1,
                (double)depth_hits[j] / depth_tot[j]);
      fprintf(stderr, "\n");
      gctl.report("chain-sample");
      occ.report("chain-sample");
    }
    if (g_sp_on && mtp_rounds) {
      static const char* const nm[RP_N] = {"yield", "top", "pre", "draft", "verify", "vpool",
                                           "judge", "emit", "commit", "wall"};
      double seg = 0;
      for (int k = 0; k < RP_WALL; k++) seg += rp[k];
      fprintf(stderr, "[roundprof] chain-sample mtp %d rounds, ms/round:", mtp_rounds);
      for (int k = 0; k < RP_N; k++) fprintf(stderr, " %s %.2f", nm[k], rp[k] / mtp_rounds);
      fprintf(stderr, " | other %.2f | γ avg %.2f, commit/round %.2f\n",
              (rp[RP_WALL] - seg) / mtp_rounds, (double)last_spec_proposed / std::max(1, last_spec_rounds),
              last_spec_rounds ? (double)out.size() / last_spec_rounds : 0.0);
      g_sp.report("chain-sample", last_spec_rounds);
    }
    return out;
  }

  // --- decode graphs: G1 = token upload + embed + L0; G2 = [PLE] + L1..end --
  // (g1_exec/g2_exec are per-slot, declared with the slot state above)
  bool graphs_ok = false;
  // QWENOX_GALL_HISPIN：gall 图走高优先级流 + 宿主自旋完成旗标。
  // ceil_probe 实测（10K）：st_hi -0.32ms/tok、zc 自旋 -0.12ms/tok。
  static bool gall_hispin() {
    static const bool v = [] {
      const char* e = getenv("QWENOX_GALL_HISPIN");
      if (e) return e[0] == '1';
#ifdef _WIN32
      return true;
#else
      return false;  // 收益只在 WDDM 测过；Linux 默认维持 hipStreamSynchronize
#endif
    }();
    return v;
  }
  // 自旋等图尾旗标（k_step_incr_amx_seq 在图内最后递增）；500ms 兜底回真同步。
  void gall_wait_zc() {
    const uint32_t target = ++gall_seq_expect_;
    (void)hipStreamQuery(gall_hi_st_);
    const auto wt0 = std::chrono::steady_clock::now();
    uint32_t it = 0;
    // seq 单调递增；等「至少 target 次完成」。等号判等在积压等待（seq 已超过
    // target）下会每次白烧 500ms 兜底。
    while (__atomic_load_n(p_gall_seq_, __ATOMIC_ACQUIRE) < target) {
#ifdef _WIN32
      YieldProcessor();
#elif defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
      if ((++it & 4095u) == 0) {
        (void)hipStreamQuery(gall_hi_st_);
        if (std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - wt0).count() > 500.0) {
          CK(hipStreamSynchronize(gall_hi_st_));
          break;
        }
      }
    }
    (void)hipStreamQuery(gall_hi_st_);
  }
  void build_graphs() {
    viz::ensure(bound_);  // QWENOX_VIZ: the ring pointer is baked into the graphs
    if (dbg || perf || getenv("QWENOX_NOGRAPH")) return;
    // cvec probe 要在 host 端读投影前/后残差：捕获图里不跑 host 代码，直接禁用。
    if (cvec_.probe_on()) return;
    // pre-populate lazy caches (hipMalloc/hipMemcpy are illegal during capture)
    for (int l = 0; l < g_cfg.layers; l++) {
      char p[128];
      snprintf(p, sizeof p, "layers.%d.attn_hyper_connection", l);
      ensure_hcnorm(p);
      snprintf(p, sizeof p, "layers.%d.mlp_hyper_connection", l);
      ensure_hcnorm(p);
      if (is_qsa(l)) {
        snprintf(p, sizeof p, "layers.%d.self_attn.q_norm.weight", l);
        ensure_norm256(p);
        snprintf(p, sizeof p, "layers.%d.self_attn.k_norm.weight", l);
        ensure_norm256(p);
      }
    }
    ensure_hcnorm("hyper_connection_mixer");
    if (router_q8_on()) {
      int quantized = 0;
      for (int l = 0; l < g_cfg.layers; l++) {
        char p[128];
        snprintf(p, sizeof p, "layers.%d.mlp.gate.weight", l);
        const auto rq = ensure_router_q8(l, wview(ckpt.at(p)));
        if (rq.q && rq.sc) quantized++;
      }
      CK(hipDeviceSynchronize());
      fprintf(stderr, "router q8: %d layers quantized to per-row int8 (QWENOX_ROUTER_Q8=1)\n", quantized);
    }
    if (hc_q4_on() && (hcf_active() || vhc_on_)) {
      auto prep_hc = [&](const char* pfx) {
        char b[160];
        snprintf(b, sizeof b, "%s.input_mix_weight_down.weight", pfx);
        ensure_hc_q4(b, wview(ckpt.at(b)));
        snprintf(b, sizeof b, "%s.input_mix_weight_up.weight", pfx);
        ensure_hc_q4(b, wview(ckpt.at(b)));
      };
      for (int l = 0; l < g_cfg.layers; l++) {
        char p[128];
        snprintf(p, sizeof p, "layers.%d.attn_hyper_connection", l);
        prep_hc(p);
        snprintf(p, sizeof p, "layers.%d.mlp_hyper_connection", l);
        prep_hc(p);
      }
      prep_hc("hyper_connection_mixer");
      CK(hipDeviceSynchronize());
      fprintf(stderr, "hc q4: 194 HC weights quantized to q4g64 (QWENOX_HC_Q4=1)\n");
    }
    if (router_q8_on() || hc_q4_on()) pf_refresh();
    hipStream_t cap;
    CK(hipStreamCreate(&cap));
    g_str = cap;
    g_kprof_mute = true;  // hipEventRecord 进捕获流会把 event 录进图里
    hipGraph_t g1, g2;
    CK(hipStreamBeginCapture(cap, hipStreamCaptureModeGlobal));
    CK(hipMemcpyAsync(d_token, p_token, 4, hipMemcpyHostToDevice, cap));
    enq_embed();
    enq_layer(0);
    CK(hipStreamEndCapture(cap, &g1));
    CK(hipStreamBeginCapture(cap, hipStreamCaptureModeGlobal));
    if (ple_on) ple_gpu();
    for (int l = 1; l < g_cfg.layers; l++) enq_layer(l);
    enq_final();
    launch_k_step_incr(1, 1, 1, 1, 0, d_pos, d_ringpos, cap);
    CK(hipStreamEndCapture(cap, &g2));
    hipGraph_t gall = nullptr;
    const bool use_gall = !env_zero("QWENOX_UNIFIED_GRAPH") && !d_cs1 && d_zc_tok &&
                          d_zc_amx && (!ple_on || d_zc_ple);
    if (use_gall) {
      hcf_ready_ = false;
      hcf_rh_ = d_Rhat;
      if (gall_hispin() && !gall_hi_st_) {
        int lo_p = 0, hi_p = 0;
        CK(hipDeviceGetStreamPriorityRange(&lo_p, &hi_p));
        CK(hipStreamCreateWithPriority(&gall_hi_st_, hipStreamNonBlocking, hi_p));
        CK(hipHostMalloc((void**)&p_gall_seq_, 64,
                         hipHostMallocMapped | hipHostMallocCoherent));
        CK(hipHostGetDevicePointer((void**)&d_gall_seq_, p_gall_seq_, 0));
        *p_gall_seq_ = 0;
      }
      CK(hipStreamBeginCapture(cap, hipStreamCaptureModeGlobal));
      enq_embed_src(d_zc_tok);
      enq_layer(0);
      if (ple_on) enq_ple_zc();
      for (int l = 1; l < g_cfg.layers; l++) enq_layer(l);
      enq_final();
      if (gall_hi_st_)
        launch_k_step_incr_amx_seq(1, 1, 1, 1, 0, d_pos, d_ringpos, d_argmax, p_zc_amx, d_gall_seq_, cap);
      else
        launch_k_step_incr_amx(1, 1, 1, 1, 0, d_pos, d_ringpos, d_argmax, p_zc_amx, cap);
      CK(hipStreamEndCapture(cap, &gall));
    }
    // gall_samp: the same unified decode graph, but the argmax tail is extended
    // with the sampling chain (logits copy -> corrections -> radix top-k ->
    // collect into coherent zero-copy memory). All round-varying inputs come
    // from the coherent header/penalty lists, so one captured graph serves
    // every sampling round. Output is bit-identical to the eager sms path.
    hipGraph_t gsamp = nullptr;
    static const bool samp_graph_on = !env_zero("QWENOX_SMS_GRAPH");
    if (use_gall && samp_graph_on && p_sm_ci && p_sm_cv &&
        d_sm_ci_zc && d_sm_cv_zc) {
      if (!d_sm_scratch) DALLOC(&d_sm_scratch, (size_t)SMS_ROWS * g_cfg.vocab * 4);
      hcf_ready_ = false;
      hcf_rh_ = d_Rhat;
      CK(hipStreamBeginCapture(cap, hipStreamCaptureModeGlobal));
      enq_embed_src(d_zc_tok);
      enq_layer(0);
      if (ple_on) enq_ple_zc();
      for (int l = 1; l < g_cfg.layers; l++) enq_layer(l);
      enq_final(false);
      const int vocab = g_cfg.vocab;
      launch_k_f32_copy_vec4_hdr(std::min<unsigned>(256u, (unsigned)((vocab / 4 + 255) / 256)), 256, 0, cap, d_sm_scratch, d_logits, vocab, d_zc_sm_hdr);
      launch_k_corr_apply_hdr(dim3(1, 1), 256, 0, cap, d_sm_scratch, vocab, d_sm_ci_zc,
                                                    d_sm_cv_zc, d_zc_sm_hdr, nullptr);
      launch_k_tk_init_hdr(1, 32, 0, cap, d_sm_ctrl, d_zc_sm_hdr);
      launch_k_zero_u32(1, 256, 0, cap, d_sm_hist, 4096);
      launch_k_tk_hist_hdr_0(dim3(8, 1), 256, 0, cap, d_logits, d_sm_scratch, vocab, vocab,
                                                    d_sm_ctrl, d_sm_hist, d_zc_sm_hdr);
      launch_k_tk_scan_0(dim3(1, 1), 256, 0, cap, d_sm_hist, d_sm_ctrl, d_sm_cand_n_zc);
      launch_k_zero_u32(1, 256, 0, cap, d_sm_hist, 4096);
      launch_k_tk_hist_hdr_1(dim3(8, 1), 256, 0, cap, d_logits, d_sm_scratch, vocab, vocab,
                                                    d_sm_ctrl, d_sm_hist, d_zc_sm_hdr);
      launch_k_tk_scan_1(dim3(1, 1), 256, 0, cap, d_sm_hist, d_sm_ctrl, d_sm_cand_n_zc);
      launch_k_tk_collect_hdr(dim3(8, 1), 256, 0, cap, d_logits, d_sm_scratch, vocab, vocab,
                                                    d_sm_ctrl, d_sm_cand_ids_zc,
                                                    d_sm_cand_vals_zc, d_sm_cand_n_zc,
                                                    SMS_TCAP, d_zc_sm_hdr);
      if (gall_hi_st_)
        launch_k_step_incr_amx_seq(1, 1, 1, 1, 0, d_pos, d_ringpos, d_argmax, p_zc_amx, d_gall_seq_, cap);
      else
        launch_k_step_incr_amx(1, 1, 1, 1, 0, d_pos, d_ringpos, d_argmax, p_zc_amx, cap);
      CK(hipStreamEndCapture(cap, &gsamp));
    }
    // gall_pipe (QWENOX_SAMP_GPU, opt-in): the sampling tail runs fully on
    // device (GPU penalties from the vocab count array, splitmix64 draw) and
    // emits each token into the coherent ring, so the host submits the next
    // graph without waiting for the previous one (depth-2 pipeline). Opt-in:
    // device expf cannot replicate host expf bit-exactly (RNG identical,
    // distribution-equivalent). fp8 PLE tables only; unsupported sampler
    // configs fall back to the host path per request.
    hipGraph_t gpipe = nullptr;
    static const bool pipe_env =
        win_default_on("QWENOX_SAMP_GPU");
    if (use_gall && gall_hi_st_ && pipe_env && p_sm_ci && p_sm_cv && d_sm_ci_zc &&
        d_sm_cv_zc && (!ple_on || (!ple_iq4 && !ple_q50 && !ple_q80 && !ple_bf16))) {
      if (!d_sm_scratch) DALLOC(&d_sm_scratch, (size_t)SMS_ROWS * g_cfg.vocab * 4);
      hcf_ready_ = false;
      hcf_rh_ = d_Rhat;
      CK(hipStreamBeginCapture(cap, hipStreamCaptureModeGlobal));
      enq_embed_src(d_zc_tok);
      enq_layer(0);
      if (ple_on) enq_ple_zc_pipe();
      for (int l = 1; l < g_cfg.layers; l++) enq_layer(l);
      enq_final(false);
      const int vocab = g_cfg.vocab;
      launch_k_f32_copy_vec4_hdr(std::min<unsigned>(256u, (unsigned)((vocab / 4 + 255) / 256)), 256, 0, cap, d_sm_scratch, d_logits, vocab, d_zc_sm_hdr);
      launch_k_corr_apply_hist(dim3(1, 1), 256, 0, cap, d_sm_scratch, vocab, d_sm_ci_zc, d_sm_cv_zc, d_zc_sm_hdr, d_samp_hist);
      launch_k_tk_init_hdr(1, 32, 0, cap, d_sm_ctrl, d_zc_sm_hdr);
      launch_k_zero_u32(1, 256, 0, cap, d_sm_hist, 4096);
      launch_k_tk_hist_hdr_0(dim3(8, 1), 256, 0, cap, d_logits, d_sm_scratch, vocab, vocab,
                                                    d_sm_ctrl, d_sm_hist, d_zc_sm_hdr);
      launch_k_tk_scan_0(dim3(1, 1), 256, 0, cap, d_sm_hist, d_sm_ctrl, d_sm_cand_n_zc);
      launch_k_zero_u32(1, 256, 0, cap, d_sm_hist, 4096);
      launch_k_tk_hist_hdr_1(dim3(8, 1), 256, 0, cap, d_logits, d_sm_scratch, vocab, vocab,
                                                    d_sm_ctrl, d_sm_hist, d_zc_sm_hdr);
      launch_k_tk_scan_1(dim3(1, 1), 256, 0, cap, d_sm_hist, d_sm_ctrl, d_sm_cand_n_zc);
      launch_k_tk_collect_hdr(dim3(8, 1), 256, 0, cap, d_logits, d_sm_scratch, vocab, vocab,
                                                    d_sm_ctrl, d_sm_cand_ids_zc,
                                                    d_sm_cand_vals_zc, d_sm_cand_n_zc,
                                                    SMS_TCAP, d_zc_sm_hdr);
      launch_k_samp_prepare_draw(1, 256, 0, cap, d_sm_cand_ids_zc, d_sm_cand_vals_zc, d_sm_cand_n_zc, d_zc_sm_hdr,
          d_pipe_rng_, d_samp_hist, d_zc_tok, d_pipe_out_lp_, d_pipe_out_flag_,
          nullptr, nullptr, nullptr);
      launch_k_pipe_emit(1, 1, 1, 1, 0, d_zc_tok, d_pipe_out_lp_, d_pipe_out_flag_, p_pipe_ring_tok, p_pipe_ring_lp, d_pipe_ring_w_, cap);
      launch_k_step_incr_amx_seq(1, 1, 1, 1, 0, d_pos, d_ringpos, d_argmax, p_zc_amx, d_gall_seq_, cap);
      CK(hipStreamEndCapture(cap, &gpipe));
    }
    g_str = nullptr;
    g_kprof_mute = false;
    CK(hipGraphInstantiate(&g1_exec, g1, nullptr, nullptr, 0));
    CK(hipGraphInstantiate(&g2_exec, g2, nullptr, nullptr, 0));
    if (gall) {
      CK(hipGraphInstantiate(&gall_exec, gall, nullptr, nullptr, 0));
      CK(hipGraphDestroy(gall));
    }
    if (gsamp) {
      CK(hipGraphInstantiate(&gall_samp_exec, gsamp, nullptr, nullptr, 0));
      CK(hipGraphDestroy(gsamp));
    }
    if (gpipe) {
      CK(hipGraphInstantiate(&gall_pipe_exec, gpipe, nullptr, nullptr, 0));
      CK(hipGraphInstantiate(&gall_pipe_exec2, gpipe, nullptr, nullptr, 0));
      CK(hipGraphDestroy(gpipe));
      fprintf(stderr, "pipeline graph captured (gall_pipe_exec ok)\n");
    }
    CK(hipGraphDestroy(g1));
    CK(hipGraphDestroy(g2));
    vb_forget_stream(cap);
    CK(hipStreamDestroy(cap));
    graphs_ok = true;
    fprintf(stderr, "decode graphs captured (ple=%d, unified=%d, samp=%d)\n", (int)ple_on,
            gall_exec != nullptr ? 1 : 0, gall_samp_exec != nullptr ? 1 : 0);
    crashdiag::note("decode graphs captured");
  }

  // ==================== P3-B: spec-verify segment graphs ====================
  // One graph set per batch size P (= gamma+1): seg 0 = pinned token upload +
  // embed + L0 + PLE device phase + L1..L2; then per QSA layer lq an eager
  // indexer (qsa_idx_b: base-dependent host grids) followed by a captured
  // segment with lq's layer body and the dense layers up to the next QSA; the
  // last segment also carries the d_R handoff, the HC mixer read, the batched
  // lm_head. Every base-dependent write inside a captured
  // segment reads *d_vbase (P3-A/P3-B device base), so a replay with a new
  // base is bit-identical to the eager path: same kernels, same inputs, same
  // order — only the base scalar moved to device memory. The PLE gather, KV
  // page backing, indexer and the pos/argmax readback stay eager per round.
  bool vg_capturing_ = false;      // suppresses capture-illegal side ops
  int* p_vgtok = nullptr;          // pinned token staging for seg 0's H2D node
  int* p_vgbase = nullptr;         // pinned base staging for the d_vbase write

  bool vgraph_ok(int P, int base) {
    // Default-on across Windows and Linux (QWENOX_VGRAPH=0 opts back into eager
    // verify). Single-segment verify graph replay eliminates ~800 eager kernel
    // launches and 80 cross-stream hipStreamWaitEvent barriers per round, which
    // otherwise keep ROCm's host signal thread spinning on a Zen 5 core (~74%
    // CPU, ~15 W extra APU package power on Strix Halo).
    static const bool off = env_zero("QWENOX_VGRAPH");
    if (off || !vbase_on()) return false;
    if (dbg || perf || g_kprof_on) return false;
    if (P < 2 || P > kVGMaxP || base + P > maxctx) return false;
    const bool dense_mode = (base + P <= g_index_first);
    const bool sparse_mode = (base >= g_index_first);
    if (!sparse_mode && !dense_mode) return false;
    if (mrope_active_ || cut_abs >= 0 || !cut_plan_.empty() || qsa_dense ||
        qsa_loop || qsa_wmma6)
      return false;
    if (ple_on && ple_loop) return false;
    if (ngram_verify_active || ws_lent_ || prog_total > 0) return false;
    // Per-slot graphs live in QWENOX_SLOT_FIELDS (each slot bakes its own
    // d_ptab, d_R, d_S, ...). When concurrent peers are active, let the
    // rendezvous batched verify (vseg_pool_fn) take them instead.
    if (vseg_active_fn && vseg_active_fn() > 1) return false;
    if (injp_cur >= 0 || !hcw_site_.empty() || yb_bf16_) return false;
    if (cvec_.probe_on()) return false;
    // D1b mid-chunk GPU lending is not part of the graphs (production has
    // moe_lt on, which already makes the yield a no-op).
    if (ws_ok_ && borrow_query_fn && !moe_lt && P > conc_rmax_) return false;
    return true;
  }

  // Capture the single-segment graph for P (kernels do not execute while
  // capturing). kv_prepare runs first so the indexer sees a backed page table.
  // On any capture error the set is discarded and the caller stays eager.
  bool vgraph_capture(int P, int base, bool dense_mode) {
    VGraph& G = dense_mode ? vgd_[P - 2] : vg_[P - 2];
    if (!p_vgtok) {
      if (hipHostMalloc((void**)&p_vgtok, kVGMaxP * 4, hipHostMallocDefault) !=
              hipSuccess ||
          hipHostMalloc((void**)&p_vgbase, 4, hipHostMallocDefault) != hipSuccess)
        return false;
    }
    kv_prepare(base, base + P);
    set_vbase(base);
    hipStream_t cap = nullptr;
    if (hipStreamCreate(&cap) != hipSuccess) return false;
    bool ok = true;
    hipStream_t save = g_str;
    g_str = cap;
    g_kprof_mute = true;
    vg_capturing_ = true;
    ropecs_base_ = -1;  // force k_rope_cs to be captured into the graph
    auto end_seg = [&]() {
      hipGraph_t gr = nullptr;
      if (hipStreamEndCapture(cap, &gr) != hipSuccess || !gr) return false;
      hipGraphExec_t ex = nullptr;
      const bool iok =
          hipGraphInstantiate(&ex, gr, nullptr, nullptr, 0) == hipSuccess;
      (void)hipGraphDestroy(gr);
      if (!iok) return false;
      G.seg[G.nseg++] = ex;
      return true;
    };
    G.one_seg = true;
    if (hipStreamBeginCapture(cap, hipStreamCaptureModeGlobal) != hipSuccess)
      ok = false;
    if (ok) {
      enq_embed_body(p_vgtok, P);
      enq_layer_b(0, P, false, true, base, d_vbase);
      if (ple_on) enq_ple_device_b(P, base, 0);
      for (int l = 1; l < g_cfg.layers; l++) {
        const bool fuse_prev = gr_scatter_norm && l > 1;
        const bool flush_mlp = !gr_scatter_norm || l == g_cfg.layers - 1;
        enq_layer_b(l, P, fuse_prev, flush_mlp, base, d_vbase, false);
      }
      const int rb = g_cfg.rb();
      if (gr_bf16)
        launch_k_bf16_to_f32((rb + 255) / 256, 1, 1, 256, 0, (const uint16_t*)d_Rb + (size_t)(P - 1) * rb, d_R, rb, cap);
      else
        CK(hipMemcpyAsync(d_R, d_Rb + (size_t)(P - 1) * rb, (size_t)rb * 4,
                          hipMemcpyDeviceToDevice, cap));
      batch_logits_device(P);
      ok = end_seg();
      if (ok) {
        G.bnd_injp_cur[0] = injp_cur;
        G.bnd_injp_for[0] = injp_for;
      }
    }
    ropecs_base_ = -1;  // capture did not execute k_rope_cs on device
    g_str = save;
    g_kprof_mute = false;
    vg_capturing_ = false;
    vb_forget_stream(cap);
    (void)hipStreamDestroy(cap);
    if (!ok || G.nseg == 0) {
      for (int s = 0; s < G.nseg; s++) (void)hipGraphExecDestroy(G.seg[s]);
      G.nseg = 0;
      (void)hipGetLastError();  // clear any capture error
      return false;
    }
    return true;
  }

  // One spec-verify round on the graphs: eager head (page backing, device
  // base, PLE gather, token staging), graph replay, eager tail (position
  // mirrors + blocking argmax readback). Matches prefill_batch(final=false) +
  // batch_argmax.
  void vgraph_run(const std::vector<int>& tokens, int base, int* vout,
                  bool dense_mode) {
    vr_flush_pending();
    const int P = (int)tokens.size();
    VGraph& G = dense_mode ? vgd_[P - 2] : vg_[P - 2];
    if (d_S_bf16 && gdn_state_bf16_on() && !s_bf16_valid) gdn_s_to_bf16(g_str);
    kv_prepare(base, base + P);
    *p_vgbase = base;
    CK(hipMemcpyAsync(d_vbase, p_vgbase, 4, hipMemcpyHostToDevice, g_str));
    vz_base_ = base;  // QWENOX_VIZ: eager parts below tag rows like the replays
    vz_dvb_ = nullptr;
    vz_rowtab_ = nullptr;
    vz_rows_ = true;
    xf16_src = nullptr;  // a new batch invalidates the bf16 conversion cache
    if (ple_on) {
      ple_drop_all();  // graph verify: one flight, fixed staging buffer 0
      int64_t pre0, pre1;
      ple_pre01(chist, pre0, pre1);
      // fixed staging buffer 0: seg 0's dequant reads ple_eb_dev
      ple_spawn(ple_cur(), std::vector<int>(tokens), base, pre0, pre1,
                (uint8_t*)ple_eb, 0);
      for (int t : tokens) chist.push_back(t);
      ple_join(ple_cur());
      ple_cur().valid = false;
      // replay consumed staging buffer 0, the next gather writes 1
      ple_par = 1;
    }
    memcpy(p_vgtok, tokens.data(), P * 4);
    CK(hipGraphLaunch(G.seg[0], g_str));
    // Graph replay runs no host code: restore the HC inject-partials pipeline
    // state the capture left after this segment, so any subsequent eager code
    // sees the same state.
    injp_cur = G.bnd_injp_cur[0];
    injp_for = G.bnd_injp_for[0];
    pos = base + P;
    ple_ringpos = (base + P) % 9;
    CK(hipMemcpyAsync(d_pos, &pos, 4, hipMemcpyHostToDevice, g_str));
    CK(hipMemcpyAsync(d_ringpos, &ple_ringpos, 4, hipMemcpyHostToDevice, g_str));
    if (vout) {  // Greedy only. Sampled verify consumes the logits directly.
      argmax_rows(d_logits_b, g_cfg.vocab, P, d_amx_cand, d_argmax_arr, g_str);
      CK(hipMemcpy(vout, d_argmax_arr, (size_t)P * 4, hipMemcpyDeviceToHost));
    }
  }

  // verify_graph_round_try: graph fast path for MTP verify; false -> caller
  // runs the legacy eager sequence. The first qualifying round per P stays
  // eager (warms the P-shaped GEMM/LT descriptors), the second captures.
  bool verify_graph_round_try(const std::vector<int>& tokens, int base,
                              int* vout) {
    const int P = (int)tokens.size();
    if (!vgraph_ok(P, base)) return false;
    const bool dense_mode = (base + P <= g_index_first);
    VGraph& G = dense_mode ? vgd_[P - 2] : vg_[P - 2];
    int& warm = dense_mode ? vgd_warm_[P - 2] : vg_warm_[P - 2];
    if (G.nseg < 0) return false;
    if (!G.nseg) {
      if (warm++ < 1) return false;
      if (!vgraph_capture(P, base, dense_mode)) {
        G.nseg = -1;
        fprintf(stderr, "verify graphs: capture failed for P=%d (%s), staying eager\n",
                P, dense_mode ? "dense" : "sparse");
        return false;
      }
      fprintf(stderr, "verify graphs captured (slot %d, P=%d, %s, %d segments)\n",
              bound_, P, dense_mode ? "dense" : "sparse", G.nseg);
      crashdiag::note("verify graphs captured P=%d base=%d %s", P, base,
                      dense_mode ? "dense" : "sparse");
    }
    vgraph_run(tokens, base, vout, dense_mode);
    return true;
  }

  // Sampled-verify variant of the graph fast path (P3-Bs). The per-P graph
  // sets are shared with the greedy path: their tail already computes the
  // batch logits into d_logits_b, so the
  // same kernels serve both loops. The blocking argmax readback is skipped;
  // the caller's sampling reads d_logits_b on device (top-k) or D2H-copies it.
  bool verify_graph_sample_try(const std::vector<int>& tokens, int base) {
    return verify_graph_round_try(tokens, base, nullptr);
  }

  // ---- D1b borrow workspace ----------------------------------------------
  // Second, small copy of every maxbatch_cap-sized row buffer a borrower can
  // reach: spec verify runs the full prefill_chunk path at P <= conc_rmax_
  // and mtp_step touches row 0 of d_mRb/d_xbf16/d_eb/d_xb/d_Gb/d_t320b/
  // d_qnb/d_Unb/d_convoutb/d_tokarr; serial decode stays on the P=1 buffers
  // and its graphs bake only those (never BP-sized ones). Buffers provably
  // dead at a layer boundary stay shared: d_wbf16, d_gdn_ws, d_gdn_split_ws,
  // d_logits_b, d_eoff, d_gg_uq, d_iscores tiles are row-windowed... (see
  // HANDOFF-CONCURRENCY §5.2 audit), d_posarr/d_ringarr (constant).
  // d_moetiles/d_moentiles/moe_routing/moe_lt/qsa_union paths are never taken
  // at P <= conc_rmax_; conc_borrow_yield refuses to lend when they are on.
#define QWENOX_WS_FIELDS(X)                                                     \
  X(d_Rb) X(d_Rhatb) X(d_Rhatbf16) X(d_hcsc) X(d_xb) X(d_yb) X(d_Gb)          \
  X(d_t320b)                                                                  \
  X(d_w4b) X(d_qkvb) X(d_zb) X(d_g48b) X(d_beta48b) X(d_qgb) X(d_qsb)        \
  X(d_gsb) X(d_kbb) X(d_vbb) X(d_ropecs) X(d_attnb) X(d_routerb)             \
  X(d_topidsb) X(d_topwb) X(d_slot_order) X(d_guvb) X(d_hidb) X(d_moeaccb)   \
  X(d_pair_a) X(d_pair_b) X(d_ngrp)                                          \
  X(d_eyb) X(d_sgb) X(d_eb) X(d_xbf16) X(d_xbf16b) X(d_tokidx) X(d_pweight)  \
  X(d_pairids) X(d_convb) X(d_keysb) X(d_plevb) X(d_qnb) X(d_Ub) X(d_Unb)    \
  X(d_convoutb) X(d_tokarr) X(d_img_inj) X(d_iproj) X(d_iq) X(d_iqh) X(d_iselected)   \
  X(d_iscores) X(d_mRb) X(d_mRhatb) X(d_mtap)
  struct WsPtrs {
#define QWENOX_WS_DECL(f) decltype(GpuModel::f) f = nullptr;
    QWENOX_WS_FIELDS(QWENOX_WS_DECL)
#undef QWENOX_WS_DECL
    float *d_injp0 = nullptr, *d_injp1 = nullptr;
    float* ple_eb = nullptr;
    uint8_t* ple_eb_dev = nullptr;
  };
  WsPtrs ws_small_, ws_saved_;
  bool ws_lent_ = false, ws_ok_ = false;
  hipEvent_t conc_ev_a_ = nullptr, conc_ev_b_ = nullptr;
  long conc_lends_ = 0;  // D1b diagnostics: total lends since init

  // Mirror of the constructor's BP-sized block at R rows. Each field is
  // allocated only when the big counterpart exists (same feature flags), so
  // "small == nullptr" always implies "big == nullptr" and the lend/takeback
  // guards below never drop a live buffer.
  void ws_alloc_small(int R) {
    if (ws_ok_ || R < 1) return;
    const size_t B = (size_t)R;
    const size_t gd = (size_t)g_cfg.d, rb = (size_t)g_cfg.rb(),
                 gr = (size_t)g_cfg.gr_rank, nqkv = (size_t)g_cfg.gdn_nqkv(),
                 hv = (size_t)g_cfg.gdn_hv, gv = (size_t)g_cfg.gdn_v(),
                 qq = (size_t)g_cfg.qsa_q(), qqg = (size_t)g_cfg.qsa_qg();
#define QWENOX_WS_DUP(p, bytes) \
    if (p) DALLOC(&ws_small_.p, (bytes))
    QWENOX_WS_DUP(d_Rb, B * rb * 4);
    QWENOX_WS_DUP(d_Rhatb, B * rb * 4);
    QWENOX_WS_DUP(d_Rhatbf16, B * rb * 2);
    QWENOX_WS_DUP(d_hcsc, B * 4 * 4);
    QWENOX_WS_DUP(d_xb, B * gd * 4);
    QWENOX_WS_DUP(d_yb, B * gd * 4);
    QWENOX_WS_DUP(d_Gb, B * rb * 4);
    QWENOX_WS_DUP(d_t320b, B * gr * 4);
    QWENOX_WS_DUP(d_w4b, B * 4 * 4);
    QWENOX_WS_DUP(d_qkvb, B * nqkv * 4);
    QWENOX_WS_DUP(d_zb, B * std::max(gv, qq) * 4);
    QWENOX_WS_DUP(d_g48b, B * hv * 4);
    QWENOX_WS_DUP(d_beta48b, B * hv * 4);
    QWENOX_WS_DUP(d_qgb, B * qqg * 4);
    QWENOX_WS_DUP(d_qsb, B * qq * 4);
    QWENOX_WS_DUP(d_gsb, B * qq * 4);
    QWENOX_WS_DUP(d_kbb, B * 512 * 4);
    QWENOX_WS_DUP(d_vbb, B * 512 * 4);
    QWENOX_WS_DUP(d_ropecs, B * 32 * sizeof(float2));
    QWENOX_WS_DUP(d_attnb, B * std::max(gv, qq) * 4);
    QWENOX_WS_DUP(d_routerb, B * 512 * 4);
    QWENOX_WS_DUP(d_topidsb, B * 16 * 4);
    QWENOX_WS_DUP(d_topwb, B * 16 * 4);
    QWENOX_WS_DUP(d_slot_order, 256 * 4);
    QWENOX_WS_DUP(d_pair_a, 256 * 4);
    QWENOX_WS_DUP(d_pair_b, 256 * 4);
    QWENOX_WS_DUP(d_ngrp, 4);
    QWENOX_WS_DUP(d_guvb, B * g_cfg.topk * (moe_deterministic ? gd : (size_t)g_cfg.moe_mid * 2) * 4);
    QWENOX_WS_DUP(d_hidb, B * g_cfg.topk * (size_t)g_cfg.moe_mid * 4);
    QWENOX_WS_DUP(d_moeaccb, B * gd * 4);
    QWENOX_WS_DUP(d_eyb, B * gd * 4);
    QWENOX_WS_DUP(d_sgb, B * 4);
    QWENOX_WS_DUP(d_eb, B * gd * 4);
    QWENOX_WS_DUP(d_xbf16, B * std::max(rb, nqkv) * 2);
    QWENOX_WS_DUP(d_xbf16b, B * std::max(gv, qq) * 2);
    QWENOX_WS_DUP(d_tokidx, B * g_cfg.topk * 4);
    QWENOX_WS_DUP(d_pweight, B * g_cfg.topk * 4);
    QWENOX_WS_DUP(d_pairids, B * g_cfg.topk * 4);
    QWENOX_WS_DUP(d_convb, B * nqkv * 4);
    QWENOX_WS_DUP(d_keysb, B * nqkv * 4);
    QWENOX_WS_DUP(d_plevb, B * gd * 4);
    QWENOX_WS_DUP(d_qnb, B * nqkv * 4);
    QWENOX_WS_DUP(d_Ub, B * nqkv * 4);
    QWENOX_WS_DUP(d_Unb, B * nqkv * 4);
    QWENOX_WS_DUP(d_convoutb, B * nqkv * 4);
    QWENOX_WS_DUP(d_tokarr, B * 4);
    QWENOX_WS_DUP(d_img_inj, B * sizeof(int2));
    if (d_iproj) {  // !qsa_dense indexer block
      DALLOC(&ws_small_.d_iproj, B * 640 * 4);
      DALLOC(&ws_small_.d_iq, B * 512 * 4);
      if (d_iqh) DALLOC(&ws_small_.d_iqh, B * 512 * 2);
      DALLOC(&ws_small_.d_iselected, B * INDEX_BUDGET * 4);
      DALLOC(&ws_small_.d_iscores,
             (size_t)std::min(R, INDEX_BATCH) * 4 * index_blocks * 4);
    }
    QWENOX_WS_DUP(d_mRb, B * rb * 4);
    QWENOX_WS_DUP(d_mRhatb, B * rb * 4);
    QWENOX_WS_DUP(d_mtap, B * rb * 4);
#undef QWENOX_WS_DUP
    if (d_injp[0]) {
      DALLOC(&ws_small_.d_injp0, B * 16 * 4);
      DALLOC(&ws_small_.d_injp1, B * 16 * 4);
    }
    if (ple_eb) {
      CK(hipHostMalloc((void**)&ws_small_.ple_eb, B * gd * 4,
                       hipHostMallocDefault));
      CK(hipHostGetDevicePointer((void**)&ws_small_.ple_eb_dev,
                                 ws_small_.ple_eb, 0));
    }
    CK(hipEventCreate(&conc_ev_a_));  // timing events: quantum clock
    CK(hipEventCreate(&conc_ev_b_));
    ws_ok_ = true;
  }

  void ws_lend() {  // members -> small set; big pointers saved in ws_saved_
    vr_flush_pending();
#define QWENOX_WS_SAVE(f) \
    ws_saved_.f = f;    \
    if (ws_small_.f) f = ws_small_.f;
    QWENOX_WS_FIELDS(QWENOX_WS_SAVE)
#undef QWENOX_WS_SAVE
    ws_saved_.d_injp0 = d_injp[0];
    ws_saved_.d_injp1 = d_injp[1];
    if (ws_small_.d_injp0) {
      d_injp[0] = ws_small_.d_injp0;
      d_injp[1] = ws_small_.d_injp1;
    }
    ws_saved_.ple_eb = ple_eb;
    ws_saved_.ple_eb_dev = ple_eb_dev;
    if (ws_small_.ple_eb) {
      ple_eb = ws_small_.ple_eb;
      ple_eb_dev = ws_small_.ple_eb_dev;
    }
    ws_lent_ = true;
  }
  void ws_takeback() {  // members -> big set (exact inverse of ws_lend)
    vr_flush_pending();
#define QWENOX_WS_REST(f) \
    if (ws_small_.f) f = ws_saved_.f;
    QWENOX_WS_FIELDS(QWENOX_WS_REST)
#undef QWENOX_WS_REST
    if (ws_small_.d_injp0) {
      d_injp[0] = ws_saved_.d_injp0;
      d_injp[1] = ws_saved_.d_injp1;
    }
    if (ws_small_.ple_eb) {
      ple_eb = ws_saved_.ple_eb;
      ple_eb_dev = ws_saved_.ple_eb_dev;
    }
    ws_lent_ = false;
  }

  // Layer-boundary yield inside a big prefill chunk. Nobody queued: one
  // atomic read. Contended: drain the layers enqueued so far (event sync),
  // and if the GPU-busy quantum elapsed, lend the small workspace and block
  // in borrow_fn until the turnstile comes back. The chunk's live state
  // (residual stream in the big set, per-slot fields, KV pages) is untouched
  // by the borrower; chunk-level member state is restored explicitly.
  void conc_borrow_yield(int base, int P, int layer) {
    if (!ws_ok_ || !borrow_query_fn || ws_lent_ || P <= conc_rmax_) return;
    // moe_lt: unduplicated scratch live across layers. qsa_union's
    // d_ublk/d_umask/d_ucount are written and consumed inside one qsa_flash_b
    // call -> dead at this layer boundary, so a borrower may reuse them
    // (aggr 10-05: union is default-on; refusing here would disable D1b).
    if (moe_lt) return;
    if (!borrow_query_fn()) return;
    CK(hipEventRecord(conc_ev_b_, g_str));
    CK(hipEventSynchronize(conc_ev_b_));  // GPU drained through this layer
    float gpu_ms = 0;
    CK(hipEventElapsedTime(&gpu_ms, conc_ev_a_, conc_ev_b_));
    if (gpu_ms < conc_quantum_ms_) return;
    fprintf(stderr, "%s [conc] prefill lends GPU at L%d (base=%d, %.0f ms since last)\n",
            log_ts(), layer, base, (double)gpu_ms);
    conc_lends_++;
    // Cross-layer deferred pipeline state is live across this layer boundary:
    // - injp_cur/injp_for -> big d_injp[] (HC inject partials)
    // - yb_bf16_ -> big d_yb holding BF16 MLP output (gr_scatter_norm deferred write)
    // - hcw_site_ -> big d_Rb already written by fused moe reduce (QWENOX_HC_FUSE_WRITE)
    // Park all three, hand the borrower a clean FP32/empty pipeline, and restore
    // on return (both normal and exception paths). Without parking yb_bf16_, a
    // borrower's L0 FP32 d_yb is misread as BF16 and the owner's L+1 BF16 d_yb
    // is misread as FP32.
    const int saved_injp_cur = injp_cur;
    const std::string saved_injp_for = injp_for;
    const bool saved_yb_bf16 = yb_bf16_;
    const std::string saved_hcw_site = hcw_site_;
    injp_cur = -1;
    injp_for.clear();
    yb_bf16_ = false;
    hcw_site_.clear();
    ws_lend();
    // queue back as heavy (rest of this prompt) so the lend's borrowers see it
    heavy_rem_ = pf_end > 0 ? std::max(pf_end - base, P) : P;
    try {
      borrow_fn(*this);  // flag up; release; light borrowers run; reacquire; bind
    } catch (...) {
      ws_takeback();  // aborted mid-chunk: never leave members on the small set
      injp_cur = saved_injp_cur;
      injp_for = saved_injp_for;
      yb_bf16_ = saved_yb_bf16;
      hcw_site_ = saved_hcw_site;
      throw;
    }
    ws_takeback();
    injp_cur = saved_injp_cur;
    injp_for = saved_injp_for;
    yb_bf16_ = saved_yb_bf16;
    hcw_site_ = saved_hcw_site;
    set_vbase(base);    // the borrower's set_vbase rotated the ring
    ropecs_base_ = -1;  // rope table and bf16 cache below are the borrower's
    xf16_src = nullptr;
    CK(hipEventRecord(conc_ev_a_, g_str));  // restart the quantum clock
  }

  // Allocate slots 1..n-1 (slot 0 is the constructor's state) and capture
  // their decode graphs. Paged KV only: all slots map pages from one pool.
  void slots_init(int n) {
    if (n <= 1) return;
    if (!kv_paged) {
      fprintf(stderr, "qwenox: QWENOX_PARALLEL=%d needs paged KV (QWENOX_KV_PAGED); "
                      "running 1 slot\n", n);
      return;
    }
    const size_t rb = (size_t)g_cfg.rb();
    const size_t ngdn = g_cfg.layers - g_cfg.layers / 4, nqsa = g_cfg.layers / 4;
    const size_t sS = ngdn * (size_t)g_cfg.gdn_hv * 128 * 128 * 4;
    const size_t sC = ngdn * 3 * (size_t)g_cfg.gdn_nqkv() * 4;
    const size_t sRing = (size_t)9 * rb * 4, sIraw = nqsa * 4 * 128 * 4;
    slots_.resize((size_t)n);
    for (auto& s : slots_) s.jx_ngram.set_n(jx_ngram.n);  // 联合表窗口对齐主成员
    if (mtp_avail) {
      // S3c Stage 1: per-slot MTP 流（d_mR 加入 SLOT_FIELDS，bind 时换指针）。
      // 连续池 [n][rb] 而非分散分配：Stage 2 的跨槽合批 draft 按行直读本池。
      // 单槽路径（slots_init 不运行）仍用构造器的独立 d_mR。
      DALLOC(&d_mRpool, (size_t)n * rb * 4);
      d_mR = d_mRpool;  // 绑定槽 0 用第 0 行；构造器那份（rb*4）弃置
    }
    for (int i = 1; i < n; i++) {
      SeqState& t = slots_[(size_t)i];
      DALLOC(&t.d_R, rb * 4);
      DALLOC(&t.d_S, sS);
      if (gdn_state_bf16_on()) {
        DALLOC(&t.d_S_bf16, sS / 2);
        CK(hipMemset(t.d_S_bf16, 0, sS / 2));
      }
      t.s_bf16_valid = false;
      DALLOC(&t.d_convst, sC);
      DALLOC(&t.d_ring, sRing);
      DALLOC(&t.d_pos, 4);
      DALLOC(&t.d_ringpos, 4);
      DALLOC(&t.d_rdelta, 4);
      CK(hipMemset(t.d_R, 0, rb * 4));
      CK(hipMemset(t.d_S, 0, sS));
      CK(hipMemset(t.d_convst, 0, sC));
      CK(hipMemset(t.d_ring, 0, sRing));
      CK(hipMemset(t.d_pos, 0, 4));
      CK(hipMemset(t.d_ringpos, 0, 4));
      CK(hipMemset(t.d_rdelta, 0, 4));
      if (d_iraw) {
        DALLOC(&t.d_iraw, sIraw);
        CK(hipMemset(t.d_iraw, 0, sIraw));
      }
      // Verify rollback checkpoints: write-before-read scratch, no memset
      // (same as slot 0's d_ckpt / d_mring_ckpt in the constructor).
      DALLOC(&t.d_ckpt, sS + sC + sRing + (ckpt_iraw ? sIraw : 0));
      t.kv_seq.init(kv_lpages, kv_pool.guard());
      DALLOC(&t.d_ptab, (size_t)kv_lpages * 4);
      CK(hipMemcpy(t.d_ptab, t.kv_seq.tab.data(), (size_t)kv_lpages * 4,
                   hipMemcpyHostToDevice));
      if (mtp_avail) {
        DALLOC(&t.d_mpos, 4);
        CK(hipMemset(t.d_mpos, 0, 4));
        t.d_mR = d_mRpool + (size_t)i * rb;  // S3c: 第 i 行
        // the MTP KV / keys live in the shared pool (layer nqsa, B0)
        if (d_miraw) {
          DALLOC(&t.d_miraw, 4 * 128 * 4);
          CK(hipMemset(t.d_miraw, 0, 4 * 128 * 4));
        }
        if (d_mring_ckpt) DALLOC(&t.d_mring_ckpt, 512 * 4);
        if (d_mtap_pend) DALLOC(&t.d_mtap_pend, (size_t)8 * rb * 4);
      }
      t.prog_req = -1;
      t.cut_abs = -1;  // SeqState{} value-init loses the member's -1 default
      if (graphs_ok) {  // per-slot decode graphs (they bake the slot pointers)
        bind(i);
        build_graphs();
        bind(0);
      }
    }
    nslots = n;
    // 10-13: per-slot backup of the rendezvous verify's shared row window
    // (vr_rows_save/load; the verify pool only runs with MTP and without
    // QWENOX_NO_VR).
    const bool no_vr = getenv("QWENOX_NO_VR") && !env_zero("QWENOX_NO_VR");
    if (vr_restore_env() && !no_vr && mtp_avail && d_grow && d_csnap && d_iproj_snap) {
      const size_t b = vr_save_bytes(kVrSaveRows);
      vr_save_.assign((size_t)n, nullptr);
      for (int i = 0; i < n; i++) DALLOC(&vr_save_[(size_t)i], b);
      fprintf(stderr, "qwenox: verify rendezvous row backup on (%d slots x %.1f MB, "
                      "QWENOX_VR_RESTORE=0 off)\n", n, b / 1048576.0);
    }
    if (!env_zero("QWENOX_CONC_PREFILL")) {  // D1b: arm the borrow workspace
      if (const char* v = getenv("QWENOX_CONC_PREFILL_QUANTUM_MS"))
        conc_quantum_ms_ = (float)atof(v);
      if (const char* v = getenv("QWENOX_CONC_RMAX")) conc_rmax_ = atoi(v);
      // 小工作区行数下限 kVSnapRows：会合 verify 批（<=48 行）作为 borrower
      // 借用本工作区且不经 conc_rmax_ 闸门，env 调小也不能窄过它。
      ws_alloc_small(conc_rmax_ < (int)kVSnapRows ? (int)kVSnapRows : conc_rmax_);
      if (ws_ok_)
        fprintf(stderr, "qwenox: prefill borrow armed (R<=%d rows, quantum %.0f ms)\n",
                conc_rmax_, (double)conc_quantum_ms_);
    }
    fprintf(stderr, "qwenox: %d sequence slots (shared KV pool %d pages = %d tokens)\n",
            n, kv_pool_pages, kv_pool_pages * KV_PAGE);
  }
  // Pages the slot's live sequence maps (bound slot: the members).
  int slot_pages(int s) const {
    return s == bound_ ? kv_seq.mapped : slots_[(size_t)s].kv_seq.mapped;
  }
  // Drop slot s's sequence (returns its pages to the pool) while `back`
  // stays the slot the caller runs on.
  void slot_reset(int s, int back) {
    bind(s);
    reset_state();
    mtp_tap_capture = spec_snap = ngram_verify_active = false;
    prog_total = 0;
    bind(back);
  }

  // Zero all cross-request state so the next request behaves like a fresh
  // process (the constructor memsets d_S/d_convst; hipMalloc's fresh zero
  // pages cover d_ring — reproduce both here).
  void reset_state() {
    ple_drop_all();  // prefetches belong to the sequence being reset
    pos = 0;
    ple_ringpos = 0;
    chist.clear();
    xf16_src = nullptr;  // invalidate the prefill bf16 conversion cache
    clear_mrope();       // drop any M-RoPE request state (d_rdelta <- 0)
    int ngdn = g_cfg.layers - g_cfg.layers / 4;
    CK(hipMemsetAsync(d_pos, 0, 4, 0));
    CK(hipMemsetAsync(d_ringpos, 0, 4, 0));
    CK(hipMemsetAsync(d_S, 0, (size_t)ngdn * g_cfg.gdn_hv * 128 * 128 * 4, 0));
    if (d_S_bf16) CK(hipMemsetAsync(d_S_bf16, 0, (size_t)ngdn * g_cfg.gdn_hv * 128 * 128 * 2, 0));
    s_bf16_valid = false;
    CK(hipMemsetAsync(d_convst, 0, (size_t)ngdn * 3 * g_cfg.gdn_nqkv() * 4, 0));
    CK(hipMemsetAsync(d_ring, 0, (size_t)9 * g_cfg.rb() * 4, 0));
    CK(hipDeviceSynchronize());
    kv_trim(0);  // A2: the next sequence maps its pages from scratch
    // DFlash2: no target taps / draft context survive a reset.
    df2.tap_hi = 0;
    df2.cap_mode = 0;
  }


  int forward(int token) { return forward_step(token, true); }

  int forward_step(int token, bool want_argmax) {
    const bool time_lch = getenv("QWENOX_TIME") != nullptr;
    auto lch_t0 = std::chrono::steady_clock::now();
    kv_prepare(pos, pos + 1);  // A2/A3: back (and unshare) row pos, both paths
    double kv_ms = 0;
    if (time_lch)
      kv_ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - lch_t0).count();
    if (graphs_ok && gall_exec && !cvec_.probe_on()) {
      *p_zc_tok = token;
      double g1_ms = 0;
      if (ple_on) {
        auto g0 = std::chrono::steady_clock::now();
        ple_dec_kick(token);
        g1_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - g0)
                    .count();
      }
      auto lch_t1 = std::chrono::steady_clock::now();
      const bool hispin = gall_hi_st_ != nullptr;
      gdn_s_to_bf16(hispin ? gall_hi_st_ : 0);
      CK(hipGraphLaunch(gall_exec, hispin ? gall_hi_st_ : 0));
      if (ple_on) ple_dec_wait();
      const double lch_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - lch_t1).count();
      pos++;
      int id = -1;
      double sync_ms = 0;
      // hispin：旗标自旋即图完成的全程等待（替代 hipStreamSynchronize 的
      // WDDM 同步开销），与 want_argmax 无关——后面的 g_str/legacy 工作依赖
      // 图输出时不再有任何顺序假设。
      if (hispin || want_argmax) {
        auto sync0 = std::chrono::steady_clock::now();
        if (hispin)
          gall_wait_zc();
        else
          CK(hipStreamSynchronize(0));
        sync_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - sync0)
                      .count();
        if (want_argmax) id = *(volatile const int*)p_zc_amx;
      }
      if (time_lch) {
        t_enq += g1_ms;
        t_sync += sync_ms;
        t_lch += lch_ms;
        t_kv += kv_ms;
        if (t_n % 16 == 15)
          fprintf(stderr,
                  "TIME: ple_host=%.2f kv=%.2f launch=%.2f g_sync=%.2f ms/tok\n",
                  t_enq / (t_n + 1), t_kv / (t_n + 1), t_lch / (t_n + 1),
                  t_sync / (t_n + 1));
      }
      t_n++;
      return id;
    }
    if (graphs_ok) {
      *p_token = token;
      auto g0 = std::chrono::steady_clock::now();
      CK(hipGraphLaunch(g1_exec, 0));
      dump_decode_step(pos);  // debug only (QWENOX_MROPE_DUMP); syncs the stream
      double g1_ms;
      if (ple_on) {
        ple_host(token, ple_e);  // host hash+read overlaps G1 on GPU
        g1_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - g0)
                    .count();
      } else {
        g1_ms = 0;
      }
      CK(hipGraphLaunch(g2_exec, 0));
      pos++;
      int id = -1;
      double sync_ms = 0;
      if (want_argmax || cvec_.probe_on()) {
        auto sync0 = std::chrono::steady_clock::now();
        CK(hipMemcpy(&id, d_argmax, 4, hipMemcpyDeviceToHost));
        if (cvec_.probe_on()) cvec_.probe_report();
        sync_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - sync0)
                      .count();
      }
      if (getenv("QWENOX_TIME")) {
        t_enq += g1_ms;
        t_sync += sync_ms;
        if (t_n % 16 == 15)
          fprintf(stderr, "TIME: ple_host=%.2f ms/tok g2_sync=%.2f ms/tok\n",
                  t_enq / (t_n + 1), t_sync / (t_n + 1));
      }
      t_n++;
      return id;
    }
    // direct path (debug/perf): upload scalars, enqueue everything
    CK(hipMemcpyAsync(d_token, &token, 4, hipMemcpyHostToDevice, g_str));
    CK(hipMemcpyAsync(d_pos, &pos, 4, hipMemcpyHostToDevice, g_str));
    CK(hipMemcpyAsync(d_ringpos, &ple_ringpos, 4, hipMemcpyHostToDevice, g_str));
    auto T0 = tick();
    enq_embed();
    tock(0, T0);
    // layer 0 enqueued first so PLE host reads overlap with GPU work
    enq_layer(0);
    dump_decode_step(pos);  // debug only (QWENOX_MROPE_DUMP); syncs the stream
    if (ple_on) {
      auto t1 = tick();
      ple_host(token, ple_e);
      tock(1, t1);
      ple_gpu();
      ple_ringpos = (ple_ringpos + 1) % 9;
    }
    for (int l = 1; l < g_cfg.layers; l++) enq_layer(l);
    auto t4 = tick();
    auto enq0 = std::chrono::steady_clock::now();
    enq_final();
    pos++;
    int id = -1;
    double enq_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - enq0)
            .count();
    double sync_ms = 0;
    if (want_argmax || cvec_.probe_on() || perf) {
      auto sync0 = std::chrono::steady_clock::now();
      CK(hipMemcpy(&id, d_argmax, 4, hipMemcpyDeviceToHost));
      if (cvec_.probe_on()) cvec_.probe_report();
      sync_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - sync0)
                    .count();
    }
    if (getenv("QWENOX_TIME")) {
      t_enq += enq_ms;
      t_sync += sync_ms;
      if (t_n % 16 == 15)
        fprintf(stderr, "TIME: enq=%.2f ms/tok sync=%.2f ms/tok\n", t_enq / t_n,
                t_sync / t_n);
    }
    tock(4, t4);
    t_n++;
    return id;
  }

  // Launch the sampling-tail unified graph (the corrections + radix top-k
  // chain runs in-graph) and return immediately; host protocol work should
  // run between samp_launch and samp_wait_draw to overlap the GPU window.
  // Caller already wrote the coherent round-shared penalty list
  // (sms_round_shared); the header is assembled here. The inline PLE gather
  // replaces the mutex/CV worker kick: the graph reaches its ple_wait_ready
  // ~0.5 ms after the launch, the gather takes ~0.02 ms.
  static bool gdn_state_bf16_on() {
    static const bool v = win_default_on("QWENOX_GDN_STATE_BF16");
    return v;
  }
  void gdn_s_to_bf16(hipStream_t st) {
    if (!d_S_bf16 || s_bf16_valid) return;
    const size_t n = (size_t)(g_cfg.layers - g_cfg.layers / 4) * g_cfg.gdn_hv * 128 * 128;
    launch_k_f32_to_bf16_vec(256, 1, 1, 256, 0, d_S, d_S_bf16, n, st);
    s_bf16_valid = true;
  }
  void gdn_s_to_f32(hipStream_t st = nullptr) {
    if (!d_S_bf16 || !s_bf16_valid) return;
    const size_t n = (size_t)(g_cfg.layers - g_cfg.layers / 4) * g_cfg.gdn_hv * 128 * 128;
    launch_k_bf16_to_f32_vec(256, 1, 1, 256, 0, d_S_bf16, d_S, n, st ? st : g_str);
    s_bf16_valid = false;
  }

  void samp_launch(int fed, int k) {
    kv_prepare(pos, pos + 1);
    *p_zc_tok = fed;
    p_zc_sm_hdr[0] = sm_nb;
    p_zc_sm_hdr[1] = sm_nh;
    p_zc_sm_hdr[2] = k;
    int rb;
    memcpy(&rb, &sm_repeat, 4);
    p_zc_sm_hdr[3] = rb;
    const hipStream_t sst = gall_hi_st_ ? gall_hi_st_ : 0;
#ifndef _WIN32
    // On Linux ROCm, hipGraphLaunch rings the hardware AQL doorbell as early
    // nodes enqueue, so Embed + L0 reach ple_wait_ready while hipGraphLaunch is
    // still submitting the 700+ remaining nodes. Kick ple_dec_thr_ beforehand
    // (same as forward_step) so p_zc_ple is ready before L0 completes.
    if (ple_on) ple_dec_kick(fed);
    gdn_s_to_bf16(sst);
    CK(hipGraphLaunch(gall_samp_exec, sst));
    if (ple_on) ple_dec_wait();
#else
    if (ple_on && p_zc_ple_seq) __atomic_store_n(p_zc_ple_seq, 0u, __ATOMIC_RELEASE);
    gdn_s_to_bf16(sst);
    CK(hipGraphLaunch(gall_samp_exec, sst));
    if (ple_on && p_zc_ple_seq) {
      chist.push_back(fed);
      ple_rows_fp8((int)chist.size() - 1, p_zc_ple);
      __atomic_store_n(p_zc_ple_seq, 1u, __ATOMIC_RELEASE);
    }
#endif
    pos++;
  }

  // Wait for the sampling graph, truncate the coherent candidate row to the
  // exact top-k ordered by (value desc, id asc) — the same truncation as
  // sms_topk_rows — and draw from it. False -> caller takes the dense path
  // (candidate overflow; d_logits is pristine because corrections ran on the
  // in-graph scratch copy).
  template <typename Sampler>
  bool samp_wait_draw(Sampler& s, int* out, float* lp) {
    if (gall_hi_st_)
      gall_wait_zc();
    else
      CK(hipStreamSynchronize(0));
    const int cn = *(volatile const int*)p_sm_cand_n_zc;
    const int k = p_zc_sm_hdr[2];
    if (cn < k || cn > SMS_TCAP) return false;
    const int* ids = p_sm_cand_ids_zc;
    const float* vals = p_sm_cand_vals_zc;
    sms_ord_.resize((size_t)cn);
    for (int j = 0; j < cn; j++) sms_ord_[j] = j;
    std::sort(sms_ord_.begin(), sms_ord_.end(), [&](int a, int b) {
      if (vals[a] != vals[b]) return vals[a] > vals[b];
      return ids[a] < ids[b];
    });
    for (int j = 0; j < k; j++) {
      sms_out_ids[(size_t)j] = ids[sms_ord_[j]];
      sms_out_vals[(size_t)j] = vals[sms_ord_[j]];
    }
    typename Sampler::SDist sd;
    sms_prep(s, 0, true, sd, k);
    *out = s.draw_sparse(sd, lp, true);
    return true;
  }

  // QWENOX_SAMP_GPU pipeline setup for one request: sampler params into the
  // coherent header, splitmix64 state, zeroed GPU hist counts, bias list into
  // the coherent list. False when the config needs the host path (dup bias
  // ids, oversized bias list, k == 0).
  template <typename Sampler>
  bool pipe_setup(const Sampler& s, int cur) {
    if (!gall_pipe_exec) {
      fprintf(stderr, "pipe_setup: no gall_pipe_exec\n");
      return false;
    }
    if (!sms_bias_ok(s)) {
      fprintf(stderr, "pipe_setup: dup bias ids\n");
      return false;
    }
    sm_nb = (int)s.bias.size();
    if (sm_nb > SMS_BIAS_CAP) {
      fprintf(stderr, "pipe_setup: bias overflow\n");
      return false;
    }
    {
      int w = 0;
      for (auto& b : s.bias) {
        p_sm_ci[w] = b.first;
        p_sm_cv[w] = b.second;
        w++;
      }
    }
    const int k = sms_serial_k(s);
    if (k <= 0) {
      fprintf(stderr, "pipe_setup: k==0\n");
      return false;
    }
    sm_repeat = 1.0f;  // llama penalties are gated out on this path
    p_zc_sm_hdr[0] = sm_nb;
    p_zc_sm_hdr[1] = (s.presence != 0.0f || s.frequency != 0.0f) ? 1 : 0;
    p_zc_sm_hdr[2] = k;
    int rb;
    memcpy(&rb, &sm_repeat, 4);
    p_zc_sm_hdr[3] = rb;
    memcpy(&rb, &s.temp, 4);
    p_zc_sm_hdr[4] = rb;
    memcpy(&rb, &s.top_p, 4);
    p_zc_sm_hdr[5] = rb;
    memcpy(&rb, &s.min_p, 4);
    p_zc_sm_hdr[6] = rb;
    p_zc_sm_hdr[7] = p_zc_sm_hdr[1];
    memcpy(&rb, &s.presence, 4);
    p_zc_sm_hdr[8] = rb;
    memcpy(&rb, &s.frequency, 4);
    p_zc_sm_hdr[9] = rb;
    *p_pipe_rng_ = s.rng;
    *p_pipe_ring_w_ = 0u;
    *p_zc_ple_cnt = 0u;
    ple_next_ = 1;
    *p_zc_tok = cur;  // the first graph embeds the token sampled at prefill
    *p_pipe_req_base_ = pos;
    *p_pipe_out_flag_ = 0;
    CK(hipMemset(d_samp_hist, 0, (size_t)g_cfg.vocab * sizeof(uint16_t)));
    return true;
  }

  // One pipelined launch: prepare the KV row, gather this step's PLE rows
  // into the parity buffer, submit without waiting. The graph's tail samples
  // on device and emits the token into the coherent ring.
  // One pipelined launch: prepare the KV row and submit without waiting. The
  // graph's tail samples on device and emits the token into the ring. PLE
  // rows are gathered lazily (pipe_ple_flush): the gather hash needs the
  // previous produced token, which may not be drained yet.
  void pipe_launch() {
    kv_prepare(pos, pos + 1);
    static double t_pipe_lch = 0;
    static int t_pipe_n = 0;
    const auto t0 = std::chrono::steady_clock::now();
    // graphExec 与其自身并发执行是未定义行为：depth-2 流水线按序号奇偶在
    // 两份相同实例间交替，保证相邻在飞图永不同实例。
    gdn_s_to_bf16(gall_hi_st_);
    hipGraphExec_t ge =
        ((pos - *p_pipe_req_base_) & 1) ? gall_pipe_exec2 : gall_pipe_exec;
    CK(hipGraphLaunch(ge, gall_hi_st_));
    // WDDM：launch 只写用户态队列，需 hipStreamQuery 敲门铃才真正提交给 GPU；
    // 末图没有下一张图把它挤出来，必须自己敲。
    (void)hipStreamQuery(gall_hi_st_);
    if (getenv("QWENOX_TIME")) {
      t_pipe_lch += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
      if (++t_pipe_n % 16 == 0)
        fprintf(stderr, "TIME: pipe_launch=%.2f ms avg over %d\n", t_pipe_lch / t_pipe_n,
                t_pipe_n);
    }
    pos++;
  }

  // Flush pending PLE gathers for pipeline graphs: graph g's rows are hashed
  // from produced_(g-1) (chist[req_base + g - 2]); gather as soon as that
  // token is drained and the graph is launched. The graph's ple kernel waits
  // for the monotonic counter, so a late gather is safe (it spins < 0.5 ms).
  int ple_next_ = 1;  // next pipeline graph ordinal awaiting its PLE gather
  void pipe_ple_flush(int launched, int drained) {
    if (!ple_on || !p_zc_ple_cnt) return;
    const int req_base = *p_pipe_req_base_;
    while (ple_next_ <= launched && ple_next_ <= drained + 1) {
      const int ord = ple_next_ - 1;
      ple_rows_fp8(req_base + ord, p_zc_ple2 + (size_t)(ord & 1) * (16 * 320));
      __atomic_store_n(p_zc_ple_cnt, (uint32_t)(ord + 1), __ATOMIC_RELEASE);
      ple_next_++;
    }
  }

  void perf_report() {
    if (!perf || !t_n) return;
    fprintf(stderr,
            "PERF ms/token: embed=%.2f ple=%.2f attn=%.2f moe=%.2f head=%.2f total=%.2f "
            "(%d tokens)\n",
            t_acc[0] / t_n, t_acc[1] / t_n, t_acc[2] / t_n, t_acc[3] / t_n, t_acc[4] / t_n,
            (t_acc[0] + t_acc[1] + t_acc[2] + t_acc[3] + t_acc[4]) / t_n, t_n);
  }

  void get_logits(std::vector<float>& out) {
    out.resize(g_cfg.vocab);
    CK(hipMemcpy(out.data(), d_logits, (size_t)g_cfg.vocab * 4,
                 hipMemcpyDeviceToHost));
  }
};

// --- QSA q/gate split + per-head zc norm: qg (24, 512) -> qs (24,256), gs (24,256)
// Batched: grid.y = token row (qg row stride 24*2*dh, qs/gs row stride 24*dh).
// Rope=true additionally applies the rotary (64 dims, pairs i/i+32) in-kernel,
// bit-exact vs the k_qsa_qsplit + k_rope_b sequence: the normed value is staged
// in LDS (store/reload of a float is exact) and the cos/sin come from the
// k_rope_cs table (bit-identical to k_rope_b's inline fp64 math, but computed
// once per (token, i) instead of once per (head, token, i) — gfx1151 fp64 is
// too weak to pay 24x redundant transcendentals inside this kernel).
// Requires dh == 256, rotary == 64 (all QSA callers).
#ifndef QWENOX_SPLIT_TU
// k_qsa_qsplit / k_qsa_kprep and their launch wrappers live in parts/wrappers_moe_misc.inc.

// --- acc[r] += sigmoid(sg[i/n]) * y[i]; flat over total = P*n
__global__ void k_axpy_sg(float* __restrict__ acc, const float* __restrict__ y,
                          const float* __restrict__ sg, int n, int total) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    float s = 1.f / (1.f + expf(-sg[i / n]));
    acc[i] += s * y[i];
  }
}
// --- out[r] = acc[r] + sigmoid(sg[i/n]) * y[i]; same FMA as k_axpy_sg, so the
// values are identical to `k_axpy_sg(acc,...)` followed by a copy acc -> out.
__global__ void k_axpy_sg_out(const float* __restrict__ acc, const float* __restrict__ y,
                              const float* __restrict__ sg, float* __restrict__ out,
                              int n, int total) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    float s = 1.f / (1.f + expf(-sg[i / n]));
    float v = acc[i];
    v += s * y[i];
    out[i] = v;
  }
}
#endif  // QWENOX_SPLIT_TU
