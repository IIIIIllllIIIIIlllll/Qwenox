// ============================ host side =====================================

// Per-chunk scratch in bytes, shared by the allocator and the Windows arena estimate.
struct QsaUnionWorkspace {
  size_t blocks, masks, counts;
};
static QsaUnionWorkspace qsa_union_workspace(size_t rows) {
  const size_t groups = rows / 4 + 1;
  const size_t entries = groups * qsa_union_cap();
  const size_t bytes8 = g_index_budget == 512 && g_cfg.qsa_hq / g_cfg.qsa_hkv == 8
                            ? (rows / 8 + 1) * QSA_UCAP8 * 4 : 0;
  return {std::max(entries * 4, bytes8), std::max(entries * 2, bytes8), groups * 4};
}

static inline bool is_ht_dtype(uint32_t dt) { return dt == 16 || dt == 26 || dt == 27; }

// --- Windows 单 arena 分配器 ------------------------------------------------
// Windows/ROCm 路由规则（tools/winprobe 实测）：进程累计中小额分配 >32 GiB 后
// 新分配会被路由到共享内存（主机 RAM，越界即灾难）；而单次大额 hipMalloc
// （实测 40-95 GiB）整体落 VRAM。且 postarena 探针证明：大额 arena 之后的
// 小额 hipMalloc 仍然安全。所以 Windows 下全部持久设备内存来自一次大额
// hipMalloc（g_devarena），bump 分配；溢出时回退 hipMalloc（小额、安全）。
// Linux 行为不变：DALLOC 就是 hipMalloc。
#ifdef _WIN32
static void* g_devarena = nullptr;
static size_t g_devarena_sz = 0, g_devarena_off = 0;
static std::mutex g_devarena_mu;  // ViT workspace reserves at request time
static hipError_t dalloc_arena(void** p, size_t bytes, const char* /*name*/) {
  std::lock_guard<std::mutex> arena_lk(g_devarena_mu);
  size_t off = (g_devarena_off + 255) & ~(size_t)255;
  if (!g_devarena || off + bytes > g_devarena_sz) {
    if (g_devarena) {
      static bool warned = false;
      if (!warned) {
        warned = true;
        fprintf(stderr,
                "arena: capacity %.2f GiB exhausted at +%zu B; further allocations "
                "fall back to hipMalloc\n",
                g_devarena_sz / 1073741824.0, bytes);
      }
    }
    return hipMalloc(p, bytes);
  }
  *p = (char*)g_devarena + off;
  g_devarena_off = off + bytes;
  return hipSuccess;
}
#define DALLOC(p, s) CK(dalloc_arena((void**)(p), (size_t)(s), #p))
// 设备 arena 的剩余空间（视觉准入把 ViT 工作区记在它头上；无 arena 时恒 0，
// 视觉预算退回纯 hipMalloc 口径）。读取不加锁：请求期只有 ViT 一次性预留
// 会动 bump（turn 串行），此处至多读到一次预留前后的相邻值。
static size_t devarena_free_bytes() {
  return g_devarena ? g_devarena_sz - g_devarena_off : 0;
}
#else
#define DALLOC(p, s) CK(hipMalloc(p, s))
static size_t devarena_free_bytes() { return 0; }
#endif

// 与 devarena_estimate 共享的 maxbatch 决策。32K 是 Linux 上实测能与 68 GiB
// 模型及长上下文 KV 共存的最大批（QWENOX_PREFILL_CHUNK 可压低）；Windows 受
// 96 GiB VRAM 硬门槛限制，默认 8192（2026-11-26 三档受控对比，见
// dev-docs/RESULT-WIN-PREFILL-FIX-20261125.md 补记4）：8K 恰为单块无尾块，
// 比 6144 快 +5.3%（8K）/+0.7%（32K），工作区仅多 ~1.7 GiB（256K ctx 带
// 视觉塔仍留 ~11 GiB 余量）；16384 再快 ~3% 但多占 ~6.9 GiB，256K 下
// devarena 达 92.1 GiB 余量过薄，只建议 bench 用。
// 并发 serve 的 prefill 分段覆盖（D1a）：main 的 serve 分支在 eff_parallel()>1 且
// QWENOX_CONC_PREFILL_CHUNK>0 时设置为 min(它, 单路分段)，之后取代单路值。prefill 只在层间把 GPU
// 让给别的会话（D1b），分段越小每层越短、别的会话卡得越短。0 = 不覆盖。
static int g_maxbatch_override = 0;

static int eff_maxbatch(int maxctx) {
  if (g_maxbatch_override > 0) return std::min(maxctx, g_maxbatch_override);
  if (const char* e = getenv("QWENOX_PREFILL_CHUNK")) {
    int v = atoi(e);
    if (v > 0) return std::min(maxctx, v);
    return maxctx;
  }
#ifdef _WIN32
  return std::min(maxctx, 8192);
#else
  return std::min(maxctx, 32768);
#endif
}

// 尾包合并 slack：prompt 切成 maxbatch chunk 后若最后只剩 ≤ slack 个
// token，则并入前一个 chunk（该 chunk 最大 maxbatch+slack）。workspace
// 按 maxbatch+slack 分配。0 禁用。Windows arena 有 95 GiB 硬顶，默认关。
static int eff_tail_slack() {
  if (const char* e = getenv("QWENOX_PREFILL_TAIL_SLACK"))
    return std::max(0, atoi(e));
#ifdef _WIN32
  return 0;
#else
  return 1024;
#endif
}

// 并发序列槽数（QWENOX_PARALLEL，serve 模式；1..8）。槽共享同一个 KV 页池，
// 每多一个槽只多 GDN/卷积/环形状态、verify 回滚检查点、页表和 MTP KV
// （见 GpuModel::slots_init）。
static int eff_parallel() {
  const char* e = getenv("QWENOX_PARALLEL");
  return e ? std::max(1, std::min(8, atoi(e))) : 1;
}
// Multi-sequence verify rendezvous possible in this process (serve with
// several slots, or the vseg selftest/bench). Sizes the rollback snapshot
// rows and the multi-row gemv cap: a single sequence never batches more
// than gamma+1 <= 9 verify rows, so it keeps the pre-D2 footprint.
static bool vseg_multi() {
  static const bool v = eff_parallel() > 1;
  return v;
}
static int vsnap_rows_cfg() { return vseg_multi() ? 48 : 9; }

// hgn q4cp 路由专家 prefill 走 LUT 解码 WMMA kernel（27_kernels_moe_lut.inc）。
// 默认开；QWENOX_MOE_Q4W=0 回退 tiled k_moe_w4 路径（走 dequant/gather 缓冲）。
static bool moe_q4w_env() {
  const char* s = getenv("QWENOX_MOE_Q4W");
  return !(s && *s == '0');
}

// B1 w4b f16 pairs（k_moe_lut<kQ4CP,...,kF16Pairs> 写 + k_moe_reduce_pw*<K,
// __half> 读）。默认开（KLD 过线后翻转），QWENOX_W4B_PAIRS_F16=0 回退 f32。
// 与 40_model.inc moe_q4w_run 的 pairs_f16 必须保持同一语义。
static bool w4b_pairs_f16_env() {
  const char* s = getenv("QWENOX_W4B_PAIRS_F16");
  return !s || !(s[0] == '0' && s[1] == 0);
}
// d_guvb 可按 f16 pairs 尺寸分配的条件（40_model.inc 构造函数同款）：v2+w4b
// 两条 LUT 路径的 pairs 全 f16 后，剩余 d_guvb 读者要么被这些 env 排除
// （GGUF 专家 / moe_lt / tiled w4 / v2 xcodes 回退），要么每 token-slot 字节数
// 与 f16 pairs 相同（naive gemv 部分积 / 共享专家 scratch / decode 小 P），
// 没有全尺寸 f32 读者。
static bool guvb_f16_env() {
  const char* v2 = getenv("QWENOX_V2_PAIRS_F16");
  const char* nm = getenv("QWENOX_MOE_NAIVE_MAX");
  return w4b_pairs_f16_env() && !(v2 && v2[0] == '0' && v2[1] == 0) &&
         moe_q4w_env() && !getenv("QWENOX_MOE_NAIVE") &&
         getenv("QWENOX_MOE_ATOMIC") == nullptr &&
         !getenv("QWENOX_MOE_HOST_ROUTE") && !getenv("QWENOX_MOE_ORDERED") &&
         !getenv("QWENOX_MOE_UNTILED") && getenv("QWENOX_GGUF") == nullptr &&
         (!nm || atoi(nm) <= 16) && g_cfg.topk == 10 && g_cfg.moe_mid % 64 == 0;
}

// QWENOX_MOE_A4（可选，默认关）：hgn v2 路由专家 prefill 走 W4A4 iu4 WMMA，
// 位掩码 1 = gate/up，2 = down，3 = 两者。见 40_model.inc moe_b_v2。
static int moe_a4_env() {
  const char* e = getenv("QWENOX_MOE_A4");
  return e && *e ? atoi(e) & 3 : 0;
}

// QWENOX_GG_A4（已废弃，禁止使用，默认关）：GGUF 原生 W4A4，位掩码同 MOE_A4。
// 废弃结论与证据见 29_kernels_moe_gg_iu4.inc 头部。与 QWENOX_MOE_A4 分开，
// 避免 service.conf 里的 hgn 开关悄悄改变 GGUF 行为。
static int gg_a4_env() {
  const char* e = getenv("QWENOX_GG_A4");
  return e && *e ? atoi(e) & 3 : 0;
}

// The PLE n-gram table never enters the device arena (read from page cache /
// disk at runtime): dtype 10 (hgn fp8), 11 (GGUF IQ4_NL), 12 (GGUF Q5_0) — or
// dtype 0 when the table ships as raw bf16 under the same name (320 B rows).
// dtype 4 = the tiny u64 hash config tensors, also host-side only.
static inline bool is_ple_offarena(const Tensor& t) {
  return t.dtype == 10 || t.dtype == 11 || t.dtype == 12 || t.dtype == 13 || t.dtype == 4 ||
         t.name == "layers.1.ple.ngram_embedding.weight" ||
         t.name.rfind("mtp.spec_cost.", 0) == 0;
}

// 镜像 GpuModel 构造函数的分配公式（含相同 env 分支），用于 arena 精确 sizing。
// 每项 256B 对齐后求和；估少了一律有 dalloc_arena 的 hipMalloc 回退兜底。
// GGUF routed experts that load_arena will copy into the arena (Windows),
// and the hgn expert bytes they replace (defined after gguf_experts_open).
[[maybe_unused]] static size_t gguf_experts_arena_bytes(const Checkpoint& ck, size_t* hgn_replaced);
static size_t devarena_estimate(const Checkpoint& ck, int maxctx) {
  size_t total = 0;
  auto add = [&](size_t b) { total += (b + 255) & ~(size_t)255; };
  // 权重：Windows 下专家也进 arena（无 hipHostRegister 直读；PLE 表/配置留盘）
  for (auto& kv : ck.tensors()) {
    const Tensor& t = kv.second;
    if (is_ple_offarena(t)) continue;
    add(t.data_size);
  }
#ifdef _WIN32
  {  // GGUF 专家（QWENOX_GGUF）同样拷进 arena；被它替换的 hgn 专家不进
    size_t hgn_rep = 0;
    total += gguf_experts_arena_bytes(ck, &hgn_rep);
    total -= std::min(total, hgn_rep);
  }
#endif
  const bool qsa_dense = getenv("QWENOX_QSA_DENSE") != nullptr;
  const bool kv_q8 = kv_type_env() == KvType::Q8;
  const bool kv_nvfp4 = kv_type_env() == KvType::NVFP4;
  const bool kv_fp16 = kv_type_env() == KvType::F16;
  const bool kv_fp32 = kv_type_env() == KvType::F32;
  const KvType mtp_kvt = mtp_kv_type_env();
  const bool mtp_kv_bf16 = mtp_kvt == KvType::BF16;
  const bool index_f32 = getenv("QWENOX_INDEX_BF16") == nullptr;
  const bool btv = !kv_q8 && !kv_nvfp4 && !kv_fp32;
  const bool fused = getenv("QWENOX_PREFILL_UNFUSED") == nullptr;
  const char* cut_off = getenv("QWENOX_CUT_INPASS");
  const bool cut_inpass = !(cut_off && cut_off[0] == '0' && cut_off[1] == 0) &&
                          !getenv("QWENOX_GDN_LOOP") &&
                          !getenv("QWENOX_GDN_NOSPLIT") && fused &&
                          !getenv("QWENOX_PLE_LOOP");
  const bool moe_det = getenv("QWENOX_MOE_ATOMIC") == nullptr;  // 与 40_model.inc 同步
  const bool moe_lt_ok = !moe_q4w_env() && g_cfg.topk == 10 && moe_det &&
                         !getenv("QWENOX_MOE_HOST_ROUTE") &&
                         !getenv("QWENOX_MOE_ORDERED");
  const bool lt_cmp = getenv("QWENOX_MOE_LT_CMP") != nullptr;
  const bool lt_ovl = getenv("QWENOX_MOE_LT_OVL") != nullptr;
  const bool gdn_split = false;
  const bool gdn_str = true;
  const bool gdn_pipe = getenv("QWENOX_GDN_PIPE") != nullptr;
  const int gdn_window_chunks = [] {
    const char* e = getenv("QWENOX_GDN_WINDOW_CHUNKS");
    return e ? std::max(1, atoi(e)) : 4;
  }();
  const size_t mc = (size_t)maxctx,
               BP = (size_t)(eff_maxbatch(maxctx) + eff_tail_slack());
  const size_t ngdn = g_cfg.layers - g_cfg.layers / g_cfg.full_attn_interval;
  const size_t nqsa = g_cfg.layers / g_cfg.full_attn_interval;
  const size_t ib = (mc + 3) / 4, rb = (size_t)g_cfg.rb();
  const size_t nqkv = (size_t)g_cfg.gdn_nqkv(), gv = (size_t)g_cfg.gdn_v();
  const size_t qq = (size_t)g_cfg.qsa_q(), qqg = (size_t)g_cfg.qsa_qg();
  const size_t hv = (size_t)g_cfg.gdn_hv, gd = (size_t)g_cfg.d;
  const size_t grf = (size_t)g_cfg.gdn_row_f();
  // QWENOX_KV_PAGED：KV/ik（BF16 时含 d_vcbt）按整页（256 token）取整，另加页表与
  // ik gather 缓冲。BF16 KV 的可分页条件与构造函数一致（A1c）
  const char* kvpe = getenv("QWENOX_KV_PAGED");
  const bool kv_bf16_pg_ok =
      qsa_dense || !(btv && getenv("QWENOX_QSA_WMMA6"));
  // MTP draft head（构造函数同款开启条件）
  const char* nospec_e = getenv("QWENOX_NOSPEC");
  const bool nospec = nospec_e != nullptr && strcmp(nospec_e, "0") != 0;
  const bool moe_default = !nospec && moe_det && !getenv("QWENOX_MOE_ORDERED") &&
                           !getenv("QWENOX_MOE_HOST_ROUTE") &&
                           !getenv("QWENOX_MOE_UNTILED") &&
                           !getenv("QWENOX_MOE_FP32_IO");
  const bool mtp_on = ck.find("mtp.fc_hidden.weight") && moe_default;
  const bool need_bf16_pg = (!kv_q8 && !kv_nvfp4 && !kv_fp16 && !kv_fp32) ||
                            (mtp_on && mtp_kv_bf16);
  const bool kv_paged = (!need_bf16_pg || kv_bf16_pg_ok) && kvpe && atoi(kvpe) != 0;
  const size_t kvpg = (mc + KV_PAGE - 1) / KV_PAGE;
  // A2/A3：物理页池 = kv_pool_pages_for(mc) 页（默认 kvpg，QWENOX_KV_POOL_TOKENS 可加大）
  // + 1 个 guard 页；页表仍是每序列 kvpg 项
  const size_t kvpool = (size_t)kv_pool_pages_for((int)mc);
  const size_t kv_rows = kv_paged ? (kvpool + 1) * KV_PAGE : mc;
  const size_t ik_rows = kv_paged ? (kvpool + 1) * KV_PAGE_BLOCKS : ib;
  // B0：MTP 层共用页池与 ik 数组（第 nqsa 层），KV 独立按 QWENOX_MTP_KV_TYPE 分配（无 d_vcbt）
  const size_t nkv = nqsa + (mtp_on ? 1 : 0);
  if (kv_paged) add(kvpg * 4);  // d_ptab
  add((size_t)64 << 20);  // decode 单行小缓冲合计（d_R..d_logits 等）
  add(ngdn * hv * 128 * 128 * 4);           // d_S
  add(ngdn * 3 * nqkv * 4);                 // d_convst
  add(ngdn * nqkv * 4 * 4);                 // d_convw
  add((size_t)g_cfg.vocab * 4 * 65);        // d_logits_b
  add(ngdn * hv * 128 * 128 * 4 + ngdn * 3 * nqkv * 4 + 9 * rb * 4 +
      (qsa_dense ? 0 : nqsa * 4 * 128 * 4));  // d_ckpt
  if (cut_inpass) {
    add(rb * 4);                              // d_cR（大页复用 d_ckpt）
    if (!qsa_dense) add(4 * 128 * 4);         // d_cmiraw
  }
  add(hv * 2 * 64 * 128 * 4);               // d_gdn_ws
  if (gdn_split)
    add((gdn_str ? std::min<size_t>(gdn_window_chunks, (BP + 63) / 64)
                 : (BP + 63) / 64) * hv *
        (size_t)GDN_SPLIT_WS_FLOATS * 4 * (gdn_pipe ? 2 : 1));
  add((size_t)64 << 20);                    // d_wbf16
  add((size_t)64 << 20);                    // d_ltws
  if (!qsa_dense) {
    const size_t bc = std::min(mc, BP);     // maxbatch_cap（A1b：按 chunk 定尺寸）
    add(bc * 640 * 4);                      // d_iproj
    const bool idx_q8 =
        !(getenv("QWENOX_INDEX_Q8") && getenv("QWENOX_INDEX_Q8")[0] == '0' &&
          getenv("QWENOX_INDEX_Q8")[1] == 0) &&
        !(getenv("QWENOX_INDEX_F16") && getenv("QWENOX_INDEX_F16")[0] == '0' &&
          getenv("QWENOX_INDEX_F16")[1] == 0) &&
        !(getenv("QWENOX_INDEX_DEC_FAST") && getenv("QWENOX_INDEX_DEC_FAST")[0] == '0' &&
          getenv("QWENOX_INDEX_DEC_FAST")[1] == 0) &&
        !(getenv("QWENOX_INDEX_SCORE64") &&
          getenv("QWENOX_INDEX_SCORE64")[0] == '0' &&
          getenv("QWENOX_INDEX_SCORE64")[1] == 0) &&
        !(getenv("QWENOX_INDEX_SEL2P") && getenv("QWENOX_INDEX_SEL2P")[0] == '0' &&
          getenv("QWENOX_INDEX_SEL2P")[1] == 0) &&
        !(getenv("QWENOX_INDEX_FAST") && getenv("QWENOX_INDEX_FAST")[0] == '0' &&
          getenv("QWENOX_INDEX_FAST")[1] == 0) &&
        getenv("QWENOX_INDEX_OLDSEL") == nullptr &&
        getenv("QWENOX_MTP_INDEX_SGEMM") == nullptr;
    if (idx_q8) {
      add(bc * 512 * 1 + bc * 4 * 4);       // d_iq8 + d_iqs
      add(nkv * ik_rows * (128 + 4));       // d_ik8 + d_iks（含 MTP 层）
      if (kv_paged) add(ib * (128 + 4));    // d_ikg8 + d_ikgs
    } else {
      add(bc * 512 * 4);                      // d_iq
      add(nkv * ik_rows * 128 * 4);           // d_ik（含 MTP 层）
      if (kv_paged) add(ib * 128 * 4);        // d_ikg
      // C1 f16 twins（与 40_model.inc 的分配门控同步）
      if (!(getenv("QWENOX_INDEX_F16") && getenv("QWENOX_INDEX_F16")[0] == '0' &&
            getenv("QWENOX_INDEX_F16")[1] == 0) &&
          !(getenv("QWENOX_INDEX_SCORE64") &&
            getenv("QWENOX_INDEX_SCORE64")[0] == '0' &&
            getenv("QWENOX_INDEX_SCORE64")[1] == 0) &&
          !(getenv("QWENOX_INDEX_SEL2P") && getenv("QWENOX_INDEX_SEL2P")[0] == '0' &&
            getenv("QWENOX_INDEX_SEL2P")[1] == 0) &&
          getenv("QWENOX_INDEX_OLDSEL") == nullptr) {
        add(bc * 512 * 2);                // d_iqh
        add(nkv * ik_rows * 128 * 2);     // d_ikh
        if (kv_paged) add(ib * 128 * 2);  // d_ikgh
      }
    }
    add(nqsa * 4 * 128 * 4);                // d_iraw
    add(nqsa * 256 * 4);                    // d_inorm
    if (index_f32) add(nqsa * 640 * gd * 4);  // d_iw
    add((size_t)std::min(mc, (size_t)INDEX_BATCH) * 4 * ib * 4);  // d_iscores
    add(bc * INDEX_BUDGET * 4);             // d_iselected
  }
  if (kv_q8 || kv_nvfp4) {
    const size_t row_b = kv_nvfp4 ? KV_NVFP4_ROW_BYTES : KV_Q8_ROW_BYTES;
    add(nqsa * kv_rows * row_b);  // trunk K, including per-group scales
    add(nqsa * kv_rows * row_b);  // trunk V; no full-size BF16 twin
    if (q8_prefill_expand_env()) {
      const size_t rows = (mc + 3) & ~(size_t)3;
      add(rows * 512 * 2);  // one layer's BF16 K
      add(rows * 512 * 2);  // one layer's transposed BF16 V
    }
  } else if (kv_fp32) {
    add(2 * nqsa * kv_rows * 512 * 4);      // trunk d_kc + d_vc
  } else {
    add(2 * nqsa * kv_rows * 512 * 2);      // trunk d_kcb + d_vcb
    if (btv) add(nqsa * ((kv_rows + 3) / 4) * 2 * 256 * 4 * 2);  // d_vcbt
  }
  if (btv || q8_prefill_expand_env()) {
    const auto ws = qsa_union_workspace(BP);
    add(ws.blocks);
    add(ws.masks);
    add(ws.counts);
  }
  if (mtp_on) {
    const size_t mtp_row_b = mtp_kvt == KvType::NVFP4 ? KV_NVFP4_ROW_BYTES
                             : mtp_kvt == KvType::Q8  ? KV_Q8_ROW_BYTES
                             : mtp_kvt == KvType::F32 ? (size_t)512 * 4
                                                      : (size_t)512 * 2;
    add(2 * kv_rows * mtp_row_b);  // standalone MTP K + V layer (no BTV)
  }
  add(2 * mc * 4);                          // d_posarr + d_ringarr
  // prefill 批缓冲（BP 维）
  add(10 * BP * std::max(rb, nqkv) * 4);   // Rb Rhatb Gb qkvb convb keysb qnb Ub Unb convoutb
  add(6 * BP * gd * 4);       // xb yb moeaccb eyb eb plevb
  add(BP * g_cfg.gr_rank * 4);          // t320b
  add(BP * std::max(gv, qq) * 4 * 2);     // zb attnb
  add(BP * hv * 4 * 2);       // g48b beta48b
  add(BP * qqg * 4);          // qgb
  add(BP * qq * 4 * 2);       // qsb gsb
  add(BP * 512 * 4 * 3);      // kbb vbb routerb
  add(BP * 32 * sizeof(float2));  // ropecs
  add(BP * 4 * 4 + BP * 16 * 4 * 2 + BP * 4);  // w4b topidsb topwb sgb
  add(BP * 16 * 4 * 2);       // injp[2] (HC inject fusion partials)
  add(std::max<size_t>(
      BP * g_cfg.topk * (moe_det ? gd : (size_t)g_cfg.moe_mid * 2) * (guvb_f16_env() ? 2 : 4),
      std::min<size_t>(BP, 48) * g_cfg.topk * gd * 4));  // guvb
  add(BP * g_cfg.topk * g_cfg.moe_mid * 4);          // hidb
  add(BP * std::max(rb, nqkv) * 2 + BP * std::max(gv, qq) * 2);  // xbf16 xbf16b
  // d_skx（B3 split-K，与 GpuModel::gemm_splitk_on 同步）
  if (!getenv("QWENOX_GEMM_NO_K64") &&
      !getenv("QWENOX_GEMM_RB") &&
      !(getenv("QWENOX_GEMM_SPLITK") && getenv("QWENOX_GEMM_SPLITK")[0] == '0' &&
        getenv("QWENOX_GEMM_SPLITK")[1] == 0))
    add(BP * std::max(gv, qq) * 2);
  if (fused) add(BP * rb * 2);                       // Rhatbf16
  add(BP * g_cfg.topk * 4 * 2);                      // tokidx pweight
  add((g_cfg.experts + 1) * 4);                      // eoff
  if (moe_det) add(BP * g_cfg.topk * 4);             // pairids
  add(4 * BP * g_cfg.topk * 4 + ((size_t)8 << 20));  // moe_routing keys + scratch
  add(((BP * g_cfg.topk + 63) / 64 + g_cfg.experts) * sizeof(MoeTile) + 4);  // moetiles
  if (moe_lt_ok) {
    add(BP * g_cfg.topk * g_cfg.d * 2);         // moexg
    add((size_t)4 * 2 * g_cfg.moe_mid * g_cfg.d * 2 * (lt_ovl ? 2 : 1));  // moewup
    add((size_t)4 * g_cfg.d * g_cfg.moe_mid * 2 * (lt_ovl ? 2 : 1));      // moewdn
    if (lt_cmp) {
      add(BP * g_cfg.topk * g_cfg.moe_mid * 2);  // hidb2
      add(BP * g_cfg.topk * g_cfg.d * 4);        // pairs2
      add(8);                                    // cmpi
    }
  }
  add(BP * 4 + BP * sizeof(int2));            // tokarr img_inj
  add((size_t)g_cfg.experts * sizeof(MoeTile) + 4);  // moetilesA + count (hybrid MoE tiling)
  {  // dpf: 2 slots of the largest layer's dense weights as bf16 (GpuModel::dpf_plan)
    const char* e = getenv("QWENOX_DEQ_AHEAD");  // opt-in (GpuModel::dpf_env)
    if (e && !(e[0] == '0' && e[1] == 0)) {
      std::vector<size_t> per(g_cfg.layers, 0);
      for (auto& kv : ck.tensors()) {
        const Tensor& t = kv.second;
        if (!(t.dtype == 5 || t.dtype == 7 || t.dtype == 8 || is_ht_dtype(t.dtype) ||
              t.dtype == 24 ||
              (t.dtype >= 100 && ggd::type_ok((int)t.dtype - ggd::kDtypeBase))))
          continue;
        if (kv.first.rfind("layers.", 0) != 0) continue;
        const int l = atoi(kv.first.c_str() + 7);
        if (l < 0 || l >= g_cfg.layers) continue;
        const size_t b = (size_t)t.numel() * 2;
        if (b > ((size_t)64 << 20)) continue;
        per[l] += (b + 255) & ~(size_t)255;
      }
      size_t mx = 0;
      for (size_t v : per) mx = std::max(mx, v);
      add(mx);
      add(mx);
    }
  }
  // QWENOX_MOE_A4 激活量化缓冲（GpuModel d_a4*；构造器另要求 v2 权重，此处
  // 早于 v2_init 只看 env，非 v2 时多估几十 MiB）
  if (moe_a4_env() || gg_a4_env()) {
    add(BP * g_cfg.d / 2);
    add(BP * (g_cfg.d / 128) * 4);
    add(BP * g_cfg.topk * g_cfg.moe_mid / 2);
    add(BP * g_cfg.topk * (g_cfg.moe_mid / 128) * 4);
  }
  // 额外序列槽（GpuModel::slots_init，仅分页 KV）：每槽一份序列状态
  if (kv_paged)
    for (int i = 1; i < eff_parallel(); i++) {
      add(rb * 4);                                     // d_R
      add(ngdn * hv * 128 * 128 * 4);                  // d_S
      add(ngdn * 3 * nqkv * 4);                        // d_convst
      add(9 * rb * 4);                                 // d_ring
      add(4); add(4); add(4);                          // d_pos d_ringpos d_rdelta
      if (!qsa_dense) add(nqsa * 4 * 128 * 4);         // d_iraw
      add(ngdn * hv * 128 * 128 * 4 + ngdn * 3 * nqkv * 4 + 9 * rb * 4 +
          (qsa_dense ? 0 : nqsa * 4 * 128 * 4));       // d_ckpt（D2 起 per-slot）
      add(kvpg * 4);                                   // d_ptab
      if (mtp_on) {
        add(4);                                        // d_mpos
        if (!qsa_dense) add(4 * 128 * 4);              // d_miraw（MTP KV/ik 在页池里）
        add(512 * 4);                                  // d_mring_ckpt
      }
    }
  if (mtp_on) {
    add(rb * 4 * 3 + gd * 4 * 5 + 8);               // mR mRhat mh me meo mt mnorm_*
    add(3 * BP * rb * 4);                           // mRb mRhatb mtap
    add(512 * 4);                                   // mring_ckpt
    // kVSnapRows = vsnap_rows_cfg()：多槽 48（D2 会合），单槽 9（γ+1 ≤ 9）
    const size_t vr = (size_t)vsnap_rows_cfg();
    add(vr * ngdn * grf * 4);                       // grow (gdn_row_f)
    add(vr * ngdn * 3 * nqkv * 4);                  // csnap
    add(nqsa * vr * 128 * 4);                       // iproj_snap
    // 10-13 会合 verify 行窗口每槽备份（GpuModel::vr_save_，9 行，d_Rb 按 fp32 上界）
    const char* vre = getenv("QWENOX_VR_RESTORE");
    if (kv_paged && eff_parallel() > 1 && !(vre && vre[0] == '0' && vre[1] == 0))
      add((size_t)eff_parallel() * 9 *
          (rb * 4 + ngdn * grf * 4 + ngdn * 3 * nqkv * 4 + nqsa * 128 * 4));
    if (!qsa_dense) {
      add(4 * 128 * 4 + 256 * 4);                   // miraw minorm
      if (index_f32) add((size_t)640 * gd * 4);     // miw
    }
  }
  // DFlash2 draft head (GpuModel::df2_init): fused draft matrices (always BF16;
  // not Checkpoint tensors), tap/vtap rings, context K/V rings, injection +
  // block-forward scratch.
  if (getenv("QWENOX_DFLASH2")) {
    const size_t welems = (size_t)12800 * 2560 + (size_t)10240 * 2560 +
                          5 * ((size_t)6144 * 2560 + (size_t)2560 * 4096 +
                               (size_t)15360 * 2560 + (size_t)2560 * 7680 +
                               2 * (size_t)640 * 2560);
    add(welems * 2);  // BF16 weights
    add((size_t)256 * 2560 * 2);                           // selector_hidden
    add((size_t)2048 * 5 * 2560 * 4);                      // d_tap
    add((size_t)9 * 5 * 2560 * 4);                         // d_vtap
    add(2 * (size_t)5 * 2048 * 8 * 128 * 4);               // d_kctx + d_vctx
    add((size_t)48 * (12800 + 2 * 2560 + 10240) * 4);      // injection scratch
    add((size_t)8 * (5 * 2560 + 6144 + 4096 + 640 + 3 * 7680 + 256 + 33) * 4);
    add((size_t)8 * 17 * 32 * 130 * 4);                    // attention partials
  }
  add((size_t)1536 << 20);  // vision tower 权重（dup_dev 进 arena）约 1.5 GiB
  return total;
}

// Windows：在 load_arena 之前一次性 hipMalloc 整个 arena（大额单次才进 VRAM）。
static void devarena_init(const Checkpoint& ck, int maxctx) {
#ifdef _WIN32
  size_t need = devarena_estimate(ck, maxctx);
  // slack：estimate 的兜底余量，同时兼任 ViT 工作区预留——首张图片到来时
  // VisionTower::ensure 从 arena 一次性预留 kVisionMaxPatches 规模的工作区
  // （约 1.02 GiB，31_vision.inc），不再走 arena 外 hipMalloc，64 GiB 显存
  // 机器上视觉准入不再被全局 hip free 卡死。估高部分 + slack 闲置在 arena 里，
  // estimate 实测偏高 ~0.7 GiB，默认 2 GiB 足够覆盖估算误差 + ViT 预留；
  // service.conf ARENA_SLACK_GB 可调（调小到 1 以下时视觉可能回退 hipMalloc
  // 并恢复旧的 free 卡准入行为）。
  double slack_gb = 2.0, cap_gb = 95.0;  // bigalloc 实测 95 GiB 成功 / 96 失败
  if (const char* e = getenv("QWENOX_ARENA_SLACK_GB")) slack_gb = atof(e);
  if (const char* e = getenv("QWENOX_ARENA_CAP_GB")) cap_gb = atof(e);
  size_t target = need + (size_t)(slack_gb * 1073741824.0);
  size_t cap = (size_t)(cap_gb * 1073741824.0);
  if (target > cap) {
    fprintf(stderr,
            "arena: estimate %.2f + slack %.2f GiB exceeds cap %.2f GiB; "
            "clamping (overflow falls back to hipMalloc)\n",
            need / 1073741824.0, slack_gb, cap_gb);
    target = cap;
  }
  fprintf(stderr, "devarena: requesting %.2f GiB (estimate %.2f + slack %.2f GiB)\n",
          target / 1073741824.0, need / 1073741824.0, slack_gb);
  hipError_t aerr = hipMalloc(&g_devarena, target);
  if (aerr != hipSuccess) {
    fprintf(stderr,
            "devarena: hipMalloc(%.2f GiB) failed: %s\n"
            "  this is the process's first large allocation and must land entirely\n"
            "  in VRAM as one block. Check:\n"
            "  1) BIOS VRAM carve-out (256K config needs ~95 GiB; assign 96 GiB),\n"
            "     or shrink MAX_CONTEXT / QWENOX_ARENA_CAP_GB to fit a smaller carve-out\n"
            "  2) no other process holding VRAM (single engine; close browsers/games)\n"
            "  3) TheRock DLLs from build/ sit next to the exe — stale HIP SDK DLLs\n"
            "     in System32 cap one allocation at 41 GiB and fail here\n",
            target / 1073741824.0, hipGetErrorString(aerr));
  }
  CK(aerr);
  g_devarena_sz = target;
  fprintf(stderr, "devarena: %.2f GiB reserved (estimate %.2f GiB)\n",
          target / 1073741824.0, need / 1073741824.0);
#else
  (void)ck;
  (void)maxctx;
#endif
}

// --- GGUF routed experts (hgn -> GGUF transition, QWENOX_GGUF=<first shard>) --
// Trunk routed experts come straight from a llama.cpp GGUF (e.g. Unsloth
// UD-Q4_K_XL: gate/up Q4_K|Q5_K, down Q5_1|Q8_0) and run on the WMMA kernels
// of 26_kernels_moe_gguf.inc; everything else still comes from hgn. The
// tensors stay in their mmap'd shards; like the hgn experts they are
// hipHostRegister'd (mapped) so kernels read the host pointers directly.
// Adjacent tensors can share a page, and a page may be registered only once,
// so page-rounded ranges are merged first. The hgn trunk experts are then
// never registered or touched (their page cache ages out). MTP experts
// (mtp.layers.0.mlp.experts.*) are not in the main GGUF: with
// QWENOX_GGUF_MTP=<sidecar> they come from its blk.<layers>.ffn_*_exps (Q8_0,
// same kernels; QWENOX_GGUF_MTP_EXPERTS=0 keeps the hgn ones).
// Widen only tensors that cannot share an existing expert kernel. No
// requantization: preserve scales/minima and all integer codes. Allocate
// whole pages so Linux registration cannot alias an adjacent heap object.
struct GgExpandedExpert {
  gguf::Tensor tensor;
  std::unique_ptr<uint8_t[]> storage;

  explicit GgExpandedExpert(const gguf::Tensor& src) : tensor(src) {
    const bool k = src.type == gguf::Q4_K;
    const size_t in = k ? 144 : 18, out = k ? 176 : 34;
    const uint64_t blocks = src.numel() / (k ? 256 : 32);
    if ((!k && src.type != gguf::Q4_0) || !src.data || !blocks ||
        src.ne[0] % (k ? 256 : 32) || blocks > (SIZE_MAX - 8190) / out ||
        src.nbytes != blocks * in)
      throw std::runtime_error("invalid GGUF expert for widening: " + src.name);
    tensor.type = k ? gguf::Q5_K : gguf::Q8_0;
    tensor.nbytes = blocks * out;
    storage.reset(new uint8_t[(size_t)tensor.nbytes + 8190]);
    auto* dst = (uint8_t*)(((uintptr_t)storage.get() + 4095) & ~(uintptr_t)4095);
    tensor.data = dst;
    tensor.shard = -1;  // synthetic: Windows must copy from RAM, not the GGUF range
    for (size_t b = 0; b < blocks; ++b, dst += out) {
      const uint8_t* p = src.data + b * in;
      if (k) {
        memcpy(dst, p, 16);
        memset(dst + 16, 0, 32);  // Q5_K high bits
        memcpy(dst + 48, p + 16, 128);
      } else {
        memcpy(dst, p, 2);
        gguf::unpack_q4_0(p + 2, (int8_t*)(dst + 2));
      }
    }
  }
};

struct GgExperts {
  const uint8_t *gate = nullptr, *up = nullptr, *down = nullptr;
  int tgu = 0, tdn = 0;  // gguf::Type of gate/up and of down
  // source tensors (gate, up, down). Linux: gate/up/down are their
  // hipHostRegister'd mmap pointers. Windows: load_arena copies them into the
  // device arena and re-points gate/up/down there.
  const gguf::Tensor* src[3] = {nullptr, nullptr, nullptr};
  std::unique_ptr<GgExpandedExpert> expanded[3];
};
static gguf::File* g_gguf = nullptr;
static gguf::File* g_gguf_mtp = nullptr;  // QWENOX_GGUF_MTP external sidecar
static bool g_gguf_mtp_embedded = false;  // true: MTP loaded from main *g_gguf
static gguf::File* g_gguf_ple = nullptr;  // QWENOX_GGUF_PLE=<path> external PLE table
static std::vector<GgExperts> g_ggx;  // per trunk layer; empty = hgn experts
static GgExperts g_ggx_mtp;           // gate == nullptr: MTP experts from hgn
static bool gg_on() { return !g_ggx.empty(); }
static bool gg_mtp_on() { return g_ggx_mtp.gate != nullptr; }
// The routed-expert count comes from the GGUF itself (pruned variants, e.g.
// 256 instead of 512); the expert shape checks, router kernels and workspace
// sizing all read g_cfg.experts. Any count in [32, 512] works: both router
// kernels use the 512-wide canonical form with lanes >= n masked. topk,
// moe_mid and the layer count have hard-coded assumptions all over the
// engine, so reject variants that change them with a clear error instead of
// failing obscurely downstream.
// Populate g_cfg dynamically from GGUF metadata (qwen4exp architecture).
// Validates every dimension against the current kernel capability set so
// unsupported shapes fail immediately with a clear diagnostic.
static bool g_gguf_cfg_applied = false;
static void gguf_cfg_apply(const gguf::File& f) {
  if (g_gguf_cfg_applied) return;
  const std::string arch = f.arch();
  if (arch != "qwen4exp")
    throw std::runtime_error("QWENOX_GGUF: unsupported architecture '" + arch +
                             "' (supported: qwen4exp)");
  const int d = (int)f.kv_i(arch + ".embedding_length", g_cfg.d);
  int nl = (int)f.kv_i(arch + ".block_count", g_cfg.layers);
  // Strip embedded MTP/nextn trailing blocks from trunk layer count.
  while (nl > 0 && f.find("blk." + std::to_string(nl - 1) + ".nextn.eh_proj.weight") != nullptr)
    nl--;
  const int br = (int)f.kv_i(arch + ".hyper_connection.count", g_cfg.branches);
  const int gr = (int)f.kv_i(arch + ".hyper_connection.low_rank", g_cfg.gr_rank);
  const int hk = (int)f.kv_i(arch + ".ssm.group_count", g_cfg.gdn_hk);
  const int hv = (int)f.kv_i(arch + ".ssm.time_step_rank", g_cfg.gdn_hv);
  const int dk = (int)f.kv_i(arch + ".ssm.state_size", g_cfg.gdn_dk);
  const int cv = (int)f.kv_i(arch + ".ssm.conv_kernel", g_cfg.gdn_conv);
  const int hq = (int)f.kv_i(arch + ".attention.head_count", g_cfg.qsa_hq);
  const int hkv = (int)f.kv_i(arch + ".attention.head_count_kv", g_cfg.qsa_hkv);
  const int dh = (int)f.kv_i(arch + ".attention.key_length", g_cfg.qsa_dh);
  const int rdim = (int)f.kv_i(arch + ".rope.dimension_count", g_cfg.rotary_dim);
  const int e = (int)f.kv_i(arch + ".expert_count", g_cfg.experts);
  const int tk = (int)f.kv_i(arch + ".expert_used_count", g_cfg.topk);
  const int mid = (int)f.kv_i(arch + ".expert_feed_forward_length", g_cfg.moe_mid);
  const int smid = (int)f.kv_i(arch + ".expert_shared_feed_forward_length", mid);
  const int fai = (int)f.kv_i(arch + ".full_attention_interval", g_cfg.full_attn_interval);
  const int ple_row = (int)f.kv_i(arch + ".embedding_length_per_layer_input", d / 16);
  int ple_layer = g_cfg.ple_layer;
  if (const gguf::Value* pl = f.kv(arch + ".ple.layers"); pl && pl->is_array && !pl->ai.empty())
    ple_layer = (int)pl->ai[0];
  const int ctx = (int)f.kv_i(arch + ".context_length", g_cfg.context_length);
  const double rtheta = f.kv_f(arch + ".rope.freq_base", g_cfg.rope_theta);
  const float neps = (float)f.kv_f(arch + ".attention.layer_norm_rms_epsilon", g_cfg.norm_eps);
  int vocab = g_cfg.vocab;
  if (const gguf::Tensor* emb = f.find("token_embd.weight")) vocab = (int)emb->rows();

  // Capability-set validation
  auto chk = [](bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error("QWENOX_GGUF: " + msg);
  };
  chk(d > 0 && d % 128 == 0 && d <= 2560,
      "unsupported embedding_length " + std::to_string(d) + " (supported: multiples of 128 <= 2560)");
  chk(fai == 4, "unsupported full_attention_interval " + std::to_string(fai) + " (supported: 4)");
  chk(nl > 0 && nl % fai == 0,
      "unsupported trunk block_count " + std::to_string(nl) + " (must be a positive multiple of 4)");
  chk(br == 4, "unsupported hyper_connection.count " + std::to_string(br) + " (supported: 4)");
  chk(gr > 0 && gr % 64 == 0,
      "unsupported hyper_connection.low_rank " + std::to_string(gr) + " (supported: multiples of 64)");
  chk(hk == 16 && dk == 128 && cv == 4,
      "unsupported GDN params hk=" + std::to_string(hk) + " dk=" + std::to_string(dk) +
          " conv=" + std::to_string(cv) + " (supported: 16/128/4)");
  chk(hv > 0 && hv % hk == 0 && hv <= 48,
      "unsupported ssm.time_step_rank " + std::to_string(hv) + " (supported: multiples of 16 <= 48)");
  chk(hkv == 2 && dh == 256 && rdim == 64,
      "unsupported QSA params hkv=" + std::to_string(hkv) + " dh=" + std::to_string(dh) +
          " rotary=" + std::to_string(rdim) + " (supported: 2/256/64)");
  chk(hq > 0 && hq % hkv == 0 && hq <= 24,
      "unsupported attention.head_count " + std::to_string(hq) + " (supported: even <= 24)");
  chk(e >= 32 && e <= 512,
      "unsupported expert_count " + std::to_string(e) + " (supported: 32..512)");
  chk(tk > 0 && tk <= 16,
      "unsupported expert_used_count " + std::to_string(tk) + " (supported: 1..16)");
  chk(mid > 0 && mid % 64 == 0,
      "unsupported expert_feed_forward_length " + std::to_string(mid) + " (supported: multiples of 64)");
  chk(smid > 0 && smid % 64 == 0,
      "unsupported expert_shared_feed_forward_length " + std::to_string(smid) + " (supported: multiples of 64)");
  chk(ple_layer == 1 && ple_row * 16 == d && ple_row % 32 == 0,
      "unsupported PLE config layer=" + std::to_string(ple_layer) + " row=" + std::to_string(ple_row));

  g_cfg.d = d;
  g_cfg.layers = nl;
  g_cfg.branches = br;
  g_cfg.gr_rank = gr;
  g_cfg.gdn_hk = hk;
  g_cfg.gdn_hv = hv;
  g_cfg.gdn_dk = dk;
  g_cfg.gdn_dv = dk;
  g_cfg.gdn_conv = cv;
  g_cfg.qsa_hq = hq;
  g_cfg.qsa_hkv = hkv;
  g_cfg.qsa_dh = dh;
  g_cfg.rotary_dim = rdim;
  g_cfg.experts = e;
  g_cfg.topk = tk;
  g_cfg.moe_mid = mid;
  g_cfg.shexp_mid = smid;
  g_cfg.full_attn_interval = fai;
  g_cfg.ple_row = ple_row;
  g_cfg.ple_layer = ple_layer;
  g_cfg.context_length = ctx;
  // GGUF context_length is the model's native context: adopt it as the rope
  // original when the latter is still the compile-time default (not overridden
  // via QWENOX_ROPE_ORIGINAL_CTX/--rope-original-ctx).
  if (g_cfg.rope.original_max_position_embeddings == 262144 && ctx != 262144)
    g_cfg.rope.original_max_position_embeddings = ctx;
  g_cfg.rope_theta = rtheta;
  g_cfg.norm_eps = neps;
  g_cfg.vocab = vocab;
  g_gguf_cfg_applied = true;
  if (f.kv_s("tokenizer.chat_template").empty()) {
    fprintf(stderr,
            "qwenox: ERROR: GGUF tokenizer.chat_template is missing or empty; "
            "this weight may be abnormal. Chat API requests will be rejected.\n");
  }
  fprintf(stderr,
          "gguf cfg: arch=%s d=%d layers=%d gdn=%d/%d qsa=%d/%d gr=%d moe=%d/top%d/mid%d "
          "shexp=%d ple=%dx16 vocab=%d ctx=%d\n",
          arch.c_str(), d, nl, hv, hk, hq, hkv, gr, e, tk, mid, smid, ple_row, vocab, ctx);
}

static bool gguf_mtp_sidecar_ok(const gguf::File& m);
static void gguf_mtp_sidecar_drop();
static bool gguf_nospec();
static bool gguf_has_embedded_mtp(const gguf::File& f, int trunk_layers);
static const gguf::File* gguf_mtp_source();

// Populate g_cfg dynamically from an HGN checkpoint's tensor shapes (when not
// already configured from GGUF metadata) and optionally attach external .gguf
// overlays: a zero-copy PLE n-gram table view (per_layer_token_embd.weight or
// QWENOX_GGUF_PLE=<path>) and/or a GGUF MTP sidecar (blk.<L>.nextn.* or
// QWENOX_GGUF_MTP=<path>).
static void hgn_cfg_and_ple_apply(Checkpoint& ck, const std::vector<std::string>& gguf_overlays = {},
                                  bool want_ple = true) {
  const char* gp = getenv("QWENOX_GGUF");
  if (g_gguf_cfg_applied || (gp && *gp)) return;

  const Tensor* emb = ck.find("embed_tokens.weight");
  if (emb && emb->ndims == 2) {
    const int vocab = (int)emb->dims[0];
    const int d = (int)emb->dims[1];
    int max_l = -1;
    for (const auto& kv : ck.tensors()) {
      const std::string& nm = kv.first;
      if (nm.compare(0, 7, "layers.") != 0) continue;
      const char* p = nm.c_str() + 7;
      char* endp = nullptr;
      long lv = strtol(p, &endp, 10);
      if (endp != p && *endp == '.' && lv >= 0 && lv < 1024)
        max_l = std::max(max_l, (int)lv);
    }
    if (max_l >= 0) {
      const int nl = max_l + 1;
      int fai = g_cfg.full_attn_interval;
      for (int l = 0; l < nl; l++) {
        if (ck.find("layers." + std::to_string(l) + ".self_attn.q_proj.weight")) {
          fai = l + 1;
          break;
        }
      }
      int gr = g_cfg.gr_rank, br = g_cfg.branches;
      if (const Tensor* t =
              ck.find("layers.0.attn_hyper_connection.input_mix_weight_down.weight");
          t && t->ndims == 2 && d > 0 && (t->dims[1] % (uint64_t)d) == 0) {
        gr = (int)t->dims[0];
        br = (int)(t->dims[1] / (uint64_t)d);
      }
      int hv = g_cfg.gdn_hv, dk = g_cfg.gdn_dk, hk = g_cfg.gdn_hk, cv = g_cfg.gdn_conv;
      if (const Tensor* t = ck.find("layers.0.linear_attn.in_proj_a.weight");
          t && t->ndims == 2)
        hv = (int)t->dims[0];
      if (const Tensor* t = ck.find("layers.0.linear_attn.norm.weight"); t && t->ndims == 1)
        dk = (int)t->dims[0];
      if (const Tensor* t = ck.find("layers.0.linear_attn.in_proj_qkv.weight");
          t && t->ndims == 2 && dk > 0 && t->dims[0] > (uint64_t)hv * dk &&
          ((t->dims[0] - (uint64_t)hv * dk) % (uint64_t)(2 * dk)) == 0)
        hk = (int)((t->dims[0] - (uint64_t)hv * dk) / (uint64_t)(2 * dk));
      if (const Tensor* t = ck.find("layers.0.linear_attn.conv1d.weight"); t && t->ndims >= 1)
        cv = (int)t->dims[t->ndims - 1];

      const std::string qpfx = "layers." + std::to_string(fai - 1) + ".self_attn.";
      int dh = g_cfg.qsa_dh, hkv = g_cfg.qsa_hkv, hq = g_cfg.qsa_hq;
      if (const Tensor* t = ck.find(qpfx + "q_norm.weight"); t && t->ndims == 1)
        dh = (int)t->dims[0];
      if (const Tensor* t = ck.find(qpfx + "k_proj.weight");
          t && t->ndims == 2 && dh > 0 && (t->dims[0] % (uint64_t)dh) == 0)
        hkv = (int)(t->dims[0] / (uint64_t)dh);
      if (const Tensor* t = ck.find(qpfx + "q_proj.weight");
          t && t->ndims == 2 && dh > 0 && (t->dims[0] % (uint64_t)(2 * dh)) == 0)
        hq = (int)(t->dims[0] / (uint64_t)(2 * dh));

      int e = g_cfg.experts, mid = g_cfg.moe_mid, smid = g_cfg.shexp_mid;
      if (const Tensor* t = ck.find("layers.0.mlp.gate.weight"); t && t->ndims == 2)
        e = (int)t->dims[0];
      if (const Tensor* t = ck.find("layers.0.mlp.experts.down_proj.weight");
          t && t->ndims == 3)
        mid = (int)t->dims[2];
      if (const Tensor* t = ck.find("layers.0.mlp.shared_expert.gate_proj.weight");
          t && t->ndims == 2)
        smid = (int)t->dims[0];

      int tk = (e >= 512) ? 10 : 8;
      if (const char* te = getenv("QWENOX_TOPK"); te && *te) tk = atoi(te);

      int ple_row = d / 16;
      if (const Tensor* t = ck.find("layers.1.ple.value_proj.weight");
          t && t->ndims == 2 && (t->dims[0] % 16) == 0)
        ple_row = (int)(t->dims[0] / 16);
      const int ple_layer = 1;
      const int rdim = g_cfg.rotary_dim;
      int ctx = (d == 2048 && nl == 40) ? 1048576 : g_cfg.context_length;
      double rtheta = g_cfg.rope_theta;
      float neps = g_cfg.norm_eps;

      auto chk = [](bool ok, const std::string& msg) {
        if (!ok) throw std::runtime_error("HGN cfg: " + msg);
      };
      chk(d > 0 && d % 128 == 0 && d <= 2560,
          "unsupported embedding_length " + std::to_string(d) +
              " (supported: multiples of 128 <= 2560)");
      chk(fai == 4, "unsupported full_attention_interval " + std::to_string(fai));
      chk(nl > 0 && nl % fai == 0,
          "unsupported trunk block_count " + std::to_string(nl));
      chk(br == 4, "unsupported hyper_connection.count " + std::to_string(br));
      chk(gr > 0 && gr % 64 == 0,
          "unsupported hyper_connection.low_rank " + std::to_string(gr));
      chk(hk == 16 && dk == 128 && cv == 4,
          "unsupported GDN params hk=" + std::to_string(hk) + " dk=" + std::to_string(dk) +
              " conv=" + std::to_string(cv));
      chk(hv > 0 && hv % hk == 0 && hv <= 48,
          "unsupported GDN hv " + std::to_string(hv));
      chk(hkv == 2 && dh == 256 && rdim == 64,
          "unsupported QSA params hkv=" + std::to_string(hkv) + " dh=" + std::to_string(dh));
      chk(hq > 0 && hq % hkv == 0 && hq <= 24,
          "unsupported QSA hq " + std::to_string(hq));
      chk(e >= 32 && e <= 512, "unsupported expert_count " + std::to_string(e));
      chk(tk > 0 && tk <= 16, "unsupported topk " + std::to_string(tk));
      chk(mid > 0 && mid % 64 == 0, "unsupported moe_mid " + std::to_string(mid));
      chk(smid > 0 && smid % 64 == 0, "unsupported shexp_mid " + std::to_string(smid));
      chk(ple_row * 16 == d && ple_row % 32 == 0,
          "unsupported PLE row=" + std::to_string(ple_row));

      const bool non_default = (d != g_cfg.d || nl != g_cfg.layers || e != g_cfg.experts ||
                                tk != g_cfg.topk || mid != g_cfg.moe_mid);
      g_cfg.d = d;
      g_cfg.layers = nl;
      g_cfg.branches = br;
      g_cfg.gr_rank = gr;
      g_cfg.gdn_hk = hk;
      g_cfg.gdn_hv = hv;
      g_cfg.gdn_dk = dk;
      g_cfg.gdn_dv = dk;
      g_cfg.gdn_conv = cv;
      g_cfg.qsa_hq = hq;
      g_cfg.qsa_hkv = hkv;
      g_cfg.qsa_dh = dh;
      g_cfg.experts = e;
      g_cfg.topk = tk;
      g_cfg.moe_mid = mid;
      g_cfg.shexp_mid = smid;
      g_cfg.full_attn_interval = fai;
      g_cfg.ple_row = ple_row;
      g_cfg.ple_layer = ple_layer;
      g_cfg.context_length = ctx;
      if (g_cfg.rope.original_max_position_embeddings == 262144 && ctx != 262144)
        g_cfg.rope.original_max_position_embeddings = ctx;
      g_cfg.rope_theta = rtheta;
      g_cfg.norm_eps = neps;
      g_cfg.vocab = vocab;
      if (non_default) {
        fprintf(stderr,
                "hgn cfg: d=%d layers=%d gdn=%d/%d qsa=%d/%d gr=%d moe=%d/top%d/mid%d "
                "shexp=%d ple=%dx16 vocab=%d ctx=%d\n",
                d, nl, hv, hk, hq, hkv, gr, e, tk, mid, smid, ple_row, vocab, ctx);
      }
    }
  }

  // Classify positional .gguf overlays (PLE table vs MTP sidecar) and env paths.
  bool ple_from_ovl = false;
  for (const auto& p : gguf_overlays) {
    if (p.empty()) continue;
    auto* gf = new gguf::File(p.c_str());
    const bool has_ple = gf->find("per_layer_token_embd.weight") != nullptr;
    const bool has_mtp = gguf_has_embedded_mtp(*gf, g_cfg.layers);
    if (has_ple) {
      delete g_gguf_ple;
      g_gguf_ple = gf;
      ple_from_ovl = true;
    } else if (has_mtp) {
      delete g_gguf_mtp;
      g_gguf_mtp = gf;
    } else if (!g_gguf_ple) {
      g_gguf_ple = gf;
    } else {
      delete gf;
    }
  }
  if (!g_gguf_ple) {
    const char* pe = getenv("QWENOX_GGUF_PLE");
    if (pe && *pe && strcmp(pe, "0") != 0 && strcmp(pe, "1") != 0) {
      g_gguf_ple = new gguf::File(pe);
      ple_from_ovl = true;
    }
  }

  // Refine optional metadata (topk, ctx, rope_theta, norm_eps) from matching GGUF.
  if (const gguf::File* meta_gg = g_gguf_ple ? g_gguf_ple : g_gguf_mtp) {
    const std::string a = meta_gg->arch();
    if (!a.empty() && (int)meta_gg->kv_i(a + ".embedding_length", g_cfg.d) == g_cfg.d &&
        (int)meta_gg->kv_i(a + ".expert_count", g_cfg.experts) == g_cfg.experts) {
      if (!getenv("QWENOX_TOPK"))
        g_cfg.topk = (int)meta_gg->kv_i(a + ".expert_used_count", g_cfg.topk);
      const int ctx = (int)meta_gg->kv_i(a + ".context_length", g_cfg.context_length);
      g_cfg.context_length = ctx;
      if (g_cfg.rope.original_max_position_embeddings == 262144 && ctx != 262144)
        g_cfg.rope.original_max_position_embeddings = ctx;
      g_cfg.rope_theta = meta_gg->kv_f(a + ".rope.freq_base", g_cfg.rope_theta);
      g_cfg.norm_eps =
          (float)meta_gg->kv_f(a + ".attention.layer_norm_rms_epsilon", g_cfg.norm_eps);
    }
  }

  if (want_ple && g_gguf_ple && g_gguf_ple->find("per_layer_token_embd.weight") &&
      (ple_from_ovl || !ck.find("layers.1.ple.ngram_embedding.weight"))) {
    gguf_map::add_ple_table_file(ck, *g_gguf_ple, g_cfg.ple_row);
  }

  // Optional GGUF MTP sidecar on an HGN base (positional mtp-*.gguf or QWENOX_GGUF_MTP):
  // synthesize mtp.* non-expert tensors (overriding base .hgn mtp.*), while
  // gguf_experts_open() attaches blk.<layers>.ffn_*_exps into g_ggx_mtp.
  if (const gguf::File* mtp_src = gguf_mtp_source()) {
    gguf_map::Opts map_opts;
    map_opts.dims.d = g_cfg.d;
    map_opts.dims.layers = g_cfg.layers;
    map_opts.dims.branches = g_cfg.branches;
    map_opts.dims.gdn_hk = g_cfg.gdn_hk;
    map_opts.dims.gdn_dk = g_cfg.gdn_dk;
    map_opts.dims.gdn_hv = g_cfg.gdn_hv;
    map_opts.dims.gdn_dv = g_cfg.gdn_dv;
    map_opts.dims.gdn_conv = g_cfg.gdn_conv;
    map_opts.dims.qsa_hq = g_cfg.qsa_hq;
    map_opts.dims.qsa_hkv = g_cfg.qsa_hkv;
    map_opts.dims.qsa_dh = g_cfg.qsa_dh;
    map_opts.dims.gr_rank = g_cfg.gr_rank;
    map_opts.dims.shexp_mid = g_cfg.shexp_mid;
    map_opts.dims.ple_row = g_cfg.ple_row;
    map_opts.dims.ple_layer = g_cfg.ple_layer;
    const size_t nm = gguf_map::build_mtp(ck, *mtp_src, map_opts);
    fprintf(stderr, "hgn mtp: %zu tensors from GGUF MTP sidecar\n", nm);
  }
}
static bool gguf_mtp_sidecar_ok(const gguf::File& m) {
  const std::string a = m.arch();
  return m.kv_i(a + ".expert_count", 512) == g_cfg.experts &&
         m.kv_i(a + ".embedding_length", 2560) == g_cfg.d;
}
static void gguf_mtp_sidecar_drop() {
  fprintf(stderr, "gguf: MTP sidecar expert_count != trunk %d; MTP disabled\n",
          g_cfg.experts);
  delete g_gguf_mtp;
  g_gguf_mtp = nullptr;
  g_gguf_mtp_embedded = false;
#ifdef _WIN32
  _putenv_s("QWENOX_GGUF_MTP", "");
#else
  unsetenv("QWENOX_GGUF_MTP");
#endif
}
static bool gguf_nospec() {
  const char* s = getenv("QWENOX_NOSPEC");
  return s != nullptr && strcmp(s, "0") != 0;
}
static bool gguf_has_embedded_mtp(const gguf::File& f, int trunk_layers) {
  const std::string pfx = "blk." + std::to_string(trunk_layers) + ".";
  if (f.find(pfx + "nextn.eh_proj.weight") == nullptr) return false;
  if (gguf_map::has_ht4r_mtp(f)) return true;
  return f.find(pfx + "ffn_gate_exps.weight") != nullptr &&
         f.find(pfx + "ffn_up_exps.weight") != nullptr &&
         f.find(pfx + "ffn_down_exps.weight") != nullptr;
}
// Resolve which GGUF supplies MTP weights:
//   1) QWENOX_NOSPEC set -> nullptr (MTP disabled, neither external nor embedded)
//   2) QWENOX_GGUF_MTP=<path> -> external sidecar (overrides embedded MTP)
//   3) no external sidecar -> main *g_gguf if it embeds blk.<layers>.nextn + experts
static const gguf::File* gguf_mtp_source() {
  if (gguf_nospec()) {
    g_gguf_mtp_embedded = false;
    return nullptr;
  }
  const char* mp = getenv("QWENOX_GGUF_MTP");
  if (mp && *mp && strcmp(mp, "none") != 0 && strcmp(mp, "0") != 0) {
    if (!g_gguf_mtp) g_gguf_mtp = new gguf::File(mp);
    if (gguf_mtp_sidecar_ok(*g_gguf_mtp)) {
      g_gguf_mtp_embedded = false;
      return g_gguf_mtp;
    }
    gguf_mtp_sidecar_drop();
    return nullptr;
  }
  if (g_gguf_mtp) {
    if (gguf_mtp_sidecar_ok(*g_gguf_mtp)) {
      g_gguf_mtp_embedded = false;
      return g_gguf_mtp;
    }
    gguf_mtp_sidecar_drop();
    return nullptr;
  }
  if (g_gguf && gguf_has_embedded_mtp(*g_gguf, g_cfg.layers)) {
    g_gguf_mtp_embedded = true;
    return g_gguf;
  }
  g_gguf_mtp_embedded = false;
  return nullptr;
}
static bool is_trunk_experts(const std::string& n) {
  return n.compare(0, 7, "layers.") == 0 && n.find(".mlp.experts.") != std::string::npos;
}
static bool is_gguf_experts(const std::string& n) {
  return (gg_on() && is_trunk_experts(n)) ||
         (gg_mtp_on() && n.compare(0, 25, "mtp.layers.0.mlp.experts.") == 0);
}

static bool g_ggx_opened = false;
static void gguf_experts_open() {
  const char* path = getenv("QWENOX_GGUF");
  const bool has_main = path && *path;
  if (g_ggx_opened) return;
  if (!has_main && !gguf_mtp_source()) return;
  if (has_main && !g_gguf) g_gguf = new gguf::File(path);  // may be open already (gguf_dense_apply)
  const bool i4r_embedded = has_main && gguf_map::has_i4r(*g_gguf);
  const bool ht4r_embedded = has_main && gguf_map::has_ht4r_experts(*g_gguf);
  const bool trunk_off = !has_main || i4r_embedded || ht4r_embedded ||
      (getenv("QWENOX_GGUF_EXPERTS") && !strcmp(getenv("QWENOX_GGUF_EXPERTS"), "0"));
  auto t0 = std::chrono::steady_clock::now();
  if (has_main) gguf_cfg_apply(*g_gguf);
  struct Range { uintptr_t a, b; };
  std::vector<Range> rs;
  size_t bytes = 0;
  int n_q5k = 0, n_q80 = 0;
  // blk.<l>.ffn_{gate,up,down}_exps of file f -> GgExperts (+ page ranges)
  auto take = [&](const gguf::File& f, int l, bool mtp) {
    char n[96];
    const gguf::Tensor* t[3];
    const char* nm[3] = {"gate", "up", "down"};
    for (int i = 0; i < 3; i++) {
      snprintf(n, sizeof n, "blk.%d.ffn_%s_exps.weight", l, nm[i]);
      t[i] = &f.at(n);
    }
    const uint64_t D = g_cfg.d, M = g_cfg.moe_mid, E = g_cfg.experts;
    if (t[0]->ne[3] != 1 || t[1]->ne[3] != 1 || t[2]->ne[3] != 1 ||
        t[0]->ne[0] != D || t[0]->ne[1] != M || t[0]->ne[2] != E ||
        t[1]->ne[0] != D || t[1]->ne[1] != M || t[1]->ne[2] != E || t[2]->ne[0] != M ||
        t[2]->ne[1] != D || t[2]->ne[2] != E)
      throw std::runtime_error("QWENOX_GGUF: unexpected expert shapes/types at layer " +
                               std::to_string(l));
    GgExperts g;
    const bool mixed_k = (t[0]->type == gguf::Q4_K && t[1]->type == gguf::Q5_K) ||
                         (t[1]->type == gguf::Q4_K && t[0]->type == gguf::Q5_K);
    for (int i = 0; i < 3; ++i) {
      if (t[i]->type != gguf::Q4_0 && !(i < 2 && mixed_k && t[i]->type == gguf::Q4_K))
        continue;
      g.expanded[i] = std::make_unique<GgExpandedExpert>(*t[i]);
      fprintf(stderr, "gguf experts: %s widened %s -> %s\n", t[i]->name.c_str(),
              gguf::type_name(t[i]->type), gguf::type_name(g.expanded[i]->tensor.type));
      t[i] = &g.expanded[i]->tensor;
    }
    if (t[0]->type != t[1]->type)
      throw std::runtime_error("QWENOX_GGUF: incompatible gate/up types at layer " +
                               std::to_string(l));
    // UD-Q4_K_XL: Q4_K/Q5_K gate+up, Q5_1/Q8_0 down; UD-IQ4_XS: mixed IQ
    // gate+up, Q5_0/IQ4_NL/Q8_0/Q2_0 down (per-layer mix); MTP sidecar: Q8_0 / Q4_K.
    (void)mtp;
    const uint32_t tg = t[0]->type, td = t[2]->type;
    if (tg != gguf::Q4_K && tg != gguf::Q5_K && tg != gguf::Q8_0 && tg != gguf::IQ4_XS &&
        tg != gguf::IQ3_S && tg != gguf::Q2_0 && tg != gguf::IQ2_XXS && tg != gguf::IQ2_XS &&
        tg != gguf::IQ3_XXS && tg != gguf::IQ2_S && tg != gguf::BF16)
      throw std::runtime_error(std::string("QWENOX_GGUF: gate/up type ") +
                               gguf::type_name(t[0]->type) + " unsupported");
    const bool dn_k256 = (g_cfg.moe_mid % 256) == 0 &&
                         (td == gguf::Q4_K || td == gguf::Q5_K || td == gguf::Q6_K);
    if (!dn_k256 && td != gguf::Q5_0 && td != gguf::Q5_1 && td != gguf::Q8_0 &&
        td != gguf::IQ4_NL && td != gguf::Q2_0 && td != gguf::BF16)
      throw std::runtime_error(std::string("QWENOX_GGUF: down type ") +
                               gguf::type_name(t[2]->type) + " unsupported");
    for (auto* x : t) {
      const uintptr_t a = (uintptr_t)x->data & ~(uintptr_t)4095;
      const uintptr_t b = ((uintptr_t)x->data + x->nbytes + 4095) & ~(uintptr_t)4095;
      rs.push_back({a, b});
      bytes += x->nbytes;
    }
    g.gate = t[0]->data;
    g.up = t[1]->data;
    g.down = t[2]->data;
    g.tgu = (int)tg;
    g.tdn = (int)td;
    for (int i = 0; i < 3; i++) g.src[i] = t[i];
    return g;
  };
  std::vector<GgExperts> trunk;
  if (!trunk_off) {
    for (int l = 0; l < g_cfg.layers; l++) {
      trunk.push_back(take(*g_gguf, l, false));
      n_q5k += trunk.back().tgu == gguf::Q5_K;
      n_q80 += trunk.back().tdn == gguf::Q8_0;
    }
  }
  GgExperts mtpx;
  const bool mtp_ht4r = has_main && gguf_map::has_ht4r_mtp(*g_gguf);
  const char* mx = getenv("QWENOX_GGUF_MTP_EXPERTS");
  if (const gguf::File* mtp_src = gguf_mtp_source(); mtp_src && !mtp_ht4r && !(mx && !strcmp(mx, "0")))
    mtpx = take(*mtp_src, g_cfg.layers, true);  // the MTP block follows the trunk
  std::sort(rs.begin(), rs.end(), [](const Range& x, const Range& y) { return x.a < y.a; });
  std::vector<Range> merged;
  for (const Range& r : rs) {
    // only overlapping ranges merge (a shared page => same mapping); merely
    // touching ranges may belong to different shard mappings
    if (!merged.empty() && r.a < merged.back().b)
      merged.back().b = std::max(merged.back().b, r.b);
    else
      merged.push_back(r);
  }
#ifndef _WIN32
  size_t registered = 0;
  for (const Range& r : merged) {
    madvise((void*)r.a, r.b - r.a, MADV_WILLNEED);
    hipError_t re = hipHostRegister((void*)r.a, r.b - r.a, hipHostRegisterMapped);
    if (re != hipSuccess) {
      while (registered) {
        const hipError_t undo = hipHostUnregister((void*)merged[--registered].a);
        if (undo != hipSuccess)
          fprintf(stderr, "gguf experts: unregister failed: %s\n", hipGetErrorString(undo));
      }
      throw std::runtime_error(std::string("QWENOX_GGUF: hipHostRegister: ") +
                               hipGetErrorString(re));
    }
    ++registered;
  }
#endif
  g_ggx = std::move(trunk);
  g_ggx_mtp = std::move(mtpx);
  g_ggx_opened = true;
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  (void)n_q5k;
  (void)n_q80;
#ifdef _WIN32
  const char* how = "copied into the device arena";
#else
  const char* how = "registered";
#endif
  if (trunk_off) {
    const char* tag = !has_main      ? "hgn trunk experts"
                      : i4r_embedded ? "embedded i4r (Qwenox extension)"
                      : ht4r_embedded ? "embedded ht4r (Qwenox extension)"
                                     : "off (QWENOX_GGUF_EXPERTS=0), hgn experts";
    if (gg_mtp_on()) {
      fprintf(stderr, "gguf experts: %s + %s (%.2f GiB, %zu ranges %s, %.1f s; gate+up/down: %s/%s)\n",
              tag, g_gguf_mtp_embedded ? "embedded MTP" : "MTP sidecar",
              bytes / 1073741824.0, merged.size(), how, s,
              gguf::type_name(g_ggx_mtp.tgu), gguf::type_name(g_ggx_mtp.tdn));
    } else {
      fprintf(stderr, "gguf experts: %s\n", tag);
    }
    return;
  }
  std::string mix;  // per-layer type mix, e.g. "IQ3_S/IQ4_NL x42, IQ4_XS/Q8_0 x1, ..."
  {
    std::vector<std::pair<std::string, int>> kinds;
    for (const auto& g : g_ggx) {
      const std::string k = std::string(gguf::type_name(g.tgu)) + "/" + gguf::type_name(g.tdn);
      auto it = std::find_if(kinds.begin(), kinds.end(), [&](auto& p) { return p.first == k; });
      if (it == kinds.end()) kinds.push_back({k, 1});
      else it->second++;
    }
    for (auto& k : kinds) mix += (mix.empty() ? "" : ", ") + k.first + " x" + std::to_string(k.second);
  }
  const std::string mtp_tag = !gg_mtp_on() ? ""
      : std::string(g_gguf_mtp_embedded ? " + embedded MTP (" : " + MTP sidecar (") +
        gguf::type_name(g_ggx_mtp.tgu) + "/" + gguf::type_name(g_ggx_mtp.tdn) + ")";
  fprintf(stderr, "gguf experts: %zu layers from %s%s (%.1f GiB, %zu ranges %s, %.1f s; gate+up/down: %s)\n",
          g_ggx.size(), path, mtp_tag.c_str(), bytes / 1073741824.0,
          merged.size(), how, s, mix.c_str());
}

[[maybe_unused]] static size_t gguf_experts_arena_bytes(const Checkpoint& ck, size_t* hgn_replaced) {
  *hgn_replaced = 0;
#ifdef _WIN32
  gguf_experts_open();  // Windows: tensor lookup only (no registration), idempotent
#endif
  if (!gg_on() && !gg_mtp_on()) return 0;
  size_t b = 0;
  for (const auto& g : g_ggx)
    for (const gguf::Tensor* t : g.src) b += (t->nbytes + 255) & ~(size_t)255;
  if (gg_mtp_on())
    for (const gguf::Tensor* t : g_ggx_mtp.src) b += (t->nbytes + 255) & ~(size_t)255;
  for (const auto& kv : ck.tensors())
    if (is_gguf_experts(kv.first)) *hgn_replaced += (kv.second.data_size + 255) & ~(size_t)255;
  return b;
}

// --- GGUF non-expert weights (G3.1, QWENOX_GGUF + QWENOX_GGUF_DENSE=1) ----------
// Dense/norm/router/HC/PLE-projection tensors are rebuilt from the GGUF under
// their hgn names (src/engine/gguf_map.h: Q8_0 -> dtype 8 q8g32, F32 vectors ->
// dtype 1) and override the hgn records, so everything downstream (arena,
// gemv/gemm dispatch, small fp32 uploads) is unchanged. QWENOX_GGUF_MTP=<mtp
// sidecar gguf> also replaces the MTP head's non-expert tensors. The PLE
// n-gram table becomes a view of the GGUF IQ4_NL table when there is no hgn
// base (pure GGUF start) or QWENOX_GGUF_PLE=1. The synthetic host copies of
// large tensors are dropped after upload (gguf_dense_release).
static bool g_gguf_dense = false;
// 8-bit dense weights (GGUF dense, or an hgn overlay with q8g32 dense
// tensors): few-row bf16 matrices (HC inject 4x10240, in_proj_a/b
// 48x2560) take the one-block-per-row gemv kernels. Old 4-bit hgn files have
// no dtype 8 and keep the original kernels (bit-exact vs earlier builds).
static bool g_dense_rowfast = false;
static void gguf_dense_apply(Checkpoint& ck) {
  if (!g_dense_rowfast)
    for (auto& kv : ck.tensors())
      if ((kv.second.dtype == 8 || kv.second.dtype == 26 || kv.second.dtype == 27) &&
          kv.first.find(".mlp.experts.") == std::string::npos) {
        g_dense_rowfast = true;
        fprintf(stderr, "dense: q8g32/ht4 weights present, few-row bf16 gemv on\n");
        break;
      }
  const char* on = getenv("QWENOX_GGUF_DENSE");
  if (!on || !*on || !strcmp(on, "0")) return;
  const char* path = getenv("QWENOX_GGUF");
  if (!path || !*path) throw std::runtime_error("QWENOX_GGUF_DENSE needs QWENOX_GGUF=<first shard>");
  auto t0 = std::chrono::steady_clock::now();
  if (!g_gguf) g_gguf = new gguf::File(path);
  gguf_cfg_apply(*g_gguf);
  const gguf::File* mtp_src = gguf_mtp_source();
  // Debug bisect: QWENOX_GGUF_DENSE_FILTER=sub1,sub2,...  only hgn names
  // containing one of the substrings come from GGUF ("!" prefix = invert).
  if (const char* f = getenv("QWENOX_GGUF_DENSE_FILTER"); f && *f) {
    bool inv = *f == '!';
    std::vector<std::string> subs;
    for (std::string s(f + inv); !s.empty();) {
      size_t c = s.find(',');
      if (c) subs.push_back(s.substr(0, c));
      s = c == std::string::npos ? "" : s.substr(c + 1);
    }
    gguf_map::g_keep = [subs, inv](const std::string& nm) {
      for (auto& s : subs)
        if (nm.find(s) != std::string::npos) return !inv;
      return inv;
    };
    fprintf(stderr, "gguf dense: filter %s\n", f);
  }
  // Preserve any ht4r (dtype 26) tensors already loaded from an .hgn overlay.
  {
    auto prev_keep = gguf_map::g_keep;
    gguf_map::g_keep = [&ck, prev_keep](const std::string& nm) {
      if (const Tensor* cur = ck.find(nm); cur && (cur->dtype == 26 || cur->dtype == 27))
        return false;
      return prev_keep ? prev_keep(nm) : true;
    };
  }
  // QWENOX_GGUF_NATIVE=bf16 (or 2, the default): BF16 dense matrices keep their
  // native format, including in quantized-expert GGUFs. QWENOX_GGUF_NATIVE=1
  // preserves K-quant / IQ4 matrices and only auto-preserves BF16 in full-BF16
  // models, requantizing BF16 dense matrices in quantized-expert models to q8g32.
  // QWENOX_GGUF_NATIVE=0 requantizes every non-Q8_0 dense matrix to q8g32.
  {
    const char* ne = getenv("QWENOX_GGUF_NATIVE");
    const bool off = ne && ne[0] == '0' && ne[1] == 0;
    const bool force_bf16 = !ne || !strcmp(ne, "bf16") || !strcmp(ne, "BF16") ||
                            (ne[0] == '2' && ne[1] == 0);
    gguf_map::g_native_dense = !off;
    gguf_map::g_native_bf16_dense =
        !off && (force_bf16 || gguf_map::is_bf16_model(*g_gguf, g_cfg.layers));
  }
  // QWENOX_GGUF_DENSE_Q6=1: dense matrices that would requantize to q8g32 go
  // to dtype 24 q6g64 (~0.76x the bytes, decode GEMV is bandwidth-bound).
  // Embed (gather kernels) and MTP head keep q8g32.
  {
    const char* q6 = getenv("QWENOX_GGUF_DENSE_Q6");
    gguf_map::g_dense_q6 = q6 && q6[0] == '1' && q6[1] == 0;
  }
  // QWENOX_GGUF_DENSE_Q4=1|2: dense matrices go to dtype 120 IQ4_NL (~0.53x
  // the bytes of q8g32; 1 = include lm_head, 2 = keep lm_head at q8g32/q6g64).
  {
    const char* q4 = getenv("QWENOX_GGUF_DENSE_Q4");
    gguf_map::g_dense_q4 = (q4 && *q4) ? atoi(q4) : 0;
  }
  gguf_map::Opts map_opts;
  map_opts.dims.d = g_cfg.d;
  map_opts.dims.layers = g_cfg.layers;
  map_opts.dims.branches = g_cfg.branches;
  map_opts.dims.gdn_hk = g_cfg.gdn_hk;
  map_opts.dims.gdn_dk = g_cfg.gdn_dk;
  map_opts.dims.gdn_hv = g_cfg.gdn_hv;
  map_opts.dims.gdn_dv = g_cfg.gdn_dv;
  map_opts.dims.gdn_conv = g_cfg.gdn_conv;
  map_opts.dims.qsa_hq = g_cfg.qsa_hq;
  map_opts.dims.qsa_hkv = g_cfg.qsa_hkv;
  map_opts.dims.qsa_dh = g_cfg.qsa_dh;
  map_opts.dims.gr_rank = g_cfg.gr_rank;
  map_opts.dims.shexp_mid = g_cfg.shexp_mid;
  map_opts.dims.ple_row = g_cfg.ple_row;
  map_opts.dims.ple_layer = g_cfg.ple_layer;
  if (size_t nh = gguf_map::build_ht4r(ck, *g_gguf))
    fprintf(stderr, "gguf ht4r: embedded weights and rotation sidecars (%zu views)\n", nh);
  size_t n = gguf_map::build(ck, *g_gguf, mtp_src, map_opts);
  if (size_t ni = gguf_map::build_i4r(ck, *g_gguf))
    fprintf(stderr, "gguf i4r: embedded experts and rotation sidecars (%zu views)\n", ni);
  // PLE n-gram table: a hgn base keeps its fp8 table by default (KLD 0.0453
  // vs 0.0511 with the GGUF's IQ4_NL one); pure GGUF / QWENOX_GGUF_PLE=1 use IQ4_NL.
  // QWENOX_GGUF_PLE=<path> (any value other than 0/1): a standalone GGUF
  // holding per_layer_token_embd.weight (e.g. the BF16 engram split) replaces
  // the built-in table with a view into that file; 40_model.inc re-points the
  // batch reader at g_gguf_ple's mapping.
  const char* pe = getenv("QWENOX_GGUF_PLE");
  if (pe && *pe && strcmp(pe, "0") && strcmp(pe, "1")) {
    if (!g_gguf_ple) g_gguf_ple = new gguf::File(pe);
    gguf_map::add_ple_table_file(ck, *g_gguf_ple, g_cfg.ple_row);
  }
  const bool ple = (pe && !strcmp(pe, "1")) || !ck.find("layers.1.ple.ngram_embedding.weight");
  if (ple) gguf_map::add_ple_table(ck, *g_gguf, g_cfg.ple_row);
  gguf_map::g_keep = nullptr;
  size_t bytes = 0, nbytes = 0;
  int n0 = 0, n8 = 0, nn = 0, n24 = 0;
  for (auto& kv : ck.tensors()) {
    if (is_ple_offarena(kv.second)) continue;
    const uint32_t dt = kv.second.dtype;
    if (dt == 0) {
      bytes += kv.second.data_size;
      n0++;
    } else if (dt == 8 || dt == 1 || dt == 24) {
      bytes += kv.second.data_size;
      n8 += dt == 8;
      n24 += dt == 24;
    } else if (dt >= 100 && ggd::type_ok((int)dt - ggd::kDtypeBase)) {
      bytes += kv.second.data_size;
      nbytes += kv.second.data_size;
      nn++;
    }
  }
  g_gguf_dense = true;
  g_dense_rowfast = true;
  const char* ple_tag = "; PLE table IQ4_NL";
  if (ple) {
    const Tensor* pt = ck.find("layers.1.ple.ngram_embedding.weight");
    if (pt && pt->dtype == 0) ple_tag = "; PLE table BF16";
    else if (pt && pt->dtype == 12) ple_tag = "; PLE table Q5_0";
    else if (pt && pt->dtype == 13) ple_tag = "; PLE table Q8_0";
  }
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr,
          "gguf dense: %zu tensors from GGUF%s (%d bf16, %d q8g32, %d q6g64, %d native %.2f GiB, "
          "%.2f GiB total, %.1f s)%s\n",
          n, mtp_src ? (g_gguf_mtp_embedded ? " + embedded MTP" : " + MTP sidecar") : "",
          n0, n8, n24, nn, nbytes / 1073741824.0,
          bytes / 1073741824.0, s,
          ple ? ple_tag : g_gguf_ple ? "; PLE table external" : "");
}
// After GpuModel construction: free host copies of large synthetic tensors
// (the device arena has them). Small ones stay: ensure_hcnorm/ensure_norm256
// upload norms lazily from the host record.
static void gguf_dense_release(Checkpoint& ck) {
  if (!g_gguf_dense && !g_gguf_mtp) return;
  size_t f = ck.release_owned([](const Tensor& t) { return t.data_size < ((size_t)1 << 20); });
  fprintf(stderr, "gguf dense: released %.2f GiB of host copies\n", f / 1073741824.0);
#ifdef _WIN32
  // the converted tensors' source pages (read through the shard mappings)
  // are dead too: take them out of the working set (gguf::File::trim_resident)
  size_t t = 0;
  if (g_gguf) t += g_gguf->trim_resident();
  if (g_gguf_mtp) t += g_gguf_mtp->trim_resident();
  if (t) fprintf(stderr, "gguf dense: trimmed mapped shard pages from the working set (%.1f GiB mapped)\n",
                 t / 1073741824.0);
#endif
}

// --- weight arena: copy trunk tensors (except the 47.7 GiB PLE table and the
// tiny u64 config arrays) into one big device allocation at startup ----------
static std::unordered_map<std::string, const uint8_t*> g_devtensor;
static std::unordered_map<const uint8_t*, bool> g_q8_g4_ptrs;

static bool q8_g4_on() {
  static const bool on = [] {
    const char* e = getenv("QWENOX_Q8_G4");
    return !(e && e[0] == '0' && e[1] == 0);
  }();
  return on;
}

static bool q8_g4_eligible(const std::string& name, const Tensor& t) {
  if (t.dtype != 8 || t.ndims < 2) return false;
  const uint64_t cols = t.dims[t.ndims - 1];
  const uint64_t rows = t.numel() / cols;
  if ((rows & 3) || (cols & 127)) return false;
  if (name.find(".mlp.experts.") != std::string::npos) return false;
  if (name.find("embed_tokens") != std::string::npos) return false;
  if (name.find("lm_head") != std::string::npos) return false;
  if (name.find("hyper_connection") != std::string::npos) return false;
  if (name.find("block_inject_weight") != std::string::npos) return false;
  return true;
}

static void q8_g4_repack_arena(const Checkpoint& ck) {
  if (!q8_g4_on()) return;
  size_t max_bytes = 0, tot_bytes = 0;
  struct Item { uint8_t* ptr; uint64_t rows, cols; size_t bytes; };
  std::vector<Item> items;
  for (const auto& kv : ck.tensors()) {
    const Tensor& t = kv.second;
    if (!q8_g4_eligible(kv.first, t)) continue;
    auto it = g_devtensor.find(kv.first);
    if (it == g_devtensor.end()) continue;
    const uint64_t cols = t.dims[t.ndims - 1];
    const uint64_t rows = t.numel() / cols;
    const size_t bytes = (size_t)(rows * cols + rows * (cols >> 5) * 2);
    if (bytes != t.data_size) continue;
    items.push_back({const_cast<uint8_t*>(it->second), rows, cols, bytes});
    if (bytes > max_bytes) max_bytes = bytes;
    tot_bytes += bytes;
  }
  if (items.empty()) return;
  auto t0 = std::chrono::steady_clock::now();
  uint8_t* tmp = nullptr;
  CK(hipMalloc(&tmp, max_bytes));
  for (const auto& it : items) {
    const int8_t* src_q = (const int8_t*)it.ptr;
    const __half* src_s = (const __half*)(it.ptr + it.rows * it.cols);
    q8g32_repack_g4_st(src_q, src_s, tmp, it.rows, it.cols, nullptr);
    CK(hipMemcpyAsync(it.ptr, tmp, it.bytes, hipMemcpyDeviceToDevice, nullptr));
    g_q8_g4_ptrs[it.ptr] = true;
  }
  CK(hipDeviceSynchronize());
  CK(hipFree(tmp));
  const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "q8g32_g4: repacked %zu dense tensors (%.2f GiB, %.1f ms)\n",
          items.size(), tot_bytes / 1073741824.0, ms);
}

// parallel loader: N worker threads memcpy page-cache -> pinned staging -> H2D
static void load_arena(const Checkpoint& ck) {
  // Expert weights (~65 GiB) never enter the arena: they are hipHostRegister'd
  // per tensor and kernels read the host pointers directly (gfx1151 unified
  // memory, 220 GB/s measured, same DRAM as GTT, see tools/tgv2_probe*.cu).
  // Registration is mandatory: direct reads of non-resident pages fault.
  // Per-tensor registration of 65 GiB takes ~2.6 s with no GTT shadow.
  // MoE sparsity (10/512 experts per token) makes the sparse reads cheap, and
  // TG/PP measured at parity with the old all-in-arena form, which is gone.
  // Windows: hipHostRegister 这条直读路不存在（65 GiB pin 进 32 GiB RAM 物理
  // 不可能）；专家与普通张量一样拷贝进 devarena，VRAM 直读（同一片 DRAM）。
  auto is_experts = [](const std::string& n) {
    return n.find(".mlp.experts.") != std::string::npos;
  };
  gguf_experts_open();
  size_t total = 0, xbytes = 0;
#ifndef _WIN32
  struct HgnExpRange { uintptr_t a, b; };
  std::vector<HgnExpRange> exp_rs;
#endif
  for (auto& kv : ck.tensors()) {
    const Tensor& t = kv.second;
    if (is_ple_offarena(t)) continue;  // PLE table / u64 config
    if (t.dtype == 2) continue;  // hgn v2 f16 sidecars: v2_init uploads them as f32
    if (is_gguf_experts(t.name)) continue;  // served from GGUF
#ifndef _WIN32
    if (is_experts(t.name)) {
      const uintptr_t a = (uintptr_t)t.data & ~(uintptr_t)4095;
      const uintptr_t b = ((uintptr_t)t.data + t.data_size + 4095) & ~(uintptr_t)4095;
      exp_rs.push_back({a, b});
      g_devtensor[t.name] = t.data;  // 注册后 host 指针即设备指针,kernel 直读
      xbytes += t.data_size;
      continue;
    }
#endif
    total += (t.data_size + 255) & ~255ull;
  }
#ifndef _WIN32
  if (!exp_rs.empty()) {
    std::sort(exp_rs.begin(), exp_rs.end(),
              [](const HgnExpRange& x, const HgnExpRange& y) { return x.a < y.a; });
    std::vector<HgnExpRange> merged;
    for (const HgnExpRange& r : exp_rs) {
      if (!merged.empty() && r.a < merged.back().b)
        merged.back().b = std::max(merged.back().b, r.b);
      else
        merged.push_back(r);
    }
    for (const HgnExpRange& r : merged) {
      hipError_t re = hipHostRegister((void*)r.a, r.b - r.a, hipHostRegisterMapped);
      if (re != hipSuccess)
        throw std::runtime_error(std::string("hipHostRegister hgn experts: ") +
                                 hipGetErrorString(re));
    }
  }
#endif
  // Windows: GGUF routed experts (trunk + MTP sidecar) are copied into the
  // same arena (no hipHostRegister direct-read path, see above); their
  // GgExperts pointers are re-pointed below.
  std::vector<GgExperts*> ggx_arena;
#ifdef _WIN32
  for (auto& g : g_ggx) ggx_arena.push_back(&g);
  if (gg_mtp_on()) ggx_arena.push_back(&g_ggx_mtp);
  size_t ggbytes = 0;
  for (GgExperts* g : ggx_arena)
    for (const gguf::Tensor* t : g->src) ggbytes += (t->nbytes + 255) & ~255ull;
  total += ggbytes;
  if (ggbytes)
    fprintf(stderr, "weight arena: GGUF experts %.1f GiB copied in\n", ggbytes / 1073741824.0);
#endif
  fprintf(stderr, "weight arena: %.1f GiB (experts direct-read: %.1f GiB)\n",
          total / 1073741824.0, xbytes / 1073741824.0);
  uint8_t* arena = nullptr;
  DALLOC(&arena, total);

  // src = host view (mmap / synthetic). Windows: path + foff = the file range
  // behind src for the unbuffered ReadFile path (os_handle gets retargeted to
  // a dedicated NO_BUFFERING handle below); empty path = host memory
  // (gguf_map synthetic tensors), copied with memcpy.
  struct Job {
    std::string name;
    const uint8_t* src;
    uint8_t* dst;
    size_t size;
    void* os_handle = nullptr;
    uint64_t foff = 0;
    std::string path;
  };
  std::vector<Job> jobs;
  size_t off = 0;
  for (auto& kv : ck.tensors()) {
    const Tensor& t = kv.second;
    if (is_ple_offarena(t)) continue;
    if (t.dtype == 2) continue;
    if (is_gguf_experts(t.name)) continue;
#ifndef _WIN32
    if (is_experts(t.name)) continue;  // 已在上面登记 host 指针
#endif
    Job j{t.name, t.data, arena + off, t.data_size};
    for (auto& mp : ck.mappings())
      if (t.data >= mp.base && t.data < mp.base + mp.len) {
        j.os_handle = mp.os_handle;
        j.foff = (uint64_t)(t.data - mp.base);
        j.path = mp.path;
        break;
      }
    jobs.push_back(j);
    g_devtensor[t.name] = arena + off;
    off += (t.data_size + 255) & ~255ull;
  }
  for (GgExperts* g : ggx_arena) {
    const uint8_t** ptrs[3] = {&g->gate, &g->up, &g->down};
    for (int i = 0; i < 3; i++) {
      const gguf::Tensor* t = g->src[i];
      const gguf::File* f = (g == &g_ggx_mtp && g_gguf_mtp) ? g_gguf_mtp : g_gguf;
      Job j{t->name, t->data, arena + off, (size_t)t->nbytes};
      if (t->shard >= 0) {
        j.os_handle = f->mappings()[t->shard].os_handle;
        j.foff = t->file_off;
        j.path = f->mappings()[t->shard].path;
      }
      jobs.push_back(j);
      *ptrs[i] = arena + off;
      off += (t->nbytes + 255) & ~255ull;
    }
  }
  // big tensors first so stragglers don't serialize at the end
  std::sort(jobs.begin(), jobs.end(),
            [](const Job& a, const Job& b) { return a.size > b.size; });
#ifdef _WIN32
  // Windows: hgn.h / engine/gguf.h 的映射句柄不再带 NO_BUFFERING（该标志会让 NTFS
  // 清空此文件的 Standby 页缓存——纯 PLE 文件如 ngram.hgn 从不进本函数，
  // 由此彻底免于被冲刷）。这里只给真正有直灌任务的文件各开一个专用
  // OVERLAPPED|NO_BUFFERING 句柄，worker join 后统一关闭。
  std::unordered_map<std::string, HANDLE> nb_files;
  for (auto& j : jobs) {
    if (!j.os_handle) continue;
    auto [it, ins] = nb_files.try_emplace(j.path, (HANDLE) nullptr);
    if (ins) {
      HANDLE h = CreateFileA(j.path.c_str(), GENERIC_READ,
                             FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, OPEN_EXISTING,
                             FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, nullptr);
      if (h == INVALID_HANDLE_VALUE)
        throw std::runtime_error("pload: open direct-read handle " + j.path);
      it->second = h;
    }
    j.os_handle = (void*)it->second;
  }
#endif

  const int NW = 4;
  std::atomic<size_t> next{0}, done_bytes{0};
  std::atomic<long long> pload_last{0};
  // 0.5 s cadence: \r on a terminal, one timestamped line per tick in log
  // files (unthrottled \r fragments turn logs into a single blob).
  auto prog_tick = [&] {
    auto nowms = std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::steady_clock::now().time_since_epoch())
                     .count();
    long long prev = pload_last.load();
    if (nowms - prev >= 500 && pload_last.compare_exchange_strong(prev, nowms)) {
      if (isatty(2))
        fprintf(stderr, "\rpload %.1f/%.1f GiB", done_bytes / 1073741824.0,
                total / 1073741824.0);
      else
        fprintf(stderr, "%s pload %.1f/%.1f GiB\n", log_ts(),
                done_bytes / 1073741824.0, total / 1073741824.0);
      fflush(stderr);
    }
  };
#ifdef _WIN32
  // Windows: memcpy 缺页读在主机 RAM 紧张时因 page cache 逐出抖动退化到
  // ~30 MB/s。改用 hgn.h 保持打开的 OVERLAPPED|NO_BUFFERING 句柄直接
  // ReadFile 进 pinned slot（4 线程 x 4 槽 x 16 MiB），再 H2D —— 完全不进
  // page cache，无逐出抖动。扇区对齐：offset/length/buffer 均按 4096。
  constexpr size_t WCHUNK = 16ull << 20;
  constexpr int WSLOTS = 4;
  struct WSlot {
    OVERLAPPED ov{};
    uint8_t* alloc = nullptr;
    uint8_t* buf = nullptr;  // 4096-aligned inside alloc
    bool busy = false;
    uint64_t c0 = 0;         // 该槽本次读的文件起始偏移
  };
  WSlot wslots[NW][WSLOTS];
  hipStream_t st[NW];
  for (int i = 0; i < NW; i++) {
    CK(hipStreamCreate(&st[i]));
    for (auto& s : wslots[i]) {
      s.ov.hEvent = CreateEventA(nullptr, TRUE, FALSE, nullptr);
      CK(hipHostMalloc((void**)&s.alloc, WCHUNK + 4096, hipHostMallocDefault));
      s.buf = (uint8_t*)(((uintptr_t)s.alloc + 4095) & ~(uintptr_t)4095);
    }
  }
  auto wworker = [&](int wid) {
    hip_use_selected_device();
    WSlot* slots = wslots[wid];
    for (;;) {
      size_t ji = next.fetch_add(1);
      if (ji >= jobs.size()) break;
      const Job& j = jobs[ji];
      // 所属映射 -> （句柄， 文件偏移）：预先解析在 Job 里
      HANDLE h = (HANDLE)j.os_handle;
      const uint64_t foff = j.foff;
      if (!h) {
        // 无文件句柄 = 主机内存里的合成张量（gguf_map）：memcpy 进 pinned 槽再 H2D
        WSlot& s = slots[0];
        for (size_t c = 0; c < j.size; c += WCHUNK) {
          const size_t n = std::min(WCHUNK, j.size - c);
          memcpy(s.buf, j.src + c, n);
          CK(hipMemcpyAsync(j.dst + c, s.buf, n, hipMemcpyHostToDevice, st[wid]));
          CK(hipStreamSynchronize(st[wid]));
          done_bytes += n;
          prog_tick();
        }
        continue;
      }
      const uint64_t A = foff & ~4095ull, E = (foff + j.size + 4095) & ~4095ull;
      int si = 0;
      auto drain = [&](WSlot& s) {  // 等完成 + H2D 落在张量区间内的部分
        DWORD got = 0;
        if (!GetOverlappedResult(h, &s.ov, &got, TRUE)) {
          fprintf(stderr, "pload: overlapped read failed on %s: %lu\n",
                  j.name.c_str(), GetLastError());
          abort();
        }
        s.busy = false;
        uint64_t lo = std::max(s.c0, foff),
                 hi = std::min(s.c0 + got, foff + j.size);
        if (hi > lo) {
          CK(hipMemcpyAsync(j.dst + (lo - foff), s.buf + (lo - s.c0), hi - lo,
                            hipMemcpyHostToDevice, st[wid]));
          CK(hipStreamSynchronize(st[wid]));
          done_bytes += hi - lo;
          prog_tick();
        }
      };
      for (uint64_t c = A; c < E; c += WCHUNK) {
        WSlot& s = slots[si];
        si = (si + 1) % WSLOTS;
        if (s.busy) drain(s);
        DWORD len = (DWORD)std::min<uint64_t>(WCHUNK, E - c);
        ResetEvent(s.ov.hEvent);
        s.ov.Offset = (DWORD)(c & 0xffffffffu);
        s.ov.OffsetHigh = (DWORD)(c >> 32);
        s.c0 = c;
        BOOL r = ReadFile(h, s.buf, len, nullptr, &s.ov);
        if (!r) {
          DWORD e = GetLastError();
          if (e == ERROR_HANDLE_EOF) continue;  // 整块在 EOF 之外（未排队，勿 drain）
          if (e != ERROR_IO_PENDING) {
            fprintf(stderr, "pload: ReadFile %s failed: %lu\n", j.name.c_str(), e);
            abort();
          }
        }
        s.busy = true;
      }
      for (int k = 0; k < WSLOTS; k++)
        if (slots[k].busy) drain(slots[k]);
    }
  };
  std::vector<std::thread> ths;
  for (int i = 0; i < NW; i++) ths.emplace_back(wworker, i);
  for (auto& t : ths) t.join();
  CK(hipDeviceSynchronize());
  for (int i = 0; i < NW; i++) {
    for (auto& s : wslots[i]) {
      CK(hipHostFree(s.alloc));
      CloseHandle(s.ov.hEvent);
    }
    CK(hipStreamDestroy(st[i]));
  }
  for (GgExperts* g : ggx_arena)
    for (auto& e : g->expanded)
      if (e) {
        e->storage.reset();
        e->tensor.data = nullptr;  // retain shape and byte counts for diagnostics
      }
  for (auto& kv : nb_files) CloseHandle(kv.second);  // 专用直读句柄，灌完即关
#else
  const size_t STAGE = 64ull << 20;
  uint8_t* stage[NW];
  hipStream_t st[NW];
  for (int i = 0; i < NW; i++) {
    CK(hipHostMalloc(&stage[i], STAGE, hipHostMallocDefault));
    CK(hipStreamCreate(&st[i]));
  }
  auto worker = [&](int wid) {
    hip_use_selected_device();
    for (;;) {
      size_t ji = next.fetch_add(1);
      if (ji >= jobs.size()) break;
      const Job& j = jobs[ji];
      size_t copied = 0;
      while (copied < j.size) {
        size_t n = std::min(STAGE, j.size - copied);
        memcpy(stage[wid], j.src + copied, n);  // faults page cache in
        CK(hipMemcpyAsync(j.dst + copied, stage[wid], n, hipMemcpyHostToDevice,
                          st[wid]));
        CK(hipStreamSynchronize(st[wid]));
        copied += n;
        done_bytes += n;
        prog_tick();
      }
    }
  };
  std::vector<std::thread> ths;
  for (int i = 0; i < NW; i++) ths.emplace_back(worker, i);
  for (auto& t : ths) t.join();
  CK(hipDeviceSynchronize());
  for (int i = 0; i < NW; i++) {
    CK(hipHostFree(stage[i]));
    CK(hipStreamDestroy(st[i]));
  }
#endif
  if (isatty(2)) fprintf(stderr, "\n");
  fprintf(stderr, "%s pload done: %.1f GiB\n", log_ts(), total / 1073741824.0);
  q8_g4_repack_arena(ck);
}

// device pointer for a tensor's data
static const uint8_t* dev_ptr(const Tensor& t) {
  auto it = g_devtensor.find(t.name);
  if (it == g_devtensor.end())
    throw std::runtime_error("tensor not in arena: " + t.name);
  return it->second;
}

// --- device weight view for GEMV dispatch ------------------------------------
#ifndef QWENOX_ENGINE_KERNELS_H
struct WView {
  int dtype;
  const uint8_t* data;  // device pointer
  uint64_t rows, cols, scale_stride;
  // hgn v2 rotated dtypes (16 ht, 23 i4r): input / output sign-scale planes
  // (f32 device copies of the f16 .suh / .svh sidecars), else nullptr.
  const float* suh = nullptr;
  const float* svh = nullptr;
};
#endif  // QWENOX_ENGINE_KERNELS_H

// --- hgn v2 host side ---------------------------------------------------------
// v1 / v2 is decided per tensor by its own dtype (16 / 23 / 24 exist only in
// v2), so one engine binary serves both and mixed files need no flag.
struct V2Rot {
  const float* suh = nullptr;
  const float* svh = nullptr;
};
static std::unordered_map<std::string, V2Rot> g_v2rot;  // weight name -> planes
static float* g_i4r_cb = nullptr;   // linear codebook -8..7 for the q4cp-style kernels
#ifdef QWENOX_SPLIT_TU
float* g_ht_zs = nullptr;    // split-K partial z, zero between launches
int* g_ht_cnt = nullptr;     // split-K per-tile-row arrival counters
#else
static float* g_ht_zs = nullptr;    // split-K partial z, zero between launches
static int* g_ht_cnt = nullptr;     // split-K per-tile-row arrival counters
static constexpr size_t kHtZs = 16ull << 20;  // split-K slots: ks * P * O floats
#endif
static bool g_hgn_v2 = false;

static float f16_to_f32_host(uint16_t h) {
  const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
  uint32_t u;
  if (e == 0) {
    if (!m) {
      u = s;
    } else {  // subnormal
      int k = -1;
      uint32_t mm = m;
      do { k++; mm <<= 1; } while (!(mm & 1024));
      u = s | ((uint32_t)(127 - 15 - k) << 23) | ((mm & 1023) << 13);
    }
  } else if (e == 31) {
    u = s | 0x7f800000u | (m << 13);
  } else {
    u = s | ((e + 127 - 15) << 23) | (m << 13);
  }
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// Upload every rotated weight's planes once (f16 -> f32), build the i4r
// codebook and split-K scratch. No-op on v1 checkpoints. Call after load_arena.
float* g_q6g_part = nullptr;  // q6g64 split-K partials [16][8][2048]
extern float* g_q8w_part;
static constexpr size_t kQ8wPartAlloc = (size_t)4 << 20;  // floats (== kQ8wPartFloats)
static void v2_init(const Checkpoint& ck) {
  if (!g_q6g_part) CK(hipMalloc(&g_q6g_part, (size_t)16 * 8 * 2048 * 4));
  // q8g32 WMMA split-K partials (k_q8g32_wmma); before any graph capture
  if (!g_q8w_part) CK(hipMalloc(&g_q8w_part, kQ8wPartAlloc * 4));
  std::unordered_map<std::string, const float*> up;  // sidecar name -> f32 copy
  auto sidecar = [&](const std::string& n, uint64_t want) -> const float* {
    auto it = up.find(n);
    if (it != up.end()) return it->second;
    const Tensor* t = ck.find(n);
    if (!t) return nullptr;
    if (t->dtype != 2 || t->numel() != want)
      throw std::runtime_error("hgn v2: bad sidecar " + n);
    std::vector<float> h(want);
    const uint16_t* src = (const uint16_t*)t->data;
    for (uint64_t i = 0; i < want; i++) h[i] = f16_to_f32_host(src[i]);
    float* d = nullptr;
    CK(hipMalloc(&d, want * 4));
    CK(hipMemcpy(d, h.data(), want * 4, hipMemcpyHostToDevice));
    return up[n] = d;
  };
  int n16 = 0, n16_exp = 0, n23 = 0, n24 = 0, n26 = 0, n27 = 0, n27_exp = 0;
  for (auto& kv : ck.tensors()) {
    const Tensor& t = kv.second;
    if (t.dtype == 24) n24++;
    if (!is_ht_dtype(t.dtype) && t.dtype != 23) continue;
    const uint64_t K = t.dims[t.ndims - 1], O = t.dims[t.ndims - 2];
    const uint64_t E = (is_ht_dtype(t.dtype) && t.ndims == 3) ? t.dims[0] : 1;
    if (K % 128 || O % 128)
      throw std::runtime_error("hgn v2: " + t.name + " off the 128 grid");
    std::string base = t.name;
    const std::string sfx = ".weight";
    if (base.size() > sfx.size() && base.compare(base.size() - sfx.size(), sfx.size(), sfx) == 0)
      base.resize(base.size() - sfx.size());
    V2Rot r;
    r.suh = sidecar(base + ".suh", E * K);
    if (!r.suh) {  // experts.gate_up_proj: input plane shared as experts.su
      const size_t dot = base.rfind('.');
      if (dot != std::string::npos) r.suh = sidecar(base.substr(0, dot) + ".su", K);
    }
    r.svh = sidecar(base + ".svh", E * O);
    if (!r.suh || !r.svh) throw std::runtime_error("hgn v2: missing .suh/.svh for " + t.name);
    g_v2rot[t.name] = r;
    if (t.dtype == 16) {
      if (t.ndims == 3) n16_exp++;
      else n16++;
    } else if (t.dtype == 27) {
      if (t.ndims == 3) n27_exp++;
      else n27++;
    } else if (t.dtype == 23) n23++;
    else n26++;
  }
  if (!n16 && !n16_exp && !n23 && !n24 && !n26 && !n27 && !n27_exp) return;
  g_hgn_v2 = true;
  const float cb[16] = {-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7};
  CK(hipMalloc(&g_i4r_cb, sizeof cb));
  CK(hipMemcpy(g_i4r_cb, cb, sizeof cb, hipMemcpyHostToDevice));
  CK(hipMalloc(&g_ht_zs, kHtZs * 4));
  CK(hipMemset(g_ht_zs, 0, kHtZs * 4));
  CK(hipMalloc(&g_ht_cnt, 4096 * 4));
  CK(hipMemset(g_ht_cnt, 0, 4096 * 4));
  fprintf(stderr,
          "hgn v2: %d ht dense, %d ht experts, %d ht4 dense, %d ht4 experts, %d i4r experts, "
          "%d ht4r, %d q6g64 HC, %zu sidecars (f32)\n",
          n16, n16_exp, n27, n27_exp, n23, n26, n24, up.size());
}

static WView wview(const Tensor& t) {
  WView w;
  w.dtype = t.dtype;
  w.data = dev_ptr(t);
  if (w.dtype == 8 && !g_q8_g4_ptrs.empty() && g_q8_g4_ptrs.find(w.data) != g_q8_g4_ptrs.end())
    w.dtype = 25;
  w.cols = t.dims[t.ndims - 1];
  w.rows = t.numel() / w.cols;
  if (t.dtype == 5) {
    uint64_t codes_bytes = w.rows * w.cols / 2;
    w.scale_stride = ((w.cols / 32 * 2) + 15) & ~15ull;
    (void)codes_bytes;
  } else if (t.dtype == 23) {
    w.scale_stride = w.cols / 128 * 2;  // unpadded f16 per 128 cols
  } else if (t.dtype == 24) {
    w.scale_stride = q6g64_stride(w.cols);  // full interleaved row stride
  } else if ((t.dtype == 16 || t.dtype == 27) && t.ndims == 3) {
    // Halogen v2 / 0.22+ 3D trellis experts: 3-bit L3 (6144 B/tile) vs 4-bit L4 (8192 B/tile).
    w.scale_stride = (t.data_size == t.numel() * 3 / 8) ? 3 : 4;
  } else {
    w.scale_stride = 0;
  }
  if (is_ht_dtype(t.dtype) || t.dtype == 23) {
    auto it = g_v2rot.find(t.name);
    if (it == g_v2rot.end()) throw std::runtime_error("hgn v2: planes not loaded for " + t.name);
    w.suh = it->second.suh;
    w.svh = it->second.svh;
  }
  return w;
}

// ht GEMV for P rows: x row p at x + p*xs (f32 or bf16), y row p at y + p*ys.
// row_off must sit on the 128 grid (codes are tiled by 128 rows).
#ifndef QWENOX_SPLIT_TU
template <int P>
static void ht_gemv_p(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                      uint64_t ys, uint64_t row_off, uint64_t nrows) {
  if (row_off % 128) throw std::runtime_error("ht gemv: row_off off the 128 grid");
  const int K = (int)w.cols, ntx = K / 128;
  const int nty = (int)((nrows + 127) / 128);
  const uint8_t* codes = w.data + (row_off / 128) * (uint64_t)ntx * 8192;
  const float* svh = w.svh + row_off;
  // Split K only up to ~80 blocks (2 per CU): more splits cost more in atomics
  // than they win (microbench 10240x2048 / 2048x4096). LDS holds tpc tiles
  // of rotated x per pass (<= 24 tile-rows) or the 8 wave partials.
  const int max_ks = std::max(1, ntx / 4);
  int ks = std::max(1, std::min(80 / nty, max_ks));
  // QWENOX_HT_KS_CAP (experiment, default off): clamp the split-K count. Note
  // ks participates in the FP reduction bracketing, so capping ks changes
  // results by ulps -- not bit-exact vs the default rule.
  static const int ks_cap =
      getenv("QWENOX_HT_KS_CAP") ? atoi(getenv("QWENOX_HT_KS_CAP")) : 0;
  if (ks_cap > 0 && ks > ks_cap) ks = ks_cap;
  // deterministic split-K needs ks separate slots: shrink ks to fit
  while (ks > 1 && (size_t)ks * P * nty * 128 > kHtZs) ks = (ks + 1) / 2;
  const int tpb = (ntx + ks - 1) / ks;
  ks = (ntx + tpb - 1) / tpb;
  const bool fdot = (P >= 2 && (w.dtype == 26 || w.dtype == 27));
  const int tpc = std::min(tpb, std::max(1, (fdot ? 48 : 24) / P));
  if (ks > 1 && ((size_t)ks * P * nty * 128 > kHtZs || nty > 4096))
    throw std::runtime_error("ht gemv: split-K scratch too small");
  const size_t lds =
      std::max((size_t)P * tpc * 128 * (fdot ? 2 : 4), (size_t)8 * P * 128 * 4);
  const dim3 grid((unsigned)nty, (unsigned)ks);
#define QWENOX_RUN_HTG_ST(HM)                                                                        \
  do {                                                                                               \
    if (xbf16)                                                                                       \
      k_ht_gemv<P, uint16_t, HM><<<grid, 256, lds, g_str>>>(codes, w.suh, svh, (const uint16_t*)x,   \
                                                            xs, y, ys, nty * 128, K, (int)nrows,     \
                                                            tpb, tpc, g_ht_zs, g_ht_cnt);            \
    else                                                                                             \
      k_ht_gemv<P, float, HM><<<grid, 256, lds, g_str>>>(codes, w.suh, svh, (const float*)x, xs, y,  \
                                                         ys, nty * 128, K, (int)nrows, tpb, tpc,     \
                                                         g_ht_zs, g_ht_cnt);                         \
  } while (0)
  if (w.dtype == 26) QWENOX_RUN_HTG_ST(1);
  else if (w.dtype == 27) QWENOX_RUN_HTG_ST(2);
  else QWENOX_RUN_HTG_ST(0);
#undef QWENOX_RUN_HTG_ST
}
#endif  // !QWENOX_SPLIT_TU
static bool ht_gemv(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                    uint64_t ys, int P, uint64_t row_off, uint64_t nrows) {
#ifdef QWENOX_SPLIT_TU
  return ht_gemv_st(w, x, xbf16, xs, y, ys, P, row_off, nrows, g_str);
#else
  switch (P) {
#define QWENOX_HTG(PP) \
  case PP: ht_gemv_p<PP>(w, x, xbf16, xs, y, ys, row_off, nrows); return true;
    QWENOX_HTG(1) QWENOX_HTG(2) QWENOX_HTG(3) QWENOX_HTG(4)
    QWENOX_HTG(5) QWENOX_HTG(6) QWENOX_HTG(7) QWENOX_HTG(8)
#undef QWENOX_HTG
    default:
      return false;
  }
#endif
}
static bool ht_gemv_multi(const WView* ws, float* const* ys, int nm, const float* x) {
#ifdef QWENOX_SPLIT_TU
  return ht_gemv_multi_st(ws, ys, nm, x, g_str);
#else
  if (nm < 2 || nm > 4 || (((uintptr_t)x) & 15)) return false;
  const int dt = ws[0].dtype;
  if (!is_ht_dtype(dt)) return false;
  const uint64_t K64 = ws[0].cols;
  if (K64 == 0 || (K64 & 127)) return false;
  const int K = (int)K64, ntx = K / 128;
  static const int ks_cap =
      getenv("QWENOX_HT_KS_CAP") ? atoi(getenv("QWENOX_HT_KS_CAP")) : 0;
  int sum_nty = 0;
  for (int i = 0; i < nm; i++) {
    const WView& w = ws[i];
    if (w.dtype != dt || w.cols != K64 || w.rows == 0) return false;
    sum_nty += (int)((w.rows + 127) / 128);
  }
  const int max_ks = std::max(1, ntx / 4);
  int batch_ks = std::max(1, std::min(80 / sum_nty, max_ks));
  if (ks_cap > 0 && batch_ks > ks_cap) batch_ks = ks_cap;
  HtGemvBatch B{};
  B.nm = nm;
  B.K = K;
  size_t zs_off = 0, cnt_off = 0;
  int total_blocks = 0, max_tpc = 1;
  for (int i = 0; i < nm; i++) {
    const WView& w = ws[i];
    const int nty = (int)((w.rows + 127) / 128);
    int ks = batch_ks;
    while (ks > 1 && (zs_off + (size_t)ks * nty * 128 > kHtZs || cnt_off + nty > 4096))
      ks = (ks + 1) / 2;
    const int tpb = (ntx + ks - 1) / ks;
    ks = (ntx + tpb - 1) / tpb;
    if (ks > 1 && (zs_off + (size_t)ks * nty * 128 > kHtZs || cnt_off + nty > 4096)) return false;
    const int tpc = std::min(tpb, 24);
    HtGemvDesc& d = B.m[i];
    d.codes = w.data;
    d.suh = w.suh;
    d.svh = w.svh;
    d.y = ys[i];
    d.zs = (ks > 1) ? (g_ht_zs + zs_off) : nullptr;
    d.cnt = (ks > 1) ? (g_ht_cnt + cnt_off) : nullptr;
    d.nty = nty;
    d.ks = ks;
    d.O = nty * 128;
    d.nrows = (int)w.rows;
    d.tpb = tpb;
    d.tpc = tpc;
    d.b0 = total_blocks;
    if (ks > 1) {
      zs_off += (size_t)ks * nty * 128;
      cnt_off += nty;
    }
    total_blocks += nty * ks;
    if (tpc > max_tpc) max_tpc = tpc;
  }
  const size_t lds = (size_t)std::max(max_tpc, 8) * 128 * 4;
  if (dt == 26)
    k_ht_gemv_multi<1><<<(unsigned)total_blocks, 256, lds, g_str>>>(x, B);
  else if (dt == 27)
    k_ht_gemv_multi<2><<<(unsigned)total_blocks, 256, lds, g_str>>>(x, B);
  else
    k_ht_gemv_multi<0><<<(unsigned)total_blocks, 256, lds, g_str>>>(x, B);
  return true;
#endif
}
static bool ht_gemv_multi_p(const WView* ws, float* const* ys, int nm, const float* x, int P) {
#ifdef QWENOX_SPLIT_TU
  return ht_gemv_multi_p_st(ws, ys, nm, x, P, g_str);
#else
  if (P == 1) return ht_gemv_multi(ws, ys, nm, x);
  if (P < 2 || P > 4 || nm < 2 || nm > 4 || (((uintptr_t)x) & 15)) return false;
  const int dt = ws[0].dtype;
  if (!is_ht_dtype(dt)) return false;
  const uint64_t K64 = ws[0].cols;
  if (K64 == 0 || (K64 & 127)) return false;
  const int K = (int)K64, ntx = K / 128;
  static const int ks_cap =
      getenv("QWENOX_HT_KS_CAP") ? atoi(getenv("QWENOX_HT_KS_CAP")) : 0;
  int sum_nty = 0;
  for (int i = 0; i < nm; i++) {
    const WView& w = ws[i];
    if (w.dtype != dt || w.cols != K64 || w.rows == 0 || (((uintptr_t)ys[i]) & 15)) return false;
    sum_nty += (int)((w.rows + 127) / 128);
  }
  const bool fdot = (dt == 26 || dt == 27);
  const int max_ks = std::max(1, ntx / 4);
  int batch_ks = std::max(1, std::min(80 / sum_nty, max_ks));
  if (ks_cap > 0 && batch_ks > ks_cap) batch_ks = ks_cap;
  HtGemvBatch B{};
  B.nm = nm;
  B.K = K;
  size_t zs_off = 0, cnt_off = 0;
  int total_blocks = 0, max_tpc = 1;
  for (int i = 0; i < nm; i++) {
    const WView& w = ws[i];
    const int nty = (int)((w.rows + 127) / 128);
    int ks = batch_ks;
    while (ks > 1 &&
           (zs_off + (size_t)ks * P * nty * 128 > kHtZs || cnt_off + nty > 4096))
      ks = (ks + 1) / 2;
    const int tpb = (ntx + ks - 1) / ks;
    ks = (ntx + tpb - 1) / tpb;
    if (ks > 1 &&
        (zs_off + (size_t)ks * P * nty * 128 > kHtZs || cnt_off + nty > 4096))
      return false;
    const int tpc = std::min(tpb, std::max(1, (fdot ? 48 : 24) / P));
    HtGemvDesc& d = B.m[i];
    d.codes = w.data;
    d.suh = w.suh;
    d.svh = w.svh;
    d.y = ys[i];
    d.zs = (ks > 1) ? (g_ht_zs + zs_off) : nullptr;
    d.cnt = (ks > 1) ? (g_ht_cnt + cnt_off) : nullptr;
    d.nty = nty;
    d.ks = ks;
    d.O = nty * 128;
    d.nrows = (int)w.rows;
    d.tpb = tpb;
    d.tpc = tpc;
    d.b0 = total_blocks;
    if (ks > 1) {
      zs_off += (size_t)ks * P * nty * 128;
      cnt_off += nty;
    }
    total_blocks += nty * ks;
    if (tpc > max_tpc) max_tpc = tpc;
  }
  const size_t lds =
      std::max((size_t)P * max_tpc * 128 * (fdot ? 2 : 4), (size_t)8 * P * 128 * 4);
#define QWENOX_RUN_HTMP_ST(PP)                                                      \
  do {                                                                              \
    if (dt == 26)                                                                   \
      k_ht_gemv_multi_p<PP, 1><<<(unsigned)total_blocks, 256, lds, g_str>>>(x, B); \
    else if (dt == 27)                                                              \
      k_ht_gemv_multi_p<PP, 2><<<(unsigned)total_blocks, 256, lds, g_str>>>(x, B); \
    else                                                                            \
      k_ht_gemv_multi_p<PP, 0><<<(unsigned)total_blocks, 256, lds, g_str>>>(x, B); \
  } while (0)
  if (P == 2) QWENOX_RUN_HTMP_ST(2);
  else if (P == 3) QWENOX_RUN_HTMP_ST(3);
  else QWENOX_RUN_HTMP_ST(4);
#undef QWENOX_RUN_HTMP_ST
  return true;
#endif
}

static bool dense_wmma_on();
static bool dense_wmma_p1_on();

// --- dense WMMA ht GEMV (k_ht_wmma), row-invariant for P = 1..48 ------------
// Split-K count from the shape only (never from P): the K slicing and the kz
// summation order are part of every row's numerics, so they must not change
// with the batch. Scratch is sized for the largest P (48).
#ifndef QWENOX_SPLIT_TU
static constexpr int kHtWmmaMaxP = 48;
static int ht_wmma_blocks() {
  static const int v = [] {
    const char* e = getenv("QWENOX_HT_WMMA_BLOCKS");
    return e && *e ? std::max(1, atoi(e)) : 80;
  }();
  return v;
}
static void ht_wmma_split(int ntx, int nty, int& ks, int& tpb) {
  ks = std::max(1, std::min((ht_wmma_blocks() + nty - 1) / nty, ntx));
  while (ks > 1 && (size_t)ks * kHtWmmaMaxP * nty * 128 > kHtZs) ks = (ks + 1) / 2;
  tpb = (ntx + ks - 1) / ks;
  ks = (ntx + tpb - 1) / tpb;
}
template <int NPT>
static void ht_wmma_p(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                      uint64_t ys, int P, uint64_t row_off, uint64_t nrows) {
  if (row_off % 128) throw std::runtime_error("ht wmma: row_off off the 128 grid");
  const int K = (int)w.cols, ntx = K / 128;
  const int nty = (int)((nrows + 127) / 128);
  const uint8_t* codes = w.data + (row_off / 128) * (uint64_t)ntx * 8192;
  const float* svh = w.svh + row_off;
  int ks, tpb;
  ht_wmma_split(ntx, nty, ks, tpb);
  if (ks > 1 && ((size_t)ks * P * nty * 128 > kHtZs || nty > 4096))
    throw std::runtime_error("ht wmma: split-K scratch too small");
  // x^ chunk: <= ~QWENOX_HT_WMMA_LDS_KB of f16 for the P live rows per pass
  // (staging only, no effect on numerics): P=1 holds the whole K slice, one
  // rotate + barrier per block like k_ht_gemv.
  static const int ldskb = [] {
    const char* e = getenv("QWENOX_HT_WMMA_LDS_KB");
    return e && *e ? std::max(4, atoi(e)) : 24;
  }();
  const int tpc = std::max(1, std::min(tpb, ldskb * 1024 / (P * 128 * 2)));
  const size_t lds = std::max((size_t)P * (tpc * 128 + 8) * 2, (size_t)P * 128 * 4);
  const dim3 grid((unsigned)nty, (unsigned)ks);
#define QWENOX_RUN_HTW_ST(HM)                                                                        \
  do {                                                                                               \
    if (xbf16)                                                                                       \
      k_ht_wmma<NPT, uint16_t, HM><<<grid, 256, lds, g_str>>>(codes, w.suh, svh, (const uint16_t*)x, \
                                                              xs, y, ys, nty * 128, K, (int)nrows,   \
                                                              tpb, tpc, P, g_ht_zs, g_ht_cnt);       \
    else                                                                                             \
      k_ht_wmma<NPT, float, HM><<<grid, 256, lds, g_str>>>(codes, w.suh, svh, (const float*)x, xs,   \
                                                           y, ys, nty * 128, K, (int)nrows, tpb,     \
                                                           tpc, P, g_ht_zs, g_ht_cnt);               \
  } while (0)
  if (w.dtype == 26) QWENOX_RUN_HTW_ST(1);
  else if (w.dtype == 27) QWENOX_RUN_HTW_ST(2);
  else QWENOX_RUN_HTW_ST(0);
#undef QWENOX_RUN_HTW_ST
}
#endif  // !QWENOX_SPLIT_TU
// QWENOX_DENSE_WMMA (default on; =0 restores the fp32 k_ht_gemv path): every
// v2 ht GEMV of P <= 48 rows (decode gemv, draft, spec verify, batched verify,
// small prefill chunks) runs k_ht_wmma instead of the fp32 k_ht_gemv. One
// row-invariant kernel for all P keeps concurrent == single-run bit for bit;
// numerics differ from the fp32 path (x^ -> f16). KLD 10-12 (Linux, v2,
// BF16 ref ctx512x64, QWENOX_PREFILL_CHUNK=24): off 0.107830 -> on 0.106627,
// top-1 88.96 -> 89.03 %.
static bool dense_wmma_on() {
  static const bool v = [] {
    const char* e = getenv("QWENOX_DENSE_WMMA");
    const bool on = !(e && e[0] == '0' && e[1] == 0);
    if (on) fprintf(stderr, "dense wmma: v2 ht GEMV P<=%d on k_ht_wmma (QWENOX_DENSE_WMMA)\n", 48);
    return on;
  }();
  return v;
}
// QWENOX_DENSE_WMMA_HC=0: keep the q6g64 HC projections on the fp32 path while
// dense WMMA is on (A/B; default follows QWENOX_DENSE_WMMA).
static bool dense_wmma_hc_on() {
  static const bool v = [] {
    const char* e = getenv("QWENOX_DENSE_WMMA_HC");
    const bool on = dense_wmma_on() && !(e && e[0] == '0' && e[1] == 0);
    if (on) fprintf(stderr, "dense wmma: q6g64 HC GEMV P<=48 on k_q6g64_wmma\n");
    return on;
  }();
  return v;
}
// QWENOX_DENSE_WMMA_P1=1: use the WMMA dense kernels for the P = 1 decode step
// too (pre-11-20 behaviour). Default off -- see the comment at the dtype 16
// branch of gemv(). Only affects P = 1; verify rows are unchanged either way.
static bool dense_wmma_p1_on() {
  static const bool v = [] {
    const char* e = getenv("QWENOX_DENSE_WMMA_P1");
    return e && !(e[0] == '0' && e[1] == 0);
  }();
  return v;
}
// Pair launch: two ht weights with the same K reading the same x (shared
// expert gate + up) in one k_ht_wmma grid; split-K from the combined shape.
// Row-invariant like ht_wmma (shape-only config), but NOT bit-identical to two
// separate ht_wmma launches (ks differs) -- callers use it for every P.
static bool ht_wmma_pair(const WView& a, const WView& b, const void* x, bool xbf16, uint64_t xs,
                         float* ya, float* yb, uint64_t ys, int P, uint64_t ys2 = 0) {
#ifdef QWENOX_SPLIT_TU
  return ht_wmma_pair_st(a, b, x, xbf16, xs, ya, yb, ys, P, g_str, ys2);
#else
  const bool ok_dt = a.dtype == b.dtype && is_ht_dtype(a.dtype);
  if (P < 1 || P > kHtWmmaMaxP || !ok_dt || a.cols != b.cols)
    return false;
  if (a.rows % 128 || b.rows % 128) return false;
  if (((uintptr_t)x | (uintptr_t)ya | (uintptr_t)yb) & 15) return false;
  const int K = (int)a.cols, ntx = K / 128;
  const int na = (int)(a.rows / 128), nb = (int)(b.rows / 128), nty = na + nb;
  int ks, tpb;
  ht_wmma_split(ntx, nty, ks, tpb);
  if (ks > 1 && ((size_t)ks * P * nty * 128 > kHtZs || nty > 4096)) return false;
  static const int ldskb = [] {
    const char* e = getenv("QWENOX_HT_WMMA_LDS_KB");
    return e && *e ? std::max(4, atoi(e)) : 24;
  }();
  const int tpc = std::max(1, std::min(tpb, ldskb * 1024 / (P * 128 * 2)));
  const size_t lds = std::max((size_t)P * (tpc * 128 + 8) * 2, (size_t)P * 128 * 4);
  const dim3 grid((unsigned)nty, (unsigned)ks);
#define QWENOX_HTP_M(NPT, HM)                                                                 \
  do {                                                                                        \
    if (xbf16)                                                                                \
      k_ht_wmma<NPT, uint16_t, HM><<<grid, 256, lds, g_str>>>(                                \
          a.data, a.suh, a.svh, (const uint16_t*)x, xs, ya, ys, nty * 128, K, (int)a.rows,    \
          tpb, tpc, P, g_ht_zs, g_ht_cnt, na, b.data, b.suh, b.svh, yb, (int)b.rows, ys2);    \
    else                                                                                      \
      k_ht_wmma<NPT, float, HM><<<grid, 256, lds, g_str>>>(                                   \
          a.data, a.suh, a.svh, (const float*)x, xs, ya, ys, nty * 128, K, (int)a.rows,       \
          tpb, tpc, P, g_ht_zs, g_ht_cnt, na, b.data, b.suh, b.svh, yb, (int)b.rows, ys2);    \
  } while (0)
#define QWENOX_HTP(NPT)                           \
  do {                                            \
    if (a.dtype == 26) QWENOX_HTP_M(NPT, 1);      \
    else if (a.dtype == 27) QWENOX_HTP_M(NPT, 2); \
    else QWENOX_HTP_M(NPT, 0);                    \
  } while (0)
  if (P <= 16) QWENOX_HTP(1);
  else if (P <= 32) QWENOX_HTP(2);
  else QWENOX_HTP(3);
#undef QWENOX_HTP
#undef QWENOX_HTP_M
  return true;
#endif
}
static bool ht_wmma(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                    uint64_t ys, int P, uint64_t row_off, uint64_t nrows) {
#ifdef QWENOX_SPLIT_TU
  return ht_wmma_st(w, x, xbf16, xs, y, ys, P, row_off, nrows, g_str);
#else
  if (P < 1 || P > kHtWmmaMaxP) return false;
  if (P <= 16) ht_wmma_p<1>(w, x, xbf16, xs, y, ys, P, row_off, nrows);
  else if (P <= 32) ht_wmma_p<2>(w, x, xbf16, xs, y, ys, P, row_off, nrows);
  else ht_wmma_p<3>(w, x, xbf16, xs, y, ys, P, row_off, nrows);
  return true;
#endif
}

// q6g64 GEMV for P rows (same x / y conventions); x 16 B aligned.
#ifndef QWENOX_SPLIT_TU
template <int P>
static void q6g64_gemv_p(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                         uint64_t ys, uint64_t row_off, uint64_t nrows) {
  const uint8_t* wq = w.data + row_off * w.scale_stride;
  const int R = (int)nrows, C = (int)w.cols, st = (int)w.scale_stride;
  if (C < 1024) {
    const unsigned blocks = (unsigned)((R + 31) / 32);
    if (xbf16)
      k_q6g64_gemv<P, uint16_t, 8><<<blocks, 256, 0, g_str>>>(wq, (const uint16_t*)x, xs, y, ys,
                                                              R, C, st);
    else
      k_q6g64_gemv<P, float, 8><<<blocks, 256, 0, g_str>>>(wq, (const float*)x, xs, y, ys, R,
                                                           C, st);
  } else if (C >= 4096 && R <= 2048 && [] {
               const char* e = getenv("QWENOX_Q6G_SPLITK");
               return !(e && e[0] == '0' && e[1] == 0);
             }()) {
    // aggr 10-05: split-K for long-K small-R (HC mix-down 320x10240).
    // D2-S1b: 门控不再带 P>=2——LPR=32 与 split-K 的归约树不同，P=1 走
    // LPR=32 会让同一行在 decode(P=1) 与 verify(P>=2) 间换 bits（ktest
    // ri_q6g64_320x10240/4x10240 实测 P1 vs P2..24 全部分叉）。行不变性
    // 要求 kernel 选择只是形状的函数；代价是 P=1 放弃 LPR=32（历史实测
    // decode -1.7% 的由来），split-K 在 P=1 略慢但逐位一致。
    // fixed-size scratch, allocated on first use before any graph capture
    // (q6g64_splitk_init from v2_init); C <= 32768 -> ns <= 16.
    const int ng = C >> 6, gps = 32;
    const int ns = (ng + gps - 1) / gps;
    if (!g_q6g_part || ns > 16) {
      fprintf(stderr, "q6g64 split-K scratch missing (ns=%d)\n", ns);
      abort();
    }
    float* const part = g_q6g_part;
    const dim3 grid((unsigned)((R + 7) / 8), (unsigned)ns);
    if (xbf16)
      k_q6g64_gemv_sk<P, uint16_t><<<grid, 256, 0, g_str>>>(wq, (const uint16_t*)x, xs, part, R,
                                                           C, st, gps);
    else
      k_q6g64_gemv_sk<P, float><<<grid, 256, 0, g_str>>>(wq, (const float*)x, xs, part, R, C,
                                                        st, gps);
    k_q6g64_skred<P><<<(unsigned)((P * R + 255) / 256), 256, 0, g_str>>>(part, y, ys, R, ns);
  } else if (C < 4096 && R >= 640 && [] {
               // opt-in only (=1): row-invariant (bit-identical per row)
               // 2-rows/warp prefetch variant, +4-10% on the mid-size shapes in
               // the standalone bench but in-situ neutral (30.85 -> 31.15 ms
               // GPU, within run noise, gfx1151 2026-11-27) — the decode loop
               // is DRAM-stream bound, not GEMV-instruction bound.
               const char* e = getenv("QWENOX_Q6G_R2");
               return e && !(e[0] == '0' && e[1] == 0);
             }()) {
    const unsigned blocks = (unsigned)((R + 15) / 16);
    if (xbf16)
      k_q6g64_gemv_r2<P, uint16_t><<<blocks, 256, 0, g_str>>>(wq, (const uint16_t*)x, xs, y, ys,
                                                              R, C, st);
    else
      k_q6g64_gemv_r2<P, float><<<blocks, 256, 0, g_str>>>(wq, (const float*)x, xs, y, ys, R, C,
                                                           st);
  } else if (C >= 8192 && [] {
               // opt-in only: measured slower (P=7 21.4 -> 28.3 ms, 10-05)
               const char* e = getenv("QWENOX_Q6G_ROW256");
               return e && !(e[0] == '0' && e[1] == 0);
             }()) {
    // aggr 10-05: one row per 256-lane block (see k_q6g64_gemv LPR=256)
    const unsigned blocks = (unsigned)R;
    if (xbf16)
      k_q6g64_gemv<P, uint16_t, 256><<<blocks, 256, 0, g_str>>>(wq, (const uint16_t*)x, xs, y,
                                                                ys, R, C, st);
    else
      k_q6g64_gemv<P, float, 256><<<blocks, 256, 0, g_str>>>(wq, (const float*)x, xs, y, ys, R,
                                                             C, st);
  } else {
    const unsigned blocks = (unsigned)((R + 7) / 8);
    if (xbf16)
      k_q6g64_gemv<P, uint16_t, 32><<<blocks, 256, 0, g_str>>>(wq, (const uint16_t*)x, xs, y,
                                                               ys, R, C, st);
    else
      k_q6g64_gemv<P, float, 32><<<blocks, 256, 0, g_str>>>(wq, (const float*)x, xs, y, ys, R,
                                                            C, st);
  }
}
#endif  // !QWENOX_SPLIT_TU
static bool q6g64_gemv(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                       uint64_t ys, int P, uint64_t row_off, uint64_t nrows) {
#ifdef QWENOX_SPLIT_TU
  return q6g64_gemv_st(w, x, xbf16, xs, y, ys, P, row_off, nrows, g_str);
#else
  if (w.cols % 64) return false;
  switch (P) {
#define QWENOX_Q6G(PP) \
  case PP: q6g64_gemv_p<PP>(w, x, xbf16, xs, y, ys, row_off, nrows); return true;
    QWENOX_Q6G(1) QWENOX_Q6G(2) QWENOX_Q6G(3) QWENOX_Q6G(4)
    QWENOX_Q6G(5) QWENOX_Q6G(6) QWENOX_Q6G(7) QWENOX_Q6G(8)
#undef QWENOX_Q6G
    default:
      return false;
  }
#endif
}

// --- dense WMMA q6g64 GEMV (k_q6g64_wmma), row-invariant for P = 1..48 ------
// Config from the shape only:
// - short K (C <= 1024, HC mix-up 10240x320): RW row tiles x KW group lanes
//   per block (QWENOX_Q6W_SK, default 4x2), no split;
// - long K (HC mix-down 320x10240): 8 waves across groups, ns K slices for
//   ~QWENOX_Q6W_BLOCKS (40) blocks.
// Sweep (logs/dw_q6_sweep.log, 10-12): 4x2 / 40 blocks best at P=5 and P=40.
// Shapes off the grid (R % 16, e.g. the 4-row inject) return false -> the
// caller's old path (still a function of the shape only).
static bool q6g64_wmma(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                       uint64_t ys, int P, uint64_t row_off, uint64_t nrows) {
#ifdef QWENOX_SPLIT_TU
  return q6g64_wmma_st(w, x, xbf16, xs, y, ys, P, row_off, nrows, g_str);
#else
  if (P < 1 || P > 48) return false;
  const int R = (int)nrows, C = (int)w.cols, st = (int)w.scale_stride;
  if (C % 64 || R % 16) return false;
  const int ng = C / 64;
  const bool shortk = C <= 1024;
  // short-K wave layout RW x KW (QWENOX_Q6W_SK = 8 -> 8x1, 4 -> 4x2, 2 -> 2x4)
  static const int skrw = [] {
    const char* e = getenv("QWENOX_Q6W_SK");
    const int v = e && *e ? atoi(e) : 4;
    return (v == 8 || v == 4 || v == 2) ? v : 4;
  }();
  const int rw = shortk ? skrw : 1;
  if (R % (16 * rw)) return false;
  static const int nblk = [] {
    const char* e = getenv("QWENOX_Q6W_BLOCKS");
    return e && *e ? std::max(1, atoi(e)) : 40;
  }();
  int ns = 1;
  if (!shortk) {
    ns = std::max(1, std::min((nblk + R / 16 - 1) / (R / 16), ng));
    ns = std::max(ns, (ng + 63) / 64);  // gps <= 64 (LDS group sums)
  }
  int gps = (ng + ns - 1) / ns;
  ns = (ng + gps - 1) / gps;
  if (gps > 64) return false;
  if (ns > 1 && (size_t)ns * 48 * R > (size_t)16 * 8 * 2048) return false;
  if (ns > 1 && !g_q6g_part) return false;
  const uint8_t* wq = w.data + row_off * st;
  float* out = ns > 1 ? g_q6g_part : y;
  const dim3 grid((unsigned)(R / (16 * rw)), (unsigned)ns);
#define QWENOX_Q6W(NPT, RW, KW)                                                                \
  do {                                                                                         \
    if (xbf16)                                                                                 \
      k_q6g64_wmma<NPT, RW, KW, uint16_t><<<grid, 256, 0, g_str>>>(                            \
          wq, (const uint16_t*)x, xs, out, ys, R, C, st, gps, P);                              \
    else                                                                                       \
      k_q6g64_wmma<NPT, RW, KW, float><<<grid, 256, 0, g_str>>>(wq, (const float*)x, xs, out, \
                                                                ys, R, C, st, gps, P);         \
  } while (0)
  if (shortk && rw == 8) {
    if (P <= 16) QWENOX_Q6W(1, 8, 1);
    else if (P <= 32) QWENOX_Q6W(2, 8, 1);
    else QWENOX_Q6W(3, 8, 1);
  } else if (shortk && rw == 4) {
    if (P <= 16) QWENOX_Q6W(1, 4, 2);
    else if (P <= 32) QWENOX_Q6W(2, 4, 2);
    else QWENOX_Q6W(3, 4, 2);
  } else if (shortk) {
    if (P <= 16) QWENOX_Q6W(1, 2, 4);
    else if (P <= 32) QWENOX_Q6W(2, 2, 4);
    else QWENOX_Q6W(3, 2, 4);
  } else {
    if (P <= 16) QWENOX_Q6W(1, 1, 8);
    else if (P <= 32) QWENOX_Q6W(2, 1, 8);
    else QWENOX_Q6W(3, 1, 8);
  }
#undef QWENOX_Q6W
  if (ns > 1)
    launch_k_q6g64_wred((unsigned)((P * R + 255) / 256), 1, 1, 256, 0, out, y, ys, R, ns, P, g_str);
  return true;
#endif
}

// --- dense WMMA q8g32 GEMV (k_q8g32_wmma), row-invariant for P = 1..48 ------
// GGUF Q8_0 dense (and q8g32 hgn overlays). QWENOX_DENSE_WMMA_Q8 (default
// follows QWENOX_DENSE_WMMA): every q8g32 GEMV of P <= 48 rows -- decode gemv,
// lm_head, spec verify, batched verify / drafts, small prefill chunks -- runs
// this one kernel, so concurrent == single-run bit for bit. The wave layout
// (KW) and the K slicing (gps) are functions of the FULL tensor shape
// (w.rows, w.cols) only: row slices (gemv row_off / nrows) keep the same
// per-element arithmetic. ns > 1 partials go to g_q8w_part (v2_init).
#ifndef QWENOX_SPLIT_TU
static constexpr size_t kQ8wPartFloats = (size_t)4 << 20;  // 16 MiB
#endif
float* g_q8w_part = nullptr;
static bool dense_wmma_q8_on() {
  static const bool v = [] {
    const char* e = getenv("QWENOX_DENSE_WMMA_Q8");
    const bool on = dense_wmma_on() && !(e && e[0] == '0' && e[1] == 0);
    if (on) fprintf(stderr, "dense wmma: q8g32 GEMV P<=48 on k_q8g32_wmma (QWENOX_DENSE_WMMA_Q8)\n");
    return on;
  }();
  return v;
}
// shape-only config: KW group lanes (RW = 8 / KW row tiles) and gps groups/slice.
// Knobs (speed only; every value is row-invariant because it depends on the
// shape alone): QWENOX_Q8W_KW=<short>,<mid>,<long> for cols <= 1024 / mid /
// >= 4096 (default 2,4,8), QWENOX_Q8W_BLOCKS target blocks per launch (split-K
// fills it), QWENOX_Q8W_U loads in flight per lane (4 or 8).
#ifndef QWENOX_SPLIT_TU
static int q8w_env(const char* n, int d) {
  const char* e = getenv(n);
  return e && *e ? atoi(e) : d;
}
static void q8w_config(uint64_t rows, uint64_t cols, int& kw, int& gps, int& ns) {
  static const std::array<int, 3> kwv = [] {
    int v[3] = {2, 4, 8};
    if (const char* e = getenv("QWENOX_Q8W_KW"); e && *e) sscanf(e, "%d,%d,%d", &v[0], &v[1], &v[2]);
    for (int& x : v) x = (x == 1 || x == 2 || x == 4 || x == 8) ? x : 4;
    return std::array<int, 3>{v[0], v[1], v[2]};
  }();
  static const int nblk = std::max(1, q8w_env("QWENOX_Q8W_BLOCKS", 80));
  const int ng = (int)(cols / 32);
  kw = cols <= 1024 ? kwv[0] : cols >= 4096 ? kwv[2] : kwv[1];
  const int rw = 8 / kw;
  const int nrt = (int)((rows + 16 * rw - 1) / (16 * rw));  // row tiles of the full tensor
  ns = std::max(1, std::min((nblk + nrt - 1) / nrt, std::max(1, ng / (2 * kw))));
  gps = (ng + ns - 1) / ns;
  ns = (ng + gps - 1) / gps;
}
// QWENOX_Q8W_SKIP=RxC,RxC,... (debug): these full-tensor shapes keep the old
// q8g32 kernels (shape-only, so still consistent across P).
// Power-of-2 row strides >= 256 (e.g. Qwen4-35B C=256/512/2048/4096/8192)
// hit severe L1/L2 cache-set and DRAM-channel bank conflicts in k_q8g32_wmma's
// 16-row strided loads (2.2-4.2x slower than coalesced q8g32_gemv_multi/brow);
// skip them unless explicitly forced via QWENOX_DENSE_WMMA_Q8=2.
static bool q8w_skip(uint64_t rows, uint64_t cols) {
  static const bool force_pow2 = [] {
    const char* e = getenv("QWENOX_DENSE_WMMA_Q8");
    return e && atoi(e) == 2;
  }();
  if (!force_pow2 && cols >= 256 && (cols & (cols - 1)) == 0) return true;
  static const std::vector<std::pair<uint64_t, uint64_t>> sk = [] {
    std::vector<std::pair<uint64_t, uint64_t>> v;
    if (const char* e = getenv("QWENOX_Q8W_SKIP"))
      for (const char* p = e; *p;) {
        unsigned long long r = 0, c = 0;
        if (sscanf(p, "%llux%llu", &r, &c) == 2) v.push_back({r, c});
        while (*p && *p != ',') p++;
        if (*p) p++;
      }
    return v;
  }();
  for (auto& [r, c] : sk)
    if (r == rows && c == cols) return true;
  return false;
}
#endif  // !QWENOX_SPLIT_TU
static bool q8g32_wmma(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                       uint64_t ys, int P, uint64_t row_off, uint64_t nrows) {
#ifdef QWENOX_SPLIT_TU
  return q8g32_wmma_st(w, x, xbf16, xs, y, ys, P, row_off, nrows, g_str);
#else
  if (P < 1 || P > 48 || w.dtype != 8 || w.cols % 32 || !nrows) return false;
  if (q8w_skip(w.rows, w.cols)) return false;
  // QWENOX_Q8W_XSTAT=N (debug, syncs): magnitude stats of x for the first N
  // calls per shape -- f16 operand range check (|x| < 2^-14 subnormal, > 65504 inf).
  static const int xstat = q8w_env("QWENOX_Q8W_XSTAT", 0);
  if (xstat > 0) {
    static std::map<std::pair<uint64_t, uint64_t>, int> seen;
    int& c = seen[{w.rows, w.cols}];
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    (void)hipStreamIsCapturing(g_str, &cap);
    if (cap == hipStreamCaptureStatusNone && c++ < xstat) {
      CK(hipStreamSynchronize(g_str));
      std::vector<float> h((size_t)P * w.cols);
      for (int p = 0; p < P; p++) {
        if (xbf16) {
          std::vector<uint16_t> b(w.cols);
          CK(hipMemcpy(b.data(), (const uint16_t*)x + (size_t)p * xs, w.cols * 2, hipMemcpyDeviceToHost));
          for (uint64_t i = 0; i < w.cols; i++) {
            uint32_t u = (uint32_t)b[i] << 16;
            memcpy(&h[p * w.cols + i], &u, 4);
          }
        } else {
          CK(hipMemcpy(&h[p * w.cols], (const float*)x + (size_t)p * xs, w.cols * 4, hipMemcpyDeviceToHost));
        }
      }
      double mx = 0, ss = 0;
      size_t sub = 0, ovf = 0, nz = 0;
      for (float v : h) {
        const double a = fabs((double)v);
        mx = std::max(mx, a);
        ss += a * a;
        nz += a > 0;
        sub += a > 0 && a < 6.103515625e-05;
        ovf += a > 65504.0;
      }
      fprintf(stderr, "q8w xstat %llux%llu P=%d xbf=%d: max %.3g rms %.3g subnormal %.2f%% overflow %zu\n",
              (unsigned long long)w.rows, (unsigned long long)w.cols, P, (int)xbf16, mx,
              sqrt(ss / h.size()), 100.0 * sub / std::max<size_t>(1, nz), ovf);
    }
  }
  int kw, gps, ns;
  q8w_config(w.rows, w.cols, kw, gps, ns);
  const int R = (int)nrows, C = (int)w.cols;
  // capacity from the FULL row count (shape-only: a slice never takes a
  // different path than its full tensor)
  if (ns > 1 && (!g_q8w_part || (size_t)ns * 48 * w.rows > kQ8wPartFloats)) return false;
  const int8_t* q = (const int8_t*)w.data + row_off * w.cols;
  const __half* sc = (const __half*)(w.data + w.rows * w.cols) + row_off * (w.cols / 32);
  float* out = ns > 1 ? g_q8w_part : y;
  const int rw = 8 / kw;
  const dim3 grid((unsigned)((R + 16 * rw - 1) / (16 * rw)), (unsigned)ns);
  static const int uq = q8w_env("QWENOX_Q8W_U", 4) == 8 ? 8 : 4;
#define QWENOX_Q8W_(NPT, KW, UU)                                                               \
  do {                                                                                         \
    if (xbf16)                                                                                 \
      k_q8g32_wmma<NPT, KW, uint16_t, UU><<<grid, 256, 0, g_str>>>(                            \
          q, sc, C / 32, (const uint16_t*)x, xs, out, ys, R, C, gps, P);                       \
    else                                                                                       \
      k_q8g32_wmma<NPT, KW, float, UU><<<grid, 256, 0, g_str>>>(                               \
          q, sc, C / 32, (const float*)x, xs, out, ys, R, C, gps, P);                          \
  } while (0)
#define QWENOX_Q8W(NPT, KW)            \
  do {                                 \
    if (uq == 8) QWENOX_Q8W_(NPT, KW, 8); \
    else QWENOX_Q8W_(NPT, KW, 4);       \
  } while (0)
#define QWENOX_Q8W_KW(KW)                  \
  do {                                     \
    if (P <= 16) QWENOX_Q8W(1, KW);        \
    else if (P <= 32) QWENOX_Q8W(2, KW);   \
    else QWENOX_Q8W(3, KW);                \
  } while (0)
  if (kw == 1) QWENOX_Q8W_KW(1);
  else if (kw == 2) QWENOX_Q8W_KW(2);
  else if (kw == 4) QWENOX_Q8W_KW(4);
  else QWENOX_Q8W_KW(8);
#undef QWENOX_Q8W_KW
#undef QWENOX_Q8W
#undef QWENOX_Q8W_
  if (ns > 1)
    launch_k_q6g64_wred((unsigned)((P * R + 255) / 256), 1, 1, 256, 0, out, y, ys, R, ns, P, g_str);
  return true;
#endif
}

// --- GGUF native dense (dtype 100 + GGML type, 26_kernels_dense_gguf.inc) -----
#ifndef QWENOX_ENGINE_KERNELS_H
static inline bool ggd_dtype(int dt) { return dt >= 100 && ggd::type_ok(dt - ggd::kDtypeBase); }
#endif  // QWENOX_ENGINE_KERNELS_H
template <class F>
static inline void ggd_with_type(int t, F&& f) {
  switch (t) {
    case ggd::kQ4K: f(std::integral_constant<int, ggd::kQ4K>{}); break;
    case ggd::kQ5K: f(std::integral_constant<int, ggd::kQ5K>{}); break;
    case ggd::kQ6K: f(std::integral_constant<int, ggd::kQ6K>{}); break;
    case ggd::kIQ4NL: f(std::integral_constant<int, ggd::kIQ4NL>{}); break;
    default: f(std::integral_constant<int, ggd::kIQ4XS>{}); break;
  }
}
// y row p at y + p*ys (row r of the slice at y[p*ys + r]); x row p at x + p*xs
// (f32 or bf16). Any P: passes of <= 8 tokens, each token bit-identical to P = 1.
static bool ggd_gemv(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                     uint64_t ys, int P, uint64_t row_off, uint64_t nrows) {
#ifdef QWENOX_SPLIT_TU
  return ggd_gemv_st(w, x, xbf16, xs, y, ys, P, row_off, nrows, g_str);
#else
  if (!ggd_dtype(w.dtype) || P < 1 || !nrows || w.cols % 32) return false;
  const int t = w.dtype - ggd::kDtypeBase;
  if (t != ggd::kIQ4NL && w.cols % 256) return false;
  if (xs % (xbf16 ? 8 : 4) || ((uintptr_t)x & 15)) return false;
  const uint64_t rb = ggd::row_bytes(t, w.cols);
  const uint8_t* wd = w.data + row_off * rb;
  if (rb % 4 || ((uintptr_t)wd & 3)) return false;  // dword-staged rows
  const unsigned blocks = (unsigned)((nrows + 3) / 4);
  for (int off = 0; off < P; off += 8) {
    const int pn = std::min(8, P - off);
    const void* xp = xbf16 ? (const void*)((const uint16_t*)x + (size_t)off * xs)
                           : (const void*)((const float*)x + (size_t)off * xs);
    float* yp = y + (size_t)off * ys;
    ggd_with_type(t, [&](auto tc_) {
      constexpr int T = decltype(tc_)::value;
#define QWENOX_GGD(NP)                                                                  \
  case NP:                                                                              \
    if (xbf16)                                                                          \
      k_ggd_gemv<T, NP, true><<<blocks, 128, 0, g_str>>>(wd, rb, xp, xs, yp, ys,      \
                                                         (int)nrows, (int)w.cols);      \
    else                                                                                \
      k_ggd_gemv<T, NP, false><<<blocks, 128, 0, g_str>>>(wd, rb, xp, xs, yp, ys,     \
                                                          (int)nrows, (int)w.cols);     \
    break;
      switch (pn) {
        QWENOX_GGD(1)
        QWENOX_GGD(2)
        QWENOX_GGD(3)
        QWENOX_GGD(4)
        QWENOX_GGD(5)
        QWENOX_GGD(6)
        QWENOX_GGD(7)
        QWENOX_GGD(8)
      }
#undef QWENOX_GGD
    });
  }
  return true;
#endif
}
// D4: two same-dtype/same-cols native-GGUF GEMVs in one launch (P = 1 decode).
// Per-row K order is k_ggd_gemv's, so this is bit-identical to two launches.
static bool ggd_gemv2(const WView& a, const WView& b, const float* x, float* ya, float* yb) {
#ifdef QWENOX_SPLIT_TU
  return ggd_gemv2_st(a, b, x, ya, yb, g_str);
#else
  if (a.dtype != b.dtype || a.cols != b.cols || !ggd_dtype(a.dtype)) return false;
  if (!a.rows || !b.rows || a.cols % 32 || ((uintptr_t)x & 15)) return false;
  const int t = a.dtype - ggd::kDtypeBase;
  if (t != ggd::kIQ4NL && a.cols % 256) return false;
  const uint64_t rb = ggd::row_bytes(t, a.cols);
  if (rb % 4 || ((uintptr_t)a.data & 3) || ((uintptr_t)b.data & 3)) return false;
  const int RA = (int)a.rows, RB = (int)b.rows;
  const unsigned blocks = (unsigned)((RA + RB + 3) / 4);
  ggd_with_type(t, [&](auto tc_) {
    constexpr int T = decltype(tc_)::value;
    k_ggd_gemv2<T, false><<<blocks, 128, 0, g_str>>>(a.data, b.data, RA, RB, rb, x, ya, yb,
                                                     (int)a.cols);
  });
  return true;
#endif
}

// --- GGUF native dense WMMA (k_ggd_wmma), row-invariant for P = 1..48 -------
// One weight pass for any P <= 48 (the chunked <= 8-row GEMV re-reads the
// weight ceil(P/8) times: verify gamma=8 twice, a 48-row rendezvous 6x). Same
// contract as the hgn dense WMMA kernels: the kernel family serves decode
// (P = 1), verify and rendezvous alike, so concurrent output matches
// single-run bit for bit. QWENOX_GG_WMMA=0 keeps the chunked GEMV.

// rope 表统一初始化：split 模式下经各 TU 的 sync 独立写入（非 RDC 下
// __device__ 全局互不可见），单 TU 直接调 22_kernels_prefill.inc 的版本。
static void rope_tab_ensure_all(double theta, int rotary) {
#ifdef QWENOX_SPLIT_TU
  static double cur_theta = -1;
  static int cur_rotary = -1;
  static double cur_factor = -1, cur_original = -1, cur_fast = -1, cur_slow = -1;
  static double cur_mscale = -1;
  const RopeConfig& rope = g_cfg.rope;
  const double mscale = rope_attention_factor(rope);
  if (cur_theta != theta || cur_rotary != rotary || cur_factor != rope.factor ||
      cur_original != rope.original_max_position_embeddings ||
      cur_fast != rope.beta_fast || cur_slow != rope.beta_slow ||
      cur_mscale != mscale) {
    double tab[64] = {};
    for (int i = 0; i < rotary / 2; i++)
      tab[i] = rope_inv_freq(rope, theta, rotary, i);
    const bool kernel_fill = rope.factor <= 1.0;
    rope_tab_sync_st(tab, theta, rotary, (float)mscale, kernel_fill, g_str);
    rope_tab_sync_gemv_st(tab, theta, rotary, (float)mscale, kernel_fill, g_str);
    rope_tab_sync_index_st(tab, theta, rotary, (float)mscale, kernel_fill, g_str);
    rope_tab_sync_misc_st(tab, theta, rotary, (float)mscale, kernel_fill, g_str);
    cur_theta = theta;
    cur_rotary = rotary;
    cur_factor = rope.factor;
    cur_original = rope.original_max_position_embeddings;
    cur_fast = rope.beta_fast;
    cur_slow = rope.beta_slow;
    cur_mscale = mscale;
  }
#else
  ensure_rope_tab(theta, rotary);
#endif
}
float* g_ggw_part = nullptr;  // split-K partials, ns * 48 * rows floats
static constexpr size_t kGgwPartFloats = (size_t)4 << 20;  // 16 MiB
#ifndef QWENOX_SPLIT_TU
static bool dense_wmma_gg_on() {
  static const bool v = [] {
    const char* e = getenv("QWENOX_GG_WMMA");
    const int mode = e && *e ? atoi(e) : 1;  // 1 = all P (default), 0 = off
    const bool on = mode != 0;
    if (on)
      fprintf(stderr, "dense wmma: GGUF native GEMV P<=48 on k_ggd_wmma (QWENOX_GG_WMMA)\n");
    return on;
  }();
  return v;
}
// Wave layout (RW x KW, 8 waves) and K slicing (gps quant blocks per slice)
// from the FULL tensor shape only. RW is the largest of 8/4/2 keeping
// R % (16*RW) == 0 with >= 32 row tiles (else 1); split-K then fills toward
// QWENOX_GGW_BLOCKS (default 80) blocks. The Q4_K/Q5_K x group-sum LDS budget
// (48 x 192 f32 max) caps the slice at 192 32-col groups.
static bool ggw_config(int dtype, uint64_t rows, uint64_t cols, int& rw, int& gps, int& ns) {
  const int t = dtype - ggd::kDtypeBase;
  const int bpk = t == ggd::kIQ4NL ? 1 : 8;  // 32-col groups per quant block
  if (t == ggd::kIQ4NL) {
    if (cols % 32) return false;
  } else if (cols % 256)
    return false;
  if (rows % 16) return false;
  const int nblk = (int)(cols / (32 * bpk));
  rw = 1;
  for (int cand : {8, 4, 2})
    if (rows % (16 * cand) == 0 && rows / (16 * cand) >= 32) {
      rw = cand;
      break;
    }
  const int tiles = (int)(rows / (16 * rw));
  static const int target = [] {
    const char* e = getenv("QWENOX_GGW_BLOCKS");
    return e && *e ? std::max(1, atoi(e)) : 80;
  }();
  ns = 1;
  if (tiles < target) ns = std::min((target + tiles - 1) / tiles, nblk);
  gps = (nblk + ns - 1) / ns;
  const int gcap = 192 / bpk;
  if (gps > gcap) {
    gps = gcap;
    ns = (nblk + gps - 1) / gps;
  }
  if (ns > 1 && (size_t)ns * 48 * rows > kGgwPartFloats) return false;
  return true;
}
#endif  // !QWENOX_SPLIT_TU
static bool ggd_wmma(const WView& w, const void* x, bool xbf16, uint64_t xs, float* y,
                     uint64_t ys, int P, uint64_t row_off, uint64_t nrows) {
#ifdef QWENOX_SPLIT_TU
  return ggd_wmma_st(w, x, xbf16, xs, y, ys, P, row_off, nrows, g_str);
#else
  if (P < 1 || P > 48 || !nrows || !ggd_dtype(w.dtype)) return false;
  int rw = 1, gps = 1, ns = 1;
  if (!ggw_config(w.dtype, w.rows, w.cols, rw, gps, ns)) return false;
  // row slices keep the full-tensor per-element arithmetic only when the
  // slice boundary falls on a wave-tile boundary
  if (row_off % (uint64_t)(16 * rw) || nrows % (uint64_t)(16 * rw)) return false;
  const int t = w.dtype - ggd::kDtypeBase;
  const uint64_t rb = ggd::row_bytes(t, w.cols);
  if (rb % 4 || !w.data) return false;
  const uint8_t* wd = w.data + row_off * rb;
  if (xs % (xbf16 ? 8 : 4) || (((uintptr_t)x | (uintptr_t)y) & 15)) return false;
  const int bpk = t == ggd::kIQ4NL ? 1 : 8;
  const bool bias = t == ggd::kQ4K || t == ggd::kQ5K;
  const size_t lds = bias ? (size_t)P * (gps * bpk) * 4 : 0;
  if (lds > 48 * 192 * 4) return false;
  if (ns > 1 && !g_ggw_part) CK(hipMalloc(&g_ggw_part, kGgwPartFloats * 4));
  float* out = ns > 1 ? g_ggw_part : y;
  const dim3 grid((unsigned)(nrows / (16 * rw)), (unsigned)ns);
  const int R = (int)nrows, C = (int)w.cols;
  ggd_with_type(t, [&](auto tc_) {
    constexpr int T = decltype(tc_)::value;
#define QWENOX_GGW(NPT, RW, KW)                                                             \
  do {                                                                                      \
    if (xbf16)                                                                              \
      k_ggd_wmma<T, NPT, RW, KW, uint16_t><<<grid, 256, lds, g_str>>>(                      \
          wd, rb, (const uint16_t*)x, xs, out, ys, R, C, gps, P);                           \
    else                                                                                    \
      k_ggd_wmma<T, NPT, RW, KW, float><<<grid, 256, lds, g_str>>>(                         \
          wd, rb, (const float*)x, xs, out, ys, R, C, gps, P);                              \
  } while (0)
#define QWENOX_GGW_P(RW, KW)                                                                \
  do {                                                                                      \
    if (P <= 16)                                                                            \
      QWENOX_GGW(1, RW, KW);                                                                \
    else if (P <= 32)                                                                       \
      QWENOX_GGW(2, RW, KW);                                                                \
    else                                                                                    \
      QWENOX_GGW(3, RW, KW);                                                                \
  } while (0)
    switch (rw) {
      case 8: QWENOX_GGW_P(8, 1); break;
      case 4: QWENOX_GGW_P(4, 2); break;
      case 2: QWENOX_GGW_P(2, 4); break;
      default: QWENOX_GGW_P(1, 8); break;
    }
#undef QWENOX_GGW
#undef QWENOX_GGW_P
  });
  if (ns > 1)
    k_ggd_wred<<<(unsigned)(((size_t)P * R + 255) / 256), 256, 0, g_str>>>(out, y, ys, R, ns,
                                                                          P);
  return true;
#endif
}
// D4: merge two or three independent GEMVs that share x and dtype/cols.
// Supports native-GGUF and q8g32 (bit-identical to separate P=1 GEMVs).
// QWENOX_GEMV_MERGE=0 disables.
static bool gemv_merge_on() {
  static const bool on = [] {
    const char* s = getenv("QWENOX_GEMV_MERGE");
    return !(s && s[0] == '0' && s[1] == 0);
  }();
  return on;
}
static bool gemv_merge_q8_on() {
  static const bool on = [] {
    const char* s = getenv("QWENOX_GEMV_MERGE_Q8");
    return s && s[0] != 0 && !(s[0] == '0' && s[1] == 0);
  }();
  return on;
}
static bool gemv2(const WView& a, const WView& b, const float* x, float* ya, float* yb) {
  if (!gemv_merge_on()) return false;
  if (a.dtype == 25 && b.dtype == 25 && a.cols == b.cols && a.rows > 0 && b.rows > 0 &&
      (a.rows & 3) == 0 && (b.rows & 3) == 0 && (a.cols & 127) == 0 &&
      (((uintptr_t)x & 15) == 0)) {
    Q8G4Mat4 m{};
    m.w[0] = a.data;
    m.y[0] = ya;
    m.rows[0] = a.rows;
    m.w[1] = b.data;
    m.y[1] = yb;
    m.rows[1] = b.rows;
    m.n = 2;
    return q8g32_g4_wmma_fused4_st(1, false, m, x, a.cols, a.cols, g_str);
  }
  if (gemv_merge_q8_on() && a.dtype == 8 && b.dtype == 8 && a.cols == b.cols && a.rows > 0 &&
      b.rows > 0 && (a.cols % 32) == 0 && (((uintptr_t)x & 15) == 0)) {
    Q8Mat4 m{};
    m.q[0] = (const int8_t*)a.data;
    m.s[0] = (const __half*)(a.data + a.rows * a.cols);
    m.y[0] = ya;
    m.rows[0] = a.rows;
    m.q[1] = (const int8_t*)b.data;
    m.s[1] = (const __half*)(b.data + b.rows * b.cols);
    m.y[1] = yb;
    m.rows[1] = b.rows;
    m.n = 2;
    q8g32_gemv_fused4_st(1, false, a.cols < 1024 ? 8 : 32, m, x, a.cols, a.cols, g_str);
    return true;
  }
  if (a.dtype == 0 && b.dtype == 0 && a.cols == b.cols && a.rows > 0 && b.rows > 0 &&
      (a.cols % 8) == 0 && a.cols < 2048 && (((uintptr_t)x & 15) == 0)) {
    const unsigned b0 = (unsigned)((a.rows + 7) / 8);
    const unsigned b1 = (unsigned)((b.rows + 7) / 8);
    launch_k_bf16_gemv_2m(b0 + b1, 1, 1, 256, 0, (const uint16_t*)a.data, ya, a.rows, b0,
                          (const uint16_t*)b.data, yb, b.rows, x, a.cols, g_str);
    return true;
  }
  if (a.dtype == b.dtype && is_ht_dtype(a.dtype)) {
    const WView ws[2] = {a, b};
    float* const ys[2] = {ya, yb};
    if (ht_gemv_multi(ws, ys, 2, x)) return true;
  }
  return ggd_gemv2(a, b, x, ya, yb);
}
static bool gemv3(const WView& a, const WView& b, const WView& c, const float* x, float* ya,
                  float* yb, float* yc) {
  if (!gemv_merge_on()) return false;
  if (a.dtype == 25 && b.dtype == 25 && c.dtype == 25 && a.cols == b.cols && a.cols == c.cols &&
      a.rows > 0 && b.rows > 0 && c.rows > 0 && (a.rows & 3) == 0 && (b.rows & 3) == 0 &&
      (c.rows & 3) == 0 && (a.cols & 127) == 0 && (((uintptr_t)x & 15) == 0)) {
    Q8G4Mat4 m{};
    m.w[0] = a.data;
    m.y[0] = ya;
    m.rows[0] = a.rows;
    m.w[1] = b.data;
    m.y[1] = yb;
    m.rows[1] = b.rows;
    m.w[2] = c.data;
    m.y[2] = yc;
    m.rows[2] = c.rows;
    m.n = 3;
    return q8g32_g4_wmma_fused4_st(1, false, m, x, a.cols, a.cols, g_str);
  }
  if (a.dtype == b.dtype && a.dtype == c.dtype && is_ht_dtype(a.dtype)) {
    const WView ws[3] = {a, b, c};
    float* const ys[3] = {ya, yb, yc};
    if (ht_gemv_multi(ws, ys, 3, x)) return true;
  }
  if (!gemv_merge_q8_on()) return false;
  if (a.dtype == 8 && b.dtype == 8 && c.dtype == 8 && a.cols == b.cols && a.cols == c.cols &&
      a.rows > 0 && b.rows > 0 && c.rows > 0 && (a.cols % 32) == 0 && (((uintptr_t)x & 15) == 0)) {
    Q8Mat4 m{};
    m.q[0] = (const int8_t*)a.data;
    m.s[0] = (const __half*)(a.data + a.rows * a.cols);
    m.y[0] = ya;
    m.rows[0] = a.rows;
    m.q[1] = (const int8_t*)b.data;
    m.s[1] = (const __half*)(b.data + b.rows * b.cols);
    m.y[1] = yb;
    m.rows[1] = b.rows;
    m.q[2] = (const int8_t*)c.data;
    m.s[2] = (const __half*)(c.data + c.rows * c.cols);
    m.y[2] = yc;
    m.rows[2] = c.rows;
    m.n = 3;
    q8g32_gemv_fused4_st(1, false, a.cols < 1024 ? 8 : 32, m, x, a.cols, a.cols, g_str);
    return true;
  }
  return false;
}
static bool gemv4(const WView& a, const WView& b, const WView& c, const WView& d, const float* x,
                  float* ya, float* yb, float* yc, float* yd) {
  if (!gemv_merge_on()) return false;
  if (a.dtype == b.dtype && a.dtype == c.dtype && a.dtype == d.dtype && is_ht_dtype(a.dtype)) {
    const WView ws[4] = {a, b, c, d};
    float* const ys[4] = {ya, yb, yc, yd};
    if (ht_gemv_multi(ws, ys, 4, x)) return true;
  }
  return false;
}
#ifndef QWENOX_SPLIT_TU
static void ggd_deq_bf16(const WView& w, uint16_t* out, hipStream_t st) {
  const int t = w.dtype - ggd::kDtypeBase;
  const uint64_t rb = ggd::row_bytes(t, w.cols), n = w.rows * (w.cols / 32);
  ggd_with_type(t, [&](auto tc_) {
    constexpr int T = decltype(tc_)::value;
    k_ggd_deq_bf16<T><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(w.data, rb, out, w.rows,
                                                                   (int)w.cols);
  });
}
#endif  // !QWENOX_SPLIT_TU

// ht / q6g64 -> bf16 W[rows][cols] (prefill GEMM operand).
// fast (bit-identical variants): ht -> k_ht_deq_bf16_h (half LDS, 2x resident
// blocks), q6g64 -> k_q6g64_deq_bf16_c8 (coalesced 8-column threads).
// fast < 0 = default from QWENOX_DEQ_FAST (unset = on); =0 keeps the originals.
static void v2_deq_bf16(const WView& w, uint16_t* out, hipStream_t st, int fast = -1) {
  static const bool fast_env = [] {
    const char* e = getenv("QWENOX_DEQ_FAST");
    return !(e && e[0] == '0' && e[1] == 0);
  }();
  const bool f = fast < 0 ? fast_env : fast != 0;
  if (w.dtype == 16) {
    const unsigned tiles = (unsigned)((w.rows / 128) * (w.cols / 128));
    if (f)
      launch_k_ht_deq_bf16_h(tiles, 1, 1, 256, 0, w.data, w.suh, w.svh, out, (int)w.cols, st);
    else
      launch_k_ht_deq_bf16(tiles, 1, 1, 256, 0, w.data, w.suh, w.svh, out, (int)w.cols, st);
  } else if (w.dtype == 26) {
    const unsigned tiles = (unsigned)((w.rows / 128) * (w.cols / 128));
    if (f)
      launch_k_ht4r_deq_bf16_h(tiles, 1, 1, 256, 0, w.data, w.suh, w.svh, out, (int)w.cols, st);
    else
      launch_k_ht4r_deq_bf16(tiles, 1, 1, 256, 0, w.data, w.suh, w.svh, out, (int)w.cols, st);
  } else if (w.dtype == 27) {
    const unsigned tiles = (unsigned)((w.rows / 128) * (w.cols / 128));
    if (f)
      launch_k_ht4n_deq_bf16_h(tiles, 1, 1, 256, 0, w.data, w.suh, w.svh, out, (int)w.cols, st);
    else
      launch_k_ht4n_deq_bf16(tiles, 1, 1, 256, 0, w.data, w.suh, w.svh, out, (int)w.cols, st);
  } else if (f) {
    const uint64_t n8 = w.rows * (w.cols / 8);
    launch_k_q6g64_deq_bf16_c8((unsigned)((n8 + 255) / 256), 1, 1, 256, 0, w.data, out, (int)w.rows, (int)w.cols, (int)w.scale_stride, st);
  } else {
    const uint64_t ng = w.rows * (w.cols / 64);
    launch_k_q6g64_deq_bf16((unsigned)((ng + 255) / 256), 1, 1, 256, 0, w.data, out, (int)w.rows, (int)w.cols, (int)w.scale_stride, st);
  }
}

static void gemv(const WView& w, const float* x, float* y, uint64_t row_off = 0,
                 uint64_t nrows = 0) {
  uint64_t rows = nrows ? nrows : w.rows;
  int warps_per_block = 8;
  int threads = warps_per_block * 64;
  uint64_t blocks = (rows + warps_per_block - 1) / warps_per_block;
  if (w.dtype == 5) {
    const uint8_t* codes = w.data + 64 + row_off * (w.cols / 2);
    const uint8_t* scales =
        w.data + 64 + w.rows * w.cols / 2 + row_off * w.scale_stride;
    // v3 kernel: 2 rows per warp, blockDim/warpSize warps per block
    uint64_t wpb = threads / 32;
    uint64_t blocks_v3 = (rows + wpb * 2 - 1) / (wpb * 2);
    launch_k_q4cp_gemv((unsigned)blocks_v3, 1, 1, threads, 0, codes, scales, (const float*)w.data, x, y, rows, w.cols, w.scale_stride, g_str);
  } else if (w.dtype == 7) {
    uint64_t stride = w.cols + w.cols / 64 * 4;
    uint64_t q8_blocks = (rows + 7) / 8;
    launch_k_q8g64_gemv((unsigned)q8_blocks, 1, 1, 256, 0, w.data + row_off * stride, x, y, rows, w.cols, g_str);
  } else if (g_dense_rowfast && w.dtype == 0 && rows < 64 && w.cols % 8 == 0 && w.cols >= 2048) {
    // 8-bit dense only: keeps the 4-bit hgn path bit-exact (g3_verify 3)
    launch_k_bf16_gemv_row((unsigned)rows, 1, 1, 256, 0, (const uint16_t*)w.data + row_off * w.cols, x, y, w.cols, g_str);
  } else if (w.dtype == 0 && (w.cols % 8) == 0 && w.cols >= 2048 && rows >= 64) {
    // 1-block-per-row (128t) streams contiguous 2048B/step at ~190-218 GB/s
    // across every shape (hc_down, k/v, shexp, out_proj, qkv, z, lm_head).
    bf16_gemv_brow_st(1, false, (const uint16_t*)w.data + row_off * w.cols, x, y, rows, w.cols,
                      w.cols, g_str);
  } else if (w.dtype == 0) {
    uint64_t blocks_bf16 = (rows + 7) / 8;
    launch_k_bf16_gemv((unsigned)blocks_bf16, 1, 1, 256, 0, (const uint16_t*)w.data + row_off * w.cols, x, y, rows, w.cols, g_str);
  } else if (w.dtype == 25) {
    if ((row_off & 3) || (rows & 3) || (w.cols & 127))
      throw std::runtime_error("gemv: q8g32_g4 shape/offset");
    const uint8_t* wp = w.data + (row_off >> 2) * ((w.cols >> 5) * 136);
    q8g32_g4_wmma_st(1, false, wp, x, y, rows, w.cols, w.cols, g_str);
  } else if (w.dtype == 8) {
    // P = 1 decode forward / MTP draft step keeps the bandwidth-tuned GEMV
    // (k_q8g32_wmma at P = 1 is 15-20% slower). Nothing compares this path
    // bit for bit with a batched one: verify rows (any P, incl. γ = 0) go
    // through gemm -> gemv_multi_q4cp -> k_q8g32_wmma, and the AR decode
    // forward differs from verify rows anyway (decode-graph GDN / attention).
    const int8_t* q = (const int8_t*)w.data + row_off * w.cols;
    const __half* s = (const __half*)(w.data + w.rows * w.cols) + row_off * (w.cols / 32);
    // tools/q8g32_gemv_bench.cu: full-wave rows in 256-thread blocks beat the
    // 2-rows-per-wave kernel on every decode shape (2560x6144 141 -> 210 GB/s,
    // big ones +4-7%); 8 lanes per row for the 320/640-col matrices.
    q8g32_gemv_small_st(w.cols < 1024 ? 8 : 32, false, q, s, x, y, rows,

                             w.cols, g_str);
  } else if (is_ht_dtype(w.dtype)) {
    // This entry is the P = 1 path (AR decode forward / MTP draft step). A
    // single row is bandwidth-bound, so the WMMA tile idles 15/16 of its lanes
    // while still paying for x^ staging in LDS and the lower occupancy:
    // measured (Linux, v2, serial drafter, 600-tok code) 33.9 tok/s on
    // k_ht_wmma vs 36.2 on k_ht_gemv, +6.8% (HC alone +3.5%). The P >= 2
    // verify rows keep WMMA -- disabling it there costs 19% (77.6 -> 63.0) --
    // which is why QWENOX_DENSE_WMMA=0 is the wrong lever: it hits both.
    // halogen's dense decode kernel likewise contains no WMMA at all.
    // Same split dtype 8 and the GGUF dense path already make below.
    // QWENOX_DENSE_WMMA_P1=1 restores WMMA here.
    if (dense_wmma_on() && dense_wmma_p1_on())
      ht_wmma(w, x, false, w.cols, y, 0, 1, row_off, rows);
    else
      ht_gemv(w, x, false, 0, y, 0, 1, row_off, rows);
  } else if (w.dtype == 24) {
    if (!(dense_wmma_hc_on() && dense_wmma_p1_on() &&
          q6g64_wmma(w, x, false, w.cols, y, 0, 1, row_off, rows)))
      q6g64_gemv(w, x, false, 0, y, 0, 1, row_off, rows);
  } else if (ggd_dtype(w.dtype)) {
    // P = 1 decode/draft stays on the bandwidth-tuned GEMV (k_ggd_wmma at
    // P = 1 is ~30% slower on the Q6_K lm_head; same split as q8g32). Verify
    // rows (P >= 2) go through gemm -> gemv_multi_q4cp -> k_ggd_wmma.
    if (!ggd_gemv(w, x, false, w.cols, y, 0, 1, row_off, rows))
      throw std::runtime_error("gemv: GGUF native dense shape/alignment");
  } else {
    throw std::runtime_error("gemv: unsupported dtype");
  }
}

// D3: GEMV with k_silu_scale's (v*0.25 -> silu) epilogue folded in. The GGUF
// q8g32 path fuses it into the row store; every other dtype keeps the old two
// launches (same result). QWENOX_GEMV_SILU=0 restores the old path.
static void gemv_silu(const WView& w, const float* x, float* y) {
  static const bool on = [] {
    const char* s = getenv("QWENOX_GEMV_SILU");
    return !(s && s[0] == '0' && s[1] == 0);
  }();
  if (on && w.dtype == 8) {
    const int8_t* q = (const int8_t*)w.data;
    const __half* s = (const __half*)(w.data + w.rows * w.cols);
    q8g32_gemv_small_st(w.cols < 1024 ? 8 : 32, true, q, s, x, y, w.rows,

                             w.cols, g_str);
    return;
  }
  if (on && w.dtype == 0 && (w.cols % 8) == 0 && w.cols >= 1024) {
    bf16_gemv_brow_silu_st(1, false, (const uint16_t*)w.data, x, y, w.rows, w.cols, w.cols, g_str);
    return;
  }
  gemv(w, x, y);
  launch_k_silu_scale((unsigned)((w.rows + 255) / 256), 1, 1, 256, 0, y, 0.25f, (int)w.rows, g_str);
}

// Embedding gather for P tokens (d_tok[0..P)): fp32 rows at out + p*outstride,
// or (hc4) four bf16 branch copies per token at out + p*4*cols. dtype 0 bf16,
// 5 q4cp (hgn), or 8 q8g32 (GGUF Q8_0).
static void embed_rows(const WView& et, const int* d_tok, int P, void* out,
                       uint64_t outstride, bool hc4 = false) {
  if (et.dtype == 0) {
    if ((et.cols % 8) != 0) throw std::runtime_error("embed: bf16 cols not a multiple of 8");
    bf16_row_b_st(hc4, (const uint16_t*)et.data, d_tok, et.cols, out, hc4 ? 0 : outstride, P,
                  g_str);
    return;
  }
  if (et.dtype == 8) {
    const int8_t* q = (const int8_t*)et.data;
    const __half* s = (const __half*)(et.data + et.rows * et.cols);
    q8g32_row_b_st(hc4, q, s, d_tok, et.cols, out, hc4 ? 0 : outstride, P,
                   g_str);
    return;
  }
  if (et.dtype != 5) throw std::runtime_error("embed: unsupported dtype");
  const uint8_t* codes = et.data + 64;
  const uint8_t* scales = et.data + 64 + et.rows * et.cols / 2;
  if (hc4)
    launch_k_q4cp_row_b_hc_bf16(P, 1, 1, 128, 0, codes, scales, (const float*)et.data, d_tok, et.cols, et.scale_stride, (uint16_t*)out, g_str);
  else
    launch_k_q4cp_row_b(P, 128, 0, g_str, codes, scales, (const float*)et.data, d_tok, et.cols,
                           et.scale_stride, (float*)out, outstride);
}

// Multi-row GEMV dispatch: P ≤ 8 streams the weight once for all P rows;
// 8 < P ≤ QWENOX_GEMVMR_MAXP runs chunked ≤8-row passes (weights re-read
// per pass). Covers q4cp (dtype 5, fp32/bf16 x), bf16 (dtype 0), q8g64
// (dtype 7), q8g32 (dtype 8) and v2 ht/q6g64 (dtype 16/24). Returns false
// when the shape/layout is unsupported (caller falls back to the
// dequant->bf16->hipBLASLt path).
static int gemvmr_maxp() {
  // 48: kVSnapRows（40_model.inc，S3a）。会合合批 R≤48 必须与串行单段
  // （P≤9）走同一 gemvmr 门，否则 P 门分叉破坏逐位一致。chunked 按行分块
  // （每块独立 ≤8 行 pass），行结果与分块无关 → 任意 P 逐位 ≡ 串行。
  // gfx1151 A/B crossover（logs/gemvmr_ps*.log, exact-P psweep vs MAXP=8）:
  // P=16 -21~-24% wall, P=24 -6.4%, P=32 +8% (chunked re-reads scale P/8).
  // P>24 的 +8% 是相对 deq+WMMA 单遍；对会合场景真正照是串行 N 段
  // （同样 N 遍权重读取），chunked 无掉崖。S3a VBENCH 复测 P=32/48 见
  // logs/s3a_vbench_*.log。
  // Measured on v2 ht/q6g64; dtype 0/5/7/8 share the default pending their
  // own sweep (per-pass weight cost is the same 0.5-0.75 B/elem order).
  // Single sequence (no rendezvous): 24, the measured single-pass optimum
  // (P=32 chunked is +8% vs deq+WMMA); 48 only where batched verify needs
  // the same gemv family as its per-segment calls.
  static const int v = [] {
    const char* e = getenv("QWENOX_GEMVMR_MAXP");
    return e && *e ? atoi(e) : (vseg_multi() ? 48 : 24);
  }();
  return v;
}
// P in 1..8 core: one pass over the weights for all P rows. xstride must be
// non-zero and x/y alignment already checked by the caller.
static bool gemv_multi_q4cp_le8(const WView& w, const void* x, float* y, int P,
                                uint64_t xstride, bool xbf16) {
  if (P < 1 || P > 8) return false;
  if (is_ht_dtype(w.dtype)) return ht_gemv(w, x, xbf16, xstride, y, w.rows, P, 0, w.rows);
  if (w.dtype == 24) return q6g64_gemv(w, x, xbf16, xstride, y, w.rows, P, 0, w.rows);
  int threads = 512;
  uint64_t wpb = threads / 32;
  uint64_t blocks = (w.rows + wpb * 2 - 1) / (wpb * 2);
  if (g_dense_rowfast && w.dtype == 0 && w.rows < 64 && w.cols % 8 == 0 && w.cols >= 2048 &&
      xstride % 8 == 0) {
    // few-row bf16 (HC inject 4x10240 with bf16 x in spec verify, in_proj_a/b
    // 48x2560): one block per row. 8-bit dense only (4-bit hgn unchanged).
    return bf16_gemv_row_mp_st(P, xbf16, (const uint16_t*)w.data, x, y, w.rows,
                               w.cols, xstride, g_str);
  }
  if (w.dtype == 0 && (w.cols % 8) == 0 && w.cols >= 2048 && w.rows >= 64 &&
      (xbf16 ? (xstride % 8 == 0) : (xstride % 4 == 0))) {
    // 1-block-per-row (128t) avoids k_bf16_gemv_mr's P=8 VGPR spill cliff
    // (29 GB/s -> 190-218 GB/s on qkv/z/q/out_proj/lm_head across P=1..8).
    return bf16_gemv_brow_st(P, xbf16, (const uint16_t*)w.data, x, y, w.rows, w.cols, xstride,
                             g_str);
  }
  if (w.dtype == 0 && w.cols % 8 == 0) {
    if (P >= 1 && P <= 8) {
      const int bf_threads = 256;
      const uint64_t bf_blocks = (w.rows + 15) / 16;
      bf16_gemv_mr_st(P, xbf16, (const uint16_t*)w.data, x, y, w.rows,
                      w.cols, xstride, (int)bf_blocks, bf_threads, g_str);
      return true;
    }
    return false;
  }
  if (w.dtype == 7 && w.cols % 64 == 0) {
    if (P >= 1 && P <= 8) {
      const int q8_threads = 256;
      const uint64_t q8_blocks = (w.rows + 15) / 16;
      q8g64_gemv_mr_st(P, xbf16, w.data, x, y, w.rows, w.cols, xstride,
                       (int)q8_blocks, q8_threads, g_str);
      return true;
    }
    return false;
  }
  if (w.dtype == 25 && (w.rows & 3) == 0 && (w.cols & 127) == 0) {
    return q8g32_g4_wmma_st(P, xbf16, w.data, x, y, w.rows, w.cols, xstride, g_str);
  }
  if (w.dtype == 8 && w.cols % 32 == 0) {
    // LPR lanes per row (tools/q8g32_gemv_bench.cu, P=4): short rows (HC up
    // 320, shexp down 640 cols) want 8 lanes, long rows (out_proj 6144,
    // HC down 10240) a full wave, the 2560-col majority 16.
    const int8_t* q = (const int8_t*)w.data;
    const __half* s = (const __half*)(w.data + w.rows * w.cols);
    const int lpr = w.cols < 1024 ? 8
                  : (w.cols >= 4096 || (w.cols >= 2048 && w.cols % 1024 == 0)) ? 32 : 16;
    // bf16 x, few long rows (HC down 320x10240, out_proj 2560x6144 in spec
    // verify): one 128-thread block per row (bench P=4: 39->23 / 113->93 us).
    if (xbf16 && w.cols >= 4096 && w.rows <= 4096) {
      // Row-tiled (RPB=4): x fetched once per (group, block) instead of once
      // per row; bit-exact vs brow (ktest brow_r_bitexact). QWENOX_BROW_R=0
      // opt-out. Only for kBrowRMinP <= P <= kBrowRMaxP: it keeps x[P][32]
      // bf16 and RPB x P accumulators in registers (VGPR 221 at P=4, 256 +
      // spill from P=5; P=6/7/8 spill 98/181/240 regs), so at P >= 6 (γ >= 5
      // verify) it ran 1.5-4.8x slower than brow and the 8K γ=7 MTP round
      // went 110 -> 139 ms. At P=1/2 its lower occupancy loses to brow too.
      // tools/brow_bench.cu (cold weights, brow_r/brow): hc_down 320x10240
      // P1..8 = 1.09 1.03 .98 .87 .94 1.47 3.07 4.45, out_proj 2560x6144
      // 1.18 1.10 1.04 .90 .92 1.59 3.31 4.77. Other P fall through to brow
      // below (bit-identical results, so the range only changes speed).
      constexpr int kBrowRMinP = 3, kBrowRMaxP = 5;
      static const bool brow_r = [] {
        const char* e = getenv("QWENOX_BROW_R");
        return !e || e[0] != '0';
      }();
      if (brow_r && P >= kBrowRMinP && P <= kBrowRMaxP) {
        q8g32_gemv_brow_r_st(P, q, s, x, y, w.rows, w.cols, xstride, g_str);
        return true;
      }
      return q8g32_gemv_brow_st(P, q, s, x, y, w.rows, w.cols, xstride, g_str);
    }
    static const bool brow_f32 = [] {
      const char* e = getenv("QWENOX_BROW_F32");
      return !e || e[0] != '0';
    }();
    if (!xbf16 && brow_f32 && w.cols >= 4096 && w.rows <= 4096) {
      return q8g32_gemv_brow_f32_st(P, q, s, x, y, w.rows, w.cols, xstride, g_str);
    }
    q8g32_gemv_multi_st(P, xbf16, lpr, q, s, x, y, w.rows, w.cols, xstride, g_str);
    return true;
  }
  if (w.dtype != 5) return false;
  const uint8_t* codes = w.data + 64;
  const uint8_t* scales = w.data + 64 + w.rows * w.cols / 2;
  if (xbf16)
    return q4cp_gemv_mr_st(P, true, codes, scales, (const float*)w.data, x, y,
                           w.rows, w.cols, w.scale_stride, xstride, (int)blocks,
                           threads, g_str);
  else
    return q4cp_gemv_mr_st(P, false, codes, scales, (const float*)w.data, x, y,
                           w.rows, w.cols, w.scale_stride, xstride, (int)blocks,
                           threads, g_str);
}

static int ht4_wmma_minp() {
  static const int v = [] {
    const char* e = getenv("QWENOX_HT_WMMA_MINP");
    if (e && *e) return std::max(1, atoi(e));
    return vseg_multi() ? 1 : 3;
  }();
  return v;
}
static bool gemv_multi_q4cp(const WView& w, const void* x, float* y, int P,
                            uint64_t xstride, bool xbf16 = false) {
  if (getenv("QWENOX_NO_GEMVMR")) return false;
  if (P < 1 || P > gemvmr_maxp()) return false;
  if (!xstride) xstride = w.cols;
  if (xbf16) {
    if (xstride % 8 || (((uintptr_t)x | (uintptr_t)y) & 15)) return false;
  } else if (xstride % 4 || (((uintptr_t)x | (uintptr_t)y) & 15))
    return false;
  if (is_ht_dtype(w.dtype) && dense_wmma_on()) {
    // dtype 16 (ht) keeps WMMA for P >= 1 to preserve full P=1..48 row invariance;
    // dtype 26/27 (ht4r/ht4n) uses k_ht_gemv for P <= 2 in single-stream and WMMA for P >= 3.
    const int minp = (w.dtype == 26 || w.dtype == 27) ? ht4_wmma_minp() : 1;
    if (P >= minp)
      return ht_wmma(w, x, xbf16, xstride, y, w.rows, P, 0, w.rows);
  }
  if (w.dtype == 24 && dense_wmma_hc_on() &&
      q6g64_wmma(w, x, xbf16, xstride, y, w.rows, P, 0, w.rows))
    return true;
  if (w.dtype == 8 && (P > 8 || vseg_multi()) && dense_wmma_q8_on() &&
      q8g32_wmma(w, x, xbf16, xstride, y, w.rows, P, 0, w.rows))
    return true;
  // GGUF native dense: P >= 2 -> k_ggd_wmma (one weight pass, row-invariant
  // across P and rendezvous widths); P = 1 keeps the P = 1 GEMV (faster there;
  // same decode-vs-verify family split as q8g32). The GEMV fallback below is
  // reachable only when the WMMA config refuses the shape outright (a
  // shape-static decision, so the per-shape family choice stays consistent).
  if (ggd_dtype(w.dtype)) {
    // IQ4_NL P <= 8 and single-slot Q6_K P <= 5: single-launch k_ggd_gemv
    // avoids WMMA's 16-row tile waste and split-K reduce launch overhead.
    const int wmma_min_p =
        (w.dtype == ggd::kDtypeBase + ggd::kIQ4NL) ? 9
        : (!vseg_multi() && w.dtype == ggd::kDtypeBase + ggd::kQ6K) ? 6
        : 2;
    if (P >= wmma_min_p && dense_wmma_gg_on() &&
        ggd_wmma(w, x, xbf16, xstride, y, w.rows, P, 0, w.rows))
      return true;
    return ggd_gemv(w, x, xbf16, xstride, y, w.rows, P, 0, w.rows);
  }
  if (P <= 8) return gemv_multi_q4cp_le8(w, x, y, P, xstride, xbf16);
  static const bool bf16_mp = [] {
    const char* e = getenv("QWENOX_BF16_MP");
    return !e || e[0] != '0';
  }();
  if (bf16_mp && w.dtype == 0 && w.cols % 8 == 0 && P <= 48) {
    if (g_dense_rowfast && w.rows < 64 && w.cols >= 2048 && xstride % 8 == 0)
      return bf16_gemv_row_mp_wide_st(P, xbf16, (const uint16_t*)w.data, x, y, w.rows, w.cols,
                                      xstride, g_str);
    if (w.cols >= 2048 && w.rows >= 64 && (xbf16 ? (xstride % 8 == 0) : (xstride % 4 == 0)))
      return bf16_gemv_brow_mp_st(P, xbf16, (const uint16_t*)w.data, x, y, w.rows, w.cols, xstride,
                                  g_str);
    return bf16_gemv_mr_mp_st(P, xbf16, (const uint16_t*)w.data, x, y, w.rows, w.cols, xstride,
                              g_str);
  }
  // P > 8: chunked passes of ≤ 8 rows re-read the weight per pass
  // (0.5-0.75 B/elem/pass vs ~4.5 B/elem for deq+WMMA, so the crossover is
  // empirical; v2 A/B in logs/gemvmr_sweep_*.log: P=16 −21~−24% wall,
  // P=24 −6.4%, P=32 +8%). y rows per pass stay contiguous (w.rows is a
  // multiple of 16 for every shape on the decode path), so the 16-byte
  // alignment of y carries over to each chunk.
  static bool mrlog = false;
  if (!mrlog) {
    mrlog = true;
    fprintf(stderr, "gemvmr: chunked multi-row gemv P<=%d (QWENOX_GEMVMR_MAXP)\n",
            gemvmr_maxp());
  }
  for (int off = 0; off < P; off += 8) {
    const int pn = std::min(8, P - off);
    const void* xp = xbf16 ? (const void*)((const uint16_t*)x + (size_t)off * xstride)
                           : (const void*)((const float*)x + (size_t)off * xstride);
    float* yp = y + (size_t)off * w.rows;
    if (!gemv_multi_q4cp_le8(w, xp, yp, pn, xstride, xbf16)) return false;
  }
  return true;
}

