// kvstat.h — 引擎内实时 KV 页池与槽位上下文快照。
// 由持有 GPU 的推理线程在页表/槽位/rckpt 变更处发布，并随 prefill/decode
// 50ms 节拍增量更新当前槽位 token 进度；控制连接的 KVSTAT 动词只读本快照，
// 不抢 GPU 锁、不阻塞推理。
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

struct KvSlotSnap {
  int slot = 0;
  bool busy = false;
  std::string stage = "empty";  // empty / cached / prefill / decode / busy
  int64_t req_id = 0;
  int tokens = 0;           // 当前槽位持有的实时上下文 token 数
  int prompt_tokens = 0;    // 当前/最近一次请求的 prompt token 数
  int mapped_pages = 0;     // 映射到池里的物理页数（非分页模式为 0）
  int mapped_tokens = 0;    // 映射容量 token 数（分页=mapped_pages*page_tokens，非分页=tokens）
  int shared_pages = 0;     // 其中 ref > 1 的共享页数
  int exclusive_pages = 0;  // 其中仅本槽位引用的独占页数
  int reserved_pages = 0;   // 活跃时准入预留页数（空闲为 0）
  int max_tokens = 0;       // 单槽上下文上限（maxctx）
  bool mtp_live = false;    // MTP KV 是否处于可续跑 lockstep 状态
};

struct KvPoolSnap {
  uint64_t ts_ms = 0;
  bool paged = false;
  int page_tokens = 256;
  int nslots = 1;
  int slot_ctx = 0;
  int pool_pages = 0;
  int pool_tokens = 0;
  int used_pages = 0;
  int used_tokens = 0;
  int free_pages = 0;
  int free_tokens = 0;
  // 互斥且可相加的物理页拆解：active + idle_slot + rckpt_only == used_pages
  int active_pages = 0;      // 至少被 1 个活跃槽位映射的物理页
  int idle_slot_pages = 0;   // 未被活跃槽位映射、但被空闲槽位缓存的物理页
  int rckpt_only_pages = 0;  // 未被任何槽位映射、仅被 RAM 检查点钉住的物理页
  int shared_pages = 0;      // ref > 1 的共享物理页总数（多槽或槽+rckpt 共享）
  int rckpt_pinned_pages = 0;  // 至少被 1 个 RAM 检查点钉住的物理页总数（含与槽位共享）
  int reserved_pages = 0;    // 活跃槽位准入预留总页数（sum(max(reserved, mapped))）
  long long cow_count = 0;
  std::string kv_type;
  std::string mtp_kv_type;
  bool rckpt_enabled = false;
  int rckpt_states = 0;
  int rckpt_cap = 0;
  int rckpt_nodes = 0;
  std::vector<KvSlotSnap> slots;
};

namespace kvstat {

struct SlotPagesView {
  bool busy = false;
  int reserved = 0;
  const int* tab = nullptr;
  int mapped = 0;
};

inline uint64_t now_ms() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

// 基于 KvPagePool 的 ref 数组与各槽位逻辑页表，精确拆分物理页归属。
// 不变量：active_pages + idle_slot_pages + rckpt_only_pages == used_pages，
//         used_pages + free_pages == pool_pages。
inline void compute_paged_breakdown(int pool_pages, int page_tokens,
                                    const uint16_t* ref,
                                    const std::vector<SlotPagesView>& views,
                                    KvPoolSnap* snap) {
  if (!snap) return;
  snap->paged = true;
  snap->page_tokens = page_tokens > 0 ? page_tokens : 256;
  snap->pool_pages = std::max(0, pool_pages);
  snap->pool_tokens = snap->pool_pages * snap->page_tokens;
  snap->used_pages = 0;
  snap->free_pages = 0;
  snap->active_pages = 0;
  snap->idle_slot_pages = 0;
  snap->rckpt_only_pages = 0;
  snap->shared_pages = 0;
  snap->rckpt_pinned_pages = 0;
  snap->reserved_pages = 0;

  const size_t np = (size_t)snap->pool_pages;
  std::vector<uint16_t> active_cnt(np, 0);
  std::vector<uint16_t> idle_cnt(np, 0);

  const size_t nslots = std::min(views.size(), snap->slots.size());
  for (size_t s = 0; s < nslots; s++) {
    const SlotPagesView& v = views[s];
    KvSlotSnap& out = snap->slots[s];
    const int mapped = std::max(0, v.mapped);
    out.mapped_pages = mapped;
    out.mapped_tokens = mapped * snap->page_tokens;
    out.shared_pages = 0;
    out.exclusive_pages = 0;
    out.reserved_pages = v.busy ? std::max(0, v.reserved) : 0;
    if (v.busy) snap->reserved_pages += std::max(out.reserved_pages, mapped);
    if (!v.tab || !ref) continue;
    for (int lp = 0; lp < mapped; lp++) {
      const int p = v.tab[lp];
      if (p < 0 || (size_t)p >= np) continue;
      if (v.busy)
        active_cnt[(size_t)p]++;
      else
        idle_cnt[(size_t)p]++;
      if (ref[(size_t)p] > 1)
        out.shared_pages++;
      else if (ref[(size_t)p] == 1)
        out.exclusive_pages++;
    }
  }

  if (ref) {
    for (size_t p = 0; p < np; p++) {
      const uint16_t r = ref[p];
      if (r == 0) {
        snap->free_pages++;
        continue;
      }
      snap->used_pages++;
      if (r > 1) snap->shared_pages++;
      const uint32_t sc = (uint32_t)active_cnt[p] + (uint32_t)idle_cnt[p];
      if (r > sc) snap->rckpt_pinned_pages++;
      if (active_cnt[p] > 0)
        snap->active_pages++;
      else if (idle_cnt[p] > 0)
        snap->idle_slot_pages++;
      else
        snap->rckpt_only_pages++;
    }
  } else {
    snap->free_pages = snap->pool_pages;
  }
  snap->used_tokens = snap->used_pages * snap->page_tokens;
  snap->free_tokens = snap->free_pages * snap->page_tokens;
}

inline std::mutex& mtx() {
  static std::mutex m;
  return m;
}

inline KvPoolSnap& store() {
  static KvPoolSnap s;
  return s;
}

inline void publish(KvPoolSnap snap) {
  snap.ts_ms = now_ms();
  std::lock_guard<std::mutex> lk(mtx());
  store() = std::move(snap);
}

// 高频轻量化更新：仅刷新活跃槽位当前已处理的 token 位置与阶段（50ms 节拍），
// 不重扫页表。非分页模式同步更新总用量。
inline void update_slot_progress(int slot, int tokens, const char* stage) {
  if (slot < 0) return;
  std::lock_guard<std::mutex> lk(mtx());
  KvPoolSnap& st = store();
  if ((size_t)slot >= st.slots.size()) return;
  KvSlotSnap& sl = st.slots[(size_t)slot];
  if (!sl.busy) return;
  const int clamped = std::max(0, tokens);
  sl.tokens = clamped;
  if (stage && *stage) sl.stage = stage;
  if (!st.paged) {
    sl.mapped_tokens = clamped;
    int total = 0;
    for (const auto& s : st.slots) total += s.tokens;
    st.used_tokens = std::min(st.pool_tokens, total);
    st.free_tokens = std::max(0, st.pool_tokens - st.used_tokens);
  }
  st.ts_ms = now_ms();
}

inline KvPoolSnap snapshot() {
  std::lock_guard<std::mutex> lk(mtx());
  return store();
}

inline void append_escaped(std::string& out, const std::string& s) {
  out.push_back('"');
  static const char* kHex = "0123456789abcdef";
  for (unsigned char ch : s) {
    switch (ch) {
      case '\"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (ch < 0x20) {
          out += "\\u00";
          out.push_back(kHex[ch >> 4]);
          out.push_back(kHex[ch & 15]);
        } else {
          out.push_back((char)ch);
        }
    }
  }
  out.push_back('"');
}

inline std::string to_json(const KvPoolSnap& s) {
  std::string o;
  o.reserve(512 + s.slots.size() * 192);
  char b[512];
  std::snprintf(
      b, sizeof b,
      "{\"ts_ms\":%llu,\"paged\":%s,\"page_tokens\":%d,\"nslots\":%d,\"slot_ctx\":%d,"
      "\"pool_pages\":%d,\"pool_tokens\":%d,\"used_pages\":%d,\"used_tokens\":%d,"
      "\"free_pages\":%d,\"free_tokens\":%d,\"active_pages\":%d,\"active_tokens\":%d,"
      "\"idle_slot_pages\":%d,\"idle_slot_tokens\":%d,\"rckpt_only_pages\":%d,"
      "\"rckpt_only_tokens\":%d,\"shared_pages\":%d,\"shared_tokens\":%d,"
      "\"rckpt_pinned_pages\":%d,\"rckpt_pinned_tokens\":%d,"
      "\"reserved_pages\":%d,\"reserved_tokens\":%d,\"cow_count\":%lld,\"kv_type\":",
      (unsigned long long)s.ts_ms, s.paged ? "true" : "false", s.page_tokens,
      s.nslots, s.slot_ctx, s.pool_pages, s.pool_tokens, s.used_pages, s.used_tokens,
      s.free_pages, s.free_tokens, s.active_pages, s.active_pages * s.page_tokens,
      s.idle_slot_pages, s.idle_slot_pages * s.page_tokens, s.rckpt_only_pages,
      s.rckpt_only_pages * s.page_tokens, s.shared_pages, s.shared_pages * s.page_tokens,
      s.rckpt_pinned_pages, s.rckpt_pinned_pages * s.page_tokens,
      s.reserved_pages, s.reserved_pages * s.page_tokens, s.cow_count);
  o += b;
  append_escaped(o, s.kv_type);
  o += ",\"mtp_kv_type\":";
  append_escaped(o, s.mtp_kv_type);
  std::snprintf(
      b, sizeof b,
      ",\"rckpt\":{\"enabled\":%s,\"states\":%d,\"cap\":%d,\"nodes\":%d,\"pinned_pages\":%d},\"slots\":[",
      s.rckpt_enabled ? "true" : "false", s.rckpt_states, s.rckpt_cap, s.rckpt_nodes,
      s.rckpt_pinned_pages);
  o += b;
  for (size_t i = 0; i < s.slots.size(); i++) {
    const KvSlotSnap& sl = s.slots[i];
    if (i) o.push_back(',');
    std::snprintf(b, sizeof b, "{\"slot\":%d,\"busy\":%s,\"stage\":",
                  sl.slot, sl.busy ? "true" : "false");
    o += b;
    append_escaped(o, sl.stage);
    std::snprintf(
        b, sizeof b,
        ",\"req\":%lld,\"tokens\":%d,\"prompt_tokens\":%d,\"mapped_pages\":%d,"
        "\"mapped_tokens\":%d,\"shared_pages\":%d,\"exclusive_pages\":%d,"
        "\"reserved_pages\":%d,\"max_tokens\":%d,\"mtp_live\":%s}",
        (long long)sl.req_id, sl.tokens, sl.prompt_tokens, sl.mapped_pages,
        sl.mapped_tokens, sl.shared_pages, sl.exclusive_pages,
        sl.reserved_pages, sl.max_tokens, sl.mtp_live ? "true" : "false");
    o += b;
  }
  o += "]}";
  return o;
}

}  // namespace kvstat
