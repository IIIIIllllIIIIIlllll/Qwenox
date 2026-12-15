// parts/49_rckpt.inc — RAM checkpoint tier for KV/state reuse.
//
// llama.cpp-style PARTIAL_ONLY checkpoints: only the non-rollbackable
// recurrent (GDN) state is stored. The QSA KV/indexer caches are addressed
// by absolute position and stay valid while the checkpoint's tokens remain
// a prefix of the live token stream (m.chist) — that prefix check is the
// validity guard. kvsnap (51_host_cfg.inc) is the self-contained SSD tier:
// slower and sparse, but survives restarts and KV clobbering.
//
// A3 (QWENOX_KV_PAGED): a checkpoint also pins the physical KV pages of its
// prefix (refcount), so it stays valid after the live stream diverges —
// switching back to an earlier conversation remaps its pages instead of
// re-prefilling. Live writes into a shared page copy it first (kv_cow).
// When the page pool runs dry the LRU checkpoint is evicted (evict_one).
//
// B0: the MTP KV/keys are pool layer nqsa, so the pinned pages carry them
// too. A checkpoint taken while the MTP layer is in lockstep (mtp_pos ==
// pos-1, rows [0, pos-1) ingested) also stores the MTP stream state (d_R =
// h_{pos-1}, d_miraw, mtp_pos); restoring it keeps speculation available
// (the cont boundary step pairs d_R with the first new token).

// Image placeholder ids present? A prefix without them is plain text KV:
// set_mrope gives the text before the first image positions {p,p,p}, which
// ensure_rope_cs turns into exactly the plain-RoPE table, so such a prefix
// is reusable by text and vision requests alike, whatever the images.
static inline bool is_image_pad_tok(int64_t id) {
  return id == 248056 || id == 248057;
}

template <class T>
static bool has_image_tok(const T* t, size_t n) {
  for (size_t i = 0; i < n; i++)
    if (is_image_pad_tok(t[i])) return true;
  return false;
}

template <class T>
static size_t count_image_runs(const T* t, size_t n) {
  size_t runs = 0;
  for (size_t i = 0; i < n; i++) {
    const bool cur = is_image_pad_tok(t[i]);
    const bool prev = (i > 0) && is_image_pad_tok(t[i - 1]);
    if (cur && !prev) runs++;
  }
  return runs;
}

// True when cutting at `pos` splits an image/video placeholder run in two.
template <class T>
static bool is_inside_image_run(const T* t, size_t n, size_t pos) {
  return pos > 0 && pos < n && is_image_pad_tok(t[pos - 1]) && is_image_pad_tok(t[pos]);
}

namespace rckpt {

// aggr 10-05: checkpoint state lives in pooled pinned host buffers and is
// captured with hipMemcpyAsync on g_str (stream-ordered: the next segment's
// kernels that overwrite d_S run after the DMA). The old pageable
// std::vector path (resize = 113 MB zero-fill + page faults, then a bounced
// synchronous D2H) cost ~38 ms per save, twice per request on the TTFT path
// (snapshot cut + prompt end). Saves are async; no synchronous mode remains.
struct PinBuf {
  float* p = nullptr;
  size_t n = 0;
  PinBuf() = default;
  PinBuf(const PinBuf&) = delete;
  PinBuf& operator=(const PinBuf&) = delete;
  PinBuf(PinBuf&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
  PinBuf& operator=(PinBuf&& o) noexcept {
    if (this != &o) {
      put();
      p = o.p;
      n = o.n;
      o.p = nullptr;
      o.n = 0;
    }
    return *this;
  }
  ~PinBuf() { put(); }
  bool get(size_t cnt);
  void put();
  float* data() const { return p; }
  size_t size() const { return n; }
  bool empty() const { return n == 0; }
};
// Pool of free pinned buffers. hipHostMalloc of the 113 MB S buffer costs
// ~20 ms (plus first-touch), the DMA itself 1.4 ms, so prewarm() fills the
// pool from a background thread at serve start.
static std::mutex g_pool_mu;
static std::vector<std::pair<float*, size_t>>& pin_pool() {
  static std::vector<std::pair<float*, size_t>> v;
  return v;
}
static size_t g_pool_per_size = 12;
bool PinBuf::get(size_t cnt) {
  put();
  {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    auto& pool = pin_pool();
    for (size_t i = 0; i < pool.size(); i++)
      if (pool[i].second == cnt) {
        p = pool[i].first;
        n = cnt;
        pool.erase(pool.begin() + (long)i);
        return true;
      }
  }
  void* q = nullptr;
  if (hipHostMalloc(&q, cnt * 4, hipHostMallocDefault) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  p = (float*)q;
  n = cnt;
  return true;
}
void PinBuf::put() {
  if (!p) return;
  {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    auto& pool = pin_pool();
    size_t same = 0;
    for (auto& e : pool) same += e.second == n;
    if (same < g_pool_per_size) {
      pool.push_back({p, n});
      p = nullptr;
    }
  }
  if (p) (void)hipHostFree(p);
  p = nullptr;
  n = 0;
}
static bool d2h(PinBuf& b, const void* src, size_t cnt) {
  if (!b.get(cnt)) return false;
  if (cnt % 4 == 0 && (((uintptr_t)src & 15) == 0)) {
    void* dp = nullptr;
    if (hipHostGetDevicePointer(&dp, b.p, 0) == hipSuccess && dp &&
        (((uintptr_t)dp & 15) == 0)) {
      const size_t n4 = cnt / 4;
      launch_k_cut_copy_f32x4((unsigned)((n4 + 255) / 256), 256, 0, g_str, (float4*)dp, (const float4*)src, n4);
      return true;
    }
    (void)hipGetLastError();
  }
  return hipMemcpyAsync(b.p, src, cnt * 4, hipMemcpyDeviceToHost, g_str) == hipSuccess;
}

struct Ck {
  std::vector<int> toks;  // tokens covered (for fill_temp / legacy callers; tree nodes reconstruct on restore)
  int pos = 0, ringpos = 0;
  PinBuf s, convst, ring, iraw;  // pinned host copies, ~118 MB total
  std::vector<int> pages;  // A3: pinned KV pages for rows [0, pos) (paged only)
  bool mtp_ok = false;     // B0: MTP state below is valid (lockstep at save)
  int mtp_pos = 0;
  PinBuf mR, miraw;  // d_R (h_{pos-1}), d_miraw
  // M-RoPE guard (KVS2 meta semantics): placeholder ids are pixel-agnostic,
  // so a vision checkpoint only matches the same grids and patch hash. A
  // checkpoint without image tokens is saved as text (mrope false) and
  // matches any request.
  bool mrope = false;
  int rope_delta = 0;
  uint64_t img_hash = 0;
  std::vector<std::array<int, 3>> grids;
};

// SGLang MambaRadixCache-aligned Radix Tree for Hybrid QSA+GDN+MTP caching.
//
// Dual-Pool & Dual-Eviction:
//   1. KV Page Pool (VRAM, KvPagePool): pinned per restorable node via refcount
//      (shared prefix pages cost zero extra VRAM; partial tail pages use kv_cow).
//      When VRAM pool runs dry, evict_one() evicts the oldest LEAF-MOST restorable
//      node (leaf-to-root LRU, protecting shared branch ancestors like system prompts).
//   2. GDN Recurrent State Pool (UMA pinned host RAM, ~118 MB/state, cap = g_cap):
//      Independent priority-tiered eviction when state count reaches g_cap:
//        - Tier 0 (evict first): redundant linear-chain intermediate states
//          (children.size() == 1, !pinned_hint, hit_count == 0, has state descendant).
//          Collapsing them frees 118 MB/node while keeping both the session leaf
//          and the shared root/system-prompt branch node intact.
//        - Tier 1: cold leaves or single-use non-branch nodes (LRU).
//        - Tier 2 (protect): branch nodes (children.size() >= 2), pinned_hint
//          (system prompt / fork cut), or repeatedly hit nodes (hit_count >= 2) (LRU).
struct RadixNode {
  int id = 0;
  RadixNode* parent = nullptr;
  // Edge key slice from parent to this node: non-negative values are real token
  // IDs; negative values tag image/video pad runs with a 62-bit mix of the
  // image's grid and patch hash (bit 62 = video pad), so same-resolution
  // different images branch cleanly instead of colliding on 248056.
  std::vector<int64_t> key;
  size_t depth = 0;      // total tokens from root to end of this node
  std::unordered_map<int64_t, std::unique_ptr<RadixNode>> children;
  std::unique_ptr<Ck> state;  // non-null iff this node holds a restorable GDN+KV checkpoint
  uint64_t last_access = 0;
  uint32_t hit_count = 0;
  bool pinned_hint = false;  // system-prompt / fork-point protection hint
};

static int64_t encode_pad_key(int tok, const std::array<int, 3>* grid, uint64_t img_h) {
  uint64_t h = img_h ^ 0x9e3779b97f4a7c15ULL;
  if (grid) {
    h ^= (uint64_t)(uint32_t)(*grid)[0] * 0xbf58476d1ce4e5b9ULL;
    h ^= (uint64_t)(uint32_t)(*grid)[1] * 0x94d049bb133111ebULL;
    h ^= (uint64_t)(uint32_t)(*grid)[2] * 0xd6e8feb86659fd93ULL;
  }
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ULL;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebULL;
  h ^= h >> 31;
  const uint64_t vid_bit = (tok == 248057) ? (1ULL << 62) : 0ULL;
  return (int64_t)((1ULL << 63) | vid_bit | (h & 0x3fffffffffffffffULL));
}

static inline int decode_key_tok(int64_t k) {
  if (k >= 0) return (int)k;
  return ((uint64_t)k & (1ULL << 62)) ? 248057 : 248056;
}

static std::vector<int64_t> build_keys(
    const int* toks, size_t n,
    const std::vector<std::array<int, 3>>* grids,
    const std::vector<uint64_t>* single_hashes) {
  std::vector<int64_t> out(n);
  size_t gi = 0;
  int64_t cur_tag = 0;
  for (size_t i = 0; i < n; i++) {
    const int t = toks[i];
    if (!is_image_pad_tok(t)) {
      out[i] = (int64_t)t;
      continue;
    }
    const bool start = (i == 0) || !is_image_pad_tok(toks[i - 1]);
    if (start) {
      const std::array<int, 3>* gp =
          (grids && gi < grids->size()) ? &(*grids)[gi] : nullptr;
      const uint64_t sh =
          (single_hashes && gi < single_hashes->size()) ? (*single_hashes)[gi] : 0;
      cur_tag = encode_pad_key(t, gp, sh);
      gi++;
    }
    out[i] = cur_tag;
  }
  return out;
}

static size_t g_cap = [] {
  if (const char* v = getenv("QWENOX_RCKPT_MAX"))
    return (size_t)std::max(0, atoi(v));
  if (const char* gb = getenv("QWENOX_RCKPT_MEM_GB")) {
    double g = atof(gb);
    if (g <= 0.0) return (size_t)0;
    // ~118 MB per GDN+MTP state
    return (size_t)std::max(1.0, (g * 1024.0) / 118.0);
  }
  return (size_t)16;
}();
static const bool g_on = [] {
  const char* v = getenv("QWENOX_RCKPT");
  return g_cap != 0 && (!v || atoi(v) != 0);
}();
static const size_t g_min_tokens = [] {
  const char* v = getenv("QWENOX_RCKPT_MIN");
  return v ? (size_t)std::max(0L, atol(v)) : (size_t)512;
}();

static std::unique_ptr<RadixNode> g_root;
static std::unordered_map<int, RadixNode*> g_by_id;
static int g_next_id = 1;
static uint64_t g_clock = 0;
static size_t g_state_count = 0;
static size_t g_node_count = 0;
static GpuModel* g_m = nullptr;  // set on the first save
static bool g_pin = false;       // A3: checkpoints own their KV pages

static RadixNode* ensure_root() {
  if (!g_root) {
    g_root = std::make_unique<RadixNode>();
    g_root->id = 0;
    g_root->depth = 0;
  }
  return g_root.get();
}

static void release_state(RadixNode* n) {
  if (!n || !n->state) return;
  if (g_m && !n->state->pages.empty()) g_m->kv_unpin(n->state->pages);
  n->state->pages.clear();
  n->state.reset();
  if (g_state_count > 0) g_state_count--;
}

// Reconstruct full token sequence from root to node `n`.
static std::vector<int> reconstruct_toks(const RadixNode* n) {
  std::vector<const RadixNode*> chain;
  for (const RadixNode* cur = n; cur && cur->parent; cur = cur->parent)
    chain.push_back(cur);
  std::vector<int> out;
  out.reserve(n ? n->depth : 0);
  for (size_t i = chain.size(); i-- > 0;)
    for (int64_t k : chain[i]->key) out.push_back(decode_key_tok(k));
  return out;
}

// Bump LRU timestamp along the entire path from `n` up to root so shared
// ancestors (e.g. system prompt) stay hot whenever any descendant is active.
static void touch_path(RadixNode* n) {
  const uint64_t now = ++g_clock;
  for (RadixNode* cur = n; cur && cur->parent; cur = cur->parent)
    cur->last_access = now;
}

// Delete an empty leaf node and compact any single-child stateless internal
// nodes upward so the Radix Tree stays minimal.
static void cleanup_upward(RadixNode* n) {
  while (n && n->parent) {
    RadixNode* p = n->parent;
    if (!n->state && n->children.empty()) {
      const int64_t k0 = n->key[0];
      g_by_id.erase(n->id);
      if (g_node_count > 0) g_node_count--;
      p->children.erase(k0);
      n = p;
      continue;
    }
    if (!n->state && n->children.size() == 1) {
      auto it = n->children.begin();
      std::unique_ptr<RadixNode> ch = std::move(it->second);
      n->children.clear();
      // Merge n->key + ch->key into ch->key
      std::vector<int64_t> merged;
      merged.reserve(n->key.size() + ch->key.size());
      merged.insert(merged.end(), n->key.begin(), n->key.end());
      merged.insert(merged.end(), ch->key.begin(), ch->key.end());
      ch->key = std::move(merged);
      ch->parent = p;
      const int64_t k0 = n->key[0];
      g_by_id.erase(n->id);
      if (g_node_count > 0) g_node_count--;
      p->children[k0] = std::move(ch);
      n = p;
      continue;
    }
    break;
  }
}

static bool has_state_descendant(const RadixNode* n) {
  for (const auto& kv : n->children) {
    const RadixNode* ch = kv.second.get();
    if (ch->state || has_state_descendant(ch)) return true;
  }
  return false;
}

// Dual-Eviction Pool A: GDN Recurrent State Pool eviction (independent of KV).
// Priority tiers (lower tier evicted first, LRU within tier):
//   Tier 0: redundant linear-chain intermediate state (children==1, !hint, hits==0, has state descendant)
//   Tier 1: cold leaf or non-branch state
//   Tier 2: protected branch node (children>=2) / pinned_hint / high-reuse (hits>=2)
static bool evict_gdn_state(RadixNode* exclude = nullptr) {
  if (!g_root || g_state_count == 0) return false;
  RadixNode* best = nullptr;
  int best_tier = 99;
  uint64_t best_lru = UINT64_MAX;

  std::function<void(RadixNode*)> dfs = [&](RadixNode* n) {
    if (n->state && n != exclude) {
      int tier = 1;
      const bool is_branch = n->children.size() >= 2;
      const bool has_desc = has_state_descendant(n);
      if (is_branch || n->pinned_hint || n->hit_count >= 2) {
        tier = 2;
      } else if (n->children.size() == 1 && n->hit_count == 0 && has_desc) {
        tier = 0;
      } else {
        tier = 1;
      }
      if (!best || tier < best_tier ||
          (tier == best_tier && n->last_access < best_lru)) {
        best = n;
        best_tier = tier;
        best_lru = n->last_access;
      }
    }
    for (auto& kv : n->children) dfs(kv.second.get());
  };
  dfs(g_root.get());
  if (!best) return false;
  fprintf(stderr,
          "[radix] evict_state(tier=%d): %zu tokens (hits=%u, children=%zu, hint=%d, states=%zu/%zu)\n",
          best_tier, best->depth, best->hit_count, best->children.size(),
          (int)best->pinned_hint, g_state_count - 1, g_cap);
  release_state(best);
  cleanup_upward(best);
  return true;
}

// Dual-Eviction Pool B: VRAM KV Page Pool pressure (called from GpuModel::kv_reserve / kv_cow).
// Leaf-to-root LRU eviction: always evict a leaf-most restorable node (one with no
// state-bearing descendants) so exclusive tail KV pages immediately return to KvPagePool
// while preserving shared branch ancestors (e.g. system prompt) as long as possible.
static bool evict_one(GpuModel& m) {
  if (!g_root || g_state_count == 0) return false;
  const int free_before = m.kv_pool.nfree();
  RadixNode* best = nullptr;
  int best_tier = 99;
  uint64_t best_lru = UINT64_MAX;

  std::function<void(RadixNode*)> dfs = [&](RadixNode* n) {
    bool child_has_state = false;
    for (auto& kv : n->children) {
      if (kv.second->state || has_state_descendant(kv.second.get()))
        child_has_state = true;
      dfs(kv.second.get());
    }
    if (n->state && !child_has_state) {
      // Leaf-most restorable node: prefer evicting unpinned/low-hit leaves first
      const int tier = (n->pinned_hint || n->hit_count >= 2) ? 1 : 0;
      if (!best || tier < best_tier ||
          (tier == best_tier && n->last_access < best_lru)) {
        best = n;
        best_tier = tier;
        best_lru = n->last_access;
      }
    }
  };
  dfs(g_root.get());
  if (!best) return false;
  const size_t toks_n = best->depth;
  const size_t pages_n = best->state->pages.size();
  release_state(best);
  cleanup_upward(best);
  const int freed = m.kv_pool.nfree() - free_before;
  fprintf(stderr,
          "[kvpage] radix evicted leaf (%zu tokens, %zu pinned pages, +%d free -> %d/%d, states=%zu/%zu)\n",
          toks_n, pages_n, freed, m.kv_pool.nfree(), m.kv_pool_pages, g_state_count, g_cap);
  return true;
}

// Insert or locate exact key sequence `keys` in the Radix Tree, splitting an
// edge if needed. Bumps last_access along the traversed path.
static RadixNode* insert_path(const std::vector<int64_t>& keys) {
  RadixNode* cur = ensure_root();
  const uint64_t now = ++g_clock;
  size_t off = 0;
  const size_t n = keys.size();
  while (off < n) {
    auto it = cur->children.find(keys[off]);
    if (it == cur->children.end()) {
      auto leaf = std::make_unique<RadixNode>();
      leaf->id = g_next_id++;
      leaf->parent = cur;
      leaf->key.assign(keys.begin() + (ptrdiff_t)off, keys.end());
      leaf->depth = n;
      leaf->last_access = now;
      RadixNode* raw = leaf.get();
      g_by_id[raw->id] = raw;
      g_node_count++;
      cur->children[keys[off]] = std::move(leaf);
      return raw;
    }
    RadixNode* ch = it->second.get();
    const size_t klen = ch->key.size();
    size_t l = 0;
    while (l < klen && off + l < n && ch->key[l] == keys[off + l]) l++;
    if (l == klen) {
      ch->last_access = now;
      cur = ch;
      off += klen;
      continue;
    }
    // Split edge `ch` at offset `l` (0 < l < klen): insert intermediate node `mid`
    auto mid = std::make_unique<RadixNode>();
    mid->id = g_next_id++;
    mid->parent = cur;
    mid->key.assign(ch->key.begin(), ch->key.begin() + (ptrdiff_t)l);
    mid->depth = cur->depth + l;
    mid->last_access = now;
    RadixNode* mid_raw = mid.get();
    g_by_id[mid_raw->id] = mid_raw;
    g_node_count++;

    // Detach `ch`, trim its prefix, re-attach under `mid`
    std::unique_ptr<RadixNode> ch_own = std::move(it->second);
    ch_own->key.erase(ch_own->key.begin(), ch_own->key.begin() + (ptrdiff_t)l);
    ch_own->parent = mid_raw;
    const int64_t ch_k0 = ch_own->key[0];
    mid_raw->children[ch_k0] = std::move(ch_own);
    it->second = std::move(mid);

    cur = mid_raw;
    off += l;
    // Loop continues: if off == n, returns mid_raw; else creates new child under mid_raw
  }
  return cur;
}

bool enabled() { return g_on; }
size_t cap() { return g_on ? g_cap : 0; }
size_t min_tokens() { return g_min_tokens; }

// Scale the GDN state pool cap for concurrent serving / enlarged KV pools when
// QWENOX_RCKPT_MAX and QWENOX_RCKPT_MEM_GB were left unset. Call before prewarm().
void scale_for_slots(int nslots, int pool_seqs) {
  if (!g_on) return;
  const int eff = std::max(nslots, pool_seqs);
  if (eff <= 1) return;
  const size_t want = std::min<size_t>(64, std::max<size_t>(16, (size_t)eff * 8));
  if (g_cap < want) {
    const char* vmax = getenv("QWENOX_RCKPT_MAX");
    const char* vgb = getenv("QWENOX_RCKPT_MEM_GB");
    if (!vmax && !vgb) {
      g_cap = want;
      fprintf(stderr, "[radix] scaled GDN state cap to %zu (%d slots, %d-seq KV pool, min_tokens=%zu)\n",
              g_cap, nslots, pool_seqs, g_min_tokens);
    }
  }
}

// Background-fill the pinned pool with a modest warm set (capped at 12 so we
// don't eagerly allocate 7+ GB at startup; extra buffers allocate on demand).
void prewarm(bool with_mtp) {
  if (!g_on) return;
  const int nqsa = g_cfg.layers / 4, ngdn = g_cfg.layers - nqsa;
  const int hv = g_cfg.gdn_hv, nqkv = g_cfg.gdn_nqkv(), rb = g_cfg.rb();
  std::vector<size_t> sizes = {(size_t)ngdn * hv * 128 * 128, (size_t)ngdn * 3 * nqkv,
                               (size_t)9 * rb, (size_t)nqsa * 512};
  if (with_mtp) {
    sizes.push_back((size_t)g_cfg.branches * g_cfg.d);
    sizes.push_back(4 * 128);
  }
  const size_t warm_sets = std::min<size_t>(g_cap + 2, 12);
  g_pool_per_size = std::min<size_t>(g_cap + 4, 24);
  std::thread([sizes, warm_sets] {
    hip_use_selected_device();
    for (size_t s = 0; s < warm_sets; s++)
      for (size_t cnt : sizes) {
        void* q = nullptr;
        if (hipHostMalloc(&q, cnt * 4, hipHostMallocDefault) != hipSuccess) {
          (void)hipGetLastError();
          return;
        }
        memset(q, 0, cnt * 4);  // first touch off the request path
        std::lock_guard<std::mutex> lk(g_pool_mu);
        pin_pool().push_back({(float*)q, cnt});
      }
  }).detach();
}

// Drop checkpoints whose KV prefix the live state no longer holds (non-paged A2
// mode only). In paged A3 mode, checkpoints own their KV pages via refcount.
static void erase_subtree(RadixNode* n) {
  for (auto& kv : n->children) erase_subtree(kv.second.get());
  n->children.clear();
  release_state(n);
  if (n->parent) {
    g_by_id.erase(n->id);
    if (g_node_count > 0) g_node_count--;
  }
}

void prune(const std::vector<int64_t>& chist) {
  if (g_pin || !g_root) return;
  std::function<void(RadixNode*, size_t)> walk = [&](RadixNode* n, size_t off) {
    for (auto it = n->children.begin(); it != n->children.end();) {
      RadixNode* ch = it->second.get();
      const size_t klen = ch->key.size();
      bool ok = (off + klen <= chist.size());
      if (ok) {
        for (size_t i = 0; i < klen; i++) {
          if (chist[off + i] != decode_key_tok(ch->key[i])) {
            ok = false;
            break;
          }
        }
      }
      if (!ok) {
        erase_subtree(ch);
        it = n->children.erase(it);
      } else {
        walk(ch, off + klen);
        ++it;
      }
    }
  };
  walk(g_root.get(), 0);
}

// `mtp`: the caller ingested the MTP layer in lockstep with this prefix.
// `pre_s`: optional pre-captured GDN S buffer (in-pass cut DMA'd directly into PinBuf).
// `pinned_hint`: protect this node as a high-value branch point (e.g. system prompt / fork cut).
// Returns true when a checkpoint for exactly these tokens is cached after the call.
static bool save_impl(GpuModel& m, const std::vector<int>& toks, bool mtp,
                      PinBuf* pre_s, bool pinned_hint = false) {
  if (!g_on || toks.size() < g_min_tokens || toks.size() != (size_t)m.pos)
    return false;
  crashdiag::note("rckpt save %zu tokens (mtp %d)", toks.size(), (int)mtp);
  if (!g_m) {
    g_m = &m;
    g_pin = m.kv_paged;
    if (g_pin) m.kv_evict_fn = &evict_one;
  }
  const int nqsa = g_cfg.layers / 4, ngdn = g_cfg.layers - nqsa;
  const bool mtp_ok = mtp && m.kv_nl > nqsa && m.mtp_pos == m.pos - 1;
  const size_t n_imgs = m.mrope_active_
                            ? std::min(count_image_runs(toks.data(), toks.size()),
                                       m.mrope_grids_.size())
                            : 0;
  const bool req_mrope = n_imgs > 0;
  const uint64_t prefix_ih =
      (req_mrope && n_imgs < m.img_prefix_hashes_.size())
          ? m.img_prefix_hashes_[n_imgs]
          : (req_mrope ? m.img_hash_ : 0);

  prune(m.chist);
  const std::vector<int64_t> keys = build_keys(
      toks.data(), toks.size(),
      req_mrope ? &m.mrope_grids_ : nullptr,
      req_mrope ? &m.img_single_hashes_ : nullptr);
  RadixNode* node = insert_path(keys);
  if (pinned_hint) node->pinned_hint = true;

  if (node->state) {
    const Ck& ex = *node->state;
    const bool same_vis =
        (ex.mrope == req_mrope) &&
        (!req_mrope ||
         (ex.img_hash == prefix_ih && ex.grids.size() == n_imgs &&
          std::equal(ex.grids.begin(), ex.grids.end(), m.mrope_grids_.begin())));
    if (same_vis && (ex.mtp_ok || !mtp_ok)) {
      touch_path(node);
      return true;
    }
    // Upgrade (!mtp_ok -> mtp_ok) or vision image changed: replace state
    release_state(node);
  }

  auto ck = std::make_unique<Ck>();
  ck->pos = m.pos;
  ck->ringpos = m.ple_ringpos;
  const int hv = g_cfg.gdn_hv, nqkv = g_cfg.gdn_nqkv(), rb = g_cfg.rb();
  const size_t s_cnt = (size_t)ngdn * hv * 128 * 128;
  bool s_ok = false;
  if (pre_s && pre_s->size() == s_cnt) {
    ck->s = std::move(*pre_s);
    s_ok = true;
  } else {
    s_ok = d2h(ck->s, m.d_S, s_cnt);
  }
  const bool ok = s_ok &&
                  d2h(ck->convst, m.d_convst, (size_t)ngdn * 3 * nqkv) &&
                  d2h(ck->ring, m.d_ring, (size_t)9 * rb) &&
                  d2h(ck->iraw, m.d_iraw, (size_t)nqsa * 512);
  if (!ok) {
    cleanup_upward(node);
    return false;
  }
  if (mtp_ok) {
    ck->mtp_ok = d2h(ck->mR, m.d_R, (size_t)g_cfg.branches * g_cfg.d);
    if (ck->mtp_ok && m.d_miraw) ck->mtp_ok = d2h(ck->miraw, m.d_miraw, 4 * 128);
    ck->mtp_pos = m.mtp_pos;
  }
  if (req_mrope) {
    ck->mrope = true;
    ck->rope_delta = m.rope_delta_;
    ck->img_hash = prefix_ih;
    ck->grids.assign(m.mrope_grids_.begin(), m.mrope_grids_.begin() + (ptrdiff_t)n_imgs);
  }
  // Evict lower-priority GDN states BEFORE attaching if pool is at capacity.
  // Note: `node` itself currently has state==nullptr, so evict_gdn_state()
  // will never select `node`, and cleanup_upward() won't delete `node` if we
  // guard it — simplest: attach first, then evict if g_state_count > g_cap
  // while protecting `node` via its fresh last_access = ++g_clock!
  if (g_pin) ck->pages = m.kv_pin(m.pos);
  node->state = std::move(ck);
  g_state_count++;
  touch_path(node);
  while (g_state_count > g_cap) {
    if (!evict_gdn_state(node)) break;
  }
  return true;
}

bool save(GpuModel& m, const std::vector<int>& toks, bool mtp = false,
          bool pinned_hint = false) {
  return save_impl(m, toks, mtp, nullptr, pinned_hint);
}

bool save_pre_s(GpuModel& m, const std::vector<int>& toks, bool mtp,
                PinBuf&& pre_s, bool pinned_hint = false) {
  return save_impl(m, toks, mtp, &pre_s, pinned_hint);
}

// Populate a transient Ck asynchronously on g_str (for kvsnap when rckpt is
// disabled or capped below the prompt's cut count).
bool fill_temp(GpuModel& m, int cut_pos, bool mtp, PinBuf&& pre_s, Ck& ck) {
  const int nqsa = g_cfg.layers / 4, ngdn = g_cfg.layers - nqsa;
  const bool mtp_ok = mtp && m.kv_nl > nqsa && m.mtp_pos == cut_pos - 1;
  ck.pos = cut_pos;
  ck.ringpos = m.ple_ringpos;
  ck.s = std::move(pre_s);
  const int hv = g_cfg.gdn_hv, nqkv = g_cfg.gdn_nqkv(), rb = g_cfg.rb();
  if (ck.s.size() != (size_t)ngdn * hv * 128 * 128) return false;
  if (!d2h(ck.convst, m.d_convst, (size_t)ngdn * 3 * nqkv) ||
      !d2h(ck.ring, m.d_ring, (size_t)9 * rb) ||
      !d2h(ck.iraw, m.d_iraw, (size_t)nqsa * 512))
    return false;
  if (mtp_ok) {
    ck.mtp_ok = d2h(ck.mR, m.d_R, (size_t)g_cfg.branches * g_cfg.d);
    if (ck.mtp_ok && m.d_miraw) ck.mtp_ok = d2h(ck.miraw, m.d_miraw, 4 * 128);
    ck.mtp_pos = m.mtp_pos;
  }
  return true;
}

// Longest restorable checkpoint in the Radix Tree whose tokens (and prefix
// images, when M-RoPE is active) are a strict prefix of `prompt` (strictly
// shorter: a full-length match has no logits). Returns node id (> 0), or -1.
int match(const std::vector<int>& prompt, const std::vector<int64_t>& chist,
          bool req_mrope, const std::vector<std::array<int, 3>>* req_grids,
          const std::vector<uint64_t>* req_single_hashes,
          const std::vector<uint64_t>* req_prefix_hashes) {
  if (!g_on || !g_root || prompt.size() < 2) return -1;
  prune(chist);
  const std::vector<int64_t> keys = build_keys(
      prompt.data(), prompt.size(),
      req_mrope ? req_grids : nullptr,
      req_mrope ? req_single_hashes : nullptr);
  RadixNode* cur = g_root.get();
  RadixNode* best = nullptr;
  size_t off = 0;
  const size_t lim = keys.size() - 1;  // strict prefix only
  while (off < lim) {
    auto it = cur->children.find(keys[off]);
    if (it == cur->children.end()) break;
    RadixNode* ch = it->second.get();
    const size_t klen = ch->key.size();
    if (off + klen > lim) break;
    bool eq = true;
    for (size_t i = 0; i < klen; i++) {
      if (ch->key[i] != keys[off + i]) {
        eq = false;
        break;
      }
    }
    if (!eq) break;
    off += klen;
    cur = ch;
    if (cur->state) {
      const Ck& ck = *cur->state;
      bool ok_vis = !ck.mrope;
      if (ck.mrope && req_mrope && req_grids) {
        const size_t k = ck.grids.size();
        const uint64_t want_ih =
            (req_prefix_hashes && k < req_prefix_hashes->size())
                ? (*req_prefix_hashes)[k]
                : 0;
        ok_vis = k <= req_grids->size() &&
                 std::equal(ck.grids.begin(), ck.grids.end(), req_grids->begin()) &&
                 ck.img_hash == want_ih;
      }
      if (ok_vis) best = cur;
    }
  }
  return best ? best->id : -1;
}

// Tokens covered by / MTP state carried by match() result `id`.
size_t length(int id) {
  auto it = g_by_id.find(id);
  return (it != g_by_id.end()) ? it->second->depth : 0;
}
bool has_mtp(int id) {
  auto it = g_by_id.find(id);
  return (it != g_by_id.end() && it->second->state) ? it->second->state->mtp_ok : false;
}

// The checkpoint of exactly hist[0, n), or nullptr. The pointer is valid
// until the next save/restore/eviction (GPU owner thread only).
const Ck* find(const std::vector<int>& hist, size_t n,
               const std::vector<std::array<int, 3>>* grids = nullptr,
               const std::vector<uint64_t>* single_hashes = nullptr) {
  if (!g_on || !g_root || n == 0 || n > hist.size()) return nullptr;
  const std::vector<int64_t> keys = build_keys(hist.data(), n, grids, single_hashes);
  RadixNode* cur = g_root.get();
  size_t off = 0;
  while (off < n) {
    auto it = cur->children.find(keys[off]);
    if (it == cur->children.end()) return nullptr;
    RadixNode* ch = it->second.get();
    const size_t klen = ch->key.size();
    if (off + klen > n) return nullptr;
    for (size_t i = 0; i < klen; i++)
      if (ch->key[i] != keys[off + i]) return nullptr;
    off += klen;
    cur = ch;
  }
  return cur->state.get();
}

// Longest common prefix of `prompt` with any path in the Radix Tree: O(lcp)
// instead of O(N * len). Feeds fork_cut so a diverging prompt automatically
// creates a shared branch node at the divergence point.
size_t lcp(const std::vector<int>& prompt,
           const std::vector<std::array<int, 3>>* grids = nullptr,
           const std::vector<uint64_t>* single_hashes = nullptr) {
  if (!g_root || prompt.empty()) return 0;
  const std::vector<int64_t> keys =
      build_keys(prompt.data(), prompt.size(), grids, single_hashes);
  RadixNode* cur = g_root.get();
  size_t off = 0;
  const size_t n = keys.size();
  while (off < n) {
    auto it = cur->children.find(keys[off]);
    if (it == cur->children.end()) break;
    RadixNode* ch = it->second.get();
    const size_t klen = ch->key.size();
    size_t l = 0;
    while (l < klen && off + l < n && ch->key[l] == keys[off + l]) l++;
    off += l;
    if (l < klen) break;
    cur = ch;
  }
  return off;
}

// *mtp_out: the MTP layer is back in lockstep (speculation may continue).
bool restore(GpuModel& m, int id, std::vector<int>* toks_out,
             bool* mtp_out) {
  auto it = g_by_id.find(id);
  if (it == g_by_id.end() || !it->second->state) return false;
  RadixNode* node = it->second;
  Ck& ck = *node->state;
  crashdiag::note("rckpt restore #%d (%zu tokens)", id, node->depth);
  *mtp_out = false;
  bool ok =
      hipMemcpy(m.d_S, ck.s.data(), ck.s.size() * 4,
                hipMemcpyHostToDevice) == hipSuccess &&
      hipMemcpy(m.d_convst, ck.convst.data(), ck.convst.size() * 4,
                hipMemcpyHostToDevice) == hipSuccess &&
      hipMemcpy(m.d_ring, ck.ring.data(), ck.ring.size() * 4,
                hipMemcpyHostToDevice) == hipSuccess &&
      hipMemcpy(m.d_iraw, ck.iraw.data(), ck.iraw.size() * 4,
                hipMemcpyHostToDevice) == hipSuccess;
  if (!ok) return false;
  if (ck.mtp_ok) {
    ok = hipMemcpy(m.d_R, ck.mR.data(), ck.mR.size() * 4,
                   hipMemcpyHostToDevice) == hipSuccess &&
         (ck.miraw.empty() ||
          hipMemcpy(m.d_miraw, ck.miraw.data(), ck.miraw.size() * 4,
                    hipMemcpyHostToDevice) == hipSuccess);
    if (ok) {
      m.mtp_pos = ck.mtp_pos;
      CK(hipMemcpy(m.d_mpos, &m.mtp_pos, 4, hipMemcpyHostToDevice));
      *mtp_out = true;
    }
  }
  m.pos = ck.pos;
  m.ple_ringpos = ck.ringpos;
  if (g_pin) {
    // A3: map the checkpoint's own pages; the live pages not shared with it
    // return to the pool. The shared partial tail page is copied on the
    // first write past ck.pos (kv_prepare).
    m.kv_adopt(ck.pages);
  } else {
    // A2: the KV prefix [0, ck.pos) is still mapped (prefix_of(chist) guard);
    // pages past it return to the pool and the continuation maps fresh ones.
    m.kv_trim(ck.pos);
  }
  CK(hipMemcpy(m.d_pos, &m.pos, 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(m.d_ringpos, &m.ple_ringpos, 4, hipMemcpyHostToDevice));
  std::vector<int> toks = reconstruct_toks(node);
  m.chist.assign(toks.begin(), toks.end());
  *toks_out = std::move(toks);
  node->hit_count++;
  touch_path(node);
  fprintf(stderr,
          "[radix] hit: %zu tokens (hits=%u, children=%zu, hint=%d, states=%zu/%zu, nodes=%zu, kv_free=%d/%d)\n",
          node->depth, node->hit_count, node->children.size(), (int)node->pinned_hint,
          g_state_count, g_cap, g_node_count, m.kv_pool.nfree(), m.kv_pool_pages);
  return true;
}

static void stats(bool* out_enabled, int* out_states, int* out_cap, int* out_nodes) {
  if (out_enabled) *out_enabled = g_on;
  if (out_states) *out_states = (int)g_state_count;
  if (out_cap) *out_cap = (int)g_cap;
  if (out_nodes) *out_nodes = (int)g_node_count;
}

}  // namespace rckpt
