#include "../../src/kv_admission.h"
#include "../../src/kvstat.h"
#include "../../src/vision_memory.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

static constexpr int KV_PAGE = 256;
static const char* log_ts() { return "test:"; }
static bool g_turn_prof = false;
static thread_local int tl_turn_tag = 0;
static struct {
  void on_acquire() {}
  void on_release(int) {}
} g_turnprof;

struct GpuModel {
  static bool env_zero(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "0") == 0;
  }
  int nslots = 2;
  bool kv_paged = true;
  int kv_pool_pages = 2048, maxctx = 524288;
  std::array<int, 8> pages{};
  std::atomic<bool> mutating{false};
  mutable std::atomic<int> unsafe_reads{0};
  int slot_pages(int slot) const {
    if (mutating.load()) unsafe_reads++;
    return pages[(size_t)slot];
  }
  size_t test_vision_need = 0;
  size_t test_vision_arena_need = 0;
  mutable std::atomic<int> vision_checks{0};
  size_t vision_memory_need(int, const VisionMemDemand&,
                            size_t* arena_need) const {
    vision_checks++;
    *arena_need = test_vision_arena_need;
    return test_vision_need;
  }
};

struct EngineMemStats {
  uint64_t hip_free = 0, hip_total = 0;
};
static std::atomic<uint64_t> g_test_hip_free{0}, g_test_hip_total{0};
static std::atomic<uint64_t> g_test_arena_free{0};
static EngineMemStats memstats_snapshot() {
  return {g_test_hip_free.load(), g_test_hip_total.load()};
}
static size_t devarena_free_bytes() { return g_test_arena_free.load(); }

namespace rckpt {
static bool enabled() { return false; }
static size_t lcp(const std::vector<int>&,
                  const std::vector<std::array<int, 3>>* = nullptr,
                  const std::vector<uint64_t>* = nullptr) {
  return 0;
}
}
namespace kvsnap {
static uint64_t g_fp = 0;
static size_t shared_tokens(const std::vector<int>&, uint64_t) { return 0; }
static size_t shared_tokens(const std::vector<int>&, const std::vector<uint64_t>&) { return 0; }
}

#include "kv_admission_serve.inc"

static void borrow_abort_check() {}
static void borrow_turn(GpuModel&) {}

static void require(bool passed, const char* name) {
  if (!passed) throw std::runtime_error(name);
}

template <class Predicate>
static void wait_until(Predicate ready) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!ready()) {
    require(std::chrono::steady_clock::now() < deadline, "test wait timed out");
    std::this_thread::yield();
  }
}

static bool admission_waiting() {
  std::lock_guard<std::mutex> lock(g_sm);
  return !g_wait.empty();
}

static void reset_slots(int count) {
  std::lock_guard<std::mutex> lock(g_sm);
  require(g_wait.empty(), "admission queue leaked");
  g_slots.assign((size_t)count, Slot{});
  g_reserve_decode = 4096;
  g_conn_id = 0;
  tl_slot = -1;
  g_test_hip_free = g_test_hip_total = (uint64_t)1 << 40;
  g_test_arena_free = 0;
}

static void require_turn_free() {
  std::lock_guard<std::mutex> lock(g_turn.mu);
  require(g_turn.next == g_turn.serving, "GPU turn leaked or released twice");
}

static void release_slot(int slot) {
  slot_leave(slot);
  g_turn.release();
}

static void test_arithmetic() {
  (void)&borrow_abort_check;
  (void)&borrow_turn;
  require(lend_light_only() == !GpuModel::env_zero("QWENOX_CONC_LEND_LIGHT_ONLY"),
          "light-only lending configuration");
  require(prefill_srpt() == !GpuModel::env_zero("QWENOX_PREFILL_SRPT"),
          "prefill SRPT configuration");
  const size_t expected_fork = GpuModel::env_zero("QWENOX_FORK_CKPT") ? 0 : 1984;
  require(fork_cut(std::vector<int>(4096, 3), 2048, 0, 0, 1) == expected_fork,
          "fork cut checkpoint selection");
  int cap = -1;
  require(kv_admission_decode_cap(nullptr, cap) && cap == 4096, "default decode cap");
  require(kv_admission_decode_cap("0", cap) && cap == 0, "zero decode cap");
  require(kv_admission_decode_cap("2147483647", cap) && cap == INT_MAX,
          "maximum decode cap");
  for (const char* value : {"", "-1", "1.5", "oops", "2x", "2147483648",
                            "999999999999999999999999"})
    require(!kv_admission_decode_cap(value, cap), "invalid decode cap accepted");
  require(kv_admission_target(524287, 100, 4096, 524288, KV_PAGE) == 2048,
          "one-token context edge");
  require(kv_admission_target(524263, 100, 4096, 524288, KV_PAGE) == 2048,
          "25-token context edge");
  require(kv_admission_target(524032, 256, 4096, 524288, KV_PAGE) == 2048,
          "full context has no artificial slack");
  require(kv_admission_target(256, INT_MAX, 4096, 524288, KV_PAGE) == 17,
          "unbounded generation must use decode cap");
  require(kv_admission_target(256, 5, 0, 524288, KV_PAGE) == 1,
          "zero cap reserves prompt only");
  require(kv_admission_target(INT_MAX - 1, INT_MAX, INT_MAX, INT_MAX, KV_PAGE) ==
              8388608, "page rounding overflow");
  std::vector<KvAdmissionState> states = {{true, 80, 90}, {false, 1000, 0}};
  require(kv_admission_available(2048, states, 1) == 1958,
          "reset slot must not reserve its released old pages");
  states[0].mapped = 150;
  require(kv_admission_available(2048, states, 1) == 1898,
          "decode beyond cap must count actual mapped pages");
  states[0] = {false, 2048, 0};
  require(kv_admission_available(2048, states, 1) == 2048,
          "idle pages must not count as active demand");
  states = {{true, 100, 120}, {true, 100, 120}, {false, 1000, 0}};
  require(kv_admission_available(2048, states, 2) == 1808,
          "active prefix sharing must reserve each sequence independently");
  require(kv_admission_available(2048, states, 0) == 1928,
          "chosen slot must not count itself twice");
  require(kv_admission_need(90, 400, false) == 90, "non-prefix slot reset");
  require(kv_admission_need(90, 100, true) == 100, "continuation keeps mapped pages");
  const VisionMemDemand image{14400, 3600};
  require(vision_workspace_bytes(14400) == 1092556800,
          "ViT workspace byte formula");
  const size_t fresh_embedding = 4096 * kVisionEmbeddingRowBytes;
  require(vision_memory_budget(0, 0, image) ==
              fresh_embedding + vision_workspace_bytes(14400) + kVisionMemorySafetyBytes,
          "fresh vision request budget");
  require(vision_memory_budget(14400, 4096, image) == 0,
          "vision high-water marks charged twice");
  const VisionMemDemand embedding_only{14400, 5000};
  require(vision_memory_budget(14400, 4096, embedding_only) ==
              5000 * kVisionEmbeddingRowBytes + kVisionMemorySafetyBytes,
          "embedding old+new allocation peak");
  const VisionMemDemand huge{1, std::numeric_limits<size_t>::max()};
  require(vision_memory_budget(0, 0, huge) == std::numeric_limits<size_t>::max(),
          "vision budget overflow not saturated");
  // Arena split (Windows): the ViT workspace's one-shot kVisionMaxPatches
  // reservation is charged to the arena; hipMalloc keeps embeddings + safety.
  size_t arena_need = 0;
  const size_t ws_max = vision_workspace_bytes(kVisionMaxPatches);
  const size_t ws_arena_fit = ws_max + kVisionWorkspaceArenaPad;
  require(vision_memory_budget(0, 0, image, ws_arena_fit, &arena_need) ==
              fresh_embedding + kVisionMemorySafetyBytes,
          "arena path charges hip side with embeddings + safety only");
  require(arena_need == ws_max,
          "arena path charges the workspace one-shot to the arena");
  arena_need = 0;
  require(vision_memory_budget(0, 0, image, ws_arena_fit - 1, &arena_need) ==
              fresh_embedding + ws_max + kVisionMemorySafetyBytes,
          "arena too small falls back to charging hip with the workspace");
  require(arena_need == 0, "fallback leaves arena_need at zero");
  arena_need = 0;
  require(vision_memory_budget(14400, 4096, image, ws_arena_fit, &arena_need) == 0,
          "arena path also respects the committed high-water marks");
  require(arena_need == 0, "no fresh charge once the workspace is committed");
  arena_need = 0;
  require(vision_memory_budget(0, 0, image, 0, &arena_need) ==
              vision_memory_budget(0, 0, image),
          "no arena reproduces the legacy hipMalloc-only budget");
  require(arena_need == 0, "no arena leaves arena_need at zero");
  const VisionMemDemand over_cap{kVisionMaxPatches + 4, 3600};
  arena_need = 0;
  require(vision_memory_budget(0, 0, over_cap, ws_arena_fit, &arena_need) ==
              vision_memory_budget(0, 0, over_cap),
          "beyond the API pixel cap never charges the arena");
  require(arena_need == 0, "over-cap leaves arena_need at zero");
  std::puts("PASS admission arithmetic / decode cap / context edge / vision budget");
}

static void test_reset_slot() {
  reset_slots(2);
  GpuModel model;
  model.pages[0] = 400;
  model.pages[1] = 1000;
  g_slots[0].hist = {1};
  g_slots[1].hist = {2};
  std::atomic<bool> cancel{false};
  const int first = slot_admit(model, std::vector<int>(90 * KV_PAGE - 16, 3),
                               16, cancel, 1);
  require(first == 0 && g_slots[0].reserved == 90, "claim reset slot");
  model.pages[0] = 80;
  g_slots[0].hist.clear();
  int second = -3;
  std::thread request([&] {
    second = slot_admit(model, std::vector<int>(1800 * KV_PAGE - 16, 4),
                         16, cancel, 2);
    if (second >= 0) release_slot(second);
  });
  wait_until(admission_waiting);
  g_turn.release();
  request.join();
  require(second == 1, "released 400-page baseline falsely rejected new request");
  g_turn.acquire();
  release_slot(first);
  require_turn_free();
  std::puts("PASS reused non-prefix slot reservation");
}

static void test_synchronized_reads() {
  reset_slots(2);
  GpuModel model;
  std::atomic<bool> cancel{false};
  g_turn.acquire();
  model.mutating = true;
  int chosen = -3;
  std::thread request([&] {
    chosen = slot_admit(model, std::vector<int>(1024, 5), 16, cancel, 3);
    if (chosen >= 0) release_slot(chosen);
  });
  wait_until(admission_waiting);
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  model.pages[0] = 400;
  model.mutating = false;
  g_turn.release();
  request.join();
  require(chosen == 0, "synchronized admission failed");
  require(model.unsafe_reads == 0, "admission read GPU-owned state without turn");
  require_turn_free();
  std::puts("PASS admission waits for GPU-owner synchronization");
}

static void test_rejection_and_context_edge() {
  reset_slots(2);
  GpuModel model;
  model.pages[0] = 1200;
  g_slots[0].busy = true;
  g_slots[0].reserved = 1200;
  std::atomic<bool> cancel{false};
  require(slot_admit(model, std::vector<int>(1000 * KV_PAGE - 16, 6),
                     16, cancel, 4) == -2, "over-subscription not rejected");
  require_turn_free();
  const int chosen = slot_admit(model, std::vector<int>(840 * KV_PAGE - 16, 7),
                                16, cancel, 5);
  require(chosen == 1, "rejection left the admission queue blocked");
  release_slot(chosen);
  slot_leave(0);
  reset_slots(2);
  const int edge = slot_admit(model, std::vector<int>(524287, 8),
                              100, cancel, 6);
  require(edge == 0 && g_slots[0].reserved == 2048,
          "parallel one-token context edge was rejected");
  release_slot(edge);
  require_turn_free();
  std::puts("PASS rejection releases turn / parallel full-pool budget");
}

static void test_cancellation() {
  reset_slots(2);
  GpuModel model;
  std::atomic<bool> cancel{false};
  g_turn.acquire();
  int result = -3;
  std::thread request([&] {
    result = slot_admit(model, {9}, 16, cancel, 7);
    if (result >= 0) release_slot(result);
  });
  wait_until(admission_waiting);
  cancel = true;
  g_turn.release();
  request.join();
  require(result == -1, "cancelled GPU-queued admission was not cancelled");
  require_turn_free();
  reset_slots(2);
  g_slots[0].busy = g_slots[1].busy = true;
  cancel = false;
  std::thread queued([&] {
    result = slot_admit(model, {10}, 16, cancel, 8);
    if (result >= 0) release_slot(result);
  });
  wait_until(admission_waiting);
  require_turn_free();
  cancel = true;
  g_scv.notify_all();
  queued.join();
  require(result == -1, "cancelled slot-queued admission was not cancelled");
  require_turn_free();
  reset_slots(2);
  std::puts("PASS cancellation while waiting for GPU / idle slot");
}

static void test_vision_memory_queue() {
  const VisionMemDemand image{1024, 256};
  reset_slots(2);
  GpuModel model;
  model.test_vision_need = 100;
  g_test_hip_total = 1000;
  g_test_hip_free = 50;
  std::atomic<bool> cancel{false};
  require(slot_admit(model, {20}, 16, cancel, 13, image) == -3,
          "permanent vision memory shortage did not fail");
  require_turn_free();
  require(!admission_waiting(), "failed vision admission left a FIFO ticket");

  reset_slots(2);
  g_slots[0].busy = true;
  model.test_vision_need = 100;
  model.vision_checks = 0;
  g_test_hip_free = 50;
  int result = -3;
  std::thread queued([&] {
    result = slot_admit(model, {21}, 16, cancel, 14, image);
    if (result >= 0) release_slot(result);
  });
  wait_until([&] { return model.vision_checks.load() >= 1; });
  // Acquiring the turn here proves the memory waiter released it. Hold the
  // turn until memory becomes available so resume cannot race this assertion.
  g_turn.acquire();
  g_test_hip_free = 200;
  g_turn.release();
  queued.join();
  require(result == 1, "vision request did not resume when memory became available");
  require_turn_free();
  slot_leave(0);

  reset_slots(2);
  g_slots[0].busy = true;
  model.test_vision_need = 100;
  model.vision_checks = 0;
  g_test_hip_free = 50;
  cancel = false;
  result = -3;
  std::thread cancelled([&] {
    result = slot_admit(model, {22}, 16, cancel, 15, image);
    if (result >= 0) release_slot(result);
  });
  wait_until([&] { return model.vision_checks.load() >= 1; });
  cancel = true;
  g_scv.notify_all();
  cancelled.join();
  require(result == -1, "cancelled vision memory wait was not cancelled");
  require_turn_free();
  require(!admission_waiting(), "cancelled vision wait left a FIFO ticket");
  slot_leave(0);
  reset_slots(2);
  std::puts("PASS vision memory queue / resume / cancellation / permanent failure");
}

// The ViT workspace charged to the device arena must not be held against hip
// free (the 64 GiB APU rejection), and an arena shortfall must reject even
// when hip free suffices.
static void test_vision_arena_split() {
  const VisionMemDemand image{1024, 256};
  std::atomic<bool> cancel{false};
  reset_slots(2);
  GpuModel model;
  model.test_vision_need = 100;
  model.test_vision_arena_need = 200;
  g_test_hip_total = 1000;
  g_test_hip_free = 150;  // < 100+200 combined, >= hip side alone
  g_test_arena_free = 250;
  int r = slot_admit(model, {30}, 16, cancel, 40, image);
  if (r >= 0) release_slot(r);
  require(r >= 0, "arena-covered vision workspace rejected on hip free alone");
  require_turn_free();

  reset_slots(2);
  g_test_arena_free = 150;  // < test_vision_arena_need
  require(slot_admit(model, {20}, 16, cancel, 41, image) == -3,
          "arena shortfall did not reject");
  require_turn_free();
  require(!admission_waiting(), "arena rejection left a FIFO ticket");
  reset_slots(2);
  std::puts("PASS vision arena/hip split admission");
}

static void test_continuation_and_single_slot() {
  reset_slots(2);
  GpuModel model;
  model.pages[0] = 80;
  g_slots[0].hist.assign(80 * KV_PAGE, 11);
  std::atomic<bool> cancel{false};
  const int chosen = slot_admit(model, std::vector<int>(90 * KV_PAGE - 16, 11),
                                16, cancel, 9);
  require(chosen == 0 && g_slots[0].reserved == 90,
          "continuation must reserve total target, not fresh-page delta");
  model.pages[0] = 120;
  int peer = -3;
  std::thread request([&] {
    peer = slot_admit(model, std::vector<int>(1900 * KV_PAGE - 16, 12),
                      16, cancel, 10);
    if (peer >= 0) release_slot(peer);
  });
  wait_until(admission_waiting);
  g_turn.release();
  request.join();
  require(peer == 1, "restored mapped-page count must replace old baseline");
  require(slot_admit(model, std::vector<int>(1930 * KV_PAGE - 16, 13),
                     16, cancel, 11) == -2,
          "actual mappings above target must still constrain peers");
  g_turn.acquire();
  release_slot(chosen);
  require_turn_free();
  reset_slots(1);
  model.nslots = 1;
  model.kv_pool_pages = 1;
  const int single = slot_admit(model, std::vector<int>(1024, 14),
                                16, cancel, 12);
  require(single == 0 && g_slots[0].reserved == 0, "single-slot gate bypass");
  release_slot(single);
  require_turn_free();
  std::puts("PASS continuation / changed mappings / single-slot bypass");
}

static void test_churn() {
  reset_slots(4);
  GpuModel model;
  model.nslots = 4;
  model.kv_pool_pages = 64;
  model.maxctx = 16384;
  std::atomic<bool> cancel{false};
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  for (int worker = 0; worker < 4; worker++)
    workers.emplace_back([&, worker] {
      for (int turn = 0; turn < 100; turn++) {
        const std::vector<int> ids(1024, 100 + worker * 100 + turn);
        const int chosen = slot_admit(model, ids, 20, cancel,
                                      100 + worker * 100 + turn);
        if (chosen < 0) {
          failures++;
          break;
        }
        model.mutating = true;
        model.pages[(size_t)chosen] = 0;
        g_slots[(size_t)chosen].hist = ids;
        model.pages[(size_t)chosen] = 6;
        std::this_thread::yield();
        model.mutating = false;
        release_slot(chosen);
      }
    });
  for (auto& worker : workers) worker.join();
  require(failures == 0, "concurrent admission/reset churn failed");
  require(model.unsafe_reads == 0, "concurrent admission read mutating slot state");
  require_turn_free();
  reset_slots(4);
  std::puts("PASS four-thread admission/reset churn (400 requests)");
}

static void test_kvstat_breakdown() {
  // Pool of 10 pages (2560 tokens):
  //   p0, p1: shared by active slot 0, idle slot 1, and rckpt (ref = 3) -> active_pages
  //   p2: exclusive to active slot 0 (ref = 1) -> active_pages
  //   p3: idle slot 1 + rckpt (ref = 2) -> idle_slot_pages
  //   p4: exclusive to idle slot 1 (ref = 1) -> idle_slot_pages
  //   p5, p6: pinned only by rckpt (ref = 1 each) -> rckpt_only_pages
  //   p7..p9: free (ref = 0) -> free_pages
  std::vector<uint16_t> ref = {3, 3, 1, 2, 1, 1, 1, 0, 0, 0};
  const int tab0[] = {0, 1, 2};
  const int tab1[] = {0, 1, 3, 4};
  KvPoolSnap snap;
  snap.nslots = 3;
  snap.slot_ctx = 4096;
  snap.slots.resize(3);
  snap.slots[0].slot = 0;
  snap.slots[0].busy = true;
  snap.slots[0].stage = "decode";
  snap.slots[0].tokens = 600;
  snap.slots[1].slot = 1;
  snap.slots[1].busy = false;
  snap.slots[1].stage = "cached";
  snap.slots[1].tokens = 900;
  snap.slots[2].slot = 2;
  snap.slots[2].busy = false;
  snap.slots[2].stage = "empty";
  snap.slots[2].tokens = 0;

  std::vector<kvstat::SlotPagesView> views = {
      {true, 5, tab0, 3},
      {false, 0, tab1, 4},
      {false, 0, nullptr, 0},
  };
  kvstat::compute_paged_breakdown(10, 256, ref.data(), views, &snap);
  require(snap.paged && snap.pool_pages == 10 && snap.pool_tokens == 2560, "kvstat pool size");
  require(snap.used_pages == 7 && snap.free_pages == 3, "kvstat used/free");
  require(snap.active_pages == 3, "kvstat active pages");
  require(snap.idle_slot_pages == 2, "kvstat idle slot pages");
  require(snap.rckpt_only_pages == 2, "kvstat rckpt-only pages");
  require(snap.active_pages + snap.idle_slot_pages + snap.rckpt_only_pages == snap.used_pages,
          "kvstat additive invariant");
  require(snap.shared_pages == 3, "kvstat shared pages (p0,p1,p3)");
  require(snap.rckpt_pinned_pages == 5, "kvstat rckpt pinned pages (p0,p1,p3,p5,p6)");
  require(snap.reserved_pages == 5, "kvstat reserved pages");
  require(snap.slots[0].mapped_pages == 3 && snap.slots[0].shared_pages == 2 &&
              snap.slots[0].exclusive_pages == 1 && snap.slots[0].reserved_pages == 5,
          "kvstat slot 0 counts");
  require(snap.slots[1].mapped_pages == 4 && snap.slots[1].shared_pages == 3 &&
              snap.slots[1].exclusive_pages == 1 && snap.slots[1].reserved_pages == 0,
          "kvstat slot 1 counts");
  require(snap.slots[2].mapped_pages == 0 && snap.slots[2].shared_pages == 0 &&
              snap.slots[2].exclusive_pages == 0,
          "kvstat slot 2 empty");

  kvstat::publish(snap);
  kvstat::update_slot_progress(0, 712, "decode");
  kvstat::update_slot_progress(1, 999, "decode");  // idle slot must ignore progress update
  KvPoolSnap got = kvstat::snapshot();
  require(got.slots[0].tokens == 712 && got.slots[0].stage == "decode",
          "kvstat progress updates busy slot");
  require(got.slots[1].tokens == 900 && got.slots[1].stage == "cached",
          "kvstat progress ignores idle slot");
  const std::string js = kvstat::to_json(got);
  require(js.find("\"pool_pages\":10") != std::string::npos &&
              js.find("\"active_pages\":3") != std::string::npos &&
              js.find("\"idle_slot_pages\":2") != std::string::npos &&
              js.find("\"rckpt_only_pages\":2") != std::string::npos &&
              js.find("\"tokens\":712") != std::string::npos,
          "kvstat json serialization");
  std::puts("PASS kvstat paged breakdown, progress update, and JSON");
}

static void test_vision_slot_pick_and_fork_cut() {
  reset_slots(2);
  // Build a prompt with 10 text tokens, <|vision_start|>, 600 <|image_pad|>, <|vision_end|>, 20 tail tokens.
  auto make_vis_prompt = [](int tail_seed, int extra = 0) {
    std::vector<int> t;
    for (int i = 0; i < 10; i++) t.push_back(100 + i);
    t.push_back(248053);  // <|vision_start|>
    t.insert(t.end(), 600, 248056);  // <|image_pad|>
    t.push_back(248054);  // <|vision_end|>
    for (int i = 0; i < 20 + extra; i++) t.push_back(tail_seed + i);
    return t;
  };
  const std::vector<std::array<int, 3>> g1 = {{1, 48, 50}};
  const std::vector<uint64_t> hA = {0x1111111111111111ULL};
  const std::vector<uint64_t> hB = {0x2222222222222222ULL};
  const std::vector<uint64_t> hC = {0x3333333333333333ULL};

  {
    std::lock_guard<std::mutex> lk(g_sm);
    g_slots[0].hist = make_vis_prompt(500);
    g_slots[0].grids = g1;
    g_slots[0].img_single_hashes = hA;
    g_slots[0].owner = 1;
    g_slots[0].last_use = 10;

    g_slots[1].hist = make_vis_prompt(500);
    g_slots[1].grids = g1;
    g_slots[1].img_single_hashes = hB;
    g_slots[1].owner = 2;
    g_slots[1].last_use = 20;
  }

  // Continuation with image B must pick slot 1 even though slot 0 has identical token IDs.
  const std::vector<int> req_b = make_vis_prompt(500, 5);
  {
    std::lock_guard<std::mutex> lk(g_sm);
    require(pick_slot(req_b, &g1, &hB) == 1, "pick_slot selects matching same-size image slot");
    // Different image C must NOT match the 600 pad tokens (lcp stops before <|vision_start|> = 10).
    const size_t lcp_c = vision_prefix_lcp(g_slots[0].hist, g_slots[0].grids,
                                           g_slots[0].img_single_hashes, req_b, &g1, &hC);
    require(lcp_c == 10, "vision_prefix_lcp stops before mismatched same-size image");
  }

  // Same image A diverging immediately after <|vision_end|> (at index 612):
  // down(612) = 576 lands inside the pad run [11, 611), so fork_cut must snap
  // up to 612 (right after <|vision_end|>) instead of splitting the image run.
  const std::vector<int> req_a_fork = make_vis_prompt(900);
  size_t lcp_a = 0;
  {
    std::lock_guard<std::mutex> lk(g_sm);
    lcp_a = vision_prefix_lcp(g_slots[0].hist, g_slots[0].grids,
                              g_slots[0].img_single_hashes, req_a_fork, &g1, &hA);
  }
  require(lcp_a == 612, "vision_prefix_lcp matches through <|vision_end|>");
  const size_t cut = fork_cut(req_a_fork, lcp_a, 0, 512, 1, &g1, &hA, nullptr);
  require(cut == 612, "fork_cut snaps out of image pad run to <|vision_end|>");

  // Partial overlap inside an image run (raw_lcp = 400 < run_e = 611) must
  // retreat before <|vision_start|> (index 10) rather than cutting mid-image.
  const size_t retreated = snap_fork_cut_vision(req_a_fork, 384, 400, true);
  require(retreated == 10, "snap_fork_cut_vision retreats before partial image run");
  std::puts("PASS vision pick_slot, vision_prefix_lcp, and fork_cut snapping");
}

int main() {
  try {
    test_arithmetic();
    test_reset_slot();
    test_synchronized_reads();
    test_rejection_and_context_edge();
    test_cancellation();
    test_vision_memory_queue();
    test_vision_arena_split();
    test_continuation_and_single_slot();
    test_churn();
    test_kvstat_breakdown();
    test_vision_slot_pick_and_fork_cut();
    std::puts("ALL PASS (KV admission host regression)");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
  }
}
