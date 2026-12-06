// perfsnap.h — 引擎内实时性能快照（单路与并发按 slot 追踪并实时聚合）。
// dl_tick / prog_print 每 50ms 写一次当前 slot 的 pp / tg / 接受率
// （与 1s 的 stderr 统计行解耦）；
// 行协议的 SNAP / SUB PERF 动词把聚合快照吐给 API PerfHub 与托盘。
// 按 slot 独立维护状态并用滑动时间窗计算有效吞吐（含并发/混跑分时），
// 某一路结束只清该 slot，不影响其他仍在运行的槽位。
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

struct PerfSnap {
  uint64_t ts_ms = 0;    // 最后一次更新（system_clock 毫秒墙钟）
  uint32_t state = 0;    // 0=idle 1=prefill 2=decode（有 decode 即为 2，兼容旧托盘）
  uint64_t req_id = 0;   // 最近活跃请求 id
  double pp_toks = 0;    // 聚合有效 prefill 吞吐 tok/s（滑动时间窗 ΔΣdone/Δt）
  uint64_t prompt_done = 0, prompt_total = 0;  // 活跃 prefill 槽进度合计
  double tg_inst = 0, tg_avg = 0;              // 聚合 decode 瞬时/平均 tok/s
  double accept_pct = -1;                      // 活跃 decode 槽平均接受率 %；<0 无投机数据
  uint32_t n_pp = 0;                           // 活跃 prefill 槽数
  uint32_t n_tg = 0;                           // 活跃 decode 槽数
};

namespace perfsnap {

static constexpr int kMaxSlots = 64;
static constexpr uint64_t kWinMs = 1000;

struct SlotPerf {
  uint64_t ts_ms = 0;
  uint32_t state = 0;  // 0=idle 1=prefill 2=decode
  uint64_t req_id = 0;
  double pp_toks = 0;
  uint64_t prompt_done = 0, prompt_total = 0;
  uint64_t ngen = 0;
  double tg_inst = 0, tg_avg = 0;
  double accept_pct = -1;
};

struct RateWindow {
  static constexpr int kCap = 32;
  struct Sample {
    uint64_t ts_ms = 0;
    uint64_t cum = 0;
  };
  std::array<Sample, kCap> ring{};
  int head = 0;
  int count = 0;
  uint64_t cum = 0;

  void reset() {
    head = 0;
    count = 0;
  }

  const Sample& at(int idx) const {
    return ring[(size_t)((head + idx) % kCap)];
  }

  Sample& at_mut(int idx) {
    return ring[(size_t)((head + idx) % kCap)];
  }

  void add(uint64_t now, uint64_t delta) {
    cum += delta;
    if (count > 0 && at(count - 1).ts_ms == now) {
      at_mut(count - 1).cum = cum;
      return;
    }
    if (count < kCap) {
      at_mut(count) = Sample{now, cum};
      ++count;
    } else {
      ring[(size_t)head] = Sample{now, cum};
      head = (head + 1) % kCap;
    }
  }

  double rate(uint64_t now, uint64_t win_ms, double fallback) const {
    if (count <= 0) return fallback;
    const Sample& last = at(count - 1);
    if (now > last.ts_ms && (now - last.ts_ms) > win_ms) return 0.0;
    int old_idx = count - 1;
    for (int i = count - 1; i >= 0; --i) {
      if (now >= at(i).ts_ms && (now - at(i).ts_ms) <= win_ms) {
        old_idx = i;
      } else {
        break;
      }
    }
    const Sample& old = at(old_idx);
    const uint64_t end_ts =
        (now > last.ts_ms && (now - last.ts_ms) > 150) ? now : last.ts_ms;
    if (end_ts <= old.ts_ms) return fallback;
    const uint64_t dt_ms = end_ts - old.ts_ms;
    if (dt_ms < 40) return fallback;
    const uint64_t dtok = last.cum >= old.cum ? (last.cum - old.cum) : 0;
    return (double)dtok * 1000.0 / (double)dt_ms;
  }
};

struct State {
  std::array<SlotPerf, kMaxSlots> slots{};
  RateWindow pp_win{};
  RateWindow tg_win{};
  uint64_t last_req_id = 0;
  uint64_t last_ts_ms = 0;
};

inline uint64_t now_ms() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

inline State& st() {
  static State s;
  return s;
}

inline std::mutex& mtx() {
  static std::mutex m;
  return m;
}

inline std::condition_variable& cv() {
  static std::condition_variable c;
  return c;
}

inline uint64_t& seq_ref() {
  static uint64_t s = 0;
  return s;
}

inline int clamp_slot(int slot) {
  return (slot >= 0 && slot < kMaxSlots) ? slot : 0;
}

inline uint64_t seq() {
  std::lock_guard<std::mutex> lk(mtx());
  return seq_ref();
}

inline uint64_t wait_update(uint64_t after_seq, int timeout_ms) {
  std::unique_lock<std::mutex> lk(mtx());
  cv().wait_for(lk, std::chrono::milliseconds(timeout_ms),
                [&] { return seq_ref() != after_seq; });
  return seq_ref();
}

inline std::string format_line(const PerfSnap& ps) {
  char pb[256];
  std::snprintf(pb, sizeof pb,
                "P %llu %u %llu %.1f %llu %llu %.1f %.1f %.1f %u %u\n",
                (unsigned long long)ps.ts_ms, (unsigned)ps.state,
                (unsigned long long)ps.req_id, ps.pp_toks,
                (unsigned long long)ps.prompt_done,
                (unsigned long long)ps.prompt_total, ps.tg_inst, ps.tg_avg,
                ps.accept_pct, (unsigned)ps.n_pp, (unsigned)ps.n_tg);
  return std::string(pb);
}

inline void write_prefill(int slot, uint64_t req, double pp_toks, uint64_t done,
                          uint64_t total) {
  {
    std::lock_guard<std::mutex> lk(mtx());
    auto& g = st();
    const uint64_t now = now_ms();
    auto& s = g.slots[(size_t)clamp_slot(slot)];
    const uint64_t delta =
        (s.state == 1 && s.req_id == req && done > s.prompt_done)
            ? (done - s.prompt_done)
            : (s.state == 1 && s.req_id == req ? 0 : done);
    const bool was_tg = (s.state == 2);
    s.ts_ms = now;
    s.state = 1;
    s.req_id = req;
    s.pp_toks = pp_toks > 0.0 ? pp_toks : 0.0;
    s.prompt_done = done;
    s.prompt_total = total;
    g.pp_win.add(now, delta);
    if (was_tg) {
      bool any_tg = false;
      for (const auto& sl : g.slots)
        if (sl.state == 2) {
          any_tg = true;
          break;
        }
      if (!any_tg) g.tg_win.reset();
    }
    g.last_req_id = req;
    g.last_ts_ms = now;
    ++seq_ref();
  }
  cv().notify_all();
}

inline void write_decode(int slot, uint64_t req, uint64_t ngen, double tg_inst,
                         double tg_avg, double accept_pct) {
  {
    std::lock_guard<std::mutex> lk(mtx());
    auto& g = st();
    const uint64_t now = now_ms();
    auto& s = g.slots[(size_t)clamp_slot(slot)];
    const uint64_t delta =
        (s.state == 2 && s.req_id == req && ngen > s.ngen)
            ? (ngen - s.ngen)
            : (s.state == 2 && s.req_id == req ? 0 : ngen);
    const bool was_pp = (s.state == 1);
    s.ts_ms = now;
    s.state = 2;
    s.req_id = req;
    s.ngen = ngen;
    s.tg_inst = tg_inst > 0.0 ? tg_inst : 0.0;
    s.tg_avg = tg_avg > 0.0 ? tg_avg : 0.0;
    s.accept_pct = accept_pct;
    g.tg_win.add(now, delta);
    if (was_pp) {
      bool any_pp = false;
      for (const auto& sl : g.slots)
        if (sl.state == 1) {
          any_pp = true;
          break;
        }
      if (!any_pp) g.pp_win.reset();
    }
    g.last_req_id = req;
    g.last_ts_ms = now;
    ++seq_ref();
  }
  cv().notify_all();
}

inline void write_idle(int slot = 0) {
  {
    std::lock_guard<std::mutex> lk(mtx());
    auto& g = st();
    const uint64_t now = now_ms();
    auto& s = g.slots[(size_t)clamp_slot(slot)];
    s = SlotPerf{};
    bool any_pp = false, any_tg = false;
    for (const auto& sl : g.slots) {
      if (sl.state == 1) any_pp = true;
      else if (sl.state == 2) any_tg = true;
    }
    if (!any_pp) g.pp_win.reset();
    if (!any_tg) g.tg_win.reset();
    g.last_ts_ms = now;
    ++seq_ref();
  }
  cv().notify_all();
}

inline PerfSnap snapshot() {
  std::lock_guard<std::mutex> lk(mtx());
  const auto& g = st();
  const uint64_t now = now_ms();
  PerfSnap out;
  out.ts_ms = g.last_ts_ms ? g.last_ts_ms : now;
  out.req_id = g.last_req_id;

  double pp_fallback = 0.0;
  double tg_inst_sum = 0.0;
  double tg_avg_sum = 0.0;
  double acc_sum = 0.0;
  uint32_t acc_cnt = 0;

  for (const auto& sl : g.slots) {
    if (sl.state == 1) {
      ++out.n_pp;
      out.prompt_done += sl.prompt_done;
      out.prompt_total += sl.prompt_total;
      if (sl.pp_toks > pp_fallback) pp_fallback = sl.pp_toks;
    } else if (sl.state == 2) {
      ++out.n_tg;
      tg_inst_sum += sl.tg_inst;
      tg_avg_sum += sl.tg_avg;
      if (sl.accept_pct >= 0.0) {
        acc_sum += sl.accept_pct;
        ++acc_cnt;
      }
    }
  }

  if (out.n_pp > 0) {
    out.pp_toks = g.pp_win.rate(now, kWinMs, pp_fallback);
  }
  if (out.n_tg > 0) {
    out.tg_inst = g.tg_win.rate(now, kWinMs, tg_inst_sum);
    out.tg_avg = tg_avg_sum;
    if (acc_cnt > 0) out.accept_pct = acc_sum / (double)acc_cnt;
  }
  out.state = out.n_tg > 0 ? 2 : (out.n_pp > 0 ? 1 : 0);
  return out;
}

}  // namespace perfsnap
