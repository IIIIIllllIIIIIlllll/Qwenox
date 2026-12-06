// perfsnap.h — 引擎内实时性能快照（dev-docs/HANDOFF-PERFSNAP.md）。
// dl_tick / prog_print 每 200ms 写一次最近一次/进行中请求的 pp、tg、接受率
// （与 1s 的 stderr 统计行解耦）；
// 行协议的 SNAP 动词把它吐给托盘轮询（127.0.0.1，无磁盘 IO、无日志解析）。
// 多 conn 线程并发写由互斥串行化，last-writer-wins（tooltip 不需要精确
// 多请求归属）；TTL 由读端判：ts_ms 超过 6s 未更新视为过期。
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>

struct PerfSnap {
  uint64_t ts_ms = 0;    // 最后一次更新（system_clock 毫秒墙钟）
  uint32_t state = 0;    // 0=idle 1=prefill 2=decode
  uint64_t req_id = 0;
  double pp_toks = 0;                       // prefill 瞬时吞吐 tok/s
  uint64_t prompt_done = 0, prompt_total = 0;  // prefill 进度
  double tg_inst = 0, tg_avg = 0;           // decode 瞬时/平均 tok/s
  double accept_pct = -1;                   // 接受率 %；<0 表示当前无投机数据
};

namespace perfsnap {

inline uint64_t now_ms() {
  return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

inline PerfSnap& slot() {
  static PerfSnap s;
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

template <typename F>
inline void update(F&& f) {
  {
    std::lock_guard<std::mutex> lk(mtx());
    f(&slot());
    slot().ts_ms = now_ms();
    ++seq_ref();
  }
  cv().notify_all();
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
  char pb[192];
  std::snprintf(pb, sizeof pb, "P %llu %u %llu %.1f %llu %llu %.1f %.1f %.1f\n",
                (unsigned long long)ps.ts_ms, (unsigned)ps.state,
                (unsigned long long)ps.req_id, ps.pp_toks,
                (unsigned long long)ps.prompt_done,
                (unsigned long long)ps.prompt_total, ps.tg_inst, ps.tg_avg,
                ps.accept_pct);
  return std::string(pb);
}

inline void write_prefill(uint64_t req, double pp_toks, uint64_t done,
                          uint64_t total) {
  update([&](PerfSnap* p) {
    p->state = 1;
    p->req_id = req;
    p->pp_toks = pp_toks;
    p->prompt_done = done;
    p->prompt_total = total;
  });
}

inline void write_decode(uint64_t req, double tg_inst, double tg_avg,
                         double accept_pct) {
  update([&](PerfSnap* p) {
    p->state = 2;
    p->req_id = req;
    p->tg_inst = tg_inst;
    p->tg_avg = tg_avg;
    p->accept_pct = accept_pct;
  });
}

inline void write_idle() {
  update([](PerfSnap* p) { p->state = 0; });
}

inline PerfSnap snapshot() {
  std::lock_guard<std::mutex> lk(mtx());
  return slot();
}

}  // namespace perfsnap
