#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#endif

// One GPU owner at a time. Only arm after the last possible slot handoff.
// The observer must never query HIP, the scheduler or a live model.
namespace prefill_watch {
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::milliseconds;

struct State {
  long long req;
  int slot, base, rows, layers;
  int done = -1;  // zero-based last completed layer
  const char* stage = "layer";
  bool cancelled = false;
};

inline int timeout_seconds(const char* s) {
  if (s && *s) {
    char* end = nullptr;
    const long n = std::strtol(s, &end, 10);
    if (!*end && (n == 0 || (n >= 30 && n <= 86400))) return (int)n;
  }
  return 120;
}

class Watch {
 public:
  using Report = void (*)(const State&, Ms, bool);
  Watch(Report report, Ms timeout, Ms warning = Ms(15000), Ms repeat = Ms(30000))
      : report_(report), timeout_(timeout), warning_(warning), repeat_(repeat),
        worker_([this] { run(); }) {}
  ~Watch() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_one();
    worker_.join();
  }

  class Scope {
   public:
    Scope(Watch& w, State state, const std::atomic<bool>* cancel) : w_(w) {
      std::lock_guard<std::mutex> lock(w_.mu_);
      w_.state_ = state;
      w_.cancel_ = cancel;
      w_.active_ = true;
      w_.advance();
      w_.cv_.notify_one();
    }
    Scope(const Scope&) = delete;
    ~Scope() {
      std::lock_guard<std::mutex> lock(w_.mu_);
      w_.active_ = false;
      w_.cancel_ = nullptr;
      w_.cv_.notify_one();
    }
    void progress(int done, const char* stage, int part = 0) {
      std::lock_guard<std::mutex> lock(w_.mu_);
      if (done < w_.state_.done || (done == w_.state_.done && part < part_)) return;
      if (done > w_.state_.done || part > part_) {
        if (w_.next_ != w_.warning_) w_.cv_.notify_one();
        w_.advance();
      }
      part_ = part;
      w_.state_.done = done;
      w_.state_.stage = stage;
    }
   private:
    Watch& w_;
    int part_ = 0;
  };

 private:
  static Clock::time_point now() {
#ifdef _WIN32
    // Time spent suspended must not kill a healthy engine on resume.
    ULONGLONG ticks = 0;
    if (QueryUnbiasedInterruptTime(&ticks))
      return Clock::time_point(std::chrono::duration_cast<Clock::duration>(Ms(ticks / 10000)));
#endif
    return Clock::now();
  }
  void advance() {
    last_ = now();
    next_ = warning_;
  }
  void run() {
    std::unique_lock<std::mutex> lock(mu_);
    while (!stop_) {
      if (!active_) {
        cv_.wait(lock);
        continue;
      }
      const auto idle = std::chrono::duration_cast<Ms>(now() - last_);
      const bool fatal = timeout_.count() && idle >= timeout_;
      if (!fatal && idle < next_) {
        const Ms due = timeout_.count() && timeout_ < next_ ? timeout_ : next_;
        cv_.wait_for(lock, due - idle);
        continue;
      }
      State snapshot = state_;
      snapshot.cancelled = cancel_ && cancel_->load(std::memory_order_relaxed);
      next_ = idle + repeat_;
      // Fatal claims the wait under lock. Do not let another request reuse
      // the workspace during dump collection. Ordinary warnings use a copy.
      if (fatal) {
        report_(snapshot, idle, true);
        std::abort();  // fatal callback must terminate the process
      }
      lock.unlock();
      report_(snapshot, idle, false);
      lock.lock();
    }
  }
  Report report_;
  const Ms timeout_, warning_, repeat_;
  std::mutex mu_;
  std::condition_variable cv_;
  State state_{};
  const std::atomic<bool>* cancel_ = nullptr;
  Clock::time_point last_;
  Ms next_{};
  bool active_ = false, stop_ = false;
  std::thread worker_;
};
}  // namespace prefill_watch
