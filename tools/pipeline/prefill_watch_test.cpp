// Host-only fixture. The Python runner includes the engine's actual wait path.
#include "engine_net.h"
#include "crashdiag.h"
#include "engine/prefill_watch.h"
#include <cassert>
#include <fstream>
#include <sstream>
#include <vector>
#ifdef _WIN32
#include "api/engine_sup.h"
#include <psapi.h>
#else
#include "watch_proc.inc"
#endif

using namespace std::chrono_literals;
using namespace prefill_watch;
static std::string mode;
static bool is_qsa(int l) { return l % 4 == 3; }
static const char* log_ts() { return "[test]"; }
#include "watch_report.inc"

struct { int layers = 48; } g_cfg;
namespace perfsnap { void write_prefill(int, uint64_t, double, uint64_t, uint64_t) {} }
namespace kvstat { void update_slot_progress(int, int, const char*) {} }
using hipError_t = int;
using hipEvent_t = int;
constexpr int hipSuccess = 0, hipErrorNotReady = 600, hipMemcpyDeviceToHost = 1;
static hipError_t hipEventQuery(int ev) {
  if (mode == "blocked") std::this_thread::sleep_for(90s);
  return ev;
}
static int hipMemcpy(int* id, int*, size_t, int) {
  if (mode == "readback") std::this_thread::sleep_for(90s);
  *id = 123;
  return 0;
}
#define CK(x) assert((x) == hipSuccess)
struct Model {
  int bound_ = 2, prog_req = 59, prog_total = 9358, prog_base = 0;
  int prog_last_est = 0, prog_snap_last_est = 0;
  Clock::time_point prog_t0 = Clock::now(), prog_snap_last = {}, prog_last = prog_t0;
  int* d_argmax = nullptr;
  struct Layer { int end = 600, part[3] = {0, 0, 0}; };
  Layer prog_ev[48];
  int prog_recorded = 48, prog_done = -1;
#include "watch_wait.inc"
};
#undef CK

static std::atomic<int> warnings{0};
static void test_scope() {
  assert(timeout_seconds(nullptr) == 120 && timeout_seconds("0") == 0);
  assert(timeout_seconds("29") == 120 && timeout_seconds("30") == 30);
  assert(timeout_seconds("300x") == 120 && timeout_seconds("86401") == 120);
  std::atomic<bool> cancel{true};
  Watch w([](const State& s, Ms, bool fatal) {
    assert(!fatal && s.cancelled && s.done == 11 && s.slot == 2);
    ++warnings;
  }, 0ms, 100ms, 10s);
  {
    Watch::Scope scope(w, {59, 2, 0, 8192, 48, 11}, &cancel);
    for (int i = 0; i < 100 && !warnings; ++i) {
      scope.progress(11, "layer");
      std::this_thread::sleep_for(5ms);
    }
    assert(warnings == 1);
  }
  for (int i = 0; i < 4; ++i) {
    Watch::Scope scope(w, {60, 3, 8192, 1166, 48}, nullptr);
    for (int k = 0; k < 8; ++k) {
      scope.progress(k, "layer");
      std::this_thread::sleep_for(20ms);
    }
  }
  std::this_thread::sleep_for(150ms);
  assert(warnings == 1);
}

#ifdef _WIN32
// The same binary acts as a child for the real Windows supervisor.
static int supervise(int port) {
  const std::string host = "127.0.0.1";
  std::atomic<int> exits{0};
  enginesup::set_crash_hook([&](const enginesup::CrashInfo& ci) {
    assert(ci.exit_code == engine_net::kPrefillStallExit);
    ++exits;
    if (mode == "stop") {
      std::string error;
      assert(enginesup::stop(&error));
    }
    return std::string("test.zip");
  });
  svcconf::Conf conf{{"ENGINE_HOST", host}, {"ENGINE_PORT", std::to_string(port)},
                     {"MODEL_FILE", "stub"}, {"MTP", "0"}, {"VISION_FILE", ""}};
  std::string error;
  assert(enginesup::start(".", conf, &error));
  for (int i = 0; i < 600; ++i) {
    const auto st = enginesup::status(host, port);
    if (st.state == "exited" || st.state == "stopped") {
      assert(st.state == (mode == "stop" ? "stopped" : "exited"));
      assert(exits == (mode == "stop" ? 1 : 2));
      assert(st.diag == "test.zip");
      return 0;
    }
    Sleep(25);
  }
  return 2;
}
static int child(int port) {
  SOCKET s = socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  assert(engine_net::address("127.0.0.1", port, &addr));
  assert(bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
  assert(listen(s, 1) == 0);
  SOCKET c = accept(s, nullptr, nullptr);
  char b[16];
  assert(recv(c, b, sizeof(b), 0) > 0);
  assert(send(c, "P test\n", 7, 0) == 7);
  closesocket(c);
  closesocket(s);
  Sleep(200);
  return engine_net::kPrefillStallExit;
}
#endif

int main(int argc, char** argv) {
  assert(argc >= 2);
  mode = argv[1];
#ifdef _WIN32
  WSADATA data{};
  assert(WSAStartup(MAKEWORD(2, 2), &data) == 0);
  if (mode == "retry" || mode == "stop") return supervise(atoi(argv[2]));
  for (int i = 1; i + 1 < argc; ++i)
    if (!strcmp(argv[i], "--port")) return child(atoi(argv[i + 1]));
#endif
  crashdiag::install("watchtest", "test");
  Model m;
  std::atomic<bool> cancel{true};
  for (int i = 0; i < 12; ++i) m.prog_ev[i].end = 0;
  if (mode == "ok") {
    test_scope();
    m.prog_recorded = 1;
    m.prog_print(0, 8192, &cancel);
    assert(m.prog_done == 0 && m.prog_snap_last_est == 170);
    m.prog_recorded = 48;
    m.prog_snap_last = {};
    m.prog_print(0, 8192, &cancel);
    assert(m.prog_done == 11 && m.prog_snap_last_est == 2048);
  }
  if (mode == "ok" || mode == "readback") m.prog_ev[47].end = 0;
  if (mode == "error") m.prog_ev[47].end = 700;
  if (mode == "scan-error") m.prog_ev[19].end = 701;
  m.prog_ev[12].part[0] = 600;
  int id = -1;
  m.prog_wait(0, 8192, &cancel, &id);
  assert(id == 123 && mode == "ok");
  return 0;
}
