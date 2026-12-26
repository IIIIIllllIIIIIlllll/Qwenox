// ---------------- built-in benchmark (qwenox-engine --bench) ----------------
// 原独立程序 qwenox-bench（src/engine/bench_main.cpp，曾把整个引擎编译第二遍）；
// 现作为引擎的一个 CLI 模式编译进本体，包体积少一个引擎大小的二进制。
// 行为与旧程序一致：读 <root>/service.conf，跑 prefill/increment/decode 三段。

#include "../../api/tokenizer.h"
// tokenizer.cpp / chat_template.cpp / jinja_template.cpp 是纯 host 代码，单独编译
// 成对象后链接（build.sh / build_win.sh）。不要把它们或含 nlohmann/json.hpp 的头
// include 进 hipcc 的 TU：clang 23 + libstdc++ 在 host/device 两个 pass 解析
// nlohmann 3.12 的 get<int>() 时都会在 operator value_t() 上报
// "cannot convert basic_json to value_t"。
namespace chat_template {
bool render_single_user_prompt(const std::string* jinja_source, const std::string& prompt,
                               bool enable_thinking, std::string* text_out,
                               std::vector<qwenox::LiteralRange>* literal_out,
                               std::string* error_out);
const std::string& qwen4_35b_jinja_template();
}  // namespace chat_template

#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <new>

namespace qxbench {
namespace {


using Clock = std::chrono::steady_clock;

#ifdef _WIN32
// QWENOX_PURGE_STANDBY=1: 每个 prefill 采样前清空系统 Standby 页缓存
// （NtSetSystemInformation(SystemMemoryListInformation, MemoryPurgeStandbyList)，
// 等同 RAMMap "Empty Standby List"），把 PLE 行打回真冷态——bench 默认量的是
// 热缓存，连续运行时首轮/次轮可差 ±6~8%（dev-docs/RESULT-WIN-PREFILL-FIX）。
// 注意： purge 是全局的（影响整机所有缓存页），且需要
// SeProfileSingleProcessPrivilege（管理员默认持有）；失败打警告后继续。
static void purge_standby_maybe() {
  static const int on = [] {
    const char* e = getenv("QWENOX_PURGE_STANDBY");
    return e && strcmp(e, "0") != 0 ? 1 : 0;
  }();
  if (!on) return;
  typedef LONG NTSTATUS;
  typedef NTSTATUS(NTAPI* NtSetSystemInformation_t)(ULONG, PVOID, ULONG);
  HMODULE ntdll = GetModuleHandleA("ntdll.dll");
  auto NtSetSystemInformation = ntdll ? (NtSetSystemInformation_t)GetProcAddress(
                                            ntdll, "NtSetSystemInformation")
                                      : nullptr;
  if (NtSetSystemInformation) {
    HMODULE adv = GetModuleHandleA("advapi32.dll");
    if (!adv) adv = LoadLibraryA("advapi32.dll");
    auto OpenProcessToken_ =
        (BOOL(WINAPI*)(HANDLE, DWORD, PHANDLE))GetProcAddress(adv, "OpenProcessToken");
    auto LookupPrivilegeValueA_ =
        (BOOL(WINAPI*)(LPCSTR, LPCSTR, PLUID))GetProcAddress(adv, "LookupPrivilegeValueA");
    auto AdjustTokenPrivileges_ =
        (BOOL(WINAPI*)(HANDLE, BOOL, PTOKEN_PRIVILEGES, DWORD, PTOKEN_PRIVILEGES,
                       PDWORD))GetProcAddress(adv, "AdjustTokenPrivileges");
    if (OpenProcessToken_ && LookupPrivilegeValueA_ && AdjustTokenPrivileges_) {
      HANDLE token = nullptr;
      if (OpenProcessToken_(GetCurrentProcess(),
                            TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) {
        LUID luid;
        if (LookupPrivilegeValueA_(nullptr, "SeProfileSingleProcessPrivilege",
                                   &luid)) {
          TOKEN_PRIVILEGES tp{};
          tp.PrivilegeCount = 1;
          tp.Privileges[0].Luid = luid;
          tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
          AdjustTokenPrivileges_(token, FALSE, &tp, sizeof(tp), nullptr, nullptr);
        }
        CloseHandle(token);
      }
    }
    ULONG cmd = 4;  // MemoryPurgeStandbyList
    if (NtSetSystemInformation(0x50, &cmd, sizeof(cmd)) >= 0) return;
  }
  static bool warned = false;
  if (!warned) {
    warned = true;
    fprintf(stderr, "bench: standby purge failed (need admin privilege), "
                    "continuing without it\n");
  }
}
#else
static void purge_standby_maybe() {}
#endif


struct BenchConfig {
  std::filesystem::path root;
  std::unordered_map<std::string, std::string> values;
  std::string launcher_weights;  // from "# start_win: weights=<v1|v2|gguf>"
};

static std::string trim_copy(std::string text) {
  const char* ws = " \t\r\n";
  const size_t first = text.find_first_not_of(ws);
  if (first == std::string::npos) return {};
  const size_t last = text.find_last_not_of(ws);
  return text.substr(first, last - first + 1);
}

static std::string strip_comment(std::string text) {
  bool quoted = false;
  char quote = 0;
  for (size_t index = 0; index < text.size(); index++) {
    if (text[index] == '\'' || text[index] == '"') {
      if (!quoted) {
        quoted = true;
        quote = text[index];
      } else if (quote == text[index]) {
        quoted = false;
      }
    } else if (text[index] == '#' && !quoted &&
               (index == 0 || text[index - 1] != '\\')) {
      text.resize(index);
      break;
    }
  }
  return trim_copy(std::move(text));
}

static bool has_env_value(const std::string& name) {
  return std::getenv(name.c_str()) != nullptr;
}

static std::string env_value(const std::string& name) {
  const char* value = std::getenv(name.c_str());
  return value ? value : std::string();
}

static std::string unquote(std::string value) {
  value = trim_copy(std::move(value));
  if (value.size() >= 2 &&
      ((value.front() == '"' && value.back() == '"') ||
       (value.front() == '\'' && value.back() == '\''))) {
    return value.substr(1, value.size() - 2);
  }
  return value;
}

static std::string expand_shell_value(
    const std::string& input,
    const std::unordered_map<std::string, std::string>& values) {
  std::string out = input;
  for (int pass = 0; pass < 16; pass++) {
    std::string next;
    bool changed = false;
    for (size_t index = 0; index < out.size();) {
      if (out[index] == '$' && index + 1 < out.size() && out[index + 1] == '{') {
        const size_t closing = out.find('}', index + 2);
        if (closing == std::string::npos) {
          next.append(out, index, std::string::npos);
          break;
        }
        const std::string body = out.substr(index + 2, closing - index - 2);
        const size_t colon_dash = body.find(":-");
        const size_t dash = body.find('-');
        const bool colon_default = colon_dash != std::string::npos;
        const size_t default_pos = colon_default ? colon_dash : dash;
        const std::string name = default_pos == std::string::npos
                                     ? body
                                     : body.substr(0, default_pos);
        std::string replacement;
        const bool env_present = has_env_value(name);
        if (env_present) replacement = env_value(name);
        if (!env_present) {
          auto it = values.find(name);
          if (it != values.end()) replacement = it->second;
        }
        if (((colon_default && replacement.empty()) ||
             (!colon_default && !env_present && replacement.empty())) &&
            default_pos != std::string::npos) {
          replacement = body.substr(default_pos + (colon_default ? 2 : 1));
        }
        next += replacement;
        index = closing + 1;
        changed = true;
        continue;
      }
      if (out[index] == '$' && index + 1 < out.size() &&
          (std::isalpha((unsigned char)out[index + 1]) || out[index + 1] == '_')) {
        size_t end = index + 2;
        while (end < out.size() &&
               (std::isalnum((unsigned char)out[end]) || out[end] == '_'))
          end++;
        const std::string name = out.substr(index + 1, end - index - 1);
        std::string replacement = env_value(name);
        if (!has_env_value(name)) {
          auto it = values.find(name);
          if (it != values.end()) replacement = it->second;
        }
        next += replacement;
        index = end;
        changed = true;
        continue;
      }
      next.push_back(out[index++]);
    }
    out = std::move(next);
    if (!changed) break;
  }
  return out;
}

static BenchConfig read_service_config(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open service.conf: " + path.string());
  BenchConfig config;
  config.root = path.parent_path();
  std::string line;
  while (std::getline(file, line)) {
    const std::string trimmed = trim_copy(line);
    if (trimmed.rfind("# start_win:", 0) == 0) {
      std::string rest = trim_copy(trimmed.substr(12));
      const size_t eq = rest.find('=');
      if (eq != std::string::npos) {
        const std::string mk = trim_copy(rest.substr(0, eq));
        const std::string mv = trim_copy(rest.substr(eq + 1));
        if (mk == "weights" && !mv.empty()) config.launcher_weights = mv;
      }
      continue;
    }
    line = strip_comment(std::move(line));
    if (line.empty()) continue;
    const size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = trim_copy(line.substr(0, eq));
    if (key.empty() || key.find_first_not_of(
                            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_") !=
                           std::string::npos)
      continue;
    config.values[key] = expand_shell_value(unquote(line.substr(eq + 1)), config.values);
  }
  return config;
}

static std::filesystem::path find_root(const char* argv0) {
  std::vector<std::filesystem::path> starts;
  starts.push_back(std::filesystem::current_path());
  std::error_code ec;
  const auto exe = std::filesystem::absolute(argv0, ec);
  if (!ec) starts.push_back(exe.parent_path());
  for (const auto& start : starts) {
    auto current = start;
    for (int depth = 0; depth < 8 && !current.empty(); depth++) {
      if (std::filesystem::is_regular_file(current / "service.conf")) return current;
      const auto parent = current.parent_path();
      if (parent == current) break;
      current = parent;
    }
  }
  throw std::runtime_error("cannot locate service.conf from the current directory or executable");
}

static std::string config_value(const BenchConfig& config, const std::string& key,
                                const std::string& fallback = {}) {
  if (has_env_value(key)) return env_value(key);
  auto it = config.values.find(key);
  return it == config.values.end() ? fallback : it->second;
}

static int config_int(const BenchConfig& config, const std::string& key, int fallback) {
  const std::string value = config_value(config, key);
  if (value.empty()) return fallback;
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(value.c_str(), &end, 10);
  if (errno || end == value.c_str() || *end != 0 || parsed < 0 || parsed > INT_MAX)
    throw std::runtime_error("invalid integer in service.conf: " + key + "=" + value);
  return (int)parsed;
}

static void set_env_value(const char* key, const std::string& value) {
#ifdef _WIN32
  if (_putenv_s(key, value.c_str()) != 0)
    throw std::runtime_error(std::string("cannot set environment variable ") + key);
#else
  if (setenv(key, value.c_str(), 1) != 0)
    throw std::runtime_error(std::string("cannot set environment variable ") + key + ": " +
                             std::strerror(errno));
#endif
}

static void unset_env_value(const char* key) {
#ifdef _WIN32
  if (_putenv_s(key, "") != 0)
    throw std::runtime_error(std::string("cannot clear environment variable ") + key);
#else
  unsetenv(key);
#endif
}

static std::filesystem::path rooted_path(const BenchConfig& config, const std::string& value) {
  if (value.empty()) return {};
  const std::filesystem::path path(value);
  return path.is_absolute() ? path : config.root / path;
}

static void require_file(const std::filesystem::path& path, const char* role) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec))
    throw std::runtime_error(std::string("missing ") + role + ": " + path.string());
}

static std::vector<int> read_token_file(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot read token file: " + path.string());
  std::vector<int> tokens;
  std::string line;
  while (std::getline(file, line)) {
    char* cursor = line.data();
    while (*cursor) {
      while (*cursor && (std::isspace((unsigned char)*cursor) || *cursor == ',')) cursor++;
      if (!*cursor) break;
      char* end = nullptr;
      errno = 0;
      const long id = std::strtol(cursor, &end, 10);
      if (errno || end == cursor || id < INT_MIN || id > INT_MAX)
        throw std::runtime_error("invalid token in " + path.string());
      tokens.push_back((int)id);
      cursor = end;
    }
  }
  if (tokens.empty()) throw std::runtime_error("empty token file: " + path.string());
  return tokens;
}

static std::vector<std::filesystem::path> token_files(const BenchConfig& config) {
  const auto dir = config.root / "data" / "qsa-oracle";
  std::vector<std::filesystem::path> files;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) throw std::runtime_error("cannot list token directory: " + dir.string());
    if (!entry.is_regular_file() || entry.path().extension() != ".tokens") continue;
    files.push_back(entry.path());
  }
  std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) {
    const auto parse = [](const std::filesystem::path& file_path) {
      try { return std::stoll(file_path.stem().string()); } catch (...) { return LLONG_MAX; }
    };
    const auto an = parse(a), bn = parse(b);
    return an == bn ? a.filename().string() < b.filename().string() : an < bn;
  });
  if (files.empty()) throw std::runtime_error("no .tokens files found in " + dir.string());
  return files;
}

static std::string choose_format(const BenchConfig& config) {
  std::string format = env_value("QWENOX_BENCH_FORMAT");
  if (format.empty()) format = config_value(config, "BENCH_FORMAT");
  if (!format.empty()) {
    for (char& character : format)
      character = (char)std::tolower((unsigned char)character);
    if (format == "hgn" || format == "gguf") return format;
    throw std::runtime_error("QWENOX_BENCH_FORMAT must be hgn or gguf");
  }
  // Follow the weight format selected in the launcher ("# start_win: weights=...")
  // before falling back to file-existence probing.
  if (!config.launcher_weights.empty()) {
    std::string lw = config.launcher_weights;
    for (char& character : lw)
      character = (char)std::tolower((unsigned char)character);
    if (lw == "gguf") return "gguf";
    if (lw == "hgn" || lw == "v1" || lw == "v2") return "hgn";
  }
  const auto hgn = rooted_path(config, config_value(config, "MODEL_FILE"));
  const auto gguf = rooted_path(config, config_value(config, "GGUF_FILE"));
  std::error_code ec;
  if (std::filesystem::is_regular_file(hgn, ec)) return "hgn";
  if (std::filesystem::is_regular_file(gguf, ec)) return "gguf";
  throw std::runtime_error("neither configured MODEL_FILE nor GGUF_FILE exists");
}

static void configure_runtime(const BenchConfig& config) {
  const auto set_if_configured = [&](const char* env_key, const char* config_key) {
    const std::string value = config_value(config, config_key);
    if (!value.empty()) set_env_value(env_key, value);
  };
  set_if_configured("QWENOX_KV_TYPE", "KV_TYPE");
  set_if_configured("QWENOX_MTP_KV_TYPE", "MTP_KV_TYPE");
  const int prefill_chunk = config_int(config, "PREFILL_CHUNK", 0);
  if (prefill_chunk > 0) {
    set_env_value("QWENOX_PREFILL_CHUNK", std::to_string(prefill_chunk));
  } else {
#ifdef _WIN32
    unset_env_value("QWENOX_PREFILL_CHUNK");
#else
    set_env_value("QWENOX_PREFILL_CHUNK", "16384");
#endif
  }
  set_env_value("QWENOX_KVSNAP", "0");
  unset_env_value("QWENOX_CONC_PREFILL_CHUNK");
  set_env_value("QWENOX_PARALLEL", "1");
  if (config_int(config, "KV_PAGED", 1)) {
    set_env_value("QWENOX_KV_PAGED", "1");
    const int pool_tokens = config_int(config, "KV_POOL_TOKENS", 0);
    if (pool_tokens > 0) set_env_value("QWENOX_KV_POOL_TOKENS", std::to_string(pool_tokens));
    else unset_env_value("QWENOX_KV_POOL_TOKENS");
  } else {
    unset_env_value("QWENOX_KV_PAGED");
    unset_env_value("QWENOX_KV_POOL_TOKENS");
  }
  if (config_int(config, "PLE_URING", 1)) set_env_value("QWENOX_PLE_URING", "1");
  else unset_env_value("QWENOX_PLE_URING");
  // MOE_A4=1–3：prefill MoE 4-bit 激活位掩码（0/未设 = 关，与引擎侧语义一致）
  set_if_configured("QWENOX_MOE_A4", "MOE_A4");
  set_if_configured("QWENOX_ROUTER_Q8", "ROUTER_Q8");
  set_if_configured("QWENOX_GGUF_NATIVE", "GGUF_NATIVE");
  // GGUF_DENSE_Q6=1：GGUF dense 加载期重压缩 q6g64（0/未设 = 关，与引擎侧语义一致）
  set_if_configured("QWENOX_GGUF_DENSE_Q6", "GGUF_DENSE_Q6");
  // 控制向量（CVEC，见 docs/CVEC.md）：空 = 关闭。
  set_if_configured("QWENOX_CVEC", "CVEC");
  set_if_configured("QWENOX_CVEC_MODE", "CVEC_MODE");
  set_if_configured("QWENOX_CVEC_SCALE", "CVEC_SCALE");
  set_if_configured("QWENOX_CVEC_LAYERS", "CVEC_LAYERS");
  set_if_configured("QWENOX_ROPE_FACTOR", "ROPE_FACTOR");
  set_if_configured("QWENOX_ROPE_ORIGINAL_CTX", "ROPE_ORIGINAL_CTX");
  set_if_configured("QWENOX_ROPE_BETA_FAST", "ROPE_BETA_FAST");
  set_if_configured("QWENOX_ROPE_BETA_SLOW", "ROPE_BETA_SLOW");
  set_if_configured("QWENOX_ROPE_ATTN_SCALE", "ROPE_ATTN_SCALE");
  const std::string gamma = config_value(config, "MTP_GAMMA");
  if (!gamma.empty() && gamma != "0") set_env_value("QWENOX_SPEC_GAMMA", gamma);
  else unset_env_value("QWENOX_SPEC_GAMMA");
}

struct ModelPaths {
  std::string format;
  std::filesystem::path base;
  std::vector<std::filesystem::path> overlays;
  std::filesystem::path mtp;
};

static ModelPaths configured_model(const BenchConfig& config) {
  ModelPaths result;
  result.format = choose_format(config);
  if (result.format == "hgn") {
    result.base = rooted_path(config, config_value(config, "MODEL_FILE"));
    require_file(result.base, "HGN model");
    const auto overlay = rooted_path(config, config_value(config, "OVERLAY_FILE"));
    if (!overlay.empty()) {  // optional: warn and skip when missing (e.g. v2 with a stale config)
      std::error_code ec;
      if (std::filesystem::is_regular_file(overlay, ec))
        result.overlays.push_back(overlay);
      else
        fprintf(stderr, "Warning: HGN overlay not found, skipped: %s (v2 weights need no overlay; "
                        "set OVERLAY_FILE=\"\" to silence)\n", overlay.string().c_str());
    }
    // PLE n-gram table: same file as MODEL_FILE for w4b, separate *-ngram.hgn for v2.
    const auto ngram = rooted_path(config, config_value(config, "NGRAM_FILE"));
    if (!ngram.empty()) {
      require_file(ngram, "HGN n-gram table");
      std::error_code ec;
      if (!std::filesystem::equivalent(ngram, result.base, ec)) result.overlays.push_back(ngram);
    }
    result.mtp = rooted_path(config, config_value(config, "MTP_FILE"));
    if (!result.mtp.empty()) {
      require_file(result.mtp, "HGN MTP weights");
      result.overlays.push_back(result.mtp);
    }
  } else {
    result.base = rooted_path(config, config_value(config, "GGUF_FILE"));
    require_file(result.base, "GGUF model shard");
    result.mtp = rooted_path(config, config_value(config, "GGUF_MTP_FILE"));
    if (!result.mtp.empty()) require_file(result.mtp, "GGUF MTP weights");
    const auto ple = rooted_path(config, config_value(config, "GGUF_PLE_FILE"));
    if (!ple.empty()) {
      require_file(ple, "GGUF PLE table");
      set_env_value("QWENOX_GGUF_PLE", ple.string());
    }
    const auto i4r = rooted_path(config, config_value(config, "GGUF_I4R_PATCH"));
    if (!i4r.empty()) {
      require_file(i4r, "GGUF i4r expert patch");
      result.overlays.push_back(i4r);
      set_env_value("QWENOX_GGUF_EXPERTS", "0");
    }
  }
  return result;
}

static void configure_gguf_mtp(const ModelPaths& model) {
  if (model.format == "gguf") {
    gguf_base_setup(model.base.string());
    set_env_value("QWENOX_GGUF_MTP", model.mtp.string());
  }
}

struct LoadedModel {
  std::unique_ptr<Checkpoint> checkpoint;
  std::unique_ptr<GpuModel> model;
};

static LoadedModel load_model(const ModelPaths& paths, int maxctx) {
  LoadedModel loaded;
  loaded.checkpoint = open_base(paths.base.string());
  Checkpoint& checkpoint = *loaded.checkpoint;
  lmhead_base_capture(checkpoint);
  std::vector<std::string> gguf_ovls;
  for (const auto& overlay : paths.overlays) {
    if (paths.format == "hgn" && is_gguf_path(overlay.string())) {
      gguf_ovls.push_back(overlay.string());
      continue;
    }
    if (const char* why = checkpoint.add_overlay(overlay.string().c_str()))
      fprintf(stderr, "overlay %s: %s, skipped\n", overlay.string().c_str(), why);
  }
  fprintf(stdout, "Loading %s weights...\n", paths.format == "hgn" ? "HGN" : "GGUF");
  fflush(stdout);
  gguf_dense_apply(checkpoint);
  hgn_cfg_and_ple_apply(checkpoint, gguf_ovls, true);
  g_cfg.vocab = (int)checkpoint.at("lm_head.weight").dims[0];
  memstats_capture_hip_baseline();
  devarena_init(checkpoint, maxctx);
  load_arena(checkpoint);
  v2_init(checkpoint);  // hgn v2 sidecars / codebook (no-op for v1 and GGUF)
  loaded.model = std::make_unique<GpuModel>(checkpoint, maxctx);
  loaded.model->setup_draft_lmhead(g_lmhead_base_ok ? &g_lmhead_base : nullptr);
  loaded.model->setup_draft_vocab_list();
  gguf_dense_release(checkpoint);
  loaded.model->ple_on = true;
  loaded.model->build_graphs();
  return loaded;
}

static double seconds_since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

struct PrefillRow {
  std::string name;
  size_t tokens = 0;
  double rate = 0;
};

struct DecodeRow {
  std::string name;
  size_t prompt_tokens = 0;
  double rate = 0;
  double acceptance = 0;
};

struct IncrementRow {
  size_t base = 0;
  size_t tokens = 0;
  double ms = 0;
};

struct BenchSummary {
  std::string format;
  std::string model_path;
  int maxctx = 0;
  int prefill_repeats = 0;
  std::vector<PrefillRow> prefill_rows;
  double prefill_avg = 0;
  bool increment_ran = false;
  int increment_repeats = 0;
  size_t increment_base = 0;
  std::vector<IncrementRow> increment_rows;
  bool decode_ran = false;
  int decode_gamma = 0;
  int decode_generated = 0;
  int decode_repeats = 0;
  std::vector<DecodeRow> decode_rows;
  double decode_avg = 0;
  double decode_accept_avg = 0;
};

// The per-stage tables above are the detailed record; the summary only
// restates the headline aggregates so nothing is printed twice.
static void print_summary(const BenchSummary& summary) {
  printf("\n================ Benchmark Summary ================\n");
  printf("Model       : %s (%s)\n", summary.model_path.c_str(), summary.format.c_str());
  printf("Max context : %d tokens\n", summary.maxctx);
  printf("Prefill     : %.1f tok/s (weighted, %zu files x %d samples)\n",
         summary.prefill_avg, summary.prefill_rows.size(), summary.prefill_repeats);
  if (summary.increment_ran)
    printf("Increment   : %zu rows (base %zu, %d sample%s per size)\n",
           summary.increment_rows.size(), summary.increment_base,
           summary.increment_repeats, summary.increment_repeats == 1 ? "" : "s");
  if (summary.decode_ran)
    printf("Decode / TG : %.1f tok/s, MTP accept %.1f%% (weighted)\n",
           summary.decode_avg, summary.decode_accept_avg * 100.0);
  else
    printf("Decode / TG : skipped (no usable MTP weights or tokenizer)\n");
  printf("===================================================\n");
}

static void run_prefill(GpuModel& model, const BenchConfig& config, int maxctx,
                        BenchSummary& summary) {
  const int repeats = config_int(config, "BENCH_PREFILL_REPEATS", 2);
  if (repeats < 1) throw std::runtime_error("BENCH_PREFILL_REPEATS must be positive");
  const auto files = token_files(config);
  summary.prefill_repeats = repeats;
  double total_tokens = 0, total_seconds = 0;
  for (const auto& path : files) {
    const std::vector<int> tokens = read_token_file(path);
    if ((int)tokens.size() > maxctx)
      throw std::runtime_error("token file exceeds MAX_CONTEXT: " + path.string());
    for (size_t index = 0; index < tokens.size(); index++) {
      if (tokens[index] < 0 || tokens[index] >= g_cfg.vocab)
        throw std::runtime_error("token " + std::to_string(tokens[index]) +
                                 " at position " + std::to_string(index) +
                                 " is outside the model vocabulary");
    }
    double elapsed = 0;
    for (int sample = 0; sample < repeats; sample++) {
      model.mtp_tap_capture = false;
      model.reset_state();
      purge_standby_maybe();
      const auto start = Clock::now();
      // quiet=false：长 prompt 需要 2-flight PLE 跨块预取（quiet 曾把它误降为
      // 1-flight）；日志静默由 model.bench_quiet 承担。
      model.prefill_batch(tokens, 0, true, /*quiet=*/false);
      CK(hipDeviceSynchronize());
      elapsed += seconds_since(start);
    }
    const double rate = tokens.size() * repeats / elapsed;
    printf("  %-18s %7zu tokens  %8.1f tok/s\n", path.stem().string().c_str(),
           tokens.size(), rate);
    summary.prefill_rows.push_back({path.stem().string(), tokens.size(), rate});
    total_tokens += (double)tokens.size() * repeats;
    total_seconds += elapsed;
  }
  summary.prefill_avg = total_tokens / total_seconds;
  printf("Prefill average: %.1f tok/s (weighted over %zu files, %d samples each)\n",
         summary.prefill_avg, files.size(), repeats);
}

// Increment (agent-style) prefill: establish a deep context once, then time
// KV-continuation calls of L new tokens each, chained so the depth grows like
// a real conversation. This exercises the path the from-scratch stage cannot
// see: cached-prefix continuation, per-request PLE gather, HC chain at small P.
// The increment slices come from the same corpus right after the base window
// (wraps around if the ladder exceeds it).
static void run_increment(GpuModel& model, const BenchConfig& config, int maxctx,
                          BenchSummary& summary) {
  if (config_int(config, "BENCH_INCREMENT", 1) == 0) return;
  const int repeats = config_int(config, "BENCH_INCREMENT_REPEATS", 2);
  const int base_size = config_int(config, "BENCH_INCREMENT_BASE", 32768);
  if (repeats < 1 || base_size < 1)
    throw std::runtime_error("BENCH_INCREMENT_REPEATS/BENCH_INCREMENT_BASE must be positive");
  const std::string sizes_text =
      config_value(config, "BENCH_INCREMENT_SIZES", "101,301,501,1001,2501");
  std::vector<int> sizes;
  for (size_t pos = 0;;) {
    const size_t comma = sizes_text.find(',', pos);
    const std::string item = sizes_text.substr(pos, comma - pos);
    char* end = nullptr;
    const long v = std::strtol(item.c_str(), &end, 10);
    if (item.empty() || *end != 0 || v < 1 || v > INT_MAX)
      throw std::runtime_error("invalid BENCH_INCREMENT_SIZES entry: " + item);
    sizes.push_back((int)v);
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  // Corpus: the largest .tokens file; base window + ladder slices from it.
  const auto files = token_files(config);
  auto largest = files.front();
  for (const auto& f : files)
    if (std::filesystem::file_size(f) > std::filesystem::file_size(largest)) largest = f;
  const std::vector<int> corpus = read_token_file(largest);
  if ((int)corpus.size() < base_size)
    throw std::runtime_error("increment corpus smaller than BENCH_INCREMENT_BASE: " +
                             largest.string());
  size_t need = (size_t)base_size;
  for (int s : sizes) need += (size_t)s * repeats;
  if (need > (size_t)maxctx)
    throw std::runtime_error("increment ladder exceeds MAX_CONTEXT");
  summary.increment_ran = true;
  summary.increment_repeats = repeats;
  summary.increment_base = (size_t)base_size;
  model.mtp_tap_capture = false;
  model.reset_state();
  model.prefill_batch(
      std::vector<int>(corpus.begin(), corpus.begin() + base_size), 0, true,
      /*quiet=*/false);
  CK(hipDeviceSynchronize());
  printf("\nIncrement prefill benchmark (KV continuation, base %d tokens, corpus %s)\n",
         base_size, largest.stem().string().c_str());
  printf("  %-10s %7s %10s %12s\n", "base", "+tokens", "ms", "tok/s");
  size_t base = (size_t)base_size, pos = (size_t)base_size;
  for (int sample = 0; sample < repeats; sample++) {
    for (const int L : sizes) {
      std::vector<int> inc((size_t)L);
      for (int i = 0; i < L; i++)
        inc[i] = corpus[(pos + (size_t)i) % corpus.size()];
      pos += (size_t)L;
      const auto start = Clock::now();
      model.prefill_batch(inc, (int)base, true, /*quiet=*/false);
      CK(hipDeviceSynchronize());
      const double ms = seconds_since(start) * 1000.0;
      printf("  %-10zu %7d %10.1f %12.1f\n", base, L, ms, L * 1000.0 / ms);
      summary.increment_rows.push_back({base, (size_t)L, ms});
      base += (size_t)L;
    }
  }
}

struct DecodeCase {
  const char* name;
  const char* prompt;
};

static std::vector<int> encode_case(const qwenox::Tokenizer& tokenizer,
                                    const std::string* jinja_source,
                                    bool enable_thinking, const char* prompt) {
  std::string formatted;
  std::vector<qwenox::LiteralRange> literal;
  std::string err;
  if (!chat_template::render_single_user_prompt(jinja_source, prompt, enable_thinking,
                                                &formatted, &literal, &err)) {
    throw std::runtime_error("chat template render failed: " + err);
  }
  const std::vector<qwenox::TokenSpan> spans =
      tokenizer.encode_with_offsets(formatted, false, nullptr, &literal);
  std::vector<int> ids;
  ids.reserve(spans.size());
  for (const auto& span : spans) ids.push_back(span.id);
  return ids;
}

static bool is_gguf_path(const std::filesystem::path& path) {
  std::string ext = path.extension().string();
  for (char& c : ext) c = (char)std::tolower((unsigned char)c);
  return ext == ".gguf";
}

static bool load_tokenizer_path(const std::filesystem::path& path,
                                qwenox::Tokenizer& tokenizer, std::string* err) {
  return is_gguf_path(path) ? tokenizer.load_gguf(path.string(), err)
                            : tokenizer.load(path.string(), err);
}

static bool load_bench_tokenizer(const BenchConfig& config, const ModelPaths& paths,
                                 qwenox::Tokenizer& tokenizer, std::string& error) {
  std::string primary_src;
  std::string primary_err;
  const std::filesystem::path tokenizer_dir =
      rooted_path(config, config_value(config, "TOKENIZER_DIR"));
  const std::filesystem::path bundled_dir = config.root / "data" / "tokenizer";

  // GGUF embeds its own tokenizer (tokenizer.ggml.*); prefer it over external
  // TOKENIZER_DIR so GGUF benchmarks do not require a separate tokenizer.json.
  if (paths.format == "gguf") {
    primary_src = paths.base.string();
    if (tokenizer.load_gguf(primary_src, &primary_err)) return true;
    std::string fb_err;
    if (!tokenizer_dir.empty() && load_tokenizer_path(tokenizer_dir, tokenizer, &fb_err)) {
      fprintf(stderr, "bench: GGUF embedded tokenizer unavailable (%s); using %s\n",
              primary_err.c_str(), tokenizer_dir.string().c_str());
      return true;
    }
    if (tokenizer.load(bundled_dir.string(), &fb_err)) {
      fprintf(stderr, "bench: GGUF embedded tokenizer unavailable (%s); using bundled %s\n",
              primary_err.c_str(), bundled_dir.string().c_str());
      return true;
    }
    error = "GGUF " + primary_src + " (" + primary_err + ")";
    return false;
  }

  if (const gguf::File* gf = g_gguf_ple ? g_gguf_ple : g_gguf_mtp;
      gf && !gf->mappings().empty()) {
    std::string gf_err;
    if (tokenizer.load_gguf(gf->mappings()[0].path, &gf_err)) return true;
  }
  primary_src = tokenizer_dir.string();
  if (!tokenizer_dir.empty() && load_tokenizer_path(tokenizer_dir, tokenizer, &primary_err))
    return true;
  if (tokenizer_dir.empty()) primary_err = "TOKENIZER_DIR is empty";
  std::string fb_err;
  if (tokenizer.load(bundled_dir.string(), &fb_err)) {
    fprintf(stderr, "bench: tokenizer %s unavailable (%s); using bundled %s\n",
            primary_src.empty() ? "<unset>" : primary_src.c_str(),
            primary_err.c_str(), bundled_dir.string().c_str());
    return true;
  }
  error = (primary_src.empty() ? std::string("<unset>") : primary_src) + ": " + primary_err;
  return false;
}

static int run_decode(GpuModel& model, const BenchConfig& config, const ModelPaths& paths,
                      int maxctx, BenchSummary& summary) {
  if (!model.mtp_avail) {
    fprintf(stderr, "MTP decode benchmark skipped: no usable MTP weights are loaded.\n");
    return 1;
  }
  qwenox::Tokenizer tokenizer;
  std::string tokenizer_error;
  if (!load_bench_tokenizer(config, paths, tokenizer, tokenizer_error)) {
    fprintf(stderr, "MTP decode benchmark skipped: cannot load tokenizer from %s\n",
            tokenizer_error.c_str());
    return 1;
  }
  std::string gguf_chat_template;
  const std::string* jinja_source = nullptr;
  if (paths.format == "gguf") {
    if (g_gguf) gguf_chat_template = g_gguf->kv_s("tokenizer.chat_template");
    if (gguf_chat_template.empty()) {
      fprintf(stderr,
              "MTP decode benchmark skipped: GGUF tokenizer.chat_template is missing or empty (%s)\n",
              paths.base.string().c_str());
      return 1;
    }
    jinja_source = &gguf_chat_template;
  } else if (const gguf::File* gf = g_gguf_ple ? g_gguf_ple : g_gguf_mtp) {
    gguf_chat_template = gf->kv_s("tokenizer.chat_template");
    if (!gguf_chat_template.empty()) jinja_source = &gguf_chat_template;
  }
  if (!jinja_source && paths.format == "hgn" && g_cfg.d == 2048 && g_cfg.layers == 40) {
    jinja_source = &chat_template::qwen4_35b_jinja_template();
  }
  const bool enable_thinking = config_int(config, "BENCH_THINKING", 1) != 0;
  const DecodeCase cases[] = {
      {"python-code", "Write a correct Python function that parses a CSV file, validates "
                       "an integer column, and returns the rows sorted by that column. "
                       "Explain the time complexity briefly."},
      {"creative-writing", "Write a short original science-fiction scene about a mechanic "
                          "repairing a weather satellite during an unexpected solar storm. "
                          "Use vivid but concise prose."},
      {"common-sense-qa", "Answer this common-sense question in two or three sentences: "
                         "Why should a person dry a wet floor before walking across it?"},
  };
  // BENCH_CHAIN=1: 走 spec_loop_chain（serve 同款：ngram + MTP + 联合起草），
  // 并追加一个"复述编辑"场景（答案大段逐字复述 prompt，文本查表的主场）。
  const bool chain_mode = config_int(config, "BENCH_CHAIN", 0) != 0;
  const DecodeCase repeat_case = {
      "repeat-edit",
      "Here is a Python module:\n\n```python\n"
      "class RateLimiter:\n"
      "    def __init__(self, max_calls: int, period_secs: float):\n"
      "        self.max_calls = max_calls\n"
      "        self.period_secs = period_secs\n"
      "        self.calls = []\n\n"
      "    def allow(self) -> bool:\n"
      "        now = time.monotonic()\n"
      "        self.calls = [t for t in self.calls if now - t < self.period_secs]\n"
      "        if len(self.calls) >= self.max_calls:\n"
      "            return False\n"
      "        self.calls.append(now)\n"
      "        return True\n\n"
      "    def reset(self):\n"
      "        self.calls = []\n"
      "```\n\n"
      "Output the same module with the method `allow` renamed to `acquire`. "
      "Keep everything else byte-for-byte identical. Output only the code block."};
  // 中文对照三场景（chain 模式下与英文场景一起跑）：代码、散文、复述编辑。
  const DecodeCase zh_cases[] = {
      {"zh-code", "写一个正确的 Python 函数：解析一个 CSV 文件，校验其中一列"
                  "是否为整数，并按该列排序后返回所有行。简要说明时间复杂度。"},
      {"zh-prose", "写一段原创科幻小故事：一位维修工程师在一场突如其来的太阳"
                   "风暴中抢修一颗气象卫星。文字凝练而生动，两百字左右。"},
      {"zh-repeat", "下面是一份会议室使用规定：\n\n"
                    "《会议室使用规定》\n"
                    "一、会议室使用前须提前一天在行政系统预约，预约成功后方可使用。\n"
                    "二、会议室使用期间须保持室内整洁，不得在桌面粘贴任何物品。\n"
                    "三、会议室使用结束后须关闭投影仪、空调与照明设备。\n"
                    "四、会议室使用结束后须将桌椅归位，并带走全部个人物品。\n"
                    "五、违反上述规定两次以上的部门，将被暂停预约资格一周。\n\n"
                    "请把这份规定中所有的“一天”改成“两天”，其余内容逐字不变，"
                    "完整输出修改后的全文。"},
  };
  const int repeats = config_int(config, "BENCH_DECODE_REPEATS", 2);
  const int generated = config_int(config, "BENCH_DECODE_TOKENS", 128);
  if (repeats < 1 || generated < 1)
    throw std::runtime_error("BENCH_DECODE_REPEATS and BENCH_DECODE_TOKENS must be positive");
  int gamma = config_int(config, "MTP_GAMMA", 4);
  if (gamma == 0) gamma = 4;  // 0/未配：稳定的固定基准档
  gamma = std::max(1, std::min(8, gamma));
  summary.decode_ran = true;
  summary.decode_gamma = gamma;
  summary.decode_generated = generated;
  summary.decode_repeats = repeats;
  printf("\nTG / MTP decode benchmark (greedy, gamma=%d, thinking=%s, %d generated tokens)\n",
         gamma, enable_thinking ? "on" : "off", generated);
  printf("  %-18s %7s %10s %12s %14s\n", "scenario", "prompt", "decode", "MTP accept", "samples");
  double total_tokens = 0, total_seconds = 0, total_proposed = 0, total_accepted = 0;
  std::vector<DecodeCase> todo(cases, cases + 3);
  if (chain_mode) {
    todo.push_back(repeat_case);
    for (const auto& c : zh_cases) todo.push_back(c);
  }
  for (const auto& test : todo) {
    const std::vector<int> prompt =
        encode_case(tokenizer, jinja_source, enable_thinking, test.prompt);
    if ((int)prompt.size() + generated > maxctx)
      throw std::runtime_error(std::string("decode case exceeds MAX_CONTEXT: ") + test.name);
    double elapsed = 0, accepted = 0, proposed = 0, decoded = 0;
    for (int sample = 0; sample < repeats; sample++) {
      model.mtp_tap_capture = true;
      model.reset_state();
      const int first = model.prefill_batch(prompt, 0, true, /*quiet=*/true);
      CK(hipDeviceSynchronize());
      const auto start = Clock::now();
      const std::vector<int> output =
          chain_mode ? model.spec_loop_chain(first, generated, gamma)
                     : model.spec_loop(first, generated, gamma);
      CK(hipDeviceSynchronize());
      elapsed += seconds_since(start);
      decoded += output.size();
      proposed += model.last_spec_proposed;
      accepted += std::max(0, model.last_spec_commit - model.last_spec_rounds);
    }
    const double rate = decoded / elapsed;
    const double acceptance = proposed > 0 ? accepted / proposed : 0;
    printf("  %-18s %7zu %10.1f %11.1f%% %14d\n", test.name, prompt.size(), rate,
           acceptance * 100.0, repeats);
    summary.decode_rows.push_back({test.name, prompt.size(), rate, acceptance});
    total_tokens += decoded;
    total_seconds += elapsed;
    total_proposed += proposed;
    total_accepted += accepted;
  }
  summary.decode_avg = total_tokens / total_seconds;
  summary.decode_accept_avg = total_proposed > 0 ? total_accepted / total_proposed : 0;
  printf("TG average: %.1f tok/s; MTP acceptance average: %.1f%% (weighted)\n",
         summary.decode_avg, summary.decode_accept_avg * 100.0);
  // BENCH_SERIAL=1: 纯串行 AR 解码（无投机），配合 QWENOX_PERF=1 输出
  // embed/ple/attn/moe/head 五段 ms/token，用于屋顶分析。
  if (config_int(config, "BENCH_SERIAL", 0)) {
    const std::vector<int> prompt =
        encode_case(tokenizer, jinja_source, enable_thinking, cases[0].prompt);
    model.mtp_tap_capture = false;
    model.reset_state();
    int cur = model.prefill_batch(prompt, 0, true, /*quiet=*/true);
    CK(hipDeviceSynchronize());
    const auto t0 = Clock::now();
    for (int i = 0; i < generated; i++) cur = model.forward(cur);
    CK(hipDeviceSynchronize());
    const double sec = seconds_since(t0);
    printf("Serial decode: %.1f tok/s (%d tokens, %.2f s)\n", generated / sec,
           generated, sec);
    model.perf_report();
  }
  return 0;
}

}  // namespace

int run(const char* argv0, int argc, char** argv) {
  // 兼容旧独立程序的 run 关键字：--bench run 与 --bench 等价。
  if (argc > 0 &&
      (std::strcmp(argv[0], "run") == 0 || std::strcmp(argv[0], "--run") == 0)) {
    argv++;
    argc--;
  }
  if (argc != 0) {
    fprintf(stderr, "Usage: qwenox-engine --bench [run]\n");
    return 2;
  }
  try {
    const std::filesystem::path root = find_root(argv0);
    BenchConfig config = read_service_config(root / "service.conf");
    configure_runtime(config);
    const ModelPaths paths = configured_model(config);
    configure_gguf_mtp(paths);
    std::string rope_error;
    if (!rope_from_env(g_cfg.rope, rope_error))
      throw std::runtime_error("invalid RoPE configuration: " + rope_error);
    const int maxctx = config_int(config, "MAX_CONTEXT", 262144);
    if (maxctx < 1) throw std::runtime_error("MAX_CONTEXT must be positive");
    hip_configure_sync_policy();
    const std::string budget = config_value(config, "QSA_INDEXER_BUDGET", "0");
    if (!budget.empty() && budget != "0" && budget != "4096")
      throw std::runtime_error("QSA_INDEXER_BUDGET must be 0 or 4096");
    const char* effective = getenv("QWENOX_INDEXER_BUDGET");
    if (!effective || !*effective) effective = budget == "4096" ? "4096" : "2048";
    if (!init_index_budget(effective)) return 2;
    LoadedModel loaded = load_model(paths, maxctx);
    GpuModel& model = *loaded.model;
    std::vector<int> warm((size_t)model.maxbatch, 0);
    model.mtp_tap_capture = false;
    model.bench_quiet = true;
    model.prefill_batch(warm, 0, true, /*quiet=*/true);
    CK(hipDeviceSynchronize());
    model.reset_state();
    printf("Model load: PASS (%s)\n", paths.base.string().c_str());
    BenchSummary summary;
    summary.format = paths.format;
    summary.model_path = paths.base.string();
    summary.maxctx = maxctx;
    printf("\nPrefill benchmark\n");
    if (config_int(config, "BENCH_PREFILL", 1)) {
      run_prefill(model, config, maxctx, summary);
      run_increment(model, config, maxctx, summary);
    }
    const int decode_result = run_decode(model, config, paths, maxctx, summary);
    print_summary(summary);
    if (decode_result != 0) return decode_result;
    printf("\nBenchmark complete: PASS\n");
    return 0;
  } catch (const std::bad_alloc&) {
    fprintf(stderr, "Benchmark aborted: host memory allocation failed.\n");
    return 1;
  } catch (const std::exception& error) {
    fprintf(stderr, "Benchmark aborted: %s\n", error.what());
    return 1;
  }
}

}  // namespace qxbench
