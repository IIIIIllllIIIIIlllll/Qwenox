#include "eventlog.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>

namespace eventlog {
namespace {

using json = nlohmann::ordered_json;

struct State {
    std::mutex mtx;
    std::string path;
    size_t max_bytes = 8u * 1024u * 1024u;
    size_t max_memory_entries = 500u;
    uint64_t next_id = 1;
    std::deque<Entry> entries;  // oldest .. newest
    Summary sum;
};

State& state() {
    static State s;
    return s;
}

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string normalize_level(const std::string& lvl) {
    if (lvl == "warn" || lvl == "warning") return "warn";
    if (lvl == "info") return "info";
    return "error";
}

void account_entry(Summary* sum, const Entry& e) {
    sum->total += 1;
    if (e.level == "warn") sum->warn_count += 1;
    else if (e.level == "info") sum->info_count += 1;
    else sum->error_count += 1;
    if (e.category == "chat_template" && e.level == "error")
        sum->chat_template_errors += 1;
    sum->latest_id = e.id;
    sum->latest_ts_ms = e.ts_ms;
    sum->latest_level = e.level;
    sum->latest_category = e.category;
    sum->latest_source = e.source;
    sum->latest_endpoint = e.endpoint;
    sum->latest_message = e.message;
}

bool parse_entry(const std::string& line, Entry* out) {
    try {
        const json j = json::parse(line);
        if (!j.is_object()) return false;
        Entry e;
        e.id = j.value("id", uint64_t{0});
        e.ts_ms = j.value("ts_ms", int64_t{0});
        e.level = normalize_level(j.value("level", std::string("error")));
        e.category = j.value("category", std::string());
        e.source = j.value("source", std::string());
        e.endpoint = j.value("endpoint", std::string());
        e.status = j.value("status", 0);
        e.message = j.value("message", std::string());
        e.detail = j.value("detail", std::string());
        *out = std::move(e);
        return true;
    } catch (...) {
        return false;
    }
}

void rotate_if_needed(const std::string& path, size_t max_bytes) {
    if (path.empty() || max_bytes == 0) return;
    std::error_code ec;
    const auto sz = std::filesystem::file_size(std::filesystem::path(path), ec);
    if (ec || sz < max_bytes) return;
    const std::filesystem::path src(path);
    const std::filesystem::path dst(path + ".1");
    std::filesystem::remove(dst, ec);
    ec.clear();
    std::filesystem::rename(src, dst, ec);
}

void append_to_disk(const std::string& path, size_t max_bytes, const Entry& e) {
    if (path.empty()) return;
    try {
        std::error_code ec;
        const std::filesystem::path p(path);
        if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path(), ec);
        rotate_if_needed(path, max_bytes);
        std::ofstream f(p, std::ios::binary | std::ios::app);
        if (!f) {
            fprintf(stderr, "qwenox-api: eventlog write failed: cannot open %s\n", path.c_str());
            return;
        }
        const std::string line = entry_to_json(e).dump(-1, ' ', false, json::error_handler_t::replace);
        f.write(line.data(), static_cast<std::streamsize>(line.size()));
        f.put('\n');
        f.flush();
    } catch (const std::exception& ex) {
        fprintf(stderr, "qwenox-api: eventlog write error: %s\n", ex.what());
    } catch (...) {
        fprintf(stderr, "qwenox-api: eventlog write error (unknown)\n");
    }
}

}  // namespace

json entry_to_json(const Entry& e) {
    json j = {
        {"id", e.id},
        {"ts_ms", e.ts_ms},
        {"level", e.level},
        {"category", e.category},
        {"source", e.source},
        {"endpoint", e.endpoint},
        {"status", e.status},
        {"message", e.message},
    };
    if (!e.detail.empty()) j["detail"] = e.detail;
    return j;
}

json summary_to_json(const Summary& s) {
    json j = {
        {"path", s.path},
        {"total", s.total},
        {"error_count", s.error_count},
        {"warn_count", s.warn_count},
        {"info_count", s.info_count},
        {"chat_template_errors", s.chat_template_errors},
        {"latest_id", s.latest_id},
        {"latest_ts_ms", s.latest_ts_ms},
        {"latest_level", s.latest_level},
        {"latest_category", s.latest_category},
        {"latest_source", s.latest_source},
        {"latest_endpoint", s.latest_endpoint},
        {"latest_message", s.latest_message},
    };
    return j;
}

void configure(const std::string& path, size_t max_bytes, size_t max_memory_entries) {
    State& st = state();
    std::lock_guard<std::mutex> lk(st.mtx);
    st.path = path;
    st.max_bytes = max_bytes;
    st.max_memory_entries = std::max<size_t>(1, max_memory_entries);
    st.entries.clear();
    st.sum = Summary{};
    st.sum.path = path;
    st.next_id = 1;

    if (path.empty()) return;
    std::ifstream f(std::filesystem::path(path), std::ios::binary);
    if (!f) return;

    std::string line;
    uint64_t max_id = 0;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        Entry e;
        if (!parse_entry(line, &e)) continue;
        if (e.id == 0) e.id = max_id + 1;
        if (e.id > max_id) max_id = e.id;
        account_entry(&st.sum, e);
        st.entries.push_back(std::move(e));
        if (st.entries.size() > st.max_memory_entries) st.entries.pop_front();
    }
    st.next_id = max_id + 1;
}

uint64_t record(Entry e) {
    State& st = state();
    std::lock_guard<std::mutex> lk(st.mtx);
    e.id = st.next_id++;
    if (e.ts_ms == 0) e.ts_ms = now_ms();
    e.level = normalize_level(e.level);
    if (e.category.empty()) e.category = "general";

    account_entry(&st.sum, e);
    st.entries.push_back(e);
    if (st.entries.size() > st.max_memory_entries) st.entries.pop_front();
    append_to_disk(st.path, st.max_bytes, e);
    return e.id;
}

Summary summary() {
    State& st = state();
    std::lock_guard<std::mutex> lk(st.mtx);
    return st.sum;
}

QueryResult query(const Query& q) {
    State& st = state();
    std::lock_guard<std::mutex> lk(st.mtx);
    QueryResult res;
    res.path = st.path;
    res.unfiltered_total = st.entries.size();
    res.summary = st.sum;

    std::set<std::string> cats;
    std::vector<const Entry*> matched;
    matched.reserve(st.entries.size());
    for (auto it = st.entries.rbegin(); it != st.entries.rend(); ++it) {
        if (!it->category.empty()) cats.insert(it->category);
        if (!q.category.empty() && it->category != q.category) continue;
        if (!q.level.empty() && it->level != q.level) continue;
        matched.push_back(&(*it));
    }
    res.categories.assign(cats.begin(), cats.end());
    res.total = matched.size();

    const size_t limit = std::min<size_t>(std::max<size_t>(1, q.limit), 500u);
    const size_t start = std::min(q.offset, matched.size());
    const size_t end = std::min(start + limit, matched.size());
    res.entries.reserve(end - start);
    for (size_t i = start; i < end; ++i) res.entries.push_back(*matched[i]);
    return res;
}

bool clear(std::string* err) {
    State& st = state();
    std::lock_guard<std::mutex> lk(st.mtx);
    if (!st.path.empty()) {
        std::error_code ec;
        const std::filesystem::path p(st.path);
        if (std::filesystem::exists(p, ec)) {
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            if (!f) {
                if (err) *err = "cannot truncate " + st.path;
                return false;
            }
        }
        std::filesystem::remove(std::filesystem::path(st.path + ".1"), ec);
    }
    st.entries.clear();
    const std::string saved_path = st.sum.path;
    st.sum = Summary{};
    st.sum.path = saved_path;
    return true;
}

}  // namespace eventlog
