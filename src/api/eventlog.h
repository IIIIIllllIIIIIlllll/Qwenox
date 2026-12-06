// eventlog: persistent structured event & error log (JSONL).
//
// Records API-side notable errors and alerts (starting with chat-template
// rendering failures, extensible to future categories) to a dedicated JSONL
// file (default logs/api-events.jsonl) and keeps an in-memory tail ring buffer
// for fast console queries (/logs) and /health summaries.
//
// Configuration: QWENOX_EVENTLOG_PATH overrides the file path ("" disables
// disk persistence and keeps entries in memory only). Rotation renames the
// active file to <path>.1 once it reaches max_bytes (default 8 MiB).
//
// Thread-safe; record() never throws and never fails an API request.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace eventlog {

struct Entry {
    uint64_t id = 0;
    int64_t ts_ms = 0;
    std::string level = "error";  // "error" | "warn" | "info"
    std::string category;         // e.g. "chat_template"
    std::string source;           // e.g. "gguf" | "internal_hgn" | "custom"
    std::string endpoint;         // e.g. "/v1/chat/completions"
    int status = 0;               // HTTP status code (0 if N/A)
    std::string message;
    std::string detail;
};

struct Summary {
    std::string path;
    uint64_t total = 0;
    uint64_t error_count = 0;
    uint64_t warn_count = 0;
    uint64_t info_count = 0;
    uint64_t chat_template_errors = 0;
    uint64_t latest_id = 0;
    int64_t latest_ts_ms = 0;
    std::string latest_level;
    std::string latest_category;
    std::string latest_source;
    std::string latest_endpoint;
    std::string latest_message;
};

struct Query {
    std::string category;  // empty = all
    std::string level;     // empty = all
    size_t limit = 100;
    size_t offset = 0;
};

struct QueryResult {
    std::string path;
    size_t total = 0;             // matching entries in memory buffer
    size_t unfiltered_total = 0;  // total entries in memory buffer
    Summary summary;
    std::vector<std::string> categories;
    std::vector<Entry> entries;   // newest first
};

// Initializes the log path and loads any existing tail from disk.
// Empty path disables file persistence (memory-only).
void configure(const std::string& path,
               size_t max_bytes = 8u * 1024u * 1024u,
               size_t max_memory_entries = 500u);

// Appends one event to memory and disk. Returns the assigned monotonic id.
uint64_t record(Entry e);

// Fast O(1) summary snapshot for /health and alert badges.
Summary summary();

// Queries recent events (newest first) with optional category/level filters.
QueryResult query(const Query& q);

// Clears both the in-memory ring buffer and the on-disk log file.
bool clear(std::string* err);

nlohmann::ordered_json entry_to_json(const Entry& e);
nlohmann::ordered_json summary_to_json(const Summary& s);

}  // namespace eventlog
