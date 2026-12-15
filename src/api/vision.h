#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tokenizer.h"

namespace vision {

using json = nlohmann::ordered_json;

struct PreprocessConfig {
    std::array<float, 3> mean{0.48145466f, 0.4578275f, 0.40821073f};
    std::array<float, 3> stdev{0.26862954f, 0.26130258f, 0.27577711f};

    static PreprocessConfig qwen38() {
        return PreprocessConfig{
            {0.48145466f, 0.4578275f, 0.40821073f},
            {0.26862954f, 0.26130258f, 0.27577711f},
        };
    }

    static PreprocessConfig qwen4() {
        return PreprocessConfig{
            {0.5f, 0.5f, 0.5f},
            {0.5f, 0.5f, 0.5f},
        };
    }
};

// Validate RGB normalization constants (all 3 channels finite, stdev > 0).
bool valid_config(const PreprocessConfig& cfg, std::string* error = nullptr);

struct Frame {
    std::array<int, 3> grid{1, 0, 0};
    std::vector<float> patches;

    int pad_tokens() const { return grid[0] * grid[1] * grid[2] / 4; }
};

// Decode a data URL or bare base64 payload. HTTP(S) is deliberately rejected.
bool decode_image_url(const std::string& value, std::vector<uint8_t>* bytes,
                      std::string* error);

// Per-request image cap: QWENOX_API_MAX_IMAGES (service.conf MAX_IMAGES),
// default 8, ceiling 256 (= engine GEN-protocol frame ceiling).
int max_images();

// Decode PNG/JPEG/WebP, smart-resize it, normalize it, and build Qwen patches.
bool preprocess(const std::vector<uint8_t>& bytes, Frame* frame, std::string* error,
                const PreprocessConfig& cfg = PreprocessConfig::qwen38());

// Extract and preprocess image parts from normalized chat messages, in order.
bool prepare_messages(const json& messages, std::vector<Frame>* frames,
                      std::string* error,
                      const PreprocessConfig& cfg = PreprocessConfig::qwen38());

struct CacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    size_t entries = 0;
    size_t bytes = 0;
};
CacheStats preprocess_cache_stats();
void clear_preprocess_cache();

// Expand only image-pad tokens inside complete vision placeholder spans.
// `starts` (optional) receives each id's byte offset in `prompt` (the copies
// of an expanded pad share the pad's offset). Only frames[i].pad_tokens() is
// read, so the frames may carry grids without patches. `literal`: the
// prompt's client-text ranges (chat_template RenderResult::literal); a
// placeholder inside one is typed text, not an image.
bool encode_prompt(const std::string& prompt, const qwenox::Tokenizer& tokenizer,
                   const std::vector<Frame>& frames, std::vector<int>* ids,
                   std::string* error, std::vector<size_t>* starts = nullptr,
                   const std::vector<qwenox::LiteralRange>* literal = nullptr);

}  // namespace vision
