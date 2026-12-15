#include "snap_cuts.h"

#include <algorithm>
#include <unordered_set>

using chat_template::json;

namespace {

// Same added-token ids as main.cpp: <|vision_end|>, <|image_pad|>, <|video_pad|>.
constexpr int kVisionEndId = 248054, kImagePadId = 248056, kVideoPadId = 248057;

bool is_pad_id(int id) { return id == kImagePadId || id == kVideoPadId; }

// Token index whose byte offset is exactly cc, or -1. `starts` is monotonically
// non-decreasing across the full sequence (expanded image pads share their
// placeholder's byte offset; tokens after <|image_pad|> strictly increase).
// Never cut at a pad token (inside or right before an image pad run).
long long token_at_char(const std::vector<size_t>& starts, const std::vector<int>& ids,
                        size_t cc) {
    const size_t n = std::min(starts.size(), ids.size());
    const auto it = std::lower_bound(starts.begin(), starts.begin() + (ptrdiff_t)n, cc);
    const size_t ti = static_cast<size_t>(it - starts.begin());
    if (ti < n && ti > 0 && *it == cc && !is_pad_id(ids[ti])) return static_cast<long long>(ti);
    return -1;
}

// Token index immediately after the last image/video run's <|vision_end|>, so
// follow-up requests that reuse the same image with a different trailing prompt
// can hit a checkpoint right after the image without re-running ViT or image prefill.
long long last_vision_end_cut(const std::vector<int>& ids) {
    size_t last_pad = ids.size();
    for (size_t i = ids.size(); i-- > 0;) {
        if (is_pad_id(ids[i])) {
            last_pad = i;
            break;
        }
    }
    if (last_pad == ids.size()) return -1;
    size_t cut = last_pad + 1;
    if (cut < ids.size() && ids[cut] == kVisionEndId) cut++;
    if (cut == 0 || cut >= ids.size() || is_pad_id(ids[cut])) return -1;
    return static_cast<long long>(cut);
}

// A prefix render is a stable boundary only when it is an exact char prefix
// of the full render (tool-role rendering depends on the NEXT message, so not
// every message end qualifies).
bool exact_prefix(const chat_template::RenderResult& pr, const std::string& text) {
    return pr.ok && pr.text.size() < text.size() &&
           text.compare(0, pr.text.size(), pr.text) == 0;
}

// End of the last message's content = just before its closing <|im_end|>.
void tail_cut_char(const chat_template::json& messages, const chat_template::Options& opts,
                   const std::string& text, std::vector<size_t>* cut_chars) {
    chat_template::RenderResult ng = chat_template::render_chat_template(&messages, opts);
    if (ng.ok && ng.text.size() <= text.size() &&
        text.compare(0, ng.text.size(), ng.text) == 0) {
        const size_t tail = ng.text.rfind("<|im_end|>");
        if (tail != std::string::npos) cut_chars->push_back(tail);
    }
}

}  // namespace

std::vector<long long> compute_snap_cuts(const chat_template::json& messages,
                                         chat_template::Options opts,
                                         const std::string& text,
                                         const std::vector<int>& ids,
                                         const std::vector<size_t>& starts) {
    opts.add_generation_prompt = nullptr;  // prefix renders stop at message ends
    std::vector<long long> cuts;
    std::unordered_set<long long> seen_tok;
    const auto add_tok = [&](long long ti) {
        if (ti > 0 && cuts.size() < 8 && seen_tok.insert(ti).second) cuts.push_back(ti);
    };
    const auto consider = [&](size_t cc) {
        add_tok(token_at_char(starts, ids, cc));
    };
    // Always include k=1 (end of messages[0], typically the system prompt) so
    // long multi-turn agent sessions never lose the shared system-prompt cut.
    if (messages.size() > 1) {
        json prefix = json::array();
        prefix.push_back(messages[0]);
        const chat_template::RenderResult pr =
            chat_template::render_chat_template(&prefix, opts);
        if (exact_prefix(pr, text)) consider(pr.text.size());
    }
    {
        std::vector<size_t> tail;
        tail_cut_char(messages, opts, text, &tail);
        for (size_t cc : tail) consider(cc);
    }
    const long long vcut = last_vision_end_cut(ids);
    bool vcut_done = (vcut < 0);
    // The remaining cuts are the largest token boundaries; walking message ends
    // from the tail reaches them after ~7 renders instead of n-1. Interleave
    // `vcut` at its descending rank so the top-8 selection matches the reference.
    for (size_t k = messages.size(); k-- > 2 && cuts.size() < 8;) {
        json prefix = json::array();
        for (size_t i = 0; i < k; i++) prefix.push_back(messages[i]);
        const chat_template::RenderResult pr =
            chat_template::render_chat_template(&prefix, opts);
        if (!exact_prefix(pr, text)) continue;
        const long long ti = token_at_char(starts, ids, pr.text.size());
        if (ti < 0) continue;
        if (!vcut_done && ti <= vcut) {
            add_tok(vcut);
            vcut_done = true;
        }
        add_tok(ti);
    }
    if (!vcut_done) add_tok(vcut);
    std::sort(cuts.begin(), cuts.end());
    return cuts;
}

std::vector<long long> compute_snap_cuts_ref(const chat_template::json& messages,
                                             chat_template::Options opts,
                                             const std::string& text,
                                             const std::vector<int>& ids,
                                             const std::vector<size_t>& starts) {
    std::vector<size_t> cut_chars;
    bool has_k1 = false;
    size_t k1_char = 0;
    opts.add_generation_prompt = nullptr;  // prefix renders stop at message ends
    for (size_t k = 1; k < messages.size(); k++) {
        json prefix = json::array();
        for (size_t i = 0; i < k; i++) prefix.push_back(messages[i]);
        chat_template::RenderResult pr =
            chat_template::render_chat_template(&prefix, opts);
        if (exact_prefix(pr, text)) {
            if (k == 1) {
                has_k1 = true;
                k1_char = pr.text.size();
            }
            cut_chars.push_back(pr.text.size());
        }
    }
    tail_cut_char(messages, opts, text, &cut_chars);
    std::sort(cut_chars.begin(), cut_chars.end());
    cut_chars.erase(std::unique(cut_chars.begin(), cut_chars.end()),
                    cut_chars.end());
    std::vector<long long> cuts;
    long long k1_tok = -1;
    for (size_t cc : cut_chars) {
        const long long ti = token_at_char(starts, ids, cc);
        if (ti > 0) {
            if (has_k1 && cc == k1_char) k1_tok = ti;
            cuts.push_back(ti);
        }
    }
    const long long vcut = last_vision_end_cut(ids);
    if (vcut > 0) cuts.push_back(vcut);
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    if (cuts.size() > 8) {
        if (k1_tok > 0) {
            std::vector<long long> kept;
            kept.reserve(8);
            kept.push_back(k1_tok);
            for (size_t i = cuts.size(); i-- > 0 && kept.size() < 8;) {
                if (cuts[i] != k1_tok) kept.push_back(cuts[i]);
            }
            std::sort(kept.begin(), kept.end());
            cuts = std::move(kept);
        } else {
            cuts.erase(cuts.begin(), cuts.end() - 8);
        }
    }
    return cuts;
}
