#include "jinja_template.h"

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include <jinja/parser.h>
#include <jinja/runtime.h>

namespace chat_template {
namespace {

constexpr uint32_t kAssistantInput = 1u << 1;

std::mutex g_programs_mtx;
std::unordered_map<std::string, std::unique_ptr<jinja::program>> g_programs;

const jinja::program* compile_template(const std::string& source) {
    std::lock_guard<std::mutex> lk(g_programs_mtx);
    auto& slot = g_programs[source];
    if (!slot) {
        jinja::lexer lexer;
        slot = std::make_unique<jinja::program>(
            jinja::parse_from_tokens(lexer.tokenize(source)));
    }
    return slot.get();
}

void add_option(jinja::context& ctx, const char* name, const json* value) {
    if (value != nullptr) ctx.set_val(name, jinja::value_from_json(*value, jinja::MARK_INPUT));
}

}  // namespace

RenderResult render_jinja_chat_template(const std::string& source, const json* messages,
                                        const Options& opts) {
    RenderResult result;
    try {
        const jinja::program* program = compile_template(source);
        jinja::context ctx(source);
        if (messages != nullptr)
            ctx.set_val("messages", jinja::value_from_json(*messages, jinja::MARK_INPUT));
        add_option(ctx, "tools", opts.tools);
        add_option(ctx, "add_generation_prompt", opts.add_generation_prompt);
        add_option(ctx, "reasoning_effort", opts.reasoning_effort);
        add_option(ctx, "enable_thinking", opts.enable_thinking);
        add_option(ctx, "preserve_thinking", opts.preserve_thinking);
        add_option(ctx, "preserve_reasoning", opts.preserve_reasoning);
        add_option(ctx, "auto_disable_thinking_with_tools", opts.auto_disable_thinking_with_tools);
        add_option(ctx, "tool_call_format", opts.tool_call_format);
        add_option(ctx, "max_tool_arg_chars", opts.max_tool_arg_chars);
        add_option(ctx, "max_tool_response_chars", opts.max_tool_response_chars);
        add_option(ctx, "add_vision_id", opts.add_vision_id);

        jinja::value msgs = ctx.get_val("messages");
        if (jinja::is_val<jinja::value_array>(msgs)) {
            const jinja::value role_key = jinja::mk_val<jinja::value_string>("role");
            const jinja::value assistant = jinja::mk_val<jinja::value_string>("assistant");
            for (const jinja::value& msg : msgs->as_array()) {
                jinja::value role = msg->find(role_key);
                if (jinja::is_val<jinja::value_string>(role) &&
                    role->as_string().equals(assistant->as_string()))
                    jinja::value_mark_input(msg, jinja::MARK_INPUT | kAssistantInput);
            }
        }

        jinja::runtime runtime(ctx);
        jinja::value_string parts =
            jinja::runtime::gather_string_parts(runtime.execute(*program));
        for (const jinja::string_part& part : parts->val_str.parts) {
            if (part.val.empty()) continue;
            const size_t at = result.text.size();
            result.text += part.val;
            if (!part.is_input()) continue;
            const bool keep_plain = (part.mark & kAssistantInput) != 0;
            if (!result.literal.empty() && result.literal.back().end == at &&
                result.literal.back().keep_plain == keep_plain) {
                result.literal.back().end = result.text.size();
            } else {
                result.literal.push_back({at, result.text.size(), keep_plain});
            }
        }

        const size_t turn = result.text.rfind("<|im_start|>assistant\n");
        const std::string tail = turn == std::string::npos ? result.text
                                                           : result.text.substr(turn);
        const size_t open = tail.rfind("<think>");
        const size_t close = tail.rfind("</think>");
        result.thinking_enabled = open != std::string::npos &&
                                  (close == std::string::npos || open > close);
        result.ok = true;
    } catch (const std::exception& e) {
        result.error = e.what();
    }
    return result;
}

}  // namespace chat_template
