#pragma once

#include "chat_template.h"

namespace chat_template {

RenderResult render_jinja_chat_template(const std::string& source, const json* messages,
                                        const Options& opts);

}  // namespace chat_template
