# llama.cpp Jinja engine

Source: https://github.com/ggml-org/llama.cpp
Upstream revision: `72a780e6a`
Source paths: `common/jinja/`, `common/unicode.cpp`, `common/unicode.h`
License: MIT; see `LICENSE`.

Local adaptations use `nlohmann::ordered_json` directly, make header helpers
`inline` for the project's `-Werror` build, and preserve input provenance through
object keys and the `tojson` filter. Other sources are upstream files.
