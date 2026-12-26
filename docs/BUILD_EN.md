# Building and Verification

*中文版:[BUILD.md](BUILD.md)*

## Environment

The Linux GPU target is `gfx1151` (AMD Strix Halo). Current CI and Release builds use **TheRock 10.1.0 (gfx1151)** and its `hipcc` / AMD clang. Some acceleration paths require 10.1; do not mix them with older ROCm or TheRock installations. `build.yml` is the reference for the release toolchain.

The engine requires HIP, rocBLAS, hipBLASLt, and rocPRIM development files from TheRock, plus the Linux C++ standard library. The API additionally requires g++, libpng, libjpeg, and libwebp development packages. nlohmann/json is vendored at `third_party/nlohmann/json.hpp`, so no system nlohmann-json package is required. The build scripts use `flock`, and the regression tests require Python 3.

On Ubuntu, install the host-side dependencies with:

```bash
sudo apt install build-essential libpng-dev libjpeg-dev libwebp-dev python3 util-linux curl
```

Prepare Linux TheRock in the same way as CI:

```bash
TR="$HOME/therock"
mkdir -p "$TR"
curl -fL -o /tmp/therock.tar.gz \
  https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.1.0.tar.gz
tar -xzf /tmp/therock.tar.gz -C "$TR"
rm /tmp/therock.tar.gz
export HIPCC="$TR/bin/hipcc"
export LD_LIBRARY_PATH="$TR/lib:$TR/lib/rocm_sysdeps/lib:$TR/lib/llvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Do not apply the GPU architecture flags directly to other graphics cards.

## build.sh (unified entry point)

```bash
bash build.sh                 # all: build engine + benchmark + API in parallel (default)
bash build.sh --bundle        # distribution build with all runtime dependencies
bash build.sh engine [name]   # engine only → build/<name> (default qwenox-engine)
bash build.sh bench           # standalone performance benchmark only
bash build.sh api             # API server + CLI tools only
bash build.sh test            # build ktest and run kernel unit tests
```

Artifacts:

| File | Contents |
|---|---|
| `build/qwenox-engine` | GPU engine (`src/engine/qwenox.cpp`; built-in `--bench` benchmark, see docs/BENCHMARK_EN.md) |
| `build/qwenox-api` | OpenAI-compatible API server (`src/api/*.cpp`) |
| `build/tok_cli` `tpl_cli` `eng_cli` | tokenizer / template / engine protocol CLIs |
| `build/http_selftest` `toolparse_test` `vision_test` `engine_host_test` | API / engine listen-address component self-tests |
| `build/ktest` | engine kernel unit tests |
| `build/lib` | ROCm/image runtimes and gfx1151 kernel databases from `--bundle` |

Behavior notes:

- Compilation runs under a memory limit (8 GiB) and timeout protection: 600
  seconds for engine/ktest, 120 seconds for each API target. On slower
  machines a timeout does not imply a source error — after confirming the
  compiler is still making progress, adjust the timeout seconds in the
  `compile` calls in `build.sh` to match your machine's capability.
- Each target is first compiled to a temporary file and atomically replaced
  on success; on compilation failure the last successful binary is kept and
  a non-zero status is returned.
- Compilation is refused while the engine or API is running (or another
  build/launch task holds the lock); stop the service before building.
- Environment variables: `HIPCC` (defaults to hipcc on PATH, then
  `/opt/rocm/bin/hipcc`), `GPU_ARCH` (default `gfx1151`), `CXX` (default
  `g++`), and `ROCM_PATH` (only needed when the TheRock/ROCm root cannot be
  inferred from `HIPCC`). After following the environment setup above, run
  `bash build.sh` directly, or set `HIPCC` explicitly:

```bash
HIPCC="$HOME/therock/bin/hipcc" GPU_ARCH=gfx1151 bash build.sh
```

- The default build is for local use and loads the current toolchain and system
  image runtimes; it does not create `build/lib/`. For distribution, pass
  `--bundle`; the script follows the ELF dependencies and copies the TheRock/ROCm
  user-space runtime plus the libpng/libjpeg/libwebp dependency closure
  into `build/lib/`. It also copies only the rocBLAS/hipBLASLt kernel database
  for `GPU_ARCH`. The binaries contain an `$ORIGIN/lib` RPATH and `start_hgn.sh` /
  `start_gguf.sh` explicitly select the bundled files. With newer ROCm releases that split
  kernel databases by architecture, their environment variables point to
  `library/<GPU_ARCH>/`, not the top-level `library/` directory. Deployments should copy
  the whole `build/` directory and do not need these runtimes installed separately.

## Compile options (for reference)

Engine uses `-O3 -Werror --offload-arch=gfx1151` and links rocBLAS and
hipBLASLt. By default, GPU translation units are compiled in parallel and linked
with separately compiled host objects for the tokenizer, chat template, and
Jinja engine (used by built-in `--bench`); set `QWENOX_SPLIT_TU=0` to fall back
to a single GPU translation unit:

```bash
hipcc -O3 -Werror --offload-arch=gfx1151 \
  -Wl,-rpath,'$ORIGIN/lib' -Wl,--disable-new-dtags \
  -o build/qwenox-engine src/engine/qwenox.cpp -lrocblas -lhipblaslt
```

The RPATH flags above are added only to `--bundle` distribution builds.

Do not add `-ffast-math` yourself; it changes numerical behavior.

API: C++17, `-O2 -Wall -Wextra -Wpedantic -Werror`, linked with
`-lpng -ljpeg -lwebp -lpthread`. GGUF templates are executed by the llama.cpp
Jinja engine in `third_party/llama/`; its MIT license is included with the sources
and release packages. `tools/pipeline/build_api.sh` is just a compatibility
wrapper pointing to `build.sh api`.

## Kernel unit tests (no model loaded)

`bash build.sh test` compiles and runs `tools/pipeline/ktest.cu`; the expected output
ends with `ALL PASS`. The same target runs the host-side GGUF i4r embed/loader
round-trip (`tools/gguf/gguf_i4r_embed_test.py`), whose expected output ends with
`GGUF I4R EMBED TEST: PASS`. The router Q8 cases cover 256/512-expert shapes and
validate quantization and GEMM numerics at `P=2` and `P=16`; the GDN verify replay
cases cover `hv=32/48/64` dynamic row widths (`gdn_row_f`) across `rowsave`,
`bf16_verify_pre_b`, and `commit` (FP32/BF16 with out-of-bounds canary checks); the native BF16 GGUF cases cover BF16 embedding gather (FP32 and 4-branch HC BF16), BF16 multi-row and block-per-row GEMV (including `kSilu` fusion and row invariance), fused BF16 HC up+combine, coalesced BF16 MoE GEMV (`P=1` accuracy and `P=12` dedup bit-exactness), and `gguf_map::add_q8` zero-copy and row/block-remapped BF16 passthrough; prefill fusion cases cover the fused GDN chunk scan + gated RMSNorm (`k_gdn_fused<uint16_t, true>`, 96-VGPR `amdgpu_waves_per_eu(16, 16)` 2-WG/WGP occupancy, opt-out `QWENOX_GDN_FUSED_GN=0`), merged GDN gate projections (covering both quantized and native BF16 weights, `QWENOX_GDN_AB_MERGE=0` to split `in_proj_a`/`in_proj_b`), split-N BF16-out hipBLASLt dispatch for `N=8192, K=2048` (`QWENOX_LT_SPLITN=0` to revert to a single call), the sliding-window GDN conv+L2Norm kernel (`k_gdn_conv_l2n_b_strip`), QSA union WMMA (`k_qsa_wmma_u<..., 2>` 192-VGPR 2-WG/CU occupancy and fused sigmoid-gate epilogue, `QWENOX_QSA_GATE_FUSE=0` to disable), and 2-query zoned union QSA with final-zone gate fusion (`k_qsa_wmma_zone_u2`, `qsa_wmma_zone_gate`, `qsa_wmma_zone_u2_gate`; `QWENOX_QSA_ZONE_U2=0` falls back to single-query zoned attention). These tests do not
replace full-model numerical and performance regression (for the full regression
see the "Reproduction" section of NGRAM_EN.md).

`dense_shadow_selection` checks the 64 MiB limit, matrix dimensions, weight types and exclusion of in-place HC scaling. `dense_shadow_q8g32_g4_exact` compares the BF16 cache output for repacked Q8 against standard Q8 dequantization bit for bit. Run the [full-model BF16 cache comparison](BENCHMARK_EN.md#bf16-cache-for-dense-weights) and compare the `ppl_token` rows from `--ppl` with identical tokens, chunk sizes and KV settings.

Run `QWENOX_GEMVMR_MAXP=48 bash build.sh test` for the long prefill cases below and the 48-row GEMV tests. See [128K validation](BENCHMARK_EN.md#128k-full-prefill) for full-model timing and output checks.

- `gdn_gn_padded_cut_exact` compares a 131-row scan with a padded scan split at row 64. The recurrent state and live BF16 values must match bit for bit, with untouched padding sentinels.
- `index_q8_top1024_exact` compares ascending Top-1024 block IDs against a CPU sort including ties. Q8 WMMA scores must match the FP32 reference exactly. Both budgets exercise four-query union masks and zone attention with flat and paged KV. Attention uses the CPU tolerance reported by the test.
- `zone_pad_flat_exact` and `zone_pad_paged_exact` compare contiguous and padded outputs of the final gated QSA zone, including empty and nonempty final zones with flat or permuted KV pages.
- `spec_greedy_floor` checks the disabled state, strict threshold boundary, first-token exclusion, tail truncation and interaction with calibrated costs. Run the [MTP sampling kernel tests](MTP_EN.md#decode-kernel-and-model-checks) for compact Q2 correction indexing and replay.
- `gguf_q40_widen_exact` checks signed Q4_0 nibbles, zero and negative scales, row/block remapping and expert staging. `gguf_q4k_q5k_widen_exact` compares the dequantized FP32 bytes of consecutive blocks. `gguf_widen_short_rejected` requires a truncated input to be rejected before copying. For a model check use the Agent Venus settings in [Quickstart](QUICKSTART_EN.md) and run `QWENOX_BENCH_FORMAT=gguf build/qwenox-engine --bench`. Check the 2048 budget, 48 backbone layers, embedded MTP, Q5_0 PLE and successful prompt and decode stages.
- `router_group_e512_exact` checks the layout consumed by the GGUF deduplicated kernels for 512 experts and top-10 routing at 2, 4, 5 and 8 rows. Shared, mixed and disjoint inputs must produce the exact expert IDs, counts, slot order, reset counter and untouched boundary sentinel.
- `ht_wmma_pair_partial_exact` checks the dtype 16 dual projection at every batch size from 1 to 16. Both output strides must match the corresponding rows of the guarded 17-row path bit for bit. The row after each valid output must remain zero. `ht4r_moe_g2_h_p7_m*_relrms` checks multi-pass routed experts, including double-buffered 3-bit and 4-bit loads, with relative RMS error at most 0.005.
- `draft_q2_rescore_*` checks HT4 (2048) and HT (2560) at 1 and 4 rows against full-head GEMV. Maximum absolute errors are 0.05 for logits and 0.0001 for confidence, with exact candidate argmax. `draft_q2_q8_tail_n8_exact` isolates the last 512 input dimensions and checks block selection and Q8 scores at 8 rows. `moe_q4k_q51_verify_exact` compares 2, 5 and 8 rows bit for bit with the corresponding rows of a 12-row batch.
- `hc_scatter_padded_exact` checks the 10304-element stride, padding sentinels and injection partials. `hc_down_silu_bf16_exact` and `hc_up_full_bf16_exact` compare the HC fast paths with the reference BF16 outputs for 129 rows with a partial tile and 128 rows with a full tile. The `ht4r_wmma_p117_*` tests check bitwise agreement of a partial 128-row bucket with two 64-row buckets for Trellis experts.
- `index_q8_wmma32_tmax` checks batches of 1536 and 384 queries against 8192 and 32768 key blocks respectively. The CPU reference uses integer dot products, FP32 per-head scaling and summation, then keeps the exact product of the last two FP32 factors in double precision. The VG path rounds directly to FP32 and the `gfx1151` WMMA path directly to FP16. Both require zero score mismatches at their respective precisions. All 512 selected IDs must match selection on the reference FP16 scores. Rounding to FP32 before converting to FP16 can change ties at the cutoff.

## Prefill stall regression

Run after changes to prefill events, [stall detection](CRASHDIAG_EN.md#prefill-stalls)
or Windows supervision. Requires Python 3 and a C++17 compiler. Windows also needs Git
Bash, the Windows SDK and available ephemeral loopback ports. No HIP, GPU, model or
tokenizer is required.

```bash
# Windows
python tools/pipeline/prefill_watch_test.py --cxx "${THEROCK:-/c/therock-dist-windows-gfx1151-10.1.0}/lib/llvm/bin/clang++.exe"
# Linux
python3 tools/pipeline/prefill_watch_test.py --cxx g++
```

The runner extracts the production progress and wait functions and simulates HIP events
to check layer estimates, chunk boundaries, timer resets, safe readback after cancellation,
query errors and blocked queries or readbacks. Windows also runs a stub engine to check
one retry and a manual stop during diagnostic collection. Expect exit code 0 and
`PREFILL WATCH TEST: PASS` in about 40 seconds. Test children exit automatically and
the runner cleans binaries, logs and crash reports under `build/watch-*/`.
GPU stalls and driver behavior require separate hardware validation.

## GGUF chat-template regression

The template-routing test covers the HGN internal template, GGUF embedded templates (including Qwen4-35B-A3B `off`/`low`/`high`/`xhigh` thinking effort options, `/admin/overrides` validation and force/default conflict reconciliation, and updated console static assets), chat-template error attribution and alerting (HTTP 400 `chat_template_error`, `/health` `events` summary, `logs/api-events.jsonl` persistence, `/logs` queries, and `/admin/logs/clear`), HTTP 503 from chat endpoints when the GGUF template is missing, and unaffected raw completions. Run `bash build.sh api` (or `bash build_win.sh api` on Windows) first, then:

```bash
python3 tools/api/api_chat_template_test.py --api build/qwenox-api
```

It requires only the Python 3 standard library. The test creates a synthetic tokenizer and starts a local fake engine and API in a temporary directory; no GPU or model weights are needed. Success ends with `RESULT PASS`. Child processes and temporary files are cleaned up automatically.

The real-weight A/B test compares `tpl_cli` against Jinja2 rendering of the GGUF embedded template. It covers thinking/effort, system/developer, tool calls and result ordering, image content, injected text, and error paths. It requires `build/tpl_cli` from `bash build.sh api`, Python 3, Jinja2 3.1.6, and the first GGUF shard; no GPU is used:

```bash
python3 tools/api/chat_template_ab_test.py --tpl-cli build/tpl_cli \
  --gguf /path/to/model-00001-of-00002.gguf \
  --gguf /path/to/another-model.gguf
```

Every case must have the same success/failure status on both sides, and successful renders must match byte for byte. Success ends with `PASS: <count> comparisons, 0 failures`. Repeat `--gguf` for additional weights. The test only reads GGUF metadata and creates no files.

### API Server-Override Verification

`tools/api/api_override_verify.sh` verifies the `/admin/overrides` server-side parameter overrides (the console's Sampling page): function, persistence, and authorization. It covers validation (unknown fields/modes/out-of-range values return 400), force/default/cap semantics, greedy and thinking-field rewrites, `seed` overrides (fixed-seed rewrite and injection; `-1` strips a client-pinned seed so each request is random again), the `X-Qwenox-Overrides` response header, override-table reload across restarts, and `QWENOX_API_ADMIN_KEY` authorization.

On Linux the script starts a real engine on `:8732` and a test API on `:8733` with the production environment (`start_hgn.sh --check`), requiring a `gfx1151` GPU and a configured model; the override table is written to a temporary file and `data/api-overrides.json` is never touched. Run `bash build.sh api` first (or `SKIP_BUILD=1` to skip the build), then:

```bash
bash tools/api/api_override_verify.sh
```

Success ends with `API OVERRIDE VERIFY: PASS`. The script stops the engine and API it started and removes the temporary directory; run logs stay in `logs/apiovr-*.log`.

## Starting the Service

For model preparation, the web launcher, the headless fallback, and service
shutdown, see [QUICKSTART_EN.md](QUICKSTART_EN.md). Startup instructions are
not duplicated in this build guide.

The API disconnect regression needs no GPU or model weights: it creates a
synthetic tokenizer in a temporary directory and starts a local fake engine
and API. It covers streaming/non-streaming disconnects on all three generation
endpoints, prefill, queuing, protocol draining, and the next request. Build the
API first; on Windows, use `--api build/qwenox-win.exe` instead:

```bash
python tools/api/api_disconnect_test.py --api build/qwenox-api
python tools/api/api_disconnect_test.py --api build/qwenox-api --slots 2
```

API protocol, think-guard, and streaming cache-usage regressions (`tools/api/api_regression_test.py` and `tools/api/api_think_guard_test.py` with `tools/api/api_fake_engine.py`) require only the built API binary, Python 3 stdlib, and `data/tokenizer` (no GPU or model weights). They cover OpenAI Chat Completions, Completions, Responses, and Anthropic Messages validation, tool calling, image inputs, slot queuing, think-guard resumption (preserving first-run cache counts), and streaming cache-hit reporting (`C <req> <n_prompt> <n_cached>` emitted once prefill completes so Anthropic `message_start` carries exact `input_tokens` and `cache_read_input_tokens`, SSE `: keep-alive` comments during long prefill/queue waits, forced `tool_choice`, `stop_sequences` cancellation, and legacy engines without `C`). `api_think_guard_test.py` starts and stops its own fake engine and API and cleans its temporary directory; on Windows use `--api build/qwenox-win.exe`:

```bash
python3 tools/api/api_think_guard_test.py --api build/qwenox-api
```

For `api_regression_test.py`, start the fake engine and API (on Windows pass `--console` to `build/qwenox-win.exe`), run the test, then stop both processes:

```bash
python3 tools/api/api_fake_engine.py --port 18730 --slots 1
build/qwenox-api --engine 127.0.0.1:18730 --port 18731 --tokenizer data/tokenizer --overrides ""
python3 tools/api/api_regression_test.py --base http://127.0.0.1:18731 --engine 127.0.0.1:18730 --slots 1
```

Both scripts exit `0` and end with `RESULT PASS` on success, leaving no persistent artifacts.

Engine listen-address regression (no model needed):

```bash
build/engine_host_test
```

Host-only penalty window and chunked draft row-plan regression (no GPU or model needed; expects `TOTAL: PASS`):

```bash
clang++ -std=c++17 -O2 tools/repeat_penalty_test.cpp -o build/repeat_penalty_test
build/repeat_penalty_test
```

Host-only `HostSampler` regression covering `llama.cpp` chain order (`logit_bias -> penalties -> top_k -> top_p -> min_p -> temperature`), `top_k`/`top_p`/`min_p` boundaries, dense vs sparse equivalence, greedy `logit_bias`, and residual sampling (no GPU or model needed; expects `sampler_test: ALL PASS`; writes only `build/sampler_test`):

```bash
clang++ -std=c++17 -O2 tools/sampler_test.cpp -o build/sampler_test
build/sampler_test
```

HTTP API sampling validation regression covering greedy `logit_bias`, unified `presence_penalty` `REPEAT` wiring, `top_p=0` pass-through, HTTP 400 rejection of active unsupported `llama.cpp` fields vs acceptance of disabled defaults, the effective sampling parameters recorded on the stderr `REQ <id> start` line, and preset-pinned `<base>-<preset>` model ids (`/v1/models` lists every preset, a pinned request applies that preset's override table and echoes the id in the response, the bare id follows the live override table, and unknown suffixes are not errors) (requires built API binary and Python 3 stdlib only, no GPU/model; on Windows use `--api build/qwenox-win.exe`; expects `RESULT PASS`, auto-stops fake engine and cleans temporary directory):

```bash
python3 tools/api/api_sampling_test.py --api build/qwenox-api
```

Qwenox-specific GGUF i4r embed/loader round-trip (no GPU or model needed):

```bash
python3 tools/gguf/gguf_i4r_embed_test.py --cxx g++
```

## Windows (TheRock)

The Windows version uses the independent `build_win.sh` entry point in Git Bash:

```bash
bash build_win.sh              # Engine, API, web launcher, GUI/TUI settings tools
bash build_win.sh engine       # Engine only
bash build_win.sh bench        # Alias for engine; use qwenox-engine-win.exe --bench
bash build_win.sh api          # API frontend → build/qwenox-win.exe
bash build_win.sh launcher     # ./start_win.exe + ./launcher_settings.exe
bash build_win.sh settings     # GUI settings tool → ./settings_win.exe
bash build_win.sh settings-tui # TUI settings tool → ./qwenox-settings.exe
bash build_win.sh test         # Config/KV host regressions + build and run ktest-win
bash build_win.sh vision-test  # Build vision-test-win and run --decode-only
```

`build_win.sh test` runs the CVEC configuration and KV host-side regressions
before building and running `build/ktest-win.exe`. The latter requires a GPU but
no model weights. `vision-test` builds `build/vision-test-win.exe` and runs
`--decode-only` (covering PNG/JPEG/WebP decoding, Qwen4 `0.5/0.5` and Qwen3.8
ImageNet RGB normalization, 2x2 merge-block patch order and temporal slices,
`smart_resize` / 32-pixel half-even rounding / extreme-aspect boundaries, and
multi-image preprocessing), loading neither a model nor a tokenizer.

Build a candidate API at a separate output path:

```bash
QWENOX_API_OUT=build/qwenox-webp-candidate.exe bash build_win.sh api
```

Build entry points run in Git Bash (double-clicking `build_win.bat` also
works — it locates Git Bash automatically; it only accepts Git for Windows'
bash and deliberately avoids WSL's `System32\bash.exe`, because the build
scripts depend on Git Bash path semantics). **Git is only a build-time
dependency; it is not needed at runtime.**

Prerequisites (**build-time only**):
[TheRock](https://github.com/ROCm/TheRock) 10.1.0 for gfx1151
(default `C:\therock-dist-windows-gfx1151-10.1.0`, overridable with
`THEROCK=`) + Git Bash, CMake, Ninja, and the Windows SDK. Use `CMAKE` / `NINJA`
to override tool paths.

`build_win.sh` automatically downloads the official
[libwebp-1.6.0.tar.gz](https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz)
and verifies the pinned SHA-256
`e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564`.
WebP is a required static dependency built from source; source and caches are
kept under `build/deps/`. License files are staged in
`build/third-party-licenses/libwebp/`, and `release_win.sh` copies them into the
release package.

The first build stages all runtime dependencies into
`build/`: 6 TheRock DLLs, 3 MSVC runtimes, and the actual gfx1151 kernel db
of rocBLAS/hipBLASLt (~30M total, not the all-architecture 1.2G). **The
artifacts are self-contained: copy `build/` to any Windows machine of the
same architecture and it runs — no need to install ROCm/TheRock, and no
HIP_PATH/ROCM_PATH is set**. Windows requires 96 GiB of VRAM allocated to the
GPU in the BIOS.

## Optional tools and common build problems

CPU reference implementation and weight checker (not part of build.sh;
compile manually as needed):

```bash
g++ -O3 -Werror -std=c++17 -o build/ref src/ref.cpp
g++ -O3 -Werror -std=c++17 -o build/hgn_dump src/hgn_dump.cpp
```

Can't find `hipcc`: check that TheRock 10.1.0 was extracted as shown above,
or set `HIPCC` to its actual path.
Can't find `rocprim/...`, `hipblaslt/...` or `-lhipblaslt`: check whether the
development headers and libraries from the same TheRock installation are
complete; avoid mixing them with other ROCm/TheRock versions.
Can't find `nlohmann/json.hpp`:
make sure the repository's `third_party/nlohmann/json.hpp` is present.
Can't find `png.h`, `jpeglib.h`, or `webp/decode.h`:
install the image development packages listed above.
Getting `no kernel image` / architecture errors: verify the graphics card
against `--offload-arch`; do not just remove the flag to mask the problem.
`-Werror` failures: keep the diagnostics and fix the corresponding
compatibility issues; disabling it outright is not recommended.

## Developer-only experimental switches (not externally exposed)

GGUF MoE small-batch (`P <= 48`, trunk layers) includes developer-only cold-expert pruning switches controlled strictly via environment variables (disabled by default with zero overhead; not exposed in `service.conf`, launcher, or API):

- `QWENOX_MOE_MIN_K` (default `2`), `QWENOX_MOE_MAX_K`, `QWENOX_MOE_DROP_RATIO`, `QWENOX_MOE_DROP_MASS`, `QWENOX_MOE_SING_RATIO`, `QWENOX_MOE_MAX_UNIQ`, `QWENOX_MOE_PROTECT_ENDS`.
- Enabling pruning is a lossy approximation that noticeably increases KLD/PPL and is intended only for internal speed-vs-quality experiments.
