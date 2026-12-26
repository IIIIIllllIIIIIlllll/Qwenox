# Quick Start

*中文：[QUICKSTART.md](QUICKSTART.md)*

This guide explains how to run Qwenox on an AMD `gfx1151` GPU using a prebuilt Release package. The package includes the required runtime libraries, so you do not need to install ROCm, TheRock, or a development toolchain. Model weights must be obtained separately.

## 1. Download and Extract

Open the project's [GitHub Releases](https://github.com/IIIIIllllIIIIIlllll/gfx1151-tools/releases) and download the file for your system:

| System | Release file |
|---|---|
| Windows x64 | `qwenox-<version>-win64.zip` |
| Linux x64 | `qwenox-<version>-linux-x64.tar.gz` |

You can also download `SHA256SUMS` to verify file integrity.

- **Windows**: Extract the ZIP archive and enter the resulting `qwenox-<version>-win64` directory.
- **Linux**: Run the following commands in the download directory, then enter the extracted directory:

```bash
tar -xzf qwenox-*-linux-x64.tar.gz
cd qwenox-*-linux-x64
```

## 2. Prepare the Model

The Release package does not include model weights. **hgn v2 / HT4** is recommended by default. Place these files in `models/` under the package root:

```text
models/
  qwen38-flash-next-v2.hgn          # Main model (v2 / ht43, or Halogen 0.22+ HT4 such as qwen4-35b-a3b-ht4.hgn), required
  qwen38-flash-next-ngram.hgn       # PLE n-gram table (standalone *-ngram.hgn, or matching .gguf borrowed zero-copy), required
  tokenizer/tokenizer.json          # Tokenizer (optional when NGRAM_FILE or MTP_FILE points to a .gguf with embedded tokenizer metadata)
  qwen38-flash-next-vision.hgn      # Vision tower (.hgn or mmproj-*.gguf), only for vision serving
```

The engine infers model dimensions automatically from `.hgn` tensor shapes, supporting both Qwen3.8-Flash-Next (`d=2560`, 48 layers, 512 experts / top-10, 256K native context) and Qwen4-35B-A3B (`d=2048`, 40 layers, 256 experts / top-8, 1M native context; `QWENOX_TOPK` overrides top-k), with native support for both `hgn v2` (`variant 0x1208/0x1206`) and Halogen `0.22+` `HT4` (`variant 0x1308/0x1306`, `{0x8d27, 0xb27b}` hashed codebook) across dense projections and 3D routed experts. The main checkpoint already embeds the MTP draft head (`mtp.*`), so a separate `*-mtp.hgn` is not needed (an external drafter `.hgn` overlay can still be applied, a matching GGUF MTP sidecar can override it via `MTP_FILE=mtp-*.gguf` / `QWENOX_GGUF_MTP`, or MTP can be disabled via `QWENOX_NOSPEC=1` / `MTP=0`). When a standalone `*-ngram.hgn` is not present, point `NGRAM_FILE` (or a positional engine overlay argument / `QWENOX_GGUF_PLE=<path.gguf>`) to a matching `.gguf` file to borrow `per_layer_token_embd.weight` zero-copy (offline CLI runs also accept `--no-ple` to skip loading the PLE table); `VISION_FILE` likewise accepts `.hgn` or `mmproj-*.gguf`. When serving pure Qwen4-35B-A3B `.hgn` without a `.gguf` companion carrying `tokenizer.chat_template`, the engine reports the model ID via `I META` and the API automatically falls back to the built-in Qwen4-35B chat template. In the web launcher, HGN v2 for both Qwen3.8 and Qwen4-35B provides optional toggles and file pickers for `MTP_FILE` (`.hgn` or `mtp-*.gguf`; off = use the main model's built-in draft head) and `VISION_FILE` (`.hgn` or `mmproj-*.gguf`). For text-only serving, clear the vision tower path. When a vision tower is loaded, the engine reads and validates the 3-channel RGB normalization constants from `clip.vision.image_mean` / `clip.vision.image_std` in GGUF `mmproj` files (falling back by model dimension for `.hgn` vision sidecars: `0.5/0.5` for Qwen4-35B-A3B `out_dim=2048`, and ImageNet constants for Qwen3.8-Flash-Next `out_dim=2560`), reports them via `I META` (`vision_mean` / `vision_std`) so the API applies them consistently across all vision endpoints, and exposes the active values under `vision` in `/health`.

### Using GGUF Weights

The engine reads `qwen4exp.*` GGUF metadata to detect model dimensions automatically, supporting both Qwen3.8-Flash-Next (`d=2560`, 48 layers, 512 experts / top-10) and Qwen4-35B-A3B (`d=2048`, 40 layers, 256 experts / top-8, including merged tensor layouts, built-in `BF16`/`Q8_0`/`Q5_0`/`IQ4_NL` PLE tables, embedded or external matching MTP heads, and `mmproj` vision towers), across full-precision BF16 and common Q4/Q8-quantized GGUF weights such as Unsloth releases. BF16 dense layers in GGUF weights preserve their native format by default to avoid requantization loss; automatic format conversion and the memory/bandwidth trade-offs are described under **GGUF dense format** below. Some less common quantization formats may not run; this is expected within the current support scope.

Before choosing GGUF, note the following:

- `UD-Q4_K_XL` has high VRAM requirements. Available VRAM on Windows may be insufficient for a 256K context, so this quantization is not recommended there.
- The standard GGUF path cannot use the engine's 4-bit WMMA acceleration and has a lower performance ceiling than HGN. A Qwenox-specific GGUF with embedded i4r experts can use this path; see [GGUF → i4r Expert Patch](GGUF-I4R-PATCH_EN.md) for conversion and compatibility limits.

The GGUF main model embeds the tokenizer (`qwenox-api`, the startup scripts, and built-in `--bench` all load `tokenizer.ggml.*` directly from `GGUF_FILE` first, falling back to `TOKENIZER_DIR` and bundled `data/tokenizer` only if embedded metadata is unavailable), so `models/tokenizer/` is not needed. All shards of the main model must be in the same directory. In the web launcher, change the weight type to GGUF (automatically locked when Qwen4-35B-A3B is selected) and set the path to the first shard. Prepare the MTP sidecar and vision tower `mmproj` only if needed; otherwise, clear their paths.

Chat, Responses, and Messages endpoints execute the GGUF's embedded `tokenizer.chat_template` directly, including its system, thinking, and tool-message formats. This field must be present and non-empty. If it is missing, the engine and API logs report that the weight may be abnormal and these endpoints return 503; raw `/v1/completions` remains available. Unless overridden via `--model`, `/v1/models` and response `model` fields automatically use the GGUF `general.name` metadata with spaces normalized to hyphens (for example `Qwen4 35B A3B` in the GGUF is shown as `Qwen4-35B-A3B`). `/v1/models` additionally lists one model id per sampling preset (the named override tables maintained on the console's Sampling page) in the form `<model>-<preset>`, e.g. `Qwen4-35B-A3B-A`. A request using such an id applies that preset's override table to that request only, leaving the server's live override table untouched, and the response `model` field echoes the id back — switching models in the client switches the whole sampling setup. Requests using the bare model id follow the server's live override table; a suffix naming no preset is not an error and follows the live table as well. When HGN weights borrow their PLE table from a `.gguf` file that embeds a non-empty `tokenizer.chat_template`, `start_hgn.sh`, `qwenox-api`, and `--bench` likewise adopt that GGUF's embedded tokenizer, chat template, and `general.name`; pure `.hgn` launches use the API's internal template and the default model name `qwen3.8-flash-next`.

For a Qwenox-specific GGUF with embedded i4r, select it directly as `GGUF_FILE`
and keep `GGUF_I4R_PATCH=""`; point `GGUF_MTP_FILE` to a standalone external MTP sidecar
(such as `mtp-*.gguf`, which overrides any embedded MTP head) if desired, or leave it empty to use an embedded MTP head when `MTP=1` (set `MTP=0` to disable MTP completely).
It requires Qwenox's extended loader and is not a general-purpose GGUF
distribution format.

In GGUF mode, the web launcher exposes **GGUF dense format** under **Inference → Inference options** (`GGUF_NATIVE` in `service.conf`): `bf16` (default) preserves BF16 dense layers, avoiding requantization at the cost of weight-read bandwidth and memory; `1` preserves native K/IQ4 and full-BF16 models automatically while converting mixed-model BF16 dense layers to `q8g32`; `0` converts every non-`Q8_0` dense layer to `q8g32`. Script launches use `QWENOX_GGUF_NATIVE`; changes apply after restarting.

For Agent-Venus-125BA6B-Q4_K_M keep all four shards together. Set `GGUF_FILE` to the first shard, `MTP=1`, `GGUF_MTP_FILE=""`, `GGUF_PLE_FILE=""` and `QSA_INDEXER_BUDGET=0` to use the embedded MTP, Q5_0 PLE and a 2048-token index budget. Remove external expert patches and keep unrelated MTP sidecars outside the shard directory. The loader widens Q4_0 expert codes to Q8_0 and the Q4_K half of mixed Q4_K/Q5_K gate/up pairs to Q5_K. Dense Q4_0 uses the original block scales in the default q8g32 mapping. These transformations preserve integer codes and scales without rewriting the GGUF. Allow additional RAM at load time for expanded expert buffers. Linux keeps them registered for inference. Windows copies them to the device arena and releases the staging buffers.

**Router Q8 quantization** is a separate inference option for HGN and GGUF weights with BF16 routers. It is off by default (`ROUTER_Q8=0`), preserving the original BF16 router weights. Set it to `1` for per-row INT8 quantization, which reduces weight reads at the cost of quantization error. Script launches use `QWENOX_ROUTER_Q8`; changes apply after restarting.

GGUF weights support optional load-time dense requantization to reduce decode bandwidth (keeping token embeddings and the MTP draft head untouched). The web launcher exposes a **Dense Q6 requant** toggle in GGUF mode (`GGUF_DENSE_Q6`; equivalent to env `QWENOX_GGUF_DENSE_Q6=1` for script launches): dense layers become `q6g64` (~0.76x bytes) at the cost of a one-time ~10 s conversion per start; measured on gfx1151 with the UD-IQ4_XS-i4r GGUF (32x512 KLD protocol): Mean KLD 0.036, +1.2% PPL, ~+7% decode. Two further env-only options exist: `QWENOX_GGUF_DENSE_Q4=1` converts dense layers and `lm_head` to `IQ4_NL` (~0.53x bytes), `QWENOX_GGUF_DENSE_Q4=2` keeps `lm_head` at `q8g32`; Q4 carries a much larger quality cost (+19% PPL, same protocol) and has no launcher toggle. For 4-branch HC models (`d=2560`), 2-launch verify HC fusion is enabled by default for both `q6g64` and native GGUF `q8g32` (`Q8_0`) HC weights without extra environment variables; single-slot small-batch verify defaults to low-overhead multi-row GEMV for `q8g32` (`P <= 8`) and `Q6_K` (`P <= 5`).

If your filenames or directories differ from the defaults, change them in the web launcher or edit `service.conf`.

### Optional dense weight cache

For frequent short prefill increments on systems with spare memory, set `QWENOX_DENSE_SHADOW=device` before launching the engine. Run `QWENOX_DENSE_SHADOW=device bash start_hgn.sh` or `QWENOX_DENSE_SHADOW=device bash start_gguf.sh`. The engine keeps BF16 copies of quantized attention and shared expert projections, which can require several extra GiB. Check the `dense shadow:` startup line for the size. The cache defaults to off. To disable it, unset the variable or set it to `0` and restart. See the [benchmark comparison](BENCHMARK_EN.md#bf16-cache-for-dense-weights).

### Single-sequence 128K prefill

On Linux `gfx1151`, try `PREFILL_CHUNK=32768` for Qwen3.8 Flash Next HT43 or `PREFILL_CHUNK=24576` for UD-Q4_K_XL. Larger chunks require a larger prefill workspace. Reduce the chunk size to leave room for vision or concurrent requests. These settings target single-sequence performance. The launcher defaults and concurrent chunk cap follow the deployment configuration.

Set `QSA_INDEXER_BUDGET=0` (2048 tokens) or `4096` in `service.conf` and restart the engine. Each selected block covers four tokens. The larger budget retains more context and costs more prefill time. Linux launch scripts and the built-in benchmark give an explicit `QWENOX_INDEXER_BUDGET=2048` or `4096` precedence over the service setting. Direct engine runs use that environment variable. Check the `qsa: indexer budget` line in the engine log. SSD snapshots without a budget tag require a fresh prefill. On Linux, `bash start_hgn.sh --check` and `bash start_gguf.sh --check` print the effective environment without starting the service.

At 4096 the default uses per-query attention and FP32 index scores. Set `QWENOX_QSA_UNION=1` before launch to opt into grouped and zoned prefill. This changes reduction order and may change predictions. At 2048, grouped prefill is on by default. See [benchmark results](BENCHMARK_EN.md#128k-full-prefill).

Large GDN, QSA and HC projections automatically use padded BF16 rows when eligible. To disable row padding alone, set `QWENOX_OPROJ_PAD=0` before starting the engine. No model file changes are required. See [128K full prefill](BENCHMARK_EN.md#128k-full-prefill) for the test conditions and reproduction steps.

## 3. Start the Web Launcher

### Windows

Double-click `start_win.exe` in the package root.

The engine exits by default after 120 seconds without progress while waiting for
submitted prefill work. The Windows API retries its own ready engine once. In-flight
requests are interrupted. Keep the failed engine's `logs/engine-api-*.log` and look for
`[prefill-watch]`. See [prefill stalls](CRASHDIAG_EN.md#prefill-stalls) for scope and settings.

### Linux

Run the following command in the package root:

```bash
./launcher_settings
```

Starting the service on Linux requires a systemd user session for a regular user. The default configuration requires at least **110 GiB of available memory** before startup. Adjust `MIN_AVAILABLE_GB` and `MEMORY_CAP_GB` in the web launcher to match your deployment.

With a graphical environment, the launcher attempts to open a browser automatically. Without one, manually open the address shown in the terminal. On both systems, the web launcher is available at:

```text
http://127.0.0.1:8729
```

Select the model (**Qwen3.8-Flash-Next** or **Qwen4-35B-A3B**), check the weight type, model paths, and deployment settings, then click **Save & start** and wait until the page reports that the service is ready. The web launcher hides inapplicable options and adjusts validation for the selected model:

- **Qwen3.8-Flash-Next**: supports V1 / V2 / GGUF, 256K native context (YaRN turns on automatically above 256K), `MOE_A4` shown for V2 and GGUF (applies to hgn v2 and i4r-converted GGUF), supports control vectors (`CVEC*`).
- **Qwen4-35B-A3B**: locks weight format to GGUF (hides V1 / V2, tokenizer directory, control vectors, and `MOE_A4`), 1M native context (saves `ROPE_FACTOR=1` and `ROPE_ORIGINAL_CTX=1048576` without YaRN).

When a GGUF main model file is selected, the launcher inspects its GGUF header metadata and shows a one-click switch warning if the file does not match the selected model. The model choice is stored via `# start_win: model=` in `service.conf` and saved with each launcher profile.

The launcher includes a built-in **GPU memory pre-flight estimator** (`GET /api/config` and `POST /api/mem_estimate`): it reads weight file headers only (without loading weights) to estimate GPU memory for weights (excluding host-resident PLE tables), KV cache, prefill workspace, vision tower, and state/runtime overhead, displaying a live breakdown bar and headroom in both the save bar and the Run tab pre-flight card. When headroom is too tight (especially with vision enabled), it flags a red warning with concrete GiB savings for `KV_POOL_TOKENS`, `PREFILL_CHUNK`, and `KV_TYPE`, and prompts for confirmation before starting. The GPU total is measured per platform: on Linux it reads `/sys/class/drm/card*/device/mem_info_gtt_total` (the GTT pool); on Windows it dynamically loads `build\amdhip64_7.dll` and queries HIP (falling back to a conservative physical-RAM estimate when unavailable), clamped to the devarena single-allocation limit (95 GiB by default, overridable via `ARENA_CAP_GB`).

On Windows, allocate **96 GiB of VRAM** to the GPU in the BIOS. If the default KV pool is too large, reduce `KV_POOL_TOKENS` in the launcher.

#### Fallback for Linux Without a Graphical Environment

If accessing the web launcher through a browser is inconvenient, use the TUI configuration tool included in the package:

```bash
./qwenox-settings
```

The TUI only edits, checks, and saves `service.conf`; it does not start the service. After saving and exiting, check and start the service with the launch script:

```bash
bash start_hgn.sh --check
bash start_hgn.sh
```

For GGUF weights, replace `start_hgn.sh` with `start_gguf.sh` in both commands.

## 4. Verify and Stop

Service addresses:

- OpenAI-compatible API: `http://127.0.0.1:8731/v1`
- Web console: `http://127.0.0.1:8731/` (includes Overview, Weights, Usage, Requests, Logs, and Sampling pages; the Overview page includes a live performance card fed by `/perf/stream` showing single-stream and concurrent aggregated decode throughput, draft acceptance, and effective prefill rate/progress, plus a KV pool card fed by `/kv` showing segmented shared page-pool occupancy and per-slot live context usage, and an alert banner when server-side event errors such as chat-template failures are recorded; the Weights page shows resident weight size, active read per token, per-module/expert precision breakdown, and runtime acceleration switches such as Dense Q6, i4r, W4A4, and MTP; the Logs page displays structured events persisted in `logs/api-events.jsonl` with category/level filtering and clear support, distinguishing model chat-template errors from inference engine failures; the Sampling page adapts its thinking-effort selector and notes to the active model chat template—`low` / `medium` / `xhigh` for Flash-Next internal HGN vs `off` / `low` / `high` (default) / `xhigh` for Qwen4-35B-A3B—and validates/reconciles thinking toggle vs effort conflicts under the 35B template)
- Health check: `http://127.0.0.1:8731/health` (includes the current in-memory live inference snapshot `perf`, active `chat_template` source, and `events` summary)
- Event logs: `http://127.0.0.1:8731/logs` (reads `logs/api-events.jsonl`, overridable via `--event-log` or `QWENOX_EVENTLOG_PATH`; clear via `POST /admin/logs/clear`)
- Live inference performance: `http://127.0.0.1:8731/perf` (in-memory snapshot) and `http://127.0.0.1:8731/perf/stream` (SSE real-time stream fed by the engine's `SUB PERF` push connection; aggregates active decode throughput, effective prefill rate, and active slot counts `prefill_slots`/`decode_slots` across concurrent slots, resetting to idle when no request is active)
- Weights & accelerations status: `http://127.0.0.1:8731/weights`
- Live KV page-pool & slot usage: `http://127.0.0.1:8731/kv` (active sessions, idle warm slots, RAM-checkpoint pinned pages, and per-slot live context length)

Connect an OpenAI-compatible client to the API above and send a chat request to confirm that the service can generate a response. The health check confirms that the API is online, but it does not replace an actual inference test. When connecting from another machine, replace `127.0.0.1` with the server IP.

By default, `API_HOST="0.0.0.0"` listens on all network interfaces. To allow local access only, change it to `API_HOST="127.0.0.1"` in `service.conf`.

For a service started through the web launcher, click **Stop** on the page at port 8729. For a service started through a script, press **Ctrl+C** in its terminal to stop both the API and the engine started by that script. If startup fails, follow the page or terminal instructions to check missing files and settings, then inspect the logs in the package's `logs/` directory.

## 5. Sampling Parameters and `llama.cpp` Semantics

The engine uses a fixed sampling chain matching `llama.cpp`'s default order: `logit_bias → penalties → top_k → top_p → min_p → temperature → dist`. Both `top_p` and `min_p` operate on unscaled (`T=1.0`) logits before `temperature` scaling.

| Parameter | Engine Default | `llama.cpp` Default | Disabled Value / Semantics |
|---|---:|---:|---|
| `temperature` | `1.0` | `0.8` | Range `0..2`; `0` = greedy (`logprobs` is not supported in greedy mode) |
| `top_k` | `20` | `40` | Range `0..INT_MAX`; `0` or `>= vocab` = unlimited (full vocabulary) |
| `top_p` | `0.95` | `0.95` | Range `0..1`; `1.0` = disabled, `0.0` = keep top-1 candidate only |
| `min_p` | `0.0` | `0.05` | Range `0..1`; `0.0` = disabled, `1.0` = keep max-logit candidate(s) only |
| `repeat_last_n` | `64` | `64` | Range `-1..INT_MAX`; `0` = disables all penalties, `-1` = full request history (shared prompt + accepted-token window) |
| `repeat_penalty` | `1.0` | `1.0` | Must be `> 0` (also accepts `repetition_penalty` alias); `1.0` = disabled |
| `presence_penalty` | `0.0` | `0.0` | Range `-2..2`; `0.0` = disabled, shares the `repeat_last_n` window with `repeat_penalty` |
| `frequency_penalty` | `0.0` | `0.0` | Range `-2..2`; `0.0` = disabled, shares the `repeat_last_n` window with `repeat_penalty` |
| `logit_bias` | empty | empty | `{token_id: bias}` (`-100..100`); active in both greedy and sampled modes |
| `seed` | random | random | Seeds the engine's `splitmix64` RNG (cross-engine token-by-token identity is not guaranteed) |

The effective sampling parameters of every generation request — after defaults and server-side overrides are applied, i.e. the values sent to the engine — are logged on the API's stderr in the `REQ <id> start ...` line:

    REQ 42 start chatcmpl-abc prompt=128 max=1024 sampled temp=1 top_k=20 top_p=0.95 min_p=0 seed=18273645(random)

`(pinned)` after `seed` means the request pinned a seed explicitly (reproducible); `(random)` means the API drew one. `penalty=`, `repeat=`, `bias=` and `logprobs` appear only when the corresponding feature is active. Greedy requests (`temperature: 0`) show `greedy` plus any still-active `repeat=` / `bias=`.

Unsupported `llama.cpp` sampling fields (`typical_p`/`typ_p`, `mirostat`, `dry_multiplier`, `dynatemp_range`, `xtc_probability`, `top_n_sigma`, `adaptive_target`, `min_keep`, and custom-ordered `samplers`) return HTTP `400` when given an active value, while disabled default values are accepted.
