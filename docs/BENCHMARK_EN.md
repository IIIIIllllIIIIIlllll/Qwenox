# Performance Benchmark

The engine has a built-in benchmark mode: `qwenox-engine --bench`. Model and
tokenizer paths are read from `service.conf` in the project root, the same
configuration used by normal runs.

## Build

```bash
# Linux
bash build.sh

# Windows (in Git Bash, or double-click build_win.bat)
bash build_win.sh
```

Build artifacts (default names; if you customize the output name with
`bash build.sh engine <name>` or `QWENOX_ENGINE_OUT=...`, substitute the
actual path):

- Linux: `build/qwenox-engine`
- Windows: `build/qwenox-engine-win.exe`

## Run

```bash
# Linux
build/qwenox-engine --bench

# Windows
build/qwenox-engine-win.exe --bench
```

The `run` keyword is optional: `--bench`, `--bench run`, and `--bench --run`
are equivalent. Benchmark status, error, and summary output is in English;
the engine prints its own diagnostic lines during initialization.

## What it measures

The stages run in the following order. A failure in model loading or prefill
aborts the run; the decode stage is skipped when its prerequisites are not
met:

1. **Model loading** — loads the HGN or GGUF configuration selected in
   `service.conf`, including overlays and MTP weights. Any failure — missing
   model file, mapping, HIP initialization, arena, graph, or memory
   allocation — aborts the benchmark. A missing HGN overlay only prints a
   warning and is skipped (v2 weights need no overlay); when MTP is not
   configured, the decode stage is skipped.
2. **Prefill** — after a non-timed engine warm-up, benchmarks every
   `data/qsa-oracle/*.tokens` file (state is reset before each sample) and
   reports one row per prompt plus a weighted average over all prompts.
3. **Increment prefill (KV continuation)** — establishes a deep base context
   from the largest token file (32768 tokens by default, not timed), then
   times chained incremental prefill calls (101/301/501/1001/2501 tokens by
   default) so the depth grows like an agent-style conversation. Disable with
   `BENCH_INCREMENT=0`.
4. **TG / MTP decode** — in GGUF mode, loads the tokenizer embedded in the
   selected GGUF file (`tokenizer.ggml.*`) first, falling back to
   `TOKENIZER_DIR` and then the bundled `data/tokenizer` if needed; in HGN
   mode, loads `TOKENIZER_DIR` (directory or `.gguf` file) and falls back to
   `data/tokenizer` if unavailable. Prompt rendering matches the API server:
   GGUF mode executes the embedded `tokenizer.chat_template`, HGN mode uses the
   built-in HGN chat template, and both encode with `LiteralRange` control-token
   isolation. Runs three fixed English workloads: Python code generation,
   creative writing, and common-sense question answering. Decoding is greedy MTP
   with gamma from `MTP_GAMMA` (clamped to 1–8). Each row reports decode
   tokens/second and the MTP draft acceptance rate. If no usable MTP weights are
   loaded, the tokenizer fails to load, or a GGUF file lacks an embedded
   `tokenizer.chat_template`, this stage is skipped and the benchmark exits with
   code 1.

## Optional environment overrides

These variables only adjust benchmark behavior; model file selection is
always governed by `service.conf`:

| Variable | Default | Meaning |
| --- | ---: | --- |
| `QWENOX_BENCH_FORMAT` | auto | Force `hgn` or `gguf` (can also be set as `BENCH_FORMAT` in `service.conf`; the environment variable wins; when unset, follows the launcher's `# start_win: weights=` marker in `service.conf` before falling back to `MODEL_FILE` / `GGUF_FILE` existence) |
| `BENCH_PREFILL` | `1` | Run the prefill and increment stages (`0` skips both) |
| `BENCH_PREFILL_REPEATS` | `2` | Samples per prefill prompt |
| `BENCH_INCREMENT` | `1` | Run the increment prefill stage (`0` disables) |
| `BENCH_INCREMENT_REPEATS` | `2` | Ladder repetitions in the increment stage |
| `BENCH_INCREMENT_BASE` | `32768` | Base context depth for the increment stage |
| `BENCH_INCREMENT_SIZES` | `101,301,501,1001,2501` | Comma-separated increment batch sizes |
| `BENCH_DECODE_REPEATS` | `2` | Samples per decode workload |
| `BENCH_DECODE_TOKENS` | `128` | Generated tokens per decode sample |
| `BENCH_THINKING` | `1` | Enable thinking in the decode prompt template (`1` uses the template default; `0` passes `enable_thinking=false` for direct non-thinking output) |
| `BENCH_CHAIN` | `0` | `1` uses the chained speculative decoding path (n-gram + MTP joint drafting), and adds an English "repeat-edit" case plus three Chinese workloads |
| `BENCH_SERIAL` | `0` | `1` appends a plain serial AR decode pass (no speculation); combine with `QWENOX_PERF=1` for per-stage timings |
| `MTP_GAMMA` | `4` | MTP speculation depth, clamped to 1–8 |
| `QWENOX_PURGE_STANDBY` | off | Windows only: purge the system standby page cache before each prefill sample to measure the true cold state; needs administrator privileges, warns and continues on failure |
| `PREFILL_CHUNK` | `0` | Prefill chunk size; `0` uses the platform default |

GGUF benchmarks also read `ROUTER_Q8`, `GGUF_NATIVE`, and `GGUF_DENSE_Q6` from `service.conf` and pass them to the engine. When comparing dense-weight formats, keep the model, KV type, context, concurrency, and other settings unchanged.

The benchmark locates the project root by searching upward from the current
directory and the executable for `service.conf`, so it can be launched from
the project root or from the `build` directory. Relative paths in
`service.conf` resolve against that root.

For example:

```bash
PREFILL_CHUNK=4096 build/qwenox-engine --bench
```
