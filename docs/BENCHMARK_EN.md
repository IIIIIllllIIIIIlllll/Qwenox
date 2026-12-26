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

### BF16 cache for dense weights

Set `QWENOX_DENSE_SHADOW=device` to dequantize quantized 2D linear attention, self-attention and shared expert projections in the main HGN or GGUF model into one HIP device allocation at load time. Prefill GEMMs read these BF16 copies directly. Merged gate/up and GDN a/b projections can reuse adjacent copies. Eligible matrices have at least two rows and take at most 64 MiB each after conversion. Native BF16 tensors, routed experts, HC, vocabulary and draft weights are excluded. Single-token decode keeps reading the original weights.

Unset the variable or set it to `0` to disable caching. Use `1` for the pinned host cache of HGN v2 HT/Q6 weights. Both modes need additional memory. Check the `dense shadow:` log line for the allocation size. If allocation fails, the engine logs the error and falls back to on-demand dequantization. Leave room for KV, vision and concurrent requests after allocation. Compare load time, short increment latency, long prompt throughput and peak memory.

Keep `service.conf`, token files and context settings identical. Compare rows at the same base depth and increment size. Replace `hgn` with `gguf` for GGUF runs.

```bash
for mode in 0 device; do
  QWENOX_DENSE_SHADOW="$mode" QWENOX_BENCH_FORMAT=hgn MTP_GAMMA=4 \
  BENCH_INCREMENT_BASE=2048 BENCH_INCREMENT_SIZES=64,128,256,512,1024,2048 \
  BENCH_INCREMENT_REPEATS=2 BENCH_SERIAL=1 \
  python3 tools/power/power_guard.py --abort-on-violation --proc-name qwenox-engine \
    -- build/qwenox-engine --bench || break
done
```

#### Increment throughput reference (tok/s)

Linux 6.18.20, Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`), TheRock 10.1.0, single sequence, paged BF16 KV, PLE enabled, `ROUTER_Q8=0`. HGN uses Qwen3.8 Flash Next HT43 with the r2 HT4 drafter. GGUF uses Dongfangshuo Qwen3.8 Flash Next UD-Q4_K_XL with Q4_K_M MTP, external BF16 PLE and `GGUF_NATIVE=bf16`. Device caches occupy 5.47 and 5.42 GiB respectively.

For reproduction, use an isolated test tree with only the repository's `2048.tokens` and `8192.tokens` in `data/qsa-oracle/`. The latter supplies the increment corpus. Add `MAX_CONTEXT=16384 PREFILL_CHUNK=16384 BENCH_PREFILL_REPEATS=1 BENCH_DECODE_REPEATS=1 BENCH_DECODE_TOKENS=32` to the command above. Both ladder passes share one growing context. The second starts at 6080 tokens. Each rate uses the total tokens at that size across both passes divided by their combined time in seconds.

| Format and cache | +64 | +128 | +256 | +512 | +1024 | +2048 |
|---|---:|---:|---:|---:|---:|---:|
| HGN off | 245.6 | 393.5 | 606.4 | 825.1 | 1270.9 | 1525.2 |
| HGN device | 287.9 | 438.3 | 606.2 | 910.2 | 1380.5 | 1600.1 |
| GGUF off | 223.1 | 355.0 | 531.1 | 801.7 | 1309.0 | 1563.0 |
| GGUF device | 256.4 | 393.5 | 559.9 | 877.5 | 1410.2 | 1633.0 |

### 128K full prefill

The following paths apply to 2560-wide models on `gfx1151`. Weight formats, KV precision and the selected block budget stay fixed.

- Fused GDN gated normalization and the BF16 gate of fully zoned sparse QSA can write to the idle QKV workspace. Each row contains 6144 live BF16 values with a stride of 6208. hipBLASLt still accumulates K=6144. This requires at least 8192 rows, direct BF16 output, fused HC injection and no Hessian collection. Mixed dense and sparse QSA batches use packed rows. Set `QWENOX_OPROJ_PAD=0` to disable padding.
- The HC down projection applies the 0.25 scale and SiLU in its epilogue, rounding FP32 to BF16 after activation. After fused injection saves the branch partials, vectorized normalization can reuse the FP32 workspace for 10240-wide BF16 residuals with a stride of 10304. Both projections use this layout. `QWENOX_OPROJ_PAD=0` also disables HC padding. BF16-only HC up projections can skip tail checks for full 128-row tiles.
- Trellis MoE uses a wave XOR shuffle to assemble up-projection weights. The 128-row buckets write complete intermediate tiles into LDS and store only live rows in global memory. For at least 8192 queries and 4096–32768 key blocks the Q8 indexer batches up to 1536 rows within a 24 MiB score budget, excluding group maxima.

The Linux command below links the same 131072-token input three times for separate measurements from an empty state. Set absolute paths for the weights, PLE, MTP and tokenizer in the root `service.conf`. The temporary directory contains links only and is removed on exit. For GGUF, change the format to `gguf` and use the chunk and cache settings in the table.

```bash
set -euo pipefail
root=$PWD
mkdir -p build/tmp
tmp=$(mktemp -d build/tmp/pp128.XXXXXXXX)
tmp=$root/$tmp
trap 'rm -f -- "$tmp"/data/qsa-oracle/131072_{1,2,3}.tokens "$tmp/service.conf"; rmdir "$tmp/data/qsa-oracle" "$tmp/data" "$tmp"' EXIT
mkdir -p "$tmp/data/qsa-oracle"
ln -s "$root/service.conf" "$tmp/service.conf"
for i in 1 2 3; do
  ln -s "$root/data/qsa-oracle/131072.tokens" "$tmp/data/qsa-oracle/131072_$i.tokens"
done
(
  cd "$tmp"
  MAX_CONTEXT=131072 PREFILL_CHUNK=32768 QWENOX_DENSE_SHADOW=device \
  QWENOX_BENCH_FORMAT=hgn BENCH_PREFILL_REPEATS=1 BENCH_INCREMENT=0 \
  BENCH_DECODE_REPEATS=1 BENCH_DECODE_TOKENS=32 MTP_GAMMA=4 \
  python3 "$root/tools/power/power_guard.py" --track-child --abort-on-violation \
    -- "$root/build/qwenox-engine" --bench
)
```

Use identical model, chunk size, cache, KV settings and input for both builds. Report all samples and divide total tokens by combined time for the weighted rate. A configuration meets the target if three consecutive `131072_*` runs each exceed 2000 tok/s. Use the same `--tokens-file` with `--ppl` to compare per-position losses and `--show --gen 32` to check generation after a long input.

#### Single-sequence 128K results (tok/s)

Linux 6.18.20, Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`), TheRock 10.1.0. The model, MTP and PLE files match the increment benchmark above. Settings are paged BF16 KV, `PLE_URING=1`, `ROUTER_Q8=0`, `GGUF_NATIVE=bf16` and `GGUF_DENSE_Q6=0`. Timing excludes loading and warmup. Each row uses a fresh process and three consecutive runs.

| Model | PREFILL_CHUNK | QWENOX_DENSE_SHADOW | Run 1 | Run 2 | Run 3 | Weighted average |
|---|---:|---|---:|---:|---:|---:|
| HGN HT43 | 32768 | 0 | 2025.4 | 2029.4 | 2028.1 | 2027.6 |
| HGN HT43 | 32768 | device | 2037.1 | 2036.2 | 2035.5 | 2036.3 |
| GGUF UD-Q4_K_XL | 24576 | 0 | 2025.7 | 2061.5 | 2033.0 | 2040.0 |
| GGUF UD-Q4_K_XL | 16384 | 0 | 1990.7 | 2010.8 | 2009.3 | 2003.5 |

One GGUF run with 16K chunks fell below target. GPU GTT samples were about 33.9 GiB for 24K chunks and 26.7 GiB for 16K chunks. GTT excludes some host-mapped weights and cannot measure total system memory requirements. These rates apply only to the single-sequence settings above.

### Other settings

GGUF benchmarks also read `ROUTER_Q8`, `GGUF_NATIVE`, and `GGUF_DENSE_Q6` from `service.conf` and pass them to the engine. When comparing dense-weight formats, keep the model, KV type, context, concurrency, and other settings unchanged.

The benchmark locates the project root by searching upward from the current
directory and the executable for `service.conf`, so it can be launched from
the project root or from the `build` directory. Relative paths in
`service.conf` resolve against that root.

For example:

```bash
PREFILL_CHUNK=4096 build/qwenox-engine --bench
```
