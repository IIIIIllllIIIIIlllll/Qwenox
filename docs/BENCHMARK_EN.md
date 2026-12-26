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
| `QSA_INDEXER_BUDGET` | 0 | 0 selects 2048 tokens and 4096 selects 4096 tokens. An explicit `QWENOX_INDEXER_BUDGET` (2048 or 4096) takes precedence. Check the `qsa: indexer budget` log before comparing runs. |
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

### MTP decode

Set the model and draft files in `service.conf`. Run from the Linux repository root on gfx1151, one process at a time. Keep the tokenizer, PLE, KV type and model files fixed within each format. This compares the [draft tables](MTP_EN.md#draft-head-shortlist-vocabulary-qdv1) on the same binary. For a full-engine comparison, also run the same command with the reference binary and its default draft table.

```bash
for fmt in hgn gguf; do
  (
    unset QWENOX_SPEC_COST_T
    if [[ "$fmt" == hgn ]]; then
      export QWENOX_SPEC_COST_T=16,13.36
    fi
    for q2 in 0 1; do
      QWENOX_BENCH_FORMAT="$fmt" QWENOX_DRAFT_Q2="$q2" MTP_GAMMA=7 \
      MAX_CONTEXT=16384 PREFILL_CHUNK=4096 BENCH_PREFILL=0 BENCH_SERIAL=1 \
      BENCH_DECODE_REPEATS=3 BENCH_DECODE_TOKENS=128 \
        python3 tools/power/power_guard.py --track-child --interval 0.25 \
        --abort-on-violation -- build/qwenox-engine --bench || exit 1
    done
  ) || exit 1
done
```

Check for `q2+top16-rescore` in the enabled run. Report all three scenarios, weighted TG, acceptance and serial speed. Timing excludes model loading, warmup and prompt prefill. Use `--spec-gen 256 --gamma 0` with a fixed prompt for automatic planning. For greedy timing at fixed output, set `QWENOX_SPEC_FORCE` to a file of reference token IDs after the first prefill prediction. This replaces verification decisions and cannot test natural output agreement. For sampling, compare several seeds using `QWENOX_SPEC_SAMPLE=1,20,0.95,42` with the last field varied. Compare total tokens divided by total time. Monitor the chip temperature for each run and stop above 100 °C. No model files are generated.

To isolate verification cost, alternate the two binaries in A/B/B/A order with identical reference tokens and `--spec-gen 256 --gamma 0`. Compare `verify` in the `spec time` lines and check that the number of rounds and the acceptance by depth match. For a separate diagnostic run, set `QWENOX_KPROF=1 QWENOX_KPROF_V=1`. Match `base` and `P` before comparing timings. The GDN projection times are part of `gdn`. For GGUF with parallel shared experts, `moe:shared` can include routed expert execution. Profiling changes graph execution and its timings should be kept separate from TG results.

Single-sequence reference in tok/s for `QWENOX_DRAFT_Q2=1`, thinking enabled and the settings above. Linux 6.18.20, TheRock 10.1.0, Ryzen AI MAX+ 395 / Radeon 8060S (gfx1151), paged BF16 KV, PLE enabled and `ROUTER_Q8=0`. HGN uses Qwen3.8 Flash Next HT43 and the r2 HT4 draft head. GGUF uses Dongfangshuo Qwen3.8 Flash Next UD-Q4_K_XL, Q4_K_M MTP, external BF16 PLE and `GGUF_NATIVE=bf16`. The models have different chat templates and prompt lengths. Compare results within each format.

To isolate the batch plan, keep the binary and Q2 setting fixed. Test ceilings of four and seven, leaving `QWENOX_SPEC_COST_T` unset for both runs. Then test the HGN override separately. A ceiling of seven allows the target to verify up to eight rows including the current token. The draft head may stop earlier. A lower acceptance ratio can coincide with more committed tokens per verification. Check `commit/round` and throughput together. The benchmark uses a fixed ceiling of four when `MTP_GAMMA=0`.

| Format | Python | Creative writing | Common sense | Weighted TG | Acceptance | Serial |
|---|---:|---:|---:|---:|---:|---:|
| HGN | 79.6 | 68.2 | 71.3 | 72.7 | 73.1% | 40.5 |
| GGUF | 49.9 | 37.4 | 60.8 | 47.5 | 68.1% | 28.0 |

#### Low-acceptance prompts

Use a fixed prompt, e.g. `data/qsa-oracle/2048.tokens`, with the matching model and tokenizer. Compare `QWENOX_SPEC_GREEDY_FLOOR=0` and `0.30` on single-slot greedy runs. Compare generated IDs separately from forced timing. A shorter verify batch may change the greedy trajectory. Report the number of verification rounds, `commit/round`, rollbacks and total throughput. A discarded proposal does not count towards the acceptance denominator.

For sampling, leave the floor off. Run the same prompt with `QWENOX_DRAFT_Q2=1`, `--spec-gen 160 --gamma 7` and `QWENOX_SPEC_SAMPLE=1,20,0.95,42,1.0,0.2`. Repeat with seeds 43 and 44. The last two fields set presence and frequency penalties. Use a separate control with both penalties zero. Compare binaries within the same penalty settings. Modifying the draft distribution can change individual seeded outputs. The [graph tests](MTP_EN.md#decode-kernel-and-model-checks) check the correction math against a CPU reference.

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
  QWENOX_INDEXER_BUDGET=2048 MAX_CONTEXT=131072 PREFILL_CHUNK=32768 QWENOX_DENSE_SHADOW=device \
  QWENOX_BENCH_FORMAT=hgn BENCH_PREFILL_REPEATS=1 BENCH_INCREMENT=0 \
  BENCH_DECODE_REPEATS=1 BENCH_DECODE_TOKENS=32 MTP_GAMMA=4 \
  python3 "$root/tools/power/power_guard.py" --track-child --abort-on-violation \
    -- "$root/build/qwenox-engine" --bench
)
```

Use identical model, chunk size, cache, KV settings and input for both builds. Report all samples and divide total tokens by combined time for the weighted rate. A configuration meets the target if three consecutive `131072_*` runs each exceed 2000 tok/s. Use the same `--tokens-file` with `--ppl` to compare per-position losses and `--show --gen 32` to check generation after a long input.

For a 4096-token budget change only `QWENOX_INDEXER_BUDGET` to `4096`. Compare prefill at fixed input and chunk size. The 4096 default uses per-query attention. To check the optional grouped path, compare per-position losses with `QWENOX_QSA_UNION=0` and `1`. Grouping changes floating-point reduction order and can change generated IDs. The throughput target above applies to the default 2048-token budget.

#### Single-sequence 128K results (tok/s)

Linux 6.18.20, Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`), TheRock 10.1.0. The model, MTP and PLE files match the increment benchmark above. Settings are paged BF16 KV, `PLE_URING=1`, `ROUTER_Q8=0`, `GGUF_NATIVE=bf16` and `GGUF_DENSE_Q6=0`. Timing excludes loading and warmup. The table uses a 2048-token QSA budget with three consecutive runs per process.

| Model | PREFILL_CHUNK | QWENOX_DENSE_SHADOW | Run 1 | Run 2 | Run 3 | Weighted average |
|---|---:|---|---:|---:|---:|---:|
| HGN HT43 | 32768 | 0 | 2025.4 | 2029.4 | 2028.1 | 2027.6 |
| HGN HT43 | 32768 | device | 2037.1 | 2036.2 | 2035.5 | 2036.3 |
| GGUF UD-Q4_K_XL | 24576 | 0 | 2025.7 | 2061.5 | 2033.0 | 2040.0 |
| GGUF UD-Q4_K_XL | 16384 | 0 | 1990.7 | 2010.8 | 2009.3 | 2003.5 |

One GGUF run with 16K chunks fell below target. GPU GTT samples were about 33.9 GiB for 24K chunks and 26.7 GiB for 16K chunks. GTT excludes some host-mapped weights and cannot measure total system memory requirements. These rates apply only to the single-sequence settings above.

Use the same platform, weights and KV settings with `QWENOX_INDEXER_BUDGET=4096` and `QWENOX_DENSE_SHADOW=0`. For the default per-query path, create two links and run once. For the optional grouped path, set `QWENOX_QSA_UNION=1`, keep a single link and run twice in separate processes. The table covers single-sequence prefill only.

| Model | PREFILL_CHUNK | QWENOX_QSA_UNION | Run 1 | Run 2 | Weighted average (tok/s) |
|---|---:|---|---:|---:|---:|
| HGN HT43 | 32768 | unset | 1672.9 | 1672.5 | 1672.7 |
| GGUF UD-Q4_K_XL | 24576 | unset | 1643.7 | 1663.3 | 1653.4 |
| HGN HT43 | 32768 | 1 | 1816.7 | 1820.9 | 1818.8 |
| GGUF UD-Q4_K_XL | 24576 | 1 | 1835.1 | 1869.4 | 1852.1 |

HGN HT43 with 32768-token chunks, `QWENOX_QSA_UNION=1 QWENOX_QSA_ZONE=2` and two links in one process measures 1844.6 and 1846.5 tok/s (weighted 1845.5). This forces eligible batches into zones even within the first 32K tokens. The default mode is preferable when preserving the per-query result matters.

For a numerical diagnostic, use the same weights, paged BF16 KV and `QWENOX_INDEXER_BUDGET=4096` with `QWENOX_PREFILL_CHUNK=8192` and `--tokens-file data/qsa-oracle/8192.tokens --maxctx 8256 --ppl`. With per-query and grouped attention respectively, HGN PPL is 26.1389 and 27.2256, GGUF PPL is 7.2556 and 7.2541. The 8191 scored positions serve as a numerical regression check. This input does not measure general model quality.

For HGN use `data/qsa-oracle/65536.tokens`, `--maxctx 65600` and `QWENOX_PREFILL_CHUNK=32768` for 65535 scored positions. At 4096 the per-query PPL is 62.9445. With `QWENOX_QSA_UNION=1` and `QWENOX_QSA_ZONE=0/1/2` (union only, automatic switch, forced zones) it is 68.3335, 76.7060 and 60.1133 respectively. Forced zones give 24.0292 on the 8K input. Both automatic and forced zones can produce different greedy IDs. Use per-query attention when reproducing the reference output.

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
