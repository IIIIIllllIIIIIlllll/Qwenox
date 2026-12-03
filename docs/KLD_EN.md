# KLD Test (Same Methodology as unsloth / llama.cpp)

Goal: quantify the deviation of the engine's ~4.5-bit weights (base.hgn +
overlay) from the BF16 original model, using the same KLD statistics that
unsloth used in its Qwen3.8-Flash-Next quantization table. The columns in
the unsloth table (Same top p, Mean KLD, 99.9% KLD) are exactly the
statistics printed by `llama-perplexity --kl-divergence`.

## How it works

1. The base model (BF16 GGUF) runs
   `llama-perplexity --kl-divergence-base ref.kld` and writes the base file:
   a header, all token ids, and the uint16-quantized log-softmax over the
   second half of each chunk's positions (range [max-16, max]; about 126 MB
   per chunk at n_ctx=512).
2. The candidate model reads this file and is fed the **same tokens** (they
   are stored in the file, so tokenizer differences do not affect the
   result). It computes KL(P_base‖Q), top-1 agreement, Δp, etc. per
   position, then aggregates.
3. Every chunk starts from an empty state. Only positions n_ctx/2 … n_ctx-2
   are counted (255 per chunk), so every scored token has at least 256
   tokens of context. This GGUF has add_bos=false; tokens are fed as-is.

The engine's `--kld-base` is a line-by-line port of llama.cpp's
`tools/perplexity/perplexity.cpp` (src/engine/parts/48_kld.inc), so the
engine's numbers are directly comparable with llama.cpp's numbers for each
quantization. `--kld-save` writes the engine's own logits in the same
format, which llama.cpp can also read.

```
qwenox BASE OVL --kld-base REF.kld [--kld-chunks N] [--kld-save OUT.kld]
qwenox BASE OVL --tokens-file IDS --kld-save OUT.kld [--kld-ctx 512] [--kld-chunks N]
```

## Scripts

| Script | Purpose |
|---|---|
| `tools/kld/kld_verify.sh` | One-command self-check, no BF16 needed: uses llama Q4_K_XL as a temporary base and checks bidirectional file compatibility, PPL methodology agreement, and engine determinism. Last line: `KLD VERIFY: PASS/FAIL` |
| `tools/kld/kld_llama.sh base\|cmp` | llama.cpp side: `base` writes the base file, `cmp` compares a candidate GGUF against it |
| `tools/kld/kld_engine.sh REF` | engine side, using the production env from `start_hgn.sh --check` (same as pp_prod.sh; `LAUNCHER=start_gguf.sh` to test GGUF) |
| `tools/kld/kld_bench.sh REF` | formal comparison: engine + UD-Q4_K_XL + UD-IQ1_S, prints a comparison table with the values unsloth published |
| `tools/kld/kld_table.py` | parses any of the above logs into a table |

## Formal procedure (requires BF16)

```bash
# 0) Self-check first (~4 minutes)
bash tools/kld/kld_verify.sh
# 1) Download the unsloth BF16 GGUF (~355 GB, put it under ~/App/llama.cpp/models/, not in the engine's models/)
# 2) BF16 writes the base file: it doesn't fit in memory, so run on CPU + mmap streaming weights from SSD; raise batch so each pass covers multiple chunks
LLAMA_ARGS="-ngl 0 -nkvo -fa on --threads 16 --load-mode mmap --no-host --no-repack --no-op-offload" \
  BATCH=8192 CHUNKS=64 \
  bash tools/kld/kld_llama.sh base ~/Models/BF16/Qwen3.8-Flash-Next-BF16/Qwen3.8-Flash-Next-BF16-00001-of-00008.gguf \
  data/kld/bf16_c512.kld bf16_base
# 3) Compare (if build/qwenox-engine predates the KLD code, point BIN= at a newer binary)
BIN=build/qwenox.conc bash tools/kld/kld_bench.sh data/kld/bf16_c512.kld
```

- Every one of these llama arguments is required: load-mode defaults to
  auto, which on ROCm falls back to allocating the whole 354 GB as pinned
  host memory (fails); op offload defaults to on, which requests a 482 GB
  compute buffer for weights temporarily moved to the GPU (fails).
- **With CTX > 2048, CPU runs must add `-nkvo`.** The local llama.cpp branch
  (`qwen4exp_use_block_selection` in qwen4exp.cpp) takes the maskless
  block-selection path whenever `flash_attn && offload_kqv`: instead of
  uploading a per-cell causal mask, the HIP qsa3 kernel does it itself.
  With `-ngl 0`, offload_kqv still defaults to true, so the CPU's generic
  attention would see future tokens. Measured (Q4_K_XL, wikitext segment 1):
  at 2K, GPU 1.394 / CPU 1.376 (no sparsity yet, consistent); at 4K, GPU
  1.261 / CPU 1.011 / CPU+`-nkvo` 1.259; at 8K, GPU 2.10 / CPU 1.008. The
  engine's dense attention (`QWENOX_QSA_DENSE=1`) gives PPL 2.024 on the
  first 2 segments of 8K, so 1.01 cannot be a real value. The 512 table is
  unaffected (dense attention).
- Measured time (2026-09-24): load 2.5 minutes (one full read), BATCH=8192
  covers 16 chunks per pass at 192 s; the bottleneck is CPU compute (13
  cores saturated, page-fault disk reads only 0.5–2 GB/s). 64 chunks total
  13.4 minutes; then the three kld_bench runs take about 5.5 minutes
  (engine 139 s, Q4_K_XL 106 s, IQ1_S 83 s). UBATCH defaults to BATCH; do
  not set it smaller, or every ubatch re-streams the weights.
- Space: the 64-chunk base file is 8.1 GB, kept in data/kld/.
- CHUNKS=100 gives about 25.5K scored tokens, at which point the Mean KLD
  error bars are usually far smaller than the gaps between quantization
  tiers. `-1` uses all of wikitext-2 test (~580 chunks, ~73 GB).

## Reading the results

- unsloth did not publish the dataset or chunk count, so **absolute values
  cannot be compared directly with their table**. What you compare is the
  relative position of the engine vs UD-Q4_K_XL/UD-IQ1_S on the same base
  file. IQ1_S also validates the local methodology: a value near 0.396
  means the setup is close to theirs.
- The engine's PPL(base) must match what llama.cpp prints when reading the
  same base file (kld_verify checks this).
- The engine compared against itself (reading its own `--kld-save` file)
  should give KLD ≈ 0, leaving only the uint16 quantization error.
- The file stores log-probs only within [max-16, max]; anything lower is
  truncated, so PPL(base) is always slightly lower than the true PPL
  (measured ~0.14%, and llama.cpp itself behaves the same). For PPL, look
  at `Mean PPL(Q)`.
- Self-check measurements (2026-09-24, CHUNKS=8, Q4_K_XL as base): llama
  self-comparison KLD 0.000129 / top-1 99.90%; engine vs Q4_K_XL KLD 0.237 /
  99.9% 6.82 / top-1 89.3% (two different 4-bit quantizations compared
  against each other — this does not represent deviation from BF16); engine
  self-comparison KLD 0 / top-1 100%; when both sides read the same file,
  PPL(base) agrees to 6 significant digits.

## Formal results (2026-09-24, BF16 base, wikitext-2 test, 64 chunks × 512, 16320 scored positions)

| Entry | top-1 % | Mean KLD | 99.9% KLD | Median | PPL(Q) |
|---|---|---|---|---|---|
| BF16 (base) | — | — | — | — | 3.3115 |
| llama UD-Q4_K_XL | 92.78 ± 0.20 | 0.0491 ± 0.0011 | 1.748 | 0.0097 | 3.3426 |
| **Engine production (w4b + overlay)** | **86.61 ± 0.27** | **0.1631 ± 0.0030** | 4.387 | 0.0412 | 3.4677 |
| Engine without overlay | 84.09 ± 0.29 | 0.2378 ± 0.0040 | 5.260 | 0.0626 | 3.7295 |
| Engine production + fp32 activations (`QWENOX_PREFILL_UNFUSED=1 QWENOX_MOE_FP32_IO=1`) | 86.53 ± 0.27 | 0.1646 ± 0.0031 | 4.680 | 0.0406 | 3.4754 |
| llama UD-IQ1_S | 76.99 ± 0.33 | 0.4934 ± 0.0075 | 8.999 | 0.1471 | 4.4156 |

- Methodology matches unsloth: local UD-Q4_K_XL 0.0491 / 1.748 / 92.78%
  vs unsloth's published 0.0469 / 1.547 / 92.26%.
- The engine is roughly at unsloth's UD-IQ3_XXS tier (0.165 / 4.04 / 85.4%),
  while its weight size is comparable to Q4_K_XL (w4b 124 GB + overlay
  2.5 GB vs Q4_K_XL 111 GB). PPL is 4.7% higher; Q4_K_XL is only 0.9%
  higher.
- The median KLD is 4× that of Q4_K_XL — a global deviation, not a few bad
  positions.
- bf16 activation passthrough matches fp32, ruling out activation precision;
  the overlay (the official activation-aware-quantized dense layers,
  2.3 GiB) brings KLD from 0.238 down to 0.163, so the deviation mostly
  tracks weight-quantization quality. The remaining bulk is presumably the
  uncalibrated RTN MoE experts in the main weights (absmax q4cp) and the
  fp8 PLE table, not yet isolated item by item.
- All engine rows use the production env with BF16 KV cache (default). The
  "fp32 activations" row changes only activations; KV stays BF16 — the KV
  precision effect has not been measured separately.

### Coverage

- The table above uses n_ctx=512, with scored positions up to 511; QSA only
  starts sparse selection at position 2051 (512 blocks of 4 tokens plus a
  tail), so both modes run dense attention before that. For long context
  see the next section.

## Long-context results (2026-09-25, BF16 base, CTX=8192 × 8 chunks, 32760 scored positions)

Scored positions 4096…8190, all within the sparse-selection range. Base:
`-ngl 0 -nkvo` (see above); writing the base took 28 minutes (3-minute load
+ 192 s per pass), 16.3 GB file (`data/kld/bf16_c8192.kld`). Engine:
`BIN=build/qwenox.conc MAXCTX=8448`, one prefill per chunk (production WMMA
path).

| Entry | top-1 % | Mean KLD | 99.9% KLD | Median | PPL(Q) |
|---|---|---|---|---|---|
| BF16 (base) | — | — | — | — | 3.2654 |
| llama UD-Q4_K_XL | 93.83 ± 0.13 | 0.0358 ± 0.0006 | 1.309 | 0.0070 | 3.2790 |
| **Engine production (BF16 KV)** | **88.25 ± 0.18** | **0.1219 ± 0.0015** | 3.117 | 0.0335 | 3.3642 |
| Engine FP32 KV (`QWENOX_KV_TYPE=fp32`) | 88.16 ± 0.18 | 0.1213 ± 0.0015 | 3.043 | 0.0336 | 3.3649 |
| llama UD-IQ1_S | 80.43 ± 0.22 | 0.3566 ± 0.0041 | 7.402 | 0.1061 | 3.9670 |

- All quantizations show lower KLD at long context than at 512 (longer
  context makes predictions more certain). The relative positions hold: the
  engine/Q4_K_XL KLD ratio is 3.40 at 8K vs 3.32 at 512, so the engine's
  sparse-attention implementation (indexer + block selection + WMMA)
  introduces no visible error beyond weight quantization.
- BF16 KV and FP32 KV differ within error bars (0.1219 vs 0.1213) —
  production BF16 KV has no precision problem.
- Engine dense attention (`QWENOX_QSA_DENSE=1`) vs sparse, first 2 segments
  of 8K: PPL 2.024 vs 2.031 — sparse selection itself costs this model very
  little.
- The deviation still comes mostly from weights: PPL 3.0% higher (Q4_K_XL
  0.4% higher).

### Remaining work

1. Isolate the quantization error per component: how much the MoE experts /
   fp8 PLE / dense layers each contribute.
2. Longer contexts (32K): BF16 CPU per-pass time grows with attention and
   needs a separate evaluation.
- `QWENOX_QSA_DENSE=1` cannot serve as the "exact reference" at long
  context: it computes dense attention, so above 2051 it differs
  semantically from the reference model. (Since 2026-09-25 dense no longer
  forces atomic MoE and keeps the MoE_LT deterministic path; decode moved
  from k_qsa_step to split flash (selected=nullptr): 8K decode 0.9 → 30.6
  tok/s, 32K 0.2 → 23.6, with tokens identical to the previous
  implementation. Prefill is still SIMT O(n²): the second chunk of 32K runs
  at 209 tok/s vs about 1230 in production.)

## Notes

- The engine and llama.cpp cannot run at the same time — not enough memory.
  All scripts exit immediately when they detect an existing qwenox/llama
  process.
- The engine's 512-token chunks take the small-prefill path for P<1024 (no
  WMMA GEMM). Numerically this is not bit-identical to production's long
  chunks, but the difference is at the kernel accumulation-order level — far
  below the KLD introduced by weight quantization.
