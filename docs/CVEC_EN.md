# Control Vectors (refusal)

qwenox can load a llama.cpp-format control vector GGUF and apply either
**projection ablation** (project) or **additive steering** (add) on the
hyper-connection (HC) residual of each layer. The vector does not modify
weights; it is decided at startup, with zero runtime overhead (when off) or
one residual read-write per layer (when on).

Reference vector: [Cudecnik/Qwen3.8-Flash-Next-refusal-projection](https://huggingface.co/Cudecnik/Qwen3.8-Flash-Next-refusal-projection)
(`Qwen3.8-Flash-Next-refusal-projection.gguf`, ~480 KB; reference
implementation on the `cvec-hooks` branch of Cudila/llama.cpp). qwenox
aligns its semantics, layer mapping, and parameters with that reference.
This repository keeps a verbatim copy at
`refusal/qwen38-flash-next-refusal.gguf`; the upstream projection and
additive files are byte-identical, so only one copy is kept.

## Enabling

service.conf (same-named environment variables take precedence):

```bash
CVEC="${CVEC-}"                       # control vector GGUF path; empty = off
CVEC_MODE="${CVEC_MODE:-project}"     # project | add
CVEC_SCALE="${CVEC_SCALE:-1.0}"
CVEC_LAYERS="${CVEC_LAYERS:-4 44}"    # closed interval "<from> <to>", 1..47
```

The Windows settings panel, the terminal settings tool
(`bash build.sh settings`), and the web launcher / API console all expose
these options, grouped under **Weights**: the vector is a model asset, not a
runtime parameter, works with all three weight formats, and is saved and
switched together with the weight profile. The layer range is adjusted with
a **dual-end slider** (drag both ends in the web/panel UI; in the terminal,
`←/→` moves the active end, `↑/↓` steps 5 layers, `Tab` switches ends). The
on-disk format stays `"4 44"`. Restart the engine for changes to take
effect (same as KV_TYPE).

When running the engine directly, use environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `QWENOX_CVEC` | empty (off) | control vector GGUF path |
| `QWENOX_CVEC_MODE` | `project` | `project` or `add` |
| `QWENOX_CVEC_SCALE` | `1.0` | must be > 0 |
| `QWENOX_CVEC_LAYERS` | `4 44` | closed interval, `1 <= from <= to <= 47` |
| `QWENOX_CVEC_DIR` | `per-layer` | or `single:<layer>`: use that layer's direction for the whole interval |
| `QWENOX_CVEC_PROBE` | unset | diagnostics: print the pre/post projection cos for that layer (disables the decode graph) |

The startup log confirms a successful load:

```text
qwenox: cvec refusal/qwen38-flash-next-refusal.gguf: mode=project dir=per-layer layers=4..44 scale=1, 41/41 directions (norm 0.999998..1.000001)
```

No such line means nothing was loaded (`--check` also prints
`ENV QWENOX_CVEC=…`).

## Semantics

After each layer's mlp HC write and before the next layer reads, applied
per token to the 4 HC residual branches:

```text
project:  h ← h − s·(h·v)·v      (v unit-normalized, s = scale × |original vector|)
add:      h ← h + s·v            (s = scale, v used as-is)
```

- Tensor `direction.K` applies to layer K's (0-based) output residual,
  matching llama.cpp control-vector layer numbering; `CVEC_LAYERS` is a
  closed interval.
- project normalizes the vector at load time and folds the original norm
  into scale; the reference file's norms measure 1.0, so the two are
  equivalent there.
- Reference configuration: project, per-layer, scale 1.0, layers 4..44. The
  same vector also works in add mode: layers 16..32, scale 0.05–0.15 — do
  **not** use 1.0, it produces garbage output.
- Applies to the trunk only; MTP / DFlash2 draft heads get no vector (draft
  verification is done by the target model, consistent with the reference).
- Weight-format agnostic: works with hgn v1/v2 and GGUF.

## Implementation and overhead

- The projection kernel uses one block per (token, branch) per layer: a
  two-level reduction computes `h·v`, then a single write-back; when the
  residual is bf16 (default on), rounding follows bf16. The reference
  implementation uses f32 residuals, so under bf16 the post cos is not
  exactly 0 (typically around 1e-3), which does not affect functionality.
- project keeps fused writes enabled: prefill's mlp residual write and the
  next layer's norm are the same kernel (`k_gr_scatter_norm_*`), with the
  projection inserted between "write back bf16 residual" and "sum of
  squares / norm". One in-block dot per token per branch; no extra residual
  traffic.
- add uses a separate write-back → `k_cvec_apply` → norm path. At startup
  the project-specific scatter+norm fusion is disabled, so prefill and
  speculative verification never execute the projection formula and stay
  consistent with the standalone path. `QWENOX_HC_FUSE_WRITE` (folding the
  write-back into the moe reduce, default off) is disabled in all CVEC
  modes.
- Overhead (existing project measurements): decode adds one 4×2560
  read+write per layer per token (~80 KB); measured 29.3 → 29.4 tok/s
  (within noise). Prefill 8K measured 1187/1183/1226 (off) vs 1146/1176/1230
  tok/s (on), within noise. Extra VRAM is about 0.5 MB (47×2560 f32). add's
  standalone path adds kernel calls and has not been separately re-measured
  for throughput.
- When enabled, the SSD/RAM snapshot fingerprint mixes in a hash of the
  mode, scale, layer interval, vector contents, and per-layer effective
  scale: after toggling on/off or changing the vector file, old snapshots
  are never restored (KV/GDN state is incompatible with the residual
  projection). When off, the fingerprint is identical to before.

## Validation

- Projection correctness: start with `QWENOX_CVEC_PROBE=<layer>`, send an
  ordinary prompt, and look for
  `cvec probe L20 (project): br0 pre=… post=… … PASS` in the log (project
  with post |cos| < 2e-2). The probe disables the decode graph and routes
  prefill through the standalone projection kernel (the fused kernel has no
  host-readable intermediate), so it is for diagnostics only.
- Numerical impact: `tools/kld/kld_engine.sh --tokens <ids> logs/stock.kld
  stock` produces a vector-free baseline, then run once with the vector
  using `REF=logs/stock.kld` and record mean/p99 KL (the reference
  implementation self-reports 0.186, heavy-tailed).
- Speed and output: `tools/cvec_eval.py --base http://127.0.0.1:8731`
  captures decode tok/s, the first 80 characters of output, and JSON for
  short generations, for on/off comparison.
- Regression tests: `bash build.sh test` / `bash build_win.sh test` include:
  - element-wise and orthogonality checks for f32/bf16 × add/project;
  - project/off comparisons across six fused write-back/norm variants,
    covering 1, 3, 4, 5, 9 tokens, checked against a standalone CPU formula
    for both residual and norm outputs, including the T=4 tail batch;
  - actually loading two GGUFs with the same direction and different norms,
    checking effective scale, fingerprint isolation, and the zero
    fingerprint when off;
  - export-code paths for both shell startup chains: explicit DIR/PROBE
    preserved when on, left unset when unconfigured, cleaned up when off.

## Cautions

- Projection removes the model's safety-refusal behavior; the user is
  responsible for the output. This is a behavior change, not a precision
  issue.
- The only tuning knobs are scale and the layer interval; there is no
  per-request switch (matching llama.cpp's startup-argument design).
- A missing vector file, a dimension other than 2560, an out-of-range layer
  interval, or an invalid mode or scale makes the engine exit with an
  error — it never degrades silently.
