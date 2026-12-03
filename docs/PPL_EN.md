# WikiText-2 Perplexity Test

## Evaluation protocol

The evaluation uses the **test split of WikiText-2 raw-v1**; train/valid are
never used for the final report. `tools/prepare_wikitext2.py` reads
`wikitext-2-raw/wiki.test.raw` directly from `wikitext-2.zip`; following the
Hugging Face fixed-length perplexity example, it applies the official
WikiText loader rules — whitespace-only lines become empty strings, non-empty
lines keep their trailing newline — then joins everything with two newlines.
The text is encoded in one pass with **the model's own** `tokenizer.json`
(`tokenizers` fast implementation), with automatic special tokens disabled
and no chat template. This is not the same protocol as stripping newlines
from the `.raw` file, tokenizing line by line, or tokenizing the full text
as-is. The script also writes a `.tokens.json` recording the SHA-256 of the
data and tokenizer and the number of scored tokens.

`--ppl` runs teacher forcing — no generation or sampling: the raw logits at
position `p` predict `token[p+1]`,
`NLL = logsumexp(logits[p]) - logits[p][token[p+1]]`,
`PPL = exp(sum(NLL) / scored token count)`. The first token has no left
context and is not scored.
`--ppl-window W --ppl-stride S` covers the **entire** test split with
overlapping contexts of at most `W` (`1 <= S < W <= maxctx`); each window
resets the model state and recomputes the overlapping context, but only
target tokens entering a window for the first time are scored. A target that
lands on a prefill chunk boundary is still scored from the previous row's
logits; the total is weighted by token, never an average of per-window PPLs.

WikiText-2 numbers are only directly comparable under the same raw/non-raw
version, text joining, tokenizer, BOS handling, window and stride, and model
weights/quantization. PPL on the WikiText corpus alone also says nothing
about instruction following or agent capability. Cross-checking against
`data/qsa-oracle/*.tokens` can help debug batch/chunk numerics, but those
files are not a quality benchmark.

## Running on Linux

Copy your local `wikitext-2.zip` to any path on the Linux machine; do not
commit the dataset or the large generated `.tokens` / `.tsv` files to the
repository. Stop the service, then run from the project root. If you test
under `/home/mark/Workspace/test`, set
`MODEL_DIR=/home/mark/Workspace/gfx1151-engine/models` first.

```bash
MODEL_DIR=${MODEL_DIR:-models}
python3 -m pip install --target .ppldeps tokenizers
export PYTHONPATH="${PWD}/.ppldeps${PYTHONPATH:+:$PYTHONPATH}"
python3 tools/prepare_wikitext2.py --zip /path/to/wikitext-2.zip \
  --tokenizer-json "$MODEL_DIR/tokenizer/tokenizer.json" --output wiki-test.tokens
bash build.sh engine
export QWENOX_PREFILL_TAIL_SLACK=0
BASE="$MODEL_DIR/qwen38-flash-next-w4b.hgn"
OVL="$MODEL_DIR/qwen38-flash-next-w4b.overlay.hgn"
head -n 1024 wiki-test.tokens > wiki-smoke.tokens
QWENOX_PREFILL_CHUNK=512 build/qwenox-engine "$BASE" "$OVL" \
  --tokens-file wiki-smoke.tokens --maxctx 512 --ppl \
  --ppl-window 512 --ppl-stride 128 > wiki-smoke.tsv
tail -1 wiki-smoke.tsv  # count should be 1023; this is only a smoke test, not a formal PPL
QWENOX_PREFILL_CHUNK=2048 build/qwenox-engine "$BASE" "$OVL" \
  --tokens-file wiki-test.tokens --maxctx 2048 --ppl \
  --ppl-window 2048 --ppl-stride 512 > wiki-2048.tsv
QWENOX_PREFILL_CHUNK=512 build/qwenox-engine "$BASE" "$OVL" \
  --tokens-file wiki-test.tokens --maxctx 2048 --ppl \
  --ppl-window 2048 --ppl-stride 512 > wiki-512.tsv
python3 tools/ppl_compare.py wiki-2048.tsv wiki-512.tsv --chunk 512
tail -1 wiki-2048.tsv
```

The first run maps one window to one prefill chunk; the second run processes
the same 2048-token context in 512-token chunks. The comparison tool shows
the overall PPL, per-token NLL deviation, and deviations near chunk
boundaries. If short-sequence serial and batch runs already disagree, debug
the batched operators/precision first; if only chunk boundaries show spikes,
check the cross-chunk state handoff.

## Windows and short-sequence cross-checking

The same script works on Windows: set `--zip` to
`C:\Users\Mark\Workspace\CProject\my\wikitext-2.zip`, build with
`bash build_win.sh`, and use the engine path
`build/qwenox-engine-win.exe`; all other arguments are the same. To keep the
serial full run from taking too long, first cut 256 IDs from
`wiki-test.tokens` and run `--ppl --maxctx 256` twice — once with
`QWENOX_NOPREFILLBATCH=1` (serial) and once with `QWENOX_PREFILL_CHUNK=64`
(batched) — then run
`python3 tools/ppl_compare.py serial.tsv batch.tsv --chunk 64`.
Without `--ppl-window/--ppl-stride` the tool runs in single-segment numeric
comparison mode, which requires the sequence to fit within `--maxctx`.

The output is `ppl_token<TAB>pos<TAB>next_id<TAB>nll` (absolute position in
the original sequence, starting at 0) plus one `ppl_summary` line. The
comparison tool validates token order and the summary totals so a truncated
result cannot be mistaken for a complete evaluation. A full test split can
be slow: overlapping windows must reprocess the context repeatedly, and
every scored position needs the lm_head.
