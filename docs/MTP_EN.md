# MTP Speculative Decoding

*中文: [MTP.md](MTP.md)*

The engine uses MTP (Multi-Token Prediction) speculative decoding to accelerate text generation: each round a lightweight draft head proposes several candidate tokens, and the main model verifies all of them in a single forward pass. Greedy mode accepts by exact token match; sampling mode uses exact p/q rejection sampling. **The output distribution is identical to serial decoding** — MTP only affects speed, never quality.

## Switches and weights

Relevant entries in `service.conf`:

| Entry | Default | Notes |
|---|---|---|
| `MTP` | 1 | Master switch. Setting it to 0 makes the launcher export `QWENOX_NOSPEC=1`; the engine never runs MTP and falls back to pure serial decoding. This is the only way to disable MTP (the v2 draft head is embedded in the main model — emptying `MTP_FILE` does not disable MTP) |
| `MTP_FILE` | `./models/qwen38-flash-next-mtp.hgn` | Standalone 8-bit MTP draft weights, **only meaningful for v1/w4b**: the sidecar upgrades the draft head to 8-bit; set `MTP_FILE=""` to use the base model's built-in 4-bit draft head. The v2 main model embeds the same 8-bit draft head, so this file does not apply (the web launcher always saves it empty under v2) |
| `GGUF_MTP_FILE` | `./models/mtp-...-Q8_0.gguf` | The MTP sidecar for GGUF deployments (`start_gguf.sh`); set empty to disable MTP |
| `NGRAM` | 0 | n-gram draft rounds. With 0 (default) the launcher exports `QWENOX_DRAFTER=mtp` (pure MTP); with 1 the drafter is chain (ngram rounds first, MTP rounds as fallback). n-gram rounds only help on highly repetitive content (logs, boilerplate code); their acceptance is low in most scenarios and they slow things down, hence disabled by default |

The drafter can also be set directly via the `QWENOX_DRAFTER` environment variable (the launcher does not override an already-exported value): `mtp` (pure MTP), `chain` (ngram first + MTP fallback; under sampling, ngram rounds resample from the target distribution following llama.cpp semantics and accept by comparing token ids, while MTP rounds keep exact rejection sampling, so the output distribution still matches serial sampling), `ngram` (pure n-gram), `serial` (serial baseline, no speculation).

## Draft length γ

`MTP_GAMMA` in `service.conf` (default 0) controls how many tokens are drafted per round:

- **0 = auto (recommended)**: greedy (temperature=0) plans up to 4 drafts and checks the draft head's top-1 confidence (θ = 0.9) after each step, stopping drafting early once a step falls below the threshold (set `QWENOX_CONF_EARLY_STOP=0` to finish all planned steps before truncating for bit-exact A/B checks); sampling is planned dynamically by the confidence gate (the second draft needs the first draw's probability ≥ 0.95, and later drafts each need the previous one ≥ 0.98), up to 7 drafts.
- **1–8**: fixed planning cap. Gating, concurrent scheduling, the remaining output budget and joint drafting can all make the actual length shorter than the cap.

```bash
MTP_GAMMA=2 bash start_hgn.sh    # use start_gguf.sh for GGUF weights
```

**Changing γ only requires an engine restart, not a rebuild.** When `MTP_GAMMA > 0` the launcher exports it as `QWENOX_SPEC_GAMMA`; when launching the engine manually you can also set `QWENOX_SPEC_GAMMA=2` directly. The confidence-gate thresholds (θ = 0.9 / 0.95 / 0.98) are built-in constants with no environment-variable switches.

γ is a global setting and cannot be changed per request: a `gamma` field in the request JSON has no effect.

## Request-side notes

- When temperature is not provided, the API defaults to `temperature=1.0, top_k=20, top_p=0.95, min_p=0`, which is sampling mode; `temperature=0` selects greedy.
- The HTTP API **does not accept a `drafter` field** (it is silently ignored); the drafter can only be selected via the environment variables above.
- There is no separate `draft_temperature` and no tunable acceptance threshold.
- Under sampling the output distribution matches serial sampling, but the exact token sequence is not guaranteed to be identical; even with a fixed seed, different γ values do not guarantee token-for-token identical output.

## Reading the logs

```bash
grep -E 'spec(-sample)?:|depth acc:|spec(-sample)? time:' logs/*/engine.log | tail -30
```

Typical output:

```
spec: 215 tokens in 2.99 s = 71.8 tok/s | rounds=62 commit/round=3.47 rollbacks=17
spec depth acc: 1:0.887 2:0.886 3:0.895 4:0.879
spec time: draft=688ms verify=2250ms rollback+reprefill=1ms ingest=3ms
```

- `spec:` summarizes greedy rounds and `spec-sample:` sampling rounds; focus on tok/s, commit/round (average tokens committed per round — higher is better) and the draft/verify/rollback timings.
- The `1:x 2:y 3:z` in depth acc are the **cumulative** proportions of accepting the first 1/2/3 drafts, not independent per-layer hit rates.
- The overall acceptance rate in the log is accepted drafts / proposed drafts. Shortening γ often makes this percentage look better without making generation faster: a 30% acceptance rate at γ=3 means about 0.9 drafts accepted on average; including the round's verification token, that is roughly 1.9 tokens/round.

Tuning advice: if the first draft's acceptance is high but the later ones drop quickly, try γ=1/2 first; if the first is also low, shortening γ mainly reduces waste, and you should also compare whether `QWENOX_DRAFTER=serial` is faster. Choose by stable actual generation tok/s and output quality, not by acceptance rate alone.

## Comparison method

For manual γ comparisons, change only `MTP_GAMMA` each time (and restart), fixing all other fields on the same prompt:

```json
{
  "temperature": 0,
  "presence_penalty": 0,
  "frequency_penalty": 0,
  "max_tokens": 512
}
```

temperature=0 is the greedy control but does not guarantee a higher acceptance rate. Then repeat the comparison with your everyday sampling parameters; run each group 3 times and discard the first-run warmup. Note: changing temperature/top_k/top_p/min_p or penalties changes the output distribution, so acceptance-rate deltas alone cannot be read as lossless speedups. Fixing the seed helps sampling comparisons.

## Offline reproduction and self-check

To reproduce the API decode path offline (`tools/pp_prod.sh <tok> LABEL SPEC=256 ...`; `GAMMA=0` is auto):

- `QWENOX_SPEC_CHAIN=1`: chain drafter; unset = pure MTP.
- `QWENOX_SPEC_SAMPLE=temp,top_k,top_p,seed[,presence,frequency]`: rejection-sampling mode; unset = greedy.

γ cap comparison tools:

- `tools/mtp/gamma_force_check.sh`: makes greedy spec verify against a reference sequence, so every γ config commits identical tokens — a paired comparison with only timing noise (~±1%). Comparing γ values directly is unsuitable as a control: greedy trajectories diverge at near-ties and a single prompt can vary ±15–27%.
- `tools/mtp/gamma_sample_check.sh`: multi-start × multi-seed summary for sampling mode (sampling trajectories cannot be pinned).

One-shot self-check (kernel unit tests + greedy per-token smoke + sampling smoke, ~3 minutes, ends with PASS/FAIL):

```bash
bash tools/mtp/tg_verify.sh
```

Prerequisites: `build/qwenox-engine` and `build/qwenox-api` are built (`bash build.sh`), and `data/ppbench/tok8192.txt` exists (if missing, it can be filled in from `data/qsa-oracle/8192.tokens`). Optionally pass `BASE=build/qwenox.base` to compare per-token IDs against an older binary.
