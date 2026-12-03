# YaRN 512K Hardware Test Results (2026-09-30)

Machine: LAN 192.168.5.12 (MarkPC), AMD Ryzen AI MAX+ 395 / Radeon 8060S
(gfx1151, Strix Halo), 122 GB unified memory, ROCm HIP 7.14.60850 /
clang 23.
Code: `codex/yarn-512k` @ 78a41cc + uncommitted YaRN workspace changes
(12 modified files + new src/rope.h, YaRN verification tools, etc.), synced
from the Windows workstation with CRLF line endings already fixed
(otherwise the bash scripts cannot run — watch for this on future syncs).

Configuration: `MAX_CONTEXT=524288 ROPE_FACTOR=2 ROPE_ORIGINAL_CTX=262144
ROPE_BETA_FAST=32 ROPE_BETA_SLOW=1 PARALLEL=1 KV_POOL_TOKENS=0` +
launcher default `KV_PAGED=1` (BF16 KV, WMMA sparse path, and BTV are all
on by default).

## Conclusion: all required items passed

| Required item | Result |
|---|---|
| 1 Startup and memory | PASS |
| 2 Length ladder | PASS (six steps, 34K→500K) |
| 3 300K+ needle | PASS (3/3 at each of three steps) |
| 4 Short-text regression | PASS (factor1 vs main baseline KLD≈0) |
| 5 KVSNAP restore and isolation | PASS |
| 6 Paged BF16 | PASS |
| 7 Full-context boundary (supplementary) | PASS (524288 exact-full/over-limit rejected in 0.1 s; budget-1/25 trimmed exactly) |
| 8 Long-context PPL (supplementary) | PASS (PPL degradation at 350K depth +0.4%, no NaN/spike) |

## 1. Build and startup

- `GPU_ARCH=gfx1151 bash build.sh test`: **ALL PASS** (including
  ixrope_P517/P13/P8192, rope_b, qsa_*, gdn_* — all cases).
- `build.sh all`: qwenox / qwenox-api / toolchain built successfully.
- Key startup log lines:
  - `RoPE: YaRN factor=2 original_ctx=262144 beta_fast=32 beta_slow=1 attention_scale=1.06931`
  - `[kvpage] paged QSA KV on: 2048 pages x 256 tokens (+1 guard), kv=bf16+btv`
  - `memory[ready]: device 42.67 GiB ... HIP free 10.59/120.00 GiB`
  - `kvsnap: dir data/kvsnap, cap 20.0 GB`
- `/health` correctly exposes `rope_scaling:{type:yarn, factor:2.0, attention_factor:1.0693147180559945,...}`.
- Two service cycles of engine logs grepped for `error|warn|illegal|stall|fallback|oom`: **0 lines**.

## 2. Length ladder (single stream, single sequence; prompts uniquified to prevent cross-step caching)

| Step | Actual prompt tokens | cached | Wall clock | Prefill speed | decode |
|---|---|---|---|---|---|
| 32K  | 34,794  | 0 | 24.5 s | ~1421 tok/s | ✓ |
| 128K | 141,265 | 0 | 104.0 s | ~1358 tok/s | ✓ |
| 256K | 282,513 | 0 | 220.7 s | ~1280 tok/s | ✓ (beyond the native 262144) |
| 300K | 331,231 | 0 | 269.7 s | ~1228 tok/s | ✓ |
| 400K | 441,567 | 0 | 371.1 s | ~1190 tok/s | ✓ |
| 512K | 500,191 | 0 | 418.8 s | ~1194 tok/s | ✓ (160 tokens incl. MTP speculation) |

Peak memory: device 45.8 GiB, process RSS 76.6 GB, HIP free 10.9 GiB; no
arena fallback, no OOM, no illegal access, no stall.

## 3. Needle retrieval (3 codewords per step, depths 10%/50%/90%; 5%/50%/97% at 512K)

- 331K: 3/3 hits (ZEPHYR/OBSIDIAN/LANTERN all returned verbatim)
- 441K: 3/3 hits
- 500K: 3/3 hits (97% depth ≈ position 485,000, located correctly)

No positional misalignment or retrieval degradation observed beyond 256K.

## 4. Short-text regression (2048-token text, 1020 scored positions, offline KLD)

Three-way comparison (main branch @78a41cc baseline engine vs YaRN engine
factor1 / factor2):

| Combination | mean KLD | p999 KLD | same-top | PPL |
|---|---|---|---|---|
| factor1 vs main baseline | 0.000000 | 0.000049 | 100.000% | 6.274121 vs 6.274112 |
| factor2 vs main baseline | 0.023384 | 0.367746 | 93.529% | 6.207206 vs 6.274112 |

- **factor 1 is numerically near-identical to the unmodified code on this
  sample** (p999 KLD ~5e-5, same-top 100%) — no default-path regression
  found, though this does not prove full bit-equivalence of the logits.
- factor 2 shows a quantifiable shift on short text (mean KLD 0.023, about
  40% of the w4b quantization KLD 0.0576); greedy top-1 differs at 6.5% of
  positions; measured short-text output is still coherent and correct
  (factor1/factor2 final answers agree on all three Chinese/English/code
  problems). This confirms the deployment advice of "keep short-context
  traffic at factor 1".

## 5. KVSNAP (20 GiB cap, LRU)

- Snapshots written normally during the ladder, LRU eviction working (a 500K
  snapshot is ~13.4 GB, mostly the MTP section).
- **Same-configuration restart**: startup log `kvsnap: index 4 checkpoints,
  2080 pages, 2080 mtp sections, 14.49 GB` — SSD index recovered
  successfully.
- **Hits after restart**: 32K probe cached=32445/32452 (0.3 s); 500K prompt
  cached=500184/500191 (**5.8 s**, vs 419 s for a fresh prefill).
- **factor 1 isolation**: after switching ROPE_FACTOR=1, replaying the same
  probe gives cached=0 and a full re-prefill (22.3 s). RoPE parameter
  fingerprint isolation is correct; no stale-KV false hits.

## 6. Paged BF16

- All ladder prefills wrote into the 2048-page pool (bf16+btv); full-depth
  needle hits prove paged reads are correct; decode/MTP normal (probe
  request draft acceptance 0.625); two full restarts + page-pool reuse +
  2080 pages of snapshots restored from SSD all fine. `QWENOX_QSA_UNION`
  was not enabled (the >256K auto-disable logic is in the code; it was not
  manually forced on).

## Recorded non-blocking anomalies

- **The `/cache` endpoint always times out**: the API's `handle_cache`
  sends CSTAT, but the engine wire protocol (PING/INFO/MEM/GEN/X/KVSYNC)
  never implemented CSTAT; reproduces with the engine idle too, and on main
  branch code as well (the endpoint comes from old commit d255a7a). **A
  pre-existing defect unrelated to YaRN** — suggest removing the endpoint
  or implementing CSTAT in the engine.
- Leftovers on the remote machine: `/home/mark/Workspace/engine-baseline`
  (main baseline worktree, for regression), `/tmp/yarn_main.kld` (~1 GB),
  `/tmp/yarn_prompts/`, `data/kvsnap/` ~15 GB of snapshots. Safe to delete
  if unneeded.

## 7. Exact full-context boundary (supplementary, completions path, lengths verified with tok_cli using the same tokenizer)

| Case | prompt tokens | Result |
|---|---|---|
| Over-limit ~572K | 572,003 (est.) | **0.1 s HTTP 400**, prefill never triggered, service unaffected |
| Exact-full budget=0 | exactly 524,288 | **0.1 s HTTP 400**, clean rejection |
| budget=1 | exactly 524,287 | **exactly 1 completion token**, finish=length; MTP trimming correct |
| budget=25 | exactly 524,263 | **exactly 25 tokens**, finish=length; draft acceptance 1.000 (23/23), chain truncated exactly at budget |

Note: the last two cases share a prefix with the earlier over-limit case and
hit ~418K pages in KVSNAP, so fresh prefill was only ~106K tokens (97 s);
the budget-trimming logic is independent of where the KV came from, so the
conclusion holds.
Finding: a client disconnect does not cancel the engine-side prefill (it is
only noticed when writing the response) — pre-existing behavior; the
disconnected request also produced a negative draft-acceptance statistic
(-1/6), an accounting blemish only.

## 8. Long-context PPL (supplementary, offline --ppl, 352K tokens scored position by position; the engine exits 1 on NaN/Inf)

The same 2048-token natural text (README_EN) placed at different positions;
all three runs rc=0, all NLLs finite:

| Run | Tail position | tail mean NLL | tail PPL | Relative |
|---|---|---|---|---|
| factor2 deep | ~350K | 1.726067 | 5.6185 | +0.4% |
| factor2 shallow | ~2K | 1.721857 | 5.5949 | baseline |
| factor1 deep | ~350K | 1.730439 | 5.6431 | +0.9% |

- **YaRN (factor2) degrades PPL by only +0.4% at position 350K — no
  distortion, no spike, no NaN**.
- factor1 (native RoPE beyond its trained context) also survives this probe
  (+0.9%): this model is a GDN + periodic full-attention hybrid, so
  positional extrapolation pressure is far lower than in pure-RoPE models,
  which makes needle retrieval (already 3/3 at all three steps up to 500K)
  the more sensitive check. Both agree: the 512K YaRN configuration shows
  no measurable degradation beyond 256K.

## 9. 256K prefill benchmark (supplementary, tools/pp.sh, offline direct run)

Token file `data/qsa-oracle/262144.tokens` (131072.oracle × 2
concatenated), maxctx=270336, production kernel combination (BF16 KV +
WMMA + BTV), 32 chunks of 8192 tokens per run (warmup rows excluded):

| Run | Total time | Average speed | Per-chunk min/max | gen 1 |
|---|---|---|---|---|
| Native (default factor) | 190.7 s | 1374.4 tok/s | 1270.8 / 1506.4 | chosen=248046 ✓ |
| YaRN factor=2 | 191.3 s | 1370.3 tok/s | 1259.8 / 1517.6 | chosen=248046 ✓ |

**YaRN's prefill overhead at 256K is ≈0.3% (noise level)**, and both runs
generate bit-identical tokens. In offline mode the YaRN log line prints
correctly (`RoPE: YaRN factor=2 ... attention_scale=1.06931`).

## 10. Application-layer configuration surface (supplementary code walk-through)

YaRN has four configuration entry layers; all are effective and mutually
consistent:

| Layer | Entry | Validation |
|---|---|---|
| Deployment config | `ROPE_FACTOR/ROPE_ORIGINAL_CTX/ROPE_BETA_FAST/ROPE_BETA_SLOW/ROPE_ATTN_SCALE` in service.conf | launcher regex + range checks (factor≥1, beta>0) |
| Launcher | same-named environment variables in start_hgn.sh / start_gguf.sh / start_win.sh | exports `QWENOX_ROPE_*`, visible in `--check` |
| Engine | `QWENOX_ROPE_*` environment variables + `--rope-factor` etc. CLI (CLI overrides env) | `rope_config_valid`: invalid values rc=2 with clear errors; factor>1 prints the YaRN line; the KVSNAP fingerprint includes all rope parameters |
| API | same `QWENOX_ROPE_*` environment | `/health` exposes `rope_scaling` (null when factor=1) |

Recommended 512K production configuration (consistent with the handoff
document):
`MAX_CONTEXT=524288 ROPE_FACTOR=2 ROPE_ORIGINAL_CTX=262144 ROPE_BETA_FAST=32 ROPE_BETA_SLOW=1 bash start_hgn.sh`

**Configuration gaps found (suggested fixes; none block this acceptance):**
1. **No "over-limit without YaRN" warning**: with `MAX_CONTEXT=524288` and
   `ROPE_FACTOR=1` (default), no layer warns; the service starts normally
   but everything beyond 256K is out-of-range native RoPE with silently
   degrading quality. The launcher should fail, or at least warn loudly,
   when `MAX_CONTEXT > ROPE_ORIGINAL_CTX && ROPE_FACTOR == 1`; the engine
   should also print a `RoPE: native` line when factor=1 (currently fully
   silent).
2. The launcher does not validate `beta_fast >= beta_slow` (the engine
   backstops with rc=2, but the error arrives one step late).
3. `MIN_AVAILABLE_GB` is a flat threshold that does not scale the KV pool
   estimate with MAX_CONTEXT (measured ~43 KiB/token, see §11);
   `base + maxctx×43KiB` could serve as the preflight floor.
4. YaRN is an engine-wide global setting with no per-request override
   (reasonable, but the docs should state that one service instance serves
   only one RoPE configuration).

## 11. Measured 512K memory footprint (supplementary)

Steady state right at startup (the paged pool is preallocated by
MAX_CONTEXT):

| MAX_CONTEXT | Pages | device VRAM | gpu-accessible committed |
|---|---|---|---|
| 131072 | 512 | 26.26 GiB | 91.50 GiB |
| 524288 | 2048 | 42.67 GiB | 107.91 GiB |

Slope ≈ **42.7 KiB/token** (QSA BF16 KV + MTP KV + page structures); the
512K baseline = 43 GiB VRAM + 65 GiB weight mmap, so the machine needs
≥110 GiB available memory (the default `MIN_AVAILABLE_GB=100` is barely
enough; raise it to 110 for 512K deployments).

## 12. OOM paths (supplementary)

| Case | Result |
|---|---|
| `MIN_AVAILABLE_GB=200` (actual 118) | Launcher rejects instantly: `错误:可用内存 118 GiB,要求至少 200 GiB`, rc=1 ✓ |
| `MAX_CONTEXT=2097152` (2M, KV pool ~75 GiB exceeds the machine) | Engine exits with a clear `HIP error out of memory at 40_model.inc:524`; the launcher immediately detects "engine exited early" and stops the service — no 360 s hang, no leftover processes ✓ |

Note: run_capped's MemoryMax cannot restrain GTT pinning (stated in the
script comments); the real memory discipline is the MIN_AVAILABLE_GB
preflight + HIP allocation checks, and both layers are verified working.

## 13. Concurrent KV pool sharing (supplementary, PARALLEL=2 + YaRN 512K + snapshots off)

- **Bit-identical**: two different needle prompts (~24K tokens, 3 depths
  each), serial vs concurrent — outputs bit-identical (A=True B=True), and
  needles still 3/3 each under concurrency; concurrent wall clock ≈ 2×
  serial (GPU rotation), as expected.
- **Pool oversubscription**: two ~311K prompts concurrently into the
  524288-token shared pool: the first (C) completes fully in 444 s; the
  second (D) is cleanly aborted at the pool-exhaustion point — engine log
  `pool dry: aborting the later request on slot 1 (1024 pages) for slot 0`,
  API returns HTTP 400 with an error message explicitly mentioning the
  concurrent shared context. After the abort the service is healthy and new
  requests are processed normally.
  Observation: pool exhaustion is discovered **passively** (D burned ~400 s
  of prefill before being rejected); this could be optimized by estimating
  remaining pages and rejecting at admission.

## 14. KV pool admission gate (post-test fix, 51_host_cfg.inc)

> **The data in this section belongs to the first version of the admission
> gate, superseded by the author's rewrite in §15 — kept for the record.**

Problem: a shared pool (vllm-style) under concurrent oversubscription can
only passively abort the later request at the exhaustion point — measured:
D burned 404 s of prefill before being rejected, and slowed the earlier
request (C 444 s).

Fix (engine side, ~70 lines):
- `Slot` gains `reserved/pages0` page-reservation accounting; `slot_admit`,
  when claiming a slot, estimates
  `need = ceil((new prompt tokens + min(max_tokens, QWENOX_KV_RESERVE_DECODE=4096)) / 256) + 2 (COW slack)`;
  supply = free pages + evictable idle-slot pages − unused reservations of
  running requests; insufficient supply returns -2 and rejects immediately
  (API 400) instead of queueing.
- The decode reservation is capped at 4096 because the API passes the whole
  remaining context budget for requests without max_tokens; full
  reservation would treat every long prompt as owning the entire pool.
- The mid-run starve path (drop idle slots → abort later arrivals) stays as
  the hard backstop; the reservation readings are heuristic estimates (a
  race window of a page or two against GPU-thread pool writes), as stated in
  the comments.

Retest (PARALLEL=2, 512K YaRN, 524288-token pool):
- Oversubscription: D **rejected in 0.3 s** (log `req 2 rejected at
  admission: needs 1209 pages, only 839 of 2048 pool pages available`), C
  completes in 241 s (~46% faster than the old scheme — no more GPU wasted
  on a doomed request).
- Regression: concurrent bit-identity (A/B both True, needle 3/3)
  unchanged; the single-slot (PARALLEL=1) path unaffected; `build.sh test`
  ALL PASS.

## 15. Retest of the author's rewritten admission gate (evening of 2026-09-30, all five verdicts PASS)

Background: the original author reviewed §14's first-version gate, found
four risks, and rewrote it:
1. worker threads read the GPU-side page tables / free deque directly under
   g_sm — a race;
2. the pages0 accounting double-counts pages freed by reset (old 400-page
   slot → new request wrongly rejected);
3. the fixed +2-page slack prevents a single active parallel request from
   claiming the full pool;
4. reservation/accounting scattered in the serve path cannot be
   host-tested.

The rewrite: admission pure functions extracted into
`src/kv_admission.h` (decode-cap parsing / target pages / need /
available); `slot_admit` releases g_sm → acquires the GPU turn → retakes
g_sm to recheck cancellation and slot selection, reading `slot_pages` while
holding the turn; reservation = whole-sequence target pages
(prompt + min(max_tokens, QWENOX_KV_RESERVE_DECODE), clamped at
MAX_CONTEXT, no +2 slack); running slots are charged max(reservation,
mapped); a successful admission carries the turn straight into generation
(no second acquire); rejection/cancellation both release the turn. New host
regression `tools/kv/kv_admission_test.py` (extracted production code +
fake model, seven groups).

Retest environment: full remote rebuild (build/qwenox-engine 20:08,
EXIT=0); configuration `MAX_CONTEXT=524288 ROPE_FACTOR=2 ... PARALLEL=2
KV_POOL_TOKENS=0 QWENOX_KV_RESERVE_DECODE=4096`, BF16 KV + WMMA + BTV.

**Host level**: all seven groups PASS (g++); a `--tsan` rerun also passes
clean (no thread-race reports); `build.sh test` now includes this
regression, ktest ALL PASS.

**Verdict 1 — consistency/oversubscription** (snapshots off): A/B serial vs
concurrent bit-identical, needles 3/3 each; 2×311K oversubscribed, the
later request rejected in 5.3 s at the next GPU scheduling boundary (log
`needs 1207 pages (308914 prompt tokens + 16 reserved decode), only 841 of
2048 pool pages available`), the earlier request completes uninterrupted in
242.1 s, small requests afterwards fine. By the new design, rejection waits
for the 8192-token prefill chunk's yield point rather than the old fixed
~0.3 s — the magnitude is as expected.

**Verdict 2 — non-prefix reuse of two non-empty slots** (engine token-ID
protocol): first fill both slots with 102400 tokens each (400 pages), then
run R1 (23024 tokens → 90-page target) and R2 (460784 tokens → 1800-page
target) concurrently. The logs confirm non-prefix reuse of non-empty slots
in both directions: `req 103 -> slot 0 (102415 live tokens)` + `no live
prefix` (mismatch at the very first token). 90+1800=1890<2048, both
requests admitted and completed (R1 28.8 s / R2 400.7 s), health check fine
afterwards — the first version's accounting would have double-counted the
400 pages freed by reset here and wrongly rejected R2.

**Verdict 3 — parallel full-pool boundary**: PARALLEL=2 with a single
active request; budget-1 (prompt exactly 524287) → exactly 1 completion
token; budget-25 (524263) → exactly 25; exact-full (524288) and oversize
(~572K) both cleanly 400 in 0.4–0.5 s. With the +2 slack removed, a single
request can claim all 2048 pages.

**Verdict 4 — RAM checkpoints + SSD restore** (RCKPT_MAX=8
KVSNAP_MAX_GB=20):
- consistency / slot-reuse reruns both PASS (concurrent runs merely hit
  checkpoints faster; output bit-unchanged);
- prefix sharing + partial-page COW: P1 50000 tokens (page 195 not full) →
  P2 = P1's prefix + 512 new tokens, n_cached=50000, prefill 0.67 s; P2's
  16 generated tokens are **bit-identical** to a snapshots-off full
  recompute;
- pool pressure: 2×311K oversubscription triggers rckpt eviction (two
  entries: 23024 tok/90 pages, 460784 tok/1800 pages) and kvsnap 20 GB LRU
  eviction; C completes in 242.3 s, D rejected in 5.3 s, no deadlock or
  illegal access;
- SSD restore after restart: index 6 checkpoints/11.73 GB; T2 (60272
  tokens) restores 60015 tokens via `k_60015` (0.62 s), generation
  bit-identical to the RAM tier; after restore, oversubscribing again: C
  restores 308907 tokens/1206 pages from SSD in 3.18 s, D is correctly
  charged max(reservation, mapped) = 1207 pages and rejected (841<1207) —
  restored pages participate correctly in admission accounting.

**Verdict 5 — over-reserved decode and cancellation** (overflow phase fixed
at QWENOX_KV_RESERVE_DECODE=256): 4-way concurrent == single-stream serial
bit-identical PASS (10 requests); 4-way control PASS (PING 0 ms under load,
queued cancel 1.0 s, running cancel 30 ms, duplicate GEN on one connection,
disconnect); pool overflow PASS: O1 — A (earlier) grows past its
reservation, the pool-dry hard backstop aborts the later B (error after
1154 tokens), A stays bit-identical to its solo run; O2 — B2 rejected at
admission (0 tokens), A2 consistent; O3 — after the victim exits the pool
recovers and B completes 64 tokens on its own. Overall suite verdict PASS.

Observation (non-blocking): on synthetically degenerate prompts the draft
acceptance shows negative statistics (-1/16) — a pre-existing
accounting-convention artifact that does not affect correctness.

## Report-back format summary

```text
GPU / ROCm: Radeon 8060S gfx1151 (Strix Halo), HIP 7.14.60850, 122GB UMA
git revision: 78a41cc + uncommitted workspace changes (YaRN + src/rope.h +
  the author's rewritten src/kv_admission.h admission gate, retested in §15)
config: MAX_CONTEXT=524288 ROPE_FACTOR=2 ROPE_ORIGINAL_CTX=262144
        ROPE_BETA_FAST=32 ROPE_BETA_SLOW=1 PARALLEL=1 KV_POOL_TOKENS=0
        KV_PAGED=1 BF16 KV + WMMA + BTV (launcher defaults)
prompt tokens: 34,794 / 141,265 / 282,513 / 331,231 / 441,567 / 500,191
KV mode / paging: BF16 paged, 2048 pages x 256, bf16+btv; UNION not enabled
prefill time: 24.5s / 104.0s / 220.7s / 269.7s / 371.1s / 418.8s (wall clock incl. decode)
decode result: all normal; needle 331K/441K/500K 3/3 each; short text factor1==main
  (KLD 0.000000, same-top 100%), factor2 short text mean KLD 0.0234 / same-top 93.5%
memory / arena fallback: device peak 45.8 GiB, RSS 76.6 GB; no fallback / no OOM
KVSNAP result: 2080 pages hit after restart (500K replay 5.8s vs 419s);
  cached=0 under factor1 — isolation correct; LRU 20GB eviction normal
errors or log excerpt: zero warnings in engine log; /cache endpoint CSTAT
  unimplemented (pre-existing defect, not YaRN)
```
