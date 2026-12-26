# Concurrent Requests (PARALLEL)

Concurrency aimed at light loads: when a few requests arrive at once, they
do not queue behind the previous one's generation. Two behaviors:

- **Decode (throughput aggregates)**: the MTP speculation rounds of multiple
  sequences batch together at a "rendezvous" — each sequence finishes its
  draft, hands over the GPU, and waits; the last one to arrive (or the first
  one whose wait window expires) executes **one** cross-slot batched
  draft / verify. Total concurrent decode throughput therefore scales with
  the number of streams.
- **Prefill (throughput is shared)**: long prompts run in segments, and the
  GPU rotates only at segment boundaries and inter-layer yield points —
  only one prompt is on the GPU at any moment. When k prompts prefill at
  once, each gets roughly 1/k of the throughput (see the SRPT rules below).

Use greedy decoding or seeded sampling (explicit API `seed`, engine protocol
`SEEDED`) for concurrency comparisons. Unseeded sampling has no reproducibility
guarantee. See [Determinism](#determinism) for concurrent GGUF limitations.

## Configuration

`service.conf` (same-named environment variables take precedence):

| Setting | Default | Meaning |
|---|---|---|
| `PARALLEL` | 4 | Number of concurrently running requests (sequence slots), 1–8. 1 = single-stream behavior |
| `KV_PAGED` | 1 | Required for `PARALLEL>1`; the launcher rejects `KV_PAGED=0` + `PARALLEL>1` (the engine side degrades to 1 slot with a warning) |
| `KV_POOL_TOKENS` | 1048576 | Size of the KV page pool shared by all slots (tokens). Effective size is `max(KV_POOL_TOKENS, MAX_CONTEXT)`; 0 = exactly one `MAX_CONTEXT` sequence |
| `MAX_CONTEXT` | 262144 | Input+output limit of a single request; also the default pool size |
| `KV_TYPE` | q8 | Main model trunk KV data type (bf16 ≈ 37.5 KiB per token, q8 about half, nvfp4 ~41% smaller than q8; a 1M-token 12-layer trunk pool is ~12.7 GiB for q8 and ~7.5 GiB for nvfp4, less on 10-layer 35B) |
| `MTP_KV_TYPE` | bf16 | Standalone MTP draft-head KV data type (default `bf16`, also `fp16` / `q8`; 1 layer only, ~2.0 GiB `bf16`/`fp16` or ~1.0 GiB `q8` at 1M pool; decoupled from trunk `KV_TYPE`, unused when MTP is off) |
| `RCKPT_MAX` | 8 | Upper bound on RAM checkpoints (GDN state), ~118 MB each |
| `QSA_INDEXER_BUDGET` | 0 | All slots share one budget. SSD snapshots for 2048 (0) and 4096 use distinct fingerprints because both KV and recurrent states depend on the selected blocks. The 4096 budget also separates per-query and grouped modes. Both budgets reject untagged snapshots. |
| `KVSNAP_MAX_GB` | 0 | SSD KV snapshot capacity limit; 0 = off |

Note: when `PARALLEL` / `KV_POOL_TOKENS` are absent (an older service.conf
without these keys), the start scripts default them to 1 / 0; the
service.conf shipped with the package explicitly writes 4 / 1048576
(= 4 × 256K).

The engine reads `QWENOX_PARALLEL` (exported by the launcher; values outside
1–8 are clamped). At startup the API learns the stream count from the
engine's `INFO` field `kv_slots`, and opens that many GEN connections plus
one control connection (`PING/INFO/MEM/VIZ` go over the control connection
and occupy no slot). Each connection gets a read thread, each `GEN` a
worker thread; only one `GEN` is allowed at a time per connection (a
duplicate `GEN` is rejected). Request N+1 queues in the API (slot-guard
queue) and in the engine (FIFO admission queue) until a slot frees up;
queued requests can be cancelled (`X`), and a client disconnect cancels
automatically.

Each extra stream costs about 0.27 GiB of VRAM (measured on Windows: with a
512K page pool, going from 2 to 8 streams adds 1.6 GiB). Composition per
slot: one GDN state `d_S` (113 MB) + verify rollback checkpoint `d_ckpt`
(~118 MB) + conv/ring/indexer raw + MTP stream state (one row of the `d_mR`
pool) + page tables; additionally the rendezvous verify's shared row window
is backed up per slot (9 rows ≈ 50 MB, `QWENOX_VR_RESTORE`, see the
determinism section). The MTP layer's KV (allocated as a standalone 1-layer buffer typed by
`QWENOX_MTP_KV_TYPE`) and indexer keys (pool layer `nqsa`) share the same
page table and are drawn page by page like trunk KV, not preallocated per
stream by `MAX_CONTEXT`.

## Decode: rendezvous batching (aggregation)

Applies only to MTP speculative decoding (the default drafter); n-gram
rounds and plain serial decode do not participate in batching.

- **Rendezvous verify (VerifyPool, D2-S2a)**: after each sequence drafts a
  round, it submits its verify segment and hands over the GPU; the last
  submitter (or the first one whose wait window fills up) becomes the
  executor and runs **one** multi-segment batched verify
  (`verify_segments`). Window = `QWENOX_VR_WAIT_MS` (default 50 ms, 1–5000).
  Batched row budget = `kVSnapRows` = 48 rows (under concurrency; 9 rows
  single-stream; HGN v2 verify expert-grouped `moe_gg`/`moe_gdx`, bucketed
  `BN=16` FP16 WMMA MoE on HT4 trellis weights (`P=2..48` under multi-slot,
  tunable via `QWENOX_HT4R_WMMA_VSEG=0` / `QWENOX_HT4R_WMMA_MINP`), 2-kernel
  `q8g64` verify HC fusion (single-pass multi-tile `PB=1..48` on `d=2048`,
  `QWENOX_VHC_MP=0` falls back to 14-row chunks; 8-row chunks on `d=2560`),
  single-pass multi-row BF16 GEMV (`P=9..48`, bit-exact with `P<=8`,
  `QWENOX_BF16_MP=0` falls back to 8-row chunks), multi-segment fused BF16 GDN
  front-end (`k_gdnf_bf16_vseg_pre`), multi-segment batched QSA prep/indexer and
  attention (`qsa_prep_idx_vseg` / `qsa_attn_vseg`, supporting `bf16`, `q8`, and
  `nvfp4` paged KV; `QWENOX_VSEG_QSA_PREP=0` / `QWENOX_VSEG_ATTN_BATCH=0` fall
  back per segment), hoisted batch-wide PLE projections/norms in
  `prefill_chunk_vseg`, parallel shared-expert stream `se_pv`, and Q8
  router all cover up to 48 rows / 512 slots) — a segment that does not fit
  falls back to that worker's serial verify (counted in `fallbacks`).
  Scoring/emission/rollback are still completed by each worker itself after
  reacquiring the GPU; cancel and abort semantics are unchanged.
  `QWENOX_NO_VR=1` reverts to single-segment serial verify.
- **Rendezvous draft (DraftPool, D2-S3c)**: same rendezvous shape; the
  executor runs **one** cross-slot batched MTP draft (`mtp_draft_batch`,
  bit-identical to per-slot serial bursts) covering `kpt=8/10` grouped MoE,
  hoisted batch-wide `index_qk_proj`, batched `DraftQ2Head` greedy and compact
  `[B][2048]` sampled shortlist scoring, and deferred batched post-verify MTP
  ingest (`mtp_ingest_vseg`, `QWENOX_MTP_INGEST_BATCH=0` reverts to immediate
  per-slot ingest). Window = `QWENOX_DR_WAIT_MS` (default 25 ms).
  `QWENOX_NO_DR=1` disables the rendezvous. Both ingest paths write draft K/V
  rows through each slot's page table before drafting resumes.
- Membership counting: the whole decode loop counts as a member (every exit
  path decrements, or the rendezvous would wait out the timeout forever);
  sampled chain decoding skips standalone serial `ngram` rounds while peers
  are active (`occ.eff_b > 1`) to keep slots lockstep in `VerifyPool` /
  `DraftPool` (joint `jx_ngram` extension still runs inside the batched MTP
  round), while greedy chain `ngram` rounds withdraw per round. With only one
  stream running, the rendezvous takes the serial path directly
  (`active <= 1` does not submit; single-stream also uses the per-slot
  verify hipGraph).
- **Occupancy γ (OccGamma)**: with batching, a round's cost grows with the
  stream count B, so γ (draft length) is chosen dynamically from the
  rendezvous population (maximizing `E(γ)/T(B,γ)`, with per-depth acceptance
  estimation, hysteresis, and a depth probe every 8 rounds); the row budget
  is first clamped to `48/B - 1`. γ = 0 still runs the first MTP draft step
  (writing MTP KV) but verify submits only the cur row — equivalent to one
  batched AR step. Greedy uses the live population (output does not depend
  on γ); seeded sampling requests always choose by B = nslots
  (reproducible, at the cost of picking γ for full concurrency even for a
  single user — measured ~11% slower). Default cost constants are
  geometry-aware (`d=2048` 35B defaults `A=26, SEQ=1.2, ROW=1.55, DRAFT=2.0`;
  `d=2560` 80B defaults `A=40, SEQ=2, ROW=5, DRAFT=3`).
  `QWENOX_OCC_SAMPLE=auto|fixed|live|off`; `QWENOX_OCC=0` reverts to
  row-budget truncation; `QWENOX_OCC_FORCE=G` pins γ at G (for calibration /
  cross-checking); cost constants
  `QWENOX_OCC_A/_SEQ/_ROW/_DRAFT/_DRAFT1/_HYST`.

## Prefill: segmented rotation (sharing)

Each slot reuses its own layer events. Queries cover only events recorded for the current
chunk. Queueing and inter-layer handoffs are outside the [prefill stall timer](CRASHDIAG_EN.md#prefill-stalls).
After cancellation the in-flight chunk waits for the last layer and result readback before
releasing the slot. A timeout exit interrupts all slots. Requests are not replayed.

- **Segmentation**: with `PARALLEL>1`, prompt segments are
  `min(CONC_PREFILL_CHUNK, single-stream segment)` — shrink only (default
  8192; engine variable `QWENOX_CONC_PREFILL_CHUNK`, fixed once at startup;
  even a single request is segmented by it; 0 = use the single-stream
  segment). `PREFILL_CHUNK` governs workspace VRAM and single-request PP
  (0 = launcher default: Linux 16384 / Windows 8192; bare engine on Linux
  defaults to 32768). Smaller segments shorten how long other sessions stall
  during a long prompt's prefill (measured worst stall for a 32K prompt:
  830 ms at 16384, 624 ms at 8192), at the cost of that prompt's first token
  arriving about 8% later.
- **Yield points**: the start of a spec round, prefill segment boundaries,
  every token of serial decode. The GPU is held by a FIFO ticket lock
  (Turnstile); when someone is queueing, it is handed over at a yield point.
- **Inter-layer lending (D1b)**: while a long prompt's segment is enqueued
  layer by layer, if decode light rounds (light = next GPU work ≤ 48 rows)
  are waiting, the GPU is lent once per accumulated ≥ 300 ms of GPU-busy
  time, one round each (borrowers run on their own small workspaces while
  cross-layer deferred pipeline flags — HC inject partials, BF16 `d_yb`
  write-back flag `yb_bf16_`, and fused write-back markers — are parked and
  restored across the lend without interfering). Quantum = `QWENOX_CONC_PREFILL_QUANTUM_MS` (default 300),
  borrow row cap = `QWENOX_CONC_RMAX` (default 48),
  `QWENOX_CONC_PREFILL=0` disables the whole thing.
- **Multiple long prompts (SRPT)**: by default the GPU is yielded to another
  prompt in only two cases:
  - decode/verify light rounds are waiting (the inter-layer lending above);
  - another prompt with **less remaining** is waiting (yield at a segment
    boundary, `QWENOX_PREFILL_SRPT`). With equal remaining, the earlier one
    finishes first — two equal-length 64K prompts run one to completion and
    then the other: total time ≈ the sum of two solo runs, and the first
    one's first token arrives about half the time earlier. A short prompt
    cutting into a long one waits at most one segment.
  - Rollback switches: `QWENOX_CONC_LEND_LIGHT_ONLY=0` restores "lend
    between layers whenever someone queues"; `QWENOX_PREFILL_SRPT=0`
    restores per-segment round-robin.
  - This is also the precise meaning of "prefill throughput is shared": not
    each computing half at the same instant, but each running at full speed
    in time-sliced rotation — with k prompts running at once, each one's
    average throughput is about 1/k of solo.

## KV: page pool, saving, and reuse

### Shared page pool

All slots draw pages on demand from one KV page pool (256 tokens per page),
similar to llama.cpp's unified KV. Pool size =
`max(KV_POOL_TOKENS, MAX_CONTEXT)` (rounded up to pages); a 1M pool can for
example be 4 × 256K, or one 512K plus three short ones. Each sequence's
logical page table is `kv_lpages = ceil(MAX_CONTEXT / 256)`, with unmapped
logical pages pointing at a guard page. Writing a page still pinned by a
checkpoint copies it first (kv_cow). The MTP layer's KV is also a pool
layer (B0).

### Slot assignment and KV reuse

When a request claims a slot (`pick_slot`, among free slots), it picks by
priority:

1. a slot whose `hist` is a **strict prefix** of this prompt (longest
   first) → continue directly, no prefill;
2. an empty slot;
3. a slot whose connection has dropped (owner = 0), least recently used
   first;
4. a slot sharing ≥ 256 tokens of common prefix with the prompt and
   covering ≥ 75% of its live tokens (an old slot from a tail-fork of the
   same conversation — e.g. a deleted think block or a re-rendered tool
   call — reusing your own old slot instead of evicting someone else's
   conversation);
5. the least recently used slot.

KV-reuse semantics: `hist` records the tokens the slot has actually
ingested; continuation happens only when it is a strict prefix of the new
prompt (with new tokens after it). Other cases fall through to RAM
checkpoint, then SSD snapshot, then full recompute. When comparing `hist`,
`pick_slot` also verifies each shared image's grid and per-image patch hash
so same-resolution different images select their own matching slot. M-RoPE
prefix reuse validates the leading `k` images inside the prefix (grids and
cumulative patch hash) across all three tiers (live slot, `rckpt`, and
`kvsnap`): follow-up turns that keep earlier images and append new ones
still reuse the earlier images' KV and skip their ViT forward; pure-text
prefixes remain text KV, shared across text and vision requests.

### Three cache tiers: live slot → rckpt (RAM) → kvsnap (SSD)

- **Live slot**: the strict-prefix continuation above, zero cost.
- **rckpt (RAM checkpoint, radix tree)**: saved at message and tail
  boundaries across the full conversation (the API's `SNAPS`, including
  boundaries after images and right after the last `<|vision_end|>`), at
  prompt end, at turn end, and at `CKPT` pause tokens during decode
  (`<tool_call>` / `</think>`, used for the next round's token cache
  splice). Radix-tree edge keys tag image/video placeholder runs with a
  62-bit mix of grid and per-image patch hash so same-resolution different
  images branch into independent subtrees without overwriting each other,
  and each checkpoint binds only the visual metadata of the leading `k`
  images contained in its prefix. Contents: a host-pinned copy of the GDN
  recurrent state `d_S` + conv + PLE ring + indexer raw (~118 MB each), and
  it **pins** the KV pages of its prefix (refcount, paged mode). A
  checkpoint saved during MTP lockstep also contains MTP stream state
  (`d_R`/`d_miraw`/`mtp_pos`), so speculation stays available after restore.
  Count limit `RCKPT_MAX` (`QWENOX_RCKPT_MAX`, conf default 8; when unset,
  defaults to 16 and grows automatically by
  `min(64, max(16, max(slots, pool capacity)×8))`); minimum saved length
  512 (`QWENOX_RCKPT_MIN`). When the GDN state pool is full, eviction goes
  by priority: first intermediate states in redundant chains, then cold
  leaves / non-branch nodes, and last the protected tier (branch nodes,
  system-prompt/fork protection points, nodes hit ≥ 2 times). Under KV
  page-pool pressure, recoverable nodes are evicted LRU from the most
  leafward end (protecting shared branch ancestors).
- **kvsnap (SSD snapshot, off by default)**: content-addressed pages (page
  key = full-prefix hash chain; vision prompts derive a seed per prefix
  image count `k=0..K`, so conversations sharing the first `k` images share
  pages and checkpoints) + checkpoints (GDN state, tail-page tokens, etc.).
  Two-level LRU (probation / hot), capacity `KVSNAP_MAX_GB`, minimum 4096
  tokens. When an SSD checkpoint is much longer than the RAM one, SSD is
  chosen automatically by "restore time vs re-prefill time"
  (`prefer_over_ram`; `QWENOX_KVSNAP_OVER_RAM=0` makes RAM always win).
- **fork checkpoint** (`QWENOX_FORK_CKPT`, default on): applies to both
  text and vision prompts; when a prompt shares a prefix with an earlier
  sequence but no checkpoint exists at that point, this prefill saves an
  extra checkpoint at the fork (aligned to 64, worth it only ≥ 512 tokens
  from the start), and sequences forking at the same point later can all
  continue from there. Fork cuts never split an image/video placeholder run
  (snapping to right after `<|vision_end|>` when the full image matched, or
  retreating before `<|vision_start|>` on partial overlap).
- **Standalone vision encoding & preprocess caches (cross-prefix / cross-slot,
  host RAM, 0 VRAM)**:
  - **Engine ViT embedding LRU cache** (`QWENOX_VIT_CACHE_MB`, default
    256 MiB, `0` disables): indexes projected BF16 image embeddings by
    `(grid, 128-bit patch digest, float count)` and is shared across all
    slots. Even when text or a system prompt before the image changes and
    the LLM KV prefix misses, the same image copies its cached BF16
    embeddings H2D directly—skipping ViT forward bit-identically.
  - **API image preprocess LRU cache** (`QWENOX_API_IMG_CACHE_MB`, default
    256 MiB, `0` disables): caches decoded, resized, and patchified frames in
    `prepare_messages` keyed by `(128-bit URL digest, length, normalization
    config bit pattern)`, avoiding repeated CPU decoding and bicubic resizing
    across multi-turn or repeated image requests.

### When the pool runs short

At admission, the request first **reserves** pages by rounding up "prompt +
min(max_tokens, `QWENOX_KV_RESERVE_DECODE` (default 4096))" to pages, and
this is compared against the reservations of other running requests; if it
does not fit, the request is rejected outright (`rejected at admission`,
API 400 — no token has been emitted yet).

When the pool dries up mid-run, in order:

1. evict rckpt checkpoints (most leafward, LRU) to free the pages they pin;
2. drop the KV of idle slots (least recently used first; log
   `[kvpage] pool dry: dropped idle slot`);
3. **abort requests that arrived later than the requester** (fails at their
   next GPU acquisition; log `aborting the later request`); if the
   requester itself is the last to arrive, it fails itself (KvOverflow). An
   earlier request is never sacrificed for a later one.

API behavior: an aborted request that already streamed tokens → 503 ("the
engine aborted this request: concurrent requests filled the shared
context..."); no token yet → 400 (under concurrency, hints that the shared
context may be exactly full and suggests retrying later). Once the pool
recovers, retrying the same request alone succeeds.

### Admission of vision requests

Before claiming a slot, a request with images computes its peak new
allocation from the maximum image patch count, accumulated image embeddings,
the shared ViT, and the candidate slot's existing high-water mark, and keeps
a 512 MiB safety margin. If the margin is short and other requests are
active, the request keeps its FIFO position but releases its GPU turn, and
continues automatically when the margin recovers; it can be cancelled while
queued. If the margin is still short with no other active request, only the
current image request is rejected. A ViT or image-embedding allocation
failing midway also cleans up the partial allocation and returns a
request-level error instead of terminating the whole engine. Note that the
ViT workspace and per-slot embeddings stay resident at their high-water
marks — queueing does not shrink them; persistent shortage still requires
lowering the KV pool, context, or image size.

## Determinism

- **Test scope**. Batched draft/verify self-tests check bitwise agreement
  with serial per-slot execution. For full-model generation, also vary arrival
  order with fixed inputs and compare solo and concurrent token sequences.
- **Rendezvous verify row-window backup** (`QWENOX_VR_RESTORE`, default on):
  after several sequences' MTP verifies run as one batch, the GPU is handed
  over first and the sequences come back one by one to commit/roll back — in
  between, other requests (prefill, ngram verify, single-segment verify) may
  have overwritten their rows in the shared buffer. The engine uses lazy
  save/restore: in steady-state concurrent decode when nothing overwrites the
  shared row windows, returning members reuse them in place (zero D2D copies);
  only when a prefill, another verify batch, or an inter-layer borrow switch is
  about to overwrite the shared buffers are unconsumed slots backed up per slot
  and restored on return (9 rows ≈ 50 MB reserved per slot). With `=0`,
  concurrent output diverges from solo runs. Slot switching relies on
  single-stream `g_str` ordering by default (`QWENOX_BIND_SYNC=1` restores
  per-switch `hipDeviceSynchronize()` for diagnostics).
- **Speculative-verify row invariance** (`QWENOX_SPEC_ROW_INVARIANT`,
  default on): speculative verify and the prefix replay after rejection
  always use row-wise-equivalent `q8_128` (or FP32 when `QWENOX_INDEX_Q8=0`)
  indexer scoring, and the early BF16
  gate, MoE LUT, and QSA union are disabled on this path to reduce the impact
  of dynamic γ and scheduling on greedy and fixed-seed outputs. `=0`
  restores the fast path and higher throughput, but output divergence may
  reappear at near-ties; ordinary prefill is unaffected by this switch.
- **MoE down projection**. Q4CP single-token decode and small-batch verify
  use `k_q4cp_gemv_gd_topk_h16<10>` to sum partial results in expert order
  in registers. With `QWENOX_MOE_DOWN_ATOMIC=1`, wave scheduling affects the
  order of atomic additions.
- **GGUF limitation**. `QWENOX_OCC_FORCE=4` fixes speculation depth but cannot
  guarantee identical concurrent greedy output. On Linux 6.18.20, TheRock
  10.1.0, `gfx1151`, Qwen3.8 Flash Next UD-Q4_K_XL, BF16 PLE, paged BF16 KV,
  four slots and MTP, reversing the arrival order of 1024- and 320-token
  requests can change the generated sequence for the 320-token prompt.
  Check this case with the [dense weight cache](BENCHMARK_EN.md#bf16-cache-for-dense-weights)
  both off and on. For diagnosis, pin γ and set
  `QWENOX_NO_VR=1 QWENOX_NO_DR=1 QWENOX_CONC_PREFILL=0` to isolate cross-slot
  batching and inter-layer lending. These settings change scheduling and throughput.

Log keywords: `[kvpage] pool dry: dropped idle slot`, `aborting the later
request`, `serve: req N failed:`, `[radix] hit:` / `[radix] evict_state` /
`[kvpage] radix evicted leaf`, `[conc] prefill lends GPU`, `fork:`,
`[vr] batches=` (rendezvous statistics: multi/solo/timeouts/fallbacks and a
histogram of segments per batch).

## Observing per-request concurrency

The API's request statistics (reqstat, `data/reqstat.bin`; format documented
in the header comment of `src/api/reqstat.h`) record three concurrency
numbers per generation request: `conc_start` / `conc_peak` / `conc_end` —
the in-flight generation count at generation start, its peak while
generating, and the count at record time, each including the request itself.
`1/1/1` means it ran alone; `conc_peak > 1` means it overlapped with other
requests. Time spent queued for a slot is outside the window, matching the
prefill/decode/TTFT timing scope. Records written before this field existed
carry no concurrency data (`null` in JSON).

Where to read it:

- The "Conc." column of the console Requests page and of the dashboard's
  recent-requests table (a single number when all three agree, otherwise
  `start→peak→end`).
- The `conc_start` / `conc_peak` / `conc_end` JSON fields of `/reqstat/tail`
  and `/reqstat/page`.
- `tools/reqstat_dump.py` (standard library only, reads the statistics files
  directly, no running server needed):
  `python3 tools/reqstat_dump.py tail 20 [--dir data]` shows per-record
  `conc=start/peak/end`; `python3 tools/reqstat_dump.py summary
  [--from YYYY-MM-DD] [--to YYYY-MM-DD]` aggregates the share of requests
  with peak concurrency >1 and the highest peak.
- The API stderr `REQ <id> end ...` line carries `conc=<peak>`.

## Observing live KV page-pool and slot usage

The engine maintains an independent, lightweight KV pool snapshot (`src/kvstat.h`) published on page-table, copy-on-write, checkpoint pin/unpin, and slot admission/release transitions, with active-slot live token progress updated on the 50 ms prefill/decode cadence. Queries read only this snapshot without acquiring the GPU turnstile or blocking inference.

- **Engine control command**: `KVSTAT` (over the control connection, returning `KV <json>`).
- **API endpoint**: `GET /kv` (`Cache-Control: no-store`), returning global and per-slot JSON:
  - Pool summary: `paged`, `page_tokens` (256), `pool_pages`/`pool_tokens`, `used_pages`/`used_tokens`, `free_pages`/`free_tokens`, `shared_pages` (`ref > 1`), `reserved_pages` (total admission reservation across busy slots), `cow_count`, `kv_type`, `mtp_kv_type`, and `rckpt` (`enabled`/`states`/`cap`/`nodes`/`pinned_pages`).
  - Mutually exclusive physical page breakdown (`active_pages + idle_slot_pages + rckpt_only_pages == used_pages`):
    - `active_pages`: physical pages mapped by at least one busy slot;
    - `idle_slot_pages`: physical pages not mapped by any busy slot, but cached by an idle warm slot;
    - `rckpt_only_pages`: physical pages not mapped by any slot, pinned solely by RAM checkpoints.
  - Per-slot `slots[]`: `slot`, `busy`, `stage` (`prefill`/`decode`/`busy`/`cached`/`empty`), `req`, `tokens` (live context length), `prompt_tokens`, `mapped_pages`/`mapped_tokens`, `shared_pages`/`exclusive_pages`, `reserved_pages`, `max_tokens`, `mtp_live`.
- **Console UI**: the Overview page includes a "KV pool" card polling `/kv` every 2 seconds, displaying a segmented usage bar (active sessions, idle warm slots, checkpoint-only, free) and a per-slot table of context length, mapped pool pages, shared/exclusive split, and reservation state.

## Validation

Throughput behavior is measured with `tools/bench/conc_bench.py` (OpenAI
interface, 1/2/4/8 concurrency levels, reporting aggregate tok/s,
server-side decode tok/s, acceptance rate, TTFT; note that 8-way concurrency
requires the engine started with `PARALLEL=8`):

    python tools/bench/conc_bench.py --levels 1,2,4 --rpw 2

The KV admission, KV pool snapshot, and vision VRAM-recovery tests need no main model:
`python tools/kv/kv_admission_test.py` covers queue-before-allocation,
recovery, cancellation, persistent shortage, and paged KV breakdown/JSON serialization;
`python tools/vision_oom_test.py --engine build/qwenox-engine-win.exe` uses
the real vision tower to inject ViT allocation failures one by one, checking
the normal baseline and request-level errors. The injection variables
`QWENOX_VISION_OOM_AT=1..16` (the Nth workspace allocation) and
`QWENOX_VISION_EMBED_OOM=1` (image embedding) are off by default and fire at
most once per process; `QWENOX_VISION_TEST_LOW_ONCE=1` fails only the first
admission VRAM check, to verify automatic recovery by the real margin after
queueing.
