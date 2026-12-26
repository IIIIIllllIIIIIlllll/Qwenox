# KV cache precisions

The engine selects storage precisions for the **main model trunk** and the **MTP draft head** K/V cache independently at engine start:

- **Main model trunk (`KV_TYPE` / `QWENOX_KV_TYPE`)**: `bf16` (engine default), `fp16`, `q8`, or `nvfp4` (4-bit E2M1, experimental).
  - Set `KV_TYPE=<precision>` in `service.conf` or select it in the web launcher, Windows settings panel, or terminal settings, then restart the engine.
  - For direct engine invocation, set `QWENOX_KV_TYPE=bf16|fp16|q8|nvfp4` (`f16`/`fp32`/`q8_0`/`fp4` spellings are also accepted).
- **MTP draft head (`MTP_KV_TYPE` / `QWENOX_MTP_KV_TYPE`)**: `bf16` by default, decoupled from the trunk `KV_TYPE`.
  - Covers only 1 QSA layer with no transposed-V twin (~`2.00 GiB` for `bf16`/`fp16` or ~`1.01 GiB` for `q8` at a 1M-token pool), allowing the trunk to use `nvfp4`/`q8` for memory savings without degrading draft-head KV precision.
  - Set `MTP_KV_TYPE=bf16|fp16|q8` in `service.conf` or in the web launcher (next to the MTP toggle under Inference options) and terminal settings (unused when MTP is disabled).
  - For direct engine invocation, `QWENOX_MTP_KV_TYPE` also accepts `bf16`/`fp16`/`f16`/`fp32`/`f32`/`q8`/`q8_0`/`nvfp4`/`fp4`.

## Common semantics

- When MTP ingests a prompt or an accepted prefix in a batch, it stores K and V in the draft cache format after index selection. KV-only ingest can skip queries and attention outputs. See [MTP self-checks](MTP_EN.md#offline-reproduction-and-self-check).
- K and V rows are rounded directly from FP32 with round-to-nearest-even at
  store time. Decode expands them back to FP32 in the split attention
  kernel.
- Paging, scrambled physical pages, shared-prefix copy-on-write, dynamic
  graph bases, the standalone MTP layer, and SSD snapshot payloads preserve
  each layer's native encoding bytes (trunk and MTP share the same physical
  page table `ptab` while allocating separate storage per precision).
  Snapshot format tags and schema fingerprints isolate encodings (BF16 tag 2,
  FP32 tag 4, Q8 tag 8, FP16 tag 16, NVFP4 tag 32): equal row sizes never
  authorize reuse, and trunk snapshots of different encodings cannot be
  restored into one another. Checkpoint headers additionally record `mtp_kvb`
  (0 in legacy files defaults to trunk `kvb`); when only `MTP_KV_TYPE` changes,
  trunk snapshots still restore intact while skipping the mismatched MTP tail.
- The sparse indexer and GDN states keep their own storage precisions
  regardless of the KV choice. By default the indexer uses `q8_128` 8-bit
  quantization (symmetric INT8 per 128-dim block plus one FP32 scale,
  `132 B/block`). Decode uses 8-lane `uint4` + `sudot4` scoring and can prune long sequences exactly using 16-block group maxima (`tmax16`).
  Large single-sequence prefill batches use tiled `iu8` WMMA scoring. The 2048 budget uses FP16 scores and `k_index_select_tmax` to select 512 blocks.
  The 4096 budget keeps FP32 scores and uses radix or two-pass selection for 1024 blocks, resolving ties by smaller block ID.
  Both include incomplete four-token tails. Sparse selection starts at zero-based position 2051 or 4099 respectively.
  Verify and small batches use `k_index_scores_vg_q8`. SSD snapshots separate the two budgets and isolate `q8_128`
  (`has_ik=2`) from FP32/FP16 indexer snapshots (`has_ik=1`) so they cannot be
  restored into one another. Setting `QWENOX_INDEX_Q8=0` falls back to the
  FP32/FP16 indexer (`QWENOX_INDEX_F16=0` or `QWENOX_INDEX_FAST=0` disables the
  respective FP16/fast stages).
- BF16 and FP16 allocate the full-context transposed V cache (BTV) with WMMA
  sparse prefill enabled by default. At 4096 the default is per-query attention. Set `QWENOX_QSA_UNION=1` to allow a different floating-point reduction order and use the grouping and zone rules below. The 2048 budget enables these rules by default.
  With grouping enabled, `QWENOX_QSA_ZONE=0` keeps the union path at all lengths. Value `2` forces the zone path for eligible batches (at least 64 sparse queries, two KV heads, 8 or 12 query heads per KV head, available scratch and no verification snapshot). Keep this setting fixed when using SSD snapshots because the fingerprint does not distinguish zone widths or thresholds.
  Within a single 32 MiB MALL zone (`<= 32K`
  tokens by default) sparse prefill uses query-group block union (four queries by default, with eight-query union controlled by `QWENOX_QSA_UNION8` for the 2048 budget when `hq/hkv == 8`), and above 32K context (`nb_max > 8192` blocks by default)
  it uses `QWENOX_QSA_ZONE` (default `b_zone = 4096` blocks = 16 MiB per KV head,
  leaving half of MALL for Q and output traffic) for MALL-pinned zone-split reduction with in-place FP32 online-softmax
  accumulation. The 4096 budget uses a single query per block. For the 2048 budget when `hq/hkv == 8`, the zone path defaults to the 2-query-per-block
  zoned union kernel `k_qsa_wmma_zone_u2` (~9 KiB LDS, filling all 16 WMMA M-rows
  and merging two sorted block lists on-chip; `QWENOX_QSA_ZONE_U2=0` falls back
  to single-query `k_qsa_wmma_zone`) (`QWENOX_QSA_WMMA=0`, `QWENOX_QSA_UNION=0`,
  `QWENOX_QSA_UNION8=0`, and `QWENOX_QSA_ZONE=0` disable the respective paths;
  `QWENOX_QSA_ZONE>=512` sets the zone width in blocks). When `q_proj` outputs
  BF16, both non-zone and final-zone paths fuse the output sigmoid gate and BF16
  conversion directly into the WMMA attention epilogue (`QWENOX_QSA_GATE_FUSE=0`
  disables this fusion and falls back to the standalone gate kernel). Both Q8 and NVFP4 keep
  row-major K/V without a full-context transposed twin and expand one layer at
  a time into a BF16 K + transposed V scratch workspace to share the same path
  for ordinary prefill chunks.
- Cache-array sizes at 262144 pooled tokens, 12 trunk layers plus MTP
  (excluding guard pages and the indexer): BF16 or FP16 + transposed V
  ≈ 9.50 GiB; row-major alone ≈ 6.50 GiB; Q8 row-major ≈ 3.45 GiB; NVFP4
  row-major ≈ 2.03 GiB (Q8 and NVFP4 also allocate ≈ 0.50 GiB single-layer
  expand scratch). (For 10-trunk + 1-MTP Qwen4-35B-A3B at 262144 pooled tokens:
  Q8 ≈ 2.97 GiB, NVFP4 ≈ 1.75 GiB.) These are cache sizes, not estimates of
  total engine memory or performance.

## BF16 (default)

Each 512-element K or V row occupies 1024 bytes. The default sparse prefill
and verify path uses native BF16 WMMA for QK and PV with FP32 accumulation
and softmax; the transposed V twin (BTV) feeds the WMMA V gathers. The
WMMA sparse path is always on; the
scalar `QWENOX_QSA_LOOP` and `QWENOX_QSA_DENSE` fallbacks remain available.

## FP16

K and V are stored as IEEE binary16. FP16 has a finer mantissa and a
narrower range than BF16 (maximum finite magnitude 65504); it is not a
lossless encoding of arbitrary FP32 values. Row size is 1024 bytes, the
same as BF16.

Dense and sparse prefill/verify use native FP16 WMMA for QK and PV, with
FP32 accumulation and softmax. Q and softmax probabilities are rounded to
FP16 for WMMA. Without WMMA, attention uses FP32 arithmetic over expanded
FP16 values. The scalar `QWENOX_QSA_LOOP` fallback also supports FP16.

## Q8 (experimental)

K and V are stored in symmetric INT8 groups of 32 consecutive dimensions,
with one independent FP16 scale per group. A group occupies 34 bytes; one
512-element row occupies 544 bytes instead of 1024. No scale is shared
across tokens, so appends and speculative rollbacks do not requantize
accepted history.

Ordinary prefill chunks (`P >= 256` by default, tunable via
`QWENOX_Q8_PREFILL_MIN`) expand each layer's K/V into the single-layer BF16 K
and transposed V scratch workspace to run WMMA and block-union attention;
small chunks and verify expand fragments to BF16 inside row-major WMMA
attention; decode expands values to FP32 in the split attention kernel.

## NVFP4 (experimental)

K and V are stored in groups of 16 consecutive dimensions using the E2M1
non-uniform floating-point codebook `{0, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0}`
with strict IEEE ties-to-even rounding and one independent FP16 block scale per
group (`amax / 6.0`, clamped to `[0x1p-24, 65504]`). Each group occupies 10 bytes
(2B scale + 8B packed nibbles); one 512-element row occupies 320 bytes
(64B-aligned). No scale is shared across tokens, so appends and speculative
rollbacks do not requantize accepted history.

Ordinary prefill chunks (`P >= 256` by default, sharing `QWENOX_Q8_PREFILL_MIN`)
expand each layer via `k_nvfp4_prefill_expand` into the single-layer BF16 K and
transposed V scratch workspace to reuse WMMA, block-union, and `QWENOX_QSA_ZONE`;
small chunks and verify decode fragments to BF16 in-register via
`qw_ld16(KvNvfp4View)` without LUT reads (16 dims = 1 complete `KvNvfp4Block`);
decode fuses writes in `k_qsa_prep_p1<4>` and decodes in-register to FP32 inside
split attention. SSD snapshots use format tag `32` (320 B/row) with a dedicated
schema fingerprint, strictly isolated from BF16/FP16/Q8/FP32 snapshots.

## Testing

`bash build_win.sh test` (or `bash build.sh test` on Linux) includes
per-precision regressions covering IEEE encodings and RNE ties-to-even,
CPU quantization references, scalar/batch identity, untouched rows,
reversed pages and page seams, captured-store replay, dense/sparse decode
against explicitly expanded FP32 caches, native WMMA against CPU attention
references, paged/contiguous identity, and verify future-row masking
including poisoned NaNs. These check implementation correctness, not model
quality.

The Linux host harness tests saving, restart indexing and restore for both 16-bit formats and checks that QSA budgets and the two 4096 attention modes have different fingerprints. It needs Bash, g++, ASan and UBSan. No model or GPU is required. Use dedicated temporary directories because the script clears each path and its `.index` sibling. Both commands must exit 0 and print `KVSNAP HOST TEST: PASS`. Clean up the test directories, their `.index` siblings and the build and log files created by the run in `/tmp/kvsnap-host-build`.

```bash
bash tools/kv/kvsnap_host/run.sh . /tmp/kvsnap-bf16-test bf16
bash tools/kv/kvsnap_host/run.sh . /tmp/kvsnap-fp16-test fp16
```

## Validation status

FP16/BF16 on the target gfx1151, 2026-11-18: the full kernel suite passed
(13 FP16 + 14 Q8 checks), real-model HGN v2 + ngram + MTP snapshot
save/restart/restore passed at 2051/8192/32768 tokens for both precisions,
cross-precision snapshot rejection and tag defense behaved correctly
(drivers: `tools/kv/kv16_e2e.py` and `tools/mtp/kv16_mtp_guard.py`).

Q8 functional validation on the same date passed engine/API builds, the
kernel suite (all ten Q8 checks), real-model generation across the first
sparse boundary with contiguous and scrambled paged KV, MTP captured verify
graphs with rollback, two concurrent requests, and SSD save/restart/restore
with matching continuation tokens including MTP state and partial-page COW.

These checks establish implementation and snapshot correctness for the
tested configurations. They do not require the precisions to generate
identical tokens. KLD/perplexity, contexts beyond 32K, wider concurrency
and performance tuning remain separate evaluations before changing the
BF16 default; Q8 in particular is a functional implementation pending
quality evaluation. Model weights are unaffected.

`q8_128` sparse indexer on target gfx1151 (TheRock 10.1 / HIP 7.16, Qwen4-35B-A3B HGN ht4 + ngram + MTP Q8_0), 2026-12-08:

- Kernel regressions: `index_q8_quant_gather` and all four `index_q8_wmma32_tmax` cases (including `nb=16384` and ties) passed (`qbad=0`, `kbad=0`, `p1bad=0`, `selbad=0`, `exact=1`).
- Quality and determinism: 8K sparse KLD (`kld-ctx 8192`, 4 chunks, 16,380 sparse positions vs FP32 indexer reference) measured `mean_kld=0.048827`, `p999_kld=5.3903`, `ppl_q=7.1421` (FP16 indexer control: `mean_kld=0.047638`, `p999_kld=6.2868`, `ppl_q=7.1895`); 40K (`QWENOX_KV_PAGED=1`, `QWENOX_QSA_ZONE=1`) AR vs MTP-4 greedy outputs matched token-for-token across 3 offsets; 5120-token SSD `kvsnap` save/cold-restart/restore (with MTP) matched RAM continuation 24/24 tokens bit-for-bit, and `QWENOX_INDEX_Q8=0` rejected the `has_ik=2` snapshot cleanly.
- Long-context throughput and power (`tools/power/power_guard.py --abort-on-violation`): 131K MTP-4 (paged BF16 KV) decode reached `71.1 tok/s` (vs `66.3 tok/s` FP16 indexer, +7.2%) with PPT `avg=107.5 W / max=112.1 W` (diagnostic only) and `0.046 GiB` indexer VRAM; 262K AR (paged Q8 KV) decode reached `68.6 tok/s` (vs `62.3 tok/s` FP16 indexer, +10.1%) with PPT `max=115.1 W` (diagnostic only) and `0.090 GiB` indexer VRAM.

`nvfp4` KV on target gfx1151 (TheRock 10.1 / HIP 7.16, Qwen4-35B-A3B HGN ht4 + ngram + MTP Q8_0), 2026-12-08:

- Kernel regressions: all 16 checks in `tools/kv/kv_nvfp4_test.inc` (E2M1 RNE codec midpoints, paged CPU reference, batch vs step, `k_qsa_prep_p1<4>` vs `k_store_kv_nvfp4`, `k_nvfp4_prefill_expand` + union/ragged references, dense/sparse decode and WMMA, NaN-scale future-row masking) passed (`0` or `3.7e-9` error).
- Quality, determinism, and snapshots: 8K sparse KLD (`kld-ctx 8192`, 4 chunks = 16,380 sparse positions vs BF16 KV reference) measured `mean_kld=0.0962`, `median_kld=0.0053`, `same_top=91.70%`, `ppl_q=7.2049` (BF16 ref `7.1178`, Q8 control `mean_kld=0.0501`, `ppl_q=7.1516`); 8K `AR(pg=1) == AR(pg=2 scrambled) == MTP-4(pg=2)` and 40K (`QWENOX_QSA_ZONE=1`) `AR == MTP-4` matched 32/32 tokens bit-for-bit; 5120-token SSD `kvsnap` (`kvb=32`, with MTP, `99 MB` on disk) restored in `0.03 s` after cold restart matching RAM continuation 24/24 tokens, and `q8` mode cleanly rejected the `kvb=32` snapshot.
- Long-context throughput and power (`tools/power/power_guard.py --abort-on-violation`, `QWENOX_KV_PAGED=1`, `QWENOX_QSA_ZONE=1`): 131K MTP-4 K+V VRAM was `0.888 GiB` (+`0.258 GiB` expand scratch, vs `1.509 GiB` for Q8), prefill `3183.4 -> 3012.2 tok/s`, decode `68.8 tok/s` (vs `70.5` BF16 / `70.4` Q8), PPT `avg=109.8 W / max=116.0 W` (diagnostic only); 262K MTP-4 K+V VRAM was `1.747 GiB` (+`0.508 GiB` expand scratch), chunk 8 prefill `2793.2 tok/s`, decode `67.6 tok/s`, PPT `max=116.0 W` (diagnostic only).
