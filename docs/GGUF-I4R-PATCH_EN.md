# GGUF → i4r Expert Patch

Keeps the GGUF text backbone unchanged and converts only the routed experts
into an i4r patch, so prefill can run on `v_wmma_i32_16x16x16_iu4`
(`QWENOX_MOE_A4`).

## Tools

- `tools/gguf/gguf_expert_rows.cpp` — reuses `src/engine/gguf.h:dequant_row`
  to dump `blk.N.ffn_{gate,up,down}_exps` as f32, per expert per row.
- `tools/gguf/gguf_i4r_patch.py` — 64 experts per block, auto-detects trunk layer count, `E`, `d`, `mid` from GGUF (e.g., 48L/512E `[1280,2560]` for 3.8 and 40L/256E `[1024,2048]` for 35B), fuses gate+up, encodes i4r with H128 rotation + per-128 scale, and writes the hgn payload as `[all codes][all scales]`.
- `tools/gguf/bench_i4r_patch.py` — prefill/decode comparison harness for
  pure GGUF vs A4=0/2/3.

The Python script compiles the helper automatically when it is missing:

```bash
g++ -O2 -std=c++17 -Isrc/engine tools/gguf/gguf_expert_rows.cpp -o tools/gguf/gguf_expert_rows
```

## Conversion

```bash
OMP_NUM_THREADS=1 PYTHONPATH=/path/to/pylib \
python3 tools/gguf/gguf_i4r_patch.py \
  --gguf models/<shard1>.gguf \
  --sidecar-src /path/to/reference-v2.hgn \
  --out /path/to/i4r-expert-patch.hgn \
  --workers 12
```

- **Purpose and inputs**: auto-detects trunk layer count (excluding any trailing embedded MTP block), expert count and dimensions from `--gguf`, and converts all routed experts into a complete i4r patch (supports both 3.8 48L/512E/topk=10 and 35B 40L/256E/topk=8). `--sidecar-src` is optional: pass a reference v2 HGN to reuse its `su/svh` sidecars, or omit it to synthesize deterministic `±1` Rademacher sidecars via `--sidecar-seed`. All i4r weights come from `--gguf`; a Q8/BF16 GGUF can produce a higher-quality patch that runs with a quantized GGUF backbone of the same architecture.
- **Dependencies**: Python 3, NumPy, a C++17 compiler (`--cxx`, default `g++`), and enough disk space for the output. Gate/up conversion needs about 2–4 GiB RAM per worker; choose the worker count to fit available memory.
- **`OMP_NUM_THREADS=1` is required**: otherwise the BLAS threads contend
  with each other and the run slows down noticeably.
- Each i4r weight uses a 4-bit code plus one f16 scale per 128 weights, or
  4.125 bits/weight in total. Source precision, worker count and `MOE_A4` do not
  change the patch size.
- Full patch sizes: 62,286,136,448 B (58.008 GiB) for 3.8 (48L × 512E); 16,609,932,928 B (15.469 GiB) for 35B (40L × 256E).
- **Pass criteria**: exit status is zero and the final `done:` byte count equals the
  full size above. Rel-L2 is a conversion diagnostic, not a model-quality test.
- **Artifacts and failure cleanup**: the converter preallocates and writes `--out`
  directly. Never run an incomplete output after failure or interruption; delete it
  before retrying. Input GGUF and sidecar sources are always read-only.
- Quantized-GGUF source measurement: 12 workers / 679 s, rel-L2 mean 0.09690,
  max 0.09718.
- BF16-source measurement (gfx1151): 8 workers / 1272 s, rel-L2
  mean 0.09689, max 0.09720; the output is also 62,286,136,448 B.

## Qwenox-specific GGUF with embedded i4r

`tools/gguf/gguf_i4r_embed.py` embeds a complete patch into a new Qwenox-specific
GGUF, replacing the original routed-expert tensors so no external patch is needed:

```bash
python3 tools/gguf/gguf_i4r_embed.py \
  --gguf models/<shard1>.gguf \
  --patch /path/to/i4r-expert-patch.hgn \
  --out /path/to/model-i4r.gguf
```

The input can be the first shard of a multi-shard GGUF; output is one merged file.
The source GGUF and patch are read-only, and non-expert tensor bytes are preserved.
Output is written to `<out>.partial` and atomically renamed after success. Existing
output or `.partial` files are never overwritten, and the output name must not look
like one shard of a multi-file model. `--dry-run` reports tensor and metadata counts
and the exact output size without writing a file.

The format uses three uint32 metadata keys: `qwenox.i4r.version=1`,
`qwenox.i4r.layers` and `qwenox.i4r.experts`. I4R weights use custom GGUF tensor
type 256 with dimensions `[K,O,E]` in GGUF order. Their payload remains the HGN
i4r `[all codes][all scales]` layout; sidecars use F16 tensors. The loader exposes
these as existing HGN dtype 23/2 views, sharing the arena, MoE, WMMA and control-vector
paths. This is a Qwenox extension, not a standard quantized model for llama.cpp.

Set `GGUF_FILE` to the new file and keep `GGUF_I4R_PATCH=""`; no second positional
model argument is used. Combining embedded experts with an external patch is
rejected. A standalone GGUF MTP sidecar (`GGUF_MTP_FILE` / `QWENOX_GGUF_MTP`,
e.g. `mtp-*.gguf`) can be paired with it in the standard way: trunk experts run
on embedded i4r while MTP draft experts run from the GGUF sidecar. Set
`GGUF_MTP_FILE=""` or `QWENOX_GGUF_MTP=none` to disable MTP. `MOE_A4` semantics
are unchanged.

### Real IQ4-model validation

Validation used a Ryzen AI MAX+ 395, Radeon 8060S (gfx1151),
Linux, TheRock 10.1.0 and Python 3.13 / NumPy 2.5.3. A four-shard UD-IQ4_XS model
was converted in 682 s, with rel-L2 mean 0.09690 and max 0.09718. The embedded
single-file GGUF is 95,573,589,376 B (89.010 GiB), with 1368 tensors and 67
metadata values.

With the same input and A4=0, the original IQ4 GGUF plus external patch and the
embedded GGUF each wrote `--kld-save` logits. The files are byte-identical, with
SHA-256 `c2237dcf362e0e8bc10cb6d563f06cc511f39a51fd702f8f10cf21a6289676ef`
and PPL 38.256525. The embedded loader reports 96 i4r experts and 192 sidecars.

The same embedded file generated successfully with A4=3 and a project control
vector on layers 4..44. CVEC probes at layer 20 passed for both prefills. With the
probe disabled, decode-graph capture and generation also succeeded.

Paired with `mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf` (Q4_K gate/up, Q8_0 down,
1.71 GiB) under A4=3, Q8 KV and a 256-token prompt, MTP speculation passed:
256-token greedy `--spec-gen` (`--gamma 0`) reached 46.4 tok/s (86 rounds,
commit/round=2.98, depth acc `1:0.872 2:0.878 3:0.816 4:0.808`), with `P=2`
verify `segsum` 43.4 ms and `P=256` prefill `segsum` 407.4 ms; sampling
speculation (`QWENOX_SPEC_SAMPLE=1.0,20,0.95,42`) reached 45.3 tok/s (99 rounds,
commit/round=2.59); 512-token A4=0 PPL is 57.1892692925. Real-model validation
currently covers only this Linux / gfx1151 environment; Windows has not been
tested.

### Format and loader regression

- **Purpose**: verify payload preservation, read-only inputs and mapping of embedded
  experts into the existing i4r runtime.
- **Scenarios**: a toy IQ4-source GGUF, metadata arrays, original-expert removal,
  non-expert preservation, HGN/GGUF dimension conversion, sidecar type/size,
  deterministic regeneration, existing-output rejection and duplicate-embedding/
  external-patch conflicts. Real-model validation covers generation and control-vector
  execution.
- **Dependencies**: Python 3 standard library and a C++17 compiler; no GPU or real
  model is needed.
- **Run**: from the repository root on Linux, run
  `python3 tools/gguf/gguf_i4r_embed_test.py --cxx g++`; on Windows, run in Git Bash:
  `python tools/gguf/gguf_i4r_embed_test.py --cxx /c/therock-dist-windows-gfx1151-10.1.0/lib/llvm/bin/clang++.exe`.
  `bash build.sh test` / `bash build_win.sh test` also include it.
- **Pass criteria**: both processes return zero and print `GGUF I4R LOADER TEST: PASS`
  and `GGUF I4R EMBED TEST: PASS`.
- **Artifacts and cleanup**: synthetic inputs, output and the test binary live under
  `build/tmp/gguf_i4r_embed_*` and are deleted on exit; model directories are untouched.

## Running

```bash
GGUF=models/<shard1>.gguf
PATCH=/path/to/i4r-expert-patch.hgn
QWENOX_GGUF="$GGUF" \
QWENOX_GGUF_DENSE=1 \
QWENOX_GGUF_EXPERTS=0 \
QWENOX_MOE_A4=3 \
qwenox "$GGUF" "$PATCH" --tokens ... --gen 1
```

- `QWENOX_GGUF_EXPERTS=0` is the key: experts are read from the hgn patch
  instead of the GGUF; dense/router/shared-expert weights still come from
  the GGUF.
- `QWENOX_MOE_A4`: 0 = swap in i4r only, no activation quantization;
  1 = gate/up; 2 = down; 3 = both. A4 applies to prefill only.
- The patch must cover all 48 layers and provide both gate/up and down;
  per-layer mixing is not supported.

## Launcher configuration (start_gguf.sh)

Add to the GGUF section of `service.conf`:

```bash
GGUF_I4R_PATCH="$MODEL_DIR/qwen38-swift-i4r-expert-patch.hgn"
MOE_A4=3                 # 2 = quality/speed trade-off, 3 = maximum prefill
MEMORY_CAP_GB=100        # patch experts pin 58 GiB; the default 86 may not be enough
MIN_AVAILABLE_GB=110     # adjust to the machine's actual memory
```

When the patch is enabled, `GGUF_MTP_FILE` can still point to a standalone GGUF
MTP sidecar (or be set to `""` to disable MTP): trunk experts come from the
patch while the MTP draft head comes from the GGUF sidecar.

`start_gguf.sh` automatically:

- validates that the patch is an existing `.hgn` file (empty = no patch);
- passes the patch to the engine as the second positional argument:
  `MODEL_ARGS=("$GGUF_FILE" "$GGUF_I4R_PATCH")`;
- exports `QWENOX_GGUF_EXPERTS=0`;
- exports `QWENOX_MOE_A4` via `serve_common.sh` when `MOE_A4` is non-zero;
- prints a warning when the patch is enabled but `MOE_A4=0` or
  `MEMORY_CAP_GB<100`.

`bash start_gguf.sh --check` should show:

```text
i4r 专家补丁：.../qwen38-swift-i4r-expert-patch.hgn（QWENOX_GGUF_EXPERTS=0，MOE_A4=3）
ENV QWENOX_GGUF_EXPERTS=0
ENV QWENOX_MOE_A4=3
CMD .../qwenox-engine ...-00001-of-00002.gguf ...-i4r-expert-patch.hgn --serve ...
```

Measured startup log (`MAX_CONTEXT=262144`, 4 streams, patch enabled):
`registered mmap 58.01`, `process RSS 63.98 GiB`,
`gpu-accessible committed 82.10 GiB`; `MEMORY_CAP_GB=110` starts fine, the
default 86 is not recommended.

### Conversion source and weight error

The controlled comparison used a Ryzen AI MAX+ 395, Radeon 8060S
(gfx1151), Linux and TheRock 10.1.0. llama.cpp 0.4.0-dev generated the BF16
baseline from `Qwen3.8-Flash-Next-BF16.gguf`; the BF16-derived patch used the same
file. All three candidates used the same Swift quantized GGUF backbone, BF16 KV and
A4=0. The 8×512 KLD run covers 2040 positions. The pure-GGUF candidate used no patch.

| Expert source | Mean KLD | 99.9% KLD | Same top p | PPL(Q) |
|---|---:|---:|---:|---:|
| Pure quantized GGUF | 0.217587 ± 0.012636 | 4.835950 | 90.294% | 1.830781 |
| Quantized GGUF → i4r patch | 0.271951 ± 0.015522 | 5.340174 | 89.265% | 1.872220 |
| BF16 GGUF → i4r patch | **0.123617 ± 0.007754** | **3.176421** | **92.255%** | **1.750752** |

The baseline has PPL(base) 1.754368. The BF16-derived patch reduces Mean KLD by
about 54.5% versus the quantized-source patch and by 43.2% versus pure quantized
GGUF. Its PPL is close to the BF16 baseline, but this does not establish
superiority to BF16. KLD remains clearly non-zero, so BF16-source conversion is
not lossless.

The weight round-trip check covered selected experts in layers 0, 23 and 47, for
14,745,600 BF16 weights in total. Only 12 values were bit-identical after
rotation, i4r encoding, decoding and inverse rotation; aggregate rel-L2 was
0.0968829. Rotation/inverse rotation alone had maximum absolute error around
`1.19e-7`, while the sampled full i4r round trip reached about `0.00836`. Int4
quantization is therefore the dominant error source.

BF16 and quantized sources have almost identical rel-L2 but very different KLD.
Rel-L2 is a conversion diagnostic only, not a substitute for KLD, PPL or
target-task evaluation.

### A4 activation-mode cost

The following table uses a quantized-GGUF-source patch and reports 8×512 KLD and
qsa 2048 PPL. Its baseline file and runtime configuration differ from the table
above; do not compute increments across the two tables.

| Config | Mean KLD | PPL (qsa 2048) |
|---|---:|---:|
| pure GGUF | 0.221430 | 15.1930 |
| A4=2 | 0.281927 | 15.2020 (+0.06%) |
| A4=3 | 0.290159 | 15.9580 (+5.03%) |

For these quantized-source weights, conversion itself contributes most of the
KLD increase (A4=0 already adds +0.048); A4=3 is the sharpest speed/quality
trade-off. Both the source and A4 comparisons above use 8 chunks. Run the full
64-chunk KLD and target-task evaluations before choosing default sources or modes.

## Limitations

- The patch itself contains no `mtp.*`; when MTP is needed, attach a standalone
  GGUF MTP sidecar via `GGUF_MTP_FILE` / `QWENOX_GGUF_MTP` (or include the 31
  `mtp.*` tensors from a v2 hgn).
- `gg_on()` is a global switch — you cannot patch only some layers;
  per-layer mixing would require engine changes.
- On Linux the patch experts are read directly via `hipHostRegister`; on
  Windows they are copied into the device arena.
- Disk: GGUF 77.98 GiB + patch 58.01 GiB.

---

## GGUF → ht4r Expert Patch (Trellis-4, `dtype=26`)

`ht4r` is Qwenox's native 4.00 bpw trellis-coded vector-quantization patch format based on the public QTIP (*Quantization with Trellises and Incoherence Processing*, Apache 2.0) algorithm, supporting both 3D routed experts and 2D dense / `lm_head` weights alongside `i4r` (`dtype=23`). Compared with `i4r`'s scalar uniform 4-bit (4.125 bpw), `ht4r` uses 128×128 Sylvester Hadamard rotation, per-expert / 1D `.suh/.svh` sidecars, a 14-bit trellis window (`L=14`, 1024-state exact circular GPU Viterbi), and Qwenox's own 16-bit hash multipliers (`0x6ef9` / `0x690d`) for higher weight fidelity in a smaller footprint.

### Tool and Build

- **Path**: `tools/gguf/gguf_ht4_patch.hip`
- **Purpose**: Dequantizes GGUF routed experts and/or 2D dense matrices (GDN, QSA incl. `index_qk_proj`, SharedExp) and `lm_head`, encoding them on a `gfx1151` GPU into an external `ht4r` (`dtype=26`) `.hgn` patch, with optional round-trip SQNR/rel-L2 verification via `--verify`.
- **Scope**: Supports `--mode experts|dense|full|mtp` (default `experts`, `--no-lm-head` skips `lm_head`, `mtp` converts embedded MTP layer routed experts), auto-detecting `qwen4exp` trunk layers, expert counts, GDN value-head permutation, and dimensions (output/input dims must be multiples of 128).
- **Prerequisites**: Available `gfx1151` GPU, ROCm/TheRock 10.1.0 `hipcc` with OpenMP and `rocBLAS`, input GGUF weights, and ~1–56 GiB free disk space depending on mode and model size.

Build and run from the repository root:

```bash
hipcc -O3 -Werror -fopenmp -std=c++17 --offload-arch=gfx1151 \
  -Isrc/engine -Isrc tools/gguf/gguf_ht4_patch.hip -lrocblas -o build/gguf_ht4_patch

# Collect multi-domain full-K Hessians (recommend >=256 chunks x 512 mixing EN/CN/code/chat+tool corpora, strictly disjoint from eval sets; use Q8 source with QWENOX_LT_BF16=0 so all 161 matrices are captured)
QWENOX_HESSIAN_OUT=models/<model>-hessian.hgn QWENOX_LT_BF16=0 \
  build/qwenox-engine models/<q8-shard1>.gguf --tokens-file <cal_multidomain.ids> --kld-save /dev/null --kld-ctx 512 --kld-chunks 256

# Routed experts patch (--mode experts, default; supports --hessian layer-shared mlp_in full-K LDLQ, --imatrix per-expert down_proj Block-16 LDLQ, and damped --refine-sv closed-form row-scale refinement clamped to [0.80, 1.25])
build/gguf_ht4_patch \
  --gguf models/<bf16-shard1>.gguf \
  --out models/<model>-ht4r-patch.hgn \
  --mode experts --hessian models/<model>-hessian.hgn \
  --imatrix models/<model>-imatrix.gguf --imatrix-damp 0.05 --refine-sv

# Standalone 2D dense + lm_head patch (full-K Block-16 LDLQ with adaptive damping, damped --refine-sv, and --imatrix fallback including attn_qkv_gate.weight.in_sum2 for split GDN tensors)
build/gguf_ht4_patch \
  --gguf models/<bf16-shard1>.gguf \
  --out models/<model>-ht4r-dense.hgn \
  --mode dense --hessian models/<model>-hessian.hgn \
  --imatrix models/<model>-imatrix.gguf --imatrix-damp 0.05 --refine-sv --verify
```

- **Acceptance criteria**: Exit code `0`, final `done: <path> (<bytes>, <GiB>)` line; with `--verify` on uncalibrated Q8/BF16 sources, round-trip SQNR ≥ 22.0 dB for routed experts and GDN/QSA/SharedExp (`lm_head` ≥ 21.5 dB); with Hessian/imatrix LDLQ enabled, weight-domain SQNR is ~19.8–21.5 dB as error shifts to low-energy activation directions, substantially lowering KLD.
- **Artifacts and cleanup**: Writes to `<out>.partial` and atomically renames to `<out>` on completion; input GGUF is read-only. Delete smoke-test outputs after verification; retain full `.hgn` patches in the model directory for reuse.

### Runtime Usage

Two loading modes are supported:

1. **Single-file embedded GGUF (recommended; pass the `.gguf` directly to the engine/launcher with no extra flags)**:
   Use `tools/gguf/gguf_ht4r_embed.py` to embed one or more `.hgn` patches (3D experts, 2D dense + `lm_head`, and optional `--mode mtp` embedded MTP experts) into a base GGUF, dropping replaced source tensors and merging shards into one Qwenox-specific GGUF v3 file (custom tensor type `QWENOX_HT4R = 257`, metadata `qwenox.ht4r.{version,layers,experts,dense,mtp}`; not compatible with stock `llama.cpp`):
   - **Purpose**: Verify multi-shard/single-file GGUF merging, replaced-tensor stripping, custom type `257` + `F16` sidecar reversed dimensions, and byte-exact payload preservation.
   - **Scenarios**: `tools/gguf/gguf_ht4r_embed_test.py` covers multi-shard GGUF + 3D experts + 2D dense/`lm_head` packing; run whenever modifying the embedder or `gguf_map::build_ht4r`.
   - **Prerequisites**: Python 3 standard library (no GPU needed for packing); source GGUF (or its first shard), `ht4r` `.hgn` patch(es), and free disk space for the merged output.
   - **Commands**:
     ```bash
     # Regression test
     python3 tools/gguf/gguf_ht4r_embed_test.py

     # Build standalone single-file GGUF (--patch is repeatable; add --dry-run to inspect size first)
     python3 tools/gguf/gguf_ht4r_embed.py \
       --gguf models/<shard1>.gguf \
       --patch models/<model>-ht4r-patch.hgn \
       --patch models/<model>-ht4r-dense.hgn \
       --out models/<model>-HT4R.gguf
     ```
   - **Acceptance criteria**: Test exits `0` with `PASS: gguf_ht4r_embed_test`; embedder exits `0` with `done: <out> <bytes> B`, and loading `<out>` in `qwenox-engine` logs `gguf ht4r: embedded weights and rotation sidecars`.
   - **Artifacts and cleanup**: Writes to `<out>.partial` and atomically renames to `<out>`, keeping all inputs read-only; the unit test uses a temporary directory and cleans up automatically.

2. **External `.hgn` overlay**:
   Set `QWENOX_GGUF_EXPERTS=0` and pass one or more `ht4r` patches as positional arguments (e.g. both the experts patch and dense patch). `gguf_dense_apply` preserves any `dtype=26` tensors already loaded from overlays.

Both modes share the same zero-copy `dtype=26` views and execution paths; the same 3D trellis MoE kernels also natively support Halogen v2 `dtype=16` and 0.22+ `dtype=27` 3D routed experts (`L4` 4.0 bpw / `L3` 3.0 bpw `ht43`, with `g`-group interleaved `[gate_g, up_g]` `gate_up_proj`, auto-detected from tensor payload size; `d=2560` and `d=2048` `dtype=7` `q8g64` Hyper-Connection weights natively use lossless P=1 3-launch HC fusion with folded parallel shared-expert epilogue writeback, and `d=2560` additionally supports `P<=8` 2-launch WMMA verify HC fusion):
- 3D routed experts: on P=1 decode, `ht4r` (Mode 0) runs rotated-domain fused `gate+up+SiLU*up+dn.suh+FWHT128` `k_ht43_moe_gu_mid` (`QWENOX_HT4R_GU_MID=0` falls back to the two-launch path) + loop-barrier-free `k_ht4r_moe_dn`, while Halogen `ht4/ht3` (Mode 1..4) defaults to 256-thread FP16 `fdot2` coalesced `uint4 -> LDS` prefetched `k_ht43_moe_gu_mid_h` + double-buffered LDS `k_ht4r_moe_dn_h` (`QWENOX_HT4R_P1_F16=0` falls back to FP32), paired with the parallel shared-expert stream and `k_hcf_wn_bf16` / `k_hcf_wn_q8g64` MoE epilogue fusion (`QWENOX_HCF_MOE_POST=0` to disable); `P = 2..48` verify and concurrent rendezvous run expert-grouped deduplicated kernels (for Halogen `ht4/ht3` with `P*k <= 512`, single-block `k_moe_group2`/`k_moe_group` + single-pass `TM=5` FP16 `fdot2` 256-thread `uint4 -> LDS` prefetched `k_ht43_moe_gu_mid_g2_h` / double-buffered LDS `k_ht4r_moe_dn_g2_h` + `k_ht4r_reduce_slot_f32`, with `QWENOX_HT4R_G2_F16=0` falling back to FP32 `g2`; otherwise `k_ht4r_moe_gu_grp` / `k_ht4r_mid_rot_grp` / `k_ht4r_moe_dn_grp` + deterministic `k_ht4r_reduce_f32`, both with parallel shared-expert stream, `QWENOX_HT4R_GRP=0` to disable); prefill (`P > 16`) runs hybrid `BN=128/64` bucketed FP16 WMMA: unified single-pass double-buffered XOR-swizzled 2×NPT register-tiled `k_ht4r_wmma_gu_mid` (fusing `gate+up+SiLU*up+dn.suh+FWHT128` and eliminating the `guv16` DRAM round-trip and `k_ht4r_mid_rot_h`), dual-block `BM=256` `k_ht4r_wmma_dn256m` when `d % 256 == 0` (falling back to `k_ht4r_wmma_dn` otherwise), and adaptive-block-size shared-expert/HC-writeback fused `k_ht4r_reduce_f16` (with VALU-only DPP/`permlane16`/`permlanex16` `hv2::fwht128` on `gfx1151`, coalesced vectorized `k_dequant_q8g64_bf16`, and `hc2_skip_xb` enabled to skip redundant FP32 `d_xb`).
- 2D dense and `lm_head`: P=1 decode runs batch-budgeted (`>= 4` K-tiles per split) `k_ht_gemv<..., true>` and shared-input multi-matrix `k_ht_gemv_multi<true>` (covering SharedExp `gate+up`, GDN `qkv+z`, and 4-matrix QSA `q+k+v+index_qk_proj`), P≥2 verify / small batches run `k_ht_wmma<..., true>` (including fused `ht_wmma_pair` for SharedExp), and large prefill runs `k_ht_deq_bf16_h<true>` + hipBLASLt; `lm_head` supports `IQ4_NL` `draft vocab` gathering, and concurrent MTP drafting supports `mtp_draft_batch` with grouped `ht4r` MTP MoE. On 35B and 80B P=1 decode, lossless HC fusion (pure GGUF Q8_0 uses `k_hcf_q8_d2048_fused`, disable via `QWENOX_HCF_Q8_FUSE=0`; mixed `q8g32+bf16` such as `UD-Q8_K_XL` and native `BF16` GGUF use `gemv_silu` + `bf16/q8g32` `hc_up_combine` + `k_hcf_wn_bf16`; native HGN `q8g64` uses `k_hcf_down_c8k_q8g64`/`k_hcf_down_c10k_q8g64` + `k_hcf_upc_128_q8g64`/`k_hcf_upc_160_q8g64` + `k_hcf_wn_q8g64_d2048`/`k_hcf_wn_q8g64`), atomic-free GDN front fusion (BF16 via `k_gdnf_bf16_pre`, Q4CP via `k_gdnf_q4cp_pre`), single-block atomic-free `k_gdn_step_gn_f2` for `hv <= 40` (`QWENOX_GDN_STEP_F2=0` to override), BF16 `bf16_gemv_brow` PLE projections, 20-block side-stream decode prefetch including next-layer `attn_hyper_connection` weights (tunable via `QWENOX_DECODE_PF_BLOCKS` / `QWENOX_DECODE_PF_NEXT_HC=0`), and `QWENOX_ROUTER_Q8` (single-launch fused `k_router_q8_topk_p1` supporting both `E=256, K=8` 32-block and `E=512, K=10` 64-block layouts with FP32/FP16 `ht4r`/`ht43` input rotation and expert accumulator zeroing, disable via `QWENOX_ROUTER_Q8=0`) are enabled by default, and decode prefetch pointers automatically refresh to active quantized buffers. Trellis expert paths do not use `QWENOX_MOE_A4`.

### Measured Comparison (Qwen4-35B-A3B, `gfx1151`, Linux / TheRock 10.1.0)

- **Hardware and model**: AMD Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`), `Qwen4-35B-A3B-UD-Q8_K_XL` (Q8_0 PLE).
- **Conversion** (BF16 source with `--hessian` + `--imatrix` + `--refine-sv`):
  - Routed experts (40L × 256E): `1404.0 s`, `15.07 GiB` (uncalibrated ~`895.6 s`, `gate_up` `22.53 dB`, `down` `22.54 dB`).
  - 2D dense + `lm_head` (261 matrices, `lm_head` adaptive damp `0.64`): `128.9 s`, `0.90 GiB`.
- **KLD / PPL and speed**: WikiText-2 test 32 chunks × 512 (8,160 scored positions, baseline `UD-Q8_K_XL`); serial speed on 2K / 8K / 32K prompts + `--gen 128`; MTP on 77-tok C++ code task `--spec-gen 256 --gamma 0`.

| Format | Patch size | Mean PPL(Q) | Mean KLD | Same Top-1 | Decode (2K / 8K / 32K) | MTP Code | Prefill (2K / 8K / 32K) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `UD-Q8_K_XL` (baseline) | — | 6.0526 | 0.0000 | 100.00% | 48.1 / 47.7 / 48.0 tok/s | 70.6 tok/s | 2728 / 2917 / 2912 tok/s |
| `i4r` (experts, A4=3) | 15.47 GiB | 6.0928 | 0.0799 | 89.65% | 52.3 / 52.0 / 52.4 tok/s | 89.6 tok/s | 3085 / 3689 / 3362 tok/s |
| `ht4r` (experts only, BF16 calibrated) | 15.07 GiB | 6.0572 | 0.0488 | 91.96% | 53.7 / 52.8 / 52.7 tok/s | 77.8 tok/s | — |
| `ht4r` (dense + `lm_head` only, BF16 calibrated) | 0.90 GiB | 6.0727 | 0.0383 | 91.67% | — | — | — |
| `ht4r` (experts + dense + `lm_head`, data-free) | 15.97 GiB | 6.2109 | 0.1128 | 85.80% | 69.0 / 68.8 / 68.8 tok/s | 91.4 tok/s | 2874 / 3264 / 3106 tok/s (16K 3281) |
| **`ht4r` (BF16 src, full calibrated experts + dense + `lm_head`)** | **15.97 GiB** | **6.0544** | **0.0619** | **89.89%** | **69.0 / 68.8 / 68.8 tok/s** | **91.4 tok/s** | **2874 / 3230 / ~3150 tok/s** (16K **3281**) |

- 16-chunk per-module KLD ablation (single module in data-free `ht4r`, rest Q8): `idx = 0.0000`, `lm_head = 0.0145`, `shared = 0.0295`, `qsa = 0.0457`, `gdn = 0.0497`.
- Windows has not yet been tested on hardware.
