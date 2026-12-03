# GGUF → i4r Expert Patch

Keeps the GGUF text backbone unchanged and converts only the routed experts
into an i4r patch, so prefill can run on `v_wmma_i32_16x16x16_iu4`
(`QWENOX_MOE_A4`).

## Tools

- `tools/gguf/gguf_expert_rows.cpp` — reuses `src/engine/gguf.h:dequant_row`
  to dump `blk.N.ffn_{gate,up,down}_exps` as f32, per expert per row.
- `tools/gguf/gguf_i4r_patch.py` — 64 experts per block, fuses gate+up into
  `[n,1280,2560]`, encodes i4r with H128 rotation + per-128 scale, and writes
  the hgn payload as `[all codes][all scales]`.
- `tools/gguf/bench_i4r_patch.py` — prefill/decode comparison harness for
  pure GGUF vs A4=0/2/3.

The Python script compiles the helper automatically when it is missing:

```bash
g++ -O2 -std=c++17 -Isrc tools/gguf/gguf_expert_rows.cpp -o tools/gguf/gguf_expert_rows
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

- `--sidecar-src` provides the 192 `su/svh` sidecars (essentially ±1 on
  expert weights); all i4r weights come from `--gguf`.
- **`OMP_NUM_THREADS=1` is required**: otherwise the BLAS threads contend
  with each other and the run slows down noticeably.
- Data volume: reads 46.84 GiB (48 layers × 512 experts on this model),
  writes 58.01 GiB.
- Measured: 12 workers / 679 s, rel-L2 mean 0.09690, max 0.09718.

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

When the patch is enabled, also set `GGUF_MTP_FILE=""`: the patch contains
no `mtp.*` tensors; to use MTP speculation, add the 31 `mtp.*` tensors from
the v2 hgn into the patch.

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

## Measurements (gfx1151, single stream, real qsa-oracle tokens)

| prompt | pure GGUF | A4=2 | A4=3 | A4=3 gain |
|---:|---:|---:|---:|---:|
| 1K | 1101.1 | 1280.0 | 1383.8 | +25.7% |
| 4K | 1489.5 | 1678.7 | 1845.0 | +23.9% |
| 8K | 1609.4 | 1777.0 | 1969.2 | +22.4% |
| 16K | 1651.6 | 1810.4 | 1985.9 | +20.2% |
| 32K | 1649.1 | 1778.9 | 1948.2 | +18.1% |
| 64K | 1607.1 | 1725.5 | 1893.0 | +17.8% |
| 128K | 1550.8 | 1665.9 | 1822.0 | +17.5% |

Unit: tok/s. Decode (8K + 64 tokens): pure GGUF 27.7 tok/s, patch 27.1
tok/s.

Quality cost (8×512 KLD, bf16 baseline):

| Config | Mean KLD | PPL (qsa 2048) |
|---|---:|---:|
| pure GGUF | 0.221430 | 15.1930 |
| A4=2 | 0.281927 | 15.2020 (+0.06%) |
| A4=3 | 0.290159 | 15.9580 (+5.03%) |

The conversion itself contributes most of the KLD increase (A4=0 already
adds +0.048); A4=3 is the sharpest speed/quality trade-off. Before rolling
out, run the full 64-chunk KLD and target-task evaluations.

## Limitations

- The patch contains no `mtp.*`; when MTP is needed, add the 31 `mtp.*`
  tensors from the v2 hgn.
- `gg_on()` is a global switch — you cannot patch only some layers;
  per-layer mixing would require engine changes.
- On Linux the patch experts are read directly via `hipHostRegister`; on
  Windows they are copied into the device arena.
- Disk: GGUF 77.98 GiB + patch 58.01 GiB.
