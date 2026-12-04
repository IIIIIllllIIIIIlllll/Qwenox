#!/usr/bin/env python3
"""gguf_i4r_patch.py — build an i4r routed-expert patch from a GGUF file.

Keeps the GGUF "text body" untouched: the patch contains only the 96 routed
expert tensors (fused gate_up_proj + down_proj) and their 192 su/svh sidecars,
in hgn v2 format. Load it as an overlay with

  QWENOX_GGUF=<shard1>.gguf QWENOX_GGUF_DENSE=1 QWENOX_GGUF_EXPERTS=0 \
  QWENOX_MOE_A4=3 qwenox <shard1>.gguf patch.hgn ...

Pipeline per 64-expert chunk:
  GGUF IQ blocks --(tools/gguf/gguf_expert_rows, engine's gguf::dequant_row)-->
  f32 [n,O,K] --(H128 rotation, su/svh from a reference hgn)-->
  i4r codes + per-128 f16 scales --(pwrite)--> [codes][scales] payload.

The sidecars are copied from a reference hgn (an existing v2 hgn or the
expert patch extracted from it). For this model's experts they are +/-1;
any consistent set would work, but reusing the official ones keeps the
rotation basis identical to the hgn v2 runtime.

Usage:
  PYTHONPATH=/home/mark/Workspace/pylib python3 tools/gguf/gguf_i4r_patch.py \
    --gguf models/<shard1>.gguf \
    --sidecar-src /path/to/qwen38-flash-next-v2.hgn \
    --out /path/to/i4r-expert-patch.hgn --workers 8

  # smoke test: one layer, still produces a valid (but non-runnable) patch
  ... --layers 0 --out /tmp/layer0.hgn

Requires: numpy, g++ (the helper is built on demand), and about 2-4 GiB RAM
per worker for the gate_up chunks.
"""
import argparse, json, os, struct, subprocess, sys, time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import hgnc  # noqa: E402
import v2enc  # noqa: E402
import gguf_i4r_embed  # noqa: E402

HDR, ENT = hgnc.HDR, hgnc.ENT
CHUNK_DEFAULT = 64

SIDECAR_SUFFIX = {
    "gate_up": ("su", "gate_up_proj.svh"),
    "down": ("down_proj.suh", "down_proj.svh"),
}

_G = {}


def detect_arch(gguf_path):
    """Read (layers, E, d, mid) from the first GGUF shard (and siblings if sharded)."""
    readers = gguf_i4r_embed.open_shards(gguf_path)
    try:
        t0 = None
        max_blk = -1
        nextn_blks = set()
        for r in readers:
            for t in r.tensors:
                if t.name == "blk.0.ffn_gate_exps.weight":
                    t0 = t
                if t.name.startswith("blk."):
                    parts = t.name.split(".")
                    if len(parts) >= 3 and parts[1].isdigit():
                        b = int(parts[1])
                        if ".nextn." in t.name:
                            nextn_blks.add(b)
                        elif t.name.endswith(".ffn_gate_exps.weight"):
                            max_blk = max(max_blk, b)
        if t0 is None or len(t0.dims) != 3:
            raise RuntimeError("blk.0.ffn_gate_exps.weight not found or not 3D")
        d, mid, E = int(t0.dims[0]), int(t0.dims[1]), int(t0.dims[2])
        # Exclude trailing embedded MTP block (e.g. blk.40 on Qwen4-35B)
        trunk_layers = max_blk + 1
        while trunk_layers > 0 and (trunk_layers - 1) in nextn_blks:
            trunk_layers -= 1
        return trunk_layers, E, d, mid
    finally:
        for r in readers:
            r.close()


def pwrite_bytes(path, off, data):
    if hasattr(os, "pwrite"):
        fd = os.open(path, os.O_WRONLY)
        try:
            os.pwrite(fd, data, off)
        finally:
            os.close(fd)
    else:
        with open(path, "r+b") as f:
            f.seek(off)
            f.write(data)


def make_synth_sidecars(layers, d, mid, seed):
    """Deterministic +/-1.0 Rademacher f16 sidecars when no reference v2 HGN exists."""
    rng = np.random.default_rng(seed)
    res = {}
    for l in layers:
        for role, (O, K) in (("gate_up", (2 * mid, d)), ("down", (d, mid))):
            su = np.where(rng.integers(0, 2, size=K) == 0, -1.0, 1.0).astype(np.float32)
            sv = np.where(rng.integers(0, 2, size=O) == 0, -1.0, 1.0).astype(np.float32)
            res[(l, role)] = (su, sv)
    return res


def i4r_sizes(E, O, K):
    codes = E * O * K // 2
    scales = E * O * (K // 128) * 2
    return codes, scales


def parse_layers(s):
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def build_entries(layers, E, role_shape, sidecar_src=None, synth_side=None):
    """Return ordered Entry list for the patch, with sidecar payloads."""
    src = None
    if sidecar_src:
        _, _, _, src_ents = hgnc.read(sidecar_src)
        src = {e.name: e for e in src_ents}
    out = []
    side = []  # (entry, raw_bytes)

    def add_side(name, arr_f32=None):
        e = hgnc.Entry()
        if src is not None:
            if name not in src:
                raise KeyError(f"sidecar {name} not in {sidecar_src}")
            s = src[name]
            e.name, e.store, e.shape, e.size = s.name, s.store, s.shape, s.size
            raw = bytes(hgnc.payload(sidecar_src, s))
        else:
            raw = arr_f32.astype("<f2").tobytes()
            e.name, e.store, e.shape, e.size = name, 2, (len(arr_f32),), len(raw)
        e.checksum = 0
        e.variant = 0
        out.append(e)
        side.append((e, raw))

    for l in layers:
        for role in ("gate_up", "down"):
            O, K = role_shape[role]
            codes, scales = i4r_sizes(E, O, K)
            e = hgnc.Entry()
            e.name = f"layers.{l}.mlp.experts.{role}_proj.weight"
            e.store = 23
            e.shape = (E, O, K)
            e.size = codes + scales
            e.checksum = 0
            e.variant = 0
            out.append(e)
            su_arr, sv_arr = synth_side[(l, role)] if synth_side is not None else (None, None)
            add_side(f"layers.{l}.mlp.experts.{SIDECAR_SUFFIX[role][0]}", su_arr)
            add_side(f"layers.{l}.mlp.experts.{SIDECAR_SUFFIX[role][1]}", sv_arr)
    out.sort(key=lambda e: e.name)
    return out, side


def load_sidecars(sidecar_src, layers):
    """f32 su/sv per (layer, role), exactly like v2_encode.py's sym_f32."""
    _, _, _, ents = hgnc.read(sidecar_src)
    by = {e.name: e for e in ents}
    res = {}
    for l in layers:
        for role in ("gate_up", "down"):
            su, sv = SIDECAR_SUFFIX[role]
            a = by[f"layers.{l}.mlp.experts.{su}"]
            b = by[f"layers.{l}.mlp.experts.{sv}"]
            res[(l, role)] = (
                np.frombuffer(bytes(hgnc.payload(sidecar_src, a)), dtype="<f2").astype(np.float32),
                np.frombuffer(bytes(hgnc.payload(sidecar_src, b)), dtype="<f2").astype(np.float32),
            )
    return res


def read_exact(pipe, n):
    buf = bytearray(n)
    mv = memoryview(buf)
    off = 0
    while off < n:
        k = pipe.readinto(mv[off:])
        if not k:
            raise RuntimeError(f"helper closed early: {off}/{n} bytes")
        off += k
    return buf


def worker(task):
    layer, role, e0, e1 = task
    O, K = _G["role_shape"][role]
    n = e1 - e0
    expected = n * O * K * 4
    p = subprocess.Popen([_G["helper"], _G["gguf"], str(layer), role,
                          str(e0), str(e1)], stdout=subprocess.PIPE)
    try:
        raw = read_exact(p.stdout, expected)
    finally:
        p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"helper failed on {task} rc={p.returncode}")
    W = np.frombuffer(raw, dtype="<f4").reshape(n, O, K)
    su, sv = _G["side"][(layer, role)]
    X = v2enc.rotate(W, 1.0 / su, 1.0 / sv)
    X[~np.isfinite(X)] = 0.0
    pk, sc = v2enc.i4r_encode_rot(X)

    # optional loss self-check on the first expert of the chunk
    if _G.get("rel_l2", True):
        Xh = v2enc.i4r_decode_rot(pk[:1], sc[:1])
        Wh = v2enc.unrotate(Xh, su, sv)
        rl = float(np.linalg.norm(Wh - W[:1]) / np.linalg.norm(W[:1]))
    else:
        rl = 0.0

    codes, _ = i4r_sizes(_G["E"], O, K)
    base = _G["payload_off"][f"layers.{layer}.mlp.experts.{role}_proj.weight"]
    pwrite_bytes(_G["out"], base + e0 * O * K // 2, pk.tobytes())
    pwrite_bytes(_G["out"], base + codes + e0 * O * (K // 128) * 2,
                 sc.astype("<f2").tobytes())
    del W, X
    return (layer, role, e0, e1, rl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True, help="first GGUF shard")
    ap.add_argument("--sidecar-src", default=None,
                    help="optional reference v2 hgn providing su/svh sidecars (omit to synthesize +/-1 Rademacher sidecars)")
    ap.add_argument("--sidecar-seed", type=int, default=20261204,
                    help="PRNG seed for synthesized +/-1 sidecars when --sidecar-src is omitted")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="auto",
                    help="layer range (e.g. 0-39 or 0-47); 'auto' detects trunk layers from GGUF")
    ap.add_argument("--chunk", type=int, default=CHUNK_DEFAULT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--experts", type=int, default=0,
                    help="experts per layer; 0 auto-detects from GGUF")
    ap.add_argument("--cxx", default="g++", help="C++ compiler for gguf_expert_rows helper")
    ap.add_argument("--helper", default=os.path.join(HERE, "gguf_expert_rows" + (".exe" if os.name == "nt" else "")))
    ap.add_argument("--no-rel-l2", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    det_layers, det_E, d, mid = detect_arch(args.gguf)
    layers = list(range(det_layers)) if args.layers == "auto" else parse_layers(args.layers)
    E = args.experts if args.experts > 0 else det_E
    role_shape = {"gate_up": (2 * mid, d), "down": (d, mid)}
    print(f"arch: layers={len(layers)} (gguf trunk={det_layers}), E={E}, d={d}, mid={mid}",
          flush=True)
    if d % 128 != 0 or mid % 128 != 0:
        raise ValueError(f"i4r requires d and mid divisible by 128 (got d={d}, mid={mid})")

    if not os.path.exists(args.helper):
        print(f"building {args.helper}", flush=True)
        subprocess.run([args.cxx, "-O2", "-std=c++17", "-Isrc/engine",
                        "tools/gguf/gguf_expert_rows.cpp", "-o", args.helper],
                       cwd=REPO, check=True)

    synth_side = None if args.sidecar_src else make_synth_sidecars(layers, d, mid, args.sidecar_seed)
    entries, side = build_entries(layers, E, role_shape, args.sidecar_src, synth_side)
    n = len(entries)
    data_off = hgnc.align64(HDR + n * ENT)
    off = data_off
    payload_off = {}
    for e in entries:
        e.offset = off
        payload_off[e.name] = off
        off += hgnc.align64(e.size)
    total = off
    print(f"patch: {len(layers)} layers, {n} tensors, {total/2**30:.3f} GiB", flush=True)
    if args.dry_run:
        for e in entries:
            print(f"  {e.name:55s} store={e.store:2d} size={e.size}")
        return

    # create header/table, sidecar payloads, then reserve the i4r regions
    with open(args.out, "wb") as f:
        hgnc.write_header(f, 2, n, data_off, total, "gguf-i4r-expert-patch")
        for e in entries:
            f.write(e.pack())
        if f.tell() < data_off:
            f.write(b"\0" * (data_off - f.tell()))
        for e, raw in side:
            f.seek(e.offset)
            f.write(raw)
        f.truncate(total)
    print(f"wrote table + sidecars -> {args.out}", flush=True)

    side_f32 = load_sidecars(args.sidecar_src, layers) if args.sidecar_src else synth_side
    tasks = []
    for l in layers:
        for role in ("gate_up", "down"):
            for e0 in range(0, E, args.chunk):
                tasks.append((l, role, e0, min(e0 + args.chunk, E)))
    tasks.sort()
    print(f"converting {len(tasks)} chunks with {args.workers} workers", flush=True)

    global _G
    _G = dict(helper=args.helper, gguf=args.gguf, out=args.out, E=E,
              role_shape=role_shape, side=side_f32, payload_off=payload_off,
              rel_l2=not args.no_rel_l2)
    t0 = time.time()
    rels = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(worker, tasks)):
            rels.append(r[4])
            if (i + 1) % 16 == 0 or i + 1 == len(tasks):
                el = time.time() - t0
                print(f"  [{i+1}/{len(tasks)}] {el:.0f}s mean rel-L2 "
                      f"{np.mean(rels):.5f} max {max(rels):.5f}", flush=True)
    if not args.no_rel_l2:
        print(f"rel-L2: mean {np.mean(rels):.5f} max {max(rels):.5f}")

    # verify the table and size
    v, ident, _, ents = hgnc.read(args.out)
    assert v == 2 and len(ents) == n, (v, len(ents), n)
    assert os.path.getsize(args.out) == total, (os.path.getsize(args.out), total)
    print(f"done: {args.out} {total} B = {total/2**30:.3f} GiB, "
          f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
