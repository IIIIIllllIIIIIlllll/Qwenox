#!/usr/bin/env python3
"""Embed HGN ht4r (dtype 26) patch(es) into a single, self-contained Qwenox GGUF.

The input GGUF and patch file(s) are read-only. Non-replaced GGUF tensors keep
their exact bytes; replaced 3D routed-expert tensors and/or 2D dense/lm_head
tensors are removed and replaced by custom QWENOX_HT4R (type 257) tensors and
their f16 rotation sidecars. Multi-shard GGUF inputs are merged into one file.

GGUF extension (little-endian, GGUF v3):
  qwenox.ht4r.version = 1 (uint32)
  qwenox.ht4r.layers  = trunk layer count with embedded 3D experts (uint32, 0 if none)
  qwenox.ht4r.experts = experts per layer (uint32, 0 if none)
  qwenox.ht4r.dense   = count of embedded 2D dense/lm_head ht4r tensors (uint32)
  tensor type 257     = QWENOX_HT4R 128x128 8 KiB tiles (4 bits/weight)

HT4R tensor names and logical shapes match the HGN patch(es). GGUF dimensions
are written in reverse order, as required by GGUF (ne[0] is the contiguous K
axis). This is a Qwenox-specific extension, not a llama.cpp-compatible format.
"""
import argparse
import mmap
import os
import re
import struct
from dataclasses import dataclass

I4R_TYPE = 256
HT4R_TYPE = 257
HGN_ENT = 0xA0
SHARD_RE = re.compile(r"^(.*-)(\d{5})-of-(\d{5})\.gguf$")
EXP3D_RE = re.compile(r"^layers\.(\d+)\.mlp\.experts\.(gate_up|down)_proj\.weight$")
MTP_EXP3D_RE = re.compile(r"^mtp\.layers\.0\.mlp\.experts\.(gate_up|down)_proj\.weight$")
LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")

BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22),
    7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84),
    11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
    15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98),
    19: (256, 56), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8),
    28: (1, 8), 29: (256, 128), 30: (1, 2), 39: (32, 17),
    42: (64, 18), I4R_TYPE: (128, 66), HT4R_TYPE: (128, 64),
}

# HGN 2D dense suffix -> tuple of GGUF blk.<L>.<suffix> names replaced
DENSE_SUFFIX_MAP = {
    "mlp.shared_expert.gate_proj.weight": ("ffn_gate_shexp.weight",),
    "mlp.shared_expert.up_proj.weight": ("ffn_up_shexp.weight",),
    "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp.weight",),
    "self_attn.q_proj.weight": ("attn_q.weight",),
    "self_attn.k_proj.weight": ("attn_k.weight",),
    "self_attn.v_proj.weight": ("attn_v.weight",),
    "self_attn.o_proj.weight": ("attn_output.weight",),
    "self_attn.indexer.index_qk_proj.weight": ("indexer.q_proj.weight", "indexer.k_proj.weight"),
    "linear_attn.in_proj_qkv.weight": ("attn_qkv.weight",),
    "linear_attn.in_proj_z.weight": ("attn_gate.weight",),
    "linear_attn.out_proj.weight": ("ssm_out.weight",),
}


def align(value, alignment):
    return (value + alignment - 1) // alignment * alignment


def pack_string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def pack_u32(value):
    return struct.pack("<I", value)


def skip_value(data, pos, value_type):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if value_type == 8:
        n, = struct.unpack_from("<Q", data, pos)
        return pos + 8 + n
    if value_type == 9:
        element_type, count = struct.unpack_from("<IQ", data, pos)
        pos += 12
        for _ in range(count):
            pos = skip_value(data, pos, element_type)
        return pos
    if value_type not in sizes:
        raise ValueError(f"unsupported GGUF metadata type {value_type}")
    return pos + sizes[value_type]


@dataclass
class Tensor:
    name: str
    dims: tuple
    type: int
    offset: int
    size: int
    source: object


class GGUFReader:
    def __init__(self, path, keep_metadata=False):
        self.path = path
        self.file = open(path, "rb")
        self.data = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        self.kvs = []
        self.tensors = []
        self._parse(keep_metadata)

    def close(self):
        self.data.close()
        self.file.close()

    def _parse(self, keep_metadata):
        data = self.data
        if data[:4] != b"GGUF":
            raise ValueError(f"not GGUF: {self.path}")
        version, tensor_count, kv_count = struct.unpack_from("<IQQ", data, 4)
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}: {self.path}")
        pos = 24
        alignment = 32
        for _ in range(kv_count):
            key_len, = struct.unpack_from("<Q", data, pos)
            pos += 8
            key = bytes(data[pos:pos + key_len]).decode("utf-8")
            pos += key_len
            value_type, = struct.unpack_from("<I", data, pos)
            pos += 4
            start = pos
            pos = skip_value(data, pos, value_type)
            if key == "general.alignment" and value_type == 4:
                alignment, = struct.unpack("<I", data[start:pos])
            if keep_metadata:
                self.kvs.append((key, value_type, bytes(data[start:pos])))
        records = []
        for _ in range(tensor_count):
            name_len, = struct.unpack_from("<Q", data, pos)
            pos += 8
            name = bytes(data[pos:pos + name_len]).decode("utf-8")
            pos += name_len
            ndims, = struct.unpack_from("<I", data, pos)
            pos += 4
            if not 1 <= ndims <= 4:
                raise ValueError(f"bad GGUF rank {ndims}: {name}")
            dims = struct.unpack_from("<" + "Q" * ndims, data, pos)
            pos += 8 * ndims
            tensor_type, relative_offset = struct.unpack_from("<IQ", data, pos)
            pos += 12
            records.append((name, dims, tensor_type, relative_offset))
        data_offset = align(pos, alignment)
        for name, dims, tensor_type, relative in records:
            if tensor_type not in BLOCKS:
                raise ValueError(f"unsupported GGUF tensor type {tensor_type}: {name}")
            elements = 1
            for dim in dims:
                elements *= dim
            block_elements, block_bytes = BLOCKS[tensor_type]
            if elements % block_elements:
                raise ValueError(f"tensor is not block-aligned: {name}")
            size = elements // block_elements * block_bytes
            offset = data_offset + relative
            if offset + size > len(data):
                raise ValueError(f"tensor past EOF: {name}")
            self.tensors.append(Tensor(name, dims, tensor_type, offset, size, self))


class HGNPatch:
    def __init__(self, path):
        self.path = path
        self.file = open(path, "rb")
        self.data = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        if self.data[:4] != b"HGN1":
            raise ValueError(f"not HGN: {path}")
        magic, version, count, _reserved, records, _data, size = struct.unpack_from("<IIIIQQQ", self.data, 0)
        if magic != 0x314E4748 or version != 2 or size != len(self.data):
            raise ValueError(f"unsupported or truncated HGN patch: {path}")
        self.entries = {}
        for i in range(count):
            raw = self.data[records + i * HGN_ENT:records + (i + 1) * HGN_ENT]
            name = bytes(raw[:96]).split(b"\0", 1)[0].decode("utf-8")
            dtype, ndims = struct.unpack_from("<II", raw, 96)
            dims = struct.unpack_from("<4q", raw, 104)[:ndims]
            offset, size = struct.unpack_from("<QQ", raw, 136)
            if offset + size > len(self.data):
                raise ValueError(f"HGN tensor past EOF: {name}")
            self.entries[name] = Tensor(name, dims, dtype, offset, size, self)

    def close(self):
        self.data.close()
        self.file.close()


def open_shards(path):
    match = SHARD_RE.match(path)
    if not match:
        return [GGUFReader(path, True)]
    if int(match.group(2)) != 1:
        raise ValueError("pass the first GGUF shard")
    count = int(match.group(3))
    paths = [f"{match.group(1)}{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
    return [GGUFReader(p, i == 0) for i, p in enumerate(paths)]


def numel(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def collect(readers, patches):
    for key, _t, _r in readers[0].kvs:
        if key in ("qwenox.i4r.version", "qwenox.ht4r.version"):
            raise ValueError(f"input GGUF already embeds {key}")

    merged = {}
    for patch in patches:
        for name, entry in patch.entries.items():
            if name in merged:
                raise ValueError(f"duplicate tensor across patches: {name}")
            merged[name] = entry

    weights = []
    sidecars = {}
    exp_layers = set()
    exp_counts = set()
    mtp_roles = set()
    dense_count = 0
    replaced_gguf = set()
    gdn_qkv_layers = set()
    gdn_z_layers = set()

    mtp_blk = None
    for reader in readers:
        for tensor in reader.tensors:
            mm = re.match(r"^blk\.(\d+)\.nextn\.eh_proj\.weight$", tensor.name)
            if mm:
                mtp_blk = int(mm.group(1))

    for name, entry in merged.items():
        if entry.type == 2:
            if not entry.dims or entry.size != numel(entry.dims) * 2:
                raise ValueError(f"bad f16 sidecar: {name}")
            sidecars[name] = entry
        elif entry.type == 26:
            if not name.endswith(".weight"):
                raise ValueError(f"unexpected ht4r tensor name: {name}")
            if len(entry.dims) == 3:
                m = EXP3D_RE.match(name)
                mm = MTP_EXP3D_RE.match(name)
                if not m and not mm:
                    raise ValueError(f"unexpected 3D ht4r tensor name: {name}")
                E, O, K = entry.dims
                if E <= 0 or O % 128 or K % 128:
                    raise ValueError(f"3D ht4r weight off 128 grid: {name} {entry.dims}")
                if entry.size != E * O * K // 2:
                    raise ValueError(f"3D ht4r size mismatch: {name}")
                if m:
                    layer = int(m.group(1))
                    role = m.group(2)
                    exp_layers.add(layer)
                    exp_counts.add(E)
                    if role == "gate_up":
                        replaced_gguf.add(f"blk.{layer}.ffn_gate_exps.weight")
                        replaced_gguf.add(f"blk.{layer}.ffn_up_exps.weight")
                    else:
                        replaced_gguf.add(f"blk.{layer}.ffn_down_exps.weight")
                else:
                    if mtp_blk is None:
                        raise ValueError("MTP ht4r patch provided but source GGUF has no embedded MTP block")
                    role = mm.group(1)
                    mtp_roles.add(role)
                    exp_counts.add(E)
                    if role == "gate_up":
                        replaced_gguf.add(f"blk.{mtp_blk}.ffn_gate_exps.weight")
                        replaced_gguf.add(f"blk.{mtp_blk}.ffn_up_exps.weight")
                    else:
                        replaced_gguf.add(f"blk.{mtp_blk}.ffn_down_exps.weight")
            elif len(entry.dims) == 2:
                O, K = entry.dims
                if O <= 0 or K <= 0 or O % 128 or K % 128:
                    raise ValueError(f"2D ht4r weight off 128 grid: {name} {entry.dims}")
                if entry.size != O * K // 2:
                    raise ValueError(f"2D ht4r size mismatch: {name}")
                if name == "lm_head.weight":
                    replaced_gguf.add("output.weight")
                else:
                    lm = LAYER_RE.match(name)
                    if not lm or lm.group(2) not in DENSE_SUFFIX_MAP:
                        raise ValueError(f"unsupported 2D ht4r tensor name: {name}")
                    layer = int(lm.group(1))
                    sfx = lm.group(2)
                    for gsfx in DENSE_SUFFIX_MAP[sfx]:
                        replaced_gguf.add(f"blk.{layer}.{gsfx}")
                    if sfx == "linear_attn.in_proj_qkv.weight":
                        gdn_qkv_layers.add(layer)
                    elif sfx == "linear_attn.in_proj_z.weight":
                        gdn_z_layers.add(layer)
                dense_count += 1
            else:
                raise ValueError(f"unsupported ht4r rank {len(entry.dims)}: {name}")
            weights.append(entry)
        else:
            raise ValueError(f"patch contains non-ht4r tensor {name} (dtype {entry.type})")

    # Only drop merged attn_qkv_gate.weight when both qkv and z are replaced.
    for layer in gdn_qkv_layers & gdn_z_layers:
        replaced_gguf.add(f"blk.{layer}.attn_qkv_gate.weight")

    if not weights:
        raise ValueError("patch(es) contain no ht4r (dtype 26) tensors")

    has_mtp = 0
    if mtp_roles:
        if mtp_roles != {"gate_up", "down"}:
            raise ValueError("MTP ht4r patch must contain both gate_up_proj and down_proj")
        has_mtp = 1
    if exp_counts and len(exp_counts) != 1:
        raise ValueError("inconsistent expert counts across 3D ht4r patches")
    exp_layer_count = 0
    exp_count = exp_counts.pop() if exp_counts else 0
    if exp_layers:
        if sorted(exp_layers) != list(range(len(exp_layers))):
            raise ValueError("3D ht4r experts must cover contiguous trunk layers 0..L-1")
        exp_layer_count = len(exp_layers)
        for l in range(exp_layer_count):
            for role in ("gate_up_proj", "down_proj"):
                if f"layers.{l}.mlp.experts.{role}.weight" not in merged:
                    raise ValueError(f"missing 3D ht4r role {role} at layer {l}")

    # Validate required sidecars for every weight tensor.
    used_sidecars = set()
    for w in weights:
        base = w.name[:-7]
        if len(w.dims) == 3:
            E, O, K = w.dims
            su_name = base + ".suh"
            if su_name in sidecars:
                if numel(sidecars[su_name].dims) != E * K:
                    raise ValueError(f"bad sidecar shape: {su_name}")
            else:
                su_name = base.rsplit(".", 1)[0] + ".su"
                if su_name not in sidecars or numel(sidecars[su_name].dims) != K:
                    raise ValueError(f"missing or bad input sidecar for {w.name}")
            sv_name = base + ".svh"
            if sv_name not in sidecars or numel(sidecars[sv_name].dims) != E * O:
                raise ValueError(f"missing or bad output sidecar for {w.name}")
            used_sidecars.add(su_name)
            used_sidecars.add(sv_name)
        else:
            O, K = w.dims
            su_name = base + ".suh"
            sv_name = base + ".svh"
            if su_name not in sidecars or numel(sidecars[su_name].dims) != K:
                raise ValueError(f"missing or bad input sidecar for {w.name}")
            if sv_name not in sidecars or numel(sidecars[sv_name].dims) != O:
                raise ValueError(f"missing or bad output sidecar for {w.name}")
            used_sidecars.add(su_name)
            used_sidecars.add(sv_name)

    extra_sidecars = set(sidecars) - used_sidecars
    if extra_sidecars:
        raise ValueError(f"unreferenced sidecar(s): {sorted(extra_sidecars)[:4]}")

    output = []
    seen = set()
    dropped = 0
    for reader in readers:
        for tensor in reader.tensors:
            if tensor.type in (I4R_TYPE, HT4R_TYPE):
                raise ValueError(f"input GGUF already contains custom tensor: {tensor.name}")
            if tensor.name in replaced_gguf:
                dropped += 1
                continue
            if tensor.name in seen:
                raise ValueError(f"duplicate GGUF tensor across shards: {tensor.name}")
            seen.add(tensor.name)
            output.append(tensor)

    embed_entries = weights + [sidecars[k] for k in used_sidecars]
    for entry in sorted(embed_entries, key=lambda e: e.name):
        tensor_type = HT4R_TYPE if entry.type == 26 else 1
        output.append(Tensor(entry.name, tuple(reversed(entry.dims)), tensor_type,
                             entry.offset, entry.size, entry.source))
    print(f"collect: dropped {dropped} replaced GGUF tensors, "
          f"embedded {len(weights)} ht4r weights ({exp_layer_count}L x {exp_count}E experts, "
          f"{dense_count} dense, mtp={has_mtp}) + {len(used_sidecars)} f16 sidecars")
    return output, exp_layer_count, exp_count, dense_count, has_mtp


def metadata_for(reader, layers, experts, dense, has_mtp):
    result = [(k, t, raw) for k, t, raw in reader.kvs if not k.startswith("split.") and
              not k.startswith("qwenox.ht4r.") and not k.startswith("qwenox.i4r.")]
    result += [("qwenox.ht4r.version", 4, pack_u32(1)),
               ("qwenox.ht4r.layers", 4, pack_u32(layers)),
               ("qwenox.ht4r.experts", 4, pack_u32(experts)),
               ("qwenox.ht4r.dense", 4, pack_u32(dense)),
               ("qwenox.ht4r.mtp", 4, pack_u32(has_mtp))]
    return result


def write_output(path, readers, patches, tensors, kvs, dry_run=False):
    if SHARD_RE.match(path):
        raise ValueError("merged output name must not look like one shard of a multi-file model")
    source_paths = {os.path.abspath(r.path) for r in readers} | {os.path.abspath(p.path) for p in patches}
    if os.path.abspath(path) in source_paths:
        raise ValueError("output must not overwrite an input file")
    if not dry_run and (os.path.exists(path) or os.path.exists(path + ".partial")):
        raise ValueError("output or its .partial file already exists; choose a new output path")
    alignment = 32
    for key, value_type, raw in kvs:
        if key == "general.alignment" and value_type == 4:
            alignment, = struct.unpack("<I", raw)
            if not alignment or alignment > 4096 or alignment & (alignment - 1):
                raise ValueError(f"unsupported GGUF alignment {alignment}")
    metadata = b"".join(pack_string(k) + pack_u32(t) + raw for k, t, raw in kvs)
    records_size = sum(len(pack_string(t.name)) + 4 + 8 * len(t.dims) + 12 for t in tensors)
    data_offset = align(24 + len(metadata) + records_size, alignment)
    offsets = []
    total = data_offset
    for tensor in tensors:
        total = align(total, alignment)
        offsets.append(total - data_offset)
        total += tensor.size
    print(f"embed: {len(tensors)} tensors, {len(kvs)} metadata values, "
          f"{total} B = {total / 2**30:.3f} GiB")
    if dry_run:
        return
    temp = path + ".partial"
    try:
        with open(temp, "wb") as out:
            out.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
            out.write(metadata)
            for tensor, relative in zip(tensors, offsets):
                out.write(pack_string(tensor.name))
                out.write(struct.pack("<I", len(tensor.dims)))
                out.write(struct.pack("<" + "Q" * len(tensor.dims), *tensor.dims))
                out.write(struct.pack("<IQ", tensor.type, relative))
            copied = 0
            for tensor, relative in zip(tensors, offsets):
                out.seek(data_offset + relative)
                source = tensor.source.data
                view = memoryview(source)[tensor.offset:tensor.offset + tensor.size]
                for pos in range(0, len(view), 16 * 1024 * 1024):
                    out.write(view[pos:pos + 16 * 1024 * 1024])
                copied += tensor.size
                if copied == tensor.size or copied % (8 * 1024**3) < tensor.size:
                    print(f"  copied {copied / 2**30:.2f} / {total / 2**30:.2f} GiB", flush=True)
            out.truncate(total)
        os.replace(temp, path)
        print(f"done: {path} {total} B")
    except BaseException:
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", required=True, help="source GGUF or its first shard")
    ap.add_argument("--patch", action="append", required=True,
                    help="HGN ht4r patch (.hgn); may be repeated (e.g. experts + dense)")
    ap.add_argument("--out", required=True, help="new merged Qwenox-specific GGUF")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    readers = open_shards(args.gguf)
    patches = [HGNPatch(p) for p in args.patch]
    try:
        tensors, layers, experts, dense, has_mtp = collect(readers, patches)
        kvs = metadata_for(readers[0], layers, experts, dense, has_mtp)
        write_output(args.out, readers, patches, tensors, kvs, args.dry_run)
    finally:
        for patch in patches:
            patch.close()
        for reader in readers:
            reader.close()


if __name__ == "__main__":
    main()
