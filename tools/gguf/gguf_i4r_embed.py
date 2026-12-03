#!/usr/bin/env python3
"""Embed an HGN i4r expert patch into a new, Qwenox-specific GGUF file.

The input GGUF and patch are read-only. Non-expert GGUF tensors keep their exact
bytes; the original trunk expert tensors are replaced by custom I4R tensors and
their f16 rotation sidecars. Multi-shard inputs are merged into one output file.

GGUF extension (little-endian, GGUF v3):
  qwenox.i4r.version  = 1 (uint32)
  qwenox.i4r.layers   = trunk layer count (uint32)
  qwenox.i4r.experts  = experts per layer (uint32)
  tensor type 256     = planar i4r [all 4-bit codes][all per-128 f16 scales]

I4R tensor names and logical shapes match the HGN patch. GGUF dimensions are
written in reverse order, as required by GGUF (ne[0] is the contiguous K axis).
This is a Qwenox-specific extension, not a llama.cpp-compatible weight format.
"""
import argparse
import mmap
import os
import re
import struct
import sys
from dataclasses import dataclass

I4R_TYPE = 256
HGN_HDR = 0x68
HGN_ENT = 0xA0
SHARD_RE = re.compile(r"^(.*-)(\d{5})-of-(\d{5})\.gguf$")
EXPERT_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:gate|up|down)_exps\.weight$")

# GGML block sizes used by the engine's gguf.h. Custom I4R stores 128 weights
# as 64 code bytes plus one f16 scale, although its payload is planar, not
# block-interleaved.
BLOCKS = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22),
    7: (32, 24), 8: (32, 34), 9: (32, 36), 10: (256, 84),
    11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
    15: (256, 292), 16: (256, 66), 17: (256, 74), 18: (256, 98),
    19: (256, 56), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8),
    28: (1, 8), 29: (256, 128), 30: (1, 2), 39: (32, 17),
    42: (64, 18), I4R_TYPE: (128, 66),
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


def i4r_size(dims):
    if len(dims) != 3:
        raise ValueError(f"i4r weight needs [E,O,K]: {dims}")
    experts, output, input_ = dims
    if not experts or output % 128 or input_ % 128:
        raise ValueError(f"i4r weight is off the 128 grid: {dims}")
    elements = experts * output * input_
    return elements // 2 + elements // 128 * 2


def collect(readers, patch):
    if any(key == "qwenox.i4r.version" for key, _t, _r in readers[0].kvs):
        raise ValueError("input GGUF already embeds i4r experts")
    weights = []
    sidecars = []
    layers = set()
    experts = set()
    for entry in patch.entries.values():
        if entry.type == 23:  # HGN i4r dtype
            if not re.match(r"^layers\.\d+\.mlp\.experts\.(gate_up|down)_proj\.weight$", entry.name):
                raise ValueError(f"unexpected i4r tensor name: {entry.name}")
            expected = i4r_size(entry.dims)
            if entry.size != expected:
                raise ValueError(f"i4r size mismatch: {entry.name}: {entry.size} != {expected}")
            layer = int(entry.name.split(".")[1])
            layers.add(layer)
            experts.add(entry.dims[0])
            weights.append(entry)
        elif entry.type == 2:
            if len(entry.dims) != 1 or entry.size != entry.dims[0] * 2:
                raise ValueError(f"bad i4r sidecar: {entry.name}")
            sidecars.append(entry)
        else:
            raise ValueError(f"patch contains non-i4r tensor {entry.name} (dtype {entry.type})")
    if not layers or sorted(layers) != list(range(len(layers))) or len(weights) != 2 * len(layers):
        raise ValueError("patch must contain contiguous trunk layers and both expert roles")
    if len(experts) != 1:
        raise ValueError("inconsistent expert counts in patch")
    layer_count = len(layers)
    expert_count = experts.pop()
    original_names = set()
    for reader in readers:
        for tensor in reader.tensors:
            if tensor.type == I4R_TYPE:
                raise ValueError("input GGUF already contains custom i4r tensors")
            match = EXPERT_RE.match(tensor.name)
            if match and int(match.group(1)) < layer_count:
                original_names.add(tensor.name)
    output = []
    seen = set()
    for reader in readers:
        for tensor in reader.tensors:
            if tensor.name in original_names:
                continue
            if tensor.name in seen:
                raise ValueError(f"duplicate GGUF tensor across shards: {tensor.name}")
            seen.add(tensor.name)
            output.append(tensor)
    for entry in sorted(weights + sidecars, key=lambda e: e.name):
        tensor_type = I4R_TYPE if entry.type == 23 else 1
        output.append(Tensor(entry.name, tuple(reversed(entry.dims)), tensor_type,
                             entry.offset, entry.size, patch))
    return output, layer_count, expert_count


def metadata_for(reader, layers, experts):
    result = [(k, t, raw) for k, t, raw in reader.kvs if not k.startswith("split.") and
              not k.startswith("qwenox.i4r.")]
    result += [("qwenox.i4r.version", 4, pack_u32(1)),
               ("qwenox.i4r.layers", 4, pack_u32(layers)),
               ("qwenox.i4r.experts", 4, pack_u32(experts))]
    return result


def write_output(path, readers, patch, tensors, kvs, dry_run=False):
    if SHARD_RE.match(path):
        raise ValueError("merged output name must not look like one shard of a multi-file model")
    source_paths = {os.path.abspath(r.path) for r in readers} | {os.path.abspath(patch.path)}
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
    ap.add_argument("--patch", required=True, help="full HGN i4r expert patch")
    ap.add_argument("--out", required=True, help="new merged Qwenox-specific GGUF")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    readers = open_shards(args.gguf)
    patch = HGNPatch(args.patch)
    try:
        tensors, layers, experts = collect(readers, patch)
        kvs = metadata_for(readers[0], layers, experts)
        write_output(args.out, readers, patch, tensors, kvs, args.dry_run)
    finally:
        patch.close()
        for reader in readers:
            reader.close()


if __name__ == "__main__":
    main()
