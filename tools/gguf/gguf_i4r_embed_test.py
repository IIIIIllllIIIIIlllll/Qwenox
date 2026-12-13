#!/usr/bin/env python3
"""Round-trip test for gguf_i4r_embed.py and the host-side GGUF loader."""
import argparse
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))
import gguf_i4r_embed as embed


def string_value(value):
    return embed.pack_string(value)


def write_source(path):
    kvs = [("general.architecture", 8, string_value("qwen4exp")),
           ("general.alignment", 4, struct.pack("<I", 32)),
           ("general.name", 8, string_value("toy IQ4 source")),
           ("split.count", 4, struct.pack("<I", 1)),
           ("test.uint32_array", 9, struct.pack("<IQ", 4, 3) + struct.pack("<III", 3, 5, 8))]
    tensors = [("token_embd.weight", (8, 2), 30),
               ("blk.0.ffn_gate_exps.weight", (256, 128, 2), 23),
               ("blk.0.ffn_up_exps.weight", (256, 128, 2), 23),
               ("blk.0.ffn_down_exps.weight", (128, 256, 2), 23)]
    metadata = b"".join(embed.pack_string(k) + embed.pack_u32(t) + raw for k, t, raw in kvs)
    infos = []
    payloads = []
    offset = 0
    for index, (name, dims, tensor_type) in enumerate(tensors):
        elements = 1
        for dim in dims:
            elements *= dim
        be, bb = embed.BLOCKS[tensor_type]
        size = elements // be * bb
        infos.append((name, dims, tensor_type, offset))
        payloads.append(bytes((index * 41 + i * 7 + 1) & 255 for i in range(size)))
        offset = embed.align(offset + size, 32)
    data_offset = embed.align(24 + len(metadata) + sum(
        len(embed.pack_string(name)) + 4 + 8 * len(dims) + 12
        for name, dims, _type, _off in infos), 32)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
        f.write(metadata)
        for name, dims, tensor_type, relative in infos:
            f.write(embed.pack_string(name))
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack("<" + "Q" * len(dims), *dims))
            f.write(struct.pack("<IQ", tensor_type, relative))
        for (name, dims, tensor_type, relative), payload in zip(infos, payloads):
            f.seek(data_offset + relative)
            f.write(payload)


def write_patch(path):
    entries = []
    roles = [("gate_up", (2, 128, 256)), ("down", (2, 256, 128))]
    for role, dims in roles:
        entries.append((f"layers.0.mlp.experts.{role}_proj.weight", 23, dims))
    for name, length in [("su", 256), ("gate_up_proj.svh", 128),
                         ("down_proj.suh", 128), ("down_proj.svh", 256)]:
        entries.append((f"layers.0.mlp.experts.{name}", 2, (length,)))
    count = len(entries)
    data_offset = embed.align(embed.HGN_HDR + count * embed.HGN_ENT, 64)
    offset = data_offset
    records = []
    payloads = []
    for index, (name, dtype, dims) in enumerate(entries):
        elements = 1
        for dim in dims:
            elements *= dim
        size = embed.i4r_size(dims) if dtype == 23 else elements * 2
        payload = bytes((index * 53 + i * 17 + 3) & 255 for i in range(size))
        records.append((name, dtype, dims, offset, size))
        payloads.append(payload)
        offset = embed.align(offset + size, 64)
    total = offset
    with open(path, "wb") as f:
        f.write(struct.pack("<IIIIQQQ", 0x314E4748, 2, count, 0,
                            embed.HGN_HDR, data_offset, total))
        f.write(b"toy-i4r-patch".ljust(64, b"\0"))
        for name, dtype, dims, data_off, size in records:
            raw = bytearray(embed.HGN_ENT)
            encoded = name.encode("utf-8")
            raw[:len(encoded)] = encoded
            struct.pack_into("<II", raw, 96, dtype, len(dims))
            struct.pack_into("<4q", raw, 104, *(list(dims) + [0] * (4 - len(dims))))
            struct.pack_into("<QQII", raw, 136, data_off, size, 0, 0)
            f.write(raw)
        for record, payload in zip(records, payloads):
            f.seek(record[3])
            f.write(payload)
        f.truncate(total)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cxx", default="g++")
    args = ap.parse_args()
    if os.name == "nt" and len(args.cxx) > 3 and args.cxx[0] == "/" and args.cxx[2] == "/":
        args.cxx = (args.cxx[1].upper() + ":" + args.cxx[2:]).replace("/", "\\")
    (REPO / "build" / "tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gguf_i4r_embed_", dir=REPO / "build" / "tmp") as td:
        work = Path(td)
        source = work / "toy-source.gguf"
        patch = work / "toy-patch.hgn"
        output = work / "toy-i4r.gguf"
        write_source(source)
        write_patch(patch)
        before = digest(source)
        dry = work / "dry-run.gguf"
        subprocess.run([sys.executable, str(HERE / "gguf_i4r_embed.py"), "--gguf", str(source),
                        "--patch", str(patch), "--out", str(dry), "--dry-run"], check=True)
        assert not dry.exists()
        subprocess.run([sys.executable, str(HERE / "gguf_i4r_embed.py"), "--gguf", str(source),
                        "--patch", str(patch), "--out", str(output)], check=True)
        assert digest(source) == before, "input GGUF was modified"

        result = embed.GGUFReader(output, True)
        patch_reader = embed.HGNPatch(patch)
        try:
            names = {t.name for t in result.tensors}
            assert "token_embd.weight" in names
            assert not any("ffn_gate_exps" in n or "ffn_up_exps" in n or
                           "ffn_down_exps" in n for n in names)
            custom = [t for t in result.tensors if t.type == embed.I4R_TYPE]
            assert len(custom) == 2
            assert not any(k.startswith("split.") for k, _t, _r in result.kvs)
            for tensor in custom:
                original = patch_reader.entries[tensor.name]
                assert tensor.dims == tuple(reversed(original.dims))
                assert bytes(result.data[tensor.offset:tensor.offset + tensor.size]) == bytes(
                    patch_reader.data[original.offset:original.offset + original.size])
        finally:
            patch_reader.close()
            result.close()

        second = work / "toy-i4r-second.gguf"
        subprocess.run([sys.executable, str(HERE / "gguf_i4r_embed.py"), "--gguf", str(source),
                        "--patch", str(patch), "--out", str(second)], check=True)
        assert digest(second) == digest(output), "same inputs produced different GGUF bytes"
        conflict = subprocess.run([sys.executable, str(HERE / "gguf_i4r_embed.py"),
                                   "--gguf", str(source), "--patch", str(patch),
                                   "--out", str(output)], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True)
        assert conflict.returncode != 0 and "already exists" in conflict.stderr

        binary = work / "gguf_i4r_loader_test"
        compile_cmd = [args.cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Wpedantic",
                       "-Werror", "-Isrc", "-Isrc/engine"]
        if os.name == "nt":
            compile_cmd.append("-D_CRT_SECURE_NO_WARNINGS")
        subprocess.run(compile_cmd + ["tools/gguf/gguf_i4r_loader_test.cpp", "-o", str(binary)],
                       cwd=REPO, check=True)
        subprocess.run([str(binary), str(output)], cwd=REPO, check=True)
    print("GGUF I4R EMBED TEST: PASS")


if __name__ == "__main__":
    main()
