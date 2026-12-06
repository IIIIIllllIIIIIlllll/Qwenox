#!/usr/bin/env python3
"""Self-contained regression test for tools/gguf/gguf_ht4r_embed.py."""
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_ht4r_embed as emb


def write_gguf(path, kvs, tensors, alignment=32):
    meta = b"".join(emb.pack_string(k) + emb.pack_u32(t) + raw for k, t, raw in kvs)
    rec_sz = sum(len(emb.pack_string(nm)) + 4 + 8 * len(dims) + 12 for nm, dims, _tt, _raw in tensors)
    data_off = emb.align(24 + len(meta) + rec_sz, alignment)
    offs = []
    cur = data_off
    for _nm, _dims, _tt, raw in tensors:
        cur = emb.align(cur, alignment)
        offs.append(cur - data_off)
        cur += len(raw)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs)))
        f.write(meta)
        for (nm, dims, tt, _raw), rel in zip(tensors, offs):
            f.write(emb.pack_string(nm))
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack("<" + "Q" * len(dims), *dims))
            f.write(struct.pack("<IQ", tt, rel))
        for (_nm, _dims, _tt, raw), rel in zip(tensors, offs):
            f.seek(data_off + rel)
            f.write(raw)
        f.truncate(cur)


def write_hgn(path, entries):
    hdr_sz = 0x68
    rec_sz = len(entries) * 0xA0
    data_off = emb.align(hdr_sz + rec_sz, 256)
    offs = []
    cur = data_off
    for _nm, _dt, _dims, raw in entries:
        cur = emb.align(cur, 256)
        offs.append(cur)
        cur += len(raw)
    with open(path, "wb") as f:
        f.write(struct.pack("<IIIIQQQ", 0x314E4748, 2, len(entries), 0, hdr_sz, data_off, cur))
        f.write(b"\0" * (hdr_sz - 40))
        for (nm, dt, dims, raw), off in zip(entries, offs):
            nb = nm.encode("utf-8")
            f.write(nb + b"\0" * (96 - len(nb)))
            f.write(struct.pack("<II", dt, len(dims)))
            d4 = list(dims) + [0] * (4 - len(dims))
            f.write(struct.pack("<4q", *d4))
            f.write(struct.pack("<QQQ", off, len(raw), 0))
        for (_nm, _dt, _dims, raw), off in zip(entries, offs):
            f.seek(off)
            f.write(raw)
        f.truncate(cur)


def main():
    with tempfile.TemporaryDirectory() as td:
        s1 = os.path.join(td, "model-00001-of-00002.gguf")
        s2 = os.path.join(td, "model-00002-of-00002.gguf")
        p_exp = os.path.join(td, "exp.hgn")
        p_den = os.path.join(td, "den.hgn")
        out = os.path.join(td, "merged-ht4r.gguf")

        # Synthetic 1-layer, 2-expert, D=128, mid=128 GGUF split across 2 shards.
        keep_tok = bytes(range(256)) * 2  # BF16 [2, 128]
        drop_exp = b"\x11" * (2 * 128 * 128 * 2)  # BF16 [128, 128, 2]
        drop_dense = b"\x22" * (128 * 128 * 2)  # BF16 [128, 128]
        keep_norm = b"\x33" * (128 * 4)  # F32 [128]

        kvs = [
            ("general.architecture", 8, emb.pack_string("qwen4exp")),
            ("split.count", 4, emb.pack_u32(2)),
            ("general.alignment", 4, emb.pack_u32(32)),
        ]
        write_gguf(s1, kvs, [
            ("token_embd.weight", (128, 2), 30, keep_tok),
            ("blk.0.ffn_gate_exps.weight", (128, 128, 2), 30, drop_exp),
            ("blk.0.ffn_up_exps.weight", (128, 128, 2), 30, drop_exp),
            ("blk.0.attn_qkv.weight", (128, 128), 30, drop_dense),
        ])
        write_gguf(s2, [("split.no", 4, emb.pack_u32(1))], [
            ("blk.0.ffn_down_exps.weight", (128, 128, 2), 30, drop_exp),
            ("output.weight", (128, 128), 30, drop_dense),
            ("blk.0.hc_attn_norm.weight", (128,), 0, keep_norm),
        ])

        gu_raw = bytes([0xA5]) * (2 * 256 * 128 // 2)
        dn_raw = bytes([0x5A]) * (2 * 128 * 128 // 2)
        su_exp = b"\x00\x3c" * 128
        sv_gu = b"\x01\x3c" * (2 * 256)
        su_dn = b"\x02\x3c" * (2 * 128)
        sv_dn = b"\x03\x3c" * (2 * 128)
        write_hgn(p_exp, [
            ("layers.0.mlp.experts.gate_up_proj.weight", 26, (2, 256, 128), gu_raw),
            ("layers.0.mlp.experts.su", 2, (128,), su_exp),
            ("layers.0.mlp.experts.gate_up_proj.svh", 2, (2, 256), sv_gu),
            ("layers.0.mlp.experts.down_proj.weight", 26, (2, 128, 128), dn_raw),
            ("layers.0.mlp.experts.down_proj.suh", 2, (2, 128), su_dn),
            ("layers.0.mlp.experts.down_proj.svh", 2, (2, 128), sv_dn),
        ])

        qkv_raw = bytes([0x3C]) * (128 * 128 // 2)
        lm_raw = bytes([0xC3]) * (128 * 128 // 2)
        su_d = b"\x04\x3c" * 128
        sv_d = b"\x05\x3c" * 128
        write_hgn(p_den, [
            ("layers.0.linear_attn.in_proj_qkv.weight", 26, (128, 128), qkv_raw),
            ("layers.0.linear_attn.in_proj_qkv.suh", 2, (128,), su_d),
            ("layers.0.linear_attn.in_proj_qkv.svh", 2, (128,), sv_d),
            ("lm_head.weight", 26, (128, 128), lm_raw),
            ("lm_head.suh", 2, (128,), su_d),
            ("lm_head.svh", 2, (128,), sv_d),
        ])

        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf_ht4r_embed.py")
        subprocess.run([sys.executable, script, "--gguf", s1, "--patch", p_exp, "--patch", p_den, "--out", out],
                       check=True)

        rd = emb.GGUFReader(out, keep_metadata=True)
        try:
            kv_map = {k: (t, raw) for k, t, raw in rd.kvs}
            assert "split.count" not in kv_map
            assert struct.unpack("<I", kv_map["qwenox.ht4r.version"][1])[0] == 1
            assert struct.unpack("<I", kv_map["qwenox.ht4r.layers"][1])[0] == 1
            assert struct.unpack("<I", kv_map["qwenox.ht4r.experts"][1])[0] == 2
            assert struct.unpack("<I", kv_map["qwenox.ht4r.dense"][1])[0] == 2

            tmap = {t.name: t for t in rd.tensors}
            for dropped in (
                "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight",
                "blk.0.attn_qkv.weight", "output.weight",
            ):
                assert dropped not in tmap, f"{dropped} should have been dropped"

            def raw_of(name):
                t = tmap[name]
                return bytes(rd.data[t.offset:t.offset + t.size])

            assert raw_of("token_embd.weight") == keep_tok
            assert raw_of("blk.0.hc_attn_norm.weight") == keep_norm
            assert tmap["layers.0.mlp.experts.gate_up_proj.weight"].type == 257
            assert tmap["layers.0.mlp.experts.gate_up_proj.weight"].dims == (128, 256, 2)
            assert raw_of("layers.0.mlp.experts.gate_up_proj.weight") == gu_raw
            assert tmap["layers.0.mlp.experts.gate_up_proj.svh"].type == 1
            assert tmap["layers.0.mlp.experts.gate_up_proj.svh"].dims == (256, 2)
            assert raw_of("layers.0.mlp.experts.gate_up_proj.svh") == sv_gu
            assert tmap["lm_head.weight"].type == 257
            assert tmap["lm_head.weight"].dims == (128, 128)
            assert raw_of("lm_head.weight") == lm_raw
        finally:
            rd.close()
    print("PASS: gguf_ht4r_embed_test")


if __name__ == "__main__":
    main()
