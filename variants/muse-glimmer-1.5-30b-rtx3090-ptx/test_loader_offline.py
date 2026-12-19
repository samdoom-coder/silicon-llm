#!/usr/bin/env python3
"""CPU-only loader test: raw safetensors reader + Engine._load_weights logic.

Builds a tiny synthetic checkpoint (same key names / dtypes as the real
Muse Glimmer INT4 shards: uint8 packed nibbles, fp16 scale/offset, BF16
norms) in a temp dir, runs Engine._load_weights against a fake GPU that
records uploads, and checks concatenation, FP16/BF16 decoding and the
centered (1 + w) norm transform. No GPU, torch or safetensors package needed.
"""
import json
import struct
import tempfile
from pathlib import Path

import numpy as np

import muse_model
from muse_model import Engine, N_LAYERS


def bf16_roundtrip(x):
    u = x.astype(np.float32).view(np.uint32) >> 16
    return (u.astype(np.uint32) << 16).view(np.float32)


def write_safetensors(path, tensors):
    """tensors: {name: (dtype_str, shape, bytes)}"""
    header = {"__metadata__": {"format": "pt"}}
    off = 0
    for name, (dt, shape, data) in tensors.items():
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
        off += len(data)
    hb = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for name in tensors:
            f.write(tensors[name][2])


def main():
    rng = np.random.default_rng(7)
    M, K = 4, 256                    # tiny rows, one 256-group
    G = K // 256
    tensors = {}
    expected = {}                    # key -> (packed, scale, offset) or norm array

    def add_q4(prefix):
        wp = rng.integers(0, 256, (M, K // 2), dtype=np.uint8)
        ws = rng.uniform(0.01, 0.1, (M, G)).astype(np.float16)
        wo = rng.uniform(-8, 0, (M, G)).astype(np.float16)
        tensors[prefix + ".weight_packed"] = ("U8", wp.shape, wp.tobytes())
        tensors[prefix + ".weight_scale"] = ("F16", ws.shape, ws.tobytes())
        tensors[prefix + ".weight_offset"] = ("F16", wo.shape, wo.tobytes())
        expected[prefix] = (wp, ws, wo)

    def add_bf16(name):
        v = rng.standard_normal(16).astype(np.float32)
        u = (v.view(np.uint32) >> 16).astype(np.uint16)
        tensors[name] = ("BF16", (16,), u.tobytes())
        expected[name] = bf16_roundtrip(v)

    add_q4("model.language_model.embed_tokens")
    add_q4("lm_head")
    add_bf16("model.language_model.norm.weight")
    for i in range(N_LAYERS):
        p = f"model.language_model.layers.{i}."
        for n in ("input_layernorm", "post_attention_layernorm",
                  "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            add_bf16(p + n + ".weight")
        for m in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                  "self_attn.gate_proj", "self_attn.o_proj",
                  "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            add_q4(p + m)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        shard = "model-00001-of-00004.safetensors"
        write_safetensors(td / shard, tensors)
        wm = {name: shard for name in tensors}
        (td / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": wm}))

        class FakeGPU:
            def __init__(self):
                self.next = 1
                self.uploads = {}

            def alloc(self, nbytes):
                d = self.next
                self.next += 1
                return d

            def h2d(self, d, arr):
                self.uploads[d] = np.array(arr, copy=True)

        class Fake:
            pass

        fake = Fake()
        fake.g = FakeGPU()
        fake.max_seq = 64
        fake.verbose = False
        fake.layers = []

        old_dir = muse_model.MODEL_DIR
        muse_model.MODEL_DIR = td
        try:
            Engine._load_weights(fake)
        finally:
            muse_model.MODEL_DIR = old_dir

        up = fake.g.uploads

        def check_q4(got, prefixes):
            wp = np.concatenate([expected[p][0] for p in prefixes], axis=0)
            ws = np.concatenate([expected[p][1] for p in prefixes], axis=0)
            wo = np.concatenate([expected[p][2] for p in prefixes], axis=0)
            assert np.array_equal(up[got[0]], wp)
            assert np.array_equal(up[got[1]], ws)
            assert np.array_equal(up[got[2]], wo)

        check_q4(fake.embed, ["model.language_model.embed_tokens"])
        check_q4(fake.lm, ["lm_head"])
        assert np.array_equal(up[fake.final_norm],
                              expected["model.language_model.norm.weight"])
        assert len(fake.layers) == N_LAYERS
        for i, L in enumerate(fake.layers):
            p = f"model.language_model.layers.{i}."
            assert np.array_equal(
                up[L.in_norm], 1.0 + expected[p + "input_layernorm.weight"])
            assert np.array_equal(
                up[L.post_attn_norm],
                1.0 + expected[p + "post_attention_layernorm.weight"])
            assert np.array_equal(
                up[L.pre_ffn_norm],
                1.0 + expected[p + "pre_feedforward_layernorm.weight"])
            assert np.array_equal(
                up[L.post_ffn_norm],
                1.0 + expected[p + "post_feedforward_layernorm.weight"])
            check_q4(L.qkvg, [p + "self_attn." + x for x in
                              ("q_proj", "k_proj", "v_proj", "gate_proj")])
            check_q4(L.o, [p + "self_attn.o_proj"])
            check_q4(L.mlpg, [p + "mlp.gate_proj", p + "mlp.up_proj"])
            check_q4(L.mlp_down, [p + "mlp.down_proj"])
            assert L.local == (i % 4 != 3)

    print("OFFLINE LOADER TEST PASSED (52 layers, packed/fp16/BF16/concatenation)")


if __name__ == "__main__":
    main()
