#!/usr/bin/env python3
"""Text-only Qwen3.5-4B engine for Tesla T4, using hand-written PTX kernels."""
import ctypes
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from qwen35_ptx import GPU35

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("QWEN35_MODEL_DIR", str(ROOT / "models/qwen3.5-4b")))
CACHE_DIR = Path(os.environ.get("QWEN35_CACHE_DIR", str(ROOT / "models/qwen3.5-4b-q8-t4")))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HIDDEN = 2560
N_LAYERS = 32
INTER = 9216
VOCAB = 248320
EPS = 1e-6
N_Q = 16
N_KV = 4
HEAD_DIM = 256
ROT_HALF = 32
N_LK = 16
N_LV = 32
LKD = 128
LVD = 128
CONV_K = 4
THETA = 10_000_000.0
EOS = 248044

# Qwen3.5-4B: three linear-attention layers then one full-attention layer.
LAYER_KINDS = ["linear"] * 3 + ["full"]


def ptr_off(p, nbytes):
    return ctypes.c_void_p(p.value + nbytes)


def quantize_torch(W):
    W = W.float()
    M, K = W.shape
    b = W.reshape(M, K // 32, 32)
    s = b.abs().amax(dim=2).clamp_min(1e-12) / 127.0
    q = torch.round(b / s[:, :, None]).clamp(-127, 127).to(torch.int8)
    return q.reshape(M, K).contiguous().numpy(), s.float().contiguous().numpy()


def cached_q8(name, W):
    qf = CACHE_DIR / f"{name}.q.npy"
    sf = CACHE_DIR / f"{name}.s.npy"
    if qf.exists() and sf.exists():
        return np.load(qf), np.load(sf)
    q, s = quantize_torch(W)
    np.save(qf, q)
    np.save(sf, s)
    return q, s


def cached_f32(name, W):
    f = CACHE_DIR / f"{name}.npy"
    if f.exists():
        return np.load(f)
    a = np.ascontiguousarray(W.float().numpy() if hasattr(W, "float") else W, dtype=np.float32)
    np.save(f, a)
    return a


class Layer:
    pass


class Engine:
    def __init__(self, device=0, max_seq=2048):
        self.g = GPU35(device)
        self.max_seq = max_seq
        self.layers = [Layer() for _ in range(N_LAYERS)]
        self.handles = []
        self._open_model()
        self._load_weights()
        self._alloc()

    # ---- weight loading ------------------------------------------------
    def _open_model(self):
        idx = MODEL_DIR / "model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text())["weight_map"]
            shards = sorted(set(wm.values()))
            self.wmap = wm
        else:
            shards = ["model.safetensors"]
            self.wmap = None
        self.shards = {}
        for s in shards:
            self.shards[s] = safe_open(MODEL_DIR / s, framework="pt")

    def _get(self, name):
        shard = self.wmap[name] if self.wmap else "model.safetensors"
        return self.shards[shard].get_tensor(name)

    def _q8(self, name):
        q, s = cached_q8(name, self._get(name))
        dq = self.g.alloc(q.nbytes)
        ds = self.g.alloc(s.nbytes)
        self.g.h2d(dq, q)
        self.g.h2d(ds, s)
        return dq, ds

    def _q8_from(self, cache_name, W):
        q, s = cached_q8(cache_name, W)
        dq = self.g.alloc(q.nbytes)
        ds = self.g.alloc(s.nbytes)
        self.g.h2d(dq, q)
        self.g.h2d(ds, s)
        return dq, ds

    def _q8_cat(self, cache_name, srcs):
        qf = CACHE_DIR / f"{cache_name}.q.npy"
        sf = CACHE_DIR / f"{cache_name}.s.npy"
        if qf.exists() and sf.exists():
            q = np.load(qf); s = np.load(sf)
        else:
            parts = [cached_q8(src, self._get(src)) for src in srcs]
            q = np.concatenate([p[0] for p in parts], axis=0)
            s = np.concatenate([p[1] for p in parts], axis=0)
            np.save(qf, q); np.save(sf, s)
        dq = self.g.alloc(q.nbytes)
        ds = self.g.alloc(s.nbytes)
        self.g.h2d(dq, q)
        self.g.h2d(ds, s)
        return dq, ds

    def _f32(self, name):
        a = cached_f32(name, self._get(name))
        d = self.g.alloc(a.nbytes)
        self.g.h2d(d, a)
        return d

    def _zero(self, d, nbytes):
        self.g.h2d(d, np.zeros(nbytes // 4, dtype=np.float32))

    def _load_weights(self):
        t0 = time.time()
        pre = "model.language_model."
        self.embed = self._q8(pre + "embed_tokens.weight")
        self.final_norm = self._f32(pre + "norm.weight")
        print(f"embed loaded ({time.time()-t0:.1f}s)", flush=True)

        for i in range(N_LAYERS):
            L = self.layers[i]
            L.kind = LAYER_KINDS[i % len(LAYER_KINDS)]
            p = f"{pre}layers.{i}."
            L.in_norm = self._f32(p + "input_layernorm.weight")
            L.post_norm = self._f32(p + "post_attention_layernorm.weight")
            L.gate_up = self._q8_cat(f"L{i}.gate_up",
                                     [p + "mlp.gate_proj.weight",
                                      p + "mlp.up_proj.weight"])
            L.down = self._q8(p + "mlp.down_proj.weight")
            if L.kind == "linear":
                L.qkv = self._q8(p + "linear_attn.in_proj_qkv.weight")
                L.z = self._q8(p + "linear_attn.in_proj_z.weight")
                L.a = self._q8(p + "linear_attn.in_proj_a.weight")
                L.b = self._q8(p + "linear_attn.in_proj_b.weight")
                L.out = self._q8(p + "linear_attn.out_proj.weight")
                L.conv = self._f32(p + "linear_attn.conv1d.weight")
                L.alog = self._f32(p + "linear_attn.A_log")
                L.dt = self._f32(p + "linear_attn.dt_bias")
                L.lnorm = self._f32(p + "linear_attn.norm.weight")
                L.conv_hist = self.g.alloc(8192 * 3 * 4)
                L.state = self.g.alloc(N_LV * LKD * LVD * 4)
                self._zero(L.conv_hist, 8192 * 3 * 4)
                self._zero(L.state, N_LV * LKD * LVD * 4)
            else:
                Wq = self._get(p + "self_attn.q_proj.weight").float()
                Wq = torch.cat([
                    Wq.view(N_Q, 2, HEAD_DIM, HIDDEN)[:, 0].reshape(-1, HIDDEN),
                    Wq.view(N_Q, 2, HEAD_DIM, HIDDEN)[:, 1].reshape(-1, HIDDEN),
                ], dim=0)
                L.q = self._q8_from(f"L{i}.q_ord", Wq)
                L.k = self._q8(p + "self_attn.k_proj.weight")
                L.v = self._q8(p + "self_attn.v_proj.weight")
                L.o = self._q8(p + "self_attn.o_proj.weight")
                L.q_norm = self._f32(p + "self_attn.q_norm.weight")
                L.k_norm = self._f32(p + "self_attn.k_norm.weight")
                nb = self.max_seq * N_KV * HEAD_DIM * 4
                L.kc = self.g.alloc(nb)
                L.vc = self.g.alloc(nb)
            if (i + 1) % 4 == 0:
                print(f"layer {i+1}/{N_LAYERS} loaded ({time.time()-t0:.1f}s)", flush=True)
        print(f"weights ready in {time.time()-t0:.1f}s", flush=True)

    def _alloc(self):
        g = self.g
        self.x = g.alloc(HIDDEN * 4)
        self.h = g.alloc(HIDDEN * 4)
        self.qkv = g.alloc(8192 * 4)
        self.z = g.alloc(4096 * 4)
        self.ab = g.alloc(32 * 4)
        self.bb = g.alloc(32 * 4)
        self.gbuf = g.alloc(32 * 4)
        self.beta = g.alloc(32 * 4)
        self.core = g.alloc(4096 * 4)
        self.o = g.alloc(HIDDEN * 4)
        self.gu = g.alloc(2 * INTER * 4)
        self.mlp = g.alloc(INTER * 4)
        self.qgate = g.alloc(8192 * 4)
        self.kbuf = g.alloc(1024 * 4)
        self.vbuf = g.alloc(1024 * 4)
        self.attn = g.alloc(4096 * 4)
        self.logits = g.alloc(VOCAB * 4)
        self.arg_out = g.alloc(4)
        inv = 1.0 / (THETA ** (np.arange(0, 64, 2) / 64.0))
        freqs = np.arange(self.max_seq)[:, None] * inv[None, :]
        self.cos = self._const(np.cos(freqs).astype(np.float32))
        self.sin = self._const(np.sin(freqs).astype(np.float32))

    def _const(self, a):
        d = self.g.alloc(a.nbytes)
        self.g.h2d(d, a)
        return d

    # ---- forward -------------------------------------------------------
    def step(self, token, pos, want_logits=True, collect=False):
        g = self.g
        states = []
        g.embed(self.embed[0], self.embed[1], token, self.x, HIDDEN)
        for i, L in enumerate(self.layers):
            g.rmsnorm_zc(self.x, L.in_norm, self.h, HIDDEN)
            if L.kind == "linear":
                g.gemv(L.qkv[0], L.qkv[1], self.h, self.qkv, 8192, HIDDEN)
                g.gemv(L.z[0], L.z[1], self.h, self.z, 4096, HIDDEN)
                g.gemv(L.a[0], L.a[1], self.h, self.ab, 32, HIDDEN)
                g.gemv(L.b[0], L.b[1], self.h, self.bb, 32, HIDDEN)
                g.conv1d_silu(self.qkv, L.conv_hist, L.conv, self.qkv, 8192)
                qptr = self.qkv
                kptr = ptr_off(self.qkv, 2048 * 4)
                vptr = ptr_off(self.qkv, 4096 * 4)
                g.l2norm(qptr, qptr, 128, N_LK, 1.0 / np.sqrt(128))
                g.l2norm(kptr, kptr, 128, N_LK, 1.0)
                g.gate_linear(self.ab, self.bb, L.alog, L.dt,
                              self.gbuf, self.beta, 32)
                g.delta_rule(qptr, kptr, vptr, L.state,
                             self.gbuf, self.beta, self.core, N_LV, N_LK, LKD)
                g.rmsnorm_gated(self.core, self.z, L.lnorm, self.core,
                                128, EPS, N_LV)
                g.gemv(L.out[0], L.out[1], self.core, self.o, HIDDEN, 4096)
            else:
                g.gemv(L.q[0], L.q[1], self.h, self.qgate, 8192, HIDDEN)
                g.gemv(L.k[0], L.k[1], self.h, self.kbuf, 1024, HIDDEN)
                g.gemv(L.v[0], L.v[1], self.h, self.vbuf, 1024, HIDDEN)
                qptr = self.qgate
                kptr = self.kbuf
                g.rmsnorm_zc(qptr, L.q_norm, qptr, HEAD_DIM, EPS, N_Q)
                g.rmsnorm_zc(kptr, L.k_norm, kptr, HEAD_DIM, EPS, N_KV)
                g.rope_partial(qptr, kptr, self.cos, self.sin, pos, N_Q, N_KV, HEAD_DIM)
                g.copy2(kptr, self.vbuf, L.kc, L.vc, pos)
                g.attn256(qptr, L.kc, L.vc, self.attn, pos + 1,
                          N_Q, N_KV, 1.0 / np.sqrt(HEAD_DIM))
                g.sigmoid_mul(self.attn, ptr_off(self.qgate, 4096 * 4), 4096)
                g.gemv(L.o[0], L.o[1], self.attn, self.o, HIDDEN, 4096)

            g.add_loop(self.x, self.o, HIDDEN)
            g.rmsnorm_zc(self.x, L.post_norm, self.h, HIDDEN)
            g.gemv(L.gate_up[0], L.gate_up[1], self.h, self.gu, 2 * INTER, HIDDEN)
            g.silu_mul(self.gu, self.mlp, INTER)
            g.gemv(L.down[0], L.down[1], self.mlp, self.o, HIDDEN, INTER)
            g.add_loop(self.x, self.o, HIDDEN)
            if collect:
                a = np.empty(HIDDEN, dtype=np.float32)
                g.d2h(self.x, a)
                states.append(a)

        if want_logits:
            g.rmsnorm_zc(self.x, self.final_norm, self.h, HIDDEN)
            g.gemv(self.embed[0], self.embed[1], self.h, self.logits, VOCAB, HIDDEN)
        g.sync()
        if collect:
            return states

    def logits_np(self):
        out = np.empty(VOCAB, dtype=np.float32)
        self.g.d2h(self.logits, out)
        return out

    def argmax(self):
        self.g.argmax(self.logits, self.arg_out, VOCAB)
        self.g.sync()
        out = np.empty(1, dtype=np.uint32)
        self.g.d2h(self.arg_out, out)
        return int(out[0])


def load_tokenizer():
    return Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
