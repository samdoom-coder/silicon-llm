#!/usr/bin/env python3
"""Qwen3-8B-Instruct Q8_0 GGUF on Tesla T4, using hand-written PTX kernels."""
import ctypes
import os
import time
from pathlib import Path

import numpy as np

from gguf_loader import GGUF
from qwen34_ptx import GPU34

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("QWEN38_MODEL_DIR", str(ROOT / "models/qwen3-8b-gguf")))
GGUF_FILE = Path(os.environ.get("QWEN38_GGUF", str(MODEL_DIR / "Qwen3-8B-Q8_0.gguf")))
CACHE_DIR = Path(os.environ.get("QWEN38_CACHE_DIR", str(ROOT / "models/qwen3-8b-q8-t4")))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HIDDEN = 4096
N_LAYERS = 36
INTER = 12288
VOCAB = 151936
EPS = 1e-6
N_Q = 32
N_KV = 8
HEAD_DIM = 128
THETA = 1_000_000.0
EOS = 151645


def ptr_off(p, nbytes):
    return ctypes.c_void_p(p.value + nbytes)


class Layer:
    pass


class Engine:
    def __init__(self, device=0, max_seq=2048):
        self.g = GPU34(device)
        self.max_seq = max_seq
        self.gguf = GGUF(str(GGUF_FILE))
        self.layers = [Layer() for _ in range(N_LAYERS)]
        self._load_weights()
        self._alloc()

    def _q8(self, name):
        qf = CACHE_DIR / f"{name}.q.npy"
        sf = CACHE_DIR / f"{name}.s.npy"
        if qf.exists() and sf.exists():
            q = np.load(qf); s = np.load(sf)
        else:
            q, s = self.gguf.q8(name)
            np.save(qf, q); np.save(sf, s)
        dq = self.g.alloc(q.nbytes)
        ds = self.g.alloc(s.nbytes)
        self.g.h2d(dq, q)
        self.g.h2d(ds, s)
        return dq, ds

    def _q8_cat(self, cache_name, names):
        qf = CACHE_DIR / f"{cache_name}.q.npy"
        sf = CACHE_DIR / f"{cache_name}.s.npy"
        if qf.exists() and sf.exists():
            q = np.load(qf); s = np.load(sf)
        else:
            parts = []
            for n in names:
                qq = CACHE_DIR / f"{n}.q.npy"
                ss = CACHE_DIR / f"{n}.s.npy"
                if qq.exists() and ss.exists():
                    parts.append((np.load(qq), np.load(ss)))
                else:
                    parts.append(self.gguf.q8(n))
                    np.save(qq, parts[-1][0]); np.save(ss, parts[-1][1])
            q = np.concatenate([p[0] for p in parts], axis=0)
            s = np.concatenate([p[1] for p in parts], axis=0)
            np.save(qf, q); np.save(sf, s)
        dq = self.g.alloc(q.nbytes)
        ds = self.g.alloc(s.nbytes)
        self.g.h2d(dq, q)
        self.g.h2d(ds, s)
        return dq, ds

    def _f32(self, name):
        f = CACHE_DIR / f"{name}.npy"
        if f.exists():
            a = np.load(f)
        else:
            a = np.ascontiguousarray(self.gguf.f32(name), dtype=np.float32)
            np.save(f, a)
        d = self.g.alloc(a.nbytes)
        self.g.h2d(d, a)
        return d

    def _load_weights(self):
        t0 = time.time()
        self.embed = self._q8("token_embd.weight")
        self.lm = self._q8("output.weight")
        self.final_norm = self._f32("output_norm.weight")
        print(f"embed/lm loaded ({time.time()-t0:.1f}s)", flush=True)
        for i in range(N_LAYERS):
            L = self.layers[i]
            p = f"blk.{i}."
            L.in_norm = self._f32(p + "attn_norm.weight")
            L.post_norm = self._f32(p + "ffn_norm.weight")
            L.qkv = self._q8_cat(f"L{i}.qkv",
                                 [p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"])
            L.o = self._q8(p + "attn_output.weight")
            L.q_norm = self._f32(p + "attn_q_norm.weight")
            L.k_norm = self._f32(p + "attn_k_norm.weight")
            L.gate_up = self._q8_cat(f"L{i}.gate_up",
                                     [p + "ffn_gate.weight", p + "ffn_up.weight"])
            L.down = self._q8(p + "ffn_down.weight")
            nb = self.max_seq * N_KV * HEAD_DIM * 4
            L.kc = self.g.alloc(nb)
            L.vc = self.g.alloc(nb)
            if (i + 1) % 6 == 0:
                print(f"layer {i+1}/{N_LAYERS} loaded ({time.time()-t0:.1f}s)", flush=True)
        print(f"weights ready in {time.time()-t0:.1f}s", flush=True)

    def _alloc(self):
        g = self.g
        self.x = g.alloc(HIDDEN * 4)
        self.h = g.alloc(HIDDEN * 4)
        self.qkv = g.alloc((N_Q + 2 * N_KV) * HEAD_DIM * 4)
        self.attn = g.alloc(N_Q * HEAD_DIM * 4)
        self.o = g.alloc(HIDDEN * 4)
        self.gu = g.alloc(2 * INTER * 4)
        self.mlp = g.alloc(INTER * 4)
        self.logits = g.alloc(VOCAB * 4)
        self.arg_out = g.alloc(4)
        inv = 1.0 / (THETA ** (np.arange(0, HEAD_DIM, 2) / HEAD_DIM))
        freqs = np.arange(self.max_seq)[:, None] * inv[None, :]
        self.cos = self._const(np.cos(freqs).astype(np.float32))
        self.sin = self._const(np.sin(freqs).astype(np.float32))

    def _const(self, a):
        d = self.g.alloc(a.nbytes)
        self.g.h2d(d, a)
        return d

    def step(self, token, pos, want_logits=True):
        g = self.g
        g.embed(self.embed[0], self.embed[1], token, self.x, HIDDEN)
        for L in self.layers:
            g.rmsnorm(self.x, L.in_norm, self.h, HIDDEN)
            g.gemv(L.qkv[0], L.qkv[1], self.h, self.qkv,
                   (N_Q + 2 * N_KV) * HEAD_DIM, HIDDEN)
            qptr = self.qkv
            kptr = ptr_off(self.qkv, N_Q * HEAD_DIM * 4)
            vptr = ptr_off(self.qkv, (N_Q + N_KV) * HEAD_DIM * 4)
            g.rmsnorm(qptr, L.q_norm, qptr, HEAD_DIM, EPS, N_Q)
            g.rmsnorm(kptr, L.k_norm, kptr, HEAD_DIM, EPS, N_KV)
            g.rope(qptr, kptr, self.cos, self.sin, pos, N_Q, N_KV)
            g.copy2(kptr, vptr, L.kc, L.vc, pos)
            g.attn32(qptr, L.kc, L.vc, self.attn, pos + 1,
                     N_Q, N_KV, 1.0 / np.sqrt(HEAD_DIM))
            g.gemv(L.o[0], L.o[1], self.attn, self.o, HIDDEN, N_Q * HEAD_DIM)
            g.add_loop(self.x, self.o, HIDDEN)
            g.rmsnorm(self.x, L.post_norm, self.h, HIDDEN)
            g.gemv(L.gate_up[0], L.gate_up[1], self.h, self.gu, 2 * INTER, HIDDEN)
            g.silu_mul(self.gu, self.mlp, INTER)
            g.gemv(L.down[0], L.down[1], self.mlp, self.o, HIDDEN, INTER)
            g.add_loop(self.x, self.o, HIDDEN)
        if want_logits:
            g.rmsnorm(self.x, self.final_norm, self.h, HIDDEN)
            g.gemv(self.lm[0], self.lm[1], self.h, self.logits, VOCAB, HIDDEN)
        g.sync()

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


from tokenizers import Tokenizer


def load_tokenizer():
    return Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))


def chat_prompt(text):
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
