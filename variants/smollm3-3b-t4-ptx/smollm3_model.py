#!/usr/bin/env python3
"""SmolLM3-3B on Tesla T4, using hand-written PTX kernels."""
import ctypes
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from smollm3_ptx import GPUSmolLM3

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("SMOLLM3_MODEL_DIR", str(ROOT / "models/smollm3-3b")))
CACHE_DIR = Path(os.environ.get("SMOLLM3_CACHE_DIR", str(ROOT / "models/smollm3-3b-q8-t4")))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HIDDEN = 2048
N_LAYERS = 36
INTER = 11008
VOCAB = 128256
EPS = 1e-6
N_Q = 16
N_KV = 4
HEAD_DIM = 128
KV_DIM = N_KV * HEAD_DIM            # 512 floats per cached K/V row
BATCH = 16                          # tokens per batched-prefill GEMM pass
THETA = 5_000_000.0
EOS = 128012                        # <|im_end|>
NO_ROPE_EVERY = 4                   # every 4th layer (index 3, 7, 11, ...) is NoPE


def use_rope(layer_idx):
    """SmolLM3 applies RoPE except on every NO_ROPE_EVERY-th layer."""
    return (layer_idx + 1) % NO_ROPE_EVERY != 0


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
    np.save(qf, q); np.save(sf, s)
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
        self.g = GPUSmolLM3(device)
        self.max_seq = max_seq
        self.layers = [Layer() for _ in range(N_LAYERS)]
        self._open_model()
        self._load_weights()
        self._alloc()

    def _open_model(self):
        idx = MODEL_DIR / "model.safetensors.index.json"
        if idx.exists():
            wm = json.loads(idx.read_text())["weight_map"]
            shards = sorted(set(wm.values()))
            self.wmap = wm
        else:
            shards = ["model.safetensors"]
            self.wmap = None
        self.shards = {s: safe_open(MODEL_DIR / s, framework="pt") for s in shards}

    def _get(self, name):
        return self.shards[self.wmap[name] if self.wmap else "model.safetensors"].get_tensor(name)

    def _q8(self, name):
        q, s = cached_q8(name, self._get(name))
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

    def _load_weights(self):
        t0 = time.time()
        pre = "model."
        self.embed = self._q8(pre + "embed_tokens.weight")
        self.final_norm = self._f32(pre + "norm.weight")
        print(f"embed loaded ({time.time()-t0:.1f}s)", flush=True)
        for i in range(N_LAYERS):
            L = self.layers[i]
            p = f"{pre}layers.{i}."
            L.in_norm = self._f32(p + "input_layernorm.weight")
            L.post_norm = self._f32(p + "post_attention_layernorm.weight")
            L.qkv = self._q8_cat(f"L{i}.qkv",
                                 [p + "self_attn.q_proj.weight",
                                  p + "self_attn.k_proj.weight",
                                  p + "self_attn.v_proj.weight"])
            L.o = self._q8(p + "self_attn.o_proj.weight")
            L.gate_up = self._q8_cat(f"L{i}.gate_up",
                                     [p + "mlp.gate_proj.weight",
                                      p + "mlp.up_proj.weight"])
            L.down = self._q8(p + "mlp.down_proj.weight")
            # +BATCH rows of slack: padded tail-chunk tokens write past the
            # last real position (overwritten by decode before being read).
            nb = (self.max_seq + BATCH) * KV_DIM * 4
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
        # batched-prefill buffers (BATCH tokens, token-major rows)
        self.xb = g.alloc(BATCH * HIDDEN * 4)
        self.hb = g.alloc(BATCH * HIDDEN * 4)
        self.qkvb = g.alloc(BATCH * (N_Q + 2 * N_KV) * HEAD_DIM * 4)
        self.attnb = g.alloc(BATCH * N_Q * HEAD_DIM * 4)
        self.ob = g.alloc(BATCH * HIDDEN * 4)
        self.gub = g.alloc(BATCH * 2 * INTER * 4)
        self.mlpb = g.alloc(BATCH * INTER * 4)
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
        g.rmsnorm(self.x, self.layers[0].in_norm, self.h, HIDDEN, EPS)
        for i, L in enumerate(self.layers):
            g.gemv(L.qkv[0], L.qkv[1], self.h, self.qkv,
                   (N_Q + 2 * N_KV) * HEAD_DIM, HIDDEN)
            qptr = self.qkv
            kptr = ptr_off(self.qkv, N_Q * HEAD_DIM * 4)
            vptr = ptr_off(self.qkv, (N_Q + N_KV) * HEAD_DIM * 4)
            if use_rope(i):
                g.rope(qptr, kptr, self.cos, self.sin, pos, N_Q, N_KV)
            g.copy2g(kptr, vptr, L.kc, L.vc, pos, KV_DIM)
            g.attn_gqa(qptr, L.kc, L.vc, self.attn, pos + 1,
                       N_Q, N_KV, 1.0 / np.sqrt(HEAD_DIM))
            g.gemv(L.o[0], L.o[1], self.attn, self.o, HIDDEN, N_Q * HEAD_DIM)
            g.add_rmsnorm(self.x, self.o, L.post_norm, self.h, HIDDEN, EPS)
            g.gemv(L.gate_up[0], L.gate_up[1], self.h, self.gu, 2 * INTER, HIDDEN)
            g.silu_mul(self.gu, self.mlp, INTER)
            g.gemv(L.down[0], L.down[1], self.mlp, self.o, HIDDEN, INTER)
            nxt = self.layers[i + 1].in_norm if i + 1 < N_LAYERS else self.final_norm
            g.add_rmsnorm(self.x, self.o, nxt, self.h, HIDDEN, EPS)
        if want_logits:
            g.gemv(self.embed[0], self.embed[1], self.h, self.logits, VOCAB, HIDDEN)
        g.sync()

    def prefill(self, ids, pos0=0):
        """Batched prompt prefill: BATCH tokens per GEMM pass (weights read
        once per chunk instead of once per token), causal per-token
        attention over the KV cache, padded final chunk.  Fills the KV
        cache for positions [pos0, pos0+len(ids)) and leaves last-token
        logits in self.logits, exactly like stepping each token with
        step().  pos0 > 0 continues an existing KV cache incrementally:
        only the new tokens are processed, earlier positions untouched."""
        g = self.g
        scale = 1.0 / np.sqrt(HEAD_DIM)
        nqkv = (N_Q + 2 * N_KV) * HEAD_DIM
        for chunk_off in range(0, len(ids), BATCH):
            start = pos0 + chunk_off
            chunk = ids[chunk_off:chunk_off + BATCH]
            padded = chunk + [0] * (BATCH - len(chunk))
            for t, tok in enumerate(padded):
                g.embed(self.embed[0], self.embed[1], tok,
                        ptr_off(self.xb, t * HIDDEN * 4), HIDDEN)
            for i, L in enumerate(self.layers):
                g.rmsnorm(self.xb, L.in_norm, self.hb, HIDDEN, EPS, BATCH)
                g.gemm16(L.qkv[0], L.qkv[1], self.hb, self.qkvb, nqkv, HIDDEN)
                kbase = ptr_off(self.qkvb, N_Q * HEAD_DIM * 4)
                vbase = ptr_off(self.qkvb, (N_Q + N_KV) * HEAD_DIM * 4)
                if use_rope(i):
                    g.ropeb(self.qkvb, kbase, self.cos, self.sin, start,
                            N_Q, N_KV, nqkv, BATCH)
                g.copy2gb(kbase, vbase, L.kc, L.vc, start, nqkv, KV_DIM, BATCH)
                g.attn_gqab(self.qkvb, L.kc, L.vc, self.attnb, start,
                            N_Q, N_KV, scale, nqkv, BATCH)
                g.gemm16(L.o[0], L.o[1], self.attnb, self.ob, HIDDEN, N_Q * HEAD_DIM)
                g.add_loopb(self.xb, self.ob, HIDDEN, BATCH)
                g.rmsnorm(self.xb, L.post_norm, self.hb, HIDDEN, EPS, BATCH)
                g.gemm16(L.gate_up[0], L.gate_up[1], self.hb, self.gub, 2 * INTER, HIDDEN)
                g.silu_mul(self.gub, self.mlpb, INTER, BATCH)
                g.gemm16(L.down[0], L.down[1], self.mlpb, self.ob, HIDDEN, INTER)
                g.add_loopb(self.xb, self.ob, HIDDEN, BATCH)
        last = (len(ids) - 1) % BATCH
        g.rmsnorm(ptr_off(self.xb, last * HIDDEN * 4), self.final_norm, self.h, HIDDEN, EPS)
        g.gemv(self.embed[0], self.embed[1], self.h, self.logits, VOCAB, HIDDEN)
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


def load_tokenizer():
    return Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))


def chat_prompt(text):
    # SmolLM3 chat format (no-think): user turn, then assistant with an
    # empty think block.  No system header, matching the base-model template
    # used when no system message is supplied by the caller.
    return (f"<|im_start|>user\n{text}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n")
