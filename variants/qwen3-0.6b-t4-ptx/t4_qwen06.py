#!/usr/bin/env python3
"""Qwen3-0.6B decode engine on Tesla T4, with hand-written PTX kernels.

Host orchestration is Python; every GPU compute kernel (GEMV, RMSNorm, RoPE,
KV append, attention, SwiGLU, embedding) is hand-written PTX in t4ptx.py.
"""
import argparse
import ctypes
import os
import time
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from t4ptx import GPU

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get(
    "QWEN06_MODEL_DIR", str(REPO_ROOT / "models/qwen3-0.6b-bf16")))
CACHE_DIR = Path(os.environ.get(
    "QWEN06_CACHE_DIR", str(REPO_ROOT / "models/qwen3-0.6b-q8-t4")))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

BATCH = 16
HIDDEN = 1024
N_LAYERS = 28
N_Q = 16
N_KV = 8
HEAD_DIM = 128
INTER = 3072
VOCAB = 151936
EPS = 1e-6
ROPE_THETA = 1_000_000.0
EOS = 151645
IM_START = 151644
IM_END = 151645


def ptr_off(p, nbytes):
    return ctypes.c_void_p(p.value + nbytes)


def quantize_torch(W):
    """BF16/FP32 torch [M,K] -> int8 q [M,K], fp32 scales [M,K/32]."""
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


class Layer:
    __slots__ = ("qkv", "o", "gu", "down", "in_norm", "post_norm", "q_norm", "k_norm", "kc", "vc")

    def __init__(self):
        self.qkv = self.o = self.gu = self.down = None
        self.in_norm = self.post_norm = self.q_norm = self.k_norm = None
        self.kc = self.vc = None


class Engine:
    def __init__(self, device=0, max_seq=2048):
        self.g = GPU(device)
        self.max_seq = max_seq
        self.layers = [Layer() for _ in range(N_LAYERS)]
        self.embed = None
        self.final_norm = None
        self.cos = self.sin = None
        self.x = self.h = self.qkv = self.attn = self.o = self.gu = self.mlp = self.logits = None
        self._load_weights()
        self._alloc_activations()

    # ---- weight loading ------------------------------------------------
    def _u8(self, name, W):
        q, s = cached_q8(name, W)
        dq = self.g.alloc(q.nbytes)
        ds = self.g.alloc(s.nbytes)
        self.g.h2d(dq, q)
        self.g.h2d(ds, s)
        return dq, ds

    def _f32(self, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        d = self.g.alloc(arr.nbytes)
        self.g.h2d(d, arr)
        return d

    def _load_weights(self):
        t0 = time.time()
        f = safe_open(MODEL_DIR / "model.safetensors", framework="pt")
        embed = f.get_tensor("model.embed_tokens.weight")
        q, s = cached_q8("embed", embed)
        self.embed = (self.g.alloc(q.nbytes), self.g.alloc(s.nbytes))
        self.g.h2d(self.embed[0], q)
        self.g.h2d(self.embed[1], s)
        print(f"embed uploaded ({q.nbytes/1e6:.0f} MB)", flush=True)

        for i in range(N_LAYERS):
            L = self.layers[i]
            pre = f"model.layers.{i}."
            L.in_norm = self._f32(f.get_tensor(pre + "input_layernorm.weight").float().numpy())
            L.post_norm = self._f32(f.get_tensor(pre + "post_attention_layernorm.weight").float().numpy())
            L.q_norm = self._f32(f.get_tensor(pre + "self_attn.q_norm.weight").float().numpy())
            L.k_norm = self._f32(f.get_tensor(pre + "self_attn.k_norm.weight").float().numpy())

            qq, sq = cached_q8(f"L{i}.q", f.get_tensor(pre + "self_attn.q_proj.weight"))
            qk, sk = cached_q8(f"L{i}.k", f.get_tensor(pre + "self_attn.k_proj.weight"))
            qv, sv = cached_q8(f"L{i}.v", f.get_tensor(pre + "self_attn.v_proj.weight"))
            qkv = np.concatenate([qq, qk, qv], axis=0)
            qkvs = np.concatenate([sq, sk, sv], axis=0)
            L.qkv = (self.g.alloc(qkv.nbytes), self.g.alloc(qkvs.nbytes))
            self.g.h2d(L.qkv[0], qkv)
            self.g.h2d(L.qkv[1], qkvs)

            qo, so = cached_q8(f"L{i}.o", f.get_tensor(pre + "self_attn.o_proj.weight"))
            L.o = (self.g.alloc(qo.nbytes), self.g.alloc(so.nbytes))
            self.g.h2d(L.o[0], qo)
            self.g.h2d(L.o[1], so)

            qg, sg = cached_q8(f"L{i}.gate", f.get_tensor(pre + "mlp.gate_proj.weight"))
            qu, su = cached_q8(f"L{i}.up", f.get_tensor(pre + "mlp.up_proj.weight"))
            gu = np.concatenate([qg, qu], axis=0)
            gus = np.concatenate([sg, su], axis=0)
            L.gu = (self.g.alloc(gu.nbytes), self.g.alloc(gus.nbytes))
            self.g.h2d(L.gu[0], gu)
            self.g.h2d(L.gu[1], gus)

            qd, sd = cached_q8(f"L{i}.down", f.get_tensor(pre + "mlp.down_proj.weight"))
            L.down = (self.g.alloc(qd.nbytes), self.g.alloc(sd.nbytes))
            self.g.h2d(L.down[0], qd)
            self.g.h2d(L.down[1], sd)

            # KV cache: [max_seq, N_KV, HEAD_DIM] float32
            nbytes = self.max_seq * N_KV * HEAD_DIM * 4
            L.kc = self.g.alloc(nbytes)
            L.vc = self.g.alloc(nbytes)

            if (i + 1) % 7 == 0:
                print(f"layer {i+1}/{N_LAYERS} uploaded", flush=True)

        self.final_norm = self._f32(f.get_tensor("model.norm.weight").float().numpy())

        inv = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM, 2) / HEAD_DIM))
        freqs = np.arange(self.max_seq)[:, None] * inv[None, :]
        self.cos = self._f32(np.cos(freqs))
        self.sin = self._f32(np.sin(freqs))
        print(f"weights ready in {time.time()-t0:.1f}s", flush=True)

    def _alloc_activations(self):
        g = self.g
        self.x = g.alloc(HIDDEN * 4)
        self.h = g.alloc(HIDDEN * 4)
        self.qkv = g.alloc((N_Q + 2 * N_KV) * HEAD_DIM * 4)
        self.attn = g.alloc(N_Q * HEAD_DIM * 4)
        self.o = g.alloc(HIDDEN * 4)
        self.gu = g.alloc(2 * INTER * 4)
        self.mlp = g.alloc(INTER * 4)
        self.logits = g.alloc(VOCAB * 4)
        self.argmax_out = g.alloc(4)

        # batched prefill buffers (BATCH tokens)
        self.xb = g.alloc(BATCH * HIDDEN * 4)
        self.hb = g.alloc(BATCH * HIDDEN * 4)
        self.qkvb = g.alloc(BATCH * (N_Q + 2 * N_KV) * HEAD_DIM * 4)
        self.attnb = g.alloc(BATCH * N_Q * HEAD_DIM * 4)
        self.ob = g.alloc(BATCH * HIDDEN * 4)
        self.gub = g.alloc(BATCH * 2 * INTER * 4)
        self.mlpb = g.alloc(BATCH * INTER * 4)

    # ---- forward -------------------------------------------------------
    def step(self, token, pos, want_logits=True):
        g = self.g
        g.embed(self.embed[0], self.embed[1], token, self.x, HIDDEN)
        scale = 1.0 / np.sqrt(HEAD_DIM)
        for i, L in enumerate(self.layers):
            g.rmsnorm(self.x, L.in_norm, self.h, HIDDEN)
            g.gemv(L.qkv[0], L.qkv[1], self.h, self.qkv, N_Q * HEAD_DIM + 2 * N_KV * HEAD_DIM, HIDDEN)
            g.rmsnorm(self.qkv, L.q_norm, self.qkv, HEAD_DIM, EPS, N_Q)
            kptr = ptr_off(self.qkv, N_Q * HEAD_DIM * 4)
            g.rmsnorm(kptr, L.k_norm, kptr, HEAD_DIM, EPS, N_KV)
            g.rope(self.qkv, kptr, self.cos, self.sin, pos, N_Q, N_KV)
            vptr = ptr_off(self.qkv, (N_Q + N_KV) * HEAD_DIM * 4)
            g.copy2(kptr, vptr, L.kc, L.vc, pos)
            g.attn(self.qkv, L.kc, L.vc, self.attn, pos + 1, N_Q, N_KV, scale)
            g.gemv(L.o[0], L.o[1], self.attn, self.o, HIDDEN, N_Q * HEAD_DIM)
            g.add(self.x, self.o, HIDDEN)
            g.rmsnorm(self.x, L.post_norm, self.h, HIDDEN)
            g.gemv(L.gu[0], L.gu[1], self.h, self.gu, 2 * INTER, HIDDEN)
            g.silu_mul(self.gu, self.mlp, INTER)
            g.gemv(L.down[0], L.down[1], self.mlp, self.o, HIDDEN, INTER)
            g.add(self.x, self.o, HIDDEN)
        if want_logits:
            g.rmsnorm(self.x, self.final_norm, self.h, HIDDEN)
            g.gemv(self.embed[0], self.embed[1], self.h, self.logits, VOCAB, HIDDEN)
        g.sync()

    def prefill(self, ids):
        """Batched prompt prefill: 8 tokens per layer pass, then per-token attention."""
        g = self.g
        scale = 1.0 / np.sqrt(HEAD_DIM)
        nqkv = (N_Q + 2 * N_KV) * HEAD_DIM
        for start in range(0, len(ids), BATCH):
            chunk = ids[start:start + BATCH]
            real = len(chunk)
            padded = chunk + [0] * (BATCH - real)
            for t, tok in enumerate(padded):
                g.embed(self.embed[0], self.embed[1], tok,
                        ptr_off(self.xb, t * HIDDEN * 4), HIDDEN)
            for L in self.layers:
                g.rmsnorm(self.xb, L.in_norm, self.hb, HIDDEN, EPS, BATCH)
                g.gemm16(L.qkv[0], L.qkv[1], self.hb, self.qkvb, nqkv, HIDDEN)

                g.rmsnorm_heads(self.qkvb, L.q_norm, self.qkvb, HEAD_DIM,
                                nqkv, N_Q, EPS, BATCH)
                kbase = ptr_off(self.qkvb, N_Q * HEAD_DIM * 4)
                g.rmsnorm_heads(kbase, L.k_norm, kbase, HEAD_DIM,
                                nqkv, N_KV, EPS, BATCH)
                g.ropeb(self.qkvb, kbase, self.cos, self.sin, start,
                        N_Q, N_KV, nqkv, BATCH)
                vbase = ptr_off(self.qkvb, (N_Q + N_KV) * HEAD_DIM * 4)
                g.copy2b(kbase, vbase, L.kc, L.vc, start, nqkv, BATCH)
                g.attnb(self.qkvb, L.kc, L.vc, self.attnb, start,
                        N_Q, N_KV, scale, nqkv, BATCH)

                g.gemm16(L.o[0], L.o[1], self.attnb, self.ob, HIDDEN, N_Q * HEAD_DIM)
                g.add(self.xb, self.ob, HIDDEN, BATCH)
                g.rmsnorm(self.xb, L.post_norm, self.hb, HIDDEN, EPS, BATCH)
                g.gemm16(L.gu[0], L.gu[1], self.hb, self.gub, 2 * INTER, HIDDEN)
                g.silu_mul(self.gub, self.mlpb, INTER, BATCH)
                g.gemm16(L.down[0], L.down[1], self.mlpb, self.ob, HIDDEN, INTER)
                g.add(self.xb, self.ob, HIDDEN, BATCH)
        last = (len(ids) - 1) % BATCH
        g.rmsnorm(ptr_off(self.xb, last * HIDDEN * 4), self.final_norm, self.h, HIDDEN)
        g.gemv(self.embed[0], self.embed[1], self.h, self.logits, VOCAB, HIDDEN)
        g.sync()

    def logits_np(self):
        out = np.empty(VOCAB, dtype=np.float32)
        self.g.d2h(self.logits, out)
        return out

    def argmax(self):
        self.g.argmax(self.logits, self.argmax_out, VOCAB)
        self.g.sync()
        out = np.empty(1, dtype=np.uint32)
        self.g.d2h(self.argmax_out, out)
        return int(out[0])


def load_tokenizer():
    return Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))


def sample_logits(logits, temperature, top_k, top_p, rng):
    z = logits.astype(np.float64) / max(temperature, 1e-5)
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    if 0 < top_k < len(p):
        keep = np.argpartition(p, -top_k)[-top_k:]
        mask = np.zeros_like(p, dtype=bool)
        mask[keep] = True
        p[~mask] = 0.0
        p /= p.sum()
    if top_p < 1.0:
        order = np.argsort(-p)
        csum = np.cumsum(p[order])
        cut = int(np.searchsorted(csum, top_p)) + 1
        keep = order[:cut]
        mask = np.zeros_like(p, dtype=bool)
        mask[keep] = True
        p[~mask] = 0.0
        p /= p.sum()
    return int(rng.choice(len(p), p=p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new", type=int, default=32)
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--max-seq", type=int, default=2048)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = load_tokenizer()
    if args.chat:
        text = f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
    else:
        text = args.prompt
    ids = tok.encode(text, add_special_tokens=False).ids
    if not ids:
        raise SystemExit("empty prompt")
    if len(ids) + args.max_new + BATCH > args.max_seq:
        raise SystemExit(f"prompt + max-new + batch pad exceeds max-seq ({args.max_seq})")
    print("prompt ids:", ids)
    print("prompt text:", repr(tok.decode(ids)))

    eng = Engine(device=args.gpu, max_seq=args.max_seq)

    # batched prefill
    t0 = time.time()
    eng.prefill(ids)
    prefill = time.time() - t0
    print(f"prefill {len(ids)} tok in {prefill:.3f}s ({len(ids)/prefill:.1f} tok/s)", flush=True)

    if args.validate:
        from transformers import AutoModelForCausalLM
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        hf_logging.disable_progress_bar()
        with torch.no_grad():
            model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float32)
            model.eval()
            ref = model(input_ids=torch.tensor([ids])).logits[0, -1].float().numpy()
        ours = eng.logits_np()
        cos = float(np.dot(ours, ref) / (np.linalg.norm(ours) * np.linalg.norm(ref)))
        print(f"logits cosine={cos:.6f}  max|d|={np.max(np.abs(ours-ref)):.3f}")
        print("ours top5:", [(tok.decode([int(i)]), float(ours[i])) for i in np.argsort(-ours)[:5]])
        print(" ref top5:", [(tok.decode([int(i)]), float(ref[i])) for i in np.argsort(-ref)[:5]])

    rng = np.random.default_rng(args.seed)

    def pick():
        if args.temp <= 0.0:
            return eng.argmax()
        return sample_logits(eng.logits_np(), args.temp, args.top_k, args.top_p, rng)

    nxt = pick()
    out_ids = []
    pos = len(ids)
    steps = 0
    t0 = time.time()
    while nxt != EOS and len(out_ids) < args.max_new:
        out_ids.append(nxt)
        if len(out_ids) >= args.max_new:
            break
        eng.step(nxt, pos, want_logits=True)
        pos += 1
        steps += 1
        nxt = pick()
    dt = time.time() - t0
    rate = steps / dt if dt > 0 else 0.0
    print(f"generated {len(out_ids)} tok, {steps} decode steps in {dt:.3f}s ({rate:.1f} tok/s)")
    print("OUTPUT:", repr(tok.decode(out_ids)))


if __name__ == "__main__":
    main()
