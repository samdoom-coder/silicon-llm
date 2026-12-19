#!/usr/bin/env python3
"""Muse Glimmer 1.5 30B text-only decode engine on RTX 3090 (SM86).

Weights: meta-models/Muse-Glimmer-1.5-30B-INT4 canonical fractional_q4
(`weight_packed` uint4 nibble-interleaved, fp16 `weight_scale` + fp16
fractional `weight_offset` per 256 weights; dynamic per-token symmetric INT8
activations). Everything runs on hand-written PTX kernels (int4_ptx.py +
kernels.py); the host is ctypes + libcuda.

Forward semantics follow HuggingFace `modeling_muse_glimmer.py` and
llama.cpp `src/models/muse-glimmer.cpp`:

  embed:   gather q4 row -> dequant fp32 -> plain RMSNorm (no scale, eps 1e-5)
  layer:   h  = centered RMSNorm(x, (1+w), eps 1e-5)
           q,k,v,gate = INT4 GEMV(h_q8)
           q = heads_norm(q)*3.87 ; k = heads_norm(k)   (no-scale RMSNorm/head)
           RoPE (rotate_half, theta 5e5) on sliding layers only
           attn = softmax(q k^T / sqrt(128)) v           (GQA 32Q / 2KV)
           attn = attn * sigmoid(gate)
           o = o_proj(attn_q8) -> x += centered RMSNorm(o, eps 1e-8)
           h = centered RMSNorm(x, eps 1e-5)
           mlp = down(silu(gate(h_q8)) * up(h_q8)) -> x += centered RMSNorm(mlp, eps 1e-8)
  final:   weighted RMSNorm (eps 1e-5) -> lm_head -> *0.196116 -> 20*tanh(x/20)

Sliding-window layers (39): attention over last 2048 tokens (ring buffer).
Global layers (13: 3,7,...,51): full causal attention, NoPE.

Per-layer launch layout (fused for speed):
  q/k/v/gate are stored concatenated -> one q4gemv (8704 rows) per layer
  mlp gate+up are stored concatenated -> one q4gemv (39936 rows) per layer
  rmsnorm_w_quant, sigmoid_mul_quant8, silu_mul_quant8 fuse the dynamic INT8
  quantizer into their producer kernels; post_add_pre fuses post-attn norm,
  residual add and the pre-FFN norm.
  Greedy decoding uses the GPU argmax_softcap kernel (4-byte readback).
"""
import json
import os
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open

from kernels import MuseGPU, ptr_add

MODEL_DIR = Path(os.environ.get("MUSE_INT4_DIR", "/root/muse-int4"))

HIDDEN = 6656
N_LAYERS = 52
N_Q = 32
N_KV = 2
HEAD_DIM = 128
Q_DIM = N_Q * HEAD_DIM           # 4096
KV_DIM = N_KV * HEAD_DIM         # 256
QKVG_DIM = Q_DIM + 2 * KV_DIM + Q_DIM   # q + k + v + attn gate = 8704
INTER = 19968
GU_DIM = 2 * INTER               # mlp gate + up = 39936
VOCAB = 202048

RMS_EPS = 1e-5
POST_EPS = 1e-8
QK_SCALE_FACTOR = 3.87
ATTN_SCALE = 1.0 / np.sqrt(HEAD_DIM)
SLIDING_WINDOW = 2048
ROPE_THETA = 500000.0
OUTPUT_MULTIPLIER = 0.19611613513818404
FINAL_LOGIT_SOFTCAP = 20.0
BOS_ID = 200000
EOS_ID = 200001
PAD_ID = 200018


class Layer:
    pass


class Engine:
    def __init__(self, max_seq=32768, device=0, verbose=True, load_weights=True):
        self.verbose = verbose
        self.max_seq = max_seq
        self.g = MuseGPU(device)
        if verbose:
            free, total = self.g.mem_info()
            print(f"GPU {self.g.name}  free {free/2**20:.0f}/{total/2**20:.0f} MiB", flush=True)
        self.layers = []
        if load_weights:
            self._load_weights()
        self._alloc_buffers()
        self._build_tables()
        if verbose:
            free, total = self.g.mem_info()
            print(f"loaded: free {free/2**20:.0f}/{total/2**20:.0f} MiB", flush=True)

    # ------------------------------------------------------------------ load
    def _load_weights(self):
        t0 = time.time()
        index = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
        shards = {}

        def get(name):
            shard = index[name]
            f = shards.get(shard)
            if f is None:
                f = safe_open(str(MODEL_DIR / shard), framework="pt")
                shards[shard] = f
            return f.get_tensor(name)

        g = self.g
        keep = []

        def up(arr):
            arr = np.ascontiguousarray(arr)
            d = g.alloc(arr.nbytes)
            g.h2d(d, arr)
            keep.append(arr)
            return d

        def q4(prefixes):
            """Load one or several q4 modules, concatenating rows (axis 0)."""
            if isinstance(prefixes, str):
                prefixes = [prefixes]
            wps, wss, wos = [], [], []
            M = G = 0
            for prefix in prefixes:
                wp = get(prefix + ".weight_packed").numpy().view(np.uint8)
                ws = get(prefix + ".weight_scale").numpy().astype(np.float16)
                wo = get(prefix + ".weight_offset").numpy().astype(np.float16)
                m, k2 = wp.shape
                gg = ws.shape[1]
                assert ws.shape == (m, gg) and wo.shape == (m, gg) and k2 == gg * 128
                M += m
                G = gg
                wps.append(wp); wss.append(ws); wos.append(wo)
            wp = np.concatenate(wps, axis=0) if len(wps) > 1 else wps[0]
            ws = np.concatenate(wss, axis=0) if len(wss) > 1 else wss[0]
            wo = np.concatenate(wos, axis=0) if len(wos) > 1 else wos[0]
            del wps, wss, wos
            return up(wp), up(ws), up(wo)

        def f32(name, centered=False):
            t = get(name).float().numpy().astype(np.float32)
            if centered:
                t = (1.0 + t).astype(np.float32)
            return up(t)

        self.embed = q4("model.language_model.embed_tokens")
        self.lm = q4("lm_head")
        self.final_norm = f32("model.language_model.norm.weight")

        for i in range(N_LAYERS):
            L = Layer()
            p = f"model.language_model.layers.{i}."
            L.local = (i % 4 != 3)
            L.in_norm = f32(p + "input_layernorm.weight", centered=True)
            L.post_attn_norm = f32(p + "post_attention_layernorm.weight", centered=True)
            L.pre_ffn_norm = f32(p + "pre_feedforward_layernorm.weight", centered=True)
            L.post_ffn_norm = f32(p + "post_feedforward_layernorm.weight", centered=True)
            # rows: q(4096) | k(256) | v(256) | attn gate(4096)
            L.qkvg = q4([p + "self_attn.q_proj", p + "self_attn.k_proj",
                         p + "self_attn.v_proj", p + "self_attn.gate_proj"])
            L.o = q4(p + "self_attn.o_proj")
            # rows: mlp gate(19968) | mlp up(19968)
            L.mlpg = q4([p + "mlp.gate_proj", p + "mlp.up_proj"])
            L.mlp_down = q4(p + "mlp.down_proj")
            kv_slots = SLIDING_WINDOW if L.local else self.max_seq
            L.kc = g.alloc(kv_slots * KV_DIM * 4)
            L.vc = g.alloc(kv_slots * KV_DIM * 4)
            self.layers.append(L)
            keep.clear()  # host arrays no longer needed
            if self.verbose and (i + 1) % 8 == 0:
                free, _ = g.mem_info()
                print(f"  layer {i+1}/{N_LAYERS} loaded ({time.time()-t0:.1f}s, "
                      f"gpu free {free/2**20:.0f} MiB)", flush=True)
        shards.clear()
        if self.verbose:
            print(f"weights ready in {time.time()-t0:.1f}s", flush=True)

    # --------------------------------------------------------------- buffers
    def _alloc_buffers(self):
        g = self.g
        self.x = g.alloc(HIDDEN * 4)
        self.h = g.alloc(HIDDEN * 4)
        self.qkvg = g.alloc(QKVG_DIM * 4)
        self.attn_out = g.alloc(Q_DIM * 4)
        self.attn_gated = g.alloc(Q_DIM * 4)     # temp for sigmoid_mul_quant8
        self.o = g.alloc(HIDDEN * 4)
        self.gu = g.alloc(GU_DIM * 4)
        self.mlp_act = g.alloc(INTER * 4)        # temp for silu_mul_quant8
        self.xq = g.alloc(INTER)                 # int8, max K
        self.xs = g.alloc((INTER // 256) * 4)    # int32 group sums
        self.xsc = g.alloc(4)                    # fp32 activation scale
        self.logits = g.alloc(VOCAB * 4)
        self.argmax_out = g.alloc(4)
        self.am_scratch = g.alloc(64 * 8)

    def _build_tables(self):
        inv = 1.0 / (ROPE_THETA ** (np.arange(0, HEAD_DIM, 2, dtype=np.float64) / HEAD_DIM))
        ang = np.arange(self.max_seq, dtype=np.float64)[:, None] * inv[None, :]
        cos = np.cos(ang).astype(np.float32)
        sin = np.sin(ang).astype(np.float32)
        g = self.g
        self.cos_tab = g.alloc(cos.nbytes)
        g.h2d(self.cos_tab, cos)
        self.sin_tab = g.alloc(sin.nbytes)
        g.h2d(self.sin_tab, sin)

    # ---------------------------------------------------------------- forward
    def step(self, token, pos):
        """Run one token at absolute position `pos`; leaves logits in self.logits."""
        g = self.g
        x, h, xq, xs, xsc = self.x, self.h, self.xq, self.xs, self.xsc
        qkv = self.qkvg
        qp = qkv
        kp = ptr_add(qkv, Q_DIM * 4)
        vp = ptr_add(qkv, (Q_DIM + KV_DIM) * 4)
        gp = ptr_add(qkv, (Q_DIM + 2 * KV_DIM) * 4)
        g.embed_norm(self.embed[0], self.embed[1], self.embed[2], token, x, HIDDEN, RMS_EPS)
        for L in self.layers:
            g.rmsnorm_w_quant(x, L.in_norm, h, xq, xs, xsc, HIDDEN, RMS_EPS)
            g.q4gemv_v2(L.qkvg[0], L.qkvg[1], L.qkvg[2], xq, xs, qkv,
                        QKVG_DIM, HIDDEN, xsc)
            g.qknorm(qp, kp, N_Q, HEAD_DIM, QK_SCALE_FACTOR, RMS_EPS)
            if L.local:
                g.rope(qp, kp, self.cos_tab, self.sin_tab, pos, N_Q, HEAD_DIM)
                slot = pos % SLIDING_WINDOW
                n_attn = min(pos + 1, SLIDING_WINDOW)
            else:
                slot = pos
                n_attn = pos + 1
            g.kv_copy(kp, vp, ptr_add(L.kc, slot * KV_DIM * 4),
                      ptr_add(L.vc, slot * KV_DIM * 4), KV_DIM)
            g.attn(qp, L.kc, L.vc, self.attn_out, n_attn, HEAD_DIM,
                   N_Q // N_KV, N_KV, ATTN_SCALE)
            g.sigmoid_mul_quant8(self.attn_out, gp, self.attn_gated, xq, xs, xsc, Q_DIM)
            g.q4gemv_v2(L.o[0], L.o[1], L.o[2], xq, xs, self.o, HIDDEN, Q_DIM, xsc)
            g.post_add_pre(self.o, L.post_attn_norm, x, L.pre_ffn_norm, h,
                           HIDDEN, POST_EPS, RMS_EPS)
            g.quant8(h, xq, xs, xsc, HIDDEN)
            g.q4gemv_v2(L.mlpg[0], L.mlpg[1], L.mlpg[2], xq, xs, self.gu,
                        GU_DIM, HIDDEN, xsc)
            g.silu_mul_quant8(self.gu, ptr_add(self.gu, INTER * 4), self.mlp_act,
                              xq, xs, xsc, INTER)
            g.q4gemv_v2(L.mlp_down[0], L.mlp_down[1], L.mlp_down[2], xq, xs,
                        self.o, HIDDEN, INTER, xsc)
            g.post_norm_add(self.o, L.post_ffn_norm, x, HIDDEN, POST_EPS)
        g.rmsnorm_w(x, self.final_norm, h, HIDDEN, RMS_EPS)
        g.quant8(h, xq, xs, xsc, HIDDEN)
        g.q4gemv_v2(self.lm[0], self.lm[1], self.lm[2], xq, xs, self.logits,
                    VOCAB, HIDDEN, xsc)
        g.sync()

    # ---------------------------------------------------------------- logits
    def final_logits(self):
        """Copy logits to host and apply output_multiplier + tanh softcap."""
        z = np.empty(VOCAB, dtype=np.float32)
        self.g.d2h(self.logits, z)
        z = z * np.float32(OUTPUT_MULTIPLIER)
        z = np.float32(FINAL_LOGIT_SOFTCAP) * np.tanh(z / np.float32(FINAL_LOGIT_SOFTCAP))
        return z

    def next_token_fast(self):
        """Greedy next token fully on GPU (softcap + argmax, 4-byte readback)."""
        g = self.g
        g.argmax_softcap2(self.logits, self.am_scratch, self.argmax_out, VOCAB,
                          OUTPUT_MULTIPLIER, FINAL_LOGIT_SOFTCAP)
        g.sync()
        out = np.empty(1, dtype=np.int32)
        g.d2h(self.argmax_out, out)
        return int(out[0])

    def greedy(self, tokens, max_new=32, pos0=0, verbose=False):
        """Prefill tokens then greedily decode max_new tokens. Returns list[int]."""
        t0 = time.time()
        for i, t in enumerate(tokens):
            self.step(int(t), pos0 + i)
        pre = time.time() - t0
        if verbose:
            print(f"prefill {len(tokens)} tok in {pre:.2f}s ({len(tokens)/pre:.1f} tok/s)",
                  flush=True)
        pos = pos0 + len(tokens)
        out = []
        t0 = time.time()
        nxt = self.next_token_fast()
        for j in range(max_new):
            out.append(nxt)
            if nxt == EOS_ID or j == max_new - 1:
                break
            self.step(nxt, pos)
            pos += 1
            nxt = self.next_token_fast()
        dt = time.time() - t0
        if verbose:
            print(f"decode {len(out)} tok in {dt:.2f}s ({len(out)/max(dt,1e-9):.1f} tok/s)",
                  flush=True)
        return out
