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

from kernels import MuseGPU, ptr_add
from dflash import DFlash, DEFAULT_DRAFT_DIR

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
TAP_LAYERS = {1: 0, 13: 1, 25: 2, 37: 3, 49: 4}
TAP_DIM = 5 * HIDDEN
ROPE_THETA = 500000.0
OUTPUT_MULTIPLIER = 0.19611613513818404
FINAL_LOGIT_SOFTCAP = 20.0
BOS_ID = 200000
EOS_ID = 200001
PAD_ID = 200018


class _ShardReader:
    """Raw safetensors reader for the target shards (FP16/U8/BF16/FP32).

    Reads header + tensor bytes with numpy only, so the runtime does not need
    torch or the safetensors package (the weight layout is fixed by the
    checkpoint spec: uint8 packed nibbles, fp16 scales/offsets, BF16 norms).
    """
    _DTYPES = {"U8": np.uint8, "F16": np.float16, "F32": np.float32,
               "I32": np.int32, "I64": np.int64}

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            hlen = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(hlen))
        self.data_start = 8 + hlen
        self.header = {k: v for k, v in header.items() if k != "__metadata__"}

    def get(self, name):
        e = self.header[name]
        dtype, shape = e["dtype"], tuple(e["shape"])
        a, b = e["data_offsets"]
        if dtype == "BF16":
            u = np.fromfile(self.path, dtype=np.uint16, count=(b - a) // 2,
                            offset=self.data_start + a)
            return (u.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        np_dt = self._DTYPES.get(dtype)
        if np_dt is None:
            raise ValueError(f"unsupported safetensors dtype {dtype} for {name}")
        arr = np.fromfile(self.path, dtype=np_dt, count=(b - a) // np.dtype(np_dt).itemsize,
                          offset=self.data_start + a)
        return arr.reshape(shape)


class Layer:
    pass


class Engine:
    def __init__(self, max_seq=32768, device=0, verbose=True, load_weights=True,
                 dflash=None):
        self.verbose = verbose
        self.max_seq = max_seq
        self.g = MuseGPU(device)
        if verbose:
            free, total = self.g.mem_info()
            print(f"GPU {self.g.name}  free {free/2**20:.0f}/{total/2**20:.0f} MiB", flush=True)
        self.layers = []
        self.draft = None
        if load_weights:
            self._load_weights()
        self._alloc_buffers()
        self._build_tables()
        self.draft_enabled = False
        if dflash is None:
            dflash = (DEFAULT_DRAFT_DIR / "model.safetensors").exists()
        if dflash and load_weights:
            self.draft_taps_prefill = self.g.alloc((SLIDING_WINDOW + 16) * TAP_DIM * 2)
            self.g.memset0(self.draft_taps_prefill, (SLIDING_WINDOW + 16) * TAP_DIM * 2)
            self.draft_taps_verify = self.g.alloc(16 * TAP_DIM * 2)
            self.g.memset0(self.draft_taps_verify, 16 * TAP_DIM * 2)
            self.draft = DFlash(self, verbose=verbose)
            self.draft_enabled = True
        if verbose:
            free, total = self.g.mem_info()
            extra = " + DFlash drafter" if self.draft_enabled else ""
            print(f"loaded{extra}: free {free/2**20:.0f}/{total/2**20:.0f} MiB", flush=True)

    # ------------------------------------------------------------------ load
    def _load_weights(self):
        t0 = time.time()
        index = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())["weight_map"]
        shards = {}

        def get(name):
            shard = index[name]
            f = shards.get(shard)
            if f is None:
                f = _ShardReader(MODEL_DIR / shard)
                shards[shard] = f
            return f.get(name)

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
                wp = np.ascontiguousarray(get(prefix + ".weight_packed"), dtype=np.uint8)
                ws = np.ascontiguousarray(get(prefix + ".weight_scale"), dtype=np.float16)
                wo = np.ascontiguousarray(get(prefix + ".weight_offset"), dtype=np.float16)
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
            t = np.asarray(get(name), dtype=np.float32)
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
            # linear absolute-position KV cache (sliding layers read only the
            # last SLIDING_WINDOW entries via pointer offset in attn)
            L.kc = g.alloc(self.max_seq * KV_DIM * 4)
            L.vc = g.alloc(self.max_seq * KV_DIM * 4)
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
        self.attn_part = g.alloc(32 * 32 * 8 * 132 * 4)   # split-K attention partials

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
            g.kv_copy(kp, vp, ptr_add(L.kc, pos * KV_DIM * 4),
                      ptr_add(L.vc, pos * KV_DIM * 4), KV_DIM)
            # same warp attention kernel as prefill (T=1) so prefill and
            # decode share one fp32 reduction order
            g.attn_splitK(qp, L.kc, L.vc, self.attn_part, self.attn_out, pos, 1,
                          QKVG_DIM, Q_DIM, HEAD_DIM, N_Q // N_KV, N_KV, 8,
                          ATTN_SCALE, L.local, SLIDING_WINDOW)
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

    # --------------------------------------------------------------- prefill
    def _alloc_prefill(self, tmax=128):
        if getattr(self, "pf_tmax", 0) >= tmax:
            return
        g = self.g
        sizes = {
            "pf_x": tmax * HIDDEN * 4,
            "pf_h": tmax * HIDDEN * 4,
            "pf_qkvg": tmax * QKVG_DIM * 4,
            "pf_attn": tmax * Q_DIM * 4,
            "pf_gated": tmax * Q_DIM * 4,
            "pf_o": tmax * HIDDEN * 4,
            "pf_gu": tmax * GU_DIM * 4,
            "pf_mlp": tmax * INTER * 4,
            "pf_xq2": tmax * INTER,
            "pf_xs": tmax * (INTER // 256) * 4,
            "pf_xsc": tmax * 4,
            "pf_tok": tmax * 4,
            "vf_logits": 32 * VOCAB * 4,
            "vf_out": 32 * 4,
            "pf_part": 4 * 16 * QKVG_DIM * 4,
        }
        for name, nb in sizes.items():
            buf = g.alloc(nb)
            g.memset0(buf, nb)
            setattr(self, name, buf)
        self.pf_tmax = tmax

    def _forward_batch(self, ids, pos0, mma=True, tb=8, tile_row=None, tmax=128,
                       mma16=False, taps=None, tap_row0=None, tap_maxrows=None):
        """Run tokens [ids] at absolute positions pos0..pos0+T-1 through the
        batched kernels; leaves hidden states in self.pf_x [Tpad, HIDDEN].
        mma16 uses 16-token INT8 MMA tiles; taps captures BF16 hidden states
        after layers 1/13/25/37/49 into [max_rows, 5, HIDDEN]."""
        g = self.g
        T = min(len(ids), tmax)
        if mma16:
            mma = True
            tile = 16
        else:
            tile = tile_row if tile_row else (32 if mma else tb)
        Tpad = ((T + tile - 1) // tile) * tile
        arr = np.zeros(Tpad, dtype=np.uint32)
        arr[:T] = ids[:T]
        g.h2d(self.pf_tok, arr)
        x, h = self.pf_x, self.pf_h
        qkvg, xq2, xs, xsc = self.pf_qkvg, self.pf_xq2, self.pf_xs, self.pf_xsc
        qp = qkvg
        kp = ptr_add(qkvg, Q_DIM * 4)
        vp = ptr_add(qkvg, (Q_DIM + KV_DIM) * 4)
        gp = ptr_add(qkvg, (Q_DIM + 2 * KV_DIM) * 4)

        g.embed_norm_rows(self.embed[0], self.embed[1], self.embed[2],
                          self.pf_tok, x, Tpad, HIDDEN, RMS_EPS)
        if mma:
            g.rmsnorm_w_quant_rows_canon(x, self.layers[0].in_norm, xq2, xs, xsc,
                                         Tpad, HIDDEN, RMS_EPS)
        for li, L in enumerate(self.layers):
            if mma:
                if mma16:
                    g.q4gemm_mma16_sk(L.qkvg[0], L.qkvg[1], L.qkvg[2], xq2, xs, xsc,
                                      self.pf_part, qkvg, QKVG_DIM, HIDDEN, nsplit=2)
                else:
                    g.q4gemm_mma32(L.qkvg[0], L.qkvg[1], L.qkvg[2], xq2, xs, xsc, qkvg,
                                   QKVG_DIM, HIDDEN, Tpad)
                g.qknorm_rope_kv_rows(qp, kp, vp, L.kc, L.vc, self.cos_tab, self.sin_tab,
                                      pos0, T, QKVG_DIM, N_Q, N_KV, QK_SCALE_FACTOR,
                                      RMS_EPS, L.local)
                if T <= 32:
                    g.attn_splitK(qp, L.kc, L.vc, self.attn_part, self.pf_attn, pos0, T,
                                  QKVG_DIM, Q_DIM, HEAD_DIM, N_Q // N_KV, N_KV, 8,
                                  ATTN_SCALE, L.local, SLIDING_WINDOW)
                else:
                    g.attn_warp_prefill(qp, L.kc, L.vc, self.pf_attn, pos0, T,
                                        QKVG_DIM, Q_DIM, HEAD_DIM, N_Q // N_KV, N_KV,
                                        ATTN_SCALE, L.local, SLIDING_WINDOW)
                g.sigmoid_mul_quant_strided(self.pf_attn, gp, xq2, xs, xsc,
                                            Tpad, QKVG_DIM)
                if mma16:
                    g.q4gemm_mma16_sk_raw(L.o[0], L.o[1], L.o[2], xq2, xs, xsc,
                                          self.pf_part, HIDDEN, Q_DIM, nsplit=3)
                    g.post_add_pre_quant_part3(self.pf_part, xsc, L.post_attn_norm,
                                               x, L.pre_ffn_norm, h, xq2, xs,
                                               Tpad, HIDDEN, POST_EPS, RMS_EPS)
                    g.q4gemm_mma16(L.mlpg[0], L.mlpg[1], L.mlpg[2], xq2, xs, xsc,
                                   self.pf_gu, GU_DIM, HIDDEN, Tpad)
                else:
                    g.q4gemm_mma32(L.o[0], L.o[1], L.o[2], xq2, xs, xsc, self.pf_o,
                                   HIDDEN, Q_DIM, Tpad)
                    g.post_add_pre_quant_rows(self.pf_o, L.post_attn_norm, x,
                                              L.pre_ffn_norm, h, xq2, xs, xsc,
                                              Tpad, HIDDEN, POST_EPS, RMS_EPS)
                    g.q4gemm_mma32(L.mlpg[0], L.mlpg[1], L.mlpg[2], xq2, xs, xsc,
                                   self.pf_gu, GU_DIM, HIDDEN, Tpad)
                g.silu_mul_quant_split(self.pf_gu, self.pf_mlp, xq2, xs, xsc,
                                       INTER, Tpad, GU_DIM)
                if mma16:
                    g.q4gemm_mma16_sk_raw(L.mlp_down[0], L.mlp_down[1], L.mlp_down[2],
                                          xq2, xs, xsc, self.pf_part, HIDDEN, INTER,
                                          nsplit=3)
                    if li < N_LAYERS - 1:
                        g.post_add_pre_quant_part3(self.pf_part, xsc, L.post_ffn_norm,
                                                   x, self.layers[li + 1].in_norm, h,
                                                   xq2, xs, Tpad, HIDDEN,
                                                   POST_EPS, RMS_EPS)
                    else:
                        g.gemm_split_reduce(self.pf_part, self.pf_o, xsc, HIDDEN, 3)
                        g.post_norm_add_rows(self.pf_o, L.post_ffn_norm, x,
                                             Tpad, HIDDEN, POST_EPS)
                else:
                    g.q4gemm_mma32(L.mlp_down[0], L.mlp_down[1], L.mlp_down[2],
                                   xq2, xs, xsc, self.pf_o, HIDDEN, INTER, Tpad)
                    if li < N_LAYERS - 1:
                        g.post_add_pre_quant_rows(self.pf_o, L.post_ffn_norm, x,
                                                  self.layers[li + 1].in_norm, h,
                                                  xq2, xs, xsc, Tpad, HIDDEN,
                                                  POST_EPS, RMS_EPS)
                    else:
                        g.post_norm_add_rows(self.pf_o, L.post_ffn_norm, x,
                                             Tpad, HIDDEN, POST_EPS)
            else:
                g.rmsnorm_w_quant_rows(x, L.in_norm, h, xq2, xs, xsc, Tpad, HIDDEN, RMS_EPS)
                g.q4gemm(L.qkvg[0], L.qkvg[1], L.qkvg[2], xq2, xs, xsc, qkvg,
                         QKVG_DIM, HIDDEN, Tpad, tb=tb)
                g.qknorm_rows(qp, kp, N_Q, HEAD_DIM, QKVG_DIM, QK_SCALE_FACTOR,
                              RMS_EPS, Tpad)
                if L.local:
                    g.rope_rows(qp, kp, self.cos_tab, self.sin_tab, pos0,
                                QKVG_DIM, N_Q, HEAD_DIM, Tpad)
                g.kv_copy_rows(kp, vp, L.kc, L.vc, pos0, T, QKVG_DIM)
                if T <= 32:
                    g.attn_splitK(qp, L.kc, L.vc, self.attn_part, self.pf_attn, pos0, T,
                                  QKVG_DIM, Q_DIM, HEAD_DIM, N_Q // N_KV, N_KV, 8,
                                  ATTN_SCALE, L.local, SLIDING_WINDOW)
                else:
                    g.attn_warp_prefill(qp, L.kc, L.vc, self.pf_attn, pos0, T,
                                        QKVG_DIM, Q_DIM, HEAD_DIM, N_Q // N_KV, N_KV,
                                        ATTN_SCALE, L.local, SLIDING_WINDOW)
                g.sigmoid_mul_strided(self.pf_attn, gp, self.pf_gated,
                                      Q_DIM, Tpad, QKVG_DIM)
                g.quant8_rows_perm(self.pf_gated, xq2, xs, xsc, Tpad, Q_DIM)
                g.q4gemm(L.o[0], L.o[1], L.o[2], xq2, xs, xsc, self.pf_o,
                         HIDDEN, Q_DIM, Tpad, tb=tb)
                g.post_add_pre_rows(self.pf_o, L.post_attn_norm, x, L.pre_ffn_norm, h,
                                    Tpad, HIDDEN, POST_EPS, RMS_EPS)
                g.quant8_rows_perm(h, xq2, xs, xsc, Tpad, HIDDEN)
                g.q4gemm(L.mlpg[0], L.mlpg[1], L.mlpg[2], xq2, xs, xsc, self.pf_gu,
                         GU_DIM, HIDDEN, Tpad, tb=tb)
                g.silu_mul_split(self.pf_gu, self.pf_mlp, INTER, Tpad, GU_DIM)
                g.quant8_rows_perm(self.pf_mlp, xq2, xs, xsc, Tpad, INTER)
                g.q4gemm(L.mlp_down[0], L.mlp_down[1], L.mlp_down[2], xq2, xs, xsc,
                         self.pf_o, HIDDEN, INTER, Tpad, tb=tb)
                g.post_norm_add_rows(self.pf_o, L.post_ffn_norm, x, Tpad, HIDDEN, POST_EPS)
            if getattr(self, 'bf16_residual', False):
                g.round_bf16_rows(x, Tpad, HIDDEN)
            if taps is not None and li in TAP_LAYERS:
                g.capture_taps(x, taps, T, TAP_LAYERS[li], pos0,
                               tap_row0, tap_maxrows)
        g.sync()
        return T, Tpad

    def _prefill_chunk(self, ids, pos0, tb=8, tmax=128, mma=True,
                       taps=None, tap_row0=None, tap_maxrows=None):
        """Process one chunk of <= tmax tokens; leaves logits for the last token."""
        T, Tpad = self._forward_batch(ids, pos0, mma=mma, tb=tb, tmax=tmax,
                                      taps=taps, tap_row0=tap_row0,
                                      tap_maxrows=tap_maxrows)
        g = self.g
        last = T - 1
        g.rmsnorm_w(ptr_add(self.pf_x, last * HIDDEN * 4), self.final_norm, self.h,
                    HIDDEN, RMS_EPS)
        g.quant8(self.h, self.xq, self.xs, self.xsc, HIDDEN)
        g.q4gemv_v2(self.lm[0], self.lm[1], self.lm[2], self.xq, self.xs,
                    self.logits, VOCAB, HIDDEN, self.xsc)
        g.sync()

    def verify_batch(self, tokens, pos0, reverse=False):
        """Batched target verification: feed `tokens` (<= 32) at pos0.. and
        return the greedy next-token id for each position (logits at pos0+i
        predict the token at pos0+i+1). The KV cache is written for all T
        input tokens; the caller treats only the accepted prefix as valid."""
        tokens = [int(t) for t in tokens]
        if not (1 <= len(tokens) <= 32):
            raise ValueError("verify_batch supports 1..32 tokens")
        self._alloc_prefill(32)
        g = self.g
        T, Tpad = self._forward_batch(tokens, pos0, mma=True, tile_row=32, tmax=32)
        g.rmsnorm_w_rows(self.pf_x, self.final_norm, self.pf_h, Tpad, HIDDEN, RMS_EPS)
        g.quant8_rows(self.pf_h, self.pf_xq2, self.pf_xs, self.pf_xsc, Tpad, HIDDEN)
        g.q4gemm_mma32(self.lm[0], self.lm[1], self.lm[2], self.pf_xq2, self.pf_xs,
                       self.pf_xsc, self.vf_logits, VOCAB, HIDDEN, Tpad)
        g.argmax_softcap_rows(self.vf_logits, self.vf_out, Tpad, VOCAB,
                              OUTPUT_MULTIPLIER, FINAL_LOGIT_SOFTCAP)
        g.sync()
        out = np.empty(Tpad, dtype=np.int32)
        g.d2h(self.vf_out, out)
        return [int(x) for x in out[:T]]

    def prefill(self, tokens, pos0=0, chunk=128, tb=8, mma=True, verbose=False,
                taps=None, tap_row0=None, tap_maxrows=None):
        """Batched prefill of `tokens` starting at absolute position pos0.

        Fills the KV cache and leaves the logits for the last token in
        `self.logits` (ready for next_token_fast() / final_logits() / step()).
        Optional `taps` captures BF16 taps after layers 1/13/25/37/49.
        """
        tokens = [int(t) for t in tokens]
        if not tokens:
            raise ValueError("empty prefill")
        if pos0 + len(tokens) > self.max_seq:
            raise ValueError("prefill exceeds max_seq")
        tile = 32 if mma else tb
        # capacity must cover chunk rows padded up to the GEMM token tile
        self._alloc_prefill(max(32, ((chunk + tile - 1) // tile) * tile))
        t0 = time.time()
        done = 0
        while done < len(tokens):
            n = min(chunk, len(tokens) - done)
            self._prefill_chunk(tokens[done:done + n], pos0 + done, tb=tb, mma=mma,
                                taps=taps, tap_row0=tap_row0, tap_maxrows=tap_maxrows)
            done += n
            if verbose:
                print(f"  prefill {done}/{len(tokens)} tok ({done/(time.time()-t0):.1f} tok/s)",
                      flush=True)
        if verbose:
            dt = time.time() - t0
            print(f"prefill {len(tokens)} tok in {dt:.2f}s ({len(tokens)/dt:.1f} tok/s)",
                  flush=True)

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

    # ------------------------------------------------------ speculative decode
    def greedy_spec(self, tokens, max_new=64, pos0=0, draft_k=8, use_draft=True,
                    verbose=False, stop_ids=(EOS_ID,)):
        """Greedy decoding with a zero-model suffix/n-gram drafter verified by
        `verify_batch` (batched MMA target pass, up to 32 tokens per round).

        The drafter looks up the longest matching suffix (2-4 tokens) in the
        history and proposes up to draft_k following tokens. Every round costs
        one batched forward of [tok] + draft; accepted drafts advance the KV
        cache directly, the first mismatch is corrected from the target logits.
        If drafting yields zero accepted tokens repeatedly, it backs off to the
        batch-1 decode path for a few tokens (no loss, avoids wasted passes).
        """
        tokens = [int(t) for t in tokens]
        if pos0 + len(tokens) > self.max_seq:
            raise ValueError("prompt exceeds max_seq")
        self.prefill(tokens, pos0=pos0, mma=True)
        q_last = pos0 + len(tokens) - 1

        history = []
        ng = {n: {} for n in (4, 3, 2)}

        def hist_add(t):
            history.append(t)
            L = len(history)
            for n in (4, 3, 2):
                if L > n:
                    key = tuple(history[L - 1 - n:L - 1])
                    ng[n][key] = L - 1

        for t in tokens:
            hist_add(int(t))

        def propose(K):
            if not use_draft or K <= 0:
                return []
            L = len(history)
            for n in (4, 3, 2):
                if L < n:
                    continue
                idx = ng[n].get(tuple(history[L - n:L]))
                if idx is not None and idx < L:
                    draft = history[idx:min(L, idx + K)]
                    if draft:
                        return list(draft)
            return []

        tok = self.next_token_fast()
        out = []
        zero_streak = 0
        skip_left = 0
        rounds = 0
        draft_rounds = 0
        draft_tokens = 0
        draft_accepted = 0
        stop_ids = tuple(int(x) for x in stop_ids)
        t_start = time.time()
        while len(out) < max_new:
            out.append(tok)
            hist_add(tok)
            if len(out) >= max_new or tok in stop_ids:
                break
            draft = []
            if skip_left > 0:
                skip_left -= 1
            else:
                draft = propose(draft_k)
                if draft:
                    max_k = min(len(draft), 30)
                    draft = draft[:max_k]
                    # capacity guard
                    room = self.max_seq - (q_last + 1 + len(draft) + 1)
                    if room < 0:
                        draft = []
            if draft:
                verify_toks = [tok] + draft
                if q_last + 1 + len(verify_toks) > self.max_seq:
                    draft = []
            if draft:
                args = self.verify_batch(verify_toks, q_last + 1)
                K = len(draft)
                m = 0
                while m < K and args[m] == draft[m]:
                    m += 1
                corr = args[m]
                take = min(m, max_new - len(out))
                hit_stop = False
                for d in draft[:take]:
                    out.append(d)
                    hist_add(d)
                    if d in stop_ids:
                        hit_stop = True
                        break
                draft_rounds += 1
                draft_tokens += K
                draft_accepted += m
                rounds += 1
                q_last = q_last + 1 + m
                tok = corr
                if len(out) >= max_new or hit_stop:
                    break
                if m == 0:
                    zero_streak += 1
                    skip_left = 12
                    if zero_streak >= 3:
                        skip_left = 10 ** 9   # drafter is not helping here
                else:
                    zero_streak = 0
            else:
                self.step(tok, q_last + 1)
                q_last += 1
                tok = self.next_token_fast()
                rounds += 1
        dt = time.time() - t_start
        self.last_spec_stats = dict(
            seconds=dt, tokens=len(out), tok_s=len(out) / max(dt, 1e-9),
            rounds=rounds, draft_rounds=draft_rounds,
            draft_tokens=draft_tokens, accepted=draft_accepted,
            acceptance=(draft_accepted / draft_tokens) if draft_tokens else 0.0)
        if verbose:
            st = self.last_spec_stats
            print(f"decode {st['tokens']} tok in {st['seconds']:.2f}s ({st['tok_s']:.1f} tok/s) | "
                  f"rounds={st['rounds']} draft_rounds={st['draft_rounds']} "
                  f"draft_tokens={st['draft_tokens']} accepted={st['accepted']} acc={st['acceptance']:.2f}",
                  flush=True)
        return out

    def verify_dflash(self, tokens, pos0, taps_buf):
        """Verify a 16-token DFlash block at positions pos0..pos0+15.

        Writes candidate hidden taps for layers 1/13/25/37/49 into
        `taps_buf` [16, 5, HIDDEN] BF16 and returns the 16 greedy target
        tokens (row i predicts the token at pos0+i+1). The target KV cache
        is written for all 16 rows (accepted prefix is pos0..pos0+count-1)."""
        tokens = [int(t) for t in tokens]
        if len(tokens) != 16:
            raise ValueError("verify_dflash requires exactly 16 tokens")
        self._alloc_prefill(32)
        g = self.g
        self._forward_batch(tokens, pos0, mma=True, mma16=True, tmax=16,
                            taps=taps_buf, tap_row0=pos0, tap_maxrows=16)
        g.rmsnorm_w_rows(self.pf_x, self.final_norm, self.pf_h, 16, HIDDEN, RMS_EPS)
        g.quant8_rows(self.pf_h, self.pf_xq2, self.pf_xs, self.pf_xsc, 16, HIDDEN)
        g.q4gemm_mma16(self.lm[0], self.lm[1], self.lm[2], self.pf_xq2, self.pf_xs,
                       self.pf_xsc, self.vf_logits, VOCAB, HIDDEN, cols=128)
        g.argmax_softcap_rows(self.vf_logits, self.vf_out, 16, VOCAB,
                              OUTPUT_MULTIPLIER, FINAL_LOGIT_SOFTCAP)
        g.sync()
        out = np.empty(16, dtype=np.int32)
        g.d2h(self.vf_out, out)
        return [int(x) for x in out]

    def greedy_dflash(self, tokens, max_new=64, pos0=0, verbose=False,
                      stop_ids=(EOS_ID,)):
        """Greedy decoding with the DFlash-2 assistant drafter.

        Prefill the prompt while capturing target taps for the last 2048
        positions into the draft KV ring, then each round proposes a
        16-token block (anchor + 15) and verifies it with one 16-token
        tensor-core target pass; accepted prefix tokens advance the target
        KV cache and feed their taps back into the draft ring."""
        if self.draft is None:
            raise RuntimeError("DFlash assistant weights not loaded")
        tokens = [int(t) for t in tokens]
        if pos0 + len(tokens) > self.max_seq:
            raise ValueError("prompt exceeds max_seq")
        stop_ids = tuple(int(x) for x in stop_ids)
        t_start = time.time()
        cap_rows = min(len(tokens), SLIDING_WINDOW)
        tap_start = pos0 + len(tokens) - cap_rows
        self.prefill(tokens, pos0=pos0, mma=True,
                     taps=self.draft_taps_prefill, tap_row0=tap_start,
                     tap_maxrows=cap_rows)
        self.draft.init_context(self.draft_taps_prefill, tap_start, cap_rows)
        tok = self.next_token_fast()
        out = [tok]
        pos_anchor = pos0 + len(tokens)
        rounds = 0
        accepted = 0
        proposed = 0
        t_decode = time.time()
        hit_stop = (len(out) >= max_new) or (tok in stop_ids)
        while not hit_stop:
            # Near the context end fall back to a single-token target step.
            if pos_anchor + 16 > self.max_seq:
                if pos_anchor >= self.max_seq:
                    break
                self.step(tok, pos_anchor)
                pos_anchor += 1
                tok = self.next_token_fast()
                out.append(tok)
                if len(out) >= max_new or tok in stop_ids:
                    break
                continue
            ids = self.draft.generate(pos_anchor, tok)
            target = self.verify_dflash(ids, pos_anchor, self.draft_taps_verify)
            new = []
            matches = 0
            for i in range(16):
                nxt = target[i]
                new.append(nxt)
                if nxt in stop_ids:
                    hit_stop = True
                    break
                if len(out) + len(new) >= max_new:
                    break
                if i == 15:
                    break
                if nxt != ids[i + 1]:
                    break
                matches += 1
            rounds += 1
            accepted += matches
            proposed += 15
            out.extend(new)
            if hit_stop or len(out) >= max_new:
                break
            count = len(new)
            self.draft.append_context(self.draft_taps_verify, pos_anchor, count)
            pos_anchor += count
            tok = new[-1]
        dt_decode = time.time() - t_decode
        self.last_spec_stats = dict(
            seconds=dt_decode, tokens=len(out), tok_s=len(out) / max(dt_decode, 1e-9),
            rounds=rounds, draft_rounds=rounds, draft_tokens=proposed,
            accepted=accepted,
            acceptance=(accepted / proposed) if proposed else 0.0,
            total_seconds=time.time() - t_start)
        if verbose:
            st = self.last_spec_stats
            print(f"dflash decode {st['tokens']} tok in {st['seconds']:.2f}s "
                  f"({st['tok_s']:.1f} tok/s) | rounds={st['rounds']} "
                  f"accepted={st['accepted']}/{st['draft_tokens']} "
                  f"acc={st['acceptance']:.2f}", flush=True)
        return out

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
