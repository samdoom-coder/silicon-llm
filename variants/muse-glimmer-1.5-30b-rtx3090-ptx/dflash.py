#!/usr/bin/env python3
"""DFlash-2 assistant drafter (Muse Glimmer 1.5 30B INT4-assistant) for the
Stage 4 PTX engine.

Weight layout (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant):
  fractional_q4 (uint4 packed low-nibble-even-col, fp16 scale/offset per 256)
  on fc + per-layer q/k/v/o/gate/up/down (36 matrices); BF16 activations/KV;
  45 unquantized BF16 tensors (selector, conv kernels/projections, norms).
The drafter is a 5-layer bidirectional block model with sliding-window
context (2048): committed target hidden taps from layers 1/13/25/37/49 are
projected to context K/V in a ring cache; each round embeds [anchor, mask x15]
and proposes 15 tokens with the LM-head top-16 candidate selector. Target
verification (Engine.verify_dflash) accepts a prefix and feeds back taps.
"""
import ctypes
import json
import os
import time
from pathlib import Path

import numpy as np

from dflash_kernels import HIDDEN as _H, INTER as _I, KV_DIM as _KV, VOCAB as _V

HIDDEN = 6656
INTER = 19968
KV_DIM = 1024
VOCAB = 202048
N_LAYERS = 5
WINDOW = 2048
MASK_ID = 201818
DRAFT_EPS = 1e-5
FC_K = 5 * HIDDEN
QKV_N = 4096 + 2 * KV_DIM      # 6144
GU_N = 2 * INTER               # 39936

DEFAULT_DRAFT_DIR = Path(os.environ.get("MUSE_ASSISTANT_DIR", "/root/muse-int4-assistant"))
NULL = ctypes.c_void_p(0)


class _Safetensors:
    """Minimal raw-byte safetensors reader (no torch / bfloat16 numpy dtype)."""

    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            hlen = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(hlen))
        self.data_start = 8 + hlen
        self.header = {k: v for k, v in header.items() if k != "__metadata__"}

    def info(self, name):
        e = self.header[name]
        return e["dtype"], tuple(e["shape"]), e["data_offsets"]

    def arr(self, name, dtype):
        _, shape, (a, b) = self.info(name)
        return np.memmap(self.path, dtype=dtype, mode="r",
                         offset=self.data_start + a, shape=shape)


class _LayerW:
    pass


class DFlash:
    def __init__(self, engine, model_dir=None, verbose=False):
        t0 = time.time()
        self.eng = engine
        self.g = g = engine.g
        self.verbose = verbose
        self.dir = Path(model_dir) if model_dir else DEFAULT_DRAFT_DIR
        self.W = WINDOW
        self.max_seq = engine.max_seq
        self._load_weights()
        self._alloc_buffers()
        self.ctx_pos = 0
        if verbose:
            free, _ = g.mem_info()
            print(f"dflash weights loaded in {time.time()-t0:.1f}s "
                  f"(gpu free {free/2**20:.0f} MiB)", flush=True)

    # ------------------------------------------------------------- weights
    def _load_weights(self):
        st = _Safetensors(self.dir / "model.safetensors")
        g = self.g

        def up_bytes(arr, dtype=None):
            arr = np.ascontiguousarray(arr)
            if arr.dtype == np.uint16 or arr.dtype == np.uint8 or arr.dtype == np.float16:
                pass
            d = g.alloc(arr.nbytes)
            g.h2d(d, arr)
            return d

        def bf16(name):
            a = st.arr(name, np.uint16)
            return up_bytes(a)

        def q4(prefix):
            wp = st.arr(prefix + ".weight_packed", np.uint8)
            ws = st.arr(prefix + ".weight_scale", np.float16)
            wo = st.arr(prefix + ".weight_offset", np.float16)
            return up_bytes(wp), up_bytes(ws), up_bytes(wo)

        def q4_concat(prefixes, rows):
            wps, wss, wos = [], [], []
            for p in prefixes:
                wps.append(np.asarray(st.arr(p + ".weight_packed", np.uint8)))
                wss.append(np.asarray(st.arr(p + ".weight_scale", np.float16)))
                wos.append(np.asarray(st.arr(p + ".weight_offset", np.float16)))
            wp = np.concatenate(wps, axis=0)
            ws = np.concatenate(wss, axis=0)
            wo = np.concatenate(wos, axis=0)
            assert wp.shape[0] == rows and ws.shape[0] == rows and wo.shape[0] == rows
            del wps, wss, wos
            return up_bytes(wp), up_bytes(ws), up_bytes(wo)

        self.fc = q4("fc")
        self.hidden_norm = bf16("hidden_norm.weight")
        self.final_norm = bf16("norm.weight")
        self.selector_proj = bf16("candidate_selector.hidden_projection.weight")
        self.pred_cb = bf16("candidate_selector.predecessor_codebook")
        self.succ_cb = bf16("candidate_selector.successor_codebook")
        self.layers = []
        for l in range(N_LAYERS):
            p = f"layers.{l}."
            L = _LayerW()
            L.qkv = q4_concat([p + "self_attn.q_proj", p + "self_attn.k_proj",
                               p + "self_attn.v_proj"], QKV_N)
            L.kv = q4_concat([p + "self_attn.k_proj", p + "self_attn.v_proj"], 2 * KV_DIM)
            L.o = q4(p + "self_attn.o_proj")
            L.gu = q4_concat([p + "mlp.gate_proj", p + "mlp.up_proj"], GU_N)
            L.down = q4(p + "mlp.down_proj")
            L.input_norm = bf16(p + "input_layernorm.weight")
            L.post_norm = bf16(p + "post_attention_layernorm.weight")
            L.q_norm = bf16(p + "self_attn.q_norm.weight")
            L.k_norm = bf16(p + "self_attn.k_norm.weight")
            L.attn_base = bf16(p + "attention_conv.base_kernel")
            L.attn_proj = bf16(p + "attention_conv.kernel_projection.weight")
            L.mlp_base = bf16(p + "mlp_conv.base_kernel")
            L.mlp_proj = bf16(p + "mlp_conv.kernel_projection.weight")
            self.layers.append(L)

    # ------------------------------------------------------------- buffers
    def _alloc_buffers(self):
        g = self.g
        W = self.W
        self.kc_layers = []
        self.vc_layers = []
        slot_bytes = W * KV_DIM * 2
        for _ in range(N_LAYERS):
            kc = g.alloc(slot_bytes)
            vc = g.alloc(slot_bytes)
            g.memset0(kc, slot_bytes)
            g.memset0(vc, slot_bytes)
            self.kc_layers.append(kc)
            self.vc_layers.append(vc)
        self.d_x = g.alloc(16 * HIDDEN * 2)
        self.d_norm = g.alloc(16 * HIDDEN * 2)
        self.d_prepared = g.alloc(16 * HIDDEN * 2)
        self.d_branch = g.alloc(16 * HIDDEN * 2)
        self.d_delta = g.alloc(16 * 1664 * 2)
        self.d_qkv = g.alloc(16 * QKV_N * 2)
        self.d_attn = g.alloc(16 * 4096 * 2)
        self.d_gu = g.alloc(16 * GU_N * 2)
        self.d_mlp = g.alloc(16 * INTER * 2)
        self.d_ctx_fc = g.alloc(16 * HIDDEN * 2)
        self.d_ctx_norm = g.alloc(16 * HIDDEN * 2)
        self.d_ctx_kv = g.alloc(16 * 2 * KV_DIM * 2)
        self.d_h = g.alloc(16 * HIDDEN * 2)
        self.d_logits = g.alloc(16 * VOCAB * 2)
        self.d_gate = g.alloc(16 * 256 * 2)
        self.d_cand_scores = g.alloc(16 * 16 * 4)
        self.d_cand_ids = g.alloc(16 * 16 * 4)
        self.d_pair_scores = g.alloc(15 * 256 * 4)
        self.d_ids = g.alloc(16 * 4)
        self.d_xq = g.alloc(16 * FC_K)          # int8 activation scratch (max K=5H)
        self.d_xs = g.alloc(16 * (FC_K // 256) * 4)
        self.d_xsc = g.alloc(16 * 4)
        self.d_split_scores = g.alloc(15 * 8 * 16 * 4)
        self.d_split_ids = g.alloc(15 * 8 * 16 * 4)
        self.d_part = g.alloc(3 * 16 * HIDDEN * 4)
        # Default W4A8 draft linears; MUSE_DFLASH_A16=1 forces the exact
        # W4A16 BF16 kernels from the assistant checkpoint spec.
        self.use_a8 = os.environ.get("MUSE_DFLASH_A16", "") in ("", "0", "false", "False")


    # ------------------------------------------------------------- context
    def append_context(self, taps_ptr, pos_start, nrows):
        """Append nrows (1..16) committed target taps into the draft KV ring.

        taps_ptr points to [>=nrows, 5, HIDDEN] BF16 (row stride 5*HIDDEN).
        """
        if nrows <= 0:
            return
        assert nrows <= 16
        g = self.g
        if self.use_a8:
            self._append_context_a8(taps_ptr, pos_start, nrows)
            return
        self.g.w4a16_mma16(self.fc[0], self.fc[1], self.fc[2], taps_ptr,
                           self.d_ctx_fc, HIDDEN, FC_K, cols=128)
        g.rmsnorm_bf16_rows(self.d_ctx_fc, self.hidden_norm, self.d_ctx_norm,
                            16, HIDDEN, DRAFT_EPS)
        for l in range(N_LAYERS):
            L = self.layers[l]
            g.w4a16_mma16(L.kv[0], L.kv[1], L.kv[2], self.d_ctx_norm,
                          self.d_ctx_kv, 2 * KV_DIM, HIDDEN, cols=64)
            g.draft_ctx_kv(self.d_ctx_kv, L.k_norm, self.eng.cos_tab,
                           self.eng.sin_tab, self.kc_layers[l], self.vc_layers[l],
                           pos_start, nrows, self.W, DRAFT_EPS)

    def init_context(self, taps_ptr, pos_start, rows):
        """Populate the draft ring cache from ordered prefill taps [rows, 5H]."""
        done = 0
        while done < rows:
            n = min(16, rows - done)
            p = ctypes.c_void_p(taps_ptr.value + done * FC_K * 2)
            self.append_context(p, pos_start + done, n)
            done += n
        self.ctx_pos = pos_start + rows

    def _append_context_a8(self, taps_ptr, pos_start, nrows):
        g = self.g
        q = self.d_xq, self.d_xs, self.d_xsc
        g.quant8_rows_bf16(taps_ptr, q[0], q[1], q[2], 16, FC_K)
        g.q4gemm_mma16_sk_bf16(self.fc[0], self.fc[1], self.fc[2],
                               q[0], q[1], q[2], self.d_part, self.d_ctx_fc,
                               HIDDEN, FC_K, nsplit=3, cols=128)
        g.rmsnorm_bf16_rows(self.d_ctx_fc, self.hidden_norm, self.d_ctx_norm,
                            16, HIDDEN, DRAFT_EPS)
        g.quant8_rows_bf16(self.d_ctx_norm, q[0], q[1], q[2], 16, HIDDEN)
        for l in range(N_LAYERS):
            L = self.layers[l]
            g.q4gemm_mma16_sk_bf16(L.kv[0], L.kv[1], L.kv[2],
                                   q[0], q[1], q[2], self.d_part, self.d_ctx_kv,
                                   2 * KV_DIM, HIDDEN, nsplit=3, cols=64)
            g.draft_ctx_kv(self.d_ctx_kv, L.k_norm, self.eng.cos_tab,
                           self.eng.sin_tab, self.kc_layers[l], self.vc_layers[l],
                           pos_start, nrows, self.W, DRAFT_EPS)

    def _generate_a8(self, pos, anchor):
        g = self.g
        q = self.d_xq, self.d_xs, self.d_xsc
        ids = np.full(16, MASK_ID, dtype=np.uint32)
        ids[0] = int(anchor)
        g.h2d(self.d_ids, ids)
        g.embed_raw16(self.eng.embed[0], self.eng.embed[1], self.eng.embed[2],
                      self.d_ids, self.d_x, HIDDEN)
        for l in range(N_LAYERS):
            L = self.layers[l]
            g.rmsnorm_bf16_rows(self.d_x, L.input_norm, self.d_norm, 16, HIDDEN, DRAFT_EPS)
            g.dense_bf16_mma16(L.attn_proj, self.d_norm, self.d_delta, 1664, HIDDEN)
            g.dconv16(self.d_norm, self.d_delta, L.attn_base, self.d_prepared, NULL, 0)
            g.quant8_rows_bf16(self.d_prepared, q[0], q[1], q[2], 16, HIDDEN)
            g.q4gemm_mma16_sk_bf16(L.qkv[0], L.qkv[1], L.qkv[2],
                                   q[0], q[1], q[2], self.d_part, self.d_qkv,
                                   QKV_N, HIDDEN, nsplit=3, cols=128)
            g.draft_qk_rope16(self.d_qkv, L.q_norm, L.k_norm,
                              self.eng.cos_tab, self.eng.sin_tab, pos, DRAFT_EPS)
            g.draft_attn16(self.d_qkv, self.kc_layers[l], self.vc_layers[l],
                           self.d_attn, pos, self.W)
            g.quant8_rows_bf16(self.d_attn, q[0], q[1], q[2], 16, 4096)
            g.q4gemm_mma16_sk_bf16(L.o[0], L.o[1], L.o[2],
                                   q[0], q[1], q[2], self.d_part, self.d_branch,
                                   HIDDEN, 4096, nsplit=3, cols=128)
            g.dconv16(self.d_branch, self.d_delta, L.attn_base,
                      self.d_x, self.d_x, 1)
            g.rmsnorm_bf16_rows(self.d_x, L.post_norm, self.d_norm, 16, HIDDEN, DRAFT_EPS)
            g.dense_bf16_mma16(L.mlp_proj, self.d_norm, self.d_delta, 1664, HIDDEN)
            g.dconv16(self.d_norm, self.d_delta, L.mlp_base, self.d_prepared, NULL, 0)
            g.quant8_rows_bf16(self.d_prepared, q[0], q[1], q[2], 16, HIDDEN)
            g.q4gemm_mma16_bf16(L.gu[0], L.gu[1], L.gu[2],
                                q[0], q[1], q[2], self.d_gu,
                                GU_N, HIDDEN, cols=128)
            g.swiglu16(self.d_gu, self.d_mlp)
            g.quant8_rows_bf16(self.d_mlp, q[0], q[1], q[2], 16, INTER)
            g.q4gemm_mma16_sk_bf16(L.down[0], L.down[1], L.down[2],
                                   q[0], q[1], q[2], self.d_part, self.d_branch,
                                   HIDDEN, INTER, nsplit=3, cols=128)
            g.dconv16(self.d_branch, self.d_delta, L.mlp_base,
                      self.d_x, self.d_x, 1)
        g.rmsnorm_bf16_rows(self.d_x, self.final_norm, self.d_h, 16, HIDDEN, DRAFT_EPS)
        lm = self.eng.lm
        g.quant8_rows_bf16(self.d_h, q[0], q[1], q[2], 16, HIDDEN)
        g.q4gemm_mma16_bf16(lm[0], lm[1], lm[2], q[0], q[1], q[2],
                            self.d_logits, VOCAB, HIDDEN, cols=128)
        g.draft_top16_fast(self.d_logits, self.d_split_scores, self.d_split_ids, self.d_cand_scores, self.d_cand_ids, VOCAB)
        g.dense_bf16_mma16(self.selector_proj, self.d_h, self.d_gate, 256, HIDDEN)
        g.selector_pairs(self.pred_cb, self.succ_cb, self.d_gate,
                         self.d_cand_scores, self.d_cand_ids, self.d_pair_scores,
                         int(anchor))
        g.selector_choose(self.d_pair_scores, self.d_cand_scores, self.d_cand_ids,
                          self.d_ids, int(anchor))
        g.sync()
        out = np.empty(16, dtype=np.uint32)
        g.d2h(self.d_ids, out)
        return [int(x) for x in out]

    def generate(self, pos, anchor):
        """Propose [anchor, d1..d15] for the noise block at positions pos..pos+15."""
        g = self.g
        if self.use_a8:
            return self._generate_a8(pos, anchor)
        ids = np.full(16, MASK_ID, dtype=np.uint32)
        ids[0] = int(anchor)
        g.h2d(self.d_ids, ids)
        g.embed_raw16(self.eng.embed[0], self.eng.embed[1], self.eng.embed[2],
                      self.d_ids, self.d_x, HIDDEN)
        for l in range(N_LAYERS):
            L = self.layers[l]
            g.rmsnorm_bf16_rows(self.d_x, L.input_norm, self.d_norm, 16, HIDDEN, DRAFT_EPS)
            g.dense_bf16_mma16(L.attn_proj, self.d_norm, self.d_delta, 1664, HIDDEN)
            g.dconv16(self.d_norm, self.d_delta, L.attn_base, self.d_prepared, NULL, 0)
            g.w4a16_mma16(L.qkv[0], L.qkv[1], L.qkv[2], self.d_prepared,
                          self.d_qkv, QKV_N, HIDDEN, cols=128)
            g.draft_qk_rope16(self.d_qkv, L.q_norm, L.k_norm,
                              self.eng.cos_tab, self.eng.sin_tab, pos, DRAFT_EPS)
            g.draft_attn16(self.d_qkv, self.kc_layers[l], self.vc_layers[l],
                           self.d_attn, pos, self.W)
            g.w4a16_mma16(L.o[0], L.o[1], L.o[2], self.d_attn,
                          self.d_branch, HIDDEN, 4096, cols=128)
            g.dconv16(self.d_branch, self.d_delta, L.attn_base,
                      self.d_x, self.d_x, 1)
            g.rmsnorm_bf16_rows(self.d_x, L.post_norm, self.d_norm, 16, HIDDEN, DRAFT_EPS)
            g.dense_bf16_mma16(L.mlp_proj, self.d_norm, self.d_delta, 1664, HIDDEN)
            g.dconv16(self.d_norm, self.d_delta, L.mlp_base, self.d_prepared, NULL, 0)
            g.w4a16_mma16(L.gu[0], L.gu[1], L.gu[2], self.d_prepared,
                          self.d_gu, GU_N, HIDDEN, cols=128)
            g.swiglu16(self.d_gu, self.d_mlp)
            g.w4a16_mma16(L.down[0], L.down[1], L.down[2], self.d_mlp,
                          self.d_branch, HIDDEN, INTER, cols=128)
            g.dconv16(self.d_branch, self.d_delta, L.mlp_base,
                      self.d_x, self.d_x, 1)
        g.rmsnorm_bf16_rows(self.d_x, self.final_norm, self.d_h, 16, HIDDEN, DRAFT_EPS)
        lm = self.eng.lm
        g.w4a16_mma16(lm[0], lm[1], lm[2], self.d_h, self.d_logits,
                      VOCAB, HIDDEN, cols=128)
        g.draft_top16_fast(self.d_logits, self.d_split_scores, self.d_split_ids, self.d_cand_scores, self.d_cand_ids, VOCAB)
        g.dense_bf16_mma16(self.selector_proj, self.d_h, self.d_gate, 256, HIDDEN)
        g.selector_pairs(self.pred_cb, self.succ_cb, self.d_gate,
                         self.d_cand_scores, self.d_cand_ids, self.d_pair_scores,
                         int(anchor))
        g.selector_choose(self.d_pair_scores, self.d_cand_scores, self.d_cand_ids,
                          self.d_ids, int(anchor))
        g.sync()
        out = np.empty(16, dtype=np.uint32)
        g.d2h(self.d_ids, out)
        return [int(x) for x in out]
