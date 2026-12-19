#!/usr/bin/env python3
"""Benchmark the Muse Glimmer fractional_q4 PTX GEMV on RTX 3090.

Runs q4gemv_gs256 over the real linear-module shapes of Muse Glimmer 1.5 30B
and reports achieved memory bandwidth and a projected no-draft full-model
decode rate (bytes read per token / measured kernel time).

Shapes per decoder layer (52 layers):
  qkv + attn gate : M=8704,   K=6656    (q 4096, k 256, v 256, gate 4096)
  attn o_proj     : M=6656,   K=4096
  mlp gate+up     : M=39936,  K=6656    (2 x 19968)
  mlp down        : M=6656,   K=19968
Plus once per token:
  lm_head         : M=202048, K=6656
(embedding lookup is a gather, no GEMV; not included.)
"""
import time

import numpy as np

from int4_ptx import GPU, pack_int4, quantize_act_int8

# (name, M, K, repeats per token)
MODULES = [
    ("layer.qkv_gate", 8704, 6656, 52),
    ("layer.o_proj", 6656, 4096, 52),
    ("layer.mlp_gate_up", 39936, 6656, 52),
    ("layer.mlp_down", 6656, 19968, 52),
    ("lm_head", 202048, 6656, 1),
]


def make_gpu_tensors(g, M, K, rng):
    G = K // 256
    packed = rng.integers(0, 256, size=(M, K // 2), dtype=np.uint8)
    scale = rng.uniform(0.004, 0.02, size=(M, G)).astype(np.float16)
    offset = rng.uniform(-8.0, 8.0, size=(M, G)).astype(np.float16)
    dW, dS, dO = g.alloc(packed.nbytes), g.alloc(scale.nbytes), g.alloc(offset.nbytes)
    dY = g.alloc(M * 4)
    g.h2d(dW, packed)
    g.h2d(dS, scale)
    g.h2d(dO, offset)
    return dW, dS, dO, dY


def main():
    rng = np.random.default_rng(1)
    g = GPU()
    free, total = g.mem_info()
    print(f"GPU {g.name}  free={free / 2**20:.0f} MiB / {total / 2**20:.0f} MiB")

    KMAX = max(K for _, _, K, _ in MODULES)
    xq, xsum, x_scale = quantize_act_int8(rng.standard_normal(KMAX).astype(np.float32))
    # per-shape activation views would differ; reuse first K of xq/xsum slices
    dXQ = g.alloc(xq.nbytes)
    g.h2d(dXQ, xq)
    dXS = g.alloc(xsum.nbytes)
    g.h2d(dXS, xsum)

    total_bytes = 0
    total_time_ms = 0.0
    print(f"{'module':<20}{'M':>8}{'K':>7}{'MB/pass':>10}{'ms/pass':>10}{'GB/s':>8}")
    for name, M, K, reps in MODULES:
        assert K % 256 == 0
        G = K // 256
        dW, dS, dO, dY = make_gpu_tensors(g, M, K, rng)
        bytes_pass = M * K // 2 + M * G * 4  # packed + (scale + offset) fp16
        # warmup
        for _ in range(3):
            g.q4gemv(dW, dS, dO, dXQ, dXS, dY, M, K, x_scale)
        g.sync()
        iters = 40 if bytes_pass < 200e6 else 15
        t0 = time.perf_counter()
        for _ in range(iters):
            g.q4gemv(dW, dS, dO, dXQ, dXS, dY, M, K, x_scale)
        g.sync()
        dt = time.perf_counter() - t0
        ms = dt / iters * 1000.0
        bw = bytes_pass / (dt / iters) / 1e9
        print(f"{name:<20}{M:>8}{K:>7}{bytes_pass/1e6:>10.1f}{ms:>10.3f}{bw:>8.1f}")
        total_bytes += bytes_pass * reps
        total_time_ms += ms * reps
        for p in (dW, dS, dO, dY):
            g.free(p)

    print("-" * 63)
    print(f"weights read per token (GEMVs): {total_bytes / 1e9:.2f} GB")
    print(f"projected GEMV time / token   : {total_time_ms:.1f} ms")
    print(f"projected no-draft decode     : {1000.0 / total_time_ms:.1f} tok/s "
          f"({total_bytes / (total_time_ms / 1000) / 1e9:.0f} GB/s effective)")
    print("reference points measured on the same 3090:")
    print("  hardware fp16 GEMV bandwidth ~735 GB/s")
    print("  llama.cpp Q4_K no-draft decode ~25 tok/s (~390 GB/s effective)")


if __name__ == "__main__":
    main()
