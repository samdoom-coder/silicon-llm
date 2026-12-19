#!/usr/bin/env python3
"""Correctness tests for the Muse Glimmer fractional_q4 GEMV PTX kernel.

Compares q4gemv_gs256 against the dequantized fp32 NumPy reference for
several shapes and random(ish) packed weights, fp16 scales/offsets and
per-token INT8 activations.

Run on a GPU with libcuda (e.g. RTX 3090):  python3 test_int4_gemv.py
"""
import numpy as np

from int4_ptx import GPU, pack_int4, quantize_act_int8, dequant_reference

rng = np.random.default_rng(7)


def make_case(M, K):
    G = K // 256
    # codes in 0..15 -> packed
    q = rng.integers(0, 16, size=(M, K), dtype=np.uint8)
    packed = pack_int4(q)
    # fp16 scale / fractional zero point (offset) similar in spirit to the
    # trained INT4 checkpoint: scale ~ 1e-2, offset roughly in [-8, 8]
    scale = rng.uniform(0.004, 0.02, size=(M, G)).astype(np.float16)
    offset = rng.uniform(-8.0, 8.0, size=(M, G)).astype(np.float16)
    x = (rng.standard_normal(K) * 1.7).astype(np.float32)
    xq, xsum, x_scale = quantize_act_int8(x)
    return q, packed, scale, offset, xq, xsum, x_scale


def run_case(g, M, K, check=True):
    q, packed, scale, offset, xq, xsum, x_scale = make_case(M, K)

    dW = g.alloc(packed.nbytes)
    dS = g.alloc(scale.nbytes)
    dO = g.alloc(offset.nbytes)
    dXQ = g.alloc(xq.nbytes)
    dXS = g.alloc(xsum.nbytes)
    dY = g.alloc(M * 4)
    g.h2d(dW, packed)
    g.h2d(dS, scale)
    g.h2d(dO, offset)
    g.h2d(dXQ, xq)
    g.h2d(dXS, xsum)

    g.q4gemv(dW, dS, dO, dXQ, dXS, dY, M, K, x_scale)
    g.sync()
    y = np.empty(M, dtype=np.float32)
    g.d2h(dY, y)

    if check:
        w = dequant_reference(q, scale, offset)
        ref = (w.astype(np.float64) @ (xq.astype(np.float64) * float(x_scale)))
        err = np.max(np.abs(y.astype(np.float64) - ref))
        denom = max(1e-12, np.max(np.abs(ref)))
        rel = err / denom
        cos = np.dot(y.astype(np.float64), ref) / (
            np.linalg.norm(y.astype(np.float64)) * np.linalg.norm(ref) + 1e-30)
        print(f"q4gemv M={M:6d} K={K:6d}  max_abs_err={err:.3e} rel={rel:.3e} cosine={cos:.9f}")
        assert rel < 5e-5, f"relative error too large: {rel}"
        assert cos > 0.999999

    for p in (dW, dS, dO, dXQ, dXS, dY):
        g.free(p)


def main():
    g = GPU()
    free, total = g.mem_info()
    print(f"GPU {g.name}  free={free/2**20:.0f} MiB / {total/2**20:.0f} MiB")
    for M, K in [(8, 256), (16, 512), (37, 1024), (64, 6656), (256, 6656), (128, 19968)]:
        run_case(g, M, K)
    print("ALL INT4 GEMV TESTS OK")


if __name__ == "__main__":
    main()
