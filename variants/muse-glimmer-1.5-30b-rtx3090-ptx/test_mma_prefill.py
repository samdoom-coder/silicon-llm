#!/usr/bin/env python3
"""Unit tests for the Stage 3 tensor-core prefill kernels (SM86)."""
import numpy as np

from int4_ptx import pack_int4
from kernels import MuseGPU

rng = np.random.default_rng(13)
g = MuseGPU()
print("GPU:", g.name)


def up(a):
    a = np.ascontiguousarray(a)
    d = g.alloc(a.nbytes)
    g.h2d(d, a)
    return d


def dn(d, shape, dtype):
    o = np.empty(shape, dtype=dtype)
    g.d2h(d, o)
    return o


def qref(x):
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    sc = np.float16(np.maximum(amax / 127.0, 2.0 ** -24).astype(np.float32)).astype(np.float32)
    q = np.clip(np.rint(x / sc), -127, 127).astype(np.int8)
    xs = q.reshape(x.shape[0], -1, 256).sum(axis=2, dtype=np.int32)
    return q, xs, sc[:, 0].astype(np.float32)


def test_quant8_rows():
    for T, K in ((5, 6656), (32, 4096), (7, 19968)):
        x = (rng.standard_normal((T, K)) * 2).astype(np.float32)
        dX = up(x); dQ = g.alloc(T * K); dS = g.alloc(T * (K // 256) * 4); dSC = g.alloc(T * 4)
        g.quant8_rows(dX, dQ, dS, dSC, T, K); g.sync()
        q = dn(dQ, (T, K), np.int8); xs = dn(dS, (T, K // 256), np.int32); sc = dn(dSC, T, np.float32)
        rq, rxs, rsc = qref(x)
        assert np.array_equal(sc, rsc) and int((q != rq).sum()) <= 2 and np.abs(xs - rxs).max() <= 4
        print(f"quant8_rows T={T:2d} K={K:5d}: ok (q mismatches {int((q!=rq).sum())})")


def test_rmsnorm_w_rows():
    T, N = 6, 6656
    x = rng.standard_normal((T, N)).astype(np.float32)
    w = (1 + 0.1 * rng.standard_normal(N)).astype(np.float32)
    dX, dW = up(x), up(w); dY = g.alloc(T * N * 4)
    g.rmsnorm_w_rows(dX, dW, dY, T, N, 1e-5); g.sync()
    y = dn(dY, (T, N), np.float32)
    ref = x.astype(np.float64) / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-5) * w
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"rmsnorm_w_rows rel_err {err:.2e}"); assert err < 1e-5


def test_argmax_rows():
    T, N = 5, 202048
    logits = (rng.standard_normal((T, N)) * 6).astype(np.float32)
    for t in range(T):
        logits[t, rng.integers(0, N)] = 25 + t
    dL = up(logits); dO = g.alloc(T * 4)
    mult, cap = 0.19611613513818404, 20.0
    g.argmax_softcap_rows(dL, dO, T, N, mult, cap); g.sync()
    idx = dn(dO, T, np.int32)
    z = logits.astype(np.float64) * mult
    z = cap * np.tanh(z / cap)
    ref = np.argmax(z, axis=1)
    print("argmax_softcap_rows:", idx[:3], "ref:", ref[:3])
    assert np.array_equal(idx, ref)


def test_mma_gemms():
    for name, fn in (("q4gemm_mma", None), ("q4gemm_mma32", None)):
        pass
    # q4gemm_mma (16-token tiles)
    for M, K, T in ((64, 512, 16), (257, 6656, 16), (4096, 6656, 32)):
        G = K // 256
        qa = rng.integers(0, 16, (M, K), dtype=np.uint8)
        packed = pack_int4(qa)
        scale = rng.uniform(0.004, 0.02, (M, G)).astype(np.float16)
        offset = rng.uniform(-8, 8, (M, G)).astype(np.float16)
        xx = (rng.standard_normal((T, K)) * 1.5).astype(np.float32)
        dX = up(xx); dQ = g.alloc(T * K); dS = g.alloc(T * G * 4); dSC = g.alloc(T * 4)
        g.quant8_rows(dX, dQ, dS, dSC, T, K); g.sync()
        kq = dn(dQ, (T, K), np.int8); kxs = dn(dS, (T, G), np.int32); ksc = dn(dSC, T, np.float32)
        dW, dS_, dO = up(packed), up(scale), up(offset)
        dY = g.alloc(T * M * 4)
        g.q4gemm_mma(dW, dS_, dO, dQ, dS, dSC, dY, M, K, T); g.sync()
        Y = dn(dY, (T, M), np.float32)
        rows = np.arange(min(M, 200))
        qf = qa[rows].astype(np.float64).reshape(len(rows), G, 256)
        dot = np.einsum("mgk,tgk->tmg", qf, kq.astype(np.float64).reshape(T, G, 256))
        ref = ((dot + offset[rows].astype(np.float64)[None] * kxs[:, None, :]) * scale[rows].astype(np.float64)[None]).sum(axis=2) * ksc[:, None]
        err = np.max(np.abs(Y[:, rows] - ref)) / np.max(np.abs(ref))
        print(f"q4gemm_mma   M={M:5d} K={K:5d} T={T:3d}: rel_err {err:.2e}"); assert err < 1e-5
        if M > 300 and T == 32:
            # mma32 on the same data (needs Tpad multiple of 32)
            dY2 = g.alloc(T * M * 4)
            g.q4gemm_mma32(dW, dS_, dO, dQ, dS, dSC, dY2, M, K, T); g.sync()
            Y2 = dn(dY2, (T, M), np.float32)
            d = np.max(np.abs(Y2[:, rows] - Y[:, rows])) / np.max(np.abs(Y[:, rows]))
            print(f"q4gemm_mma32 M={M:5d} K={K:5d} T={T:3d}: rel diff vs mma16 {d:.2e}"); assert d < 1e-1
    # standalone mma32 accuracy (odd M, Tpad=32)
    for M, K, Tpad, Treal in ((257, 6656, 32, 17), (4096, 6656, 64, 64)):
        G = K // 256
        qa = rng.integers(0, 16, (M, K), dtype=np.uint8)
        packed = pack_int4(qa)
        scale = rng.uniform(0.004, 0.02, (M, G)).astype(np.float16)
        offset = rng.uniform(-8, 8, (M, G)).astype(np.float16)
        xx = (rng.standard_normal((Tpad, K)) * 1.5).astype(np.float32)
        dX = up(xx); dQ = g.alloc(Tpad * K); dS = g.alloc(Tpad * G * 4); dSC = g.alloc(Tpad * 4)
        g.quant8_rows(dX, dQ, dS, dSC, Tpad, K); g.sync()
        kq = dn(dQ, (Tpad, K), np.int8); kxs = dn(dS, (Tpad, G), np.int32); ksc = dn(dSC, Tpad, np.float32)
        dW, dS_, dO = up(packed), up(scale), up(offset)
        dY = g.alloc(Tpad * M * 4)
        g.q4gemm_mma32(dW, dS_, dO, dQ, dS, dSC, dY, M, K, Tpad); g.sync()
        Y = dn(dY, (Tpad, M), np.float32)
        rows = np.arange(min(M, 128))
        qf = qa[rows].astype(np.float64).reshape(len(rows), G, 256)
        dot = np.einsum("mgk,tgk->tmg", qf, kq[:Treal].astype(np.float64).reshape(Treal, G, 256))
        ref = ((dot + offset[rows].astype(np.float64)[None] * kxs[:Treal, None, :]) * scale[rows].astype(np.float64)[None]).sum(axis=2) * ksc[:Treal, None]
        err = np.max(np.abs(Y[:Treal, rows] - ref)) / np.max(np.abs(ref))
        print(f"q4gemm_mma32 M={M:5d} K={K:5d} Tpad={Tpad:3d} Treal={Treal:3d}: rel_err {err:.2e}"); assert err < 1e-5


if __name__ == "__main__":
    test_quant8_rows()
    test_rmsnorm_w_rows()
    test_argmax_rows()
    test_mma_gemms()
    print("\nALL STAGE 3 MMA KERNEL TESTS OK")
