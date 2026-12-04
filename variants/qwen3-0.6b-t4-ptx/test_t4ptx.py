#!/usr/bin/env python3
import ctypes
import numpy as np
from t4ptx import GPU, q8_quantize

rng = np.random.default_rng(1)

def up(g, a):
    return g.alloc(max(1, a.nbytes))

def test_gemv(g):
    M, K = 64, 256
    W = (rng.standard_normal((M, K)).astype(np.float32) * 0.05)
    x = rng.standard_normal(K).astype(np.float32)
    q, s = q8_quantize(W)
    Wq = (q.astype(np.float32).reshape(M, K // 32, 32) * s[:, :, None]).reshape(M, K)
    ref = Wq @ x
    dW, dS, dX, dY = up(g, q), up(g, s), up(g, x), g.alloc(M * 4)
    g.h2d(dW, q); g.h2d(dS, s); g.h2d(dX, x)
    g.gemv(dW, dS, dX, dY, M, K); g.sync()
    y = np.empty(M, np.float32); g.d2h(dY, y)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"gemv     err={err:.2e}")
    assert err < 1e-5

def test_rmsnorm(g):
    N = 1024
    x = rng.standard_normal(N).astype(np.float32)
    w = rng.standard_normal(N).astype(np.float32)
    ref = x / np.sqrt(np.mean(x * x) + 1e-6) * w
    dX, dW, dY = up(g, x), up(g, w), g.alloc(N * 4)
    g.h2d(dX, x); g.h2d(dW, w)
    g.rmsnorm(dX, dW, dY, N, 1e-6, 1); g.sync()
    y = np.empty(N, np.float32); g.d2h(dY, y)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"rmsnorm  err={err:.2e}")
    assert err < 1e-4

    # 4 heads of 128
    xh = rng.standard_normal((4, 128)).astype(np.float32)
    wh = rng.standard_normal(128).astype(np.float32)
    refh = xh / np.sqrt(np.mean(xh * xh, axis=1, keepdims=True) + 1e-6) * wh
    dXh, dWh, dYh = up(g, xh), up(g, wh), g.alloc(xh.size * 4)
    g.h2d(dXh, xh); g.h2d(dWh, wh)
    g.rmsnorm(dXh, dWh, dYh, 128, 1e-6, 4); g.sync()
    yh = np.empty_like(xh); g.d2h(dYh, yh)
    err = np.max(np.abs(yh - refh)) / np.max(np.abs(refh))
    print(f"rmsnorm4 err={err:.2e}")
    assert err < 1e-4

def test_embed(g):
    M, K = 16, 1024
    W = rng.standard_normal((M, K)).astype(np.float32) * 0.05
    q, s = q8_quantize(W)
    tok = 7
    ref = q[tok].astype(np.float32).reshape(K // 32, 32) * s[tok][:, None]
    ref = ref.reshape(K)
    dQ, dS, dY = up(g, q), up(g, s), g.alloc(K * 4)
    g.h2d(dQ, q); g.h2d(dS, s)
    g.embed(dQ, dS, tok, dY, K); g.sync()
    y = np.empty(K, np.float32); g.d2h(dY, y)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"embed    err={err:.2e}")
    assert err < 1e-5

def test_add(g):
    a = rng.standard_normal(1024).astype(np.float32)
    b = rng.standard_normal(1024).astype(np.float32)
    da, db = up(g, a), up(g, b)
    g.h2d(da, a); g.h2d(db, b)
    g.add(da, db, 1024); g.sync()
    y = np.empty_like(a); g.d2h(da, y)
    err = np.max(np.abs(y - (a + b)))
    print(f"add      err={err:.2e}")
    assert err < 1e-5

def test_silu(g):
    half = 3072
    gate = rng.standard_normal(half).astype(np.float32)
    upv = rng.standard_normal(half).astype(np.float32)
    gu = np.concatenate([gate, upv])
    ref = gate / (1 + np.exp(-gate)) * upv
    dgu, do = up(g, gu), g.alloc(half * 4)
    g.h2d(dgu, gu)
    g.silu_mul(dgu, do, half); g.sync()
    y = np.empty(half, np.float32); g.d2h(do, y)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"silu     err={err:.2e}")
    assert err < 1e-4

def test_copy2(g):
    k = rng.standard_normal(1024).astype(np.float32)
    v = rng.standard_normal(1024).astype(np.float32)
    dk, dv = up(g, k), up(g, v)
    kc = np.zeros((8, 1024), np.float32); vc = np.zeros((8, 1024), np.float32)
    dkc, dvc = up(g, kc), up(g, vc)
    g.h2d(dk, k); g.h2d(dv, v); g.h2d(dkc, kc); g.h2d(dvc, vc)
    g.copy2(dk, dv, dkc, dvc, 3); g.sync()
    kco = np.empty_like(kc); vco = np.empty_like(vc); g.d2h(dkc, kco); g.d2h(dvc, vco)
    assert np.array_equal(kco[3], k) and np.array_equal(vco[3], v)
    assert np.all(kco[:3] == 0)
    print("copy2    ok")

def test_rope(g):
    qh, kh, pos = 2, 1, 5
    q = rng.standard_normal((qh, 128)).astype(np.float32)
    k = rng.standard_normal((kh, 128)).astype(np.float32)
    maxseq = 16
    inv = 1.0 / (1e6 ** (np.arange(0, 128, 2) / 128.0))
    freqs = np.arange(maxseq)[:, None] * inv[None, :]
    cos = np.cos(freqs).astype(np.float32); sin = np.sin(freqs).astype(np.float32)
    def ref_rope(x):
        x0 = x[..., :64]; x1 = x[..., 64:]
        c = cos[pos]; s = sin[pos]
        return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)
    rq, rk = ref_rope(q), ref_rope(k)
    dq, dk, dc, ds = up(g, q), up(g, k), up(g, cos), up(g, sin)
    g.h2d(dq, q); g.h2d(dk, k); g.h2d(dc, cos); g.h2d(ds, sin)
    g.rope(dq, dk, dc, ds, pos, qh, kh); g.sync()
    qo = np.empty_like(q); ko = np.empty_like(k); g.d2h(dq, qo); g.d2h(dk, ko)
    err = max(np.max(np.abs(qo - rq)), np.max(np.abs(ko - rk)))
    print(f"rope     err={err:.2e}")
    assert err < 1e-6

def test_batch_small(g):
    T = 3
    a = rng.standard_normal((T, 1024)).astype(np.float32)
    b = rng.standard_normal((T, 1024)).astype(np.float32)
    da, db = up(g, a), up(g, b)
    g.h2d(da, a); g.h2d(db, b)
    g.add(da, db, 1024, T); g.sync()
    y = np.empty_like(a); g.d2h(da, y)
    assert np.max(np.abs(y - (a + b))) < 1e-5

    gate = rng.standard_normal((T, 3072)).astype(np.float32)
    upv = rng.standard_normal((T, 3072)).astype(np.float32)
    gu = np.concatenate([gate, upv], axis=1)
    ref = gate / (1 + np.exp(-gate)) * upv
    dgu, do = up(g, gu), g.alloc(T * 3072 * 4)
    g.h2d(dgu, gu)
    g.silu_mul(dgu, do, 3072, T); g.sync()
    y = np.empty((T, 3072), np.float32); g.d2h(do, y)
    assert np.max(np.abs(y - ref)) / np.max(np.abs(ref)) < 1e-4

    H, N = 4, 128
    x = rng.standard_normal((T, H, N)).astype(np.float32)
    w = rng.standard_normal(N).astype(np.float32)
    ref = x / np.sqrt(np.mean(x * x, axis=2, keepdims=True) + 1e-6) * w
    dx, dw, dy = up(g, x), up(g, w), g.alloc(x.nbytes)
    g.h2d(dx, x); g.h2d(dw, w)
    g.rmsnorm_heads(dx, dw, dy, N, H * N, H, 1e-6, T); g.sync()
    y = np.empty_like(x); g.d2h(dy, y)
    assert np.max(np.abs(y - ref)) / np.max(np.abs(ref)) < 1e-4

    # ropeb
    qh, kh, pos0 = 2, 1, 5
    stride = (qh + kh) * N
    x = rng.standard_normal((T, stride)).astype(np.float32)
    maxseq = 16
    inv = 1.0 / (1e6 ** (np.arange(0, 128, 2) / 128.0))
    freqs = np.arange(maxseq)[:, None] * inv[None, :]
    cos = np.cos(freqs).astype(np.float32); sin = np.sin(freqs).astype(np.float32)
    def rope_ref(v, pos):
        x0 = v[:64]; x1 = v[64:]; c = cos[pos]; s = sin[pos]
        return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c])
    ref = x.copy()
    for t in range(T):
        for h in range(qh):
            ref[t, h*N:(h+1)*N] = rope_ref(x[t, h*N:(h+1)*N], pos0 + t)
        for h in range(kh):
            b0 = qh*N + h*N
            ref[t, b0:b0+N] = rope_ref(x[t, b0:b0+N], pos0 + t)
    dx, dc, ds = up(g, x), up(g, cos), up(g, sin)
    g.h2d(dx, x); g.h2d(dc, cos); g.h2d(ds, sin)
    g.ropeb(dx, ctypes.c_void_p(dx.value + qh*N*4), dc, ds, pos0, qh, kh, stride, T)
    g.sync()
    y = np.empty_like(x); g.d2h(dx, y)
    assert np.max(np.abs(y - ref)) / np.max(np.abs(ref)) < 1e-6

    # copy2b
    k = rng.standard_normal((T, 1024)).astype(np.float32)
    v = rng.standard_normal((T, 1024)).astype(np.float32)
    kc = np.full((8, 1024), -999.0, np.float32); vc = np.full((8, 1024), -777.0, np.float32)
    dk, dv, dkc, dvc = up(g, k), up(g, v), up(g, kc), up(g, vc)
    g.h2d(dk, k); g.h2d(dv, v); g.h2d(dkc, kc); g.h2d(dvc, vc)
    g.copy2b(dk, dv, dkc, dvc, 5, 1024, T); g.sync()
    ko = np.empty_like(kc); vo = np.empty_like(vc); g.d2h(dkc, ko); g.d2h(dvc, vo)
    assert np.array_equal(ko[5:8], k) and np.array_equal(vo[5:8], v)

    # attnb
    qh, kvh, pos0 = 2, 1, 5
    stride = (qh + 2*kvh) * N
    qkv = rng.standard_normal((T, stride)).astype(np.float32)
    K = rng.standard_normal((8, kvh, N)).astype(np.float32)
    V = rng.standard_normal((8, kvh, N)).astype(np.float32)
    scale = 1.0 / np.sqrt(N)
    ref = np.zeros((T, qh, N), np.float32)
    for t in range(T):
        n = pos0 + t + 1
        for h in range(qh):
            kv = h // 2
            sc = (K[:n, kv, :] @ qkv[t, h*N:(h+1)*N]) * scale
            e = np.exp(sc - sc.max()); p = e / e.sum()
            ref[t, h] = p @ V[:n, kv, :]
    dq, dK, dV, dO = up(g, qkv), up(g, K), up(g, V), g.alloc(T*qh*N*4)
    g.h2d(dq, qkv); g.h2d(dK, K); g.h2d(dV, V)
    g.attnb(dq, dK, dV, dO, pos0, qh, kvh, scale, stride, T); g.sync()
    y = np.empty((T, qh, N), np.float32); g.d2h(dO, y)
    assert np.max(np.abs(y - ref)) / np.max(np.abs(ref)) < 1e-4
    print("batch    ok")

def test_argmax(g):
    import ctypes
    for vals in ([0.1, 5.0, -2.0, 3.0], [0.0, 1.0, 1.0, 0.5, 1.0], [9.0, 1.0, 2.0]):
        x = np.array(vals, np.float32)
        dx, do = up(g, x), g.alloc(4)
        g.h2d(dx, x)
        g.argmax(dx, do, len(x)); g.sync()
        idx = np.empty(1, np.uint32); g.d2h(do, idx)
        assert int(idx[0]) == int(np.argmax(x)), (vals, idx)
    x = rng.standard_normal(151936).astype(np.float32)
    dx, do = up(g, x), g.alloc(4)
    g.h2d(dx, x); g.argmax(dx, do, len(x)); g.sync()
    idx = np.empty(1, np.uint32); g.d2h(do, idx)
    assert int(idx[0]) == int(np.argmax(x))
    print("argmax   ok")

def test_gemm8(g):
    M, K, T = 128, 256, 8
    W = rng.standard_normal((M, K)).astype(np.float32) * 0.05
    X = rng.standard_normal((T, K)).astype(np.float32)
    q, s = q8_quantize(W)
    Wq = (q.astype(np.float32).reshape(M, K // 32, 32) * s[:, :, None]).reshape(M, K)
    ref = X @ Wq.T
    dW, dS, dX, dY = up(g, q), up(g, s), up(g, X), g.alloc(T * M * 4)
    g.h2d(dW, q); g.h2d(dS, s); g.h2d(dX, X)
    g.gemm8(dW, dS, dX, dY, M, K); g.sync()
    y = np.empty((T, M), np.float32); g.d2h(dY, y)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"gemm8    err={err:.2e}")
    assert err < 1e-5

    T = 16
    X = rng.standard_normal((T, K)).astype(np.float32)
    ref = X @ Wq.T
    dX, dY = up(g, X), g.alloc(T * M * 4)
    g.h2d(dX, X)
    g.gemm16(dW, dS, dX, dY, M, K); g.sync()
    y = np.empty((T, M), np.float32); g.d2h(dY, y)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"gemm16   err={err:.2e}")
    assert err < 1e-5

def test_attn(g):
    qh, kvh, n = 2, 1, 5
    q = rng.standard_normal((qh, 128)).astype(np.float32)
    K = rng.standard_normal((n, kvh, 128)).astype(np.float32)
    V = rng.standard_normal((n, kvh, 128)).astype(np.float32)
    scale = 1.0 / np.sqrt(128)
    ref = np.zeros((qh, 128), np.float32)
    for h in range(qh):
        kv = h // 2
        s = (K[:, kv, :] @ q[h]) * scale
        e = np.exp(s - s.max()); p = e / e.sum()
        ref[h] = p @ V[:, kv, :]
    dq, dK, dV, dO = up(g, q), up(g, K), up(g, V), g.alloc(q.size * 4)
    g.h2d(dq, q); g.h2d(dK, K); g.h2d(dV, V)
    g.attn(dq, dK, dV, dO, n, qh, kvh, scale); g.sync()
    yo = np.empty_like(q); g.d2h(dO, yo)
    err = np.max(np.abs(yo - ref)) / np.max(np.abs(ref))
    print(f"attn     err={err:.2e}")
    assert err < 1e-4

if __name__ == "__main__":
    g = GPU(0)
    print("GPU:", g.name)
    test_gemv(g); test_rmsnorm(g); test_embed(g); test_add(g)
    test_silu(g); test_copy2(g); test_rope(g); test_attn(g)
    test_argmax(g); test_gemm8(g); test_batch_small(g)
    print("ALL OK")
