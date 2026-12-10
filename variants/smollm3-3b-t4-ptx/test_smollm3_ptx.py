#!/usr/bin/env python3
import numpy as np
from smollm3_ptx import GPUSmolLM3
from t4ptx import q8_quantize


def attn_ref(q, K, V, scale, group):
    n_q, hd = q.shape
    ref = np.zeros_like(q)
    for h in range(n_q):
        kv = h // group
        s = (K[:, kv, :] @ q[h]) * scale
        e = np.exp(s - s.max()); p = e / e.sum()
        ref[h] = p @ V[:, kv, :]
    return ref


def check_attn(g, rng, QH, KVH, N, label):
    HD = 128
    q = rng.standard_normal((QH, HD)).astype(np.float32)
    K = rng.standard_normal((N, KVH, HD)).astype(np.float32)
    V = rng.standard_normal((N, KVH, HD)).astype(np.float32)
    scale = 1.0 / np.sqrt(HD)
    ref = attn_ref(q, K, V, scale, QH // KVH)
    dq, dK, dV, dO = g.alloc(q.nbytes), g.alloc(K.nbytes), g.alloc(V.nbytes), g.alloc(q.nbytes)
    g.h2d(dq, q); g.h2d(dK, K); g.h2d(dV, V)
    g.attn_gqa(dq, dK, dV, dO, N, QH, KVH, scale); g.sync()
    y = np.empty_like(q); g.d2h(dO, y)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"{label} err={err:.2e}"); assert err < 1e-4, label


def check_copy2g(g, rng, stride, pos, label):
    npos = pos + 3
    k = rng.standard_normal(stride).astype(np.float32)
    v = rng.standard_normal(stride).astype(np.float32)
    KC = np.zeros((npos, stride), np.float32)
    VC = np.zeros((npos, stride), np.float32)
    dk, dv = g.alloc(k.nbytes), g.alloc(v.nbytes)
    dkc, dvc = g.alloc(KC.nbytes), g.alloc(VC.nbytes)
    g.h2d(dk, k); g.h2d(dv, v); g.h2d(dkc, KC); g.h2d(dvc, VC)
    g.copy2g(dk, dv, dkc, dvc, pos, stride); g.sync()
    yk = np.empty_like(KC); yv = np.empty_like(VC)
    g.d2h(dkc, yk); g.d2h(dvc, yv)
    assert np.array_equal(yk[pos], k) and np.max(np.abs(yk)) > 0, label
    assert np.array_equal(yv[pos], v), label
    assert np.all(yk[:pos] == 0) and np.all(yv[:pos] == 0), label
    print(f"{label} ok")


def check_copy2gb(g, rng):
    T, SRC, DST, POS0, NPOS = 4, 3072, 512, 10, 16
    k = rng.standard_normal((T, SRC)).astype(np.float32)
    v = rng.standard_normal((T, SRC)).astype(np.float32)
    KC = np.zeros((NPOS, DST), np.float32)
    VC = np.zeros((NPOS, DST), np.float32)
    dk, dv = g.alloc(k.nbytes), g.alloc(v.nbytes)
    dkc, dvc = g.alloc(KC.nbytes), g.alloc(VC.nbytes)
    g.h2d(dk, k); g.h2d(dv, v); g.h2d(dkc, KC); g.h2d(dvc, VC)
    g.copy2gb(dk, dv, dkc, dvc, POS0, SRC, DST, T); g.sync()
    yk = np.empty_like(KC); yv = np.empty_like(VC)
    g.d2h(dkc, yk); g.d2h(dvc, yv)
    assert np.array_equal(yk[POS0:POS0 + T], k[:, :DST]), "copy2gb K rows"
    assert np.array_equal(yv[POS0:POS0 + T], v[:, :DST]), "copy2gb V rows"
    assert np.all(yk[:POS0] == 0) and np.all(yv[POS0 + T:] == 0), "copy2gb untouched rows"
    print("copy2gb ok")


def check_add_loopb(g, rng):
    T, N = 3, 2048
    x = rng.standard_normal((T, N)).astype(np.float32)
    y = rng.standard_normal((T, N)).astype(np.float32)
    dx, dy = g.alloc(x.nbytes), g.alloc(y.nbytes)
    g.h2d(dx, x); g.h2d(dy, y)
    g.add_loopb(dx, dy, N, T); g.sync()
    out = np.empty_like(x); g.d2h(dx, out)
    assert np.max(np.abs(out - (x + y))) < 1e-5
    print("add_loopb ok")


def check_attn_gqab(g, rng, QH, KVH, T, POS0, label):
    HD, STRIDE = 128, 3072
    group = QH // KVH
    Qflat = rng.standard_normal((T, STRIDE)).astype(np.float32)
    q = Qflat[:, :QH * HD].reshape(T, QH, HD)
    N = POS0 + T
    K = rng.standard_normal((N, KVH, HD)).astype(np.float32)
    V = rng.standard_normal((N, KVH, HD)).astype(np.float32)
    scale = 1.0 / np.sqrt(HD)
    ref = np.zeros((T, QH, HD), np.float32)
    for t in range(T):
        n = POS0 + t + 1
        for h in range(QH):
            kv = h // group
            s = (K[:n, kv, :] @ q[t, h]) * scale
            e = np.exp(s - s.max()); p = e / e.sum()
            ref[t, h] = p @ V[:n, kv, :]
    dq, dK, dV, dO = (g.alloc(a.nbytes) for a in (Qflat, K, V, ref))
    g.h2d(dq, Qflat); g.h2d(dK, K); g.h2d(dV, V)
    g.attn_gqab(dq, dK, dV, dO, POS0, QH, KVH, scale, STRIDE, T); g.sync()
    y = np.empty_like(ref); g.d2h(dO, y)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"{label} err={err:.2e}"); assert err < 1e-4, label


def main():
    rng = np.random.default_rng(0)
    g = GPUSmolLM3(0)
    print("GPU", g.name)

    # SmolLM3 shape: 16 Q / 4 KV (group 4), plus a group-2 shape to prove
    # the group is a runtime parameter, not a hardcoded shift.
    check_attn(g, rng, 16, 4, 37, "attn_gqa 16Q/4KV")
    check_attn(g, rng, 16, 8, 19, "attn_gqa 16Q/8KV")

    # SmolLM3 KV stride is 512 floats; also check the 1024-float shape the
    # base copy2 kernel was hardcoded for.
    check_copy2g(g, rng, 512, 3, "copy2g stride=512")
    check_copy2g(g, rng, 1024, 5, "copy2g stride=1024")

    # batched-prefill kernels: 16Q/4KV at pos0=8 (causal within chunk) and
    # a group-2 shape; copy2gb from a 3072-float token stride into 512 rows
    check_attn_gqab(g, rng, 16, 4, 5, 8, "attn_gqab 16Q/4KV")
    check_attn_gqab(g, rng, 16, 8, 3, 4, "attn_gqab 16Q/8KV")
    check_copy2gb(g, rng)
    check_add_loopb(g, rng)

    # fused add + RMSNorm at hidden=2048
    N = 2048
    x = rng.standard_normal(N).astype(np.float32)
    r = rng.standard_normal(N).astype(np.float32)
    w = rng.standard_normal(N).astype(np.float32)
    xr = x + r
    ref = xr / np.sqrt(np.mean(xr * xr) + 1e-6) * w
    dx, dr, dw, dh = g.alloc(x.nbytes), g.alloc(r.nbytes), g.alloc(w.nbytes), g.alloc(N * 4)
    g.h2d(dx, x); g.h2d(dr, r); g.h2d(dw, w)
    g.add_rmsnorm(dx, dr, dw, dh, N); g.sync()
    y = np.empty(N, np.float32); g.d2h(dh, y)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"add_rmsnorm err={err:.2e}"); assert err < 1e-4

    # generic add
    a = rng.standard_normal(N).astype(np.float32)
    b = rng.standard_normal(N).astype(np.float32)
    da, db = g.alloc(a.nbytes), g.alloc(b.nbytes)
    g.h2d(da, a); g.h2d(db, b)
    g.add_loop(da, db, N); g.sync()
    y = np.empty(N, np.float32); g.d2h(da, y)
    assert np.max(np.abs(y - (a + b))) < 1e-5
    print("add_loop ok")

    # Q8 GEMV at the down_proj width K=11008 (and K=2048, the hidden size)
    for M, K in [(64, 2048), (32, 11008)]:
        W = rng.standard_normal((M, K)).astype(np.float32) * 0.02
        x = rng.standard_normal(K).astype(np.float32)
        q, s = q8_quantize(W)
        Wq = (q.astype(np.float32).reshape(M, K // 32, 32) * s[:, :, None]).reshape(M, K)
        ref = Wq @ x
        dW, dS, dX, dY = g.alloc(q.nbytes), g.alloc(s.nbytes), g.alloc(x.nbytes), g.alloc(M * 4)
        g.h2d(dW, q); g.h2d(dS, s); g.h2d(dX, x)
        g.gemv(dW, dS, dX, dY, M, K); g.sync()
        y = np.empty(M, np.float32); g.d2h(dY, y)
        err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
        print(f"q8gemv K={K} err={err:.2e}"); assert err < 1e-5
    print("ALL SMOLLM3 KERNELS OK")


if __name__ == "__main__":
    main()
