#!/usr/bin/env python3
import numpy as np
from qwen34_ptx import GPU34
from t4ptx import q8_quantize


def main():
    rng = np.random.default_rng(0)
    g = GPU34(0)
    print("GPU", g.name)

    # 32 Q / 8 KV / head_dim 128
    QH, KVH, HD, N = 32, 8, 128, 9
    q = rng.standard_normal((QH, HD)).astype(np.float32)
    K = rng.standard_normal((N, KVH, HD)).astype(np.float32)
    V = rng.standard_normal((N, KVH, HD)).astype(np.float32)
    scale = 1.0 / np.sqrt(HD)
    ref = np.zeros((QH, HD), np.float32)
    for h in range(QH):
        kv = h // 4
        s = (K[:, kv, :] @ q[h]) * scale
        e = np.exp(s - s.max()); p = e / e.sum()
        ref[h] = p @ V[:, kv, :]
    dq, dK, dV, dO = g.alloc(q.nbytes), g.alloc(K.nbytes), g.alloc(V.nbytes), g.alloc(q.nbytes)
    g.h2d(dq, q); g.h2d(dK, K); g.h2d(dV, V)
    g.attn32(dq, dK, dV, dO, N, QH, KVH, scale); g.sync()
    y = np.empty_like(q); g.d2h(dO, y)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"attn32 err={err:.2e}"); assert err < 1e-4

    n = 2560
    a = rng.standard_normal(n).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float32)
    da, db = g.alloc(a.nbytes), g.alloc(b.nbytes)
    g.h2d(da, a); g.h2d(db, b)
    g.add_loop(da, db, n); g.sync()
    y = np.empty(n, np.float32); g.d2h(da, y)
    assert np.max(np.abs(y - (a + b))) < 1e-5
    print("add_loop ok")

    M, K2 = 64, 2560
    W = rng.standard_normal((M, K2)).astype(np.float32) * 0.02
    x = rng.standard_normal(K2).astype(np.float32)
    q8, s8 = q8_quantize(W)
    Wq = (q8.astype(np.float32).reshape(M, K2 // 32, 32) * s8[:, :, None]).reshape(M, K2)
    ref = Wq @ x
    dW, dS, dX, dY = g.alloc(q8.nbytes), g.alloc(s8.nbytes), g.alloc(x.nbytes), g.alloc(M * 4)
    g.h2d(dW, q8); g.h2d(dS, s8); g.h2d(dX, x)
    g.gemv(dW, dS, dX, dY, M, K2); g.sync()
    y = np.empty(M, np.float32); g.d2h(dY, y)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"q8gemv K=2560 err={err:.2e}"); assert err < 1e-5
    print("ALL QWEN34 KERNELS OK")


if __name__ == "__main__":
    main()
