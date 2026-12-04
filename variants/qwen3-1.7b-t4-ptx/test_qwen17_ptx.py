#!/usr/bin/env python3
import numpy as np
from qwen17_ptx import GPU17
from t4ptx import q8_quantize


def main():
    rng = np.random.default_rng(0)
    g = GPU17(0)
    print("GPU", g.name)

    # fused add + RMSNorm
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

    # Q8 GEMV at K=2048
    M, K = 64, 2048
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
    print(f"q8gemv K=2048 err={err:.2e}"); assert err < 1e-5
    print("ALL QWEN17 KERNELS OK")


if __name__ == "__main__":
    main()
