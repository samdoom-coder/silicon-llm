#!/usr/bin/env python3
"""Unit tests for Stage 2 prefill kernels vs NumPy references (run on GPU)."""
import numpy as np

from int4_ptx import pack_int4, unpack_int4
from kernels import MuseGPU, ptr_add

rng = np.random.default_rng(21)
g = MuseGPU()
print("GPU:", g.name)


def up(a):
    a = np.ascontiguousarray(a)
    d = g.alloc(a.nbytes)
    g.h2d(d, a)
    return d


def dn(d, shape, dtype):
    out = np.empty(shape, dtype=dtype)
    g.d2h(d, out)
    return out


def unperm_rows(xq2, T, K):
    """Undo the permuted 256-group layout: [T, K] int8 -> canonical."""
    G = K // 256
    b = xq2.reshape(T, G, 32, 8).astype(np.int8)
    lo = b[..., :4]
    hi = b[..., 4:]
    out = np.empty((T, G, 32, 4, 2), dtype=np.int8)
    out[..., 0] = lo
    out[..., 1] = hi
    return out.reshape(T, K)


def qref(x):
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    s = np.maximum(amax / 127.0, 2.0 ** -24)
    sc = np.float16(s.astype(np.float32)).astype(np.float32)
    q = np.clip(np.rint(x / sc), -127, 127).astype(np.int8)
    xs = q.reshape(x.shape[0], -1, 256).sum(axis=2, dtype=np.int32)
    return q, xs, sc[:, 0].astype(np.float32)


def test_quant8_rows_perm():
    print("== quant8_rows_perm ==")
    T, K = 7, 6656
    x = (rng.standard_normal((T, K)) * rng.uniform(0.5, 3.0, (T, 1))).astype(np.float32)
    dX, dQ = up(x), g.alloc(T * K)
    dS = g.alloc(T * (K // 256) * 4)
    dSC = g.alloc(T * 4)
    g.quant8_rows_perm(dX, dQ, dS, dSC, T, K); g.sync()
    q2 = dn(dQ, (T, K), np.int8); xs = dn(dS, (T, K // 256), np.int32)
    sc = dn(dSC, T, np.float32)
    q = unperm_rows(q2, T, K)
    rq, rxs, rsc = qref(x)
    dq = int(np.max(np.abs(q.astype(np.int16) - rq.astype(np.int16))))
    print(f"scale max diff {np.max(np.abs(sc - rsc)):.2e}, xq max diff {dq}, "
          f"xsum max diff {np.max(np.abs(xs - rxs))}, q mismatches {int((q != rq).sum())}")
    assert np.array_equal(sc, rsc) and np.max(np.abs(xs - rxs)) <= 2 and dq <= 1
    assert int((q != rq).sum()) <= 2


def test_rmsnorm_w_quant_rows():
    print("== rmsnorm_w_quant_rows ==")
    T, N = 5, 6656
    x = rng.standard_normal((T, N)).astype(np.float32)
    w = (1 + 0.1 * rng.standard_normal(N)).astype(np.float32)
    eps = 1e-5
    dX, dW = up(x), up(w)
    dTmp = g.alloc(T * N * 4); dQ = g.alloc(T * N)
    dS = g.alloc(T * (N // 256) * 4); dSC = g.alloc(T * 4)
    g.rmsnorm_w_quant_rows(dX, dW, dTmp, dQ, dS, dSC, T, N, eps); g.sync()
    tmp = dn(dTmp, (T, N), np.float32); q2 = dn(dQ, (T, N), np.int8)
    xs = dn(dS, (T, N // 256), np.int32); sc = dn(dSC, T, np.float32)
    ref = x.astype(np.float64) / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=1, keepdims=True) + eps) * w
    rq, rxs, rsc = qref(ref.astype(np.float32))
    q = unperm_rows(q2, T, N)
    err = np.max(np.abs(tmp - ref)) / np.max(np.abs(ref))
    print(f"tmp rel_err {err:.2e}, scale match {np.array_equal(sc, rsc)}, q mismatches {int((q != rq).sum())}")
    assert err < 1e-5 and np.array_equal(sc, rsc) and int((q != rq).sum()) <= 2


def test_embed_norm_rows():
    print("== embed_norm_rows ==")
    V, K, T = 23, 6656, 4
    q = rng.integers(0, 16, (V, K), dtype=np.uint8)
    packed = pack_int4(q)
    scale = rng.uniform(0.004, 0.02, (V, K // 256)).astype(np.float16)
    offset = rng.uniform(-8, 8, (V, K // 256)).astype(np.float16)
    toks = np.array([3, 17, 0, 22], dtype=np.uint32)
    dW, dS, dO, dTok = up(packed), up(scale), up(offset), up(toks)
    dY = g.alloc(T * K * 4)
    eps = 1e-5
    g.embed_norm_rows(dW, dS, dO, dTok, dY, T, K, eps); g.sync()
    y = dn(dY, (T, K), np.float32)
    for r, tk in enumerate(toks):
        w = ((q[tk].reshape(-1, 256).astype(np.float32) + offset[tk].astype(np.float32)[:, None])
             * scale[tk].astype(np.float32)[:, None]).reshape(K)
        ref = w.astype(np.float64) / np.sqrt(np.mean(w.astype(np.float64) ** 2) + eps)
        e = np.max(np.abs(y[r] - ref)) / np.max(np.abs(ref))
        assert e < 1e-5, e
    print("rel_err ok (<1e-5) for 4 tokens")


def test_qknorm_rope_rows():
    print("== qknorm_rows / rope_rows ==")
    T, qh, kh, hd = 5, 32, 2, 128
    qdim, kdim = qh * hd, kh * hd
    stride = 8704
    buf = rng.standard_normal((T, stride)).astype(np.float32) * 0.5
    buf[:, :qdim + kdim] += rng.standard_normal((T, qdim + kdim)).astype(np.float32)
    dB = up(buf)
    eps, qs = 1e-5, 3.87
    g.qknorm_rows(dB, ptr_add(dB, qdim * 4), qh, hd, stride, qs, eps, T); g.sync()
    b1 = dn(dB, (T, stride), np.float32)
    Q = buf[:, :qdim].reshape(T, qh, hd).astype(np.float64)
    K = buf[:, qdim:qdim + kdim].reshape(T, kh, hd).astype(np.float64)
    rq = Q / np.sqrt(np.mean(Q ** 2, axis=-1, keepdims=True) + eps) * qs
    rk = K / np.sqrt(np.mean(K ** 2, axis=-1, keepdims=True) + eps)
    eq = np.max(np.abs(b1[:, :qdim].reshape(T, qh, hd) - rq)) / np.max(np.abs(rq))
    ek = np.max(np.abs(b1[:, qdim:qdim + kdim].reshape(T, kh, hd) - rk)) / np.max(np.abs(rk))
    print(f"qknorm_rows rel_err q={eq:.2e} k={ek:.2e}")
    assert eq < 1e-5 and ek < 1e-5

    # rope rows
    pos0 = 100
    inv = 1.0 / (500000.0 ** (np.arange(0, hd, 2) / hd))
    ps = np.arange(pos0 + T, dtype=np.float64)[:, None] * inv[None, :]
    cosT = np.cos(ps).astype(np.float32); sinT = np.sin(ps).astype(np.float32)
    dC, dS = up(cosT), up(sinT)
    buf = rng.standard_normal((T, stride)).astype(np.float32)
    dB = up(buf)
    g.rope_rows(dB, ptr_add(dB, qdim * 4), dC, dS, pos0, stride, qh, hd, T); g.sync()
    b2 = dn(dB, (T, stride), np.float32)

    def ref_rope(x, pos):
        x = np.asarray(x).reshape(1, -1)
        a, b = x[:, :64].astype(np.float64), x[:, 64:].astype(np.float64)
        ang = pos * inv
        c, s = np.cos(ang), np.sin(ang)
        return np.concatenate([a * c - b * s, b * c + a * s], axis=1).reshape(-1)

    for name, off, heads in (("q", 0, qh), ("k", qdim, kh)):
        got = b2[:, off:off + heads * hd].reshape(T, heads, hd)
        ref = np.stack([np.stack([ref_rope(buf[t, off + h * hd: off + (h + 1) * hd], pos0 + t)
                                  for h in range(heads)]) for t in range(T)])
        err = np.max(np.abs(got - ref)) / np.max(np.abs(ref))
        print(f"rope_rows {name} rel_err {err:.2e}")
        assert err < 1e-5


def test_attn_prefill_and_kv():
    print("== kv_copy_rows / attn_prefill ==")
    T, qh, nkv, hd = 4, 32, 2, 128
    kvg, qdim, stride = 16, qh * hd, 8704
    max_seq = 4096
    pos0 = 30
    # fill cache with random previous tokens
    Kc = rng.standard_normal((max_seq, nkv, hd)).astype(np.float32) * 0.3
    Vc = rng.standard_normal((max_seq, nkv, hd)).astype(np.float32) * 0.3
    dKc, dVc = up(Kc), up(Vc)
    # chunk K/V in strided buffer at cols qdim..qdim+2*kdim
    buf = np.zeros((T, stride), np.float32)
    buf[:, qdim:qdim + nkv * hd] = rng.standard_normal((T, nkv * hd)).astype(np.float32)
    buf[:, qdim + nkv * hd:qdim + 2 * nkv * hd] = rng.standard_normal((T, nkv * hd)).astype(np.float32)
    buf[:, :qdim] = rng.standard_normal((T, qdim)).astype(np.float32)
    dB = up(buf)
    g.kv_copy_rows(ptr_add(dB, qdim * 4), ptr_add(dB, (qdim + nkv * hd) * 4), dKc, dVc, pos0, T, stride)
    g.sync()
    kc2 = dn(dKc, (max_seq, nkv, hd), np.float32); vc2 = dn(dVc, (max_seq, nkv, hd), np.float32)
    assert np.allclose(kc2[pos0:pos0 + T], buf[:, qdim:qdim + 256].reshape(T, nkv, hd), atol=1e-6)
    assert np.allclose(vc2[pos0:pos0 + T], buf[:, qdim + 256:qdim + 512].reshape(T, nkv, hd), atol=1e-6)

    for local, win in ((False, 2048), (True, 2048), (True, 8)):
        dOut = g.alloc(T * qdim * 4)
        g.attn_prefill(dB, dKc, dVc, dOut, pos0, T, stride, hd, kvg, nkv,
                       1.0 / np.sqrt(hd), local, win, qdim)
        g.sync()
        O = dn(dOut, (T, qh, hd), np.float32)
        Kfull = kc2.copy(); Vfull = vc2.copy()
        maxerr = 0.0
        for j in range(T):
            pos = pos0 + j
            if local:
                n = min(pos + 1, win); start = pos + 1 - n
            else:
                n = pos + 1; start = 0
            q_tok = buf[j, :qdim].reshape(qh, hd).astype(np.float64)
            for hq in range(qh):
                hk = hq // kvg
                ks = Kfull[start:start + n, hk, :].astype(np.float64)
                vs = Vfull[start:start + n, hk, :].astype(np.float64)
                sc = ks @ q_tok[hq] / np.sqrt(hd)
                p = np.exp(sc - sc.max()); p /= p.sum()
                ref = p @ vs
                maxerr = max(maxerr, np.max(np.abs(O[j, hq] - ref)) / np.max(np.abs(ref)))
        print(f"attn_prefill local={local} win={win}: max rel_err {maxerr:.2e}")
        assert maxerr < 1e-4
        g.free(dOut)


def test_elementwise_rows():
    print("== sigmoid_mul_strided / silu_mul_split / post_*_rows ==")
    T, N = 5, 4096
    A = rng.standard_normal((T, N)).astype(np.float32)
    Gbuf = rng.standard_normal((T, 8704)).astype(np.float32)
    dA, dG = up(A), up(Gbuf)
    dO = g.alloc(T * N * 4)
    g.sigmoid_mul_strided(dA, ptr_add(dG, 4608 * 4), dO, N, T, 8704); g.sync()
    O = dn(dO, (T, N), np.float32)
    ref = A * (1 / (1 + np.exp(-Gbuf[:, 4608:4608 + N])))
    e = np.max(np.abs(O - ref)) / np.max(np.abs(ref))
    print(f"sigmoid_mul_strided rel_err {e:.2e}"); assert e < 1e-5

    N2, Str2 = 19968, 39936
    G2 = rng.standard_normal((T, Str2)).astype(np.float32)
    dG2 = up(G2); dO2 = g.alloc(T * N2 * 4)
    g.silu_mul_split(dG2, dO2, N2, T, Str2); g.sync()
    O2 = dn(dO2, (T, N2), np.float32)
    g_, u_ = G2[:, :N2], G2[:, N2:]
    ref2 = (g_ / (1 + np.exp(-g_))) * u_
    e2 = np.max(np.abs(O2 - ref2)) / np.max(np.abs(ref2))
    print(f"silu_mul_split rel_err {e2:.2e}"); assert e2 < 1e-5

    N = 6656; T = 4
    X = rng.standard_normal((T, N)).astype(np.float32)
    R = rng.standard_normal((T, N)).astype(np.float32) * 0.3
    Wp = (1 + 0.1 * rng.standard_normal(N)).astype(np.float32)
    Wq = (1 + 0.1 * rng.standard_normal(N)).astype(np.float32)
    dX, dR, dWp, dWq = up(X), up(R), up(Wp), up(Wq)
    dH = g.alloc(T * N * 4)
    g.post_add_pre_rows(dR, dWp, dX, dWq, dH, T, N, 1e-8, 1e-5); g.sync()
    xp = dn(dX, (T, N), np.float32); h = dn(dH, (T, N), np.float32)
    rn = R.astype(np.float64) / np.sqrt(np.mean(R.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-8) * Wp
    refx = X + rn
    refh = refx / np.sqrt(np.mean(refx ** 2, axis=1, keepdims=True) + 1e-5) * Wq
    ex = np.max(np.abs(xp - refx)) / np.max(np.abs(refx))
    eh = np.max(np.abs(h - refh)) / np.max(np.abs(refh))
    print(f"post_add_pre_rows rel_err x={ex:.2e} h={eh:.2e}"); assert ex < 1e-5 and eh < 1e-5

    dXr = up(X); dR2 = up(R)
    g.post_norm_add_rows(dR2, dWp, dXr, T, N, 1e-8); g.sync()
    x2 = dn(dXr, (T, N), np.float32)
    refx2 = X + R.astype(np.float64) / np.sqrt(np.mean(R.astype(np.float64) ** 2, axis=1, keepdims=True) + 1e-8) * Wp
    e = np.max(np.abs(x2 - refx2)) / np.max(np.abs(refx2))
    print(f"post_norm_add_rows rel_err {e:.2e}"); assert e < 1e-5


def test_q4gemm():
    print("== q4gemm_gs256 (t8 / t16) ==")
    for tb in (8, 16):
        for M, K, T in ((64, 512, 32), (257, 6656, 32), (19968, 6656, 16)):
            G = K // 256
            q = rng.integers(0, 16, (M, K), dtype=np.uint8)
            packed = pack_int4(q)
            scale = rng.uniform(0.004, 0.02, (M, G)).astype(np.float16)
            offset = rng.uniform(-8, 8, (M, G)).astype(np.float16)
            x = (rng.standard_normal((T, K)) * 1.5).astype(np.float32)
            rq, rxs, rsc = qref(x)
            # put x through quant8_rows_perm for the real kernel path
            dX = up(x)
            dXQ = g.alloc(T * K); dXS = g.alloc(T * G * 4); dXSC = g.alloc(T * 4)
            g.quant8_rows_perm(dX, dXQ, dXS, dXSC, T, K)
            dW, dS, dO = up(packed), up(scale), up(offset)
            Tpad = ((T + tb - 1) // tb) * tb
            # pad rows (duplicate token 0) for Tpad > T handled by allocating padded X
            if Tpad > T:
                xp_ = np.zeros((Tpad, K), np.float32); xp_[:T] = x
                dXp = up(xp_); dXQ = g.alloc(Tpad * K); dXS = g.alloc(Tpad * G * 4); dXSC = g.alloc(Tpad * 4)
                g.quant8_rows_perm(dXp, dXQ, dXS, dXSC, Tpad, K)
                rows_eval = T
            else:
                rows_eval = T
                Tpad = T
            dY = g.alloc(Tpad * M * 4)
            g.q4gemm(dW, dS, dO, dXQ, dXS, dXSC, dY, M, K, Tpad, tb=tb); g.sync()
            Y = dn(dY, (Tpad, M), np.float32)[:rows_eval]
            # reference from the kernel's actual quantized activations (the GPU
            # quantizer may differ from NumPy by +-1 code on rare rint ties)
            kq = unperm_rows(dn(dXQ, (Tpad, K), np.int8), Tpad, K)[:rows_eval]
            kxs = dn(dXS, (Tpad, G), np.int32)[:rows_eval]
            ksc = dn(dXSC, Tpad, np.float32)[:rows_eval]
            ref = np.empty((rows_eval, M), np.float64)
            qf = q.astype(np.float64)
            s32, e32 = scale.astype(np.float64), offset.astype(np.float64)
            for t in range(rows_eval):
                dot = np.einsum("mgk,gk->mg", qf.reshape(M, G, 256), kq[t].astype(np.float64).reshape(G, 256))
                acc = ((dot + e32 * kxs[t][None, :]) * s32).sum(axis=1) * float(ksc[t])
                ref[t] = acc
            err = np.max(np.abs(Y - ref)) / np.max(np.abs(ref))
            print(f"t{tb} M={M:5d} K={K:5d} T={T:2d}: rel_err {err:.2e}")
            assert err < 1e-5
            for p in (dW, dS, dO, dY, dXQ, dXS, dXSC):
                g.free(p)


if __name__ == "__main__":
    test_quant8_rows_perm()
    test_rmsnorm_w_quant_rows()
    test_embed_norm_rows()
    test_qknorm_rope_rows()
    test_attn_prefill_and_kv()
    test_elementwise_rows()
    test_q4gemm()
    print("\nALL STAGE 2 PREFILL KERNEL TESTS OK")
