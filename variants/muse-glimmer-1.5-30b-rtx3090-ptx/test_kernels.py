#!/usr/bin/env python3
"""Unit tests for the Stage 1 kernels against NumPy references (run on GPU)."""
import numpy as np

from int4_ptx import pack_int4
from kernels import MuseGPU, ptr_add

rng = np.random.default_rng(11)
g = MuseGPU()
print("GPU:", g.name)


def hdr(t):
    return f"\n== {t} =="


def test_quant8():
    print(hdr("quant8"))
    for K in (256, 4096, 6656, 19968):
        x = (rng.standard_normal(K) * rng.uniform(0.5, 4.0)).astype(np.float32)
        dX = g.alloc(x.nbytes); dXQ = g.alloc(K); dXS = g.alloc((K // 256) * 4); dSC = g.alloc(4)
        g.h2d(dX, x)
        g.quant8(dX, dXQ, dXS, dSC, K); g.sync()
        xq = np.empty(K, np.int8); g.d2h(dXQ, xq)
        xs = np.empty(K // 256, np.int32); g.d2h(dXS, xs)
        sc = np.empty(1, np.float32); g.d2h(dSC, sc)
        amax = float(np.max(np.abs(x)))
        s = float(np.float16(max(amax / 127.0, 2.0 ** -24)))
        ref_q = np.clip(np.rint(x / np.float32(s)), -127, 127).astype(np.int8)
        ref_xs = ref_q.reshape(-1, 256).sum(axis=1, dtype=np.int32)
        dq = int(np.max(np.abs(xq.astype(np.int16) - ref_q.astype(np.int16))))
        dxs = int(np.max(np.abs(xs - ref_xs)))
        print(f"K={K:5d} scale={float(sc[0]):.8g} ref={s:.8g} max|dq|={dq} max|dxsum|={dxs}")
        assert float(sc[0]) == np.float32(s), (float(sc[0]), s)
        assert dq <= 1 and int(np.sum(xq != ref_q)) <= max(2, K // 2000)
        assert dxs <= 4
        for p in (dX, dXQ, dXS, dSC):
            g.free(p)


def _upload(a):
    d = g.alloc(a.nbytes)
    g.h2d(d, np.ascontiguousarray(a))
    return d


def _fetch(d, shape, dtype):
    out = np.empty(shape, dtype=dtype)
    g.d2h(d, out)
    return out


def test_rmsnorm():
    print(hdr("rmsnorm_w / post_norm_add / post_add_pre"))
    N = 6656
    for eps in (1e-5, 1e-8):
        x = rng.standard_normal(N).astype(np.float32)
        w = (rng.standard_normal(N) * 0.1 + 1.0).astype(np.float32)
        dX, dW = _upload(x), _upload(w)
        dY = g.alloc(N * 4)
        g.rmsnorm_w(dX, dW, dY, N, eps); g.sync()
        y = _fetch(dY, N, np.float32)
        ref = (x.astype(np.float64) * (1.0 / np.sqrt(np.mean(x.astype(np.float64) ** 2) + eps)) * w).astype(np.float32)
        err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
        print(f"rmsnorm_w eps={eps:g} rel_err={err:.2e}"); assert err < 1e-5

        # post_norm_add
        x0 = x.copy(); r = (rng.standard_normal(N) * 0.3).astype(np.float32)
        dR = _upload(r); dXp = _upload(x0)
        g.post_norm_add(dR, dW, dXp, N, eps); g.sync()
        xp = _fetch(dXp, N, np.float32)
        rn = r.astype(np.float64) / np.sqrt(np.mean(r.astype(np.float64) ** 2) + eps) * w
        refx = x0.astype(np.float64) + rn
        err = np.max(np.abs(xp - refx)) / np.max(np.abs(refx))
        print(f"post_norm_add eps={eps:g} rel_err={err:.2e}"); assert err < 1e-5

        # post_add_pre
        x0 = x.copy(); r = (rng.standard_normal(N) * 0.3).astype(np.float32)
        wpre = (rng.standard_normal(N) * 0.1 + 1.0).astype(np.float32)
        dR = _upload(r); dXp = _upload(x0); dWpre = _upload(wpre); dH = g.alloc(N * 4)
        g.post_add_pre(dR, dW, dXp, dWpre, dH, N, eps, 1e-5); g.sync()
        xp = _fetch(dXp, N, np.float32); h = _fetch(dH, N, np.float32)
        rn = r.astype(np.float64) / np.sqrt(np.mean(r.astype(np.float64) ** 2) + eps) * w
        refx = x0.astype(np.float64) + rn
        refh = refx / np.sqrt(np.mean(refx ** 2) + 1e-5) * wpre
        errx = np.max(np.abs(xp - refx)) / np.max(np.abs(refx))
        errh = np.max(np.abs(h - refh)) / np.max(np.abs(refh))
        print(f"post_add_pre eps={eps:g} rel_err_x={errx:.2e} rel_err_h={errh:.2e}")
        assert errx < 1e-5 and errh < 1e-5
        for p in (dX, dW, dY, dR, dXp, dWpre, dH):
            g.free(p)


def test_qknorm():
    print(hdr("qknorm"))
    qh, kh, hd = 32, 2, 128
    Q = rng.standard_normal((qh, hd)).astype(np.float32)
    K = rng.standard_normal((kh, hd)).astype(np.float32)
    dQ, dK = _upload(Q), _upload(K)
    eps, qs = 1e-5, 3.87
    g.qknorm(dQ, dK, qh, hd, qs, eps); g.sync()
    q2 = _fetch(dQ, (qh, hd), np.float32); k2 = _fetch(dK, (kh, hd), np.float32)
    def ref(x, f):
        xd = x.astype(np.float64)
        return (xd / np.sqrt(np.mean(xd ** 2, axis=-1, keepdims=True) + eps) * f)
    rq = ref(Q, qs); rk = ref(K, 1.0)
    eq = np.max(np.abs(q2 - rq)) / np.max(np.abs(rq)); ek = np.max(np.abs(k2 - rk)) / np.max(np.abs(rk))
    print(f"qknorm rel_err q={eq:.2e} k={ek:.2e}"); assert eq < 1e-5 and ek < 1e-5


def test_rope():
    print(hdr("rope_hs"))
    qh, kh, hd, pos = 32, 2, 128, 1234
    Q = rng.standard_normal((qh, hd)).astype(np.float32)
    K = rng.standard_normal((kh, hd)).astype(np.float32)
    inv = 1.0 / (500000.0 ** (np.arange(0, hd, 2) / hd))
    ang = pos * inv
    # precomputed tables: [max_pos, hd/2]
    ps = np.arange(pos + 1, dtype=np.float64)[:, None] * inv[None, :]
    cosT = np.cos(ps).astype(np.float32)
    sinT = np.sin(ps).astype(np.float32)
    dQ, dK, dC, dS = _upload(Q), _upload(K), _upload(cosT), _upload(sinT)
    g.rope(dQ, dK, dC, dS, pos, qh, hd); g.sync()
    q2 = _fetch(dQ, (qh, hd), np.float32); k2 = _fetch(dK, (kh, hd), np.float32)
    def ref(x):
        a, b = x[:, :64].astype(np.float64), x[:, 64:].astype(np.float64)
        c, s = np.cos(ang), np.sin(ang)
        return np.concatenate([a * c - b * s, b * c + a * s], axis=1)
    eq = np.max(np.abs(q2 - ref(Q))) / np.max(np.abs(ref(Q)))
    ek = np.max(np.abs(k2 - ref(K))) / np.max(np.abs(ref(K)))
    print(f"rope rel_err q={eq:.2e} k={ek:.2e}"); assert eq < 1e-5 and ek < 1e-5


def test_attn():
    print(hdr("attn"))
    hd, qh, nkv, kvg = 128, 32, 2, 16
    for n in (1, 17, 300):
        Q = rng.standard_normal((qh, hd)).astype(np.float32)
        Kc = rng.standard_normal((n, nkv, hd)).astype(np.float32)
        Vc = rng.standard_normal((n, nkv, hd)).astype(np.float32)
        dQ, dK, dV = _upload(Q), _upload(Kc), _upload(Vc)
        dO = g.alloc(qh * hd * 4)
        g.attn(dQ, dK, dV, dO, n, hd, kvg, nkv, 1.0 / np.sqrt(hd)); g.sync()
        O = _fetch(dO, (qh, hd), np.float32)
        ref = np.zeros_like(Q, dtype=np.float64)
        for hq in range(qh):
            hk = hq // kvg
            sc = Kc[:, hk, :].astype(np.float64) @ Q[hq].astype(np.float64) / np.sqrt(hd)
            p = np.exp(sc - sc.max()); p /= p.sum()
            ref[hq] = p @ Vc[:, hk, :].astype(np.float64)
        err = np.max(np.abs(O - ref)) / np.max(np.abs(ref))
        print(f"attn n={n:4d} rel_err={err:.2e}"); assert err < 1e-4
        for p in (dQ, dK, dV, dO):
            g.free(p)


def test_mlp_acts():
    print(hdr("sigmoid_mul / silu_mul"))
    N = 19968
    A = rng.standard_normal(N).astype(np.float32)
    G = rng.standard_normal(N).astype(np.float32)
    U = rng.standard_normal(N).astype(np.float32)
    dA, dG, dU = _upload(A), _upload(G), _upload(U)
    dO1, dO2 = g.alloc(N * 4), g.alloc(N * 4)
    g.sigmoid_mul(dA, dG, dO1, N); g.silu_mul(dG, dU, dO2, N); g.sync()
    o1 = _fetch(dO1, N, np.float32); o2 = _fetch(dO2, N, np.float32)
    r1 = A * (1.0 / (1.0 + np.exp(-G)))
    r2 = (G / (1.0 + np.exp(-G))) * U
    e1 = np.max(np.abs(o1 - r1)) / np.max(np.abs(r1)); e2 = np.max(np.abs(o2 - r2)) / np.max(np.abs(r2))
    print(f"sigmoid_mul rel_err={e1:.2e}  silu_mul rel_err={e2:.2e}")
    assert e1 < 1e-5 and e2 < 1e-5


def test_embed_norm():
    print(hdr("embed_norm"))
    V, K = 37, 6656
    G = K // 256
    q = rng.integers(0, 16, size=(V, K), dtype=np.uint8)
    packed = pack_int4(q)
    scale = rng.uniform(0.004, 0.02, size=(V, G)).astype(np.float16)
    offset = rng.uniform(-8, 8, size=(V, G)).astype(np.float16)
    dW, dS, dO = _upload(packed), _upload(scale), _upload(offset)
    tok = 13
    dY = g.alloc(K * 4)
    eps = 1e-5
    g.embed_norm(dW, dS, dO, tok, dY, K, eps); g.sync()
    y = _fetch(dY, K, np.float32)
    w = rng  # noqa
    wdeq = ((q[tok].reshape(G, 256).astype(np.float32) +
             offset[tok].astype(np.float32)[:, None]) * scale[tok].astype(np.float32)[:, None]).reshape(K)
    ref = wdeq.astype(np.float64) / np.sqrt(np.mean(wdeq.astype(np.float64) ** 2) + eps)
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"embed_norm rel_err={err:.2e}"); assert err < 1e-5


if __name__ == "__main__":
    test_quant8()
    test_rmsnorm()
    test_qknorm()
    test_rope()
    test_attn()
    test_mlp_acts()
    test_embed_norm()
    print("\nALL STAGE 1 KERNEL TESTS OK")


def test_fused_quant_kernels():
    print(hdr("fused quant kernels"))
    from int4_ptx import quantize_act_int8

    def qref(v):
        xq, xs, sc = quantize_act_int8(v.astype(np.float32))
        return xq, xs, sc

    N = 6656
    x = rng.standard_normal(N).astype(np.float32)
    w = (1 + 0.1 * rng.standard_normal(N)).astype(np.float32)
    eps = 1e-5
    dX, dW = _upload(x), _upload(w)
    dTmp = g.alloc(N * 4); dXQ = g.alloc(N); dXS = g.alloc((N // 256) * 4); dSC = g.alloc(4)
    g.rmsnorm_w_quant(dX, dW, dTmp, dXQ, dXS, dSC, N, eps); g.sync()
    tmp = _fetch(dTmp, N, np.float32); xq = _fetch(dXQ, N, np.int8)
    xs = _fetch(dXS, N // 256, np.int32); sc = _fetch(dSC, 1, np.float32)
    href = (x.astype(np.float64) / np.sqrt(np.mean(x.astype(np.float64) ** 2) + eps) * w).astype(np.float32)
    rq, rxs, rsc = qref(href)
    dq = int(np.sum(xq != rq))
    print(f"rmsnorm_w_quant tmp_err={np.max(np.abs(tmp - href))/np.max(np.abs(href)):.2e} "
          f"xq_diff={dq} xs_diff={np.max(np.abs(xs - rxs))} sc={float(sc[0]):.8g}/{float(rsc):.8g}")
    assert np.max(np.abs(tmp - href)) / np.max(np.abs(href)) < 1e-5 and dq <= 2
    assert np.max(np.abs(xs - rxs)) <= 4 and float(sc[0]) == np.float32(rsc)

    # sigmoid_mul_quant8 (N=4096)
    N = 4096
    A = rng.standard_normal(N).astype(np.float32)
    G = rng.standard_normal(N).astype(np.float32)
    dA, dG = _upload(A), _upload(G)
    dTmp = g.alloc(N * 4); dXQ = g.alloc(N); dXS = g.alloc((N // 256) * 4); dSC = g.alloc(4)
    g.sigmoid_mul_quant8(dA, dG, dTmp, dXQ, dXS, dSC, N); g.sync()
    tmp = _fetch(dTmp, N, np.float32); xq = _fetch(dXQ, N, np.int8)
    xs = _fetch(dXS, N // 256, np.int32); sc = _fetch(dSC, 1, np.float32)
    vref = A * (1 / (1 + np.exp(-G)))
    rq, rxs, rsc = qref(vref)
    print(f"sigmoid_mul_quant8 tmp_err={np.max(np.abs(tmp-vref))/np.max(np.abs(vref)):.2e} "
          f"xq_diff={int(np.sum(xq!=rq))} sc_match={float(sc[0])==np.float32(rsc)}")
    assert np.max(np.abs(tmp - vref)) / np.max(np.abs(vref)) < 1e-5
    assert int(np.sum(xq != rq)) <= 2 and float(sc[0]) == np.float32(rsc)

    # silu_mul_quant8 (N=19968)
    N = 19968
    G = rng.standard_normal(N).astype(np.float32)
    U = rng.standard_normal(N).astype(np.float32)
    dG, dU = _upload(G), _upload(U)
    dTmp = g.alloc(N * 4); dXQ = g.alloc(N); dXS = g.alloc((N // 256) * 4); dSC = g.alloc(4)
    g.silu_mul_quant8(dG, dU, dTmp, dXQ, dXS, dSC, N); g.sync()
    tmp = _fetch(dTmp, N, np.float32); xq = _fetch(dXQ, N, np.int8)
    xs = _fetch(dXS, N // 256, np.int32); sc = _fetch(dSC, 1, np.float32)
    vref = (G / (1 + np.exp(-G))) * U
    rq, rxs, rsc = qref(vref)
    print(f"silu_mul_quant8 tmp_err={np.max(np.abs(tmp-vref))/np.max(np.abs(vref)):.2e} "
          f"xq_diff={int(np.sum(xq!=rq))} sc_match={float(sc[0])==np.float32(rsc)}")
    assert np.max(np.abs(tmp - vref)) / np.max(np.abs(vref)) < 1e-5
    assert int(np.sum(xq != rq)) <= 2 and float(sc[0]) == np.float32(rsc)

    # argmax_softcap
    N = 202048
    logits = (rng.standard_normal(N) * 8.0).astype(np.float32)
    logits[123456] = 25.0
    dL = _upload(logits); dOut = g.alloc(4)
    mult, cap = 0.19611613513818404, 20.0
    g.argmax_softcap(dL, dOut, N, mult, cap); g.sync()
    idx = int(_fetch(dOut, 1, np.int32)[0])
    z = logits.astype(np.float64) * mult
    z = cap * np.tanh(z / cap)
    ref = int(np.argmax(z))
    print(f"argmax_softcap idx={idx} ref={ref}")
    assert idx == ref


test_fused_quant_kernels()
print("\nALL FUSED KERNEL TESTS OK")


def test_v2_and_argmax2():
    print(hdr("q4gemv v2 / argmax2"))
    from int4_ptx import quantize_act_int8
    rng2 = np.random.default_rng(5)
    M, K = 257, 6656
    G = K // 256
    packed = rng2.integers(0, 256, size=(M, K // 2), dtype=np.uint8)
    scale = rng2.uniform(0.004, 0.02, size=(M, G)).astype(np.float16)
    offset = rng2.uniform(-8, 8, size=(M, G)).astype(np.float16)
    x = rng2.standard_normal(K).astype(np.float32) * 2.0
    xq, xs, xsc = quantize_act_int8(x)
    dW, dS, dO = _upload(packed), _upload(scale), _upload(offset)
    dXQ, dXS, dSC = _upload(xq), _upload(xs), _upload(np.array([xsc], np.float32))
    dY = g.alloc(M * 4)
    g.q4gemv_v2(dW, dS, dO, dXQ, dXS, dY, M, K, dSC); g.sync()
    y = _fetch(dY, M, np.float32)
    from int4_ptx import unpack_int4, dequant_reference
    q = unpack_int4(packed)
    w = dequant_reference(q, scale, offset)
    ref = w.astype(np.float64) @ (xq.astype(np.float64) * float(xsc))
    err = np.max(np.abs(y - ref)) / np.max(np.abs(ref))
    print(f"q4gemv_v2 M={M} K={K} rel_err={err:.2e}"); assert err < 5e-5

    N = 202048
    logits = (rng2.standard_normal(N) * 6.0).astype(np.float32)
    dL = _upload(logits); dO = g.alloc(4); dScr = g.alloc(64 * 8)
    mult, cap = 0.19611613513818404, 20.0
    g.argmax_softcap2(dL, dScr, dO, N, mult, cap); g.sync()
    idx = int(_fetch(dO, 1, np.int32)[0])
    z = logits.astype(np.float64) * mult
    refidx = int(np.argmax(cap * np.tanh(z / cap)))
    print(f"argmax_softcap2 idx={idx} ref={refidx}"); assert idx == refidx


test_v2_and_argmax2()
print("\nALL V2 TESTS OK")
