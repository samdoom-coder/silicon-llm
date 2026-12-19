import numpy as np, time
from kernels import MuseGPU, ptr_add
g = MuseGPU(); rng = np.random.default_rng(5)
def up(a):
    a=np.ascontiguousarray(a); d=g.alloc(a.nbytes); g.h2d(d,a); return d
Tmax, qh, hd, kvg, nkv = 12, 32, 128, 16, 2
qdim, stride, max_seq = qh*hd, 8704, 4096
part = g.alloc(32*32*8*132*4)
# correctness vs numpy
for T, pos0, local, win, n_avail in ((1, 50, True, 2048, 60), (1, 900, False, 2048, 1000), (9, 512, True, 2048, 600), (9, 512, True, 64, 600)):
    Kc = rng.standard_normal((max_seq, nkv, hd)).astype(np.float32)*0.3
    Vc = rng.standard_normal((max_seq, nkv, hd)).astype(np.float32)*0.3
    buf = np.zeros((T, stride), np.float32)
    buf[:, :qdim] = rng.standard_normal((T, qdim)).astype(np.float32)
    dQ, dKc, dVc = up(buf), up(Kc), up(Vc)
    dO = g.alloc(T*qdim*4)
    g.attn_splitK(dQ, dKc, dVc, part, dO, pos0, T, stride, qdim, hd, kvg, nkv, 8, 1/np.sqrt(hd), local, win)
    g.sync()
    O = np.empty((T, qdim), np.float32); g.d2h(dO, O); O = O.reshape(T, qh, hd)
    maxerr = 0.0
    for j in range(T):
        pos = pos0 + j
        n = min(pos+1, win) if local else pos+1
        start = pos + 1 - n if local else 0
        qt = buf[j, :qdim].reshape(qh, hd).astype(np.float64)
        for hq in range(qh):
            hk = hq // kvg
            sc = Kc[start:start+n, hk].astype(np.float64) @ qt[hq] / np.sqrt(hd)
            p = np.exp(sc - sc.max()); p /= p.sum()
            ref = p @ Vc[start:start+n, hk].astype(np.float64)
            maxerr = max(maxerr, np.max(np.abs(O[j, hq] - ref)) / np.max(np.abs(ref)))
    print(f"attn_splitK T={T:2d} pos0={pos0:4d} local={local} win={win}: max rel_err {maxerr:.2e}")
    assert maxerr < 2e-5
# speed: decode T=1 at n=61/513/2048 (local & global) vs warp decode
L = None
for n in (61, 513, 2048):
    T=1; pos0=n-1
    Kc = rng.standard_normal((max_seq, nkv, hd)).astype(np.float32)*0.3
    Vc = rng.standard_normal((max_seq, nkv, hd)).astype(np.float32)*0.3
    buf = np.zeros((T, stride), np.float32); buf[:, :qdim] = rng.standard_normal((T,qdim)).astype(np.float32)
    dQ, dKc, dVc = up(buf), up(Kc), up(Vc); dO = g.alloc(T*qdim*4)
    def bench(fn, rep=10):
        fn(); g.sync(); t0=time.perf_counter()
        for _ in range(rep): fn()
        g.sync(); return (time.perf_counter()-t0)/rep*1e3
    t_new = bench(lambda: g.attn_splitK(dQ, dKc, dVc, part, dO, pos0, 1, stride, qdim, hd, kvg, nkv, 8, 1/np.sqrt(hd), True, 2048))
    t_old = bench(lambda: g.attn_warp_decode(dQ, dKc, dVc, dO, pos0, stride, qdim, hd, kvg, nkv, 1/np.sqrt(hd), True, 2048))
    print(f"decode attention n={n:4d}: warp {t_old:.3f} ms/layer -> splitK {t_new:.3f} ms/layer ({t_old/t_new:.1f}x)")
