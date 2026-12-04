#!/usr/bin/env python3
import ctypes
import numpy as np
import torch
import torch.nn.functional as F
from qwen35_ptx import GPU35
from t4ptx import q8_quantize

rng = np.random.default_rng(0)

def up(g, a):
    a = np.ascontiguousarray(a)
    d = g.alloc(max(1, a.nbytes))
    g.h2d(d, a)
    return d

def test_rmsnorm(g):
    for N, T in [(2560, 2), (256, 4)]:
        x = rng.standard_normal((T, N)).astype(np.float32)
        w = rng.standard_normal(N).astype(np.float32)
        ref = x / np.sqrt(np.mean(x*x, axis=1, keepdims=True) + 1e-6) * (1 + w)
        dx, dw, dy = up(g, x), up(g, w), g.alloc(x.nbytes)
        g.rmsnorm_zc(dx, dw, dy, N, 1e-6, T); g.sync()
        y = np.empty_like(x); g.d2h(dy, y)
        err = np.max(np.abs(y-ref))/np.max(np.abs(ref))
        print(f"rmsnorm_zc N={N} err={err:.2e}"); assert err < 1e-4
    print("rmsnorm_zc ok")

def test_l2norm(g):
    T, N = 16, 128
    x = rng.standard_normal((T, N)).astype(np.float32)
    scale = 1.0/np.sqrt(N)
    ref = x / np.sqrt((x*x).sum(1, keepdims=True) + 1e-6) * scale
    dx, dy = up(g, x), g.alloc(x.nbytes)
    g.l2norm(dx, dy, N, T, scale); g.sync()
    y = np.empty_like(x); g.d2h(dy, y)
    err = np.max(np.abs(y-ref))/np.max(np.abs(ref))
    print(f"l2norm err={err:.2e}"); assert err < 1e-4
    print("l2norm ok")

def test_conv(g):
    C = 512
    x = rng.standard_normal(C).astype(np.float32)
    hist = rng.standard_normal((C, 3)).astype(np.float32)
    w = rng.standard_normal((C, 4)).astype(np.float32)
    ref = F.silu(torch.tensor(w[:,0]*hist[:,0] + w[:,1]*hist[:,1] + w[:,2]*hist[:,2] + w[:,3]*x)).numpy()
    dx, dh, dw, dy = up(g, x), up(g, hist), up(g, w), g.alloc(C*4)
    g.conv1d_silu(dx, dh, dw, dy, C); g.sync()
    y = np.empty(C, np.float32); g.d2h(dy, y)
    err = np.max(np.abs(y-ref))/np.max(np.abs(ref))
    print(f"conv1d err={err:.2e}"); assert err < 1e-4
    h = np.empty_like(hist); g.d2h(dh, h)
    assert np.array_equal(h, np.stack([hist[:,1],hist[:,2],x],1))
    print("conv1d ok")

def test_gate(g):
    n = 32
    a = rng.standard_normal(n).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float32)
    alog = rng.standard_normal(n).astype(np.float32)
    dt = rng.standard_normal(n).astype(np.float32)
    g_ref = -np.exp(alog) * np.log1p(np.exp(a+dt))
    beta_ref = 1/(1+np.exp(-b))
    da, db, dal, ddt, dg, dbe = up(g,a), up(g,b), up(g,alog), up(g,dt), g.alloc(n*4), g.alloc(n*4)
    g.gate_linear(da, db, dal, ddt, dg, dbe, n); g.sync()
    gout = np.empty(n, np.float32); bout = np.empty(n, np.float32)
    g.d2h(dg, gout); g.d2h(dbe, bout)
    eg = np.max(np.abs(gout-g_ref))/np.max(np.abs(g_ref))
    eb = np.max(np.abs(bout-beta_ref))
    print(f"gate g_err={eg:.2e} beta_err={eb:.2e}"); assert eg < 1e-5 and eb < 1e-5
    print("gate ok")

def test_delta(g):
    VH, KH, D = 32, 16, 128
    q = rng.standard_normal((KH, D)).astype(np.float32)
    k = rng.standard_normal((KH, D)).astype(np.float32)
    v = rng.standard_normal((VH, D)).astype(np.float32)
    state = rng.standard_normal((VH, D, D)).astype(np.float32) * 0.01
    gl = rng.standard_normal(VH).astype(np.float32) * 0.1
    beta = (1/(1+np.exp(-rng.standard_normal(VH)))).astype(np.float32)
    ref_state = state.copy().astype(np.float64)
    ref_out = np.zeros((VH,D), np.float64)
    for h in range(VH):
        kh = h // 2
        dec = np.exp(gl[h])
        S = ref_state[h] * dec
        kv = S.T @ k[kh]  # [D]
        delta = (v[h] - kv) * beta[h]
        S = S + np.outer(k[kh], delta)
        ref_state[h] = S
        ref_out[h] = S.T @ q[kh]
    dq,dk,dv,ds,dgl,dbe,dout = up(g,q),up(g,k),up(g,v),up(g,state),up(g,gl),up(g,beta),g.alloc(VH*D*4)
    g.delta_rule(dq,dk,dv,ds,dgl,dbe,dout,VH,KH,D); g.sync()
    out = np.empty((VH,D), np.float32); g.d2h(dout,out)
    st = np.empty_like(state); g.d2h(ds,st)
    eo = np.max(np.abs(out-ref_out))/np.max(np.abs(ref_out))
    es = np.max(np.abs(st-ref_state))/np.max(np.abs(ref_state))
    print(f"delta out_err={eo:.2e} state_err={es:.2e}"); assert eo < 1e-4 and es < 1e-4
    print("delta ok")

def test_gated_norm(g):
    H, N = 32, 128
    x = rng.standard_normal((H,N)).astype(np.float32)
    z = rng.standard_normal((H,N)).astype(np.float32)
    w = rng.standard_normal(N).astype(np.float32)
    ref = (x / np.sqrt(np.mean(x*x,axis=1,keepdims=True)+1e-6) * w) * (z/(1+np.exp(-z)))
    dx,dz,dw,dy = up(g,x),up(g,z),up(g,w),g.alloc(x.nbytes)
    g.rmsnorm_gated(dx,dz,dw,dy,N,1e-6,H); g.sync()
    y = np.empty_like(x); g.d2h(dy,y)
    err = np.max(np.abs(y-ref))/np.max(np.abs(ref))
    print(f"rmsnorm_gated err={err:.2e}"); assert err < 1e-4
    print("rmsnorm_gated ok")

def test_rope(g):
    QH,KH,HD = 16,4,256
    pos = 7
    q = rng.standard_normal((QH,HD)).astype(np.float32)
    k = rng.standard_normal((KH,HD)).astype(np.float32)
    inv = 1.0/(1e7**(np.arange(0,64,2)/64.0))
    cos = np.cos(np.arange(16)[:,None]*inv[None,:]).astype(np.float32)
    sin = np.sin(np.arange(16)[:,None]*inv[None,:]).astype(np.float32)
    def rp(x):
        x0=x[:32]; x1=x[32:64]; c=cos[pos]; s=sin[pos]
        out=x.copy(); out[:32]=x0*c-x1*s; out[32:64]=x0*s+x1*c
        return out
    rq=q.copy(); rk=k.copy()
    for h in range(QH): rq[h]=rp(q[h])
    for h in range(KH): rk[h]=rp(k[h])
    dq,dk,dc,ds = up(g,q),up(g,k),up(g,cos),up(g,sin)
    g.rope_partial(dq,dk,dc,ds,pos,QH,KH,HD); g.sync()
    qo=np.empty_like(q); ko=np.empty_like(k); g.d2h(dq,qo); g.d2h(dk,ko)
    err=max(np.max(np.abs(qo-rq)),np.max(np.abs(ko-rk)))
    print(f"rope_partial err={err:.2e}"); assert err < 1e-6
    print("rope_partial ok")

def test_attn(g):
    QH,KVH,HD,N = 16,4,256,9
    q = rng.standard_normal((QH,HD)).astype(np.float32)
    K = rng.standard_normal((N,KVH,HD)).astype(np.float32)
    V = rng.standard_normal((N,KVH,HD)).astype(np.float32)
    scale = 1/np.sqrt(HD)
    ref = np.zeros((QH,HD),np.float32)
    for h in range(QH):
        kv = h//4
        s = (K[:,kv,:] @ q[h]) * scale
        e = np.exp(s-s.max()); p=e/e.sum()
        ref[h] = p @ V[:,kv,:]
    dq,dK,dV,dO = up(g,q),up(g,K),up(g,V),g.alloc(q.nbytes)
    g.attn256(dq,dK,dV,dO,N,QH,KVH,scale); g.sync()
    y=np.empty_like(q); g.d2h(dO,y)
    err=np.max(np.abs(y-ref))/np.max(np.abs(ref))
    print(f"attn256 err={err:.2e}"); assert err < 1e-4
    print("attn256 ok")

def test_sigmoid_add(g):
    n=4096
    x=rng.standard_normal(n).astype(np.float32)
    gate=rng.standard_normal(n).astype(np.float32)
    ref=x*(1/(1+np.exp(-gate)))
    dx,dg=up(g,x),up(g,gate)
    g.sigmoid_mul(dx,dg,n); g.sync()
    y=np.empty(n,np.float32); g.d2h(dx,y)
    err=np.max(np.abs(y-ref))/np.max(np.abs(ref))
    print(f"sigmoid_mul err={err:.2e}"); assert err < 1e-6
    # add_loop
    n2=2560
    a=rng.standard_normal(n2).astype(np.float32); b=rng.standard_normal(n2).astype(np.float32)
    da,db=up(g,a),up(g,b); g.add_loop(da,db,n2); g.sync()
    y=np.empty(n2,np.float32); g.d2h(da,y)
    assert np.max(np.abs(y-(a+b)))<1e-5
    print("sigmoid/add ok")

def test_big_gemv(g):
    M,K=64,2560
    W=rng.standard_normal((M,K)).astype(np.float32)*0.02
    x=rng.standard_normal(K).astype(np.float32)
    q,s=q8_quantize(W)
    Wq=(q.astype(np.float32).reshape(M,K//32,32)*s[:,:,None]).reshape(M,K)
    ref=Wq@x
    dW,dS,dX,dY=up(g,q),up(g,s),up(g,x),g.alloc(M*4)
    g.gemv(dW,dS,dX,dY,M,K); g.sync()
    y=np.empty(M,np.float32); g.d2h(dY,y)
    err=np.max(np.abs(y-ref))/np.max(np.abs(ref))
    print(f"q8gemv K=2560 err={err:.2e}"); assert err<1e-5
    print("big gemv ok")

if __name__ == "__main__":
    g=GPU35(0)
    print("GPU", g.name)
    test_rmsnorm(g); test_l2norm(g); test_conv(g); test_gate(g)
    test_delta(g); test_gated_norm(g); test_rope(g); test_attn(g)
    test_sigmoid_add(g); test_big_gemv(g)
    print("ALL QWEN35 KERNELS OK")
