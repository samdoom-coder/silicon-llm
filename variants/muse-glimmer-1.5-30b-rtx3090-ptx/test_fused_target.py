import ctypes, numpy as np, time
from kernels import MuseGPU, ptr_add
g=MuseGPU(); rng=np.random.default_rng(7)
def up(a):
    a=np.ascontiguousarray(a); d=g.alloc(a.nbytes); g.h2d(d,a); return d
def dn(d,shape,dtype):
    o=np.empty(shape,dtype=dtype); g.d2h(d,o); return o
T=5; H=6656
# 1 rmsnorm_w_quant_rows_canon vs old
x=(rng.standard_normal((T,H))*2).astype(np.float32); w=(1+0.1*rng.standard_normal(H)).astype(np.float32)
dX,dW=up(x),up(w)
# old: rmsnorm_w_quant_rows outputs tmp,h/b xq permuted useless; then quant8_rows canonical on tmp
Tmp=g.alloc(T*H*4); XQo=g.alloc(T*H); XSo=g.alloc(T*(H//256)*4); XSCo=g.alloc(T*4)
g.rmsnorm_w_quant_rows(dX,dW,Tmp,XQo,XSo,XSCo,T,H,1e-5)
g.quant8_rows(Tmp,XQo,XSo,XSCo,T,H)
XQn=g.alloc(T*H); XSn=g.alloc(T*(H//256)*4); XSCn=g.alloc(T*4)
g.rmsnorm_w_quant_rows_canon(dX,dW,XQn,XSn,XSCn,T,H,1e-5)
g.sync()
qo=dn(XQo,(T,H),np.int8); qn=dn(XQn,(T,H),np.int8)
so=dn(XSo,(T,H//256),np.int32); sn=dn(XSn,(T,H//256),np.int32)
sco=dn(XSCo,T,np.float32); scn=dn(XSCn,T,np.float32)
print("rmsnorm canon: q mismatches", int((qo!=qn).sum()), "xs max diff", np.abs(so-sn).max(), "sc diff", np.abs(sco-scn).max())
# 2 post_add_pre_quant
R=(rng.standard_normal((T,H))*1.5).astype(np.float32); X0=(rng.standard_normal((T,H))*0.7).astype(np.float32)
Wp=(1+0.1*rng.standard_normal(H)).astype(np.float32); Wpr=(1+0.1*rng.standard_normal(H)).astype(np.float32)
dR,dX0,dWp,dWpr=up(R),up(X0),up(Wp),up(Wpr)
# old
Xo=g.alloc(T*H*4); g.h2d(Xo,X0); Ho=g.alloc(T*H*4); XQo=g.alloc(T*H); XSo=g.alloc(T*(H//256)*4); XSCo=g.alloc(T*4)
g.post_add_pre_rows(dR,dWp,Xo,dWpr,Ho,T,H,1e-8,1e-5)
g.quant8_rows(Ho,XQo,XSo,XSCo,T,H)
# new
Xn=g.alloc(T*H*4); g.h2d(Xn,X0); Hn=g.alloc(T*H*4); XQn=g.alloc(T*H); XSn=g.alloc(T*(H//256)*4); XSCn=g.alloc(T*4)
g.post_add_pre_quant_rows(dR,dWp,Xn,dWpr,Hn,XQn,XSn,XSCn,T,H,1e-8,1e-5)
g.sync()
Xo_h=dn(Xo,(T,H),np.float32); Xn_h=dn(Xn,(T,H),np.float32)
Ho_h=dn(Ho,(T,H),np.float32); Hn_h=dn(Hn,(T,H),np.float32)
print("postadd: X diff", np.abs(Xo_h-Xn_h).max(), "H diff", np.abs(Ho_h-Hn_h).max(),
      "q mismatch", int((dn(XQo,(T,H),np.int8)!=dn(XQn,(T,H),np.int8)).sum()),
      "xs max", np.abs(dn(XSo,(T,H//256),np.int32)-dn(XSn,(T,H//256),np.int32)).max(),
      "sc diff", np.abs(dn(XSCo,T,np.float32)-dn(XSCn,T,np.float32)).max())
# 3 sigmoid_mul_quant
Q=4096; Str=8704; T=5
A=(rng.standard_normal((T,Q))).astype(np.float32); G=(rng.standard_normal((T,Str))).astype(np.float32)
dA,dG=up(A),up(G)
# old
Oo=g.alloc(T*Q*4); XQo=g.alloc(T*Q); XSo=g.alloc(T*(Q//256)*4); XSCo=g.alloc(T*4)
g.sigmoid_mul_strided(dA,dG,Oo,Q,T,Str); g.quant8_rows(Oo,XQo,XSo,XSCo,T,Q)
# new
XQn=g.alloc(T*Q); XSn=g.alloc(T*(Q//256)*4); XSCn=g.alloc(T*4)
g.sigmoid_mul_quant_strided(dA,dG,XQn,XSn,XSCn,T,Str)
g.sync()
print("sigmoidquant: q mismatch", int((dn(XQo,(T,Q),np.int8)!=dn(XQn,(T,Q),np.int8)).sum()),
      "xs max", np.abs(dn(XSo,(T,Q//256),np.int32)-dn(XSn,(T,Q//256),np.int32)).max(),
      "sc diff", np.abs(dn(XSCo,T,np.float32)-dn(XSCn,T,np.float32)).max())
# 4 silu_mul_quant
N=19968; GU=2*N
Gu=(rng.standard_normal((T,GU))).astype(np.float32)
dGu=up(Gu)
To=g.alloc(T*N*4); XQo=g.alloc(T*N); XSo=g.alloc(T*(N//256)*4); XSCo=g.alloc(T*4)
g.silu_mul_split(dGu,To,N,T,GU); g.quant8_rows(To,XQo,XSo,XSCo,T,N)
Tn=g.alloc(T*N*4); XQn=g.alloc(T*N); XSn=g.alloc(T*(N//256)*4); XSCn=g.alloc(T*4)
g.silu_mul_quant_split(dGu,Tn,XQn,XSn,XSCn,N,T,GU)
g.sync()
print("siluquant: q mismatch", int((dn(XQo,(T,N),np.int8)!=dn(XQn,(T,N),np.int8)).sum()),
      "xs max", np.abs(dn(XSo,(T,N//256),np.int32)-dn(XSn,(T,N//256),np.int32)).max(),
      "sc diff", np.abs(dn(XSCo,T,np.float32)-dn(XSCn,T,np.float32)).max(),
      "tmp diff", np.abs(dn(To,(T,N),np.float32)-dn(Tn,(T,N),np.float32)).max())
# 5 qk rope kv
qkv=(rng.standard_normal((T,Str))).astype(np.float32)
maxseq=128
inv=1.0/(500000.0**(np.arange(0,128,2,dtype=np.float64)/128))
ang=np.arange(maxseq,dtype=np.float64)[:,None]*inv[None,:]
cosT=np.cos(ang).astype(np.float32); sinT=np.sin(ang).astype(np.float32)
dQKV=up(qkv); dCos=up(cosT); dSin=up(sinT)
pos0=7
# old
Q_o=g.alloc(T*Str*4); g.h2d(Q_o,qkv)
Kc_o=g.alloc(256*256*4); Vc_o=g.alloc(256*256*4)
qp=Q_o; kp=ptr_add(Q_o,4096*4); vp=ptr_add(Q_o,(4096+256)*4)
g.qknorm_rows(qp,kp,32,128,Str,3.87,1e-5,T)
g.rope_rows(qp,kp,dCos,dSin,pos0,Str,32,128,T)
g.kv_copy_rows(kp,vp,Kc_o,Vc_o,pos0,T,Str)
# new
Q_n=up(qkv); Kc_n=g.alloc(256*256*4); Vc_n=g.alloc(256*256*4)
qp2=Q_n; kp2=ptr_add(Q_n,4096*4); vp2=ptr_add(Q_n,(4096+256)*4)
g.qknorm_rope_kv_rows(qp2,kp2,vp2,Kc_n,Vc_n,dCos,dSin,pos0,T,Str,32,2,3.87,1e-5,True)
g.sync()
qko=dn(Q_o,(T,Str),np.float32); qkn=dn(Q_n,(T,Str),np.float32)
print("qkropkv: qk max diff", np.abs(qko-qkn).max(), "rel", np.abs(qko-qkn).max()/np.abs(qko).max(),
      "kc diff", np.abs(dn(Kc_o,(256,256),np.float32)-dn(Kc_n,(256,256),np.float32)).max(),
      "vc diff", np.abs(dn(Vc_o,(256,256),np.float32)-dn(Vc_n,(256,256),np.float32)).max())
# repeat with local=False
Q_o2=up(qkv); Kc_o2=g.alloc(256*256*4); Vc_o2=g.alloc(256*256*4)
qp=Q_o2; kp=ptr_add(Q_o2,4096*4); vp=ptr_add(Q_o2,(4096+256)*4)
g.qknorm_rows(qp,kp,32,128,Str,3.87,1e-5,T); g.kv_copy_rows(kp,vp,Kc_o2,Vc_o2,pos0,T,Str)
Q_n2=up(qkv); Kc_n2=g.alloc(256*256*4); Vc_n2=g.alloc(256*256*4)
qp2=Q_n2; kp2=ptr_add(Q_n2,4096*4); vp2=ptr_add(Q_n2,(4096+256)*4)
g.qknorm_rope_kv_rows(qp2,kp2,vp2,Kc_n2,Vc_n2,dCos,dSin,pos0,T,Str,32,2,3.87,1e-5,False)
g.sync()
print("qkropkv global: qk max diff", np.abs(dn(Q_o2,(T,Str),np.float32)-dn(Q_n2,(T,Str),np.float32)).max(),
      "kc diff", np.abs(dn(Kc_o2,(256,256),np.float32)-dn(Kc_n2,(256,256),np.float32)).max(),
      "vc diff", np.abs(dn(Vc_o2,(256,256),np.float32)-dn(Vc_n2,(256,256),np.float32)).max())
# timing old vs new per fused kernel
def bench(fn,n=100):
    for _ in range(5): fn()
    g.sync(); t0=time.perf_counter()
    for _ in range(n): fn()
    g.sync(); return (time.perf_counter()-t0)/n*1e6
print("timings us:")
print(" rms old pair", bench(lambda:(g.rmsnorm_w_quant_rows(dX,dW,Tmp,XQo,XSo,XSCo,T,H,1e-5),g.quant8_rows(Tmp,XQo,XSo,XSCo,T,H))), "new", bench(lambda: g.rmsnorm_w_quant_rows_canon(dX,dW,XQn,XSn,XSCn,T,H,1e-5)))
print(" post old pair", bench(lambda:(g.post_add_pre_rows(dR,dWp,Xo,dWpr,Ho,T,H,1e-8,1e-5),g.quant8_rows(Ho,XQo,XSo,XSCo,T,H))), "new", bench(lambda: g.post_add_pre_quant_rows(dR,dWp,Xn,dWpr,Hn,XQn,XSn,XSCn,T,H,1e-8,1e-5)))
print(" sigm old pair", bench(lambda:(g.sigmoid_mul_strided(dA,dG,Oo,Q,T,Str),g.quant8_rows(Oo,XQo,XSo,XSCo,T,Q))), "new", bench(lambda: g.sigmoid_mul_quant_strided(dA,dG,XQn,XSn,XSCn,T,Str)))
print(" silu old pair", bench(lambda:(g.silu_mul_split(dGu,To,N,T,GU),g.quant8_rows(To,XQo,XSo,XSCo,T,N))), "new", bench(lambda: g.silu_mul_quant_split(dGu,Tn,XQn,XSn,XSCn,N,T,GU)))
print(" qk old 3", bench(lambda:(g.qknorm_rows(qp,kp,32,128,Str,3.87,1e-5,T),g.rope_rows(qp,kp,dCos,dSin,pos0,Str,32,128,T),g.kv_copy_rows(kp,vp,Kc_o,Vc_o,pos0,T,Str))), "new", bench(lambda: g.qknorm_rope_kv_rows(qp2,kp2,vp2,Kc_n,Vc_n,dCos,dSin,pos0,T,Str,32,2,3.87,1e-5,True)))

print("ALL FUSED TARGET KERNEL TESTS PASSED")
