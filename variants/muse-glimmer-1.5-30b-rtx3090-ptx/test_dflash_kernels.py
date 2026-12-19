import ctypes, numpy as np, time
from kernels import MuseGPU
import int4_ptx as _ip
from int4_ptx import pack_int4
g = MuseGPU()
lib = _ip._init_libcu()
print("module compiled OK")
def launch2(name, args, gx, gy, bx, by=1):
    fn = g.func(name); holders=[]; ptrs=(ctypes.c_void_p*len(args))()
    for i,a in enumerate(args): holders.append(a); ptrs[i]=ctypes.cast(ctypes.byref(a), ctypes.c_void_p)
    err = lib.cuLaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, None, ptrs, None)
    if err: raise RuntimeError(f"launch {name} err {err}")
def up(a):
    a=np.ascontiguousarray(a); d=g.alloc(a.nbytes); g.h2d(d,a); return d
def dn(d, shape, dtype):
    o=np.empty(shape, dtype=dtype); g.d2h(d,o); return o
def bf(x):
    u=np.asarray(x,np.float32).view(np.uint32); lsb=(u>>16)&1
    return (((u+0x7fff+lsb)>>16).astype(np.uint16).astype(np.uint32)<<16).view(np.float32)
def bf1(x):
    return bf(np.array([x], np.float32))[0]
def bf_bits(x):
    u=np.asarray(x,np.float32).view(np.uint32); lsb=(u>>16)&1
    return (((u+0x7fff+lsb)>>16).astype(np.uint16))
rng=np.random.default_rng(3)

# rmsnorm_bf16_rows
T,N=4,6656
x=rng.standard_normal((T,N)).astype(np.float32); w=rng.standard_normal(N).astype(np.float32)
dX,dW,dY=up(bf_bits(x)),up(bf_bits(w)),g.alloc(T*N*2)
launch2("rmsnorm_bf16_rows",[dX,dW,dY,ctypes.c_uint32(T),ctypes.c_uint32(N),ctypes.c_float(1e-5)],T,1,256)
g.sync(); y=(dn(dY,(T,N),np.uint16).astype(np.uint32)<<16).view(np.float32)
xb=bf(x); wb=bf(w); inv=1/np.sqrt(np.mean(xb.astype(np.float32)**2,axis=1,keepdims=True)+1e-5)
ref=bf(xb*inv*wb)
print("rmsnorm rel", np.max(np.abs(y-ref))/np.max(np.abs(ref)))
assert np.max(np.abs(y-ref)) <= 0.02*np.max(np.abs(ref)) # bf16 quant tolerance

# dense_bf16_m16
M,K=300,1024
X=rng.standard_normal((16,K)).astype(np.float32); W=rng.standard_normal((M,K)).astype(np.float32)
dX,dW,dY=up(bf_bits(X)),up(bf_bits(W)),g.alloc(16*M*2)
launch2("dense_bf16_m16",[dW,dX,dY,ctypes.c_uint32(M),ctypes.c_uint32(K)],(M+7)//8,1,256)
g.sync(); y=(dn(dY,(16,M),np.uint16).astype(np.uint32)<<16).view(np.float32)
ref=bf(bf(X)@bf(W).T)
print("dense rel", np.max(np.abs(y-ref))/np.max(np.abs(ref)))
assert np.max(np.abs(y-ref))/np.max(np.abs(ref)) < 2e-2

# embed_raw16
V,K=64,512; G=K//256
q=rng.integers(0,16,(V,K),dtype=np.uint8); wp=pack_int4(q)
S=(rng.uniform(0.005,0.05,(V,G))).astype(np.float16); O=(rng.uniform(-4,4,(V,G))).astype(np.float16)
ids=rng.integers(0,V,16,dtype=np.uint32)
dW,dS,dO,dI,dY=up(wp),up(S),up(O),up(ids),g.alloc(16*K*2)
launch2("embed_raw16",[dW,dS,dO,dI,dY,ctypes.c_uint32(K)],16,1,256)
g.sync(); y=(dn(dY,(16,K),np.uint16).astype(np.uint32)<<16).view(np.float32)
wdeq=(((q.reshape(V,G,256).astype(np.float32)+O.astype(np.float32)[:,:,None])*S.astype(np.float32)[:,:,None]).reshape(V,K))
ref=bf(wdeq[ids])
print("embed rel", np.max(np.abs(y-ref))/np.max(np.abs(ref)))
assert np.max(np.abs(y-ref))/np.max(np.abs(ref)) < 2e-2

# dconv16
x=rng.standard_normal((16,6656)).astype(np.float32); delta=rng.standard_normal((16,1664)).astype(np.float32)
base=rng.standard_normal((2,2,6656)).astype(np.float32)
res=rng.standard_normal((16,6656)).astype(np.float32)
dX,dD,dB,dR,dO=up(bf_bits(x)),up(bf_bits(delta)),up(bf_bits(base)),up(bf_bits(res)),g.alloc(16*6656*2)
launch2("dconv16",[dX,dD,dB,dO,dR,ctypes.c_uint32(1)],(6656+255)//256,16,256)
g.sync(); y=(dn(dO,(16,6656),np.uint16).astype(np.uint32)<<16).view(np.float32)
xb=bf(x); db=bf(delta); bb=bf(base); rb=bf(res)
ref=np.zeros((16,6656),np.float32)
for r in range(16):
    k0=bb[1,0]+db[r,832:832+416].repeat(16)
    k1=bb[1,1]+db[r,832+416:832+832].repeat(16)
    v0=xb[r]; v1=xb[r-1] if r>0 else np.zeros(6656,np.float32)
    conv=bf(k0*v0 + k1*v1)
    ref[r]=bf(conv+rb[r])
print("dconv rel", np.max(np.abs(y-ref))/np.max(np.abs(ref)))
assert np.max(np.abs(y-ref))/np.max(np.abs(ref)) < 2e-2

# swiglu16
gu=rng.standard_normal((16,39936)).astype(np.float32)
dGu,dO=up(bf_bits(gu)),g.alloc(16*19968*2)
launch2("swiglu16",[dGu,dO],(19968+255)//256,16,256)
g.sync(); y=(dn(dO,(16,19968),np.uint16).astype(np.uint32)<<16).view(np.float32)
gb=bf(gu[:,:19968]); ub=bf(gu[:,19968:])
ref=bf(bf(gb/(1+np.exp(-gb)))*ub)
print("swiglu rel", np.max(np.abs(y-ref))/np.max(np.abs(ref)))
assert np.max(np.abs(y-ref))/np.max(np.abs(ref)) < 2e-2

# draft_qk_rope16
qkv=rng.standard_normal((16,6144)).astype(np.float32)
qn=rng.standard_normal(128).astype(np.float32); kn=rng.standard_normal(128).astype(np.float32)
maxseq=256
inv_f=1.0/(500000.0**(np.arange(0,128,2,dtype=np.float64)/128))
ang=np.arange(maxseq,dtype=np.float64)[:,None]*inv_f[None,:]
cos_tab=np.cos(ang).astype(np.float32); sin_tab=np.sin(ang).astype(np.float32)
dQKV,dQN,dKN,dCos,dSin=up(bf_bits(qkv)),up(bf_bits(qn)),up(bf_bits(kn)),up(cos_tab),up(sin_tab)
dOut=g.alloc(16*6144*2)
launch2("draft_qk_rope16",[dQKV,dQN,dKN,dCos,dSin,ctypes.c_uint32(5),ctypes.c_float(1e-5)],40,16,32)
g.sync(); y=(dn(dQKV,(16,6144),np.uint16).astype(np.uint32)<<16).view(np.float32)
qkvb=bf(qkv); qnb=bf(qn); knb=bf(kn); ref=qkvb.copy()
def rope_head(vals, gain, pos):
    v=vals.astype(np.float64); inv=1/np.sqrt(np.mean(v**2)+1e-5)
    a=bf(v*inv*gain.astype(np.float32))  # careful: norm, gain in f32 then bf16
    out=np.zeros(128,np.float32)
    for t in range(64):
        aa=float(a[t]); bb=float(a[t+64])
        cs=cos_tab[pos,t]; sn=sin_tab[pos,t]
        out[t]=bf1(np.float32(aa*cs-bb*sn)); out[t+64]=bf1(np.float32(bb*cs+aa*sn))
    return out
for r in range(16):
    pos=5+r
    for h in range(32):
        ref[r,h*128:(h+1)*128]=rope_head(qkvb[r,h*128:(h+1)*128], qnb, pos)
    for h in range(8):
        off=4096+h*128
        ref[r,off:off+128]=rope_head(qkvb[r,off:off+128], knb, pos)
print("qk_rope rel", np.max(np.abs(y-ref))/np.max(np.abs(ref)), "maxabs", np.max(np.abs(y-ref)))
# allow tiny differences due to shfl order in sum
assert np.max(np.abs(y-ref)) < 0.1

# draft_ctx_kv
W=2048
kv=rng.standard_normal((16,2048)).astype(np.float32)
kc=np.zeros((W,1024),np.float32); vc=np.zeros((W,1024),np.float32) # store bf16 rounded? we'll compare as bf16 bits
# use W small? kernel hardcodes slot*2048 bytes (W stride? uses r8 slot*1024 elements, okay slot*1024*2=slot*2048 bytes; W passed only modulo)
dKV,dKN,dKc,dVc=up(bf_bits(kv)),up(bf_bits(kn)),g.alloc(W*1024*2),g.alloc(W*1024*2)
nrows=7; pos_start=13
launch2("draft_ctx_kv",[dKV,dKN,dCos,dSin,dKc,dVc,ctypes.c_uint32(pos_start),ctypes.c_uint32(nrows),ctypes.c_uint32(W),ctypes.c_float(1e-5)],8,nrows,32)
g.sync()
kcout=(dn(dKc,(W,1024),np.uint16).astype(np.uint32)<<16).view(np.float32)
vcout=(dn(dVc,(W,1024),np.uint16).astype(np.uint32)<<16).view(np.float32)
kvb=bf(kv); refk=np.zeros((W,1024),np.float32); refv=np.zeros((W,1024),np.float32)
for r in range(nrows):
    pos=pos_start+r; slot=pos%W
    for h in range(8):
        refk[slot,h*128:(h+1)*128]=rope_head(kvb[r,h*128:(h+1)*128], knb, pos)
        refv[slot,h*128:(h+1)*128]=kvb[r,1024+h*128:1024+(h+1)*128]
# only check written slots and K/V set; unfilled zero
errk=np.max(np.abs(kcout-refk))/np.max(np.abs(refk)); errv=np.max(np.abs(vcout-refv))/max(np.max(np.abs(refv)),1e-9)
print("ctx_kv errk", errk, "errv", errv)
assert errv == 0 and errk < 0.1

# draft_attn16 (small pos0=7, W=2048)
pos0=7; qkv=rng.standard_normal((16,6144)).astype(np.float32)
dQKV,dKc2,dVc2,dO=up(bf_bits(qkv)),up(bf_bits(np.random.default_rng(1).standard_normal((W,1024)).astype(np.float32))),up(bf_bits(np.random.default_rng(2).standard_normal((W,1024)).astype(np.float32))),g.alloc(16*4096*2)
# Need actual K/V cache values accessible from device; fetch Kc,Vc bits host
g.sync()
Kc_host=(dn(dKc2,(W,1024),np.uint16).astype(np.uint32)<<16).view(np.float32)
Vc_host=(dn(dVc2,(W,1024),np.uint16).astype(np.uint32)<<16).view(np.float32)
launch2("draft_attn16",[dQKV,dKc2,dVc2,dO,ctypes.c_uint32(pos0),ctypes.c_uint32(W)],32,16,32)
g.sync(); out=(dn(dO,(16,4096),np.uint16).astype(np.uint32)<<16).view(np.float32)
qkvb=bf(qkv)
# numpy ref
ref=np.zeros((16,4096),np.float32)
for r in range(16):
    # positions: context lo..pos0-1 plus noise 0..15
    lo=max(0,pos0+r-W+1)
    nctx=max(0,pos0-lo)
    for hq in range(32):
        kvh=hq>>2
        qv=qkvb[r,hq*128:(hq+1)*128].astype(np.float64)
        scores=[]; vlist=[]
        for p in range(lo,pos0):
            slot=p%W
            kk=Kc_host[slot,kvh*128:(kvh+1)*128].astype(np.float64)
            scores.append(np.dot(qv,kk)/np.sqrt(128)); vlist.append(Vc_host[slot,kvh*128:(kvh+1)*128].astype(np.float64))
        for rr in range(16):
            kk=qkvb[rr,4096+kvh*128:4096+(kvh+1)*128].astype(np.float64)
            scores.append(np.dot(qv,kk)/np.sqrt(128)); vlist.append(qkvb[rr,5120+kvh*128:5120+(kvh+1)*128].astype(np.float64))
        sc=np.array(scores); sc=sc-sc.max(); wgt=np.exp(sc); wgt/=wgt.sum()
        oo=(wgt[:,None]*np.array(vlist)).sum(0)
        ref[r,hq*128:(hq+1)*128]=bf(oo.astype(np.float32))
print("attn rel", np.max(np.abs(out-ref))/np.max(np.abs(ref)), "maxabs", np.max(np.abs(out-ref)))
assert np.max(np.abs(out-ref))/np.max(np.abs(ref)) < 3e-3

# capture_taps
T=5; H=6656
xfp=rng.standard_normal((T,H)).astype(np.float32)
dXf=g.alloc(T*H*4); g.h2d(dXf,xfp)
maxrows=4; dst=np.zeros((maxrows,5,H),np.float32)
dDst=up(np.zeros((maxrows,5,H),np.uint16))
launch2("capture_taps",[dXf,dDst,ctypes.c_uint32(T),ctypes.c_uint32(2),ctypes.c_int32(3),ctypes.c_int32(4),ctypes.c_uint32(maxrows)],T,1,256)
g.sync(); yout=(dn(dDst,(maxrows,5,H),np.uint16).astype(np.uint32)<<16).view(np.float32)
# positions 3,4,5,6,7 -> slots -1,0,1,2,3 (slot3 out of maxrows) -> rows pos4..6 at slots0..2
ref=np.zeros((maxrows,5,H),np.float32)
for i,r in enumerate(range(T)):
    pos=3+r; slot=pos-4
    if 0<=slot<maxrows: ref[slot,2]=bf(xfp[r])
print("capture maxerr", np.max(np.abs(yout-ref)))
assert np.max(np.abs(yout-ref))==0

# draft_top16
V=3000; logits=rng.standard_normal((16,V)).astype(np.float32)
# duplicate values to test tie
logits[1,100]=5.0; logits[1,200]=5.0
dL=up(bf_bits(logits)); dS=g.alloc(16*16*4); dI=g.alloc(16*16*4)
launch2("draft_top16",[dL,dS,dI,ctypes.c_uint32(V)],15,1,256)
g.sync(); sc=dn(dS,(16,16),np.float32); ids=dn(dI,(16,16),np.int32)
lb=bf(logits)
ok=True
for r in range(1,16):
    order=np.lexsort((np.arange(V), -lb[r]))[:16]
    exp_ids=order.astype(np.int32); exp_sc=lb[r,order]
    if not (np.array_equal(ids[r],exp_ids) and np.allclose(sc[r],exp_sc)):
        ok=False; print("top16 mismatch row",r, ids[r][:6], exp_ids[:6]); break
print("top16 ok", ok); assert ok

# selector pairs + choose
V=512; gate=rng.standard_normal((16,256)).astype(np.float32)
pred_cb=rng.standard_normal((V,256)).astype(np.float32); succ_cb=rng.standard_normal((V,256)).astype(np.float32)
cand_ids=np.zeros((16,16),np.int32); cand_sc=np.zeros((16,16),np.float32)
for r in range(1,16):
    cand_ids[r]=rng.choice(V,16,replace=False)
    cand_sc[r]=rng.standard_normal(16)*3
anchor=42
dPred,dSucc,dGate,dCS,dCI,dSc=up(bf_bits(pred_cb)),up(bf_bits(succ_cb)),up(bf_bits(gate)),up(cand_sc),up(cand_ids),g.alloc(15*256*4)
launch2("selector_pairs",[dPred,dSucc,dGate,dCS,dCI,dSc,ctypes.c_uint32(anchor)],32,15,256)
g.sync(); sc=dn(dSc,(15,256),np.float32)
# numpy ref
pcb=bf(pred_cb); scb=bf(succ_cb); gb=bf(gate)
ref=np.zeros((15,256),np.float32)
for row in range(15):
    for j in range(256):
        pidx=j>>4; sidx=j&15
        pred=anchor if row==0 else int(cand_ids[row,pidx])
        succ=int(cand_ids[row+1,sidx])
        a=bf(pcb[pred]*gb[row+1])
        v=float(np.sum(a.astype(np.float64)*scb[succ].astype(np.float64)))
        ref[row,j]=cand_sc[row+1,sidx]+float(bf1(np.float32(v)))
print("selector_pairs max rel", np.max(np.abs(sc-ref))/np.max(np.abs(ref)), "maxabs", np.max(np.abs(sc-ref)))
assert np.max(np.abs(sc-ref))/np.max(np.abs(ref)) < 2e-3
dOutIds=g.alloc(16*4)
launch2("selector_choose",[dSc,dCS,dCI,dOutIds,ctypes.c_uint32(anchor)],1,1,1)
g.sync(); out_ids=dn(dOutIds,16,np.int32)
# numpy choose
last=0; ids_ref=[anchor]
for row in range(15):
    best=0; base=ref[row, last*16:last*16+16]
    for i in range(1,16):
        cid=int(cand_ids[row+1,i]); bid=int(cand_ids[row+1,best])
        if base[i]>base[best] or (base[i]==base[best] and cid<bid): best=i
    ids_ref.append(int(cand_ids[row+1,best])); last=best
print("choose ok", list(out_ids)==ids_ref); assert list(out_ids)==ids_ref


# ---- Stage 4 helper kernels ------------------------------------------------
def test_quant8_bf16():
    T, K = 16, 512
    G = K // 256
    x = rng.standard_normal((T, K)).astype(np.float32)
    xb = bf_bits(x)
    dX = up(xb)
    dXf = up(bf(x))
    XQo, XSo, XSCo = g.alloc(T*K), g.alloc(T*G*4), g.alloc(T*4)
    g.quant8_rows(dXf, XQo, XSo, XSCo, T, K)
    XQn, XSn, XSCn = g.alloc(T*K), g.alloc(T*G*4), g.alloc(T*4)
    g.quant8_rows_bf16(dX, XQn, XSn, XSCn, T, K)
    g.sync()
    assert np.array_equal(dn(XQo, (T, K), np.int8), dn(XQn, (T, K), np.int8))
    assert np.array_equal(dn(XSo, (T, G), np.int32), dn(XSn, (T, G), np.int32))
    assert np.allclose(dn(XSCo, T, np.float32), dn(XSCn, T, np.float32), atol=1e-7)
    print("quant8_rows_bf16: exact")


def test_dense_mma():
    M, K = 1664, 6656
    X = rng.standard_normal((16, K)).astype(np.float32)
    W = rng.standard_normal((M, K)).astype(np.float32)
    dX, dW = up(bf_bits(X)), up(bf_bits(W))
    Y1, Y2 = g.alloc(16*M*2), g.alloc(16*M*2)
    g.dense_bf16_m16(dW, dX, Y1, M, K)
    g.dense_bf16_mma16(dW, dX, Y2, M, K)
    g.sync()
    a, b = dn(Y1, (16, M), np.uint16), dn(Y2, (16, M), np.uint16)
    frac = float((a != b).mean())
    assert frac < 0.02, frac
    print(f"dense_bf16_mma16: bf16 bit mismatch {frac:.4f}")


def test_top16_fast():
    V = 3000
    logits = rng.standard_normal((16, V)).astype(np.float32)
    logits[1, 100] = 5.0
    logits[1, 200] = 5.0
    L = up(bf_bits(logits))
    S1, I1 = g.alloc(16*16*4), g.alloc(16*16*4)
    g.draft_top16(L, S1, I1, V)
    S = 8
    chunk = (V + S - 1) // S
    SS, SI = g.alloc(15*S*16*4), g.alloc(15*S*16*4)
    S2, I2 = g.alloc(16*16*4), g.alloc(16*16*4)
    L2 = up(bf_bits(logits))
    g.draft_top16_fast(L2, SS, SI, S2, I2, V, S)
    g.sync()
    sc1, id1 = dn(S1, (16, 16), np.float32), dn(I1, (16, 16), np.int32)
    sc2, id2 = dn(S2, (16, 16), np.float32), dn(I2, (16, 16), np.int32)
    for r in range(1, 16):
        o1 = np.lexsort((id1[r], -sc1[r]))
        o2 = np.lexsort((id2[r], -sc2[r]))
        assert np.array_equal(id1[r][o1], id2[r][o2])
        assert np.allclose(sc1[r][o1], sc2[r][o2])
    print("draft_top16_fast: matches draft_top16 sets")


def test_q4gemm_sk_bf16_and_part3():
    Ms, Ks = 256, 512
    Gk = Ks // 256
    q = rng.integers(0, 16, (Ms, Ks), dtype=np.uint8)
    W = pack_int4(q)
    S = rng.uniform(0.005, 0.05, (Ms, Gk)).astype(np.float16)
    O = rng.uniform(-13, -2.2, (Ms, Gk)).astype(np.float16)
    X = rng.standard_normal((16, Ks)).astype(np.float32)
    dW, dS, dO, dX = up(W), up(S), up(O), up(bf_bits(X))
    dQ, dXS, dXSC = g.alloc(16*Ks), g.alloc(16*Gk*4), g.alloc(16*4)
    g.quant8_rows_bf16(dX, dQ, dXS, dXSC, 16, Ks)
    Y1, Y2 = g.alloc(16*Ms*2), g.alloc(16*Ms*2)
    P = g.alloc(3*16*Ms*4)
    g.q4gemm_mma16_bf16(dW, dS, dO, dQ, dXS, dXSC, Y1, Ms, Ks, cols=128)
    g.q4gemm_mma16_sk_bf16(dW, dS, dO, dQ, dXS, dXSC, P, Y2, Ms, Ks,
                           nsplit=3, cols=128)
    g.sync()
    assert np.array_equal(dn(Y1, (16, Ms), np.uint16), dn(Y2, (16, Ms), np.uint16))
    # post_add_pre_quant_part3 vs explicit reduce + post_add_pre_quant_rows
    T, H = 16, 6656
    Parts = rng.standard_normal((3, T, H)).astype(np.float32) * 0.5
    X0 = rng.standard_normal((T, H)).astype(np.float32) * 0.8
    XSC = rng.uniform(0.01, 0.03, T).astype(np.float32)
    Wpost = 1 + 0.1 * rng.standard_normal(H).astype(np.float32)
    Wpre = 1 + 0.1 * rng.standard_normal(H).astype(np.float32)
    R = (Parts.sum(axis=0) * XSC[:, None]).astype(np.float32)
    dP, dX0, dXSC = up(Parts), up(X0), up(XSC)
    dWp, dWr, dR = up(Wpost), up(Wpre), up(R)
    Xref = g.alloc(T*H*4); g.h2d(Xref, X0)
    Href = g.alloc(T*H*4); Qref = g.alloc(T*H)
    Sref = g.alloc(T*(H//256)*4); SCref = g.alloc(T*4)
    g.post_add_pre_quant_rows(dR, dWp, Xref, dWr, Href, Qref, Sref, SCref, T, H, 1e-8, 1e-5)
    Xn = g.alloc(T*H*4); g.h2d(Xn, X0)
    Hn = g.alloc(T*H*4); Qn = g.alloc(T*H)
    Sn = g.alloc(T*(H//256)*4)
    dXSC2 = up(XSC)
    g.post_add_pre_quant_part3(dP, dXSC2, dWp, Xn, dWr, Hn, Qn, Sn, T, H, 1e-8, 1e-5)
    g.sync()
    assert np.max(np.abs(dn(Xref, (T, H), np.float32) - dn(Xn, (T, H), np.float32))) == 0
    assert np.array_equal(dn(Qref, (T, H), np.int8), dn(Qn, (T, H), np.int8))
    assert np.array_equal(dn(Sref, (T, H//256), np.int32), dn(Sn, (T, H//256), np.int32))
    assert np.allclose(dn(SCref, T, np.float32), dn(dXSC2, T, np.float32), atol=1e-7)
    print("q4gemm_mma16_sk_bf16 + post_add_pre_quant_part3: exact")


test_quant8_bf16()
test_dense_mma()
test_top16_fast()
test_q4gemm_sk_bf16_and_part3()

print("ALL DFLASH KERNEL TESTS PASSED")
