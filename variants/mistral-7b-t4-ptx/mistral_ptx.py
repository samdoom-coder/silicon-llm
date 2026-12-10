#!/usr/bin/env python3
"""Mistral-7B-specific kernels.

Base kernels (q8gemv, rmsnorm, embed_q8, silu_mul, rope, argmax) are reused
from t4ptx.py.  Mistral differs from the Qwen3 variants in ways that need
variant kernels (generic versions first written for SmolLM3-3B):

* GQA is 32 Q / 8 KV heads (group 4) at hidden 4096.  The base attn kernel
  hardcodes q_per_kv = 2 (a shift) -> attn_gqa, the same two-pass
  online-softmax algorithm with the KV head computed as q_head / group at
  runtime, launched with one warp per Q head (1024 threads).
* KV append with a runtime stride (copy2g / copy2gb) instead of the base
  copy2 kernel's hardcoded 1024-float row (Mistral's row is also 1024, but
  the generic form is what the batched path needs anyway).
* Fused residual-add + RMSNorm (add_rmsnorm / add_loop), as in Qwen3-1.7B.
* Batched prefill variants for 16-token chunks (copy2gb, attn_gqab,
  add_loopb): the GEMM-side kernels (q8gemm16, ropeb, rmsnorm with
  vectors, silu_mul with vectors) are reused from the base, but the
  base batched helpers hardcode the 0.6B shapes (GQA group 2, hidden
  1024), hence the generic versions below.
"""
import ctypes
import t4ptx

_ADD = r"""
.visible .entry add_loop(
    .param .u64 pX, .param .u64 pY, .param .u32 pN)
{
    .reg .pred %p<4>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<12>;
    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pY];
    ld.param.u32 %r1, [pN];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ntid.x;
    shl.b32 %r4, %r3, 2;
    shl.b32 %r5, %r2, 2;
ALOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra ALDONE;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd4];
    ld.global.v4.f32 {%f5,%f6,%f7,%f8}, [%rd5];
    add.f32 %f1, %f1, %f5;
    add.f32 %f2, %f2, %f6;
    add.f32 %f3, %f3, %f7;
    add.f32 %f4, %f4, %f8;
    st.global.v4.f32 [%rd4], {%f1,%f2,%f3,%f4};
    add.u32 %r5, %r5, %r4;
    bra ALOOP;
ALDONE:
    ret;
}
"""

_FUSED = r"""
.visible .entry add_rmsnorm(
    .param .u64 pX, .param .u64 pR, .param .u64 pW, .param .u64 pH,
    .param .u32 pN, .param .f32 pEps)
{
    .reg .pred %p<4>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<28>;
    .shared .align 4 .b8 smem[1024];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pR];
    ld.param.u64 %rd3, [pW];
    ld.param.u64 %rd4, [pH];
    ld.param.u32 %r1, [pN];
    ld.param.f32 %f1, [pEps];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ntid.x;
    shl.b32 %r4, %r2, 2;
    shl.b32 %r5, %r3, 2;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r6, %r4;
FSUMLOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra FSUMDONE;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    ld.global.v4.f32 {%f10,%f11,%f12,%f13}, [%rd6];
    ld.global.v4.f32 {%f14,%f15,%f16,%f17}, [%rd7];
    add.f32 %f10, %f10, %f14;
    add.f32 %f11, %f11, %f15;
    add.f32 %f12, %f12, %f16;
    add.f32 %f13, %f13, %f17;
    st.global.v4.f32 [%rd6], {%f10,%f11,%f12,%f13};
    fma.rn.f32 %f2, %f10, %f10, %f2;
    fma.rn.f32 %f2, %f11, %f11, %f2;
    fma.rn.f32 %f2, %f12, %f12, %f2;
    fma.rn.f32 %f2, %f13, %f13, %f2;
    add.u32 %r6, %r6, %r5;
    bra FSUMLOOP;
FSUMDONE:
    mov.u32 %r7, smem;
    shl.b32 %r8, %r2, 2;
    add.u32 %r8, %r7, %r8;
    st.shared.f32 [%r8], %f2;
    bar.sync 0;
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra FREDSKIP;
    mov.f32 %f3, 0f00000000;
    mov.u32 %r9, 0;
FREDLOOP:
    setp.ge.u32 %p1, %r9, 256;
    @%p1 bra FREDDONE;
    shl.b32 %r10, %r9, 2;
    add.u32 %r10, %r7, %r10;
    ld.shared.f32 %f4, [%r10];
    add.f32 %f3, %f3, %f4;
    add.u32 %r9, %r9, 1;
    bra FREDLOOP;
FREDDONE:
    st.shared.f32 [%r7], %f3;
FREDSKIP:
    bar.sync 0;
    ld.shared.f32 %f5, [%r7];
    cvt.rn.f32.u32 %f6, %r1;
    div.rn.f32 %f5, %f5, %f6;
    add.f32 %f5, %f5, %f1;
    rsqrt.approx.f32 %f7, %f5;

    mov.u32 %r6, %r4;
FOUTLOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra FOUTDONE;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd3, %rd5;
    ld.global.v4.f32 {%f20,%f21,%f22,%f23}, [%rd6];
    ld.global.v4.f32 {%f24,%f25,%f26,%f27}, [%rd7];
    mul.f32 %f20, %f20, %f7;
    mul.f32 %f21, %f21, %f7;
    mul.f32 %f22, %f22, %f7;
    mul.f32 %f23, %f23, %f7;
    mul.f32 %f20, %f20, %f24;
    mul.f32 %f21, %f21, %f25;
    mul.f32 %f22, %f22, %f26;
    mul.f32 %f23, %f23, %f27;
    add.u64 %rd8, %rd4, %rd5;
    st.global.v4.f32 [%rd8], {%f20,%f21,%f22,%f23};
    add.u32 %r6, %r6, %r5;
    bra FOUTLOOP;
FOUTDONE:
    ret;
}
"""

_COPY2G = r"""
// ===========================================================================
// Generic-stride KV append: copy the K and V rows (pStride floats each) into
// the KV caches at position pPos.  Cache layout is [pos][stride], stride a
// multiple of 4.  One block; launch with blockDim.x = min(256, stride/4).
// Unlike the base copy2 kernel, nothing is hardcoded to 1024 floats / 256
// threads, so any (n_kv_heads, head_dim) with n_kv*head_dim a multiple of 4
// works (Mistral: 8 x 128 = 1024).
// ===========================================================================
.visible .entry copy2g(
    .param .u64 pK, .param .u64 pV, .param .u64 pKC, .param .u64 pVC,
    .param .u32 pPos, .param .u32 pStride)
{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [pK];
    ld.param.u64 %rd2, [pV];
    ld.param.u64 %rd3, [pKC];
    ld.param.u64 %rd4, [pVC];
    ld.param.u32 %r1, [pPos];
    ld.param.u32 %r2, [pStride];

    mov.u32 %r3, %tid.x;
    shl.b32 %r3, %r3, 2;              // element index, 4 per thread
    mov.u32 %r4, %ntid.x;
    shl.b32 %r4, %r4, 2;              // step
    mul.lo.u32 %r5, %r1, %r2;         // cache row base, in elements
CLOOP:
    setp.ge.u32 %p1, %r3, %r2;
    @%p1 bra CDONE;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd6];
    add.u32 %r6, %r5, %r3;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.v4.f32 [%rd8], {%f1,%f2,%f3,%f4};
    add.u64 %rd9, %rd2, %rd5;
    ld.global.v4.f32 {%f5,%f6,%f7,%f8}, [%rd9];
    add.u64 %rd10, %rd4, %rd7;
    st.global.v4.f32 [%rd10], {%f5,%f6,%f7,%f8};
    add.u32 %r3, %r3, %r4;
    bra CLOOP;
CDONE:
    ret;
}
"""

_COPY2GB = r"""
// ===========================================================================
// Batched generic-stride KV append.  blockIdx.x = token index.  Copies the
// K/V rows (pDstStride floats each) out of a token-major [tokens][pSrcStride]
// buffer into the KV caches at positions pPos0 + token, cache layout
// [pos][pDstStride].  Launch with blockDim.x = min(256, pDstStride/4).
// ===========================================================================
.visible .entry copy2gb(
    .param .u64 pK, .param .u64 pV, .param .u64 pKC, .param .u64 pVC,
    .param .u32 pPos0, .param .u32 pSrcStride, .param .u32 pDstStride)
{
    .reg .pred %p<4>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [pK];
    ld.param.u64 %rd2, [pV];
    ld.param.u64 %rd3, [pKC];
    ld.param.u64 %rd4, [pVC];
    ld.param.u32 %r1, [pPos0];
    ld.param.u32 %r2, [pSrcStride];
    ld.param.u32 %r3, [pDstStride];

    mov.u32 %r4, %ctaid.x;            // token
    mul.lo.u32 %r5, %r4, %r2;         // source row base, elements
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;         // K source row
    add.u64 %rd7, %rd2, %rd5;         // V source row
    add.u32 %r6, %r1, %r4;            // cache position
    mul.lo.u32 %r7, %r6, %r3;         // dest row base, elements
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd9, %rd3, %rd8;         // K cache row
    add.u64 %rd10, %rd4, %rd8;        // V cache row

    mov.u32 %r8, %tid.x;
    shl.b32 %r8, %r8, 2;              // element index, 4 per thread
    mov.u32 %r9, %ntid.x;
    shl.b32 %r9, %r9, 2;              // step
CBLOOP:
    setp.ge.u32 %p1, %r8, %r3;
    @%p1 bra CBDONE;
    mul.wide.u32 %rd11, %r8, 4;       // element offset, bytes
    add.u64 %rd12, %rd6, %rd11;
    ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd12];
    add.u64 %rd12, %rd9, %rd11;
    st.global.v4.f32 [%rd12], {%f1,%f2,%f3,%f4};
    add.u64 %rd12, %rd7, %rd11;
    ld.global.v4.f32 {%f5,%f6,%f7,%f8}, [%rd12];
    add.u64 %rd12, %rd10, %rd11;
    st.global.v4.f32 [%rd12], {%f5,%f6,%f7,%f8};
    add.u32 %r8, %r8, %r9;
    bra CBLOOP;
CBDONE:
    ret;
}
"""

_ADDLOOPB = r"""
// ===========================================================================
// Batched residual add: X[t] += Y[t] for t in [0, grid.x), N floats each.
// Token-major buffers [tokens][N]; each block loops over its token's row.
// ===========================================================================
.visible .entry add_loopb(
    .param .u64 pX, .param .u64 pY, .param .u32 pN)
{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<12>;
    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pY];
    ld.param.u32 %r1, [pN];
    mov.u32 %r2, %ctaid.x;
    mul.lo.u32 %r2, %r2, %r1;
    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd1, %rd1, %rd3;
    add.u64 %rd2, %rd2, %rd3;
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ntid.x;
    shl.b32 %r5, %r3, 2;
    shl.b32 %r6, %r4, 2;
ABLOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra ABDONE;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd5];
    ld.global.v4.f32 {%f5,%f6,%f7,%f8}, [%rd6];
    add.f32 %f1, %f1, %f5;
    add.f32 %f2, %f2, %f6;
    add.f32 %f3, %f3, %f7;
    add.f32 %f4, %f4, %f8;
    st.global.v4.f32 [%rd5], {%f1,%f2,%f3,%f4};
    add.u32 %r5, %r5, %r6;
    bra ABLOOP;
ABDONE:
    ret;
}
"""

# attn_gqa: the base attn algorithm (one warp per Q head, 4 of 128 dims per
# lane, two passes with online softmax) with the KV head derived from a
# runtime group parameter instead of the hardcoded q_per_kv = 2 shift.
_src = t4ptx.PTX_SRC
_start = _src.index(".visible .entry attn(")
_end = _src.index("\n}\n", _start) + 3
_attn = _src[_start:_end]
_attn = _attn.replace(".visible .entry attn(", ".visible .entry attn_gqa(", 1)
_attn = _attn.replace(".param .u32 pKVH, .param .f32 pScale)",
                      ".param .u32 pKVH, .param .u32 pGroup, .param .f32 pScale)", 1)
_attn = _attn.replace("ld.param.u32 %r3, [pKVH];",
                      "ld.param.u32 %r3, [pKVH];\n    ld.param.u32 %r12, [pGroup];", 1)
_attn = _attn.replace("shr.u32 %r7, %r5, 1;",
                      "div.u32 %r7, %r5, %r12;", 1)
_attn = _attn.replace("// kv head (q_per_kv = 2)", "// kv head = q head / group", 1)
assert ".entry attn_gqa(" in _attn and "div.u32 %r7, %r5, %r12;" in _attn, _attn[:400]

# attn_gqab: same runtime-group transform applied to the batched attnb
# (blockIdx.x = token; each token attends to pos0 + token + 1 cached keys).
_bstart = _src.index(".visible .entry attnb(")
_bend = _src.index("\n}\n", _bstart) + 3
_attnb = _src[_bstart:_bend]
_attnb = _attnb.replace(".visible .entry attnb(", ".visible .entry attn_gqab(", 1)
_attnb = _attnb.replace(".param .u32 pKVH,", ".param .u32 pKVH, .param .u32 pGroup,", 1)
_attnb = _attnb.replace("ld.param.u32 %r3, [pKVH];",
                        "ld.param.u32 %r3, [pKVH];\n    ld.param.u32 %r12, [pGroup];", 1)
_attnb = _attnb.replace("shr.u32 %r7, %r5, 1;",
                        "div.u32 %r7, %r5, %r12;", 1)
assert ".entry attn_gqab(" in _attnb and "div.u32 %r7, %r5, %r12;" in _attnb, _attnb[:400]
assert _attnb.count("%r12") == 2, _attnb.count("%r12")  # param load + div only

PTXM7 = t4ptx.PTX_SRC + "\n" + _attn + _ADD + _FUSED + _COPY2G + _COPY2GB + _ADDLOOPB + _attnb


class GPUMistral(t4ptx.GPU):
    def __init__(self, device=0):
        super().__init__(device=device, ptx=PTXM7)

    def add_loop(self, X, Y, N):
        self.launch("add_loop", [X, Y, ctypes.c_uint32(N)], 1, 256)

    def add_rmsnorm(self, X, R, W, H, N, eps=1e-6):
        self.launch("add_rmsnorm", [X, R, W, H, ctypes.c_uint32(N),
                                    ctypes.c_float(eps)], 1, 256)

    def copy2g(self, K, V, KC, VC, pos, stride):
        assert stride % 4 == 0, stride
        block = min(256, max(32, stride // 4))
        self.launch("copy2g", [K, V, KC, VC, ctypes.c_uint32(pos),
                               ctypes.c_uint32(stride)], 1, block)

    def attn_gqa(self, Q, K, V, O, n, qh, kvh, scale, group=None):
        if group is None:
            group = qh // kvh
        assert qh % kvh == 0 and group * kvh == qh, (qh, kvh, group)
        self.launch("attn_gqa", [Q, K, V, O, ctypes.c_uint32(n),
                                 ctypes.c_uint32(qh), ctypes.c_uint32(kvh),
                                 ctypes.c_uint32(group), ctypes.c_float(scale)],
                    1, qh * 32)

    # ---- batched prefill helpers (grid.x = tokens in chunk) -------------
    def copy2gb(self, K, V, KC, VC, pos0, src_stride, dst_stride, tokens):
        assert dst_stride % 4 == 0, dst_stride
        block = min(256, max(32, dst_stride // 4))
        self.launch("copy2gb", [K, V, KC, VC, ctypes.c_uint32(pos0),
                                ctypes.c_uint32(src_stride),
                                ctypes.c_uint32(dst_stride)], tokens, block)

    def add_loopb(self, X, Y, N, tokens):
        self.launch("add_loopb", [X, Y, ctypes.c_uint32(N)], tokens, 256)

    def attn_gqab(self, Q, K, V, O, pos0, qh, kvh, scale, stride, tokens, group=None):
        if group is None:
            group = qh // kvh
        assert qh % kvh == 0 and group * kvh == qh, (qh, kvh, group)
        self.launch("attn_gqab", [Q, K, V, O, ctypes.c_uint32(pos0),
                                  ctypes.c_uint32(qh), ctypes.c_uint32(kvh),
                                  ctypes.c_uint32(group), ctypes.c_float(scale),
                                  ctypes.c_uint32(stride)],
                    tokens, qh * 32)
