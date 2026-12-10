#!/usr/bin/env python3
"""Hand-written PTX kernels + minimal CUDA driver host for Tesla T4 (SM75)."""
import ctypes
import os
import numpy as np

# ---------------------------------------------------------------------------
# PTX source.  Every kernel is hand-written; ptxas/driver JIT turns it into
# SM75 SASS.  No CUDA C, no cuBLAS, no PyTorch in this file.
# ---------------------------------------------------------------------------

PTX_SRC = r"""
.version 7.5
.target sm_75
.address_size 64

// ===========================================================================
// Q8_0 GEMV: y[row] = sum_k q[row,k] * scale[row,k/32] * x[k]
// One warp per row, 4 int8 + 4 floats per lane per 128-element chunk.
// K must be a multiple of 128.
// ===========================================================================
.visible .entry q8gemv(
    .param .u64 pW, .param .u64 pS, .param .u64 pX, .param .u64 pY,
    .param .u32 pM, .param .u32 pK)
{
    .reg .pred %p<4>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<24>;

    ld.param.u64 %rd1, [pW];
    ld.param.u64 %rd2, [pS];
    ld.param.u64 %rd3, [pX];
    ld.param.u64 %rd4, [pY];
    ld.param.u32 %r1, [pM];
    ld.param.u32 %r2, [pK];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra QDONE;

    shr.u32 %r8, %r2, 5;
    mul.lo.u32 %r9, %r7, %r2;
    cvt.u64.u32 %rd5, %r9;
    add.u64 %rd6, %rd1, %rd5;
    mul.lo.u32 %r10, %r7, %r8;
    mul.wide.u32 %rd7, %r10, 4;
    add.u64 %rd8, %rd2, %rd7;

    shr.u32 %r11, %r2, 7;
    shl.b32 %r12, %r5, 2;
    cvt.u64.u32 %rd9, %r12;
    mul.wide.u32 %rd10, %r12, 4;
    add.u64 %rd11, %rd3, %rd10;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r13, 0;
QLOOP:
    setp.ge.u32 %p2, %r13, %r11;
    @%p2 bra QRED;

    shl.b32 %r14, %r13, 7;
    add.u32 %r14, %r14, %r12;
    cvt.u64.u32 %rd12, %r14;
    add.u64 %rd13, %rd6, %rd12;
    ld.global.u32 %r15, [%rd13];

    shl.b32 %r16, %r13, 9;
    cvt.u64.u32 %rd14, %r16;
    add.u64 %rd15, %rd11, %rd14;
    ld.global.v4.f32 {%f10,%f11,%f12,%f13}, [%rd15];

    shr.u32 %r17, %r5, 3;
    mad.lo.u32 %r17, %r13, 4, %r17;
    mul.wide.u32 %rd16, %r17, 4;
    add.u64 %rd17, %rd8, %rd16;
    ld.global.f32 %f14, [%rd17];

    bfe.s32 %r18, %r15, 0, 8;
    bfe.s32 %r19, %r15, 8, 8;
    bfe.s32 %r20, %r15, 16, 8;
    bfe.s32 %r21, %r15, 24, 8;
    cvt.rn.f32.s32 %f15, %r18;
    cvt.rn.f32.s32 %f16, %r19;
    cvt.rn.f32.s32 %f17, %r20;
    cvt.rn.f32.s32 %f18, %r21;
    mul.f32 %f15, %f15, %f10;
    fma.rn.f32 %f15, %f16, %f11, %f15;
    fma.rn.f32 %f15, %f17, %f12, %f15;
    fma.rn.f32 %f15, %f18, %f13, %f15;
    fma.rn.f32 %f1, %f14, %f15, %f1;

    add.u32 %r13, %r13, 1;
    bra QLOOP;

QRED:
    shfl.sync.down.b32 %f2, %f1, 16, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 8, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 4, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 2, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f2;
    shfl.sync.down.b32 %f2, %f1, 1, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f2;

    setp.ne.u32 %p1, %r5, 0;
    @%p1 bra QDONE;
    mul.wide.u32 %rd18, %r7, 4;
    add.u64 %rd19, %rd4, %rd18;
    st.global.f32 [%rd19], %f1;
QDONE:
    ret;
}

// ===========================================================================
// RMSNorm.  grid.x = number of independent vectors, each of length pN.
// blockDim.x = 256.  base = blockIdx.x * N.
// ===========================================================================
.visible .entry rmsnorm(
    .param .u64 pX, .param .u64 pW, .param .u64 pY,
    .param .u32 pN, .param .f32 pEps)
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<12>;
    .shared .align 4 .b8 smem[1024];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pW];
    ld.param.u64 %rd3, [pY];
    ld.param.u32 %r1, [pN];
    ld.param.f32 %f1, [pEps];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %ctaid.x;
    mul.lo.u32 %r5, %r4, %r1;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd3, %rd4;

    mov.f32 %f2, 0f00000000;
    mov.u32 %r6, %r2;
RSUMLOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra RSUMDONE;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f3, [%rd8];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r6, %r6, %r3;
    bra RSUMLOOP;
RSUMDONE:
    mov.u32 %r7, smem;
    shl.b32 %r8, %r2, 2;
    add.u32 %r8, %r7, %r8;
    st.shared.f32 [%r8], %f2;
    bar.sync 0;

    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra RREDSKIP;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r9, 0;
RREDLOOP:
    setp.ge.u32 %p1, %r9, 256;
    @%p1 bra RREDDONE;
    shl.b32 %r10, %r9, 2;
    add.u32 %r10, %r7, %r10;
    ld.shared.f32 %f5, [%r10];
    add.f32 %f4, %f4, %f5;
    add.u32 %r9, %r9, 1;
    bra RREDLOOP;
RREDDONE:
    st.shared.f32 [%r7], %f4;
RREDSKIP:
    bar.sync 0;
    ld.shared.f32 %f6, [%r7];

    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f7, %f6, %f7;
    add.f32 %f7, %f7, %f1;
    rsqrt.approx.f32 %f8, %f7;

    mov.u32 %r6, %r2;
ROUTLOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra ROUTDONE;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f3, [%rd8];
    add.u64 %rd9, %rd2, %rd7;
    ld.global.f32 %f5, [%rd9];
    mul.f32 %f3, %f3, %f8;
    mul.f32 %f3, %f3, %f5;
    add.u64 %rd10, %rd6, %rd7;
    st.global.f32 [%rd10], %f3;
    add.u32 %r6, %r6, %r3;
    bra ROUTLOOP;
ROUTDONE:
    ret;
}

// ===========================================================================
// RMSNorm over heads, batched across tokens.
//   blockIdx.x = token * heads + head
//   base = token * stride + head * N
// ===========================================================================
.visible .entry rmsnorm_heads(
    .param .u64 pX, .param .u64 pW, .param .u64 pY,
    .param .u32 pN, .param .u32 pStride, .param .u32 pHeads,
    .param .f32 pEps)
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<12>;
    .shared .align 4 .b8 smem[1024];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pW];
    ld.param.u64 %rd3, [pY];
    ld.param.u32 %r1, [pN];
    ld.param.u32 %r5, [pStride];
    ld.param.u32 %r6, [pHeads];
    ld.param.f32 %f1, [pEps];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %ctaid.x;
    div.u32 %r7, %r4, %r6;
    rem.u32 %r8, %r4, %r6;
    mul.lo.u32 %r9, %r7, %r5;
    mul.lo.u32 %r10, %r8, %r1;
    add.u32 %r9, %r9, %r10;
    mul.wide.u32 %rd4, %r9, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd3, %rd4;

    mov.f32 %f2, 0f00000000;
    mov.u32 %r10, %r2;
HSUMLOOP:
    setp.ge.u32 %p1, %r10, %r1;
    @%p1 bra HSUMDONE;
    mul.wide.u32 %rd7, %r10, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f3, [%rd8];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r10, %r10, %r3;
    bra HSUMLOOP;
HSUMDONE:
    mov.u32 %r11, smem;
    shl.b32 %r12, %r2, 2;
    add.u32 %r12, %r11, %r12;
    st.shared.f32 [%r12], %f2;
    bar.sync 0;

    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra HREDSKIP;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r13, 0;
HREDLOOP:
    setp.ge.u32 %p1, %r13, 256;
    @%p1 bra HREDDONE;
    shl.b32 %r14, %r13, 2;
    add.u32 %r14, %r11, %r14;
    ld.shared.f32 %f5, [%r14];
    add.f32 %f4, %f4, %f5;
    add.u32 %r13, %r13, 1;
    bra HREDLOOP;
HREDDONE:
    st.shared.f32 [%r11], %f4;
HREDSKIP:
    bar.sync 0;
    ld.shared.f32 %f6, [%r11];

    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f7, %f6, %f7;
    add.f32 %f7, %f7, %f1;
    rsqrt.approx.f32 %f8, %f7;

    mov.u32 %r10, %r2;
HOUTLOOP:
    setp.ge.u32 %p1, %r10, %r1;
    @%p1 bra HOUTDONE;
    mul.wide.u32 %rd7, %r10, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f3, [%rd8];
    add.u64 %rd9, %rd2, %rd7;
    ld.global.f32 %f5, [%rd9];
    mul.f32 %f3, %f3, %f8;
    mul.f32 %f3, %f3, %f5;
    add.u64 %rd10, %rd6, %rd7;
    st.global.f32 [%rd10], %f3;
    add.u32 %r10, %r10, %r3;
    bra HOUTLOOP;
HOUTDONE:
    ret;
}

// ===========================================================================
// Q8_0 embedding row dequant: y[d] = q[token,d] * scale[token,d/32]
// 256 threads, 4 contiguous elements per thread.
// ===========================================================================
.visible .entry embed_q8(
    .param .u64 pQ, .param .u64 pS, .param .u32 pTok,
    .param .u64 pY, .param .u32 pK)
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pS];
    ld.param.u32 %r1, [pTok];
    ld.param.u64 %rd3, [pY];
    ld.param.u32 %r2, [pK];

    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ntid.x;
    shl.b32 %r5, %r3, 2;
    shr.u32 %r6, %r2, 5;
    mul.lo.u32 %r7, %r1, %r2;
    mul.lo.u32 %r8, %r1, %r6;

ELOOP:
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra EDONE;
    shr.u32 %r9, %r5, 5;
    add.u32 %r10, %r8, %r9;
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f1, [%rd5];

    add.u32 %r11, %r7, %r5;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.u32 %r12, [%rd7];
    bfe.s32 %r13, %r12, 0, 8;
    bfe.s32 %r14, %r12, 8, 8;
    bfe.s32 %r15, %r12, 16, 8;
    bfe.s32 %r16, %r12, 24, 8;
    cvt.rn.f32.s32 %f2, %r13;
    cvt.rn.f32.s32 %f3, %r14;
    cvt.rn.f32.s32 %f4, %r15;
    cvt.rn.f32.s32 %f5, %r16;
    mul.f32 %f2, %f2, %f1;
    mul.f32 %f3, %f3, %f1;
    mul.f32 %f4, %f4, %f1;
    mul.f32 %f5, %f5, %f1;
    cvt.u64.u32 %rd8, %r5;
    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd10, %rd3, %rd9;
    st.global.v4.f32 [%rd10], {%f2,%f3,%f4,%f5};
    shl.b32 %r17, %r4, 2;
    add.u32 %r5, %r5, %r17;
    bra ELOOP;
EDONE:
    ret;
}

// ===========================================================================
// x[i] += y[i]   (one block, 4 floats/thread)
// ===========================================================================
.visible .entry addf(
    .param .u64 pX, .param .u64 pY, .param .u32 pN)
{
    .reg .pred %p<4>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<12>;
    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pY];
    ld.param.u32 %r1, [pN];
    mov.u32 %r2, %ctaid.x;
    mul.lo.u32 %r2, %r2, %r1;
    mov.u32 %r3, %tid.x;
    shl.b32 %r4, %r3, 2;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra ADONE;
    add.u32 %r5, %r2, %r4;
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
ADONE:
    ret;
}

// ===========================================================================
// SwiGLU: out[i] = silu(gu[i]) * gu[i + half]
// grid.x = half/256, blockDim.x = 256
// ===========================================================================
.visible .entry silu_mul(
    .param .u64 pGU, .param .u64 pO, .param .u32 pHalf)
{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd1, [pGU];
    ld.param.u64 %rd2, [pO];
    ld.param.u32 %r1, [pHalf];
    mov.u32 %r2, %ctaid.x;
    shl.b32 %r3, %r1, 1;
    mul.lo.u32 %r2, %r2, %r3;
    mov.u32 %r4, %tid.x;
    mov.u32 %r8, %ntid.x;
SLOOP:
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra SDONE;
    add.u32 %r5, %r2, %r4;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    add.u32 %r6, %r5, %r1;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    mul.f32 %f3, %f1, 0fBFB8AA3B;
    ex2.approx.f32 %f3, %f3;
    add.f32 %f3, %f3, 0f3F800000;
    rcp.approx.f32 %f3, %f3;
    mul.f32 %f4, %f1, %f3;
    mul.f32 %f4, %f4, %f2;
    shr.b32 %r7, %r2, 1;
    add.u32 %r7, %r7, %r4;
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd7, %rd2, %rd7;
    st.global.f32 [%rd7], %f4;
    add.u32 %r4, %r4, %r8;
    bra SLOOP;
SDONE:
    ret;
}

// ===========================================================================
// Copy current K/V row into the KV cache at position pPos.
// 256 threads, 4 floats/thread; K and V are each 1024 floats for Qwen3-0.6B.
// ===========================================================================
.visible .entry copy2(
    .param .u64 pK, .param .u64 pV, .param .u64 pKC,
    .param .u64 pVC, .param .u32 pPos)
{
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<12>;
    ld.param.u64 %rd1, [pK];
    ld.param.u64 %rd2, [pV];
    ld.param.u64 %rd3, [pKC];
    ld.param.u64 %rd4, [pVC];
    ld.param.u32 %r1, [pPos];
    mov.u32 %r2, %tid.x;
    shl.b32 %r3, %r2, 4;
    cvt.u64.u32 %rd5, %r3;          // source byte offset (tid*16)
    mul.wide.u32 %rd6, %r1, 4096;   // pos*4096
    add.u64 %rd9, %rd5, %rd6;       // destination byte offset
    add.u64 %rd6, %rd1, %rd5;       // K source
    add.u64 %rd7, %rd3, %rd9;       // K cache
    ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd6];
    st.global.v4.f32 [%rd7], {%f1,%f2,%f3,%f4};
    add.u64 %rd6, %rd2, %rd5;       // V source
    add.u64 %rd8, %rd4, %rd9;       // V cache
    ld.global.v4.f32 {%f5,%f6,%f7,%f8}, [%rd6];
    st.global.v4.f32 [%rd8], {%f5,%f6,%f7,%f8};
    ret;
}

// ===========================================================================
// NeoX split-half RoPE on Q and K.  One block per head, 64 threads.
// blockIdx < qh -> Q head; otherwise K head (blockIdx - qh).
// ===========================================================================
.visible .entry rope(
    .param .u64 pQ, .param .u64 pK, .param .u64 pCos,
    .param .u64 pSin, .param .u32 pPos, .param .u32 pQH,
    .param .u32 pKH)
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<10>;
    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u64 %rd3, [pCos];
    ld.param.u64 %rd4, [pSin];
    ld.param.u32 %r1, [pPos];
    ld.param.u32 %r2, [pQH];
    ld.param.u32 %r3, [pKH];
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    setp.ge.u32 %p1, %r5, 64;
    @%p1 bra RDONE;
    setp.ge.u32 %p1, %r4, %r2;
    @%p1 bra RK;
    mul.wide.u32 %rd5, %r4, 512;
    add.u64 %rd6, %rd1, %rd5;
    bra RHAVE;
RK:
    sub.u32 %r6, %r4, %r2;
    mul.wide.u32 %rd5, %r6, 512;
    add.u64 %rd6, %rd2, %rd5;
RHAVE:
    mul.lo.u32 %r7, %r1, 64;
    add.u32 %r7, %r7, %r5;
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f1, [%rd8];
    add.u64 %rd9, %rd4, %rd7;
    ld.global.f32 %f2, [%rd9];

    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.f32 %f3, [%rd8];
    add.u32 %r8, %r5, 64;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd9, %rd6, %rd7;
    ld.global.f32 %f4, [%rd9];
    mul.f32 %f5, %f3, %f1;
    mul.f32 %f6, %f4, %f2;
    sub.f32 %f5, %f5, %f6;
    mul.f32 %f6, %f3, %f2;
    mul.f32 %f7, %f4, %f1;
    add.f32 %f6, %f6, %f7;
    st.global.f32 [%rd8], %f5;
    st.global.f32 [%rd9], %f6;
RDONE:
    ret;
}

// ===========================================================================
// Batched RoPE.  blockIdx.x = token * (QH+KH) + head.
// ===========================================================================
.visible .entry ropeb(
    .param .u64 pQ, .param .u64 pK, .param .u64 pCos,
    .param .u64 pSin, .param .u32 pPos0, .param .u32 pQH,
    .param .u32 pKH, .param .u32 pStride)
{
    .reg .pred %p<4>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u64 %rd3, [pCos];
    ld.param.u64 %rd4, [pSin];
    ld.param.u32 %r1, [pPos0];
    ld.param.u32 %r2, [pQH];
    ld.param.u32 %r3, [pKH];
    ld.param.u32 %r12, [pStride];

    mov.u32 %r4, %ctaid.x;
    add.u32 %r6, %r2, %r3;
    div.u32 %r7, %r4, %r6;
    rem.u32 %r8, %r4, %r6;
    add.u32 %r9, %r1, %r7;
    mul.lo.u32 %r10, %r7, %r12;
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    setp.ge.u32 %p1, %r8, %r2;
    @%p1 bra RBK;
    mul.wide.u32 %rd5, %r8, 512;
    add.u64 %rd6, %rd6, %rd5;
    bra RBHAVE;
RBK:
    sub.u32 %r11, %r8, %r2;
    mul.wide.u32 %rd5, %r11, 512;
    add.u64 %rd6, %rd7, %rd5;
RBHAVE:
    mov.u32 %r5, %tid.x;
    setp.ge.u32 %p1, %r5, 64;
    @%p1 bra RBDONE;
    mul.lo.u32 %r7, %r9, 64;
    add.u32 %r7, %r7, %r5;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd9, %rd3, %rd8;
    ld.global.f32 %f1, [%rd9];
    add.u64 %rd10, %rd4, %rd8;
    ld.global.f32 %f2, [%rd10];

    mul.wide.u32 %rd8, %r5, 4;
    add.u64 %rd9, %rd6, %rd8;
    ld.global.f32 %f3, [%rd9];
    add.u32 %r8, %r5, 64;
    mul.wide.u32 %rd8, %r8, 4;
    add.u64 %rd10, %rd6, %rd8;
    ld.global.f32 %f4, [%rd10];
    mul.f32 %f5, %f3, %f1;
    mul.f32 %f6, %f4, %f2;
    sub.f32 %f5, %f5, %f6;
    mul.f32 %f6, %f3, %f2;
    mul.f32 %f7, %f4, %f1;
    add.f32 %f6, %f6, %f7;
    st.global.f32 [%rd9], %f5;
    st.global.f32 [%rd10], %f6;
RBDONE:
    ret;
}

// ===========================================================================
// Batched KV append.  blockIdx.x = token index, pos = pos0 + token.
// ===========================================================================
.visible .entry copy2b(
    .param .u64 pK, .param .u64 pV, .param .u64 pKC,
    .param .u64 pVC, .param .u32 pPos0, .param .u32 pStride)
{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [pK];
    ld.param.u64 %rd2, [pV];
    ld.param.u64 %rd3, [pKC];
    ld.param.u64 %rd4, [pVC];
    ld.param.u32 %r1, [pPos0];
    ld.param.u32 %r2, [pStride];

    mov.u32 %r3, %ctaid.x;
    add.u32 %r1, %r1, %r3;
    mov.u32 %r4, %tid.x;
    shl.b32 %r5, %r4, 4;
    cvt.u64.u32 %rd5, %r5;
    mul.lo.u32 %r6, %r3, %r2;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd5, %rd5, %rd6;
    mul.wide.u32 %rd6, %r1, 4096;
    cvt.u64.u32 %rd7, %r5;
    add.u64 %rd6, %rd6, %rd7;
    add.u64 %rd8, %rd1, %rd5;
    add.u64 %rd9, %rd3, %rd6;
    ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd8];
    st.global.v4.f32 [%rd9], {%f1,%f2,%f3,%f4};
    add.u64 %rd8, %rd2, %rd5;
    add.u64 %rd10, %rd4, %rd6;
    ld.global.v4.f32 {%f5,%f6,%f7,%f8}, [%rd8];
    st.global.v4.f32 [%rd10], {%f5,%f6,%f7,%f8};
    ret;
}

// ===========================================================================
// Decode attention.  One block of 16 warps; warp h handles Q head h.
// Each lane owns 4 of the 128 head dims.  Two passes (online softmax then
// weighted V sum), all reductions via warp shuffles.
// n = number of cached keys including the current token.
// ===========================================================================
.visible .entry attn(
    .param .u64 pQ, .param .u64 pK, .param .u64 pV, .param .u64 pO,
    .param .u32 pN, .param .u32 pQH, .param .u32 pKVH, .param .f32 pScale)
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<40>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u64 %rd3, [pV];
    ld.param.u64 %rd4, [pO];
    ld.param.u32 %r1, [pN];
    ld.param.u32 %r2, [pQH];
    ld.param.u32 %r3, [pKVH];
    ld.param.f32 %f1, [pScale];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;          // warp = q head
    and.b32 %r6, %r4, 31;         // lane
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra ADONE;
    shr.u32 %r7, %r5, 1;          // kv head (q_per_kv = 2)

    shl.b32 %r8, %r5, 7;
    shl.b32 %r9, %r6, 2;
    add.u32 %r8, %r8, %r9;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.v4.f32 {%f2,%f3,%f4,%f5}, [%rd6];

    mov.f32 %f6, 0fFF7FFFFF;      // m = -max_float
    mov.f32 %f7, 0f00000000;      // sum
    mov.u32 %r10, 0;              // t
AP1:
    setp.ge.u32 %p2, %r10, %r1;
    @%p2 bra AP2;
    mad.lo.u32 %r11, %r10, %r3, %r7;
    shl.b32 %r11, %r11, 7;
    add.u32 %r11, %r11, %r9;
    mul.wide.u32 %rd7, %r11, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.v4.f32 {%f8,%f9,%f10,%f11}, [%rd8];
    mul.f32 %f12, %f2, %f8;
    fma.rn.f32 %f12, %f3, %f9, %f12;
    fma.rn.f32 %f12, %f4, %f10, %f12;
    fma.rn.f32 %f12, %f5, %f11, %f12;
    shfl.sync.bfly.b32 %f13, %f12, 16, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 8, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 4, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 2, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 1, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    mul.f32 %f12, %f12, %f1;      // score

    max.f32 %f14, %f6, %f12;      // m_new
    sub.f32 %f15, %f6, %f14;
    mul.f32 %f15, %f15, 0f3FB8AA3B;
    ex2.approx.f32 %f15, %f15;
    sub.f32 %f16, %f12, %f14;
    mul.f32 %f16, %f16, 0f3FB8AA3B;
    ex2.approx.f32 %f16, %f16;
    fma.rn.f32 %f7, %f7, %f15, %f16;
    mov.f32 %f6, %f14;
    add.u32 %r10, %r10, 1;
    bra AP1;

AP2:
    rcp.approx.f32 %f17, %f7;     // 1/sum
    mov.f32 %f18, 0f00000000;
    mov.f32 %f19, 0f00000000;
    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    mov.u32 %r10, 0;
AP2L:
    setp.ge.u32 %p2, %r10, %r1;
    @%p2 bra AP2D;
    mad.lo.u32 %r11, %r10, %r3, %r7;
    shl.b32 %r11, %r11, 7;
    add.u32 %r11, %r11, %r9;
    mul.wide.u32 %rd7, %r11, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.v4.f32 {%f8,%f9,%f10,%f11}, [%rd8];
    mul.f32 %f12, %f2, %f8;
    fma.rn.f32 %f12, %f3, %f9, %f12;
    fma.rn.f32 %f12, %f4, %f10, %f12;
    fma.rn.f32 %f12, %f5, %f11, %f12;
    shfl.sync.bfly.b32 %f13, %f12, 16, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 8, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 4, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 2, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 1, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    mul.f32 %f12, %f12, %f1;
    sub.f32 %f16, %f12, %f6;
    mul.f32 %f16, %f16, 0f3FB8AA3B;
    ex2.approx.f32 %f16, %f16;
    mul.f32 %f16, %f16, %f17;

    add.u64 %rd9, %rd3, %rd7;
    ld.global.v4.f32 {%f22,%f23,%f24,%f25}, [%rd9];
    fma.rn.f32 %f18, %f16, %f22, %f18;
    fma.rn.f32 %f19, %f16, %f23, %f19;
    fma.rn.f32 %f20, %f16, %f24, %f20;
    fma.rn.f32 %f21, %f16, %f25, %f21;
    add.u32 %r10, %r10, 1;
    bra AP2L;

AP2D:
    add.u64 %rd10, %rd4, %rd5;
    st.global.v4.f32 [%rd10], {%f18,%f19,%f20,%f21};
ADONE:
    ret;
}

// ===========================================================================
// Batched decode attention.  blockIdx.x = token index.
// ===========================================================================
.visible .entry attnb(
    .param .u64 pQ, .param .u64 pK, .param .u64 pV, .param .u64 pO,
    .param .u32 pPos0, .param .u32 pQH, .param .u32 pKVH,
    .param .f32 pScale, .param .u32 pStride)
{
    .reg .pred %p<4>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<40>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u64 %rd3, [pV];
    ld.param.u64 %rd4, [pO];
    ld.param.u32 %r1, [pPos0];
    ld.param.u32 %r2, [pQH];
    ld.param.u32 %r3, [pKVH];
    ld.param.f32 %f1, [pScale];
    ld.param.u32 %r25, [pStride];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra BADONE;
    mov.u32 %r22, %ctaid.x;
    add.u32 %r1, %r1, %r22;
    add.u32 %r1, %r1, 1;
    mul.lo.u32 %r23, %r22, %r25;
    mul.wide.u32 %rd11, %r23, 4;
    mul.lo.u32 %r24, %r22, %r2;
    shl.b32 %r24, %r24, 7;
    mul.wide.u32 %rd12, %r24, 4;
    shr.u32 %r7, %r5, 1;

    shl.b32 %r8, %r5, 7;
    shl.b32 %r9, %r6, 2;
    add.u32 %r8, %r8, %r9;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd6, %rd6, %rd11;
    ld.global.v4.f32 {%f2,%f3,%f4,%f5}, [%rd6];

    mov.f32 %f6, 0fFF7FFFFF;
    mov.f32 %f7, 0f00000000;
    mov.u32 %r10, 0;
BP1:
    setp.ge.u32 %p2, %r10, %r1;
    @%p2 bra BP2;
    mad.lo.u32 %r11, %r10, %r3, %r7;
    shl.b32 %r11, %r11, 7;
    add.u32 %r11, %r11, %r9;
    mul.wide.u32 %rd7, %r11, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.v4.f32 {%f8,%f9,%f10,%f11}, [%rd8];
    mul.f32 %f12, %f2, %f8;
    fma.rn.f32 %f12, %f3, %f9, %f12;
    fma.rn.f32 %f12, %f4, %f10, %f12;
    fma.rn.f32 %f12, %f5, %f11, %f12;
    shfl.sync.bfly.b32 %f13, %f12, 16, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 8, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 4, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 2, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 1, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    mul.f32 %f12, %f12, %f1;

    max.f32 %f14, %f6, %f12;
    sub.f32 %f15, %f6, %f14;
    mul.f32 %f15, %f15, 0f3FB8AA3B;
    ex2.approx.f32 %f15, %f15;
    sub.f32 %f16, %f12, %f14;
    mul.f32 %f16, %f16, 0f3FB8AA3B;
    ex2.approx.f32 %f16, %f16;
    fma.rn.f32 %f7, %f7, %f15, %f16;
    mov.f32 %f6, %f14;
    add.u32 %r10, %r10, 1;
    bra BP1;

BP2:
    rcp.approx.f32 %f17, %f7;
    mov.f32 %f18, 0f00000000;
    mov.f32 %f19, 0f00000000;
    mov.f32 %f20, 0f00000000;
    mov.f32 %f21, 0f00000000;
    mov.u32 %r10, 0;
BP2L:
    setp.ge.u32 %p2, %r10, %r1;
    @%p2 bra BP2D;
    mad.lo.u32 %r11, %r10, %r3, %r7;
    shl.b32 %r11, %r11, 7;
    add.u32 %r11, %r11, %r9;
    mul.wide.u32 %rd7, %r11, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.v4.f32 {%f8,%f9,%f10,%f11}, [%rd8];
    mul.f32 %f12, %f2, %f8;
    fma.rn.f32 %f12, %f3, %f9, %f12;
    fma.rn.f32 %f12, %f4, %f10, %f12;
    fma.rn.f32 %f12, %f5, %f11, %f12;
    shfl.sync.bfly.b32 %f13, %f12, 16, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 8, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 4, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 2, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    shfl.sync.bfly.b32 %f13, %f12, 1, 0x1f, 0xffffffff;
    add.f32 %f12, %f12, %f13;
    mul.f32 %f12, %f12, %f1;
    sub.f32 %f16, %f12, %f6;
    mul.f32 %f16, %f16, 0f3FB8AA3B;
    ex2.approx.f32 %f16, %f16;
    mul.f32 %f16, %f16, %f17;

    add.u64 %rd9, %rd3, %rd7;
    ld.global.v4.f32 {%f22,%f23,%f24,%f25}, [%rd9];
    fma.rn.f32 %f18, %f16, %f22, %f18;
    fma.rn.f32 %f19, %f16, %f23, %f19;
    fma.rn.f32 %f20, %f16, %f24, %f20;
    fma.rn.f32 %f21, %f16, %f25, %f21;
    add.u32 %r10, %r10, 1;
    bra BP2L;

BP2D:
    add.u64 %rd10, %rd4, %rd5;
    add.u64 %rd10, %rd10, %rd12;
    st.global.v4.f32 [%rd10], {%f18,%f19,%f20,%f21};
BADONE:
    ret;
}

// ===========================================================================
// Greedy argmax over logits.  One 1024-thread block; lowest index wins ties.
// ===========================================================================
.visible .entry argmax(
    .param .u64 pX, .param .u64 pOut, .param .u32 pN)
{
    .reg .pred %p<8>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;
    .shared .align 4 .b8 smem[8192];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pOut];
    ld.param.u32 %r1, [pN];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ntid.x;

    mov.f32 %f1, 0fFF800000;
    mov.u32 %r4, 0;
    mov.u32 %r5, %r2;
ALOOP:
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra ADONE1;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    setp.gt.f32 %p2, %f2, %f1;
    @%p2 mov.f32 %f1, %f2;
    @%p2 mov.u32 %r4, %r5;
    add.u32 %r5, %r5, %r3;
    bra ALOOP;
ADONE1:
    mov.u32 %r6, smem;
    shl.b32 %r7, %r2, 2;
    add.u32 %r8, %r6, %r7;
    st.shared.f32 [%r8], %f1;
    add.u32 %r9, %r6, 4096;
    add.u32 %r9, %r9, %r7;
    st.shared.u32 [%r9], %r4;
    bar.sync 0;

    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra ASKIP;
    mov.f32 %f3, 0fFF800000;
    mov.u32 %r10, 0;
    mov.u32 %r11, 0;
ASCAN:
    setp.ge.u32 %p1, %r11, 1024;
    @%p1 bra ASTORE;
    shl.b32 %r12, %r11, 2;
    mov.u32 %r6, smem;
    add.u32 %r13, %r6, %r12;
    ld.shared.f32 %f4, [%r13];
    add.u32 %r13, %r6, 4096;
    add.u32 %r13, %r13, %r12;
    ld.shared.u32 %r14, [%r13];
    setp.gt.f32 %p2, %f4, %f3;
    setp.eq.f32 %p3, %f4, %f3;
    setp.lt.u32 %p4, %r14, %r10;
    and.pred %p5, %p3, %p4;
    or.pred %p6, %p2, %p5;
    @%p6 mov.f32 %f3, %f4;
    @%p6 mov.u32 %r10, %r14;
    add.u32 %r11, %r11, 1;
    bra ASCAN;
ASTORE:
    st.global.u32 [%rd2], %r10;
ASKIP:
    ret;
}

// ===========================================================================
// Batched Q8_0 GEMM, batch = 8 tokens.
//   Y[t,row] = sum_k W[row,k] * scale[row,k/32] * X[t,k]
// One warp per row; weights are loaded once and reused for 8 tokens.
// ===========================================================================
.visible .entry q8gemm8(
    .param .u64 pW, .param .u64 pS, .param .u64 pX, .param .u64 pY,
    .param .u32 pM, .param .u32 pK)
{
    .reg .pred %p<4>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<48>;

    ld.param.u64 %rd1, [pW];
    ld.param.u64 %rd2, [pS];
    ld.param.u64 %rd3, [pX];
    ld.param.u64 %rd4, [pY];
    ld.param.u32 %r1, [pM];
    ld.param.u32 %r2, [pK];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra GGDONE;

    shr.u32 %r8, %r2, 5;
    mul.lo.u32 %r9, %r7, %r2;
    cvt.u64.u32 %rd5, %r9;
    add.u64 %rd6, %rd1, %rd5;
    mul.lo.u32 %r10, %r7, %r8;
    mul.wide.u32 %rd7, %r10, 4;
    add.u64 %rd8, %rd2, %rd7;

    shr.u32 %r11, %r2, 7;
    shl.b32 %r12, %r5, 2;
    shl.b32 %r13, %r2, 2;
    cvt.u64.u32 %rd9, %r13;
    mul.wide.u32 %rd10, %r12, 4;
    add.u64 %rd11, %rd3, %rd10;
    mul.wide.u32 %rd12, %r1, 4;
    mul.wide.u32 %rd13, %r7, 4;
    add.u64 %rd14, %rd4, %rd13;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000;
    mov.u32 %r14, 0;
GGLOOP:
    setp.ge.u32 %p2, %r14, %r11;
    @%p2 bra GGRED;

    shl.b32 %r15, %r14, 7;
    add.u32 %r15, %r15, %r12;
    cvt.u64.u32 %rd15, %r15;
    add.u64 %rd16, %rd6, %rd15;
    ld.global.u32 %r16, [%rd16];

    shr.u32 %r17, %r5, 3;
    mad.lo.u32 %r17, %r14, 4, %r17;
    mul.wide.u32 %rd17, %r17, 4;
    add.u64 %rd18, %rd8, %rd17;
    ld.global.f32 %f9, [%rd18];

    bfe.s32 %r18, %r16, 0, 8;
    bfe.s32 %r19, %r16, 8, 8;
    bfe.s32 %r20, %r16, 16, 8;
    bfe.s32 %r21, %r16, 24, 8;
    cvt.rn.f32.s32 %f10, %r18;
    cvt.rn.f32.s32 %f11, %r19;
    cvt.rn.f32.s32 %f12, %r20;
    cvt.rn.f32.s32 %f13, %r21;

    shl.b32 %r22, %r14, 9;
    cvt.u64.u32 %rd19, %r22;
    add.u64 %rd20, %rd11, %rd19;

    ld.global.v4.f32 {%f14,%f15,%f16,%f17}, [%rd20];
    mul.f32 %f18, %f10, %f14;
    fma.rn.f32 %f18, %f11, %f15, %f18;
    fma.rn.f32 %f18, %f12, %f16, %f18;
    fma.rn.f32 %f18, %f13, %f17, %f18;
    fma.rn.f32 %f1, %f9, %f18, %f1;

    add.u64 %rd20, %rd20, %rd9;
    ld.global.v4.f32 {%f14,%f15,%f16,%f17}, [%rd20];
    mul.f32 %f18, %f10, %f14;
    fma.rn.f32 %f18, %f11, %f15, %f18;
    fma.rn.f32 %f18, %f12, %f16, %f18;
    fma.rn.f32 %f18, %f13, %f17, %f18;
    fma.rn.f32 %f2, %f9, %f18, %f2;

    add.u64 %rd20, %rd20, %rd9;
    ld.global.v4.f32 {%f14,%f15,%f16,%f17}, [%rd20];
    mul.f32 %f18, %f10, %f14;
    fma.rn.f32 %f18, %f11, %f15, %f18;
    fma.rn.f32 %f18, %f12, %f16, %f18;
    fma.rn.f32 %f18, %f13, %f17, %f18;
    fma.rn.f32 %f3, %f9, %f18, %f3;

    add.u64 %rd20, %rd20, %rd9;
    ld.global.v4.f32 {%f14,%f15,%f16,%f17}, [%rd20];
    mul.f32 %f18, %f10, %f14;
    fma.rn.f32 %f18, %f11, %f15, %f18;
    fma.rn.f32 %f18, %f12, %f16, %f18;
    fma.rn.f32 %f18, %f13, %f17, %f18;
    fma.rn.f32 %f4, %f9, %f18, %f4;

    add.u64 %rd20, %rd20, %rd9;
    ld.global.v4.f32 {%f14,%f15,%f16,%f17}, [%rd20];
    mul.f32 %f18, %f10, %f14;
    fma.rn.f32 %f18, %f11, %f15, %f18;
    fma.rn.f32 %f18, %f12, %f16, %f18;
    fma.rn.f32 %f18, %f13, %f17, %f18;
    fma.rn.f32 %f5, %f9, %f18, %f5;

    add.u64 %rd20, %rd20, %rd9;
    ld.global.v4.f32 {%f14,%f15,%f16,%f17}, [%rd20];
    mul.f32 %f18, %f10, %f14;
    fma.rn.f32 %f18, %f11, %f15, %f18;
    fma.rn.f32 %f18, %f12, %f16, %f18;
    fma.rn.f32 %f18, %f13, %f17, %f18;
    fma.rn.f32 %f6, %f9, %f18, %f6;

    add.u64 %rd20, %rd20, %rd9;
    ld.global.v4.f32 {%f14,%f15,%f16,%f17}, [%rd20];
    mul.f32 %f18, %f10, %f14;
    fma.rn.f32 %f18, %f11, %f15, %f18;
    fma.rn.f32 %f18, %f12, %f16, %f18;
    fma.rn.f32 %f18, %f13, %f17, %f18;
    fma.rn.f32 %f7, %f9, %f18, %f7;

    add.u64 %rd20, %rd20, %rd9;
    ld.global.v4.f32 {%f14,%f15,%f16,%f17}, [%rd20];
    mul.f32 %f18, %f10, %f14;
    fma.rn.f32 %f18, %f11, %f15, %f18;
    fma.rn.f32 %f18, %f12, %f16, %f18;
    fma.rn.f32 %f18, %f13, %f17, %f18;
    fma.rn.f32 %f8, %f9, %f18, %f8;

    add.u32 %r14, %r14, 1;
    bra GGLOOP;

GGRED:
    shfl.sync.down.b32 %f20, %f1, 16, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f20;
    shfl.sync.down.b32 %f20, %f1, 8, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f20;
    shfl.sync.down.b32 %f20, %f1, 4, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f20;
    shfl.sync.down.b32 %f20, %f1, 2, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f20;
    shfl.sync.down.b32 %f20, %f1, 1, 0x1f, 0xffffffff;
    add.f32 %f1, %f1, %f20;

    shfl.sync.down.b32 %f20, %f2, 16, 0x1f, 0xffffffff;
    add.f32 %f2, %f2, %f20;
    shfl.sync.down.b32 %f20, %f2, 8, 0x1f, 0xffffffff;
    add.f32 %f2, %f2, %f20;
    shfl.sync.down.b32 %f20, %f2, 4, 0x1f, 0xffffffff;
    add.f32 %f2, %f2, %f20;
    shfl.sync.down.b32 %f20, %f2, 2, 0x1f, 0xffffffff;
    add.f32 %f2, %f2, %f20;
    shfl.sync.down.b32 %f20, %f2, 1, 0x1f, 0xffffffff;
    add.f32 %f2, %f2, %f20;

    shfl.sync.down.b32 %f20, %f3, 16, 0x1f, 0xffffffff;
    add.f32 %f3, %f3, %f20;
    shfl.sync.down.b32 %f20, %f3, 8, 0x1f, 0xffffffff;
    add.f32 %f3, %f3, %f20;
    shfl.sync.down.b32 %f20, %f3, 4, 0x1f, 0xffffffff;
    add.f32 %f3, %f3, %f20;
    shfl.sync.down.b32 %f20, %f3, 2, 0x1f, 0xffffffff;
    add.f32 %f3, %f3, %f20;
    shfl.sync.down.b32 %f20, %f3, 1, 0x1f, 0xffffffff;
    add.f32 %f3, %f3, %f20;

    shfl.sync.down.b32 %f20, %f4, 16, 0x1f, 0xffffffff;
    add.f32 %f4, %f4, %f20;
    shfl.sync.down.b32 %f20, %f4, 8, 0x1f, 0xffffffff;
    add.f32 %f4, %f4, %f20;
    shfl.sync.down.b32 %f20, %f4, 4, 0x1f, 0xffffffff;
    add.f32 %f4, %f4, %f20;
    shfl.sync.down.b32 %f20, %f4, 2, 0x1f, 0xffffffff;
    add.f32 %f4, %f4, %f20;
    shfl.sync.down.b32 %f20, %f4, 1, 0x1f, 0xffffffff;
    add.f32 %f4, %f4, %f20;

    shfl.sync.down.b32 %f20, %f5, 16, 0x1f, 0xffffffff;
    add.f32 %f5, %f5, %f20;
    shfl.sync.down.b32 %f20, %f5, 8, 0x1f, 0xffffffff;
    add.f32 %f5, %f5, %f20;
    shfl.sync.down.b32 %f20, %f5, 4, 0x1f, 0xffffffff;
    add.f32 %f5, %f5, %f20;
    shfl.sync.down.b32 %f20, %f5, 2, 0x1f, 0xffffffff;
    add.f32 %f5, %f5, %f20;
    shfl.sync.down.b32 %f20, %f5, 1, 0x1f, 0xffffffff;
    add.f32 %f5, %f5, %f20;

    shfl.sync.down.b32 %f20, %f6, 16, 0x1f, 0xffffffff;
    add.f32 %f6, %f6, %f20;
    shfl.sync.down.b32 %f20, %f6, 8, 0x1f, 0xffffffff;
    add.f32 %f6, %f6, %f20;
    shfl.sync.down.b32 %f20, %f6, 4, 0x1f, 0xffffffff;
    add.f32 %f6, %f6, %f20;
    shfl.sync.down.b32 %f20, %f6, 2, 0x1f, 0xffffffff;
    add.f32 %f6, %f6, %f20;
    shfl.sync.down.b32 %f20, %f6, 1, 0x1f, 0xffffffff;
    add.f32 %f6, %f6, %f20;

    shfl.sync.down.b32 %f20, %f7, 16, 0x1f, 0xffffffff;
    add.f32 %f7, %f7, %f20;
    shfl.sync.down.b32 %f20, %f7, 8, 0x1f, 0xffffffff;
    add.f32 %f7, %f7, %f20;
    shfl.sync.down.b32 %f20, %f7, 4, 0x1f, 0xffffffff;
    add.f32 %f7, %f7, %f20;
    shfl.sync.down.b32 %f20, %f7, 2, 0x1f, 0xffffffff;
    add.f32 %f7, %f7, %f20;
    shfl.sync.down.b32 %f20, %f7, 1, 0x1f, 0xffffffff;
    add.f32 %f7, %f7, %f20;

    shfl.sync.down.b32 %f20, %f8, 16, 0x1f, 0xffffffff;
    add.f32 %f8, %f8, %f20;
    shfl.sync.down.b32 %f20, %f8, 8, 0x1f, 0xffffffff;
    add.f32 %f8, %f8, %f20;
    shfl.sync.down.b32 %f20, %f8, 4, 0x1f, 0xffffffff;
    add.f32 %f8, %f8, %f20;
    shfl.sync.down.b32 %f20, %f8, 2, 0x1f, 0xffffffff;
    add.f32 %f8, %f8, %f20;
    shfl.sync.down.b32 %f20, %f8, 1, 0x1f, 0xffffffff;
    add.f32 %f8, %f8, %f20;

    setp.ne.u32 %p1, %r5, 0;
    @%p1 bra GGDONE;
    st.global.f32 [%rd14], %f1;
    add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14], %f2;
    add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14], %f3;
    add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14], %f4;
    add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14], %f5;
    add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14], %f6;
    add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14], %f7;
    add.u64 %rd14, %rd14, %rd12;
    st.global.f32 [%rd14], %f8;
GGDONE:
    ret;
}
"""


def _make_gemm_batch(name, T):
    """Generate a T-token Q8_0 GEMM entry from one template."""
    L = []
    a = L.append
    a(f".visible .entry {name}(")
    a("    .param .u64 pW, .param .u64 pS, .param .u64 pX, .param .u64 pY,")
    a("    .param .u32 pM, .param .u32 pK)")
    a("{")
    a("    .reg .pred %p<4>;")
    a("    .reg .b32 %r<40>;")
    a("    .reg .b64 %rd<32>;")
    a("    .reg .f32 %f<40>;")
    a("")
    a("    ld.param.u64 %rd1, [pW];")
    a("    ld.param.u64 %rd2, [pS];")
    a("    ld.param.u64 %rd3, [pX];")
    a("    ld.param.u64 %rd4, [pY];")
    a("    ld.param.u32 %r1, [pM];")
    a("    ld.param.u32 %r2, [pK];")
    a("    mov.u32 %r3, %tid.x;")
    a("    shr.u32 %r4, %r3, 5;")
    a("    and.b32 %r5, %r3, 31;")
    a("    mov.u32 %r6, %ctaid.x;")
    a("    mad.lo.u32 %r7, %r6, 8, %r4;")
    a("    setp.ge.u32 %p1, %r7, %r1;")
    a("    @%p1 bra GGDONE;")
    a("    shr.u32 %r8, %r2, 5;")
    a("    mul.lo.u32 %r9, %r7, %r2;")
    a("    cvt.u64.u32 %rd5, %r9;")
    a("    add.u64 %rd6, %rd1, %rd5;")
    a("    mul.lo.u32 %r10, %r7, %r8;")
    a("    mul.wide.u32 %rd7, %r10, 4;")
    a("    add.u64 %rd8, %rd2, %rd7;")
    a("    shr.u32 %r11, %r2, 7;")
    a("    shl.b32 %r12, %r5, 2;")
    a("    shl.b32 %r13, %r2, 2;")
    a("    cvt.u64.u32 %rd9, %r13;")
    a("    mul.wide.u32 %rd10, %r12, 4;")
    a("    add.u64 %rd11, %rd3, %rd10;")
    a("    mul.wide.u32 %rd12, %r1, 4;")
    a("    mul.wide.u32 %rd13, %r7, 4;")
    a("    add.u64 %rd14, %rd4, %rd13;")
    for i in range(1, T + 1):
        a(f"    mov.f32 %f{i}, 0f00000000;")
    a("    mov.u32 %r14, 0;")
    a("GGLOOP:")
    a("    setp.ge.u32 %p2, %r14, %r11;")
    a("    @%p2 bra GGRED;")
    a("    shl.b32 %r15, %r14, 7;")
    a("    add.u32 %r15, %r15, %r12;")
    a("    cvt.u64.u32 %rd15, %r15;")
    a("    add.u64 %rd16, %rd6, %rd15;")
    a("    ld.global.u32 %r16, [%rd16];")
    a("    shr.u32 %r17, %r5, 3;")
    a("    mad.lo.u32 %r17, %r14, 4, %r17;")
    a("    mul.wide.u32 %rd17, %r17, 4;")
    a("    add.u64 %rd18, %rd8, %rd17;")
    a("    ld.global.f32 %f17, [%rd18];")
    a("    bfe.s32 %r18, %r16, 0, 8;")
    a("    bfe.s32 %r19, %r16, 8, 8;")
    a("    bfe.s32 %r20, %r16, 16, 8;")
    a("    bfe.s32 %r21, %r16, 24, 8;")
    a("    cvt.rn.f32.s32 %f18, %r18;")
    a("    cvt.rn.f32.s32 %f19, %r19;")
    a("    cvt.rn.f32.s32 %f20, %r20;")
    a("    cvt.rn.f32.s32 %f21, %r21;")
    a("    shl.b32 %r22, %r14, 9;")
    a("    cvt.u64.u32 %rd19, %r22;")
    a("    add.u64 %rd20, %rd11, %rd19;")
    for t in range(T):
        if t:
            a("    add.u64 %rd20, %rd20, %rd9;")
        a("    ld.global.v4.f32 {%f22,%f23,%f24,%f25}, [%rd20];")
        a("    mul.f32 %f26, %f18, %f22;")
        a("    fma.rn.f32 %f26, %f19, %f23, %f26;")
        a("    fma.rn.f32 %f26, %f20, %f24, %f26;")
        a("    fma.rn.f32 %f26, %f21, %f25, %f26;")
        a(f"    fma.rn.f32 %f{t+1}, %f17, %f26, %f{t+1};")
    a("    add.u32 %r14, %r14, 1;")
    a("    bra GGLOOP;")
    a("GGRED:")
    for t in range(1, T + 1):
        for off in (16, 8, 4, 2, 1):
            a(f"    shfl.sync.down.b32 %f27, %f{t}, {off}, 0x1f, 0xffffffff;")
            a(f"    add.f32 %f{t}, %f{t}, %f27;")
    a("    setp.ne.u32 %p1, %r5, 0;")
    a("    @%p1 bra GGDONE;")
    for t in range(1, T + 1):
        a(f"    st.global.f32 [%rd14], %f{t};")
        if t < T:
            a("    add.u64 %rd14, %rd14, %rd12;")
    a("GGDONE:")
    a("    ret;")
    a("}")
    return "\n".join(L) + "\n"


PTX_SRC += _make_gemm_batch("q8gemm16", 16)

# ---------------------------------------------------------------------------
# ctypes CUDA driver wrapper
# ---------------------------------------------------------------------------

_libcu = None


def _init_libcu():
    global _libcu
    if _libcu is not None:
        return _libcu
    lib = ctypes.CDLL("libcuda.so.1")
    for _name, _args, _res in [
        ("cuInit", [ctypes.c_uint], ctypes.c_int),
        ("cuDeviceGet", [ctypes.POINTER(ctypes.c_int), ctypes.c_int], ctypes.c_int),
        ("cuDevicePrimaryCtxRetain", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int], ctypes.c_int),
        ("cuCtxSetCurrent", [ctypes.c_void_p], ctypes.c_int),
        ("cuMemAlloc_v2", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t], ctypes.c_int),
        ("cuMemFree_v2", [ctypes.c_void_p], ctypes.c_int),
        ("cuMemcpyHtoD_v2", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int),
        ("cuMemcpyDtoH_v2", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int),
        ("cuMemcpyDtoD_v2", [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int),
        ("cuModuleLoadData", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p], ctypes.c_int),
        ("cuModuleGetFunction", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p], ctypes.c_int),
        ("cuCtxSynchronize", [], ctypes.c_int),
        ("cuDeviceGetName", [ctypes.c_char_p, ctypes.c_int, ctypes.c_int], ctypes.c_int),
    ]:
        f = getattr(lib, _name)
        f.argtypes = _args
        f.restype = _res
    lib.cuLaunchKernel.argtypes = [
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.cuLaunchKernel.restype = ctypes.c_int
    _libcu = lib
    return lib


def _check(err):
    if err:
        raise RuntimeError(f"CUDA driver error {err}")


class GPU:
    def __init__(self, device=0, ptx=PTX_SRC):
        _init_libcu()
        _check(_libcu.cuInit(0))
        d = ctypes.c_int()
        _check(_libcu.cuDeviceGet(ctypes.byref(d), device))
        self.device = d
        ctx = ctypes.c_void_p()
        _check(_libcu.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), d))
        _check(_libcu.cuCtxSetCurrent(ctx))
        self.ctx = ctx
        name = ctypes.create_string_buffer(128)
        _check(_libcu.cuDeviceGetName(name, 128, d))
        self.name = name.value.decode()
        self.module = ctypes.c_void_p()
        cubin = os.environ.get("T4PTX_CUBIN")
        image = open(cubin, "rb").read() if cubin else ptx.encode()
        _check(_libcu.cuModuleLoadData(ctypes.byref(self.module), image))
        self._funcs = {}
        self._keep = []

    def func(self, name):
        if name not in self._funcs:
            fn = ctypes.c_void_p()
            _check(_libcu.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode()))
            self._funcs[name] = fn
        return self._funcs[name]

    def alloc(self, nbytes):
        p = ctypes.c_void_p()
        _check(_libcu.cuMemAlloc_v2(ctypes.byref(p), nbytes))
        self._keep.append(p)
        return p

    def free(self, p):
        _check(_libcu.cuMemFree_v2(p))

    def h2d(self, dst, arr):
        arr = np.ascontiguousarray(arr)
        _check(_libcu.cuMemcpyHtoD_v2(dst, arr.ctypes.data_as(ctypes.c_void_p), arr.nbytes))

    def d2h(self, src, arr):
        _check(_libcu.cuMemcpyDtoH_v2(arr.ctypes.data_as(ctypes.c_void_p), src, arr.nbytes))

    def d2d(self, dst, src, nbytes):
        _check(_libcu.cuMemcpyDtoD_v2(dst, src, nbytes))

    def sync(self):
        _check(_libcu.cuCtxSynchronize())

    def launch(self, name, args, grid, block, shared=0):
        fn = self.func(name)
        holders = []
        ptrs = (ctypes.c_void_p * len(args))()
        for i, a in enumerate(args):
            holders.append(a)
            ptrs[i] = ctypes.cast(ctypes.byref(a), ctypes.c_void_p)
        _check(_libcu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, shared, None, ptrs, None))
        # holders stay alive until the call returns; the driver copies params now.
        del holders

    # ---- kernel helpers -------------------------------------------------
    def gemv(self, W, S, X, Y, M, K):
        self.launch("q8gemv", [W, S, X, Y, ctypes.c_uint32(M), ctypes.c_uint32(K)],
                    (M + 7) // 8, 256)

    def gemm8(self, W, S, X, Y, M, K):
        self.launch("q8gemm8", [W, S, X, Y, ctypes.c_uint32(M), ctypes.c_uint32(K)],
                    (M + 7) // 8, 256)

    def gemm16(self, W, S, X, Y, M, K):
        self.launch("q8gemm16", [W, S, X, Y, ctypes.c_uint32(M), ctypes.c_uint32(K)],
                    (M + 7) // 8, 256)

    def argmax(self, X, Out, N):
        self.launch("argmax", [X, Out, ctypes.c_uint32(N)], 1, 1024)

    def rmsnorm(self, X, W, Y, N, eps=1e-6, vectors=1):
        self.launch("rmsnorm", [X, W, Y, ctypes.c_uint32(N), ctypes.c_float(eps)],
                    vectors, 256)

    def rmsnorm_heads(self, X, W, Y, N, stride, heads, eps=1e-6, vectors=1):
        self.launch("rmsnorm_heads",
                    [X, W, Y, ctypes.c_uint32(N), ctypes.c_uint32(stride),
                     ctypes.c_uint32(heads), ctypes.c_float(eps)],
                    vectors * heads, 256)

    def embed(self, Q, S, token, Y, K):
        self.launch("embed_q8", [Q, S, ctypes.c_uint32(token), Y, ctypes.c_uint32(K)],
                    1, 256)

    def add(self, X, Y, N, vectors=1):
        self.launch("addf", [X, Y, ctypes.c_uint32(N)], vectors, 256)

    def silu_mul(self, GU, O, half, vectors=1):
        self.launch("silu_mul", [GU, O, ctypes.c_uint32(half)], vectors, 256)

    def copy2(self, K, V, KC, VC, pos):
        self.launch("copy2", [K, V, KC, VC, ctypes.c_uint32(pos)], 1, 256)

    def rope(self, Q, K, cos, sin, pos, qh, kh):
        self.launch("rope", [Q, K, cos, sin, ctypes.c_uint32(pos),
                             ctypes.c_uint32(qh), ctypes.c_uint32(kh)], qh + kh, 64)

    def ropeb(self, Q, K, cos, sin, pos0, qh, kh, stride, vectors):
        self.launch("ropeb", [Q, K, cos, sin, ctypes.c_uint32(pos0),
                              ctypes.c_uint32(qh), ctypes.c_uint32(kh),
                              ctypes.c_uint32(stride)],
                    vectors * (qh + kh), 64)

    def copy2b(self, K, V, KC, VC, pos0, stride, vectors):
        self.launch("copy2b", [K, V, KC, VC, ctypes.c_uint32(pos0),
                               ctypes.c_uint32(stride)], vectors, 256)

    def attn(self, Q, K, V, O, n, qh, kvh, scale):
        self.launch("attn", [Q, K, V, O, ctypes.c_uint32(n), ctypes.c_uint32(qh),
                             ctypes.c_uint32(kvh), ctypes.c_float(scale)], 1, 512)

    def attnb(self, Q, K, V, O, pos0, qh, kvh, scale, stride, vectors):
        self.launch("attnb", [Q, K, V, O, ctypes.c_uint32(pos0),
                              ctypes.c_uint32(qh), ctypes.c_uint32(kvh),
                              ctypes.c_float(scale), ctypes.c_uint32(stride)],
                    vectors, 512)


def q8_quantize(W):
    """W: float32 numpy [M,K] -> int8 [M,K], float32 scales [M,K/32]."""
    W = np.asarray(W, dtype=np.float32)
    M, K = W.shape
    assert K % 32 == 0
    blocks = W.reshape(M, K // 32, 32)
    scale = np.max(np.abs(blocks), axis=2) / 127.0
    scale[scale == 0] = 1.0
    q = np.clip(np.rint(blocks / scale[:, :, None]), -127, 127).astype(np.int8)
    return q.reshape(M, K), scale.astype(np.float32)
