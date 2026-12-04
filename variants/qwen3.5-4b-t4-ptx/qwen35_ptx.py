#!/usr/bin/env python3
"""Qwen3.5-4B-specific PTX kernels, extending the Qwen3-0.6B T4 kernel module."""
import ctypes
import numpy as np
import t4ptx

EXTRA = r"""
// ===========================================================================
// Zero-centered RMSNorm: y = x * rsqrt(mean(x^2)+eps) * (1 + w)
// grid.x = number of vectors, blockDim.x = 256.
// ===========================================================================
.visible .entry rmsnorm_zc(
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
ZSUMLOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra ZSUMDONE;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f3, [%rd8];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r6, %r6, %r3;
    bra ZSUMLOOP;
ZSUMDONE:
    mov.u32 %r7, smem;
    shl.b32 %r8, %r2, 2;
    add.u32 %r8, %r7, %r8;
    st.shared.f32 [%r8], %f2;
    bar.sync 0;

    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra ZREDSKIP;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r9, 0;
ZREDLOOP:
    setp.ge.u32 %p1, %r9, 256;
    @%p1 bra ZREDDONE;
    shl.b32 %r10, %r9, 2;
    add.u32 %r10, %r7, %r10;
    ld.shared.f32 %f5, [%r10];
    add.f32 %f4, %f4, %f5;
    add.u32 %r9, %r9, 1;
    bra ZREDLOOP;
ZREDDONE:
    st.shared.f32 [%r7], %f4;
ZREDSKIP:
    bar.sync 0;
    ld.shared.f32 %f6, [%r7];

    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f7, %f6, %f7;
    add.f32 %f7, %f7, %f1;
    rsqrt.approx.f32 %f8, %f7;

    mov.u32 %r6, %r2;
ZOUTLOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra ZOUTDONE;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.global.f32 %f3, [%rd8];
    add.u64 %rd9, %rd2, %rd7;
    ld.global.f32 %f5, [%rd9];
    add.f32 %f5, %f5, 0f3F800000;
    mul.f32 %f3, %f3, %f8;
    mul.f32 %f3, %f3, %f5;
    add.u64 %rd10, %rd6, %rd7;
    st.global.f32 [%rd10], %f3;
    add.u32 %r6, %r6, %r3;
    bra ZOUTLOOP;
ZOUTDONE:
    ret;
}

// ===========================================================================
// L2 norm over vectors (Qwen3.5 DeltaNet q/k): y = x * scale / sqrt(sum(x^2)+eps)
// ===========================================================================
.visible .entry l2norm_heads(
    .param .u64 pX, .param .u64 pY,
    .param .u32 pN, .param .f32 pScale, .param .f32 pEps)
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<10>;
    .shared .align 4 .b8 smem[1024];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pY];
    ld.param.u32 %r1, [pN];
    ld.param.f32 %f1, [pScale];
    ld.param.f32 %f2, [pEps];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %ctaid.x;
    mul.lo.u32 %r5, %r4, %r1;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;

    mov.f32 %f3, 0f00000000;
    mov.u32 %r6, %r2;
L2SUMLOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L2SUMDONE;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f4, [%rd7];
    fma.rn.f32 %f3, %f4, %f4, %f3;
    add.u32 %r6, %r6, %r3;
    bra L2SUMLOOP;
L2SUMDONE:
    mov.u32 %r7, smem;
    shl.b32 %r8, %r2, 2;
    add.u32 %r8, %r7, %r8;
    st.shared.f32 [%r8], %f3;
    bar.sync 0;

    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra L2REDSKIP;
    mov.f32 %f5, 0f00000000;
    mov.u32 %r9, 0;
L2REDLOOP:
    setp.ge.u32 %p1, %r9, 256;
    @%p1 bra L2REDDONE;
    shl.b32 %r10, %r9, 2;
    add.u32 %r10, %r7, %r10;
    ld.shared.f32 %f6, [%r10];
    add.f32 %f5, %f5, %f6;
    add.u32 %r9, %r9, 1;
    bra L2REDLOOP;
L2REDDONE:
    st.shared.f32 [%r7], %f5;
L2REDSKIP:
    bar.sync 0;
    ld.shared.f32 %f7, [%r7];

    add.f32 %f7, %f7, %f2;
    rsqrt.approx.f32 %f7, %f7;
    mul.f32 %f7, %f7, %f1;

    mov.u32 %r6, %r2;
L2OUTLOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra L2OUTDONE;
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd7, %rd4, %rd6;
    ld.global.f32 %f4, [%rd7];
    mul.f32 %f4, %f4, %f7;
    add.u64 %rd8, %rd5, %rd6;
    st.global.f32 [%rd8], %f4;
    add.u32 %r6, %r6, %r3;
    bra L2OUTLOOP;
L2OUTDONE:
    ret;
}

// ===========================================================================
// Causal depthwise conv1d, kernel 4, + SiLU.
// One thread per channel.  hist holds [x(t-3), x(t-2), x(t-1)].
// ===========================================================================
.visible .entry conv1d_silu(
    .param .u64 pX, .param .u64 pHist, .param .u64 pW,
    .param .u64 pY, .param .u32 pChannels)
{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pHist];
    ld.param.u64 %rd3, [pW];
    ld.param.u64 %rd4, [pY];
    ld.param.u32 %r1, [pChannels];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra CVDONE;

    mul.wide.u32 %rd5, %r4, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];

    mul.lo.u32 %r5, %r4, 12;
    cvt.u64.u32 %rd7, %r5;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f2, [%rd8];
    ld.global.f32 %f3, [%rd8+4];
    ld.global.f32 %f4, [%rd8+8];

    mul.lo.u32 %r6, %r4, 16;
    cvt.u64.u32 %rd9, %r6;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f5, [%rd10];
    ld.global.f32 %f6, [%rd10+4];
    ld.global.f32 %f7, [%rd10+8];
    ld.global.f32 %f8, [%rd10+12];

    mul.f32 %f9, %f2, %f5;
    fma.rn.f32 %f9, %f3, %f6, %f9;
    fma.rn.f32 %f9, %f4, %f7, %f9;
    fma.rn.f32 %f9, %f1, %f8, %f9;

    mul.f32 %f10, %f9, 0fBFB8AA3B;
    ex2.approx.f32 %f10, %f10;
    add.f32 %f10, %f10, 0f3F800000;
    rcp.approx.f32 %f10, %f10;
    mul.f32 %f11, %f9, %f10;

    add.u64 %rd11, %rd4, %rd5;
    st.global.f32 [%rd11], %f11;

    st.global.f32 [%rd8], %f3;
    st.global.f32 [%rd8+4], %f4;
    st.global.f32 [%rd8+8], %f1;
CVDONE:
    ret;
}

// ===========================================================================
// DeltaNet per-token gates:
//   g    = -exp(A_log) * softplus(a + dt_bias)
//   beta = sigmoid(b)
// ===========================================================================
.visible .entry gate_linear(
    .param .u64 pA, .param .u64 pB, .param .u64 pAlog,
    .param .u64 pDt, .param .u64 pG, .param .u64 pBeta,
    .param .u32 pN)
{
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd1, [pA];
    ld.param.u64 %rd2, [pB];
    ld.param.u64 %rd3, [pAlog];
    ld.param.u64 %rd4, [pDt];
    ld.param.u64 %rd5, [pG];
    ld.param.u64 %rd6, [pBeta];
    ld.param.u32 %r1, [pN];
    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra GLDONE;

    mul.wide.u32 %rd7, %r2, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f1, [%rd8];
    add.u64 %rd9, %rd4, %rd7;
    ld.global.f32 %f2, [%rd9];
    add.f32 %f1, %f1, %f2;

    mov.f32 %f3, %f1;
    setp.gt.f32 %p2, %f1, 0f41A00000;
    @%p2 bra GSPDONE;
    mul.f32 %f3, %f1, 0f3FB8AA3B;
    ex2.approx.f32 %f3, %f3;
    add.f32 %f3, %f3, 0f3F800000;
    lg2.approx.f32 %f3, %f3;
    mul.f32 %f3, %f3, 0f3F317218;
GSPDONE:
    add.u64 %rd9, %rd3, %rd7;
    ld.global.f32 %f4, [%rd9];
    mul.f32 %f4, %f4, 0f3FB8AA3B;
    ex2.approx.f32 %f4, %f4;
    mul.f32 %f4, %f4, %f3;
    neg.f32 %f4, %f4;
    add.u64 %rd10, %rd5, %rd7;
    st.global.f32 [%rd10], %f4;

    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f5, [%rd8];
    mul.f32 %f5, %f5, 0fBFB8AA3B;
    ex2.approx.f32 %f5, %f5;
    add.f32 %f5, %f5, 0f3F800000;
    rcp.approx.f32 %f5, %f5;
    add.u64 %rd10, %rd6, %rd7;
    st.global.f32 [%rd10], %f5;
GLDONE:
    ret;
}

// ===========================================================================
// Gated DeltaNet recurrent update for one token, one CTA per value head.
// State layout: [v_head][k_dim][v_dim], float32.
// q/k are L2-normalized (q already scaled by 1/sqrt(128)).
// ===========================================================================
.visible .entry delta_rule(
    .param .u64 pQ, .param .u64 pK, .param .u64 pV,
    .param .u64 pState, .param .u64 pG, .param .u64 pBeta,
    .param .u64 pOut, .param .u32 pVH, .param .u32 pKH, .param .u32 pD)
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u64 %rd3, [pV];
    ld.param.u64 %rd4, [pState];
    ld.param.u64 %rd5, [pG];
    ld.param.u64 %rd6, [pBeta];
    ld.param.u64 %rd7, [pOut];
    ld.param.u32 %r1, [pVH];
    ld.param.u32 %r2, [pKH];
    ld.param.u32 %r3, [pD];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    shr.u32 %r6, %r4, 1;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra DRDONE;

    mul.wide.u32 %rd8, %r4, 4;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.f32 %f1, [%rd9];
    mul.f32 %f1, %f1, 0f3FB8AA3B;
    ex2.approx.f32 %f1, %f1;
    add.u64 %rd9, %rd6, %rd8;
    ld.global.f32 %f2, [%rd9];

    mul.wide.u32 %rd10, %r6, 512;
    add.u64 %rd13, %rd1, %rd10;
    add.u64 %rd14, %rd2, %rd10;
    mul.wide.u32 %rd10, %r4, 512;
    add.u64 %rd15, %rd3, %rd10;
    add.u64 %rd16, %rd7, %rd10;

    mul.lo.u32 %r9, %r4, %r3;
    mul.lo.u32 %r9, %r9, %r3;
    mul.wide.u32 %rd10, %r9, 4;
    add.u64 %rd17, %rd4, %rd10;
    mul.lo.u32 %r10, %r5, 4;
    cvt.u64.u32 %rd12, %r10;
    add.u64 %rd17, %rd17, %rd12;

    mov.f32 %f3, 0f00000000;
    mov.u32 %r11, 0;
DLOOP1:
    setp.ge.u32 %p1, %r11, %r3;
    @%p1 bra DDONE1;
    mul.lo.u32 %r12, %r11, %r3;
    mul.lo.u32 %r12, %r12, 4;
    cvt.u64.u32 %rd18, %r12;
    add.u64 %rd18, %rd17, %rd18;
    ld.global.f32 %f4, [%rd18];
    mul.f32 %f4, %f4, %f1;
    st.global.f32 [%rd18], %f4;
    mul.wide.u32 %rd19, %r11, 4;
    add.u64 %rd19, %rd14, %rd19;
    ld.global.f32 %f5, [%rd19];
    fma.rn.f32 %f3, %f4, %f5, %f3;
    add.u32 %r11, %r11, 1;
    bra DLOOP1;
DDONE1:
    add.u64 %rd18, %rd15, %rd12;
    ld.global.f32 %f6, [%rd18];
    sub.f32 %f6, %f6, %f3;
    mul.f32 %f6, %f6, %f2;

    mov.f32 %f7, 0f00000000;
    mov.u32 %r11, 0;
DLOOP2:
    setp.ge.u32 %p1, %r11, %r3;
    @%p1 bra DDONE2;
    mul.lo.u32 %r12, %r11, %r3;
    mul.lo.u32 %r12, %r12, 4;
    cvt.u64.u32 %rd18, %r12;
    add.u64 %rd18, %rd17, %rd18;
    ld.global.f32 %f4, [%rd18];
    mul.wide.u32 %rd19, %r11, 4;
    add.u64 %rd19, %rd14, %rd19;
    ld.global.f32 %f5, [%rd19];
    fma.rn.f32 %f4, %f5, %f6, %f4;
    st.global.f32 [%rd18], %f4;
    mul.wide.u32 %rd20, %r11, 4;
    add.u64 %rd20, %rd13, %rd20;
    ld.global.f32 %f8, [%rd20];
    fma.rn.f32 %f7, %f4, %f8, %f7;
    add.u32 %r11, %r11, 1;
    bra DLOOP2;
DDONE2:
    add.u64 %rd18, %rd16, %rd12;
    st.global.f32 [%rd18], %f7;
DRDONE:
    ret;
}

// ===========================================================================
// Gated RMSNorm over value heads: y = rmsnorm(x) * w * silu(z)
// grid.x = value heads, blockDim.x = 128.
// ===========================================================================
.visible .entry rmsnorm_gated(
    .param .u64 pX, .param .u64 pZ, .param .u64 pW, .param .u64 pY,
    .param .u32 pN, .param .f32 pEps)
{
    .reg .pred %p<4>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<14>;
    .shared .align 4 .b8 smem[1024];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pZ];
    ld.param.u64 %rd3, [pW];
    ld.param.u64 %rd4, [pY];
    ld.param.u32 %r1, [pN];
    ld.param.f32 %f1, [pEps];

    mov.u32 %r2, %tid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %ctaid.x;
    mul.lo.u32 %r5, %r4, %r1;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd4, %rd5;

    mov.f32 %f2, 0f00000000;
    mov.u32 %r6, %r2;
GSUMLOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra GSUMDONE;
    mul.wide.u32 %rd9, %r6, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r6, %r6, %r3;
    bra GSUMLOOP;
GSUMDONE:
    mov.u32 %r7, smem;
    shl.b32 %r8, %r2, 2;
    add.u32 %r8, %r7, %r8;
    st.shared.f32 [%r8], %f2;
    bar.sync 0;
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra GREDSKIP;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r9, 0;
GREDLOOP:
    setp.ge.u32 %p1, %r9, 256;
    @%p1 bra GREDDONE;
    shl.b32 %r10, %r9, 2;
    add.u32 %r10, %r7, %r10;
    ld.shared.f32 %f5, [%r10];
    add.f32 %f4, %f4, %f5;
    add.u32 %r9, %r9, 1;
    bra GREDLOOP;
GREDDONE:
    st.shared.f32 [%r7], %f4;
GREDSKIP:
    bar.sync 0;
    ld.shared.f32 %f6, [%r7];

    cvt.rn.f32.u32 %f7, %r1;
    div.rn.f32 %f7, %f6, %f7;
    add.f32 %f7, %f7, %f1;
    rsqrt.approx.f32 %f7, %f7;

    mov.u32 %r6, %r2;
GOUTLOOP:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra GOUTDONE;
    mul.wide.u32 %rd9, %r6, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.global.f32 %f3, [%rd10];
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f5, [%rd10];
    add.u64 %rd10, %rd7, %rd9;
    ld.global.f32 %f9, [%rd10];
    mul.f32 %f8, %f9, 0fBFB8AA3B;
    ex2.approx.f32 %f8, %f8;
    add.f32 %f8, %f8, 0f3F800000;
    rcp.approx.f32 %f8, %f8;
    mul.f32 %f8, %f8, %f9;
    mul.f32 %f8, %f8, %f5;
    mul.f32 %f3, %f3, %f7;
    mul.f32 %f3, %f3, %f8;
    add.u64 %rd10, %rd8, %rd9;
    st.global.f32 [%rd10], %f3;
    add.u32 %r6, %r6, %r3;
    bra GOUTLOOP;
GOUTDONE:
    ret;
}

// ===========================================================================
// Partial NeoX RoPE for Qwen3.5: first 64 of 256 head dims, pairs i/i+32.
// grid.x = q_heads + k_heads, blockDim.x = 32.
// ===========================================================================
.visible .entry rope_partial(
    .param .u64 pQ, .param .u64 pK, .param .u64 pCos,
    .param .u64 pSin, .param .u32 pPos, .param .u32 pQH,
    .param .u32 pKH, .param .u32 pHead)
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u64 %rd3, [pCos];
    ld.param.u64 %rd4, [pSin];
    ld.param.u32 %r1, [pPos];
    ld.param.u32 %r2, [pQH];
    ld.param.u32 %r3, [pKH];
    ld.param.u32 %r4, [pHead];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    setp.ge.u32 %p1, %r6, 32;
    @%p1 bra RPDONE;
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra RPK;
    mul.lo.u32 %r10, %r5, %r4;
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd1, %rd5;
    bra RPHAVE;
RPK:
    sub.u32 %r7, %r5, %r2;
    mul.lo.u32 %r10, %r7, %r4;
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd2, %rd5;
RPHAVE:
    mul.lo.u32 %r8, %r1, 32;
    add.u32 %r8, %r8, %r6;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f1, [%rd8];
    add.u64 %rd9, %rd4, %rd7;
    ld.global.f32 %f2, [%rd9];

    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.f32 %f3, [%rd8];
    add.u32 %r9, %r6, 32;
    mul.wide.u32 %rd7, %r9, 4;
    add.u64 %rd10, %rd6, %rd7;
    ld.global.f32 %f4, [%rd10];
    mul.f32 %f5, %f3, %f1;
    mul.f32 %f6, %f4, %f2;
    sub.f32 %f5, %f5, %f6;
    mul.f32 %f6, %f3, %f2;
    mul.f32 %f7, %f4, %f1;
    add.f32 %f6, %f6, %f7;
    st.global.f32 [%rd8], %f5;
    st.global.f32 [%rd10], %f6;
RPDONE:
    ret;
}

// ===========================================================================
// Qwen3.5 full attention: 16 Q heads, 4 KV heads, head_dim 256.
// One block of 16 warps; warp = Q head; lane owns 8 of 256 dims.
// ===========================================================================
.visible .entry attn256(
    .param .u64 pQ, .param .u64 pK, .param .u64 pV, .param .u64 pO,
    .param .u32 pN, .param .u32 pQH, .param .u32 pKVH, .param .f32 pScale)
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<48>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u64 %rd3, [pV];
    ld.param.u64 %rd4, [pO];
    ld.param.u32 %r1, [pN];
    ld.param.u32 %r2, [pQH];
    ld.param.u32 %r3, [pKVH];
    ld.param.f32 %f1, [pScale];

    mov.u32 %r4, %tid.x;
    shr.u32 %r5, %r4, 5;
    and.b32 %r6, %r4, 31;
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra A6DONE;
    shr.u32 %r7, %r5, 2;
    shl.b32 %r8, %r5, 8;
    shl.b32 %r9, %r6, 3;
    add.u32 %r8, %r8, %r9;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.v4.f32 {%f2,%f3,%f4,%f5}, [%rd6];
    add.u64 %rd7, %rd6, 16;
    ld.global.v4.f32 {%f6,%f7,%f8,%f9}, [%rd7];

    mov.f32 %f10, 0fFF7FFFFF;
    mov.f32 %f11, 0f00000000;
    mov.u32 %r10, 0;
A6P1:
    setp.ge.u32 %p2, %r10, %r1;
    @%p2 bra A6P2;
    mad.lo.u32 %r11, %r10, %r3, %r7;
    shl.b32 %r11, %r11, 8;
    add.u32 %r11, %r11, %r9;
    mul.wide.u32 %rd8, %r11, 4;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.v4.f32 {%f12,%f13,%f14,%f15}, [%rd9];
    add.u64 %rd10, %rd9, 16;
    ld.global.v4.f32 {%f16,%f17,%f18,%f19}, [%rd10];
    mul.f32 %f20, %f2, %f12;
    fma.rn.f32 %f20, %f3, %f13, %f20;
    fma.rn.f32 %f20, %f4, %f14, %f20;
    fma.rn.f32 %f20, %f5, %f15, %f20;
    fma.rn.f32 %f20, %f6, %f16, %f20;
    fma.rn.f32 %f20, %f7, %f17, %f20;
    fma.rn.f32 %f20, %f8, %f18, %f20;
    fma.rn.f32 %f20, %f9, %f19, %f20;
    shfl.sync.bfly.b32 %f21, %f20, 16, 0x1f, 0xffffffff;
    add.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20, 8, 0x1f, 0xffffffff;
    add.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20, 4, 0x1f, 0xffffffff;
    add.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20, 2, 0x1f, 0xffffffff;
    add.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20, 1, 0x1f, 0xffffffff;
    add.f32 %f20, %f20, %f21;
    mul.f32 %f20, %f20, %f1;

    max.f32 %f22, %f10, %f20;
    sub.f32 %f23, %f10, %f22;
    mul.f32 %f23, %f23, 0f3FB8AA3B;
    ex2.approx.f32 %f23, %f23;
    sub.f32 %f24, %f20, %f22;
    mul.f32 %f24, %f24, 0f3FB8AA3B;
    ex2.approx.f32 %f24, %f24;
    fma.rn.f32 %f11, %f11, %f23, %f24;
    mov.f32 %f10, %f22;
    add.u32 %r10, %r10, 1;
    bra A6P1;

A6P2:
    rcp.approx.f32 %f25, %f11;
    mov.f32 %f26, 0f00000000;
    mov.f32 %f27, 0f00000000;
    mov.f32 %f28, 0f00000000;
    mov.f32 %f29, 0f00000000;
    mov.f32 %f30, 0f00000000;
    mov.f32 %f31, 0f00000000;
    mov.f32 %f32, 0f00000000;
    mov.f32 %f33, 0f00000000;
    mov.u32 %r10, 0;
A6P2L:
    setp.ge.u32 %p2, %r10, %r1;
    @%p2 bra A6P2D;
    mad.lo.u32 %r11, %r10, %r3, %r7;
    shl.b32 %r11, %r11, 8;
    add.u32 %r11, %r11, %r9;
    mul.wide.u32 %rd8, %r11, 4;
    add.u64 %rd9, %rd2, %rd8;
    ld.global.v4.f32 {%f12,%f13,%f14,%f15}, [%rd9];
    add.u64 %rd10, %rd9, 16;
    ld.global.v4.f32 {%f16,%f17,%f18,%f19}, [%rd10];
    mul.f32 %f20, %f2, %f12;
    fma.rn.f32 %f20, %f3, %f13, %f20;
    fma.rn.f32 %f20, %f4, %f14, %f20;
    fma.rn.f32 %f20, %f5, %f15, %f20;
    fma.rn.f32 %f20, %f6, %f16, %f20;
    fma.rn.f32 %f20, %f7, %f17, %f20;
    fma.rn.f32 %f20, %f8, %f18, %f20;
    fma.rn.f32 %f20, %f9, %f19, %f20;
    shfl.sync.bfly.b32 %f21, %f20, 16, 0x1f, 0xffffffff;
    add.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20, 8, 0x1f, 0xffffffff;
    add.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20, 4, 0x1f, 0xffffffff;
    add.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20, 2, 0x1f, 0xffffffff;
    add.f32 %f20, %f20, %f21;
    shfl.sync.bfly.b32 %f21, %f20, 1, 0x1f, 0xffffffff;
    add.f32 %f20, %f20, %f21;
    mul.f32 %f20, %f20, %f1;
    sub.f32 %f24, %f20, %f10;
    mul.f32 %f24, %f24, 0f3FB8AA3B;
    ex2.approx.f32 %f24, %f24;
    mul.f32 %f24, %f24, %f25;

    add.u64 %rd11, %rd3, %rd8;
    ld.global.v4.f32 {%f34,%f35,%f36,%f37}, [%rd11];
    add.u64 %rd12, %rd11, 16;
    ld.global.v4.f32 {%f38,%f39,%f40,%f41}, [%rd12];
    fma.rn.f32 %f26, %f24, %f34, %f26;
    fma.rn.f32 %f27, %f24, %f35, %f27;
    fma.rn.f32 %f28, %f24, %f36, %f28;
    fma.rn.f32 %f29, %f24, %f37, %f29;
    fma.rn.f32 %f30, %f24, %f38, %f30;
    fma.rn.f32 %f31, %f24, %f39, %f31;
    fma.rn.f32 %f32, %f24, %f40, %f32;
    fma.rn.f32 %f33, %f24, %f41, %f33;
    add.u32 %r10, %r10, 1;
    bra A6P2L;

A6P2D:
    add.u64 %rd13, %rd4, %rd5;
    st.global.v4.f32 [%rd13], {%f26,%f27,%f28,%f29};
    add.u64 %rd14, %rd13, 16;
    st.global.v4.f32 [%rd14], {%f30,%f31,%f32,%f33};
A6DONE:
    ret;
}

// ===========================================================================
// out[i] *= sigmoid(gate[i])
// ===========================================================================
.visible .entry sigmoid_mul(
    .param .u64 pX, .param .u64 pG, .param .u32 pN)
{
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;
    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pG];
    ld.param.u32 %r1, [pN];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r2, 256, %r3;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra SMDONE;
    mul.wide.u32 %rd3, %r4, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f2, [%rd5];
    mul.f32 %f2, %f2, 0fBFB8AA3B;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    rcp.approx.f32 %f2, %f2;
    mul.f32 %f1, %f1, %f2;
    st.global.f32 [%rd4], %f1;
SMDONE:
    ret;
}

// ===========================================================================
// Generic residual add for N not divisible by 1024: loop v4.
// ===========================================================================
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

PTX35 = t4ptx.PTX_SRC + EXTRA


class GPU35(t4ptx.GPU):
    def __init__(self, device=0):
        super().__init__(device=device, ptx=PTX35)

    def rmsnorm_zc(self, X, W, Y, N, eps=1e-6, vectors=1):
        self.launch("rmsnorm_zc", [X, W, Y, ctypes.c_uint32(N), ctypes.c_float(eps)],
                    vectors, 256)

    def l2norm(self, X, Y, N, vectors, scale, eps=1e-6):
        self.launch("l2norm_heads", [X, Y, ctypes.c_uint32(N),
                                     ctypes.c_float(scale), ctypes.c_float(eps)],
                    vectors, 256)

    def conv1d_silu(self, X, hist, W, Y, channels):
        self.launch("conv1d_silu", [X, hist, W, Y, ctypes.c_uint32(channels)],
                    (channels + 255) // 256, 256)

    def gate_linear(self, a, b, alog, dt, g, beta, n=32):
        self.launch("gate_linear", [a, b, alog, dt, g, beta, ctypes.c_uint32(n)],
                    1, 32)

    def delta_rule(self, q, k, v, state, g, beta, out, vh=32, kh=16, d=128):
        self.launch("delta_rule", [q, k, v, state, g, beta, out,
                                   ctypes.c_uint32(vh), ctypes.c_uint32(kh),
                                   ctypes.c_uint32(d)], vh, 128)

    def rmsnorm_gated(self, X, Z, W, Y, n=128, eps=1e-6, vectors=32):
        self.launch("rmsnorm_gated", [X, Z, W, Y, ctypes.c_uint32(n),
                                      ctypes.c_float(eps)], vectors, 256)

    def rope_partial(self, Q, K, cos, sin, pos, qh=16, kh=4, head_dim=256):
        self.launch("rope_partial", [Q, K, cos, sin, ctypes.c_uint32(pos),
                                     ctypes.c_uint32(qh), ctypes.c_uint32(kh),
                                     ctypes.c_uint32(head_dim)], qh + kh, 32)

    def attn256(self, Q, K, V, O, n, qh=16, kvh=4, scale=0.0625):
        self.launch("attn256", [Q, K, V, O, ctypes.c_uint32(n),
                                ctypes.c_uint32(qh), ctypes.c_uint32(kvh),
                                ctypes.c_float(scale)], 1, 512)

    def sigmoid_mul(self, X, G, n):
        self.launch("sigmoid_mul", [X, G, ctypes.c_uint32(n)],
                    (n + 255) // 256, 256)

    def add_loop(self, X, Y, N):
        self.launch("add_loop", [X, Y, ctypes.c_uint32(N)], 1, 256)
