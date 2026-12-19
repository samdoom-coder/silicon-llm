#!/usr/bin/env python3
"""Stage 1 kernels for the Muse Glimmer 1.5 30B text engine on SM86 (hand-written PTX).

Kernels in this file (all PTX 8.0, `.target sm_86`):

  quant8        dynamic per-token symmetric INT8 activation quant + per-256 xsum
  rmsnorm_w     RMSNorm(mean(x^2)+eps) * W            (W = fp32 weight, pre-(1+w) for centered norms)
  post_norm_add X += rmsnorm(R, eps) * W              (post attention / post FFN branch norm)
  post_add_pre  X += rmsnorm(R, eps_post) * Wpost ; H = rmsnorm(X, eps_pre) * Wpre   (fused)
  qknorm        per-head RMSNorm without scale over head_dim; q gets * qk_scale_factor
  rope_hs       RoPE rotate_half (HF layout: pair j and j+hd/2) from precomputed cos/sin tables
  kv_copy       256-float K,V copy into a KV-cache slot
  attn          GQA causal attention (online softmax, fp32, one block per query head)
  sigmoid_mul   O = A * sigmoid(G)                    (attention output gating)
  silu_mul      O = silu(G) * U                       (SwiGLU)
  embed_norm    gather fractional_q4 embedding row, dequant, plain RMSNorm (no scale)

The fractional_q4 GEMV (`q4gemv_gs256`) and its ctypes CUDA driver wrapper live
in `int4_ptx.py`; `MuseGPU` below combines both PTX modules.
"""
import ctypes

import numpy as np

from int4_ptx import PTX_SRC as PTX_Q4, GPU, _check, _init_libcu
from prefill_kernels import PTX_STAGE2
from dflash_kernels import PTX_DFLASH

LOG2E_HEX = "0f3FB8AA3B"  # 1.4426950408889634


def _warp_sum(acc, tmp, pred=None):
    lines = []
    for off in (16, 8, 4, 2, 1):
        lines.append(f"    shfl.sync.down.b32 {tmp}, {acc}, {off}, 0x1f, 0xffffffff;")
        lines.append(f"    add.f32 {acc}, {acc}, {tmp};")
    return "\n".join(lines)


def _block_sum(acc, tmp, res, warp, lane, smem, nwarps, p_wr, p_rd=None, label="", rt="%r6"):
    """Sum `acc` across the block into `res` (broadcast to all threads).

    Uses smem[0..nwarps-1] and registers `tmp`, `p_wr`, `p_rd` (predicates).
    Ends with a barrier so the shared slots are free for reuse.
    """
    lines = []
    for off in (16, 8, 4, 2, 1):
        lines.append(f"    shfl.sync.down.b32 {tmp}, {acc}, {off}, 0x1f, 0xffffffff;")
        lines.append(f"    add.f32 {acc}, {acc}, {tmp};")
    lines.append(f"    bar.sync 0;")
    lines.append(f"    setp.eq.u32 {p_wr}, {lane}, 0;")
    lines.append(f"    @{p_wr} mad.lo.u32 {rt}, {warp}, 4, {smem};")
    lines.append(f"    @{p_wr} st.shared.f32 [{rt}], {acc};")
    lines.append(f"    bar.sync 0;")
    lines.append(f"    mov.f32 {res}, 0f00000000;")
    for w in range(nwarps):
        lines.append(f"    ld.shared.f32 {tmp}, [{smem}+{4 * w}];")
        lines.append(f"    add.f32 {res}, {res}, {tmp};")
    lines.append(f"    bar.sync 0;")
    return "\n".join(lines)


def _const_bits(hexstr):
    return hexstr


# ---------------------------------------------------------------------------
# quant8: dynamic per-token symmetric INT8 quant + per-256-group sums
# ---------------------------------------------------------------------------
def _gen_quant8():
    pack = []
    for j in range(4):
        r = f"%r{13 + j}"
        f = f"%f{6 + j}"
        pack.append(f"    mul.rn.f32 {f}, {f}, %f5;")
        pack.append(f"    cvt.rni.s32.f32 {r}, {f};")
        pack.append(f"    max.s32 {r}, {r}, -127;")
        pack.append(f"    min.s32 {r}, {r}, 127;")
        pack.append(f"    and.b32 {r}, {r}, 255;")
    pack.append("    shl.b32 %r17, %r14, 8;")
    pack.append("    or.b32 %r18, %r13, %r17;")
    pack.append("    shl.b32 %r17, %r15, 16;")
    pack.append("    or.b32 %r18, %r18, %r17;")
    pack.append("    shl.b32 %r17, %r16, 24;")
    pack.append("    or.b32 %r18, %r18, %r17;")

    bfe = []
    for reg, bits in ((("%r23"), (0, 8, 16, 24)), (("%r24"), (0, 8, 16, 24))):
        for b in bits:
            bfe.append(f"    bfe.s32 %r26, {reg}, {b}, 8;")
            bfe.append("    add.s32 %r25, %r25, %r26;")

    wsum = []
    for off in (16, 8, 4, 2, 1):
        wsum.append(f"    shfl.sync.down.b32 %r26, %r25, {off}, 0x1f, 0xffffffff;")
        wsum.append("    add.s32 %r25, %r25, %r26;")

    maxred = []
    for off in (16, 8, 4, 2, 1):
        maxred.append(f"    shfl.sync.down.b32 %f2, %f1, {off}, 0x1f, 0xffffffff;")
        maxred.append("    max.f32 %f1, %f1, %f2;")

    return f"""
.visible .entry quant8(
    .param .u64 pX, .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pK)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pXQ];
    ld.param.u64 %rd3, [pXS];
    ld.param.u64 %rd4, [pXSC];
    ld.param.u32 %r10, [pK];

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;          // warp
    and.b32 %r3, %r1, 31;         // lane
    mov.u32 %r4, smem;

    // ---- phase 1: amax ----
    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
LMAX:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra LMAXD;
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    abs.f32 %f2, %f2;
    max.f32 %f1, %f1, %f2;
    add.u32 %r5, %r5, 256;
    bra LMAX;
LMAXD:
{_chr(10).join(maxred)}
    bar.sync 0;
    setp.eq.u32 %p2, %r3, 0;
    @%p2 mad.lo.u32 %r6, %r2, 4, %r4;
    @%p2 st.shared.f32 [%r6], %f1;
    bar.sync 0;
    mov.f32 %f3, 0f00000000;
    ld.shared.f32 %f4, [%r4+0];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+4];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+8];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+12];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+16];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+20];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+24];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+28];
    max.f32 %f3, %f3, %f4;
    bar.sync 0;

    // scale = fp16(max(amax/127, 2^-24))
    div.rn.f32 %f4, %f3, 0f42FE0000;
    max.f32 %f4, %f4, 0f33800000;
    cvt.rn.f16.f32 %h0, %f4;
    cvt.f32.f16 %f4, %h0;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra QSC;
    st.global.f32 [%rd4], %f4;
QSC:
    div.rn.f32 %f5, 0f3F800000, %f4;    // inv_scale

    // ---- phase 2: quantize, 4 elements per chunk ----
    shr.u32 %r11, %r10, 2;
    mov.u32 %r12, %r1;
QL:
    setp.ge.u32 %p1, %r12, %r11;
    @%p1 bra QDONE;
    mul.wide.u32 %rd5, %r12, 16;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.v4.f32 {{%f6,%f7,%f8,%f9}}, [%rd6];
{_chr(10).join(pack)}
    mul.wide.u32 %rd7, %r12, 4;
    add.u64 %rd8, %rd2, %rd7;
    st.global.u32 [%rd8], %r18;
    add.u32 %r12, %r12, 256;
    bra QL;
QDONE:
    membar.cta;
    bar.sync 0;

    // ---- phase 3: per-256 group sums (one warp per group) ----
    shr.u32 %r19, %r10, 8;
    mov.u32 %r20, %r2;
XS:
    setp.ge.u32 %p1, %r20, %r19;
    @%p1 bra XSDONE;
    shl.b32 %r21, %r20, 8;
    shl.b32 %r22, %r3, 3;
    add.u32 %r21, %r21, %r22;
    cvt.u64.u32 %rd7, %r21;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.u32 %r23, [%rd8];
    ld.global.u32 %r24, [%rd8+4];
    mov.s32 %r25, 0;
{_chr(10).join(bfe)}
{_chr(10).join(wsum)}
    setp.ne.u32 %p2, %r3, 0;
    @%p2 bra XSS;
    mul.wide.u32 %rd9, %r20, 4;
    add.u64 %rd10, %rd3, %rd9;
    st.global.s32 [%rd10], %r25;
XSS:
    add.u32 %r20, %r20, 8;
    bra XS;
XSDONE:
    ret;
}}
"""


def _chr(n):
    return chr(n)


# ---------------------------------------------------------------------------
# rmsnorm_w: Y = X * rsqrt(mean(X^2) + eps) * W     (W fp32, pre-(1+w) for centered norms)
# ---------------------------------------------------------------------------
def _gen_rmsnorm_w():
    return f"""
.visible .entry rmsnorm_w(
    .param .u64 pX, .param .u64 pW, .param .u64 pY,
    .param .u32 pN, .param .f32 pEps)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pW];
    ld.param.u64 %rd3, [pY];
    ld.param.u32 %r10, [pN];
    ld.param.f32 %f9, [pEps];

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
L1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra L1D;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r5, %r5, 256;
    bra L1;
L1D:
{_block_sum("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%p3", "RN1", rt="%r6")}
    cvt.rn.f32.u32 %f4, %r10;
    div.rn.f32 %f4, %f3, %f4;
    add.f32 %f4, %f4, %f9;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f5, 0f3F800000, %f4;

    mov.u32 %r5, %r1;
L2:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra L2D;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f2, [%rd5];
    ld.global.f32 %f6, [%rd6];
    mul.f32 %f2, %f2, %f5;
    mul.f32 %f2, %f2, %f6;
    st.global.f32 [%rd7], %f2;
    add.u32 %r5, %r5, 256;
    bra L2;
L2D:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# post_norm_add: X += rmsnorm(R, eps) * W
# ---------------------------------------------------------------------------
def _gen_post_norm_add():
    return f"""
.visible .entry post_norm_add(
    .param .u64 pR, .param .u64 pW, .param .u64 pX,
    .param .u32 pN, .param .f32 pEps)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pR];
    ld.param.u64 %rd2, [pW];
    ld.param.u64 %rd3, [pX];
    ld.param.u32 %r10, [pN];
    ld.param.f32 %f9, [pEps];

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
L1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra L1D;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r5, %r5, 256;
    bra L1;
L1D:
{_block_sum("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%p3", "PN1", rt="%r6")}
    cvt.rn.f32.u32 %f4, %r10;
    div.rn.f32 %f4, %f3, %f4;
    add.f32 %f4, %f4, %f9;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f5, 0f3F800000, %f4;

    mov.u32 %r5, %r1;
L2:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra L2D;
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f2, [%rd5];
    ld.global.f32 %f6, [%rd6];
    ld.global.f32 %f7, [%rd7];
    mul.f32 %f2, %f2, %f5;
    fma.rn.f32 %f7, %f2, %f6, %f7;
    st.global.f32 [%rd7], %f7;
    add.u32 %r5, %r5, 256;
    bra L2;
L2D:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# post_add_pre: fused post-norm residual add + pre-norm for the next branch
#   X += rmsnorm(R, eps_post) * Wpost ;  H = rmsnorm(X, eps_pre) * Wpre
# ---------------------------------------------------------------------------
def _gen_post_add_pre():
    bs1 = _block_sum("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%p3", "PP1", rt="%r6")
    bs2 = _block_sum("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%p3", "PP2", rt="%r6")
    return f"""
.visible .entry post_add_pre(
    .param .u64 pR, .param .u64 pWpost, .param .u64 pX,
    .param .u64 pWpre, .param .u64 pH, .param .u32 pN,
    .param .f32 pEpsPost, .param .f32 pEpsPre)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pR];
    ld.param.u64 %rd2, [pWpost];
    ld.param.u64 %rd3, [pX];
    ld.param.u64 %rd4, [pWpre];
    ld.param.u64 %rd5, [pH];
    ld.param.u32 %r10, [pN];
    ld.param.f32 %f15, [pEpsPost];
    ld.param.f32 %f16, [pEpsPre];

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;

    // pass 1: sumsq(R)
    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
A1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra A1D;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f2, [%rd7];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r5, %r5, 256;
    bra A1;
A1D:
{bs1}
    cvt.rn.f32.u32 %f17, %r10;
    div.rn.f32 %f4, %f3, %f17;
    add.f32 %f4, %f4, %f15;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f5, 0f3F800000, %f4;      // rs_post

    // pass 2: X += R*rs_post*Wpost ; accumulate sumsq(X)
    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
A2:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra A2D;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd1, %rd6;
    add.u64 %rd8, %rd2, %rd6;
    add.u64 %rd9, %rd3, %rd6;
    ld.global.f32 %f2, [%rd7];
    ld.global.f32 %f6, [%rd8];
    ld.global.f32 %f7, [%rd9];
    mul.f32 %f2, %f2, %f5;
    fma.rn.f32 %f7, %f2, %f6, %f7;
    st.global.f32 [%rd9], %f7;
    fma.rn.f32 %f1, %f7, %f7, %f1;
    add.u32 %r5, %r5, 256;
    bra A2;
A2D:
{bs2}
    div.rn.f32 %f4, %f3, %f17;
    add.f32 %f4, %f4, %f16;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f8, 0f3F800000, %f4;      // rs_pre

    // pass 3: H = X*rs_pre*Wpre
    mov.u32 %r5, %r1;
A3:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra A3D;
    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd9, %rd3, %rd6;
    add.u64 %rd10, %rd4, %rd6;
    add.u64 %rd11, %rd5, %rd6;
    ld.global.f32 %f7, [%rd9];
    ld.global.f32 %f9, [%rd10];
    mul.f32 %f7, %f7, %f8;
    mul.f32 %f7, %f7, %f9;
    st.global.f32 [%rd11], %f7;
    add.u32 %r5, %r5, 256;
    bra A3;
A3D:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# qknorm: per-head no-scale RMSNorm over head_dim; q output scaled by qscale
# grid = qh + kh blocks, blockDim.x = 32
# ---------------------------------------------------------------------------
def _gen_qknorm():
    wsum = "\n".join(
        f"    shfl.sync.down.b32 %f6, %f5, {off}, 0x1f, 0xffffffff;\n    add.f32 %f5, %f5, %f6;"
        for off in (16, 8, 4, 2, 1)
    )
    wsum += "\n    shfl.sync.idx.b32 %f5, %f5, 0, 0x1f, 0xffffffff;"
    return f"""
.visible .entry qknorm(
    .param .u64 pQ, .param .u64 pK, .param .u32 pQH, .param .u32 pHD,
    .param .f32 pQScale, .param .f32 pEps)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u32 %r1, [pQH];
    ld.param.u32 %r2, [pHD];
    ld.param.f32 %f10, [pQScale];
    ld.param.f32 %f11, [pEps];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    setp.lt.u32 %p1, %r3, %r1;
    sub.u32 %r5, %r3, %r1;
    selp.u32 %r6, %r3, %r5, %p1;          // head index within tensor
    selp.u64 %rd3, %rd1, %rd2, %p1;       // tensor base
    mul.lo.u32 %r7, %r6, %r2;             // idx * hd
    shl.b32 %r8, %r4, 2;                  // lane * 4
    add.u32 %r7, %r7, %r8;
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd5, %rd3, %rd4;

    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd5];
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f5, %f2, %f2, %f5;
    fma.rn.f32 %f5, %f3, %f3, %f5;
    fma.rn.f32 %f5, %f4, %f4, %f5;
{wsum}
    cvt.rn.f32.u32 %f7, %r2;
    div.rn.f32 %f7, %f5, %f7;
    add.f32 %f7, %f7, %f11;
    sqrt.rn.f32 %f7, %f7;
    div.rn.f32 %f7, 0f3F800000, %f7;
    selp.f32 %f8, %f10, 0f3F800000, %p1;
    mul.f32 %f7, %f7, %f8;
    mul.f32 %f1, %f1, %f7;
    mul.f32 %f2, %f2, %f7;
    mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f7;
    st.global.v4.f32 [%rd5], {{%f1,%f2,%f3,%f4}};
    ret;
}}
"""


# ---------------------------------------------------------------------------
# rope_hs: RoPE (rotate_half / HF layout) from precomputed fp32 cos/sin tables
# grid = qh + kh blocks, blockDim.x = 64 (one thread per pair j, j+hd/2)
# ---------------------------------------------------------------------------
def _gen_rope():
    return f"""
.visible .entry rope_hs(
    .param .u64 pQ, .param .u64 pK, .param .u64 pCos, .param .u64 pSin,
    .param .u32 pPos, .param .u32 pQH, .param .u32 pHD)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u64 %rd3, [pCos];
    ld.param.u64 %rd4, [pSin];
    ld.param.u32 %r1, [pPos];
    ld.param.u32 %r2, [pQH];
    ld.param.u32 %r3, [pHD];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;                  // j in 0..hd/2-1
    setp.lt.u32 %p1, %r4, %r2;
    sub.u32 %r6, %r4, %r2;
    selp.u32 %r7, %r4, %r6, %p1;
    selp.u64 %rd5, %rd1, %rd2, %p1;
    mul.lo.u32 %r8, %r7, %r3;             // head * hd
    add.u32 %r8, %r8, %r5;                // + j
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd7, %rd5, %rd6;             // &x[head, j]
    shr.u32 %r9, %r3, 1;                  // hd/2
    mul.wide.u32 %rd8, %r9, 4;
    add.u64 %rd9, %rd7, %rd8;             // &x[head, j+hd/2]

    // cos/sin index = pos*(hd/2) + j
    mul.lo.u32 %r10, %r1, %r9;
    add.u32 %r10, %r10, %r5;
    mul.wide.u32 %rd10, %r10, 4;
    add.u64 %rd11, %rd3, %rd10;
    add.u64 %rd12, %rd4, %rd10;

    ld.global.f32 %f1, [%rd7];
    ld.global.f32 %f2, [%rd9];
    ld.global.f32 %f3, [%rd11];
    ld.global.f32 %f4, [%rd12];
    mul.f32 %f5, %f1, %f3;
    mul.f32 %f6, %f2, %f4;
    sub.f32 %f5, %f5, %f6;                // a*cos - b*sin
    mul.f32 %f7, %f2, %f3;
    fma.rn.f32 %f7, %f1, %f4, %f7;        // b*cos + a*sin
    st.global.f32 [%rd7], %f5;
    st.global.f32 [%rd9], %f7;
    ret;
}}
"""


# ---------------------------------------------------------------------------
# kv_copy: copy 256-float K and V row into a cache slot
# grid = 1 block, blockDim.x = 256
# ---------------------------------------------------------------------------
def _gen_kv_copy():
    return """
.visible .entry kv_copy(
    .param .u64 pKs, .param .u64 pVs, .param .u64 pKd, .param .u64 pVd,
    .param .u32 pN)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [pKs];
    ld.param.u64 %rd2, [pVs];
    ld.param.u64 %rd3, [pKd];
    ld.param.u64 %rd4, [pVd];
    ld.param.u32 %r1, [pN];
    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra KVD;
    mul.wide.u32 %rd5, %r2, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    add.u64 %rd7, %rd3, %rd5;
    st.global.f32 [%rd7], %f1;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.u64 %rd7, %rd4, %rd5;
    st.global.f32 [%rd7], %f2;
KVD:
    ret;
}
"""


# ---------------------------------------------------------------------------
# attn: GQA causal attention, online softmax in fp32.
# grid = qh blocks, blockDim.x = hd (128); one thread per head-dim element.
# KV cache layout: [token, nkv, hd] fp32 (K and V in separate buffers).
# ---------------------------------------------------------------------------
def _gen_attn():
    bsum = _block_sum("%f5", "%f6", "%f7", "%r2", "%r3", "%r4", 4, "%p2", "%p3", "AT", rt="%r15")
    return f"""
.visible .entry attn(
    .param .u64 pQ, .param .u64 pKc, .param .u64 pVc, .param .u64 pOut,
    .param .u32 pN, .param .u32 pHD, .param .u32 pKVG,
    .param .u32 pNKV, .param .f32 pScale)
{{
    .reg .pred %p<5>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pKc];
    ld.param.u64 %rd3, [pVc];
    ld.param.u64 %rd4, [pOut];
    ld.param.u32 %r10, [pN];
    ld.param.u32 %r11, [pHD];
    ld.param.u32 %r12, [pKVG];
    ld.param.u32 %r13, [pNKV];
    ld.param.f32 %f15, [pScale];

    mov.u32 %r1, %tid.x;       // d in 0..hd-1
    shr.u32 %r2, %r1, 5;       // warp (4 warps for hd=128)
    and.b32 %r3, %r1, 31;      // lane
    mov.u32 %r4, smem;
    mov.u32 %r5, %ctaid.x;     // query head
    div.u32 %r6, %r5, %r12;    // kv head

    // q pointer: Q + (hq*hd + d)*4
    mul.lo.u32 %r7, %r5, %r11;
    add.u32 %r7, %r7, %r1;
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];         // q_d

    // kv base pointers: Kc + kvh*hd*4 ; token stride = nkv*hd*4
    mul.lo.u32 %r8, %r6, %r11;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd8, %rd2, %rd7;          // kptr base
    add.u64 %rd9, %rd3, %rd7;          // vptr base
    mul.lo.u32 %r9, %r13, %r11;        // nkv*hd elems per token
    mul.wide.u32 %rd10, %r9, 4;        // stride bytes

    mov.f32 %f10, 0fFF7FFFFF;          // m = -FLT_MAX
    mov.f32 %f11, 0f00000000;          // l
    mov.f32 %f12, 0f00000000;          // acc
    mov.u32 %r14, 0;                   // t
    mul.wide.u32 %rd11, %r1, 4;
ATLOOP:
    setp.ge.u32 %p1, %r14, %r10;
    @%p1 bra ATDONE;

    add.u64 %rd12, %rd8, %rd11;
    ld.global.f32 %f2, [%rd12];        // k[t, d]
    mul.f32 %f5, %f1, %f2;             // partial dot
{bsum}
    mul.f32 %f7, %f7, %f15;            // score

    max.f32 %f8, %f10, %f7;            // m_new
    sub.f32 %f9, %f10, %f8;            // m - m_new (<=0)
    mul.f32 %f9, %f9, {LOG2E_HEX};
    ex2.approx.f32 %f9, %f9;           // alpha
    sub.f32 %f13, %f7, %f8;
    mul.f32 %f13, %f13, {LOG2E_HEX};
    ex2.approx.f32 %f13, %f13;         // p
    mul.f32 %f11, %f11, %f9;
    add.f32 %f11, %f11, %f13;          // l
    add.u64 %rd13, %rd9, %rd11;
    ld.global.f32 %f14, [%rd13];       // v[t, d]
    mul.f32 %f12, %f12, %f9;
    fma.rn.f32 %f12, %f13, %f14, %f12; // acc
    mov.f32 %f10, %f8;                 // m = m_new

    add.u64 %rd8, %rd8, %rd10;
    add.u64 %rd9, %rd9, %rd10;
    add.u32 %r14, %r14, 1;
    bra ATLOOP;
ATDONE:
    div.rn.f32 %f12, %f12, %f11;
    // out[hq*hd + d]
    mul.wide.u32 %rd14, %r7, 4;
    add.u64 %rd15, %rd4, %rd14;
    st.global.f32 [%rd15], %f12;
    ret;
}}
"""


# ---------------------------------------------------------------------------
# sigmoid_mul / silu_mul (elementwise)
# ---------------------------------------------------------------------------
def _gen_sigmoid_mul():
    return f"""
.visible .entry sigmoid_mul(
    .param .u64 pA, .param .u64 pG, .param .u64 pO, .param .u32 pN)
{{
    .reg .pred %p1;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [pA];
    ld.param.u64 %rd2, [pG];
    ld.param.u64 %rd3, [pO];
    ld.param.u32 %r1, [pN];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r2, %r2, 256, %r3;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra SMD;
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    neg.f32 %f2, %f2;
    mul.f32 %f2, %f2, {LOG2E_HEX};
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    rcp.rn.f32 %f2, %f2;
    mul.f32 %f1, %f1, %f2;
    st.global.f32 [%rd7], %f1;
SMD:
    ret;
}}
"""


def _gen_silu_mul():
    return f"""
.visible .entry silu_mul(
    .param .u64 pG, .param .u64 pU, .param .u64 pO, .param .u32 pN)
{{
    .reg .pred %p1;
    .reg .b32 %r<4>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [pG];
    ld.param.u64 %rd2, [pU];
    ld.param.u64 %rd3, [pO];
    ld.param.u32 %r1, [pN];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    mad.lo.u32 %r2, %r2, 256, %r3;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra SID;
    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    neg.f32 %f3, %f1;
    mul.f32 %f3, %f3, {LOG2E_HEX};
    ex2.approx.f32 %f3, %f3;
    add.f32 %f3, %f3, 0f3F800000;
    rcp.rn.f32 %f3, %f3;
    mul.f32 %f1, %f1, %f3;
    mul.f32 %f1, %f1, %f2;
    st.global.f32 [%rd7], %f1;
SID:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# embed_norm: gather fractional_q4 embedding row, dequant, plain RMSNorm (no scale)
# grid = 1 block (256 threads)
# ---------------------------------------------------------------------------
def _gen_embed_norm():
    qpack = []
    for j in range(8):
        # q = (w >> 4j) & 0xF ; wf = (q + off) * scale
        qpack.append(f"    shr.u32 %r20, %r15, {4 * j};")
        qpack.append("    and.b32 %r20, %r20, 15;")
        qpack.append("    cvt.rn.f32.u32 %f6, %r20;")
        qpack.append("    add.f32 %f6, %f6, %f8;")
        qpack.append("    mul.f32 %f6, %f6, %f7;")
        if j < 7:
            qpack.append("    fma.rn.f32 %f1, %f6, %f6, %f1;")
    # sumsq variant uses final %f6
    qpack_sq = list(qpack)
    qpack_sq.append("    fma.rn.f32 %f1, %f6, %f6, %f1;")

    # second pass: dequant & store 8 floats normalized (two v4 stores)
    qpack2 = []
    for j in range(8):
        qpack2.append(f"    shr.u32 %r20, %r15, {4 * j};")
        qpack2.append("    and.b32 %r20, %r20, 15;")
        qpack2.append("    cvt.rn.f32.u32 %f14, %r20;")
        qpack2.append("    add.f32 %f14, %f14, %f8;")
        qpack2.append("    mul.f32 %f14, %f14, %f7;")
        qpack2.append(f"    mul.f32 %f{16 + j}, %f14, %f10;")

    bs = _block_sum("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%p3", "EN", rt="%r21")

    return f"""
.visible .entry embed_norm(
    .param .u64 pW, .param .u64 pS, .param .u64 pO, .param .u32 pTok,
    .param .u64 pY, .param .u32 pK, .param .f32 pEps)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<28>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<28>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pW];
    ld.param.u64 %rd2, [pS];
    ld.param.u64 %rd3, [pO];
    ld.param.u32 %r10, [pTok];
    ld.param.u64 %rd4, [pY];
    ld.param.u32 %r11, [pK];
    ld.param.f32 %f15, [pEps];

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;

    shr.u32 %r12, %r11, 8;        // G = K/256
    shr.u32 %r13, %r11, 1;        // row bytes = K/2
    mul.wide.u32 %rd5, %r10, %r13;
    add.u64 %rd6, %rd1, %rd5;     // packed row
    mul.lo.u32 %r17, %r10, %r12;
    mul.wide.u32 %rd8, %r17, 2;
    add.u64 %rd9, %rd2, %rd8;     // scale row
    add.u64 %rd10, %rd3, %rd8;    // offset row

    shr.u32 %r14, %r11, 3;        // C = K/8 chunks

    // pass 1: sumsq of dequantized row
    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
E1:
    setp.ge.u32 %p1, %r5, %r14;
    @%p1 bra E1D;
    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    ld.global.u32 %r15, [%rd12];          // 8 nibbles
    shr.u32 %r16, %r5, 5;                 // group = chunk / 32
    mul.wide.u32 %rd13, %r16, 2;
    add.u64 %rd14, %rd9, %rd13;
    ld.global.u16 %h0, [%rd14];
    add.u64 %rd14, %rd10, %rd13;
    ld.global.u16 %h1, [%rd14];
    cvt.f32.f16 %f7, %h0;
    cvt.f32.f16 %f8, %h1;
{chr(10).join(qpack_sq)}
    add.u32 %r5, %r5, 256;
    bra E1;
E1D:
{bs}
    cvt.rn.f32.u32 %f4, %r11;
    div.rn.f32 %f4, %f3, %f4;
    add.f32 %f4, %f4, %f15;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f10, 0f3F800000, %f4;     // rs

    // pass 2: dequant * rs -> Y
    mov.u32 %r5, %r1;
E2:
    setp.ge.u32 %p1, %r5, %r14;
    @%p1 bra E2D;
    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    ld.global.u32 %r15, [%rd12];
    shr.u32 %r16, %r5, 5;
    mul.wide.u32 %rd13, %r16, 2;
    add.u64 %rd14, %rd9, %rd13;
    ld.global.u16 %h0, [%rd14];
    add.u64 %rd14, %rd10, %rd13;
    ld.global.u16 %h1, [%rd14];
    cvt.f32.f16 %f7, %h0;
    cvt.f32.f16 %f8, %h1;
{chr(10).join(qpack2)}
    mul.wide.u32 %rd15, %r5, 32;
    add.u64 %rd15, %rd4, %rd15;
    st.global.v4.f32 [%rd15], {{%f16,%f17,%f18,%f19}};
    st.global.v4.f32 [%rd15+16], {{%f20,%f21,%f22,%f23}};
    add.u32 %r5, %r5, 256;
    bra E2;
E2D:
    ret;
}}
"""


def _gen_q4gemv_pt():
    """q4gemv_gs256 with the per-token x_scale read from a GPU buffer pointer."""
    src = PTX_Q4
    i = src.index(".visible .entry q4gemv_gs256(")
    j = src.index("\n}\n", i) + 3
    k = src[i:j]
    k = k.replace(".visible .entry q4gemv_gs256(", ".visible .entry q4gemv_gs256_pt(", 1)
    k = k.replace(".param .f32 pXscale)", ".param .u64 pXscale)")
    old_ld = "    ld.param.f32 %f1, [pXscale];"
    new_ld = "    ld.param.u64 %rd19, [pXscale];\n    ld.global.f32 %f1, [%rd19];"
    assert old_ld in k
    k = k.replace(old_ld, new_ld, 1)
    return "\n" + k




# ---------------------------------------------------------------------------
# Stage 1 fused kernels: phase1 (compute activation + amax) followed by the
# common dynamic-INT8 quantize + per-256 xsum tail.
# ---------------------------------------------------------------------------
def _quant_tail(tag, TMP, XQ, XS, XSC):
    pack = []
    for j in range(4):
        r = f"%r{13 + j}"
        f = f"%f{6 + j}"
        pack.append(f"    mul.rn.f32 {f}, {f}, %f5;")
        pack.append(f"    cvt.rni.s32.f32 {r}, {f};")
        pack.append(f"    max.s32 {r}, {r}, -127;")
        pack.append(f"    min.s32 {r}, {r}, 127;")
        pack.append(f"    and.b32 {r}, {r}, 255;")
    pack.append("    shl.b32 %r17, %r14, 8;")
    pack.append("    or.b32 %r18, %r13, %r17;")
    pack.append("    shl.b32 %r17, %r15, 16;")
    pack.append("    or.b32 %r18, %r18, %r17;")
    pack.append("    shl.b32 %r17, %r16, 24;")
    pack.append("    or.b32 %r18, %r18, %r17;")
    bfe = []
    for reg in ("%r23", "%r24"):
        for b in (0, 8, 16, 24):
            bfe.append(f"    bfe.s32 %r26, {reg}, {b}, 8;")
            bfe.append("    add.s32 %r25, %r25, %r26;")
    wsum = []
    for off in (16, 8, 4, 2, 1):
        wsum.append(f"    shfl.sync.down.b32 %r26, %r25, {off}, 0x1f, 0xffffffff;")
        wsum.append("    add.s32 %r25, %r25, %r26;")
    maxr = []
    for off in (16, 8, 4, 2, 1):
        maxr.append(f"    shfl.sync.down.b32 %f2, %f1, {off}, 0x1f, 0xffffffff;")
        maxr.append("    max.f32 %f1, %f1, %f2;")
    return f"""
{chr(10).join(maxr)}
    bar.sync 0;
    setp.eq.u32 %p2, %r3, 0;
    @%p2 mad.lo.u32 %r6, %r2, 4, %r4;
    @%p2 st.shared.f32 [%r6], %f1;
    bar.sync 0;
    mov.f32 %f3, 0f00000000;
    ld.shared.f32 %f4, [%r4+0];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+4];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+8];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+12];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+16];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+20];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+24];
    max.f32 %f3, %f3, %f4;
    ld.shared.f32 %f4, [%r4+28];
    max.f32 %f3, %f3, %f4;
    bar.sync 0;

    div.rn.f32 %f4, %f3, 0f42FE0000;
    max.f32 %f4, %f4, 0f33800000;
    cvt.rn.f16.f32 %h0, %f4;
    cvt.f32.f16 %f4, %h0;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra QSC_{tag};
    st.global.f32 [{XSC}], %f4;
QSC_{tag}:
    div.rn.f32 %f5, 0f3F800000, %f4;

    shr.u32 %r11, %r10, 2;
    mov.u32 %r12, %r1;
QL_{tag}:
    setp.ge.u32 %p1, %r12, %r11;
    @%p1 bra QD_{tag};
    mul.wide.u32 %rd7, %r12, 16;
    add.u64 %rd8, {TMP}, %rd7;
    ld.global.v4.f32 {{%f6,%f7,%f8,%f9}}, [%rd8];
{chr(10).join(pack)}
    mul.wide.u32 %rd7, %r12, 4;
    add.u64 %rd8, {XQ}, %rd7;
    st.global.u32 [%rd8], %r18;
    add.u32 %r12, %r12, 256;
    bra QL_{tag};
QD_{tag}:
    membar.cta;
    bar.sync 0;

    shr.u32 %r19, %r10, 8;
    mov.u32 %r20, %r2;
XS_{tag}:
    setp.ge.u32 %p1, %r20, %r19;
    @%p1 bra XSD_{tag};
    shl.b32 %r21, %r20, 8;
    shl.b32 %r22, %r3, 3;
    add.u32 %r21, %r21, %r22;
    cvt.u64.u32 %rd7, %r21;
    add.u64 %rd8, {XQ}, %rd7;
    ld.global.u32 %r23, [%rd8];
    ld.global.u32 %r24, [%rd8+4];
    mov.s32 %r25, 0;
{chr(10).join(bfe)}
{chr(10).join(wsum)}
    setp.ne.u32 %p2, %r3, 0;
    @%p2 bra XSS_{tag};
    mul.wide.u32 %rd7, %r20, 4;
    add.u64 %rd8, {XS}, %rd7;
    st.global.s32 [%rd8], %r25;
XSS_{tag}:
    add.u32 %r20, %r20, 8;
    bra XS_{tag};
XSD_{tag}:
    ret;
}}
"""


def _gen_rmsnorm_w_quant():
    tail = _quant_tail("RQ", "%rd3", "%rd4", "%rd5", "%rd6")
    bsum = _block_sum("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%p3", "RW", rt="%r6")
    return f"""
.visible .entry rmsnorm_w_quant(
    .param .u64 pX, .param .u64 pW, .param .u64 pTmp,
    .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pN, .param .f32 pEps)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pW];
    ld.param.u64 %rd3, [pTmp];
    ld.param.u64 %rd4, [pXQ];
    ld.param.u64 %rd5, [pXS];
    ld.param.u64 %rd6, [pXSC];
    ld.param.u32 %r10, [pN];
    ld.param.f32 %f11, [pEps];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
RWL1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra RWL1D;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r5, %r5, 256;
    bra RWL1;
RWL1D:
{bsum}
    cvt.rn.f32.u32 %f4, %r10;
    div.rn.f32 %f4, %f3, %f4;
    add.f32 %f4, %f4, %f11;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f6, 0f3F800000, %f4;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
RWL2:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra RWL2D;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd1, %rd7;
    add.u64 %rd9, %rd2, %rd7;
    ld.global.f32 %f2, [%rd8];
    ld.global.f32 %f7, [%rd9];
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f2, %f2, %f7;
    add.u64 %rd10, %rd3, %rd7;
    st.global.f32 [%rd10], %f2;
    abs.f32 %f8, %f2;
    max.f32 %f1, %f1, %f8;
    add.u32 %r5, %r5, 256;
    bra RWL2;
RWL2D:
{tail}
"""


def _gen_sigmoid_mul_quant8():
    tail = _quant_tail("SQ", "%rd3", "%rd4", "%rd5", "%rd6")
    return f"""
.visible .entry sigmoid_mul_quant8(
    .param .u64 pA, .param .u64 pG, .param .u64 pTmp,
    .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pN)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pA];
    ld.param.u64 %rd2, [pG];
    ld.param.u64 %rd3, [pTmp];
    ld.param.u64 %rd4, [pXQ];
    ld.param.u64 %rd5, [pXS];
    ld.param.u64 %rd6, [pXSC];
    ld.param.u32 %r10, [pN];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
SQ1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra SQ1D;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd1, %rd7;
    add.u64 %rd9, %rd2, %rd7;
    ld.global.f32 %f2, [%rd8];
    ld.global.f32 %f3, [%rd9];
    neg.f32 %f3, %f3;
    mul.f32 %f3, %f3, {LOG2E_HEX};
    ex2.approx.f32 %f3, %f3;
    add.f32 %f3, %f3, 0f3F800000;
    rcp.rn.f32 %f3, %f3;
    mul.f32 %f2, %f2, %f3;
    add.u64 %rd10, %rd3, %rd7;
    st.global.f32 [%rd10], %f2;
    abs.f32 %f4, %f2;
    max.f32 %f1, %f1, %f4;
    add.u32 %r5, %r5, 256;
    bra SQ1;
SQ1D:
{tail}
"""


def _gen_silu_mul_quant8():
    tail = _quant_tail("LQ", "%rd3", "%rd4", "%rd5", "%rd6")
    return f"""
.visible .entry silu_mul_quant8(
    .param .u64 pG, .param .u64 pU, .param .u64 pTmp,
    .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pN)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pG];
    ld.param.u64 %rd2, [pU];
    ld.param.u64 %rd3, [pTmp];
    ld.param.u64 %rd4, [pXQ];
    ld.param.u64 %rd5, [pXS];
    ld.param.u64 %rd6, [pXSC];
    ld.param.u32 %r10, [pN];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
LQ1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra LQ1D;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd1, %rd7;
    add.u64 %rd9, %rd2, %rd7;
    ld.global.f32 %f2, [%rd8];
    ld.global.f32 %f3, [%rd9];
    neg.f32 %f4, %f2;
    mul.f32 %f4, %f4, {LOG2E_HEX};
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    rcp.rn.f32 %f4, %f4;
    mul.f32 %f2, %f2, %f4;
    mul.f32 %f2, %f2, %f3;
    add.u64 %rd10, %rd3, %rd7;
    st.global.f32 [%rd10], %f2;
    abs.f32 %f5, %f2;
    max.f32 %f1, %f1, %f5;
    add.u32 %r5, %r5, 256;
    bra LQ1;
LQ1D:
{tail}
"""


def _gen_argmax_softcap():
    wred = []
    for off in (16, 8, 4, 2, 1):
        wred.append(f"    shfl.sync.down.b32 %f5, %f4, {off}, 0x1f, 0xffffffff;")
        wred.append(f"    shfl.sync.down.b32 %r12, %r11, {off}, 0x1f, 0xffffffff;")
        wred.append("    setp.gt.f32 %p2, %f5, %f4;")
        wred.append("    @%p2 mov.f32 %f4, %f5;")
        wred.append("    @%p2 mov.u32 %r11, %r12;")
    final = []
    for w in range(8):
        final.append(f"    ld.shared.f32 %f5, [%r4+{4 * w}];")
        final.append(f"    ld.shared.u32 %r12, [%r4+{32 + 4 * w}];")
        final.append("    setp.gt.f32 %p2, %f5, %f4;")
        final.append("    @%p2 mov.f32 %f4, %f5;")
        final.append("    @%p2 mov.u32 %r11, %r12;")
    return f"""
.visible .entry argmax_softcap(
    .param .u64 pLogits, .param .u64 pOut, .param .u32 pN,
    .param .f32 pMult, .param .f32 pCap)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<12>;
    .shared .align 4 .b8 smem[96];

    ld.param.u64 %rd1, [pLogits];
    ld.param.u64 %rd2, [pOut];
    ld.param.u32 %r10, [pN];
    ld.param.f32 %f8, [pMult];
    ld.param.f32 %f9, [pCap];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;

    mov.f32 %f4, 0fFF7FFFFF;
    mov.u32 %r11, 0;
    mov.u32 %r5, %r1;
AM1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra AM1D;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.rn.f32 %f1, %f1, %f8;
    div.rn.f32 %f1, %f1, %f9;
    min.f32 %f1, %f1, 0f41200000;
    max.f32 %f1, %f1, 0fC1200000;
    add.f32 %f1, %f1, %f1;
    mul.f32 %f1, %f1, {LOG2E_HEX};
    ex2.approx.f32 %f2, %f1;
    sub.f32 %f3, %f2, 0f3F800000;
    add.f32 %f2, %f2, 0f3F800000;
    div.rn.f32 %f3, %f3, %f2;
    mul.f32 %f3, %f3, %f9;
    setp.gt.f32 %p2, %f3, %f4;
    @%p2 mov.f32 %f4, %f3;
    @%p2 mov.u32 %r11, %r5;
    add.u32 %r5, %r5, 256;
    bra AM1;
AM1D:
{chr(10).join(wred)}
    bar.sync 0;
    setp.eq.u32 %p2, %r3, 0;
    @%p2 mad.lo.u32 %r6, %r2, 4, %r4;
    @%p2 st.shared.f32 [%r6], %f4;
    add.u32 %r7, %r6, 32;
    @%p2 st.shared.u32 [%r7], %r11;
    bar.sync 0;
{chr(10).join(final)}
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra AMD;
    st.global.u32 [%rd2], %r11;
AMD:
    ret;
}}
"""



def _gen_q4gemv_v2():
    """Lower-instruction fractional_q4 GEMV: per-lane fp32 scaled accumulation,
    a single warp reduction per row instead of one per 256-weight group."""
    wred = []
    for off in (16, 8, 4, 2, 1):
        wred.append(f"    shfl.sync.down.b32 %f8, %f1, {off}, 0x1f, 0xffffffff;")
        wred.append("    add.f32 %f1, %f1, %f8;")
    return f"""
.visible .entry q4gemv_gs256_v2(
    .param .u64 pW, .param .u64 pS, .param .u64 pO,
    .param .u64 pXQ, .param .u64 pXS, .param .u64 pY,
    .param .u32 pM, .param .u32 pK, .param .u64 pXscale)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [pW];
    ld.param.u64 %rd2, [pS];
    ld.param.u64 %rd3, [pO];
    ld.param.u64 %rd4, [pXQ];
    ld.param.u64 %rd5, [pXS];
    ld.param.u64 %rd6, [pY];
    ld.param.u32 %r1, [pM];
    ld.param.u32 %r2, [pK];
    ld.param.u64 %rd19, [pXscale];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;      // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra V2DONE;

    shr.u32 %r8, %r2, 8;              // G = K/256
    shr.u32 %r9, %r2, 1;              // row bytes
    mul.lo.u32 %r10, %r7, %r9;
    cvt.u64.u32 %rd7, %r10;
    add.u64 %rd8, %rd1, %rd7;         // W row base
    shl.b32 %r11, %r5, 2;
    cvt.u64.u32 %rd9, %r11;
    add.u64 %rd8, %rd8, %rd9;         // W ptr lane at group 0
    shl.b32 %r12, %r5, 3;
    cvt.u64.u32 %rd10, %r12;
    add.u64 %rd11, %rd4, %rd10;       // XQ ptr lane at group 0

    mul.lo.u32 %r13, %r7, %r8;        // row * G
    mul.wide.u32 %rd12, %r13, 2;
    add.u64 %rd13, %rd2, %rd12;       // S row ptr
    add.u64 %rd14, %rd3, %rd12;       // O row ptr
    mov.u64 %rd16, %rd5;              // XS ptr (shared rows)

    mov.f32 %f1, 0f00000000;          // per-lane scaled dot accumulator
    mov.f32 %f2, 0f00000000;          // lane 0: offset term accumulator
    mov.u32 %r14, 0;
V2LOOP:
    setp.ge.u32 %p2, %r14, %r8;
    @%p2 bra V2RED;

    ld.global.u32 %r15, [%rd8];
    ld.global.u32 %r16, [%rd11];
    ld.global.u32 %r17, [%rd11+4];
    and.b32 %r18, %r15, 0x0F0F0F0F;
    shr.u32 %r19, %r15, 4;
    and.b32 %r19, %r19, 0x0F0F0F0F;
    prmt.b32 %r20, %r16, %r17, 0x6420;
    prmt.b32 %r21, %r16, %r17, 0x7531;
    mov.u32 %r22, 0;
    dp4a.s32.s32 %r23, %r18, %r20, %r22;
    dp4a.s32.s32 %r22, %r19, %r21, %r23;
    cvt.rn.f32.s32 %f3, %r22;
    ld.global.u16 %h0, [%rd13];
    cvt.f32.f16 %f4, %h0;
    fma.rn.f32 %f1, %f3, %f4, %f1;

    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra V2SKIP;
    ld.global.u16 %h1, [%rd14];
    ld.global.s32 %r25, [%rd16];
    cvt.f32.f16 %f5, %h1;
    cvt.rn.f32.s32 %f6, %r25;
    mul.f32 %f7, %f4, %f5;
    fma.rn.f32 %f2, %f7, %f6, %f2;
V2SKIP:
    add.u64 %rd8, %rd8, 128;
    add.u64 %rd11, %rd11, 256;
    add.u64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd16, 4;
    add.u32 %r14, %r14, 1;
    bra V2LOOP;

V2RED:
{chr(10).join(wred)}
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra V2DONE;
    add.f32 %f1, %f1, %f2;
    ld.global.f32 %f9, [%rd19];
    mul.f32 %f1, %f1, %f9;
    mul.wide.u32 %rd17, %r7, 4;
    add.u64 %rd18, %rd6, %rd17;
    st.global.f32 [%rd18], %f1;
V2DONE:
    ret;
}}
"""


def _gen_argmax_partials():
    wred = []
    for off in (16, 8, 4, 2, 1):
        wred.append(f"    shfl.sync.down.b32 %f5, %f4, {off}, 0x1f, 0xffffffff;")
        wred.append("    shfl.sync.down.b32 %r12, %r11, %r14, 0x1f, 0xffffffff;" if False else
                    f"    shfl.sync.down.b32 %r12, %r11, {off}, 0x1f, 0xffffffff;")
        wred.append("    setp.gt.f32 %p2, %f5, %f4;")
        wred.append("    @%p2 mov.f32 %f4, %f5;")
        wred.append("    @%p2 mov.u32 %r11, %r12;")
    final = []
    for w in range(8):
        final.append(f"    ld.shared.f32 %f5, [%r4+{4 * w}];")
        final.append(f"    ld.shared.u32 %r12, [%r4+{32 + 4 * w}];")
        final.append("    setp.gt.f32 %p2, %f5, %f4;")
        final.append("    @%p2 mov.f32 %f4, %f5;")
        final.append("    @%p2 mov.u32 %r11, %r12;")
    return f"""
.visible .entry argmax_softcap_part(
    .param .u64 pLogits, .param .u64 pPart, .param .u32 pN,
    .param .f32 pMult, .param .f32 pCap)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<12>;
    .shared .align 4 .b8 smem[96];

    ld.param.u64 %rd1, [pLogits];
    ld.param.u64 %rd2, [pPart];
    ld.param.u32 %r10, [pN];
    ld.param.f32 %f8, [pMult];
    ld.param.f32 %f9, [pCap];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %nctaid.x;

    mov.f32 %f4, 0fFF7FFFFF;
    mov.u32 %r11, 0;
    mad.lo.u32 %r5, %r8, 256, %r1;
    shl.b32 %r6, %r9, 8;              // gridDim*256 stride
AM1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra AM1D;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.rn.f32 %f1, %f1, %f8;
    div.rn.f32 %f1, %f1, %f9;
    min.f32 %f1, %f1, 0f41200000;
    max.f32 %f1, %f1, 0fC1200000;
    add.f32 %f1, %f1, %f1;
    mul.f32 %f1, %f1, {LOG2E_HEX};
    ex2.approx.f32 %f2, %f1;
    sub.f32 %f3, %f2, 0f3F800000;
    add.f32 %f2, %f2, 0f3F800000;
    div.rn.f32 %f3, %f3, %f2;
    mul.f32 %f3, %f3, %f9;
    setp.gt.f32 %p2, %f3, %f4;
    @%p2 mov.f32 %f4, %f3;
    @%p2 mov.u32 %r11, %r5;
    add.u32 %r5, %r5, %r6;
    bra AM1;
AM1D:
{chr(10).join(wred)}
    bar.sync 0;
    setp.eq.u32 %p2, %r3, 0;
    @%p2 mad.lo.u32 %r6, %r2, 4, %r4;
    @%p2 st.shared.f32 [%r6], %f4;
    add.u32 %r7, %r6, 32;
    @%p2 st.shared.u32 [%r7], %r11;
    bar.sync 0;
{chr(10).join(final)}
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra AMD;
    mul.wide.u32 %rd5, %r8, 8;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f4;
    st.global.u32 [%rd6+4], %r11;
AMD:
    ret;
}}
"""


def _gen_argmax_final():
    wred = []
    for off in (16, 8, 4, 2, 1):
        wred.append(f"    shfl.sync.down.b32 %f5, %f4, {off}, 0x1f, 0xffffffff;")
        wred.append(f"    shfl.sync.down.b32 %r12, %r11, {off}, 0x1f, 0xffffffff;")
        wred.append("    setp.gt.f32 %p2, %f5, %f4;")
        wred.append("    @%p2 mov.f32 %f4, %f5;")
        wred.append("    @%p2 mov.u32 %r11, %r12;")
    return f"""
.visible .entry argmax_softcap_final(
    .param .u64 pPart, .param .u64 pOut, .param .u32 pG)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [pPart];
    ld.param.u64 %rd2, [pOut];
    ld.param.u32 %r10, [pG];
    mov.u32 %r1, %tid.x;
    mov.f32 %f4, 0fFF7FFFFF;
    mov.u32 %r11, 0;
    mov.u32 %r5, %r1;
AF1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra AF1D;
    mul.wide.u32 %rd3, %r5, 8;
    add.u64 %rd3, %rd1, %rd3;
    ld.global.f32 %f1, [%rd3];
    ld.global.u32 %r12, [%rd3+4];
    setp.gt.f32 %p2, %f1, %f4;
    @%p2 mov.f32 %f4, %f1;
    @%p2 mov.u32 %r11, %r12;
    add.u32 %r5, %r5, 32;
    bra AF1;
AF1D:
{chr(10).join(wred)}
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra AFD;
    st.global.u32 [%rd2], %r11;
AFD:
    ret;
}}
"""


PTX_EXTRA = "".join(
    f()
    for f in (
        _gen_q4gemv_pt,
        _gen_quant8,
        _gen_rmsnorm_w,
        _gen_post_norm_add,
        _gen_post_add_pre,
        _gen_qknorm,
        _gen_rope,
        _gen_kv_copy,
        _gen_attn,
        _gen_sigmoid_mul,
        _gen_silu_mul,
        _gen_embed_norm,
        _gen_rmsnorm_w_quant,
        _gen_sigmoid_mul_quant8,
        _gen_silu_mul_quant8,
        _gen_argmax_softcap,
        _gen_q4gemv_v2,
        _gen_argmax_partials,
        _gen_argmax_final,
    )
)

PTX_ALL = PTX_Q4 + PTX_EXTRA + PTX_STAGE2 + PTX_DFLASH


def ptr_add(p, nbytes):
    return ctypes.c_void_p(p.value + nbytes)


class MuseGPU(GPU):
    """GPU host with Stage 0 GEMV + Stage 1 text-model kernels."""

    def __init__(self, device=0):
        super().__init__(device=device, ptx=PTX_ALL)

    # ---- Stage 1 kernels -------------------------------------------------
    def quant8(self, X, XQ, XS, XSC, K):
        self.launch("quant8", [X, XQ, XS, XSC, ctypes.c_uint32(K)], 1, 256)

    def rmsnorm_w(self, X, W, Y, N, eps):
        self.launch("rmsnorm_w", [X, W, Y, ctypes.c_uint32(N), ctypes.c_float(eps)], 1, 256)

    def post_norm_add(self, R, W, X, N, eps):
        self.launch("post_norm_add", [R, W, X, ctypes.c_uint32(N), ctypes.c_float(eps)], 1, 256)

    def post_add_pre(self, R, Wpost, X, Wpre, H, N, eps_post, eps_pre):
        self.launch("post_add_pre", [R, Wpost, X, Wpre, H,
                                     ctypes.c_uint32(N), ctypes.c_float(eps_post),
                                     ctypes.c_float(eps_pre)], 1, 256)

    def qknorm(self, Q, K, qh, hd, qscale, eps):
        self.launch("qknorm", [Q, K, ctypes.c_uint32(qh), ctypes.c_uint32(hd),
                               ctypes.c_float(qscale), ctypes.c_float(eps)], qh + 2, 32)

    def rope(self, Q, K, cosT, sinT, pos, qh, hd):
        self.launch("rope_hs", [Q, K, cosT, sinT, ctypes.c_uint32(pos),
                                ctypes.c_uint32(qh), ctypes.c_uint32(hd)], qh + 2, hd // 2)

    def kv_copy(self, Ks, Vs, Kd, Vd, n):
        self.launch("kv_copy", [Ks, Vs, Kd, Vd, ctypes.c_uint32(n)], 1, 256)

    def attn(self, Q, Kc, Vc, Out, n, hd, kvgroup, nkv, scale):
        self.launch("attn", [Q, Kc, Vc, Out, ctypes.c_uint32(n), ctypes.c_uint32(hd),
                             ctypes.c_uint32(kvgroup), ctypes.c_uint32(nkv),
                             ctypes.c_float(scale)], 32, hd)

    def sigmoid_mul(self, A, G, O, N):
        self.launch("sigmoid_mul", [A, G, O, ctypes.c_uint32(N)], (N + 255) // 256, 256)

    def silu_mul(self, G, U, O, N):
        self.launch("silu_mul", [G, U, O, ctypes.c_uint32(N)], (N + 255) // 256, 256)

    def embed_norm(self, W, S, O, tok, Y, K, eps):
        self.launch("embed_norm", [W, S, O, ctypes.c_uint32(tok), Y,
                                   ctypes.c_uint32(K), ctypes.c_float(eps)], 1, 256)

    def q4gemv_pt(self, W, S, O, XQ, XS, Y, M, K, XSC):
        """q4gemv_gs256 with scale read from the GPU buffer XSC (written by quant8)."""
        self.launch("q4gemv_gs256_pt",
                    [W, S, O, XQ, XS, Y, ctypes.c_uint32(M), ctypes.c_uint32(K), XSC],
                    (M + 7) // 8, 256)

    def rmsnorm_w_quant(self, X, W, Tmp, XQ, XS, XSC, N, eps):
        self.launch("rmsnorm_w_quant", [X, W, Tmp, XQ, XS, XSC,
                                         ctypes.c_uint32(N), ctypes.c_float(eps)], 1, 256)

    def sigmoid_mul_quant8(self, A, G, Tmp, XQ, XS, XSC, N):
        self.launch("sigmoid_mul_quant8", [A, G, Tmp, XQ, XS, XSC,
                                           ctypes.c_uint32(N)], 1, 256)

    def silu_mul_quant8(self, G, U, Tmp, XQ, XS, XSC, N):
        self.launch("silu_mul_quant8", [G, U, Tmp, XQ, XS, XSC,
                                        ctypes.c_uint32(N)], 1, 256)

    def argmax_softcap(self, Logits, Out, N, mult, cap):
        self.launch("argmax_softcap", [Logits, Out, ctypes.c_uint32(N),
                                       ctypes.c_float(mult), ctypes.c_float(cap)], 1, 256)

    def q4gemv_v2(self, W, S, O, XQ, XS, Y, M, K, XSC):
        self.launch("q4gemv_gs256_v2",
                    [W, S, O, XQ, XS, Y, ctypes.c_uint32(M), ctypes.c_uint32(K), XSC],
                    (M + 7) // 8, 256)

    def argmax_softcap2(self, Logits, Scratch, Out, N, mult, cap, G=64):
        self.launch("argmax_softcap_part", [Logits, Scratch, ctypes.c_uint32(N),
                                            ctypes.c_float(mult), ctypes.c_float(cap)], G, 256)
        self.launch("argmax_softcap_final", [Scratch, Out, ctypes.c_uint32(G)], 1, 32)

    # ---- Stage 2 prefill kernels ----------------------------------------
    def memset0(self, dst, nbytes):
        lib = _init_libcu()
        try:
            f = lib.cuMemsetD8_v2
        except AttributeError:
            f = lib.cuMemsetD8
        f.argtypes = [ctypes.c_void_p, ctypes.c_ubyte, ctypes.c_size_t]
        f.restype = ctypes.c_int
        _check(f(dst, 0, nbytes))

    def launch2(self, name, args, gx, gy, block):
        fn = self.func(name)
        holders = []
        ptrs = (ctypes.c_void_p * len(args))()
        for i, a in enumerate(args):
            holders.append(a)
            ptrs[i] = ctypes.cast(ctypes.byref(a), ctypes.c_void_p)
        lib = _init_libcu()
        _check(lib.cuLaunchKernel(fn, gx, gy, 1, block, 1, 1, 0, None, ptrs, None))

    def quant8_rows_perm(self, X, XQ, XS, XSC, T, K):
        self.launch("quant8_rows_perm", [X, XQ, XS, XSC, ctypes.c_uint32(T),
                                         ctypes.c_uint32(K)], T, 256)

    def rmsnorm_w_quant_rows(self, X, W, Tmp, XQ, XS, XSC, T, N, eps):
        self.launch("rmsnorm_w_quant_rows", [X, W, Tmp, XQ, XS, XSC, ctypes.c_uint32(T),
                                             ctypes.c_uint32(N), ctypes.c_float(eps)], T, 256)

    def embed_norm_rows(self, W, S, O, Tok, Y, T, K, eps):
        self.launch("embed_norm_rows", [W, S, O, Tok, Y, ctypes.c_uint32(T),
                                        ctypes.c_uint32(K), ctypes.c_float(eps)], T, 256)

    def qknorm_rows(self, Q, K, qh, hd, stride, qscale, eps, T):
        self.launch2("qknorm_rows", [Q, K, ctypes.c_uint32(qh), ctypes.c_uint32(hd),
                                     ctypes.c_uint32(stride), ctypes.c_float(qscale),
                                     ctypes.c_float(eps)], qh + 2, T, 32)

    def rope_rows(self, Q, K, cosT, sinT, pos0, stride, qh, hd, T):
        self.launch2("rope_rows", [Q, K, cosT, sinT, ctypes.c_uint32(pos0),
                                   ctypes.c_uint32(stride), ctypes.c_uint32(qh),
                                   ctypes.c_uint32(hd)], qh + 2, T, hd // 2)

    def kv_copy_rows(self, Ks, Vs, Kd, Vd, pos0, T, stride):
        self.launch("kv_copy_rows", [Ks, Vs, Kd, Vd, ctypes.c_uint32(pos0),
                                     ctypes.c_uint32(stride)], T, 256)

    def attn_prefill(self, Q, Kc, Vc, Out, pos0, T, qstr, hd, kvg, nkv,
                     scale, local, win, outstr):
        self.launch("attn_prefill", [Q, Kc, Vc, Out, ctypes.c_uint32(pos0),
                                     ctypes.c_uint32(T), ctypes.c_uint32(qstr),
                                     ctypes.c_uint32(hd), ctypes.c_uint32(kvg),
                                     ctypes.c_uint32(nkv), ctypes.c_float(scale),
                                     ctypes.c_uint32(1 if local else 0),
                                     ctypes.c_uint32(win), ctypes.c_uint32(outstr)], 32, hd)

    def sigmoid_mul_strided(self, A, G, O, N, T, Str):
        self.launch2("sigmoid_mul_strided", [A, G, O, ctypes.c_uint32(N),
                                             ctypes.c_uint32(T), ctypes.c_uint32(Str)],
                     (N + 255) // 256, T, 256)

    def silu_mul_split(self, G, O, N, T, Str):
        self.launch2("silu_mul_split", [G, O, ctypes.c_uint32(N),
                                        ctypes.c_uint32(T), ctypes.c_uint32(Str)],
                     (N + 255) // 256, T, 256)

    def post_add_pre_rows(self, R, Wpost, X, Wpre, H, T, N, eps_post, eps_pre):
        self.launch("post_add_pre_rows", [R, Wpost, X, Wpre, H, ctypes.c_uint32(T),
                                          ctypes.c_uint32(N), ctypes.c_float(eps_post),
                                          ctypes.c_float(eps_pre)], T, 256)

    def post_norm_add_rows(self, R, W, X, T, N, eps):
        self.launch("post_norm_add_rows", [R, W, X, ctypes.c_uint32(T),
                                           ctypes.c_uint32(N), ctypes.c_float(eps)], T, 256)

    def q4gemm(self, W, S, O, XQ2, XS, XSC, Y, M, K, Tpad, tb=16):
        self.launch2(f"q4gemm_gs256_t{tb}", [W, S, O, XQ2, XS, XSC, Y,
                                             ctypes.c_uint32(M), ctypes.c_uint32(K)],
                     (M + 7) // 8, Tpad // tb, 256)

    def attn_warp_prefill(self, Q, Kc, Vc, Out, pos0, T, qstr, outstr, hd,
                          kvg, nkv, scale, local, win):
        self.launch2("attn_warp_prefill", [Q, Kc, Vc, Out, ctypes.c_uint32(pos0),
                                           ctypes.c_uint32(T), ctypes.c_uint32(qstr),
                                           ctypes.c_uint32(outstr), ctypes.c_uint32(hd),
                                           ctypes.c_uint32(kvg), ctypes.c_uint32(nkv),
                                           ctypes.c_float(scale),
                                           ctypes.c_uint32(1 if local else 0),
                                           ctypes.c_uint32(win)],
                     (T + 3) // 4, 32, 128)

    def attn_warp_decode(self, Q, Kc, Vc, Out, pos, qstr, outstr, hd, kvg,
                         nkv, scale, local, win):
        """T=1 launch of attn_warp_prefill: 32 blocks x 1 warp (block=32)."""
        self.launch2("attn_warp_prefill", [Q, Kc, Vc, Out, ctypes.c_uint32(pos),
                                           ctypes.c_uint32(1), ctypes.c_uint32(qstr),
                                           ctypes.c_uint32(outstr), ctypes.c_uint32(hd),
                                           ctypes.c_uint32(kvg), ctypes.c_uint32(nkv),
                                           ctypes.c_float(scale),
                                           ctypes.c_uint32(1 if local else 0),
                                           ctypes.c_uint32(win)], 1, 32, 32)

    def quant8_rows(self, X, XQ, XS, XSC, T, K):
        self.launch("quant8_rows", [X, XQ, XS, XSC, ctypes.c_uint32(T),
                                    ctypes.c_uint32(K)], T, 256)

    def q4gemm_mma(self, W, S, O, XQ, XS, XSC, Y, M, K, Tpad):
        self.launch2("q4gemm_mma", [W, S, O, XQ, XS, XSC, Y,
                                    ctypes.c_uint32(M), ctypes.c_uint32(K)],
                     (M + 31) // 32, Tpad // 16, 128)

    def q4gemm_mma32(self, W, S, O, XQ, XS, XSC, Y, M, K, Tpad):
        self.launch2("q4gemm_mma32", [W, S, O, XQ, XS, XSC, Y,
                                      ctypes.c_uint32(M), ctypes.c_uint32(K)],
                     (M + 31) // 32, Tpad // 32, 128)

    def rmsnorm_w_rows(self, X, W, Y, T, N, eps):
        self.launch("rmsnorm_w_rows", [X, W, Y, ctypes.c_uint32(T), ctypes.c_uint32(N),
                                       ctypes.c_float(eps)], T, 256)

    def argmax_softcap_rows(self, Logits, Out, T, M, mult, cap):
        self.launch("argmax_softcap_rows", [Logits, Out, ctypes.c_uint32(T),
                                            ctypes.c_uint32(M), ctypes.c_float(mult),
                                            ctypes.c_float(cap)], T, 256)

    def attn_splitK(self, Q, Kc, Vc, Part, Out, pos0, T, qstr, outstr, hd,
                    kvg, nkv, nsplit, scale, local, win):
        qh = 32
        self.launch("attn_split", [Q, Kc, Vc, Part, ctypes.c_uint32(pos0),
                                   ctypes.c_uint32(T), ctypes.c_uint32(qstr),
                                   ctypes.c_uint32(qh), ctypes.c_uint32(hd),
                                   ctypes.c_uint32(kvg), ctypes.c_uint32(nkv),
                                   ctypes.c_uint32(nsplit), ctypes.c_float(scale),
                                   ctypes.c_uint32(1 if local else 0),
                                   ctypes.c_uint32(win)], T * qh * nsplit, 32)
        self.launch2("attn_split_merge", [Part, Out, ctypes.c_uint32(T),
                                          ctypes.c_uint32(qh), ctypes.c_uint32(nsplit),
                                          ctypes.c_uint32(outstr)], qh, T, 128)

    def q4gemm_mma16(self, W, S, O, XQ, XS, XSC, Y, M, K, Tpad=16, cols=128):
        """T=16 token tile INT8 MMA GEMM (fractional_q4 x INT8 canonical)."""
        self.launch2(f"q4gemm_mma16_c{cols}",
                     [W, S, O, XQ, XS, XSC, Y,
                      ctypes.c_uint32(M), ctypes.c_uint32(K)],
                     (M + cols - 1) // cols, 1, 256)

    # ---- Stage 4 DFlash-2 drafter kernels --------------------------------
    def w4a16_mma16(self, W, S, O, X, Y, M, K, cols=128):
        self.launch2(f"w4a16_mma16_c{cols}",
                     [W, S, O, X, Y, ctypes.c_uint32(M), ctypes.c_uint32(K)],
                     (M + cols - 1) // cols, 1, 256)

    def dense_bf16_m16(self, W, X, Y, M, K):
        self.launch2("dense_bf16_m16",
                     [W, X, Y, ctypes.c_uint32(M), ctypes.c_uint32(K)],
                     (M + 7) // 8, 1, 256)

    def rmsnorm_bf16_rows(self, X, W, Y, T, N, eps):
        self.launch2("rmsnorm_bf16_rows",
                     [X, W, Y, ctypes.c_uint32(T), ctypes.c_uint32(N),
                      ctypes.c_float(eps)], T, 1, 256)

    def embed_raw16(self, W, S, O, Ids, Y, K):
        self.launch2("embed_raw16",
                     [W, S, O, Ids, Y, ctypes.c_uint32(K)], 16, 1, 256)

    def dconv16(self, X, Delta, Base, Out, Res, Side):
        self.launch2("dconv16",
                     [X, Delta, Base, Out, Res, ctypes.c_uint32(Side)],
                     (6656 + 255) // 256, 16, 256)

    def draft_qk_rope16(self, QKV, QN, KN, Cos, Sin, Pos0, Eps):
        self.launch2("draft_qk_rope16",
                     [QKV, QN, KN, Cos, Sin, ctypes.c_uint32(Pos0),
                      ctypes.c_float(Eps)], 40, 16, 32)

    def draft_ctx_kv(self, KV, KN, Cos, Sin, Kc, Vc, PosStart, NRows, Win, Eps):
        self.launch2("draft_ctx_kv",
                     [KV, KN, Cos, Sin, Kc, Vc, ctypes.c_uint32(PosStart),
                      ctypes.c_uint32(NRows), ctypes.c_uint32(Win),
                      ctypes.c_float(Eps)], 8, NRows, 32)

    def draft_attn16(self, QKV, Kc, Vc, Out, Pos0, Win):
        self.launch2("draft_attn16",
                     [QKV, Kc, Vc, Out, ctypes.c_uint32(Pos0),
                      ctypes.c_uint32(Win)], 32, 16, 32)

    def swiglu16(self, Gu, Out):
        self.launch2("swiglu16", [Gu, Out], (19968 + 255) // 256, 16, 256)

    def draft_top16(self, Logits, Scores, Ids, Vocab):
        self.launch2("draft_top16",
                     [Logits, Scores, Ids, ctypes.c_uint32(Vocab)], 15, 1, 256)

    def selector_pairs(self, Pred, Succ, Gate, CandScores, CandIds, Scores, Anchor):
        self.launch2("selector_pairs",
                     [Pred, Succ, Gate, CandScores, CandIds, Scores,
                      ctypes.c_uint32(Anchor)], 32, 15, 256)

    def selector_choose(self, Scores, CandScores, CandIds, Out, Anchor):
        self.launch("selector_choose",
                    [Scores, CandScores, CandIds, Out, ctypes.c_uint32(Anchor)], 1, 1)

    def capture_taps(self, X, Dst, T, Tap, Pos0, Row0, MaxRows):
        self.launch2("capture_taps",
                     [X, Dst, ctypes.c_uint32(T), ctypes.c_uint32(Tap),
                      ctypes.c_int32(Pos0), ctypes.c_int32(Row0),
                      ctypes.c_uint32(MaxRows)], T, 1, 256)

    def round_bf16_rows(self, X, T, N):
        self.launch2("round_bf16_rows",
                     [X, ctypes.c_uint32(T), ctypes.c_uint32(N)], T, 1, 256)

    # ---- Stage 4 fused target verify/prefill kernels ---------------------
    def rmsnorm_w_quant_rows_canon(self, X, W, XQ, XS, XSC, T, N, eps):
        self.launch2("rmsnorm_w_quant_rows_canon",
                     [X, W, XQ, XS, XSC, ctypes.c_uint32(T), ctypes.c_uint32(N),
                      ctypes.c_float(eps)], T, 1, 256)

    def post_add_pre_quant_rows(self, R, Wpost, X, Wpre, Tmp, XQ, XS, XSC,
                                T, N, eps_post, eps_pre):
        self.launch2("post_add_pre_quant_rows",
                     [R, Wpost, X, Wpre, Tmp, XQ, XS, XSC,
                      ctypes.c_uint32(T), ctypes.c_uint32(N),
                      ctypes.c_float(eps_post), ctypes.c_float(eps_pre)], T, 1, 256)

    def sigmoid_mul_quant_strided(self, A, G, XQ, XS, XSC, T, Str):
        self.launch2("sigmoid_mul_quant_strided",
                     [A, G, XQ, XS, XSC, ctypes.c_uint32(T), ctypes.c_uint32(Str)],
                     T, 1, 256)

    def silu_mul_quant_split(self, Gu, Tmp, XQ, XS, XSC, N, T, Str):
        self.launch2("silu_mul_quant_split",
                     [Gu, Tmp, XQ, XS, XSC, ctypes.c_uint32(T),
                      ctypes.c_uint32(N), ctypes.c_uint32(Str)], T, 1, 1024)

    def qknorm_rope_kv_rows(self, Q, K, V, Kc, Vc, Cos, Sin, pos0, T, stride,
                            qh, nkv, qscale, eps, local):
        self.launch2("qknorm_rope_kv_rows",
                     [Q, K, V, Kc, Vc, Cos, Sin, ctypes.c_uint32(pos0),
                      ctypes.c_uint32(T), ctypes.c_uint32(stride),
                      ctypes.c_uint32(qh), ctypes.c_uint32(nkv),
                      ctypes.c_float(qscale), ctypes.c_float(eps),
                      ctypes.c_uint32(1 if local else 0)],
                     qh + nkv, T, 32)

    def q4gemm_mma16_bf16(self, W, S, O, XQ, XS, XSC, Y, M, K, cols=128):
        self.launch2(f"q4gemm_mma16_bf16_c{cols}",
                     [W, S, O, XQ, XS, XSC, Y,
                      ctypes.c_uint32(M), ctypes.c_uint32(K)],
                     (M + cols - 1) // cols, 1, 256)

    def quant8_rows_bf16(self, X, XQ, XS, XSC, T, N):
        self.launch2("quant8_rows_bf16",
                     [X, XQ, XS, XSC, ctypes.c_uint32(T), ctypes.c_uint32(N)],
                     T, 1, 256)

    def dense_bf16_mma16(self, W, X, Y, M, K):
        self.launch2("dm_32_256", [W, X, Y, ctypes.c_uint32(M), ctypes.c_uint32(K)],
                     (M + 31) // 32, 1, 128)

    def draft_top16_fast(self, Logits, SScores, SIds, OScores, OIds, Vocab, Splits=8):
        chunk = (Vocab + Splits - 1) // Splits
        self.launch2("draft_top16_split",
                     [Logits, SScores, SIds, ctypes.c_uint32(Vocab),
                      ctypes.c_uint32(chunk)], 15, Splits, 256)
        self.launch2("draft_top16_merge",
                     [SScores, SIds, OScores, OIds, ctypes.c_uint32(Splits)],
                     15, 1, 32)

    def q4gemm_mma16_sk(self, W, S, O, XQ, XS, XSC, Part, Y, M, K, nsplit=2, cols=128):
        self.launch2(f"q4gemm_mma16_sk{cols}",
                     [W, S, O, XQ, XS, XSC, Part, ctypes.c_uint32(M),
                      ctypes.c_uint32(K), ctypes.c_uint32(nsplit)],
                     (M + cols - 1) // cols, nsplit, 256)
        self.launch2("gemm_split_reduce",
                     [Part, Y, XSC, ctypes.c_uint32(M), ctypes.c_uint32(nsplit)],
                     (M + 255) // 256, 16, 256)

    def q4gemm_mma16_sk_bf16(self, W, S, O, XQ, XS, XSC, Part, Y, M, K,
                             nsplit=2, cols=128):
        self.launch2(f"q4gemm_mma16_sk_bf16{cols}",
                     [W, S, O, XQ, XS, XSC, Part, ctypes.c_uint32(M),
                      ctypes.c_uint32(K), ctypes.c_uint32(nsplit)],
                     (M + cols - 1) // cols, nsplit, 256)
        self.launch2("gemm_split_reduce_bf16",
                     [Part, Y, XSC, ctypes.c_uint32(M), ctypes.c_uint32(nsplit)],
                     (M + 255) // 256, 16, 256)

    def post_add_pre_quant_part3(self, Part, XSC, Wpost, X, Wpre, Tmp,
                                 XQ, XS, T, N, eps_post, eps_pre):
        self.launch2("post_add_pre_quant_part3",
                     [Part, XSC, Wpost, X, Wpre, Tmp, XQ, XS,
                      ctypes.c_uint32(T), ctypes.c_uint32(N),
                      ctypes.c_float(eps_post), ctypes.c_float(eps_pre)],
                     T, 1, 256)

    def q4gemm_mma16_sk_raw(self, W, S, O, XQ, XS, XSC, Part, M, K,
                            nsplit=3, cols=128):
        self.launch2(f"q4gemm_mma16_sk{cols}",
                     [W, S, O, XQ, XS, XSC, Part, ctypes.c_uint32(M),
                      ctypes.c_uint32(K), ctypes.c_uint32(nsplit)],
                     (M + cols - 1) // cols, nsplit, 256)

    def gemm_split_reduce(self, Part, Y, XSC, M, nsplit=3):
        self.launch2("gemm_split_reduce",
                     [Part, Y, XSC, ctypes.c_uint32(M), ctypes.c_uint32(nsplit)],
                     (M + 255) // 256, 16, 256)
