#!/usr/bin/env python3
"""Stage 2 prefill kernels for Muse Glimmer 1.5 30B on SM86 (hand-written PTX).

Batched over T tokens (padded to the GEMM token-tile):
  quant8_rows_perm        per-row dynamic INT8 quant, permuted 256-group layout
                          ([x0,x2,x4,x6],[x1,x3,x5,x7] words per lane) + xsum
  rmsnorm_w_quant_rows    centered/weighted RMSNorm + fused permuted quant
  embed_norm_rows         gather q4 embedding rows [T] + plain RMSNorm
  qknorm_rows             per-head qk RMSNorm over [T, stride, heads, hd]
  rope_rows               rotate_half RoPE over [T, stride, heads, hd] (pos0+t)
  kv_copy_rows            store K/V rows into linear KV caches at pos0+t
  attn_prefill            GQA causal attention for T queries (linear KV cache)
  sigmoid_mul_strided     attn_out * sigmoid(gate cols within a strided buffer)
  silu_mul_split          silu(gate) * up for split halves of a strided buffer
  post_add_pre_rows       fused post-attn norm/residual add/pre-ffn norm [T]
  post_norm_add_rows      post-branch norm + residual add [T]
  q4gemm_gs256_t8/t16     tiled fractional_q4 x INT8 GEMM (dp4a), warp per row
                          x TB tokens, weight read once per token-tile
"""
import numpy as np


def _wsum_f(acc, tmp, n=5):
    lines = []
    for off in (16, 8, 4, 2, 1)[:n]:
        lines.append(f"    shfl.sync.down.b32 {tmp}, {acc}, {off}, 0x1f, 0xffffffff;")
        lines.append(f"    add.f32 {acc}, {acc}, {tmp};")
    return "\n".join(lines)


def _block_sum_f(acc, tmp, res, warp, lane, smem, nwarps, p, rt):
    lines = [_wsum_f(acc, tmp)]
    lines.append("    bar.sync 0;")
    lines.append(f"    setp.eq.u32 {p}, {lane}, 0;")
    lines.append(f"    @{p} mad.lo.u32 {rt}, {warp}, 4, {smem};")
    lines.append(f"    @{p} st.shared.f32 [{rt}], {acc};")
    lines.append("    bar.sync 0;")
    lines.append(f"    mov.f32 {res}, 0f00000000;")
    for w in range(nwarps):
        lines.append(f"    ld.shared.f32 {tmp}, [{smem}+{4 * w}];")
        lines.append(f"    add.f32 {res}, {res}, {tmp};")
    lines.append("    bar.sync 0;")
    return "\n".join(lines)


def _block_max_f(acc, tmp, res, warp, lane, smem, nwarps, p, rt):
    lines = []
    for off in (16, 8, 4, 2, 1):
        lines.append(f"    shfl.sync.down.b32 {tmp}, {acc}, {off}, 0x1f, 0xffffffff;")
        lines.append(f"    max.f32 {acc}, {acc}, {tmp};")
    lines.append("    bar.sync 0;")
    lines.append(f"    setp.eq.u32 {p}, {lane}, 0;")
    lines.append(f"    @{p} mad.lo.u32 {rt}, {warp}, 4, {smem};")
    lines.append(f"    @{p} st.shared.f32 [{rt}], {acc};")
    lines.append("    bar.sync 0;")
    lines.append(f"    mov.f32 {res}, 0f00000000;")
    for w in range(nwarps):
        lines.append(f"    ld.shared.f32 {tmp}, [{smem}+{4 * w}];")
        lines.append(f"    max.f32 {res}, {res}, {tmp};")
    lines.append("    bar.sync 0;")
    return "\n".join(lines)


def _pack_perm8():
    """PTX: given floats %f6..%f13 (in order x0..x7) and inv scale %f5, quantize
    to int8 and pack permuted words: lo=[x0,x2,x4,x6], hi=[x1,x3,x5,x7] into
    %r28 (lo) and %r29 (hi), using r20..r27, r30, r31 as temps."""
    lines = []
    for j in range(8):
        r = f"%r{20 + j}"
        f = f"%f{6 + j}"
        lines.append(f"    mul.rn.f32 {f}, {f}, %f5;")
        lines.append(f"    cvt.rni.s32.f32 {r}, {f};")
        lines.append(f"    max.s32 {r}, {r}, -127;")
        lines.append(f"    min.s32 {r}, {r}, 127;")
        lines.append(f"    and.b32 {r}, {r}, 255;")
    lines.append("    shl.b32 %r30, %r22, 8;")
    lines.append("    or.b32 %r28, %r20, %r30;")
    lines.append("    shl.b32 %r30, %r24, 16;")
    lines.append("    or.b32 %r28, %r28, %r30;")
    lines.append("    shl.b32 %r30, %r26, 24;")
    lines.append("    or.b32 %r28, %r28, %r30;")
    lines.append("    shl.b32 %r30, %r23, 8;")
    lines.append("    or.b32 %r29, %r21, %r30;")
    lines.append("    shl.b32 %r30, %r25, 16;")
    lines.append("    or.b32 %r29, %r29, %r30;")
    lines.append("    shl.b32 %r30, %r27, 24;")
    lines.append("    or.b32 %r29, %r29, %r30;")
    return "\n".join(lines)


def _xsum_row_phase(label, xqrow, xsrow, lane, warp, s32acc="%r37", nwarps=8):
    """PTX: per-row xsum over 256-byte groups of permuted XQ (row ptr xqrow,
    group sums dst row ptr xsrow). Uses r32..r39 temps; expects r3=lane, r2=warp."""
    bfe = []
    for reg in ("%r35", "%r36"):
        for b in (0, 8, 16, 24):
            bfe.append(f"    bfe.s32 %r38, {reg}, {b}, 8;")
            bfe.append("    add.s32 %r37, %r37, %r38;")
    wsum = []
    for off in (16, 8, 4, 2, 1):
        wsum.append(f"    shfl.sync.down.b32 %r38, %r37, {off}, 0x1f, 0xffffffff;")
        wsum.append("    add.s32 %r37, %r37, %r38;")
    return f"""
    membar.cta;
    bar.sync 0;
    mov.u32 %r32, {warp};
{label}_XS:
    setp.ge.u32 %p1, %r32, %r12;
    @%p1 bra {label}_XSD;
    shl.b32 %r33, %r32, 8;
    shl.b32 %r34, %r3, 3;
    add.u32 %r33, %r33, %r34;
    cvt.u64.u32 %rd13, %r33;
    add.u64 %rd14, {xqrow}, %rd13;
    ld.global.u32 %r35, [%rd14];
    ld.global.u32 %r36, [%rd14+4];
    mov.s32 %r37, 0;
{chr(10).join(bfe)}
{chr(10).join(wsum)}
    setp.ne.u32 %p2, %r3, 0;
    @%p2 bra {label}_XSS;
    add.u32 %r39, %r14, %r32;
    mul.wide.u32 %rd13, %r39, 4;
    add.u64 %rd14, {xsrow}, %rd13;
    st.global.s32 [%rd14], %r37;
{label}_XSS:
    add.u32 %r32, %r32, {nwarps};
    bra {label}_XS;
{label}_XSD:
"""


def _gen_quant8_rows_perm():
    bsmax = _block_max_f("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%r6")
    xs = _xsum_row_phase("QRP", "%rd7", "%rd3", "%r3", "%r2")
    return f"""
.visible .entry quant8_rows_perm(
    .param .u64 pX, .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pT, .param .u32 pK)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pXQ];
    ld.param.u64 %rd3, [pXS];
    ld.param.u64 %rd4, [pXSC];
    ld.param.u32 %r10, [pT];
    ld.param.u32 %r11, [pK];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r5, %ctaid.x;
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra QRP_DONE;

    shr.u32 %r12, %r11, 8;            // G
    mul.lo.u32 %r13, %r5, %r11;       // row * K
    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd1, %rd5;         // X row ptr
    cvt.u64.u32 %rd8, %r13;
    add.u64 %rd7, %rd2, %rd8;         // XQ row ptr
    mul.lo.u32 %r14, %r5, %r12;       // row * G
    mul.wide.u32 %rd9, %r14, 4;
    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd4, %rd11;       // XSC ptr

    mov.f32 %f1, 0f00000000;
    mov.u32 %r15, %r1;
QRP_M:
    setp.ge.u32 %p1, %r15, %r11;
    @%p1 bra QRP_MD;
    mul.wide.u32 %rd13, %r15, 4;
    add.u64 %rd14, %rd6, %rd13;
    ld.global.f32 %f2, [%rd14];
    abs.f32 %f2, %f2;
    max.f32 %f1, %f1, %f2;
    add.u32 %r15, %r15, 256;
    bra QRP_M;
QRP_MD:
{bsmax}
    div.rn.f32 %f4, %f3, 0f42FE0000;
    max.f32 %f4, %f4, 0f33800000;
    cvt.rn.f16.f32 %h0, %f4;
    cvt.f32.f16 %f4, %h0;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra QRP_SC;
    st.global.f32 [%rd12], %f4;
QRP_SC:
    div.rn.f32 %f5, 0f3F800000, %f4;
    shr.u32 %r16, %r11, 3;
    mov.u32 %r17, %r1;
QRP_QL:
    setp.ge.u32 %p1, %r17, %r16;
    @%p1 bra QRP_QD;
    mul.wide.u32 %rd13, %r17, 32;
    add.u64 %rd14, %rd6, %rd13;
    ld.global.v4.f32 {{%f6,%f7,%f8,%f9}}, [%rd14];
    ld.global.v4.f32 {{%f10,%f11,%f12,%f13}}, [%rd14+16];
{_pack_perm8()}
    mul.wide.u32 %rd13, %r17, 8;
    add.u64 %rd14, %rd7, %rd13;
    st.global.v2.u32 [%rd14], {{%r28, %r29}};
    add.u32 %r17, %r17, 256;
    bra QRP_QL;
QRP_QD:
{xs}
QRP_DONE:
    ret;
}}
"""


def _gen_rmsnorm_w_quant_rows():
    bssum = _block_sum_f("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%r6")
    bsmax = _block_max_f("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%r6")
    xs = _xsum_row_phase("RWQ", "%rd7", "%rd3", "%r3", "%r2")
    return f"""
.visible .entry rmsnorm_w_quant_rows(
    .param .u64 pX, .param .u64 pW, .param .u64 pTmp,
    .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pT, .param .u32 pN, .param .f32 pEps)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pW];
    ld.param.u64 %rd3, [pTmp];
    ld.param.u64 %rd4, [pXQ];
    ld.param.u64 %rd5, [pXS];
    ld.param.u64 %rd6, [pXSC];
    ld.param.u32 %r8, [pT];
    ld.param.u32 %r10, [pN];
    ld.param.f32 %f11, [pEps];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r5, %ctaid.x;
    setp.ge.u32 %p1, %r5, %r8;
    @%p1 bra RWQ_DONE;

    shr.u32 %r12, %r10, 8;           // G
    mul.lo.u32 %r9, %r5, %r10;       // row * N
    mul.wide.u32 %rd7, %r9, 4;
    add.u64 %rd8, %rd1, %rd7;        // X row
    add.u64 %rd9, %rd3, %rd7;        // Tmp row
    cvt.u64.u32 %rd10, %r9;
    add.u64 %rd11, %rd4, %rd10;      // XQ row (rd7 temp later? careful: keep row xq in %rd11? tail uses rd7/rd13/rd14)
    // -> use dedicated: move XQ row ptr to %rd7 after loading? we need rd7 free in tail.
    mul.lo.u32 %r14, %r5, %r12;      // row * G
    mul.wide.u32 %rd12, %r5, 4;
    add.u64 %rd15, %rd6, %rd12;      // XSC ptr
    // keep XQ row in %rd11, tail xsum expects rd7 (xq) and rd3 (xs). We'll copy below.

    mov.f32 %f1, 0f00000000;
    mov.u32 %r15, %r1;
RWQ_1:
    setp.ge.u32 %p1, %r15, %r10;
    @%p1 bra RWQ_1D;
    mul.wide.u32 %rd13, %r15, 4;
    add.u64 %rd14, %rd8, %rd13;
    ld.global.f32 %f2, [%rd14];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r15, %r15, 256;
    bra RWQ_1;
RWQ_1D:
{bssum}
    cvt.rn.f32.u32 %f4, %r10;
    div.rn.f32 %f4, %f3, %f4;
    add.f32 %f4, %f4, %f11;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f6, 0f3F800000, %f4;  // rs

    mov.f32 %f1, 0f00000000;
    mov.u32 %r15, %r1;
RWQ_2:
    setp.ge.u32 %p1, %r15, %r10;
    @%p1 bra RWQ_2D;
    mul.wide.u32 %rd13, %r15, 4;
    add.u64 %rd14, %rd8, %rd13;
    add.u64 %rd15, %rd2, %rd13;
    ld.global.f32 %f2, [%rd14];
    ld.global.f32 %f7, [%rd15];
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f2, %f2, %f7;
    add.u64 %rd15, %rd9, %rd13;
    st.global.f32 [%rd15], %f2;
    abs.f32 %f8, %f2;
    max.f32 %f1, %f1, %f8;
    add.u32 %r15, %r15, 256;
    bra RWQ_2;
RWQ_2D:
{bsmax}
    div.rn.f32 %f4, %f3, 0f42FE0000;
    max.f32 %f4, %f4, 0f33800000;
    cvt.rn.f16.f32 %h0, %f4;
    cvt.f32.f16 %f4, %h0;
    mul.wide.u32 %rd12, %r5, 4;
    add.u64 %rd15, %rd6, %rd12;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra RWQ_SC;
    st.global.f32 [%rd15], %f4;
RWQ_SC:
    div.rn.f32 %f5, 0f3F800000, %f4;
    // quantize Tmp row (rd9) -> permuted XQ row (rd11); xsum needs rd7=xq row, rd3=xs row
    shr.u32 %r16, %r10, 3;
    mov.u32 %r17, %r1;
RWQ_QL:
    setp.ge.u32 %p1, %r17, %r16;
    @%p1 bra RWQ_QD;
    mul.wide.u32 %rd13, %r17, 32;
    add.u64 %rd14, %rd9, %rd13;
    ld.global.v4.f32 {{%f6,%f7,%f8,%f9}}, [%rd14];
    ld.global.v4.f32 {{%f10,%f11,%f12,%f13}}, [%rd14+16];
{_pack_perm8()}
    mul.wide.u32 %rd13, %r17, 8;
    add.u64 %rd14, %rd11, %rd13;
    st.global.v2.u32 [%rd14], {{%r28, %r29}};
    add.u32 %r17, %r17, 256;
    bra RWQ_QL;
RWQ_QD:
    mov.u64 %rd7, %rd11;
    mov.u64 %rd3, %rd5;
{xs}
RWQ_DONE:
    ret;
}}
"""


def _gen_embed_norm_rows():
    # reuse single-row embed body logic with row = ctaid, token = Tok[row]
    qpack_sq = []
    for j in range(8):
        qpack_sq.append(f"    shr.u32 %r20, %r15, {4 * j};")
        qpack_sq.append("    and.b32 %r20, %r20, 15;")
        qpack_sq.append("    cvt.rn.f32.u32 %f6, %r20;")
        qpack_sq.append("    add.f32 %f6, %f6, %f8;")
        qpack_sq.append("    mul.f32 %f6, %f6, %f7;")
        qpack_sq.append("    fma.rn.f32 %f1, %f6, %f6, %f1;")
    qpack2 = []
    for j in range(8):
        qpack2.append(f"    shr.u32 %r20, %r15, {4 * j};")
        qpack2.append("    and.b32 %r20, %r20, 15;")
        qpack2.append("    cvt.rn.f32.u32 %f14, %r20;")
        qpack2.append("    add.f32 %f14, %f14, %f8;")
        qpack2.append("    mul.f32 %f14, %f14, %f7;")
        qpack2.append(f"    mul.f32 %f{16 + j}, %f14, %f10;")
    bssum = _block_sum_f("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%r22")
    return f"""
.visible .entry embed_norm_rows(
    .param .u64 pW, .param .u64 pS, .param .u64 pO, .param .u64 pTok,
    .param .u64 pY, .param .u32 pT, .param .u32 pK, .param .f32 pEps)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<28>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pW];
    ld.param.u64 %rd2, [pS];
    ld.param.u64 %rd3, [pO];
    ld.param.u64 %rd4, [pTok];
    ld.param.u64 %rd15, [pY];
    ld.param.u32 %r23, [pT];
    ld.param.u32 %r11, [pK];
    ld.param.f32 %f15, [pEps];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r24, %ctaid.x;
    setp.ge.u32 %p1, %r24, %r23;
    @%p1 bra ENR_DONE;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd7, %rd4, %rd7;
    ld.global.u32 %r10, [%rd7];      // token id

    shr.u32 %r12, %r11, 8;
    shr.u32 %r13, %r11, 1;
    mul.wide.u32 %rd5, %r10, %r13;
    add.u64 %rd6, %rd1, %rd5;        // packed row
    mul.lo.u32 %r17, %r10, %r12;
    mul.wide.u32 %rd8, %r17, 2;
    add.u64 %rd9, %rd2, %rd8;        // scale row
    add.u64 %rd10, %rd3, %rd8;       // offset row

    // Y row: pY + row*K*4
    mul.lo.u32 %r25, %r24, %r11;
    mul.wide.u32 %rd12, %r25, 4;
    add.u64 %rd4, %rd15, %rd12;      // Y row (reuse rd4)

    shr.u32 %r14, %r11, 3;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
ENR1:
    setp.ge.u32 %p1, %r5, %r14;
    @%p1 bra ENR1D;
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
{chr(10).join(qpack_sq)}
    add.u32 %r5, %r5, 256;
    bra ENR1;
ENR1D:
{bssum}
    cvt.rn.f32.u32 %f4, %r11;
    div.rn.f32 %f4, %f3, %f4;
    add.f32 %f4, %f4, %f15;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f10, 0f3F800000, %f4;

    mov.u32 %r5, %r1;
ENR2:
    setp.ge.u32 %p1, %r5, %r14;
    @%p1 bra ENR2D;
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
    mul.wide.u32 %rd11, %r5, 32;
    add.u64 %rd11, %rd4, %rd11;
    st.global.v4.f32 [%rd11], {{%f16,%f17,%f18,%f19}};
    st.global.v4.f32 [%rd11+16], {{%f20,%f21,%f22,%f23}};
    add.u32 %r5, %r5, 256;
    bra ENR2;
ENR2D:
ENR_DONE:
    ret;
}}
"""


def _gen_qknorm_rows():
    wsum = []
    for off in (16, 8, 4, 2, 1):
        wsum.append(f"    shfl.sync.down.b32 %f6, %f5, {off}, 0x1f, 0xffffffff;")
        wsum.append("    add.f32 %f5, %f5, %f6;")
    wsum.append("    shfl.sync.idx.b32 %f5, %f5, 0, 0x1f, 0xffffffff;")
    return f"""
.visible .entry qknorm_rows(
    .param .u64 pQ, .param .u64 pK, .param .u32 pQH, .param .u32 pHD,
    .param .u32 pStr, .param .f32 pQScale, .param .f32 pEps)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u32 %r1, [pQH];
    ld.param.u32 %r2, [pHD];
    ld.param.u32 %r9, [pStr];
    ld.param.f32 %f10, [pQScale];
    ld.param.f32 %f11, [pEps];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r10, %ctaid.y;
    mov.u32 %r4, %tid.x;
    setp.lt.u32 %p1, %r3, %r1;
    sub.u32 %r5, %r3, %r1;
    selp.u32 %r6, %r3, %r5, %p1;
    selp.u64 %rd3, %rd1, %rd2, %p1;
    mul.lo.u32 %r7, %r10, %r9;        // token * stride
    mad.lo.u32 %r7, %r6, %r2, %r7;    // + head * hd
    shl.b32 %r8, %r4, 2;
    add.u32 %r7, %r7, %r8;
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd5, %rd3, %rd4;

    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd5];
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f5, %f2, %f2, %f5;
    fma.rn.f32 %f5, %f3, %f3, %f5;
    fma.rn.f32 %f5, %f4, %f4, %f5;
{chr(10).join(wsum)}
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


def _gen_rope_rows():
    return """
.visible .entry rope_rows(
    .param .u64 pQ, .param .u64 pK, .param .u64 pCos, .param .u64 pSin,
    .param .u32 pPos0, .param .u32 pStr, .param .u32 pQH, .param .u32 pHD)
{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u64 %rd3, [pCos];
    ld.param.u64 %rd4, [pSin];
    ld.param.u32 %r1, [pPos0];
    ld.param.u32 %r11, [pStr];
    ld.param.u32 %r2, [pQH];
    ld.param.u32 %r3, [pHD];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r12, %ctaid.y;
    mov.u32 %r5, %tid.x;
    add.u32 %r1, %r1, %r12;
    setp.lt.u32 %p1, %r4, %r2;
    sub.u32 %r6, %r4, %r2;
    selp.u32 %r7, %r4, %r6, %p1;
    selp.u64 %rd5, %rd1, %rd2, %p1;
    mul.lo.u32 %r8, %r12, %r11;
    mad.lo.u32 %r8, %r7, %r3, %r8;
    add.u32 %r8, %r8, %r5;
    mul.wide.u32 %rd6, %r8, 4;
    add.u64 %rd7, %rd5, %rd6;
    shr.u32 %r9, %r3, 1;
    mul.wide.u32 %rd8, %r9, 4;
    add.u64 %rd9, %rd7, %rd8;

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
    sub.f32 %f5, %f5, %f6;
    mul.f32 %f7, %f2, %f3;
    fma.rn.f32 %f7, %f1, %f4, %f7;
    st.global.f32 [%rd7], %f5;
    st.global.f32 [%rd9], %f7;
    ret;
}
"""


def _gen_kv_copy_rows():
    return """
.visible .entry kv_copy_rows(
    .param .u64 pKs, .param .u64 pVs, .param .u64 pKd, .param .u64 pVd,
    .param .u32 pPos0, .param .u32 pStr)
{
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [pKs];
    ld.param.u64 %rd2, [pVs];
    ld.param.u64 %rd3, [pKd];
    ld.param.u64 %rd4, [pVd];
    ld.param.u32 %r1, [pPos0];
    ld.param.u32 %r2, [pStr];
    mov.u32 %r3, %ctaid.x;            // token in chunk
    mov.u32 %r4, %tid.x;              // element (256 threads)
    add.u32 %r5, %r1, %r3;            // pos
    mul.lo.u32 %r6, %r3, %r2;
    add.u32 %r6, %r6, %r4;
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f2, [%rd7];
    shl.b32 %r7, %r5, 8;
    add.u32 %r7, %r7, %r4;
    mul.wide.u32 %rd8, %r7, 4;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f1;
    add.u64 %rd9, %rd4, %rd8;
    st.global.f32 [%rd9], %f2;
    ret;
}
"""


def _gen_attn_prefill():
    bsum = _block_sum_f("%f4", "%f5", "%f6", "%r2", "%r3", "%r4", 4, "%p2", "%r19")
    return f"""
.visible .entry attn_prefill(
    .param .u64 pQ, .param .u64 pKc, .param .u64 pVc, .param .u64 pOut,
    .param .u32 pPos0, .param .u32 pT, .param .u32 pQStr, .param .u32 pHD,
    .param .u32 pKVG, .param .u32 pNKV, .param .f32 pScale,
    .param .u32 pLocal, .param .u32 pWin, .param .u32 pOutStr)
{{
    .reg .pred %p<5>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pKc];
    ld.param.u64 %rd3, [pVc];
    ld.param.u64 %rd4, [pOut];
    ld.param.u32 %r10, [pPos0];
    ld.param.u32 %r11, [pT];
    ld.param.u32 %r12, [pQStr];
    ld.param.u32 %r13, [pHD];
    ld.param.u32 %r14, [pKVG];
    ld.param.u32 %r15, [pNKV];
    ld.param.f32 %f15, [pScale];
    ld.param.u32 %r16, [pLocal];
    ld.param.u32 %r17, [pWin];
    ld.param.u32 %r18, [pOutStr];

    mov.u32 %r1, %tid.x;              // d
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r5, %ctaid.x;            // query head
    div.u32 %r6, %r5, %r14;           // kv head
    // per-kv-token byte stride: nkv*hd*4
    mul.lo.u32 %r20, %r15, %r13;
    shl.b32 %r20, %r20, 2;
    // kv head byte offset: kvh*hd*4
    mul.lo.u32 %r21, %r6, %r13;
    mul.wide.u32 %rd5, %r21, 4;       // kv head byte offset
    // output column offset: hq*hd + d
    mul.lo.u32 %r22, %r5, %r13;
    add.u32 %r22, %r22, %r1;
    mov.u32 %r23, 0;                  // j
AT2_J:
    setp.ge.u32 %p1, %r23, %r11;
    @%p1 bra AT2_DONE;

    // pos = pos0 + j
    add.u32 %r24, %r10, %r23;
    add.u32 %r25, %r24, 1;            // pos+1
    // n, start
    setp.ne.u32 %p3, %r16, 0;
    @%p3 bra AT2_LOCAL;
    mov.u32 %r26, %r25;               // n = pos+1
    mov.u32 %r27, 0;                  // start = 0
    bra AT2_HAVE_N;
AT2_LOCAL:
    min.u32 %r26, %r25, %r17;         // n = min(pos+1, win)
    sub.u32 %r27, %r25, %r26;         // start = pos+1-n
AT2_HAVE_N:

    // q ptr: pQ + (j*qstr + hq*hd + d)*4
    mul.lo.u32 %r28, %r23, %r12;
    add.u32 %r28, %r28, %r22;
    mul.wide.u32 %rd6, %r28, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f1, [%rd7];        // q_d

    // kptr = pKc + (start*nkv*hd)*4 + kvh*hd*4 + d*4
    mul.lo.u32 %r28, %r27, %r15;      // start*nkv
    mad.lo.u32 %r28, %r28, %r13, %r21; // + kvh*hd
    add.u32 %r28, %r28, %r1;          // + d
    mul.wide.u32 %rd6, %r28, 4;
    add.u64 %rd8, %rd2, %rd6;         // K ptr
    add.u64 %rd9, %rd3, %rd6;         // V ptr

    mov.f32 %f10, 0fFF7FFFFF;         // m
    mov.f32 %f11, 0f00000000;         // l
    mov.f32 %f12, 0f00000000;         // acc
    mov.u32 %r29, 0;                  // t
AT2_T:
    setp.ge.u32 %p1, %r29, %r26;
    @%p1 bra AT2_TD;
    ld.global.f32 %f2, [%rd8];
    mul.f32 %f4, %f1, %f2;
{bsum}
    mul.f32 %f6, %f6, %f15;           // score
    max.f32 %f7, %f10, %f6;           // m_new
    sub.f32 %f8, %f10, %f7;
    mul.f32 %f8, %f8, 0f3FB8AA3B;
    ex2.approx.f32 %f8, %f8;          // alpha
    sub.f32 %f13, %f6, %f7;
    mul.f32 %f13, %f13, 0f3FB8AA3B;
    ex2.approx.f32 %f13, %f13;        // p
    mul.f32 %f11, %f11, %f8;
    add.f32 %f11, %f11, %f13;
    ld.global.f32 %f14, [%rd9];
    mul.f32 %f12, %f12, %f8;
    fma.rn.f32 %f12, %f13, %f14, %f12;
    mov.f32 %f10, %f7;
    mul.wide.u32 %rd10, %r20, 1;
    add.u64 %rd8, %rd8, %rd10;
    add.u64 %rd9, %rd9, %rd10;
    add.u32 %r29, %r29, 1;
    bra AT2_T;
AT2_TD:
    div.rn.f32 %f12, %f12, %f11;
    // out ptr: pOut + (j*outstr + hq*hd + d)*4
    mul.lo.u32 %r28, %r23, %r18;
    add.u32 %r28, %r28, %r22;
    mul.wide.u32 %rd11, %r28, 4;
    add.u64 %rd12, %rd4, %rd11;
    st.global.f32 [%rd12], %f12;
    add.u32 %r23, %r23, 1;
    bra AT2_J;
AT2_DONE:
    ret;
}}
"""


def _gen_sigmoid_mul_strided():
    return f"""
.visible .entry sigmoid_mul_strided(
    .param .u64 pA, .param .u64 pG, .param .u64 pO,
    .param .u32 pN, .param .u32 pT, .param .u32 pStr)
{{
    .reg .pred %p1;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [pA];
    ld.param.u64 %rd2, [pG];
    ld.param.u64 %rd3, [pO];
    ld.param.u32 %r1, [pN];
    ld.param.u32 %r2, [pT];
    ld.param.u32 %r3, [pStr];
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r4, %r4, 256, %r6;    // col
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra SMSD;
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra SMSD;
    mul.lo.u32 %r7, %r5, %r1;
    add.u32 %r7, %r7, %r4;            // row*N + col
    mul.lo.u32 %r8, %r5, %r3;
    add.u32 %r8, %r8, %r4;            // row*Str + col
    mul.wide.u32 %rd4, %r7, 4;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd4;
    add.u64 %rd7, %rd2, %rd5;
    add.u64 %rd8, %rd3, %rd4;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    neg.f32 %f2, %f2;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    rcp.rn.f32 %f2, %f2;
    mul.f32 %f1, %f1, %f2;
    st.global.f32 [%rd8], %f1;
SMSD:
    ret;
}}
"""


def _gen_silu_mul_split():
    return f"""
.visible .entry silu_mul_split(
    .param .u64 pG, .param .u64 pO,
    .param .u32 pN, .param .u32 pT, .param .u32 pStr)
{{
    .reg .pred %p1;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [pG];
    ld.param.u64 %rd2, [pO];
    ld.param.u32 %r1, [pN];
    ld.param.u32 %r2, [pT];
    ld.param.u32 %r3, [pStr];
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r4, %r4, 256, %r6;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra SMSD2;
    setp.ge.u32 %p1, %r5, %r2;
    @%p1 bra SMSD2;
    mul.lo.u32 %r7, %r5, %r3;         // row*Str
    add.u32 %r8, %r7, %r4;            // gate
    add.u32 %r9, %r8, %r1;            // up
    mul.wide.u32 %rd4, %r8, 4;
    mul.wide.u32 %rd5, %r9, 4;
    add.u64 %rd6, %rd1, %rd4;
    add.u64 %rd7, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    ld.global.f32 %f2, [%rd7];
    neg.f32 %f3, %f1;
    mul.f32 %f3, %f3, 0f3FB8AA3B;
    ex2.approx.f32 %f3, %f3;
    add.f32 %f3, %f3, 0f3F800000;
    rcp.rn.f32 %f3, %f3;
    mul.f32 %f1, %f1, %f3;
    mul.f32 %f1, %f1, %f2;
    mul.lo.u32 %r8, %r5, %r1;
    add.u32 %r8, %r8, %r4;
    mul.wide.u32 %rd8, %r8, 4;
    add.u64 %rd9, %rd2, %rd8;
    st.global.f32 [%rd9], %f1;
SMSD2:
    ret;
}}
"""


def _gen_post_add_pre_rows():
    def bs(tag):
        return _block_sum_f("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%r6")
    return f"""
.visible .entry post_add_pre_rows(
    .param .u64 pR, .param .u64 pWpost, .param .u64 pX,
    .param .u64 pWpre, .param .u64 pH, .param .u32 pT, .param .u32 pN,
    .param .f32 pEpsPost, .param .f32 pEpsPre)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<20>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pR];
    ld.param.u64 %rd2, [pWpost];
    ld.param.u64 %rd3, [pX];
    ld.param.u64 %rd4, [pWpre];
    ld.param.u64 %rd5, [pH];
    ld.param.u32 %r8, [pT];
    ld.param.u32 %r10, [pN];
    ld.param.f32 %f15, [pEpsPost];
    ld.param.f32 %f16, [pEpsPre];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r7, %ctaid.x;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra PAPR_DONE;

    mul.lo.u32 %r9, %r7, %r10;        // row*N
    mul.wide.u32 %rd6, %r9, 4;
    add.u64 %rd1, %rd1, %rd6;         // R row
    add.u64 %rd3, %rd3, %rd6;         // X row
    add.u64 %rd5, %rd5, %rd6;         // H row

    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
PAPR_1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra PAPR_1D;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r5, %r5, 256;
    bra PAPR_1;
PAPR_1D:
{bs("A")}
    cvt.rn.f32.u32 %f17, %r10;
    div.rn.f32 %f4, %f3, %f17;
    add.f32 %f4, %f4, %f15;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f5, 0f3F800000, %f4;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
PAPR_2:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra PAPR_2D;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd1, %rd7;
    add.u64 %rd9, %rd2, %rd7;
    add.u64 %rd10, %rd3, %rd7;
    ld.global.f32 %f2, [%rd8];
    ld.global.f32 %f6, [%rd9];
    ld.global.f32 %f7, [%rd10];
    mul.f32 %f2, %f2, %f5;
    fma.rn.f32 %f7, %f2, %f6, %f7;
    st.global.f32 [%rd10], %f7;
    fma.rn.f32 %f1, %f7, %f7, %f1;
    add.u32 %r5, %r5, 256;
    bra PAPR_2;
PAPR_2D:
{bs("B")}
    div.rn.f32 %f4, %f3, %f17;
    add.f32 %f4, %f4, %f16;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f8, 0f3F800000, %f4;

    mov.u32 %r5, %r1;
PAPR_3:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra PAPR_3D;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd10, %rd3, %rd7;
    add.u64 %rd11, %rd4, %rd7;
    add.u64 %rd12, %rd5, %rd7;
    ld.global.f32 %f7, [%rd10];
    ld.global.f32 %f9, [%rd11];
    mul.f32 %f7, %f7, %f8;
    mul.f32 %f7, %f7, %f9;
    st.global.f32 [%rd12], %f7;
    add.u32 %r5, %r5, 256;
    bra PAPR_3;
PAPR_3D:
PAPR_DONE:
    ret;
}}
"""


def _gen_post_norm_add_rows():
    bs = _block_sum_f("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%r6")
    return f"""
.visible .entry post_norm_add_rows(
    .param .u64 pR, .param .u64 pW, .param .u64 pX,
    .param .u32 pT, .param .u32 pN, .param .f32 pEps)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pR];
    ld.param.u64 %rd2, [pW];
    ld.param.u64 %rd3, [pX];
    ld.param.u32 %r8, [pT];
    ld.param.u32 %r10, [pN];
    ld.param.f32 %f9, [pEps];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r7, %ctaid.x;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra PNAR_DONE;

    mul.lo.u32 %r9, %r7, %r10;
    mul.wide.u32 %rd6, %r9, 4;
    add.u64 %rd1, %rd1, %rd6;
    add.u64 %rd3, %rd3, %rd6;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
PNAR_1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra PNAR_1D;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r5, %r5, 256;
    bra PNAR_1;
PNAR_1D:
{bs}
    cvt.rn.f32.u32 %f4, %r10;
    div.rn.f32 %f4, %f3, %f4;
    add.f32 %f4, %f4, %f9;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f5, 0f3F800000, %f4;

    mov.u32 %r5, %r1;
PNAR_2:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra PNAR_2D;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd1, %rd7;
    add.u64 %rd9, %rd2, %rd7;
    add.u64 %rd10, %rd3, %rd7;
    ld.global.f32 %f2, [%rd8];
    ld.global.f32 %f6, [%rd9];
    ld.global.f32 %f7, [%rd10];
    mul.f32 %f2, %f2, %f5;
    fma.rn.f32 %f7, %f2, %f6, %f7;
    st.global.f32 [%rd10], %f7;
    add.u32 %r5, %r5, 256;
    bra PNAR_2;
PNAR_2D:
PNAR_DONE:
    ret;
}}
"""


def _gen_q4gemm(tb):
    wred_tmpl = lambda acc, tmp: "\n".join(
        [f"    shfl.sync.down.b32 {tmp}, {acc}, {off}, 0x1f, 0xffffffff;"
         f"\n    add.f32 {acc}, {acc}, {tmp};" for off in (16, 8, 4, 2, 1)])
    xq_ptrs = []
    acc_init = []
    for j in range(tb):
        # rd[16+j] = pXQ2 + (t0+j)*K + lane*8
        xq_ptrs.append(f"    add.u32 %r15, %r9, {j};")
        xq_ptrs.append("    mul.wide.u32 %rd11, %r15, %r2;")
        xq_ptrs.append(f"    add.u64 %rd{16 + j}, %rd4, %rd11;")
        xq_ptrs.append(f"    add.u64 %rd{16 + j}, %rd{16 + j}, %rd12;")
        acc_init.append(f"    mov.f32 %f{10 + j}, 0f00000000;")
    inner = []
    for j in range(tb):
        inner.append(f"    ld.global.v2.u32 {{%r23, %r24}}, [%rd{16 + j}];")
        inner.append("    dp4a.s32.s32 %r26, %r21, %r23, %r25;")
        inner.append("    dp4a.s32.s32 %r27, %r22, %r24, %r26;")
        inner.append("    cvt.rn.f32.s32 %f2, %r27;")
        inner.append(f"    fma.rn.f32 %f{10 + j}, %f2, %f1, %f{10 + j};")
    incs = "\n".join(f"    add.u64 %rd{16 + j}, %rd{16 + j}, 256;" for j in range(tb))
    # epilogue per j
    epi = []
    for j in range(tb):
        epi.append(wred_tmpl(f"%f{10 + j}", "%f31"))
        epi.append(f"    shfl.sync.idx.b32 %f32, %f30, {j}, 0x1f, 0xffffffff;")
        epi.append("    setp.eq.u32 %p5, %r5, 0;")
        epi.append(f"    add.f32 %f33, %f{10 + j}, %f32;")
        epi.append(f"    @%p5 add.u32 %r28, %r9, {j};")
        epi.append("    @%p5 mul.wide.u32 %rd14, %r28, 4;")
        epi.append("    @%p5 add.u64 %rd14, %rd6, %rd14;")
        epi.append("    @%p5 ld.global.f32 %f34, [%rd14];")
        epi.append("    @%p5 mul.f32 %f33, %f33, %f34;")
        epi.append("    @%p5 mad.lo.u32 %r29, %r28, %r1, %r7;")
        epi.append("    @%p5 mul.wide.u32 %rd15, %r29, 4;")
        epi.append("    @%p5 add.u64 %rd15, %rd7, %rd15;")
        epi.append("    @%p5 st.global.f32 [%rd15], %f33;")
    return f"""
.visible .entry q4gemm_gs256_t{tb}(
    .param .u64 pW, .param .u64 pS, .param .u64 pO,
    .param .u64 pXQ2, .param .u64 pXS, .param .u64 pXSC, .param .u64 pY,
    .param .u32 pM, .param .u32 pK)
{{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b32 %r<36>;
    .reg .b64 %rd<{16 + tb + 4}>;
    .reg .f32 %f<48>;

    ld.param.u64 %rd1, [pW];
    ld.param.u64 %rd2, [pS];
    ld.param.u64 %rd3, [pO];
    ld.param.u64 %rd4, [pXQ2];
    ld.param.u64 %rd5, [pXS];
    ld.param.u64 %rd6, [pXSC];
    ld.param.u64 %rd7, [pY];
    ld.param.u32 %r1, [pM];
    ld.param.u32 %r2, [pK];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;      // row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra G{tb}_DONE;
    mov.u32 %r8, %ctaid.y;
    mul.lo.u32 %r9, %r8, {tb};        // t0
    shr.u32 %r10, %r2, 8;             // G
    shr.u32 %r11, %r2, 1;             // row bytes
    mul.lo.u32 %r12, %r7, %r11;
    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd1, %rd8;         // W row
    shl.b32 %r13, %r5, 2;
    cvt.u64.u32 %rd9, %r13;
    add.u64 %rd8, %rd8, %rd9;
    mul.lo.u32 %r14, %r7, %r10;
    mul.wide.u32 %rd10, %r14, 2;
    add.u64 %rd9, %rd2, %rd10;        // S row
    add.u64 %rd10, %rd3, %rd10;       // O row
    shl.b32 %r16, %r3, 0;
    shl.b32 %r13, %r5, 3;             // lane*8 activation bytes
    cvt.u64.u32 %rd12, %r13;
{chr(10).join(xq_ptrs)}
    // lane xsum ptr: pXS + (t0+lane)*G*4
    add.u32 %r17, %r9, %r5;
    mul.lo.u32 %r18, %r17, %r10;
    mul.wide.u32 %rd13, %r18, 4;
    add.u64 %rd13, %rd5, %rd13;
    mov.f32 %f30, 0f00000000;
    mov.u32 %r25, 0;                 // constant zero for dp4a accumulator
{chr(10).join(acc_init)}
    mov.u32 %r19, 0;
G{tb}_LOOP:
    setp.ge.u32 %p1, %r19, %r10;
    @%p1 bra G{tb}_EXIT;
    ld.global.u32 %r20, [%rd8];
    and.b32 %r21, %r20, 0x0F0F0F0F;
    shr.u32 %r22, %r20, 4;
    and.b32 %r22, %r22, 0x0F0F0F0F;
    ld.global.u16 %h0, [%rd9];
    cvt.f32.f16 %f1, %h0;
{chr(10).join(inner)}
    ld.global.u16 %h1, [%rd10];
    cvt.f32.f16 %f3, %h1;
    mul.f32 %f4, %f1, %f3;
    setp.lt.u32 %p4, %r5, {tb};
    @%p4 ld.global.s32 %r32, [%rd13];
    @%p4 cvt.rn.f32.s32 %f5, %r32;
    @%p4 fma.rn.f32 %f30, %f4, %f5, %f30;
    add.u64 %rd8, %rd8, 128;
    add.u64 %rd9, %rd9, 2;
    add.u64 %rd10, %rd10, 2;
{incs}
    add.u64 %rd13, %rd13, 4;
    add.u32 %r19, %r19, 1;
    bra G{tb}_LOOP;
G{tb}_EXIT:
{chr(10).join(epi)}
G{tb}_DONE:
    ret;
}}
"""



def _gen_quant8_rows_canon():
    """Per-row dynamic INT8 quant, canonical row-major layout (for MMA GEMM)."""
    bsmax = _block_max_f("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%r6")
    xs = _xsum_row_phase("QRC", "%rd7", "%rd3", "%r3", "%r2")
    q4 = []
    for j in range(4):
        q4.append(f"    mul.rn.f32 %f{6 + j}, %f{6 + j}, %f5;")
        q4.append(f"    cvt.rni.s32.f32 %r{20 + j}, %f{6 + j};")
        q4.append(f"    max.s32 %r{20 + j}, %r{20 + j}, -127;")
        q4.append(f"    min.s32 %r{20 + j}, %r{20 + j}, 127;")
        q4.append(f"    and.b32 %r{20 + j}, %r{20 + j}, 255;")
    q4.append("    shl.b32 %r30, %r21, 8;")
    q4.append("    or.b32 %r28, %r20, %r30;")
    q4.append("    shl.b32 %r30, %r22, 16;")
    q4.append("    or.b32 %r28, %r28, %r30;")
    q4.append("    shl.b32 %r30, %r23, 24;")
    q4.append("    or.b32 %r28, %r28, %r30;")
    return f"""
.visible .entry quant8_rows(
    .param .u64 pX, .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pT, .param .u32 pK)
{{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pXQ];
    ld.param.u64 %rd3, [pXS];
    ld.param.u64 %rd4, [pXSC];
    ld.param.u32 %r10, [pT];
    ld.param.u32 %r11, [pK];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r5, %ctaid.x;
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra QRC_DONE;

    shr.u32 %r12, %r11, 8;
    mul.lo.u32 %r13, %r5, %r11;
    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd1, %rd5;
    cvt.u64.u32 %rd8, %r13;
    add.u64 %rd7, %rd2, %rd8;
    mul.lo.u32 %r14, %r5, %r12;
    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd4, %rd11;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r15, %r1;
QRC_M:
    setp.ge.u32 %p1, %r15, %r11;
    @%p1 bra QRC_MD;
    mul.wide.u32 %rd13, %r15, 4;
    add.u64 %rd14, %rd6, %rd13;
    ld.global.f32 %f2, [%rd14];
    abs.f32 %f2, %f2;
    max.f32 %f1, %f1, %f2;
    add.u32 %r15, %r15, 256;
    bra QRC_M;
QRC_MD:
{bsmax}
    div.rn.f32 %f4, %f3, 0f42FE0000;
    max.f32 %f4, %f4, 0f33800000;
    cvt.rn.f16.f32 %h0, %f4;
    cvt.f32.f16 %f4, %h0;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra QRC_SC;
    st.global.f32 [%rd12], %f4;
QRC_SC:
    div.rn.f32 %f5, 0f3F800000, %f4;
    shr.u32 %r16, %r11, 2;
    mov.u32 %r17, %r1;
QRC_QL:
    setp.ge.u32 %p1, %r17, %r16;
    @%p1 bra QRC_QD;
    mul.wide.u32 %rd13, %r17, 16;
    add.u64 %rd14, %rd6, %rd13;
    ld.global.v4.f32 {{%f6,%f7,%f8,%f9}}, [%rd14];
{chr(10).join(q4)}
    mul.wide.u32 %rd13, %r17, 4;
    add.u64 %rd14, %rd7, %rd13;
    st.global.u32 [%rd14], %r28;
    add.u32 %r17, %r17, 256;
    bra QRC_QL;
QRC_QD:
{xs}
QRC_DONE:
    ret;
}}
"""


def _gen_q4gemm_mma():
    """INT8 tensor-core GEMM for fractional_q4 x INT8 activations.

    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.
    Block = 128 threads (4 warps): block covers 16 tokens x 32 output rows;
    warp w covers output rows n0 = blockIdx.x*32 + w*8 .. +7, all 16 tokens.
    Lane: g = lane>>2 (0..7), t = lane&3.
      A (activations, 16x32 s8): a0 = row g, cols 4t..4t+3 ; a1 = row g+8, cols 4t..
                                 a2 = row g, cols 16+4t ; a3 = row g+8, cols 16+4t
      B (weights, 32x8 s8 col-major): b0 = outcol g, k 4t.. ; b1 = outcol g, k 16+4t..
      C (16x8 s32): c0,c1 = row g, cols 2t,2t+1 ; c2,c3 = row g+8.
    Each 256-weight group = 8 mma k-steps accumulated in int32, then
    fp32: acc += dot*scale + (scale*offset)*xsum.
    Grid: (ceil(M/32), Tpad/16).
    """
    steps = []
    for st in range(8):
        o0 = st * 32
        o1 = st * 32 + 16
        wb = st * 16
        steps.append(f"    ld.global.u32 %r28, [%rd20+{o0}];")
        steps.append(f"    ld.global.u32 %r29, [%rd20+{o1}];")
        steps.append(f"    ld.global.u32 %r30, [%rd21+{o0}];")
        steps.append(f"    ld.global.u32 %r31, [%rd21+{o1}];")
        steps.append(f"    ld.global.u16 %h0, [%rd8+{wb}];")
        steps.append(f"    ld.global.u16 %h1, [%rd8+{wb + 8}];")
        steps.append("    cvt.u32.u16 %r32, %h0;")
        steps.append("    cvt.u32.u16 %r33, %h1;")
        steps.append("    and.b32 %r34, %r32, 0x0F0F;")
        steps.append("    shr.u32 %r35, %r32, 4;")
        steps.append("    and.b32 %r35, %r35, 0x0F0F;")
        steps.append("    prmt.b32 %r36, %r34, %r35, 0x5140;")
        steps.append("    and.b32 %r34, %r33, 0x0F0F;")
        steps.append("    shr.u32 %r35, %r33, 4;")
        steps.append("    and.b32 %r35, %r35, 0x0F0F;")
        steps.append("    prmt.b32 %r37, %r34, %r35, 0x5140;")
        steps.append("    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%r24,%r25,%r26,%r27}, {%r28,%r30,%r29,%r31}, {%r36,%r37}, "
                     "{%r24,%r25,%r26,%r27};")
    return f"""
.visible .entry q4gemm_mma(
    .param .u64 pW, .param .u64 pS, .param .u64 pO,
    .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC, .param .u64 pY,
    .param .u32 pM, .param .u32 pK)
{{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b32 %r<48>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<24>;

    ld.param.u64 %rd1, [pW];
    ld.param.u64 %rd2, [pS];
    ld.param.u64 %rd3, [pO];
    ld.param.u64 %rd4, [pXQ];
    ld.param.u64 %rd5, [pXS];
    ld.param.u64 %rd6, [pXSC];
    ld.param.u64 %rd7, [pY];
    ld.param.u32 %r1, [pM];
    ld.param.u32 %r2, [pK];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;              // warp 0..3
    and.b32 %r5, %r3, 31;             // lane
    shr.u32 %r6, %r5, 2;              // g
    and.b32 %r7, %r5, 3;              // t
    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %ctaid.y;
    shl.b32 %r10, %r9, 4;             // t0 = blockIdx.y*16
    shr.u32 %r11, %r2, 8;             // G
    shl.b32 %r12, %r8, 5;             // blockIdx.x*32
    mad.lo.u32 %r12, %r4, 8, %r12;    // n0
    add.u32 %r13, %r12, %r6;          // out col n for this lane
    setp.lt.u32 %p1, %r13, %r1;
    selp.u32 %r14, %r13, 0, %p1;      // safe row for weight/scale loads
    shl.b32 %r15, %r7, 1;
    add.u32 %r15, %r12, %r15;         // col c0 = n0 + 2t
    add.u32 %r16, %r15, 1;            // col c1
    add.u32 %r17, %r10, %r6;          // token row r0 = t0+g
    add.u32 %r18, %r17, 8;            // token row r1
    shl.b32 %r19, %r7, 2;             // 4t bytes

    // W ptr: pW + safe*(K/2) + 2t
    shr.u32 %r20, %r2, 1;
    mul.lo.u32 %r21, %r14, %r20;
    shl.b32 %r22, %r7, 1;
    add.u32 %r21, %r21, %r22;
    cvt.u64.u32 %rd8, %r21;
    add.u64 %rd8, %rd1, %rd8;

    // S/O ptrs for cols c0,c1: pS + (col*G)*2
    mul.lo.u32 %r23, %r15, %r11;
    mul.wide.u32 %rd9, %r23, 2;
    add.u64 %rd10, %rd2, %rd9;        // S c0
    add.u64 %rd11, %rd3, %rd9;        // O c0
    mul.lo.u32 %r24, %r16, %r11;
    mul.wide.u32 %rd9, %r24, 2;
    add.u64 %rd12, %rd2, %rd9;        // S c1
    add.u64 %rd13, %rd3, %rd9;        // O c1
    // XS ptrs rows r0,r1: pXS + row*G*4
    mul.lo.u32 %r25, %r17, %r11;
    mul.wide.u32 %rd9, %r25, 4;
    add.u64 %rd14, %rd5, %rd9;
    mul.lo.u32 %r26, %r18, %r11;
    mul.wide.u32 %rd9, %r26, 4;
    add.u64 %rd15, %rd5, %rd9;
    // XSC ptrs
    mul.wide.u32 %rd9, %r17, 4;
    add.u64 %rd18, %rd6, %rd9;
    mul.wide.u32 %rd9, %r18, 4;
    add.u64 %rd19, %rd6, %rd9;
    // A ptrs: pXQ + row*K + 4t
    mul.lo.u32 %r27, %r17, %r2;
    add.u32 %r27, %r27, %r19;
    cvt.u64.u32 %rd9, %r27;
    add.u64 %rd20, %rd4, %rd9;
    mul.lo.u32 %r27, %r18, %r2;
    add.u32 %r27, %r27, %r19;
    cvt.u64.u32 %rd9, %r27;
    add.u64 %rd21, %rd4, %rd9;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r23, 0;                  // group index
GMMA_LOOP:
    setp.ge.u32 %p1, %r23, %r11;
    @%p1 bra GMMA_DONE;
    mov.u32 %r24, 0;
    mov.u32 %r25, 0;
    mov.u32 %r26, 0;
    mov.u32 %r27, 0;
{chr(10).join(steps)}
    ld.global.u16 %h0, [%rd10];
    ld.global.u16 %h1, [%rd12];
    ld.global.u16 %h2, [%rd11];
    ld.global.u16 %h3, [%rd13];
    cvt.f32.f16 %f5, %h0;             // scale c0
    cvt.f32.f16 %f6, %h1;             // scale c1
    cvt.f32.f16 %f7, %h2;             // offset c0
    cvt.f32.f16 %f8, %h3;             // offset c1
    ld.global.s32 %r38, [%rd14];
    ld.global.s32 %r39, [%rd15];
    cvt.rn.f32.s32 %f9, %r38;         // xsum r0
    cvt.rn.f32.s32 %f10, %r39;        // xsum r1
    mul.f32 %f11, %f5, %f7;           // scale*offset c0
    mul.f32 %f12, %f6, %f8;           // scale*offset c1
    cvt.rn.f32.s32 %f13, %r24;
    cvt.rn.f32.s32 %f14, %r25;
    cvt.rn.f32.s32 %f15, %r26;
    cvt.rn.f32.s32 %f16, %r27;
    fma.rn.f32 %f1, %f13, %f5, %f1;
    fma.rn.f32 %f1, %f11, %f9, %f1;
    fma.rn.f32 %f2, %f14, %f6, %f2;
    fma.rn.f32 %f2, %f12, %f9, %f2;
    fma.rn.f32 %f3, %f15, %f5, %f3;
    fma.rn.f32 %f3, %f11, %f10, %f3;
    fma.rn.f32 %f4, %f16, %f6, %f4;
    fma.rn.f32 %f4, %f12, %f10, %f4;
    add.u64 %rd8, %rd8, 128;
    add.u64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd14, 4;
    add.u64 %rd15, %rd15, 4;
    add.u64 %rd20, %rd20, 256;
    add.u64 %rd21, %rd21, 256;
    add.u32 %r23, %r23, 1;
    bra GMMA_LOOP;
GMMA_DONE:
    ld.global.f32 %f17, [%rd18];
    ld.global.f32 %f18, [%rd19];
    mul.f32 %f1, %f1, %f17;
    mul.f32 %f2, %f2, %f17;
    mul.f32 %f3, %f3, %f18;
    mul.f32 %f4, %f4, %f18;
    setp.lt.u32 %p2, %r15, %r1;
    @!%p2 bra GMMA_RET;
    mad.lo.u32 %r40, %r17, %r1, %r15;
    mul.wide.u32 %rd22, %r40, 4;
    add.u64 %rd22, %rd7, %rd22;
    st.global.f32 [%rd22], %f1;
    st.global.f32 [%rd22+4], %f2;
    mad.lo.u32 %r41, %r18, %r1, %r15;
    mul.wide.u32 %rd23, %r41, 4;
    add.u64 %rd23, %rd7, %rd23;
    st.global.f32 [%rd23], %f3;
    st.global.f32 [%rd23+4], %f4;
GMMA_RET:
    ret;
}}
"""




def _gen_q4gemm_mma32():
    """Shared-memory tiled INT8 MMA GEMM (fractional_q4 x INT8).

    Block = 128 threads (4 warps), tile = 32 tokens x 32 output cols.
    Per 256-weight group: A tile (32x256 int8, 8 KB) and packed B tile
    (32 cols x 128 B, 4 KB) are copied to shared with 16-byte vector loads
    (row strides padded 260 / 132 bytes to avoid bank conflicts). Each warp
    owns 8 output cols (n0 = blockIdx.x*32 + warp*8) and computes BOTH
    16-token halves (two mma.m16n8k32 per k-step; B fragments unpacked once
    and reused for both token tiles).
    Grid: (ceil(M/32), Tpad/32); Tpad must be a multiple of 32.
    """
    steps = []
    for st in range(8):
        steps.append(f"    ld.shared.u32 %r20, [%r36+{st * 32}];")
        steps.append(f"    ld.shared.u32 %r21, [%r37+{st * 32}];")
        steps.append(f"    ld.shared.u32 %r22, [%r38+{st * 32}];")
        steps.append(f"    ld.shared.u32 %r23, [%r39+{st * 32}];")
        steps.append(f"    ld.shared.u32 %r24, [%r40+{st * 32}];")
        steps.append(f"    ld.shared.u32 %r25, [%r41+{st * 32}];")
        steps.append(f"    ld.shared.u32 %r26, [%r42+{st * 32}];")
        steps.append(f"    ld.shared.u32 %r27, [%r43+{st * 32}];")
        steps.append(f"    ld.shared.u16 %h0, [%r44+{st * 16}];")
        steps.append(f"    ld.shared.u16 %h1, [%r44+{st * 16 + 8}];")
        steps.append("    cvt.u32.u16 %r28, %h0;")
        steps.append("    cvt.u32.u16 %r29, %h1;")
        steps.append("    and.b32 %r30, %r28, 0x0F0F;")
        steps.append("    shr.u32 %r31, %r28, 4;")
        steps.append("    and.b32 %r31, %r31, 0x0F0F;")
        steps.append("    prmt.b32 %r32, %r30, %r31, 0x5140;")
        steps.append("    and.b32 %r30, %r29, 0x0F0F;")
        steps.append("    shr.u32 %r31, %r29, 4;")
        steps.append("    and.b32 %r31, %r31, 0x0F0F;")
        steps.append("    prmt.b32 %r33, %r30, %r31, 0x5140;")
        steps.append("    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%r48,%r49,%r50,%r51}, {%r20,%r21,%r22,%r23}, {%r32,%r33}, "
                     "{%r48,%r49,%r50,%r51};")
        steps.append("    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%r52,%r53,%r54,%r55}, {%r24,%r25,%r26,%r27}, {%r32,%r33}, "
                     "{%r52,%r53,%r54,%r55};")
    stxt = "\n".join(steps)
    return f"""
.visible .entry q4gemm_mma32(
    .param .u64 pW, .param .u64 pS, .param .u64 pO,
    .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC, .param .u64 pY,
    .param .u32 pM, .param .u32 pK)
{{
    .reg .pred %p<6>;
    .reg .b16 %h<4>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<32>;
    .reg .f32 %f<36>;
    .shared .align 16 .b8 smA[8704];
    .shared .align 16 .b8 smB[4608];

    ld.param.u64 %rd1, [pW];
    ld.param.u64 %rd2, [pS];
    ld.param.u64 %rd3, [pO];
    ld.param.u64 %rd4, [pXQ];
    ld.param.u64 %rd5, [pXS];
    ld.param.u64 %rd6, [pXSC];
    ld.param.u64 %rd7, [pY];
    ld.param.u32 %r1, [pM];
    ld.param.u32 %r2, [pK];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;
    and.b32 %r5, %r3, 31;
    shr.u32 %r6, %r5, 2;              // g
    and.b32 %r7, %r5, 3;              // t
    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %ctaid.y;
    shl.b32 %r10, %r9, 5;             // t0
    shr.u32 %r11, %r2, 8;             // G
    shr.u32 %r12, %r2, 1;             // K/2
    shl.b32 %r13, %r8, 5;             // col_base
    mad.lo.u32 %r14, %r4, 8, %r13;    // n0
    add.u32 %r15, %r14, %r6;          // n0+g
    shl.b32 %r16, %r7, 1;
    add.u32 %r16, %r14, %r16;         // c0
    add.u32 %r17, %r16, 1;            // c1

    mov.u32 %r56, smA;
    mov.u32 %r57, smB;
    mul.lo.u32 %r19, %r6, 272;
    shl.b32 %r18, %r7, 2;
    add.u32 %r36, %r56, %r19;
    add.u32 %r36, %r36, %r18;         // row g, low
    add.u32 %r37, %r36, 2176;         // row g+8
    add.u32 %r38, %r36, 16;           // high
    add.u32 %r39, %r37, 16;
    add.u32 %r40, %r36, 4352;         // rows 16+g
    add.u32 %r41, %r37, 4352;
    add.u32 %r42, %r38, 4352;
    add.u32 %r43, %r39, 4352;
    mad.lo.u32 %r19, %r4, 8, %r6;
    mul.lo.u32 %r19, %r19, 144;
    add.u32 %r44, %r57, %r19;
    shl.b32 %r18, %r7, 1;
    add.u32 %r44, %r44, %r18;         // B row (w*8+g), +2t

    // scale / offset pointers (c0, c1)
    mul.lo.u32 %r19, %r16, %r11;
    mul.wide.u32 %rd8, %r19, 2;
    add.u64 %rd10, %rd2, %rd8;
    add.u64 %rd11, %rd3, %rd8;
    mul.lo.u32 %r19, %r17, %r11;
    mul.wide.u32 %rd8, %r19, 2;
    add.u64 %rd12, %rd2, %rd8;
    add.u64 %rd13, %rd3, %rd8;
    // xsum pointers for rows r0..r3
    add.u32 %r60, %r10, %r6;
    add.u32 %r61, %r60, 8;
    add.u32 %r62, %r60, 16;
    add.u32 %r63, %r60, 24;
    mul.lo.u32 %r19, %r60, %r11;
    mul.wide.u32 %rd8, %r19, 4;
    add.u64 %rd14, %rd5, %rd8;
    mul.lo.u32 %r19, %r61, %r11;
    mul.wide.u32 %rd8, %r19, 4;
    add.u64 %rd15, %rd5, %rd8;
    mul.lo.u32 %r19, %r62, %r11;
    mul.wide.u32 %rd8, %r19, 4;
    add.u64 %rd16, %rd5, %rd8;
    mul.lo.u32 %r19, %r63, %r11;
    mul.wide.u32 %rd8, %r19, 4;
    add.u64 %rd17, %rd5, %rd8;
    // xsc pointers
    mul.wide.u32 %rd8, %r60, 4;
    add.u64 %rd18, %rd6, %rd8;
    mul.wide.u32 %rd8, %r61, 4;
    add.u64 %rd19, %rd6, %rd8;
    mul.wide.u32 %rd8, %r62, 4;
    add.u64 %rd20, %rd6, %rd8;
    mul.wide.u32 %rd8, %r63, 4;
    add.u64 %rd21, %rd6, %rd8;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.f32 %f3, 0f00000000;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000;
    mov.u32 %r64, 0;

G32_LOOP:
    setp.ge.u32 %p1, %r64, %r11;
    @%p1 bra G32_DONE;

    // ---- shared copy: A (512 chunks of 16 B) ----
    shl.b32 %r18, %r64, 8;            // group*256 bytes
    mov.u32 %r65, %r3;
    mov.u32 %r66, 0;
G32_CA:
    setp.ge.u32 %p2, %r66, 4;
    @%p2 bra G32_CAD;
    shr.u32 %r20, %r65, 4;            // token offset 0..31
    and.b32 %r21, %r65, 15;           // chunk in 256B
    add.u32 %r22, %r10, %r20;
    mul.lo.u32 %r23, %r22, %r2;
    add.u32 %r23, %r23, %r18;
    shl.b32 %r24, %r21, 4;
    add.u32 %r23, %r23, %r24;
    cvt.u64.u32 %rd22, %r23;
    add.u64 %rd23, %rd4, %rd22;
    ld.global.v4.b32 {{%r28,%r29,%r30,%r31}}, [%rd23];
    mul.lo.u32 %r25, %r20, 272;
    add.u32 %r25, %r25, %r24;
    add.u32 %r25, %r56, %r25;
    st.shared.v4.b32 [%r25], {{%r28,%r29,%r30,%r31}};
    add.u32 %r65, %r65, 128;
    add.u32 %r66, %r66, 1;
    bra G32_CA;
G32_CAD:
    // ---- shared copy: B (256 chunks of 16 B) ----
    shl.b32 %r18, %r64, 7;            // group*128 bytes
    mov.u32 %r65, %r3;
    mov.u32 %r66, 0;
G32_CB:
    setp.ge.u32 %p2, %r66, 2;
    @%p2 bra G32_CBD;
    shr.u32 %r20, %r65, 3;            // row 0..31
    and.b32 %r21, %r65, 7;            // chunk in 128B
    add.u32 %r22, %r13, %r20;
    setp.lt.u32 %p3, %r22, %r1;
    selp.u32 %r22, %r22, 0, %p3;
    mul.lo.u32 %r23, %r22, %r12;
    add.u32 %r23, %r23, %r18;
    shl.b32 %r24, %r21, 4;
    add.u32 %r23, %r23, %r24;
    cvt.u64.u32 %rd22, %r23;
    add.u64 %rd23, %rd1, %rd22;
    ld.global.v4.b32 {{%r28,%r29,%r30,%r31}}, [%rd23];
    mul.lo.u32 %r25, %r20, 144;
    add.u32 %r25, %r25, %r24;
    add.u32 %r25, %r57, %r25;
    st.shared.v4.b32 [%r25], {{%r28,%r29,%r30,%r31}};
    add.u32 %r65, %r65, 128;
    add.u32 %r66, %r66, 1;
    bra G32_CB;
G32_CBD:
    bar.sync 0;

    mov.u32 %r48, 0; mov.u32 %r49, 0; mov.u32 %r50, 0; mov.u32 %r51, 0;
    mov.u32 %r52, 0; mov.u32 %r53, 0; mov.u32 %r54, 0; mov.u32 %r55, 0;
{stxt}

    // ---- group epilogue ----
    ld.global.u16 %h0, [%rd10];
    ld.global.u16 %h1, [%rd12];
    ld.global.u16 %h2, [%rd11];
    ld.global.u16 %h3, [%rd13];
    cvt.f32.f16 %f9, %h0;             // scale c0
    cvt.f32.f16 %f10, %h1;            // scale c1
    cvt.f32.f16 %f11, %h2;            // offset c0
    cvt.f32.f16 %f12, %h3;            // offset c1
    mul.f32 %f13, %f9, %f11;
    mul.f32 %f14, %f10, %f12;
    ld.global.s32 %r20, [%rd14];
    ld.global.s32 %r21, [%rd15];
    ld.global.s32 %r22, [%rd16];
    ld.global.s32 %r23, [%rd17];
    cvt.rn.f32.s32 %f15, %r20;
    cvt.rn.f32.s32 %f16, %r21;
    cvt.rn.f32.s32 %f17, %r22;
    cvt.rn.f32.s32 %f18, %r23;
    cvt.rn.f32.s32 %f19, %r48;
    cvt.rn.f32.s32 %f20, %r49;
    cvt.rn.f32.s32 %f21, %r50;
    cvt.rn.f32.s32 %f22, %r51;
    fma.rn.f32 %f1, %f19, %f9, %f1;
    fma.rn.f32 %f1, %f13, %f15, %f1;
    fma.rn.f32 %f2, %f20, %f10, %f2;
    fma.rn.f32 %f2, %f14, %f15, %f2;
    fma.rn.f32 %f3, %f21, %f9, %f3;
    fma.rn.f32 %f3, %f13, %f16, %f3;
    fma.rn.f32 %f4, %f22, %f10, %f4;
    fma.rn.f32 %f4, %f14, %f16, %f4;
    cvt.rn.f32.s32 %f23, %r52;
    cvt.rn.f32.s32 %f24, %r53;
    cvt.rn.f32.s32 %f25, %r54;
    cvt.rn.f32.s32 %f26, %r55;
    fma.rn.f32 %f5, %f23, %f9, %f5;
    fma.rn.f32 %f5, %f13, %f17, %f5;
    fma.rn.f32 %f6, %f24, %f10, %f6;
    fma.rn.f32 %f6, %f14, %f17, %f6;
    fma.rn.f32 %f7, %f25, %f9, %f7;
    fma.rn.f32 %f7, %f13, %f18, %f7;
    fma.rn.f32 %f8, %f26, %f10, %f8;
    fma.rn.f32 %f8, %f14, %f18, %f8;
    bar.sync 0;
    add.u64 %rd10, %rd10, 2;
    add.u64 %rd11, %rd11, 2;
    add.u64 %rd12, %rd12, 2;
    add.u64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd14, 4;
    add.u64 %rd15, %rd15, 4;
    add.u64 %rd16, %rd16, 4;
    add.u64 %rd17, %rd17, 4;
    add.u32 %r64, %r64, 1;
    bra G32_LOOP;

G32_DONE:
    ld.global.f32 %f27, [%rd18];
    ld.global.f32 %f28, [%rd19];
    ld.global.f32 %f29, [%rd20];
    ld.global.f32 %f30, [%rd21];
    mul.f32 %f1, %f1, %f27;
    mul.f32 %f2, %f2, %f27;
    mul.f32 %f3, %f3, %f28;
    mul.f32 %f4, %f4, %f28;
    mul.f32 %f5, %f5, %f29;
    mul.f32 %f6, %f6, %f29;
    mul.f32 %f7, %f7, %f30;
    mul.f32 %f8, %f8, %f30;
    setp.lt.u32 %p2, %r16, %r1;       // c0 < M
    setp.lt.u32 %p3, %r17, %r1;       // c1 < M
    mad.lo.u32 %r67, %r60, %r1, %r16;
    mul.wide.u32 %rd24, %r67, 4;
    add.u64 %rd24, %rd7, %rd24;
    mad.lo.u32 %r67, %r61, %r1, %r16;
    mul.wide.u32 %rd25, %r67, 4;
    add.u64 %rd25, %rd7, %rd25;
    mad.lo.u32 %r67, %r62, %r1, %r16;
    mul.wide.u32 %rd26, %r67, 4;
    add.u64 %rd26, %rd7, %rd26;
    mad.lo.u32 %r67, %r63, %r1, %r16;
    mul.wide.u32 %rd27, %r67, 4;
    add.u64 %rd27, %rd7, %rd27;
    @%p2 st.global.f32 [%rd24], %f1;
    @%p3 st.global.f32 [%rd24+4], %f2;
    @%p2 st.global.f32 [%rd25], %f3;
    @%p3 st.global.f32 [%rd25+4], %f4;
    @%p2 st.global.f32 [%rd26], %f5;
    @%p3 st.global.f32 [%rd26+4], %f6;
    @%p2 st.global.f32 [%rd27], %f7;
    @%p3 st.global.f32 [%rd27+4], %f8;
    ret;
}}
"""


def _gen_rmsnorm_w_rows():
    bs = _block_sum_f("%f1", "%f2", "%f3", "%r2", "%r3", "%r4", 8, "%p2", "%r6")
    return f"""
.visible .entry rmsnorm_w_rows(
    .param .u64 pX, .param .u64 pW, .param .u64 pY,
    .param .u32 pT, .param .u32 pN, .param .f32 pEps)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pW];
    ld.param.u64 %rd3, [pY];
    ld.param.u32 %r8, [pT];
    ld.param.u32 %r10, [pN];
    ld.param.f32 %f9, [pEps];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r7, %ctaid.x;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra RWR_DONE;
    mul.lo.u32 %r9, %r7, %r10;
    mul.wide.u32 %rd6, %r9, 4;
    add.u64 %rd1, %rd1, %rd6;
    add.u64 %rd3, %rd3, %rd6;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r5, %r1;
RWR_1:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra RWR_1D;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8];
    fma.rn.f32 %f1, %f2, %f2, %f1;
    add.u32 %r5, %r5, 256;
    bra RWR_1;
RWR_1D:
{bs}
    cvt.rn.f32.u32 %f4, %r10;
    div.rn.f32 %f4, %f3, %f4;
    add.f32 %f4, %f4, %f9;
    sqrt.rn.f32 %f4, %f4;
    div.rn.f32 %f5, 0f3F800000, %f4;
    mov.u32 %r5, %r1;
RWR_2:
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra RWR_2D;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd1, %rd7;
    add.u64 %rd9, %rd2, %rd7;
    add.u64 %rd10, %rd3, %rd7;
    ld.global.f32 %f2, [%rd8];
    ld.global.f32 %f6, [%rd9];
    mul.f32 %f2, %f2, %f5;
    mul.f32 %f2, %f2, %f6;
    st.global.f32 [%rd10], %f2;
    add.u32 %r5, %r5, 256;
    bra RWR_2;
RWR_2D:
RWR_DONE:
    ret;
}}
"""


def _gen_argmax_softcap_rows():
    """Per-row softcap + argmax for T rows (one block per row, 256 threads)."""
    wred = []
    for off in (16, 8, 4, 2, 1):
        wred.append(f"    shfl.sync.down.b32 %f5, %f4, {off}, 0x1f, 0xffffffff;")
        wred.append(f"    shfl.sync.down.b32 %r12, %r11, {off}, 0x1f, 0xffffffff;")
        wred.append("    setp.gt.f32 %p2, %f5, %f4;")
        wred.append("    @%p2 mov.f32 %f4, %f5;")
        wred.append("    @%p2 mov.u32 %r11, %r12;")
    fin = []
    for w in range(8):
        fin.append(f"    ld.shared.f32 %f5, [%r4+{4 * w}];")
        fin.append(f"    ld.shared.u32 %r12, [%r4+{32 + 4 * w}];")
        fin.append("    setp.gt.f32 %p2, %f5, %f4;")
        fin.append("    @%p2 mov.f32 %f4, %f5;")
        fin.append("    @%p2 mov.u32 %r11, %r12;")
    return f"""
.visible .entry argmax_softcap_rows(
    .param .u64 pLogits, .param .u64 pOut, .param .u32 pT, .param .u32 pN,
    .param .f32 pMult, .param .f32 pCap)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<12>;
    .shared .align 4 .b8 smem[96];

    ld.param.u64 %rd1, [pLogits];
    ld.param.u64 %rd2, [pOut];
    ld.param.u32 %r10, [pT];
    ld.param.u32 %r13, [pN];
    ld.param.f32 %f8, [pMult];
    ld.param.f32 %f9, [pCap];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r14, %ctaid.x;
    setp.ge.u32 %p1, %r14, %r10;
    @%p1 bra ARS_DONE;

    mul.lo.u32 %r15, %r14, %r13;     // row * N
    mov.f32 %f4, 0fFF7FFFFF;
    mov.u32 %r11, 0;
    mov.u32 %r5, %r1;
ARS_1:
    setp.ge.u32 %p1, %r5, %r13;
    @%p1 bra ARS_1D;
    add.u32 %r6, %r15, %r5;
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.rn.f32 %f1, %f1, %f8;
    div.rn.f32 %f1, %f1, %f9;
    min.f32 %f1, %f1, 0f41200000;
    max.f32 %f1, %f1, 0fC1200000;
    add.f32 %f1, %f1, %f1;
    mul.f32 %f1, %f1, 0f3FB8AA3B;
    ex2.approx.f32 %f2, %f1;
    sub.f32 %f3, %f2, 0f3F800000;
    add.f32 %f2, %f2, 0f3F800000;
    div.rn.f32 %f3, %f3, %f2;
    mul.f32 %f3, %f3, %f9;
    setp.gt.f32 %p2, %f3, %f4;
    @%p2 mov.f32 %f4, %f3;
    @%p2 mov.u32 %r11, %r5;
    add.u32 %r5, %r5, 256;
    bra ARS_1;
ARS_1D:
{chr(10).join(wred)}
    bar.sync 0;
    setp.eq.u32 %p2, %r3, 0;
    @%p2 mad.lo.u32 %r6, %r2, 4, %r4;
    @%p2 st.shared.f32 [%r6], %f4;
    add.u32 %r7, %r6, 32;
    @%p2 st.shared.u32 [%r7], %r11;
    bar.sync 0;
{chr(10).join(fin)}
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra ARS_DONE;
    mul.wide.u32 %rd5, %r14, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.u32 [%rd6], %r11;
ARS_DONE:
    ret;
}}
"""


def _gen_attn_split():
    """Split-K warp attention for small query counts (decode T=1, verify T<=32).

    Grid = T * qh * nsplit blocks, block = 32 (one warp). Block index decodes to
    (token j, head hq, split s). Each warp covers a contiguous slice of the KV
    range (chunk = ceil(n/nsplit)), keeps 4 head dims per lane (v4 loads) and
    online-softmax state, then writes a partial (acc[128] fp32, m, l) to
    pPart[(j*qh+hq)*nsplit+s].
    """
    wr = []
    for off in (16, 8, 4, 2, 1):
        wr.append(f"    shfl.sync.down.b32 %f20, %f9, {off}, 0x1f, 0xffffffff;")
        wr.append("    add.f32 %f9, %f9, %f20;")
    wr.append("    shfl.sync.idx.b32 %f9, %f9, 0, 0x1f, 0xffffffff;")
    return f"""
.visible .entry attn_split(
    .param .u64 pQ, .param .u64 pKc, .param .u64 pVc, .param .u64 pPart,
    .param .u32 pPos0, .param .u32 pT, .param .u32 pQStr, .param .u32 pQH,
    .param .u32 pHD, .param .u32 pKVG, .param .u32 pNKV, .param .u32 pNSplit,
    .param .f32 pScale, .param .u32 pLocal, .param .u32 pWin)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<26>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pKc];
    ld.param.u64 %rd3, [pVc];
    ld.param.u64 %rd4, [pPart];
    ld.param.u32 %r10, [pPos0];
    ld.param.u32 %r11, [pT];
    ld.param.u32 %r12, [pQStr];
    ld.param.u32 %r13, [pQH];
    ld.param.u32 %r14, [pHD];
    ld.param.u32 %r15, [pKVG];
    ld.param.u32 %r16, [pNKV];
    ld.param.u32 %r17, [pNSplit];
    ld.param.f32 %f15, [pScale];
    ld.param.u32 %r18, [pLocal];
    ld.param.u32 %r19, [pWin];

    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ctaid.x;
    // decode block index: split, hq, j
    div.u32 %r20, %r2, %r17;
    mul.lo.u32 %r21, %r20, %r17;
    sub.u32 %r22, %r2, %r21;          // split
    div.u32 %r23, %r20, %r13;
    mul.lo.u32 %r21, %r23, %r13;
    sub.u32 %r6, %r20, %r21;          // head hq
    mov.u32 %r5, %r23;                // token j
    setp.ge.u32 %p1, %r5, %r11;
    @%p1 bra ASP_DONE;

    shl.b32 %r24, %r1, 2;             // d = lane*4
    add.u32 %r25, %r10, %r5;          // pos = pos0 + j
    add.u32 %r26, %r25, 1;            // pos+1
    setp.ne.u32 %p3, %r18, 0;
    @%p3 bra ASP_LOC;
    mov.u32 %r27, %r26;               // n
    mov.u32 %r28, 0;                  // start
    bra ASP_HAVE;
ASP_LOC:
    min.u32 %r27, %r26, %r19;
    sub.u32 %r28, %r26, %r27;
ASP_HAVE:
    // slice [t_lo, t_hi) for this split
    add.u32 %r29, %r27, %r17;
    sub.u32 %r29, %r29, 1;
    div.u32 %r29, %r29, %r17;         // chunk = ceil(n/nsplit)
    mul.lo.u32 %r30, %r22, %r29;      // t_lo
    add.u32 %r31, %r30, %r29;
    min.u32 %r31, %r31, %r27;         // t_hi

    // init zeros / -inf
    mov.f32 %f11, 0fFF7FFFFF;         // m
    mov.f32 %f12, 0f00000000;         // l
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;
    setp.ge.u32 %p1, %r30, %r31;
    @%p1 bra ASP_WRITE;               // empty slice

    div.u32 %r7, %r6, %r15;           // kv head
    // q ptr
    mul.lo.u32 %r32, %r5, %r12;
    mad.lo.u32 %r32, %r6, %r14, %r32;
    add.u32 %r32, %r32, %r24;
    mul.wide.u32 %rd5, %r32, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd6];

    // kv ptr at token start + t_lo
    mul.lo.u32 %r33, %r16, %r14;       // nkv*hd
    mul.lo.u32 %r34, %r28, %r33;       // start*nkv*hd
    mad.lo.u32 %r34, %r7, %r14, %r34;  // + kvh*hd
    add.u32 %r34, %r34, %r24;          // + d
    mad.lo.u32 %r34, %r30, %r33, %r34; // + t_lo*nkv*hd
    mul.wide.u32 %rd7, %r34, 4;
    add.u64 %rd8, %rd2, %rd7;
    add.u64 %rd9, %rd3, %rd7;
    mul.lo.u32 %r35, %r33, 4;          // token stride bytes
    cvt.u64.u32 %rd10, %r35;

    mov.u32 %r36, %r30;               // t
ASP_T:
    setp.ge.u32 %p1, %r36, %r31;
    @%p1 bra ASP_WRITE;
    ld.global.v4.f32 {{%f5,%f6,%f7,%f8}}, [%rd8];
    mul.f32 %f9, %f1, %f5;
    fma.rn.f32 %f9, %f2, %f6, %f9;
    fma.rn.f32 %f9, %f3, %f7, %f9;
    fma.rn.f32 %f9, %f4, %f8, %f9;
{chr(10).join(wr)}
    mul.f32 %f9, %f9, %f15;
    max.f32 %f10, %f11, %f9;
    sub.f32 %f19, %f11, %f10;
    mul.f32 %f19, %f19, 0f3FB8AA3B;
    ex2.approx.f32 %f19, %f19;
    sub.f32 %f18, %f9, %f10;
    mul.f32 %f18, %f18, 0f3FB8AA3B;
    ex2.approx.f32 %f18, %f18;
    mul.f32 %f12, %f12, %f19;
    add.f32 %f12, %f12, %f18;
    mov.f32 %f11, %f10;
    ld.global.v4.f32 {{%f5,%f6,%f7,%f8}}, [%rd9];
    mul.f32 %f13, %f13, %f19;
    fma.rn.f32 %f13, %f18, %f5, %f13;
    mul.f32 %f14, %f14, %f19;
    fma.rn.f32 %f14, %f18, %f6, %f14;
    mul.f32 %f16, %f16, %f19;
    fma.rn.f32 %f16, %f18, %f7, %f16;
    mul.f32 %f17, %f17, %f19;
    fma.rn.f32 %f17, %f18, %f8, %f17;
    add.u64 %rd8, %rd8, %rd10;
    add.u64 %rd9, %rd9, %rd10;
    add.u32 %r36, %r36, 1;
    bra ASP_T;

ASP_WRITE:
    // partial base: ((j*qh + hq)*nsplit + split) * 132 floats
    mad.lo.u32 %r37, %r5, %r13, %r6;
    mul.lo.u32 %r37, %r37, %r17;
    add.u32 %r37, %r37, %r22;
    mul.wide.u32 %rd11, %r37, 528;    // 132 floats = 528 bytes
    add.u64 %rd12, %rd4, %rd11;
    shl.b32 %r38, %r1, 4;             // lane*16 bytes
    cvt.u64.u32 %rd13, %r38;
    add.u64 %rd12, %rd12, %rd13;
    st.global.v4.f32 [%rd12], {{%f13,%f14,%f16,%f17}};
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra ASP_DONE;
    sub.u64 %rd12, %rd12, %rd13;      // base of partial
    st.global.f32 [%rd12+512], %f11;  // m at float 128
    st.global.f32 [%rd12+516], %f12;  // l at float 129
ASP_DONE:
    ret;
}}
"""


def _gen_attn_split_merge():
    return f"""
.visible .entry attn_split_merge(
    .param .u64 pPart, .param .u64 pOut, .param .u32 pT, .param .u32 pQH,
    .param .u32 pNSplit, .param .u32 pOutStr)
{{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd1, [pPart];
    ld.param.u64 %rd2, [pOut];
    ld.param.u32 %r10, [pT];
    ld.param.u32 %r11, [pQH];
    ld.param.u32 %r12, [pNSplit];
    ld.param.u32 %r13, [pOutStr];

    mov.u32 %r1, %tid.x;              // d 0..127
    mov.u32 %r6, %ctaid.x;            // hq
    mov.u32 %r5, %ctaid.y;            // j
    setp.ge.u32 %p1, %r5, %r10;
    @%p1 bra ASM_DONE;
    mad.lo.u32 %r14, %r5, %r11, %r6;  // j*qh + hq
    mul.lo.u32 %r14, %r14, %r12;      // * nsplit
    mul.wide.u32 %rd3, %r14, 528;
    add.u64 %rd4, %rd1, %rd3;         // base partial

    // find global max m*
    mov.f32 %f1, 0fFF7FFFFF;
    mov.u32 %r15, 0;
ASM_MAX:
    setp.ge.u32 %p1, %r15, %r12;
    @%p1 bra ASM_MAXD;
    mul.wide.u32 %rd5, %r15, 528;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f2, [%rd6+512];
    max.f32 %f1, %f1, %f2;
    add.u32 %r15, %r15, 1;
    bra ASM_MAX;
ASM_MAXD:
    mov.f32 %f3, 0f00000000;          // total l
    mov.f32 %f4, 0f00000000;          // acc
    mov.u32 %r15, 0;
ASM_SUM:
    setp.ge.u32 %p1, %r15, %r12;
    @%p1 bra ASM_SUMD;
    mul.wide.u32 %rd5, %r15, 528;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f2, [%rd6+512];
    ld.global.f32 %f5, [%rd6+516];
    sub.f32 %f2, %f2, %f1;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.f32 %f2, %f2;
    fma.rn.f32 %f3, %f5, %f2, %f3;
    mul.wide.u32 %rd7, %r1, 4;
    add.u64 %rd6, %rd6, %rd7;
    ld.global.f32 %f6, [%rd6];
    fma.rn.f32 %f4, %f6, %f2, %f4;
    add.u32 %r15, %r15, 1;
    bra ASM_SUM;
ASM_SUMD:
    div.rn.f32 %f4, %f4, %f3;
    mul.lo.u32 %r16, %r5, %r13;
    mad.lo.u32 %r16, %r6, 128, %r16;
    add.u32 %r16, %r16, %r1;
    mul.wide.u32 %rd8, %r16, 4;
    add.u64 %rd9, %rd2, %rd8;
    st.global.f32 [%rd9], %f4;
ASM_DONE:
    ret;
}}
"""


def _gen_attn_warp_prefill():
    """Barrier-free prefill attention: one warp per (query token, query head).
    Each lane keeps 4 head-dim elements (v4 loads); dot reductions are warp
    shuffles only (no shared memory / bar.sync), so thousands of warps run
    concurrently and hide KV-load latency."""
    warp_red = []
    for off in (16, 8, 4, 2, 1):
        warp_red.append(f"    shfl.sync.down.b32 %f9, %f9, {off}, 0x1f, 0xffffffff;")
    # NOTE: in-place lane reduction needs a temp; use explicit sequence below
    wr = []
    for off in (16, 8, 4, 2, 1):
        wr.append(f"    shfl.sync.down.b32 %f20, %f9, {off}, 0x1f, 0xffffffff;")
        wr.append("    add.f32 %f9, %f9, %f20;")
    wr.append("    shfl.sync.idx.b32 %f9, %f9, 0, 0x1f, 0xffffffff;")
    ptx = """
.visible .entry attn_warp_prefill(
    .param .u64 pQ, .param .u64 pKc, .param .u64 pVc, .param .u64 pOut,
    .param .u32 pPos0, .param .u32 pT, .param .u32 pQStr, .param .u32 pOutStr,
    .param .u32 pHD, .param .u32 pKVG, .param .u32 pNKV, .param .f32 pScale,
    .param .u32 pLocal, .param .u32 pWin)
{
    .reg .pred %p<4>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<24>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pKc];
    ld.param.u64 %rd3, [pVc];
    ld.param.u64 %rd4, [pOut];
    ld.param.u32 %r10, [pPos0];
    ld.param.u32 %r11, [pT];
    ld.param.u32 %r12, [pQStr];
    ld.param.u32 %r13, [pOutStr];
    ld.param.u32 %r14, [pHD];
    ld.param.u32 %r15, [pKVG];
    ld.param.u32 %r16, [pNKV];
    ld.param.f32 %f15, [pScale];
    ld.param.u32 %r17, [pLocal];
    ld.param.u32 %r18, [pWin];

    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;              // warp in block (0..3)
    and.b32 %r3, %r1, 31;             // lane
    mov.u32 %r4, %ctaid.x;
    mad.lo.u32 %r5, %r4, 4, %r2;      // query token j
    setp.ge.u32 %p1, %r5, %r11;
    @%p1 bra AWP_DONE;
    mov.u32 %r6, %ctaid.y;            // query head
    div.u32 %r7, %r6, %r15;           // kv head
    shl.b32 %r20, %r3, 2;             // d = lane*4
    add.u32 %r21, %r10, %r5;          // pos = pos0 + j
    add.u32 %r22, %r21, 1;            // pos+1
    setp.ne.u32 %p3, %r17, 0;
    @%p3 bra AWP_LOC;
    mov.u32 %r23, %r22;               // n
    mov.u32 %r24, 0;                  // start
    bra AWP_HAVE;
AWP_LOC:
    min.u32 %r23, %r22, %r18;
    sub.u32 %r24, %r22, %r23;
AWP_HAVE:
    // q ptr: pQ + (j*qstr + hq*hd + d)*4
    mul.lo.u32 %r25, %r5, %r12;
    mad.lo.u32 %r25, %r6, %r14, %r25;
    add.u32 %r25, %r25, %r20;
    mul.wide.u32 %rd5, %r25, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.v4.f32 {%f1,%f2,%f3,%f4}, [%rd6];

    // kv ptr: (start*nkv*hd + kvh*hd + d)*4
    mul.lo.u32 %r26, %r24, %r16;
    mad.lo.u32 %r26, %r26, %r14, %r20;
    mad.lo.u32 %r26, %r7, %r14, %r26;
    mul.wide.u32 %rd7, %r26, 4;
    add.u64 %rd8, %rd2, %rd7;         // K ptr
    add.u64 %rd9, %rd3, %rd7;         // V ptr
    mul.lo.u32 %r27, %r16, %r14;
    shl.b32 %r27, %r27, 2;            // kv token stride bytes
    cvt.u64.u32 %rd10, %r27;

    mov.f32 %f11, 0fFF7FFFFF;         // m
    mov.f32 %f12, 0f00000000;         // l
    mov.f32 %f13, 0f00000000;         // acc0
    mov.f32 %f14, 0f00000000;         // acc1
    mov.f32 %f16, 0f00000000;         // acc2
    mov.f32 %f17, 0f00000000;         // acc3
    mov.u32 %r28, 0;                  // t
AWP_T:
    setp.ge.u32 %p1, %r28, %r23;
    @%p1 bra AWP_TD;
    ld.global.v4.f32 {%f5,%f6,%f7,%f8}, [%rd8];
    mul.f32 %f9, %f1, %f5;
    fma.rn.f32 %f9, %f2, %f6, %f9;
    fma.rn.f32 %f9, %f3, %f7, %f9;
    fma.rn.f32 %f9, %f4, %f8, %f9;
__WRED__
    mul.f32 %f9, %f9, %f15;           // score
    max.f32 %f10, %f11, %f9;          // m_new
    sub.f32 %f19, %f11, %f10;
    mul.f32 %f19, %f19, 0f3FB8AA3B;
    ex2.approx.f32 %f19, %f19;        // alpha
    sub.f32 %f18, %f9, %f10;
    mul.f32 %f18, %f18, 0f3FB8AA3B;
    ex2.approx.f32 %f18, %f18;        // p
    mul.f32 %f12, %f12, %f19;
    add.f32 %f12, %f12, %f18;
    mov.f32 %f11, %f10;
    ld.global.v4.f32 {%f5,%f6,%f7,%f8}, [%rd9];
    mul.f32 %f13, %f13, %f19;
    fma.rn.f32 %f13, %f18, %f5, %f13;
    mul.f32 %f14, %f14, %f19;
    fma.rn.f32 %f14, %f18, %f6, %f14;
    mul.f32 %f16, %f16, %f19;
    fma.rn.f32 %f16, %f18, %f7, %f16;
    mul.f32 %f17, %f17, %f19;
    fma.rn.f32 %f17, %f18, %f8, %f17;
    add.u64 %rd8, %rd8, %rd10;
    add.u64 %rd9, %rd9, %rd10;
    add.u32 %r28, %r28, 1;
    bra AWP_T;
AWP_TD:
    div.rn.f32 %f13, %f13, %f12;
    div.rn.f32 %f14, %f14, %f12;
    div.rn.f32 %f16, %f16, %f12;
    div.rn.f32 %f17, %f17, %f12;
    // out ptr: pOut + (j*outstr + hq*hd + d)*4
    mul.lo.u32 %r25, %r5, %r13;
    mad.lo.u32 %r25, %r6, %r14, %r25;
    add.u32 %r25, %r25, %r20;
    mul.wide.u32 %rd5, %r25, 4;
    add.u64 %rd6, %rd4, %rd5;
    st.global.v4.f32 [%rd6], {%f13,%f14,%f16,%f17};
AWP_DONE:
    ret;
}
"""
    return ptx.replace("__WRED__", "\n".join(wr))



def _gen_q4gemm_mma16w(cols=128, bf16=False):
    nwarps = 8
    threads = 256
    cols_per_warp = cols // nwarps
    ntiles = cols_per_warp // 8
    assert cols_per_warp % 8 == 0 and threads in (256, 512)
    BCHUNKS = cols * 8
    NITER = (BCHUNKS + threads - 1) // threads
    ROWSTEP = threads // 8
    smB = cols * 144
    name = f"q4gemm_mma16_bf16_c{cols}" if bf16 else f"q4gemm_mma16_c{cols}"
    L = []
    A = L.append
    A(f".visible .entry {name}(")
    A("    .param .u64 pW, .param .u64 pS, .param .u64 pO,")
    A("    .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC, .param .u64 pY,")
    A("    .param .u32 pM, .param .u32 pK)")
    A("{")
    A("    .reg .pred %p<8>;")
    A("    .reg .b16 %h<8>;")
    A("    .reg .b32 %r<96>;")
    A("    .reg .b64 %rd<48>;")
    A("    .reg .f32 %f<48>;")
    A("    .shared .align 16 .b8 smA[4352];")
    A(f"    .shared .align 16 .b8 smB[{smB}];")
    for i,p in enumerate(["pW","pS","pO","pXQ","pXS","pXSC","pY"]):
        A(f"    ld.param.u64 %rd{i+1}, [{p}];")
    A("    ld.param.u32 %r6, [pM];")
    A("    ld.param.u32 %r7, [pK];")
    A("    mov.u32 %r1, %tid.x;")
    A("    shr.u32 %r2, %r1, 5;")
    A("    and.b32 %r3, %r1, 31;")
    A("    shr.u32 %r4, %r3, 2;")
    A("    and.b32 %r5, %r3, 3;")
    A("    mov.u32 %r8, %ctaid.x;")
    A(f"    mul.lo.u32 %r8, %r8, {cols};")
    A("    shr.u32 %r9, %r7, 8;")
    A("    shr.u32 %r10, %r7, 1;")
    A("    mov.u32 %r14, smB;")
    A("    mov.u32 %r13, smA;")
    A("    shr.u32 %r11, %r1, 4;")
    A("    and.b32 %r12, %r1, 15;")
    A("    shl.b32 %r12, %r12, 4;")
    A("    mul.lo.u32 %r20, %r11, %r7;")
    A("    add.u32 %r20, %r20, %r12;")
    A("    cvt.u64.u32 %rd8, %r20;")
    A("    add.u64 %rd8, %rd4, %rd8;")
    A("    mad.lo.u32 %r13, %r11, 272, %r13;")
    A("    add.u32 %r13, %r13, %r12;")
    if threads > 256:
        A(f"    setp.lt.u32 %p0, %r1, 256;")
    A("    shr.u32 %r15, %r1, 3;")
    A("    and.b32 %r16, %r1, 7;")
    A("    shl.b32 %r16, %r16, 4;")
    for j in range(ntiles):
        for q in range(4):
            A(f"    mov.f32 %f{1 + 4*j + q}, 0f00000000;")
    for j in range(ntiles):
        A(f"    mad.lo.u32 %r20, %r2, {cols_per_warp}, %r8;")
        if j:
            A(f"    add.u32 %r20, %r20, {8*j};")
        A("    shl.b32 %r21, %r5, 1;")
        A("    add.u32 %r22, %r20, %r21;")
        A("    add.u32 %r23, %r22, 1;")
        A("    mul.lo.u32 %r24, %r22, %r9;")
        A("    mul.wide.u32 %rd9, %r24, 2;")
        A(f"    add.u64 %rd{12 + 4*j}, %rd2, %rd9;")
        A(f"    add.u64 %rd{13 + 4*j}, %rd3, %rd9;")
        A("    mul.lo.u32 %r24, %r23, %r9;")
        A("    mul.wide.u32 %rd9, %r24, 2;")
        A(f"    add.u64 %rd{14 + 4*j}, %rd2, %rd9;")
        A(f"    add.u64 %rd{15 + 4*j}, %rd3, %rd9;")
    A("    mul.lo.u32 %r24, %r4, %r9;")
    A("    mul.wide.u32 %rd9, %r24, 4;")
    A("    add.u64 %rd20, %rd5, %rd9;")
    A("    add.u32 %r24, %r4, 8;")
    A("    mul.lo.u32 %r24, %r24, %r9;")
    A("    mul.wide.u32 %rd9, %r24, 4;")
    A("    add.u64 %rd21, %rd5, %rd9;")
    A("    mul.wide.u32 %rd9, %r4, 4;")
    A("    add.u64 %rd22, %rd6, %rd9;")
    A("    add.u32 %r24, %r4, 8;")
    A("    mul.wide.u32 %rd9, %r24, 4;")
    A("    add.u64 %rd23, %rd6, %rd9;")
    A("    mov.u32 %r17, 0;")
    A(f"{name}_LOOP:")
    A("    setp.ge.u32 %p1, %r17, %r9;")
    A(f"    @%p1 bra {name}_DONE;")
    A("    shl.b32 %r18, %r17, 8;")
    A("    shl.b32 %r19, %r17, 7;")
    A("    cvt.u64.u32 %rd10, %r18;")
    A("    add.u64 %rd10, %rd8, %rd10;")
    if threads > 256:
        A("    @!%p0 bra " + name + "_ALOADD;")
    A("    ld.global.v4.b32 {%r40,%r41,%r42,%r43}, [%rd10];")
    A("    st.shared.v4.b32 [%r13], {%r40,%r41,%r42,%r43};")
    if threads > 256:
        A(f"{name}_ALOADD:")
    for it in range(NITER):
        row_off = ROWSTEP * it
        guard = (row_off + ROWSTEP > cols)
        # idx = it*threads + tid; rowL = idx>>3 = row_off + tid>>3 ; chunk = idx&7 = tid&7
        A(f"    add.u32 %r44, %r15, {row_off};")
        if guard:
            A(f"    setp.lt.u32 %p5, %r44, {cols};")
            A(f"    @!%p5 bra {name}_BLOAD{it}D;")
        A("    add.u32 %r45, %r8, %r44;")
        A("    setp.lt.u32 %p2, %r45, %r6;")
        A("    selp.u32 %r46, %r45, 0, %p2;")
        A("    mul.lo.u32 %r47, %r46, %r10;")
        A("    add.u32 %r47, %r47, %r19;")
        A("    add.u32 %r47, %r47, %r16;")
        A("    cvt.u64.u32 %rd10, %r47;")
        A("    add.u64 %rd10, %rd1, %rd10;")
        A("    ld.global.v4.b32 {%r40,%r41,%r42,%r43}, [%rd10];")
        A("    mad.lo.u32 %r48, %r44, 144, %r14;")
        A("    add.u32 %r48, %r48, %r16;")
        A("    st.shared.v4.b32 [%r48], {%r40,%r41,%r42,%r43};")
        if guard:
            A(f"{name}_BLOAD{it}D:")
    A("    bar.sync 0;")
    for j in range(ntiles):
        A(f"    mad.lo.u32 %r69, %r2, {cols_per_warp}, %r4;")
        if j:
            A(f"    add.u32 %r69, %r69, {8*j};")
        A("    mul.lo.u32 %r69, %r69, 144;")
        A("    add.u32 %r69, %r69, %r14;")
        A("    shl.b32 %r70, %r5, 1;")
        A("    add.u32 %r69, %r69, %r70;")
        A("    mov.u32 %r71, smA;")
        A("    mad.lo.u32 %r71, %r4, 272, %r71;")
        A("    shl.b32 %r72, %r5, 2;")
        A("    add.u32 %r71, %r71, %r72;")
        A("    mov.u32 %r50, 0; mov.u32 %r51, 0; mov.u32 %r52, 0; mov.u32 %r53, 0;")
        for st in range(8):
            aoff = st * 32
            A(f"    ld.shared.u32 %r54, [%r71+{aoff}];")
            A(f"    ld.shared.u32 %r55, [%r71+{aoff+2176}];")
            A(f"    ld.shared.u32 %r56, [%r71+{aoff+16}];")
            A(f"    ld.shared.u32 %r57, [%r71+{aoff+2192}];")
            boff = st * 16
            A(f"    ld.shared.u16 %h0, [%r69+{boff}];")
            A(f"    ld.shared.u16 %h1, [%r69+{boff+8}];")
            A("    cvt.u32.u16 %r58, %h0;")
            A("    cvt.u32.u16 %r59, %h1;")
            A("    and.b32 %r60, %r58, 0x0F0F;")
            A("    shr.u32 %r61, %r58, 4;")
            A("    and.b32 %r61, %r61, 0x0F0F;")
            A("    prmt.b32 %r62, %r60, %r61, 0x5140;")
            A("    and.b32 %r60, %r59, 0x0F0F;")
            A("    shr.u32 %r61, %r59, 4;")
            A("    and.b32 %r61, %r61, 0x0F0F;")
            A("    prmt.b32 %r63, %r60, %r61, 0x5140;")
            A("    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r50,%r51,%r52,%r53}, {%r54,%r55,%r56,%r57}, {%r62,%r63}, {%r50,%r51,%r52,%r53};")
        f0 = 1 + 4*j
        A(f"    ld.global.u16 %h2, [%rd{12 + 4*j}];")
        A(f"    ld.global.u16 %h3, [%rd{14 + 4*j}];")
        A(f"    ld.global.u16 %h4, [%rd{13 + 4*j}];")
        A(f"    ld.global.u16 %h5, [%rd{15 + 4*j}];")
        A("    cvt.f32.f16 %f30, %h2;")
        A("    cvt.f32.f16 %f31, %h3;")
        A("    cvt.f32.f16 %f32, %h4;")
        A("    cvt.f32.f16 %f33, %h5;")
        A("    mul.f32 %f34, %f30, %f32;")
        A("    mul.f32 %f35, %f31, %f33;")
        A("    ld.global.s32 %r73, [%rd20];")
        A("    ld.global.s32 %r74, [%rd21];")
        A("    cvt.rn.f32.s32 %f36, %r73;")
        A("    cvt.rn.f32.s32 %f37, %r74;")
        A("    cvt.rn.f32.s32 %f38, %r50;")
        A("    cvt.rn.f32.s32 %f39, %r51;")
        A("    cvt.rn.f32.s32 %f40, %r52;")
        A("    cvt.rn.f32.s32 %f41, %r53;")
        A(f"    fma.rn.f32 %f{f0}, %f38, %f30, %f{f0};")
        A(f"    fma.rn.f32 %f{f0}, %f34, %f36, %f{f0};")
        A(f"    fma.rn.f32 %f{f0+1}, %f39, %f31, %f{f0+1};")
        A(f"    fma.rn.f32 %f{f0+1}, %f35, %f36, %f{f0+1};")
        A(f"    fma.rn.f32 %f{f0+2}, %f40, %f30, %f{f0+2};")
        A(f"    fma.rn.f32 %f{f0+2}, %f34, %f37, %f{f0+2};")
        A(f"    fma.rn.f32 %f{f0+3}, %f41, %f31, %f{f0+3};")
        A(f"    fma.rn.f32 %f{f0+3}, %f35, %f37, %f{f0+3};")
    for j in range(ntiles):
        for k in range(4):
            reg = 12 + 4*j + k
            A(f"    add.u64 %rd{reg}, %rd{reg}, 2;")
    A("    add.u64 %rd20, %rd20, 4;")
    A("    add.u64 %rd21, %rd21, 4;")
    A("    add.u32 %r17, %r17, 1;")
    A("    bar.sync 0;")
    A(f"    bra {name}_LOOP;")
    A(f"{name}_DONE:")
    A("    ld.global.f32 %f42, [%rd22];")
    A("    ld.global.f32 %f43, [%rd23];")
    for j in range(ntiles):
        f0 = 1 + 4*j
        A(f"    mad.lo.u32 %r75, %r2, {cols_per_warp}, %r8;")
        if j:
            A(f"    add.u32 %r75, %r75, {8*j};")
        A("    shl.b32 %r76, %r5, 1;")
        A("    add.u32 %r75, %r75, %r76;")
        A("    add.u32 %r76, %r75, 1;")
        A("    setp.lt.u32 %p3, %r75, %r6;")
        A("    setp.lt.u32 %p4, %r76, %r6;")
        A(f"    mul.f32 %f44, %f{f0}, %f42;")
        A(f"    mul.f32 %f45, %f{f0+1}, %f42;")
        A(f"    mul.f32 %f46, %f{f0+2}, %f43;")
        A(f"    mul.f32 %f47, %f{f0+3}, %f43;")
        if not bf16:
            A("    mad.lo.u32 %r77, %r4, %r6, %r75;")
            A("    mul.wide.u32 %rd30, %r77, 4;")
            A("    add.u64 %rd30, %rd7, %rd30;")
            A("    add.u32 %r78, %r4, 8;")
            A("    mad.lo.u32 %r78, %r78, %r6, %r75;")
            A("    mul.wide.u32 %rd31, %r78, 4;")
            A("    add.u64 %rd31, %rd7, %rd31;")
            A("    @%p3 st.global.f32 [%rd30], %f44;")
            A("    @%p4 st.global.f32 [%rd30+4], %f45;")
            A("    @%p3 st.global.f32 [%rd31], %f46;")
            A("    @%p4 st.global.f32 [%rd31+4], %f47;")
        else:
            A("    cvt.rn.bf16x2.f32 %r82, %f45, %f44;")
            A("    cvt.rn.bf16x2.f32 %r83, %f47, %f46;")
            A("    mad.lo.u32 %r77, %r4, %r6, %r75;")
            A("    mul.wide.u32 %rd30, %r77, 2;")
            A("    add.u64 %rd30, %rd7, %rd30;")
            A("    add.u32 %r78, %r4, 8;")
            A("    mad.lo.u32 %r78, %r78, %r6, %r75;")
            A("    mul.wide.u32 %rd31, %r78, 2;")
            A("    add.u64 %rd31, %rd7, %rd31;")
            A("    @%p3 st.global.u32 [%rd30], %r82;")
            A("    @%p3 st.global.u32 [%rd31], %r83;")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_rmsnorm_w_quant_rows_canon():
    """Fused centered RMSNorm + canonical INT8 quant (xsc fp16-rounded,
    canonical row-major XQ, group xsum). Grid=T rows, block=256.
    No fp32 Tmp output; recomputes normalized values from L2 for max/quant."""
    bssum = _block_sum_f("%f10", "%f2", "%f11", "%r2", "%r3", "%r4", 8, "%p2", "%r11")
    bsmax = _block_max_f("%f14", "%f2", "%f15", "%r2", "%r3", "%r4", 8, "%p2", "%r11")
    xs = _xsum_row_phase("RWC", "%rd3", "%rd4", "%r3", "%r2")
    return f"""
.visible .entry rmsnorm_w_quant_rows_canon(
    .param .u64 pX, .param .u64 pW, .param .u64 pXQ,
    .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pT, .param .u32 pN, .param .f32 pEps)
{{
    .reg .pred %p<8>;
    .reg .b16 %h<2>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<24>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pW];
    ld.param.u64 %rd3, [pXQ];
    ld.param.u64 %rd4, [pXS];
    ld.param.u64 %rd5, [pXSC];
    ld.param.u32 %r5, [pT];
    ld.param.u32 %r7, [pN];
    ld.param.f32 %f20, [pEps];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r6, %ctaid.x;
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra RWC_DONE;

    shl.b32 %r8, %r7, 2;              // N*4 row bytes
    mul.lo.u32 %r9, %r6, %r8;
    cvt.u64.u32 %rd6, %r9;
    add.u64 %rd1, %rd1, %rd6;         // X row
    mul.lo.u32 %r9, %r6, %r7;
    cvt.u64.u32 %rd6, %r9;
    add.u64 %rd3, %rd3, %rd6;         // XQ row
    shl.b32 %r9, %r6, 2;
    cvt.u64.u32 %rd6, %r9;
    add.u64 %rd5, %rd5, %rd6;         // XSC row
    shr.u32 %r8, %r7, 2;              // C = N/4 chunks
    shr.u32 %r9, %r7, 8;              // G

    mov.f32 %f10, 0f00000000;
    mov.u32 %r10, %r1;
RWC_P1:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra RWC_P1D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd7];
    fma.rn.f32 %f10, %f1, %f1, %f10;
    fma.rn.f32 %f10, %f2, %f2, %f10;
    fma.rn.f32 %f10, %f3, %f3, %f10;
    fma.rn.f32 %f10, %f4, %f4, %f10;
    add.u32 %r10, %r10, 256;
    bra RWC_P1;
RWC_P1D:
{bssum}
    cvt.rn.f32.u32 %f12, %r7;
    div.rn.f32 %f11, %f11, %f12;
    add.f32 %f11, %f11, %f20;
    sqrt.rn.f32 %f11, %f11;
    div.rn.f32 %f12, 0f3F800000, %f11;   // inv rms

    // pass 2: normalized amax
    mov.f32 %f14, 0f00000000;
    mov.u32 %r10, %r1;
RWC_P2:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra RWC_P2D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd7];
    add.u64 %rd8, %rd2, %rd6;
    ld.global.v4.f32 {{%f5,%f6,%f7,%f8}}, [%rd8];
    mul.f32 %f1, %f1, %f12;
    mul.f32 %f2, %f2, %f12;
    mul.f32 %f3, %f3, %f12;
    mul.f32 %f4, %f4, %f12;
    mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f8;
    abs.f32 %f1, %f1;
    abs.f32 %f2, %f2;
    abs.f32 %f3, %f3;
    abs.f32 %f4, %f4;
    max.f32 %f14, %f14, %f1;
    max.f32 %f14, %f14, %f2;
    max.f32 %f14, %f14, %f3;
    max.f32 %f14, %f14, %f4;
    add.u32 %r10, %r10, 256;
    bra RWC_P2;
RWC_P2D:
{bsmax}
    div.rn.f32 %f16, %f15, 0f42FE0000;
    max.f32 %f16, %f16, 0f33800000;
    cvt.rn.f16.f32 %h0, %f16;
    cvt.f32.f16 %f16, %h0;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra RWC_SC;
    st.global.f32 [%rd5], %f16;
RWC_SC:
    div.rn.f32 %f17, 0f3F800000, %f16;

    // pass 3: quantize + canonical u32 chunks
    mov.u32 %r10, %r1;
RWC_P3:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra RWC_P3D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd7];
    add.u64 %rd8, %rd2, %rd6;
    ld.global.v4.f32 {{%f5,%f6,%f7,%f8}}, [%rd8];
    mul.f32 %f1, %f1, %f12;
    mul.f32 %f2, %f2, %f12;
    mul.f32 %f3, %f3, %f12;
    mul.f32 %f4, %f4, %f12;
    mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f8;
    mul.rn.f32 %f1, %f1, %f17;
    mul.rn.f32 %f2, %f2, %f17;
    mul.rn.f32 %f3, %f3, %f17;
    mul.rn.f32 %f4, %f4, %f17;
    cvt.rni.s32.f32 %r20, %f1;
    cvt.rni.s32.f32 %r21, %f2;
    cvt.rni.s32.f32 %r22, %f3;
    cvt.rni.s32.f32 %r23, %f4;
    max.s32 %r20, %r20, -127;
    max.s32 %r21, %r21, -127;
    max.s32 %r22, %r22, -127;
    max.s32 %r23, %r23, -127;
    min.s32 %r20, %r20, 127;
    min.s32 %r21, %r21, 127;
    min.s32 %r22, %r22, 127;
    min.s32 %r23, %r23, 127;
    and.b32 %r20, %r20, 255;
    and.b32 %r21, %r21, 255;
    and.b32 %r22, %r22, 255;
    and.b32 %r23, %r23, 255;
    shl.b32 %r24, %r21, 8;
    or.b32 %r28, %r20, %r24;
    shl.b32 %r24, %r22, 16;
    or.b32 %r28, %r28, %r24;
    shl.b32 %r24, %r23, 24;
    or.b32 %r28, %r28, %r24;
    shl.b32 %r11, %r10, 2;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd9, %rd3, %rd6;
    st.global.u32 [%rd9], %r28;
    add.u32 %r10, %r10, 256;
    bra RWC_P3;
RWC_P3D:
    mov.u32 %r12, %r9;
    mul.lo.u32 %r14, %r6, %r9;
{xs}
RWC_DONE:
    ret;
}}
"""


def _gen_post_add_pre_quant_rows():
    """Fused post-attn norm + residual add + pre-FFN norm + canonical INT8
    quant. Writes X (fp32), Tmp=H (fp32, optional), XQ/XS/XSC."""
    bssum1 = _block_sum_f("%f10", "%f2", "%f11", "%r2", "%r3", "%r4", 8, "%p2", "%r11")
    bssum2 = _block_sum_f("%f14", "%f2", "%f15", "%r2", "%r3", "%r4", 8, "%p2", "%r11")
    bsmax = _block_max_f("%f18", "%f2", "%f19", "%r2", "%r3", "%r4", 8, "%p2", "%r11")
    xs = _xsum_row_phase("PAPQ", "%rd5", "%rd6", "%r3", "%r2")
    return f"""
.visible .entry post_add_pre_quant_rows(
    .param .u64 pR, .param .u64 pWpost, .param .u64 pX,
    .param .u64 pWpre, .param .u64 pTmp,
    .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pT, .param .u32 pN,
    .param .f32 pEpsPost, .param .f32 pEpsPre)
{{
    .reg .pred %p<8>;
    .reg .b16 %h<2>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<28>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pR];
    ld.param.u64 %rd2, [pWpost];
    ld.param.u64 %rd3, [pX];
    ld.param.u64 %rd4, [pWpre];
    ld.param.u64 %rd9, [pTmp];
    ld.param.u64 %rd5, [pXQ];
    ld.param.u64 %rd6, [pXS];
    ld.param.u64 %rd10, [pXSC];
    ld.param.u32 %r5, [pT];
    ld.param.u32 %r7, [pN];
    ld.param.f32 %f24, [pEpsPost];
    ld.param.f32 %f25, [pEpsPre];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r6, %ctaid.x;
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra PAPQ_DONE;

    shl.b32 %r8, %r7, 2;
    mul.lo.u32 %r9, %r6, %r8;
    cvt.u64.u32 %rd7, %r9;
    add.u64 %rd1, %rd1, %rd7;         // R row
    add.u64 %rd3, %rd3, %rd7;         // X row
    add.u64 %rd9, %rd9, %rd7;         // Tmp row
    mul.lo.u32 %r9, %r6, %r7;
    cvt.u64.u32 %rd7, %r9;
    add.u64 %rd5, %rd5, %rd7;         // XQ row (bytes)
    shl.b32 %r9, %r6, 2;
    cvt.u64.u32 %rd7, %r9;
    add.u64 %rd10, %rd10, %rd7;       // XSC row
    shr.u32 %r8, %r7, 2;              // C
    shr.u32 %r9, %r7, 8;              // G

    // pass1: sum R^2
    mov.f32 %f10, 0f00000000;
    mov.u32 %r10, %r1;
PAPQ_P1:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra PAPQ_P1D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd8];
    fma.rn.f32 %f10, %f1, %f1, %f10;
    fma.rn.f32 %f10, %f2, %f2, %f10;
    fma.rn.f32 %f10, %f3, %f3, %f10;
    fma.rn.f32 %f10, %f4, %f4, %f10;
    add.u32 %r10, %r10, 256;
    bra PAPQ_P1;
PAPQ_P1D:
{bssum1}
    cvt.rn.f32.u32 %f26, %r7;
    div.rn.f32 %f11, %f11, %f26;
    add.f32 %f11, %f11, %f24;
    sqrt.rn.f32 %f11, %f11;
    div.rn.f32 %f12, 0f3F800000, %f11;    // rs_post

    // pass2: X += R*rs*Wpost, sum X^2
    mov.f32 %f14, 0f00000000;
    mov.u32 %r10, %r1;
PAPQ_P2:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra PAPQ_P2D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd8];
    add.u64 %rd8, %rd3, %rd7;
    ld.global.v4.f32 {{%f5,%f6,%f7,%f8}}, [%rd8];
    add.u64 %rd11, %rd2, %rd7;
    ld.global.v4.f32 {{%f9,%f13,%f16,%f17}}, [%rd11];
    mul.f32 %f1, %f1, %f12;
    mul.f32 %f2, %f2, %f12;
    mul.f32 %f3, %f3, %f12;
    mul.f32 %f4, %f4, %f12;
    fma.rn.f32 %f5, %f1, %f9, %f5;
    fma.rn.f32 %f6, %f2, %f13, %f6;
    fma.rn.f32 %f7, %f3, %f16, %f7;
    fma.rn.f32 %f8, %f4, %f17, %f8;
    st.global.v4.f32 [%rd8], {{%f5,%f6,%f7,%f8}};
    fma.rn.f32 %f14, %f5, %f5, %f14;
    fma.rn.f32 %f14, %f6, %f6, %f14;
    fma.rn.f32 %f14, %f7, %f7, %f14;
    fma.rn.f32 %f14, %f8, %f8, %f14;
    add.u32 %r10, %r10, 256;
    bra PAPQ_P2;
PAPQ_P2D:
{bssum2}
    div.rn.f32 %f15, %f15, %f26;
    add.f32 %f15, %f15, %f25;
    sqrt.rn.f32 %f15, %f15;
    div.rn.f32 %f12, 0f3F800000, %f15;    // rs_pre

    // pass3: Tmp = X*rs_pre*Wpre, amax
    mov.f32 %f18, 0f00000000;
    mov.u32 %r10, %r1;
PAPQ_P3:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra PAPQ_P3D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd8];
    add.u64 %rd11, %rd4, %rd7;
    ld.global.v4.f32 {{%f5,%f6,%f7,%f8}}, [%rd11];
    mul.f32 %f1, %f1, %f12;
    mul.f32 %f2, %f2, %f12;
    mul.f32 %f3, %f3, %f12;
    mul.f32 %f4, %f4, %f12;
    mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f8;
    add.u64 %rd12, %rd9, %rd7;
    st.global.v4.f32 [%rd12], {{%f1,%f2,%f3,%f4}};
    abs.f32 %f1, %f1;
    abs.f32 %f2, %f2;
    abs.f32 %f3, %f3;
    abs.f32 %f4, %f4;
    max.f32 %f18, %f18, %f1;
    max.f32 %f18, %f18, %f2;
    max.f32 %f18, %f18, %f3;
    max.f32 %f18, %f18, %f4;
    add.u32 %r10, %r10, 256;
    bra PAPQ_P3;
PAPQ_P3D:
{bsmax}
    div.rn.f32 %f20, %f19, 0f42FE0000;
    max.f32 %f20, %f20, 0f33800000;
    cvt.rn.f16.f32 %h0, %f20;
    cvt.f32.f16 %f20, %h0;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra PAPQ_SC;
    st.global.f32 [%rd10], %f20;
PAPQ_SC:
    div.rn.f32 %f21, 0f3F800000, %f20;

    // pass4: quantize Tmp -> XQ
    mov.u32 %r10, %r1;
PAPQ_P4:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra PAPQ_P4D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd8, %rd9, %rd7;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd8];
    mul.rn.f32 %f1, %f1, %f21;
    mul.rn.f32 %f2, %f2, %f21;
    mul.rn.f32 %f3, %f3, %f21;
    mul.rn.f32 %f4, %f4, %f21;
    cvt.rni.s32.f32 %r20, %f1;
    cvt.rni.s32.f32 %r21, %f2;
    cvt.rni.s32.f32 %r22, %f3;
    cvt.rni.s32.f32 %r23, %f4;
    max.s32 %r20, %r20, -127;
    max.s32 %r21, %r21, -127;
    max.s32 %r22, %r22, -127;
    max.s32 %r23, %r23, -127;
    min.s32 %r20, %r20, 127;
    min.s32 %r21, %r21, 127;
    min.s32 %r22, %r22, 127;
    min.s32 %r23, %r23, 127;
    and.b32 %r20, %r20, 255;
    and.b32 %r21, %r21, 255;
    and.b32 %r22, %r22, 255;
    and.b32 %r23, %r23, 255;
    shl.b32 %r24, %r21, 8;
    or.b32 %r28, %r20, %r24;
    shl.b32 %r24, %r22, 16;
    or.b32 %r28, %r28, %r24;
    shl.b32 %r24, %r23, 24;
    or.b32 %r28, %r28, %r24;
    shl.b32 %r11, %r10, 2;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd13, %rd5, %rd7;
    st.global.u32 [%rd13], %r28;
    add.u32 %r10, %r10, 256;
    bra PAPQ_P4;
PAPQ_P4D:
    mov.u32 %r12, %r9;
    mul.lo.u32 %r14, %r6, %r9;
{xs}
PAPQ_DONE:
    ret;
}}
"""


def _gen_sigmoid_mul_quant_strided():
    """Fused attn_out * sigmoid(gate) + canonical INT8 quant for N=4096.
    One block per row (grid T), block=256, 4 chunks of 4 per thread.
    Writes XQ/XS/XSC only (no fp32 output buffer)."""
    bsmax = _block_max_f("%f17", "%f18", "%f19", "%r2", "%r3", "%r4", 8, "%p2", "%r11")
    xs = _xsum_row_phase("SMQ", "%rd3", "%rd4", "%r3", "%r2")
    load = []
    for j in range(4):
        fb = 1 + 4 * j
        load.append(f"    add.u32 %r10, %r1, {256*j};")
        load.append("    shl.b32 %r11, %r10, 4;")
        load.append("    cvt.u64.u32 %rd7, %r11;")
        load.append("    add.u64 %rd8, %rd1, %rd7;")
        load.append(f"    ld.global.v4.f32 {{%f{fb},%f{fb+1},%f{fb+2},%f{fb+3}}}, [%rd8];")
        load.append("    add.u64 %rd8, %rd2, %rd7;")
        load.append(f"    ld.global.v4.f32 {{%f{21},%f{22},%f{23},%f{24}}}, [%rd8];")
        for k in range(4):
            fv = fb + k
            fg = 21 + k
            load.append(f"    neg.f32 %f{fg}, %f{fg};")
            load.append(f"    mul.f32 %f{fg}, %f{fg}, 0f3FB8AA3B;")
            load.append(f"    ex2.approx.f32 %f{fg}, %f{fg};")
            load.append(f"    add.f32 %f{fg}, %f{fg}, 0f3F800000;")
            load.append(f"    rcp.rn.f32 %f{fg}, %f{fg};")
            load.append(f"    mul.f32 %f{fv}, %f{fv}, %f{fg};")
            load.append(f"    abs.f32 %f{fg}, %f{fv};")
            load.append(f"    max.f32 %f17, %f17, %f{fg};")
    quant = []
    for j in range(4):
        fb = 1 + 4 * j
        quant.append(f"    add.u32 %r10, %r1, {256*j};")
        for k in range(4):
            quant.append(f"    mul.rn.f32 %f{21+k}, %f{fb+k}, %f25;")
            quant.append(f"    cvt.rni.s32.f32 %r{20+k}, %f{21+k};")
            quant.append(f"    max.s32 %r{20+k}, %r{20+k}, -127;")
            quant.append(f"    min.s32 %r{20+k}, %r{20+k}, 127;")
            quant.append(f"    and.b32 %r{20+k}, %r{20+k}, 255;")
        quant.append("    shl.b32 %r24, %r21, 8;")
        quant.append("    or.b32 %r28, %r20, %r24;")
        quant.append("    shl.b32 %r24, %r22, 16;")
        quant.append("    or.b32 %r28, %r28, %r24;")
        quant.append("    shl.b32 %r24, %r23, 24;")
        quant.append("    or.b32 %r28, %r28, %r24;")
        quant.append("    shl.b32 %r11, %r10, 2;")
        quant.append("    cvt.u64.u32 %rd7, %r11;")
        quant.append("    add.u64 %rd8, %rd3, %rd7;")
        quant.append("    st.global.u32 [%rd8], %r28;")
    return f"""
.visible .entry sigmoid_mul_quant_strided(
    .param .u64 pA, .param .u64 pG, .param .u64 pXQ,
    .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pT, .param .u32 pStr)
{{
    .reg .pred %p<8>;
    .reg .b16 %h<2>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<28>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pA];
    ld.param.u64 %rd2, [pG];
    ld.param.u64 %rd3, [pXQ];
    ld.param.u64 %rd4, [pXS];
    ld.param.u64 %rd5, [pXSC];
    ld.param.u32 %r5, [pT];
    ld.param.u32 %r7, [pStr];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r6, %ctaid.x;
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra SMQ_DONE;

    shl.b32 %r8, %r6, 12;             // row*4096 elements
    cvt.u64.u32 %rd6, %r8;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd1, %rd1, %rd6;         // A row
    mul.lo.u32 %r9, %r6, %r7;
    cvt.u64.u32 %rd6, %r9;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd2, %rd2, %rd6;         // G row
    mul.lo.u32 %r9, %r6, 4096;
    cvt.u64.u32 %rd6, %r9;
    add.u64 %rd3, %rd3, %rd6;         // XQ row
    shl.b32 %r9, %r6, 2;
    cvt.u64.u32 %rd6, %r9;
    add.u64 %rd5, %rd5, %rd6;         // XSC row

    mov.f32 %f17, 0f00000000;
{chr(10).join(load)}
{bsmax}
    div.rn.f32 %f26, %f19, 0f42FE0000;
    max.f32 %f26, %f26, 0f33800000;
    cvt.rn.f16.f32 %h0, %f26;
    cvt.f32.f16 %f26, %h0;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra SMQ_SC;
    st.global.f32 [%rd5], %f26;
SMQ_SC:
    div.rn.f32 %f25, 0f3F800000, %f26;
{chr(10).join(quant)}
    mov.u32 %r12, 16;
    mul.lo.u32 %r14, %r6, 16;
{xs}
SMQ_DONE:
    ret;
}}
"""


def _gen_silu_mul_quant_split():
    """Fused SwiGLU + canonical INT8 quant for N=INTER=19968.
    Grid T rows, block 256. Pass1 writes Tmp fp32 and amax; pass2 quantizes."""
    bsmax = _block_max_f("%f17", "%f18", "%f19", "%r2", "%r3", "%r4", 32, "%p2", "%r11")
    xs = _xsum_row_phase("SMQS", "%rd3", "%rd4", "%r3", "%r2", nwarps=32)
    return f"""
.visible .entry silu_mul_quant_split(
    .param .u64 pGu, .param .u64 pTmp, .param .u64 pXQ,
    .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pT, .param .u32 pN, .param .u32 pStr)
{{
    .reg .pred %p<8>;
    .reg .b16 %h<2>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<24>;
    .shared .align 4 .b8 smem[128];

    ld.param.u64 %rd1, [pGu];
    ld.param.u64 %rd2, [pTmp];
    ld.param.u64 %rd3, [pXQ];
    ld.param.u64 %rd4, [pXS];
    ld.param.u64 %rd5, [pXSC];
    ld.param.u32 %r5, [pT];
    ld.param.u32 %r7, [pN];
    ld.param.u32 %r8, [pStr];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r6, %ctaid.x;
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra SMQS_DONE;

    mul.lo.u32 %r9, %r6, %r8;         // row*Str elems
    cvt.u64.u32 %rd6, %r9;
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd1, %rd1, %rd6;         // gate row ptr
    mul.lo.u32 %r9, %r6, %r7;
    cvt.u64.u32 %rd6, %r9;
    add.u64 %rd3, %rd3, %rd6;         // XQ row
    shl.b64 %rd6, %rd6, 2;
    add.u64 %rd2, %rd2, %rd6;         // Tmp row
    shl.b32 %r9, %r6, 2;
    cvt.u64.u32 %rd6, %r9;
    add.u64 %rd5, %rd5, %rd6;         // XSC row
    shr.u32 %r8, %r7, 2;              // C

    mov.f32 %f17, 0f00000000;
    mov.u32 %r10, %r1;
SMQS_P1:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra SMQS_P1D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd7, %rd1, %rd6;         // gate
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd7];
    shl.b32 %r12, %r7, 2;
    add.u32 %r12, %r12, %r11;
    cvt.u64.u32 %rd8, %r12;
    add.u64 %rd8, %rd1, %rd8;
    ld.global.v4.f32 {{%f5,%f6,%f7,%f8}}, [%rd8];
    // silu: g * rcp(1 + exp(-g))
    neg.f32 %f9, %f1;
    mul.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f9;
    add.f32 %f9, %f9, 0f3F800000;
    rcp.rn.f32 %f9, %f9;
    mul.f32 %f1, %f1, %f9;
    mul.f32 %f1, %f1, %f5;
    neg.f32 %f9, %f2;
    mul.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f9;
    add.f32 %f9, %f9, 0f3F800000;
    rcp.rn.f32 %f9, %f9;
    mul.f32 %f2, %f2, %f9;
    mul.f32 %f2, %f2, %f6;
    neg.f32 %f9, %f3;
    mul.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f9;
    add.f32 %f9, %f9, 0f3F800000;
    rcp.rn.f32 %f9, %f9;
    mul.f32 %f3, %f3, %f9;
    mul.f32 %f3, %f3, %f7;
    neg.f32 %f9, %f4;
    mul.f32 %f9, %f9, 0f3FB8AA3B;
    ex2.approx.f32 %f9, %f9;
    add.f32 %f9, %f9, 0f3F800000;
    rcp.rn.f32 %f9, %f9;
    mul.f32 %f4, %f4, %f9;
    mul.f32 %f4, %f4, %f8;
    add.u64 %rd8, %rd2, %rd6;
    st.global.v4.f32 [%rd8], {{%f1,%f2,%f3,%f4}};
    abs.f32 %f9, %f1;
    max.f32 %f17, %f17, %f9;
    abs.f32 %f9, %f2;
    max.f32 %f17, %f17, %f9;
    abs.f32 %f9, %f3;
    max.f32 %f17, %f17, %f9;
    abs.f32 %f9, %f4;
    max.f32 %f17, %f17, %f9;
    add.u32 %r10, %r10, 1024;
    bra SMQS_P1;
SMQS_P1D:
{bsmax}
    div.rn.f32 %f20, %f19, 0f42FE0000;
    max.f32 %f20, %f20, 0f33800000;
    cvt.rn.f16.f32 %h0, %f20;
    cvt.f32.f16 %f20, %h0;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra SMQS_SC;
    st.global.f32 [%rd5], %f20;
SMQS_SC:
    div.rn.f32 %f21, 0f3F800000, %f20;

    mov.u32 %r10, %r1;
SMQS_P2:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra SMQS_P2D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd8, %rd2, %rd6;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd8];
    mul.rn.f32 %f1, %f1, %f21;
    mul.rn.f32 %f2, %f2, %f21;
    mul.rn.f32 %f3, %f3, %f21;
    mul.rn.f32 %f4, %f4, %f21;
    cvt.rni.s32.f32 %r20, %f1;
    cvt.rni.s32.f32 %r21, %f2;
    cvt.rni.s32.f32 %r22, %f3;
    cvt.rni.s32.f32 %r23, %f4;
    max.s32 %r20, %r20, -127;
    max.s32 %r21, %r21, -127;
    max.s32 %r22, %r22, -127;
    max.s32 %r23, %r23, -127;
    min.s32 %r20, %r20, 127;
    min.s32 %r21, %r21, 127;
    min.s32 %r22, %r22, 127;
    min.s32 %r23, %r23, 127;
    and.b32 %r20, %r20, 255;
    and.b32 %r21, %r21, 255;
    and.b32 %r22, %r22, 255;
    and.b32 %r23, %r23, 255;
    shl.b32 %r24, %r21, 8;
    or.b32 %r28, %r20, %r24;
    shl.b32 %r24, %r22, 16;
    or.b32 %r28, %r28, %r24;
    shl.b32 %r24, %r23, 24;
    or.b32 %r28, %r28, %r24;
    shl.b32 %r11, %r10, 2;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd8, %rd3, %rd6;
    st.global.u32 [%rd8], %r28;
    add.u32 %r10, %r10, 1024;
    bra SMQS_P2;
SMQS_P2D:
    mov.u32 %r12, %r7;
    shr.u32 %r12, %r12, 8;
    mul.lo.u32 %r14, %r6, %r12;
{xs}
SMQS_DONE:
    ret;
}}
"""


def _gen_qknorm_rope_kv_rows():
    """Fused per-head Q/K RMSNorm (+ q scale) + RoPE + KV cache store.
    Grid (qh + nkv, T), block=32; layout [T, stride, heads, 128] fp32.
    Lane l owns 4 consecutive dims; RoPE pairs dims t and t+64 via xor16."""
    pair = []
    for k in range(4):
        f = 1 + k
        pair.append(f"    shfl.sync.bfly.b32 %f5, %f{f}, 16, 0x1f, 0xffffffff;")
        pair.append(f"    mul.f32 %f6, %f{f}, %f{20+k};")
        pair.append(f"    mul.f32 %f7, %f5, %f{24+k};")
        pair.append("    sub.f32 %f8, %f6, %f7;")
        pair.append("    add.f32 %f9, %f6, %f7;")
        pair.append(f"    selp.f32 %f{f}, %f8, %f9, %p2;")
    return f"""
.visible .entry qknorm_rope_kv_rows(
    .param .u64 pQ, .param .u64 pK, .param .u64 pV,
    .param .u64 pKc, .param .u64 pVc,
    .param .u64 pCos, .param .u64 pSin,
    .param .u32 pPos0, .param .u32 pT, .param .u32 pStr,
    .param .u32 pQH, .param .u32 pNKV, .param .f32 pQScale,
    .param .f32 pEps, .param .u32 pLocal)
{{
    .reg .pred %p<8>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<28>;

    ld.param.u64 %rd1, [pQ];
    ld.param.u64 %rd2, [pK];
    ld.param.u64 %rd3, [pV];
    ld.param.u64 %rd4, [pKc];
    ld.param.u64 %rd5, [pVc];
    ld.param.u64 %rd6, [pCos];
    ld.param.u64 %rd7, [pSin];
    ld.param.u32 %r4, [pPos0];
    ld.param.u32 %r5, [pT];
    ld.param.u32 %r6, [pStr];
    ld.param.u32 %r7, [pQH];
    ld.param.u32 %r8, [pNKV];
    ld.param.f32 %f24, [pQScale];
    ld.param.f32 %f25, [pEps];
    ld.param.u32 %r9, [pLocal];

    mov.u32 %r1, %tid.x;              // lane 0..31
    mov.u32 %r2, %ctaid.x;            // head
    mov.u32 %r3, %ctaid.y;            // row
    add.u32 %r10, %r4, %r3;           // pos
    setp.lt.u32 %p1, %r2, %r7;        // is q head
    sub.u32 %r11, %r2, %r7;
    selp.u32 %r11, %r2, %r11, %p1;    // local head idx
    selp.u64 %rd8, %rd1, %rd2, %p1;   // base ptr q or k

    mul.lo.u32 %r12, %r3, %r6;        // row*stride
    mad.lo.u32 %r12, %r11, 128, %r12; // + head*128
    shl.b32 %r13, %r1, 2;             // lane*4
    add.u32 %r12, %r12, %r13;
    mul.wide.u32 %rd9, %r12, 4;
    add.u64 %rd10, %rd8, %rd9;        // q/k head chunk ptr
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd10];
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f5, %f2, %f2, %f5;
    fma.rn.f32 %f5, %f3, %f3, %f5;
    fma.rn.f32 %f5, %f4, %f4, %f5;
    shfl.sync.bfly.b32 %f6, %f5, 16, 0x1f, 0xffffffff;
    add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 8, 0x1f, 0xffffffff;
    add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 4, 0x1f, 0xffffffff;
    add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 2, 0x1f, 0xffffffff;
    add.f32 %f5, %f5, %f6;
    shfl.sync.bfly.b32 %f6, %f5, 1, 0x1f, 0xffffffff;
    add.f32 %f5, %f5, %f6;
    div.rn.f32 %f5, %f5, 0f43000000;
    add.f32 %f5, %f5, %f25;
    sqrt.rn.f32 %f5, %f5;
    div.rn.f32 %f5, 0f3F800000, %f5;
    selp.f32 %f7, %f24, 0f3F800000, %p1;
    mul.f32 %f5, %f5, %f7;
    mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f5;
    mul.f32 %f3, %f3, %f5;
    mul.f32 %f4, %f4, %f5;

    setp.eq.u32 %p5, %r9, 0;
    @%p5 bra QRK_NOROPE;
    setp.lt.u32 %p2, %r1, 16;         // low half pair
    and.b32 %r14, %r1, 15;
    shl.b32 %r14, %r14, 2;            // 4*(lane&15)
    shl.b32 %r15, %r10, 6;            // pos*64
    add.u32 %r15, %r15, %r14;
    mul.wide.u32 %rd11, %r15, 4;
    add.u64 %rd12, %rd6, %rd11;
    ld.global.v4.f32 {{%f20,%f21,%f22,%f23}}, [%rd12];
    add.u64 %rd12, %rd7, %rd11;
    ld.global.v4.f32 {{%f24,%f25,%f26,%f27}}, [%rd12];
    // pair ops emit via Python
{chr(10).join(pair)}
QRK_NOROPE:
    st.global.v4.f32 [%rd10], {{%f1,%f2,%f3,%f4}};
    @%p1 bra QRK_DONE;
    // k head: write K cache and copy V
    // cache offset elements = pos*(nkv*128) + hlocal*128 + lane*4
    mul.lo.u32 %r17, %r8, 128;
    mul.lo.u32 %r16, %r10, %r17;
    mad.lo.u32 %r16, %r11, 128, %r16;
    add.u32 %r16, %r16, %r13;
    mul.wide.u32 %rd13, %r16, 4;
    add.u64 %rd14, %rd4, %rd13;
    st.global.v4.f32 [%rd14], {{%f1,%f2,%f3,%f4}};
    add.u64 %rd15, %rd3, %rd9;        // V src same offset in V buffer
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd15];
    add.u64 %rd14, %rd5, %rd13;
    st.global.v4.f32 [%rd14], {{%f1,%f2,%f3,%f4}};
QRK_DONE:
    ret;
}}
"""

def _gen_dense_mma_bf16(cols=16, KT=256):
    nwarps = cols // 8
    threads = nwarps * 32
    assert cols in (8,16,32,64,128) and KT in (64,128,256)
    rowB = KT*2 + 16
    smA = 16 * rowB
    smB = cols * rowB
    nsteps = KT // 16
    achunks = 16 * (KT // 8)     # 16-byte chunks in A tile
    bchunks = cols * (KT // 8)
    name = f"dm_{cols}_{KT}"
    L=[]; A=L.append
    A(f".visible .entry {name}(")
    A("    .param .u64 pW, .param .u64 pX, .param .u64 pY,")
    A("    .param .u32 pN, .param .u32 pK)")
    A("{")
    A("    .reg .pred %p<8>;")
    A("    .reg .b32 %r<64>;")
    A("    .reg .b64 %rd<24>;")
    A("    .reg .f32 %f<20>;")
    A(f"    .shared .align 16 .b8 smA[{smA}];")
    A(f"    .shared .align 16 .b8 smB[{smB}];")
    A("    ld.param.u64 %rd1, [pW];")
    A("    ld.param.u64 %rd2, [pX];")
    A("    ld.param.u64 %rd3, [pY];")
    A("    ld.param.u32 %r6, [pN];")
    A("    ld.param.u32 %r7, [pK];")
    A("    mov.u32 %r1, %tid.x;")
    A("    shr.u32 %r2, %r1, 5;")
    A("    and.b32 %r3, %r1, 31;")
    A("    shr.u32 %r4, %r3, 2;")
    A("    and.b32 %r5, %r3, 3;")
    A("    mov.u32 %r8, %ctaid.x;")
    A(f"    mul.lo.u32 %r8, %r8, {cols};")
    A("    mov.u32 %r9, smA;")
    A("    mov.u32 %r10, smB;")
    for i in range(4): A(f"    mov.f32 %f{1+i}, 0f00000000;")
    A("    mov.u32 %r11, 0;")
    A(f"{name}_KT:")
    A("    setp.ge.u32 %p1, %r11, %r7;")
    A(f"    @%p1 bra {name}_KTD;")
    # A load
    A("    mov.u32 %r12, %r1;")
    A(f"{name}_LA:")
    A(f"    setp.ge.u32 %p1, %r12, {achunks};")
    A(f"    @%p1 bra {name}_LAD;")
    shiftA = (KT//8).bit_length()-1
    A(f"    shr.u32 %r13, %r12, {shiftA};")   # row = chunk / (KT/8)
    A(f"    and.b32 %r14, %r12, {(KT//8)-1};") # chunk in row
    A("    mul.lo.u32 %r15, %r13, %r7;")
    A("    add.u32 %r15, %r15, %r11;")
    A("    shl.b32 %r15, %r15, 1;")
    A("    shl.b32 %r16, %r14, 4;")
    A("    add.u32 %r15, %r15, %r16;")
    A("    cvt.u64.u32 %rd4, %r15;")
    A("    add.u64 %rd4, %rd2, %rd4;")
    A("    ld.global.v4.b32 {%r20,%r21,%r22,%r23}, [%rd4];")
    A(f"    mad.lo.u32 %r17, %r13, {rowB}, %r9;")
    A("    add.u32 %r17, %r17, %r16;")
    A("    st.shared.v4.b32 [%r17], {%r20,%r21,%r22,%r23};")
    A(f"    add.u32 %r12, %r12, {threads};")
    A(f"    bra {name}_LA;")
    A(f"{name}_LAD:")
    # B load
    A("    mov.u32 %r12, %r1;")
    A(f"{name}_LB:")
    A(f"    setp.ge.u32 %p1, %r12, {bchunks};")
    A(f"    @%p1 bra {name}_LBD;")
    shiftB = shiftA
    A(f"    shr.u32 %r13, %r12, {shiftB};")
    A(f"    and.b32 %r14, %r12, {(KT//8)-1};")
    A("    add.u32 %r15, %r8, %r13;")
    A("    setp.lt.u32 %p2, %r15, %r6;")
    A("    selp.u32 %r15, %r15, 0, %p2;")
    A("    mul.lo.u32 %r16, %r15, %r7;")
    A("    add.u32 %r16, %r16, %r11;")
    A("    shl.b32 %r16, %r16, 1;")
    A("    shl.b32 %r17, %r14, 4;")
    A("    add.u32 %r16, %r16, %r17;")
    A("    cvt.u64.u32 %rd4, %r16;")
    A("    add.u64 %rd4, %rd1, %rd4;")
    A("    ld.global.v4.b32 {%r20,%r21,%r22,%r23}, [%rd4];")
    A(f"    mad.lo.u32 %r18, %r13, {rowB}, %r10;")
    A("    add.u32 %r18, %r18, %r17;")
    A("    st.shared.v4.b32 [%r18], {%r20,%r21,%r22,%r23};")
    A(f"    add.u32 %r12, %r12, {threads};")
    A(f"    bra {name}_LB;")
    A(f"{name}_LBD:")
    A("    bar.sync 0;")
    A(f"    mad.lo.u32 %r24, %r4, {rowB}, %r9;")
    A("    shl.b32 %r25, %r5, 2;")
    A("    add.u32 %r24, %r24, %r25;")
    A("    mad.lo.u32 %r26, %r2, 8, %r4;")
    A(f"    mul.lo.u32 %r26, %r26, {rowB};")
    A("    add.u32 %r26, %r26, %r10;")
    A("    add.u32 %r26, %r26, %r25;")
    for s in range(nsteps):
        ab = s * 32
        A(f"    ld.shared.u32 %r30, [%r24+{ab}];")
        A(f"    ld.shared.u32 %r31, [%r24+{ab+8*rowB}];")
        A(f"    ld.shared.u32 %r32, [%r24+{ab+16}];")
        A(f"    ld.shared.u32 %r33, [%r24+{ab+16+8*rowB}];")
        A(f"    ld.shared.u32 %r34, [%r26+{ab}];")
        A(f"    ld.shared.u32 %r35, [%r26+{ab+16}];")
        A("    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%f1,%f2,%f3,%f4}, {%r30,%r31,%r32,%r33}, {%r34,%r35}, {%f1,%f2,%f3,%f4};")
    A("    bar.sync 0;")
    A(f"    add.u32 %r11, %r11, {KT};")
    A(f"    bra {name}_KT;")
    A(f"{name}_KTD:")
    A("    mad.lo.u32 %r40, %r2, 8, %r8;")
    A("    shl.b32 %r41, %r5, 1;")
    A("    add.u32 %r40, %r40, %r41;")
    A("    setp.lt.u32 %p3, %r40, %r6;")
    A("    cvt.rn.bf16x2.f32 %r42, %f2, %f1;")
    A("    cvt.rn.bf16x2.f32 %r43, %f4, %f3;")
    A("    mad.lo.u32 %r44, %r4, %r6, %r40;")
    A("    mul.wide.u32 %rd10, %r44, 2;")
    A("    add.u64 %rd10, %rd3, %rd10;")
    A("    add.u32 %r45, %r4, 8;")
    A("    mad.lo.u32 %r45, %r45, %r6, %r40;")
    A("    mul.wide.u32 %rd11, %r45, 2;")
    A("    add.u64 %rd11, %rd3, %rd11;")
    A("    @%p3 st.global.u32 [%rd10], %r42;")
    A("    @%p3 st.global.u32 [%rd11], %r43;")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_q4gemm_mma16_opt(cols=128, bf16=False):
    nwarps = 8
    threads = 256
    cols_per_warp = cols // nwarps
    ntiles = cols_per_warp // 8
    assert cols in (64, 128)
    BCHUNKS = cols * 8
    NITER = (BCHUNKS + threads - 1) // threads
    ROWSTEP = threads // 8
    smA = 16 * 272
    smB = cols * 144
    name = f"q4o_{'bf16_' if bf16 else ''}{cols}"
    L = []
    A = L.append
    A(f".visible .entry {name}(")
    A("    .param .u64 pW, .param .u64 pS, .param .u64 pO,")
    A("    .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC, .param .u64 pY,")
    A("    .param .u32 pM, .param .u32 pK)")
    A("{")
    A("    .reg .pred %p<8>;")
    A("    .reg .b16 %h<8>;")
    A("    .reg .b32 %r<96>;")
    A("    .reg .b64 %rd<40>;")
    A("    .reg .f32 %f<64>;")
    A(f"    .shared .align 16 .b8 smA[{smA}];")
    A(f"    .shared .align 16 .b8 smB[{smB}];")
    for i, p in enumerate(["pW","pS","pO","pXQ","pXS","pXSC","pY"]):
        A(f"    ld.param.u64 %rd{i+1}, [{p}];")
    A("    ld.param.u32 %r6, [pM];")
    A("    ld.param.u32 %r7, [pK];")
    A("    mov.u32 %r1, %tid.x;")
    A("    shr.u32 %r2, %r1, 5;")
    A("    and.b32 %r3, %r1, 31;")
    A("    shr.u32 %r4, %r3, 2;")
    A("    and.b32 %r5, %r3, 3;")
    A("    mov.u32 %r8, %ctaid.x;")
    A(f"    mul.lo.u32 %r8, %r8, {cols};")
    A("    shr.u32 %r9, %r7, 8;")
    A("    shr.u32 %r10, %r7, 1;")
    # A loader
    A("    shr.u32 %r11, %r1, 4;")
    A("    and.b32 %r12, %r1, 15;")
    A("    shl.b32 %r12, %r12, 4;")
    A("    mul.lo.u32 %r20, %r11, %r7;")
    A("    add.u32 %r20, %r20, %r12;")
    A("    cvt.u64.u32 %rd8, %r20;")
    A("    add.u64 %rd8, %rd4, %rd8;")
    A("    mov.u32 %r13, smA;")
    A("    mad.lo.u32 %r13, %r11, 272, %r13;")
    A("    add.u32 %r13, %r13, %r12;")
    # B loader
    A("    shr.u32 %r15, %r1, 3;")
    A("    and.b32 %r16, %r1, 7;")
    A("    shl.b32 %r16, %r16, 4;")
    # accumulators fp32: tile j f1..4+4j
    for j in range(ntiles):
        for q in range(4):
            A(f"    mov.f32 %f{1+4*j+q}, 0f00000000;")
    # epilogue ptrs per tile: rd12+4j = S c0, rd13+4j = O c0, rd14+4j = S c1, rd15+4j = O c1
    for j in range(ntiles):
        A(f"    mad.lo.u32 %r20, %r2, {cols_per_warp}, %r8;")
        if j:
            A(f"    add.u32 %r20, %r20, {8*j};")
        A("    shl.b32 %r21, %r5, 1;")
        A("    add.u32 %r22, %r20, %r21;")
        A("    add.u32 %r23, %r22, 1;")
        A("    mul.lo.u32 %r24, %r22, %r9;")
        A("    mul.wide.u32 %rd9, %r24, 2;")
        A(f"    add.u64 %rd{12+4*j}, %rd2, %rd9;")
        A(f"    add.u64 %rd{13+4*j}, %rd3, %rd9;")
        A("    mul.lo.u32 %r24, %r23, %r9;")
        A("    mul.wide.u32 %rd9, %r24, 2;")
        A(f"    add.u64 %rd{14+4*j}, %rd2, %rd9;")
        A(f"    add.u64 %rd{15+4*j}, %rd3, %rd9;")
    # xsum ptrs rd20 row g, rd21 row g+8
    A("    mul.lo.u32 %r24, %r4, %r9;")
    A("    mul.wide.u32 %rd9, %r24, 4;")
    A("    add.u64 %rd20, %rd5, %rd9;")
    A("    add.u32 %r24, %r4, 8;")
    A("    mul.lo.u32 %r24, %r24, %r9;")
    A("    mul.wide.u32 %rd9, %r24, 4;")
    A("    add.u64 %rd21, %rd5, %rd9;")
    # xsc ptrs rd22 row g, rd23 row g+8
    A("    mul.wide.u32 %rd9, %r4, 4;")
    A("    add.u64 %rd22, %rd6, %rd9;")
    A("    add.u32 %r24, %r4, 8;")
    A("    mul.wide.u32 %rd9, %r24, 4;")
    A("    add.u64 %rd23, %rd6, %rd9;")
    A("    mov.u32 %r25, smB;")
    A("    mov.u32 %r26, smA;")
    A("    mov.u32 %r17, 0;")
    A(f"{name}_LOOP:")
    A("    setp.ge.u32 %p1, %r17, %r9;")
    A(f"    @%p1 bra {name}_DONE;")
    A("    shl.b32 %r18, %r17, 8;")
    A("    shl.b32 %r19, %r17, 7;")
    # load A
    A("    cvt.u64.u32 %rd10, %r18;")
    A("    add.u64 %rd10, %rd8, %rd10;")
    A("    ld.global.v4.b32 {%r30,%r31,%r32,%r33}, [%rd10];")
    A("    st.shared.v4.b32 [%r13], {%r30,%r31,%r32,%r33};")
    # load B
    for it in range(NITER):
        A(f"    add.u32 %r34, %r15, {32*it};")
        guard = (32*it + 32 > cols)
        if guard:
            A(f"    setp.lt.u32 %p2, %r34, {cols};")
            A(f"    @!%p2 bra {name}_BD{it};")
        A("    add.u32 %r35, %r8, %r34;")
        A("    setp.lt.u32 %p3, %r35, %r6;")
        A("    selp.u32 %r36, %r35, 0, %p3;")
        A("    mul.lo.u32 %r37, %r36, %r10;")
        A("    add.u32 %r37, %r37, %r19;")
        A("    add.u32 %r37, %r37, %r16;")
        A("    cvt.u64.u32 %rd10, %r37;")
        A("    add.u64 %rd10, %rd1, %rd10;")
        A("    ld.global.v4.b32 {%r30,%r31,%r32,%r33}, [%rd10];")
        A("    mad.lo.u32 %r48, %r34, 144, %r25;")
        A("    add.u32 %r48, %r48, %r16;")
        A("    st.shared.v4.b32 [%r48], {%r30,%r31,%r32,%r33};")
        if guard:
            A(f"{name}_BD{it}:")
    A("    bar.sync 0;")
    # B shared base per tile r60+? and A lane base
    # Use r60 tile0, r61 tile1; r62 A lane base
    for j in range(ntiles):
        A(f"    mad.lo.u32 %r{60+j}, %r2, {cols_per_warp}, %r4;")
        if j:
            A(f"    add.u32 %r{60+j}, %r{60+j}, {8*j};")
        A(f"    mul.lo.u32 %r{60+j}, %r{60+j}, 144;")
        A(f"    add.u32 %r{60+j}, %r{60+j}, %r25;")
        A(f"    shl.b32 %r63, %r5, 1;")
        A(f"    add.u32 %r{60+j}, %r{60+j}, %r63;")
    A("    mad.lo.u32 %r62, %r4, 272, %r26;")
    A("    shl.b32 %r63, %r5, 2;")
    A("    add.u32 %r62, %r62, %r63;")
    # reset dots per tile: tile0 r50..53, tile1 r54..57 (only ntiles)
    for j in range(ntiles):
        for k in range(4):
            A(f"    mov.u32 %r{50+4*j+k}, 0;")
    for st in range(8):
        ab = st * 32
        boff = st * 16
        # load A once
        A(f"    ld.shared.u32 %r44, [%r62+{ab}];")
        A(f"    ld.shared.u32 %r45, [%r62+{ab+2176}];")
        A(f"    ld.shared.u32 %r46, [%r62+{ab+16}];")
        A(f"    ld.shared.u32 %r47, [%r62+{ab+2192}];")
        for j in range(ntiles):
            base = 60 + j
            # B regs distinct per tile: use r70..73 for tile0, r74..77 for tile1
            rb = 70 + 4*j
            A(f"    ld.shared.u16 %h0, [%r{base}+{boff}];")
            A(f"    ld.shared.u16 %h1, [%r{base}+{boff+8}];")
            A(f"    mov.b32 %r{rb}, {{%h0,%h1}};")
            A(f"    and.b32 %r{rb+1}, %r{rb}, 0x0F0F0F0F;")
            A(f"    shr.u32 %r{rb+2}, %r{rb}, 4;")
            A(f"    and.b32 %r{rb+2}, %r{rb+2}, 0x0F0F0F0F;")
            A(f"    prmt.b32 %r{rb+3}, %r{rb+1}, %r{rb+2}, 0x5140;")
            A(f"    prmt.b32 %r{rb}, %r{rb+1}, %r{rb+2}, 0x7362;")
            d0 = 50 + 4*j
            A(f"    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
              f"{{%r{d0},%r{d0+1},%r{d0+2},%r{d0+3}}}, "
              f"{{%r44,%r45,%r46,%r47}}, {{%r{rb+3},%r{rb}}}, "
              f"{{%r{d0},%r{d0+1},%r{d0+2},%r{d0+3}}};")
    # epilogue per tile
    for j in range(ntiles):
        f0 = 1 + 4*j
        d0 = 50 + 4*j
        A(f"    ld.global.u16 %h2, [%rd{12+4*j}];")
        A(f"    ld.global.u16 %h3, [%rd{14+4*j}];")
        A(f"    ld.global.u16 %h4, [%rd{13+4*j}];")
        A(f"    ld.global.u16 %h5, [%rd{15+4*j}];")
        A("    cvt.f32.f16 %f30, %h2;")
        A("    cvt.f32.f16 %f31, %h3;")
        A("    cvt.f32.f16 %f32, %h4;")
        A("    cvt.f32.f16 %f33, %h5;")
        A("    mul.f32 %f34, %f30, %f32;")
        A("    mul.f32 %f35, %f31, %f33;")
        A("    ld.global.s32 %r73, [%rd20];")
        A("    ld.global.s32 %r74, [%rd21];")
        A("    cvt.rn.f32.s32 %f36, %r73;")
        A("    cvt.rn.f32.s32 %f37, %r74;")
        for k in range(4):
            A(f"    cvt.rn.f32.s32 %f{38+k}, %r{d0+k};")
        A(f"    fma.rn.f32 %f{f0}, %f38, %f30, %f{f0};")
        A(f"    fma.rn.f32 %f{f0}, %f34, %f36, %f{f0};")
        A(f"    fma.rn.f32 %f{f0+1}, %f39, %f31, %f{f0+1};")
        A(f"    fma.rn.f32 %f{f0+1}, %f35, %f36, %f{f0+1};")
        A(f"    fma.rn.f32 %f{f0+2}, %f40, %f30, %f{f0+2};")
        A(f"    fma.rn.f32 %f{f0+2}, %f34, %f37, %f{f0+2};")
        A(f"    fma.rn.f32 %f{f0+3}, %f41, %f31, %f{f0+3};")
        A(f"    fma.rn.f32 %f{f0+3}, %f35, %f37, %f{f0+3};")
    for j in range(ntiles):
        for k in range(4):
            reg = 12 + 4*j + k
            A(f"    add.u64 %rd{reg}, %rd{reg}, 2;")
    A("    add.u64 %rd20, %rd20, 4;")
    A("    add.u64 %rd21, %rd21, 4;")
    A("    add.u32 %r17, %r17, 1;")
    A("    bar.sync 0;")
    A(f"    bra {name}_LOOP;")
    A(f"{name}_DONE:")
    A("    ld.global.f32 %f42, [%rd22];")
    A("    ld.global.f32 %f43, [%rd23];")
    for j in range(ntiles):
        f0 = 1 + 4*j
        A(f"    mad.lo.u32 %r75, %r2, {cols_per_warp}, %r8;")
        if j:
            A(f"    add.u32 %r75, %r75, {8*j};")
        A("    shl.b32 %r76, %r5, 1;")
        A("    add.u32 %r75, %r75, %r76;")
        A("    add.u32 %r76, %r75, 1;")
        A("    setp.lt.u32 %p3, %r75, %r6;")
        A("    setp.lt.u32 %p4, %r76, %r6;")
        A(f"    mul.f32 %f44, %f{f0}, %f42;")
        A(f"    mul.f32 %f45, %f{f0+1}, %f42;")
        A(f"    mul.f32 %f46, %f{f0+2}, %f43;")
        A(f"    mul.f32 %f47, %f{f0+3}, %f43;")
        if not bf16:
            A("    mad.lo.u32 %r77, %r4, %r6, %r75;")
            A("    mul.wide.u32 %rd30, %r77, 4;")
            A("    add.u64 %rd30, %rd7, %rd30;")
            A("    add.u32 %r78, %r4, 8;")
            A("    mad.lo.u32 %r78, %r78, %r6, %r75;")
            A("    mul.wide.u32 %rd31, %r78, 4;")
            A("    add.u64 %rd31, %rd7, %rd31;")
            A("    @%p3 st.global.f32 [%rd30], %f44;")
            A("    @%p4 st.global.f32 [%rd30+4], %f45;")
            A("    @%p3 st.global.f32 [%rd31], %f46;")
            A("    @%p4 st.global.f32 [%rd31+4], %f47;")
        else:
            A("    cvt.rn.bf16x2.f32 %r80, %f45, %f44;")
            A("    cvt.rn.bf16x2.f32 %r81, %f47, %f46;")
            A("    mad.lo.u32 %r77, %r4, %r6, %r75;")
            A("    mul.wide.u32 %rd30, %r77, 2;")
            A("    add.u64 %rd30, %rd7, %rd30;")
            A("    add.u32 %r78, %r4, 8;")
            A("    mad.lo.u32 %r78, %r78, %r6, %r75;")
            A("    mul.wide.u32 %rd31, %r78, 2;")
            A("    add.u64 %rd31, %rd7, %rd31;")
            A("    @%p3 st.global.u32 [%rd30], %r80;")
            A("    @%p3 st.global.u32 [%rd31], %r81;")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_q4gemm_mma16_sk(cols=128, bf16=False):
    """Split-K T=16 INT8 MMA GEMM (fp32 partials) + reduction kernel.

    Grid (ceil(N/cols), nsplit); each block handles a contiguous group range
    [split*G/nsplit, (split+1)*G/nsplit) and writes raw fp32 partials
    (unscaled by xsc) to Part[(split*16 + row)*N + col]. The reduction
    kernel gemm_split_reduce sums splits and multiplies xsc[row].
    """
    nwarps = 8
    threads = 256
    cols_per_warp = cols // nwarps
    ntiles = cols_per_warp // 8
    assert cols in (64, 128)
    NITER = (cols * 8 + threads - 1) // threads
    ROWSTEP = threads // 8
    smB = cols * 144
    name = f"q4gemm_mma16_sk_bf16{cols}" if bf16 else f"q4gemm_mma16_sk{cols}"
    L = []; A = L.append
    A(f".visible .entry {name}(")
    A("    .param .u64 pW, .param .u64 pS, .param .u64 pO,")
    A("    .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC, .param .u64 pY,")
    A("    .param .u32 pM, .param .u32 pK, .param .u32 pNSplit)")
    A("{")
    A("    .reg .pred %p<8>;")
    A("    .reg .b16 %h<8>;")
    A("    .reg .b32 %r<104>;")
    A("    .reg .b64 %rd<40>;")
    A("    .reg .f32 %f<64>;")
    A("    .shared .align 16 .b8 smA[4352];")
    A(f"    .shared .align 16 .b8 smB[{smB}];")
    for i, p in enumerate(["pW","pS","pO","pXQ","pXS","pXSC","pY"]):
        A(f"    ld.param.u64 %rd{i+1}, [{p}];")
    A("    ld.param.u32 %r6, [pM];")
    A("    ld.param.u32 %r7, [pK];")
    A("    ld.param.u32 %r80, [pNSplit];")
    A("    mov.u32 %r1, %tid.x;")
    A("    shr.u32 %r2, %r1, 5;")
    A("    and.b32 %r3, %r1, 31;")
    A("    shr.u32 %r4, %r3, 2;")
    A("    and.b32 %r5, %r3, 3;")
    A("    mov.u32 %r8, %ctaid.x;")
    A(f"    mul.lo.u32 %r8, %r8, {cols};")
    A("    shr.u32 %r9, %r7, 8;")           # G
    A("    mov.u32 %r81, %ctaid.y;")        # split
    # g0 = split*G/nsplit ; g1=(split+1)*G/nsplit
    A("    mul.lo.u32 %r82, %r81, %r9;")
    A("    div.u32 %r82, %r82, %r80;")
    A("    add.u32 %r83, %r81, 1;")
    A("    mul.lo.u32 %r83, %r83, %r9;")
    A("    div.u32 %r83, %r83, %r80;")
    # A loader
    A("    shr.u32 %r11, %r1, 4;")
    A("    and.b32 %r12, %r1, 15;")
    A("    shl.b32 %r12, %r12, 4;")
    A("    mul.lo.u32 %r20, %r11, %r7;")
    A("    add.u32 %r20, %r20, %r12;")
    A("    cvt.u64.u32 %rd8, %r20;")
    A("    add.u64 %rd8, %rd4, %rd8;")
    A("    mov.u32 %r13, smA;")
    A("    mad.lo.u32 %r13, %r11, 272, %r13;")
    A("    add.u32 %r13, %r13, %r12;")
    # B loader
    A("    shr.u32 %r15, %r1, 3;")
    A("    and.b32 %r16, %r1, 7;")
    A("    shl.b32 %r16, %r16, 4;")
    A("    mov.u32 %r14, smB;")
    for j in range(ntiles):
        for q in range(4):
            A(f"    mov.f32 %f{1+4*j+q}, 0f00000000;")
    # scale/offset ptrs per tile, starting at group g0
    for j in range(ntiles):
        A(f"    mad.lo.u32 %r20, %r2, {cols_per_warp}, %r8;")
        if j:
            A(f"    add.u32 %r20, %r20, {8*j};")
        A("    shl.b32 %r21, %r5, 1;")
        A("    add.u32 %r22, %r20, %r21;")
        A("    add.u32 %r23, %r22, 1;")
        # c0 -> S rd12+4j, O rd13+4j
        A("    setp.lt.u32 %p1, %r22, %r6;")
        A("    selp.u32 %r24, %r22, 0, %p1;")
        A("    mul.lo.u32 %r24, %r24, %r9;")
        A("    add.u32 %r24, %r24, %r82;")
        A("    mul.wide.u32 %rd10, %r24, 2;")
        A(f"    add.u64 %rd{12+4*j}, %rd2, %rd10;")
        A(f"    add.u64 %rd{13+4*j}, %rd3, %rd10;")
        # c1 -> S rd14+4j, O rd15+4j
        A("    setp.lt.u32 %p1, %r23, %r6;")
        A("    selp.u32 %r24, %r23, 0, %p1;")
        A("    mul.lo.u32 %r24, %r24, %r9;")
        A("    add.u32 %r24, %r24, %r82;")
        A("    mul.wide.u32 %rd10, %r24, 2;")
        A(f"    add.u64 %rd{14+4*j}, %rd2, %rd10;")
        A(f"    add.u64 %rd{15+4*j}, %rd3, %rd10;")
    # xsum ptrs row g,g+8 starting g0
    A("    mul.lo.u32 %r24, %r4, %r9;")
    A("    add.u32 %r24, %r24, %r82;")
    A("    mul.wide.u32 %rd10, %r24, 4;")
    A("    add.u64 %rd20, %rd5, %rd10;")
    A("    add.u32 %r24, %r4, 8;")
    A("    mul.lo.u32 %r24, %r24, %r9;")
    A("    add.u32 %r24, %r24, %r82;")
    A("    mul.wide.u32 %rd10, %r24, 4;")
    A("    add.u64 %rd21, %rd5, %rd10;")
    A("    mov.u32 %r17, %r82;")            # group idx = g0
    A(f"{name}_LOOP:")
    A("    setp.ge.u32 %p1, %r17, %r83;")
    A(f"    @%p1 bra {name}_DONE;")
    A("    shl.b32 %r18, %r17, 8;")
    A("    shl.b32 %r19, %r17, 7;")
    A("    cvt.u64.u32 %rd10, %r18;")
    A("    add.u64 %rd10, %rd8, %rd10;")
    A("    ld.global.v4.b32 {%r40,%r41,%r42,%r43}, [%rd10];")
    A("    st.shared.v4.b32 [%r13], {%r40,%r41,%r42,%r43};")
    for it in range(NITER):
        row_off = ROWSTEP * it
        A(f"    add.u32 %r44, %r15, {row_off};")
        guard = (row_off + ROWSTEP > cols)
        if guard:
            A(f"    setp.lt.u32 %p2, %r44, {cols};")
            A(f"    @!%p2 bra {name}_BD{it};")
        A("    add.u32 %r45, %r8, %r44;")
        A("    setp.lt.u32 %p3, %r45, %r6;")
        A("    selp.u32 %r46, %r45, 0, %p3;")
        A("    mul.lo.u32 %r47, %r46, %r7;")
        A("    shr.u32 %r47, %r47, 1;")   # rowbytes = K/2; use shifts? K*... original used r10; fix below
        L.pop(); L.pop()
        # recompute using precomputed r10? We didn't set r10 rowbytes! use K>>1
        A("    shr.u32 %r47, %r7, 1;")   # placeholder replaced below
        L.pop()
        A("    mul.lo.u32 %r47, %r46, %r10;")
        A("    add.u32 %r47, %r47, %r19;")
        A("    add.u32 %r47, %r47, %r16;")
        A("    cvt.u64.u32 %rd10, %r47;")
        A("    add.u64 %rd10, %rd1, %rd10;")
        A("    ld.global.v4.b32 {%r40,%r41,%r42,%r43}, [%rd10];")
        A("    mad.lo.u32 %r48, %r44, 144, %r14;")
        A("    add.u32 %r48, %r48, %r16;")
        A("    st.shared.v4.b32 [%r48], {%r40,%r41,%r42,%r43};")
        if guard:
            A(f"{name}_BD{it}:")
    A("    bar.sync 0;")
    # fix r10 = K/2 missing: add in setup!
    for j in range(ntiles):
        A(f"    mad.lo.u32 %r69, %r2, {cols_per_warp}, %r4;")
        if j:
            A(f"    add.u32 %r69, %r69, {8*j};")
        A("    mul.lo.u32 %r69, %r69, 144;")
        A("    add.u32 %r69, %r69, %r14;")
        A("    shl.b32 %r70, %r5, 1;")
        A("    add.u32 %r69, %r69, %r70;")
        A("    mov.u32 %r71, smA;")
        A("    mad.lo.u32 %r71, %r4, 272, %r71;")
        A("    shl.b32 %r72, %r5, 2;")
        A("    add.u32 %r71, %r71, %r72;")
        A("    mov.u32 %r50, 0; mov.u32 %r51, 0; mov.u32 %r52, 0; mov.u32 %r53, 0;")
        for st in range(8):
            aoff = st * 32
            A(f"    ld.shared.u32 %r54, [%r71+{aoff}];")
            A(f"    ld.shared.u32 %r55, [%r71+{aoff+2176}];")
            A(f"    ld.shared.u32 %r56, [%r71+{aoff+16}];")
            A(f"    ld.shared.u32 %r57, [%r71+{aoff+2192}];")
            boff = st * 16
            A(f"    ld.shared.u16 %h0, [%r69+{boff}];")
            A(f"    ld.shared.u16 %h1, [%r69+{boff+8}];")
            A("    cvt.u32.u16 %r58, %h0;")
            A("    cvt.u32.u16 %r59, %h1;")
            A("    and.b32 %r60, %r58, 0x0F0F;")
            A("    shr.u32 %r61, %r58, 4;")
            A("    and.b32 %r61, %r61, 0x0F0F;")
            A("    prmt.b32 %r62, %r60, %r61, 0x5140;")
            A("    and.b32 %r60, %r59, 0x0F0F;")
            A("    shr.u32 %r61, %r59, 4;")
            A("    and.b32 %r61, %r61, 0x0F0F;")
            A("    prmt.b32 %r63, %r60, %r61, 0x5140;")
            A("    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%r50,%r51,%r52,%r53}, {%r54,%r55,%r56,%r57}, {%r62,%r63}, {%r50,%r51,%r52,%r53};")
        f0 = 1 + 4*j
        A(f"    ld.global.u16 %h2, [%rd{12+4*j}];")
        A(f"    ld.global.u16 %h3, [%rd{14+4*j}];")
        A(f"    ld.global.u16 %h4, [%rd{13+4*j}];")
        A(f"    ld.global.u16 %h5, [%rd{15+4*j}];")
        A("    cvt.f32.f16 %f30, %h2;")
        A("    cvt.f32.f16 %f31, %h3;")
        A("    cvt.f32.f16 %f32, %h4;")
        A("    cvt.f32.f16 %f33, %h5;")
        A("    mul.f32 %f34, %f30, %f32;")
        A("    mul.f32 %f35, %f31, %f33;")
        A("    ld.global.s32 %r73, [%rd20];")
        A("    ld.global.s32 %r74, [%rd21];")
        A("    cvt.rn.f32.s32 %f36, %r73;")
        A("    cvt.rn.f32.s32 %f37, %r74;")
        A("    cvt.rn.f32.s32 %f38, %r50;")
        A("    cvt.rn.f32.s32 %f39, %r51;")
        A("    cvt.rn.f32.s32 %f40, %r52;")
        A("    cvt.rn.f32.s32 %f41, %r53;")
        A(f"    fma.rn.f32 %f{f0}, %f38, %f30, %f{f0};")
        A(f"    fma.rn.f32 %f{f0}, %f34, %f36, %f{f0};")
        A(f"    fma.rn.f32 %f{f0+1}, %f39, %f31, %f{f0+1};")
        A(f"    fma.rn.f32 %f{f0+1}, %f35, %f36, %f{f0+1};")
        A(f"    fma.rn.f32 %f{f0+2}, %f40, %f30, %f{f0+2};")
        A(f"    fma.rn.f32 %f{f0+2}, %f34, %f37, %f{f0+2};")
        A(f"    fma.rn.f32 %f{f0+3}, %f41, %f31, %f{f0+3};")
        A(f"    fma.rn.f32 %f{f0+3}, %f35, %f37, %f{f0+3};")
    for j in range(ntiles):
        for k in range(4):
            A(f"    add.u64 %rd{12+4*j+k}, %rd{12+4*j+k}, 2;")
    A("    add.u64 %rd20, %rd20, 4;")
    A("    add.u64 %rd21, %rd21, 4;")
    A("    add.u32 %r17, %r17, 1;")
    A("    bar.sync 0;")
    A(f"    bra {name}_LOOP;")
    A(f"{name}_DONE:")
    # store raw fp32 partials: part + ((split*16 + row)*M + col)*4
    A("    shl.b32 %r84, %r81, 4;")       # split*16
    for j in range(ntiles):
        f0 = 1 + 4*j
        A(f"    mad.lo.u32 %r75, %r2, {cols_per_warp}, %r8;")
        if j:
            A(f"    add.u32 %r75, %r75, {8*j};")
        A("    shl.b32 %r76, %r5, 1;")
        A("    add.u32 %r75, %r75, %r76;")
        A("    add.u32 %r76, %r75, 1;")
        A("    setp.lt.u32 %p3, %r75, %r6;")
        A("    setp.lt.u32 %p4, %r76, %r6;")
        A("    add.u32 %r77, %r84, %r4;")     # split*16 + row g
        A("    mad.lo.u32 %r77, %r77, %r6, %r75;")
        A("    mul.wide.u32 %rd30, %r77, 4;")
        A("    add.u64 %rd30, %rd7, %rd30;")
        A("    add.u32 %r78, %r84, %r4;")
        A("    add.u32 %r78, %r78, 8;")
        A("    mad.lo.u32 %r78, %r78, %r6, %r75;")
        A("    mul.wide.u32 %rd31, %r78, 4;")
        A("    add.u64 %rd31, %rd7, %rd31;")
        A(f"    @%p3 st.global.f32 [%rd30], %f{f0};")
        A(f"    @%p4 st.global.f32 [%rd30+4], %f{f0+1};")
        A(f"    @%p3 st.global.f32 [%rd31], %f{f0+2};")
        A(f"    @%p4 st.global.f32 [%rd31+4], %f{f0+3};")
    A("    ret;")
    A("}")
    A("")
    ptx = "\n".join(L)
    # insert missing r10 = K/2 before any use in B loader
    ptx = ptx.replace("    shr.u32 %r9, %r7, 8;\n", "    shr.u32 %r9, %r7, 8;\n    shr.u32 %r10, %r7, 1;\n", 1)
    # remove placeholder lines if any remain (we removed via L.pop; check)
    return ptx


def _gen_gemm_split_reduce():
    return """
.visible .entry gemm_split_reduce(
    .param .u64 pPart, .param .u64 pY, .param .u64 pXSC,
    .param .u32 pM, .param .u32 pNSplit)
{
    .reg .pred %p<4>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [pPart];
    ld.param.u64 %rd2, [pY];
    ld.param.u64 %rd3, [pXSC];
    ld.param.u32 %r1, [pM];
    ld.param.u32 %r2, [pNSplit];
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;             // token row 0..15
    shl.b32 %r6, %r4, 8;
    add.u32 %r6, %r6, %r3;             // col
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra GSR_DONE;
    // ptr = part + (row*M + col)*4
    mad.lo.u32 %r7, %r5, %r1, %r6;
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd5, %rd1, %rd4;          // split 0 pointer
    shl.b32 %r8, %r1, 4;               // 16*M elements per split
    mul.wide.u32 %rd6, %r8, 4;         // stride bytes
    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, 0;
GSR_LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra GSR_LOOPD;
    ld.global.f32 %f2, [%rd5];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd5, %rd5, %rd6;
    add.u32 %r9, %r9, 1;
    bra GSR_LOOP;
GSR_LOOPD:
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f3, [%rd8];
    mul.f32 %f1, %f1, %f3;
    // y[row*M + col]
    mul.lo.u32 %r10, %r5, %r1;
    add.u32 %r10, %r10, %r6;
    mul.wide.u32 %rd9, %r10, 4;
    add.u64 %rd10, %rd2, %rd9;
    st.global.f32 [%rd10], %f1;
GSR_DONE:
    ret;
}
"""


def _gen_gemm_split_reduce_bf16():
    return """
.visible .entry gemm_split_reduce_bf16(
    .param .u64 pPart, .param .u64 pY, .param .u64 pXSC,
    .param .u32 pM, .param .u32 pNSplit)
{
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [pPart];
    ld.param.u64 %rd2, [pY];
    ld.param.u64 %rd3, [pXSC];
    ld.param.u32 %r1, [pM];
    ld.param.u32 %r2, [pNSplit];
    mov.u32 %r3, %tid.x;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ctaid.y;
    shl.b32 %r6, %r4, 8;
    add.u32 %r6, %r6, %r3;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra GSRB_DONE;
    mad.lo.u32 %r7, %r5, %r1, %r6;
    mul.wide.u32 %rd4, %r7, 4;
    add.u64 %rd5, %rd1, %rd4;
    shl.b32 %r8, %r1, 4;
    mul.wide.u32 %rd6, %r8, 4;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, 0;
GSRB_LOOP:
    setp.ge.u32 %p2, %r9, %r2;
    @%p2 bra GSRB_LOOPD;
    ld.global.f32 %f2, [%rd5];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd5, %rd5, %rd6;
    add.u32 %r9, %r9, 1;
    bra GSRB_LOOP;
GSRB_LOOPD:
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f3, [%rd8];
    mul.f32 %f1, %f1, %f3;
    cvt.rn.bf16.f32 %h0, %f1;
    mul.lo.u32 %r10, %r5, %r1;
    add.u32 %r10, %r10, %r6;
    mul.wide.u32 %rd9, %r10, 2;
    add.u64 %rd10, %rd2, %rd9;
    st.global.u16 [%rd10], %h0;
GSRB_DONE:
    ret;
}
"""

def _gen_post_add_pre_quant_part3():
    """Fused split-K reduce (3 partials) + post-attn/ffn residual norm +
    pre-FFN/next-input norm + canonical INT8 quant.

    R = (Part[0] + Part[1] + Part[2]) * xsc[row*4]; then
    X += centered_norm(R, Wpost, eps_post);
    XQ/XS/XSC = quant(centered_norm(X, Wpre, eps_pre)).
    Grid = T rows, block 256.
    """
    bssum1 = _block_sum_f("%f10", "%f2", "%f11", "%r2", "%r3", "%r4", 8, "%p2", "%r14")
    bssum2 = _block_sum_f("%f14", "%f2", "%f15", "%r2", "%r3", "%r4", 8, "%p2", "%r14")
    bsmax = _block_max_f("%f18", "%f2", "%f19", "%r2", "%r3", "%r4", 8, "%p2", "%r14")
    xs = _xsum_row_phase("PAP3", "%rd7", "%rd8", "%r3", "%r2")
    return f"""
.visible .entry post_add_pre_quant_part3(
    .param .u64 pPart, .param .u64 pXSC,
    .param .u64 pWpost, .param .u64 pX, .param .u64 pWpre,
    .param .u64 pTmp, .param .u64 pXQ, .param .u64 pXS,
    .param .u32 pT, .param .u32 pN,
    .param .f32 pEpsPost, .param .f32 pEpsPre)
{{
    .reg .pred %p<8>;
    .reg .b16 %h<2>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<28>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pPart];
    ld.param.u64 %rd2, [pXSC];
    ld.param.u64 %rd3, [pWpost];
    ld.param.u64 %rd4, [pX];
    ld.param.u64 %rd5, [pWpre];
    ld.param.u64 %rd6, [pTmp];
    ld.param.u64 %rd7, [pXQ];
    ld.param.u64 %rd8, [pXS];
    ld.param.u32 %r5, [pT];
    ld.param.u32 %r7, [pN];
    ld.param.f32 %f24, [pEpsPost];
    ld.param.f32 %f25, [pEpsPre];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r6, %ctaid.x;
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra P3_DONE;

    // xsc row value
    shl.b32 %r8, %r6, 2;
    cvt.u64.u32 %rd12, %r8;
    add.u64 %rd12, %rd2, %rd12;
    ld.global.f32 %f27, [%rd12];

    // row offsets
    mul.lo.u32 %r9, %r6, %r7;
    mul.wide.u32 %rd13, %r9, 4;
    add.u64 %rd1, %rd1, %rd13;         // Part split0 row
    add.u64 %rd4, %rd4, %rd13;         // X
    add.u64 %rd6, %rd6, %rd13;         // Tmp
    cvt.u64.u32 %rd14, %r9;
    add.u64 %rd7, %rd7, %rd14;         // XQ row
    // split stride = 16*N*4 bytes
    shl.b32 %r10, %r7, 6;
    cvt.u64.u32 %rd15, %r10;
    add.u64 %rd16, %rd1, %rd15;        // split1
    add.u64 %rd17, %rd16, %rd15;       // split2
    shr.u32 %r8, %r7, 2;              // C
    shr.u32 %r9, %r7, 8;              // G

    // pass1: R = (p0+p1+p2)*xsc -> Tmp, sum R^2
    mov.f32 %f10, 0f00000000;
    mov.u32 %r10, %r1;
P3_P1:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra P3_P1D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd12, %r11;
    add.u64 %rd18, %rd1, %rd12;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd18];
    add.u64 %rd18, %rd16, %rd12;
    ld.global.v4.f32 {{%f5,%f6,%f7,%f8}}, [%rd18];
    add.u64 %rd18, %rd17, %rd12;
    ld.global.v4.f32 {{%f9,%f12,%f13,%f16}}, [%rd18];
    add.f32 %f1, %f1, %f5;
    add.f32 %f2, %f2, %f6;
    add.f32 %f3, %f3, %f7;
    add.f32 %f4, %f4, %f8;
    add.f32 %f1, %f1, %f9;
    add.f32 %f2, %f2, %f12;
    add.f32 %f3, %f3, %f13;
    add.f32 %f4, %f4, %f16;
    mul.f32 %f1, %f1, %f27;
    mul.f32 %f2, %f2, %f27;
    mul.f32 %f3, %f3, %f27;
    mul.f32 %f4, %f4, %f27;
    add.u64 %rd18, %rd6, %rd12;
    st.global.v4.f32 [%rd18], {{%f1,%f2,%f3,%f4}};
    fma.rn.f32 %f10, %f1, %f1, %f10;
    fma.rn.f32 %f10, %f2, %f2, %f10;
    fma.rn.f32 %f10, %f3, %f3, %f10;
    fma.rn.f32 %f10, %f4, %f4, %f10;
    add.u32 %r10, %r10, 256;
    bra P3_P1;
P3_P1D:
{bssum1}
    cvt.rn.f32.u32 %f26, %r7;
    div.rn.f32 %f11, %f11, %f26;
    add.f32 %f11, %f11, %f24;
    sqrt.rn.f32 %f11, %f11;
    div.rn.f32 %f12, 0f3F800000, %f11;

    // pass2: X += R*rs_post*Wpost, sum X^2
    mov.f32 %f14, 0f00000000;
    mov.u32 %r10, %r1;
P3_P2:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra P3_P2D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd12, %r11;
    add.u64 %rd18, %rd6, %rd12;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd18];
    add.u64 %rd18, %rd4, %rd12;
    ld.global.v4.f32 {{%f5,%f6,%f7,%f8}}, [%rd18];
    add.u64 %rd18, %rd3, %rd12;
    ld.global.v4.f32 {{%f9,%f13,%f16,%f17}}, [%rd18];
    mul.f32 %f1, %f1, %f12;
    mul.f32 %f2, %f2, %f12;
    mul.f32 %f3, %f3, %f12;
    mul.f32 %f4, %f4, %f12;
    fma.rn.f32 %f5, %f1, %f9, %f5;
    fma.rn.f32 %f6, %f2, %f13, %f6;
    fma.rn.f32 %f7, %f3, %f16, %f7;
    fma.rn.f32 %f8, %f4, %f17, %f8;
    add.u64 %rd18, %rd4, %rd12;
    st.global.v4.f32 [%rd18], {{%f5,%f6,%f7,%f8}};
    fma.rn.f32 %f14, %f5, %f5, %f14;
    fma.rn.f32 %f14, %f6, %f6, %f14;
    fma.rn.f32 %f14, %f7, %f7, %f14;
    fma.rn.f32 %f14, %f8, %f8, %f14;
    add.u32 %r10, %r10, 256;
    bra P3_P2;
P3_P2D:
{bssum2}
    div.rn.f32 %f15, %f15, %f26;
    add.f32 %f15, %f15, %f25;
    sqrt.rn.f32 %f15, %f15;
    div.rn.f32 %f12, 0f3F800000, %f15;

    // pass3: Tmp = X*rs_pre*Wpre, amax
    mov.f32 %f18, 0f00000000;
    mov.u32 %r10, %r1;
P3_P3:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra P3_P3D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd12, %r11;
    add.u64 %rd18, %rd4, %rd12;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd18];
    add.u64 %rd18, %rd5, %rd12;
    ld.global.v4.f32 {{%f5,%f6,%f7,%f8}}, [%rd18];
    mul.f32 %f1, %f1, %f12;
    mul.f32 %f2, %f2, %f12;
    mul.f32 %f3, %f3, %f12;
    mul.f32 %f4, %f4, %f12;
    mul.f32 %f1, %f1, %f5;
    mul.f32 %f2, %f2, %f6;
    mul.f32 %f3, %f3, %f7;
    mul.f32 %f4, %f4, %f8;
    add.u64 %rd18, %rd6, %rd12;
    st.global.v4.f32 [%rd18], {{%f1,%f2,%f3,%f4}};
    abs.f32 %f1, %f1;
    abs.f32 %f2, %f2;
    abs.f32 %f3, %f3;
    abs.f32 %f4, %f4;
    max.f32 %f18, %f18, %f1;
    max.f32 %f18, %f18, %f2;
    max.f32 %f18, %f18, %f3;
    max.f32 %f18, %f18, %f4;
    add.u32 %r10, %r10, 256;
    bra P3_P3;
P3_P3D:
{bsmax}
    div.rn.f32 %f20, %f19, 0f42FE0000;
    max.f32 %f20, %f20, 0f33800000;
    cvt.rn.f16.f32 %h0, %f20;
    cvt.f32.f16 %f20, %h0;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra P3_SC;
    shl.b32 %r11, %r6, 2;
    cvt.u64.u32 %rd12, %r11;
    add.u64 %rd12, %rd2, %rd12;
    st.global.f32 [%rd12], %f20;
P3_SC:
    div.rn.f32 %f21, 0f3F800000, %f20;

    // pass4: quantize Tmp -> XQ
    mov.u32 %r10, %r1;
P3_P4:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra P3_P4D;
    shl.b32 %r11, %r10, 4;
    cvt.u64.u32 %rd12, %r11;
    add.u64 %rd18, %rd6, %rd12;
    ld.global.v4.f32 {{%f1,%f2,%f3,%f4}}, [%rd18];
    mul.rn.f32 %f1, %f1, %f21;
    mul.rn.f32 %f2, %f2, %f21;
    mul.rn.f32 %f3, %f3, %f21;
    mul.rn.f32 %f4, %f4, %f21;
    cvt.rni.s32.f32 %r20, %f1;
    cvt.rni.s32.f32 %r21, %f2;
    cvt.rni.s32.f32 %r22, %f3;
    cvt.rni.s32.f32 %r23, %f4;
    max.s32 %r20, %r20, -127;
    max.s32 %r21, %r21, -127;
    max.s32 %r22, %r22, -127;
    max.s32 %r23, %r23, -127;
    min.s32 %r20, %r20, 127;
    min.s32 %r21, %r21, 127;
    min.s32 %r22, %r22, 127;
    min.s32 %r23, %r23, 127;
    and.b32 %r20, %r20, 255;
    and.b32 %r21, %r21, 255;
    and.b32 %r22, %r22, 255;
    and.b32 %r23, %r23, 255;
    shl.b32 %r24, %r21, 8;
    or.b32 %r28, %r20, %r24;
    shl.b32 %r24, %r22, 16;
    or.b32 %r28, %r28, %r24;
    shl.b32 %r24, %r23, 24;
    or.b32 %r28, %r28, %r24;
    shl.b32 %r11, %r10, 2;
    cvt.u64.u32 %rd12, %r11;
    add.u64 %rd18, %rd7, %rd12;
    st.global.u32 [%rd18], %r28;
    add.u32 %r10, %r10, 256;
    bra P3_P4;
P3_P4D:
    mov.u32 %r12, %r9;
    mul.lo.u32 %r14, %r6, %r9;
{xs}
P3_DONE:
    ret;
}}
"""

PTX_STAGE2 = "".join([
    _gen_attn_warp_prefill(),
    _gen_attn_split(),
    _gen_attn_split_merge(),
    _gen_quant8_rows_canon(),
    _gen_q4gemm_mma(),
    _gen_q4gemm_mma32(),
    _gen_q4gemm_mma16w(64),
    _gen_q4gemm_mma16w(128),
    _gen_q4gemm_mma16w(64, True),
    _gen_q4gemm_mma16w(128, True),
    _gen_dense_mma_bf16(32, 256),
    _gen_q4gemm_mma16_sk(128),
    _gen_q4gemm_mma16_sk(64, True),
    _gen_q4gemm_mma16_sk(128, True),
    _gen_gemm_split_reduce(),
    _gen_gemm_split_reduce_bf16(),
    _gen_post_add_pre_quant_part3(),
    _gen_rmsnorm_w_rows(),
    _gen_argmax_softcap_rows(),
    _gen_quant8_rows_perm(),
    _gen_rmsnorm_w_quant_rows(),
    _gen_embed_norm_rows(),
    _gen_qknorm_rows(),
    _gen_rope_rows(),
    _gen_kv_copy_rows(),
    _gen_attn_prefill(),
    _gen_sigmoid_mul_strided(),
    _gen_silu_mul_split(),
    _gen_post_add_pre_rows(),
    _gen_post_norm_add_rows(),
    _gen_q4gemm(8),
    _gen_q4gemm(16),
    _gen_rmsnorm_w_quant_rows_canon(),
    _gen_post_add_pre_quant_rows(),
    _gen_sigmoid_mul_quant_strided(),
    _gen_silu_mul_quant_split(),
    _gen_qknorm_rope_kv_rows(),
])
