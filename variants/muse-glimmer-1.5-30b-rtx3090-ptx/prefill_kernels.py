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


PTX_STAGE2 = "".join([
    _gen_attn_warp_prefill(),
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
])
