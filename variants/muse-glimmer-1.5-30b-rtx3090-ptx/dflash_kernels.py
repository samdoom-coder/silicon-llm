#!/usr/bin/env python3
"""Stage 4 DFlash-2 drafter kernels for Muse Glimmer 1.5 30B on SM86.

Hand-written PTX helpers for the INT4 W4A16 (BF16 activation) 5-layer
draft model: tensor-core W4A16 GEMM, dense BF16 projection, BF16 RMSNorm,
raw embedding gather, grouped dynamic conv, Q/K RMSNorm + RoPE, ring-KV
append and sliding-window block attention, SwiGLU, LM-head top-16 and the
candidate selector. All activations are BF16 (rounded like the reference).
"""
from prefill_kernels import _block_max_f, _xsum_row_phase

HIDDEN = 6656
INTER = 19968
KV_DIM = 1024
VOCAB = 202048
MASK_ID = 201818


def _gen_w4a16_mma16(cols=128):
    """W4A16 tensor-core GEMM, M=16 fixed rows, 8 warps, cols output cols/block.

    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 with on-the-fly
    fractional_q4 -> BF16 dequantisation. Inputs: W packed [N,K/2] uint8,
    S/O [N,K/256] fp16 (dequant (q+offset)*scale), X [16,K] BF16, Y [16,N] BF16.
    Grid: ceil(N/cols) blocks, block=256.
    """
    nwarps = 8
    threads = nwarps * 32
    cols_per_warp = cols // nwarps
    ntiles = cols_per_warp // 8
    assert cols in (64, 128) and cols_per_warp % 8 == 0
    NITER_B = (cols * 8 + threads - 1) // threads
    ROWSTEP = threads // 8
    smA = 16 * 528
    smB = cols * 144
    name = f"w4a16_mma16_c{cols}"
    L = []
    A = L.append
    A(f".visible .entry {name}(")
    A("    .param .u64 pW, .param .u64 pS, .param .u64 pO,")
    A("    .param .u64 pX, .param .u64 pY,")
    A("    .param .u32 pM, .param .u32 pK)")
    A("{")
    A("    .reg .pred %p<8>;")
    A("    .reg .b16 %h<16>;")
    A("    .reg .b32 %r<128>;")
    A("    .reg .b64 %rd<40>;")
    A("    .reg .f32 %f<64>;")
    A(f"    .shared .align 16 .b8 smA[{smA}];")
    A(f"    .shared .align 16 .b8 smB[{smB}];")
    for i, p in enumerate(["pW", "pS", "pO", "pX", "pY"]):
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
    # A global pointers: iter0 rows 0..7, iter1 rows 8..15
    A("    shr.u32 %r12, %r1, 5;")
    A("    and.b32 %r13, %r1, 31;")
    A("    shl.b32 %r14, %r13, 4;")
    A("    mul.lo.u32 %r15, %r12, %r7;")
    A("    shl.b32 %r15, %r15, 1;")
    A("    add.u32 %r15, %r15, %r14;")
    A("    cvt.u64.u32 %rd8, %r15;")
    A("    add.u64 %rd8, %rd4, %rd8;")
    A("    mov.u32 %r16, smA;")
    A("    mad.lo.u32 %r16, %r12, 528, %r16;")
    A("    add.u32 %r16, %r16, %r14;")
    A("    mul.lo.u32 %r17, %r7, 16;")
    A("    cvt.u64.u32 %rd9, %r17;")
    A("    add.u64 %rd9, %rd8, %rd9;")
    A("    add.u32 %r17, %r16, 4224;")
    # B loader
    A("    shr.u32 %r18, %r1, 3;")
    A("    and.b32 %r19, %r1, 7;")
    A("    shl.b32 %r19, %r19, 4;")
    A("    mov.u32 %r20, smB;")
    for j in range(ntiles):
        for q in range(4):
            A(f"    mov.f32 %f{1+4*j+q}, 0f00000000;")
    for j in range(ntiles):
        A(f"    mad.lo.u32 %r21, %r2, {cols_per_warp}, %r8;")
        if j:
            A(f"    add.u32 %r21, %r21, {8*j};")
        A("    add.u32 %r21, %r21, %r4;")
        A("    setp.lt.u32 %p1, %r21, %r6;")
        A("    selp.u32 %r22, %r21, 0, %p1;")
        A("    mul.lo.u32 %r23, %r22, %r9;")
        A("    mul.wide.u32 %rd10, %r23, 2;")
        A(f"    add.u64 %rd{12+2*j}, %rd2, %rd10;")
        A(f"    add.u64 %rd{13+2*j}, %rd3, %rd10;")
    A("    mov.u32 %r24, 0;")
    A(f"{name}_LOOP:")
    A("    setp.ge.u32 %p1, %r24, %r9;")
    A(f"    @%p1 bra {name}_DONE;")
    A("    mul.lo.u32 %r25, %r24, 512;")
    A("    mul.lo.u32 %r26, %r24, 128;")
    A("    cvt.u64.u32 %rd11, %r25;")
    A("    add.u64 %rd11, %rd8, %rd11;")
    A("    ld.global.v4.b32 {%r30,%r31,%r32,%r33}, [%rd11];")
    A("    st.shared.v4.b32 [%r16], {%r30,%r31,%r32,%r33};")
    A("    cvt.u64.u32 %rd11, %r25;")
    A("    add.u64 %rd11, %rd9, %rd11;")
    A("    ld.global.v4.b32 {%r30,%r31,%r32,%r33}, [%rd11];")
    A("    st.shared.v4.b32 [%r17], {%r30,%r31,%r32,%r33};")
    for it in range(NITER_B):
        row_off = ROWSTEP * it
        A(f"    add.u32 %r34, %r18, {row_off};")
        guard = (row_off + ROWSTEP > cols)
        if guard:
            A(f"    setp.lt.u32 %p2, %r34, {cols};")
            A(f"    @!%p2 bra {name}_BD{it};")
        A("    add.u32 %r35, %r8, %r34;")
        A("    setp.lt.u32 %p3, %r35, %r6;")
        A("    selp.u32 %r36, %r35, 0, %p3;")
        A("    mul.lo.u32 %r37, %r36, %r10;")
        A("    add.u32 %r37, %r37, %r26;")
        A("    add.u32 %r37, %r37, %r19;")
        A("    cvt.u64.u32 %rd11, %r37;")
        A("    add.u64 %rd11, %rd1, %rd11;")
        A("    ld.global.v4.b32 {%r30,%r31,%r32,%r33}, [%rd11];")
        A("    mad.lo.u32 %r38, %r34, 144, %r20;")
        A("    add.u32 %r38, %r38, %r19;")
        A("    st.shared.v4.b32 [%r38], {%r30,%r31,%r32,%r33};")
        if guard:
            A(f"{name}_BD{it}:")
    A("    bar.sync 0;")
    for j in range(ntiles):
        A(f"    ld.global.u16 %h0, [%rd{12+2*j}];")
        A(f"    ld.global.u16 %h1, [%rd{13+2*j}];")
        A("    cvt.f32.f16 %f20, %h0;")
        A("    cvt.f32.f16 %f21, %h1;")
        A(f"    mad.lo.u32 %r40, %r2, {cols_per_warp}, %r4;")
        if j:
            A(f"    add.u32 %r40, %r40, {8*j};")
        A("    mul.lo.u32 %r40, %r40, 144;")
        A("    add.u32 %r40, %r40, %r20;")
        A("    add.u32 %r40, %r40, %r5;")
        A("    mov.u32 %r42, smA;")
        A("    mad.lo.u32 %r42, %r4, 528, %r42;")
        A("    shl.b32 %r43, %r5, 2;")
        A("    add.u32 %r42, %r42, %r43;")
        for ks in range(16):
            ab = ks * 32
            A(f"    ld.shared.u32 %r44, [%r42+{ab}];")
            A(f"    ld.shared.u32 %r45, [%r42+{ab+4224}];")
            A(f"    ld.shared.u32 %r46, [%r42+{ab+16}];")
            A(f"    ld.shared.u32 %r47, [%r42+{ab+4240}];")
            bb = ks * 8
            A(f"    ld.shared.u8 %r48, [%r40+{bb}];")
            A(f"    ld.shared.u8 %r49, [%r40+{bb+4}];")
            for src, dst, k in (("%r48", "%r50", 0), ("%r49", "%r51", 1)):
                q0, q1 = 52 + 4 * k, 53 + 4 * k
                f0, f1 = 22 + 3 * k, 23 + 3 * k
                A(f"    and.b32 %r{q0}, {src}, 15;")
                A(f"    shr.u32 %r{q1}, {src}, 4;")
                A(f"    cvt.rn.f32.u32 %f{f0}, %r{q0};")
                A(f"    cvt.rn.f32.u32 %f{f1}, %r{q1};")
                A(f"    add.f32 %f{f0}, %f{f0}, %f21;")
                A(f"    add.f32 %f{f1}, %f{f1}, %f21;")
                A(f"    mul.f32 %f{f0}, %f{f0}, %f20;")
                A(f"    mul.f32 %f{f1}, %f{f1}, %f20;")
                A(f"    cvt.rn.bf16x2.f32 {dst}, %f{f1}, %f{f0};")
            f0 = 1 + 4 * j
            A(f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
              f"{{%f{f0},%f{f0+1},%f{f0+2},%f{f0+3}}}, "
              f"{{%r44,%r45,%r46,%r47}}, {{%r50,%r51}}, "
              f"{{%f{f0},%f{f0+1},%f{f0+2},%f{f0+3}}};")
    for j in range(ntiles):
        A(f"    add.u64 %rd{12+2*j}, %rd{12+2*j}, 2;")
        A(f"    add.u64 %rd{13+2*j}, %rd{13+2*j}, 2;")
    A("    add.u32 %r24, %r24, 1;")
    A("    bar.sync 0;")
    A(f"    bra {name}_LOOP;")
    A(f"{name}_DONE:")
    for j in range(ntiles):
        f0 = 1 + 4 * j
        A(f"    mad.lo.u32 %r60, %r2, {cols_per_warp}, %r8;")
        if j:
            A(f"    add.u32 %r60, %r60, {8*j};")
        A("    shl.b32 %r61, %r5, 1;")
        A("    add.u32 %r60, %r60, %r61;")
        A("    setp.lt.u32 %p4, %r60, %r6;")
        A(f"    cvt.rn.bf16x2.f32 %r62, %f{f0+1}, %f{f0};")
        A(f"    cvt.rn.bf16x2.f32 %r63, %f{f0+3}, %f{f0+2};")
        A("    mad.lo.u32 %r64, %r4, %r6, %r60;")
        A("    mul.wide.u32 %rd20, %r64, 2;")
        A("    add.u64 %rd20, %rd5, %rd20;")
        A("    add.u32 %r65, %r4, 8;")
        A("    mad.lo.u32 %r65, %r65, %r6, %r60;")
        A("    mul.wide.u32 %rd21, %r65, 2;")
        A("    add.u64 %rd21, %rd5, %rd21;")
        A("    @%p4 st.global.u32 [%rd20], %r62;")
        A("    @%p4 st.global.u32 [%rd21], %r63;")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_dense_bf16_m16():
    """Dense BF16 GEMM: X [16,K] BF16 * W [N,K] ^T -> Y [16,N] BF16.

    One warp per output column; block = 8 warps (8 columns); grows K in
    256-element shared tiles and accumulates the 16 rows in fp32 with the
    same per-lane stride-32 order + shfl_down tree as the reference
    selector projection (one BF16 rounding on output). Grid: ceil(N/8).
    """
    L = []
    A = L.append
    A(".visible .entry dense_bf16_m16(")
    A("    .param .u64 pW, .param .u64 pX, .param .u64 pY,")
    A("    .param .u32 pN, .param .u32 pK)")
    A("{")
    A("    .reg .pred %p<6>;")
    A("    .reg .b16 %h<16>;")
    A("    .reg .b32 %r<64>;")
    A("    .reg .b64 %rd<16>;")
    A("    .reg .f32 %f<64>;")
    A("    .shared .align 16 .b8 smX[8448];")
    A("    ld.param.u64 %rd1, [pW];")
    A("    ld.param.u64 %rd2, [pX];")
    A("    ld.param.u64 %rd3, [pY];")
    A("    ld.param.u32 %r6, [pN];")
    A("    ld.param.u32 %r7, [pK];")
    A("    mov.u32 %r1, %tid.x;")
    A("    shr.u32 %r2, %r1, 5;")
    A("    and.b32 %r3, %r1, 31;")
    A("    mov.u32 %r8, %ctaid.x;")
    A("    mad.lo.u32 %r9, %r8, 8, %r2;")     # column n
    A("    shr.u32 %r10, %r1, 5;")
    A("    and.b32 %r11, %r1, 31;")
    A("    shl.b32 %r12, %r11, 4;")          # chunk*16
    A("    mul.lo.u32 %r13, %r10, %r7;")
    A("    shl.b32 %r13, %r13, 1;")
    A("    add.u32 %r13, %r13, %r12;")
    A("    cvt.u64.u32 %rd4, %r13;")
    A("    add.u64 %rd4, %rd2, %rd4;")       # X read ptr rows 0..7
    A("    mov.u32 %r14, smX;")
    A("    mad.lo.u32 %r14, %r10, 528, %r14;")
    A("    add.u32 %r14, %r14, %r12;")
    A("    mul.lo.u32 %r15, %r7, 16;")
    A("    cvt.u64.u32 %rd5, %r15;")
    A("    add.u64 %rd5, %rd4, %rd5;")       # X rows 8..15
    A("    add.u32 %r15, %r14, 4224;")
    # weight row pointer
    A("    setp.lt.u32 %p1, %r9, %r6;")
    A("    selp.u32 %r16, %r9, 0, %p1;")
    A("    mul.lo.u32 %r17, %r16, %r7;")
    A("    shl.b32 %r17, %r17, 1;")
    A("    cvt.u64.u32 %rd6, %r17;")
    A("    add.u64 %rd6, %rd1, %rd6;")
    for r in range(16):
        A(f"    mov.f32 %f{1+r}, 0f00000000;")
    A("    mov.u32 %r20, 0;")                 # ktile byte offset (0,512,1024...)
    A("DBF_LOOP:")
    A("    shl.b32 %r21, %r20, 1;")          # ktile index*2? use elem offset
    # loop while ktile index*256 < K: keep r20 = ktile elem offset
    A("    setp.ge.u32 %p2, %r20, %r7;")
    A("    @%p2 bra DBF_DONE;")
    # load X tile: rows 0..7 and 8..15; global offset = ktile*2 bytes
    A("    shl.b32 %r22, %r20, 1;")          # ktile*2 bytes
    A("    cvt.u64.u32 %rd7, %r22;")
    A("    add.u64 %rd8, %rd4, %rd7;")
    A("    add.u64 %rd9, %rd5, %rd7;")
    A("    ld.global.v4.b32 {%r30,%r31,%r32,%r33}, [%rd8];")
    A("    st.shared.v4.b32 [%r14], {%r30,%r31,%r32,%r33};")
    A("    ld.global.v4.b32 {%r30,%r31,%r32,%r33}, [%rd9];")
    A("    st.shared.v4.b32 [%r15], {%r30,%r31,%r32,%r33};")
    A("    bar.sync 0;")
    # 8 kk steps: k_local = kk*32 + lane
    A("    mov.u32 %r23, 0;")
    A("DBF_KK:")
    A("    setp.ge.u32 %p2, %r23, 8;")
    A("    @%p2 bra DBF_KKD;")
    A("    shl.b32 %r24, %r23, 5;")
    A("    add.u32 %r25, %r24, %r3;")        # k_local
    # weight at col n, k = ktile + k_local
    A("    add.u32 %r26, %r20, %r25;")
    A("    shl.b32 %r27, %r26, 1;")
    A("    cvt.u64.u32 %rd7, %r27;")
    A("    add.u64 %rd8, %rd6, %rd7;")
    A("    ld.global.u16 %h0, [%rd8];")
    A("    cvt.f32.bf16 %f30, %h0;")
    # shared X address for row r: smX + r*528 + k_local*2
    A("    shl.b32 %r28, %r25, 1;")
    A("    mov.u32 %r29, smX;")
    A("    add.u32 %r28, %r29, %r28;")
    for r in range(16):
        A(f"    ld.shared.u16 %h1, [%r28+{r*528}];")
        A("    cvt.f32.bf16 %f31, %h1;")
        A(f"    fma.rn.f32 %f{1+r}, %f30, %f31, %f{1+r};")
    A("    add.u32 %r23, %r23, 1;")
    A("    bra DBF_KK;")
    A("DBF_KKD:")
    A("    bar.sync 0;")
    A("    add.u32 %r20, %r20, 256;")
    A("    bra DBF_LOOP;")
    A("DBF_DONE:")
    # warp reduce each of 16 accumulators (shfl_down 16..1)
    for r in range(16):
        for off in (16, 8, 4, 2, 1):
            A(f"    shfl.sync.down.b32 %f32, %f{1+r}, {off}, 0x1f, 0xffffffff;")
            A(f"    add.f32 %f{1+r}, %f{1+r}, %f32;")
    A("    setp.eq.u32 %p3, %r3, 0;")
    A("    @!%p3 bra DBF_RET;")
    A("    @!%p1 bra DBF_RET;")
    # store 16 values y[r*N + n] bf16 (n = r9)
    A("    mul.wide.u32 %rd10, %r9, 2;")
    A("    add.u64 %rd10, %rd3, %rd10;")
    A("    mul.lo.u32 %r40, %r6, 2;")         # row stride bytes
    for r in range(16):
        A(f"    cvt.rn.bf16.f32 %h2, %f{1+r};")
        if r == 0:
            A("    st.global.u16 [%rd10], %h2;")
        else:
            A("    cvt.u64.u32 %rd11, %r40;")
            A("    add.u64 %rd10, %rd10, %rd11;")
            A("    st.global.u16 [%rd10], %h2;")
    A("DBF_RET:")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_rmsnorm_bf16_rows():
    """Plain BF16 RMSNorm: Y[t,i] = bf16(x*inv*gain), inv = rsqrt(mean(x^2)+eps).

    Grid = T rows, block = 256 (8 warps). Weight/output BF16, eps=1e-5.
    """
    L = []
    A = L.append
    A(".visible .entry rmsnorm_bf16_rows(")
    A("    .param .u64 pX, .param .u64 pW, .param .u64 pY,")
    A("    .param .u32 pT, .param .u32 pN, .param .f32 pEps)")
    A("{")
    A("    .reg .pred %p<6>;")
    A("    .reg .b16 %h<4>;")
    A("    .reg .b32 %r<32>;")
    A("    .reg .b64 %rd<16>;")
    A("    .reg .f32 %f<16>;")
    A("    .shared .align 4 .b8 smem[64];")
    A("    ld.param.u64 %rd1, [pX];")
    A("    ld.param.u64 %rd2, [pW];")
    A("    ld.param.u64 %rd3, [pY];")
    A("    ld.param.u32 %r1, [pT];")
    A("    ld.param.u32 %r2, [pN];")
    A("    ld.param.f32 %f1, [pEps];")
    A("    mov.u32 %r3, %tid.x;")
    A("    shr.u32 %r4, %r3, 5;")
    A("    and.b32 %r5, %r3, 31;")
    A("    mov.u32 %r6, %ctaid.x;")
    A("    setp.ge.u32 %p1, %r6, %r1;")
    A("    @%p1 bra RBF_DONE;")
    # row pointers: byte offset = row*N*2
    A("    mul.lo.u32 %r7, %r6, %r2;")
    A("    shl.b32 %r8, %r7, 1;")
    A("    cvt.u64.u32 %rd4, %r8;")
    A("    add.u64 %rd5, %rd1, %rd4;")
    A("    add.u64 %rd6, %rd3, %rd4;")
    A("    mov.f32 %f2, 0f00000000;")
    A("    mov.u32 %r9, %r3;")
    A("RBF_SUM:")
    A("    setp.ge.u32 %p2, %r9, %r2;")
    A("    @%p2 bra RBF_SUMD;")
    A("    shl.b32 %r10, %r9, 1;")
    A("    cvt.u64.u32 %rd7, %r10;")
    A("    add.u64 %rd8, %rd5, %rd7;")
    A("    ld.global.u16 %h0, [%rd8];")
    A("    cvt.f32.bf16 %f3, %h0;")
    A("    fma.rn.f32 %f2, %f3, %f3, %f2;")
    A("    add.u32 %r9, %r9, 256;")
    A("    bra RBF_SUM;")
    A("RBF_SUMD:")
    # block reduce (8 warps)
    for off in (16, 8, 4, 2, 1):
        A(f"    shfl.sync.down.b32 %f4, %f2, {off}, 0x1f, 0xffffffff;")
        A("    add.f32 %f2, %f2, %f4;")
    A("    mov.u32 %r11, smem;")
    A("    setp.eq.u32 %p2, %r5, 0;")
    A("    @%p2 mad.lo.u32 %r12, %r4, 4, %r11;")
    A("    @%p2 st.shared.f32 [%r12], %f2;")
    A("    bar.sync 0;")
    A("    mov.f32 %f5, 0f00000000;")
    for w in range(8):
        A(f"    ld.shared.f32 %f6, [%r11+{4*w}];")
        A("    add.f32 %f5, %f5, %f6;")
    A("    bar.sync 0;")
    # inv = rsqrt(sum/N + eps): cvt N to f32
    A("    cvt.rn.f32.u32 %f7, %r2;")
    A("    div.rn.f32 %f5, %f5, %f7;")
    A("    add.f32 %f5, %f5, %f1;")
    A("    rsqrt.approx.f32 %f8, %f5;")
    # scale + write
    A("    mov.u32 %r9, %r3;")
    A("RBF_OUT:")
    A("    setp.ge.u32 %p2, %r9, %r2;")
    A("    @%p2 bra RBF_DONE;")
    A("    shl.b32 %r10, %r9, 1;")
    A("    cvt.u64.u32 %rd7, %r10;")
    A("    add.u64 %rd8, %rd5, %rd7;")
    A("    ld.global.u16 %h0, [%rd8];")
    A("    cvt.f32.bf16 %f3, %h0;")
    A("    add.u64 %rd8, %rd2, %rd7;")
    A("    ld.global.u16 %h1, [%rd8];")
    A("    cvt.f32.bf16 %f9, %h1;")
    A("    mul.f32 %f3, %f3, %f8;")
    A("    mul.f32 %f3, %f3, %f9;")
    A("    cvt.rn.bf16.f32 %h2, %f3;")
    A("    add.u64 %rd9, %rd6, %rd7;")
    A("    st.global.u16 [%rd9], %h2;")
    A("    add.u32 %r9, %r9, 256;")
    A("    bra RBF_OUT;")
    A("RBF_DONE:")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_embed_raw16():
    """Gather 16 token ids from target q4 embeddings as raw BF16 (no norm).

    grid = 16 rows x 1 block, block=256; each thread dequantizes 8 columns
    per iteration (H=6656 -> 832 chunks of 8 -> 4 iterations).
    """
    L = []
    A = L.append
    A(".visible .entry embed_raw16(")
    A("    .param .u64 pW, .param .u64 pS, .param .u64 pO,")
    A("    .param .u64 pIds, .param .u64 pY,")
    A("    .param .u32 pK)")
    A("{")
    A("    .reg .pred %p<4>;")
    A("    .reg .b16 %h<4>;")
    A("    .reg .b32 %r<48>;")
    A("    .reg .b64 %rd<16>;")
    A("    .reg .f32 %f<24>;")
    A("    ld.param.u64 %rd1, [pW];")
    A("    ld.param.u64 %rd2, [pS];")
    A("    ld.param.u64 %rd3, [pO];")
    A("    ld.param.u64 %rd4, [pIds];")
    A("    ld.param.u64 %rd5, [pY];")
    A("    ld.param.u32 %r1, [pK];")
    A("    mov.u32 %r2, %tid.x;")
    A("    mov.u32 %r3, %ctaid.x;")          # row 0..15
    A("    mul.wide.u32 %rd6, %r3, 4;")
    A("    add.u64 %rd6, %rd4, %rd6;")
    A("    ld.global.u32 %r4, [%rd6];")      # token
    A("    shr.u32 %r5, %r1, 8;")            # G
    A("    shr.u32 %r6, %r1, 1;")            # row bytes packed
    A("    mul.wide.u32 %rd7, %r4, %r6;")
    A("    add.u64 %rd7, %rd1, %rd7;")       # W row ptr
    A("    mul.lo.u32 %r7, %r4, %r5;")
    A("    mul.wide.u32 %rd8, %r7, 2;")
    A("    add.u64 %rd8, %rd2, %rd8;")       # S row ptr
    A("    mul.wide.u32 %rd9, %r7, 2;")
    A("    add.u64 %rd9, %rd3, %rd9;")       # O row ptr
    A("    mul.lo.u32 %r8, %r3, %r1;")
    A("    shl.b32 %r8, %r8, 1;")
    A("    cvt.u64.u32 %rd10, %r8;")
    A("    add.u64 %rd10, %rd5, %rd10;")     # Y row ptr
    A("    shr.u32 %r9, %r1, 3;")            # chunks of 8 cols
    A("    mov.u32 %r10, %r2;")
    A("ER_LOOP:")
    A("    setp.ge.u32 %p1, %r10, %r9;")
    A("    @%p1 bra ER_DONE;")
    # packed word at chunk*4; scale group = chunk/32
    A("    shl.b32 %r11, %r10, 2;")
    A("    cvt.u64.u32 %rd11, %r11;")
    A("    add.u64 %rd12, %rd7, %rd11;")
    A("    ld.global.u32 %r12, [%rd12];")
    A("    shr.u32 %r13, %r10, 5;")          # group
    A("    shl.b32 %r14, %r13, 1;")
    A("    cvt.u64.u32 %rd11, %r14;")
    A("    add.u64 %rd12, %rd8, %rd11;")
    A("    ld.global.u16 %h0, [%rd12];")
    A("    cvt.f32.f16 %f1, %h0;")           # scale
    A("    add.u64 %rd12, %rd9, %rd11;")
    A("    ld.global.u16 %h1, [%rd12];")
    A("    cvt.f32.f16 %f2, %h1;")           # offset
    # 8 nibbles -> 4 u32 bf16x2 words r20..r23
    for k in range(4):
        A(f"    shr.u32 %r{15+k}, %r12, {8*k};")
        A(f"    and.b32 %r{15+k}, %r{15+k}, 255;")
        q0, q1 = 20 + 2 * k, 21 + 2 * k
        f0, f1 = 3 + 2 * k, 4 + 2 * k
        A(f"    and.b32 %r{q0}, %r{15+k}, 15;")
        A(f"    shr.u32 %r{q1}, %r{15+k}, 4;")
        A(f"    cvt.rn.f32.u32 %f{f0}, %r{q0};")
        A(f"    cvt.rn.f32.u32 %f{f1}, %r{q1};")
        A(f"    add.f32 %f{f0}, %f{f0}, %f2;")
        A(f"    add.f32 %f{f1}, %f{f1}, %f2;")
        A(f"    mul.f32 %f{f0}, %f{f0}, %f1;")
        A(f"    mul.f32 %f{f1}, %f{f1}, %f1;")
        A(f"    cvt.rn.bf16x2.f32 %r{28+k}, %f{f1}, %f{f0};")
    A("    shl.b32 %r15, %r10, 4;")
    A("    cvt.u64.u32 %rd11, %r15;")
    A("    add.u64 %rd12, %rd10, %rd11;")
    A("    st.global.v4.b32 [%rd12], {%r28,%r29,%r30,%r31};")
    A("    add.u32 %r10, %r10, 256;")
    A("    bra ER_LOOP;")
    A("ER_DONE:")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_dconv16():
    """Grouped dynamic 2-tap conv over 16 block rows: H=6656, group=16.

    side=0 (attention/mlp prepare) uses base[0,*,:] and delta[:,0:832];
    side=1 (finish) uses base[1,*,:] and delta[:,832:1664]. Optional residual
    pointer adds the result to the residual (BF16 rounded independently).
    Grid: (ceil(H/256), 16), block=256.
    """
    L = []
    A = L.append
    A(".visible .entry dconv16(")
    A("    .param .u64 pX, .param .u64 pDelta, .param .u64 pBase,")
    A("    .param .u64 pOut, .param .u64 pRes, .param .u32 pSide)")
    A("{")
    A("    .reg .pred %p<6>;")
    A("    .reg .b16 %h<10>;")
    A("    .reg .b32 %r<32>;")
    A("    .reg .b64 %rd<16>;")
    A("    .reg .f32 %f<16>;")
    A("    ld.param.u64 %rd1, [pX];")
    A("    ld.param.u64 %rd2, [pDelta];")
    A("    ld.param.u64 %rd3, [pBase];")
    A("    ld.param.u64 %rd4, [pOut];")
    A("    ld.param.u64 %rd5, [pRes];")
    A("    ld.param.u32 %r1, [pSide];")
    A("    mov.u32 %r2, %tid.x;")
    A("    mov.u32 %r3, %ctaid.x;")
    A("    shl.b32 %r4, %r3, 8;")
    A("    add.u32 %r4, %r4, %r2;")          # c
    A("    mov.u32 %r5, %ctaid.y;")          # row r
    A("    setp.ge.u32 %p1, %r4, 6656;")
    A("    @%p1 bra DC_DONE;")
    # x ptr row r, x prev row r-1
    A("    mul.lo.u32 %r6, %r5, 6656;")
    A("    add.u32 %r6, %r6, %r4;")          # idx
    A("    mul.wide.u32 %rd6, %r6, 2;")
    A("    add.u64 %rd7, %rd1, %rd6;")       # x[r,c]
    A("    ld.global.u16 %h0, [%rd7];")
    A("    cvt.f32.bf16 %f1, %h0;")
    # base tap0: side*2H + c ; tap1 = +H
    A("    mul.lo.u32 %r7, %r1, 13312;")     # side*2*H
    A("    add.u32 %r8, %r7, %r4;")
    A("    shl.b32 %r8, %r8, 1;")
    A("    cvt.u64.u32 %rd8, %r8;")
    A("    add.u64 %rd9, %rd3, %rd8;")       # base0
    A("    ld.global.u16 %h1, [%rd9];")
    A("    cvt.f32.bf16 %f2, %h1;")
    A("    ld.global.u16 %h2, [%rd9+13312];")  # base1 (+H bf16=13312 bytes)
    A("    cvt.f32.bf16 %f3, %h2;")
    # delta idx = r*1664 + side*832 + c/16 ; tap1 +416
    A("    mul.lo.u32 %r9, %r5, 1664;")
    A("    mul.lo.u32 %r10, %r1, 832;")
    A("    add.u32 %r9, %r9, %r10;")
    A("    shr.u32 %r11, %r4, 4;")
    A("    add.u32 %r9, %r9, %r11;")
    A("    shl.b32 %r9, %r9, 1;")
    A("    cvt.u64.u32 %rd10, %r9;")
    A("    add.u64 %rd11, %rd2, %rd10;")
    A("    ld.global.u16 %h3, [%rd11];")
    A("    cvt.f32.bf16 %f4, %h3;")
    A("    ld.global.u16 %h4, [%rd11+832];")  # +416 bf16 =832 bytes
    A("    cvt.f32.bf16 %f5, %h4;")
    A("    add.f32 %f2, %f2, %f4;")
    A("    mul.f32 %f2, %f2, %f1;")
    # prev row term
    A("    mov.f32 %f6, 0f00000000;")
    A("    setp.eq.u32 %p2, %r5, 0;")
    A("    @%p2 bra DC_NOPREV;")
    A("    sub.u64 %rd12, %rd7, 13312;")
    A("    ld.global.u16 %h5, [%rd12];")
    A("    cvt.f32.bf16 %f7, %h5;")
    A("    add.f32 %f3, %f3, %f5;")
    A("    mul.f32 %f6, %f3, %f7;")
    A("DC_NOPREV:")
    A("    add.f32 %f8, %f2, %f6;")
    A("    cvt.rn.bf16.f32 %h6, %f8;")       # conv rounded BF16
    A("    cvt.f32.bf16 %f9, %h6;")
    # residual
    A("    setp.eq.u64 %p3, %rd5, 0;")
    A("    @%p3 bra DC_STORE;")
    A("    add.u64 %rd13, %rd5, %rd6;")
    A("    ld.global.u16 %h7, [%rd13];")
    A("    cvt.f32.bf16 %f10, %h7;")
    A("    add.f32 %f9, %f9, %f10;")
    A("    cvt.rn.bf16.f32 %h6, %f9;")
    A("DC_STORE:")
    A("    add.u64 %rd14, %rd4, %rd6;")
    A("    st.global.u16 [%rd14], %h6;")
    A("DC_DONE:")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_draft_qk_rope16():
    """Per-head RMSNorm + RoPE for the 16-row draft noise block.

    qkv [16, 6144] BF16: q 32 heads (0..4095), k 8 heads (4096..5119),
    v 8 heads (5120..6143). Grid (40 heads, 16 rows), block=32; each lane
    handles pairs t=lane and t=lane+32 (half-split rotate pairs t,t+64).
    """
    L = []
    A = L.append
    A(".visible .entry draft_qk_rope16(")
    A("    .param .u64 pQKV, .param .u64 pQN, .param .u64 pKN,")
    A("    .param .u64 pCos, .param .u64 pSin, .param .u32 pPos0,")
    A("    .param .f32 pEps)")
    A("{")
    A("    .reg .pred %p<4>;")
    A("    .reg .b16 %h<12>;")
    A("    .reg .b32 %r<32>;")
    A("    .reg .b64 %rd<16>;")
    A("    .reg .f32 %f<40>;")
    A("    ld.param.u64 %rd1, [pQKV];")
    A("    ld.param.u64 %rd2, [pQN];")
    A("    ld.param.u64 %rd3, [pKN];")
    A("    ld.param.u64 %rd4, [pCos];")
    A("    ld.param.u64 %rd5, [pSin];")
    A("    ld.param.u32 %r1, [pPos0];")
    A("    ld.param.f32 %f1, [pEps];")
    A("    mov.u32 %r2, %tid.x;")            # lane 0..31
    A("    mov.u32 %r3, %ctaid.x;")          # head 0..39
    A("    mov.u32 %r4, %ctaid.y;")          # row 0..15
    A("    setp.lt.u32 %p1, %r3, 32;")
    A("    selp.u64 %rd6, %rd2, %rd3, %p1;") # gain weight ptr
    # head offset within row: q: h*128 ; k: 4096 + (h-32)*128
    A("    add.u32 %r5, %r4, %r1;")          # absolute pos
    A("    mul.lo.u32 %r6, %r4, 6144;")      # row base elements
    A("    sub.u32 %r7, %r3, 32;")
    A("    selp.u32 %r7, %r3, %r7, %p1;")
    A("    mad.lo.u32 %r6, %r7, 128, %r6;")
    A("    @!%p1 add.u32 %r6, %r6, 4096;")
    A("    mul.wide.u32 %rd7, %r6, 2;")
    A("    add.u64 %rd7, %rd1, %rd7;")       # head row ptr
    # load 4 values: a0=x[l], b0=x[l+64], a1=x[l+32], b1=x[l+96]
    A("    shl.b32 %r8, %r2, 1;")
    A("    cvt.u64.u32 %rd8, %r8;")
    A("    add.u64 %rd9, %rd7, %rd8;")
    A("    ld.global.u16 %h0, [%rd9];")      # x[l]
    A("    ld.global.u16 %h1, [%rd9+128];")  # x[l+64]
    A("    ld.global.u16 %h2, [%rd9+64];")   # x[l+32]
    A("    ld.global.u16 %h3, [%rd9+192];")  # x[l+96]
    A("    cvt.f32.bf16 %f2, %h0;")
    A("    cvt.f32.bf16 %f3, %h1;")
    A("    cvt.f32.bf16 %f4, %h2;")
    A("    cvt.f32.bf16 %f5, %h3;")
    A("    mul.f32 %f6, %f2, %f2;")
    A("    fma.rn.f32 %f6, %f3, %f3, %f6;")
    A("    fma.rn.f32 %f6, %f4, %f4, %f6;")
    A("    fma.rn.f32 %f6, %f5, %f5, %f6;")
    for off in (16, 8, 4, 2, 1):
        A(f"    shfl.sync.bfly.b32 %f7, %f6, {off}, 0x1f, 0xffffffff;")
        A("    add.f32 %f6, %f6, %f7;")
    A("    div.rn.f32 %f6, %f6, 0f43000000;")   # /128
    A("    add.f32 %f6, %f6, %f1;")
    A("    rsqrt.approx.f32 %f6, %f6;")         # inv
    # gains & bf16 rounding: a0,a1,b0,b1
    A("    add.u64 %rd10, %rd6, %rd8;")
    A("    ld.global.u16 %h4, [%rd10];")        # g[l]
    A("    ld.global.u16 %h5, [%rd10+128];")    # g[l+64]
    A("    ld.global.u16 %h6, [%rd10+64];")     # g[l+32]
    A("    ld.global.u16 %h7, [%rd10+192];")    # g[l+96]
    A("    cvt.f32.bf16 %f8, %h4;")
    A("    cvt.f32.bf16 %f9, %h5;")
    A("    cvt.f32.bf16 %f10, %h6;")
    A("    cvt.f32.bf16 %f11, %h7;")
    for (xf, gf, dsth) in ((2, 8, 8), (3, 9, 9), (4, 10, 10), (5, 11, 11)):
        A(f"    mul.f32 %f{xf}, %f{xf}, %f6;")
        A(f"    mul.f32 %f{xf}, %f{xf}, %f{gf};")
        A(f"    cvt.rn.bf16.f32 %h{dsth}, %f{xf};")
        A(f"    cvt.f32.bf16 %f{xf}, %h{dsth};")
    # cos/sin table index = pos*64 + lane(+32)
    A("    shl.b32 %r9, %r5, 6;")
    A("    add.u32 %r10, %r9, %r2;")
    A("    mul.wide.u32 %rd11, %r10, 4;")
    A("    add.u64 %rd12, %rd4, %rd11;")
    A("    ld.global.f32 %f12, [%rd12];")       # cs0
    A("    add.u64 %rd12, %rd5, %rd11;")
    A("    ld.global.f32 %f13, [%rd12];")       # sn0
    A("    add.u64 %rd12, %rd4, %rd11;")
    A("    ld.global.f32 %f14, [%rd12+128];")   # cs1 (t+32)
    A("    add.u64 %rd12, %rd5, %rd11;")
    A("    ld.global.f32 %f15, [%rd12+128];")   # sn1
    # pair0: a=f2, b=f3; pair1: a=f4, b=f5
    A("    mul.f32 %f16, %f2, %f12;")
    A("    mul.f32 %f17, %f3, %f13;")
    A("    sub.f32 %f18, %f16, %f17;")          # out l
    A("    mul.f32 %f16, %f3, %f12;")
    A("    mul.f32 %f17, %f2, %f13;")
    A("    add.f32 %f19, %f16, %f17;")          # out l+64
    A("    mul.f32 %f16, %f4, %f14;")
    A("    mul.f32 %f17, %f5, %f15;")
    A("    sub.f32 %f20, %f16, %f17;")          # out l+32
    A("    mul.f32 %f16, %f5, %f14;")
    A("    mul.f32 %f17, %f4, %f15;")
    A("    add.f32 %f21, %f16, %f17;")          # out l+96
    A("    cvt.rn.bf16.f32 %h0, %f18;")
    A("    cvt.rn.bf16.f32 %h1, %f19;")
    A("    cvt.rn.bf16.f32 %h2, %f20;")
    A("    cvt.rn.bf16.f32 %h3, %f21;")
    A("    st.global.u16 [%rd9], %h0;")
    A("    st.global.u16 [%rd9+128], %h1;")
    A("    st.global.u16 [%rd9+64], %h2;")
    A("    st.global.u16 [%rd9+192], %h3;")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_draft_ctx_kv():
    """Normalize/rope context K and copy context V into the ring cache.

    kv [16, 2048] BF16 (K first 1024, V next 1024), kcache/vcache are this
    layer's [W, 1024] BF16 ring. Grid (8 kv heads, nrows), block=32.
    """
    L = []
    A = L.append
    A(".visible .entry draft_ctx_kv(")
    A("    .param .u64 pKV, .param .u64 pKN, .param .u64 pCos,")
    A("    .param .u64 pSin, .param .u64 pKc, .param .u64 pVc,")
    A("    .param .u32 pPosStart, .param .u32 pNRows, .param .u32 pWin,")
    A("    .param .f32 pEps)")
    A("{")
    A("    .reg .pred %p<4>;")
    A("    .reg .b16 %h<16>;")
    A("    .reg .b32 %r<32>;")
    A("    .reg .b64 %rd<16>;")
    A("    .reg .f32 %f<40>;")
    A("    ld.param.u64 %rd1, [pKV];")
    A("    ld.param.u64 %rd2, [pKN];")
    A("    ld.param.u64 %rd3, [pCos];")
    A("    ld.param.u64 %rd4, [pSin];")
    A("    ld.param.u64 %rd5, [pKc];")
    A("    ld.param.u64 %rd6, [pVc];")
    A("    ld.param.u32 %r1, [pPosStart];")
    A("    ld.param.u32 %r2, [pNRows];")
    A("    ld.param.u32 %r3, [pWin];")
    A("    ld.param.f32 %f1, [pEps];")
    A("    mov.u32 %r4, %tid.x;")            # lane
    A("    mov.u32 %r5, %ctaid.x;")          # kv head 0..7
    A("    mov.u32 %r6, %ctaid.y;")          # row
    A("    setp.ge.u32 %p1, %r6, %r2;")
    A("    @%p1 bra CK_DONE;")
    A("    add.u32 %r7, %r1, %r6;")          # absolute pos
    A("    rem.u32 %r8, %r7, %r3;")          # slot
    # src row base: kv + (row*2048 + head*128)*2
    A("    mul.lo.u32 %r9, %r6, 2048;")
    A("    mad.lo.u32 %r9, %r5, 128, %r9;")
    A("    mul.wide.u32 %rd7, %r9, 2;")
    A("    add.u64 %rd8, %rd1, %rd7;")       # k src head ptr
    A("    shl.b32 %r10, %r4, 1;")
    A("    cvt.u64.u32 %rd9, %r10;")
    A("    add.u64 %rd10, %rd8, %rd9;")
    A("    ld.global.u16 %h0, [%rd10];")
    A("    ld.global.u16 %h1, [%rd10+128];")
    A("    ld.global.u16 %h2, [%rd10+64];")
    A("    ld.global.u16 %h3, [%rd10+192];")
    A("    cvt.f32.bf16 %f2, %h0;")
    A("    cvt.f32.bf16 %f3, %h1;")
    A("    cvt.f32.bf16 %f4, %h2;")
    A("    cvt.f32.bf16 %f5, %h3;")
    A("    mul.f32 %f6, %f2, %f2;")
    A("    fma.rn.f32 %f6, %f3, %f3, %f6;")
    A("    fma.rn.f32 %f6, %f4, %f4, %f6;")
    A("    fma.rn.f32 %f6, %f5, %f5, %f6;")
    for off in (16, 8, 4, 2, 1):
        A(f"    shfl.sync.bfly.b32 %f7, %f6, {off}, 0x1f, 0xffffffff;")
        A("    add.f32 %f6, %f6, %f7;")
    A("    div.rn.f32 %f6, %f6, 0f43000000;")
    A("    add.f32 %f6, %f6, %f1;")
    A("    rsqrt.approx.f32 %f6, %f6;")
    # k_norm gain
    A("    add.u64 %rd11, %rd2, %rd9;")
    A("    ld.global.u16 %h4, [%rd11];")
    A("    ld.global.u16 %h5, [%rd11+128];")
    A("    ld.global.u16 %h6, [%rd11+64];")
    A("    ld.global.u16 %h7, [%rd11+192];")
    A("    cvt.f32.bf16 %f8, %h4;")
    A("    cvt.f32.bf16 %f9, %h5;")
    A("    cvt.f32.bf16 %f10, %h6;")
    A("    cvt.f32.bf16 %f11, %h7;")
    for (xf, gf, dh) in ((2, 8, 8), (3, 9, 9), (4, 10, 10), (5, 11, 11)):
        A(f"    mul.f32 %f{xf}, %f{xf}, %f6;")
        A(f"    mul.f32 %f{xf}, %f{xf}, %f{gf};")
        A(f"    cvt.rn.bf16.f32 %h{dh}, %f{xf};")
        A(f"    cvt.f32.bf16 %f{xf}, %h{dh};")
    # cos/sin
    A("    shl.b32 %r11, %r7, 6;")
    A("    add.u32 %r12, %r11, %r4;")
    A("    mul.wide.u32 %rd12, %r12, 4;")
    A("    add.u64 %rd13, %rd3, %rd12;")
    A("    ld.global.f32 %f12, [%rd13];")
    A("    add.u64 %rd13, %rd4, %rd12;")
    A("    ld.global.f32 %f13, [%rd13];")
    A("    add.u64 %rd13, %rd3, %rd12;")
    A("    ld.global.f32 %f14, [%rd13+128];")
    A("    add.u64 %rd13, %rd4, %rd12;")
    A("    ld.global.f32 %f15, [%rd13+128];")
    A("    mul.f32 %f16, %f2, %f12;")
    A("    mul.f32 %f17, %f3, %f13;")
    A("    sub.f32 %f18, %f16, %f17;")
    A("    mul.f32 %f16, %f3, %f12;")
    A("    mul.f32 %f17, %f2, %f13;")
    A("    add.f32 %f19, %f16, %f17;")
    A("    mul.f32 %f16, %f4, %f14;")
    A("    mul.f32 %f17, %f5, %f15;")
    A("    sub.f32 %f20, %f16, %f17;")
    A("    mul.f32 %f16, %f5, %f14;")
    A("    mul.f32 %f17, %f4, %f15;")
    A("    add.f32 %f21, %f16, %f17;")
    A("    cvt.rn.bf16.f32 %h0, %f18;")
    A("    cvt.rn.bf16.f32 %h1, %f19;")
    A("    cvt.rn.bf16.f32 %h2, %f20;")
    A("    cvt.rn.bf16.f32 %h3, %f21;")
    # dest k cache: slot*1024 + head*128 + dims
    A("    mul.lo.u32 %r13, %r8, 1024;")
    A("    mad.lo.u32 %r13, %r5, 128, %r13;")
    A("    mul.wide.u32 %rd14, %r13, 2;")
    A("    add.u64 %rd15, %rd5, %rd14;")
    A("    add.u64 %rd13, %rd15, %rd9;")
    A("    st.global.u16 [%rd13], %h0;")
    A("    st.global.u16 [%rd13+128], %h1;")
    A("    st.global.u16 [%rd13+64], %h2;")
    A("    st.global.u16 [%rd13+192], %h3;")
    # V copy: src at +1024 elements (2048 bytes)
    A("    add.u64 %rd10, %rd8, 2048;")
    A("    add.u64 %rd10, %rd10, %rd9;")
    A("    ld.global.u16 %h8, [%rd10];")
    A("    ld.global.u16 %h9, [%rd10+128];")
    A("    ld.global.u16 %h10, [%rd10+64];")
    A("    ld.global.u16 %h11, [%rd10+192];")
    A("    add.u64 %rd15, %rd6, %rd14;")
    A("    add.u64 %rd13, %rd15, %rd9;")
    A("    st.global.u16 [%rd13], %h8;")
    A("    st.global.u16 [%rd13+128], %h9;")
    A("    st.global.u16 [%rd13+64], %h10;")
    A("    st.global.u16 [%rd13+192], %h11;")
    A("CK_DONE:")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_draft_attn16():
    """DFlash block attention: 16 query rows x 32 heads over ring context
    window (W=2048) plus the full 16-row noise block (bidirectional).

    Grid (32 heads, 16 rows), block=32; lane handles dims l,l+32,l+64,l+96.
    """
    L = []
    A = L.append
    A(".visible .entry draft_attn16(")
    A("    .param .u64 pQKV, .param .u64 pKc, .param .u64 pVc,")
    A("    .param .u64 pOut, .param .u32 pPos0, .param .u32 pWin)")
    A("{")
    A("    .reg .pred %p<8>;")
    A("    .reg .b16 %h<8>;")
    A("    .reg .b32 %r<48>;")
    A("    .reg .b64 %rd<20>;")
    A("    .reg .f32 %f<48>;")
    A("    ld.param.u64 %rd1, [pQKV];")
    A("    ld.param.u64 %rd2, [pKc];")
    A("    ld.param.u64 %rd3, [pVc];")
    A("    ld.param.u64 %rd4, [pOut];")
    A("    ld.param.u32 %r1, [pPos0];")
    A("    ld.param.u32 %r2, [pWin];")
    A("    mov.u32 %r3, %tid.x;")            # lane
    A("    mov.u32 %r4, %ctaid.x;")          # q head 0..31
    A("    mov.u32 %r5, %ctaid.y;")          # row 0..15
    A("    shr.u32 %r6, %r4, 2;")            # kv head
    A("    shl.b32 %r7, %r3, 1;")
    A("    cvt.u64.u32 %rd5, %r7;")          # dim byte offsets for lane (4 dims)
    # load q[4] into f1..f4
    A("    mul.lo.u32 %r8, %r5, 6144;")
    A("    mad.lo.u32 %r8, %r4, 128, %r8;")
    A("    mul.wide.u32 %rd6, %r8, 2;")
    A("    add.u64 %rd7, %rd1, %rd6;")
    A("    add.u64 %rd8, %rd7, %rd5;")
    A("    ld.global.u16 %h0, [%rd8];")
    A("    ld.global.u16 %h1, [%rd8+64];")
    A("    ld.global.u16 %h2, [%rd8+128];")
    A("    ld.global.u16 %h3, [%rd8+192];")
    A("    cvt.f32.bf16 %f1, %h0;")
    A("    cvt.f32.bf16 %f2, %h1;")
    A("    cvt.f32.bf16 %f3, %h2;")
    A("    cvt.f32.bf16 %f4, %h3;")
    # online softmax init
    A("    mov.f32 %f10, 0fF149F2CA;")       # mx = -1e30
    A("    mov.f32 %f11, 0f00000000;")       # den
    A("    mov.f32 %f12, 0f00000000;")
    A("    mov.f32 %f13, 0f00000000;")
    A("    mov.f32 %f14, 0f00000000;")
    A("    mov.f32 %f15, 0f00000000;")
    # context range lo = max(0, pos0 + row - W + 1), p from lo to pos0-1
    A("    add.u32 %r9, %r1, %r5;")
    A("    add.u32 %r9, %r9, 1;")
    A("    setp.gt.u32 %p1, %r9, %r2;")
    A("    sub.u32 %r10, %r9, %r2;")
    A("    selp.u32 %r10, %r10, 0, %p1;")    # lo
    A("    setp.ge.u32 %p2, %r10, %r1;")
    A("    @%p2 bra DA_NOCTX;")
    A("    rem.u32 %r11, %r10, %r2;")        # slot = lo % W
    A("    mov.u32 %r12, %r10;")             # p
    # cache head base byte offset = kvhead*128*2 + lane offsets -> rd9
    A("    mul.lo.u32 %r13, %r6, 128;")
    A("    mul.wide.u32 %rd9, %r13, 2;")
    A("    add.u64 %rd9, %rd9, %rd5;")       # head+lane byte offset
    A("DA_CTX:")
    A("    setp.ge.u32 %p3, %r12, %r1;")
    A("    @%p3 bra DA_NOCTX;")
    # slot byte base = slot*2048 bytes
    A("    mul.lo.u32 %r14, %r11, 2048;")
    A("    cvt.u64.u32 %rd10, %r14;")
    A("    add.u64 %rd11, %rd2, %rd10;")
    A("    add.u64 %rd11, %rd11, %rd9;")
    A("    ld.global.u16 %h0, [%rd11];")
    A("    ld.global.u16 %h1, [%rd11+64];")
    A("    ld.global.u16 %h2, [%rd11+128];")
    A("    ld.global.u16 %h3, [%rd11+192];")
    A("    cvt.f32.bf16 %f20, %h0;")
    A("    cvt.f32.bf16 %f21, %h1;")
    A("    cvt.f32.bf16 %f22, %h2;")
    A("    cvt.f32.bf16 %f23, %h3;")
    A("    add.u64 %rd12, %rd3, %rd10;")
    A("    add.u64 %rd12, %rd12, %rd9;")
    A("    ld.global.u16 %h4, [%rd12];")
    A("    ld.global.u16 %h5, [%rd12+64];")
    A("    ld.global.u16 %h6, [%rd12+128];")
    A("    ld.global.u16 %h7, [%rd12+192];")
    A("    cvt.f32.bf16 %f24, %h4;")
    A("    cvt.f32.bf16 %f25, %h5;")
    A("    cvt.f32.bf16 %f26, %h6;")
    A("    cvt.f32.bf16 %f27, %h7;")
    # dot
    A("    mul.f32 %f30, %f1, %f20;")
    A("    fma.rn.f32 %f30, %f2, %f21, %f30;")
    A("    fma.rn.f32 %f30, %f3, %f22, %f30;")
    A("    fma.rn.f32 %f30, %f4, %f23, %f30;")
    for off in (16, 8, 4, 2, 1):
        A(f"    shfl.sync.bfly.b32 %f31, %f30, {off}, 0x1f, 0xffffffff;")
        A("    add.f32 %f30, %f30, %f31;")
    A("    mul.f32 %f30, %f30, 0f3DB504F3;")   # 0.08838834764831845
    # online update (branchless-ish): new_m max; alpha=ex2((mx-new_m)*log2e); beta=ex2((s-new_m)*log2e)
    A("    max.f32 %f32, %f10, %f30;")
    A("    sub.f32 %f33, %f10, %f32;")
    A("    mul.f32 %f33, %f33, 0f3FB8AA3B;")
    A("    ex2.approx.f32 %f33, %f33;")       # alpha
    A("    sub.f32 %f34, %f30, %f32;")
    A("    mul.f32 %f34, %f34, 0f3FB8AA3B;")
    A("    ex2.approx.f32 %f34, %f34;")       # beta
    A("    mov.f32 %f10, %f32;")
    A("    mul.f32 %f11, %f11, %f33;")
    A("    add.f32 %f11, %f11, %f34;")
    A("    mul.f32 %f12, %f12, %f33;")
    A("    fma.rn.f32 %f12, %f34, %f24, %f12;")
    A("    mul.f32 %f13, %f13, %f33;")
    A("    fma.rn.f32 %f13, %f34, %f25, %f13;")
    A("    mul.f32 %f14, %f14, %f33;")
    A("    fma.rn.f32 %f14, %f34, %f26, %f14;")
    A("    mul.f32 %f15, %f15, %f33;")
    A("    fma.rn.f32 %f15, %f34, %f27, %f15;")
    A("    add.u32 %r11, %r11, 1;")
    A("    setp.eq.u32 %p4, %r11, %r2;")
    A("    selp.u32 %r11, 0, %r11, %p4;")
    A("    add.u32 %r12, %r12, 1;")
    A("    bra DA_CTX;")
    A("DA_NOCTX:")
    # noise rows 0..15: K at +4096, V at +5120 within qkv row stride 6144
    A("    mov.u32 %r15, 0;")
    A("DA_NOISE:")
    A("    setp.ge.u32 %p5, %r15, 16;")
    A("    @%p5 bra DA_DONE;")
    A("    mul.lo.u32 %r16, %r15, 6144;")
    A("    add.u32 %r17, %r16, 4096;")
    A("    mad.lo.u32 %r17, %r6, 128, %r17;")
    A("    mul.wide.u32 %rd13, %r17, 2;")
    A("    add.u64 %rd14, %rd1, %rd13;")
    A("    add.u64 %rd14, %rd14, %rd5;")
    A("    ld.global.u16 %h0, [%rd14];")
    A("    ld.global.u16 %h1, [%rd14+64];")
    A("    ld.global.u16 %h2, [%rd14+128];")
    A("    ld.global.u16 %h3, [%rd14+192];")
    A("    cvt.f32.bf16 %f20, %h0;")
    A("    cvt.f32.bf16 %f21, %h1;")
    A("    cvt.f32.bf16 %f22, %h2;")
    A("    cvt.f32.bf16 %f23, %h3;")
    A("    add.u32 %r18, %r17, 1024;")
    A("    mul.wide.u32 %rd13, %r18, 2;")
    A("    add.u64 %rd14, %rd1, %rd13;")
    A("    add.u64 %rd14, %rd14, %rd5;")
    A("    ld.global.u16 %h4, [%rd14];")
    A("    ld.global.u16 %h5, [%rd14+64];")
    A("    ld.global.u16 %h6, [%rd14+128];")
    A("    ld.global.u16 %h7, [%rd14+192];")
    A("    cvt.f32.bf16 %f24, %h4;")
    A("    cvt.f32.bf16 %f25, %h5;")
    A("    cvt.f32.bf16 %f26, %h6;")
    A("    cvt.f32.bf16 %f27, %h7;")
    A("    mul.f32 %f30, %f1, %f20;")
    A("    fma.rn.f32 %f30, %f2, %f21, %f30;")
    A("    fma.rn.f32 %f30, %f3, %f22, %f30;")
    A("    fma.rn.f32 %f30, %f4, %f23, %f30;")
    for off in (16, 8, 4, 2, 1):
        A(f"    shfl.sync.bfly.b32 %f31, %f30, {off}, 0x1f, 0xffffffff;")
        A("    add.f32 %f30, %f30, %f31;")
    A("    mul.f32 %f30, %f30, 0f3DB504F3;")
    A("    max.f32 %f32, %f10, %f30;")
    A("    sub.f32 %f33, %f10, %f32;")
    A("    mul.f32 %f33, %f33, 0f3FB8AA3B;")
    A("    ex2.approx.f32 %f33, %f33;")
    A("    sub.f32 %f34, %f30, %f32;")
    A("    mul.f32 %f34, %f34, 0f3FB8AA3B;")
    A("    ex2.approx.f32 %f34, %f34;")
    A("    mov.f32 %f10, %f32;")
    A("    mul.f32 %f11, %f11, %f33;")
    A("    add.f32 %f11, %f11, %f34;")
    A("    mul.f32 %f12, %f12, %f33;")
    A("    fma.rn.f32 %f12, %f34, %f24, %f12;")
    A("    mul.f32 %f13, %f13, %f33;")
    A("    fma.rn.f32 %f13, %f34, %f25, %f13;")
    A("    mul.f32 %f14, %f14, %f33;")
    A("    fma.rn.f32 %f14, %f34, %f26, %f14;")
    A("    mul.f32 %f15, %f15, %f33;")
    A("    fma.rn.f32 %f15, %f34, %f27, %f15;")
    A("    add.u32 %r15, %r15, 1;")
    A("    bra DA_NOISE;")
    A("DA_DONE:")
    A("    div.rn.f32 %f12, %f12, %f11;")
    A("    div.rn.f32 %f13, %f13, %f11;")
    A("    div.rn.f32 %f14, %f14, %f11;")
    A("    div.rn.f32 %f15, %f15, %f11;")
    A("    cvt.rn.bf16.f32 %h0, %f12;")
    A("    cvt.rn.bf16.f32 %h1, %f13;")
    A("    cvt.rn.bf16.f32 %h2, %f14;")
    A("    cvt.rn.bf16.f32 %h3, %f15;")
    # out [(row*4096 + head*128 + dim)*2]
    A("    mul.lo.u32 %r20, %r5, 4096;")
    A("    mad.lo.u32 %r20, %r4, 128, %r20;")
    A("    mul.wide.u32 %rd15, %r20, 2;")
    A("    add.u64 %rd16, %rd4, %rd15;")
    A("    add.u64 %rd16, %rd16, %rd5;")
    A("    st.global.u16 [%rd16], %h0;")
    A("    st.global.u16 [%rd16+64], %h1;")
    A("    st.global.u16 [%rd16+128], %h2;")
    A("    st.global.u16 [%rd16+192], %h3;")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_swiglu16():
    """BF16 SwiGLU: out = bf16(bf16(silu(g)) * bf16(u)) on 16 x 19968.

    Input gu [16, 2*I] BF16 (gate columns then up columns), out [16,I] BF16.
    Grid (ceil(I/256), 16), block=256.
    """
    L = []
    A = L.append
    A(".visible .entry swiglu16(")
    A("    .param .u64 pGu, .param .u64 pOut)")
    A("{")
    A("    .reg .pred %p<4>;")
    A("    .reg .b16 %h<8>;")
    A("    .reg .b32 %r<16>;")
    A("    .reg .b64 %rd<10>;")
    A("    .reg .f32 %f<12>;")
    A("    ld.param.u64 %rd1, [pGu];")
    A("    ld.param.u64 %rd2, [pOut];")
    A("    mov.u32 %r1, %tid.x;")
    A("    mov.u32 %r2, %ctaid.x;")
    A("    shl.b32 %r3, %r2, 8;")
    A("    add.u32 %r3, %r3, %r1;")          # col
    A("    mov.u32 %r4, %ctaid.y;")          # row
    A("    setp.ge.u32 %p1, %r3, 19968;")
    A("    @%p1 bra SW_DONE;")
    A("    mul.lo.u32 %r5, %r4, 39936;")
    A("    add.u32 %r5, %r5, %r3;")          # gate idx
    A("    mul.wide.u32 %rd3, %r5, 2;")
    A("    add.u64 %rd4, %rd1, %rd3;")
    A("    ld.global.u16 %h0, [%rd4];")
    A("    cvt.f32.bf16 %f1, %h0;")          # g
    A("    ld.global.u16 %h1, [%rd4+39936];")  # up: +I*2 bytes = 39936
    A("    cvt.f32.bf16 %f2, %h1;")
    # silu = g / (1 + exp(-g))
    A("    neg.f32 %f3, %f1;")
    A("    mul.f32 %f3, %f3, 0f3FB8AA3B;")
    A("    ex2.approx.f32 %f3, %f3;")
    A("    add.f32 %f3, %f3, 0f3F800000;")
    A("    div.rn.f32 %f4, %f1, %f3;")
    A("    cvt.rn.bf16.f32 %h2, %f4;")
    A("    cvt.f32.bf16 %f4, %h2;")
    A("    mul.f32 %f4, %f4, %f2;")
    A("    cvt.rn.bf16.f32 %h3, %f4;")
    A("    mul.lo.u32 %r6, %r4, 19968;")
    A("    add.u32 %r6, %r6, %r3;")
    A("    mul.wide.u32 %rd5, %r6, 2;")
    A("    add.u64 %rd6, %rd2, %rd5;")
    A("    st.global.u16 [%rd6], %h3;")
    A("SW_DONE:")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_draft_top16():
    """Top-16 BF16 logit candidates for draft rows 1..15 (row 0 skipped).

    Grid (15 blocks), block 256. 16 selection passes; each winner is masked
    in the scratch logits buffer (written -inf) before the next pass.
    Outputs cand_scores [16,16] f32 and cand_ids [16,16] s32 (row index =
    block row 1..15).
    """
    L = []
    A = L.append
    A(".visible .entry draft_top16(")
    A("    .param .u64 pLogits, .param .u64 pScores, .param .u64 pIds,")
    A("    .param .u32 pVocab)")
    A("{")
    A("    .reg .pred %p<8>;")
    A("    .reg .b16 %h<4>;")
    A("    .reg .b32 %r<32>;")
    A("    .reg .b64 %rd<16>;")
    A("    .reg .f32 %f<16>;")
    A("    .shared .align 4 .b8 smS[32];")     # warp scores (8 f32)
    A("    .shared .align 4 .b8 smI[32];")     # warp ids (8 s32)
    A("    .shared .align 4 .b8 smW[8];")      # winner score/id/index
    A("    ld.param.u64 %rd1, [pLogits];")
    A("    ld.param.u64 %rd2, [pScores];")
    A("    ld.param.u64 %rd3, [pIds];")
    A("    ld.param.u32 %r1, [pVocab];")
    A("    mov.u32 %r2, %tid.x;")
    A("    shr.u32 %r3, %r2, 5;")             # warp
    A("    and.b32 %r4, %r2, 31;")            # lane
    A("    mov.u32 %r5, %ctaid.x;")
    A("    add.u32 %r5, %r5, 1;")             # block row 1..15
    A("    mul.lo.u32 %r6, %r5, %r1;")        # row base elements
    A("    mul.wide.u32 %rd4, %r6, 2;")
    A("    add.u64 %rd5, %rd1, %rd4;")       # logits row base
    A("    mov.u32 %r7, 0;")                 # candidate index k 0..15
    A("DT16_PASS:")
    A("    setp.ge.u32 %p1, %r7, 16;")
    A("    @%p1 bra DT16_DONE;")
    A("    mov.f32 %f1, 0fFF800000;")        # best score -inf
    A("    mov.u32 %r8, 0x7fffffff;")        # best id
    A("    mov.u32 %r9, %r2;")               # col = tid
    A("DT16_SCAN:")
    A("    setp.ge.u32 %p2, %r9, %r1;")
    A("    @%p2 bra DT16_SCAND;")
    A("    mul.wide.u32 %rd6, %r9, 2;")
    A("    add.u64 %rd7, %rd5, %rd6;")
    A("    ld.global.u16 %h0, [%rd7];")
    A("    cvt.f32.bf16 %f2, %h0;")
    # if f2 > best or (f2 == best and col < best_id): update
    A("    setp.gt.f32 %p3, %f2, %f1;")
    A("    setp.eq.f32 %p4, %f2, %f1;")
    A("    setp.lt.u32 %p5, %r9, %r8;")
    A("    and.pred %p4, %p4, %p5;")
    A("    or.pred %p3, %p3, %p4;")
    A("    selp.f32 %f1, %f2, %f1, %p3;")
    A("    selp.u32 %r8, %r9, %r8, %p3;")
    A("    add.u32 %r9, %r9, 256;")
    A("    bra DT16_SCAN;")
    A("DT16_SCAND:")
    # warp reduce (score, id) with tie id smaller
    for off in (16, 8, 4, 2, 1):
        A(f"    shfl.sync.down.b32 %f3, %f1, {off}, 0x1f, 0xffffffff;")
        A(f"    shfl.sync.down.b32 %r10, %r8, {off}, 0x1f, 0xffffffff;")
        A("    setp.gt.f32 %p3, %f3, %f1;")
        A("    setp.eq.f32 %p4, %f3, %f1;")
        A("    setp.lt.u32 %p5, %r10, %r8;")
        A("    and.pred %p4, %p4, %p5;")
        A("    or.pred %p3, %p3, %p4;")
        A("    selp.f32 %f1, %f3, %f1, %p3;")
        A("    selp.u32 %r8, %r10, %r8, %p3;")
    A("    mov.u32 %r11, smS;")
    A("    mov.u32 %r12, smI;")
    A("    setp.eq.u32 %p2, %r4, 0;")
    A("    @%p2 mad.lo.u32 %r13, %r3, 4, %r11;")
    A("    @%p2 st.shared.f32 [%r13], %f1;")
    A("    @%p2 mad.lo.u32 %r14, %r3, 4, %r12;")
    A("    @%p2 st.shared.u32 [%r14], %r8;")
    A("    bar.sync 0;")
    # warp 0 reduces 8 warp winners
    A("    setp.ne.u32 %p6, %r3, 0;")
    A("    @%p6 bra DT16_AFTERW;")
    A("    setp.lt.u32 %p2, %r4, 8;")
    A("    mov.f32 %f4, 0fFF800000;")
    A("    mov.u32 %r15, 0x7fffffff;")
    A("    @!%p2 bra DT16_W0RD;")
    A("    mad.lo.u32 %r13, %r4, 4, %r11;")
    A("    ld.shared.f32 %f4, [%r13];")
    A("    mad.lo.u32 %r14, %r4, 4, %r12;")
    A("    ld.shared.u32 %r15, [%r14];")
    A("DT16_W0RD:")
    for off in (4, 2, 1):
        A(f"    shfl.sync.down.b32 %f5, %f4, {off}, 0x1f, 0xffffffff;")
        A(f"    shfl.sync.down.b32 %r16, %r15, {off}, 0x1f, 0xffffffff;")
        A("    setp.gt.f32 %p3, %f5, %f4;")
        A("    setp.eq.f32 %p4, %f5, %f4;")
        A("    setp.lt.u32 %p5, %r16, %r15;")
        A("    and.pred %p4, %p4, %p5;")
        A("    or.pred %p3, %p3, %p4;")
        A("    selp.f32 %f4, %f5, %f4, %p3;")
        A("    selp.u32 %r15, %r16, %r15, %p3;")
    A("    setp.eq.u32 %p2, %r4, 0;")
    A("    @!%p2 bra DT16_W0RD2;")
    # lane 0: write score & id, mask logits[w] = -inf bf16 (0xFF80)
    A("    mad.lo.u32 %r17, %r5, 16, %r7;")
    A("    mul.wide.u32 %rd8, %r17, 4;")
    A("    add.u64 %rd9, %rd2, %rd8;")
    A("    st.global.f32 [%rd9], %f4;")
    A("    add.u64 %rd10, %rd3, %rd8;")
    A("    st.global.u32 [%rd10], %r15;")
    A("    mul.wide.u32 %rd11, %r15, 2;")
    A("    add.u64 %rd12, %rd5, %rd11;")
    A("    st.global.u16 [%rd12], 65408;")   # 0xFF80 (-inf)
    A("    membar.cta;")
    A("DT16_W0RD2:")
    A("DT16_AFTERW:")
    A("    bar.sync 0;")
    A("    add.u32 %r7, %r7, 1;")
    A("    bra DT16_PASS;")
    A("DT16_DONE:")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_selector_pairs():
    """Candidate-selector pair scores: 15 rows x 256 (16 pred x 16 succ).

    pred = anchor (row 0) or previous row's candidate pidx id; succ = current
    row's candidate sidx. v = sum_k bf16(pred_cb[pred,k]*gate[row+1,k]) *
    succ_cb[succ,k], warp sum fp32, score = succ.score + float(bf16(v)).
    Grid (32, 15), block=256 (8 warps); j = blockIdx.x*8 + warp.
    """
    L = []
    A = L.append
    A(".visible .entry selector_pairs(")
    A("    .param .u64 pPred, .param .u64 pSucc, .param .u64 pGate,")
    A("    .param .u64 pCandScores, .param .u64 pCandIds,")
    A("    .param .u64 pScores, .param .u32 pAnchor)")
    A("{")
    A("    .reg .pred %p<4>;")
    A("    .reg .b16 %h<10>;")
    A("    .reg .b32 %r<32>;")
    A("    .reg .b64 %rd<16>;")
    A("    .reg .f32 %f<16>;")
    A("    ld.param.u64 %rd1, [pPred];")
    A("    ld.param.u64 %rd2, [pSucc];")
    A("    ld.param.u64 %rd3, [pGate];")
    A("    ld.param.u64 %rd4, [pCandScores];")
    A("    ld.param.u64 %rd5, [pCandIds];")
    A("    ld.param.u64 %rd6, [pScores];")
    A("    ld.param.u32 %r1, [pAnchor];")
    A("    mov.u32 %r2, %tid.x;")
    A("    shr.u32 %r3, %r2, 5;")             # warp 0..7
    A("    and.b32 %r4, %r2, 31;")            # lane
    A("    mov.u32 %r5, %ctaid.x;")
    A("    shl.b32 %r5, %r5, 3;")
    A("    add.u32 %r5, %r5, %r3;")           # j 0..255
    A("    shr.u32 %r6, %r5, 4;")             # pidx
    A("    and.b32 %r7, %r5, 15;")            # sidx
    A("    mov.u32 %r8, %ctaid.y;")           # selector row 0..14
    # pred id: row==0 ? anchor : cand_ids[row*16 + pidx]  (cand row index = row)
    A("    setp.eq.u32 %p1, %r8, 0;")
    A("    @%p1 bra SP_PREDANCHOR;")
    A("    shl.b32 %r9, %r8, 4;")
    A("    add.u32 %r9, %r9, %r6;")
    A("    mul.wide.u32 %rd7, %r9, 4;")
    A("    add.u64 %rd8, %rd5, %rd7;")
    A("    ld.global.u32 %r10, [%rd8];")
    A("    bra SP_HAVEP;")
    A("SP_PREDANCHOR:")
    A("    mov.u32 %r10, %r1;")
    A("SP_HAVEP:")
    # succ id: cand_ids[(row+1)*16 + sidx]
    A("    add.u32 %r11, %r8, 1;")
    A("    shl.b32 %r11, %r11, 4;")
    A("    add.u32 %r11, %r11, %r7;")
    A("    mul.wide.u32 %rd7, %r11, 4;")
    A("    add.u64 %rd8, %rd5, %rd7;")
    A("    ld.global.u32 %r12, [%rd8];")
    # succ score: cand_scores[(row+1)*16 + sidx]
    A("    mul.wide.u32 %rd9, %r11, 4;")
    A("    add.u64 %rd10, %rd4, %rd9;")
    A("    ld.global.f32 %f10, [%rd10];")
    # gate row (row+1), k = lane + 32*kk
    A("    shl.b32 %r13, %r10, 8;")           # pred*256 elements? then *2
    A("    mul.wide.u32 %rd11, %r13, 2;")
    A("    add.u64 %rd11, %rd1, %rd11;")     # pred row ptr
    A("    shl.b32 %r14, %r12, 8;")
    A("    mul.wide.u32 %rd12, %r14, 2;")
    A("    add.u64 %rd12, %rd2, %rd12;")     # succ row ptr
    A("    shl.b32 %r15, %r8, 8;")
    A("    add.u32 %r15, %r15, 256;")         # (row+1)*256 elements
    A("    mul.wide.u32 %rd13, %r15, 2;")
    A("    add.u64 %rd13, %rd3, %rd13;")     # gate row ptr
    A("    shl.b32 %r16, %r4, 1;")
    A("    cvt.u64.u32 %rd14, %r16;")
    A("    add.u64 %rd11, %rd11, %rd14;")
    A("    add.u64 %rd12, %rd12, %rd14;")
    A("    add.u64 %rd13, %rd13, %rd14;")
    A("    mov.f32 %f1, 0f00000000;")
    for kk in range(8):
        off = kk * 64
        A(f"    ld.global.u16 %h0, [%rd11+{off}];")
        A(f"    ld.global.u16 %h1, [%rd13+{off}];")
        A(f"    ld.global.u16 %h2, [%rd12+{off}];")
        A("    cvt.f32.bf16 %f2, %h0;")
        A("    cvt.f32.bf16 %f3, %h1;")
        A("    cvt.f32.bf16 %f4, %h2;")
        A("    mul.f32 %f2, %f2, %f3;")
        A("    cvt.rn.bf16.f32 %h3, %f2;")
        A("    cvt.f32.bf16 %f2, %h3;")
        A("    fma.rn.f32 %f1, %f2, %f4, %f1;")
    # warp_sum shfl_down 16,8,4,2,1
    for off in (16, 8, 4, 2, 1):
        A(f"    shfl.sync.down.b32 %f5, %f1, {off}, 0x1f, 0xffffffff;")
        A("    add.f32 %f1, %f1, %f5;")
    A("    setp.ne.u32 %p2, %r4, 0;")
    A("    @%p2 bra SP_DONE;")
    A("    cvt.rn.bf16.f32 %h4, %f1;")
    A("    cvt.f32.bf16 %f1, %h4;")
    A("    add.f32 %f1, %f1, %f10;")
    # scores[row*256 + j]
    A("    shl.b32 %r17, %r8, 8;")
    A("    add.u32 %r17, %r17, %r5;")
    A("    mul.wide.u32 %rd15, %r17, 4;")
    A("    add.u64 %rd15, %rd6, %rd15;")
    A("    st.global.f32 [%rd15], %f1;")
    A("SP_DONE:")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_selector_choose():
    """Greedy candidate chain selection (single thread)."""
    L = []
    A = L.append
    A(".visible .entry selector_choose(")
    A("    .param .u64 pScores, .param .u64 pCandScores, .param .u64 pCandIds,")
    A("    .param .u64 pOut, .param .u32 pAnchor)")
    A("{")
    A("    .reg .pred %p<8>;")
    A("    .reg .b32 %r<24>;")
    A("    .reg .b64 %rd<16>;")
    A("    .reg .f32 %f<8>;")
    A("    ld.param.u64 %rd1, [pScores];")
    A("    ld.param.u64 %rd2, [pCandScores];")
    A("    ld.param.u64 %rd3, [pCandIds];")
    A("    ld.param.u64 %rd4, [pOut];")
    A("    ld.param.u32 %r1, [pAnchor];")
    A("    st.global.u32 [%rd4], %r1;")
    A("    mov.u32 %r2, 0;")                 # last candidate index
    A("    mov.u32 %r3, 0;")                 # row r 0..14
    A("SC_ROW:")
    A("    setp.ge.u32 %p1, %r3, 15;")
    A("    @%p1 bra SC_DONE;")
    # base = scores + r*256 + last*16
    A("    shl.b32 %r4, %r3, 8;")
    A("    shl.b32 %r5, %r2, 4;")
    A("    add.u32 %r4, %r4, %r5;")
    A("    mul.wide.u32 %rd5, %r4, 4;")
    A("    add.u64 %rd6, %rd1, %rd5;")
    A("    ld.global.f32 %f1, [%rd6];")      # best score
    # cand row = (r+1)*16 + i
    A("    add.u32 %r6, %r3, 1;")
    A("    shl.b32 %r6, %r6, 4;")
    A("    mul.wide.u32 %rd7, %r6, 4;")
    A("    add.u64 %rd8, %rd3, %rd7;")
    A("    ld.global.u32 %r7, [%rd8];")      # best id (i=0)
    A("    mov.u32 %r8, 0;")                 # best index
    A("    mov.u32 %r9, 1;")                 # i
    A("SC_IN:")
    A("    setp.ge.u32 %p2, %r9, 16;")
    A("    @%p2 bra SC_IND;")
    A("    mul.wide.u32 %rd9, %r9, 4;")
    A("    add.u64 %rd10, %rd6, %rd9;")
    A("    ld.global.f32 %f2, [%rd10];")
    A("    add.u64 %rd10, %rd8, %rd9;")
    A("    ld.global.u32 %r10, [%rd10];")
    A("    setp.gt.f32 %p3, %f2, %f1;")
    A("    setp.eq.f32 %p4, %f2, %f1;")
    A("    setp.lt.u32 %p5, %r10, %r7;")
    A("    and.pred %p4, %p4, %p5;")
    A("    or.pred %p3, %p3, %p4;")
    A("    selp.f32 %f1, %f2, %f1, %p3;")
    A("    selp.u32 %r7, %r10, %r7, %p3;")
    A("    selp.u32 %r8, %r9, %r8, %p3;")
    A("    add.u32 %r9, %r9, 1;")
    A("    bra SC_IN;")
    A("SC_IND:")
    A("    add.u32 %r11, %r3, 1;")
    A("    mul.wide.u32 %rd11, %r11, 4;")
    A("    add.u64 %rd12, %rd4, %rd11;")
    A("    st.global.u32 [%rd12], %r7;")
    A("    mov.u32 %r2, %r8;")
    A("    add.u32 %r3, %r3, 1;")
    A("    bra SC_ROW;")
    A("SC_DONE:")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_capture_taps():
    """Convert target FP32 residual rows to BF16 taps at grouped layout.

    dst layout [max_rows, 5, H] BF16. Row r in [0,T) writes slot =
    (pos0 + r) - row0_abs if 0 <= slot < max_rows at tap `tap`.
    Grid = T rows, block = 256.
    """
    L = []
    A = L.append
    A(".visible .entry capture_taps(")
    A("    .param .u64 pX, .param .u64 pDst,")
    A("    .param .u32 pT, .param .u32 pTap, .param .s32 pPos0,")
    A("    .param .s32 pRow0, .param .u32 pMaxRows)")
    A("{")
    A("    .reg .pred %p<4>;")
    A("    .reg .b16 %h<4>;")
    A("    .reg .b32 %r<32>;")
    A("    .reg .b64 %rd<16>;")
    A("    .reg .f32 %f<8>;")
    A("    ld.param.u64 %rd1, [pX];")
    A("    ld.param.u64 %rd2, [pDst];")
    A("    ld.param.u32 %r1, [pT];")
    A("    ld.param.u32 %r2, [pTap];")
    A("    ld.param.s32 %r3, [pPos0];")
    A("    ld.param.s32 %r4, [pRow0];")
    A("    ld.param.u32 %r5, [pMaxRows];")
    A("    mov.u32 %r6, %tid.x;")
    A("    mov.u32 %r7, %ctaid.x;")          # row r
    A("    setp.ge.u32 %p1, %r7, %r1;")
    A("    @%p1 bra CT_DONE;")
    A("    add.s32 %r8, %r3, %r7;")
    A("    sub.s32 %r8, %r8, %r4;")          # slot
    A("    setp.lt.s32 %p2, %r8, 0;")
    A("    @%p2 bra CT_DONE;")
    A("    setp.ge.u32 %p3, %r8, %r5;")
    A("    @%p3 bra CT_DONE;")
    # src row base: X + r*H*4 ; dst base: Dst + (slot*5 + tap)*H*2
    A("    mul.lo.u32 %r9, %r7, 6656;")
    A("    mul.wide.u32 %rd3, %r9, 4;")
    A("    add.u64 %rd4, %rd1, %rd3;")
    A("    mul.lo.u32 %r10, %r8, 5;")
    A("    add.u32 %r10, %r10, %r2;")
    A("    mul.lo.u32 %r10, %r10, 6656;")
    A("    mul.wide.u32 %rd5, %r10, 2;")
    A("    add.u64 %rd6, %rd2, %rd5;")
    A("    mov.u32 %r11, %r6;")
    A("CT_LOOP:")
    A("    setp.ge.u32 %p1, %r11, 6656;")
    A("    @%p1 bra CT_DONE;")
    A("    shl.b32 %r12, %r11, 2;")
    A("    cvt.u64.u32 %rd7, %r12;")
    A("    add.u64 %rd8, %rd4, %rd7;")
    A("    ld.global.f32 %f1, [%rd8];")
    A("    shl.b32 %r13, %r11, 1;")
    A("    cvt.u64.u32 %rd9, %r13;")
    A("    add.u64 %rd10, %rd6, %rd9;")
    A("    cvt.rn.bf16.f32 %h0, %f1;")
    A("    st.global.u16 [%rd10], %h0;")
    A("    add.u32 %r11, %r11, 256;")
    A("    bra CT_LOOP;")
    A("CT_DONE:")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)



def _gen_round_bf16_rows():
    """In-place FP32 -> BF16-rounded FP32 rows (debug/bf16-residual option)."""
    L = []
    A = L.append
    A(".visible .entry round_bf16_rows(")
    A("    .param .u64 pX, .param .u32 pT, .param .u32 pN)")
    A("{")
    A("    .reg .pred %p<2>;")
    A("    .reg .b16 %h<2>;")
    A("    .reg .b32 %r<12>;")
    A("    .reg .b64 %rd<8>;")
    A("    .reg .f32 %f<4>;")
    A("    ld.param.u64 %rd1, [pX];")
    A("    ld.param.u32 %r1, [pT];")
    A("    ld.param.u32 %r2, [pN];")
    A("    mov.u32 %r3, %tid.x;")
    A("    mov.u32 %r4, %ctaid.x;")
    A("    setp.ge.u32 %p1, %r4, %r1;")
    A("    @%p1 bra RBR_DONE;")
    A("    mul.lo.u32 %r5, %r4, %r2;")
    A("    shl.b32 %r5, %r5, 2;")
    A("    cvt.u64.u32 %rd2, %r5;")
    A("    add.u64 %rd3, %rd1, %rd2;")
    A("    mov.u32 %r6, %r3;")
    A("RBR_LOOP:")
    A("    setp.ge.u32 %p1, %r6, %r2;")
    A("    @%p1 bra RBR_DONE;")
    A("    mul.wide.u32 %rd4, %r6, 4;")
    A("    add.u64 %rd5, %rd3, %rd4;")
    A("    ld.global.f32 %f1, [%rd5];")
    A("    cvt.rn.bf16.f32 %h0, %f1;")
    A("    cvt.f32.bf16 %f1, %h0;")
    A("    st.global.f32 [%rd5], %f1;")
    A("    add.u32 %r6, %r6, 256;")
    A("    bra RBR_LOOP;")
    A("RBR_DONE:")
    A("    ret;")
    A("}")
    A("")
    return "\n".join(L)


def _gen_quant8_rows_bf16():
    """Dynamic per-row INT8 quant from BF16 input, canonical layout + xsum.

    Grid = T rows, block = 256; chunks of 4 bf16 (8 bytes) per thread,
    scale = fp16(max(amax/127, 2^-24)), q = round_nearest(x/scale), clamp.
    Outputs XQ [T,K] int8, XS [T,K/256] int32, XSC [T] fp32.
    """
    bsmax = _block_max_f("%f10", "%f2", "%f11", "%r2", "%r3", "%r4", 8, "%p2", "%r11")
    xs = _xsum_row_phase("QB16", "%rd2", "%rd3", "%r3", "%r2")
    return f"""
.visible .entry quant8_rows_bf16(
    .param .u64 pX, .param .u64 pXQ, .param .u64 pXS, .param .u64 pXSC,
    .param .u32 pT, .param .u32 pN)
{{
    .reg .pred %p<8>;
    .reg .b16 %h<2>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<20>;
    .shared .align 4 .b8 smem[64];

    ld.param.u64 %rd1, [pX];
    ld.param.u64 %rd2, [pXQ];
    ld.param.u64 %rd3, [pXS];
    ld.param.u64 %rd4, [pXSC];
    ld.param.u32 %r5, [pT];
    ld.param.u32 %r7, [pN];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, smem;
    mov.u32 %r6, %ctaid.x;
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra QB16_DONE;

    shl.b32 %r8, %r7, 1;              // N*2 row bytes (bf16)
    mul.lo.u32 %r9, %r6, %r8;
    cvt.u64.u32 %rd5, %r9;
    add.u64 %rd1, %rd1, %rd5;         // X row
    mul.lo.u32 %r9, %r6, %r7;
    cvt.u64.u32 %rd5, %r9;
    add.u64 %rd2, %rd2, %rd5;         // XQ row
    shl.b32 %r9, %r6, 2;
    cvt.u64.u32 %rd5, %r9;
    add.u64 %rd4, %rd4, %rd5;         // XSC row
    shr.u32 %r8, %r7, 2;              // C = N/4
    shr.u32 %r9, %r7, 8;              // G

    // pass 1: amax
    mov.f32 %f10, 0f00000000;
    mov.u32 %r10, %r1;
QB16_P1:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra QB16_P1D;
    shl.b32 %r11, %r10, 3;            // chunk*8 bytes
    cvt.u64.u32 %rd5, %r11;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.v2.u32 {{%r20,%r21}}, [%rd6];
    shl.b32 %r22, %r20, 16;
    mov.b32 %f1, %r22;
    and.b32 %r23, %r20, 0xFFFF0000;
    mov.b32 %f2, %r23;
    shl.b32 %r24, %r21, 16;
    mov.b32 %f3, %r24;
    and.b32 %r25, %r21, 0xFFFF0000;
    mov.b32 %f4, %r25;
    abs.f32 %f1, %f1;
    abs.f32 %f2, %f2;
    abs.f32 %f3, %f3;
    abs.f32 %f4, %f4;
    max.f32 %f10, %f10, %f1;
    max.f32 %f10, %f10, %f2;
    max.f32 %f10, %f10, %f3;
    max.f32 %f10, %f10, %f4;
    add.u32 %r10, %r10, 256;
    bra QB16_P1;
QB16_P1D:
{bsmax}
    div.rn.f32 %f12, %f11, 0f42FE0000;
    max.f32 %f12, %f12, 0f33800000;
    cvt.rn.f16.f32 %h0, %f12;
    cvt.f32.f16 %f12, %h0;
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra QB16_SC;
    st.global.f32 [%rd4], %f12;
QB16_SC:
    div.rn.f32 %f13, 0f3F800000, %f12;

    mov.u32 %r10, %r1;
QB16_P2:
    setp.ge.u32 %p1, %r10, %r8;
    @%p1 bra QB16_P2D;
    shl.b32 %r11, %r10, 3;
    cvt.u64.u32 %rd5, %r11;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.v2.u32 {{%r20,%r21}}, [%rd6];
    shl.b32 %r22, %r20, 16;
    mov.b32 %f1, %r22;
    and.b32 %r23, %r20, 0xFFFF0000;
    mov.b32 %f2, %r23;
    shl.b32 %r24, %r21, 16;
    mov.b32 %f3, %r24;
    and.b32 %r25, %r21, 0xFFFF0000;
    mov.b32 %f4, %r25;
    mul.rn.f32 %f1, %f1, %f13;
    mul.rn.f32 %f2, %f2, %f13;
    mul.rn.f32 %f3, %f3, %f13;
    mul.rn.f32 %f4, %f4, %f13;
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
    cvt.u64.u32 %rd5, %r11;
    add.u64 %rd6, %rd2, %rd5;
    st.global.u32 [%rd6], %r28;
    add.u32 %r10, %r10, 256;
    bra QB16_P2;
QB16_P2D:
    mov.u32 %r12, %r9;
    mul.lo.u32 %r14, %r6, %r9;
{xs}
QB16_DONE:
    ret;
}}
"""


def _gen_draft_top16_split():
    """Split-vocabulary top-16 candidates: grid (15 rows, S splits), block256.

    Each block finds top-16 in its slice by 16 selection passes (masking the
    chosen logit to -inf inside its own disjoint slice) and writes local
    candidates to split_scores/split_ids [(row-1)*S*16 + s*16 + k].
    """
    wr = []
    for off in (16, 8, 4, 2, 1):
        wr.append(f"    shfl.sync.down.b32 %f3, %f1, {off}, 0x1f, 0xffffffff;")
        wr.append(f"    shfl.sync.down.b32 %r10, %r10, {off}, 0x1f, 0xffffffff;")
        wr.append("    setp.gt.f32 %p3, %f3, %f1;")
        wr.append("    setp.eq.f32 %p4, %f3, %f1;")
        wr.append("    setp.lt.u32 %p5, %r10, %r10;")  # placeholder fixed below
    # Build comparator properly: need old r10; use temp r11 for exchanged id
    wr = []
    for off in (16, 8, 4, 2, 1):
        wr += [
            f"    shfl.sync.down.b32 %f3, %f1, {off}, 0x1f, 0xffffffff;",
            f"    shfl.sync.down.b32 %r11, %r10, {off}, 0x1f, 0xffffffff;",
            "    setp.gt.f32 %p3, %f3, %f1;",
            "    setp.eq.f32 %p4, %f3, %f1;",
            "    setp.lt.u32 %p5, %r11, %r10;",
            "    and.pred %p4, %p4, %p5;",
            "    or.pred %p3, %p3, %p4;",
            "    selp.f32 %f1, %f3, %f1, %p3;",
            "    selp.u32 %r10, %r11, %r10, %p3;",
        ]
    w0 = []
    for off in (4, 2, 1):
        w0 += [
            f"    shfl.sync.down.b32 %f5, %f4, {off}, 0x1f, 0xffffffff;",
            f"    shfl.sync.down.b32 %r16, %r15, {off}, 0x1f, 0xffffffff;",
            "    setp.gt.f32 %p3, %f5, %f4;",
            "    setp.eq.f32 %p4, %f5, %f4;",
            "    setp.lt.u32 %p5, %r16, %r15;",
            "    and.pred %p4, %p4, %p5;",
            "    or.pred %p3, %p3, %p4;",
            "    selp.f32 %f4, %f5, %f4, %p3;",
            "    selp.u32 %r15, %r16, %r15, %p3;",
        ]
    return f"""
.visible .entry draft_top16_split(
    .param .u64 pLogits, .param .u64 pSScores, .param .u64 pSIds,
    .param .u32 pVocab, .param .u32 pChunkLines)
{{
    .reg .pred %p<8>;
    .reg .b16 %h<4>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<16>;
    .shared .align 4 .b8 smS[32];
    .shared .align 4 .b8 smI[32];

    ld.param.u64 %rd1, [pLogits];
    ld.param.u64 %rd2, [pSScores];
    ld.param.u64 %rd3, [pSIds];
    ld.param.u32 %r5, [pVocab];
    ld.param.u32 %r6, [pChunkLines];      // split chunk size
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    and.b32 %r3, %r1, 31;
    mov.u32 %r4, %ctaid.x;
    add.u32 %r4, %r4, 1;                  // row 1..15
    mov.u32 %r7, %ctaid.y;                // split idx
    mul.lo.u32 %r8, %r7, %r6;             // start
    add.u32 %r9, %r8, %r6;
    min.u32 %r9, %r9, %r5;                // end
    setp.ge.u32 %p1, %r8, %r5;
    @%p1 bra DT16S_DONE;
    // rowbase = logits + row*V*2
    mul.lo.u32 %r12, %r4, %r5;
    mul.wide.u32 %rd4, %r12, 2;
    add.u64 %rd4, %rd1, %rd4;

    // Note: need pSplits to compute split output base; use chunk = ceil(V/S)
    // pass splits = ctaid? compute S = (V + chunk -1)/chunk on host; here passed? use ctaid.y count via pSplits param omitted -> derive S from gridDim.y

    mov.u32 %r14, 0;                      // k
DT16S_PASS:
    setp.ge.u32 %p1, %r14, 16;
    @%p1 bra DT16S_DONE;
    mov.f32 %f1, 0fFF800000;
    mov.u32 %r10, 0x7fffffff;
    add.u32 %r20, %r8, %r1;               // col = start + tid
DT16S_SCAN:
    setp.ge.u32 %p2, %r20, %r9;
    @%p2 bra DT16S_SCAND;
    mul.wide.u32 %rd5, %r20, 2;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.u16 %h0, [%rd6];
    cvt.u32.u16 %r21, %h0;
    shl.b32 %r21, %r21, 16;
    mov.b32 %f2, %r21;
    setp.gt.f32 %p3, %f2, %f1;
    setp.eq.f32 %p4, %f2, %f1;
    setp.lt.u32 %p5, %r20, %r10;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    selp.f32 %f1, %f2, %f1, %p3;
    selp.u32 %r10, %r20, %r10, %p3;
    add.u32 %r20, %r20, 256;
    bra DT16S_SCAN;
DT16S_SCAND:
{chr(10).join(wr)}
    mov.u32 %r22, smS;
    mov.u32 %r23, smI;
    setp.eq.u32 %p2, %r3, 0;
    @%p2 mad.lo.u32 %r24, %r2, 4, %r22;
    @%p2 st.shared.f32 [%r24], %f1;
    @%p2 mad.lo.u32 %r25, %r2, 4, %r23;
    @%p2 st.shared.u32 [%r25], %r10;
    bar.sync 0;
    setp.ne.u32 %p6, %r2, 0;
    @%p6 bra DT16S_AFW;
    setp.lt.u32 %p2, %r3, 8;
    mov.f32 %f4, 0fFF800000;
    mov.u32 %r15, 0x7fffffff;
    @!%p2 bra DT16S_W0RD;
    mad.lo.u32 %r24, %r3, 4, %r22;
    ld.shared.f32 %f4, [%r24];
    mad.lo.u32 %r25, %r3, 4, %r23;
    ld.shared.u32 %r15, [%r25];
DT16S_W0RD:
{chr(10).join(w0)}
    setp.eq.u32 %p2, %r3, 0;
    @!%p2 bra DT16S_W0D2;
    // split output index: ((row-1)*gridDim.y + split)*16 + k
    mov.u32 %r26, %ctaid.y;
    mov.u32 %r27, %nctaid.y;
    sub.u32 %r28, %r4, 1;
    mad.lo.u32 %r28, %r28, %r27, %r26;
    shl.b32 %r28, %r28, 4;
    add.u32 %r28, %r28, %r14;
    mul.wide.u32 %rd7, %r28, 4;
    add.u64 %rd8, %rd2, %rd7;
    st.global.f32 [%rd8], %f4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.u32 [%rd8], %r15;
    mul.wide.u32 %rd9, %r15, 2;
    add.u64 %rd10, %rd4, %rd9;
    st.global.u16 [%rd10], 65408;
    membar.cta;
DT16S_W0D2:
DT16S_AFW:
    bar.sync 0;
    add.u32 %r14, %r14, 1;
    bra DT16S_PASS;
DT16S_DONE:
    ret;
}}
"""


def _gen_draft_top16_merge():
    """Merge split top-16 candidates: grid 15 blocks, 32 threads each."""
    red = []
    for off in (16, 8, 4, 2, 1):
        red += [
            f"    shfl.sync.down.b32 %f2, %f1, {off}, 0x1f, 0xffffffff;",
            f"    shfl.sync.down.b32 %r10, %r9, {off}, 0x1f, 0xffffffff;",
            f"    shfl.sync.down.b32 %r11, %r12, {off}, 0x1f, 0xffffffff;",
            "    setp.gt.f32 %p3, %f2, %f1;",
            "    setp.eq.f32 %p4, %f2, %f1;",
            "    setp.lt.u32 %p5, %r10, %r9;",
            "    and.pred %p4, %p4, %p5;",
            "    or.pred %p3, %p3, %p4;",
            "    selp.f32 %f1, %f2, %f1, %p3;",
            "    selp.u32 %r9, %r10, %r9, %p3;",
            "    selp.u32 %r12, %r11, %r12, %p3;",
        ]
    return f"""
.visible .entry draft_top16_merge(
    .param .u64 pSScores, .param .u64 pSIds,
    .param .u64 pOScores, .param .u64 pOIds,
    .param .u32 pSplits)
{{
    .reg .pred %p<8>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<10>;
    .shared .align 4 .b8 smM[512];

    ld.param.u64 %rd1, [pSScores];
    ld.param.u64 %rd2, [pSIds];
    ld.param.u64 %rd3, [pOScores];
    ld.param.u64 %rd4, [pOIds];
    ld.param.u32 %r5, [pSplits];
    mov.u32 %r1, %tid.x;                 // lane
    mov.u32 %r2, %ctaid.x;
    add.u32 %r2, %r2, 1;                 // row 1..15
    shl.b32 %r6, %r5, 4;                 // C = splits*16
    sub.u32 %r7, %r2, 1;
    mul.lo.u32 %r7, %r7, %r6;            // split base candidate offset
    mov.u32 %r8, smM;
    mov.u32 %r13, %r1;
DTM_INIT:
    setp.ge.u32 %p1, %r13, %r6;
    @%p1 bra DTM_INITD;
    add.u32 %r14, %r8, %r13;
    st.shared.u8 [%r14], 0;
    add.u32 %r13, %r13, 32;
    bra DTM_INIT;
DTM_INITD:
    bar.sync 0;
    mov.u32 %r14, 0;                     // k 0..15
DTM_PASS:
    setp.ge.u32 %p1, %r14, 16;
    @%p1 bra DTM_DONE;
    mov.f32 %f1, 0fFF800000;
    mov.u32 %r9, 0x7fffffff;
    mov.u32 %r12, 0xffffffff;
    mov.u32 %r13, %r1;
DTM_SCAN:
    setp.ge.u32 %p2, %r13, %r6;
    @%p2 bra DTM_SCAND;
    add.u32 %r15, %r8, %r13;
    ld.shared.u8 %r16, [%r15];
    setp.ne.u32 %p3, %r16, 0;
    @%p3 bra DTM_SKIP;
    add.u32 %r17, %r7, %r13;
    mul.wide.u32 %rd5, %r17, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.u64 %rd6, %rd2, %rd5;
    ld.global.u32 %r18, [%rd6];
    setp.gt.f32 %p3, %f2, %f1;
    setp.eq.f32 %p4, %f2, %f1;
    setp.lt.u32 %p5, %r18, %r9;
    and.pred %p4, %p4, %p5;
    or.pred %p3, %p3, %p4;
    selp.f32 %f1, %f2, %f1, %p3;
    selp.u32 %r9, %r18, %r9, %p3;
    selp.u32 %r12, %r13, %r12, %p3;
DTM_SKIP:
    add.u32 %r13, %r13, 32;
    bra DTM_SCAN;
DTM_SCAND:
{chr(10).join(red)}
    setp.ne.u32 %p2, %r1, 0;
    @%p2 bra DTM_AFTER;
    shl.b32 %r19, %r2, 4;
    add.u32 %r19, %r19, %r14;
    mul.wide.u32 %rd7, %r19, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f1;
    add.u64 %rd8, %rd4, %rd7;
    st.global.u32 [%rd8], %r9;
    add.u32 %r20, %r8, %r12;
    st.shared.u8 [%r20], 1;
DTM_AFTER:
    bar.sync 0;
    add.u32 %r14, %r14, 1;
    bra DTM_PASS;
DTM_DONE:
    ret;
}}
"""

PTX_DFLASH = "".join([
    _gen_w4a16_mma16(64),
    _gen_w4a16_mma16(128),
    _gen_dense_bf16_m16(),
    _gen_rmsnorm_bf16_rows(),
    _gen_embed_raw16(),
    _gen_dconv16(),
    _gen_draft_qk_rope16(),
    _gen_draft_ctx_kv(),
    _gen_draft_attn16(),
    _gen_swiglu16(),
    _gen_draft_top16(),
    _gen_selector_pairs(),
    _gen_selector_choose(),
    _gen_capture_taps(),
    _gen_round_bf16_rows(),
    _gen_quant8_rows_bf16(),
    _gen_draft_top16_split(),
    _gen_draft_top16_merge(),
])
