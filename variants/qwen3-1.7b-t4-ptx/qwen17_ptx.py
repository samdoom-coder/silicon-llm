#!/usr/bin/env python3
"""Qwen3-1.7B-specific kernels (fused add+rmsnorm, generic residual add)."""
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

PTX17 = t4ptx.PTX_SRC + _ADD + _FUSED


class GPU17(t4ptx.GPU):
    def __init__(self, device=0):
        super().__init__(device=device, ptx=PTX17)

    def add_loop(self, X, Y, N):
        self.launch("add_loop", [X, Y, ctypes.c_uint32(N)], 1, 256)

    def add_rmsnorm(self, X, R, W, H, N, eps=1e-6):
        self.launch("add_rmsnorm", [X, R, W, H, ctypes.c_uint32(N),
                                    ctypes.c_float(eps)], 1, 256)
