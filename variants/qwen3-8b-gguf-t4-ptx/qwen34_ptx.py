#!/usr/bin/env python3
"""Qwen3-4B dense-specific kernels (32 Q / 8 KV attention + generic add)."""
import ctypes
import t4ptx

_src = t4ptx.PTX_SRC
_start = _src.index(".visible .entry attn(")
_end = _src.index("\n}\n", _start) + 3
_attn = _src[_start:_end]
_attn = _attn.replace(".visible .entry attn(", ".visible .entry attn32(", 1)
_attn = _attn.replace("shr.u32 %r7, %r5, 1;", "shr.u32 %r7, %r5, 2;", 1)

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

PTX34 = t4ptx.PTX_SRC + "\n" + _attn + _ADD


class GPU34(t4ptx.GPU):
    def __init__(self, device=0):
        super().__init__(device=device, ptx=PTX34)

    def attn32(self, Q, K, V, O, n, qh=32, kvh=8, scale=0.08838834764831845):
        self.launch("attn32", [Q, K, V, O, ctypes.c_uint32(n),
                               ctypes.c_uint32(qh), ctypes.c_uint32(kvh),
                               ctypes.c_float(scale)], 1, 1024)

    def add_loop(self, X, Y, N):
        self.launch("add_loop", [X, Y, ctypes.c_uint32(N)], 1, 256)
