#!/usr/bin/env python3
"""Muse Glimmer 1.5 30B fractional_q4 GEMV in hand-written PTX (SM86 / RTX 3090).

Implements the canonical INT4w / INT8a scheme from
`meta-models/Muse-Glimmer-1.5-30B-INT4` (`packed_quant_config.json`,
`qat_quantization_spec.json`):

  weight_packed  uint8 [M, K/2]     low nibble = even col, high nibble = odd col
  weight_scale   fp16  [M, K/256]   per-256-weight group scale
  weight_offset  fp16  [M, K/256]   fractional zero point (offset)
  dequant        w = (q + offset) * scale,  q in [0, 15]

  activations    dynamic per-token symmetric INT8, range [-127, 127]
  xq             int8  [K]
  xsum           int32 [K/256]      per-group sums of xq
  x_scale        float32            per-token activation scale

  y[row] = x_scale * sum_g scale[row,g] * ( sum_i q[row,i]*xq[i]
                                            + offset[row,g] * sum_i xq[i] )

The kernel is a pure PTX GEMV: one warp per output row, 8 rows per block
(256 threads), 32 lanes x 8 weights = one 256-weight group per iteration.
A group's 256 packed codes are 128 contiguous bytes, so each lane loads one
u32 and the warp issues one coalesced 128-byte transaction. Nibbles are split
into even/odd int8 words, activations are byte-permuted with `prmt` to match,
and the dot products use `dp4a.s32.s32` (Ampere INT8 dot-product).

No CUDA C, no cuBLAS, no PyTorch in the hot path. Host launcher is plain
ctypes + libcuda, in the same style as the T4 variants' `t4ptx.py`.
"""
import ctypes
import os

import numpy as np

PTX_SRC = r"""
.version 8.0
.target sm_86
.address_size 64

// ===========================================================================
// q4gemv_gs256: Muse Glimmer fractional_q4 GEMV, group size 256.
//   W  [M, K/2]   uint8, low nibble = even column, high nibble = odd column
//   S  [M, K/256] fp16  weight_scale
//   O  [M, K/256] fp16  weight_offset (fractional zero point)
//   XQ [K]        int8  per-token symmetric activation
//   XS [K/256]    int32 per-group sums of XQ
//   Y  [M]        fp32  output = x_scale * sum_g S*(dot_g + O*xsum_g)
// Grid: ceil(M/8) blocks, blockDim.x = 256 (8 warps, one output row per warp).
// K must be a multiple of 256.
// ===========================================================================
.visible .entry q4gemv_gs256(
    .param .u64 pW, .param .u64 pS, .param .u64 pO,
    .param .u64 pXQ, .param .u64 pXS, .param .u64 pY,
    .param .u32 pM, .param .u32 pK, .param .f32 pXscale)
{
    .reg .pred %p<4>;
    .reg .b16 %h<4>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [pW];
    ld.param.u64 %rd2, [pS];
    ld.param.u64 %rd3, [pO];
    ld.param.u64 %rd4, [pXQ];
    ld.param.u64 %rd5, [pXS];
    ld.param.u64 %rd6, [pY];
    ld.param.u32 %r1, [pM];
    ld.param.u32 %r2, [pK];
    ld.param.f32 %f1, [pXscale];

    mov.u32 %r3, %tid.x;
    shr.u32 %r4, %r3, 5;              // warp id in block
    and.b32 %r5, %r3, 31;             // lane id
    mov.u32 %r6, %ctaid.x;
    mad.lo.u32 %r7, %r6, 8, %r4;      // output row
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra DONE;

    shr.u32 %r8, %r2, 8;              // G = K / 256 groups
    shr.u32 %r9, %r2, 1;              // packed row stride = K / 2 bytes
    mul.lo.u32 %r10, %r7, %r9;
    cvt.u64.u32 %rd7, %r10;
    add.u64 %rd8, %rd1, %rd7;         // W row base
    shl.b32 %r11, %r5, 2;             // lane * 4 bytes = lane * 8 weights
    cvt.u64.u32 %rd9, %r11;
    add.u64 %rd8, %rd8, %rd9;         // W ptr for lane at group 0
    shl.b32 %r12, %r5, 3;             // lane * 8 activation bytes
    cvt.u64.u32 %rd10, %r12;
    add.u64 %rd11, %rd4, %rd10;       // XQ ptr for lane at group 0

    mul.lo.u32 %r13, %r7, %r8;        // row * G
    mul.wide.u32 %rd12, %r13, 2;
    add.u64 %rd13, %rd2, %rd12;       // S row ptr
    add.u64 %rd14, %rd3, %rd12;       // O row ptr
    mov.u64 %rd16, %rd5;              // XS ptr (shared by all rows)

    mov.f32 %f2, 0f00000000;          // fp32 accumulator (lane 0)
    mov.u32 %r14, 0;                  // group index
LOOP:
    setp.ge.u32 %p2, %r14, %r8;
    @%p2 bra WARPDONE;

    ld.global.u32 %r15, [%rd8];       // 8 nibbles (weights of this lane)
    ld.global.u32 %r16, [%rd11];      // x0..x3
    ld.global.u32 %r17, [%rd11+4];    // x4..x7
    and.b32 %r18, %r15, 0x0F0F0F0F;   // even columns: q0,q2,q4,q6
    shr.u32 %r19, %r15, 4;
    and.b32 %r19, %r19, 0x0F0F0F0F;   // odd columns:  q1,q3,q5,q7
    prmt.b32 %r20, %r16, %r17, 0x6420; // x0,x2,x4,x6
    prmt.b32 %r21, %r16, %r17, 0x7531; // x1,x3,x5,x7
    mov.u32 %r22, 0;
    dp4a.s32.s32 %r23, %r18, %r20, %r22;
    dp4a.s32.s32 %r22, %r19, %r21, %r23;

    shfl.sync.down.b32 %r24, %r22, 16, 0x1f, 0xffffffff;
    add.s32 %r22, %r22, %r24;
    shfl.sync.down.b32 %r24, %r22, 8, 0x1f, 0xffffffff;
    add.s32 %r22, %r22, %r24;
    shfl.sync.down.b32 %r24, %r22, 4, 0x1f, 0xffffffff;
    add.s32 %r22, %r22, %r24;
    shfl.sync.down.b32 %r24, %r22, 2, 0x1f, 0xffffffff;
    add.s32 %r22, %r22, %r24;
    shfl.sync.down.b32 %r24, %r22, 1, 0x1f, 0xffffffff;
    add.s32 %r22, %r22, %r24;

    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra SKIP;
    ld.global.u16 %h0, [%rd13];
    ld.global.u16 %h1, [%rd14];
    ld.global.s32 %r25, [%rd16];
    cvt.f32.f16 %f3, %h0;
    cvt.f32.f16 %f4, %h1;
    cvt.rn.f32.s32 %f5, %r22;
    cvt.rn.f32.s32 %f6, %r25;
    fma.rn.f32 %f5, %f4, %f6, %f5;    // dot + offset * xsum
    fma.rn.f32 %f2, %f3, %f5, %f2;    // acc += scale * (...)
SKIP:
    add.u64 %rd8, %rd8, 128;          // next group: 128 packed bytes / lane set
    add.u64 %rd11, %rd11, 256;        // next group: 256 activation bytes
    add.u64 %rd13, %rd13, 2;
    add.u64 %rd14, %rd14, 2;
    add.u64 %rd16, %rd16, 4;
    add.u32 %r14, %r14, 1;
    bra LOOP;

WARPDONE:
    setp.ne.u32 %p3, %r5, 0;
    @%p3 bra DONE;
    mul.f32 %f2, %f2, %f1;            // apply per-token activation scale
    mul.wide.u32 %rd17, %r7, 4;
    add.u64 %rd18, %rd6, %rd17;
    st.global.f32 [%rd18], %f2;
DONE:
    ret;
}
"""


# ---------------------------------------------------------------------------
# ctypes CUDA driver wrapper (libcuda only, same idea as T4 variants)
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
        ("cuModuleLoadData", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p], ctypes.c_int),
        ("cuModuleGetFunction", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p], ctypes.c_int),
        ("cuCtxSynchronize", [], ctypes.c_int),
        ("cuDeviceGetName", [ctypes.c_char_p, ctypes.c_int, ctypes.c_int], ctypes.c_int),
        ("cuMemGetInfo_v2", [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)], ctypes.c_int),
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
        cubin = os.environ.get("MUSE_INT4_CUBIN")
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

    def sync(self):
        _check(_libcu.cuCtxSynchronize())

    def mem_info(self):
        free = ctypes.c_size_t()
        total = ctypes.c_size_t()
        _check(_libcu.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total)))
        return free.value, total.value

    def launch(self, name, args, grid, block):
        fn = self.func(name)
        holders = []
        ptrs = (ctypes.c_void_p * len(args))()
        for i, a in enumerate(args):
            holders.append(a)
            ptrs[i] = ctypes.cast(ctypes.byref(a), ctypes.c_void_p)
        _check(_libcu.cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, None, ptrs, None))
        # holders only need to stay alive until cuLaunchKernel returns

    # ---- Muse Glimmer fractional_q4 GEMV ---------------------------------
    def q4gemv(self, W, S, O, XQ, XS, Y, M, K, x_scale):
        self.launch(
            "q4gemv_gs256",
            [W, S, O, XQ, XS, Y,
             ctypes.c_uint32(M), ctypes.c_uint32(K), ctypes.c_float(float(x_scale))],
            (M + 7) // 8, 256,
        )


# ---------------------------------------------------------------------------
# Quantization helpers (numpy reference implementations of the spec)
# ---------------------------------------------------------------------------

def pack_int4(q):
    """q: uint8/ints [M, K] in 0..15 -> uint8 [M, K/2] (low nibble = even col)."""
    q = np.asarray(q, dtype=np.uint8)
    assert q.ndim == 2 and q.shape[1] % 2 == 0
    return (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)


def unpack_int4(packed):
    """uint8 [M, K/2] -> uint8 [M, K] in 0..15."""
    packed = np.asarray(packed, dtype=np.uint8)
    out = np.empty((packed.shape[0], packed.shape[1] * 2), dtype=np.uint8)
    out[:, 0::2] = packed & 0x0F
    out[:, 1::2] = packed >> 4
    return out


def quantize_act_int8(x, eps_min=2.0 ** -24):
    """Dynamic per-token symmetric INT8 activation quantization.

    Returns (xq int8 [K], xsum int32 [K/256], x_scale float32).
    """
    x = np.asarray(x, dtype=np.float32)
    assert x.ndim == 1 and x.size % 256 == 0
    amax = float(np.max(np.abs(x))) if x.size else 0.0
    # spec uses fp16 scale: scale = fp16(max(amax/127, 2^-24))
    scale = np.float16(max(amax / 127.0, eps_min))
    s = float(scale)
    xq = np.clip(np.rint(x / s), -127, 127).astype(np.int8)
    xsum = xq.reshape(-1, 256).sum(axis=1, dtype=np.int64).astype(np.int32)
    return xq, xsum, np.float32(s)


def dequant_reference(q, scale, offset):
    """Reference dequantization: w = (q + offset) * scale (float32)."""
    q = np.asarray(q, dtype=np.float32)
    M, K = q.shape
    G = K // 256
    qg = q.reshape(M, G, 256)
    s = np.asarray(scale, dtype=np.float16).astype(np.float32)[..., None]
    o = np.asarray(offset, dtype=np.float16).astype(np.float32)[..., None]
    return ((qg + o) * s).reshape(M, K)
