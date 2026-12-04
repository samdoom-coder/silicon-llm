#!/usr/bin/env python3
"""Minimal GGUF reader + Q8_0 repacker for the Qwen3-8B T4 engine."""
import struct
import numpy as np


class GGUF:
    def __init__(self, path):
        self.path = path
        self._f = open(path, "rb")
        magic = self._read(4)
        if magic != b"GGUF":
            raise ValueError("not a GGUF file")
        self.version = self._u32()
        self.n_tensors = self._u64()
        self.n_kv = self._u64()
        self.meta = {}
        for _ in range(self.n_kv):
            key = self._str()
            typ = self._u32()
            self.meta[key] = self._value(typ)
        self.tensors = {}
        for _ in range(self.n_tensors):
            name = self._str()
            nd = self._u32()
            dims = [self._u64() for _ in range(nd)]
            typ = self._u32()
            off = self._u64()
            self.tensors[name] = (dims, typ, off)
        align = int(self.meta.get("general.alignment", 32))
        pos = self._f.tell()
        self.data_offset = (pos + align - 1) // align * align

    def _read(self, n):
        b = self._f.read(n)
        if len(b) != n:
            raise EOFError
        return b

    def _u32(self):
        return struct.unpack("<I", self._read(4))[0]

    def _u64(self):
        return struct.unpack("<Q", self._read(8))[0]

    def _str(self):
        n = self._u64()
        return self._read(n).decode("utf-8", errors="replace")

    def _value(self, typ):
        if typ == 8:
            return self._str()
        if typ == 9:
            sub = self._u32()
            n = self._u64()
            return [self._value(sub) for _ in range(n)]
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if typ not in sizes:
            raise ValueError(f"unknown GGUF type {typ}")
        b = self._read(sizes[typ])
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
               6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[typ]
        return struct.unpack(fmt, b)[0]

    def tensor(self, name):
        return self.tensors[name]

    def _mem(self, name, dtype, shape=None):
        dims, typ, off = self.tensors[name]
        if shape is None:
            shape = tuple(reversed(dims)) if len(dims) > 1 else tuple(dims)
        return np.memmap(self.path, dtype=dtype, mode="r",
                         offset=self.data_offset + off, shape=shape)

    def q8(self, name):
        dims, typ, off = self.tensors[name]
        if typ != 8:
            raise ValueError(f"{name}: expected Q8_0, got {typ}")
        K = dims[0]
        M = dims[1] if len(dims) > 1 else 1
        nb = K // 32
        raw = np.memmap(self.path, dtype=np.uint8, mode="r",
                        offset=self.data_offset + off, shape=(M, nb, 34))
        raw = np.asarray(raw)
        d = raw[:, :, :2].copy().view("<f2").astype(np.float32).reshape(M, nb)
        q = raw[:, :, 2:].copy().view(np.int8).reshape(M, K)
        return q, d

    def f32(self, name):
        dims, typ, off = self.tensors[name]
        n = int(np.prod(dims))
        if typ == 0:
            a = self._mem(name, "<f4", (n,))[:].astype(np.float32)
        elif typ == 1:
            a = self._mem(name, "<f2", (n,))[:].astype(np.float32)
        elif typ == 30:
            u = self._mem(name, "<u2", (n,))[:].astype(np.uint32)
            a = (u << 16).view(np.float32)
        else:
            raise ValueError(f"{name}: unsupported norm type {typ}")
        return a.reshape(tuple(reversed(dims)) if len(dims) > 1 else tuple(dims))
