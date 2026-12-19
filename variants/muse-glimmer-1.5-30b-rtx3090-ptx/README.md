# Muse Glimmer 1.5 30B INT4 on RTX 3090 (SM86), hand-written PTX — Stage 0

Part of [**silicon-llm**](../../README.md) — hand-written kernels for LLM
inference across GPUs and CPUs.

![GPU](https://img.shields.io/badge/GPU-RTX%203090%20(SM86)-76b900)
![ISA](https://img.shields.io/badge/ISA-PTX%208.0%20%E2%86%92%20SM86%20SASS-blue)
![runtime](https://img.shields.io/badge/runtime-libcuda%20only-lightgrey)
![status](https://img.shields.io/badge/status-stage%200%20(GEMV%20kernel)-yellow)
![license](https://img.shields.io/badge/license-MIT-green)

**Stage 0 prototype.** A hand-written PTX GEMV kernel for the canonical
**fractional_q4 / INT8 activation** weight layout of
[`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4),
with a NumPy reference test harness and a bandwidth benchmark over the real
linear-module shapes of the 30B model.

This is the first step toward a full `muse-glimmer-1.5-30b-rtx3090-ptx`
inference variant (see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the
roadmap). It does **not** run the full model yet — it proves the core kernel
on a 3090 and quantifies the achievable decode rate.

## Results (single RTX 3090, driver 535.309.01, CUDA 12.2, 220 W cap)

Per-token GEMV workload = every linear module of the 52-layer model once
(`qkv+attn_gate`, `o_proj`, `gate_up`, `down` × 52, plus `lm_head`):
**13.67 GB** of packed weights read per token.

| Module (per pass) | M | K | MB | ms | GB/s |
|---|---:|---:|---:|---:|---:|
| layer.qkv_gate (×52) | 8704 | 6656 | 29.9 | 0.053 | 550–567 |
| layer.o_proj (×52) | 6656 | 4096 | 14.1 | 0.026 | 539–543 |
| layer.mlp_gate_up (×52) | 39936 | 6656 | 137.1 | 0.200 | 686 |
| layer.mlp_down (×52) | 6656 | 19968 | 68.5 | 0.111 | 619 |
| lm_head (×1) | 202048 | 6656 | 693.4 | 0.973 | 712 |

- **Projected GEMV time/token:** 21.2 ms
- **Projected no-draft decode:** **47.1 tok/s** at **644 GB/s** effective
  bandwidth (2-run spread: 47.0–47.1 tok/s, 642–644 GB/s)
- **Same-card references:** measured hardware fp16 GEMV ~735 GB/s, copy
  ~773 GB/s; llama.cpp `Q4_K` GGUF no-draft decode measured **25 tok/s**
  (~390 GB/s effective) on this instance.

The kernel moves ~88% of the bytes/ms that a plain fp16 GEMV does on the same
card, and the canonical 4.125-bit layout is ~13% smaller than GGUF `Q4_K`
(13.67 GB vs 15.69 GB per token for the GEMV modules). The 47 tok/s figure is
GEMV-only; attention/norm/sampling overhead (~2–3 ms/token) will bring a real
decode loop to roughly 42–44 tok/s before any speculative decoding.

## Correctness

`python3 test_int4_gemv.py` compares `q4gemv_gs256` against a float64 NumPy
dequant+matvec reference for shapes from `(8, 256)` to `(128, 19968)` with
random 4-bit codes, fp16 scales, fp16 fractional zero-points (offsets) and
dynamic per-token symmetric INT8 activations:

```
q4gemv M=     8 K=   256  max_abs_err=3.031e-07 rel=3.270e-08 cosine=1.000000000
q4gemv M=    16 K=   512  max_abs_err=5.769e-07 rel=6.135e-08 cosine=1.000000000
q4gemv M=    37 K=  1024  max_abs_err=1.597e-06 rel=1.256e-07 cosine=1.000000000
q4gemv M=    64 K=  6656  max_abs_err=5.802e-06 rel=1.249e-07 cosine=1.000000000
q4gemv M=   256 K=  6656  max_abs_err=8.390e-06 rel=1.876e-07 cosine=1.000000000
q4gemv M=   128 K= 19968  max_abs_err=1.720e-05 rel=1.495e-07 cosine=1.000000000
ALL INT4 GEMV TESTS OK
```

## The quantized format (from the checkpoint's own spec)

Source: `packed_quant_config.json` and `qat_quantization_spec.json` in
`meta-models/Muse-Glimmer-1.5-30B-INT4`.

```
<name>.weight_packed  uint8 [N, K/2]      low nibble = even column, high = odd
<name>.weight_scale   fp16  [N, K/256]    scale per 256-weight group
<name>.weight_offset  fp16  [N, K/256]    fractional zero point (offset)

dequant:  w = (q + offset) * scale,   q in [0, 15]

activation: dynamic per-token symmetric int8 [-127, 127]
            x_scale = fp16(max(amax / 127, 2^-24))
            xq = round(x / x_scale) clamped

y[row] = x_scale * sum_g scale[row,g] *
             ( sum_{i in g} q[row,i]*xq[i] + offset[row,g] * sum_{i in g} xq[i] )
```

The grouped `xsum_g = sum_{i in g} xq[i]` is precomputed once per token; the
kernel needs only integer dot products per group plus one fp32 FMA chain for
scale/offset.

## Quick start

Requirements: Linux, NVIDIA GPU with SM86 (or edit `.target` for another SM80+
Ampere), a driver with `libcuda`.

```bash
cd silicon-llm
pip install -r variants/muse-glimmer-1.5-30b-rtx3090-ptx/requirements.txt

cd variants/muse-glimmer-1.5-30b-rtx3090-ptx
python3 test_int4_gemv.py      # correctness vs NumPy reference
python3 bench_int4_gemv.py     # bandwidth + projected decode tok/s

# optional: precompiled SASS (needs ptxas)
./build_cubin.sh
MUSE_INT4_CUBIN=$PWD/muse_int4_sm86.cubin python3 test_int4_gemv.py
```

## Files

| File | Purpose |
|---|---|
| `int4_ptx.py` | PTX kernel `q4gemv_gs256`, libcuda ctypes host, quantization helpers |
| `test_int4_gemv.py` | Kernel correctness tests vs dequantized fp32 reference |
| `bench_int4_gemv.py` | Real-shape bandwidth benchmark and decode projection |
| `build_cubin.sh` | `ptxas -arch=sm_86` build of `muse_int4_sm86.cubin` |
| `requirements.txt` | Runtime dependency (numpy) |
| `docs/ARCHITECTURE.md` | Layout math, kernel mapping, measured roofline, roadmap |

## Limitations (Stage 0)

- Only the GEMV kernel for the INT4 linear layers is implemented. Norms,
  attention, RoPE, SwiGLU, sampling, tokenizer/chat template and the full
  52-layer loop are Stage 1+ (see roadmap).
- Sequential batch-1 decode kernel only; no batched INT8 MMA prefill yet.
- The 47 tok/s projection excludes non-GEMV per-token work (attention over
  global layers, RMSNorm, activation quantization, sampling).
- Benchmark numbers were measured on a **power-capped (220 W)** cloud RTX 3090
  while an IDLE llama.cpp server held ~21 GiB of VRAM; kernel allocations
  stayed under 1 GiB. On an uncapped card the kernel should move closer to
  its ~735–773 GB/s ceiling.
