# Muse Glimmer 1.5 30B INT4 RTX 3090 PTX — Stage 0 benchmark notes

Variant: [`variants/muse-glimmer-1.5-30b-rtx3090-ptx`](../variants/muse-glimmer-1.5-30b-rtx3090-ptx/README.md)
(stage 0: `q4gemv_gs256` GEMV kernel only).

## Hardware / environment

- NVIDIA GeForce RTX 3090 (SM86), 24 GB
- Driver 535.309.01, CUDA 12.2, Linux container, **220 W power cap**
  (provider default; `nvidia-smi -pl` denied inside container)
- Under load: SM clock ~660–1125 MHz (max 2130), "SW Power Cap: Active",
  memory clock 9501 MHz (max 9751)
- Kernel loaded via PTX JIT (`libcuda`) and also verified from
  `ptxas -arch=sm_86` cubin
- Benchmarks ran while an idle `llama-server` held ~21 GiB VRAM
  (3.0 GiB free); the benchmark holds < 1 GiB at a time

## Command

```bash
cd variants/muse-glimmer-1.5-30b-rtx3090-ptx
python3 test_int4_gemv.py
python3 bench_int4_gemv.py
```

## Correctness (float64 dequantized reference)

```
q4gemv M=     8 K=   256  max_abs_err=3.031e-07 rel=3.270e-08 cosine=1.000000000
q4gemv M=    16 K=   512  max_abs_err=5.769e-07 rel=6.135e-08 cosine=1.000000000
q4gemv M=    37 K=  1024  max_abs_err=1.597e-06 rel=1.256e-07 cosine=1.000000000
q4gemv M=    64 K=  6656  max_abs_err=5.802e-06 rel=1.249e-07 cosine=1.000000000
q4gemv M=   256 K=  6656  max_abs_err=8.390e-06 rel=1.876e-07 cosine=1.000000000
q4gemv M=   128 K= 19968  max_abs_err=1.720e-05 rel=1.495e-07 cosine=1.000000000
ALL INT4 GEMV TESTS OK
```

## Measured (two consecutive runs)

| Module | M | K | MB/pass | ms/pass | GB/s (run1 / run2) |
|---|---:|---:|---:|---:|---|
| layer.qkv_gate ×52 | 8704 | 6656 | 29.9 | 0.053 | 550.1 / 567.0 |
| layer.o_proj ×52 | 6656 | 4096 | 14.1 | 0.026 | 542.6 / 538.9 |
| layer.mlp_gate_up ×52 | 39936 | 6656 | 137.1 | 0.200 | 686.0 / 686.0 |
| layer.mlp_down ×52 | 6656 | 19968 | 68.5 | 0.111 | 618.9 / 618.7 |
| lm_head ×1 | 202048 | 6656 | 693.4 | 0.973 | 712.4 / 712.6 |

Projected per-token GEMV time: **21.3 / 21.2 ms** → **47.0 / 47.1 tok/s**
(642–644 GB/s effective) for **13.67 GB** of weights read per token.

Projection excludes non-GEMV token work (attention, norms, activation
quantization, sampling, launch overhead); a real no-draft loop should land
around 42–44 tok/s.

## Same-card reference points

| Probe | Result |
|---|---|
| device copy (read+write) | 773 GB/s |
| fp16 GEMV 16384×8192 (`torch.mv`) | 735 GB/s (0.37 ms) |
| pure read/reduce | 518 GB/s |
| llama.cpp Q4_K GGUF full model, no drafter | 25.3 tok/s (~390 GB/s eff.) |
| llama.cpp Q4_K GGUF full model, DFlash-2 drafter, tuned (`n-max 8 p-min 0.3`) | 72 tok/s (low-acceptance long-form) / 88 tok/s (reasoning) |

The llama.cpp no-draft baseline was measured with the GGUF `Q4_K` build
(15.69 GB/token, 4.5 bits/w) on the same power-capped card. The generic
dequant+float-dot path is compute-bound at ~0.7–1.1 GHz core clocks.

## Analysis

- exact group-256 INT4 weights (4.125 bits/w) read **13.67 GB/token** vs
  GGUF `Q4_K` 15.69 GB (-13%)
- kernel achieves 644 GB/s effective = **88%** of the card's measured fp16
  GEMV bandwidth (735 GB/s) and 83% of copy bandwidth (773 GB/s)
- per-module efficiency is lowest on small-M shapes (o_proj/qkv_gate,
  539–567 GB/s) and highest on the large ones (lm_head 712 GB/s), as expected
  from wave quantization and L1 activation re-read overhead
- `lm_head` alone is 693 MB/pass (~5% of per-token bytes); the embedding table
  (gather) is not read in full per token and is excluded

## Limitations / caveats

- synthetic weights (random codes / scales / offsets) — throughput does not
  depend on weight values; correctness was verified against a dequantized
  reference, not yet against checkpoint tensors from the INT4 repo
- single-run timing spread wasn't swept across clock states; results were
  stable across two runs (47.0–47.1 tok/s)
- power cap varies by cloud provider/plan; uncapped 3090 clocks would raise
  both references and this kernel
