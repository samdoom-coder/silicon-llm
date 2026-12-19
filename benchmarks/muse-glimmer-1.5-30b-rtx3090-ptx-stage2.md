# Muse Glimmer 1.5 30B INT4 RTX 3090 PTX — Stage 2 benchmark notes

Variant: [`variants/muse-glimmer-1.5-30b-rtx3090-ptx`](../variants/muse-glimmer-1.5-30b-rtx3090-ptx/README.md)
(stage 2: batched dp4a prefill GEMM, warp attention, linear KV caches).

## Hardware / environment

- RTX 3090 (SM86), 24 GB, driver 535.309.01, CUDA 12.2, 220 W cap
- Weights in `/root/muse-int4` (14.36 GB canonical fractional_q4)
- New kernels: `prefill_kernels.py`; engine `Engine.prefill(chunk=128, tb=8)`

## Kernel unit tests (`python3 test_prefill_kernels.py`)

```
quant8_rows_perm       scale exact, xq mismatches 0, xsum exact
rmsnorm_w_quant_rows   tmp rel_err 9.0e-08, quant exact
embed_norm_rows        rel_err < 1e-5 (4 tokens)
qknorm_rows            rel_err q 1.05e-07, k 7.8e-08
rope_rows              rel_err q 7.6e-08, k 6.5e-08
attn_prefill           rel_err 2.5e-07 .. 3.8e-07 (global/local/win=8)
attn_warp_prefill      vs reference 4.0e-07 (separate check; matches block kernel ~1e-7)
sigmoid_mul_strided    1.6e-07 ; silu_mul_split 9.8e-08
post_add_pre_rows      x 7.2e-08, h 9.4e-08 ; post_norm_add_rows 7.2e-08
q4gemm_gs256_t8        M=64/257/19968: rel_err 7.9e-08 / 1.0e-07 / 1.3e-07
q4gemm_gs256_t16       rel_err 7.5e-08 / 1.1e-07 / 1.5e-07
ALL STAGE 2 PREFILL KERNEL TESTS OK
```

## Prefill throughput (`validate_stage2.py`)

| Prompt | tb=8 | tb=16 |
|---|---:|---:|
| 1024 tokens | **110.2 tok/s** (9.29 s) | 77.5 tok/s (13.2 s) |
| 601 tokens (`max_seq=32768` run) | 110.3 tok/s (5.45 s) | — |
| 13–16 tokens (short prompt, 1 chunk) | 82–101 tok/s (158–160 ms) | — |
| Stage 1 batch-1 token loop | 33–36 tok/s | — |
| llama.cpp GGUF Q4_K reference (/completion log) | 900 tok/s (3843-token prompt) | — |

Greedy decode unchanged: **32.7–34 tok/s** (short context). VRAM with linear
KV caches at `max_seq=32768`: **17,493 MiB used / 6,767 MiB free**.

## Prefill vs batch-1 consistency

`validate_stage2.py` compares the last-prompt-token logits from
`Engine.prefill()` against stepping every token through `Engine.step()`:

```
p1 tokens=6:   batch1-vs-prefill logits max rel diff 0.00e+00, top1 same=True
p2 tokens=16:  max rel diff 0.00e+00, top1 same=True
p3 tokens=13:  max rel diff 0.00e+00, top1 same=True
p4 tokens=14:  max rel diff 0.00e+00, top1 same=True
```

(Identical because both paths use the same per-element accumulation orders:
`q4gemv_v2` / `q4gemm` per-lane group accumulate + warp reduce, and the same
`attn_warp_prefill` kernel for decode through `attn_warp_decode`.)

## Greedy 48-token comparison vs llama.cpp references

| Prompt | Greedy match | Top-5 overlap | mean abs dlogprob |
|---|---:|---:|---:|
| p1 "The capital of France is" | **48/48** | 212/240 | 0.0086 |
| p4 "Q: What is 17 * 23?\nA: " | **48/48** | 223/240 | 0.0114 |
| p2 "def fibonacci(n): ..." | 2/48 | 19/240 | 0.0002 |
| p3 "...old lighthouse keeper" | 8/48 | 36/240 | 0.0954 |

p2/p3 diverge on near-ties (same behaviour as Stage 1; p3 takes a different
near-tie branch after the warp-attention reduction order change). Residual
deltas vs llama.cpp come from GGUF Q4_K scale approximation + block-wise Q8
activations vs the canonical per-token INT8 spec.

## Per-layer timings (short-context chunk T=128)

GEMMs (tb=8): qkvg 2.40 ms, o 1.04 ms, gate/up 9.26 ms, down 8.91 ms →
~21.6 ms/layer → 1.12 s per 128-token chunk across 52 layers (the prefill
bottleneck, corresponds to ~6.4 TFLOP/s effective under the 220 W cap).

Attention rewrite (`attn_prefill` → `attn_warp_prefill`, T=128):

| position | old block kernel | new warp kernel |
|---|---:|---:|
| pos0=0 | 2.4 ms/layer | 0.09 ms/layer |
| pos0=512 local/global | 36.2 / 36.3 ms | 0.65 ms |
| pos0=900 local | 60.6 ms | 1.08 ms |

Decode attention (`attn_warp_decode`, T=1): n=61 0.038 ms, n=513 0.258 ms,
n=2048 1.00 ms per layer (old block kernel at n=2048: 1.27 ms).

## Notes / caveats

- T is padded to a multiple of `tb` with token 0; padded rows never affect
  real-token outputs (attention processes only real T tokens).
- Weight traffic per 128-token chunk: 16 token-tiles × 13.67 GB = 219 GB;
  compute-bound at ~21.6 ms/layer.
- `tb=8` chosen over `tb=16` (occupancy).
- GPU power cap state (220 W) lowers SM clocks; absolute numbers will differ
  on an uncapped 3090 / other driver.
