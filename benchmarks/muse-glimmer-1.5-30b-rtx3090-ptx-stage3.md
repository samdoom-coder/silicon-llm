# Muse Glimmer 1.5 30B INT4 RTX 3090 PTX — Stage 3 benchmark notes

Variant: [`variants/muse-glimmer-1.5-30b-rtx3090-ptx`](../variants/muse-glimmer-1.5-30b-rtx3090-ptx/README.md)
(stage 3: INT8 tensor-core prefill GEMM + speculative verify + suffix drafter).

## Environment

RTX 3090 (SM86), 24 GB, driver 535.309.01, CUDA 12.2, 220 W container cap.
Raw mma.m16n8k32 peak measured on this card: **122.5 TMAC/s (245 TOPS int8)**.
cuBLAS reference for 128x6656x39936: bf16 1.17 ms (58 TFLOPS), int8 0.72 ms
(94 TOPS).

## Tensor-core GEMM (M=39936, K=6656, T=128)

| Kernel | ms | rel err vs float64 |
|---|---:|---:|
| `q4gemm_gs256_t8` (dp4a, Stage 2) | 9.47 | 1e-7 |
| `q4gemm_mma` (direct loads, 16-tok tile) | 5.11 | 2.5e-7 |
| **`q4gemm_mma32`** (shared staging, 32×32 block tile) | **1.16** | 2.5e-7 |

`q4gemm_mma32` Tpad=32 (verify-sized) for the same module: 0.304 ms.

## Prefill (`validate_stage3.py` on this instance)

```
prefill 1024 mma=True: 1.817s = 563.5 tok/s
prefill 1024 mma=False: 9.294s = 110.2 tok/s
prefill  13 tok mma: 40.6 ms (320.2 tok/s)
prefill  32 tok mma: 54.3 ms (589.8 tok/s)
prefill  64 tok mma: 99.7 ms (641.8 tok/s)
prefill 128 tok mma: 205.5 ms (622.9 tok/s)
```

Stage 3 benchmark environment had the GPU idle when measured. Note: MMA prefill
logits differ from the batch-1 `q4gemv_v2` path at the usual fp32
reassociation scale (top-1 same; greedy near-ties can flip; rel diff ~0.1 on
max-logit scale across 202k vocab, same as earlier path changes). Suffix spec
verify and its fallback path both validated for token identity on loops/prose.

## Speculative decode with suffix/n-gram drafter (`greedy_spec`, draft_k=8)

| Prompt (96/64 tok greedy) | baseline (mma prefill + batch-1) | suffix spec | speedup | identical tokens |
|---|---:|---:|---:|---|
| `Q: What is 17 * 23?\nA: ` | 33.9 tok/s | **128.9 tok/s** | 3.80× | yes |
| same (96 tok, verbose) | — | 137–149 tok/s, 14 rounds, 11 draft rounds, 88/88 accepted (acc 1.00) | 4.0–4.4× | — |
| `def fibonacci(n): ...` | 33.4 tok/s | 47.0 tok/s | 1.41× | near-tie diff |
| `The capital of France is` | 33.7 tok/s | 38.8 tok/s | 1.15× | yes |
| `In a quiet village by the sea, ...` | 33.6 tok/s | 32.6 tok/s | 0.97× (fallback) | yes |

Verify round ~40–50 ms at short context for Tpad=32; with ~7–8 accepted tokens
per round this yields the ~130–150 tok/s loop numbers above. General
250–300 tok/s requires the DFlash-2 assistant drafter (Stage 3b; reference
branch gets 250–317 tok/s stock on 1×3090 with DFlash-2 + ~25 ms/round).

## Kernel unit tests (`test_mma_prefill.py`)

```
quant8_rows       T=5/32/7 K=6656/4096/19968: scale/xq/xsum exact
rmsnorm_w_rows    rel_err 1.0e-07
argmax_softcap_rows indices match float64 reference
q4gemm_mma        M=64/257/4096: rel_err 5.9e-08 .. 3.3e-07
q4gemm_mma32      rel_err 2.2e-07 .. 2.5e-07 (odd M, padded Tpad/Treal)
ALL STAGE 3 MMA KERNEL TESTS OK
```

## Files

- `prefill_kernels.py`: `quant8_rows`, `q4gemm_mma`, `q4gemm_mma32`,
  `rmsnorm_w_rows`, `argmax_softcap_rows`
- `kernels.py`: host wrappers
- `muse_model.py`: MMA prefill default, `_forward_batch`, `verify_batch`,
  `greedy_spec`
- `test_mma_prefill.py`, `validate_stage3.py`
