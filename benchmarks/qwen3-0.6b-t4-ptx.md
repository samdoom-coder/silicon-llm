# Qwen3-0.6B T4 PTX — benchmarks

Variant: [`variants/qwen3-0.6b-t4-ptx`](../variants/qwen3-0.6b-t4-ptx/README.md).

## Hardware

- 2 x Tesla T4 (SM75, 15 GB each), benchmarks on GPU 0
- Driver 580.178.04, CUDA 12.8 toolkit for `ptxas`
- Intel Xeon host, used only for tokenization and the Python driver

## Commands

```sh
cd variants/qwen3-0.6b-t4-ptx
python3 test_t4ptx.py
python3 t4_qwen06.py --prompt "The history of the computer is a story of" --max-new 128
python3 bench_prefill.py
python3 t4_qwen06.py --prompt "The capital of France is" --max-new 1 --validate
```

## Decode

128 generated tokens, prompt `"The history of the computer is a story of"`:

```
prefill 9 tok in 0.029s (308.0 tok/s)
generated 128 tok, 127 decode steps in 0.826s (153.8 tok/s)
```

The T4 clock varies; repeated runs landed 146–165 tok/s. The theoretical
weight-read floor is ~4.0 ms/token for ~600 MB of Q8 weights at ~148 GB/s;
measured decode is ~6.5 ms/token including launch and attention overhead.

## Prefill

`bench_prefill.py` uses a 161-token prompt and compares the batched path
against the token-by-token path:

| Run | Batched | Token loop | Speedup |
|---|---:|---:|---:|
| batch 16, stable | 573.7 tok/s | 177.3 tok/s | 3.27x |
| batch 16, best observed | 623.9 tok/s | 179.5 tok/s | 3.48x |
| batch 8, earlier | 530.6 tok/s | 173.6 tok/s | 3.06x |

Batched prefill vs token loop logits: cosine `0.99999988`, identical argmax.

## Accuracy vs Hugging Face

| Check | Result |
|---|---|
| 5-token prompt, last logits | cosine `0.999877`, top-5 identical |
| 44-token prompt, last logits | cosine `0.999767`, top-1 match |
| Greedy 32 tokens, story prompt | 29/32 token match |
| Greedy 64 tokens, looping prompt | 64/64 token match |

The mismatch is Q8_0 quantization, not a kernel bug: the batched prefill path
matches the token loop at `0.99999988`, and the kernels match NumPy at
~1e-7.

## Kernel unit tests

`test_t4ptx.py` checks every kernel against NumPy: GEMV, 8/16-token GEMM,
RMSNorm, per-head RMSNorm, embedding, residual add, SwiGLU, KV append, RoPE,
single/batched attention, and argmax. All pass with max relative errors in the
1e-7 range.

## Variance

The T4 is shared and its clocks move. Treat single-run numbers as approximate;
the `bench_prefill.py` comparison runs both paths in the same process to make
the speedup number more meaningful.
