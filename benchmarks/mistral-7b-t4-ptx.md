# Mistral-7B T4 PTX — benchmarks

Variant: [`variants/mistral-7b-t4-ptx`](../variants/mistral-7b-t4-ptx/README.md).

## Hardware

- Tesla T4 (SM75, 15 GB), driver 580.82.07
- Q8_0 weights
- Host: Python driver; all GPU compute is hand-written PTX

## Commands

```sh
cd variants/mistral-7b-t4-ptx
python3 run_mistral.py \
  --prompt "Write a short paragraph about the history of computing." \
  --max-new 64
```

Measured through `run_mistral.py` (batched prefill; first-use clocks/JIT
make prefill lower than the warm A/B numbers below):

```
prefill 14 tok in 0.281s (49.8 tok/s)
generated 64 tok, 63 decode steps in 2.336s (27.0 tok/s)
```

Short-answer chat prompt (`--max-new 32`): prefill 11 tok at 42.2 tok/s,
decode 27.9 tok/s. Cubin (precompiled SASS) path: decode 28.0 tok/s,
identical output.

`nvidia-smi` peak during the A/B run below: **8593 MiB** on GPU 0.

## Batched prefill (A/B vs step loop)

`Engine.prefill()` processes 16-token chunks with `q8gemm16`. Same-process
A/B against the token-by-token `step()` loop (identical last-token
logits, cosine 1.000000, same argmax in all three cases):

| Prompt | Step loop | Batched 16 | Speedup |
|---|---:|---:|---:|
| Capital chat, 11 tok | 28.4 tok/s | 52.9 tok/s | 1.87× |
| Paragraph chat, 14 tok | 29.1 tok/s | 67.0 tok/s | 2.30× |
| Long raw prompt, 806 tok | 20.6 tok/s | 67.3 tok/s | 3.26× |

At this model size batched prefill is GEMM-throughput-bound (~67 tok/s
regardless of prompt length) rather than attention-bound as at SmolLM3
scale.

## Traditional baseline (Hugging Face, BF16)

Same T4, stock `transformers` eager inference, BF16, greedy, KV cache
on, batch 1: `generate()` on the capital prompt produced 32 tokens in
2.329 s (**13.7 tok/s overall**, prefill included). The PTX engine's
decode-only rate is 27–28 tok/s. Caveat: BF16 reads ~14.5 GB/token vs
~8.1 GB for Q8_0, and decode is bandwidth-bound.

## Accuracy

- 11-token chat prompt, last logits vs HF (BF16, identical token ids,
  two-phase validation — see the variant README): cosine **0.999951**,
  max |Δ| 0.151.
- HF top-5 identical.
- Batched-prefill logits are identical to the step loop (cosine 1.000000
  in the A/B above), so the same HF cosine applies in batched mode.
- Kernel unit tests (`test_mistral_ptx.py`):
  - `attn_gqa` 32Q/8KV max rel. error ~3.6e-7 (16Q/4KV: ~2.2e-7)
  - `attn_gqab` 32Q/8KV ~3.1e-7
  - `copy2g`/`copy2gb` exact
  - `add_rmsnorm` at N=4096 ~1.3e-7; Q8 GEMV at K=14336 ~6.6e-7

## Ceiling

Q8 weights are ~8.1 GB read per generated token (7.25B values as int8 +
FP32 scales). At 27–28 tok/s that is ~220–228 GB/s effective GEMV
bandwidth — the engine is close to its Q8 bandwidth ceiling. The next
tier would be Q4 (roughly half the bytes/token), with an accuracy
tradeoff.

Cold cache build: weights ready in ~217 s; the on-disk Q8 cache
(per-tensor files plus concatenated QKV/gate_up copies) is ~13 GB under
`models/mistral-7b-q8-t4/`. Warm-cache loads: ~33 s.
