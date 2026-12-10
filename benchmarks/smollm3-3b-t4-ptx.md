# SmolLM3-3B T4 PTX — benchmarks

Variant: [`variants/smollm3-3b-t4-ptx`](../variants/smollm3-3b-t4-ptx/README.md).

## Hardware

- Tesla T4 (SM75, 15 GB), driver 580.82.07
- Q8_0 weights
- Host: Python driver; all GPU compute is hand-written PTX

## Commands

```sh
cd variants/smollm3-3b-t4-ptx
python3 run_smollm3.py \
  --prompt "Write a short paragraph about the history of computing." \
  --max-new 64
```

Measured through `run_smollm3.py` (batched prefill; first-use clocks/JIT
make these lower than the warm A/B numbers in the next section):

```
prefill 22 tok in 0.241s (91.3 tok/s)
generated 64 tok, 63 decode steps in 1.204s (52.3 tok/s)
```

Short-answer chat prompt (`--max-new 32`): prefill 19 tok at 81.5 tok/s,
decode 57.0 tok/s. (Pre-batching token-loop runs measured 59–64 tok/s
prefill and 54–57 tok/s decode on short prompts; see the A/B table.)

A sustained 249-step decode run measured 47.1 tok/s — T4 clocks/power state
move under sustained load, so treat ~47–57 tok/s as the decode range
depending on run length and thermals.

`nvidia-smi` peak during generation: **3823 MiB** on GPU 0.

## Batched prefill

`Engine.prefill()` processes the prompt in 16-token chunks with `q8gemm16`
(weights read once per chunk, not once per token), per-token causal
attention (`attn_gqab`), and a padded final chunk. Same-process A/B
against the token-by-token `step()` loop (identical last-token logits,
cosine 1.000000, same argmax in all three cases; HF cosine also unchanged
at 0.999819 in batched mode):

| Prompt | Step loop | Batched 16 | Speedup |
|---|---:|---:|---:|
| Capital chat, 19 tok | 58.2 tok/s | 111.3 tok/s | 1.91× |
| Paragraph chat, 22 tok | 63.9 tok/s | 135.4 tok/s | 2.12× |
| Long raw prompt, 1201 tok | 29.1 tok/s | 154.8 tok/s | 5.32× |

First-use timings through `run_smollm3.py` (cold clocks/JIT) measured
81–91 tok/s on the short prompts. Note the step loop degrades at long
context (attention is rescanned from scratch per token), while batched
prefill at 1201 tokens is itself attention-bound: per-token attention
still loops serially over cached positions. HF's parallel prefill will
pull ahead of this at long context; at short-prompt lengths the two are
now comparable (see below).

## Traditional baseline (Hugging Face, BF16)

Same T4, same prompts, stock `transformers` 5.24.1 eager inference,
BF16 weights, greedy, KV cache on, batch 1 (warmup run discarded,
CUDA-synchronized timing):

| Path | Prefill | Decode |
|---|---:|---:|
| HF `generate()` (capital prompt) | — | 16.6 tok/s overall (51 tok, EOS stop, 3.070 s) |
| HF manual KV-cache loop (capital) | 123.8 tok/s (19 tok) | **17.1 tok/s** (63 steps) |
| HF `generate()` (paragraph) | — | 13.0 tok/s overall (64 tok, 4.940 s) |
| HF manual KV-cache loop (paragraph) | 137.2 tok/s (22 tok) | **14.0 tok/s** (63 steps) |

So decode is ~3–4× faster in the PTX engine (54–57 vs 14–17 tok/s). HF
prefill (124–137 tok/s on these short prompts) is roughly matched by the
engine's batched prefill (111–135 tok/s); the token-by-token prefill
(~60 tok/s) it replaced was ~2× slower.

Caveats: the comparison is not precision-only — BF16 reads ~6.2 GB of
weights per decoded token vs ~3.5 GB for Q8_0, and decode is
bandwidth-bound. A traditional *quantized* runtime (e.g. llama.cpp Q8)
was not measured here.

## Accuracy

- 19-token chat prompt, last logits vs HF (BF16, same token ids):
  cosine **0.999819**.
- HF top-5 identical (`The`, `Paris`, `France`, `Par`, `I`).
- Kernel unit tests (`test_smollm3_ptx.py`):
  - `attn_gqa` 16Q/4KV max rel. error ~1.8e-7 (16Q/8KV: ~2.2e-7)
  - `copy2g` exact at strides 512 and 1024
  - `add_rmsnorm` ~1.7e-7; Q8 GEMV at K=11008 ~2.9e-7

## Ceiling

Q8 weights (int8 + per-32 FP32 scales) are ~3.5 GB read per generated token.
At the ~190–200 GB/s effective bandwidth of the warp-per-row GEMV that is
~17–18 ms/token; measured short-run steps are ~17.5 ms (57 tok/s), i.e. the
engine is close to its Q8 bandwidth ceiling. Remaining headroom is in the
non-GEMV kernels (single-block `silu_mul` over 11008 elements, 36 layers of
small launches per token).

First run (cold Q8 cache build): weights ready in ~84 s, cache on disk
~5.2 GB under `models/smollm3-3b-q8-t4/`. Warm-cache loads: ~10–15 s.
