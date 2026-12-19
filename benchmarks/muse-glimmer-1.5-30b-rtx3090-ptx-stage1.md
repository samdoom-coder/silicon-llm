# Muse Glimmer 1.5 30B INT4 RTX 3090 PTX — Stage 1 benchmark notes

Variant: [`variants/muse-glimmer-1.5-30b-rtx3090-ptx`](../variants/muse-glimmer-1.5-30b-rtx3090-ptx/README.md)
(stage 1: full text-only decode engine on hand-written PTX kernels).

## Hardware / environment

- NVIDIA GeForce RTX 3090 (SM86), 24 GB; driver 535.309.01, CUDA 12.2
- Linux container, **220 W power cap** (provider default; SM clocks ~0.7–1.1
  GHz under sustained mixed load vs 2130 MHz max; memory clock 9501–9751 MHz)
- Weights: `meta-models/Muse-Glimmer-1.5-30B-INT4` shards 1–3 (14.36 GB
  canonical fractional_q4) in `/root/muse-int4`
- Measure scripts: `run_muse.py`, `test_kernels.py`, `validate_stage1.py`

## Engine timing (`run_muse.py`, greedy)

```
$ python3 run_muse.py --prompt "def fibonacci(n):
    if n <= 1:
        return n
" --max-new 40
prefill 16 tok in 0.49s (32.7 tok/s)
decode 40 tok in 1.18s (33.9 tok/s)
    return fibonacci(n - 1) + fibonacci(n - 2)
...
```

Chat (`--chat`, Muse Glimmer template, `reasoning_effort low`):

```
$ python3 run_muse.py --chat --prompt "What is the capital of France? Answer in one short sentence." --max-new 120 --show-reasoning
[reasoning] What is capital of France? Answer in one short sentence.

We need respond: The capital of France is Paris.

Probably one short sentence.
The capital of France is Paris.
decode ~120 tok in ~3.5s (~34 tok/s)
```

| Run | Prompt tokens | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|
| raw Q&A loop | 14 | 32.7–36.2 | 33.9–34.4 |
| story prompt | 13 | 33.1 | 34.0–34.2 |
| capital prompt | 6 | 33.1 | 33.9–34.0 |
| chat (template) | ~60 | ~30 | 33.6 |

Load time from warm page cache: ~5.7 s (14.36 GB weights; 64 host cores).
VRAM: 14.1 GiB at `max_seq=4096`, **15.2 GiB at `max_seq=32768`**
(24,260 MiB total, 9.1 GiB free).

## Same-card references

| Implementation | tok/s (greedy) | Notes |
|---|---:|---|
| llama.cpp GGUF Q4_K, **no drafter** | 25.3 | measured on this card (Stage 0 notes) |
| **this PTX engine (Stage 1)** | **34.0–34.4** | canonical INT4 / INT8 activation spec |
| llama.cpp Q4_K + DFlash-2 drafter (tuned n-max 8, p-min 0.3) | 55.7–72.4 (long-form) / 88–110 (reasoning) / 153 (tool call) | speculative decoding layer, still to be integrated |

Stage 0 GEMV-only projection was 47.1 tok/s at idle clocks; under sustained
mixed load the 220 W cap lowers SM clocks and the kernel mix reaches 34 tok/s.
`q4gemv_v2` (one warp-reduce per row) improved the 39936×6656 GEMV from 0.399
to 0.222 ms in the throttled state (idle 0.201 → 0.161 ms). The 2-pass GPU
argmax softcap kernel takes 0.020 ms vs 0.315 ms (1-block) and 1.47 ms (host
d2h + NumPy).

## Kernel unit tests

`python3 test_kernels.py` — every kernel vs a float64 NumPy reference:

```
quant8         K=256..19968: scale exact (fp16), max|dq|=0, max|dsum|=0
rmsnorm_w      rel_err 5.9e-08 / 6.0e-08   (eps 1e-5, 1e-8)
post_norm_add  rel_err 5.0e-08 / 5.2e-08
post_add_pre   rel_err_x 8.3e-08, rel_err_h 9.8e-08
qknorm         rel_err q=1.3e-07, k=6.1e-08
rope_hs        rel_err q=7.8e-08, k=4.1e-08
attn           n=1/17/300: rel_err 0 / 2.0e-07 / 6.9e-07
sigmoid_mul    rel_err 7.7e-08 ; silu_mul 6.5e-08
embed_norm     rel_err 6.3e-08
rmsnorm_w_quant / sigmoid_mul_quant8 / silu_mul_quant8: xq_diff=0, scale exact
argmax_softcap / argmax_softcap2: idx matches ~20 float64 reference
q4gemv_v2      M=257 K=6656: rel_err 1.0e-07 (and max rel diff vs v1 2.3e-07)
```

## Validation vs llama.cpp greedy references (48 tokens)

Prompts: `The capital of France is` (p1), `def fibonacci(n): ...` (p2),
`In a quiet village by the sea, an old lighthouse keeper` (p3),
`Q: What is 17 * 23?\nA: ` (p4). References captured from llama-server
`/completion` (temp 0, top_k 1, n_probs 5). Prompt token counts match exactly
(6 / 16 / 13 / 14 incl. BOS).

| Prompt | Greedy match | top-5 overlap | mean abs dlogprob | Notes |
|---|---:|---:|---:|---|
| p1 "The capital of France is" | **48 / 48** | 203/240 | 0.0086 | Paris loop identical |
| p4 "Q: What is 17 * 23?\nA: " | **48 / 48** | 220/240 | 0.0148 | 391 loop identical |
| p3 "...old lighthouse keeper" | 31 / 48 | 154/240 | 0.0551 | 11 leading identical; then near-tie "winding" −1.821 vs "spiral" −1.848 (ref: spiral −1.692, winding −1.758) |
| p2 "def fibonacci(n): ..." | 2 / 48 | 23/240 | 0.0003 | 1 token identical; then near-tie " return" −0.554 vs " a" −1.477 (ref: " a" −0.795, " return" −0.876) |

Matched-prefix logprobs agree closely (p1 t0–t4 |Δ| = 0.001–0.046; p3 t0–t10
mostly 0.01–0.26). Divergences occur on near-ties; residual differences are
attributed to llama.cpp's GGUF approximation of the canonical weights (Q4_K
6-bit sub-block scales replicating gs=256 scales/offsets) and its block-wise Q8
activation quantization vs the canonical per-token INT8 scale + exact fp16
group scales implemented here. Note also that the p1 result improved to 48/48
after `q4gemv_v2`'s slightly different fp32 accumulation order nudged the
Italy/France near-tie (previously −1.637 vs −1.762) back to the reference
ranking.

## Limitations

- Prefill is batch-1 (33–36 tok/s); Stage 2 batched INT8 GEMM needed.
- Attention cost grows linearly (1 block/head): 0.05 ms/layer at n=64,
  1.27 ms at 2048, 3.4 ms at 4096 — long-context decode is attention-bound.
- Sampling temp>0 runs on host NumPy; greedy path is fully on GPU.
- No speculative decoding yet; llama.cpp + DFlash-2 currently wins end-to-end
  on high-acceptance prompts (56–153 tok/s) despite the slower raw engine.
