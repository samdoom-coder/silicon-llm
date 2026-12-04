# Qwen3-4B-Instruct-2507 T4 PTX — benchmarks

Variant: [`variants/qwen3-4b-instruct-t4-ptx`](../variants/qwen3-4b-instruct-t4-ptx/README.md).

## Hardware

- Tesla T4 (SM75, 15 GB), driver 580.178.04
- Q8_0 weights
- Host: Python driver; all GPU compute is hand-written PTX

## Command

```sh
cd variants/qwen3-4b-instruct-t4-ptx
python3 run_qwen34.py \
  --prompt "Write a short paragraph about the history of computing." \
  --max-new 32
```

Reported by the engine:

```
prefill 18 tok in 0.377s (47.8 tok/s)
generated 32 tok, 31 decode steps in 0.692s (44.8 tok/s)
```

`nvidia-smi` during the run: **5133 MiB** on GPU 0.

## Chat example

```sh
python3 run_qwen34.py --prompt "What is the capital of France?" --max-new 32
# OUTPUT: 'The capital of France is Paris.'
```

## Accuracy

- Chat prompt, last logits: cosine **0.999969**, max |Δ| 0.275.
- Top-4 tokens identical to HF BF16; the 5th is a near-tie.
- Kernel unit tests: `attn32` 2.2e-7, `add_loop` exact, Q8 GEMV at K=2560
  3.1e-7.

## Notes

- First run quantizes to a ~6.7 GB Q8 cache (~84 s cold); warm load 3–4 s.
- Q8_0 is lossy; near-tied tokens can flip.
- Prefill is token-by-token, not batched.
- Greedy only.
