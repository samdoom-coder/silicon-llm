# Qwen3-8B Q8_0 GGUF T4 PTX — benchmarks

Variant: [`variants/qwen3-8b-gguf-t4-ptx`](../variants/qwen3-8b-gguf-t4-ptx/README.md).

## Hardware

- Tesla T4 (SM75, 15 GB), driver 580.178.04
- Q8_0 GGUF, text-only, untied LM head

## Command

```sh
cd variants/qwen3-8b-gguf-t4-ptx
python3 run_qwen38.py \
  --prompt "What is the capital of France?" \
  --max-new 32 --no-think
```

Measured:

```
prefill 15 tok in 0.551s (27.2 tok/s)
generated 11 tok in 0.426s (25.8 tok/s)
```

`nvidia-smi` during the run: **9513 MiB** on GPU 0.

## Notes

- Q8 weights ~8.5 GB/token; the T4 bandwidth bound is roughly
  8.5 GB / 250 GB/s ≈ 34 ms → ~29 tok/s, so 25.8 tok/s is close to the Q8
  ceiling for the current kernel/overhead.
- Prefill is token-by-token (27 tok/s). Batched prefill would raise this a lot.
- First GGUF repack cache creation took ~94 s; warm load ~37 s because the cache
  is ~14 GB.
- HF BF16 logits comparison was not run because the 16 GB BF16 checkpoint does
  not fit the T4.
