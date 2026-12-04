# Qwen3.5-4B T4 PTX — benchmarks

Variant: [`variants/qwen3.5-4b-t4-ptx`](../variants/qwen3.5-4b-t4-ptx/README.md).

## Hardware

- Tesla T4 (SM75, 15 GB), driver 580.178.04
- Q8_0 weights, text-only decoder
- Host: Python driver; all GPU compute is hand-written PTX

## Command

```sh
cd variants/qwen3.5-4b-t4-ptx
python3 run_qwen35.py \
  --prompt "The history of the computer is a story of" \
  --max-new 32
```

Reported by the engine:

```
prefill 9 tok in 0.216s (41.6 tok/s)
generated 32 tok, 31 decode steps in 0.747s (41.5 tok/s)
```

`nvidia-smi` during the run: **5031 MiB** on GPU 0.

## Comparison

| Engine | Precision | Decode | Prefill | GPU memory |
|---|---|---:|---:|---:|
| This PTX engine | Q8_0 | **41.5 tok/s** | 41.6 tok/s | 5.0 GB |
| Hugging Face (T4) | BF16 | 10.9 tok/s | — | 9.1 GB |

The HF number is a 16-token generation with the same text-only prompt; it
includes the framework's chunked linear-attention path.

## Accuracy

- 5-token prompt, last logits: cosine **0.999931**, top-5 identical.
- Layer-by-layer hidden states vs HF: cosine **0.9998–0.99997** for all 32
  layers.
- First-token near-tie example: HF has `incremental` / `innovation` / `rapid`
  all at ≈17.25; Q8_0 picks `incremental`, BF16 picks `rapid`. This is
  quantization, not a kernel mismatch.

## Kernel unit tests

`test_qwen35_ptx.py` checks every new kernel against PyTorch:

- zero-centered RMSNorm (2560, 256)
- L2 norm (128)
- conv1d(4)+SiLU and history update
- DeltaNet gates
- DeltaNet recurrent state/out
- gated RMSNorm
- partial RoPE (64/256)
- 256-dim attention, 16Q/4KV
- output gate
- generic residual add
- Q8 GEMV at K=2560

All pass with max relative errors around 1e-7.

## Variance

The T4 is shared; clocks move a few percent between runs. The 41 tok/s figure
was stable across 9-token prefill and 32-token decode in the same process.
