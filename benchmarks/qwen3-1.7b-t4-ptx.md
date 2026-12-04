# Qwen3-1.7B T4 PTX — benchmarks

Variant: [`variants/qwen3-1.7b-t4-ptx`](../variants/qwen3-1.7b-t4-ptx/README.md).

## Hardware

- Tesla T4 (SM75, 15 GB), driver 580.178.04
- Q8_0 weights
- Host: Python driver; all GPU compute is hand-written PTX

## Command

```sh
cd variants/qwen3-1.7b-t4-ptx
python3 run_qwen17.py \
  --prompt "Write a short paragraph about the history of computing." \
  --max-new 32 --no-think
```

Measured:

```
prefill 22 tok in 0.206s (106.6 tok/s)
generated 32 tok, 31 decode steps in 0.329s (94.2 tok/s)
```

`nvidia-smi` during the run: **2433 MiB** on GPU 0.

## Optimization

| Version | Decode |
|---|---:|
| First Q8 engine | 87.7 tok/s |
| Fused residual-add + RMSNorm | **94–96 tok/s** |

The fusion removes one launch and one memory pass per residual. HF logits cosine
stayed at **0.999671** after the change.

## Accuracy

- 15-token chat prompt, last logits: cosine **0.999671**.
- HF top-5 identical.
- `add_rmsnorm` unit test max relative error ~1.2e-7.
- Q8 GEMV at K=2048: ~3e-7.

## Ceiling

Q8 weights are ~1.8 GB/token. At ~250 GB/s that is ~7.2 ms/token; the measured
~10.5 ms/token includes ~3 ms of attention/norm/launch overhead. The Q8 ceiling
is roughly **100–110 tok/s** with more fusion; Q4 would be the next tier, with
an accuracy tradeoff.
