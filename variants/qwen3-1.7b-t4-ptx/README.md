# Qwen3-1.7B on Tesla T4 — hand-written PTX

Part of [**silicon-llm**](../../README.md) — hand-written kernels for LLM
inference across GPUs and CPUs.

A standard dense Qwen3-1.7B engine for the **Tesla T4 (SM75)**.

## Results on this box

Single Tesla T4 (SM75, 15 GB), driver 580.178.04, Q8_0 weights.

| Metric | Result |
|---|---:|
| Decode, 32-token paragraph | **94.2 tok/s** |
| Decode, short answer | **95.6 tok/s** |
| Prefill, 22-token prompt | **106.6 tok/s** |
| GPU memory after load | **2.43 GB** |
| HF logits cosine | **0.999671** |
| HF top-5 | identical |

Example:

```
prefill 15 tok in 0.18s (105.3 tok/s)
generated 16 tok ... (95.6 tok/s)
OUTPUT: 'The capital of France is Paris.'
```

The first version ran at 87.7 tok/s; fusing residual-add + RMSNorm raised it to
~94–96 tok/s without changing accuracy.

## Architecture

Standard dense Qwen3:

| | |
|---|---|
| Layers | 28 |
| Hidden | 2048 |
| Attention | 16 Q / 8 KV heads, head_dim 128, GQA 2:1 |
| RoPE | full 128, theta 1e6 |
| MLP | 2048 → 6144 → 2048, SiLU |
| Vocab | 151,936, tied embeddings |
| Norm | standard RMSNorm |

## Kernels

Reused from the 0.6B T4 engine:

- `q8gemv`, `rmsnorm`, `embed_q8`, `silu_mul`, `copy2`, `rope`, `attn`, `argmax`

New:

| Kernel | What it does |
|---|---|
| `add_loop` | residual add for N=2048 |
| `add_rmsnorm` | fused residual add + RMSNorm (x += r; h = rmsnorm(x)·w) |

## Build and run

Requirements: Linux, T4 (SM75), NVIDIA driver, Python 3.10+.

```bash
cd silicon-llm
pip install -r variants/qwen3-1.7b-t4-ptx/requirements.txt
./variants/qwen3-1.7b-t4-ptx/scripts/download_model.sh   # ~3.8 GB

cd variants/qwen3-1.7b-t4-ptx
python3 run_qwen17.py --prompt "What is the capital of France?" \
  --max-new 32 --no-think
```

The first run builds a ~2.8 GB Q8 cache (about 20 s cold); later runs load in
about 1 s.

Kernel tests:

```bash
python3 test_qwen17_ptx.py
```

Validate against HF:

```bash
pip install -r requirements-validate.txt
# HF logits comparison used the same chat prompt; see benchmark notes
```

Precompiled SASS:

```bash
./build_cubin.sh
T4PTX_CUBIN=qwen17_sm75.cubin python3 run_qwen17.py --max-new 16 --no-think
```

## Limitations

- Q8_0 is lossy; near-tied tokens can differ.
- Prefill is token-by-token; no batched prefill yet.
- Greedy only.
- Uses `libcuda.so`; zero-CUDA NVRM path not implemented.
- T4/SM75-specific.
