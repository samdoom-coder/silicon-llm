# Qwen3-4B-Instruct-2507 on Tesla T4 — hand-written PTX

Part of [**silicon-llm**](../../README.md) — hand-written kernels for LLM
inference across GPUs and CPUs.

A **standard dense Qwen3** 4B instruct model running on the **Tesla T4 (SM75)**
with hand-written PTX kernels.

## Results on this box

Single Tesla T4 (SM75, 15 GB), driver 580.178.04, Q8_0 weights.

| Metric | Result |
|---|---:|
| Decode, 32-token paragraph | **44.8 tok/s** |
| Prefill, 18-token chat prompt | **47.8 tok/s** (token-by-token) |
| GPU memory after load | **5.1 GB** |
| HF logits cosine | **0.999969** |
| HF top-4 | identical |

Chat example:

```
$ python3 run_qwen34.py --prompt "What is the capital of France?" --max-new 32
prefill 15 tok in 0.322s (46.6 tok/s)
generated 7 tok, 7 decode steps in 0.153s (45.8 tok/s)
OUTPUT: 'The capital of France is Paris.'
```

## Architecture

Qwen3-4B-Instruct-2507 is a standard dense Qwen3 transformer:

| | |
|---|---|
| Layers | 36 |
| Hidden | 2560 |
| Attention | 32 Q / 8 KV heads, head_dim 128, GQA 4:1 |
| RoPE | full 128, `theta = 5e6` |
| MLP | 2560 → 9728 → 2560, SiLU |
| Vocab | 151,936, tied embeddings |
| Norm | standard RMSNorm |

## Kernels

Reused from the 0.6B T4 engine:

- `q8gemv`, `rmsnorm`, `embed_q8`, `silu_mul`, `copy2`, `rope`, `argmax`

New for 4B:

| Kernel | What it does |
|---|---|
| `attn32` | 32 Q / 8 KV attention, GQA 4:1, head_dim 128 |
| `add_loop` | residual add for hidden = 2560 |

`rmsnorm` and `rope` handle 2560-hidden / 32-head shapes without changes.

## Build and run

Requirements: Linux, T4 (SM75), NVIDIA driver, Python 3.10+. The CUDA toolkit is
only needed to rebuild the cubin.

```bash
cd silicon-llm
pip install -r variants/qwen3-4b-instruct-t4-ptx/requirements.txt
./variants/qwen3-4b-instruct-t4-ptx/scripts/download_model.sh   # ~7.6 GB

cd variants/qwen3-4b-instruct-t4-ptx
python3 run_qwen34.py --prompt "What is the capital of France?" --max-new 32
```

The first run builds a ~6.7 GB Q8 cache (about 84 s cold) and uploads ~5.1 GB
to the GPU. Later runs load in 3–4 s.

Kernel tests (GPU):

```bash
python3 test_qwen34_ptx.py
```

Rebuild the SM75 cubin (needs `ptxas`):

```bash
./build_cubin.sh
T4PTX_CUBIN=qwen34_sm75.cubin python3 run_qwen34.py --max-new 16
```

Validate against HF:

```bash
pip install -r requirements-validate.txt
python3 validate_qwen34.py
```

## Limitations

- **Q8_0 is lossy.** Logits are very close, but near-tied tokens can differ.
- **Prefill is token-by-token.** No batched prefill yet.
- **Greedy only.** No temperature/top-p sampling yet.
- **Uses `libcuda.so`.** The zero-CUDA NVRM path is not implemented.
- T4/SM75-specific kernels and cubin.
