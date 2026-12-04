# Qwen3-8B-Instruct Q8_0 GGUF on Tesla T4 — hand-written PTX

Part of [**silicon-llm**](../../README.md) — hand-written kernels for LLM
inference across GPUs and CPUs.

A text-only Qwen3-8B engine that reads **Q8_0 GGUF directly** and runs on the
**Tesla T4 (SM75)** with hand-written PTX kernels.

## Results on this box

Single Tesla T4 (SM75, 15 GB), driver 580.178.04.

| Metric | Result |
|---|---:|
| Decode | **~25.8 tok/s** |
| Prefill, 15-token chat prompt | **~27.5 tok/s** |
| GPU memory after load | **9.5 GB** |

Chat example:

```
prefill 15 tok ... (27.5 tok/s)
generated 11 tok ... (25.8 tok/s)
OUTPUT: '<think>\n\n</think>\n\nThe capital of France is Paris.'
```

> HF BF16 logits comparison was not run: the 8B BF16 checkpoint is ~16 GB and
> does not fit the T4. Output was checked for coherence; the same Q8/PTX math is
> used as the 4B/1.7B variants.

## Architecture

Standard dense Qwen3-8B:

| | |
|---|---|
| Layers | 36 |
| Hidden | 4096 |
| Attention | 32 Q / 8 KV heads, head_dim 128, GQA 4:1 |
| RoPE | full 128, theta 1e6 |
| MLP | 4096 → 12288 → 4096, SiLU |
| Vocab | 151,936, **untied LM head** |
| Norm | standard RMSNorm |

## GGUF handling

The engine parses the GGUF header and tensor table directly. Q8_0 tensors are
repacked from llama.cpp blocks (`fp16 scale + 32 int8`) into the engine's
`q[M,K] + fp32 scales[M,K/32]` layout. Norms are F32. The untied
`output.weight` is loaded separately.

## Kernels

Reused:

- `q8gemv`, `rmsnorm`, `embed_q8`, `silu_mul`, `copy2`, `rope`, `argmax`
- `attn32` (32Q/8KV, head_dim 128), `add_loop`

## Build and run

Requirements: Linux, T4 (SM75), NVIDIA driver, Python 3.10+.

```bash
cd silicon-llm
pip install -r variants/qwen3-8b-gguf-t4-ptx/requirements.txt
./variants/qwen3-8b-gguf-t4-ptx/scripts/download_model.sh   # ~8.2 GB GGUF

cd variants/qwen3-8b-gguf-t4-ptx
python3 run_qwen38.py --prompt "What is the capital of France?" \
  --max-new 32 --no-think
```

The first run repacks the GGUF into a Q8 cache (cold ~94 s); later loads are
~37 s because the cache is ~14 GB.

Kernel tests:

```bash
python3 test_qwen38_ptx.py
```

Precompiled SASS:

```bash
./build_cubin.sh
T4PTX_CUBIN=qwen38_sm75.cubin python3 run_qwen38.py --max-new 16 --no-think
```

## Limitations

- Text-only; GGUF vision tensors are not loaded.
- Q8_0 is lossy.
- Prefill is token-by-token; no batched prefill yet.
- Greedy only.
- Uses `libcuda.so`; zero-CUDA NVRM path not implemented.
- T4/SM75-specific.
