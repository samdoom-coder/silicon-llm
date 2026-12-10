# SmolLM3-3B on Tesla T4 — hand-written PTX

Part of [**silicon-llm**](../../README.md) — hand-written kernels for LLM
inference across GPUs and CPUs.

The first non-Qwen variant in this repo: **SmolLM3-3B**
(`HuggingFaceTB/SmolLM3-3B`, Apache-2.0) on a **Tesla T4 (SM75)**, with two
SmolLM3-specific kernels. Its hybrid attention — RoPE on 27 of 36 layers,
no rotary embeddings (NoPE) on every 4th layer — and its 16Q/4KV GQA shape
(512-float KV rows) are exactly what the shared 0.6B engine's hardcoded
`attn` (GQA 2) and `copy2` (1024-float stride) could not express.

## Results on this box

Single Tesla T4 (SM75, 15 GB), driver 580.82.07, Q8_0 weights.

| Metric | Result |
|---|---:|
| Decode, short answer | **57.3 tok/s** |
| Decode, 64-token paragraph | 54.2–55.6 tok/s (47.1 sustained over 249 steps) |
| Prefill | **111–135 tok/s** batched (16-token GEMM chunks, short prompts); 154.8 tok/s at 1201 tokens |
| GPU memory (peak, `nvidia-smi`) | **3823 MiB** |
| HF logits cosine | **0.999819** |
| HF top-5 | identical |

Example:

```
prefill 19 tok in 0.233s (81.5 tok/s)
generated 32 tok ... (57.0 tok/s)
OUTPUT: 'The capital of France is Paris. Paris is a city in north-central France ...'
```

See [`../../benchmarks/smollm3-3b-t4-ptx.md`](../../benchmarks/smollm3-3b-t4-ptx.md)
for runs, variance, the bandwidth ceiling analysis, batched-prefill
A/B numbers, and a traditional Hugging Face BF16 baseline on the same
T4 (14–17 tok/s decode, 124–137 tok/s parallel prefill).

## Architecture

SmolLM3 with hybrid RoPE/NoPE attention:

| | |
|---|---|
| Layers | 36 (9 NoPE: index 3, 7, 11, ..., 35) |
| Hidden | 2048 |
| Attention | 16 Q / 4 KV heads, head_dim 128, GQA 4:1 |
| RoPE | full 128, theta 5e6, RoPE layers only |
| MLP | 2048 → 11008 → 2048, SiLU |
| Vocab | 128,256, tied embeddings |
| Norm | RMSNorm eps 1e-6; no Q/K-norm, no biases |

## Kernels

Reused from the shared T4 engine (`t4ptx.py`):

- `q8gemv`, `rmsnorm`, `embed_q8`, `silu_mul`, `rope`, `argmax`

New in `smollm3_ptx.py`:

| Kernel | What it does |
|---|---|
| `copy2g` | KV append with runtime stride (512 floats here, not the hardcoded 1024) |
| `attn_gqa` | Decode attention with runtime GQA group (`kv_head = q_head / group`), for 16Q/4KV |
| `add_loop` | residual add for arbitrary N |
| `add_rmsnorm` | fused residual add + RMSNorm, as in Qwen3-1.7B |
| `copy2gb` | batched KV append for prefill chunks (runtime src/dst strides) |
| `attn_gqab` | batched decode attention for prefill (runtime GQA group, causal per token) |
| `add_loopb` | batched residual add over a prefill chunk (hidden 2048) |

Prefill runs in 16-token chunks through `q8gemm16`/`ropeb` from the shared
engine (weights read once per chunk), giving 1.9–5.3× prefill speedups over
the token-by-token loop with identical logits — see the benchmark notes.

RoPE is skipped per-layer in the host loop on NoPE layers; both new kernels
are exercised at both the SmolLM3 shapes and a second shape (GQA 2, stride
1024) in `test_smollm3_ptx.py` to prove the parameters are really runtime.

## Build and run

Requirements: Linux, T4 (SM75), NVIDIA driver, Python 3.10+.

```bash
cd silicon-llm
pip install -r variants/smollm3-3b-t4-ptx/requirements.txt
./variants/smollm3-3b-t4-ptx/scripts/download_model.sh   # ~5.8 GB

cd variants/smollm3-3b-t4-ptx
python3 run_smollm3.py --prompt "What is the capital of France?" --max-new 32
# raw completion:
python3 run_smollm3.py --raw --prompt "The capital of France is" --max-new 32
```

The first run builds a ~5.2 GB Q8 cache under `models/smollm3-3b-q8-t4/`
(about 84 s cold); warm-cache loads take about 10–15 s. GPU memory during
generation peaks at 3823 MiB.

Kernel tests:

```bash
python3 test_smollm3_ptx.py
```

Validate against HF (needs `transformers>=4.54` for SmolLM3):

```bash
pip install -r requirements-validate.txt
python3 validate_smollm3.py --prompt "What is the capital of France?"
# logits cosine=0.999819, top-5 identical
```

Precompiled SASS:

```bash
./build_cubin.sh
T4PTX_CUBIN=smollm3_sm75.cubin python3 run_smollm3.py --max-new 16
```

## Limitations

- Q8_0 is lossy; near-tied tokens can differ.
- Prefill is batched in 16-token GEMM chunks, but attention still scans
  cached positions serially per token, so very long prompts remain
  attention-bound (154.8 tok/s at 1201 tokens; a parallel-attention
  prefill would go faster).
- Greedy only; context is capped by `--max-seq` (default 2048) KV allocation.
- The downloaded checkpoint is the base SmolLM3-3B; chat mode uses its
  shipped no-think chat format (`<think>\n\n</think>\n` generation prompt).
  Use `--raw` for plain completions.
- Uses `libcuda.so`; zero-CUDA NVRM path not implemented.
- T4/SM75-specific.
