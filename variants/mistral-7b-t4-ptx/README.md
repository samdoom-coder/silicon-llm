# Mistral-7B on Tesla T4 — hand-written PTX

Part of [**silicon-llm**](../../README.md) — hand-written kernels for LLM
inference across GPUs and CPUs.

A standard dense **Mistral-7B-Instruct-v0.3** engine for the **Tesla T4
(SM75)** — the first Mistral-family variant in this repo, built on the
generic-GQA kernels first written for SmolLM3-3B (`attn_gqa`/`attn_gqab`
with runtime group, `copy2g`/`copy2gb`, `add_loopb`), plus the fused
decode path from Qwen3-1.7B.

## Results on this box

Single Tesla T4 (SM75, 15 GB), driver 580.82.07, Q8_0 weights.

| Metric | Result |
|---|---:|
| Decode, short answer | **27.9 tok/s** |
| Decode, 64-token paragraph | 27.0 tok/s |
| Prefill (batched, warm A/B) | 52.9 tok/s (11 tok) · 67.0 tok/s (14 tok) · 67.3 tok/s (806 tok) |
| GPU memory (peak, `nvidia-smi`) | **8593 MiB** |
| HF logits cosine | **0.999951** |
| HF top-5 | identical |

Example:

```
prefill 11 tok in 0.261s (42.2 tok/s)
generated 32 tok ... (27.9 tok/s)
OUTPUT: 'The capital of France is Paris. It is one of the most famous cities in the world ...'
```

See [`../../benchmarks/mistral-7b-t4-ptx.md`](../../benchmarks/mistral-7b-t4-ptx.md)
for the prefill A/B, a traditional Hugging Face BF16 baseline on the same
T4 (13.7 tok/s overall generate), and the bandwidth ceiling analysis.

## Architecture

Standard dense Mistral:

| | |
|---|---|
| Layers | 32 |
| Hidden | 4096 |
| Attention | 32 Q / 8 KV heads, head_dim 128, GQA 4:1 |
| RoPE | full 128, theta 1e6 |
| MLP | 4096 → 14336 → 4096, SiLU |
| Vocab | 32,768, **untied** embeddings (separate LM head) |
| Norm | RMSNorm eps 1e-5; no Q/K-norm, no biases |

## Kernels

Reused from the shared T4 engine (`t4ptx.py`):

- `q8gemv`, `q8gemm16`, `rmsnorm`, `embed_q8`, `silu_mul`, `rope`,
  `ropeb`, `argmax`

Variant kernels in `mistral_ptx.py` (generic forms first written for
SmolLM3-3B, exercised here at 32-head shapes):

| Kernel | What it does |
|---|---|
| `attn_gqa` | Decode attention, runtime GQA group (32 warps = 1024 threads) |
| `attn_gqab` | Batched prefill attention, causal per token |
| `copy2g` / `copy2gb` | KV append, single-token (stride 1024) and batched forms |
| `add_loop` / `add_loopb` | Residual add, single-vector and batched (hidden 4096) |
| `add_rmsnorm` | Fused residual add + RMSNorm (decode path) |

Prefill is batched in 16-token GEMM chunks (`Engine.prefill`), 1.9–3.3×
faster than the token-by-token loop with identical logits.

## Build and run

Requirements: Linux, T4 (SM75), NVIDIA driver, Python 3.10+.

```bash
cd silicon-llm
pip install -r variants/mistral-7b-t4-ptx/requirements.txt
./variants/mistral-7b-t4-ptx/scripts/download_model.sh   # ~14.5 GB

cd variants/mistral-7b-t4-ptx
python3 run_mistral.py --prompt "What is the capital of France?" --max-new 32
# raw completion:
python3 run_mistral.py --raw --prompt "The capital of France is" --max-new 32
```

The first run builds the Q8 cache under `models/mistral-7b-q8-t4/`
(~13 GB on disk with the per-tensor intermediates, about 217 s cold);
warm-cache loads take about 33 s. Peak GPU memory is 8593 MiB.

Kernel tests:

```bash
python3 test_mistral_ptx.py
```

Validate against HF (needs `transformers>=4.51`):

```bash
pip install -r requirements-validate.txt
python3 validate_mistral.py --prompt "What is the capital of France?"
# logits cosine=0.999951, top-5 identical
```

Validation runs in two subprocess phases because the Q8 engine (~8.6 GB)
and HF BF16 weights (~14.5 GB) do not co-reside on a 15 GB T4; run
`--phase ours` / `--phase hf` separately if you prefer.

Precompiled SASS:

```bash
./build_cubin.sh
T4PTX_CUBIN=mistral_sm75.cubin python3 run_mistral.py --max-new 16
```

Web chat UI (custom frontend, streamed tokens, multi-turn context via
incremental KV continuation):

```bash
python3 webui/server.py 8000
# then expose it, e.g.: cloudflared tunnel --url http://127.0.0.1:8000
```

## Limitations

- Q8_0 is lossy; near-tied tokens can differ.
- Prefill is batched in 16-token GEMM chunks, but attention still scans
  cached positions serially per token, so per-token decode slows
  gradually as context grows.
- Greedy only; context is capped by `--max-seq` (default 2048) KV allocation.
- Uses `libcuda.so`; zero-CUDA NVRM path not implemented.
- T4/SM75-specific.
