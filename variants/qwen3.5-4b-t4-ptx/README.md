# Qwen3.5-4B text-only on Tesla T4 — hand-written PTX

Part of [**silicon-llm**](../../README.md) — hand-written kernels for LLM
inference across GPUs and CPUs.

A **text-only** Qwen3.5-4B engine for the **Tesla T4 (SM75)**. The vision tower
and MTP layer are intentionally not loaded; the 32-layer text decoder is
implemented with hand-written PTX kernels.

## Results on this box

Single Tesla T4 (SM75, 15 GB), driver 580.178.04, Q8_0 weights.

| Metric | Result |
|---|---:|
| Decode, 32 tokens | **41.5 tok/s** |
| Prefill, 9-token prompt | **41.6 tok/s** (token-by-token) |
| GPU memory after load | **5.0 GB** |
| HF logits cosine, 5-token prompt | **0.999931** |
| HF top-5 | **identical** |
| Layer-by-layer vs HF (0–31) | cosine **0.9998–0.99997** |
| HF BF16 baseline, same T4 | 10.9 tok/s, 9.1 GB |

Example:

```
$ python3 run_qwen35.py --prompt "The history of the computer is a story of" --max-new 32
prefill 9 tok in 0.216s (41.6 tok/s)
generated 32 tok, 31 decode steps in 0.747s (41.5 tok/s)
OUTPUT: ' incremental innovation, where each generation builds upon the last. The first
generation of computers, from 1946 to 1956, used vacuum...'
```

The first-token choice on this prompt is a near-tie in HF BF16
(`incremental` / `innovation` / `rapid` all ≈17.25); Q8_0 rounds it to
`incremental`. Logits still match at cosine 0.99993.

## Architecture

Qwen3.5-4B is **not** a standard transformer. The text decoder is:

| | |
|---|---|
| Layers | 32: **24 linear-attention + 8 full-attention** (one full every 4th) |
| Hidden | 2560 |
| Full attention | 16 Q / 4 KV heads, head_dim 256, GQA 4:1, output gate |
| RoPE | partial: first 64 of 256 dims, `theta = 1e7` |
| Linear attention | Gated DeltaNet: 16 K / 32 V heads, 128 dims, conv1d(4), recurrent state |
| Norms | zero-centered RMSNorm + gated RMSNorm |
| MLP | 2560 → 9216 → 2560, SiLU |
| Vocab | 248,320, tied embeddings |

## Kernels

Reused from the 0.6B variant:

- `q8gemv`, `embed_q8`, `silu_mul`, `copy2`, `argmax`

New for Qwen3.5:

| Kernel | What it does |
|---|---|
| `rmsnorm_zc` | zero-centered RMSNorm (`(1+w)`) |
| `l2norm_heads` | L2 norm for DeltaNet Q/K |
| `conv1d_silu` | causal depthwise conv1d(4) + SiLU, with history |
| `gate_linear` | `g = -exp(A_log)*softplus(a+dt)`, `beta=sigmoid(b)` |
| `delta_rule` | gated DeltaNet recurrent state update |
| `rmsnorm_gated` | gated RMSNorm for linear-attention output |
| `rope_partial` | partial NeoX RoPE, 64 of 256 dims |
| `attn256` | full attention, 16Q/4KV, head_dim 256 |
| `sigmoid_mul` | output gate after full attention |
| `add_loop` | residual add for N=2560 |

Every kernel is unit-tested against PyTorch; max errors are in the 1e-7 range.

## Build and run

Requirements: Linux, T4 (SM75), NVIDIA driver, Python 3.10+. The CUDA toolkit is
only needed to rebuild the cubin.

```bash
cd silicon-llm
pip install -r variants/qwen3.5-4b-t4-ptx/requirements.txt

./variants/qwen3.5-4b-t4-ptx/scripts/download_model.sh   # ~8.7 GB

cd variants/qwen3.5-4b-t4-ptx
python3 run_qwen35.py \
  --prompt "The history of the computer is a story of" \
  --max-new 32
```

The first run quantizes the text weights to a Q8 cache under
`models/qwen3.5-4b-q8-t4/` (~6 GB, about 50 s) and uploads ~5 GB to the GPU.
Later runs load in 3–4 s.

Kernel tests (GPU):

```bash
python3 test_qwen35_ptx.py
```

Rebuild the SM75 cubin (needs `ptxas`):

```bash
./build_cubin.sh
T4PTX_CUBIN=qwen35_sm75.cubin python3 run_qwen35.py --max-new 16
```

Validate against HF (needs `transformers` with Qwen3.5 support):

```bash
pip install -r requirements-validate.txt
python3 validate_qwen35.py
```

## Limitations

- **Text-only.** The vision tower and MTP layer are not loaded.
- **Q8_0 is lossy.** Logits are close, but near-tied tokens can differ from BF16.
- **Prefill is token-by-token.** No batched prefill yet; prefill is ~41 tok/s.
- **Greedy only.** No temperature/top-p sampling yet.
- **Uses `libcuda.so`.** The zero-CUDA NVRM path is not implemented.
- T4/SM75-specific kernels and cubin.
