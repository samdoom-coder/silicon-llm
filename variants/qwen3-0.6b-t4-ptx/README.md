# Qwen3-0.6B on a Tesla T4, in hand-written PTX

Part of [**silicon-llm**](../../README.md) — hand-written kernels for LLM
inference across GPUs and CPUs.

![GPU](https://img.shields.io/badge/GPU-Tesla%20T4%20(SM75)-76b900)
![ISA](https://img.shields.io/badge/ISA-PTX%20%E2%86%92%20SM75%20SASS-blue)
![runtime](https://img.shields.io/badge/runtime-libcuda%20only-lightgrey)
![license](https://img.shields.io/badge/license-MIT-green)

A standalone **Qwen/Qwen3-0.6B** inference engine for the **Tesla T4 (SM75)**.
Every GPU compute kernel is hand-written PTX; a small Python host loads the
compiled SM75 module through the CUDA driver and runs the 28-layer decode loop.

No CUDA C, no cuBLAS, no PyTorch in the inference path.

## Results

Single Tesla T4 (SM75, 15 GB), driver 580.178.04, CUDA 12.8, Q8_0 weights.

| Metric | Result |
|---|---:|
| Decode, 128 tokens | **153.8 tok/s** |
| Prefill, 161-token prompt, batch 16 | **573.7 tok/s** (best 623.9) |
| Prefill, same prompt, token loop | 177.3 tok/s |
| Batched prefill speedup | **3.27×** (best 3.48×) |
| Prefill, 5-token prompt | 195.2 tok/s (16-token padding) |
| HF logits cosine, 5-token prompt | **0.999877**, top-5 identical |
| HF logits cosine, 44-token prompt | **0.999767**, top-1 match |
| Batched prefill vs token loop | cosine **0.99999988**, identical argmax |
| Greedy token match vs HF | **64/64** on one prompt, **29/32** on another |

The 29/32 case is Q8_0 quantization divergence, not a kernel bug. The 64/64
prompt is one the base model loops, and both engines loop it identically.

Example:

```
$ python3 t4_qwen06.py --prompt "The history of the computer is a story of" --max-new 128
prefill 9 tok in 0.029s (308.0 tok/s)
generated 128 tok, 127 decode steps in 0.826s (153.8 tok/s)
OUTPUT: ' innovation, perseverance, and the relentless pursuit of knowledge. From the
early days of the first electronic computer to the present day, each era has brought
significant advancements that have transformed the way we live, work, and understand
the world. ...'
```

## How it works

```mermaid
flowchart LR
    T[token] --> E[embed_q8]
    E --> L[28 x decoder layer]
    L --> N[final rmsnorm]
    N --> H[lm_head Q8 GEMV]
    H --> A[argmax / sampling]
```

Each decoder layer:

```mermaid
flowchart TB
    X[x] --> N1[rmsnorm]
    N1 --> QKV[q8gemm16 QKV]
    QKV --> QK[qk norm + RoPE + KV append]
    QK --> ATT[attnb causal attention]
    ATT --> O[q8gemm16 o_proj]
    O --> R1[residual add]
    R1 --> N2[rmsnorm]
    N2 --> GU[q8gemm16 gate/up]
    GU --> S[silu_mul]
    S --> D[q8gemm16 down]
    D --> R2[residual add]
```

| Kernel | What it does |
|---|---|
| `q8gemv` | single-token Q8_0 GEMV; one warp per row |
| `q8gemm8` / `q8gemm16` | 8/16-token Q8_0 GEMM; weights loaded once and reused |
| `rmsnorm` | RMSNorm over contiguous vectors |
| `rmsnorm_heads` | RMSNorm per attention head, batched over tokens |
| `embed_q8` | dequantizes one Q8_0 embedding row |
| `addf` | residual add, batched over vectors |
| `silu_mul` | SwiGLU, batched over vectors |
| `copy2` / `copy2b` | append K/V to the KV cache |
| `rope` / `ropeb` | NeoX split-half RoPE |
| `attn` / `attnb` | decode attention, 16 warps, two-pass online softmax |
| `argmax` | greedy argmax over 151,936 logits, lowest-index tie break |

The PTX uses `.target sm_75`. `build_cubin.sh` runs `ptxas -arch=sm_75` and
produces `qwen06_sm75.cubin`, a 60 KB module with one `.text.<kernel>` section
per kernel. The Python host loads it with `cuModuleLoadData`.

## Quick start

Requirements: Linux, an NVIDIA T4 (or any SM75 GPU), the NVIDIA driver, and
Python 3.10+. The CUDA toolkit is only needed to rebuild the cubin.

```bash
git clone https://github.com/samdoom-coder/silicon-llm.git
cd silicon-llm

python3 -m venv .venv
source .venv/bin/activate
pip install -r variants/qwen3-0.6b-t4-ptx/requirements.txt

./scripts/download_qwen3_0.6b.sh       # Qwen/Qwen3-0.6B (~1.5 GB)

cd variants/qwen3-0.6b-t4-ptx
python3 t4_qwen06.py \
  --prompt "The history of the computer is a story of" \
  --max-new 128
```

The first run quantizes the safetensors to Q8_0 and caches `*.q.npy` / `*.s.npy`
under `models/qwen3-0.6b-q8-t4/` (~600 MB). Later runs load in about 0.5 s.

Run the kernel tests (needs the GPU):

```bash
python3 test_t4ptx.py
```

Benchmark the batched prefill against the token-by-token path:

```bash
python3 bench_prefill.py
```

Greedy uses the PTX `argmax`; sampling runs on the host:

```bash
python3 t4_qwen06.py --prompt "Once upon a time, in a city powered by GPUs," \
  --max-new 64 --temp 0.8 --top-p 0.9 --top-k 40 --seed 7
```

Precompiled SASS (no JIT, still `libcuda`):

```bash
./build_cubin.sh
T4PTX_CUBIN=qwen06_sm75.cubin python3 t4_qwen06.py \
  --prompt "The history of the computer is a story of" --max-new 64
```

Validate logits against Hugging Face (needs `requirements-validate.txt`):

```bash
pip install -r requirements-validate.txt
python3 t4_qwen06.py --prompt "The capital of France is" --max-new 1 --validate
python3 validate_qwen06.py
```

## Repository layout

```
variants/qwen3-0.6b-t4-ptx/
├── t4ptx.py              # PTX kernels + CUDA driver wrapper
├── t4_qwen06.py          # Qwen3-0.6B host: weights, prefill, decode, sampling
├── test_t4ptx.py         # kernel unit tests vs NumPy
├── bench_prefill.py      # batched prefill vs token loop
├── validate_qwen06.py    # greedy token match vs HF
├── build_cubin.sh        # PTX -> SM75 SASS with ptxas
├── qwen06_sm75.cubin     # precompiled 60 KB SM75 module
├── Makefile
└── docs/
    ├── ARCHITECTURE.md
    └── NVRM_SM75_SCOPE.md
```

## Further reading

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Q8 layout, buffers, decode
  and batched-prefill paths, cubin sections.
- [`../../benchmarks/qwen3-0.6b-t4-ptx.md`](../../benchmarks/qwen3-0.6b-t4-ptx.md)
  — commands, raw numbers, variance.
- [`docs/NVRM_SM75_SCOPE.md`](docs/NVRM_SM75_SCOPE.md) — concrete plan for the
  zero-`libcuda` T4 launcher.

## Model layout

The Q8 cache is a per-tensor `(int8 q, float32 scales)` pair in block-of-32
format, the same layout the GEMV/GEMM kernels consume. The host concatenates
`q/k/v` into one `[4096, 1024]` matrix and `gate/up` into one `[6144, 1024]`
matrix, so a layer is four weight reads: QKV, O, gate/up, down.

The KV cache is FP32 `[max_seq, 8, 128]` per layer. RoPE uses a precomputed
FP32 cos/sin table for positions `0..max_seq-1`.

## Limitations

- **Uses `libcuda.so`** for module load and kernel launch. The zero-CUDA NVRM
  path is scoped in [`docs/NVRM_SM75_SCOPE.md`](docs/NVRM_SM75_SCOPE.md), not
  implemented.
- **T4/SM75-specific.** The SASS, QMD target, and kernels are for Turing.
- **Q8_0 is lossy.** Logits are close but greedy tokens can diverge after
  20–30 tokens.
- **Prefill batch is 16** and uses a decode-oriented GEMM, not Tensor Cores.
- **Sampling is host-side** (temperature/top-k/top-p); greedy is in PTX.
- The model is the **base** Qwen3-0.6B, not the instruct tune.

## Author

samdoom-coder — `rdoom5603@gmail.com`

## License

MIT. See [../../LICENSE](../../LICENSE).

Not affiliated with NVIDIA, Qwen, or the `llm.asm` project. The `llm.asm`
repository was the inspiration for the zero-CUDA direction; this engine is an
independent implementation.
