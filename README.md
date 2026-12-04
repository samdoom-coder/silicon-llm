# silicon-llm

![GPU](https://img.shields.io/badge/GPU-Tesla%20T4%20SM75-76b900)
![CPU](https://img.shields.io/badge/CPU-planned-lightgrey)
![license](https://img.shields.io/badge/license-MIT-green)

**Hand-written kernels for LLM inference, from AVX2 to SM75 PTX.**

`silicon-llm` is an umbrella repo for model-specific inference engines that
stay close to the hardware: hand-written PTX/SASS on the GPU side, hand-written
NASM/AVX on the CPU side, with small hosts that own the launch loop.

The first variant is **Qwen3-0.6B on a Tesla T4**, with every GPU kernel written
in PTX and compiled to SM75 SASS.

## Variants

| Variant | Model | Backend | Status | Result |
|---|---|---|---|---|
| [`qwen3-0.6b-t4-ptx`](variants/qwen3-0.6b-t4-ptx/) | Qwen3-0.6B | Tesla T4, PTX → SM75 SASS | **working** | 153.8 tok/s decode, 573.7 tok/s prefill |

More variants (other NVIDIA generations, other models) are planned.
See [`docs/ADDING_A_VARIANT.md`](docs/ADDING_A_VARIANT.md) if you want to add
one.

## Quick start — Qwen3-0.6B on T4

Requirements: Linux, an NVIDIA T4 (SM75), the NVIDIA driver, Python 3.10+.
The CUDA toolkit is only needed to rebuild the cubin.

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

The first run quantizes the model to Q8_0 and caches it under
`models/qwen3-0.6b-q8-t4/` (~600 MB). Later runs load in about 0.5 s.

Kernel tests (needs the GPU):

```bash
python3 test_t4ptx.py
```

Precompiled SASS (no JIT, still `libcuda`):

```bash
./build_cubin.sh
T4PTX_CUBIN=qwen06_sm75.cubin python3 t4_qwen06.py \
  --prompt "The history of the computer is a story of" --max-new 64
```

## Repository layout

```
silicon-llm/
├── variants/
│   └── qwen3-0.6b-t4-ptx/     # first variant: T4, PTX kernels, Q8_0
├── benchmarks/                # per-variant benchmark notes
├── docs/                      # repo-wide contributor docs
├── scripts/                   # model download helpers
├── models/                    # weights and caches (gitignored)
├── .github/workflows/ci.yml
├── Makefile
└── LICENSE
```

Model weights and quantization caches are intentionally **not** committed.

## What belongs here

- Model-specific inference variants (`variants/<model>-<hardware>-<backend>/`)
- Hand-written GPU kernels: PTX, SASS, CUDA-free launchers
- Hand-written CPU kernels: NASM, AVX2/AVX-512, NEON
- Small hosts, tokenizers, samplers, and benchmark harnesses
- Reproducible benchmark notes and accuracy checks

What does not belong here: vendored model weights, build outputs that can be
regenerated, or wrappers around existing inference frameworks.

## Further reading

- [`variants/qwen3-0.6b-t4-ptx/README.md`](variants/qwen3-0.6b-t4-ptx/README.md)
  — the first variant in detail
- [`benchmarks/qwen3-0.6b-t4-ptx.md`](benchmarks/qwen3-0.6b-t4-ptx.md) —
  numbers, commands, variance
- [`variants/qwen3-0.6b-t4-ptx/docs/ARCHITECTURE.md`](variants/qwen3-0.6b-t4-ptx/docs/ARCHITECTURE.md)
  — Q8 layout, buffers, decode/prefill paths
- [`variants/qwen3-0.6b-t4-ptx/docs/NVRM_SM75_SCOPE.md`](variants/qwen3-0.6b-t4-ptx/docs/NVRM_SM75_SCOPE.md)
  — scoped zero-`libcuda` launcher
- [`docs/ADDING_A_VARIANT.md`](docs/ADDING_A_VARIANT.md) — contribution guide

## Author

samdoom-coder — `rdoom5603@gmail.com`

## License

MIT. See [LICENSE](LICENSE).

Not affiliated with NVIDIA or Qwen. The `llm.asm` project was the inspiration
for the zero-CUDA direction; this engine is an independent implementation.
