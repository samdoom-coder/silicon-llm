# silicon-llm

![GPU](https://img.shields.io/badge/GPU-Tesla%20T4%20SM75-76b900)
![Models](https://img.shields.io/badge/models-Qwen3--0.6B%20%7C%201.7B%20%7C%204B%20%7C%208B%20%7C%20Qwen3.5--4B%20%7C%20SmolLM3--3B%20%7C%20Mistral--7B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**Hand-written kernels for LLM inference, from AVX2 to SM75 PTX.**

`silicon-llm` is an umbrella repo for model-specific inference engines that
stay close to the hardware: hand-written PTX/SASS on the GPU side, hand-written
NASM/AVX on the CPU side, with small hosts that own the launch loop.

Eight variants: seven working **Tesla T4 (SM75)** engines — **Qwen3-0.6B**,
**1.7B**, **4B-Instruct**, **8B Q8_0 GGUF**, **Qwen3.5-4B (text-only)**,
**SmolLM3-3B**, and **Mistral-7B-Instruct** — plus a **Stage 4 RTX 3090 (SM86)** engine for
**Muse Glimmer 1.5 30B INT4** (hand-written PTX INT4×INT8 kernels, INT8
tensor-core prefill, DFlash-2 speculative decode, HTTP server: 556 tok/s
prefill, 150–285 tok/s decode on a 220 W-capped card).

## Variants

| Variant | Model | Backend | Status | Result |
|---|---|---|---|---|
| [`qwen3-0.6b-t4-ptx`](variants/qwen3-0.6b-t4-ptx/) | Qwen3-0.6B | Tesla T4, PTX → SM75 SASS | **working** | 153.8 tok/s decode, 573.7 tok/s prefill |
| [`qwen3-1.7b-t4-ptx`](variants/qwen3-1.7b-t4-ptx/) | Qwen3-1.7B | Tesla T4, PTX → SM75 SASS | **working** | 94.2 tok/s decode, 2.4 GB |
| [`qwen3-4b-instruct-t4-ptx`](variants/qwen3-4b-instruct-t4-ptx/) | Qwen3-4B-Instruct-2507 | Tesla T4, PTX → SM75 SASS | **working** | 44.8 tok/s decode, 5.1 GB |
| [`qwen3-8b-gguf-t4-ptx`](variants/qwen3-8b-gguf-t4-ptx/) | Qwen3-8B Q8_0 GGUF | Tesla T4, PTX → SM75 SASS | **working** | 25.8 tok/s decode, 9.5 GB |
| [`qwen3.5-4b-t4-ptx`](variants/qwen3.5-4b-t4-ptx/) | Qwen3.5-4B (text) | Tesla T4, PTX → SM75 SASS | **working** | 41.5 tok/s decode, 5.0 GB |
| [`smollm3-3b-t4-ptx`](variants/smollm3-3b-t4-ptx/) | SmolLM3-3B | Tesla T4, PTX → SM75 SASS | **working** | 57.3 tok/s decode, 3.8 GB |
| [`mistral-7b-t4-ptx`](variants/mistral-7b-t4-ptx/) | Mistral-7B-Instruct-v0.3 | Tesla T4, PTX → SM75 SASS | **working** | 27.9 tok/s decode, 8.6 GB |
| [`muse-glimmer-1.5-30b-rtx3090-ptx`](variants/muse-glimmer-1.5-30b-rtx3090-ptx/) | Muse Glimmer 1.5 30B INT4 | RTX 3090, PTX → SM86 SASS | **stage 4** (MMA prefill + DFlash-2 spec) | 556–563 tok/s prefill (1024 tok); DFlash-2 150–285 tok/s decode (285 tok/s reasoning, 259 loop; 220 W cap) |

More variants (other NVIDIA generations, other models) are underway.
See [`docs/ADDING_A_VARIANT.md`](docs/ADDING_A_VARIANT.md) if you want to add
one.

## Results

Single Tesla T4 (SM75), Q8_0, greedy decode. Decode/prefill are tokens/sec.

| Variant | Decode | Prefill | Accuracy |
|---|---:|---:|---|
| Qwen3-0.6B | 153.8 | 573.7 | HF cosine 0.999877, 64/64 greedy |
| **Qwen3-1.7B** | **94.2** | **106.6** | **HF cosine 0.999671, top-5 identical** |
| Qwen3-4B-Instruct-2507 | 44.8 | 47.8 | HF cosine 0.999969 |
| Qwen3-8B Q8_0 GGUF | 25.8 | 27.5 | output sanity (HF BF16 doesn't fit T4) |
| Qwen3.5-4B text-only | 41.5 | 41.6 | HF cosine 0.999931 |
| SmolLM3-3B | 57.3 | 111.3 | HF cosine 0.999819, top-5 identical |
| Mistral-7B-Instruct-v0.3 | 27.9 | 52.9 | HF cosine 0.999951, top-5 identical |

The 1.7B is the current sweet spot on a single T4: **~94 tok/s, 2.4 GB VRAM**.
Its decode was improved from 87.7 to 94.2 tok/s with a fused residual-add +
RMSNorm kernel, with no accuracy change.

Muse Glimmer 1.5 30B INT4 on RTX 3090 (220 W power cap): **556 tok/s prefill**
(1024 tokens), **150–285 tok/s decode** with DFlash-2 (up to ~330 tok/s on
high-acceptance reasoning prompts; 34 tok/s batch-1 baseline). The 220 W cap
is the limiter on decode round time — see
[`benchmarks/muse-glimmer-1.5-30b-rtx3090-ptx-stage4.md`](benchmarks/muse-glimmer-1.5-30b-rtx3090-ptx-stage4.md).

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

## Quick start — Qwen3-1.7B on T4

```bash
cd silicon-llm
pip install -r variants/qwen3-1.7b-t4-ptx/requirements.txt
./variants/qwen3-1.7b-t4-ptx/scripts/download_model.sh   # ~3.8 GB

cd variants/qwen3-1.7b-t4-ptx
python3 run_qwen17.py --prompt "What is the capital of France?" --max-new 32 --no-think
```

28 layers, 2048 hidden, 16Q/8KV. First run builds a ~2.8 GB Q8 cache; later
loads ~1 s. See [`variants/qwen3-1.7b-t4-ptx/README.md`](variants/qwen3-1.7b-t4-ptx/README.md).

## Quick start — Qwen3-4B-Instruct-2507 on T4

```bash
cd silicon-llm
pip install -r variants/qwen3-4b-instruct-t4-ptx/requirements.txt
./variants/qwen3-4b-instruct-t4-ptx/scripts/download_model.sh   # ~7.6 GB

cd variants/qwen3-4b-instruct-t4-ptx
python3 run_qwen34.py --prompt "What is the capital of France?" --max-new 32
```

This is standard dense Qwen3: 36 layers, 32Q/8KV, 2560 hidden. First run builds
a ~6.7 GB Q8 cache; later runs load in 3–4 s. See
[`variants/qwen3-4b-instruct-t4-ptx/README.md`](variants/qwen3-4b-instruct-t4-ptx/README.md).

## Quick start — Qwen3-8B Q8_0 GGUF on T4

```bash
cd silicon-llm
pip install -r variants/qwen3-8b-gguf-t4-ptx/requirements.txt
./variants/qwen3-8b-gguf-t4-ptx/scripts/download_model.sh   # ~8.2 GB GGUF

cd variants/qwen3-8b-gguf-t4-ptx
python3 run_qwen38.py --prompt "What is the capital of France?" --max-new 32 --no-think
```

Reads GGUF Q8_0 directly, including the untied LM head. See
[`variants/qwen3-8b-gguf-t4-ptx/README.md`](variants/qwen3-8b-gguf-t4-ptx/README.md).

## Quick start — Qwen3.5-4B text-only on T4

Qwen3.5-4B is a hybrid linear-attention + full-attention model. This variant
loads only the text decoder; vision and MTP are ignored.

```bash
cd silicon-llm
pip install -r variants/qwen3.5-4b-t4-ptx/requirements.txt
./variants/qwen3.5-4b-t4-ptx/scripts/download_model.sh   # ~8.7 GB

cd variants/qwen3.5-4b-t4-ptx
python3 run_qwen35.py   --prompt "The history of the computer is a story of"   --max-new 32
```

The first run builds a ~6 GB Q8 text cache and loads ~5 GB onto the GPU.
Later runs load in 3–4 s. See
[`variants/qwen3.5-4b-t4-ptx/README.md`](variants/qwen3.5-4b-t4-ptx/README.md).

## Quick start — SmolLM3-3B on T4

The first non-Qwen variant: hybrid RoPE/NoPE attention (every 4th of 36
layers has no rotary embeddings), 16Q/4KV GQA. It adds a generic-stride KV
append (`copy2g`) and a runtime-group attention kernel (`attn_gqa`).

```bash
cd silicon-llm
pip install -r variants/smollm3-3b-t4-ptx/requirements.txt
./variants/smollm3-3b-t4-ptx/scripts/download_model.sh   # ~5.8 GB

cd variants/smollm3-3b-t4-ptx
python3 run_smollm3.py --prompt "What is the capital of France?" --max-new 32
```

The first run builds a ~5.2 GB Q8 cache (about 84 s cold); warm loads take
10–15 s and peak GPU memory is 3823 MiB. See
[`variants/smollm3-3b-t4-ptx/README.md`](variants/smollm3-3b-t4-ptx/README.md).

## Quick start — Mistral-7B-Instruct on T4

```bash
cd silicon-llm
pip install -r variants/mistral-7b-t4-ptx/requirements.txt
./variants/mistral-7b-t4-ptx/scripts/download_model.sh   # ~14.5 GB

cd variants/mistral-7b-t4-ptx
python3 run_mistral.py --prompt "What is the capital of France?" --max-new 32
# or the web chat UI:
python3 webui/server.py 8000
```

First run builds the Q8 cache (~217 s cold, ~13 GB on disk); warm loads
take ~33 s and peak GPU memory is 8593 MiB. See
[`variants/mistral-7b-t4-ptx/README.md`](variants/mistral-7b-t4-ptx/README.md).

## Quick start — Muse Glimmer 1.5 30B INT4 on RTX 3090

Requirements: Linux, an NVIDIA RTX 3090 (SM86, 24 GB) or newer Ampere GPU,
NVIDIA driver exposing `libcuda` (no CUDA toolkit or PyTorch needed), Python
3.10+, ~16.2 GB for weights (allow ~35 GB with the Hugging Face download
cache). VRAM use with DFlash at 8192 context is ~16.5 GB.

```bash
cd silicon-llm
pip install -r variants/muse-glimmer-1.5-30b-rtx3090-ptx/requirements.txt

# target INT4 text model (shards 1-3 of 4) + DFlash-2 assistant (~16.2 GB)
variants/muse-glimmer-1.5-30b-rtx3090-ptx/scripts/download_model.sh

cd variants/muse-glimmer-1.5-30b-rtx3090-ptx
scripts/serve.sh        # port 8080; waits for /health; log /tmp/muse_server.log
```

Open `http://localhost:8080` through an SSH tunnel
(`ssh -N -L 8080:127.0.0.1:8080 <user>@<gpu-host> -p <ssh-port>`), or run the
CLI directly:

```bash
python3 run_muse.py --chat --prompt "What is the capital of France?" \
    --reasoning-effort low --max-new 64 --dflash
```

Weights default to `/root/muse-int4` and `/root/muse-int4-assistant`
(override with `MUSE_INT4_DIR` / `MUSE_ASSISTANT_DIR`). The variant
[`README.md`](variants/muse-glimmer-1.5-30b-rtx3090-ptx/README.md) has the
complete fresh-machine checklist (including CPU-only and GPU tests), and
[`docs/ARCHITECTURE.md`](variants/muse-glimmer-1.5-30b-rtx3090-ptx/docs/ARCHITECTURE.md)
documents the kernels, and
[`docs/FUTURE_WORK.md`](variants/muse-glimmer-1.5-30b-rtx3090-ptx/docs/FUTURE_WORK.md)
lists the prioritized next steps (long-context attention/KV cache, prefill,
draft acceptance).

## Repository layout

```
silicon-llm/
├── variants/
│   ├── qwen3-0.6b-t4-ptx/     # dense Qwen3-0.6B, standard attention
│   ├── qwen3-1.7b-t4-ptx/     # dense Qwen3-1.7B
│   ├── qwen3-4b-instruct-t4-ptx/  # dense Qwen3-4B instruct
│   ├── qwen3-8b-gguf-t4-ptx/  # Qwen3-8B Q8_0 GGUF
│   ├── qwen3.5-4b-t4-ptx/     # Qwen3.5-4B text, hybrid DeltaNet + attention
│   ├── smollm3-3b-t4-ptx/     # SmolLM3-3B, hybrid NoPE + RoPE attention
│   ├── mistral-7b-t4-ptx/     # Mistral-7B-Instruct, 32Q/8KV GQA, untied LM head
│   └── muse-glimmer-1.5-30b-rtx3090-ptx/  # Muse Glimmer 1.5 30B INT4, SM86 (stage 4)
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
