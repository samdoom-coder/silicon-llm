# Adding a variant

A variant is one model on one backend/HW target. Keep it self-contained under
`variants/` so adding a CPU or GPU variant does not disturb existing ones.

## Naming

```
variants/<model>-<hardware>-<backend>/
```

Examples:

- `qwen3-0.6b-t4-ptx` (this repo)
- `qwen3-0.6b-a100-ptx`
- `llama-3.2-1b-rpi5-neon`
- `qwen2.5-7b-rtx4090-ptx`

## Required files

| File | Purpose |
|---|---|
| `README.md` | Model, hardware, results, quickstart, limitations |
| `<kernels>.py` / `.asm` / `.ptx` | Hand-written kernels |
| Host script | Layer loop, weights, tokenizer, sampling |
| `test_*.py` | Kernel/unit tests against a reference |
| `bench_*.py` | Reproducible throughput measurement |
| `requirements.txt` | Runtime dependencies only |
| `build_*.sh` | Rebuild the SASS/native artifact |
| Precompiled artifact | Optional but recommended for users without the toolchain |
| `docs/` | Architecture / porting notes specific to the variant |

Also add a benchmark note at `benchmarks/<variant>.md` and a download script at
`scripts/download_<model>.sh` if the weights are public.

## Rules

- **Do not commit weights or caches.** Put them under the gitignored
  `models/` at the repo root, or download them at runtime.
- **Keep the hot kernels hand-written.** Wrappers around cuBLAS, PyTorch, or
  llama.cpp are not variants; they are dependencies.
- **Validate against a reference.** Include a logits/token comparison against
  Hugging Face, NumPy, or the model's official implementation.
- **Report hardware and variance.** T4/A100 clocks move; state the GPU, driver,
  context length, quantization, and number of runs.
- **Update CI.** Add the variant to `.github/workflows/ci.yml` syntax/inventory
  checks. GPU tests stay manual unless the repo gets a self-hosted runner.
- **Link it from the top-level README** in the variants table.

## Minimal checklist

- [ ] Variant directory and README
- [ ] Kernel sources + host loop
- [ ] Unit tests and benchmark
- [ ] Accuracy comparison
- [ ] `requirements.txt` / build script
- [ ] `benchmarks/<variant>.md`
- [ ] Top-level README entry
- [ ] CI path/inventory check (if applicable)
