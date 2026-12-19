# Muse Glimmer 1.5 30B INT4 on RTX 3090 (SM86), hand-written PTX — Stages 0–4

Part of [**silicon-llm**](../../README.md) — hand-written kernels for LLM
inference across GPUs and CPUs.

![GPU](https://img.shields.io/badge/GPU-RTX%203090%20(SM86)-76b900)
![ISA](https://img.shields.io/badge/ISA-PTX%208.0%20%E2%86%92%20SM86%20SASS-blue)
![runtime](https://img.shields.io/badge/runtime-libcuda%20only-lightgrey)
![status](https://img.shields.io/badge/status-stage%204%20(DFlash--2%20spec)-brightgreen)
![license](https://img.shields.io/badge/license-MIT-green)

**Current state — Stage 4.** A self-contained, hand-written PTX inference
engine for the canonical **fractional_q4 / INT8 activation** layout of
[`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
plus the **DFlash-2 INT4 assistant drafter**
([`Muse-Glimmer-1.5-30B-INT4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant)):
INT8 tensor-core prefill, 16-token batched verification with DFlash-2
block-16 proposals, and an OpenAI-compatible HTTP server + browser chat page
with a DFlash-2 speculative decode loop (`serve_muse.py`, `run_muse.py`).
On a single RTX 3090 (220 W cap): **556 tok/s prefill** (1024 tokens),
**150–285 tok/s decode** on chat/code/reasoning prompts (up to ~330 tok/s on
high-acceptance reasoning/loops; ~43 tok/s on open-ended prose where draft
acceptance is low), vs **34 tok/s** batch-1 baseline.

* **Stage 0** — the `q4gemv_gs256` GEMV kernel for the canonical fractional_q4
  weights + INT8 activations, with unit tests and a bandwidth benchmark.
* **Stage 1** — a complete **text-only decode engine**: all 52 layers
  (hybrid sliding-window-2048 / global attention, gated GQA 32Q/2KV, qk-norm,
  sliding-only RoPE θ=5e5, centered RMSNorm, SwiGLU), embedding norm, lm_head
  softcap, raw safetensors loader (numpy only), tokenizer and Muse Glimmer
  chat-template renderer/parser. Greedy generation runs at **~34 tok/s** on
  the power-capped RTX 3090 (llama.cpp Q4_K no-draft measured 25.3 tok/s on
  the same box — **1.34×** faster raw decode).
* **Stage 2** — **batched prefill**: a dp4a INT4×INT8 tiled GEMM
  (`q4gemm_gs256_t8/t16`) plus batched norms/rope/qk-norm and a barrier-free
  warp-per-query attention kernel. 1024-token prompt prefill runs at
  **110 tok/s** (tb=8) vs 33–36 tok/s token-by-token (**3.2×**), and prefill
  logits are bit-identical to the batch-1 path (rel diff 0.0).
* **Stage 3** — **INT8 tensor-core prefill + speculative verify**: hand-written
  `mma.m16n8k32` GEMM kernels (`q4gemm_mma`, tiled shared-memory
  `q4gemm_mma32`) with on-the-fly nibble→int8 unpack and canonical INT8
  activations. 1024-token prefill jumps from 110 → **563 tok/s** (622–642 tok/s
  on 64–128-token prompts), short 13-token prompt 40.6 ms. A `verify_batch`
  path (all-position logits + per-row GPU argmax) plus a zero-model
  suffix/n-gram drafter with adaptive fallback adds **129–149 tok/s** decode on
  repetitive/loop text.
* **Stage 4** — **DFlash-2 INT4 assistant speculative decode + HTTP server**:
  5-layer block-16 drafter in hand-written PTX (`dflash.py`,
  `dflash_kernels.py`) with target tap capture, ring KV cache, W4A8 tensor-core
  linears (exact W4A16 fallback), split+merge top-16 selector; 16-token MMA
  target verify (`verify_dflash`/`greedy_dflash`) with fused norm/quant,
  qk-norm+RoPE+KV and split-K kernels. `serve_muse.py` exposes `/v1/chat/completions`,
  `/v1/completions`, `/health`, `/v1/models` and a small browser UI on port 8080.
* **Not yet:** vision encoder (shard 4 of the target checkpoint is unused),
  tool-call parsing beyond the text template, streaming responses, multi-user
  batching.

## Restart from scratch (fresh machine / fresh clone, no prior context)

Everything needed to rebuild and serve the model is in this directory
(hand-written PTX kernels, engine, server, tests, docs); only the model
weights are downloaded — they are not committed to git. A fresh session can
follow these steps as-is.

### Requirements

* Linux x86-64, NVIDIA **RTX 3090 (SM86, 24 GB)** or another SM80+ Ampere GPU
  with enough VRAM. At `--max-seq 8192` with DFlash loaded the engine uses
  ~16.5 GB VRAM (~7.3 GB free on a 24 GB card).
* NVIDIA driver exposing `libcuda` (tested: driver 535.309.01 / CUDA 12.2).
  **No CUDA toolkit and no PyTorch are needed** — PTX is JIT-compiled by the
  driver (`./build_cubin.sh` is optional and needs `ptxas`).
* Python 3.10+ with pip. Disk: ~16.2 GB weights (14.36 GB target shards 1–3 +
  1.75 GB assistant + tokenizer/config) and room for the Hugging Face download
  cache — allow ~35 GB free.
* Free the GPU first if another server is running (e.g. `pkill -x llama-server`).

### 1. Install Python dependencies

```bash
cd silicon-llm/variants/muse-glimmer-1.5-30b-rtx3090-ptx
pip install -r requirements.txt        # numpy, tokenizers, huggingface_hub
```

### 2. Download weights

```bash
scripts/download_model.sh
# target    -> /root/muse-int4            (shards 1-3 of 4, tokenizer, config, index, quant specs)
# assistant -> /root/muse-int4-assistant  (model.safetensors, config)
```

* Custom directories: `scripts/download_model.sh /path/to/muse-int4 /path/to/assistant`,
  then export `MUSE_INT4_DIR` / `MUSE_ASSISTANT_DIR` before running the engine.
* Target shard 4 (`model-00004-of-00004.safetensors`, 1.66 GB) contains only
  vision tensors and is intentionally skipped.
* `SKIP_ASSISTANT=1 scripts/download_model.sh` downloads only the target
  model (the engine then starts with DFlash disabled and the Stage 3 suffix
  drafter still works).
* If Hugging Face requires authentication, `export HF_TOKEN=...` first.

| Env var | Default | Meaning |
|---|---|---|
| `MUSE_INT4_DIR` | `/root/muse-int4` | target checkpoint dir (`model.safetensors.index.json`, shards, `tokenizer.json`) |
| `MUSE_ASSISTANT_DIR` | `/root/muse-int4-assistant` | DFlash-2 assistant dir (`model.safetensors`); auto-enabled when present |
| `MUSE_DFLASH_A16` | unset | set `1` to force exact W4A16 draft linears instead of the default W4A8 |
| `MUSE_INT4_CUBIN` | unset | optional precompiled SASS (`./build_cubin.sh`) |

### 3. Start the server (port 8080) and open the UI

```bash
scripts/serve.sh
# = serve_muse.py --host 127.0.0.1 --port 8080 --max-seq 8192 --reasoning-effort low
# stops any previous serve_muse.py, waits for /health, logs to /tmp/muse_server.log
# optional args: scripts/serve.sh [PORT] [MAX_SEQ] [REASONING_EFFORT]
curl -s http://127.0.0.1:8080/health
# {"status": "ok", "engine": "silicon-llm-ptx", "model": "muse-glimmer-1.5", "draft": true, ...}
```

From your laptop, forward the port over SSH and open `http://localhost:8080`:

```bash
ssh -N -L 8080:127.0.0.1:8080 <user>@<gpu-host> -p <ssh-port>
```

(`scripts/serve.sh` backgrounds the process with `setsid nohup`; log:
`/tmp/muse_server.log`, override with `LOG=...`. Use `pkill -f '[s]erve_muse.py'`
to stop it.)

### 4. Verify

```bash
# raw completion through the server (greedy, DFlash default)
curl -s http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"Q: What is 17 * 23?\nA: ","max_tokens":96,"temperature":0}'
# CLI (chat + DFlash)
python3 run_muse.py --chat --prompt "What is the capital of France?" \
    --reasoning-effort low --max-new 64 --dflash

# CPU-only loader test (synthetic checkpoint, no GPU/weights needed)
python3 test_loader_offline.py

# GPU kernel unit tests (synthetic data, no weights needed)
for t in test_int4_gemv.py test_kernels.py test_prefill_kernels.py \
         test_mma_prefill.py test_splitk_attn.py test_dflash_kernels.py \
         test_fused_target.py; do python3 "$t" || break; done

# Full Stage 4 benchmark + greedy correctness check (GPU + weights)
python3 validate_stage4.py
```

`validate_stage1.py` and `validate_stage2.py` additionally expect llama.cpp
greedy reference JSONs in `/root/museref/p1..p4.json` (optional, not shipped);
`validate_stage3.py` and `validate_stage4.py` are self-contained with weights.

## Results (single RTX 3090, driver 535.309.01, CUDA 12.2, 220 W cap)

Per-token GEMV workload = every linear module of the 52-layer model once
(`qkv+attn_gate`, `o_proj`, `gate_up`, `down` × 52, plus `lm_head`):
**13.67 GB** of packed weights read per token.

| Module (per pass) | M | K | MB | ms | GB/s |
|---|---:|---:|---:|---:|---:|
| layer.qkv_gate (×52) | 8704 | 6656 | 29.9 | 0.053 | 550–567 |
| layer.o_proj (×52) | 6656 | 4096 | 14.1 | 0.026 | 539–543 |
| layer.mlp_gate_up (×52) | 39936 | 6656 | 137.1 | 0.200 | 686 |
| layer.mlp_down (×52) | 6656 | 19968 | 68.5 | 0.111 | 619 |
| lm_head (×1) | 202048 | 6656 | 693.4 | 0.973 | 712 |

- **Projected GEMV time/token:** 21.2 ms
- **Projected no-draft decode:** **47.1 tok/s** at **644 GB/s** effective
  bandwidth (2-run spread: 47.0–47.1 tok/s, 642–644 GB/s)
- **Same-card references:** measured hardware fp16 GEMV ~735 GB/s, copy
  ~773 GB/s; llama.cpp `Q4_K` GGUF no-draft decode measured **25 tok/s**
  (~390 GB/s effective) on this instance.

The kernel moves ~88% of the bytes/ms that a plain fp16 GEMV does on the same
card, and the canonical 4.125-bit layout is ~13% smaller than GGUF `Q4_K`
(13.67 GB vs 15.69 GB per token for the GEMV modules). The 47 tok/s figure is
GEMV-only; attention/norm/sampling overhead (~2–3 ms/token) will bring a real
decode loop to roughly 42–44 tok/s before any speculative decoding.

## Correctness

`python3 test_int4_gemv.py` compares `q4gemv_gs256` against a float64 NumPy
dequant+matvec reference for shapes from `(8, 256)` to `(128, 19968)` with
random 4-bit codes, fp16 scales, fp16 fractional zero-points (offsets) and
dynamic per-token symmetric INT8 activations:

```
q4gemv M=     8 K=   256  max_abs_err=3.031e-07 rel=3.270e-08 cosine=1.000000000
q4gemv M=    16 K=   512  max_abs_err=5.769e-07 rel=6.135e-08 cosine=1.000000000
q4gemv M=    37 K=  1024  max_abs_err=1.597e-06 rel=1.256e-07 cosine=1.000000000
q4gemv M=    64 K=  6656  max_abs_err=5.802e-06 rel=1.249e-07 cosine=1.000000000
q4gemv M=   256 K=  6656  max_abs_err=8.390e-06 rel=1.876e-07 cosine=1.000000000
q4gemv M=   128 K= 19968  max_abs_err=1.720e-05 rel=1.495e-07 cosine=1.000000000
ALL INT4 GEMV TESTS OK
```

## The quantized format (from the checkpoint's own spec)

Source: `packed_quant_config.json` and `qat_quantization_spec.json` in
`meta-models/Muse-Glimmer-1.5-30B-INT4`.

```
<name>.weight_packed  uint8 [N, K/2]      low nibble = even column, high = odd
<name>.weight_scale   fp16  [N, K/256]    scale per 256-weight group
<name>.weight_offset  fp16  [N, K/256]    fractional zero point (offset)

dequant:  w = (q + offset) * scale,   q in [0, 15]

activation: dynamic per-token symmetric int8 [-127, 127]
            x_scale = fp16(max(amax / 127, 2^-24))
            xq = round(x / x_scale) clamped

y[row] = x_scale * sum_g scale[row,g] *
             ( sum_{i in g} q[row,i]*xq[i] + offset[row,g] * sum_{i in g} xq[i] )
```

The grouped `xsum_g = sum_{i in g} xq[i]` is precomputed once per token; the
kernel needs only integer dot products per group plus one fp32 FMA chain for
scale/offset.

## Quick start

Requirements: Linux, NVIDIA GPU with SM86 (or edit `.target` for another SM80+
Ampere), a driver with `libcuda`.

```bash
cd silicon-llm
pip install -r variants/muse-glimmer-1.5-30b-rtx3090-ptx/requirements.txt

cd variants/muse-glimmer-1.5-30b-rtx3090-ptx
python3 test_int4_gemv.py      # correctness vs NumPy reference
python3 bench_int4_gemv.py     # bandwidth + projected decode tok/s

# optional: precompiled SASS (needs ptxas)
./build_cubin.sh
MUSE_INT4_CUBIN=$PWD/muse_int4_sm86.cubin python3 test_int4_gemv.py
```

## Files

| File | Purpose |
|---|---|
| `int4_ptx.py` | PTX kernel `q4gemv_gs256`, libcuda ctypes host, quantization helpers |
| `test_int4_gemv.py` | Kernel correctness tests vs dequantized fp32 reference |
| `bench_int4_gemv.py` | Real-shape bandwidth benchmark and decode projection |
| `build_cubin.sh` | `ptxas -arch=sm_86` build of `muse_int4_sm86.cubin` |
| `requirements.txt` | Runtime dependencies (numpy, tokenizers; huggingface_hub for `scripts/download_model.sh`) |
| `docs/ARCHITECTURE.md` | Layout math, kernel mapping, measured roofline, roadmap |

## Limitations (Stage 0)

- Only the GEMV kernel for the INT4 linear layers is implemented. Norms,
  attention, RoPE, SwiGLU, sampling, tokenizer/chat template and the full
  52-layer loop are Stage 1+ (see roadmap).
- Sequential batch-1 decode kernel only; no batched INT8 MMA prefill yet.
- The 47 tok/s projection excludes non-GEMV per-token work (attention over
  global layers, RMSNorm, activation quantization, sampling).
- Benchmark numbers were measured on a **power-capped (220 W)** cloud RTX 3090
  while an IDLE llama.cpp server held ~21 GiB of VRAM; kernel allocations
  stayed under 1 GiB. On an uncapped card the kernel should move closer to
  its ~735–773 GB/s ceiling.


---

# Stage 1 — full text decode engine

`muse_model.py` loads the three language-model shards of
`meta-models/Muse-Glimmer-1.5-30B-INT4` (14.36 GB canonical fractional_q4:
`weight_packed` + fp16 `weight_scale` + fp16 `weight_offset` per 256 weights)
and runs the entire model on the PTX kernels in `int4_ptx.py` + `kernels.py`.

## Layout / kernels (Stage 1 additions)

| Kernel / host file | Purpose |
|---|---|
| `q4gemv_gs256_pt` / `q4gemv_gs256_v2` | fractional_q4 GEMV reading the INT8 activation scale from GPU memory; v2 accumulates per-lane scaled dots (one warp reduce per row instead of per 256-group) — 1.8× faster under the 220 W cap |
| `quant8` | dynamic per-token symmetric INT8 quant + per-256 group sums (canonical spec) |
| `rmsnorm_w_quant` | centered/weighted RMSNorm fused with INT8 quantize (input norm) |
| `post_norm_add` | `x += rmsnorm(branch, eps=1e-8) * (1+w)` |
| `post_add_pre` | fused `x += rmsnorm(attn/ffn out, eps=1e-8)*(1+w)` + pre-norm for the next branch |
| `qknorm` | per-head no-scale RMSNorm over head_dim=128, q output × `qk_scale_factor` (3.87) |
| `rope_hs` | rotate_half RoPE from precomputed cos/sin tables (sliding layers only) |
| `kv_copy` | 256-float K/V slot write (SWA ring buffer or global linear cache) |
| `attn` | GQA causal attention, online softmax fp32 (one block per query head) |
| `sigmoid_mul_quant8` | `attn * sigmoid(gate)` fused with INT8 quantize |
| `silu_mul_quant8` | SwiGLU fused with INT8 quantize |
| `embed_norm` | gather q4 embedding row, dequant, plain RMSNorm (no scale, eps 1e-5) |
| `argmax_softcap_part` + `argmax_softcap_final` | 64-block softcap (`20*tanh(x*0.1961/20)`) + argmax on GPU (0.02 ms) |

Weights are concatenated at load time where it saves launches: `q|k|v|attn_gate`
→ one 8704-row GEMV per layer, `mlp gate|up` → one 39936-row GEMV per layer.
Per-token schedule: ~14 kernels/layer (≈720 launches/token). Load time (warm
page cache): ~5.7 s. VRAM: 14.1 GiB used at 4K context, 15.2 GiB at 32K
(~0.9 GiB KV cache; 39 SWA ring buffers × 2048 + 13 global layers × max_seq).

## Measured on the RTX 3090 (driver 535.309.01, 220 W cap)

| Metric | Result |
|---|---|
| Greedy decode (short context) | **34.0–34.4 tok/s** |
| Prefill (token-by-token, batch 1) | 33–36 tok/s |
| llama.cpp Q4_K GGUF, no drafter | 25.3 tok/s |
| llama.cpp Q4_K GGUF + DFlash-2 drafter (tuned) | 55.7–153 tok/s (acceptance-dependent) |
| Stage 0 kernel-only projection | 47.1 tok/s (GEMV-only, unthrottled clocks) |
| `argmax_softcap` 2-pass | 0.02 ms (vs 0.32 ms 1-block / 1.47 ms host) |
| `q4gemv_v2` 39936×6656, idle / sustained load | 0.161 ms / 0.222 ms (v1: 0.201 / 0.399) |

Note: the 220 W container power cap collapses SM clocks to ~0.7–1.1 GHz during
sustained decode, so the pure-GEMV 47 tok/s projection is not reachable with
mixed per-layer work; 34 tok/s is the Stage 1 operating point (1.34× the
llama.cpp raw baseline on the same card).

## Validation

* Kernel unit tests: `python3 test_kernels.py` — all Stage 0/1 kernels vs
  float64 NumPy references, relative errors ~1e-7 (see output in
  `benchmarks/muse-glimmer-1.5-30b-rtx3090-ptx-stage1.md`).
* Tokenizer: prompt token counts match llama.cpp (`tokens_evaluated` 6/16/13/14
  for the four reference prompts, BOS 200000 prepended).
* Greedy vs llama.cpp Q4_K references (captured at temp 0, 48 tokens):
  * `The capital of France is` → **48/48 identical tokens** (Paris loop),
    top-5 overlap 203/240, mean |Δlogprob| 0.0086 nats.
  * `Q: What is 17 * 23?\nA: ` → **48/48 identical tokens** ("391\nQ: ..."),
    top-5 overlap 220/240, mean |Δlogprob| 0.0148 nats.
  * `In a quiet village by the sea, an old lighthouse keeper` → 31/48 tokens
    (11 leading identical, then near-tie "winding" −1.821 vs "spiral" −1.848;
    llama.cpp had spiral −1.692 / winding −1.758), top-5 overlap 154/240,
    mean |Δlogprob| 0.055; outputs remain coherent.
  * `def fibonacci(n): ...` → 2/48 tokens (first token identical, then
    near-tie " return" −0.554 vs " a" −1.477; llama.cpp had " a" −0.795 /
    " return" −0.876), top-5 overlap 23/240.

The residual logprob differences on near-ties (~0.02–0.3 nats) are expected:
llama.cpp's GGUF path approximates the gs=256 fp16 scales/offsets with Q4_K's
6-bit sub-block scales and uses block-wise Q8 activations, whereas this engine
implements the canonical per-token INT8 scale and exact fp16 group scales from
`qat_quantization_spec.json`.

## Use

```bash
cd variants/muse-glimmer-1.5-30b-rtx3090-ptx
# raw completion (greedy)
python3 run_muse.py --prompt "def fibonacci(n):\n    if n <= 1:\n        return n\n" --max-new 48
# chat (Muse Glimmer chat template + ATEM recipient parser)
python3 run_muse.py --chat --prompt "What is the capital of France? Answer in one short sentence." \
    --reasoning-effort low --max-new 120 --show-reasoning
# sampling (model card defaults)
python3 run_muse.py --chat --prompt "Write a haiku about autumn." \
    --temperature 1.0 --top-k 64 --top-p 0.95 --min-p 0.05 --max-new 128
# tests
MUSE_INT4_DIR=/root/muse-int4 python3 test_kernels.py
python3 validate_stage1.py     # needs llama.cpp reference JSONs in /root/museref
```

Weights directory defaults to `/root/muse-int4` (`MUSE_INT4_DIR` overrides):
the language-model shards 1–3 plus `model.safetensors.index.json`,
`tokenizer.json`, `config.json` from `meta-models/Muse-Glimmer-1.5-30B-INT4`
(shard 4 is vision and is not needed for Stage 1).

## Stage 1 limitations

* Prefill is batch-1 (token loop) → 33–36 tok/s; short prompts load fast but
  long prompts need the Stage 2 batched INT8 GEMM.
* Attention is a straightforward one-block-per-head kernel: ~0.05 ms/layer at
  64 tokens, 1.27 ms/layer at 2048, 3.4 ms/layer at 4096 → long-context decode
  is attention-bound until the flash-style/parallel attention + INT4 KV work.
* Sampling (temperature/top-k/top-p/min-p) runs on the host from the 808 KB
  logits copy; greedy uses the fully-GPU softcap+argmax path.
* No vision encoder, no DFlash drafter, no HTTP server yet.


---

# Stage 2 — batched prefill

The decode path is unchanged (batch-1, `q4gemv_v2`), but prompts are now
embedded and run through the model in **128-token chunks** with batched
kernels:

| Stage 2 kernel | Purpose |
|---|---|
| `quant8_rows_perm` | per-row dynamic INT8 quant; 256-group layout is permuted to `(x0,x2,x4,x6),(x1,x3,x5,x7)` words per lane so GEMM can use one 64-bit activation load + two `dp4a` |
| `rmsnorm_w_quant_rows` | centered/weighted RMSNorm + fused permuted quant for T rows |
| `embed_norm_rows` | gather q4 embedding rows for T token ids + plain RMSNorm |
| `qknorm_rows`, `rope_rows` | per-head qk-norm / RoPE over `[T, stride, heads, hd]` |
| `kv_copy_rows` | store chunk K/V at linear absolute positions `pos0+t` |
| **`attn_warp_prefill`** | barrier-free attention: one warp per (query token, query head), 4 head-dims per lane, `v4` loads, warp `shfl` reductions only (no shared memory / `bar.sync`), grid `(ceil(T/4), 32)` |
| `sigmoid_mul_strided`, `silu_mul_split` | gated-attn and SwiGLU producers over strided row buffers |
| `post_add_pre_rows`, `post_norm_add_rows` | post-norm/residual/pre-norm kernels for T rows |
| **`q4gemm_gs256_t8` / `_t16`** | fractional_q4 × INT8 GEMM: warp per output row × token tile (8 or 16 tokens), weight nibbles loaded once per group and reused across the tile; `dp4a.s32.s32`, fp16 scale/offset per 256-group |

The same `attn_warp_prefill` kernel is also used for decode (`T=1`,
`attn_warp_decode`, 32 blocks × 1 warp), so prefill and batch-1 share one fp32
reduction order: **prefill logits == batch-1 logits exactly (max rel diff
0.0)** on all validation prompts. KV caches are linear `max_seq` buffers for
all 52 layers (sliding layers read the last 2048 via pointer offset), which
avoids ring-buffer wrap hazards inside a multi-token chunk.

## Stage 2 results (RTX 3090, 220 W cap)

| Metric | Result |
|---|---:|
| **Prefill, 1024 tokens, tb=8** | **110.2 tok/s** (9.29 s) |
| Prefill, 1024 tokens, tb=16 | 77.5 tok/s |
| Prefill, batch-1 (Stage 1) | 33–36 tok/s → **3.2×** |
| Short prompts (6–16 tok) | 86–160 ms (70–101 tok/s; Tpad rounding) |
| llama.cpp GGUF Q4_K reference (3843-token prompt) | 900 tok/s |
| Decode (greedy, short ctx) | 32.7–34 tok/s |
| VRAM at `max_seq=32768` (linear KV) | 17,493 MiB used / 6,767 MiB free |
| `attn_warp_prefill` T=128 @ pos0=900 | **1.08 ms/layer** (old block kernel 60.6 ms) |
| `attn_warp_decode` n=61 / 513 / 2048 | 0.038 / 0.258 / 1.00 ms/layer |
| `q4gemm_t8` per layer (128 tok) | qkv 2.40 + o 1.04 + gate/up 9.26 + down 8.91 ≈ 21.6 ms |

Validation (`python3 validate_stage2.py`): prefill vs batch-1 logits rel diff
**0.0**, top-1 identical on all four prompts. Against the llama.cpp greedy
references: `The capital of France is` **48/48**, `Q: What is 17 * 23?\nA: `
**48/48**, fibonacci 2/48, lighthouse keeper 8/48 (near-tie flips from the
warp-attention fp32 reduction order; residual logprob deltas 0.01–0.2 nats,
same magnitude as the Stage 1 GGUF-vs-canonical differences).

## Using Stage 2

`run_muse.py` automatically uses `Engine.prefill()` for the prompt:

```bash
python3 run_muse.py --prompt "..." --max-new 64            # prefilled in 128-chunks
python3 run_muse.py --chat --prompt "..." --reasoning-effort low --max-new 128
python3 validate_stage2.py                                 # needs /root/museref refs
python3 test_prefill_kernels.py                            # kernel unit tests
```

## Stage 2 limitations / next

* GEMM is CUDA-core `dp4a`; INT8 tensor-core `mma.sync.m16n8k32` could give
  another ~2–3× prefill (llama.cpp reaches ~900 tok/s vs our 110).
* Prefill attention reads KV per (head, query) warp from L2 — fine at 1K
  context (~1 ms/layer) but grows linearly; split-context/flash style needed
  for very long prompts, and INT4 global-layer KV per the spec is not applied.
* Speculative decoding (DFlash-2 drafter) is still the big end-to-end decode
  lever; the batched GEMM here is also the prerequisite for multi-token
  verification passes.


---

# Stage 3 — INT8 tensor-core prefill & speculative verify

## Tensor-core GEMM kernels

Both use `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` with the exact
fragment maps validated against NumPy (`a0..a3`: rows g/g+8, cols 4t / 16+4t;
`b0,b1`: outcol g, k 4t / 16+4t; `c0..c3`: rows g/g+8, cols 2t/2t+1). INT4
weight nibbles are unpacked in registers (`and 0x0F0F` + `shr 4` + `prmt
0x5140`); the per-256-group offset term uses the precomputed `xsum` vector.
Activations use the canonical row-major per-token INT8 layout (`quant8_rows`).

| Kernel | Design | 39936×6656×128 |
|---|---|---:|
| `q4gemm_gs256_t8` (Stage 2, dp4a) | warp per row × 8-token tile | 9.47 ms |
| `q4gemm_mma` | direct global loads, 16-token tile/warp | 5.11 ms |
| **`q4gemm_mma32`** | 128-thread block = 32 tokens × 32 cols; A tile (32×256 int8, 8 KB, stride 272 B) + packed B tile (32×128 B, 4 KB, stride 144 B) staged in shared via 16-byte vector loads; each warp computes 2 token-tiles × 8 cols (2 mma per k-step, **B unpacked once and reused for both token tiles**) | **1.16 ms** (8.2× dp4a; cuBLAS BF16 reference 1.17 ms) |

`q4gemm_mma`/`mma32` rel. error vs float64 reference: 6e-8…3e-7. The shared
strides (272 = 16×17, 144 = 16×9) keep 16-byte alignment for vector copies
and give conflict-free bank mapping in the compute loop.

## Prefill results (RTX 3090, 220 W cap)

| Workload | Stage 2 (dp4a) | Stage 3 (MMA) |
|---|---:|---:|
| 1024-token prompt | 110.2 tok/s | **563.5 tok/s** (5.1×) |
| 128 tokens | ~630 tok/s (dp4a best case? actually 203 ms total incl. tail) | **205.5 ms = 623 tok/s** |
| 64 tokens | — | 99.7 ms = 642 tok/s |
| 32 tokens (verify pass size) | — | 54.3 ms |
| 13-token prompt | 159 ms | **40.6 ms** (320 tok/s) |

The 32-token verify pass costs ~54 ms including attention, norms, lm_head for
all rows and launch overhead (the 52-layer GEMMs alone are ~26 ms; 13.67 GB of
weights / ~600 GB/s = ~23 ms DRAM floor).

## Speculative verify + suffix/n-gram drafter

`Engine.verify_batch(tokens, pos0)` runs `[tok] + draft` (≤32 tokens) through
the batched MMA path and computes greedy next-token ids for **every** position
(`rmsnorm_w_rows` + `quant8_rows` + `q4gemm_mma32` lm_head +
`argmax_softcap_rows`), writing KV for the whole block. `Engine.greedy_spec()`
implements classic greedy speculative decoding with a zero-model suffix
drafter (2–4-gram history lookup, up to 8 draft tokens per round, first
mismatch corrected from target verify logits, adaptive back-off to the
batch-1 path after repeated zero acceptance).

| Prompt (96/64 tok greedy) | batch-1 baseline | suffix-draft spec | Speedup | identical |
|---|---:|---:|---:|---|
| `Q: What is 17 * 23?
A: ` (loop) | 33.9 tok/s | **128.9 tok/s** (96 tok verbose run: 137–149 tok/s, 88/88 drafts accepted) | **3.8–4.4×** | yes |
| `def fibonacci(n): ...` (code) | 33.4 tok/s | 47.0 tok/s | 1.41× | near-tie only |
| `The capital of France is` (varied loop) | 33.7 tok/s | 38.8 tok/s | 1.15× | yes |
| `In a quiet village by the sea, ...` (prose) | 33.6 tok/s | 32.6 tok/s | 0.97× (falls back) | yes |

The verify pass cost (~40–50 ms/round at short context) means a drafter must
accept ≥ ~2 tokens/round to beat batch-1 decode. Suffix drafting only achieves
that on repetitive/code/structured text; **general 250–300 tok/s needs the
DFlash-2 assistant** (block-16 draft, ~7–8 accepted/round in the reference
branch) plugged into this verify path — the next Stage 3b task, together with
trimming the verify round from ~50 ms toward the ~28–35 ms GEMM+attention
floor.

## Files added (Stage 3)

- `prefill_kernels.py`: `quant8_rows`, `q4gemm_mma`, `q4gemm_mma32`,
  `rmsnorm_w_rows`, `argmax_softcap_rows`
- `kernels.py`: host wrappers (`q4gemm_mma*`, `rmsnorm_w_rows`,
  `argmax_softcap_rows`, `quant8_rows`)
- `muse_model.py`: `mma=True` prefill path (default), `_forward_batch`,
  `verify_batch`, `greedy_spec` (suffix drafter)
- `test_mma_prefill.py`, `validate_stage3.py`
- `benchmarks/muse-glimmer-1.5-30b-rtx3090-ptx-stage3.md`

---

# HTTP server (Stage 3; Stage 4 adds DFlash + raw completions)

`serve_muse.py` wraps the engine (MMA prefill + suffix/DFlash speculative
spec) in a small OpenAI-compatible server with a browser chat page. For the
current Stage 4 startup flow use `scripts/serve.sh` (see "Restart from
scratch" at the top of this README):

```bash
# stop llama-server first (it owns 21 GB VRAM); the engine uses ~14.6 GB at 8192 ctx
pkill -x llama-server
cd silicon-llm/variants/muse-glimmer-1.5-30b-rtx3090-ptx
python3 serve_muse.py --port 8080 --max-seq 8192 --reasoning-effort low
# open http://localhost:8080  (or POST /v1/chat/completions)
# back to llama.cpp UI: pkill -f serve_muse.py ; nohup /root/serve.sh > /root/logs/server.log 2>&1 &
```

Endpoints: `GET /` (minimal chat page), `GET /health`, `GET /v1/models`,
`POST /v1/chat/completions` (`messages`, `max_tokens`, `temperature`,
`reasoning_effort`; greedy temp=0 uses `greedy_spec`, temp>0 host sampling).
Single-request, no streaming/auth/tools; bind stays on 127.0.0.1. Response
includes `reasoning_content` and a `timings` block (prefill/decode tok/s,
spec rounds & acceptance).

CLI: `run_muse.py --prompt ... --max-new 96 --spec` for raw completion with
the suffix drafter (e.g. 146 tok/s on loop prompts), or without `--spec` for
plain greedy with MMA prefill.

Measured via server: prefill 568-578 tok/s on chat prompts (~82 tok incl.
template); short chat answer 44 tok/s decode; raw loop prompt ~146 tok/s
(see Stage 3 notes for the baseline-vs-spec table).

## Long-context decode fix (split-K attention) & raw completions endpoint

Decode at 500-1000 token context was ~18-20 tok/s because `attn_warp_decode`
used one warp per head (32 warps total, latency-bound): ~0.26 ms/layer at
n=513 and ~1.0 ms/layer at n=2048 (≈13-52 ms/token across 52 layers).
`attn_split` + `attn_split_merge` split each head's KV range across 8 warps
(grid = T*32*8, block 32) writing fp32 partial (acc, m, l) and merge in a
second kernel: n=513 0.042 ms/layer (6.1x), n=2048 0.106 ms/layer (9.5x),
n=61 unchanged (0.041 ms). Used for decode (T=1) and verify/prefill batches
with T<=32. Suffix-draft back-off is stricter: one zero-accept round skips
drafting for 12 tokens, three failures disable drafting for the request.

`POST /v1/completions` (raw prompt, no chat template) was added to
`serve_muse.py` for high-acceptance checks:

```powershell
$body = @{ prompt="Q: What is 17 * 23?`nA: "; max_tokens=96; temperature=0 } | ConvertTo-Json
$r = Invoke-RestMethod -Uri http://127.0.0.1:8080/v1/completions -Method Post -ContentType "application/json" -Body $body
$r.timings       # decode_tok_s ~147, acceptance 1.0
```

Measured through the server after the fix:
- raw loop prompt `/v1/completions`: **147.1 tok/s decode**, 96 tok in 0.71 s (acc 1.00)
- long chat prompt (610 tok) `/v1/chat/completions`: **36.4 tok/s** decode (was 18.3)
- short chat: 37.3 tok/s; prefill 533-578 tok/s


---

# Stage 4 — DFlash-2 assistant speculative decoding

Downloads and loads the public assistant checkpoint
`meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (1.75 GB) from
`/root/muse-int4-assistant` (override with `MUSE_ASSISTANT_DIR`). It is a
5-layer block-diffusion drafter (hidden 6656, 32 Q / 8 KV heads, sliding
window 2048, block size 16, mask token 201818, target taps at layers
1/13/25/37/49, dynamic conv kernel 2 / group 16, candidate selector rank 256
top-16). If the directory is absent the engine starts with `draft_enabled =
False` and the Stage 3 suffix drafter/verify path still works.

## Drafter architecture (`dflash.py`, `dflash_kernels.py`)

- **Weights**: raw packed safetensors loader (no torch); q4 packed/scale/
  offset on `fc`, per-layer `q`,`k`,`v`,`o`,`gate`,`up`,`down` (concatenated
  to `qkv` [6144, 6656], `kv` [2048, 6656], `gu` [39936, 6656] for fewer
  GEMM calls) plus BF16 norms, conv kernels/projections and selector tensors.
  Loads in ~0.7 s on the instance.
- **Context taps**: `capture_taps` copies BF16 target residuals after layers
  1/13/25/37/49 during prefill and verify (`[rows, 5, 6656]`). Prefill
  captures only the last `min(prompt, 2048)` positions into a 130 MiB BF16
  buffer; `DFlash.init_context` appends them in 16-row chunks to the 5-layer
  BF16 ring KV cache (`[5][2048][8][128]` K and V, 40 MiB).
- **Proposal**: each round seeds `[anchor, 201818 x15]`, embeds raw target q4
  embeddings (no norm), and runs 5 layers: BF16 RMSNorm -> dense BF16
  conv-kernel projection (tensor-core `dm_32_256`) -> grouped dynamic 2-tap
  conv -> W4A8 tensor-core linear (`q4gemm_mma16_bf16` / split-K variant)
  -> Q/K RMSNorm + RoPE (shared target cos/sin tables) -> block attention
  over ring context window + all 16 bidirectional noise rows
  (`draft_attn16`) -> residual conv -> SwiGLU -> BF16. Final RMSNorm feeds
  the target `lm_head` q4 weights (raw logits, no softcap/multiplier) and a
  split+merge top-16 selector (`draft_top16_split` 8 vocab chunks x 15 rows
  + `draft_top16_merge`), candidate selector codebooks and greedy chain
  (`selector_pairs`/`selector_choose`).
- **Draft linear precision**: the assistant checkpoint is W4A16; this port
  optionally uses the same per-row dynamic INT8 activation quantization as
  the target (`use_a8=True` default) with INT4 weights, which halves draft
  GEMM time on the power-capped card. Set `MUSE_DFLASH_A16=1` to force the
  exact BF16 W4A16 kernels (`w4a16_mma16_c*`); both paths share the same
  conv/attention/selector code. The target shards and assistant are read by
  a raw numpy safetensors reader (no torch/safetensors runtime dependency).
- **Target verification**: `Engine.verify_dflash(tokens16, pos0, taps)`
  runs a 16-token INT8 MMA batch (`q4gemm_mma16_c128`, split-K on small-N
  layers, fused norm+quant / qk-norm+RoPE+KV kernels), captures taps and
  returns 16 greedy target ids. `Engine.greedy_dflash` proposes 15 tokens,
  accepts the matching prefix + correction/bonus token, appends accepted
  target taps to the draft ring, and advances the target KV cache. Near the
  context end it falls back to `step()`.

## Target verify kernel fusions

New fused target kernels replace ~14 launches/layer with 7-8:
`rmsnorm_w_quant_rows_canon` (RMSNorm + canonical INT8 + xsum),
`qknorm_rope_kv_rows` (q/k norm + q scale + RoPE + K/V cache in one warp
kernel), `sigmoid_mul_quant_strided` (gate + quant), `post_add_pre_quant_rows`
(post-attn residual + pre-FFN norm + quant), `post_add_pre_quant_part3`
(3-way split-K reduction + residual + next-layer norm + quant, also used to
fuse post-FFN + next-layer input norm), and `silu_mul_quant_split` (SwiGLU +
quant, 1024 threads/row). All fused kernels match the unfused Stage 2/3 path
bit-for-bit in unit tests (`test_fused_target.py`, `test_dflash_kernels.py`).

## Stage 4 results (RTX 3090, 220 W cap, driver 535 / CUDA 12.2)

`validate_stage4.py`:

| Workload | Result |
|---|---:|
| prefill 1024 tok (MMA) | **555.7 tok/s** (1.84 s) |
| prefill 128 tok MMA | 635.8 tok/s (201 ms) |
| loop raw `Q: What is 17 * 23?` 96 tok | **259.3 tok/s** (em/round 10.7, acc 0.64) |
| recurrence reasoning (chat) 200 tok | **285.3 tok/s** (em/round 12.5, acc 0.76) |
| C++ chat 160 tok | 170.8 tok/s (em/round 7.3, acc 0.42) |
| C++ raw 128 tok | 204.2 tok/s (em/round 8.5, acc 0.50) |
| short chat 64 tok | 152.1 tok/s (em/round 6.4, acc 0.35) |
| prose story 96 tok | 42.7 tok/s (em/round 1.8, acc 0.05) |
| correctness (48 greedy tokens, loop prompt) | **48/48 identical** to batch-1; batch-1 33.9 tok/s vs DFlash 187.4 tok/s |
| long context 716 tok prompt | 78.0 tok/s, 3.8 em/round, 48.3 ms/round |
| wrap test 2422 tok prompt (>2048 ring) | runs; 63.0 tok/s, 63.5 ms/round, 4.0 em/round |

Round time on this instance is ~42 ms (draft ~5.7 ms + verify ~34 ms +
append ~0.3 ms + host sync). **Power-cap caveat**: the container caps the GPU
at 220 W. During sustained INT8 MMA the SM clock throttles to ~450-900 MHz
and the whole round draws ~220 W (~9 J/round); a plain copy kernel reaches
835 GB/s only when nearly all power goes to HBM. Under the 220 W cap this
makes the round energy-limited, so Strata's ~25 ms / 250-317 tok/s CUDA 13
numbers (typically observed at stock ~350 W) cannot be matched consistently
on this instance. The same work at higher power scales roughly linearly;
on this cap we measured up to 285 tok/s on high-acceptance structured
prompts and 150-260 tok/s on typical code/chat, with prose limited by the
drafter's low accept rate (DFlash-2 block proposals do not help open-ended
creative prose much).

## Files added (Stage 4)

- `dflash_kernels.py`: `w4a16_mma16_c*`, `dense_bf16_m16`,
  `rmsnorm_bf16_rows`, `embed_raw16`, `dconv16`, `draft_qk_rope16`,
  `draft_ctx_kv`, `draft_attn16`, `swiglu16`, `draft_top16`,
  `draft_top16_split/merge`, `selector_pairs/choose`, `capture_taps`,
  `quant8_rows_bf16`, `round_bf16_rows`
- `dflash.py`: safetensors raw loader, ring cache, `append_context`,
  `init_context`, A8/A16 `generate`
- `prefill_kernels.py`: `q4gemm_mma16_c64/c128` (+ bf16, split-K variants),
  `dense_bf16_mma16` (`dm_32_256`), `gemm_split_reduce[_bf16]`,
  `post_add_pre_quant_part3`, fused target kernels
- `muse_model.py`: `DFlash` loading, tap capture, `verify_dflash`,
  `greedy_dflash`, fused verify/prefill loop
- `serve_muse.py` / `run_muse.py`: DFlash default in greedy/spec modes;
  `/v1/chat/completions` + `/v1/completions` + `/health` + browser UI
- `scripts/download_model.sh`: fetch target shards 1–3 + DFlash-2 assistant
- `scripts/serve.sh`: restart server on port 8080, wait for `/health`
- `test_dflash_kernels.py`, `test_fused_target.py`, `test_loader_offline.py`,
  `validate_stage4.py`
- `benchmarks/muse-glimmer-1.5-30b-rtx3090-ptx-stage4.md`

Quick CLI checks:

```bash
# DFlash speculative decode (raw prompt, loop)
python3 run_muse.py --prompt "Q: What is 17 * 23?
A: " --max-new 96 --dflash

# chat template + DFlash
python3 run_muse.py --chat --prompt "Compute 37*19. Answer in digits only." \
    --reasoning-effort low --max-new 96 --dflash

# full benchmark table
python3 validate_stage4.py
```

`serve_muse.py` now uses `greedy_dflash` whenever the assistant is loaded
(greedy requests); the browser checkbox is labelled "DFlash-2 speculative
decode"; timings include `mode` (`dflash`/`suffix`/`batch1`), `rounds`,
`acceptance`, and `emitted_per_round`. `run_muse.py --spec` remains the
zero-model suffix drafter fallback.


## Future work / next steps (Stage 5+)

The prioritized roadmap (with expected gains, effort estimates, files to
touch and acceptance checks) is in [`docs/FUTURE_WORK.md`](docs/FUTURE_WORK.md).
Short version:

1. **Long-context decode** (biggest win, ~8–12 h): shared-KV/flash-style
   16-row verify attention + `draft_attn16` KV sharing, then fp16/int8 target
   KV cache; target 716-token 78 → ~95–110 tok/s, 2422-token 63 → ~80–100+
   tok/s on the 220 W card. `validate_longctx.py` is the before/after harness.
2. **Prefill/TTFT**: double-buffered MMA / larger token tiles (556 → target
   800–1200 tok/s).
3. **Normal conversation** (+10–30% at 220 W): W4A8 vs W4A16 draft A/B,
   multi-branch speculative drafting, hybrid suffix/n-gram fallback; 250 tok/s
   on general chat needs ~350 W-class power (~1.4–1.6×).
4. **Serving/cleanup**: streaming SSE, stop sequences, tool-call parsing,
   metrics endpoint, stale debug/unused code cleanup.

Baseline for long context: `python3 validate_longctx.py` (230/716/2422-token
prompts, prints decode tok/s, acceptance, em/round, ms/round).
