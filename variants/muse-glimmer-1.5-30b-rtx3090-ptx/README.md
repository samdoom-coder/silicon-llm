# Muse Glimmer 1.5 30B INT4 on RTX 3090 (SM86), hand-written PTX — Stage 0

Part of [**silicon-llm**](../../README.md) — hand-written kernels for LLM
inference across GPUs and CPUs.

![GPU](https://img.shields.io/badge/GPU-RTX%203090%20(SM86)-76b900)
![ISA](https://img.shields.io/badge/ISA-PTX%208.0%20%E2%86%92%20SM86%20SASS-blue)
![runtime](https://img.shields.io/badge/runtime-libcuda%20only-lightgrey)
![status](https://img.shields.io/badge/status-stage%200%20(GEMV%20kernel)-yellow)
![license](https://img.shields.io/badge/license-MIT-green)

**Stages 0–2.** Hand-written PTX kernels for the canonical
**fractional_q4 / INT8 activation** weight layout of
[`meta-models/Muse-Glimmer-1.5-30B-INT4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4),
with a NumPy reference test harness and a bandwidth benchmark over the real
linear-module shapes of the 30B model.

* **Stage 0** — the `q4gemv_gs256` GEMV kernel for the canonical fractional_q4
  weights + INT8 activations, with unit tests and a bandwidth benchmark.
* **Stage 1** — a complete **text-only decode engine**: all 52 layers
  (hybrid sliding-window-2048 / global attention, gated GQA 32Q/2KV, qk-norm,
  sliding-only RoPE θ=5e5, centered RMSNorm, SwiGLU), embedding norm, lm_head
  softcap, safetensors loader, tokenizer and Muse Glimmer chat-template
  renderer/parser. Greedy generation runs at **~34 tok/s** on the power-capped
  RTX 3090 (llama.cpp Q4_K no-draft measured 25.3 tok/s on the same box —
  **1.34×** faster raw decode; the GGUF drafter-based 56 tok/s is a separate
  speculative layer that Stage 3/4 can stack on top).
* **Stage 2** — **batched prefill**: a dp4a INT4×INT8 tiled GEMM
  (`q4gemm_gs256_t8/t16`) plus batched norms/rope/qk-norm and a barrier-free
  warp-per-query attention kernel. 1024-token prompt prefill runs at
  **110 tok/s** (tb=8) vs 33–36 tok/s token-by-token (**3.2×**), and prefill
  logits are bit-identical to the batch-1 path (rel diff 0.0). Decode stays
  ~33–34 tok/s.
* **Not yet:** INT8 tensor-core (`mma`) GEMM for prefill, vision encoder
  (Stage 4), DFlash drafter / speculative decoding, HTTP server, tool-call
  parsing beyond the text template.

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
| `requirements.txt` | Runtime dependency (numpy) |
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
