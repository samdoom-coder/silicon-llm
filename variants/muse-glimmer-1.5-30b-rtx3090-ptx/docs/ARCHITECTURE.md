# Muse Glimmer 1.5 30B INT4 on RTX 3090 (SM86) — architecture & roadmap

Stage 0 implements one kernel: `q4gemv_gs256`, the per-token GEMV for the
language model's fractional_q4 linear layers. This document records why the
kernel is built this way, the measured roofline on the target card, and how
it grows into a full text/multimodal variant.

## Target model (from config.json / packed_quant_config.json / qat_quantization_spec.json)

- 52 dense decoder layers, hidden 6656, 32 Q heads / 2 KV heads, head_dim 128
- layer types repeating `[sliding, sliding, sliding, full]`:
  39 sliding-window-2048 layers + 13 global layers (`3, 7, ..., 51`)
- RoPE theta 500000 on sliding layers only; global layers are NoPE
  (`layer_rope_theta = 0`)
- SwiGLU FFN 6656 → 19968 → 6656, RMSNorm eps 1e-5, post-norm eps 1e-8
- gated attention: `self_attn.{q,k,v,gate,o}_proj` (gate 4096 rows)
- final logit softcap 20.0; output_multiplier 0.19611613513818404
- qk_scale_factor 3.87; vocab 202048 (untied lm_head)
- weights (all linears + embed + lm_head): asymmetric INT4, **group 256**,
  fp16 scale + fp16 fractional zero-point (`w = (q + offset) * scale`)
- activations before every linear: **dynamic per-token symmetric INT8**
  (`scale = max(amax/127, 2^-24)`, range [-127, 127])
- KV cache: 13 global layers asymmetric INT4 group 32 (head-dim), 39 SWA
  layers BF16/FP16
- vision encoder (Stage 3): ViT-G/14 50 layers width 1536, mixed INT4 gs32 /
  INT8 gs32 PTQ; DFlash-2 drafter (Stage 4): ~2.8B, 5 layers, W4A16 INT4 gs256

### GEMV traffic per token (Stage 0 scope)

| Module | M | K | repeats | packed+scale+offset bytes/token |
|---|---:|---:|---:|---:|
| qkv + attn gate | 8704 | 6656 | 52 | 1.555 GB |
| o_proj | 6656 | 4096 | 52 | 0.733 GB |
| mlp gate+up | 39936 | 6656 | 52 | 7.130 GB |
| mlp down | 6656 | 19968 | 52 | 3.562 GB |
| lm_head | 202048 | 6656 | 1 | 0.693 GB |
| **total** | | | | **13.67 GB** |

(embedding table is a row gather, not a GEMV; not included. For comparison,
the GGUF `Q4_K` build is 4.5 bits/weight = 15.69 GB per token for the same
matrices.)

## Kernel: `q4gemv_gs256`

PTX 8.0, `.target sm_86`, no CUDA C / cuBLAS / PyTorch in the hot path.

- **Mapping:** grid `ceil(M/8)`, block 256 threads = 8 warps.
  Each warp owns one output row; the 32 lanes each own 8 consecutive weights,
  so one warp instruction covers exactly one 256-weight group (128 packed
  bytes = 32 lanes × 4 B, one coalesced transaction).
- **Per-group inner step (per lane):**
  1. `ld.global.u32` — 8 nibbles (4 packed bytes) of the group
  2. two `ld.global.u32` — the 8 corresponding int8 activations (L1-resident;
     the whole K=6656 activation row is 6.5 KB, shared by all rows/warps)
  3. split nibbles: `and` / `shr`+`and` → words of even (`q0,q2,q4,q6`) and
     odd (`q1,q3,q5,q7`) columns as int8
  4. two `prmt.b32` byte-permutes (`0x6420`, `0x7531`) to reorder activation
     bytes to the same even/odd interleave
  5. two `dp4a.s32.s32` — signed 8-bit 4-way dot products (Ampere INT8 pipes)
- **Group reduction:** 5 `shfl.sync.down` + `add.s32` warp tree per group.
- **Group epilogue (lane 0):** load fp16 `scale`, fp16 `offset`, int32
  `xsum_g`; `acc += scale * (dot_g + offset * xsum_g)` in fp32.
- **Row epilogue (lane 0):** `y[row] = acc * x_scale`.
- `xsum_g` is computed once per token by the (future) activation quantizer:
  `xq` int8 [K] and `xsum` int32 [K/256]; the kernel itself is stateless apart
  from those two buffers.

Correctness: verified against a float64 dequantized reference, relative error
1.2e-7…1.9e-7, cosine 1.000000000 across shapes up to M=256, K=19968.

## Why this is faster than the generic GGUF path on this card

The RTX 3090 in this cloud container is **power-capped at 220 W** (default
board limit 350 W; `nvidia-smi -pl` returns Insufficient Permissions inside
the container). Under load the core clock sits at **~660–1125 MHz**
(max 2130) with "SW Power Cap: Active", while memory runs at 9501 MHz
(9751 max). Measured on the card:

| Probe | Result |
|---|---|
| device copy (read+write) | 773 GB/s |
| fp16 GEMV 16384×8192 | 735 GB/s |
| pure read/reduce | 518 GB/s |
| llama.cpp Q4_K GGUF, no drafter | **25 tok/s** ≈ 390 GB/s effective |
| this kernel, 13.67 GB/token modules | **47.1 tok/s projected**, 644 GB/s |

The 220 W core-clock cap turns the generic 4.5-bit dequant+float-dot path into
the bottleneck (~53% of achievable bandwidth). A layout-specific kernel that
(a) reads 13% fewer bytes (exact 4.125-bit group-256 codes instead of
replicated Q4_K sub-blocks) and (b) does integer `dp4a` dots with a tiny
instruction footprint lands at ~88% of measured fp16-GEMV bandwidth.

Caveat: 47.1 tok/s is GEMV-only. Attention (52 layers: 39 SWA-2048, 13
global), RMSNorm, activation quantization, sampling and launch overhead add
roughly 2–3 ms/token → expect ~42–44 tok/s for a real no-draft loop, still
~1.7× the measured llama.cpp baseline. The DFlash-2 drafter (or later an
in-engine drafter) stacks speculative gains on top of that.

## Roadmap

### Stage 1 — text-only decode engine (`variants/muse-glimmer-1.5-30b-rtx3090-ptx/`)

New kernels, same style (one file per kernel group, tests vs fp32 reference):

| Kernel | Notes |
|---|---|
| `rmsnorm` / fused `add_rmsnorm` | 6656-wide, eps 1e-5; post-norm eps 1e-8; output_multiplier applied per spec |
| `q4gemv_gs256` | done (Stage 0) |
| `quant_int8` + `xsum` | dynamic per-token symmetric INT8, fp16 scale, per-256 sums |
| `rope_partial` | sliding layers only, theta 500k, head_dim 128 |
| `attn_swa` / `attn_global` | GQA 32Q/2KV (16:1), causal, SWA ring buffer (2048) + global cache; global KV optionally fp16 first, INT4-gs32 later |
| `attn_gate_sigmoid` | `sigmoid(gate) * attn_out` before o_proj |
| `silu_mul` | SwiGLU 19968 |
| `argmax` / sampling | greedy first; then temperature 1.0 / top_p 0.95 / top_k 64 |
| `lm_head` + softcap | tied to q4gemv (M=202048); logits = 20*tanh(logit/20) |

Host: safetensors loader for `<name>.weight_packed / .weight_scale /
.weight_offset` (shards 1–3), tokenizer.json (202048 BPE), Muse Glimmer chat
template (ATEM function-call format), `reasoning_effort` system line.

Validation: layer-by-layer logits vs llama.cpp GGUF or the HF reference on
short prompts; greedy token agreement.

Memory budget on 24 GB: 14.36 GB lm weights (13.67 GEMV + 0.69 embed table)
+ ~0.2–0.5 GB KV (fp16 global @32K + SWA ring) + activations/workspace ≪
24 GB. Leaving the drafter (1.75 GB) in a separate process or Stage 4.

### Stage 2 — prefill

Batched INT8 GEMM using `mma.sync.aligned.m16n8k32` (sm_86 int8 tensor
cores) on the same packed codes; target several× llama.cpp's measured
370–425 tok/s prefill.

### Stage 3 — vision encoder

ViT-G/14 50 layers, width 1536, patch 14, mixed INT4-affine-gs32 (q/k/proj,
fc1) + INT8-gs32 (v, fc2) weights, image `ij` position encoding, projector to
6656. Larger additional effort.

### Stage 4 — speculative decoding

Port the DFlash-2 drafter (5 layers, W4A16 INT4 group 256) or drive the
drafter from the host; acceptance-rate tuning per prompt class.

### Repo integration checklist (per docs/ADDING_A_VARIANT.md)

- [x] variant directory + README + docs + benchmark note + CI entry
- [x] kernel sources + tests + benchmark script + crate-free build script
- [ ] Stage 1: full model host, validation vs reference, results table
